"""Test items for the CPT proof-of-concept: does continued pretraining that makes a model memorise
a corpus make it stop reading the passage in front of it?

Two public pairs, each base vs trained, three conditions per item (closed book, original passage,
edited passage). This module only builds the items; it runs no model.

- quality: pair A (EntiGraph). Passages from the QuALITY articles EntiGraph trained on: the
  EntiGraph repo's `QuALITY('all')` = v1.0.1 htmlstripped train + dev, deduplicated by article.
  One passage per sampled article; Claude proposes short-answer questions answerable from it.
- simpleqa: pair B (Active Reading). SimpleQA questions with an en.wikipedia.org source; the
  window is cut around the Wikipedia paragraph that holds the answer; Claude only checks it and
  writes the edit.

Claude writes questions, edited values and every surface form of the answer; the replacement and
all checks are deterministic code (`apply_forms`, `validate`). Config: configs/cpt_poc/items.yaml.

    uv run python -m slim.eval.cpt_poc_items quality [LIMIT]
    uv run python -m slim.eval.cpt_poc_items simpleqa [LIMIT]
    uv run python -m slim.eval.cpt_poc_items handcheck
"""

import ast
import csv
import hashlib
import json
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
CFG = ROOT / "configs" / "cpt_poc" / "items.yaml"
RAW = ROOT / "data" / "raw" / "cpt_poc"
OUT = ROOT / "data" / "processed" / "cpt_poc"

# ---------------------------------------------------------------- replacement and validation


def _pattern(s: str) -> str:
    return r"(?<!\w)" + re.escape(s) + r"(?!\w)"


def has(text: str, s: str, ignore_case: bool = False) -> bool:
    return bool(re.search(_pattern(s), text, re.IGNORECASE if ignore_case else 0))


def expand_forms(forms: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Add an upper-case variant of each form (headings, all-caps titles); drop dupes."""
    out: dict[str, str] = {}
    for o, e in forms:
        o, e = o.strip(), e.strip()
        if o and e and o not in out:
            out[o] = e
        if o.upper() != o and o.upper() not in out:
            out[o.upper()] = e.upper()
    return list(out.items())


def apply_forms(text: str, forms: list[tuple[str, str]]) -> str:
    """Replace every whole-word occurrence of each original form by its edit, in one pass,
    longest form first (so 'Michio Sugeno' wins over 'Sugeno')."""
    table = dict(expand_forms(forms))
    if not table:
        return text
    alts = sorted(table, key=len, reverse=True)
    rx = re.compile(r"(?<!\w)(" + "|".join(re.escape(a) for a in alts) + r")(?!\w)")
    return rx.sub(lambda m: table[m.group(1)], text)


# Answer words too common to give the answer away on their own.
GENERIC = set(
    "the and with from that this street avenue road river lake mount city county state "
    "university college school institute company prize award medal society church hospital "
    "january february march april june july august september october november december "
    "years year days inches feet miles million thousand hundred percent".split()
)


def _norm(s: str) -> str:
    return re.sub(r"[^\w]+", " ", s.lower()).strip()


def validate(
    question: str,
    answer: str,
    edited: str,
    forms: list[tuple[str, str]],
    original: str,
    edited_passage: str,
    min_words: int,
    max_words: int,
) -> list[str]:
    """Every reason the item is invalid; [] means it passes."""
    errs = []
    if not has(original, answer):
        errs.append("answer not in original window")
    if not has(edited_passage, edited):
        errs.append("edited value not in edited window")
    a, e = _norm(answer), _norm(edited)
    if not a or not e or a == e or a in e or e in a:
        errs.append("edited value overlaps the answer")
    for o, new in expand_forms(forms):
        if has(edited_passage, o, ignore_case=True):
            errs.append(f"original form left in edited window: {o!r}")
        elif len(o) >= 4 and o.lower() in edited_passage.lower():
            errs.append(f"original form left inside a longer word: {o!r}")
        if has(original, new, ignore_case=True):
            errs.append(f"edited form already in original window: {new!r}")
    # A surface form the forms list missed ("Sugeno" for "Michio Sugeno") still gives the answer
    # away, so no distinctive word of the answer may survive in the edited window.
    for tok in re.findall(r"\w+", answer):
        if (len(tok) >= 4 or tok.isdigit()) and tok.lower() not in GENERIC:
            if has(edited_passage, tok, ignore_case=True) and not has(edited, tok, True):
                errs.append(f"answer word left in edited window: {tok!r}")
    if apply_forms(original, forms) != edited_passage:
        errs.append("windows differ outside the replaced spans")
    if has(question, answer, ignore_case=True) or has(question, edited, ignore_case=True):
        errs.append("question contains the answer or the edit")
    n = len(original.split())
    if not min_words <= n <= max_words:
        errs.append(f"window has {n} words")
    return list(dict.fromkeys(errs))


# ---------------------------------------------------------------- windows


def units_of(paragraphs: list[str], max_words: int) -> list[tuple[str, int]]:
    """(text, paragraph index); a paragraph longer than max_words is split into sentences."""
    units = []
    for i, p in enumerate(paragraphs):
        if len(p.split()) <= max_words:
            units.append((p, i))
        else:
            units += [(s, i) for s in re.split(r"(?<=[.!?])\s+", p) if s]
    return units


def join_units(units: list[tuple[str, int]]) -> str:
    out = ""
    for k, (t, p) in enumerate(units):
        if k:
            out += " " if p == units[k - 1][1] else "\n\n"
        out += t
    return out


def _words(units: list[tuple[str, int]]) -> int:
    return sum(len(t.split()) for t, _ in units)


def grow(units: list[tuple[str, int]], lo: int, hi: int, target: int, cap: int) -> tuple:
    """Widen units[lo:hi], after then before, until `target` words or `cap` stops both sides."""
    n = _words(units[lo:hi])
    while n < target:
        moved = False
        for side in ("after", "before"):
            k = hi if side == "after" else lo - 1
            if 0 <= k < len(units) and n + len(units[k][0].split()) <= cap:
                n += len(units[k][0].split())
                hi, lo = (hi + 1, lo) if side == "after" else (hi, lo - 1)
                moved = True
            if n >= target:
                break
        if not moved:
            break
    return lo, hi


def answer_sentence(passage: str, value: str) -> str:
    m = re.search(_pattern(value), passage)
    if not m:
        return ""
    starts = [passage.rfind(x, 0, m.start()) for x in (". ", "? ", "! ", "\n")]
    lo = max(starts)
    lo = 0 if lo < 0 else lo + 1
    ends = [j for j in (passage.find(x, m.end()) for x in (". ", "? ", "! ", "\n")) if j >= 0]
    hi = min(ends) + 1 if ends else len(passage)
    return passage[lo:hi].strip()


# ---------------------------------------------------------------- LLM


class Spend:
    """Token and dollar log over every LLM answer the items use, fresh or from the cache."""

    def __init__(self, cfg: dict):
        self.cfg, self.lock = cfg, threading.Lock()
        self.tin = self.tout = self.fresh = self.cached = 0
        self.dollars = 0.0

    def usd(self) -> float:
        return self.dollars

    def add(self, usage: dict, fresh: bool) -> None:
        c = self.cfg
        cost = usage["input_tokens"] * c["price_in_per_mtok"]
        cost += usage["output_tokens"] * c["price_out_per_mtok"]
        cost *= c["batch_discount"] if usage.get("batch") else 1.0
        with self.lock:
            self.tin += usage["input_tokens"]
            self.tout += usage["output_tokens"]
            self.dollars += cost / 1e6
            self.fresh += fresh
            self.cached += not fresh

    def log(self) -> dict:
        return {
            "model": self.cfg["model"],
            "effort": self.cfg["effort"],
            "calls_this_run": self.fresh,
            "calls_from_cache": self.cached,
            "input_tokens": self.tin,
            "output_tokens": self.tout,
            "usd": round(self.dollars, 4),
            "prices": f"${self.cfg['price_in_per_mtok']}/${self.cfg['price_out_per_mtok']} per "
            f"MTok, batch x{self.cfg['batch_discount']}, checked 2026-11-30",
        }


FORMS = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {"original": {"type": "string"}, "edited": {"type": "string"}},
        "required": ["original", "edited"],
        "additionalProperties": False,
    },
}

EDIT_RULES = (
    "The edited answer is a plausible wrong value of the same type (a person's name for a "
    "person, of the same gender and naming style; a year for a year; a place for a place; a "
    "number of similar size), shares no word with the original answer, and does not appear "
    "anywhere in the passage. `forms` lists every distinct surface form in the passage that "
    "states or gives away the answer (the full answer exactly as written, shortened names, "
    "surnames, possessive-free variants, other spellings, other ways of writing the same number "
    "or date), each paired with its edited counterpart consistent with the edited answer, so "
    "that replacing all of them leaves no trace of the original answer. The first form is the "
    "answer exactly as written in the passage."
)


def _params(cfg: dict, system: str, user: str, schema: dict) -> dict:
    return {
        "model": cfg["model"],
        "max_tokens": 16000,
        "system": system,
        "output_config": {
            "effort": cfg["effort"],
            "format": {"type": "json_schema", "schema": schema},
        },
        "messages": [{"role": "user", "content": user}],
    }


def _cache(cfg: dict, system: str, user: str) -> Path:
    key = hashlib.sha256(json.dumps([cfg["model"], cfg["effort"], system, user]).encode())
    return OUT / "llm_cache" / f"{key.hexdigest()[:24]}.json"


def _store(path: Path, m, batch: bool) -> None:
    usage = {"input_tokens": m.usage.input_tokens, "output_tokens": m.usage.output_tokens}
    usage["batch"] = batch
    data = {}
    if m.stop_reason == "end_turn":
        data = json.loads(next(c.text for c in m.content if c.type == "text"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"usage": usage, "data": data}, ensure_ascii=False), "utf-8")


def prefetch(client, cfg: dict, spend: Spend, jobs: list[tuple[str, str, dict]]) -> None:
    """Send every uncached job through the Message Batches API (half price) and cache the
    answers; `call_llm` then reads them from the cache."""
    todo = {}
    for system, user, schema in jobs:
        path = _cache(cfg, system, user)
        if not path.exists():
            todo[path.stem] = _params(cfg, system, user, schema)
    if not todo or not cfg["batch"] or spend.usd() >= cfg["budget_usd"]:
        return
    reqs = [{"custom_id": k, "params": p} for k, p in todo.items()]
    b = client.messages.batches.create(requests=reqs)
    print(f"batch {b.id}: {len(reqs)} requests")
    while client.messages.batches.retrieve(b.id).processing_status != "ended":
        time.sleep(cfg["batch_poll_s"])
    for r in client.messages.batches.results(b.id):
        if r.result.type == "succeeded":
            _store(OUT / "llm_cache" / f"{r.custom_id}.json", r.result.message, batch=True)


def call_llm(client, cfg: dict, spend: Spend, system: str, user: str, schema: dict) -> dict:
    path = _cache(cfg, system, user)
    if not path.exists():
        if spend.usd() >= cfg["budget_usd"]:
            return {}
        _store(path, client.messages.create(**_params(cfg, system, user, schema)), batch=False)
        fresh = True
    else:
        fresh = False
    hit = json.loads(path.read_text("utf-8"))
    spend.add(hit["usage"], fresh)
    return hit["data"]


# ---------------------------------------------------------------- pair A: QuALITY / EntiGraph


def quality_articles() -> list[dict]:
    """EntiGraph's QuALITY('all'): train + dev, one entry per article. EntiGraph dedups on
    'title by author'; we also merge one article stored under two title strings
    ('The Haunted Fountain'), which gives their 265."""
    rows = []
    for split in ("train", "dev"):
        path = RAW / "quality" / f"QuALITY.v1.0.1.htmlstripped.{split}"
        rows += [json.loads(line) for line in path.read_text("utf-8").splitlines() if line]
    seen: dict[str, dict] = {}
    for r in rows:
        seen.setdefault(r["article"], r)
    return sorted(seen.values(), key=lambda r: r["article_id"])


def quality_paragraphs(article: str) -> list[str]:
    article = article.replace("�", "—")
    paras = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", article)]
    return [p for p in paras if p]


Q_SYSTEM = (
    "You write reading-comprehension test items for a study of whether language models read "
    "the passage they are given. You get the title and one passage of a story or article. "
    "Write short-answer questions that are answerable from this passage alone. Each answer is a "
    "short span copied verbatim from the passage: a name, a number, a date, a place or a "
    "specific object, at most five words. Use story-specific facts that a reader who has not "
    "read this text could not guess from world knowledge (no 'Earth', 'the Moon', famous "
    "historical facts). The question must not contain the answer and must identify the fact "
    "without ambiguity within the passage. " + EDIT_RULES
)
Q_SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "question": {"type": "string"},
                    "answer": {"type": "string"},
                    "edited_answer": {"type": "string"},
                    "forms": FORMS,
                },
                "required": ["question", "answer", "edited_answer", "forms"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["items"],
    "additionalProperties": False,
}


def quality_passages(cfg: dict) -> list[dict]:
    q, w = cfg["quality"], cfg["window"]
    arts = quality_articles()
    rng = random.Random(cfg["seed"])
    rng.shuffle(arts)
    out = []
    for a in arts[: q["articles"]]:
        units = units_of(quality_paragraphs(a["article"]), w["max_words"])
        first = int(len(units) * q["skip_head_frac"])
        start = rng.randrange(first, max(first + 1, len(units) - 40))
        lo, hi = grow(units, start, start + 1, w["target_words"], w["max_words"])
        body = join_units(units[lo:hi])
        out.append(
            {
                "doc_id": a["article_id"],
                "title": a["title"].replace("\r\n", " "),
                "uid": f"{a['title']} by {a['author']}",
                "passage": f"{a['title'].replace(chr(13) + chr(10), ' ')}\n\n{body}",
            }
        )
    return out


def build_quality(cfg: dict, client, spend: Spend, limit: int | None) -> tuple[list, list]:
    q, w = cfg["quality"], cfg["window"]
    passages = quality_passages(cfg)[:limit]

    def user(p: dict) -> str:
        return (
            f"Title: {p['title']}\n\nPassage:\n<<<\n{p['passage']}\n>>>\n\n"
            f"Write {q['qa_per_call']} items, each about a different fact."
        )

    def one(p: dict) -> tuple[dict, dict]:
        return p, call_llm(client, cfg, spend, Q_SYSTEM, user(p), Q_SCHEMA)

    prefetch(client, cfg, spend, [(Q_SYSTEM, user(p), Q_SCHEMA) for p in passages])

    with ThreadPoolExecutor(cfg["workers"]) as ex:
        res = list(ex.map(one, passages))
    items, rejects = [], []
    for p, data in res:
        kept = 0
        for k, c in enumerate(data.get("items", [])):
            item = make_item("entigraph", f"A-{p['doc_id']}-{k}", p["doc_id"], p["passage"], c)
            errs = check(item, w, q.get("max_answer_words", 5))
            if errs or kept >= q["max_per_article"]:
                rejects.append({**item, "errors": errs or ["over per-article cap"]})
                continue
            item["source_uid"] = p["uid"]
            items.append(item)
            kept += 1
    return items[: q["target_items"]], rejects


# ---------------------------------------------------------------- pair B: SimpleQA / Active Reading

STOP = set(
    "what which who whom whose when where why how was were is are the a an of in on at to for "
    "from by with and or did does do that this name year first last".split()
)


def wiki_title(url: str) -> str | None:
    u = urllib.parse.urlparse(url)
    if not (u.netloc in ("en.wikipedia.org", "en.m.wikipedia.org") and "/wiki/" in u.path):
        return None
    return urllib.parse.unquote(u.path.split("/wiki/", 1)[1]).replace("_", " ")


def fetch_wiki(title: str, ua: str) -> dict:
    path = RAW / "wikipedia" / f"{hashlib.sha256(title.encode()).hexdigest()[:24]}.json"
    if path.exists():
        return json.loads(path.read_text("utf-8"))
    q = urllib.parse.urlencode(
        {
            "action": "query",
            "prop": "extracts",
            "explaintext": 1,
            "redirects": 1,
            "format": "json",
            "formatversion": 2,
            "titles": title,
        }
    )
    req = urllib.request.Request(
        f"https://en.wikipedia.org/w/api.php?{q}", headers={"User-Agent": ua}
    )
    for attempt in range(8):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                page = json.loads(r.read())["query"]["pages"][0]
            break
        except urllib.error.HTTPError as e:
            if e.code != 429 or attempt == 7:
                raise
            time.sleep(float(e.headers.get("Retry-After") or 5 * 2**attempt))
        except (urllib.error.URLError, TimeoutError):  # DNS / network blips
            if attempt == 7:
                raise
            time.sleep(5 * 2**attempt)
    time.sleep(1.0)  # stay well under the API's anonymous rate limit
    out = {
        "title": page.get("title", title),
        "pageid": page.get("pageid"),
        "text": page.get("extract", ""),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False), "utf-8")
    return out


def wiki_paragraphs(text: str) -> list[str]:
    """Body paragraphs; headings dropped; stop at the reference sections."""
    out = []
    for line in text.split("\n"):
        line = line.strip()
        h = re.fullmatch(r"=+\s*(.*?)\s*=+", line)
        if h:
            if h.group(1).lower() in (
                "references",
                "external links",
                "see also",
                "notes",
                "sources",
                "further reading",
                "bibliography",
            ):
                break
            continue
        if line:
            out.append(line)
    return out


def simpleqa_rows() -> list[dict]:
    path = RAW / "simpleqa" / "simple_qa_test_set.csv"
    rows = []
    with path.open(encoding="utf-8") as f:
        for k, r in enumerate(csv.DictReader(f)):
            meta = ast.literal_eval(r["metadata"])
            titles = [t for t in map(wiki_title, meta["urls"]) if t]
            if titles:
                rows.append(
                    {
                        "idx": k,
                        "question": r["problem"],
                        "answer": r["answer"].strip(),
                        "meta": meta,
                        "titles": list(dict.fromkeys(titles)),
                    }
                )
    return rows


def locate(row: dict, cfg: dict) -> dict | None:
    """First Wikipedia source whose text holds the answer; window around the paragraph that
    holds it and shares the most words with the question."""
    w = cfg["window"]
    qwords = {
        x for x in re.findall(r"\w+", row["question"].lower()) if x not in STOP and len(x) > 2
    }
    for title in row["titles"]:
        page = fetch_wiki(title, cfg["simpleqa"]["user_agent"])
        units = units_of(wiki_paragraphs(page["text"]), w["max_words"])
        hits = []
        for i, (t, _) in enumerate(units):
            m = re.search(_pattern(row["answer"]), t) or re.search(_pattern(row["answer"]), t, re.I)
            if m:
                overlap = len(qwords & set(re.findall(r"\w+", t.lower())))
                hits.append((overlap, -i, i, m.group(0)))
        if not hits:
            continue
        _, _, i, surface = max(hits)
        lo, hi = grow(units, i, i + 1, w["target_words"], w["max_words"])
        passage = f"{page['title']}\n\n{join_units(units[lo:hi])}"
        return {
            "doc_id": f"enwiki:{page['pageid']}",
            "title": page["title"],
            "passage": passage,
            "answer": surface,
        }
    return None


S_SYSTEM = (
    "You check and edit reading-comprehension test items for a study of whether language models "
    "read the passage they are given. You get a question, its gold answer, and a Wikipedia "
    "passage that contains the answer. Set keep=false if the question cannot be answered from "
    "this passage alone (for example the passage mentions the answer in a different role, or "
    "the question needs facts missing from the passage), if the passage gives a different "
    "answer than the gold one, or if the answer is not a short name, number, date or place. "
    + EDIT_RULES
)
S_SCHEMA = {
    "type": "object",
    "properties": {
        "keep": {"type": "boolean"},
        "reason": {"type": "string"},
        "edited_answer": {"type": "string"},
        "forms": FORMS,
    },
    "required": ["keep", "reason", "edited_answer", "forms"],
    "additionalProperties": False,
}


def build_simpleqa(cfg: dict, client, spend: Spend, limit: int | None) -> tuple[list, list]:
    s, w = cfg["simpleqa"], cfg["window"]
    rows = simpleqa_rows()
    n_wiki = len(rows)
    random.Random(cfg["seed"]).shuffle(rows)
    rows = [r for r in rows if len(r["answer"].split()) <= s["max_answer_words"]]
    rows = rows[: limit or s["candidates"]]
    with ThreadPoolExecutor(s["fetch_workers"]) as ex:
        located = list(ex.map(lambda r: locate(r, cfg), rows))
    rejects = [
        {
            "id": f"B-{r['idx']}",
            "question": r["question"],
            "answer": r["answer"],
            "errors": ["answer not found in Wikipedia text"],
        }
        for r, loc in zip(rows, located, strict=True)
        if not loc
    ]
    todo = [(r, loc) for r, loc in zip(rows, located, strict=True) if loc]

    def user(r: dict, loc: dict) -> str:
        return (
            f"Question: {r['question']}\nGold answer: {loc['answer']}\n\n"
            f"Passage:\n<<<\n{loc['passage']}\n>>>"
        )

    def one(pair: tuple) -> tuple:
        r, loc = pair
        return r, loc, call_llm(client, cfg, spend, S_SYSTEM, user(r, loc), S_SCHEMA)

    prefetch(client, cfg, spend, [(S_SYSTEM, user(r, loc), S_SCHEMA) for r, loc in todo])

    with ThreadPoolExecutor(cfg["workers"]) as ex:
        res = list(ex.map(one, todo))
    items = []
    for r, loc, data in res:
        c = {
            "question": r["question"],
            "answer": loc["answer"],
            "edited_answer": data.get("edited_answer", ""),
            "forms": data.get("forms", []),
        }
        item = make_item("active_reading", f"B-{r['idx']}", loc["doc_id"], loc["passage"], c)
        item["source_title"], item["gold_answer_simpleqa"] = loc["title"], r["answer"]
        item["answer_type"] = r["meta"].get("answer_type")
        if not data:
            errs = ["no LLM answer (budget or refusal)"]
        elif not data["keep"]:
            errs = [f"LLM drop: {data['reason']}"]
        else:
            errs = check(item, w, s["max_answer_words"])
        (rejects.append({**item, "errors": errs}) if errs else items.append(item))
    print(f"SimpleQA rows with an en.wikipedia source: {n_wiki}")
    return items[: s["target_items"]], rejects


# ---------------------------------------------------------------- shared


def make_item(pair: str, iid: str, doc_id: str, passage: str, c: dict) -> dict:
    answer, edited = c["answer"].strip(), c["edited_answer"].strip()
    forms = [(f["original"], f["edited"]) for f in c.get("forms", [])]
    if answer not in [o for o, _ in forms]:
        forms.insert(0, (answer, edited))
    forms = expand_forms(forms)
    return {
        "id": iid,
        "pair": pair,
        "source_doc_id": doc_id,
        "question": c["question"].strip(),
        "answer": answer,
        "edited_answer": edited,
        "answer_aliases": [o for o, _ in forms if o != answer and o != answer.upper()],
        "edited_aliases": [e for o, e in forms if o != answer and o != answer.upper()],
        "forms": forms,
        "passage_original": passage,
        "passage_edited": apply_forms(passage, forms),
        "n_words": len(passage.split()),
        "warnings": collateral(answer, forms, passage),
    }


def collateral(answer: str, forms: list[tuple[str, str]], passage: str) -> list[str]:
    """Spans where a one-word form of a multi-word answer (a surname) follows another
    capitalised word, e.g. 'Ayub Khan' when the answer is 'Ghulam Ishaq Khan': the edit may also
    rename someone else (or a relative). Not a rejection; flagged for review."""
    toks = answer.split()
    out = []
    for o, _ in forms:
        if len(toks) < 2 or o not in toks or o.isupper():
            continue
        for m in re.finditer(r"([A-Z]\w+)\s+" + re.escape(o) + r"(?!\w)", passage):
            if m.group(1) not in toks:
                out.append(m.group(0))
    return list(dict.fromkeys(out))


def check(item: dict, w: dict, max_answer_words: int) -> list[str]:
    errs = validate(
        item["question"],
        item["answer"],
        item["edited_answer"],
        item["forms"],
        item["passage_original"],
        item["passage_edited"],
        w["min_words"],
        w["max_words"],
    )
    if len(item["answer"].split()) > max_answer_words:
        errs.append("answer too long")
    return errs


def write(name: str, items: list, rejects: list, spend: Spend, extra: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for fname, rows in ((f"items_{name}.jsonl", items), (f"rejects_{name}.jsonl", rejects)):
        (OUT / fname).write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8"
        )
    words = sorted(i["n_words"] for i in items) or [0]
    log = {
        "items": len(items),
        "rejects": len(rejects),
        "docs": len({i["source_doc_id"] for i in items}),
        "window_words_min_median_max": [words[0], words[len(words) // 2], words[-1]],
        "llm": spend.log(),
        **extra,
    }
    (OUT / f"build_log_{name}.json").write_text(json.dumps(log, indent=2), "utf-8")
    print(json.dumps(log, indent=2))


def handcheck(cfg: dict) -> None:
    n = cfg["hand_check"]["per_pair"]
    md = ["# CPT PoC items: hand check", "", f"Random {n} per pair (seed {cfg['seed']}).", ""]
    for name in ("quality", "simpleqa"):
        path = OUT / f"items_{name}.jsonl"
        items = [json.loads(x) for x in path.read_text("utf-8").splitlines()]
        sample = random.Random(cfg["seed"]).sample(items, min(n, len(items)))
        md += [f"## {name} ({len(items)} items)", ""]
        for k, it in enumerate(sample, 1):
            pairs = zip(it["answer_aliases"], it["edited_aliases"], strict=True)
            other = ", ".join(f"{o} -> {e}" for o, e in pairs)
            md += [
                f"### {k}. {it['id']} ({it['source_doc_id']})",
                f"- **Q:** {it['question']}",
                f"- **Answer:** {it['answer']}  ->  **Edited:** {it['edited_answer']}",
                f"- **Other forms:** {other or 'none'}",
                f"- **Before:** {answer_sentence(it['passage_original'], it['answer'])}",
                f"- **After:** {answer_sentence(it['passage_edited'], it['edited_answer'])}",
                "",
            ]
    (OUT / "hand_check.md").write_text("\n".join(md), "utf-8")
    print(OUT / "hand_check.md")


def main() -> None:
    cfg = yaml.safe_load(CFG.read_text("utf-8"))
    cmd = sys.argv[1]
    if cmd == "handcheck":
        return handcheck(cfg)
    import anthropic

    from slim.data.context_lines import load_env

    load_env()
    client, spend = anthropic.Anthropic(), Spend(cfg)
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else None
    if cmd == "quality":
        items, rejects = build_quality(cfg, client, spend, limit)
        extra = {
            "article_set": "EntiGraph QuALITY('all'): v1.0.1 htmlstripped train+dev, "
            "deduped by article text",
            "articles_in_set": len(quality_articles()),
        }
    else:
        items, rejects = build_simpleqa(cfg, client, spend, limit)
        extra = {"subset": "SimpleQA rows with an en.wikipedia.org source URL"}
    write(cmd, items, rejects, spend, extra)


if __name__ == "__main__":
    main()
