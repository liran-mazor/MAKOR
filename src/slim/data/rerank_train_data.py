"""Training questions for the 4B reranker (D52), from the 18 reports for 2024 only.

Questions are shaped like the dev questions: most combine two figures from two pages of the
same report, both pages are positives, and the wording avoids the row labels. They are
written by Claude Haiku subagents (subscription) from prompt files this module exports, then
checked twice: each value must be printed on its page, and a second Haiku pass that sees only
the cited pages must reach the same answer (round trip). Three reports are held out to choose
the training run (D52); dev filings are never used.

    uv run python -m slim.data.rerank_train_data prepare          # word fix + page labels
    uv run python -m slim.data.rerank_train_data write DIR        # writer prompt files
    uv run python -m slim.data.rerank_train_data check DIR        # checker prompt files
    uv run python -m slim.data.rerank_train_data collect DIR...   # -> rerank_train_v2.jsonl
    uv run python -m slim.data.rerank_train_data corpus DIR       # BGE-M3 kernel input

Round 2 (`write DIR 2`) uses table pages round 1 did not, in its own DIR; collect takes both.
"""

import csv
import json
import random
import re
import sys
from pathlib import Path

from slim.data.rerank_questions import _norm
from slim.eval.search_test import PROC, ROOT

RAW_PARSE = PROC / "train_docling"  # Docling output from runs/kaggle/docling-p*
PAGES = PROC / "train_pages"  # after the word-order fix (D45)
LABELS = PROC / "train_page_labels.csv"
MANIFEST = ROOT / "data" / "manifest_train.csv"
OUT = PROC / "rerank_train_v2.jsonl"
HELD_OUT = ("jerusalem", "ayalon", "meitav")  # one bank, one insurer, one investment house
PER_FILING, PER_BATCH = 72, 12  # 72 other table pages + rotating anchors, 8 batches
PER_FILING_R2 = 90  # round 2: up to 90 more unused pages per report, 10 batches
TOL = 0.01

WRITER = """\
You write training questions for a search engine over Hebrew financial reports (TASE filings).
Below are numbered pages of ONE annual report for 2024. Write questions an analyst would ask
about this report, in Hebrew:

- At least 6 and up to 12 questions that each combine TWO figures printed on TWO DIFFERENT
  pages below (a ratio, a difference, a sum, a growth rate, a per-unit figure, a share in
  percent). Pages marked KEY are main statements, highlights or segment tables: pair a figure
  from a KEY page with a related figure on another page (a segment's profit vs group profit,
  a note's detail vs the balance-sheet total, an expense vs total income).
- Up to 6 questions whose answer is ONE figure printed on one page.
- Skip pages with no figures (contents, glossary) and figures you cannot tie to one row,
  column and period with confidence.

Rules:
- Every figure must be printed on its page exactly. Copy it as printed in "values".
- Name the item, the period or date, and the segment or consolidated/company-only view when it
  matters, so each question has one right answer in the whole report.
- Ask as a person would, in your own words: do not copy the row label word for word.
- Never mention page numbers, table numbers, note numbers or "this page".
- Prefer pairs that make financial sense (profit vs equity, expenses vs income, one year vs
  the other, a segment vs the total). Use each page at most four times.

Examples of the style (invented company):
- מה היה היחס בין הרווח הנקי של החברה בשנת 2024 לבין ההון העצמי שלה ליום 31 בדצמבר 2024, באחוזים?
- בכמה אחוזים השתנו דמי הניהול מקופות הגמל בשנת 2024 לעומת 2023?
- מה הייתה ההוצאה הממוצעת לעובד בשנת 2024, כלומר סך הוצאות השכר חלקי מספר המשרות הממוצע?
- מה היה סך ההפרשה להפסדי אשראי בגין הלוואות לדיור ליום 31 בדצמבר 2024?

Output: JSON lines only, one object per question, nothing else:
{"pages": ["<page id>", "<page id>"], "values": ["<figure as printed>", "<figure as printed>"],
 "formula": "<arithmetic on the values, e.g. 1234 / 5678 * 100>", "answer": "<number>",
 "question": "<Hebrew question>"}
For a one-figure question, "pages" and "values" have one item and "formula" is the value.
"""

CHECKER = """\
Below are pages of a Hebrew annual report and numbered questions about it. Answer each
question using ONLY figures printed on these pages. Do the arithmetic exactly. If a question
cannot be answered from these pages, or is ambiguous (two different right answers), answer
null.

Output: JSON lines only, one per question, nothing else:
{"id": "<question id>", "answer": "<number or null>"}
"""


def prepare() -> None:
    """Docling output -> word-order fix -> page labels, for the 2024 reports."""
    from slim.data import labels, wordfix

    wordfix.main(RAW_PARSE, PAGES)
    strip_images()
    labels.main(MANIFEST, ROOT / "data" / "raw", PAGES, LABELS)


IMAGE = re.compile(r"!\[[^\]]*\]\(data:[^)]*\)\n*")  # Docling embeds pictures as base64


def strip_images() -> None:
    for f in PAGES.glob("*.md"):
        t = f.read_text("utf-8")
        if "](data:" in t:
            f.write_text(IMAGE.sub("", t), "utf-8")


def page_text() -> dict[str, str]:
    return {
        r["page_id"]: (PAGES / f"{r['page_id']}.md").read_text("utf-8")
        for r in csv.DictReader(LABELS.open(encoding="utf-8"))
    }


ANCHOR = re.compile(r"מאזנ|על המצב הכספי|על הרווח|רווח והפסד|נתונים עיקריים|תמצית|עיקרי|מגזר")
ANCHORS_PER_BATCH = 3  # key statements and segment pages, so sensible two-page pairs exist


def batches(round_: int = 1) -> list[tuple[str, list[str]]]:
    """[(batch id, page ids)] per report: 3 anchor pages (statements, highlights, segments;
    rotating) + 9 other table pages, so the writer can pair a key figure with a detail.
    Round 2 takes other pages round 1 did not use; anchors keep rotating."""
    anchors: dict[str, list[str]] = {}
    others: dict[str, list[str]] = {}
    for r in csv.DictReader(LABELS.open(encoding="utf-8")):
        if r["kind"] != "table":
            continue
        f = r["file"].removesuffix(".pdf")
        (anchors if ANCHOR.search(r["heading"]) else others).setdefault(f, []).append(r["page_id"])
    rng, out = random.Random(0), []
    n_other = PER_BATCH - ANCHORS_PER_BATCH
    for f in sorted(others):
        pool = rng.sample(others[f], min(PER_FILING, len(others[f])))
        anc = rng.sample(anchors.get(f, []), len(anchors.get(f, [])))
        start, tag = 0, ""
        if round_ == 2:
            rest = sorted(set(others[f]) - set(pool))
            start, tag = len(pool) // n_other, "r2-"
            pool = random.Random(f).sample(rest, min(PER_FILING_R2, len(rest)))
        for k, i in enumerate(range(0, len(pool), n_other)):
            a = (
                [
                    anc[((start + k) * ANCHORS_PER_BATCH + j) % len(anc)]
                    for j in range(ANCHORS_PER_BATCH)
                ]
                if anc
                else []
            )
            out.append((f"{f}-{tag}{k}", sorted(set(a + pool[i : i + n_other]))))
    return out


def _pages_block(
    ids: list[str], text: dict[str, str], key: set[str] | frozenset[str] = frozenset()
) -> str:
    return "\n\n".join(
        f"=== page id: {p}{' (KEY)' if p in key else ''} ===\n{text[p]}" for p in ids
    )


def write(out_dir: str, round_: str = "1") -> None:
    d, text = Path(out_dir), page_text()
    d.mkdir(parents=True, exist_ok=True)
    key = {
        r["page_id"]
        for r in csv.DictReader(LABELS.open(encoding="utf-8"))
        if r["kind"] == "table" and ANCHOR.search(r["heading"])
    }
    bs = batches(int(round_))
    for b, ids in bs:
        (d / f"w-{b}.md").write_text(WRITER + "\n\n" + _pages_block(ids, text, key), "utf-8")
    print(f"{len(bs)} writer files in {d}")


def _calc(formula: str) -> float | None:
    f = formula.replace("×", "*").replace("−", "-").replace("÷", "/").replace(",", "")
    if not re.fullmatch(r"[\d.\s+\-*/()]+", f):
        return None
    try:
        return float(eval(f, {"__builtins__": {}}))  # digits and operators only, checked above
    except (SyntaxError, ZeroDivisionError, ValueError):
        return None


def _num(s) -> float | None:
    try:
        return float(str(s).replace(",", "").replace("%", "").strip())
    except ValueError:
        return None


def _close(a: float | None, b: float | None) -> bool:
    return a is not None and b is not None and abs(a - b) <= TOL * max(abs(b), 1e-9)


def _written(d: Path, text: dict[str, str]) -> tuple[list[dict], dict]:
    """Writer output -> questions whose values are printed on their pages and whose formula
    gives the stated answer. Returns (kept, drop counts)."""
    kept, drop = [], {"bad_json": 0, "value_not_on_page": 0, "formula": 0}
    for f in sorted(d.glob("w-*.jsonl")):
        b = f.stem[2:]
        for line in f.read_text("utf-8").splitlines():
            try:
                r = json.loads(line)
                pages, values = list(r["pages"]), [str(v) for v in r["values"]]
            except (json.JSONDecodeError, KeyError, TypeError):
                drop["bad_json"] += line.strip() != ""
                continue
            if len(pages) != len(values) or not all(
                p in text and _norm(v) and _norm(v) in _norm(text[p])
                for p, v in zip(pages, values, strict=False)
            ):
                drop["value_not_on_page"] += 1
                continue
            if not _close(_calc(str(r.get("formula", ""))), _num(r.get("answer"))):
                drop["formula"] += 1
                continue
            kept.append(r | {"id": f"{b}-{len(kept)}", "batch": b, "values": values})
    return kept, drop


def check(out_dir: str) -> None:
    """One checker file per writer batch: the cited pages and the kept questions."""
    d, text = Path(out_dir), page_text()
    qs, drop = _written(d, text)
    by_batch: dict[str, list[dict]] = {}
    for q in qs:
        by_batch.setdefault(q["batch"], []).append(q)
    for b, group in by_batch.items():
        ids = sorted({p for q in group for p in q["pages"]})
        listing = "\n".join(f"{q['id']}: {q['question']}" for q in group)
        (d / f"c-{b}.md").write_text(
            CHECKER + "\n\n" + _pages_block(ids, text) + "\n\nQuestions:\n" + listing, "utf-8"
        )
    print(f"{len(qs)} passed the code checks, dropped {drop}; {len(by_batch)} checker files")


def collect(*out_dirs: str) -> None:
    text, qs, drop = page_text(), [], {}
    for d in map(Path, out_dirs):
        q, dr = _written(d, text)
        qs += q
        drop = {k: drop.get(k, 0) + v for k, v in dr.items()}
    checked = {}
    for f in (f for d in out_dirs for f in Path(d).glob("c-*.jsonl")):
        for line in f.read_text("utf-8").splitlines():
            try:
                r = json.loads(line)
                checked[r["id"]] = _num(r["answer"]) if r["answer"] is not None else None
            except (json.JSONDecodeError, KeyError, TypeError):
                continue
    kept = [q for q in qs if _close(checked.get(q["id"]), _num(q["answer"]))]
    with OUT.open("w", encoding="utf-8") as o:
        for q in kept:
            filing = q["pages"][0].rsplit("_p", 1)[0]
            o.write(json.dumps({
                "id": q["id"], "filing": filing, "question": q["question"],
                "positives": q["pages"], "values": q["values"], "answer": q["answer"],
                "two_page": len(set(q["pages"])) > 1,
                "held_out": filing.split("_")[0] in HELD_OUT,
            }, ensure_ascii=False) + "\n")  # fmt: skip
    two = sum(len(set(q["pages"])) > 1 for q in kept)
    print(
        f"{len(kept)} kept ({two} two-page) of {len(qs)} that passed code checks; "
        f"{len(qs) - len(kept)} failed the round trip; code drops {drop} -> {OUT}"
    )


def corpus(out_dir: str) -> None:
    """corpus.jsonl + questions.jsonl for the BGE-M3 kernel (runs/kaggle/bgem3-train), in the
    same text form as search_test.load_pages: heading + page text, context line kept apart."""
    ctx = {
        r["page_id"]: r["context"]
        for r in map(json.loads, (PROC / "train_context_lines.jsonl").open(encoding="utf-8"))
    }
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    with (d / "corpus.jsonl").open("w", encoding="utf-8") as f:
        for r in csv.DictReader(LABELS.open(encoding="utf-8")):
            pid = r["page_id"]
            text = f"{r['heading']}\n{(PAGES / f'{pid}.md').read_text('utf-8')}"
            row = {"page_id": pid, "text": text, "ctx": ctx[pid]}  # KeyError = line missing
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (d / "questions.jsonl").open("w", encoding="utf-8") as f:
        for line in OUT.open(encoding="utf-8"):
            q = json.loads(line)
            f.write(json.dumps({"id": q["id"], "question": q["question"]}, ensure_ascii=False))
            f.write("\n")
    print(f"corpus and questions in {d}")


SEARCH = PROC / "train_search"


def cands(n: str = "50") -> None:
    """Hybrid+ctx top-n per training question within its own report (BM25 + BGE-M3, RRF), as
    on dev; BGE-M3 vectors from the bgem3-train kernel in SEARCH/bgem3. Prints how often the
    positives come back, the ceiling for any reranker trained on these candidates."""
    import numpy as np

    from slim.eval.search_test import bm25_rank, rrf

    corpus = (SEARCH / "kaggle" / "corpus.jsonl").open(encoding="utf-8")
    rows = [json.loads(line) for line in corpus]
    pages: dict[str, list] = {}
    for r in rows:
        text = f"{r['ctx']}\n{r['text']}"
        pages.setdefault(r["page_id"].rsplit("_p", 1)[0], []).append((r["page_id"], text))
    qs = [json.loads(line) for line in OUT.open(encoding="utf-8")]
    sparse = bm25_rank(pages, qs, 100)
    d = SEARCH / "bgem3"
    ids = json.loads((d / "ids.json").read_text())
    P, Q = (np.load(d / f"{f}.npy").astype(np.float32) for f in ("pages_ctx", "q"))
    by_filing: dict[str, list[int]] = {}
    for i, pid in enumerate(ids):
        by_filing.setdefault(pid.rsplit("_p", 1)[0], []).append(i)
    dense = {}
    for qi, q in enumerate(qs):
        c = by_filing[q["filing"]]
        dense[q["id"]] = [ids[c[j]] for j in np.argsort(-(P[c] @ Q[qi]))[:100]]
    ranked = rrf(sparse, dense, k=int(n))
    (SEARCH / "hybrid+ctx.json").write_text(json.dumps(ranked, indent=1), encoding="utf-8")
    pos = [(q, p) for q in qs for p in q["positives"]]
    for k in (10, 50):
        share = sum(p in ranked[q["id"]][:k] for q, p in pos) / len(pos)
        print(f"positives in top {k}: {share:.3f}")


def mine_in(n: str = "50") -> None:
    """Pack the top-n candidates and their page text (context line first, as on dev) for the
    Modal scoring run (runs/modal_jobs/mine_4b.py). Positives outside the top-n are scored
    too, so every positive has a score for the 95% filter; `negs` scores the untuned baseline
    on the top-n only."""
    ranked = json.loads((SEARCH / "hybrid+ctx.json").read_text(encoding="utf-8"))
    text = _search_text()
    qs = [json.loads(line) for line in OUT.open(encoding="utf-8")]
    out = SEARCH / "modal"
    out.mkdir(exist_ok=True)
    cands = {q["id"]: list(dict.fromkeys(ranked[q["id"]][: int(n)] + q["positives"])) for q in qs}
    pages = {pid: text[pid] for pid in sorted({p for c in cands.values() for p in c})}
    (out / "pages.json").write_text(json.dumps(pages, ensure_ascii=False), encoding="utf-8")
    with (out / "cands.jsonl").open("w", encoding="utf-8") as f:
        for q in qs:
            row = {"qid": q["id"], "question": q["question"], "cands": cands[q["id"]]}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{out}: {len(qs)} questions, {len(pages)} pages")


def _search_text() -> dict[str, str]:
    lines = (SEARCH / "kaggle" / "corpus.jsonl").open(encoding="utf-8")
    return {r["page_id"]: f"{r['ctx']}\n{r['text']}" for r in map(json.loads, lines)}


NEGS = PROC / "rerank_train_negs.jsonl"


def negs(n: str = "50", most: str = "15", keep: str = "0.95") -> None:
    """Hard negatives (D52 step 2), one group per positive, from the untuned 4B's scores. The
    pool is hybrid ranks 3-30 plus the 4B's top-15 non-positives, all from the top-n; a page
    that prints any gold value is dropped (annual reports repeat figures). Per group, pages
    scoring at least `keep` x that positive's score are dropped (positive-aware filter,
    NV-Retriever); up to `most` kept, hardest first. Also prints the untuned 4B's hit@k on the
    held-out reports, the baseline the runs are chosen against."""
    from slim.eval.search_test import score

    ranked = json.loads((SEARCH / "hybrid+ctx.json").read_text(encoding="utf-8"))
    p4b = json.loads((SEARCH / "modal" / "4b-base.json").read_text(encoding="utf-8"))
    text = {pid: _norm(t) for pid, t in _search_text().items()}
    qs = [json.loads(line) for line in OUT.open(encoding="utf-8")]
    gold_drops, counts, held = 0, [], {}
    with NEGS.open("w", encoding="utf-8") as f:
        for q in qs:
            top, s = ranked[q["id"]][: int(n)], dict(map(tuple, p4b[q["id"]]))
            if q["held_out"]:
                held[q["id"]] = sorted(top, key=lambda p: -s[p])
                continue
            by_4b = [p for p in sorted(top, key=lambda p: -s[p]) if p not in q["positives"]]
            pool = dict.fromkeys(p for p in top[2:30] + by_4b[:15] if p not in q["positives"])
            gold = [_norm(v) for v in q["values"]]
            clean = [p for p in pool if not any(g in text[p] for g in gold)]
            gold_drops += len(pool) - len(clean)
            for pos in q["positives"]:
                ok = [p for p in sorted(clean, key=lambda p: -s[p]) if s[p] < float(keep) * s[pos]]
                out = [[p, round(s[p], 4)] for p in ok[: int(most)]]
                counts.append(len(out))
                row = {"id": q["id"], "question": q["question"], "pos": [pos, round(s[pos], 4)]}
                f.write(json.dumps(row | {"negs": out}, ensure_ascii=False) + "\n")
    print(
        f"{NEGS}: {len(counts)} groups, negatives per group mean {sum(counts) / len(counts):.1f}"
        f", under 7: {sum(c < 7 for c in counts)}, none: {counts.count(0)}; "
        f"pool pages dropped for printing a gold value: {gold_drops}"
    )
    hq = [{"id": q["id"], "gold": set(q["positives"])} for q in qs if q["held_out"]]
    print("held-out, hybrid+ctx:", score(ranked, hq))
    print("held-out, untuned 4B:", score(held, hq))


if __name__ == "__main__":
    cmd = {"prepare": prepare, "write": write, "check": check, "collect": collect, "corpus": corpus}
    cmd["cands"] = cands
    cmd["mine_in"] = mine_in
    cmd["negs"] = negs
    cmd[sys.argv[1]](*sys.argv[2:])
