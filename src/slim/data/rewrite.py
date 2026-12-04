"""Synthetic rewrites of Phoenix's dev reports for the rewrite test (D79, D83 point 4; Q20).

Three techniques, prompts in configs/rewrite/<technique>.yaml:
- entigraph (arXiv 2409.07431): extract a page's entities, then write on pairs and triples;
- active_reading (arXiv 2508.09494): the writer drafts study strategies, then applies each;
- paraphrase_qa (WRAP-style, arXiv 2401.16380): paraphrases and question-answer rewrites.

Input is each page as the harness's read_page serves it. Every technique gets the same output
token budget per page (configs/rewrite/run.yaml `budget`). Every rewrite then goes through the
number check (slim.data.numcheck): a rewrite with any number not on its page is dropped and
the drop rate is logged. The writer never sees a question, answer or edit.

Writers (Q20 open, so config): `anthropic_batch` (Message Batches API, half price) or
`openai_compat` (a vLLM server for an open model). Every call is cached on disk by a hash of
its request, so a rerun only sends what is missing.

    uv run python -m slim.data.rewrite all --writer opus --dry-run    # job counts + cost estimate
    uv run python -m slim.data.rewrite entigraph --writer qwen [--limit 20]
"""

import argparse
import functools
import hashlib
import itertools
import json
import math
import random
import re
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from slim.data import numcheck

ROOT = Path(__file__).resolve().parents[3]
CFG_DIR = ROOT / "configs" / "rewrite"
GAMMA = "phoenix_2026_Q2"  # Phoenix Gamma, not Phoenix Financial: never in this test


def load_cfg(name: str = "run") -> dict:
    return yaml.safe_load((CFG_DIR / f"{name}.yaml").read_text("utf-8"))


# ---------------------------------------------------------------- pages and budget


def served_pages(cfg: dict) -> dict[str, str]:
    """page_id -> text exactly as harness read_page serves it, for the configured reports."""
    from slim.eval.harness import PAGE_CAP
    from slim.eval.search_test import load_pages

    reports = set(cfg["reports"])
    if GAMMA in reports:
        raise ValueError(f"{GAMMA} is Phoenix Gamma, not a Phoenix Financial dev report")
    out = {}
    for stem, pages in load_pages(False).items():
        if stem in reports:
            for pid, text in pages:
                if len(text.strip()) >= cfg["pages"]["min_chars"]:
                    out[pid] = text[:PAGE_CAP]
    return dict(sorted(out.items(), key=lambda kv: (report_of(kv[0]), page_no(kv[0]))))


def period_dates() -> dict[str, set[tuple[int, int, int]]]:
    """report stem -> the dates a rewrite may state (numcheck.period_dates), from the
    `period` column of data/manifest.csv."""
    import csv

    p = ROOT / "data" / "manifest.csv"
    if not p.exists():  # a shipped minimal repo (Kaggle, pod): ship the manifest to allow it
        print("no data/manifest.csv: period dates are not allowed", flush=True)
        return {}
    out = {}  # keyed by stem: sealed rows are "test/<stem>.pdf"; Phoenix 2023-24 live in pretrain
    for m in (p, ROOT / "data" / "processed" / "pretrain" / "manifest.csv"):
        if m.exists():
            with m.open(encoding="utf-8-sig") as f:
                out |= {Path(r["file"]).stem: numcheck.period_dates(r["period"])
                        for r in csv.DictReader(f)}  # fmt: skip
    return out


def report_of(pid: str) -> str:
    return pid.rsplit("_p", 1)[0]


def page_no(pid: str) -> int:
    return int(pid.rsplit("_p", 1)[1])


def est_tokens(text: str, chars_per_token: float) -> int:
    return math.ceil(len(text) / chars_per_token)


@functools.lru_cache(maxsize=1)
def _tokenizer(name: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(name)


def model_tokens(text: str, name: str) -> int:
    """Tokens in the CPT model's tokenizer: Hebrew rewrites run ~1.8 chars per token, far
    from the source pages' chars_per_token, so kept output is counted exactly."""
    return len(_tokenizer(name)(text)["input_ids"])


def page_budget(text: str, b: dict) -> int:
    """Output tokens this page gets, the same for every technique."""
    t = est_tokens(text, b["chars_per_token"]) * b["ratio"]
    return int(min(b["max_tokens"], max(b["min_tokens"], t)))


def n_calls(text: str, b: dict) -> int:
    return max(1, math.ceil(page_budget(text, b) / b["call_tokens"]))


# ---------------------------------------------------------------- jobs


@dataclass
class Job:
    page_id: str
    step: str  # "plan" (entities / strategies: not training text) or "text"
    system: str
    user: str
    max_tokens: int
    meta: dict = field(default_factory=dict)

    def key(self, model: str) -> str:
        raw = json.dumps([model, self.system, self.user, self.max_tokens], ensure_ascii=False)
        return hashlib.sha1(raw.encode()).hexdigest()


def plan_jobs(tech: dict, pages: dict[str, str], reports: dict, b: dict) -> list[Job]:
    """Step 1: entities (EntiGraph) or study strategies (Active Reading); none for paraphrase."""
    jobs = []
    for pid, text in pages.items():
        rep = reports[report_of(pid)]
        if tech["name"] == "entigraph":
            e = tech["entities"]
            user = e["user"].format(report=rep, page=text, max_entities=e["max_entities"])
            jobs.append(Job(pid, "plan", e["system"], user, b["call_tokens"]))
        elif tech["name"] == "active_reading":
            s = tech["strategies"]
            user = s["user"].format(report=rep, page=text, n=s["n"])
            jobs.append(Job(pid, "plan", s["system"], user, b["call_tokens"]))
    return jobs


def text_jobs(
    tech: dict,
    pages: dict[str, str],
    reports: dict,
    b: dict,
    plans: dict[str, dict],
    seed: int,
    counts: dict[str, int] | None = None,
) -> list[Job]:
    """Step 2: the training texts, n_calls(page) per page (or `counts[page]` after a top-up),
    so every technique spends the same output budget on a page. Pages whose plan failed get
    no texts (counted in meta). Every call on a page is a distinct request."""
    jobs = []
    for pid, text in pages.items():
        rep = reports[report_of(pid)]
        n = (counts or {}).get(pid) or n_calls(text, b)
        rng = random.Random(f"{seed}|{tech['name']}|{pid}")
        name = tech["name"]
        if name == "entigraph":
            plan = plans.get(pid)
            if not plan or len(plan["entities"]) < 2:
                continue
            seen: dict[tuple, int] = {}
            for i, group in enumerate(entity_groups(plan["entities"], n, tech, rng)):
                r = tech["relations"]
                ents = ", ".join(group)
                k = seen[tuple(group)] = seen.get(tuple(group), 0) + 1
                if k > 1:  # the combinations ran out: ask for another pass
                    ents += f" (סבב {k}: נסח אחרת מהסבב הקודם)"
                user = r["user"].format(
                    report=rep, summary=plan.get("summary", ""), page=text, entities=ents,
                )  # fmt: skip
                jobs.append(Job(pid, "text", r["system"], user, b["call_tokens"], {"i": i}))
                jobs[-1].meta["entities"] = group
        elif name == "active_reading":
            plan = plans.get(pid)
            if not plan or not plan["strategies"]:
                continue
            strats = plan["strategies"]
            for i in range(n):
                st = strats[i % len(strats)]
                if i >= len(strats):  # more calls than strategies: ask for another pass
                    st += f" (סבב {i // len(strats) + 1}: נסח אחרת מהסבב הקודם)"
                a = tech["apply"]
                user = a["user"].format(report=rep, page=text, strategy=st)
                jobs.append(Job(pid, "text", a["system"], user, b["call_tokens"], {"i": i}))
                jobs[-1].meta["strategy"] = st
        elif name == "paraphrase_qa":
            styles = tech["styles"]
            off = rng.randrange(len(styles))  # seeded start style: a page with fewer calls
            for i in range(n):  # than styles still draws all styles across the corpus
                style = styles[(off + i) % len(styles)]
                if i >= len(styles):
                    style += f" (גרסה {i // len(styles) + 1}: נסח אחרת מהגרסאות הקודמות)"
                user = tech["user"].format(report=rep, page=text, style=style)
                jobs.append(Job(pid, "text", tech["system"], user, b["call_tokens"], {"i": i}))
                jobs[-1].meta["style"] = (off + i) % len(styles)
        else:
            raise ValueError(f"unknown technique {name}")
    return jobs


def entity_groups(ents: list[str], n: int, tech: dict, rng: random.Random) -> list[list[str]]:
    """n entity groups: pairs, and triples for `triple_share` of them, seeded, no repeats
    until the combinations run out. Prefix-stable: the first m groups are the same for any
    n >= m, so a top-up call never changes the groups already written."""
    ents = list(dict.fromkeys(e.strip() for e in ents if e.strip()))
    share = tech["relations"]["triple_share"] if len(ents) >= 3 else 0
    combos = {}
    for k in (2, 3):
        combos[k] = list(itertools.combinations(ents, k))
        rng.shuffle(combos[k])
    out, used = [], {2: 0, 3: 0}
    for i in range(n):
        k = 3 if math.floor((i + 1) * share) > math.floor(i * share) else 2
        out.append(list(combos[k][used[k] % len(combos[k])]))
        used[k] += 1
    return out


def parse_plan(text: str, tech_name: str) -> dict | None:
    """The JSON object in a plan reply (fences and chatter around it tolerated)."""
    m = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not m:
        return None
    try:
        d = json.loads(m[0])
    except json.JSONDecodeError:
        return None
    key = "entities" if tech_name == "entigraph" else "strategies"
    items = d.get(key)
    if not isinstance(items, list):
        return None
    d[key] = [str(x).strip() for x in items if str(x).strip()]
    return d


# ---------------------------------------------------------------- writers


@dataclass
class Result:
    text: str
    tokens_in: int
    tokens_out: int
    stop: str
    ok: bool


class Writer:
    """Runs jobs through a backend with an on-disk cache keyed by the request."""

    def __init__(self, name: str, cfg: dict, cache: Path):
        self.name, self.cfg, self.cache = name, cfg, cache / name
        self.cache.mkdir(parents=True, exist_ok=True)
        self.wall_s = 0.0
        self.deadline: float | None = None  # epoch seconds: no new chunk is sent after it

    def _path(self, job: Job) -> Path:
        return self.cache / f"{job.key(self.cfg['model'])}.json"

    def cached(self, job: Job) -> Result | None:
        p = self._path(job)
        return Result(**json.loads(p.read_text("utf-8"))) if p.exists() else None

    def store(self, job: Job, r: Result) -> None:
        self._path(job).write_text(json.dumps(r.__dict__, ensure_ascii=False), "utf-8")

    def run(self, jobs: list[Job]) -> dict[str, Result]:
        todo = {j.key(self.cfg["model"]): j for j in jobs if self.cached(j) is None}
        pending = list(todo.values())
        step = self.cfg.get("chunk") or len(pending) or 1  # stored per chunk: a cut run resumes
        a = 0
        while a < len(pending):
            if self.deadline and time.time() > self.deadline:
                print(f"{self.name}: deadline, {len(pending) - a} calls not sent", flush=True)
                break
            part = pending[a : a + step]
            part = part[: self.allowed(part)]
            if not part:
                raise SystemExit(f"{self.name}: spend stop, {len(pending) - a} calls not sent")
            t0 = time.time()
            for k, r in self.send(part).items():
                self.store(todo[k], r)
            self.wall_s += time.time() - t0
            if self.halt:  # results so far are cached; a rerun resumes from here
                raise SystemExit(f"{self.name}: {self.halt}")
            a += len(part)
        return {j.key(self.cfg["model"]): r for j in jobs if (r := self.cached(j))}

    halt: str | None = None  # set by send() on a billing / credit error

    def allowed(self, jobs: list[Job]) -> int:
        """How many of these jobs the spend stops let through (all, without a ledger)."""
        return len(jobs)

    def send(self, jobs: list[Job]) -> dict[str, Result]:
        raise NotImplementedError


class AnthropicBatch(Writer):
    """Spend split across API accounts: `key_env` names the env var holding the key; with a
    `ledger` (JSON file), every finished batch's tokens and $ are logged per key, and a chunk
    is cut so this key's spend stays under `stop_key` and all keys' under `stop_total`."""

    key_env = "ANTHROPIC_API_KEY"
    ledger: Path | None = None
    stop_key: float | None = None
    stop_total: float | None = None

    def usd(self, tin: int, tout: int) -> float:
        c = self.cfg
        return (
            (tin * c["price_in_per_mtok"] + tout * c["price_out_per_mtok"])
            / 1e6
            * (c["batch_discount"])
        )

    def spend(self) -> dict:
        if not self.ledger or not self.ledger.exists():
            return {}
        return json.loads(self.ledger.read_text("utf-8"))

    def log_batch(self, rec: dict) -> None:
        if not self.ledger:
            return
        led = self.spend()
        if any(x["batch"] == rec["batch"] for v in led.values() for x in v["batches"]):
            return  # collected before: count it once
        k = led.setdefault(self.key_env, {"calls": 0, "tokens_in": 0, "tokens_out": 0,
                                          "usd": 0.0, "batches": []})  # fmt: skip
        for f in ("calls", "tokens_in", "tokens_out", "usd"):
            k[f] += rec[f]
        k["batches"].append(rec)
        self.ledger.write_text(json.dumps(led, indent=1), "utf-8")

    def allowed(self, jobs: list[Job]) -> int:
        if not self.ledger:
            return len(jobs)
        led = self.spend()
        calls = sum(v["calls"] for v in led.values())
        total = sum(v["usd"] for v in led.values())
        mine = led.get(self.key_env, {}).get("usd", 0.0)
        # $ per call: measured mean x 1.1 once there are enough calls, else the upper bound
        per = total / calls * 1.1 if calls >= 100 else estimate_usd(jobs[:1], self.cfg, 2.0)
        room = min(
            (self.stop_key - mine) if self.stop_key is not None else math.inf,
            (self.stop_total - total) if self.stop_total is not None else math.inf,
        )
        n = len(jobs) if room == math.inf else max(0, min(len(jobs), int(room / per)))
        print(f"{self.key_env}: ${mine:.2f} spent, all keys ${total:.2f}; sending {n}",
              flush=True)  # fmt: skip
        return n

    def client(self):
        import os

        import anthropic

        return anthropic.Anthropic(api_key=os.environ[self.key_env])

    def submit(self, jobs: list[Job]) -> str | None:
        """One batch (<= 10,000 jobs) on this key; its id, or None on a create error (e.g.
        credit balance too low: sets `halt`, no retry loop)."""
        import anthropic

        c = self.cfg
        reqs = [
            {
                "custom_id": j.key(c["model"]),
                "params": {
                    "model": c["model"],
                    "max_tokens": j.max_tokens + c["thinking_headroom"],
                    "system": j.system,
                    "output_config": {"effort": c["effort"]},
                    "messages": [{"role": "user", "content": j.user}],
                },
            }
            for j in jobs
        ]
        try:
            b = self.client().messages.batches.create(requests=reqs)
        except anthropic.APIStatusError as e:
            self.halt = f"batch create failed ({e.status_code}): {e.message}"
            return None
        print(f"batch {b.id}: {len(reqs)} requests ({self.key_env})", flush=True)
        return b.id

    def ended(self, batch_id: str) -> bool:
        return self.client().messages.batches.retrieve(batch_id).processing_status == "ended"

    def collect(self, batch_id: str) -> dict[str, Result]:
        """An ended batch's results; its tokens and $ go to the ledger under this key."""
        out, tin, tout, n_ok = {}, 0, 0, 0
        errs: dict[str, int] = {}
        client = self.client()  # keep a reference: a freed client closes the stream
        for r in client.messages.batches.results(batch_id):
            if r.result.type != "succeeded":
                err = getattr(getattr(r.result, "error", None), "error", None)
                msg = f"{r.result.type}: {getattr(err, 'message', '')}"
                errs[msg] = errs.get(msg, 0) + 1
                continue
            m = r.result.message
            text = "".join(x.text for x in m.content if x.type == "text").strip()
            # a cut-off text is not kept (2026-12-02: 15 of 68 bake-off calls were cut)
            ok = m.stop_reason == "end_turn" and bool(text)
            u = m.usage
            out[r.custom_id] = Result(text, u.input_tokens, u.output_tokens, m.stop_reason, ok)
            tin, tout, n_ok = tin + u.input_tokens, tout + u.output_tokens, n_ok + 1
        self.log_batch({"batch": batch_id, "calls": n_ok, "tokens_in": tin, "tokens_out": tout,
                        "usd": self.usd(tin, tout), "errors": errs})  # fmt: skip
        print(f"batch {batch_id}: {n_ok} ok, ${self.usd(tin, tout):.2f}, errors {errs}",
              flush=True)  # fmt: skip
        if any(re.search(r"credit|billing|balance", k, re.I) for k in errs):
            self.halt = f"billing error in batch {batch_id}: {errs}"
        return out

    def send(self, jobs: list[Job]) -> dict[str, Result]:
        out: dict[str, Result] = {}
        for chunk in range(0, len(jobs), 10_000):
            bid = self.submit(jobs[chunk : chunk + 10_000])
            if bid is None:
                return out
            while not self.ended(bid):
                time.sleep(self.cfg["poll_s"])
            out |= self.collect(bid)
            if self.halt:
                return out
        return out


class OpenAICompat(Writer):
    def _one(self, job: Job) -> tuple[str, Result]:
        c = self.cfg
        body = {
            "model": c["model"],
            "max_tokens": job.max_tokens,
            "messages": [
                {"role": "system", "content": job.system},
                {"role": "user", "content": job.user},
            ],
            **c.get("extra_body", {}),
        }
        req = urllib.request.Request(
            c["base_url"].rstrip("/") + "/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=1800) as r:
            res = json.loads(r.read())
        ch, u = res["choices"][0], res.get("usage") or {}
        text = (ch["message"].get("content") or "").strip()
        stop = ch.get("finish_reason") or ""
        ok = stop in ("stop", "length") and bool(text)
        res = Result(text, u.get("prompt_tokens", 0), u.get("completion_tokens", 0), stop, ok)
        return job.key(c["model"]), res

    def send(self, jobs: list[Job]) -> dict[str, Result]:
        with ThreadPoolExecutor(self.cfg["workers"]) as ex:
            return dict(ex.map(self._one, jobs))


def strip_think(text: str) -> str:
    """Drop a reasoning block if the writer emitted one despite thinking being off."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL)
    return text.split("</think>")[-1].strip()


class VLLMOffline(Writer):
    """vLLM in this process (a Kaggle kernel, runs/kaggle/rewrite-qwen): one engine for the
    whole run, built on first use from `engine` kwargs; each request gets a seed from its key,
    so a rerun of the same request samples the same text."""

    llm = None

    def send(self, jobs: list[Job]) -> dict[str, Result]:
        from vllm import LLM, SamplingParams

        c = self.cfg
        if VLLMOffline.llm is None:
            VLLMOffline.llm = LLM(model=c["model"], **c["engine"])
        msgs = [
            [{"role": "system", "content": j.system}, {"role": "user", "content": j.user}]
            for j in jobs
        ]
        sps = [
            SamplingParams(
                max_tokens=j.max_tokens, seed=int(j.key(c["model"])[:8], 16), **c["sampling"]
            )  # fmt: skip
            for j in jobs
        ]
        outs = VLLMOffline.llm.chat(
            msgs, sps, use_tqdm=False, chat_template_kwargs=c.get("chat_template_kwargs")
        )
        res = {}
        for j, o in zip(jobs, outs, strict=True):
            g = o.outputs[0]
            text, stop = strip_think(g.text), g.finish_reason or ""
            ok = stop in ("stop", "length") and bool(text)
            res[j.key(c["model"])] = Result(
                text, len(o.prompt_token_ids or []), len(g.token_ids), stop, ok
            )
        return res


BACKENDS = {"anthropic_batch": AnthropicBatch, "openai_compat": OpenAICompat,
            "vllm_offline": VLLMOffline}  # fmt: skip


def estimate_usd(jobs: list[Job], w: dict, chars_per_token: float) -> float:
    """Upper-bound spend for a list of jobs: every call uses its full max_tokens."""
    if w["backend"] != "anthropic_batch":
        return 0.0  # GPU time, metered by wall clock (rewrite_metrics)
    tin = sum(est_tokens(j.system + j.user, chars_per_token) for j in jobs)
    tout = sum(j.max_tokens + w["thinking_headroom"] for j in jobs)
    usd = tin * w["price_in_per_mtok"] / 1e6 + tout * w["price_out_per_mtok"] / 1e6
    return usd * w["batch_discount"]


# ---------------------------------------------------------------- pipeline


def topup_counts(
    pages: dict[str, str],
    b: dict,
    done: dict[str, int],
    kept_tokens: dict[str, int],
    out_tokens: dict[str, list[int]],
    cap: float,
) -> dict[str, int]:
    """Total calls per page after one top-up: a page whose kept output is below its budget
    gets as many more calls as its mean output per call says it needs, up to `cap` times its
    first-pass call count. Pages at budget (or at the cap) are left out."""
    out = {}
    for pid, text in pages.items():
        n0, n = n_calls(text, b), done.get(pid, 0)
        deficit = page_budget(text, b) - kept_tokens.get(pid, 0)
        if n == 0 or deficit <= 0:
            continue
        toks = out_tokens.get(pid) or []
        per_call = max(1, sum(toks) / len(toks)) if toks else b["call_tokens"]
        more = min(math.ceil(deficit / per_call), math.ceil(cap * n0) - n)
        if more > 0:
            out[pid] = n + more
    return out


def trim(recs: list[dict], tokens: list[int], target: int, seed: int) -> list[int]:
    """Indices of the kept rewrites that make the synthetic corpus, cut to `target` tokens (the
    raw arm's tokens per pass, D79). First one kept rewrite per page, so every page with a kept
    rewrite is in: a page with one takes it; the others, in report and page order, take a
    style their neighbouring pages did not take, else any (seeded). Then more kept rewrites,
    one per page per round over a seeded page order, as long as they fit under `target`."""
    rng = random.Random(f"{seed}|trim")
    by_page: dict[str, list[int]] = {}
    for i, r in enumerate(recs):
        if r["kept"]:
            by_page.setdefault(r["page_id"], []).append(i)
    order = sorted(by_page, key=lambda p: (report_of(p), page_no(p)))
    pick = {p: v[0] for p, v in by_page.items() if len(v) == 1}
    for p in order:
        if p in pick:
            continue
        rep, n = report_of(p), page_no(p)
        used = {recs[pick[q]]["style"] for q in (f"{rep}_p{n - 1}", f"{rep}_p{n + 1}") if q in pick}
        pick[p] = rng.choice([i for i in by_page[p] if recs[i]["style"] not in used] or by_page[p])
    out = [pick[p] for p in order]
    total = sum(tokens[i] for i in out)
    if total > target:
        raise ValueError(f"one rewrite per page is {total:,} tokens, over the target {target:,}")
    rest = {p: [i for i in by_page[p] if i != pick[p]] for p in order if len(by_page[p]) > 1}
    for p in rest:
        rng.shuffle(rest[p])
    pages = list(rest)
    rng.shuffle(pages)
    added = True
    while added:  # a round that adds nothing ends it: what is left does not fit
        added = False
        for p in pages:
            if rest[p] and total + tokens[rest[p][-1]] <= target:
                out.append(rest[p].pop())
                total += tokens[out[-1]]
                added = True
    return out


def run(
    technique: str,
    writer: str,
    limit: int | None = None,
    dry_run: bool = False,
    pages: dict[str, str] | None = None,
    tech_cfg: dict | None = None,
    out_dir: Path | None = None,
    deadline: float | None = None,
    counts: dict[str, int] | None = None,
    writer_opts: dict | None = None,
) -> dict:
    """One technique through one writer. `pages`, `tech_cfg` and `out_dir` override the
    configured pages, prompts and output folder (the GEPA prompt search, rewrite_gepa);
    `counts` sets the first-pass calls per page (a pilot that runs every style);
    `writer_opts` sets writer attributes (AnthropicBatch: key_env, ledger, stop_key, stop_total)."""
    cfg = load_cfg()
    tech = tech_cfg or load_cfg(technique)
    b, wcfg = cfg["budget"], cfg["writers"][writer]
    pages = pages if pages is not None else served_pages(cfg)
    if limit:  # pilot: a spread sample of pages
        ids = list(pages)[:: max(1, len(pages) // limit)][:limit]
        pages = {p: pages[p] for p in ids}
    if tech.get("strip_heading"):  # line 1 is page_labels' running heading, often the last
        pages = {p: t.split("\n", 1)[-1] for p, t in pages.items()}  # section of a past page
    out_dir = out_dir or ROOT / cfg["out"] / technique / writer
    w = BACKENDS[wcfg["backend"]](writer, wcfg, ROOT / cfg["out"] / "cache")
    w.deadline = deadline
    for k, v in (writer_opts or {}).items():
        setattr(w, k, v)

    plans_j = plan_jobs(tech, pages, cfg["reports"], b)
    if dry_run:  # step-2 count from n_calls, since plans are not known yet
        n_text = sum(n_calls(t, b) for t in pages.values())
        dummy = [Job(p, "text", "", t, b["call_tokens"]) for p, t in pages.items()]
        est = estimate_usd(plans_j, wcfg, b["chars_per_token"])
        est += estimate_usd(dummy, wcfg, b["chars_per_token"]) * n_text / max(1, len(dummy))
        src = sum(est_tokens(t, b["chars_per_token"]) for t in pages.values())
        info = {"technique": technique, "writer": writer, "pages": len(pages),
                "source_tokens": src, "plan_calls": len(plans_j), "text_calls": n_text,
                "target_out_tokens": sum(page_budget(t, b) for t in pages.values()),
                "est_usd_upper": round(est, 2)}  # fmt: skip
        print(json.dumps(info, ensure_ascii=False))
        return info
    est = estimate_usd(plans_j, wcfg, b["chars_per_token"])
    if est > wcfg["budget_usd"]:
        raise SystemExit(f"plan step estimate ${est:.0f} > budget ${wcfg['budget_usd']}")
    plan_res = w.run(plans_j)
    plans = {}
    for j in plans_j:
        r = plan_res.get(j.key(wcfg["model"]))
        if r and r.ok and (p := parse_plan(r.text, tech["name"])):
            plans[j.page_id] = p
    ends = period_dates()
    page_nums = {
        p: numcheck.PageNumbers.of(t, ends.get(report_of(p), ())) for p, t in pages.items()
    }
    counts = dict(counts or {})
    for rnd in range(1 + b.get("topup_rounds", 0)):
        texts_j = text_jobs(tech, pages, cfg["reports"], b, plans, cfg["seed"], counts)
        est_r = est + estimate_usd(texts_j, wcfg, b["chars_per_token"])
        if est_r > wcfg["budget_usd"]:
            raise SystemExit(f"estimate ${est_r:.0f} > budget ${wcfg['budget_usd']}")
        text_res = w.run(texts_j)
        if rnd == b.get("topup_rounds", 0) or (deadline and time.time() > deadline):
            break
        done: dict[str, int] = {}
        kept_tok: dict[str, int] = {}
        out_tok: dict[str, list[int]] = {}
        for j in texts_j:
            done[j.page_id] = done.get(j.page_id, 0) + 1
            r = text_res.get(j.key(wcfg["model"]))
            if r and r.ok:  # text tokens on the budget's scale, not tokens_out (has thinking)
                n_tok = model_tokens(r.text, b["tokenizer"])
                out_tok.setdefault(j.page_id, []).append(n_tok)
                if not numcheck.check(r.text, page_nums[j.page_id]):
                    kept_tok[j.page_id] = kept_tok.get(j.page_id, 0) + n_tok
        more = topup_counts(pages, b, done, kept_tok, out_tok, b["topup_cap"])
        print(f"{technique}: top-up {rnd + 1}: {len(more)} pages below budget", flush=True)
        if not more:
            break
        counts = {**{p: n for p, n in done.items()}, **more}

    out_dir.mkdir(parents=True, exist_ok=True)
    n_kept = n_fail = 0
    with (out_dir / "steps.jsonl").open("w", encoding="utf-8") as f:
        for j in plans_j:
            r = plan_res.get(j.key(wcfg["model"]))
            rec = {"page_id": j.page_id, "plan": plans.get(j.page_id), "result": r and r.__dict__}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with (out_dir / "rewrites.jsonl").open("w", encoding="utf-8") as f:
        for j in texts_j:
            r = text_res.get(j.key(wcfg["model"]))
            if not r or not r.ok:
                n_fail += 1
                continue
            bad = numcheck.check(r.text, page_nums[j.page_id])
            kept = not bad
            n_kept += kept
            rec = {"page_id": j.page_id, "report": report_of(j.page_id), "technique": technique,
                   "writer": writer, "model": wcfg["model"], **j.meta, "text": r.text,
                   "tokens_in": r.tokens_in, "tokens_out": r.tokens_out, "stop": r.stop,
                   "kept": kept, "bad_numbers": bad,
                   "n_numbers": len(numcheck.extract(r.text))}  # fmt: skip
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    n_ok = len(texts_j) - n_fail
    meta = {"technique": technique, "writer": writer, "model": wcfg["model"],
            "pages": len(pages), "plan_ok": len(plans), "plan_calls": len(plans_j),
            "text_calls": len(texts_j), "failed_calls": n_fail, "kept": n_kept,
            "drop_rate": round(1 - n_kept / n_ok, 4) if n_ok else None,
            "wall_s": round(w.wall_s, 1), "config": cfg, "technique_config": tech,
            "limit": limit,
            "calls_per_page": dict(Counter(j.page_id for j in texts_j))}  # fmt: skip
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), "utf-8")
    print(f"{technique}/{writer}: {n_kept}/{n_ok} kept, drop rate {meta['drop_rate']}")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("technique", help="entigraph | active_reading | paraphrase_qa | all")
    ap.add_argument("--writer", required=True)
    ap.add_argument("--limit", type=int, help="pilot on this many pages, spread evenly")
    ap.add_argument("--dry-run", action="store_true", help="job counts + cost, no calls")
    a = ap.parse_args()
    techs = load_cfg()["techniques"] if a.technique == "all" else [a.technique]
    for t in techs:
        run(t, a.writer, a.limit, a.dry_run)


if __name__ == "__main__":
    main()
