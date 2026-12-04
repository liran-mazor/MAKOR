"""Whole report in the prompt: an exploratory paper-2 search arm, dev only.

Claude Sonnet 5.5 reads an entire report (cached) and returns the 10 pages most likely to hold
the answer. Plan, prompt, split and merge rules: docs/notes/whole_report_plan.md.

    uv run --env-file .env python -m slim.eval.whole_report estimate   # token counts, $ estimate
    uv run --env-file .env python -m slim.eval.whole_report run 2      # smoke: first 2 questions
    uv run --env-file .env python -m slim.eval.whole_report run        # all 115 (resumable)
    uv run --env-file .env python -m slim.eval.whole_report score      # metrics, CIs, W&B
"""

import gzip
import hashlib
import json
import re
import subprocess
import sys
import time
from collections import defaultdict

import numpy as np

from slim.eval.sealed_run import _jl, out_dir
from slim.eval.search_test import PROC

MODEL = "claude-sonnet-5-5"
EFFORT = "medium"
MAX_TOKENS = 16_000
HEADROOM = 50_000
TOP = 10
MAX_USD = 80.0
PRICE = {"input": 2.0, "write": 2.5, "read": 0.10, "output": 10.0}  # $/M, Sonnet 5.5, 2026-12-03
SPLIT = "dev"  # never the sealed split
SRC = out_dir(SPLIT)
OUT = PROC / "whole_report"
CALLS = OUT / "calls.jsonl.gz"
SEED = 0
ARMS = {"MAKOR stack": "06b-s0@20:hyb:ft-b", "untrained stack": "06b-base@20:hyb:bgem3",
        "Gemini + Cohere": "cohere@20:hyb:gemini"}  # fmt: skip

INSTRUCTION = (
    "You are given one financial report filed on the Tel Aviv Stock Exchange, as pages in page "
    'order. Each page is wrapped in <page id="...">...</page>. The user asks a question about '
    "this report. Return the ids of the pages most likely to hold the information needed to "
    "answer it (the numbers, table rows or text the answer depends on), best first. Return "
    "exactly 10 page ids, fewer only if the report has fewer than 10 pages. "
    "Use only page ids that appear in the report. Do not answer the question itself."
)
SCHEMA = {
    "type": "object",
    "properties": {"pages": {"type": "array", "items": {"type": "string"}}},
    "required": ["pages"],
    "additionalProperties": False,
}
_P = INSTRUCTION + json.dumps(SCHEMA, sort_keys=True)
PROMPT_HASH = hashlib.sha256(_P.encode()).hexdigest()


def _pno(pid: str) -> int:
    return int(re.search(r"_p(\d+)$", pid)[1])


def reports() -> dict[str, list[dict]]:
    """filing -> its pages in page order."""
    assert "test" not in SRC.parts, "dev only"
    by = defaultdict(list)
    for r in _jl(SRC / "corpus.jsonl"):
        by[r["filing"]].append(r)
    return {f: sorted(v, key=lambda r: _pno(r["page_id"])) for f, v in by.items()}


def render(pages: list[dict]) -> str:
    return "\n".join(f'<page id="{p["page_id"]}">\n{p["text"]}\n</page>' for p in pages)


def system(pages: list[dict]) -> list[dict]:
    return [
        {"type": "text", "text": INSTRUCTION},
        {"type": "text", "text": render(pages), "cache_control": {"type": "ephemeral"}},
    ]


def parts(pages: list[dict], n: int) -> list[list[dict]]:
    """n contiguous parts of (near) equal page count, in page order."""
    k = -(-len(pages) // n)
    return [pages[i : i + k] for i in range(0, len(pages), k)]


def merge(lists: list[list[str]], top: int = TOP) -> list[str]:
    """Interleave by rank, part 1 first; duplicates dropped; cut at top."""
    out: list[str] = []
    for rank in range(max((len(x) for x in lists), default=0)):
        for lst in lists:
            if rank < len(lst) and lst[rank] not in out:
                out.append(lst[rank])
    return out[:top]


def keep(pages: list[str], shown: set[str], top: int = TOP) -> tuple[list[str], int]:
    """Drop ids not shown in the call (invented), dedupe, cut at top -> (kept, invented count)."""
    out, bad = [], 0
    for p in pages:
        if p not in shown:
            bad += 1
        elif p not in out:
            out.append(p)
    return out[:top], bad


# --- API ------------------------------------------------------------------------------------


def _client():
    import anthropic

    return anthropic.Anthropic(max_retries=6, timeout=900.0)


def _count(client, pages: list[dict], question: str) -> int:
    return client.messages.count_tokens(
        model=MODEL, system=system(pages), messages=[{"role": "user", "content": question}]
    ).input_tokens


def plan(client) -> dict[str, dict]:
    """filing -> {"n": parts, "tokens": [per part]}: the smallest n whose parts all fit.
    Cached in OUT/plan.json."""
    path = OUT / "plan.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    limit = client.models.retrieve(MODEL).max_input_tokens - HEADROOM
    qs = _jl(SRC / "questions.jsonl")
    longest = {}
    for q in qs:
        if len(q["question"]) > len(longest.get(q["filing"], "")):
            longest[q["filing"]] = q["question"]
    for f, pages in reports().items():
        if f in out or f not in longest:
            continue
        n = 1
        while True:
            try:
                toks = [_count(client, p, longest[f]) for p in parts(pages, n)]
            except Exception as e:  # a request too large to count: split further
                print(f"{f}: count failed at n={n} ({type(e).__name__})", flush=True)
                toks = [limit + 1]
            if max(toks) <= limit:
                break
            n += 1
        out[f] = {"n": n, "tokens": toks, "pages": len(pages), "limit": limit}
        print(f"{f}: {len(pages)} pages, n={n}, tokens {toks}", flush=True)
        OUT.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out, indent=1))
    return out


def estimate() -> float:
    client = _client()
    p = plan(client)
    nq = defaultdict(int)
    for q in _jl(SRC / "questions.jsonl"):
        nq[q["filing"]] += 1
    usd = 0.0
    for f, v in p.items():
        for t in v["tokens"]:
            usd += (t * PRICE["write"] + (nq[f] - 1) * t * PRICE["read"]) / 1e6
            usd += nq[f] * 4000 * PRICE["output"] / 1e6
    total = sum(sum(v["tokens"]) for v in p.values())
    split = {f: v["n"] for f, v in p.items() if v["n"] > 1}
    print(f"{total:,} report tokens over {len(p)} reports; split: {split}")
    print(f"estimate ${usd:.2f} (cap ${MAX_USD:.0f})")
    return usd


def _ask(client, pages: list[dict], question: str) -> dict:
    t0 = time.time()
    with client.messages.stream(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        system=system(pages),
        messages=[{"role": "user", "content": question}],
        output_config={"effort": EFFORT, "format": {"type": "json_schema", "schema": SCHEMA}},
    ) as s:
        msg = s.get_final_message()
    dt = time.time() - t0
    raw = "".join(b.text for b in msg.content if b.type == "text")
    try:
        got = json.loads(raw)["pages"] if msg.stop_reason == "end_turn" else []
    except (json.JSONDecodeError, KeyError, TypeError):
        got = []
    u = msg.usage
    return {
        "raw": raw,
        "pages": [str(x) for x in got],
        "stop_reason": msg.stop_reason,
        "stop_details": msg.stop_details.to_dict() if msg.stop_details else None,
        "input": u.input_tokens,
        "cache_write": u.cache_creation_input_tokens or 0,
        "cache_read": u.cache_read_input_tokens or 0,
        "output": u.output_tokens,
        "latency_s": round(dt, 2),
        "model": msg.model,
        "message_id": msg.id,
    }


def _usd(r: dict) -> float:
    return (r["input"] * PRICE["input"] + r["cache_write"] * PRICE["write"]
            + r["cache_read"] * PRICE["read"] + r["output"] * PRICE["output"]) / 1e6  # fmt: skip


def _calls() -> list[dict]:
    if not CALLS.exists():
        return []
    with gzip.open(CALLS, "rt", encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def run(limit: str = "") -> None:
    client = _client()
    p = plan(client)
    if estimate() > MAX_USD:
        sys.exit("estimate above the cap: not running")
    qs = _jl(SRC / "questions.jsonl")
    if limit:
        qs = qs[: int(limit)]
    done = {(r["id"], r["part"]) for r in _calls()}
    by = defaultdict(list)
    for q in qs:
        by[q["filing"]].append(q)
    rep = reports()
    spent = sum(_usd(r) for r in _calls())
    for f, fq in by.items():  # report by report, part by part, questions back to back
        for i, pages in enumerate(parts(rep[f], p[f]["n"])):
            shown = {x["page_id"] for x in pages}
            for q in fq:
                if (q["id"], i) in done:
                    continue
                r = _ask(client, pages, q["question"])
                r["kept"], r["invented"] = keep(r["pages"], shown)
                r |= {"id": q["id"], "filing": f, "part": i, "n_parts": p[f]["n"],
                      "prompt_hash": PROMPT_HASH, "effort": EFFORT,
                      "date": time.strftime("%Y-%m-%d %H:%M:%S")}  # fmt: skip
                OUT.mkdir(parents=True, exist_ok=True)
                with gzip.open(CALLS, "at", encoding="utf-8") as fh:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                spent += _usd(r)
                print(f"{q['id']} {f} part {i + 1}/{p[f]['n']}: {r['stop_reason']} "
                      f"write {r['cache_write']} read {r['cache_read']} in {r['input']} "
                      f"out {r['output']} {r['latency_s']}s invented {r['invented']} "
                      f"spent ${spent:.2f}", flush=True)  # fmt: skip
                if spent > MAX_USD:
                    sys.exit(f"spent ${spent:.2f} > cap: stopping")
    ranked()


def ranked() -> dict[str, list[str]]:
    by = defaultdict(dict)
    for r in _calls():
        by[r["id"]][r["part"]] = r["kept"]
    out = {q: merge([v[i] for i in sorted(v)]) for q, v in by.items()}
    (OUT / "ranked.json").write_text(json.dumps(out, indent=1))
    return out


# --- scoring --------------------------------------------------------------------------------


def score() -> None:
    from slim.eval.sealed_run import _ratio, _vals, arms, compare, page_numbers, point, resamples

    calls = _calls()
    R = ranked()
    qs = [q for q in _jl(SRC / "questions.jsonl") if q["id"] in R]
    nums = {r["page_id"]: page_numbers(r["text"]) for r in _jl(SRC / "corpus.jsonl")}
    A = arms(SRC, qs)
    V = {"whole report": _vals(R, qs, nums)} | {k: _vals(A[a], qs, nums) for k, a in ARMS.items()}
    Ws = {"point": point(qs), "clustered": resamples(qs, True, SEED),
          "question": resamples(qs, False, SEED)}  # fmt: skip
    mets = ("r@10", "value@10", "ndcg@10", "mrr@10")
    res = {"questions": len(qs), "arms": {}, "compare": {}}
    for name, v in V.items():
        res["arms"][name] = {m: float(_ratio(v, m, Ws["point"])) for m in mets}
    for b in ("MAKOR stack", "untrained stack"):
        for m in ("r@10", "value@10"):
            res["compare"][f"whole report - {b}/{m}"] = compare(V["whole report"], V[b], m, Ws)
    per_q = defaultdict(float)
    for r in calls:
        per_q[r["id"]] += _usd(r)
    lat = np.array([r["latency_s"] for r in calls])
    split_q = sorted({r["id"] for r in calls if r["n_parts"] > 1})
    res["cost"] = {
        "usd_total": sum(per_q.values()),
        "usd_per_question": float(np.mean(list(per_q.values()))),
        "latency_s_p50": float(np.median(lat)),
        "latency_s_p95": float(np.percentile(lat, 95)),
        "calls": len(calls),
        "invented": int(sum(r["invented"] for r in calls)),
        "refusals": sum(r["stop_reason"] == "refusal" for r in calls),
        "not_end_turn": sum(r["stop_reason"] != "end_turn" for r in calls),
        "split_reports": sorted({r["filing"] for r in calls if r["n_parts"] > 1}),
        "split_questions": split_q,
        "cache_read_calls": sum(r["cache_read"] > 0 for r in calls),
        "tokens": {
            k: int(sum(r[k] for r in calls))
            for k in ("input", "cache_write", "cache_read", "output")
        },
    }
    (OUT / "report.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"{len(qs)} questions")
    for name, m in res["arms"].items():
        print(f"{name:18} " + " ".join(f"{k} {m[k]:.3f}" for k in mets))
    for name, c in res["compare"].items():
        lo, hi = c["ci_clustered"]
        print(f"{name}: {c['d']:+.3f} ({lo:+.3f} – {hi:+.3f}) p {c['p']:.3f}")
    print(json.dumps(res["cost"], indent=1))
    _wandb(res)


def _wandb(res: dict) -> None:
    import wandb as wb
    from slim.eval.track import ENTITY, load_env, run_id

    load_env()
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    calls_sha = hashlib.sha256(CALLS.read_bytes()).hexdigest()
    rid = run_id("whole_report", SPLIT, calls_sha)
    run = wb.init(
        entity=ENTITY,
        project="makor-search",
        id=rid,
        name=f"whole-report-{SPLIT}",
        group="whole-report",
        tags=["exploratory", "dev", "whole-report"],
        config={
            "model": MODEL,
            "effort": EFFORT,
            "commit": sha,
            "prompt_hash": PROMPT_HASH,
            "seed": SEED,
            "split": SPLIT,
            "headroom": HEADROOM,
            "top": TOP,
            "calls_sha256": calls_sha,
            "arms": ARMS,
        },
        resume="allow",
    )
    t = wb.Table(columns=["arm", "r@10", "value@10", "ndcg@10", "mrr@10"])
    for name, m in res["arms"].items():
        t.add_data(name, m["r@10"], m["value@10"], m["ndcg@10"], m["mrr@10"])
    run.log({"arms": t})
    flat = {f"arm/{n}/{k}": v for n, m in res["arms"].items() for k, v in m.items()}
    for name, c in res["compare"].items():
        lo, hi = c["ci_clustered"]
        qlo, qhi = c["ci_question"]
        flat |= {f"{name}/d": c["d"], f"{name}/lo": lo, f"{name}/hi": hi, f"{name}/p": c["p"],
                 f"{name}/q_lo": qlo, f"{name}/q_hi": qhi}  # fmt: skip
    cost = {k: v for k, v in res["cost"].items() if isinstance(v, int | float)}
    flat |= {f"cost/{k}": v for k, v in cost.items()}
    flat |= {f"tokens/{k}": v for k, v in res["cost"]["tokens"].items()}
    run.summary.update(flat | {"questions": res["questions"],
                               "split_reports": len(res["cost"]["split_reports"])})  # fmt: skip
    run.finish()
    print(f"W&B run {rid}")


if __name__ == "__main__":
    {"estimate": estimate, "run": run, "score": score, "ranked": ranked}[sys.argv[1]](*sys.argv[2:])
