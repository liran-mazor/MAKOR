"""D89 checker audit: how often the question checks keep a bad question or drop a good one.

Per writer, from its raw writer files on the 15 training reports (never held-out, dev or test):
50 kept questions, 25 dropped by the code checks (value not on its page, formula) and 25 dropped
by the writer's own round trip; seed 0. Claude Opus 5.5 grades each one blind (no writer, no
check result), seeing only the cited pages and the question with its values, formula and answer.
Haiku's raw files are round 3 (`rerank_r3`, same prompt and checks; rounds 1-2 were not kept).

    uv run python -m slim.data.checker_audit sample    # -> AUDIT/items.jsonl
    uv run python -m slim.data.checker_audit submit    # one Message Batch
    uv run python -m slim.data.checker_audit collect   # -> AUDIT/grades.jsonl + report
"""

import json
import math
import os
import random
import sys
from pathlib import Path

from slim.data import rerank_train_data as rt

AUDIT = rt.PROC / "writer_study" / os.environ.get("AUDIT_DIR", "checker_audit")
WRITERS = {
    "haiku": [rt.PROC / "rerank_r3" / d for d in ("random", "targeted")],
    "qwen35_27b": [
        rt.PROC / "writer_study" / "qwen35_27b" / d for d in ("r1", "r2", "r1fix", "r2fix")
    ],
}
N = {"kept": 50, "code": 25, "round_trip": 25}
MODEL, EFFORT, USD_IN, USD_OUT = "claude-opus-5-5", "medium", 2.0, 10.0  # Batch API, 50% of list

GRADER = """You check one question written for training a search system over Hebrew
financial reports. You see the report pages it cites, then the question, the figures it uses
(each with its page), the formula, and the stated answer. Judge only from the pages.

Answer with one JSON object and nothing else:
{"correct": true/false,      // the stated answer is right for the question, from these pages
 "values_match": true/false, // each figure is the one asked for (entity, period, line, unit)
 "clear": true/false,        // a reader could tell which company, period and item are meant
 "pages_needed": true/false, // every cited page is needed to answer
 "hebrew": 1-5,              // natural, correct Hebrew (5 = like a native analyst)
 "good": true/false,         // usable as training data: correct, values_match and clear
 "why": "one short sentence"}"""


def _items(d: Path, text: dict[str, str]) -> list[dict]:
    """Every parsed question in a writer dir with its check result, numbered like rt._written."""
    checked = {}
    for f in d.glob("c-*.jsonl"):
        for line in f.read_text("utf-8").splitlines():
            try:
                r = json.loads(line)
                checked[r["id"]] = rt._num(r["answer"]) if r["answer"] is not None else None
            except (json.JSONDecodeError, KeyError, TypeError):
                continue
    out, n_kept = [], 0
    for f in sorted(d.glob("w-*.jsonl")):
        b = f.stem[2:]
        for line in f.read_text("utf-8").splitlines():
            try:
                r = json.loads(line)
                pages, values = list(r["pages"]), [str(v) for v in r["values"]]
            except (json.JSONDecodeError, KeyError, TypeError):
                continue
            if len(pages) != len(values) or not all(
                p in text and rt._norm(v) and rt._norm(v) in rt._norm(text[p])
                for p, v in zip(pages, values, strict=False)
            ):
                status = "code"
            elif not rt._close(rt._calc(str(r.get("formula", ""))), rt._num(r.get("answer"))):
                status = "code"
            else:
                qid = f"{b}-{n_kept}"
                n_kept += 1
                same = rt._close(checked.get(qid), rt._num(r["answer"]))
                status = "kept" if same else "round_trip"
            if any(p not in text for p in pages):
                continue  # cannot show the grader a page that does not exist
            filing = pages[0].rsplit("_p", 1)[0]
            if filing.split("_")[0] in rt.HELD_OUT:
                continue
            out.append({"status": status, "pages": pages, "values": values,
                        "formula": r.get("formula"), "answer": r.get("answer"),
                        "question": r.get("question")})  # fmt: skip
    return out


def sample() -> None:
    AUDIT.mkdir(parents=True, exist_ok=True)
    text, rows = rt.page_text(), []
    for w, dirs in WRITERS.items():
        pool = [x for d in dirs for x in _items(d, text)]
        rng = random.Random(0)
        for status, n in N.items():
            got = [x for x in pool if x["status"] == status]
            pick = rng.sample(got, min(n, len(got)))
            rows += [x | {"writer": w} for x in pick]
            print(f"{w} {status}: {len(got)} in pool, {len(pick)} sampled")
    random.Random(1).shuffle(rows)
    with (AUDIT / "items.jsonl").open("w", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            f.write(json.dumps(r | {"id": f"a{i:03d}"}, ensure_ascii=False) + "\n")
    print(f"{len(rows)} items -> {AUDIT / 'items.jsonl'}")


def sample_gepa(n: int = 100) -> None:
    """D92 GEPA audit: n kept questions each from the seed and GEPA v1 prompts on the test batches
    (`writer_gepa dump`), mixed so the grader cannot tell them apart."""
    AUDIT.mkdir(parents=True, exist_ok=True)
    rows, rng = [], random.Random(0)
    for w in ("seed", "gepa_v1"):
        pool = [json.loads(x) for x in (AUDIT / f"kept_{w}.jsonl").open(encoding="utf-8")]
        rows += rng.sample(pool, min(n, len(pool)))
        print(f"{w}: {len(pool)} kept, {min(n, len(pool))} sampled")
    random.Random(1).shuffle(rows)
    with (AUDIT / "items.jsonl").open("w", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            f.write(json.dumps(r | {"id": f"a{i:03d}"}, ensure_ascii=False) + "\n")


def _prompt(r: dict, text: dict[str, str]) -> str:
    pages = "\n\n".join(f"=== page {p} ===\n{text[p]}" for p in dict.fromkeys(r["pages"]))
    figs = "\n".join(f"- {v} (page {p})" for p, v in zip(r["pages"], r["values"], strict=False))
    return (f"{pages}\n\nQuestion: {r['question']}\nFigures:\n{figs}\n"
            f"Formula: {r['formula']}\nStated answer: {r['answer']}")  # fmt: skip


def _client():
    import anthropic

    return anthropic.Anthropic(api_key=os.environ[os.environ.get("AUDIT_KEY", "ANTHROPIC_API_KEY")])


def submit() -> None:
    text = rt.page_text()
    rows = [json.loads(x) for x in (AUDIT / "items.jsonl").open(encoding="utf-8")]
    reqs = [{"custom_id": r["id"], "params": {
        "model": MODEL, "max_tokens": 16000, "system": GRADER,
        "output_config": {"effort": EFFORT},
        "messages": [{"role": "user", "content": _prompt(r, text)}]}} for r in rows]  # fmt: skip
    b = _client().messages.batches.create(requests=reqs)
    (AUDIT / "batch.json").write_text(json.dumps({"id": b.id, "n": len(reqs)}))
    print(f"batch {b.id}: {len(reqs)} requests")


def _wilson(k: int, n: int) -> str:
    if not n:
        return "n/a"
    p, z = k / n, 1.96
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return f"{100 * p:.0f}% ({100 * (c - h):.0f} – {100 * (c + h):.0f}%)"


def collect() -> None:
    client = _client()
    bid = json.loads((AUDIT / "batch.json").read_text())["id"]
    if client.messages.batches.retrieve(bid).processing_status != "ended":
        sys.exit(f"batch {bid} not ended yet")
    rows = {r["id"]: r for r in map(json.loads, (AUDIT / "items.jsonl").open(encoding="utf-8"))}
    dec, tin, tout = json.JSONDecoder(), 0, 0
    with (AUDIT / "grades.jsonl").open("w", encoding="utf-8") as f:
        for res in client.messages.batches.results(bid):
            g = None
            if res.result.type == "succeeded":
                m = res.result.message
                tin, tout = tin + m.usage.input_tokens, tout + m.usage.output_tokens
                t = "".join(x.text for x in m.content if x.type == "text")
                try:
                    g = dec.raw_decode(t, t.index("{"))[0]
                except (ValueError, json.JSONDecodeError):
                    g = None
            rows[res.custom_id]["grade"] = g
            f.write(json.dumps(rows[res.custom_id], ensure_ascii=False) + "\n")
    usd = (tin * USD_IN + tout * USD_OUT) / 1e6
    summary = {"batch": bid, "tokens_in": tin, "tokens_out": tout, "usd": round(usd, 2)}
    for w in dict.fromkeys(r["writer"] for r in rows.values()):
        for s in N:
            gs = [r["grade"] for r in rows.values()
                  if r["writer"] == w and r["status"] == s and r.get("grade")]  # fmt: skip
            good = sum(bool(g.get("good")) for g in gs)
            heb = sum(g.get("hebrew", 0) for g in gs) / max(1, len(gs))
            summary[f"{w}/{s}"] = {"n": len(gs), "good": good, "hebrew": round(heb, 2)}
            print(f"{w:11} {s:10} good {_wilson(good, len(gs))}  hebrew {heb:.2f}  n={len(gs)}")
    (AUDIT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"${usd:.2f} ({tin:,} in, {tout:,} out)")


if __name__ == "__main__":
    cmds = {"sample": sample, "sample_gepa": sample_gepa, "submit": submit, "collect": collect}
    cmds[sys.argv[1]]()
