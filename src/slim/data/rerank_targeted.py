"""New reranker training questions for D65 step 9: targeted at the out-of-fold misses vs random.

Both arms run the D52 writing pipeline (rerank_train_data: Haiku writer, code checks, Haiku
round trip) and differ only in the seed questions the writer is shown:
  targeted  the 283 training questions whose fold model (slim.eval.misses) ranked a gold page
            11-50 (pages outside the top 50 are a first-stage miss the reranker cannot fix)
  random    283 training questions drawn at random (seed 0, misses included) with the same
            one-page / two-page mix as the targeted seeds, so the arms differ in being
            misses, not in question type
Each writer file shows 4 seeds from one report, their gold pages and 6 other table pages of the
same report, and asks for 2 new questions per seed of the same kind, on a different figure
pair. Only training reports are used; held-out reports are never shown.

    uv run python -m slim.data.rerank_targeted write RUN_DIR OUT_DIR   # OUT_DIR/{targeted,random}
    uv run python -m slim.data.rerank_train_data check OUT_DIR/ARM     # then the Haiku checkers
    uv run python -m slim.data.rerank_targeted collect OUT_DIR         # -> rerank_train_<arm>.jsonl
"""

import csv
import json
import random
import sys
from pathlib import Path

from slim.data.rerank_questions import _norm
from slim.data.rerank_train_data import (
    HELD_OUT,
    LABELS,
    OUT,
    _pages_block,
    _written,
    page_text,
)
from slim.eval.search_test import PROC

SEEDS_PER_FILE, OTHERS = 4, 6

WRITER = """\
You write training questions for a search engine over Hebrew financial reports (TASE filings).
Below are numbered pages of ONE annual report for 2024, then example questions about it. For
EACH example write TWO new questions, in Hebrew, of the same kind: the same kind of figures
paired the same way (for example a detail figure vs a total on a main statement) and the same
arithmetic (ratio, share in percent, difference, sum, growth), but on a DIFFERENT pair of
figures. Each new question combines two figures printed on two different pages below, and at
least one of its two pages is not a page of its example.

Rules:
- Every figure must be printed on its page exactly. Copy it as printed in "values".
- Name the item, the period or date, and the segment or consolidated/company-only view when it
  matters, so each question has one right answer in the whole report.
- Ask as a person would, in your own words: do not copy the row label word for word.
- Never mention page numbers, table numbers, note numbers or "this page".
- If you cannot find a sound new pair for an example, write fewer; never invent a figure.

Output: JSON lines only, one object per question, nothing else:
{"seed": "<example id>", "pages": ["<page id>", "<page id>"],
 "values": ["<figure as printed>", "<figure as printed>"],
 "formula": "<arithmetic on the values, e.g. 1234 / 5678 * 100>", "answer": "<number>",
 "question": "<Hebrew question>"}
"""


def seeds(run_dir: str) -> dict[str, list[dict]]:
    qs = [q for q in map(json.loads, OUT.open(encoding="utf-8")) if not q["held_out"]]
    miss = {
        r["id"]
        for r in map(json.loads, (Path(run_dir) / "misses.jsonl").open(encoding="utf-8"))
        if any(x is not None and x > 10 for x in r["rank_of_gold"])
    }
    targeted = [q for q in qs if q["id"] in miss]
    rng, rand = random.Random(0), []
    for two in (False, True):
        k = sum(q["two_page"] == two for q in targeted)
        rand += rng.sample([q for q in qs if q["two_page"] == two], k)
    return {"targeted": targeted, "random": rand}


def write(run_dir: str, out_dir: str) -> None:
    text = page_text()
    tables: dict[str, list[str]] = {}
    for r in csv.DictReader(LABELS.open(encoding="utf-8")):
        if r["kind"] == "table":
            tables.setdefault(r["file"].removesuffix(".pdf"), []).append(r["page_id"])
    for arm, qs in seeds(run_dir).items():
        d = Path(out_dir) / arm
        d.mkdir(parents=True, exist_ok=True)
        by_filing: dict[str, list[dict]] = {}
        for q in qs:
            by_filing.setdefault(q["filing"], []).append(q)
        n = 0
        for f, group in sorted(by_filing.items()):
            assert f.split("_")[0] not in HELD_OUT
            rng = random.Random(f)
            for i in range(0, len(group), SEEDS_PER_FILE):
                part = group[i : i + SEEDS_PER_FILE]
                gold = sorted({p for q in part for p in q["positives"]})
                pool = [p for p in tables.get(f, []) if p not in gold]
                ids = sorted(gold + rng.sample(pool, min(OTHERS, len(pool))))
                ex = "\n".join(
                    f"{q['id']} (its pages: {', '.join(q['positives'])}): {q['question']}"
                    for q in part
                )
                body = WRITER + "\n\n" + _pages_block(ids, text) + "\n\nExamples:\n" + ex
                (d / f"w-{f}-{i // SEEDS_PER_FILE}.md").write_text(body, "utf-8")
                n += 1
        print(f"{arm}: {len(qs)} seeds, {n} writer files in {d}")


def collect(out_dir: str) -> None:
    """Round-trip-checked questions per arm, minus exact repeats of an existing question."""
    from slim.data.rerank_train_data import _close, _num

    text = page_text()
    seen = {_norm(q["question"]) for q in map(json.loads, OUT.open(encoding="utf-8"))}
    for arm in ("targeted", "random"):
        d = Path(out_dir) / arm
        qs, drop = _written(d, text)
        checked = {}
        for f in d.glob("c-*.jsonl"):
            for line in f.read_text("utf-8").splitlines():
                try:
                    r = json.loads(line)
                    checked[r["id"]] = _num(r["answer"]) if r["answer"] is not None else None
                except (json.JSONDecodeError, KeyError, TypeError):
                    continue
        kept = [
            q
            for q in qs
            if _close(checked.get(q["id"]), _num(q["answer"]))
            and len(set(q["pages"])) > 1
            and _norm(q["question"]) not in seen
        ]
        out = PROC / f"rerank_train_{arm}.jsonl"
        with out.open("w", encoding="utf-8") as o:
            for q in kept:
                filing = q["pages"][0].rsplit("_p", 1)[0]
                o.write(json.dumps({
                    "id": f"{arm}-{q['id']}", "filing": filing, "question": q["question"],
                    "positives": q["pages"], "values": q["values"], "answer": q["answer"],
                    "two_page": True, "held_out": False, "seed": q.get("seed"),
                }, ensure_ascii=False) + "\n")  # fmt: skip
        print(f"{arm}: {len(kept)} kept of {len(qs)} past the code checks (drops {drop}) -> {out}")


if __name__ == "__main__":
    {"write": write, "collect": collect}[sys.argv[1]](*sys.argv[2:])
