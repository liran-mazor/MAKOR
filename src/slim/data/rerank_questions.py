"""Training questions for the reranker fine-tune (D50), written from known pages.

Source pages: table and chart pages of the slice filings, never a dev gold page. Each page
gets two Hebrew questions whose answer is printed on it, so the page is the positive label.
Questions are written by Claude Haiku subagents on the subscription (Q15), from prompt files
this module exports; `collect` checks each answer is printed on its page, adds BM25 hard
negatives from the same filing (dropping any page that prints the answer), and assigns
3 folds by filing so the dev score is measured on filings the reranker never trained on.

    uv run python -m slim.data.rerank_questions export DIR   # prompt files, 24 pages each
    uv run python -m slim.data.rerank_questions collect DIR  # -> data/processed/rerank_train.jsonl
"""

import csv
import json
import random
import re
import sys
from pathlib import Path

from slim.eval.search_test import PROC, bm25_rank, dev_questions, load_pages

PER_FILING = 40
PER_FILE = 24
N_NEG = 15
OUT = PROC / "rerank_train.jsonl"

GUIDE = """\
You write training questions for a search engine over Hebrew financial reports
(TASE filings).

Below are numbered report pages. For EACH page write exactly two questions in Hebrew that an analyst
could ask about this report, whose answer is ONE number printed on that page.

Rules:
- The answer must be printed on that page exactly. Copy it as printed
  (digits, commas, minus sign or brackets).
- Name the item, the period or date, and when it matters the segment
  or the consolidated/company-only view, so the question has one right answer in the whole report.
- Question 1 uses the page's own wording. Question 2 asks the same kind of thing in other words,
  as a person would ask it (synonyms, different word order), without copying the row label.
- Never mention page numbers, table numbers or "this page".
  Do not ask about the company name or report date.
- Skip a page only if it prints no numbers (write nothing for it).

Output: JSON lines only, one object per question, nothing else:
{"page": "<page id>", "question": "<Hebrew question>", "answer": "<value as printed>"}
"""


def source_pages() -> dict[str, list[str]]:
    """filing stem -> sampled page_ids (table/chart, not dev gold, with real text)."""
    gold = {g for q in dev_questions() for g in q["gold"]}
    by_filing: dict[str, list[str]] = {}
    for r in csv.DictReader((PROC / "page_labels.csv").open(encoding="utf-8")):
        if r["kind"] not in ("table", "chart") or r["page_id"] in gold:
            continue
        by_filing.setdefault(r["file"].removesuffix(".pdf"), []).append(r["page_id"])
    rng = random.Random(0)
    return {f: sorted(rng.sample(ids, min(PER_FILING, len(ids)))) for f, ids in by_filing.items()}


def export(out_dir: str) -> None:
    pages = {pid: t for v in load_pages(True).values() for pid, t in v}
    ids = [pid for v in source_pages().values() for pid in v]
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    for n, i in enumerate(range(0, len(ids), PER_FILE)):
        body = "\n\n".join(f"=== page id: {pid} ===\n{pages[pid]}" for pid in ids[i : i + PER_FILE])
        (d / f"b{n:02d}.md").write_text(GUIDE + "\n\n" + body, encoding="utf-8")
    print(f"{len(ids)} pages -> {n + 1} prompt files in {d}")


def _norm(s: str) -> str:
    return re.sub(r"[,\s()\-−–]", "", s)


def collect(out_dir: str) -> None:
    pages = load_pages(True)
    text = {pid: t for v in pages.values() for pid, t in v}
    filings = sorted(pages)
    fold = {f: i % 3 for i, f in enumerate(filings)}
    rows, bad = [], 0
    for f in sorted(Path(out_dir).glob("b*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            pid, ans = r.get("page", ""), str(r.get("answer", "")).strip()
            if pid not in text or not ans or _norm(ans) not in _norm(text[pid]):
                bad += 1
                continue
            rows.append(
                {"id": f"r{len(rows)}", "page": pid, "question": r["question"], "answer": ans}
            )
    qs = [
        {"id": r["id"], "filing": r["page"].rsplit("_p", 1)[0], "question": r["question"]}
        for r in rows
    ]
    ranked = bm25_rank(pages, qs, N_NEG * 3)
    with OUT.open("w", encoding="utf-8") as out:
        for r, q in zip(rows, qs, strict=True):
            negs = [
                p
                for p in ranked[r["id"]]
                if p != r["page"] and _norm(r["answer"]) not in _norm(text[p])
            ]
            r |= {"filing": q["filing"], "fold": fold[q["filing"]], "negatives": negs[:N_NEG]}
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} questions kept, {bad} dropped (answer not on page) -> {OUT}")


if __name__ == "__main__":
    {"export": export, "collect": collect}[sys.argv[1]](*sys.argv[2:])
