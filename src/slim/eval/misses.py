"""Out-of-fold misses of the D52 reranker (D65 step 9): 3 folds of the 15 training reports.

Each fold model trains on the other two folds' questions and ranks this fold's questions on their
hybrid+ctx top 50 (runs/runpod/rerank_folds.sh). A question is a miss when not every gold page
is in the reranked top 10. Folds split by company so no report's pages are on both sides; each
fold mixes the three sectors. Held-out reports are never used here.

    uv run python -m slim.eval.misses report RUN_DIR   # RUN_DIR holds f1/ f2/ f3/ rankings
"""

import json
import sys
from collections import Counter
from pathlib import Path

from slim.eval.search_test import PROC

FOLDS = {
    "f1": ["phoenix", "clal", "leumi", "discount", "altshuler"],
    "f2": ["migdal", "harelinvest", "poalim", "isracard", "ibi"],
    "f3": ["menoraholdings", "libra", "mizrahi", "morinvest", "tase"],
}
K = 10


def company(qid_or_filing: str) -> str:
    return qid_or_filing.split("_", 1)[0]


def fold_of(qid: str) -> str:
    c = company(qid)
    return next(f for f, cs in FOLDS.items() if c in cs)


def report(run_dir: str) -> None:
    d = Path(run_dir)
    qs = {
        q["id"]: q
        for q in map(json.loads, (PROC / "rerank_train_v2.jsonl").open(encoding="utf-8"))
        if not q["held_out"]
    }
    rows = []
    for f in FOLDS:
        ranked = json.loads((d / f / "frac1.0-scale1.0.json").read_text("utf-8"))
        for qid, pids in ranked.items():
            assert fold_of(qid) == f, f"{qid} ranked by the wrong fold"
            gold = qs[qid]["positives"]
            got = sum(p in pids[:K] for p in gold) / len(gold)
            rows.append({"id": qid, "fold": f, "two_page": qs[qid]["two_page"],
                         "recall": got, "rank_of_gold": [pids.index(p) + 1 if p in pids else None
                                                         for p in gold]})  # fmt: skip
    assert len(rows) == len(qs), f"{len(rows)} ranked of {len(qs)} training questions"
    miss = [r for r in rows if r["recall"] < 1]
    (d / "misses.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in miss), encoding="utf-8"
    )
    by = Counter((r["fold"], r["two_page"]) for r in miss)
    tot = Counter((r["fold"], r["two_page"]) for r in rows)
    summ = {
        "questions": len(rows),
        "recall@10": sum(r["recall"] for r in rows) / len(rows),
        "misses": len(miss),
        "by_fold_two_page": {
            f"{f}/{'two' if t else 'one'}": f"{by[f, t]}/{tot[f, t]}" for f, t in sorted(tot)
        },  # fmt: skip
    }
    (d / "misses_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    {"report": report}[sys.argv[1]](*sys.argv[2:])
