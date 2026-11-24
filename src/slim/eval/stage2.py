"""D65 step 7: does the fine-tuned embedder let the LoRA 4B reranker read 20 pages instead of 50?

On the 504 held-out questions, three candidate lists go to the same reranker:
- base50: today's hybrid+ctx top 50 (BGE-M3 + BM25), the D52 setup (recall@10 0.850);
- <run>-hybrid20: the fine-tuned embedder + BM25 (RRF), top 20;
- <run>-alone20: the fine-tuned embedder alone, top 20.
The reranker scores each page on its own, so the union of the lists is scored once
(runs/modal_jobs/eval_4b.py) and each list is re-sorted by those scores.

    uv run python -m slim.eval.stage2 cands ft-b      # -> data/processed/stage2/ft-b/cands.jsonl
    uvx modal run runs/modal_jobs/eval_4b.py --cands .../cands.jsonl \
        --adapter 20261120-1412-2568b7b/frac1.0 --out .../scores.json
    uv run python -m slim.eval.stage2 report ft-b
"""

import json
import sys

from slim.data.rerank_train_data import _search_text
from slim.eval.embed_compare import corpus_pages, dense, held_questions, recall, vectors
from slim.eval.search_test import PROC, bm25_rank, bootstrap, rrf

DIR = PROC / "stage2"
TRAIN = PROC / "train_search"


def _lists(run: str) -> tuple[list[dict], dict[str, dict]]:
    qs = held_questions()
    ids, P, Q = vectors(PROC / "search_test" / "embed_out" / run / "held", qs)
    alone = dense(ids, P, Q, qs)
    bm25 = bm25_rank(corpus_pages(TRAIN / "kaggle" / "corpus.jsonl"), qs, 100)
    hybrid = rrf(bm25, alone, k=100)
    base = json.loads((TRAIN / "hybrid+ctx.json").read_text(encoding="utf-8"))
    lists = {
        "base50": {q["id"]: base[q["id"]][:50] for q in qs},
        f"{run}-hybrid20": {q["id"]: hybrid[q["id"]][:20] for q in qs},
        f"{run}-alone20": {q["id"]: alone[q["id"]][:20] for q in qs},
    }
    return qs, lists


def cands(run: str) -> None:
    qs, lists = _lists(run)
    pages = _search_text()  # the text D52 trained and scored on (its modal/pages.json is a subset)
    out = DIR / run
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    with (out / "cands.jsonl").open("w", encoding="utf-8") as f:
        for q in qs:
            union = list(dict.fromkeys(p for lst in lists.values() for p in lst[q["id"]]))
            n += len(union)
            row = {"qid": q["id"], "question": q["question"]}
            f.write(json.dumps(row | {"cands": [[p, pages[p]] for p in union]}, ensure_ascii=False))
            f.write("\n")
    for name, lst in lists.items():
        print(name, "before reranking", recall(lst, qs))
    print(f"{out / 'cands.jsonl'}: {len(qs)} questions, {n} pairs to score")


def report(run: str) -> None:
    qs, lists = _lists(run)
    s = {qid: dict(v) for qid, v in json.loads((DIR / run / "scores.json").read_text()).items()}
    rer = {
        name: {qid: sorted(lst[qid], key=lambda p: -s[qid][p]) for qid in lst}
        for name, lst in lists.items()
    }
    res = {}
    for name, r in rer.items():
        res[name] = {"before": recall(lists[name], qs), "after": recall(r, qs)}
        if name != "base50":
            d, ci = bootstrap(rer["base50"], r, qs, 10)
            res[name]["d_r@10_vs_base50"], res[name]["ci95"] = d, list(ci)
        print(name, json.dumps(res[name]))
    (DIR / run / "results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


GRID_RUNS = ("ft-b", "ft-b.14", "ft-b.15")  # the pre-declared embedder (run b), 3 seeds
GRID_K = (20, 50)


def _grid_lists() -> tuple[list[dict], dict[str, dict]]:
    """D65 2x2 at equal depth: base and fine-tuned hybrid lists, each cut at 20 and 50 pages."""
    qs = held_questions()
    base = json.loads((TRAIN / "hybrid+ctx.json").read_text(encoding="utf-8"))
    bm25 = bm25_rank(corpus_pages(TRAIN / "kaggle" / "corpus.jsonl"), qs, 100)
    full = {"base": {q["id"]: base[q["id"]] for q in qs}}
    for run in GRID_RUNS:
        ids, P, Q = vectors(PROC / "search_test" / "embed_out" / run / "held", qs)
        full[run] = rrf(bm25, dense(ids, P, Q, qs), k=100)
    lists = {
        f"{n}@{k}": {q["id"]: r[q["id"]][:k] for q in qs} for n, r in full.items() for k in GRID_K
    }
    return qs, lists


def grid_cands() -> None:
    qs, lists = _grid_lists()
    pages = _search_text()
    out = DIR / "grid"
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    with (out / "cands.jsonl").open("w", encoding="utf-8") as f:
        for q in qs:
            union = list(dict.fromkeys(p for lst in lists.values() for p in lst[q["id"]]))
            n += len(union)
            row = {"qid": q["id"], "question": q["question"]}
            f.write(json.dumps(row | {"cands": [[p, pages[p]] for p in union]}, ensure_ascii=False))
            f.write("\n")
    for name, lst in lists.items():
        print(name, "before reranking", recall(lst, qs))
    print(f"{out / 'cands.jsonl'}: {len(qs)} questions, {n} pairs to score")


def grid_report(reranker: str) -> None:
    """reranker: a scores file in stage2/grid/, e.g. base (LoRA scale 0) or s0 (D52 adapter)."""
    qs, lists = _grid_lists()
    raw = json.loads((DIR / "grid" / f"scores-{reranker}.json").read_text(encoding="utf-8"))
    s = {qid: dict(v) for qid, v in raw.items()}
    rer = {
        n: {qid: sorted(lst[qid], key=lambda p: -s[qid][p]) for qid in lst}
        for n, lst in lists.items()
    }
    res = {}
    for name, r in rer.items():
        res[name] = {"before": recall(lists[name], qs), "after": recall(r, qs)}
        k = name.split("@")[1]
        if not name.startswith("base"):
            d, ci = bootstrap(rer[f"base@{k}"], r, qs, 10)
            res[name][f"d_r@10_vs_base@{k}"], res[name]["ci95"] = d, list(ci)
        print(reranker, name, json.dumps(res[name]))
    path = DIR / "grid" / f"results-{reranker}.json"
    path.write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    cmds = {"cands": cands, "report": report, "grid_cands": grid_cands, "grid_report": grid_report}
    cmds[sys.argv[1]](*sys.argv[2:])
