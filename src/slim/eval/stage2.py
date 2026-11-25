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


def grid_from_ranked(tag: str) -> None:
    """0.6B reranker check (runs/runpod/rerank_06b.sh): rankings -> scores files -> 2x2 report,
    then each trained-embedder top 20 reranked vs that embedder alone (no reranker)."""
    runs = TRAIN / "runs"
    files = {f"06b.s{s}": runs / f"{tag}-s{s}" / "frac1.0-scale1.0.json" for s in (0, 1, 2)}
    files["06b-base"] = runs / f"{tag}-s0" / "frac1.0-base.json"
    for name, f in files.items():
        ranked = json.loads(f.read_text(encoding="utf-8"))  # pointwise: score = -position
        sc = {qid: [[p, -i] for i, p in enumerate(v)] for qid, v in ranked.items()}
        (DIR / "grid" / f"scores-{name}.json").write_text(json.dumps(sc), encoding="utf-8")
        grid_report(name)
    qs, lists = _grid_lists()
    for run in GRID_RUNS:
        alone = _lists(run)[1][f"{run}-alone20"]
        for name in files:
            raw = json.loads((DIR / "grid" / f"scores-{name}.json").read_text())
            s = {q: dict(v) for q, v in raw.items()}
            r = {q: sorted(lst, key=lambda p: -s[q][p]) for q, lst in lists[f"{run}@20"].items()}
            d, ci = bootstrap(alone, r, qs, 10)
            print(f"{run}@20 + {name} vs {run} alone: r@10 {recall(r, qs)['r@10']} "
                  f"vs {recall(alone, qs)['r@10']}, d {d}, CI {ci}")  # fmt: skip


REF_06B = "20261125-1255-de44580-06b"  # the 0.6B on D52 groups only (grid_from_ranked)


def arms_report(tag: str) -> None:
    """D65 step 9 (runs/runpod/rerank_arms.sh): targeted vs random new training questions.
    Primary: held-out recall@10 on the ft-b top 20, hits averaged over the 3 seeds of each arm
    per question, targeted - random with a paired bootstrap over questions."""
    import numpy as np

    runs = TRAIN / "runs"
    qs, lists = _grid_lists()
    arms = {a: [runs / f"{tag}-{a}-s{s}" for s in (0, 1, 2)] for a in ("targeted", "random")}
    arms["d52-only"] = [runs / f"{REF_06B}-s{s}" for s in (0, 1, 2)]
    ranks = {
        a: [json.loads((d / "frac1.0-scale1.0.json").read_text(encoding="utf-8")) for d in ds]
        for a, ds in arms.items()
    }

    def hits(arm: str, cell: str, sub: list[dict]) -> np.ndarray:
        out = []
        for r in ranks[arm]:  # each ranking orders the whole union; keep this cell's pages
            pos = {q: {p: i for i, p in enumerate(v)} for q, v in r.items()}
            top = {q["id"]: sorted(lists[cell][q["id"]], key=lambda p: pos[q["id"]][p])[:10]
                   for q in sub}  # fmt: skip
            out.append([sum(g in top[q["id"]] for g in q["gold"]) for q in sub])
        return np.mean(out, axis=0)

    def compare(a: str, b: str, cell: str, sub: list[dict]) -> str:
        ha, hb, ng = hits(a, cell, sub), hits(b, cell, sub), np.array([len(q["gold"]) for q in sub])
        idx = np.random.default_rng(0).integers(0, len(sub), (10000, len(sub)))
        d = (ha[idx].sum(1) - hb[idx].sum(1)) / ng[idx].sum(1)
        lo, hi = np.percentile(d, [2.5, 97.5])
        res[f"{cell}/{a}-{b}" + ("/two-page" if len(sub) < len(qs) else "")] = {
            a: ha.sum() / ng.sum(), b: hb.sum() / ng.sum(), "d": (ha.sum() - hb.sum()) / ng.sum(),
            "ci95": [lo, hi]}  # fmt: skip
        return (f"{a} {ha.sum() / ng.sum():.3f} vs {b} {hb.sum() / ng.sum():.3f}: "
                f"d {(ha.sum() - hb.sum()) / ng.sum():+.3f}, CI {lo:+.3f} - {hi:+.3f}")  # fmt: skip

    res: dict[str, dict] = {}
    two = [q for q in qs if len(q["gold"]) == 2]
    print("PRIMARY ft-b@20:", compare("targeted", "random", "ft-b@20", qs))
    print("two-page ft-b@20:", compare("targeted", "random", "ft-b@20", two))
    for a in ("targeted", "random"):
        print("vs reference ft-b@20:", compare(a, "d52-only", "ft-b@20", qs))
    for cell in ("ft-b@50", "base@20", "base@50", "ft-b.14@20", "ft-b.15@20"):
        print(f"{cell}:", compare("targeted", "random", cell, qs))
    (DIR / "arms").mkdir(exist_ok=True)
    (DIR / "arms" / f"{tag}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


def curve_report() -> None:
    """D65 step 10 (runs/runpod/embed_curve.sh): run b trained on 25/50/100% of the questions.
    Primary: held-out recall@20 of the embedder alone, hits averaged over seeds 13/14/15 per
    question, 100% - 50% with a paired bootstrap over questions."""
    import numpy as np

    qs = held_questions()
    eo = PROC / "search_test" / "embed_out"
    corpus = corpus_pages(TRAIN / "kaggle" / "corpus.jsonl")
    bm25 = bm25_rank(corpus, qs, 100)
    fr = {f: [f"ft-b{s}{x}" for x in ("", ".14", ".15")] for f, s in
          (("25%", "-f25"), ("50%", "-f50"), ("100%", ""))}  # fmt: skip
    alone = {f: [dense(*vectors(eo / r / "held", qs), qs) for r in rs] for f, rs in fr.items()}
    hyb = {f: [rrf(bm25, r, k=100) for r in rr] for f, rr in alone.items()}

    def hits(rs: list[dict], k: int, sub: list[dict]) -> np.ndarray:
        return np.mean([[sum(g in r[q["id"]][:k] for g in q["gold"]) for q in sub] for r in rs], 0)

    res: dict[str, dict] = {}

    def compare(a: str, b: str, k: int, sub: list[dict], kind: str = "alone") -> str:
        src = alone if kind == "alone" else hyb
        ha, hb = hits(src[a], k, sub), hits(src[b], k, sub)
        ng = np.array([len(q["gold"]) for q in sub])
        idx = np.random.default_rng(0).integers(0, len(sub), (10000, len(sub)))
        d = (ha[idx].sum(1) - hb[idx].sum(1)) / ng[idx].sum(1)
        lo, hi = np.percentile(d, [2.5, 97.5])
        key = f"{kind}/r@{k}/{a}-{b}" + ("/two-page" if len(sub) < len(qs) else "")
        res[key] = {a: ha.sum() / ng.sum(), b: hb.sum() / ng.sum(),
                    "d": (ha.sum() - hb.sum()) / ng.sum(), "ci95": [lo, hi]}  # fmt: skip
        return (f"{a} {ha.sum() / ng.sum():.3f} vs {b} {hb.sum() / ng.sum():.3f}: "
                f"d {(ha.sum() - hb.sum()) / ng.sum():+.3f}, CI {lo:+.3f} - {hi:+.3f}")  # fmt: skip

    two = [q for q in qs if len(q["gold"]) == 2]
    print("PRIMARY alone r@20:", compare("100%", "50%", 20, qs))
    print("alone r@20:", compare("50%", "25%", 20, qs))
    for k in (10, 20):
        print(f"alone r@{k} two-page:", compare("100%", "50%", k, two))
    print("alone r@10:", compare("100%", "50%", 10, qs), "|", compare("50%", "25%", 10, qs))
    print("hybrid r@10:", compare("100%", "50%", 10, qs, "hybrid"), "|",
          compare("50%", "25%", 10, qs, "hybrid"))  # fmt: skip
    (DIR / "curve.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    cmds = {"cands": cands, "report": report, "grid_cands": grid_cands, "grid_report": grid_report}
    cmds["grid_from_ranked"] = grid_from_ranked
    cmds["arms_report"] = arms_report
    cmds["curve_report"] = curve_report
    cmds[sys.argv[1]](*sys.argv[2:])
