"""First-stage embedder comparison (D63): recall@k of off-the-shelf embedders, alone and fused
with BM25 by RRF, on dev (45 questions) and on the 504 held-out training questions (D52).

Vectors come from runs/kaggle/embed (one folder per model, dev/ and held/), BGE-M3 from the
older bgem3 kernels. Every variant uses page text with its context line in front ("+ctx").
recall@k is the share of gold pages in the top k, per filing, as in search_test.score.
The paired bootstrap of recall@20 is against the current first stage (BM25 + BGE-M3, RRF).

    uv run python -m slim.eval.embed_compare dev_corpus DIR  # dev input, off Kaggle
    uv run python -m slim.eval.embed_compare DIR             # DIR = kernel output
"""

import json
import sys
from pathlib import Path

import numpy as np

from slim.eval.search_test import PROC, bm25_rank, bootstrap, dev_questions, load_pages, rrf

KS = (10, 20, 30, 50)
OUT = PROC / "search_test" / "embed_results.json"
BGE_TIME = 0.077  # s/page, BGE-M3 +ctx pass on a Kaggle T4 (slim-bgem3 v1 log: 392 s, 5,116)


def held_questions() -> list[dict]:
    rows = (PROC / "rerank_train_v2.jsonl").open(encoding="utf-8")
    qs = [json.loads(line) for line in rows]
    return [q | {"gold": set(q["positives"])} for q in qs if q["held_out"]]


def corpus_pages(path: Path) -> dict[str, list[tuple[str, str]]]:
    """BM25 pages from the exact corpus the embedders read (filing stem -> [(id, ctx+text)])."""
    pages: dict[str, list] = {}
    for line in path.open(encoding="utf-8"):
        r = json.loads(line)
        pages.setdefault(r["page_id"].rsplit("_p", 1)[0], []).append(
            (r["page_id"], f"{r['ctx']}\n{r['text']}")
        )
    return pages


def dense(ids: list[str], P: np.ndarray, Q: np.ndarray, qs: list[dict]) -> dict:
    by_filing: dict[str, list[int]] = {}
    for i, pid in enumerate(ids):
        by_filing.setdefault(pid.rsplit("_p", 1)[0], []).append(i)
    P, Q = P.astype(np.float32), Q.astype(np.float32)
    out = {}
    for qi, q in enumerate(qs):
        c = by_filing[q["filing"]]
        out[q["id"]] = [ids[c[j]] for j in np.argsort(-(P[c] @ Q[qi]))[:100]]
    return out


def recall(ranked: dict, qs: list[dict]) -> dict:
    n = sum(len(q["gold"]) for q in qs)
    return {
        f"r@{k}": round(sum(g in ranked[q["id"]][:k] for q in qs for g in q["gold"]) / n, 3)
        for k in KS
    }


def vectors(d: Path, qs: list[dict]) -> tuple:
    ids = json.loads((d / "ids.json").read_text())
    Q = np.load(d / "q.npy")
    if (d / "qids.json").exists():  # held-out: kernel kept only these questions, in file order
        qids = json.loads((d / "qids.json").read_text())
        assert qids[0] is None or qids == [q["id"] for q in qs], d
    return ids, np.load(d / "pages_ctx.npy"), Q


def dev_corpus(out_dir: str) -> None:
    """corpus.jsonl + questions.jsonl in the makor-search-corpus form (ctx kept apart, so
    ctx + newline + text is load_pages(True)'s text), for running the kernel off Kaggle."""
    ctx = {
        r["page_id"]: r["context"]
        for r in map(json.loads, (PROC / "context_lines.jsonl").open(encoding="utf-8"))
    }
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    with (d / "corpus.jsonl").open("w", encoding="utf-8") as f:
        for v in load_pages(False).values():
            for pid, text in v:
                row = {"page_id": pid, "text": text, "ctx": ctx[pid]}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (d / "questions.jsonl").open("w", encoding="utf-8") as f:
        for q in dev_questions():
            f.write(json.dumps({"question": q["question"]}, ensure_ascii=False) + "\n")
    print(f"dev corpus in {d}")


def main(kernel_dir: str) -> None:
    splits = {"dev": dev_questions(), "held": held_questions()}
    bm25 = {
        # the dev snapshot from dev_corpus, so pages added to page_labels.csv later don't break it
        "dev": bm25_rank(
            corpus_pages(PROC / "search_test" / "embed_in" / "corpus.jsonl"), splits["dev"], 100
        ),
        "held": bm25_rank(
            corpus_pages(PROC / "train_search" / "kaggle" / "corpus.jsonl"), splits["held"], 100
        ),
    }
    src = {"bge-m3": {"dev": PROC / "search_test" / "bgem3", "held": None}}
    for d in sorted(Path(kernel_dir).iterdir()):
        if (d / "stats.json").exists():
            src[d.name] = {"dev": d / "dev", "held": d / "held"}
    results, base = {}, {}
    for name, dirs in src.items():
        stats = {}
        if name != "bge-m3":
            stats = json.loads((dirs["dev"].parent / "stats.json").read_text())
        for split, qs in splits.items():
            if name == "bge-m3" and split == "held":
                # bgem3-train vectors cover every training page and question
                d = PROC / "train_search" / "bgem3"
                ids = json.loads((d / "ids.json").read_text())
                lines = (PROC / "rerank_train_v2.jsonl").open(encoding="utf-8")
                allq = [json.loads(x) for x in lines]
                keep = [i for i, q in enumerate(allq) if q["held_out"]]
                P, Q = np.load(d / "pages_ctx.npy"), np.load(d / "q.npy")[keep]
            else:
                ids, P, Q = vectors(dirs[split], qs)
            alone = dense(ids, P, Q, qs)
            fused = rrf(bm25[split], alone, k=100)
            if name == "bge-m3":
                base[split] = fused
            row = {"alone": recall(alone, qs), "bm25": recall(fused, qs)}
            for mode in ("alone", "bm25"):
                r = alone if mode == "alone" else fused
                if name != "bge-m3" or mode == "alone":
                    diff, ci = bootstrap(base[split], r, qs, 20)
                    row[mode]["d_r@20_vs_hybrid"], row[mode]["ci95"] = diff, list(ci)
            results.setdefault(name, {"stats": stats})[split] = row
        sec = stats.get("dev_sec_per_page", BGE_TIME)
        results[name]["sec_per_page"] = sec
        print(name, f"{sec} s/page", json.dumps({s: results[name][s] for s in splits}))
    results["bm25"] = {s: {"alone": recall(bm25[s], splits[s])} for s in splits}
    print("bm25", results["bm25"])
    OUT.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(OUT)


SWEEP_KS = (5, 10, 15, 20, 30, 50)


def _sweep(ranked: dict, qs: list[dict]) -> dict:
    """hit@k: a question counts if any gold page is in its top k; recall@k: share of gold pages."""
    n = sum(len(q["gold"]) for q in qs)
    out = {}
    for k in SWEEP_KS:
        top = {q["id"]: set(ranked[q["id"]][:k]) for q in qs}
        out[f"hit@{k}"] = round(sum(bool(q["gold"] & top[q["id"]]) for q in qs) / len(qs), 3)
        out[f"r@{k}"] = round(sum(len(q["gold"] & top[q["id"]]) for q in qs) / n, 3)
    return out


def dev_sweep() -> None:
    """D65 extension check, dev only: every embedder at k = 5..50, alone and fused with BM25,
    with the paired bootstrap of recall@20 against untuned BGE-M3 alone."""
    qs = dev_questions()
    eo = PROC / "search_test" / "embed_out"
    bm25 = bm25_rank(corpus_pages(PROC / "search_test" / "embed_in" / "corpus.jsonl"), qs, 100)
    alone = {"bge-m3": dense(*vectors(PROC / "search_test" / "bgem3", qs), qs)}
    for name in ("ft-b", "ft-b.14", "ft-b.15", "qwen3-emb-4b"):
        if (eo / name / "dev" / "pages_ctx.npy").exists():
            alone[name] = dense(*vectors(eo / name / "dev", qs), qs)
    mv = eo / "bgem3-mv" / "dev_rankings.json"
    if mv.exists():
        for mode, lists in json.loads(mv.read_text()).items():
            alone[f"bge-m3-{mode}"] = {q["id"]: r for q, r in zip(qs, lists, strict=True)}
    res = {"bm25": {"alone": _sweep(bm25, qs)}}
    for name, r in alone.items():
        row = {"alone": _sweep(r, qs), "hybrid": _sweep(rrf(bm25, r, k=100), qs)}
        if name != "bge-m3":
            d, ci = bootstrap(alone["bge-m3"], r, qs, 20)
            row["alone"]["d_r@20_vs_bge-m3"], row["alone"]["ci95"] = d, list(ci)
        res[name] = row
        print(name, json.dumps(row["alone"]), flush=True)
    (PROC / "search_test" / "dev_sweep.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "dev_corpus":
        dev_corpus(*sys.argv[2:])
    elif sys.argv[1] == "dev_sweep":
        dev_sweep()
    else:
        main(*sys.argv[1:])
