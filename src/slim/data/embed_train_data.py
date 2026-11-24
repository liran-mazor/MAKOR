"""Training data for fine-tuning BGE-M3 (D65 steps 1-2), from D52's reranker questions.

Same 2,234 training questions over 15 reports; the 3 held-out reports are never in the pool.
Step 1 builds each question's negative pool: ranks 3-50 of BGE-M3 alone and of the hybrid
(both within the question's own report), minus the gold pages and any page that prints a
gold value (annual reports repeat figures). The pool and its page text are packed in the
format of runs/modal_jobs/mine_4b.py, so the teacher job (step 3) scores it unchanged; the
95% filter and the cut to 15 negatives per gold page run after the teacher has scored.

    uv run python -m slim.data.embed_train_data pool          # -> data/processed/embed_train/
    uv run python -m slim.data.embed_train_data groups DIR    # DIR: the teacher kernel's output
"""

import json
import sys
from pathlib import Path

import numpy as np

from slim.data.rerank_questions import _norm
from slim.data.rerank_train_data import OUT, SEARCH, _search_text
from slim.eval.search_test import PROC

DIR = PROC / "embed_train"


def _dense_top(qs: list[dict], n: int) -> dict[str, list[str]]:
    """BGE-M3 alone (context line on), top-n within each question's report."""
    d = SEARCH / "bgem3"
    ids = json.loads((d / "ids.json").read_text())
    P, Q = (np.load(d / f"{f}.npy").astype(np.float32) for f in ("pages_ctx", "q"))
    all_qs = [json.loads(line) for line in OUT.open(encoding="utf-8")]
    row = {q["id"]: i for i, q in enumerate(all_qs)}  # q.npy follows rerank_train_v2 order
    by_filing: dict[str, list[int]] = {}
    for i, pid in enumerate(ids):
        by_filing.setdefault(pid.rsplit("_p", 1)[0], []).append(i)
    out = {}
    for q in qs:
        c = by_filing[q["filing"]]
        out[q["id"]] = [ids[c[j]] for j in np.argsort(-(P[c] @ Q[row[q["id"]]]))[:n]]
    return out


def pool(n: str = "50") -> None:
    k = int(n)
    qs = [q for q in map(json.loads, OUT.open(encoding="utf-8")) if not q["held_out"]]
    hybrid = json.loads((SEARCH / "hybrid+ctx.json").read_text(encoding="utf-8"))
    dense = _dense_top(qs, k)
    text = _search_text()
    norm = {pid: _norm(t) for pid, t in text.items()}
    DIR.mkdir(exist_ok=True)
    sizes, gold_drops, only_dense = [], 0, 0
    with (DIR / "cands.jsonl").open("w", encoding="utf-8") as f:
        for q in qs:
            pos = q["positives"]
            raw = dict.fromkeys(p for p in dense[q["id"]][2:k] + hybrid[q["id"]][2:k])
            gold = [_norm(v) for v in q["values"]]
            clean = [p for p in raw if p not in pos and not any(g in norm[p] for g in gold)]
            gold_drops += sum(p not in pos for p in raw) - len(clean)
            only_dense += len(set(clean) - set(hybrid[q["id"]][:k]))
            sizes.append(len(clean))
            row = {"qid": q["id"], "question": q["question"], "positives": pos}
            f.write(json.dumps(row | {"cands": pos + clean}, ensure_ascii=False) + "\n")
    used = {
        p
        for line in (DIR / "cands.jsonl").open(encoding="utf-8")
        for p in json.loads(line)["cands"]
    }
    pages = {pid: text[pid] for pid in sorted(used)}
    (DIR / "pages.json").write_text(json.dumps(pages, ensure_ascii=False), encoding="utf-8")
    dense_hits = sum(p in dense[q["id"]][:20] for q in qs for p in q["positives"])
    n_pos = sum(len(q["positives"]) for q in qs)
    print(
        f"{DIR}: {len(qs)} questions, {n_pos} gold pages, {len(pages)} pages; pool per question"
        f" mean {np.mean(sizes):.1f}, min {min(sizes)}; {only_dense} pool pages come only from"
        f" BGE-M3 alone; {gold_drops} dropped for printing a gold value; BGE-M3 alone recall@20"
        f" on training questions {dense_hits / n_pos:.3f}"
    )


def groups(scores_dir: str, most: str = "15", keep: str = "0.95") -> None:
    """Step 2 after the teacher (runs/kaggle/teacher): one group per gold page. Negatives are the
    pool pages whose teacher probability (sigmoid of the logit) is under `keep` x the gold
    page's (positive-aware filter, NV-Retriever), hardest first; all are stored, and training
    takes the first `most` (runs a, b) or re-ranks them by its own model (run c). The question's
    other gold page is never a negative. Each group keeps the teacher logits for [gold, negs...]
    for distillation. Prints the teacher's recall@10 on the pools as a sanity check."""
    rows = [json.loads(line) for line in (DIR / "cands.jsonl").open(encoding="utf-8")]
    scores = {}
    for f in sorted(Path(scores_dir).glob("scores_*.jsonl")):
        for line in f.open(encoding="utf-8"):
            r = json.loads(line)
            scores[r["qid"]] = dict(map(tuple, r["scores"]))
    missing = [r["qid"] for r in rows if r["qid"] not in scores]
    sig = lambda x: 1 / (1 + np.exp(-x))  # noqa: E731
    out, counts, hits, n_pos = [], [], 0, 0
    for r in rows:
        if r["qid"] in missing:
            continue
        s, pos = scores[r["qid"]], r["positives"]
        top10 = sorted(s, key=lambda p: -s[p])[:10]
        hits, n_pos = hits + sum(p in top10 for p in pos), n_pos + len(pos)
        negs = sorted((p for p in r["cands"] if p not in pos), key=lambda p: -s[p])
        for p in pos:
            ok = [n for n in negs if sig(s[n]) < float(keep) * sig(s[p])]
            counts.append(min(len(ok), int(most)))
            if ok:
                row = {"qid": r["qid"], "query": r["question"], "pos": p, "negs": ok}
                out.append(row | {"teacher": [s[p]] + [s[n] for n in ok], "others": pos})
    with (DIR / "groups.jsonl").open("w", encoding="utf-8") as f:
        for row in out:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(
        f"{DIR / 'groups.jsonl'}: {len(out)} groups from {len(rows) - len(missing)} questions"
        f" ({len(missing)} unscored); negatives per gold page mean {np.mean(counts):.1f},"
        f" under 7: {sum(c < 7 for c in counts)}, none: {counts.count(0)}; teacher recall@10 on"
        f" the pools {hits / n_pos:.3f}"
    )


if __name__ == "__main__":
    {"pool": pool, "groups": groups}[sys.argv[1]](*sys.argv[2:])
