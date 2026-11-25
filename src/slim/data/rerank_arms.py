"""D65 step 9: targeted vs random reranker training data, made ready for the 0.6B runs.

Each arm (rerank_train_<arm>.jsonl from slim.data.rerank_targeted) is cut to the same size,
gets hybrid+ctx candidates exactly as the D52 questions did (BM25 + untuned BGE-M3, RRF, top
50 within its own report), and is packed for runs/runpod/rerank_arms.sh, which scores the
candidates with the untuned 4B (the D52 teacher) and builds hard negatives by the D52 rule.

    uv run python -m slim.data.rerank_arms pack     # -> data/processed/rerank_arms/
"""

import json
import random
import sys

import numpy as np

from slim.data.rerank_questions import _norm
from slim.data.rerank_train_data import HELD_OUT, SEARCH, _search_text
from slim.eval.search_test import PROC, bm25_rank, rrf

ARMS = ("targeted", "random")
OUT = PROC / "rerank_arms"
N = 50


def load() -> dict[str, list[dict]]:
    arms = {a: [json.loads(x) for x in (PROC / f"rerank_train_{a}.jsonl").open(encoding="utf-8")]
            for a in ARMS}  # fmt: skip
    size = min(map(len, arms.values()))
    for a, qs in arms.items():
        if len(qs) > size:
            arms[a] = sorted(random.Random(0).sample(qs, size), key=lambda q: q["id"])
        assert not any(q["filing"].split("_")[0] in HELD_OUT for q in arms[a])
    return arms


def encode(texts: list[str]) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    m = SentenceTransformer("BAAI/bge-m3", device="cpu")
    return m.encode(texts, batch_size=16, normalize_embeddings=True, show_progress_bar=True)


def pack() -> None:
    arms = load()
    qs = [q for a in ARMS for q in arms[a]]
    text = _search_text()
    pages: dict[str, list] = {}
    for pid, t in text.items():
        pages.setdefault(pid.rsplit("_p", 1)[0], []).append((pid, t))
    sparse = bm25_rank(pages, qs, 100)
    d = SEARCH / "bgem3"
    ids = json.loads((d / "ids.json").read_text())
    P = np.load(d / "pages_ctx.npy").astype(np.float32)
    # same encoder as the D52 questions' vectors (Kaggle, fp16); check on a few of those first
    old = [json.loads(x) for x in (PROC / "rerank_train_v2.jsonl").open(encoding="utf-8")][:8]
    agree = (encode([q["question"] for q in old]) * np.load(d / "q.npy")[:8]).sum(1)
    print("cosine to the D52 question vectors:", agree.round(4))
    assert agree.min() > 0.99
    Q = encode([q["question"] for q in qs]).astype(np.float32)
    by_filing: dict[str, list[int]] = {}
    for i, pid in enumerate(ids):
        by_filing.setdefault(pid.rsplit("_p", 1)[0], []).append(i)
    dense = {}
    for qi, q in enumerate(qs):
        c = by_filing[q["filing"]]
        dense[q["id"]] = [ids[c[j]] for j in np.argsort(-(P[c] @ Q[qi]))[:100]]
    ranked = rrf(sparse, dense, k=N)
    OUT.mkdir(parents=True, exist_ok=True)
    need = set()
    for a in ARMS:
        with (OUT / f"{a}.jsonl").open("w", encoding="utf-8") as f:
            for q in arms[a]:
                cands = list(dict.fromkeys(ranked[q["id"]][:N] + q["positives"]))
                need |= set(cands)
                gold = [_norm(v) for v in q["values"]]
                clean = [p for p in cands if not any(g in _norm(text[p]) for g in gold)]
                row = q | {"top": ranked[q["id"]][:N], "cands": cands, "clean": clean}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        pos = [(q, p) for q in arms[a] for p in q["positives"]]
        hit = sum(p in ranked[q["id"]][:N] for q, p in pos) / len(pos)
        print(f"{a}: {len(arms[a])} questions, positives in top {N}: {hit:.3f}")
    (OUT / "pages.json").write_text(
        json.dumps({p: text[p] for p in sorted(need)}, ensure_ascii=False), encoding="utf-8"
    )
    print(f"{OUT}: {len(need)} pages")


if __name__ == "__main__":
    {"pack": pack}[sys.argv[1]](*sys.argv[2:])
