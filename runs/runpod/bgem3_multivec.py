# BGE-M3's three retrieval modes on the dev pages (D65 extension check): dense, sparse
# (lexical weights) and multi-vector (ColBERT), plus the model card's weighted sum
# (0.4 dense + 0.2 sparse + 0.4 multi-vector). Pages are encoded one filing at a time and
# each question ranks only its own filing's pages, as in slim.eval.embed_compare.dense.
# In: corpus.jsonl (page_id, ctx, text) and dev_qs.json ([{question, filing}], dev order).
# Out: OUT/bgem3-mv/dev_rankings.json {mode: [[page_id x100] per question]}, stats.json.
# Run: python bgem3_multivec.py CORPUS DEV_QS OUT
import json
import os
import sys
import time

import torch
from FlagEmbedding import BGEM3FlagModel

corpus, dev_qs, out = sys.argv[1:4]
rows = [json.loads(x) for x in open(corpus, encoding="utf-8")]
qs = json.load(open(dev_qs, encoding="utf-8"))
m = BGEM3FlagModel("BAAI/bge-m3", use_fp16=True, devices=["cuda:0"])
enc = dict(return_dense=True, return_sparse=True, return_colbert_vecs=True)
Q = m.encode([q["question"] for q in qs], batch_size=32, max_length=512, **enc)

modes = ("dense", "sparse", "multivec", "m3_all")
rank = {k: [None] * len(qs) for k in modes}
t0, n = time.time(), 0
for filing in sorted({q["filing"] for q in qs}):
    page = [r for r in rows if r["page_id"].rsplit("_p", 1)[0] == filing]
    P = m.encode([r["ctx"] + "\n" + r["text"] for r in page], batch_size=8, max_length=8192, **enc)
    n += len(page)
    for qi, q in enumerate(qs):
        if q["filing"] != filing:
            continue
        s = {
            "dense": torch.tensor(P["dense_vecs"] @ Q["dense_vecs"][qi]).float(),
            "sparse": torch.tensor(
                [m.compute_lexical_matching_score(Q["lexical_weights"][qi], w)
                 for w in P["lexical_weights"]]
            ).float(),
            "multivec": torch.tensor(
                [float(m.colbert_score(Q["colbert_vecs"][qi], v)) for v in P["colbert_vecs"]]
            ),
        }  # fmt: skip
        s["m3_all"] = 0.4 * s["dense"] + 0.2 * s["sparse"] + 0.4 * s["multivec"]
        for k in modes:
            rank[k][qi] = [page[j]["page_id"] for j in torch.argsort(-s[k])[:100].tolist()]
    print(filing, len(page), "pages", round(time.time() - t0), "s", flush=True)

assert all(r is not None for k in modes for r in rank[k]), "a question's filing had no pages"
os.makedirs(f"{out}/bgem3-mv", exist_ok=True)
json.dump(rank, open(f"{out}/bgem3-mv/dev_rankings.json", "w"))
stats = {"repo": "BAAI/bge-m3", "pages": n, "sec_per_page": round((time.time() - t0) / n, 4)}
json.dump(stats, open(f"{out}/bgem3-mv/stats.json", "w"), indent=1)
print("done", stats, flush=True)
