# Dicta's Hebrew embedder (dicta-il/neodictabert-bilingual-embed) vs BGE-M3 for the search
# test (D49 follow-up): same pages, same context lines, same dev questions, same output files
# as runs/kaggle/bgem3, so search_test scores it by swapping the vectors in. fp32 on a T4
# (v1 in fp16 gave all-NaN vectors).
import glob
import json
import subprocess
import sys
import time

subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "-U", "sentence-transformers"], check=True
)
import numpy as np
from sentence_transformers import SentenceTransformer

src = glob.glob("/kaggle/input/**/corpus.jsonl", recursive=True)[0]
rows = [json.loads(l) for l in open(src, encoding="utf-8")]
qs = [json.loads(l) for l in open(src.replace("corpus.jsonl", "questions.jsonl"), encoding="utf-8")]
m = SentenceTransformer(
    "dicta-il/neodictabert-bilingual-embed", device="cuda", trust_remote_code=True
)
print(len(rows), "pages", len(qs), "questions, max_seq_length", m.max_seq_length, flush=True)


def enc(texts, query=False):
    order = np.argsort([-len(t) for t in texts])
    f = m.encode_query if query else m.encode_document
    vecs = f(
        [texts[i] for i in order],
        batch_size=2,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    out = np.empty_like(vecs)
    out[order] = vecs
    return out.astype(np.float16)


t0 = time.time()
np.save("/kaggle/working/q.npy", enc([q["question"] for q in qs], query=True))
np.save("/kaggle/working/pages.npy", enc([r["text"] for r in rows]))
np.save("/kaggle/working/pages_ctx.npy", enc([r["ctx"] + "\n" + r["text"] for r in rows]))
json.dump([r["page_id"] for r in rows], open("/kaggle/working/ids.json", "w"))
print("all done", round(time.time() - t0), flush=True)
