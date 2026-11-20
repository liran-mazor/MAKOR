# BGE-M3 dense embeddings for the search test (Q10, D39): every page, with and without its
# context line, plus the dev questions. fp16 on a Kaggle T4, max 8192 tokens, normalized vectors.
import glob
import json
import subprocess
import sys
import time

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "sentence-transformers"], check=True)
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

src = glob.glob("/kaggle/input/**/corpus.jsonl", recursive=True)[0]
rows = [json.loads(l) for l in open(src, encoding="utf-8")]
qs = [json.loads(l) for l in open(src.replace("corpus.jsonl", "questions.jsonl"), encoding="utf-8")]
print(len(rows), "pages", len(qs), "questions", torch.cuda.device_count(), "gpus", flush=True)

m = SentenceTransformer("BAAI/bge-m3", device="cuda", model_kwargs={"torch_dtype": torch.float16})
m.max_seq_length = 8192


def enc(texts):
    order = np.argsort([-len(t) for t in texts])  # longest first, so batches are even
    vecs = m.encode(
        [texts[i] for i in order],
        batch_size=4,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    out = np.empty_like(vecs)
    out[order] = vecs
    return out.astype(np.float16)


t0 = time.time()
np.save("/kaggle/working/q.npy", enc([q["question"] for q in qs]))
np.save("/kaggle/working/pages.npy", enc([r["text"] for r in rows]))
print("plain done", round(time.time() - t0), flush=True)
np.save("/kaggle/working/pages_ctx.npy", enc([r["ctx"] + "\n" + r["text"] for r in rows]))
json.dump([r["page_id"] for r in rows], open("/kaggle/working/ids.json", "w"))
print("all done", round(time.time() - t0), flush=True)
