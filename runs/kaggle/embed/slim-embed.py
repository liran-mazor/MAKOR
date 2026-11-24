# Off-the-shelf embedders under ~1B vs BGE-M3 as the first stage of page search (D63): same pages and
# context lines as runs/kaggle/bgem3 (+ctx variant only), each model with its model card's
# query prompt. Dev: all pages, 45 questions. Held-out: the 3 held-out 2024 reports (D52)
# and their 504 questions. Out: /kaggle/working/<model>/{dev,held}/{ids.json,q.npy,
# pages_ctx.npy}, plus seconds per page. A model that fails is logged and skipped.
import glob
import json
import os
import subprocess
import sys
import time
import traceback

subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "-U", "sentence-transformers"], check=True
)
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

HELD = ("ayalon_2024_FY", "jerusalem_2024_FY", "meitav_2024_FY")
WEB = "Given a web search query, retrieve relevant passages that answer the query"
# name -> (repo, dtype, max tokens, batch, query prefix, doc prefix); prompts from the cards
MODELS = {
    "e5-large-instruct": (
        "intfloat/multilingual-e5-large-instruct", torch.float16, 512, 16,
        f"Instruct: {WEB}\nQuery: ", "",
    ),
    "qwen3-emb-0.6b": (
        "Qwen/Qwen3-Embedding-0.6B", torch.float16, 8192, 4, f"Instruct: {WEB}\nQuery:", "",
    ),
    "qwen3-emb-4b": (
        "Qwen/Qwen3-Embedding-4B", torch.bfloat16, 8192, 4, f"Instruct: {WEB}\nQuery:", "",
    ),
    # Hebrew-English Dicta model (card: "query: " on queries, nothing on documents); fp32,
    # batch 1: bf16 and fp32 batches of 4 gave non-finite page vectors on the A16, while
    # single pages encode fine on CPU (padding in its custom attention is the likely cause)
    "dicta-bilingual": (
        "dicta-il/neodictabert-bilingual-embed", torch.float32, 4096, 1, "query: ", "",
    ),
    # bf16, never fp16 (card: fp16 gives NaN or silently degraded vectors)
    "embeddinggemma-2": (
        "google/embeddinggemma-2", torch.bfloat16, 8192, 4,
        "task: search result | query: ", "title: none | text: ",
    ),
}  # fmt: skip


IN = os.environ.get("EMB_IN", "/kaggle/input")  # off Kaggle (runs/runpod/embed_dev.sh)
W = os.environ.get("EMB_OUT", "/kaggle/working")
SPLITS = os.environ.get("EMB_SPLITS", "dev,held").split(",")


def load(name):
    src = [p for p in glob.glob(f"{IN}/**/corpus.jsonl", recursive=True) if name in p][0]
    rows = [json.loads(line) for line in open(src, encoding="utf-8")]
    qs = [
        json.loads(line)
        for line in open(os.path.join(os.path.dirname(src), "questions.jsonl"), encoding="utf-8")
    ]
    return rows, qs


dev_rows, dev_qs = load("search")
tr_rows, tr_qs = load("train")
held_rows = [r for r in tr_rows if r["page_id"].rsplit("_p", 1)[0] in HELD]
held_qs = [q for q in tr_qs if q["id"].split("-")[0] in HELD]
print(
    len(dev_rows), len(dev_qs), len(held_rows), len(held_qs), torch.cuda.device_count(), flush=True
)


def run(name, repo, dtype, max_len, batch, qp, dp):
    kw = {"tokenizer_kwargs": {"padding_side": "left"}} if "Qwen" in repo else {}
    if "dicta" in repo:
        kw["trust_remote_code"] = True
    m = SentenceTransformer(repo, device="cuda", model_kwargs={"torch_dtype": dtype}, **kw)
    m.max_seq_length = max_len

    def enc(texts, prefix, bs):
        order = np.argsort([-len(t) for t in texts])  # longest first, so batches are even
        vecs = m.encode(  # noqa: F821 (m is deleted only after the last call)
            [prefix + texts[i] for i in order],
            batch_size=bs,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        out = np.empty_like(vecs)
        out[order] = vecs
        assert np.isfinite(out).all(), f"{name}: non-finite vectors"
        return out.astype(np.float16)

    stats = {"repo": repo, "dtype": str(dtype), "max_seq_length": max_len, "query_prefix": qp}
    for split, rows, qs in (("dev", dev_rows, dev_qs), ("held", held_rows, held_qs)):
        if split not in SPLITS:
            continue
        d = f"{W}/{name}/{split}"
        os.makedirs(d, exist_ok=True)
        np.save(f"{d}/q.npy", enc([q["question"] for q in qs], qp, 32))
        json.dump([q.get("id") for q in qs], open(f"{d}/qids.json", "w"))
        torch.cuda.synchronize()
        t0 = time.time()
        np.save(f"{d}/pages_ctx.npy", enc([r["ctx"] + "\n" + r["text"] for r in rows], dp, batch))
        torch.cuda.synchronize()
        sec = time.time() - t0
        json.dump([r["page_id"] for r in rows], open(f"{d}/ids.json", "w"))
        stats[f"{split}_pages"] = len(rows)
        stats[f"{split}_sec_per_page"] = round(sec / len(rows), 4)
        print(name, split, len(rows), "pages", round(sec), "s", flush=True)
    json.dump(stats, open(f"{W}/{name}/stats.json", "w"), indent=1)
    del m
    torch.cuda.empty_cache()


for name, cfg in MODELS.items():
    if sys.argv[1:] and name not in sys.argv[1:]:  # optional: run only the named models
        continue
    try:
        run(name, *cfg)
    except Exception:
        traceback.print_exc()
        print("FAILED", name, flush=True)
print("all done", flush=True)
