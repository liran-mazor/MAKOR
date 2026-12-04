# Exploratory, added after the sealed look (2026-12-04, Liran): Qwen/Qwen3-Embedding-8B as one more
# untrained dense embedder. Same encoding as the D65 held-out run of this model
# (runs/runpod/industry_open.py: bf16, left padding, card query prompt "query", 8,192 tokens,
# longest pages first, no page prefix) and the same page text as every other system:
#   sealed  data/processed/test/sealed_run/corpus.jsonl "text" (as sealed_search.main_job), the
#           615 questions one at a time -> vectors under data/processed/test/sealed_run/extra/
#   B2 dev  analyst_qs/work_b2/embed_in.json (dev pages + 232 analyst + 115 AI-written queries)
#   B held  analyst_qs/work/embed_in.json (60 analyst + 11 check queries; held-out page vectors
#           are the cached D65 ones in search_test/embed_out/qwen3-emb-8b/held)
# Scoring: uv run python -m slim.eval.qwen3_8b_extra report|wandb
# Run: uvx modal run runs/modal_jobs/qwen3_8b_extra.py [--smoke 1]
import io
import json
import time
from pathlib import Path

import modal

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else Path("/root")
PROC = ROOT / "data/processed"
REPO = "Qwen/Qwen3-Embedding-8B"
NAME = "qwen3-emb-8b"

image = modal.Image.debian_slim(python_version="3.12").uv_pip_install(
    "torch", "transformers==5.23.0", "sentence-transformers>=5.4.1", "accelerate", "numpy"
)
app = modal.App("makor-qwen3-8b-extra")
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
VOLS = {"/root/.cache/huggingface": hf_cache}


def _npy(x) -> bytes:
    import numpy as np

    b = io.BytesIO()
    np.save(b, x.astype(np.float16))
    return b.getvalue()


@app.function(image=image, gpu="L4", timeout=6 * 3600, volumes=VOLS)
def encode(pages: list[str], qsets: dict, smoke: int = 0) -> dict:
    """pages -> page vectors; qsets {name: (texts, batch_size)} -> query vectors (fp16 .npy)."""
    import numpy as np
    import sentence_transformers
    import torch
    import transformers
    from sentence_transformers import SentenceTransformer

    m = SentenceTransformer(
        REPO,
        device="cuda",
        model_kwargs={"dtype": torch.bfloat16},
        tokenizer_kwargs={"padding_side": "left"},
    )
    m.max_seq_length = 8192
    args = {"normalize_embeddings": True, "convert_to_numpy": True}
    order = np.argsort([-len(t) for t in pages])  # longest first, so memory fails early
    out = {
        "_versions": {
            "torch": str(torch.__version__),
            "transformers": str(transformers.__version__),
            "sentence_transformers": str(sentence_transformers.__version__),
            "gpu": torch.cuda.get_device_name(),
        }
    }
    if smoke:  # throughput check: token counts of every page, time on the longest and a sample
        ntok = [
            min(len(x), 8192) for x in m.tokenizer(pages, add_special_tokens=False)["input_ids"]
        ]
        pick = {
            "longest": list(order[:smoke]),
            "sample": list(range(0, len(pages), len(pages) // smoke))[:smoke],
        }
        for k, idx in pick.items():
            torch.cuda.synchronize()
            t0 = time.time()
            m.encode([pages[i] for i in idx], batch_size=2, **args)
            torch.cuda.synchronize()
            out[k] = {"s": round(time.time() - t0, 1), "tokens": int(sum(ntok[i] for i in idx))}
        out["total_tokens"] = int(sum(ntok))
        out["max_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 1)
        return out
    t0 = time.time()
    v = m.encode([pages[i] for i in order], batch_size=2, **args)
    P = np.empty_like(v)
    P[order] = v
    assert np.isfinite(P).all(), "non-finite page vectors"
    out["pages"] = _npy(P)
    out["pages_s"] = round(time.time() - t0, 1)
    for name, (texts, bs) in qsets.items():
        Q = m.encode(texts, prompt_name="query", batch_size=bs, **args)
        assert np.isfinite(Q).all(), name
        out[f"q:{name}"] = _npy(Q)
    print("encoded", len(pages), "pages in", out["pages_s"], "s", flush=True)
    return out


def _jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.open(encoding="utf-8")]


@app.local_entrypoint()
def main(smoke: int = 0):
    import subprocess

    sealed = PROC / "test/sealed_run"
    corpus, qs = _jl(sealed / "corpus.jsonl"), _jl(sealed / "questions.jsonl")
    b2 = json.loads((PROC / "analyst_qs/work_b2/embed_in.json").read_text(encoding="utf-8"))
    held = json.loads((PROC / "analyst_qs/work/embed_in.json").read_text(encoding="utf-8"))
    if smoke:
        res = encode.remote(b2["pages"], {}, smoke=32)
        res_s = encode.remote([r["text"] for r in corpus], {}, smoke=32)
        print(
            json.dumps({"dev": res, "sealed": {k: v for k, v in res_s.items() if k != "_versions"}})
        )
        return
    t0 = time.time()
    h_sealed = encode.spawn(
        [r["text"] for r in corpus], {"sealed": ([q["question"] for q in qs], 1)}
    )
    res = encode.remote(b2["pages"], {"b2": (b2["texts"], 16), "held": (held, 16)})
    res_s = h_sealed.get()
    wall = round(time.time() - t0)
    d = PROC / "analyst_qs/work_b2/vec" / NAME
    d.mkdir(parents=True, exist_ok=True)
    (d / "pages.npy").write_bytes(res["pages"])
    (d / "q.npy").write_bytes(res["q:b2"])
    hd = PROC / "analyst_qs/work_qwen3_8b"
    hd.mkdir(exist_ok=True)
    (hd / "q_held.npy").write_bytes(res["q:held"])
    sd = sealed / "extra" / NAME
    sd.mkdir(parents=True, exist_ok=True)
    (sd / "pages.npy").write_bytes(res_s["pages"])
    (sd / "q.npy").write_bytes(res_s["q:sealed"])
    (sd / "ids.json").write_text(json.dumps([r["page_id"] for r in corpus]))
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout
    meta = {
        "model": REPO,
        "dtype": "bfloat16",
        "max_seq_length": 8192,
        "query_prompt": "query",
        "commit": sha.strip(),
        "date": time.strftime("%Y-%m-%d %H:%M"),
        "gpu": "Modal L4 x2",
        "versions": res["_versions"],
        "pages_s": {"dev": res["pages_s"], "sealed": res_s["pages_s"]},
        "wall_s": wall,
        "pages": {"dev": len(b2["pages"]), "sealed": len(corpus)},
    }
    (hd / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))
