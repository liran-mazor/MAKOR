# D88 check B: the held-out search systems on the 60 analyst-derived questions. Only the new
# queries are encoded here (page vectors are the cached held-out ones), and the rerankers score
# each analyst question's MAKOR-Embed hybrid top 20. Settings copy the held-out runs:
#   open embedders  runs/kaggle/embed/slim-embed.py (card query prompts), runs/runpod/industry_open.py  # noqa: E501
#                   (harrier), runs/kaggle/bgem3-train (BGE-M3), sealed_search (MAKOR-Embed seeds)
#   rerankers       runs/modal_jobs/train_4b.py rank() with the 0.6B (06b-*), industry_open.py
#                   rerank() (bge-reranker-v2-m3, zerank-2): 2,048-token window, page cut at 1,792
# Each call also re-encodes / re-scores a few held-out questions so the caller can check the
# setup against the cached held-out vectors and scores.
# Run: uvx modal run runs/modal_jobs/analyst_rank.py --step embed|rerank
import json
import sys
from pathlib import Path

import modal

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else Path("/root")
sys.path.insert(0, str(ROOT / "src"))
A = ROOT / "data/processed/analyst_qs"
ADAPTERS = ROOT / "data/processed/train_search/runs"
TAG_06B = "20261125-1255-de44580-06b"
WEB = "Given a web search query, retrieve relevant passages that answer the query"
# name -> (repo, dtype, how the query is marked); from the held-out runs' stats.json and code
EMB = {
    "bge-m3": ("BAAI/bge-m3", "float16", "text:"),
    "ft-b": ("/emb/out/ft-b/model", "float16", "text:"),
    "ft-b.14": ("/emb/out/ft-b.14/model", "float16", "text:"),
    "ft-b.15": ("/emb/out/ft-b.15/model", "float16", "text:"),
    "e5-large-instruct": ("intfloat/multilingual-e5-large-instruct", "float16",
                          f"text:Instruct: {WEB}\nQuery: "),
    "qwen3-emb-0.6b": ("Qwen/Qwen3-Embedding-0.6B", "float16", f"text:Instruct: {WEB}\nQuery:"),
    "embeddinggemma-2": ("google/embeddinggemma-2", "bfloat16", "text:task: search result | query: "),  # noqa: E501
    "harrier-0.6b": ("microsoft/harrier-oss-v1-0.6b", "bfloat16", "prompt:web_search_query"),
}  # fmt: skip
RR_06B = "tomaarsen/Qwen3-Reranker-0.6B-seq-cls"
OTHER_RR = {"bge-reranker-v2-m3": "BAAI/bge-reranker-v2-m3", "zerank-2": "zeroentropy/zerank-2"}
MAX_LEN = 2048

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch",
        "transformers==5.23.0",
        "sentence-transformers>=5.4.1",
        "peft==0.22.0",
        "accelerate",
        "numpy",
        "pillow",
        "torchvision",
    )  # fmt: skip
    .add_local_dir(ADAPTERS / f"{TAG_06B}-s0/frac1.0/adapter", "/root/adapters/06b-s0")
    .add_local_dir(ADAPTERS / f"{TAG_06B}-s1/frac1.0/adapter", "/root/adapters/06b-s1")
    .add_local_dir(ADAPTERS / f"{TAG_06B}-s2/frac1.0/adapter", "/root/adapters/06b-s2")
)
app = modal.App("makor-analyst-rank")
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
emb_vol = modal.Volume.from_name("slim-embed-ft")
VOLS = {"/root/.cache/huggingface": hf_cache, "/emb": emb_vol}


@app.function(image=image, gpu="L40S", timeout=3600, volumes=VOLS)
def embed(texts: list[str]) -> dict:
    """Query vectors (normalized, float32) for every open embedder, one list per model."""
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    out = {}
    for name, (repo, dtype, how) in EMB.items():
        kw = {"tokenizer_kwargs": {"padding_side": "left"}} if "qwen" in repo.lower() else {}
        m = SentenceTransformer(repo, device="cuda",
                                model_kwargs={"torch_dtype": getattr(torch, dtype)}, **kw)  # fmt: skip  # noqa: E501
        m.max_seq_length = 512 if name == "e5-large-instruct" else 8192
        args = {"normalize_embeddings": True, "convert_to_numpy": True, "batch_size": 16}
        if how.startswith("prompt:"):
            v = m.encode(texts, prompt_name=how[7:], **args)
        else:
            v = m.encode([how[5:] + t for t in texts], **args)
        assert np.isfinite(v).all(), name
        out[name] = v.astype(np.float32).tolist()
        print(name, "encoded", len(texts), flush=True)
        del m
        torch.cuda.empty_cache()
    import sentence_transformers
    import transformers

    out["_versions"] = {"torch": str(torch.__version__), "transformers": str(transformers.__version__),  # noqa: E501
                        "sentence_transformers": str(sentence_transformers.__version__),
                        "gpu": torch.cuda.get_device_name()}  # fmt: skip
    return out


@app.function(image=image, gpu="L40S", timeout=3 * 3600, volumes=VOLS)
def embed_dev(pages: list[str], texts: list[str]) -> dict:
    """B2: page and query vectors (fp16 .npy bytes) for every open embedder on the dev corpus.
    Page side as the held-out runs: no prefix except EmbeddingGemma's card document prefix,
    e5 at 512 tokens, the rest at 8,192; longest pages first."""
    import io

    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    doc_prefix = {"embeddinggemma-2": "title: none | text: "}
    order = np.argsort([-len(t) for t in pages])
    out = {}
    for name, (repo, dtype, how) in EMB.items():
        kw = {"tokenizer_kwargs": {"padding_side": "left"}} if "qwen" in repo.lower() else {}
        m = SentenceTransformer(repo, device="cuda",
                                model_kwargs={"torch_dtype": getattr(torch, dtype)}, **kw)  # fmt: skip  # noqa: E501
        m.max_seq_length = 512 if name == "e5-large-instruct" else 8192
        args = {"normalize_embeddings": True, "convert_to_numpy": True}
        if how.startswith("prompt:"):
            Q = m.encode(texts, prompt_name=how[7:], batch_size=16, **args)
        else:
            Q = m.encode([how[5:] + t for t in texts], batch_size=16, **args)
        dp = doc_prefix.get(name, "")
        v = m.encode([dp + pages[i] for i in order], batch_size=4, **args)
        P = np.empty_like(v)
        P[order] = v
        assert np.isfinite(P).all() and np.isfinite(Q).all(), name
        out[name] = {}
        for k, x in (("pages", P), ("q", Q)):
            b = io.BytesIO()
            np.save(b, x.astype(np.float16))
            out[name][k] = b.getvalue()
        print(name, "encoded", len(pages), "pages", len(texts), "queries", flush=True)
        del m
        torch.cuda.empty_cache()
    import sentence_transformers
    import transformers

    out["_versions"] = {"torch": str(torch.__version__), "transformers": str(transformers.__version__),  # noqa: E501
                        "sentence_transformers": str(sentence_transformers.__version__),
                        "gpu": torch.cuda.get_device_name()}  # fmt: skip
    return out


@app.function(image=image, gpu="L40S", timeout=3 * 3600, volumes=VOLS)
def rerank(items: list[dict], text: dict, only: str = "") -> dict:
    """items: [{qid, question, cands: [page ids]}] -> {reranker: {qid: [[page, score]]}}.
    only: one reranker per call (B2 runs the rerankers in parallel containers)."""
    import gc

    import torch

    scores = {}
    names = [only] if only else ["06b-base", "06b-s0", "06b-s1", "06b-s2", *OTHER_RR]
    for name in names:
        if name.startswith("06b"):  # train_4b.rank(): seq-cls 0.6B, LoRA unmerged, batches of 16
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            pre = ("<|im_start|>system\nJudge whether the Document meets the requirements based "
                   "on the Query and the Instruct provided. Note that the answer can only be "
                   '"yes" or "no".<|im_end|>\n<|im_start|>user\n')  # fmt: skip
            suf = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            task = ("Given a question about a Hebrew financial report, retrieve the report page "
                    "that contains the figures needed to answer it")  # fmt: skip
            tok = AutoTokenizer.from_pretrained(RR_06B, padding_side="left")
            model = AutoModelForSequenceClassification.from_pretrained(
                RR_06B, torch_dtype=torch.bfloat16
            )
            model.config.pad_token_id = tok.pad_token_id
            model = model.cuda()
            if name != "06b-base":
                from peft import PeftModel

                model = PeftModel.from_pretrained(model, f"/root/adapters/{name}")
            model.eval()

            def cut(p, tok=tok):
                ids = tok(text[p], add_special_tokens=False)["input_ids"]
                return text[p] if len(ids) <= MAX_LEN - 256 else tok.decode(ids[: MAX_LEN - 256])

            def score(q, pids, tok=tok, model=model, cut=cut, pre=pre, suf=suf, task=task):
                s = []
                with torch.no_grad():
                    for i in range(0, len(pids), 16):
                        x = [f"{pre}<Instruct>: {task}\n<Query>: {q}\n<Document>: {cut(p)}{suf}"
                             for p in pids[i : i + 16]]  # fmt: skip
                        b = tok(x, padding=True, truncation=True, max_length=MAX_LEN,
                                return_tensors="pt").to("cuda")  # fmt: skip
                        s += model(**b).logits.float().view(-1).tolist()
                return s
        else:  # industry_open.rerank(): CrossEncoder, bf16, batches of 8
            from sentence_transformers import CrossEncoder

            model = CrossEncoder(OTHER_RR[name], device="cuda", max_length=MAX_LEN,
                                 model_kwargs={"dtype": torch.bfloat16})  # fmt: skip
            tok = model.tokenizer

            def score(q, pids, model=model, tok=tok):
                def cut(p):
                    ids = tok(text[p], add_special_tokens=False)["input_ids"]
                    keep = MAX_LEN - 256
                    return text[p] if len(ids) <= keep else tok.decode(ids[:keep])

                s = model.predict([(q, cut(p)) for p in pids], batch_size=8,
                                  show_progress_bar=False)  # fmt: skip
                return [float(v) for v in s]

        scores[name] = {}
        for it in items:
            s = score(it["question"], it["cands"])
            scores[name][it["qid"]] = [[p, float(v)] for p, v in zip(it["cands"], s, strict=True)]
        print(name, "scored", len(items), flush=True)
        del model, score
        gc.collect()
        torch.cuda.empty_cache()
    return scores


@app.local_entrypoint()
def main(step: str, work: str = "work"):
    W = A / work  # "work_b2" for check B2 (dev reports)
    if step == "embed":
        texts = json.loads((W / "embed_in.json").read_text(encoding="utf-8"))
        res = embed.remote(texts)
        (W / "embed_out.json").write_text(json.dumps(res))
        print("wrote embed_out.json", len(texts), "texts")
    elif step == "embed_dev":
        inp = json.loads((W / "embed_in.json").read_text(encoding="utf-8"))
        res = embed_dev.remote(inp["pages"], inp["texts"])
        for name, v in res.items():
            if name.startswith("_"):
                continue
            d = W / "vec" / name
            d.mkdir(parents=True, exist_ok=True)
            for k, b in v.items():
                (d / f"{k}.npy").write_bytes(b)
        (W / "vec" / "versions.json").write_text(json.dumps(res["_versions"]))
        print("wrote", W / "vec", len(inp["pages"]), "pages")
    else:
        inp = json.loads((W / "rerank_in.json").read_text(encoding="utf-8"))
        if work == "work":
            res = rerank.remote(inp["items"], inp["text"])
        else:  # B2: one container per reranker
            names = ["06b-base", "06b-s0", "06b-s1", "06b-s2", *OTHER_RR]
            res = {}
            for part in rerank.starmap([(inp["items"], inp["text"], n) for n in names]):
                res |= part
        (W / "rerank_out.json").write_text(json.dumps(res))
        print("wrote rerank_out.json", len(inp["items"]), "items")
