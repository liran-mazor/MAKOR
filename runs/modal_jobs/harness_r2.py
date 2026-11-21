# Harness runs on Modal (D54): a policy model through the harness on all 60 dev questions, with
# the real search tool, i.e. hybrid search plus the D52 LoRA reranker. Both the policy model and
# the reranker (LoRA merged once, saved to the volume) are served by vLLM in the same container,
# so concurrent searches batch instead of queueing. Variants: "base" (frozen harness), "abstain"
# (round 1's "three empty searches" rule), "top10" (10 search results, not 5), "split" (top10 plus
# a rule to search for each number separately; most dev questions need two pages).
# Run: uvx modal run runs/modal_jobs/harness_r2.py --adapter 20261120-1412-2568b7b/frac1.0
import json
import subprocess
import time
from pathlib import Path

import modal

_HERE = Path(__file__).resolve()  # runs/modal_jobs/ locally, /root/ in the container
ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else Path("/root")
PROC = ROOT / "data" / "processed"
QWEN3 = ["--reasoning-parser", "qwen3", "--tool-call-parser", "hermes"]
MODELS = {  # policy model -> its vLLM flags (D54)
    "qwen": ["Qwen/Qwen3.5-4B", "--language-model-only", "--reasoning-parser", "qwen3",
             "--tool-call-parser", "qwen3_coder"],
    "dicta": ["dicta-il/DictaLM-3.0-1.7B-Instruct", "--tool-call-parser", "hermes"],
    "qwen3-0.6b": ["Qwen/Qwen3-0.6B", *QWEN3],
    "qwen3-1.7b": ["Qwen/Qwen3-1.7B", *QWEN3],
    "qwen3-8b": ["Qwen/Qwen3-8B", *QWEN3],
}  # fmt: skip
CFG = {"k": 1, "workers": 24, "max_tokens": 4096, "gpu_mem": 0.55, "rr_mem": 0.3, "max_len": 32768}
RULE = (
    " The\n  report covers only its own period and the comparison periods it prints. If three"
    " searches\n  with different words find nothing relevant, answer not_in_report=true; don't"
    " keep searching."
)
SPLIT_AT = "never from memory."
SPLIT = (
    "\n- Many questions need numbers from two different pages. Search for each number separately."
)
R = "/root/data/processed"
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("vllm", "bm25s", "sentence-transformers", "peft", "numpy")
    .env({"PYTHONPATH": "/root/src"})
    .add_local_file(ROOT / "data" / "dev_questions.csv", "/root/data/dev_questions.csv")
    .add_local_file(PROC / "page_labels.csv", f"{R}/page_labels.csv")
    .add_local_file(PROC / "context_lines.jsonl", f"{R}/context_lines.jsonl")
    .add_local_file(PROC / "search_test/bgem3/ids.json", f"{R}/search_test/bgem3/ids.json")
    .add_local_file(
        PROC / "search_test/bgem3/pages_ctx.npy", f"{R}/search_test/bgem3/pages_ctx.npy"
    )
    .add_local_dir(PROC / "vision" / "md", f"{R}/vision/md")
    .add_local_dir(PROC / "pages", f"{R}/pages")
    .add_local_dir(ROOT / "src" / "slim", "/root/src/slim")
)
app = modal.App("slim-harness-r2")
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
runs_vol = modal.Volume.from_name("slim-rerank-runs", create_if_missing=True)


def merge_reranker(base: str, adapter: str, out: Path) -> None:
    """Fold the LoRA into the 4B reranker once, on CPU, so vLLM can serve it as a plain model."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(base)
    m = AutoModelForSequenceClassification.from_pretrained(base, torch_dtype=torch.bfloat16)
    m.config.pad_token_id = tok.pad_token_id
    m = PeftModel.from_pretrained(m, adapter).merge_and_unload()
    m.save_pretrained(out)
    tok.save_pretrained(out)


def serve(args: list[str], port: int) -> subprocess.Popen:
    import urllib.request

    srv = subprocess.Popen(["vllm", "serve", *args, "--port", str(port)])
    for _ in range(180):
        try:
            urllib.request.urlopen(f"http://localhost:{port}/v1/models", timeout=5)
            return srv
        except Exception:
            if srv.poll() is not None:
                raise RuntimeError(f"vLLM on {port} exited") from None
            time.sleep(10)
    raise RuntimeError(f"vLLM on {port} never came up")


@app.function(
    image=image,
    gpu="L40S",
    timeout=5 * 3600,
    volumes={"/root/.cache/huggingface": hf_cache, "/runs": runs_vol},
)
def run(adapter: str, variants: list[str], tag: str, smoke=0, model="qwen") -> list[dict]:
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from slim.eval import harness as h
    from slim.eval.search_report import RERANK_4B, Search
    from slim.eval.search_test import load_pages

    c = CFG
    merged = Path(f"/runs/{adapter}/merged")
    if not (merged / "config.json").exists():
        merge_reranker(RERANK_4B, f"/runs/{adapter}/adapter", merged)
        runs_vol.commit()
    mem = "--gpu-memory-utilization"
    rr = serve([str(merged), "--served-model-name", "reranker", "--runner", "pooling",
                "--max-model-len", "2048", mem, str(c["rr_mem"])], 8001)  # fmt: skip
    srv = serve([*MODELS[model], "--served-model-name", "policy",
                 "--max-model-len", str(c["max_len"]), mem, str(c["gpu_mem"]),
                 "--enable-auto-tool-choice"], 8000)  # fmt: skip
    search = Search(RERANK_4B, rerank_url="http://localhost:8001")
    for pid in search.text:  # cut every page once, before threads share the tokenizer
        search.cut(pid)
    lock, cache, spent = threading.Lock(), {}, []

    def safe_search(f, q, k):  # same query twice -> cached result
        if (f, q, k) not in cache:
            t = time.time()
            with lock:  # shared query embedder and BM25 indexes
                cands = search.first_stage(f, q)
            cache[f, q, k] = search.rerank(q, cands)[:k]  # vLLM batches concurrent calls
            spent.append(time.time() - t)
        return cache[f, q, k]

    text = {pid: t for v in load_pages(False).values() for pid, t in v}
    snip = {pid: t[: h.SNIPPET].replace("\n", " ") for pid, t in search.text.items()}
    chat = h.openai_chat("http://localhost:8000/v1", "policy", max_tokens=c["max_tokens"])
    qs = h.dev_set()[:smoke] if smoke else h.dev_set()
    out_dir = Path(f"/runs/harness-r2/{tag}")
    out_dir.mkdir(parents=True, exist_ok=True)
    base_system, base_k, recs = h.SYSTEM, h.TOP_K, []
    anchor = "answer not_in_report=true."
    for s in range(c["k"]):  # sample-major: a stopped run still has paired variants
        for var in variants:
            h.TOP_K = 10 if var in ("top10", "split") else base_k
            h.SYSTEM = base_system
            if var == "abstain":
                h.SYSTEM = base_system.replace(anchor, anchor + RULE, 1)
            if var == "split":
                h.SYSTEM = base_system.replace(SPLIT_AT, SPLIT_AT + SPLIT, 1)
            path, wl = out_dir / f"{var}-s{s}.jsonl", threading.Lock()
            f = path.open("w", encoding="utf-8")

            def one(q, var=var, s=s, f=f, wl=wl):
                try:
                    r = h.run_question(q, chat, safe_search, text, snip)
                except Exception as e:
                    print(var, s, q["id"], "failed", repr(e)[:200], flush=True)
                    return None
                r |= {"gold_pages": sorted(q["gold_pages"]), "variant": var, "sample": s}
                with wl:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    f.flush()
                return r

            t0 = time.time()
            with ThreadPoolExecutor(c["workers"]) as ex:
                got = [r for r in ex.map(one, qs) if r]
            f.close()
            runs_vol.commit()
            recs += got
            ok = sum(r["grade"]["correct"] for r in got)
            avg = sum(spent) / max(len(spent), 1)
            print(f"{var} s{s}: {ok}/{len(got)} correct, {time.time() - t0:.0f}s, "
                  f"search {avg:.1f}s avg", flush=True)  # fmt: skip
    srv.terminate()
    rr.terminate()
    return recs


@app.local_entrypoint()
def main(adapter: str, variants: str = "base", smoke: int = 0, model: str = "qwen"):
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    tag = f"{time.strftime('%Y%m%d-%H%M')}-{sha.stdout.strip()}-{model}"
    tag += "-smoke" if smoke else ""
    recs = run.remote(adapter, variants.split(","), tag, smoke, model)
    out = PROC / "harness" / f"r2-{tag}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(recs)} records to {out}; config {json.dumps(CFG)}")
