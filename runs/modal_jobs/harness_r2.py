# Harness tuning round 2 (D54): Qwen3.5-4B through the harness on all 60 dev questions, with the
# real search tool, i.e. hybrid search plus the D52 LoRA reranker. The policy model is served by
# vLLM in the same container, and the reranker and query embedder share the GPU. Each variant
# runs k samples per question. Variant "abstain" adds round 1's "three empty searches" rule,
# which was never tested on unanswerable questions in round 1.
# Run: uvx modal run runs/modal_jobs/harness_r2.py --adapter 20261120-1412-2568b7b/frac1.0
import json
import subprocess
import time
from pathlib import Path

import modal

_HERE = Path(__file__).resolve()  # runs/modal_jobs/ locally, /root/ in the container
ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else Path("/root")
PROC = ROOT / "data" / "processed"
MODELS = {  # policy model -> its vLLM flags (D54)
    "qwen": ["Qwen/Qwen3.5-4B", "--language-model-only", "--reasoning-parser", "qwen3",
             "--tool-call-parser", "qwen3_coder"],
    "dicta": ["dicta-il/DictaLM-3.0-1.7B-Instruct", "--tool-call-parser", "hermes"],
}  # fmt: skip
CFG = {"k": 2, "workers": 24, "max_tokens": 4096, "gpu_mem": 0.5, "max_len": 32768}
RULE = (
    " The\n  report covers only its own period and the comparison periods it prints. If three"
    " searches\n  with different words find nothing relevant, answer not_in_report=true; don't"
    " keep searching."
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


@app.function(
    image=image,
    gpu="L40S",
    timeout=5 * 3600,
    volumes={"/root/.cache/huggingface": hf_cache, "/runs": runs_vol},
)
def run(adapter: str, variants: list[str], tag: str, smoke=0, model="qwen") -> list[dict]:
    import threading
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor

    from slim.eval import harness as h
    from slim.eval.search_report import RERANK_4B, Search
    from slim.eval.search_test import load_pages

    c = CFG
    srv = subprocess.Popen(
        ["vllm", "serve", *MODELS[model], "--served-model-name", "policy",
         "--max-model-len", str(c["max_len"]), "--gpu-memory-utilization", str(c["gpu_mem"]),
         "--enable-auto-tool-choice", "--port", "8000"],
    )  # fmt: skip
    for _ in range(180):
        try:
            urllib.request.urlopen("http://localhost:8000/v1/models", timeout=5)
            break
        except Exception:
            if srv.poll() is not None:
                raise RuntimeError("vLLM exited") from None
            time.sleep(10)
    search = Search(RERANK_4B, adapter=f"/runs/{adapter}/adapter")
    lock, cache, spent = threading.Lock(), {}, []

    def safe_search(f, q, k):
        with lock:  # one GPU reranker; serialize calls; same query twice -> cached result
            if (f, q, k) not in cache:
                t = time.time()
                cache[f, q, k] = search(f, q, k)
                spent.append(time.time() - t)
            return cache[f, q, k]

    text = {pid: t for v in load_pages(False).values() for pid, t in v}
    snip = {pid: t[: h.SNIPPET].replace("\n", " ") for pid, t in search.text.items()}
    chat = h.openai_chat("http://localhost:8000/v1", "policy", max_tokens=c["max_tokens"])
    qs = h.dev_set()[:smoke] if smoke else h.dev_set()
    out_dir = Path(f"/runs/harness-r2/{tag}")
    out_dir.mkdir(parents=True, exist_ok=True)
    base_system, recs = h.SYSTEM, []
    anchor = "answer not_in_report=true."
    for s in range(c["k"]):  # sample-major: a stopped run still has paired variants
        for var in variants:
            h.SYSTEM = (
                base_system.replace(anchor, anchor + RULE, 1) if var == "abstain" else base_system
            )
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
            print(f"{var} s{s}: {ok}/{len(got)} correct, {time.time() - t0:.0f}s", flush=True)
    srv.terminate()
    return recs


@app.local_entrypoint()
def main(adapter: str, variants: str = "base,abstain", smoke: int = 0, model: str = "qwen"):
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
