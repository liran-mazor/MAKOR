# Synthetic rewrites of Phoenix's dev report pages (D79, D83 point 4) with Qwen3.5-27B
# (Qwen's GPTQ 4-bit) in vLLM on Kaggle's 2xT4, fp16 (no bf16 on sm75). One kernel run =
# one task.json from `slim.data.rewrite_gepa pack` (a GEPA round on the optimisation slice,
# or the full run): the code (rewrite.py, numcheck.py) and prompts (*.yaml) come in the
# dataset liranmazor/slim-rewrite-input, so what runs here is exactly the repo's code.
# The writer sees report pages only, never a question, answer or edit.
# Output: /kaggle/working/out/<variant>/<technique>/{rewrites,steps}.jsonl + meta.json,
# cache.tar.gz (every finished call, for a resumed run), run.json (timing, GPU, versions).
# Stops sending new calls after task["stop_h"] hours; finished chunks are kept.
import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

T0 = time.time()
VLLM = "vllm==0.34.0"
WORK = Path("/kaggle/working")
REPO = WORK / "repo"


def engine(wcfg):
    """The configured engine, then fallbacks for what sm75 / this vLLM may refuse."""
    from vllm import LLM

    base = dict(wcfg["engine"])
    tries = [base, base | {"enforce_eager": True}]  # CUDA graphs off if capture fails
    for i, kw in enumerate(tries):
        try:
            t = time.time()
            llm = LLM(model=wcfg["model"], **kw)
            print(f"engine try {i} up in {time.time() - t:.0f}s: {kw}", flush=True)
            return llm, kw
        except Exception as e:  # noqa: BLE001
            print(f"engine try {i} failed: {type(e).__name__}: {str(e)[:2000]}", flush=True)
    raise SystemExit("no engine")


def main():
    IN = os.path.dirname(glob.glob("/kaggle/input/**/task.json", recursive=True)[0])
    task = json.load(open(f"{IN}/task.json", encoding="utf-8"))

    # a minimal repo, so slim.data.rewrite's ROOT (parents[3]) is REPO
    (REPO / "src/slim/data").mkdir(parents=True, exist_ok=True)
    (REPO / "configs/rewrite").mkdir(parents=True, exist_ok=True)
    for f in ("rewrite.py", "numcheck.py"):
        shutil.copy(f"{IN}/{f}", REPO / "src/slim/data" / f)
    for f in ("src/slim/__init__.py", "src/slim/data/__init__.py"):
        (REPO / f).write_text("")
    for y in glob.glob(f"{IN}/*.yaml"):
        shutil.copy(y, REPO / "configs/rewrite")
    cache_dir = REPO / "data/processed/rewrite"
    cache_dir.mkdir(parents=True, exist_ok=True)
    if os.path.exists(f"{IN}/cache.tar.gz"):  # calls finished in an earlier run
        with tarfile.open(f"{IN}/cache.tar.gz") as t:
            t.extractall(cache_dir, filter="data")
        print("resumed cache:", sum(1 for _ in cache_dir.rglob("*.json")), "calls", flush=True)

    smi = subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout
    print(smi, flush=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", VLLM,
         "--extra-index-url", "https://download.pytorch.org/whl/cu129"],
        check=True,
    )  # fmt: skip
    print("installed", round(time.time() - T0), "s", flush=True)

    # .pth files of packages installed after this process started are not read yet (the
    # cutlass DSL puts itself on sys.path that way; forked vLLM workers need it: run 3)
    import site

    for d in site.getsitepackages():
        site.addsitedir(d)
    import cutlass  # noqa: F401

    sys.path.insert(0, str(REPO / "src"))
    import torch
    import vllm

    from slim.data import rewrite as rw

    print(
        "torch", torch.__version__, "cuda", torch.version.cuda, "vllm", vllm.__version__, flush=True
    )

    cfg = rw.load_cfg()
    wcfg = cfg["writers"][task["writer"]]

    # flashinfer JIT-builds its sm75 norm kernel and links -lcuda; the image has only the
    # driver's libcuda.so.1, so give the linker an unversioned name (run 1 failed on this)
    drv = sorted(glob.glob("/usr/lib*/**/libcuda.so.1", recursive=True))
    drv += sorted(glob.glob("/usr/local/nvidia/lib*/libcuda.so.1"))
    if drv:
        os.makedirs("/tmp/libcuda", exist_ok=True)
        if not os.path.exists("/tmp/libcuda/libcuda.so"):
            os.symlink(drv[0], "/tmp/libcuda/libcuda.so")
        os.environ["LIBRARY_PATH"] = "/tmp/libcuda:" + os.environ.get("LIBRARY_PATH", "")
    print("libcuda:", drv[:1], flush=True)

    t_load = time.time()
    rw.VLLMOffline.llm, engine_kw = engine(wcfg)
    t_load = time.time() - t_load

    pages = json.load(open(f"{IN}/pages.json", encoding="utf-8"))
    tok = rw.VLLMOffline.llm.get_tokenizer()
    n_chars = sum(len(t) for t in pages.values())
    n_tok = sum(len(tok(t, add_special_tokens=False)["input_ids"]) for t in pages.values())
    print(f"pages: {len(pages)}, {n_chars} chars, {n_tok} tokens, {n_chars / n_tok:.3f} chars/token",
          flush=True)  # fmt: skip

    deadline = T0 + task["stop_h"] * 3600
    items = []
    for it in task["items"]:
        sub = {p: pages[p] for p in it["page_ids"]}
        out = WORK / "out" / it["variant"] / it["technique"]
        t = time.time()
        meta = rw.run(it["technique"], task["writer"], pages=sub, tech_cfg=it["tech_cfg"],
                      out_dir=out, deadline=deadline)  # fmt: skip
        recs = [json.loads(x) for x in open(out / "rewrites.jsonl", encoding="utf-8")]
        steps = [json.loads(x) for x in open(out / "steps.jsonl", encoding="utf-8")]
        tout = sum(r["tokens_out"] for r in recs)
        tout += sum((s["result"] or {}).get("tokens_out", 0) for s in steps)
        tin = sum(r["tokens_in"] for r in recs)
        tin += sum((s["result"] or {}).get("tokens_in", 0) for s in steps)
        items.append({"variant": it["variant"], "technique": it["technique"],
                      "wall_s": round(time.time() - t, 1), "tokens_out": tout, "tokens_in": tin,
                      "kept": meta["kept"], "text_calls": meta["text_calls"],
                      "failed_calls": meta["failed_calls"]})  # fmt: skip
        print(
            json.dumps(items[-1]), f"{tout / max(1, items[-1]['wall_s']):.0f} out tok/s", flush=True
        )

    with tarfile.open(WORK / "cache.tar.gz", "w:gz") as t:
        t.add(cache_dir / "cache", arcname="cache")
    shutil.rmtree(REPO)
    run = {"task": task["name"], "writer": task["writer"], "model": wcfg["model"],
           "vllm": vllm.__version__, "torch": torch.__version__, "engine": engine_kw,
           "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
           "load_s": round(t_load, 1), "total_s": round(time.time() - T0, 1),
           "page_chars": n_chars, "page_tokens": n_tok, "items": items,
           "hit_deadline": time.time() > deadline}  # fmt: skip
    (WORK / "run.json").write_text(json.dumps(run, indent=1, default=str), "utf-8")
    print("done", round(time.time() - T0), "s", flush=True)


if __name__ == "__main__":
    main()
