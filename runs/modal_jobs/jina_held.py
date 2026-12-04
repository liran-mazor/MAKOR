# Jina reranker v3.5 on the 504 held-out questions (2026-12-04, Liran: Modal), so the paper 2
# release leaderboard has no held-out blank. The Jina path of sealed_search.main_job (D77), same
# image packages, L40S and model (main = revision e8a93f3 since 2026-07-30): model.rerank(query,
# documents), each page cut at MAX_LEN - 256 Jina tokens, the listwise model reading its own list
# in hybrid order. "20" = the MAKOR-Embed hybrid top 20 (ft-b@20, the list every held-out reranker
# read); "50" = the top 50 (off by default: ~1.5 L40S-hours, over the Modal credit left).
# First a setup check: 10 dev questions with the dev run's own candidates must reproduce its
# cached Jina scores, else nothing else runs. Inputs from `uv run python -m slim.eval.jina_held
# prep`; outputs to data/processed/jina_held/out/ (then `jina_held report` and `wandb`).
# Run: uvx modal run runs/modal_jobs/jina_held.py [--jobs 20] [--smoke 3]
import json
import subprocess
import sys
import time
from pathlib import Path

import modal

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else Path("/root")
sys.path.insert(0, str(ROOT / "src"))
W = ROOT / "data/processed/jina_held"
JINA = "jinaai/jina-reranker-v3.5"
REV = "e8a93f33f0b22108f8c2364f8484ce3422552fbc"
TF = "transformers==5.23.0"  # as sealed_search.py
GPU_HR = 1.95  # Modal L40S $/hr (COST_MODEL.md)
TIMEOUT_S = 50 * 60  # per call: check + 20 together stay under ~$3.3 even if both hit it

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch", TF, "sentence-transformers>=5.4.1", "peft==0.22.0", "accelerate", "bm25s", "numpy"
    )  # fmt: skip
    .env({"PYTHONPATH": "/root/src"})
    .add_local_dir(ROOT / "src" / "slim", "/root/src/slim")
)
app = modal.App("makor-jina-held")
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)


@app.function(image=image, gpu="L40S", timeout=TIMEOUT_S,
              volumes={"/root/.cache/huggingface": hf_cache})  # fmt: skip
def score(rows: list[dict], key: str, text: dict) -> dict:
    import os

    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    import torch
    import transformers
    from transformers import AutoModel, AutoTokenizer

    from slim.eval.search_report import MAX_LEN

    t_start = time.time()
    model = AutoModel.from_pretrained(JINA, revision=REV, dtype="auto", trust_remote_code=True)
    model = model.cuda().eval()
    tok = AutoTokenizer.from_pretrained(JINA, revision=REV)

    def cut(p):  # the same per-page window as every other reranker
        ids = tok(text[p], add_special_tokens=False)["input_ids"]
        keep = MAX_LEN - 256
        return text[p] if len(ids) <= keep else tok.decode(ids[:keep])

    scores, ms = {}, {}
    for i, r in enumerate(rows):
        pids = r[key]
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.no_grad():
            res = model.rerank(r["question"], [cut(p) for p in pids])
        torch.cuda.synchronize()
        ms[r["id"]] = round(1000 * (time.time() - t0), 1)
        scores[r["id"]] = [[pids[x["index"]], float(x["relevance_score"])] for x in res]
        assert len(scores[r["id"]]) == len(pids), r["id"]
        if i % 50 == 0:
            print(key, i, len(rows), ms[r["id"]], "ms", flush=True)
    meta = {"model": JINA, "revision": REV, "max_len": MAX_LEN, "torch": str(torch.__version__),
            "transformers": transformers.__version__, "gpu": torch.cuda.get_device_name(),
            "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1),
            "container_s": round(time.time() - t_start, 1)}  # fmt: skip
    return {"scores": scores, "ms": ms, "meta": meta}


def _jl(path):
    return [json.loads(x) for x in path.open(encoding="utf-8")]


def check(got: dict) -> dict:  # as slim.eval.jina_held.check (no numpy in the modal CLI env)
    import gzip

    dev = ROOT / "data/processed/sealed_run/dev/rerank.json.gz"
    ref = json.load(gzip.open(dev))["scores"]["jina-v3.5"]
    diffs, same = [], 0
    for q, v in got.items():
        r = dict(ref[q])
        diffs += [abs(s - r[p]) for p, s in v]
        same += [p for p, _ in v] == [p for p, _ in sorted(ref[q], key=lambda x: -x[1])]
    return {"questions": len(got), "max_abs_diff": max(diffs), "same_order": same}


@app.local_entrypoint()
def main(jobs: str = "20", smoke: int = 0):
    inp, out = W / "in", W / "out"
    out.mkdir(parents=True, exist_ok=True)
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout
    dirty = subprocess.run(["git", "status", "--porcelain", "src", "runs"], capture_output=True,
                           text=True).stdout.strip() != ""  # fmt: skip
    t0, secs = time.time(), {}

    def run(job, rows, key, text):
        t = time.time()
        res = score.remote(rows, key, text)
        secs[job] = round(time.time() - t, 1)
        (out / f"{job}.json").write_text(json.dumps({"scores": res["scores"], "ms": res["ms"]}))
        (out / f"meta_{job}.json").write_text(json.dumps(res["meta"], indent=1))
        print(job, res["meta"], flush=True)
        return res

    dev_text = json.loads((inp / "dev_text.json").read_text(encoding="utf-8"))
    c = check(run("check", _jl(inp / "dev_check.jsonl"), "cands", dev_text)["scores"])
    print("dev check", c, flush=True)
    ok = c["same_order"] >= 8 and c["max_abs_diff"] < 0.05
    if ok:
        held = _jl(inp / "held_qs.jsonl")[: smoke or None]
        text = json.loads((inp / "held_text.json").read_text(encoding="utf-8"))
        for job in jobs.split(","):
            run(job, held, f"c{job}", text)
    hours = round(sum(secs.values()) / 3600, 3)  # wall time of the GPU calls (an upper bound)
    job = {"jobs": "check," + jobs, "smoke": smoke, "commit": sha.strip(), "dirty": dirty,
           "platform": "Modal", "gpu_type": "L40S", "usd_per_hr": GPU_HR, "gpu_hours": hours,
           "usd": round(GPU_HR * hours, 2), "call_s": secs, "check_ok": ok,
           "wall_s": round(time.time() - t0, 1)}  # fmt: skip
    (out / "job.json").write_text(json.dumps(job, indent=1))
    print(json.dumps(job, indent=1))
    if not ok:
        raise SystemExit("the Modal run does not reproduce the dev Jina scores; stopped")
