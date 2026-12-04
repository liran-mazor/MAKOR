# Vision LoRA pilot B (docs/notes/vision_pilot_plan.md): Qwen3.5-4B + a search LoRA on one Modal
# L40S, bf16, scored untrained (step 0) and trained on the 3 held-out reports. Runs exactly
# slim.train.vision_lora; data (rerank_train_v2 rows, rerank_train_negs, the 18 report PDFs) go
# to the volume once. The run dir on the volume keeps ckpt/state.pt, so a rerun resumes.
# Out: data/processed/vision_pilot/<name>[-smoke]/ (base/, lora/, adapter/, meta.json, ...)
# Score: uv run python -m slim.train.vision_lora report <name>
# Run: uvx modal run runs/modal_jobs/vision_pilot.py [--cfg configs/vision/X.yaml] [--smoke]
import json
import subprocess
import sys
import time
from pathlib import Path

import modal
import yaml

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else Path("/root")
CFG = "configs/vision/pilot-35-4b.yaml"
_cfg_path = ROOT / CFG if (ROOT / CFG).exists() else Path("/root/cfg.yaml")
_cfg = yaml.safe_load(_cfg_path.read_text())
CC1D = ("https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/"
        "causal_conv1d-1.7.0+cu12torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl")  # fmt: skip

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch==2.9.1",
        "torchvision==0.24.1",
        "transformers==5.23.0",
        "peft==0.22.0",
        "accelerate",
        "pymupdf==1.28.2",
        "pillow",
        "pyyaml",
        "numpy",
        "flash-linear-attention",  # Gated DeltaNet kernels (else the slow torch fallback)
        CC1D,
    )  # fmt: skip
    .add_local_file(ROOT / CFG, "/root/cfg.yaml")
    .add_local_file(ROOT / "src/slim/__init__.py", "/root/src/slim/__init__.py")
    .add_local_file(ROOT / "src/slim/train/__init__.py", "/root/src/slim/train/__init__.py")
    .add_local_file(ROOT / "src/slim/train/vision_lora.py", "/root/src/slim/train/vision_lora.py")
)
app = modal.App("makor-vision-pilot")
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
vol = modal.Volume.from_name("makor-vision-pilot", create_if_missing=True)
HOURS = _cfg["stop_h"] + 1.0  # hard wall: training stops at stop_h, eval fits in the hour


@app.function(image=image, gpu=_cfg["gpu"], timeout=int(HOURS * 3600), cpu=4, memory=24576,
              volumes={"/root/.cache/huggingface": hf_cache, "/vol": vol})  # fmt: skip
def train(name: str, smoke: bool) -> dict:
    import os

    for mod in ("fla.ops.gated_delta_rule", "causal_conv1d"):  # fail before paying for slow
        __import__(mod)
    cfg = yaml.safe_load(Path("/root/cfg.yaml").read_text())
    cfg["cache_dir"] = "/tmp/pages"
    Path("/tmp/cfg.yaml").write_text(yaml.safe_dump(cfg))
    out = f"/vol/runs/{name}"
    env = dict(os.environ, PYTHONPATH="/root/src")
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    cmd = [sys.executable, "-m", "slim.train.vision_lora", "run", "/tmp/cfg.yaml",
           "--data", "/vol/data", "--out", out] + (["--smoke"] if smoke else [])  # fmt: skip
    t0 = time.time()
    rc = subprocess.run(cmd, env=env).returncode
    vol.commit()
    return {"rc": rc, "wall_s": round(time.time() - t0, 1)}


@app.local_entrypoint()
def main(cfg: str = CFG, smoke: bool = False):
    c = yaml.safe_load((ROOT / cfg).read_text())
    name = c["name"] + ("-smoke" if smoke else "")
    try:
        have = {e.path for e in vol.listdir("data", recursive=True)}
    except Exception:  # noqa: BLE001
        have = set()
    rows_f = ROOT / "data/processed/rerank_train_v2.jsonl"
    rows = [json.loads(x) for x in rows_f.open(encoding="utf-8")]
    filings = sorted({r["filing"] for r in rows})
    if f"data/pdfs/{filings[-1]}.pdf" not in have or "data/negs.jsonl" not in have:
        with vol.batch_upload(force=True) as b:
            b.put_file(str(ROOT / "data/processed/rerank_train_v2.jsonl"), "/data/rows.jsonl")
            b.put_file(str(ROOT / "data/processed/rerank_train_negs.jsonl"), "/data/negs.jsonl")
            for f in filings:
                b.put_file(str(ROOT / "data/raw" / f"{f}.pdf"), f"/data/pdfs/{f}.pdf")
        print("uploaded data:", len(filings), "reports")
    t0 = time.time()
    res = train.remote(name, smoke)
    wall = round(time.time() - t0, 1)
    print("job", res, "local wall", wall)
    d = ROOT / "data/processed/vision_pilot" / name
    d.mkdir(parents=True, exist_ok=True)
    for e in vol.listdir(f"runs/{name}", recursive=True):
        if e.type != modal.volume.FileEntryType.FILE or "/ckpt/" in e.path:
            continue
        rel = e.path.split(f"runs/{name}/", 1)[1]
        (d / rel).parent.mkdir(parents=True, exist_ok=True)
        with open(d / rel, "wb") as f:
            for chunk in vol.read_file(e.path):
                f.write(chunk)
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout
    dirty = subprocess.run(["git", "status", "--porcelain", "src", "runs", "configs"],
                           capture_output=True, text=True).stdout.strip() != ""  # fmt: skip
    if (d / "meta.json").exists():
        meta = json.loads((d / "meta.json").read_text())
        prev = meta.get("gpu_hours_sessions", [])
        meta |= {"commit": sha.strip(), "dirty": dirty, "cfg_path": cfg, "where": "modal",
                 "gpu_hours_sessions": prev + [round(res["wall_s"] / 3600, 3)]}  # fmt: skip
        meta["gpu_hours"] = round(sum(meta["gpu_hours_sessions"]), 3)
        (d / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"pulled to {d}")
