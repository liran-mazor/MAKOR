# Fine-tune BGE-M3 (D65 runs a, b, c) on Modal H100s with the same script as the Kaggle job
# (runs/kaggle/embed-train/slim-embed-train.py), paths set by EMB_* env vars. a and b run in
# parallel; c starts when b is done (it re-mines its negatives with b's model). Data and
# outputs live on the Modal volume slim-embed-ft:
#   /in      groups.jsonl, pages.json, ft_*.yaml   (slim.data.embed_train_data groups)
#   /corpus  search/{corpus,questions}.jsonl, train/{corpus,questions}.jsonl
#   /out     ft-<run>/ (model, dev/ and held/ vectors in the embed_out format, train_log.jsonl)
# Run: uvx modal run runs/modal_jobs/embed_train.py [--seeds 14,15]
import os
import subprocess
from pathlib import Path

import modal

app = modal.App("slim-embed-ft")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch", "sentence-transformers", "pyyaml", "numpy")
    .add_local_file(
        Path(__file__).parents[1] / "kaggle/embed-train/slim-embed-train.py", "/root/train.py"
    )
)
vol = modal.Volume.from_name("slim-embed-ft", create_if_missing=True)
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)


@app.function(
    image=image,
    gpu="H100",
    timeout=8 * 3600,
    volumes={"/vol": vol, "/root/.cache/huggingface": hf_cache},
)
def run(name: str) -> int:
    vol.reload()  # c needs b's model, written by another container
    env = os.environ | {"EMB_IN": "/vol/in", "EMB_OUT": "/vol/out", "EMB_CORPUS": "/vol/corpus"}
    os.makedirs("/vol/out", exist_ok=True)
    code = subprocess.run(["python", "/root/train.py", name, "0"], env=env).returncode
    vol.commit()
    return code


@app.local_entrypoint()
def main(runs: str = "abc", seeds: str = "13"):
    """Seed 13 is the configs' own (out dirs ft-a, ...); other seeds go to ft-a.<seed>, ..."""
    tag = {s: "" if s == "13" else f".{s}" for s in seeds.split(",")}
    first = [r + t for t in tag.values() for r in runs if r != "c"]
    calls = [run.spawn(r) for r in first]
    codes = {r: c.get() for r, c in zip(first, calls, strict=True)}
    later = [f"c{t}" for t in tag.values() if "c" in runs and codes.get(f"b{t}", 0) == 0]
    codes |= dict(zip(later, [c.get() for c in [run.spawn(r) for r in later]], strict=True))
    print("exit codes", codes)
