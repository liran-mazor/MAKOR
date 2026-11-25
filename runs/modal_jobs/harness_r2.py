# Harness runs on Modal (D54): the job itself is slim.eval.harness_job (shared with RunPod);
# this file only builds the image, mounts the volumes and saves the records locally.
# Run: uvx modal run runs/modal_jobs/harness_r2.py --adapter 20261120-1412-2568b7b/frac1.0
import json
import subprocess
import sys
import time
from pathlib import Path

import modal

_HERE = Path(__file__).resolve()  # runs/modal_jobs/ locally, /root/ in the container
ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else Path("/root")
PROC = ROOT / "data" / "processed"
sys.path.insert(0, str(ROOT / "src"))  # harness_job imports only the stdlib at the top
from slim.eval.harness_job import CFG, VLLM, ctx_labels, job  # noqa: E402

R = "/root/data/processed"
LABELS = PROC / "page_labels_ctx.csv"  # only filings with context lines (phoenixfin: pending)
if modal.is_local():
    ctx_labels(PROC, LABELS)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(VLLM, "bm25s", "sentence-transformers", "peft", "numpy")
    .env({"PYTHONPATH": "/root/src"})
    .add_local_file(ROOT / "data" / "dev_questions.csv", "/root/data/dev_questions.csv")
    .add_local_file(ROOT / "data" / "dev_cross_company.csv", "/root/data/dev_cross_company.csv")
    .add_local_file(LABELS, f"{R}/page_labels.csv")
    .add_local_file(PROC / "context_lines.jsonl", f"{R}/context_lines.jsonl")
    .add_local_file(PROC / "search_test/bgem3/ids.json", f"{R}/search_test/bgem3/ids.json")
    .add_local_file(
        PROC / "search_test/bgem3/pages_ctx.npy", f"{R}/search_test/bgem3/pages_ctx.npy"
    )
    .add_local_dir(PROC / "vision" / "md", f"{R}/vision/md")
    .add_local_dir(PROC / "pages", f"{R}/pages")
    .add_local_dir(PROC / "cell_edit", f"{R}/cell_edit")  # D60 edits, for the celledit variant
    .add_local_dir(ROOT / "src" / "slim", "/root/src/slim")
)
app = modal.App("makor-harness-r2")
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
runs_vol = modal.Volume.from_name("makor-rerank-runs", create_if_missing=True)


@app.function(
    image=image,
    gpu="L40S",
    timeout=5 * 3600,
    volumes={"/root/.cache/huggingface": hf_cache, "/runs": runs_vol},
)
def run(
    adapter: str,
    variants: list[str],
    tag: str,
    smoke=0,
    model="qwen",
    k=1,
    segment="single",
    sampling=False,
) -> list[dict]:
    return job(Path(f"/runs/{adapter}"), Path(f"/runs/harness-r2/{tag}"), variants, smoke, model,
               k, segment, commit=runs_vol.commit, sampling=sampling)  # fmt: skip


@app.local_entrypoint()
def main(
    adapter: str,
    variants: str = "base",
    smoke: int = 0,
    model: str = "qwen",
    k: int = 1,
    segment: str = "single",
    sampling: bool = False,
):
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    tag = f"{time.strftime('%Y%m%d-%H%M')}-{sha.stdout.strip()}-{model}"
    tag += ("" if segment == "single" else f"-{segment}") + ("-smoke" if smoke else "")
    tag += "-samp" if sampling else ""  # D66: model-card sampling per mode
    tag += "" if variants == "base" else "-" + variants.replace(",", "+")  # parallel jobs differ
    recs = run.remote(adapter, variants.split(","), tag, smoke, model, k, segment, sampling)
    out = PROC / "harness" / f"r2-{tag}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(recs)} records to {out}; config {json.dumps(CFG | {'k': k})}")
