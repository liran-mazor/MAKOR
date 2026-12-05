# Harness runs on Modal (D54): the job itself is slim.eval.harness_job (shared with RunPod);
# this file only builds the image, mounts the volumes and saves the records locally.
# Run: uvx modal run runs/modal_jobs/harness_r2.py --adapter 20261120-1412-2568b7b/frac1.0
# D73 end-to-end stacks: --search base --adapter none (untrained) or --search r3 --adapter 06b-s0
# (MAKOR); --search grep --adapter none is the exploratory grep-only arm
# (docs/notes/grep_arm_plan.md); the adapter must be on the slim-rerank-runs volume.
# Modal runs every container in gVisor, which stands in for the nsjail outer wall that RunPod
# pods would not start (2026-11-26).
import json
import os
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
GEM = PROC / "search_test/embed_out/gemini-embedding-2/dev"  # D73 API arm (industry embed_dev)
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
    .add_local_dir(PROC / "search_test/embed_out/ft-b/dev", f"{R}/search_test/embed_out/ft-b/dev")
    .add_local_dir(PROC / "embed_model/ft-b/model", f"{R}/embed_model/ft-b/model")
    .add_local_dir(GEM, f"{R}/search_test/embed_out/gemini-embedding-2/dev")
    .add_local_dir(PROC / "vision" / "md", f"{R}/vision/md")
    .add_local_dir(PROC / "pages", f"{R}/pages")
    .add_local_dir(PROC / "cell_edit", f"{R}/cell_edit")  # D60 edits, for the celledit variant
    .add_local_dir(ROOT / "src" / "slim", "/root/src/slim")
)
# D75/D77 sealed run: MAKOR_SPLIT=sealed at launch adds the sealed reports and questions (never
# otherwise uploaded) and the Gemini page vectors from `slim.eval.sealed_run api sealed`.
SEALED = os.environ.get("MAKOR_SPLIT") == "sealed"
if SEALED:
    T, TR = PROC / "test", f"{R}/test"
    for f in ("page_labels.csv", "context_lines.jsonl", "test_questions.csv",
              "test_cross_company.csv", "search_questions.jsonl"):  # fmt: skip
        image = image.add_local_file(T / f, f"{TR}/{f}")
    for d in ("pages", "vision/md", "sealed_run/vectors/gemini-embedding-2"):
        image = image.add_local_dir(T / d, f"{TR}/{d}")
app = modal.App("makor-harness-r2")
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
runs_vol = modal.Volume.from_name("slim-rerank-runs", create_if_missing=True)


def _run(adapter, variants, tag, smoke=0, model="qwen", k=1, segment="single", sampling=False,
         search="r3", split="dev") -> list[dict]:  # fmt: skip
    from slim.eval import embed_pages

    if search not in ("api", "grep"):  # pages added since encoding (D69); API vectors complete
        embed_pages.main("ft-b" if search == "r3" else "bgem3", sealed=split == "sealed")
    out = Path(f"/runs/harness-r2/{tag}")
    return job(Path(f"/runs/{adapter}"), out, variants, smoke, model, k, segment,
               commit=runs_vol.commit, sampling=sampling, search_setup=search,
               split=split)  # fmt: skip


GPU = os.environ.get("MAKOR_GPU", "L40S")  # H200 for hebatron (64 GB of weights)
FN = dict(image=image, gpu=GPU, timeout=12 * 3600,
          volumes={"/root/.cache/huggingface": hf_cache, "/runs": runs_vol})  # fmt: skip


@app.function(**FN)
def run(*a) -> list[dict]:
    return _run(*a)


@app.function(**FN, secrets=[modal.Secret.from_name("makor-api")])  # D73: keys Liran stored
def run_api(*a) -> list[dict]:  # GEMINI_API_KEY and COHERE_API_PROD_KEY, never in a file
    return _run(*a)


@app.local_entrypoint()
def main(
    adapter: str,
    variants: str = "base",
    smoke: int = 0,
    model: str = "qwen",
    k: int = 1,
    segment: str = "single",
    sampling: bool = False,
    search: str = "r3",
    split: str = "dev",
):
    assert (split == "sealed") == SEALED, "set MAKOR_SPLIT=sealed for --split sealed, only then"
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    tag = f"{time.strftime('%Y%m%d-%H%M')}-{sha.stdout.strip()}-{model}"
    tag += ("" if segment == "single" else f"-{segment}") + ("-smoke" if smoke else "")
    tag += "-samp" if sampling else ""  # D66: model-card sampling per mode
    tag += "" if variants == "base" else "-" + variants.replace(",", "+")  # parallel jobs differ
    tag += f"-{search}-{adapter.replace('/', '_')}"  # D73: one run per search stack
    tag += "-SEALED" if split == "sealed" else ""
    fn = run_api if search == "api" else run
    recs = fn.remote(adapter, variants.split(","), tag, smoke, model, k, segment, sampling, search,
                     split)  # fmt: skip
    out = PROC / ("test/harness" if split == "sealed" else "harness") / f"r2-{tag}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(recs)} records to {out}; config {json.dumps(CFG | {'k': k})}")
