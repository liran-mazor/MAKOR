# Vision LoRA pilot A (docs/notes/vision_pilot_plan.md): Qwen3-VL-Embedding-2B + LoRA on a Kaggle T4,
# fp16 (no bf16 on sm75). The code (vision_lora.py), config and data (train/held-out rows, hard
# negatives, the 18 report PDFs) come in the private dataset liranmazor/slim-vision-pilot, so what
# runs here is exactly the repo's slim.train.vision_lora. Never reads the sealed test split.
# Out: /kaggle/working/out/{base,lora}/ranked.json.gz, adapter/, ckpt/state.pt, history.json,
# meta.json, log.txt. Resume: attach this kernel's earlier output as a kernel source; its
# ckpt/state.pt is picked up.
import glob
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

SMOKE = False
T0 = time.time()
TMP = Path("/kaggle/temp")
OUT = Path("/kaggle/working/out" + ("-smoke" if SMOKE else ""))

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.23.0", "peft==0.22.0",
                "accelerate", "pymupdf==1.28.2"], check=True)  # fmt: skip
print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout, flush=True)
print(
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import torch, transformers; print(torch.__version__, transformers.__version__)",
        ],
        capture_output=True,
        text=True,
    ).stdout,
    flush=True,
)

IN = Path(glob.glob("/kaggle/input/**/vision_lora.py", recursive=True)[0]).parent
src = TMP / "src/slim/train"
src.mkdir(parents=True, exist_ok=True)
shutil.copy(IN / "vision_lora.py", src)
for f in ("src/slim/__init__.py", "src/slim/train/__init__.py"):
    (TMP / f).write_text("")
data = TMP / "data"
(data / "pdfs").mkdir(parents=True, exist_ok=True)
for f in ("rows.jsonl", "negs.jsonl"):
    shutil.copy(IN / f, data)
for p in IN.glob("*.pdf"):
    shutil.copy(p, data / "pdfs")
cfg = yaml.safe_load((IN / "pilot-2b.yaml").read_text())
cfg["cache_dir"] = str(TMP / "pages")
prev = [p for p in glob.glob("/kaggle/input/**/ckpt/state.pt", recursive=True)]
if prev:
    cfg["resume_from"] = prev[0]
    print("resume from", prev[0], flush=True)
(TMP / "cfg.yaml").write_text(yaml.safe_dump(cfg))

env = dict(
    os.environ, PYTHONPATH=str(TMP / "src"), PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
)
cmd = [sys.executable, "-m", "slim.train.vision_lora", "run", str(TMP / "cfg.yaml"),
       "--data", str(data), "--out", str(OUT)] + (["--smoke"] if SMOKE else [])  # fmt: skip
OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "log.txt", "w") as log:
    p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="", flush=True)
        log.write(line)
        log.flush()
    rc = p.wait()
print("exit", rc, "total", round(time.time() - T0), "s", flush=True)
