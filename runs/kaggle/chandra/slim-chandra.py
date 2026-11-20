# Chandra-OCR-2 (datalab-to/chandra-ocr-2) on chart / image-only pages (D25), vision test arm.
# Pages rendered at 150 dpi from the filings, prompt_type="ocr_layout", one markdown file per page.
import glob
import json
import os
import subprocess
import sys
import time

subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "chandra-ocr[hf]", "pypdfium2"], check=True
)
import pypdfium2 as pdfium
import torch
from chandra.model.hf import generate_hf
from chandra.model.schema import BatchInputItem
from chandra.output import parse_markdown
from transformers import AutoModelForImageTextToText, AutoProcessor

PAGES = [
    "harelinvest_2025_FY_p39",
    "harelinvest_2025_FY_p72",
    "harelinvest_2025_FY_p161",
    "libra_2025_FY_p22",
    "libra_2025_FY_p30",
    "libra_2025_FY_p86",
    "libra_2025_FY_p87",
    "libra_2025_FY_p90",
    "menoraholdings_2025_FY_p37",
    "menoraholdings_2025_FY_p42",
    "menoraholdings_2025_FY_p140",
    "menoraholdings_2025_FY_p160",
    "menoraholdings_2025_FY_p174",
    "migdal_2025_FY_p107",
    "migdal_2025_FY_p109",
    "phoenix_2025_FY_p98",
    "phoenix_2025_FY_p180",
    "phoenix_2025_FY_p280",
    "phoenix_2025_FY_p290",
    "poalim_2025_FY_p38",
    "poalim_2025_FY_p50",
    "poalim_2025_FY_p91",
]
pdfs = {
    os.path.splitext(os.path.basename(p))[0]: p
    for p in glob.glob("/kaggle/input/**/*.pdf", recursive=True)
}
out = "/kaggle/working/chandra"
os.makedirs(out, exist_ok=True)


def load(dtype):
    m = AutoModelForImageTextToText.from_pretrained(
        "datalab-to/chandra-ocr-2", dtype=dtype, device_map="auto"
    )
    m.eval()
    m.processor = AutoProcessor.from_pretrained("datalab-to/chandra-ocr-2")
    m.processor.tokenizer.padding_side = "left"
    return m


def run(model, pid):
    stem, n = pid.rsplit("_p", 1)
    img = pdfium.PdfDocument(pdfs[stem])[int(n) - 1].render(scale=150 / 72).to_pil()
    raw = generate_hf([BatchInputItem(image=img, prompt_type="ocr_layout")], model)[0].raw
    return parse_markdown(raw)


print(torch.cuda.device_count(), "gpus", torch.__version__, flush=True)
dtype = torch.float16
model = load(dtype)
timing = []
for i, pid in enumerate(PAGES):
    t0 = time.time()
    md = run(model, pid)
    if i == 0 and len(md.strip()) < 50 and dtype == torch.float16:
        print("fp16 output looks broken, reloading in fp32", flush=True)
        del model
        torch.cuda.empty_cache()
        dtype = torch.float32
        model = load(dtype)
        t0 = time.time()
        md = run(model, pid)
    dt = time.time() - t0
    open(f"{out}/{pid}.md", "w", encoding="utf-8").write(md)
    timing.append({"page": pid, "seconds": round(dt, 1), "chars": len(md)})
    print(i + 1, pid, f"{dt:.0f}s", len(md), flush=True)
json.dump({"dtype": str(dtype), "timing": timing}, open(f"{out}/_timing.json", "w"))
