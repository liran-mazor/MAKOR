# Paper 3 parity follow-up (D89, exploratory): where does the page-vector drift between HF+PEFT
# and the vLLM build come from? Re-encodes 50 pages (the 40 with the lowest HF-vs-vLLM cosine in
# serve_parity/dev_heldout + 10 random) through HF under several numeric settings and saves the
# vectors; scoring against the saved HF and vLLM vectors runs locally (vision_drift.sh).
# Same environment as serve_parity (vLLM 0.34.0 install: torch 2.14, transformers 5.22.0).
#   python vision_drift.py
import json
import time
from pathlib import Path

import numpy as np

IN, OUT, PAGES, ADAPTER = Path("/app/inputs"), Path("/out"), Path("/app/pages"), "/app/adapter"
CFG = {"model": "Qwen/Qwen3.5-4B", "revision": "main", "dtype": "bfloat16", "attn": "sdpa",
       "dpi": 150, "max_pixels": 1048576, "min_pixels": 4096, "seed": 0}  # fmt: skip


def main() -> None:
    import torch
    from peft import PeftModel

    from slim.train.vision_lora import Encoder, page_num, render

    pages = json.loads((IN / "pages.json").read_text())
    need = {}
    for p in pages:
        need.setdefault(p.rsplit("_p", 1)[0], []).append(page_num(p))
    render(need, IN / "pdfs", CFG, PAGES, procs=8)
    torch.manual_seed(0)
    enc = Encoder(CFG, PAGES)  # bf16 weights, sdpa, patch embed as matmul (the reference)
    model = PeftModel.from_pretrained(enc.model, ADAPTER).eval()
    pe = enc.model.visual.patch_embed
    matmul_fwd = pe.forward

    def run(name: str, autocast: bool) -> None:
        t, vs = time.time(), []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
            for p in pages:
                vs.append(enc.encode(enc.inputs(pages=[p]), model)[0].float().cpu().numpy())
        np.save(OUT / f"{name}.npy", np.stack(vs))
        print(name, f"{time.time() - t:.0f} s", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    run("ref", True)  # as in the parity run: bf16 model under bf16 autocast
    run("no_autocast", False)  # pure bf16, as vLLM runs it
    del pe.forward  # back to the original Conv3d patch embedding
    run("conv", True)
    pe.forward = matmul_fwd
    enc.model.visual.float()  # vision tower in fp32, language model bf16
    try:
        run("fp32_vision", False)
    except Exception as e:  # dtype mismatch at the merge is a result too
        print("fp32_vision failed:", repr(e)[:300], flush=True)
    model.float()  # everything fp32: the closest thing to exact
    run("fp32_all", False)
    (OUT / "meta.json").write_text(json.dumps({"torch": torch.__version__, "pages": pages,
                                               "gpu": torch.cuda.get_device_name()}))  # fmt: skip


if __name__ == "__main__":
    main()
