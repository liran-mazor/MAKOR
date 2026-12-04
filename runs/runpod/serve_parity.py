# Paper 3 parity run (D89, exploratory, dev only): the 4B page-image search LoRA
# (vision_pilot/pilot-35-4b) encodes every dev question and every page of the dev reports two
# ways, HF transformers + PEFT (reference, bf16, batch 1) and the one-engine vLLM 0.34.0 build
# (slim.serve: in-memory last hidden state, LoRA canary). Writes vectors + timing to OUT; the
# scoring (r@10, paired bootstrap) runs locally: uv run python -m slim.eval.serve_parity.
# On the pod (runs/runpod/serve_parity.sh ships it):
#   python serve_parity.py render | vllm | hf     [--smoke]
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

VISION_FP32 = os.environ.get("VISION_FP32", "1") == "1"  # D89 build #2 (0 = build #1, bf16)

IN, OUT = Path("/app/inputs"), Path("/out")
PAGES = Path("/app/pages")
ADAPTER = "/app/adapter"
CFG = {"model": "Qwen/Qwen3.5-4B", "revision": "main", "dtype": "bfloat16", "attn": "sdpa",
       "query_instruction": "Retrieve relevant documents for the query.", "query_max_len": 512,
       "dpi": 150, "max_pixels": 1048576, "min_pixels": 4096, "seed": 0,
       "vision_fp32": VISION_FP32}  # fmt: skip
ENGINE = {"dtype": "bfloat16", "max_model_len": 4096, "max_num_seqs": 128,
          "gpu_memory_utilization": 0.85, "max_loras": 1, "max_lora_rank": 32, "seed": 0,
          "limit_mm_per_prompt": {"image": 1, "video": 0}}  # fmt: skip


def inputs(smoke: bool):
    d = json.loads((IN / "dev.json").read_text(encoding="utf-8"))
    qs, pages = d["questions"], [f"{f}_p{n}" for f, k in sorted(d["pages"].items())
                                 for n in range(1, k + 1)]  # fmt: skip
    if smoke:
        f0 = sorted(d["pages"])[0]
        qs = [q for q in qs if q["filing"] == f0]
        pages = [p for p in pages if p.rsplit("_p", 1)[0] == f0][:24]
    return qs, pages


class GpuPeak:
    """Device memory peak from nvidia-smi every 0.2 s (the engine core is another process)."""

    def __init__(self):
        import threading

        self.mib, self.stop = 0, False
        threading.Thread(target=self.poll, daemon=True).start()

    def poll(self):
        while not self.stop:
            r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,"
                                "nounits"], capture_output=True, text=True)  # fmt: skip
            try:
                self.mib = max(self.mib, int(r.stdout.split()[0]))
            except (ValueError, IndexError):
                pass
            time.sleep(0.2)


def render(smoke: bool) -> None:
    from slim.train.vision_lora import page_num
    from slim.train.vision_lora import render as rnd

    _, pages = inputs(smoke)
    need = {}
    for p in pages:
        need.setdefault(p.rsplit("_p", 1)[0], []).append(page_num(p))
    t = time.time()
    rnd(need, IN / "pdfs", CFG, PAGES, procs=os.cpu_count() or 4)
    print(f"rendered {len(pages)} pages in {time.time() - t:.0f} s", flush=True)


def save(name: str, Q, P, meta: dict, qs, pages) -> None:
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "q.npy", np.asarray(Q, dtype=np.float32))
    np.save(d / "p.npy", np.asarray(P, dtype=np.float32))
    (d / "ids.json").write_text(json.dumps({"q": [q["id"] for q in qs], "p": pages}))
    (d / "meta.json").write_text(json.dumps(meta, indent=1))


def run_vllm(smoke: bool) -> None:
    import torch
    import vllm
    from PIL import Image
    from vllm import SamplingParams
    from vllm.lora.request import LoRARequest

    from slim.serve import engine as eng
    from slim.serve import lasthidden as lh
    from slim.train.vision_lora import GEN, PAGE_INSTR

    qs, pages = inputs(smoke)
    peak = GpuPeak()
    t0 = time.time()
    llm, loras, canary = eng.start(
        CFG["model"], {"search": ADAPTER}, vision_fp32=VISION_FP32, **ENGINE
    )
    t_load = time.time() - t0
    search = loras["search"]
    vc = llm.llm_engine.vllm_config
    cfg_seen = {"cudagraph_mode": str(vc.compilation_config.cudagraph_mode),
                "enforce_eager": vc.model_config.enforce_eager,
                "chunked_prefill": vc.scheduler_config.enable_chunked_prefill,
                "max_num_batched_tokens": vc.scheduler_config.max_num_batched_tokens,
                "prefix_caching": vc.cache_config.enable_prefix_caching,
                "async_scheduling": getattr(vc.scheduler_config, "async_scheduling", None),
                "model_runner_v2": getattr(vc, "use_v2_model_runner", None)}  # fmt: skip
    print("engine", json.dumps(cfg_seen), "canary", canary, flush=True)
    # the PEFT adapter as saved (keys without `model.`) must fail the canary (fail closed)
    try:
        eng.run_canary(llm, {"raw": LoRARequest("raw", 9, ADAPTER)})
        raw = {"refused": False}
    except RuntimeError as e:
        raw = {"refused": True, "error": str(e)[:300]}
    print("raw adapter", raw, flush=True)
    tok = llm.get_tokenizer()

    def chat(instr, content):
        conv = [{"role": "system", "content": [{"type": "text", "text": instr}]},
                {"role": "user", "content": content}]  # fmt: skip
        return tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=False) + GEN

    q_prompts = [chat(CFG["query_instruction"], [{"type": "text", "text": q["question"]}])
                 for q in qs]  # fmt: skip
    page_prompt = chat(PAGE_INSTR, [{"type": "image"}])

    def page_req(p):
        return {
            "prompt": page_prompt,
            "multi_modal_data": {"image": Image.open(PAGES / f"{p}.png").convert("RGB")},
        }

    sp = lh.search_params()
    # warmup (LoRA kernel JIT, first multimodal batch), not timed
    llm.generate([page_req(p) for p in pages[:8]] + q_prompts[:8], [sp] * (8 + min(8, len(qs))),
                 lora_request=search, use_tqdm=False)  # fmt: skip
    torch.cuda.synchronize()
    t = time.time()
    qo = llm.generate(q_prompts, [sp] * len(qs), lora_request=search, use_tqdm=False)
    t_q = time.time() - t
    Q = eng.as_matrix(qo)
    P, p_tokens, t_p, CH = [], [], 0.0, 512  # pages in chunks: PIL images stay bounded in RAM
    for i in range(0, len(pages), CH):
        reqs = [page_req(p) for p in pages[i : i + CH]]
        t = time.time()
        po = llm.generate(reqs, [sp] * len(reqs), lora_request=search, use_tqdm=False)
        t_p += time.time() - t
        P.append(eng.as_matrix(po))
        p_tokens += [len(o.prompt_token_ids) for o in po]
        print(f"pages {i + len(reqs)}/{len(pages)} {t_p:.0f} s", flush=True)
    P = np.concatenate(P)
    # mixed batch: generations ride along with search requests, unchanged and without vectors
    gq = ["מהו הון עצמי של חברה? ענה בשני משפטים.", "Name three Israeli banks."]
    gp = [tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
          add_generation_prompt=True, enable_thinking=False) for q in gq]  # fmt: skip
    sg = SamplingParams(max_tokens=48, temperature=0)
    alone = llm.generate(gp, [sg] * 2, use_tqdm=False)
    mixed = llm.generate([page_req(p) for p in pages[:16]] + gp, [sp] * 16 + [sg] * 2,
                         lora_request=[search] * 16 + [None] * 2, use_tqdm=False)  # fmt: skip
    Pm = eng.as_matrix(mixed[:16])
    mix = {"gen_identical": [a.outputs[0].text == b.outputs[0].text
                             for a, b in zip(alone, mixed[16:], strict=True)],
           "gen_has_vector": [lh.KEY in (o.kv_transfer_params or {}) for o in mixed[16:]],
           "pages_cos_mixed_vs_alone_min": float((Pm * P[:16]).sum(1).min())}  # fmt: skip
    print("mixed", mix, flush=True)
    meta = {"engine": "vllm", "vision_fp32": VISION_FP32, "vllm": vllm.__version__,
            "torch": torch.__version__,
            "engine_kwargs": ENGINE, "engine_config": cfg_seen, "canary": canary,
            "raw_adapter_canary": raw, "mixed": mix, "load_s": round(t_load, 1),
            "queries_s": round(t_q, 2), "pages_s": round(t_p, 2), "n_q": len(qs),
            "n_p": len(pages), "q_tokens": [len(o.prompt_token_ids) for o in qo],
            "p_tokens": p_tokens, "peak_gpu_used_gib": round(peak.mib / 1024, 2),
            "gpu": torch.cuda.get_device_name(), "smoke": smoke}  # fmt: skip
    save("vllm", Q, P, meta, qs, pages)
    print("vllm done", {k: meta[k] for k in ("queries_s", "pages_s", "load_s")}, flush=True)


def run_hf(smoke: bool) -> None:
    import peft
    import torch
    import transformers
    from peft import PeftModel

    from slim.train.vision_lora import Encoder

    qs, pages = inputs(smoke)
    torch.manual_seed(0)
    t0 = time.time()
    enc = Encoder(CFG, PAGES)
    model = PeftModel.from_pretrained(enc.model, ADAPTER)
    model.eval()
    t_load = time.time() - t0

    def one(x):
        return enc.encode(x, model)[0].cpu().numpy(), int(x["input_ids"].shape[1])

    # batch 1: no padding; bf16 autocast would undo the fp32 tower (build #2)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=not VISION_FP32):
        for p in pages[:4]:  # warmup
            one(enc.inputs(pages=[p]))
        torch.cuda.synchronize()
        t = time.time()
        qv = [one(enc.inputs(questions=[q["question"]])) for q in qs]
        torch.cuda.synchronize()
        t_q = time.time() - t
        t, pv = time.time(), []
        for i, p in enumerate(pages):
            pv.append(one(enc.inputs(pages=[p])))
            if i % 500 == 0:
                print(f"hf pages {i}/{len(pages)} {time.time() - t:.0f} s", flush=True)
        torch.cuda.synchronize()
        t_p = time.time() - t
    meta = {"engine": "hf", "vision_fp32": VISION_FP32, "visual_dtype": str(enc.model.visual.dtype),
            "torch": torch.__version__, "transformers": transformers.__version__,
            "peft": peft.__version__, "batch": 1, "load_s": round(t_load, 1),
            "queries_s": round(t_q, 2), "pages_s": round(t_p, 2), "n_q": len(qs),
            "n_p": len(pages), "q_tokens": [n for _, n in qv], "p_tokens": [n for _, n in pv],
            "max_mem_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "gpu": torch.cuda.get_device_name(), "smoke": smoke}  # fmt: skip
    save("hf", [v for v, _ in qv], [v for v, _ in pv], meta, qs, pages)
    print("hf done", {k: meta[k] for k in ("queries_s", "pages_s", "load_s")}, flush=True)


if __name__ == "__main__":
    smoke = "--smoke" in sys.argv
    if smoke:
        OUT = OUT / "smoke"
    {"render": render, "vllm": run_vllm, "hf": run_hf}[sys.argv[1]](smoke)
