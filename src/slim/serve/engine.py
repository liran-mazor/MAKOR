"""One vLLM generate engine for paper 3 (D89): search vectors via `slim.serve.lasthidden`, LoRA
adapters renamed for vLLM, and the fail-closed LoRA canary at every start.

    llm, adapters, canary = start(model, {"search": "path/to/peft_adapter"}, **engine_kwargs)
"""

from pathlib import Path

import numpy as np

from slim.serve import adapters as ad
from slim.serve import lasthidden as lh
from slim.serve import vision_fp32 as vf

CANARY_TEXT = "מה היה הרווח הנקי של החברה ברבעון השני?"  # fixed canary input


def canary_prompt(tok) -> str:
    conv = [{"role": "system", "content": [{"type": "text", "text": "Canary."}]},
            {"role": "user", "content": [{"type": "text", "text": CANARY_TEXT}]}]  # fmt: skip
    return tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)


def run_canary(llm, loras: dict) -> dict:
    """The canary vector with each adapter vs with none; raises unless every adapter moves it.
    Also fails if the hidden-state patch is not active (no vector comes back)."""
    tok = llm.get_tokenizer()
    p = canary_prompt(tok)
    names = list(loras)
    n = len(names) + 1
    reqs = [None] + [loras[k] for k in names]
    outs = llm.generate([p] * n, [lh.search_params()] * n, lora_request=reqs, use_tqdm=False)
    vecs = [lh.vector(o) for o in outs]
    return ad.canary(vecs[0], dict(zip(names, vecs[1:], strict=True)))


def start(model: str, peft_adapters: dict[str, str], workdir: str = "/tmp/vllm_adapters",
          vision_fp32: bool = False, **kw):  # fmt: skip
    """LLM with LoRA enabled, every adapter renamed for vLLM and canary-checked; raises (after
    shutting the engine down) if any adapter leaves the output unchanged. `vision_fp32` runs the
    vision tower in fp32 (`slim.serve.vision_fp32`) and fails closed if it did not take."""
    import os

    from vllm import LLM
    from vllm.lora.request import LoRARequest

    if vision_fp32:  # set before the engine-core process starts, so its plugin sees it
        os.environ[vf.ENV] = "1"
        # apply_model ships `vf.tower_dtype` (our own function) to the local engine by pickle
        os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
        kw.setdefault("mm_encoder_attn_backend", "TORCH_SDPA")
        vf.register()
    lh.register()  # this process; the engine-core process loads it as a vLLM plugin
    llm = LLM(model=model, enable_lora=True, **kw)
    if vision_fp32:
        got = llm.apply_model(vf.tower_dtype)
        if any(d != "torch.float32" for d in got):
            _shutdown(llm)
            raise RuntimeError(f"vision tower not fp32: {got}")
    loras = {n: LoRARequest(n, i + 1, str(ad.vllm_adapter(p, Path(workdir) / n)))
             for i, (n, p) in enumerate(peft_adapters.items())}  # fmt: skip
    try:
        res = run_canary(llm, loras)
    except Exception:
        _shutdown(llm)
        raise
    return llm, loras, res


def _shutdown(llm) -> None:
    try:
        llm.llm_engine.engine_core.shutdown()
    except Exception:  # noqa: BLE001 (best effort; the caller re-raises the canary error)
        pass


def as_matrix(outs) -> np.ndarray:
    return np.stack([lh.vector(o) for o in outs])
