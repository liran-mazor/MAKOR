"""Page-image vision tower in fp32 inside a bf16 vLLM 0.34.0 engine (D89, build #2).

The D89 drift check found that bf16 rounding in the vision tower moves page vectors, in HF and in
vLLM alike (vLLM a little further from exact); the tower in fp32 brings both to cos 0.9999 of an
all-fp32 run. So both engines run the tower in fp32 and the language model in bf16.

vLLM general plugin (pyproject entry point), active only when env `MAKOR_VISION_FP32=1` (set by
`slim.serve.engine.start` before the engine forks). Right after `Qwen3_VisionTransformer` loads
its bf16 weights it casts itself to fp32 (as HF `.visual.float()`), so its `dtype` property and
inputs are fp32, and its output is cast back to the engine dtype before the merge into the text
embeddings.
fp32 needs a ViT attention backend that supports it: start the engine with
`mm_encoder_attn_backend="TORCH_SDPA"`. `tower_dtype` (via `LLM.apply_model`) checks it took.
"""

import os

ENV = "MAKOR_VISION_FP32"


def enabled() -> bool:
    return os.environ.get(ENV) == "1"


def register() -> None:
    if not enabled():
        return
    from vllm.model_executor.models import qwen3_vl

    vt = qwen3_vl.Qwen3_VisionTransformer
    if getattr(vt, "_makor_fp32", False):
        return
    vt._makor_fp32 = True
    load0, fwd0 = vt.load_weights, vt.forward

    def load_weights(self, weights):
        loaded = load0(self, weights)
        self._makor_out_dtype = self.dtype  # the engine dtype the merge expects
        self.float()
        return loaded

    def forward(self, *a, **kw):
        return fwd0(self, *a, **kw).to(self._makor_out_dtype)

    vt.load_weights, vt.forward = load_weights, forward


def tower_dtype(model) -> str:
    """For `LLM.apply_model`: the vision tower's weight dtype inside the worker."""
    return str(model.visual.dtype)
