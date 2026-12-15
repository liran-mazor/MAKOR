"""Early-exit engine steps in a vLLM 0.34.0 generate engine (D89 rerank-cost test 3).

An early-exit rerank LoRA (`exit_layer` in its training config, slim.train.text_lora) is scored
after N of the model's layers: the final norm and the LM head read layer N's output. Served, a
step whose requests are all early-exit requests runs only layers 0..N-1; `slim.serve.sched`
(`makor_sched: {exit: {lora: NAME, layer: N}}`) composes such steps, and this module runs them:

- vLLM's Qwen3.5 forward loops `islice(self.layers, self.start_layer, self.end_layer)` and then
  applies the final norm, so setting `end_layer = N` for the step gives norm(layer N's output),
  the state the HF side trains and scores on.
- The compiled forward and its CUDA graphs were traced at full depth, so the step must take the
  eager forward: the one line `skip_compiled = False` of `GPUModelRunner.execute_model` reads
  the step's kind instead (vLLM's own switch for steps that cannot use the compiled graph; it
  also turns the step's CUDA graph off).
- A step mixing the two kinds raises: a full-depth request must never be cut, nor the reverse.

The upper layers' KV and recurrent state of an early-exit request are never written. Nothing
reads them: its blocks are cached under its LoRA's name, which only early-exit requests carry
(a flagged request without the LoRA must set its own `cache_salt`).

vLLM general plugin (pyproject entry point), active only when env `MAKOR_EARLY_EXIT=1`
(`slim.serve.replay` sets it for a variant with `makor_sched.exit` before the engine starts).
Pinned to vLLM 0.34.0's V2 model runner; refuses any other version or source.
"""

import os
import re

from slim.serve import sched

ENV = "MAKOR_EARLY_EXIT"
VLLM_VERSION = "0.34.0"
EAGER = re.compile(r"^(?P<i>[ \t]*)skip_compiled = False\n", re.M)


# ---------------------------------------------------------------- pure helpers (CPU-tested)


def enabled() -> bool:
    return os.environ.get(ENV) == "1"


def patch_source(src: str) -> str:
    out, k = EAGER.subn(lambda m: f"{m['i']}skip_compiled = self._makor_exit_step\n", src)
    if k != 1:
        raise RuntimeError(f"expected 1 `skip_compiled = False` in execute_model, found {k}")
    return out


def step_kind(req_ids, exit_ids: set) -> bool:
    """True for a step of early-exit requests only, False for one with none; raises on a mix."""
    n = sum(r in exit_ids for r in req_ids)
    if 0 < n < len(req_ids):
        raise RuntimeError(f"mixed step: {n} early-exit requests among {len(req_ids)}")
    return n > 0


def exit_layer(cfg: dict, depth: int) -> int:
    n = int(cfg["layer"])
    if not 0 < n <= depth:
        raise ValueError(f"exit layer {n} not in 1..{depth}")
    return n


def wrap(exec0):
    """`execute_model` around vLLM's (patched) own: an early-exit step runs with the model's
    layer count set to the exit and the eager switch on, both put back when it returns."""

    def execute_model(self, scheduler_output, intermediate_tensors=None, dummy_run=False, **kw):
        cfg = (self.vllm_config.additional_config or {}).get("makor_sched", {})
        if not cfg.get("exit") or dummy_run:
            return exec0(self, scheduler_output, intermediate_tensors, dummy_run, **kw)
        ids = self.__dict__.setdefault("_makor_exit_ids", set())
        ids.difference_update(scheduler_output.finished_req_ids)
        for r in scheduler_output.scheduled_new_reqs:
            name = r.lora_request.lora_name if r.lora_request is not None else None
            if sched.is_exit(cfg, name, getattr(r.sampling_params, "extra_args", None)):
                ids.add(r.req_id)
        if not step_kind(scheduler_output.num_scheduled_tokens, ids):
            return exec0(self, scheduler_output, intermediate_tensors, dummy_run, **kw)
        lm = self.model.language_model.model  # Qwen3_5Model: layers, end_layer, norm
        full = lm.end_layer
        lm.end_layer = exit_layer(cfg["exit"], len(lm.layers))
        self._makor_exit_step = True
        try:  # the forward runs inside execute_model; sampling reads its hidden states later
            return exec0(self, scheduler_output, intermediate_tensors, dummy_run, **kw)
        finally:
            lm.end_layer, self._makor_exit_step = full, False

    return execute_model


# ---------------------------------------------------------------- the patch (GPU, vLLM 0.34.0)


def register() -> None:
    """vLLM general-plugin entry. Idempotent (vLLM may load plugins more than once)."""
    if not enabled():
        return
    import inspect
    import textwrap

    import vllm

    if vllm.__version__ != VLLM_VERSION:
        raise RuntimeError(
            f"slim.serve.earlyexit is pinned to vLLM {VLLM_VERSION}, got {vllm.__version__}"
        )
    from vllm.v1.worker.gpu import model_runner as m

    runner = m.GPUModelRunner
    if getattr(runner, "_makor_exit_patched", False):
        return
    runner._makor_exit_patched = True
    ns: dict = {}
    src = patch_source(textwrap.dedent(inspect.getsource(runner.execute_model)))
    exec(compile(src, m.__file__, "exec"), m.__dict__, ns)  # noqa: S102 (vLLM's own source, patched)
    runner._makor_exit_step = False
    runner.execute_model = wrap(ns["execute_model"])
