"""In-memory last-prompt-token hidden state from a vLLM 0.34.0 generate engine (D89, build #1).

The idea of vLLM PR #57185, as a minimal patch instead of a source build: for a request whose
SamplingParams carry `extra_args={FLAG: True}` (max_tokens=1), the model runner copies the row of
the model's final hidden states at the request's last prompt position, in the step where its
prefill completes (so chunked prefill is fine), and the scheduler returns it in the finished
output's `kv_transfer_params[KEY]` (float32 bytes). Other requests pay nothing: no copy, no
disk write, no connector, no speculator slot, so CUDA graphs and chunked prefill stay on.

vLLM's Qwen3.5 forward returns the states after the final norm (as HF `last_hidden_state`), so
the client applies only L2 (`vector`). `zc_rmsnorm` is the zero-centred norm x/rms * (1 + w) the
PoC applied to its pre-norm layer-32 states, kept for that path and the self-check.

Loaded in every vLLM process as a general plugin (pyproject entry point `vllm.general_plugins`),
so it also patches the engine-core process. Pinned to vLLM 0.34.0's V2 model runner; `register`
refuses other versions. A flagged request that finishes without a vector raises in `vector`.
"""

import numpy as np

FLAG = "makor_last_hidden"  # SamplingParams.extra_args key that opts a request in
KEY = "makor_last_hidden_state"  # kv_transfer_params key of the returned vector (float32 bytes)
VLLM_VERSION = "0.34.0"


# ---------------------------------------------------------------- pure helpers (CPU-tested)


def final_rows(req_ids, flagged, idx_mapping, num_computed, num_scheduled, prompt_len,
               query_start_loc) -> dict[str, int]:  # fmt: skip
    """req_id -> row of the flattened batch holding its last prompt token, for flagged
    requests whose prefill completes in this step (a non-final chunk gives no row)."""
    rows = {}
    for i, rid in enumerate(req_ids):
        if rid in flagged and num_computed[i] + num_scheduled[i] == prompt_len[idx_mapping[i]]:
            rows[rid] = int(query_start_loc[i + 1]) - 1
    return rows


def zc_rmsnorm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    """Qwen3.5's zero-centred RMSNorm: x / rms(x) * (1 + w)."""
    x = np.asarray(x, dtype=np.float64)
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * (1 + np.asarray(w, np.float64))


def l2(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def pack(v) -> bytes:
    return np.asarray(v, dtype=np.float32).tobytes()


def unpack(b: bytes) -> np.ndarray:
    return np.frombuffer(b, dtype=np.float32).copy()


def vector(out, hidden_size: int | None = None) -> np.ndarray:
    """L2-normalised search vector of a finished vLLM RequestOutput; raises if it is missing,
    the wrong size or non-finite (fail closed)."""
    kv = getattr(out, "kv_transfer_params", None) or {}
    if KEY not in kv:
        raise RuntimeError(f"request {out.request_id}: no last hidden state (patch not active?)")
    v = unpack(kv[KEY])
    if (hidden_size and len(v) != hidden_size) or not np.isfinite(v).all():
        raise RuntimeError(f"request {out.request_id}: bad hidden state (len {len(v)})")
    return l2(v)


def search_params(**kw):
    """SamplingParams of a search request: one greedy token, vector returned."""
    from vllm import SamplingParams

    return SamplingParams(max_tokens=1, temperature=0, extra_args={FLAG: True}, **kw)


# ---------------------------------------------------------------- the patch (GPU, vLLM 0.34.0)


def _wants(sp) -> bool:
    return bool(sp is not None and (sp.extra_args or {}).get(FLAG))


def register() -> None:
    """vLLM general-plugin entry: patch the V2 model runner, its AsyncOutput and the scheduler.
    Idempotent (vLLM may load plugins more than once per process)."""
    import torch
    import vllm

    if vllm.__version__ != VLLM_VERSION:
        raise RuntimeError(f"slim.serve.lasthidden is pinned to vLLM {VLLM_VERSION}, "
                           f"got {vllm.__version__}")  # fmt: skip
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.worker.gpu import async_utils
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    if getattr(GPUModelRunner, "_makor_patched", False):
        return
    GPUModelRunner._makor_patched = True

    add0, remove0, sample0 = (GPUModelRunner.add_requests, GPUModelRunner._remove_request,
                              GPUModelRunner.sample_tokens)  # fmt: skip
    get0, update0 = async_utils.AsyncOutput.get_output, Scheduler.update_from_output

    def add_requests(self, scheduler_output):
        add0(self, scheduler_output)
        ids = self.__dict__.setdefault("_makor_ids", set())
        for r in scheduler_output.scheduled_new_reqs:
            if _wants(r.sampling_params):
                ids.add(r.req_id)

    def _remove_request(self, req_id):
        self.__dict__.setdefault("_makor_ids", set()).discard(req_id)
        return remove0(self, req_id)

    def sample_tokens(self, grammar_output):
        st, ids = self.execute_model_state, self.__dict__.get("_makor_ids")
        grab = None
        if st is not None and ids and st.hidden_states is not None:
            b = st.input_batch
            rows = final_rows(b.req_ids, ids, b.idx_mapping_np, b.num_computed_tokens_np,
                              b.num_scheduled_tokens, self.req_states.prompt_len.np,
                              b.query_start_loc_np)  # fmt: skip
            if rows:  # gather + D2H on the main stream, before the buffer can be reused
                with torch.inference_mode():
                    g = st.hidden_states[list(rows.values())]
                    cpu = torch.empty(g.shape, dtype=g.dtype, pin_memory=True)
                    cpu.copy_(g, non_blocking=True)
                ev = torch.cuda.Event()
                ev.record()
                grab = (list(rows), cpu, ev)
        out = sample0(self, grammar_output)
        if grab is not None:
            if out is None:
                raise RuntimeError("makor_last_hidden: no output to attach the vectors to")
            out._makor_grab = grab
            if not isinstance(out, async_utils.AsyncOutput):  # synchronous output object
                _attach(out, grab)
        return out

    def _attach(mro, grab):
        ids, cpu, ev = grab
        ev.synchronize()
        x = cpu.float().numpy()
        mro.makor_hidden = {rid: pack(x[i]) for i, rid in enumerate(ids)}

    def get_output(self):
        mro = get0(self)
        grab = self.__dict__.pop("_makor_grab", None)
        if grab is not None:
            _attach(mro, grab)
        return mro

    def update_from_output(self, scheduler_output, model_runner_output):
        outs = update0(self, scheduler_output, model_runner_output)
        hid = getattr(model_runner_output, "makor_hidden", None)
        if hid:
            for eco in outs.values():
                for o in eco.outputs:
                    if o.request_id in hid and o.finish_reason is not None:
                        o.kv_transfer_params = {**(o.kv_transfer_params or {}),
                                                KEY: hid[o.request_id]}  # fmt: skip
        return outs

    GPUModelRunner.add_requests = add_requests
    GPUModelRunner._remove_request = _remove_request
    GPUModelRunner.sample_tokens = sample_tokens
    async_utils.AsyncOutput.get_output = get_output
    Scheduler.update_from_output = update_from_output
