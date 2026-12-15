"""Search-aware scheduling for setup C's one engine (D89, serving fix tests), vLLM 0.34.0.

Problem: in one engine, a query embed or rerank that arrives while an agent prompt is being read
waits, because vLLM fills each step with running work (decodes, then the agent's prefill chunk)
before it looks at waiting requests. Four fixes, each limiting only agent prefill chunks (agent
decodes and every search request are untouched), picked per engine by
`additional_config: {makor_sched: {mode: ..., ...}}`:

- `share`  (after Orthrus, arXiv 2609.25405): while search tokens are pending, agent prefills get
  budget x agent_tokens / (agent_tokens + search_tokens) of the step, the rest is left for searches.
- `reserve`: while search tokens are pending, agent prefills leave `reserve` tokens of the step.
- `chunk`: an agent prefill takes at most `chunk` tokens per step, always.
- `first`: while search tokens are pending, agent prefills pause (agent decodes go on).
- `base`: no limit (the patched scheduler doing what vLLM does; checks the patch costs nothing).
- `limit` (optional, any mode): limited prefills take at most `limit` tokens per step in total,
  always, so every step is short (round 3: what is left of the embed wait is the step already
  running, plus the one queued ahead with async scheduling).

Searches are put ahead of agent turns in the waiting queue by `scheduling_policy: priority`
(replay gives agent turns priority 1, searches 0). A search request is any request whose LoRA is
not `agent` (the canary's no-LoRA requests count as searches). With `protect: embed` the modes
make room for query embeds only, and limit rerank prefills like agent prefills (round 2: the
round-1 logs showed embeds waiting behind other streams' reranks, not behind agent prompts).

Depth-aware steps (D89 early-exit rerank), `exit: {lora: NAME, layer: N}` in `makor_sched`: an
engine step holds either only early-exit requests (the LoRA registered as NAME, e.g. `one-rerank`,
or a request flagged `extra_args={EXIT_FLAG: True}`) or only the others, and the two kinds
alternate while both have work. `slim.serve.earlyexit` then runs the early-exit steps through the
first N layers only. Requests of the other kind are skipped in both loops (`_makor_skip`).

Patch: vLLM's `Scheduler.schedule` source, with its two `long_prefill_token_threshold` caps (running
loop, waiting loop) replaced by a call to `_makor_cap` and a `_makor_skip` check added where each
loop takes its request; refuses any other vLLM version or a source where these are not found.
`scheduler_cls: slim.serve.sched.MakorAsyncScheduler` (with `async_scheduling: true`) or
`slim.serve.sched.MakorScheduler`.
"""

import re

VLLM_VERSION = "0.34.0"
MODES = ("base", "share", "reserve", "chunk", "first")
CAP = re.compile(
    r"^(?P<i>[ \t]*)if 0 < long_prefill_token_threshold < num_new_tokens:\n"
    r"(?P=i)[ \t]+num_new_tokens = long_prefill_token_threshold\n",
    re.M,
)
CALL = (
    "{i}num_new_tokens = self._makor_cap(request, num_new_tokens, long_prefill_token_threshold)\n"
)
EXIT_FLAG = "makor_exit"  # SamplingParams.extra_args key: an early-exit request without the LoRA
RUN = re.compile(r"^(?P<i>[ \t]*)request = self\.running\[req_index\]\n", re.M)
RUN_SKIP = "{i}if self._makor_skip(request):\n{i}    req_index += 1\n{i}    continue\n"
WAIT = re.compile(r"^(?P<i>[ \t]*)request = request_queue\.peek_request\(\)\n", re.M)
WAIT_SKIP = (
    "{i}if self._makor_skip(request):\n{i}    skip_request(request_queue)\n{i}    continue\n"
)


# ---------------------------------------------------------------- pure helpers (CPU-tested)


def job(lora_name: str | None) -> str | None:
    """The job a LoRA serves: replay registers `<engine>-<job>` (e.g. `one-agent`)."""
    return lora_name.rsplit("-", 1)[-1] if lora_name else lora_name


def is_search(lora_name: str | None) -> bool:
    return job(lora_name) != "agent"


def protected(lora_name: str | None, protect: str = "search") -> bool:
    """Requests the mode makes room for: every search request (`search`), or only query embeds
    (`embed`: text and image LoRAs; then reranks are limited like agent prefills)."""
    if protect == "embed":
        return job(lora_name) in ("text", "image")
    return is_search(lora_name)


def allowance(cfg: dict, budget: int, search_tokens: int, agent_tokens: int) -> int | None:
    """Tokens agent prefill chunks may take this step in total (None: no limit)."""
    mode = cfg.get("mode", "base")
    if mode not in MODES:
        raise ValueError(f"makor_sched mode {mode!r} not in {MODES}")
    limit = cfg.get("limit")  # optional: a cap on limited prefills every step, always
    if mode in ("base", "chunk") or search_tokens <= 0:
        a = None
    elif mode == "first":
        a = 0
    elif mode == "reserve":
        a = max(0, budget - int(cfg["reserve"]))
    else:
        a = budget * agent_tokens // (agent_tokens + search_tokens)  # share
    if limit is None:
        return a
    return int(limit) if a is None else min(a, int(limit))


def cap(cfg: dict, n: int, threshold: int, agent_prefill: bool, left: int | None,
        waiting: bool) -> tuple[int, int | None]:  # fmt: skip
    """(tokens to schedule, allowance left) for one request. vLLM's own long-prefill cap first;
    then, for an agent prefill chunk only, the mode's limit. The waiting loop asserts > 0, so an
    admission gets at least 1 token (the hybrid model's block alignment then drops it to 0 and
    vLLM stops admitting for this step, as it does on its own)."""
    if 0 < threshold < n:
        n = threshold
    if not agent_prefill:
        return n, left
    if cfg.get("mode") == "chunk":
        n = min(n, int(cfg["chunk"]))
    if left is not None:
        n = min(n, left)
        left -= n
    return (max(n, 1) if waiting else n), left


def pending(req) -> int:
    """Prompt tokens a request still has to read (0 once it decodes)."""
    return max(0, req.num_tokens - 1 - req.num_computed_tokens)


def is_exit(cfg: dict, lora_name: str | None, extra_args: dict | None) -> bool:
    """Early-exit requests: the exit LoRA's, and any request carrying the flag."""
    ex = cfg.get("exit")
    return bool(ex) and (lora_name == ex["lora"] or bool((extra_args or {}).get(EXIT_FLAG)))


def has_work(req) -> bool:
    """False once a request's last token is scheduled: async scheduling keeps it in `running`
    until its output arrives (vLLM's own test in the running loop)."""
    return not (
        req.num_output_placeholders > 0
        and req.num_computed_tokens + 2 - req.num_output_placeholders
        >= req.num_prompt_tokens + req.max_tokens
    )


def exit_step(prev: bool, n_exit: int, n_other: int) -> bool:
    """Whether this step is an early-exit step, given the previous step's kind and how many
    requests of each kind have work: the kinds alternate while both have work."""
    return n_exit > 0 and (n_other == 0 or not prev)


def patch_source(src: str) -> str:
    out, k = CAP.subn(lambda m: CALL.format(i=m["i"]), src)
    if k != 2:
        raise RuntimeError(f"expected 2 long-prefill caps in Scheduler.schedule, found {k}")
    for what, pat, add in (("running", RUN, RUN_SKIP), ("waiting", WAIT, WAIT_SKIP)):
        out, k = pat.subn(lambda m, add=add: m[0] + add.format(i=m["i"]), out)
        if k != 1:
            raise RuntimeError(f"expected 1 {what}-loop request in Scheduler.schedule, found {k}")
    return out


# ---------------------------------------------------------------- vLLM classes (GPU)


def _build(async_: bool):
    import inspect
    import textwrap

    import vllm
    from vllm.v1.core.sched import scheduler as m

    if vllm.__version__ != VLLM_VERSION:
        raise RuntimeError(
            f"slim.serve.sched is pinned to vLLM {VLLM_VERSION}, got {vllm.__version__}"
        )
    if async_:
        from vllm.v1.core.sched.async_scheduler import AsyncScheduler as parent
    else:
        parent = m.Scheduler
    ns: dict = {}
    src = patch_source(textwrap.dedent(inspect.getsource(m.Scheduler.schedule)))
    exec(compile(src, m.__file__, "exec"), m.__dict__, ns)  # noqa: S102 (vLLM's own source, patched)

    def name(req):
        return req.lora_request.lora_name if req.lora_request is not None else None

    def early(cfg, req):
        return is_exit(cfg, name(req), getattr(req.sampling_params, "extra_args", None))

    class Makor(parent):
        _schedule = ns["schedule"]
        _makor_exit = None  # this step's kind under depth-aware steps: True early-exit, False full

        def schedule(self, *a, **kw):
            cfg = (self.vllm_config.additional_config or {}).get("makor_sched", {})
            reqs = [*self.waiting, *self.running]
            p = cfg.get("protect", "search")
            s = sum(pending(r) for r in reqs if protected(name(r), p))
            g = sum(pending(r) for r in reqs if not protected(name(r), p))
            self._makor_cfg = cfg
            self._makor_left = allowance(cfg, self.max_num_scheduled_tokens, s, g)
            self._makor_waiting = set(id(r) for r in self.waiting)
            if cfg.get("exit"):
                kinds = [early(cfg, r) for r in reqs if has_work(r)]
                n = sum(kinds)
                self._makor_exit = exit_step(bool(self._makor_exit), n, len(kinds) - n)
            return self._schedule(*a, **kw)

        def _makor_skip(self, request) -> bool:
            """Depth-aware steps: a request of the other kind waits for a step of its own."""
            kind = self._makor_exit
            return kind is not None and early(self._makor_cfg, request) != kind

        def _makor_cap(self, request, n, threshold):
            p = self._makor_cfg.get("protect", "search")
            agent_prefill = not protected(name(request), p) and pending(request) > 0
            n, self._makor_left = cap(
                self._makor_cfg, n, threshold, agent_prefill, self._makor_left,
                id(request) in self._makor_waiting,
            )  # fmt: skip
            return n

    Makor.__name__ = Makor.__qualname__ = "MakorAsyncScheduler" if async_ else "MakorScheduler"
    return Makor


_CLASSES: dict = {}


def __getattr__(attr: str):
    """`scheduler_cls` resolves these by name in the engine-core process; built on first use."""
    if attr in ("MakorScheduler", "MakorAsyncScheduler"):
        if attr not in _CLASSES:
            _CLASSES[attr] = _build(attr == "MakorAsyncScheduler")
        return _CLASSES[attr]
    raise AttributeError(attr)
