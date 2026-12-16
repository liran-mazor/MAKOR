"""Serving-cost replay for paper 3 (D89 claim 2, oneengine_design.md s3), stage 1.

Replays the frozen trace (`slim.serve.trace`) against one serving setup, teacher-forced, with
one driver for every setup: vLLM's in-process async engine client (AsyncLLM, one engine-core
process per engine), no HTTP layer.
- A: four models, each its own engine (agent generate; text, page-image query embed and rerank
  on the pooling runner), all on one GPU.
- C: one Qwen3.5-4B engine with all four LoRAs (`slim.serve`: search vectors from the last
  prompt token's hidden state, rerank = 1 token over [yes, no]).

Closed loop per question stream: agent turn (min_tokens = max_tokens = logged length,
ignore_eos), then that turn's searches (text + image query embeds together, then the K-pair
rerank), then the next turn. Every engine passes a fail-closed LoRA canary at start. Metrics per
concurrency: answers/hour, end-to-end p50/p95 per question, per-job latency (agent TTFT/TPOT,
embeds, rerank batch, the whole search call the agent waits on), device peak VRAM (nvidia-smi
every 100 ms). Stage 2 adds setup B (one base in two engines: generate for agent + rerank,
pooling for text + image) and config variants (`grid`: engine-arg overrides applied to every
engine of the setup, e.g. vLLM priority scheduling with a cap on long prefills; under priority
scheduling agent turns get priority 1 and search requests 0, so searches go first). The first
`warmup_requests` engine requests are discarded, and so is every question that started among
them.

Early-exit rerank (D89 rerank-cost test 3): a variant with `makor_sched.exit` (slim.serve.sched,
slim.serve.earlyexit) runs its rerank requests in steps of their own, cut at the exit layer; its
`loras` swaps the rerank adapter for the early-exit one. `pairs` scores a file of (question,
page) pairs through the served rerank path, for the parity check against the HF ranking.

Page-first rerank (D89 exploratory test, 2026-12-15): a variant's `page_first: {job, adapter,
hot, check}` serves a rerank LoRA trained with the page before the query, so a page's prefix
(the same tokens for every query) can come from vLLM's prefix cache instead of being recomputed;
it needs `prefix_match_unit`. As the trace goes, a pair finds what earlier pairs on its page
left in the cache. `hot: N` is the all-pages-warm upper bound: every search reranks the same N
pages (`hot_set`: the trace's own pages at the quantiles of its candidates' lengths) and their
prefixes are read into the cache before the replay (one request per page: the prefix alone, one
token out), so every pair hits and no page is computed during the replay. Each rerank call logs
its pairs' tokens and how many came from the cache.

On the pod (runs/runpod/serve_bench.sh):
    python -m slim.serve.replay run CONFIG SETUP OUT [VARIANT]
    python -m slim.serve.replay pairs CONFIG SETUP OUT DATA VARIANT [N]  # -> OUT/<tag>_pairs.jsonl
Locally, after the pod run:
    uv run --extra track python -m slim.serve.replay wandb RUN_DIR
"""

import asyncio
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import yaml

from slim.serve import adapters as ad
from slim.serve import earlyexit as ee
from slim.serve import sched
from slim.serve import trace as tr

PROJECT = "makor-serving"
CANARY_PAGE = 'דוח רווח והפסד: רווח נקי לתקופה 52,895 אלפי ש"ח.'  # fixed rerank canary page
CANARY_MIN_DSCORE = 0.005  # a rerank LoRA must move the canary score by more than this


# ---------------------------------------------------------------- pure helpers (CPU-tested)


def pct(xs, q: float) -> float | None:
    return float(np.percentile(xs, q)) if len(xs) else None


def lat(xs) -> dict:
    xs = list(xs)
    return {
        "n": len(xs),
        "p50": pct(xs, 50),
        "p95": pct(xs, 95),
        "mean": float(np.mean(xs)) if xs else None,
    }


def summarize(questions: list[dict], requests: list[dict], warmup: int) -> dict:
    """Metrics of one run. `requests`: {seq, job, t0, t1, ...}; `questions`: {first_seq, t0, t1}.
    Requests with seq < warmup and questions whose first request had seq < warmup are dropped.
    Answers/hour = kept questions / (last kept end - first kept start)."""
    kq = [q for q in questions if q["first_seq"] >= warmup]
    kr = [r for r in requests if r["seq"] >= warmup]
    win = (max(q["t1"] for q in kq) - min(q["t0"] for q in kq)) if kq else 0.0
    by = {}
    for r in kr:
        by.setdefault(r["job"], []).append(r)
    agent = by.get("agent", [])
    return {
        "questions_total": len(questions),
        "questions_kept": len(kq),
        "requests_total": len(requests),
        "requests_kept": len(kr),
        "window_s": win,
        "answers_per_hour": 3600 * len(kq) / win if win > 0 else None,
        "e2e_s": lat(q["t1"] - q["t0"] for q in kq),
        "agent_ttft_s": lat(r["ttft"] for r in agent),
        "agent_tpot_s": lat(r["tpot"] for r in agent if r["tpot"] is not None),
        "agent_turn_s": lat(r["t1"] - r["t0"] for r in agent),
        "text_embed_s": lat(r["t1"] - r["t0"] for r in by.get("text", [])),
        "image_embed_s": lat(r["t1"] - r["t0"] for r in by.get("image", [])),
        "rerank_batch_s": lat(r["t1"] - r["t0"] for r in by.get("rerank", [])),
        "search_call_s": lat(r["t1"] - r["t0"] for r in by.get("search", [])),
        "out_tokens_mismatch": sum(r["n_got"] != r["n_out"] for r in agent),
    }


def splits(questions: list[dict], requests: list[dict], warmup: int, turns: dict) -> dict:
    """D89's pre-registered splits (same warmup rule as `summarize`). (1) Search calls and query
    embeds that start while an agent prompt is being read (an agent turn between its start and
    its first token) vs none. (2) Questions of short (<= 6 agent turns, from `turns`: rid ->
    count) vs long conversations."""
    kr = [r for r in requests if r["seq"] >= warmup]
    reading = [(r["t0"], r["t0"] + r["ttft"]) for r in requests if r["job"] == "agent"]

    def busy(t):
        return any(a <= t < b for a, b in reading)

    out = {}
    for job in ("search", "text", "image"):
        rs = [r for r in kr if r["job"] == job]
        b = [r["t1"] - r["t0"] for r in rs if busy(r["t0"])]
        f = [r["t1"] - r["t0"] for r in rs if not busy(r["t0"])]
        out[job] = {"busy": lat(b), "free": lat(f), "busy_share": len(b) / len(rs) if rs else None}
    kq = [q for q in questions if q["first_seq"] >= warmup]
    out["e2e_short"] = lat(q["t1"] - q["t0"] for q in kq if turns[q["rid"]] <= 6)
    out["e2e_long"] = lat(q["t1"] - q["t0"] for q in kq if turns[q["rid"]] > 6)
    return out


def exit_cfg(kw: dict) -> dict | None:
    """An engine's early-exit setting ({lora, layer}; slim.serve.sched), if its kwargs have one."""
    return ((kw.get("additional_config") or {}).get("makor_sched") or {}).get("exit")


def exit_check(layer: int, depth: int, cos_cut_vs_full: float, max_cos: float) -> bool:
    """The cut is on: below the model's depth an early-exit step must change the state; at full
    depth (the control) it must reproduce the normal step."""
    return cos_cut_vs_full < max_cos if layer < depth else cos_cut_vs_full >= max_cos


def pair_score(lp: dict, yes: int, no: int, logit: bool = False) -> float:
    """Rerank score from the scored position's logprobs {token id: Logprob}: P(yes) over
    [yes, no], a token that was not returned counting as -1e4 (the timed path asks for the raw
    top 2, which may hold neither). `logit`: logprob(yes) - logprob(no), which is
    logit(yes) - logit(no); both must be there, a missing one raises."""
    if logit:
        return float(lp[yes].logprob - lp[no].logprob)
    a, b = (lp[t].logprob if t in lp else -1e4 for t in (yes, no))
    return float(1 / (1 + np.exp(b - a)))


def cache_stats(requests: list[dict], warmup: int, unit: int | None = None) -> dict:
    """Prefix-cache use of the kept rerank calls (rows with `tokens`: the generate runner):
    share of pair tokens that came from the cache, share of pairs with any cached token and,
    for page-first pairs (`prefix`: their page prefix lengths), the share that hit the whole
    prefix (cached tokens >= `hit_at`, over the pairs where that is not 0)."""
    rr = [r for r in requests if r["seq"] >= warmup and r["job"] == "rerank" and "tokens" in r]
    tok = sum(sum(r["tokens"]) for r in rr)
    cached = [c for r in rr for c in r["cached"]]
    full = [c >= hit_at(w, unit) for r in rr if "prefix" in r
            for c, w in zip(r["cached"], r["prefix"], strict=True) if hit_at(w, unit)]  # fmt: skip
    return {
        "pairs": len(cached),
        "pair_tokens": tok,
        "cached_share": sum(cached) / tok if tok else None,
        "hit_share": float(np.mean([c > 0 for c in cached])) if cached else None,
        "prefix_hit_share": float(np.mean(full)) if full else None,
    }


def hit_at(prefix: int, unit: int) -> int:
    """Where a pair's cache hit lands once its page prefix (`prefix` tokens) was read alone:
    vLLM keeps that request's state at the last multiple of `unit` (prefix_match_unit) that
    leaves at least one token to compute."""
    return (prefix - 1) // unit * unit


def turn_seed(rid: str, i: int, seed: int) -> int:
    return int(hashlib.sha256(f"{seed}|{rid}|{i}".encode()).hexdigest()[:8], 16)


def rename_adapter(src: str | Path, dst: str | Path, old: str, new: str) -> Path:
    """vLLM-loadable copy of a PEFT adapter whose keys start with `old` instead of `new` (e.g. a
    Qwen3-Embedding adapter saved from AutoModel: `base_model.model.layers.` vs vLLM's
    `base_model.model.model.layers.`); target modules listed by name. `modules_to_save` keeps
    only modules whose weights the adapter holds: vLLM refuses any name but classifier/score
    (the seq-cls reranker's PEFT config also lists `pre_classifier`, which has no tensor)."""
    from safetensors.torch import load_file, save_file

    src, dst = Path(src), Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    sd = load_file(src / "adapter_model.safetensors")
    ren = {k: new + k[len(old) :] if k.startswith(old) else k for k in sd}
    save_file({ren[k]: v for k, v in sd.items()}, dst / "adapter_model.safetensors")
    cfg = json.loads((src / "adapter_config.json").read_text())
    cfg["target_modules"] = ad.target_modules(list(ren.values()))
    if cfg.get("modules_to_save"):
        held = {k.split(".")[-2] for k in ren.values() if ".lora_" not in k}
        cfg["modules_to_save"] = [m for m in cfg["modules_to_save"] if m in held] or None
    (dst / "adapter_config.json").write_text(json.dumps(cfg))
    return dst


# ---------------------------------------------------------------- inputs per setup (CPU)


class Formats:
    """Each job's input exactly as its adapter was trained (configs/p3 + slim.train)."""

    def __init__(self, job: str, kind: str, cfg: dict, tok):
        self.job, self.kind, self.cfg, self.tok = job, kind, cfg, tok
        self.spec = cfg.get("specialist", False)
        self._cuts, self._pre = {}, {}

    def ids(self, text: str, special: bool = False) -> list[int]:
        return self.tok(text, add_special_tokens=special)["input_ids"]

    def cut(self, text: str, n: int) -> str:
        ids = self.ids(text)
        return text if len(ids) <= n else self.tok.decode(ids[:n])

    def chat(self, instr: str, text: str) -> str:
        from slim.train.vision_lora import GEN

        conv = [
            {"role": "system", "content": [{"type": "text", "text": instr}]},
            {"role": "user", "content": [{"type": "text", "text": text}]},
        ]
        return self.tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=False) + GEN

    def query(self, q: str) -> list[int]:
        from slim.train.text_lora import instruct_query

        c = self.cfg
        if self.job == "text":  # slim.train.text_lora.Arm.queries
            x = self.cut(q, c["max_query_tokens"])
            if self.spec:
                return self.ids(instruct_query(c["query_instruction"], x), special=True)
            return self.ids(self.chat(c["query_instruction"], x))
        # image: slim.train.vision_lora.Encoder.inputs (processor truncates to query_max_len)
        return self.ids(self.chat(c["query_instruction"], q))[: c["query_max_len"]]

    def pair(self, q: str, pid: str, text: str) -> list[int]:
        from slim.train.text_lora import rerank_text

        if pid not in self._cuts:
            self._cuts[pid] = self.cut(text, self.cfg["max_page_tokens"])
        first = self.cfg.get("page_first", False)
        return self.ids(rerank_text(q, self._cuts[pid], first), special=self.spec)

    def prefix(self, pid: str, text: str) -> list[int]:
        """A page-first pair's tokens up to the query, the same for every query on the page."""
        from slim.train.text_lora import rerank_prefix

        if pid not in self._pre:
            if pid not in self._cuts:
                self._cuts[pid] = self.cut(text, self.cfg["max_page_tokens"])
            self._pre[pid] = self.ids(rerank_prefix(self._cuts[pid]), special=self.spec)
        return self._pre[pid]


def hot_set(trajs: list[dict], pages: dict[str, str], fr: Formats, n: int) -> list[str]:
    """The `n` pages every search of a `hot` variant reranks: candidates of these trajectories
    whose page-prefix token counts sit at `n` evenly spaced quantiles of all candidate slots'
    counts, so a search's pair tokens keep the trace's mean and spread. Deterministic."""
    slots = [p for t in trajs for s in t["steps"] if s["k"] == "search" for p in s["cands"]]
    size = {p: len(fr.prefix(p, pages[p])) for p in dict.fromkeys(slots)}
    hot = []
    for q in np.percentile([size[p] for p in slots], [(i + 0.5) * 100 / n for i in range(n)]):
        hot.append(min((p for p in size if p not in hot), key=lambda p: abs(size[p] - q)))
    return hot


def prepare(trajs: list[dict], pages: dict[str, str], fmts: dict[str, Formats],
            hot: list[str] | None = None) -> list[dict]:  # fmt: skip
    """Token ids of every request, built before any timing: turns as prompt ids, searches as
    {text, image, pairs}; with a page-first rerank also `prefix`, each pair's page prefix ids,
    and it fails here if a pair does not start with its page's prefix. `hot`: every search
    reranks these pages instead of its own candidates."""
    out = []
    for t in trajs:
        prompts = iter(tr.turn_prompts(t["steps"]))
        steps = []
        for s in t["steps"]:
            if s["k"] == "turn":
                steps.append({"k": "turn", "ids": next(prompts), "n_out": s["n_out"]})
            else:
                q, fr, cands = s["query"], fmts["rerank"], hot or s["cands"]
                step = {
                    "k": "search",
                    "text": fmts["text"].query(q),
                    "image": fmts["image"].query(q),
                    "pairs": [fr.pair(q, p, pages[p]) for p in cands],
                }
                if fr.cfg.get("page_first"):
                    step["prefix"] = [fr.prefix(p, pages[p]) for p in cands]
                    for x, w, p in zip(step["pairs"], step["prefix"], cands, strict=True):
                        if x[: len(w)] != w or len(x) <= len(w):
                            raise RuntimeError(f"{p}: a pair does not start with its page prefix")
                steps.append(step)
        out.append({"rid": t["rid"], "steps": steps})
    return out


# ---------------------------------------------------------------- engines (GPU, vLLM 0.34.0)


class GpuPeak:
    """Device memory used, from nvidia-smi every 0.1 s (engine cores are other processes)."""

    def __init__(self, every: float = 0.1):
        self.every, self.mib, self.stop, self.now = every, 0, False, 0
        threading.Thread(target=self.poll, daemon=True).start()

    def poll(self):
        while not self.stop:
            r = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
            )
            try:
                self.now = int(r.stdout.split()[0])
                self.mib = max(self.mib, self.now)
            except (ValueError, IndexError):
                pass
            time.sleep(self.every)

    def reset(self):
        self.mib = self.now


class Engine:
    """One AsyncLLM with its LoRAs. runner: generate | embed | classify."""

    def __init__(self, name: str, spec: dict, workdir: Path, seed: int):
        self.name, self.spec, self.seed = name, spec, seed
        self.runner = spec["runner"]
        self.workdir = workdir / name
        self.llm, self.loras, self.n = None, {}, 0

    async def start(self) -> dict:
        from vllm.config import PoolerConfig
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.lora.request import LoRARequest
        from vllm.v1.engine.async_llm import AsyncLLM

        sp = self.spec
        kw = dict(sp.get("kw", {}))
        if self.runner != "generate":
            kw |= {
                "runner": "pooling",
                "convert": sp.get("convert", self.runner),
                "pooler_config": PoolerConfig(pooling_type="LAST"),
            }
        t = time.time()
        args = AsyncEngineArgs(
            model=sp["model"],
            revision=sp["revision"],
            tokenizer_revision=sp["revision"],
            enable_lora=True,
            seed=self.seed,
            disable_log_stats=True,
            **kw,
        )
        self.llm = AsyncLLM.from_engine_args(args)
        for i, (job, a) in enumerate(sp["loras"].items()):
            src, how = a["path"], a.get("rename", "vllm")
            dst = self.workdir / job
            old, new = (ad.SAVED, ad.EXPECTED) if how == "vllm" else how.split("->")
            p = rename_adapter(src, dst, old, new)  # how == "vllm": as ad.vllm_adapter
            self.loras[job] = LoRARequest(f"{self.name}-{job}", i + 1, str(p))
        vc = self.llm.vllm_config
        self.depth = getattr(vc.model_config.hf_text_config, "num_hidden_layers", None)
        info = {
            "model": sp["model"],
            "revision": sp["revision"],
            "runner": self.runner,
            "loras": {j: a["path"] for j, a in sp["loras"].items()},
            "kw": sp.get("kw", {}),
            "load_s": round(time.time() - t, 1),
            "cudagraph_mode": str(vc.compilation_config.cudagraph_mode),
            "enforce_eager": vc.model_config.enforce_eager,
            "chunked_prefill": vc.scheduler_config.enable_chunked_prefill,
            "max_num_batched_tokens": vc.scheduler_config.max_num_batched_tokens,
            "max_num_seqs": vc.scheduler_config.max_num_seqs,
            "prefix_caching": vc.cache_config.enable_prefix_caching,
            "max_model_len": vc.model_config.max_model_len,
            "async_scheduling": vc.scheduler_config.async_scheduling,
            "scheduler_cls": str(vc.scheduler_config.scheduler_cls),
        }
        cc = vc.cache_config  # the prefix cache: its pool in blocks (576 tokens for this model)
        for k in ("num_gpu_blocks", "prefix_match_unit", "mamba_cache_mode", "kv_offloading_size"):
            info[f"cache_{k}"] = getattr(cc, k, None)
        if sp.get("vision_fp32"):
            from slim.serve import vision_fp32 as vf

            got = await self.llm.collective_rpc("apply_model", args=(vf.tower_dtype,))
            info["vision_tower_dtype"] = got
            if any(d != "torch.float32" for d in got):
                raise RuntimeError(f"{self.name}: vision tower not fp32: {got}")
        return info

    def rid(self) -> str:
        self.n += 1
        return f"{self.name}-{self.n}"

    async def _last(self, gen):
        out = None
        async for o in gen:
            out = o
        return out

    async def vector(self, ids: list[int], lora, prio: int = 0, early: bool = False) -> np.ndarray:
        """Search vector: last-token hidden state (generate) or the pooled embedding. `early`
        (canary only): the state of an early-exit step without the exit LoRA; the upper layers
        of its blocks are never written, so it gets a prefix cache of its own (`cache_salt`)."""
        from vllm.inputs import TokensPrompt

        if self.runner == "generate":
            from slim.serve import lasthidden as lh

            prompt, params = TokensPrompt(prompt_token_ids=ids), lh.search_params()
            if early:
                prompt["cache_salt"] = sched.EXIT_FLAG
                params.extra_args[sched.EXIT_FLAG] = True
            o = await self._last(
                self.llm.generate(prompt, params, self.rid(), lora_request=lora, priority=prio)
            )
            return lh.vector(o)
        from vllm import PoolingParams

        o = await self._last(
            self.llm.encode(
                TokensPrompt(prompt_token_ids=ids),
                PoolingParams(task="embed"),
                self.rid(),
                lora_request=lora,
                priority=prio,
            )
        )
        return o.outputs.data.float().cpu().numpy()

    async def score(
        self,
        ids: list[int],
        lora,
        prio: int = 0,
        info: dict | None = None,
        cold: bool = False,
        logit: bool = False,
    ) -> float:
        """Rerank score: P(yes) over [yes, no] (generate) or the seq-cls head (classify).
        `logit` (generate): logit(yes) - logit(no), the score the HF side ranks by. Both
        tokens' logprobs are asked for by id (`logprob_token_ids`): the raw top 2 are taken
        before `allowed_token_ids`, over the vocab, and often lack one. On the generate runner
        `info` gets `cached` (prompt tokens served from the prefix cache), `logit` (yes - no) and
        `both` (the engine returned both); `cold` computes the whole prompt, reading nothing from
        the cache."""
        from vllm.inputs import TokensPrompt

        if self.runner == "generate":
            from vllm import SamplingParams

            yes, no = self.yes_no
            sp = SamplingParams(
                max_tokens=1,
                temperature=0,
                allowed_token_ids=[yes, no],
                logprobs=2,
                logprob_token_ids=[yes, no],
                skip_reading_prefix_cache=cold or None,
            )
            o = await self._last(
                self.llm.generate(
                    TokensPrompt(prompt_token_ids=ids),
                    sp,
                    self.rid(),
                    lora_request=lora,
                    priority=prio,
                )
            )
            lp = o.outputs[0].logprobs[0]
            if info is not None:  # `both`: neither logprob is the -1e4 stand-in
                a, b = (lp[t].logprob if t in lp else -1e4 for t in (yes, no))
                info |= {"cached": o.num_cached_tokens or 0, "logit": float(a - b),
                         "both": yes in lp and no in lp}  # fmt: skip
            return pair_score(lp, yes, no, logit)
        from vllm import PoolingParams

        o = await self._last(
            self.llm.encode(
                TokensPrompt(prompt_token_ids=ids),
                PoolingParams(task="classify"),
                self.rid(),
                lora_request=lora,
                priority=prio,
            )
        )
        return float(o.outputs.data.float().view(-1)[0])

    async def warm(self, ids: list[int], lora, prio: int = 0) -> int:
        """Reads a page-first prefix (one token out), which leaves its state in the prefix cache
        under this LoRA; returns how many of its tokens were already cached."""
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        o = await self._last(
            self.llm.generate(
                TokensPrompt(prompt_token_ids=ids),
                SamplingParams(max_tokens=1, temperature=0),
                self.rid(),
                lora_request=lora,
                priority=prio,
            )
        )
        return o.num_cached_tokens or 0

    async def turn(
        self, ids: list[int], n_out: int, sampling: dict, seed: int, lora, prio: int = 0
    ) -> dict:
        """One teacher-forced agent turn: exactly n_out tokens. TTFT, TPOT, tokens received."""
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt
        from vllm.sampling_params import RequestOutputKind

        sp = SamplingParams(
            **sampling,
            min_tokens=n_out,
            max_tokens=n_out,
            ignore_eos=True,
            seed=seed,
            output_kind=RequestOutputKind.DELTA,
        )
        t0, first, got = time.perf_counter(), None, 0
        async for o in self.llm.generate(
            TokensPrompt(prompt_token_ids=ids), sp, self.rid(), lora_request=lora, priority=prio
        ):
            k = len(o.outputs[0].token_ids)
            if k and first is None:
                first = time.perf_counter()
            got += k
        t1 = time.perf_counter()
        return {
            "t0": t0,
            "t1": t1,
            "ttft": (first or t1) - t0,
            "n_got": got,
            "n_out": n_out,
            "tpot": (t1 - first) / (got - 1) if first and got > 1 else None,
        }

    def shutdown(self):
        try:
            self.llm.shutdown()
        except Exception:  # noqa: BLE001 (best effort at exit)
            pass


class Setup:
    """The engines of one setup and job -> (engine, LoRA) routing."""

    def __init__(self, cfg: dict, name: str, workdir: Path, variant: str | None = None):
        self.cfg, self.name = cfg, name
        sc = cfg["setups"][name]
        seed = cfg["seed"]
        # a variant's `concurrency` sets which stream counts it replays, `rerank_k` how many of
        # a search's candidates are reranked (the first k), `loras` which adapter a job loads
        # ({job: {path: ...}}) and `page_first` ({job, adapter, hot, check}) swaps in a
        # page-first rerank LoRA with its job config; none of them is an engine arg
        g = cfg["grid"][variant] if variant else {}
        over = {
            k: v
            for k, v in g.items()
            if k not in ("concurrency", "rerank_k", "loras", "page_first")
        }
        swap = g.get("loras", {})
        self.rerank_k = g.get("rerank_k")
        pf = g.get("page_first") or {}
        self.hot, self.check = pf.get("hot"), pf.get("check", False)
        self.unit = over.get("prefix_match_unit")  # token step of a prefix-cache hit, if set
        if pf and not self.unit:
            raise ValueError(f"{variant}: page_first needs prefix_match_unit")
        self.jobs = cfg["jobs"][name] | ({"rerank": pf["job"]} if pf else {})
        specs = {
            n: s
            | {
                "kw": s.get("kw", {}) | over,
                "loras": {j: swap.get(j, a) for j, a in s["loras"].items()},
            }
            for n, s in sc["engines"].items()
        }
        if pf:  # every engine that holds the rerank LoRA gets the page-first adapter instead
            specs = {n: s | {"loras": s["loras"] | {"rerank": {"path": pf["adapter"]}}}
                     if "rerank" in s["loras"] else s for n, s in specs.items()}  # fmt: skip
        self.engines = {n: Engine(n, s, workdir, seed) for n, s in specs.items()}
        self.route = {}
        for e in self.engines.values():
            for job in e.spec["loras"]:
                self.route[job] = (e, job)
        self.sampling = cfg["sampling"]

    def lora(self, job):
        e, j = self.route[job]
        return e, e.loras[j]

    def prio(self, job) -> int:
        """vLLM priority (lower runs first), under priority scheduling only (fcfs takes none):
        agent turns 1, search requests 0; with `makor_sched.protect: embed`, query embeds 0,
        reranks 1, agent turns 2."""
        e, _ = self.route[job]
        kw = e.spec["kw"]
        if kw.get("scheduling_policy") != "priority":
            return 0
        if (kw.get("additional_config") or {}).get("makor_sched", {}).get("protect") == "embed":
            return {"text": 0, "image": 0, "rerank": 1}.get(job, 2)
        return int(job == "agent")

    async def start(self) -> dict:
        """Engines one after another (each sizes its memory with the others already loaded),
        then the LoRA canary on each; raises if any adapter is a no-op."""
        from transformers import AutoTokenizer

        info = {}
        for n, e in self.engines.items():
            info[n] = await e.start()
            print(f"engine {n} up in {info[n]['load_s']} s", flush=True)
        self.fmts, toks = {}, {}
        for job, (e, _) in self.route.items():
            sp = e.spec
            key = (sp["model"], sp["revision"])
            if key not in toks:
                toks[key] = AutoTokenizer.from_pretrained(sp["model"], revision=sp["revision"])
            e.tok = tok = toks[key]
            if e.runner == "generate":
                e.yes_no = (tok.convert_tokens_to_ids("yes"), tok.convert_tokens_to_ids("no"))
            if job != "agent":
                jc = yaml.safe_load(Path(self.jobs[job]).read_text("utf-8"))
                self.fmts[job] = Formats(job, e.runner, jc, tok)
        info["canary"] = await self.canary()
        return info

    async def canary(self) -> dict:
        from slim.serve import engine as eng

        res = {}
        for job, (e, j) in self.route.items():
            lr = e.loras[j]
            if job == "rerank" and e.runner != "generate":  # seq-cls head: its score
                ids = self.fmts["rerank"].pair(eng.CANARY_TEXT, "canary", CANARY_PAGE)
                s0, s1 = await e.score(ids, None), await e.score(ids, lr)
                ok = bool(np.isfinite([s0, s1]).all()) and abs(s1 - s0) > CANARY_MIN_DSCORE
                res[job] = {"score_base": s0, "score_lora": s1, "changed": ok}
                if not ok:
                    raise RuntimeError(f"LoRA canary failed for {job} on {e.name}: {res[job]}")
                continue
            if job == "agent":
                ids = e.tok(eng.canary_prompt(e.tok), add_special_tokens=False)["input_ids"]
            elif job == "rerank":  # one-base rerank: the hidden state at its pair's last token
                ids = self.fmts["rerank"].pair(eng.CANARY_TEXT, "canary", CANARY_PAGE)
            else:
                ids = self.fmts[job].query(eng.CANARY_TEXT)
            ex = exit_cfg(e.spec["kw"])
            if ex and lr.lora_name == ex["lora"]:
                # early-exit steps: the base at the exit vs at full depth (the cut is on), then
                # the adapter against the base at the same exit (the adapter is on)
                v0, v1 = await e.vector(ids, None, early=True), await e.vector(ids, lr)
                c = ad.cosine(await e.vector(ids, None), v0)
                res[job] = {"exit_layer": ex["layer"], "depth": e.depth, "cos_cut_vs_full": c}
                if not exit_check(ex["layer"], e.depth, c, ad.CANARY_MAX_COS):
                    raise RuntimeError(f"early-exit canary failed for {job}: {res[job]}")
                res[job] |= ad.canary(v0, {job: v1})[job]
                continue
            v0, v1 = await e.vector(ids, None), await e.vector(ids, lr)
            res[job] = ad.canary(v0, {job: v1})[job]  # raises unless the adapter moves it
        print("canary", json.dumps(res), flush=True)
        return res

    async def run_traj(self, t: dict, log: dict, seq: list) -> None:
        q = {"rid": t["rid"], "first_seq": seq[0], "t0": time.perf_counter()}
        ea, la = self.lora("agent")
        ti = 0
        for s in t["steps"]:
            seq[0] += 1
            if s["k"] == "turn":
                n = seq[0] - 1
                r = await ea.turn(
                    s["ids"],
                    s["n_out"],
                    self.sampling,
                    turn_seed(t["rid"], ti, self.cfg["seed"]),
                    la,
                    self.prio("agent"),
                )
                log["requests"].append({"seq": n, "job": "agent", **r})
                ti += 1
                continue
            n = seq[0] - 1
            pairs = s["pairs"][: self.rerank_k] if self.rerank_k else s["pairs"]
            pre = s.get("prefix", [])[: len(pairs)]  # page-first: each pair's page prefix
            seq[0] += 1 + len(pairs)  # text + image + the K pairs

            async def timed(job, coro, more=None, n=n):
                t0 = time.perf_counter()
                await coro
                row = {"seq": n, "job": job, "t0": t0, "t1": time.perf_counter()}
                log["requests"].append(row | (more() if more else {}))

            t_search = time.perf_counter()
            et, lt = self.lora("text")
            ei, li = self.lora("image")
            await asyncio.gather(
                timed("text", et.vector(s["text"], lt, self.prio("text"))),
                timed("image", ei.vector(s["image"], li, self.prio("image"))),
            )
            er, lr = self.lora("rerank")
            pr = self.prio("rerank")
            infos = [{} for _ in pairs]

            def cache_use(pairs=pairs, pre=pre, infos=infos) -> dict:
                if not all("cached" in i for i in infos):  # only the generate runner tells
                    return {}
                use = {"tokens": [len(p) for p in pairs], "cached": [i["cached"] for i in infos]}
                return use | ({"prefix": [len(w) for w in pre]} if pre else {})

            scores = [er.score(p, lr, pr, i) for p, i in zip(pairs, infos, strict=True)]
            await timed("rerank", asyncio.gather(*scores), cache_use)
            log["requests"].append(
                {"seq": n, "job": "search", "t0": t_search, "t1": time.perf_counter(),
                 "rid": t["rid"]}
            )  # fmt: skip
        q["t1"] = time.perf_counter()
        log["questions"].append(q)

    async def replay(self, trajs: list[dict], conc: int) -> dict:
        """`conc` closed-loop streams over trajs in their fixed order."""
        log, seq, queue = {"requests": [], "questions": []}, [0], list(trajs)

        async def worker():
            while queue:
                await self.run_traj(queue.pop(0), log, seq)

        t = time.perf_counter()
        await asyncio.gather(*[worker() for _ in range(conc)])
        log["wall_s"] = time.perf_counter() - t
        return log

    def shutdown(self):
        for e in self.engines.values():
            e.shutdown()


def make_setup(cfg: dict, name: str, variant: str | None = None) -> Setup:
    """The setup, with this process's patches on and the switches its engine cores read set."""
    vision = any(e.get("vision_fp32") for e in cfg["setups"][name]["engines"].values())
    if vision:  # set before any engine-core process starts (slim.serve.engine.start)
        from slim.serve import vision_fp32 as vf

        os.environ[vf.ENV] = "1"
        os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
    from slim.serve import lasthidden as lh

    lh.register()  # refuses any vLLM but the pinned one
    setup = Setup(cfg, name, Path("/tmp/makor_adapters") / name, variant)
    if any(exit_cfg(e.spec["kw"]) for e in setup.engines.values()):
        os.environ[ee.ENV] = "1"  # early-exit steps: slim.serve.earlyexit, in the engine core
    return setup


async def score_pairs(cfg: dict, name: str, data: Path, out: Path, variant: str | None,
                      limit: int = 0) -> dict:  # fmt: skip
    """Every (question, candidate page) pair of DATA/cands.jsonl (the first `limit` questions)
    through the setup's served rerank path, as logit(yes) - logit(no): one line per question
    {qid, scores: [[page, logit]]} best first, the format (and tie rule) of
    `slim.eval.p3_heldout pairs`."""
    from slim.eval.p3_heldout import top_pages

    pages = json.loads((data / "pages.json").read_text(encoding="utf-8"))
    rows = [json.loads(x) for x in (data / "cands.jsonl").open(encoding="utf-8")][: limit or None]
    setup = make_setup(cfg, name, variant)
    try:
        info = await setup.start()
        er, lr = setup.lora("rerank")
        fmt, gate = setup.fmts["rerank"], asyncio.Semaphore(64)

        async def one(q: str, p: str) -> float:
            ids = fmt.pair(q, p, pages[p])
            async with gate:
                return await er.score(ids, lr, logit=True)

        async def question(r: dict) -> dict:
            s = await asyncio.gather(*[one(r["question"], p) for p in r["cands"]])
            if not np.isfinite(s).all():
                raise FloatingPointError(f"{r['qid']}: non-finite scores")
            return {"qid": r["qid"], "scores": top_pages(r["cands"], s, len(s))}

        t = time.perf_counter()
        res = await asyncio.gather(*[question(r) for r in rows])
        sec = time.perf_counter() - t
    finally:
        setup.shutdown()
    with out.open("w", encoding="utf-8") as f:
        for r in res:
            f.write(json.dumps(r) + "\n")
    n = sum(len(r["cands"]) for r in rows)
    print(f"pairs: {n} in {sec:.0f} s, {n / sec:.1f} pairs/s", flush=True)
    return {"engines": info, "pairs": n, "seconds": sec, "pairs_per_s": n / sec}


async def run_setup(
    cfg: dict, name: str, out: Path, trace: dict, variant: str | None = None
) -> dict:
    peak = GpuPeak(cfg.get("vram_poll_s", 0.1))
    setup = make_setup(cfg, name, variant)
    tag = f"{name}-{variant}" if variant else name
    res = {"setup": name, "variant": variant, "config": cfg, "trace_meta": trace["meta"]}
    try:
        res["engines"] = await setup.start()
        time.sleep(1.0)
        res["vram_idle_mib"] = peak.now
        if setup.check:  # the page-first prefix check on dev pairs, in an engine with no load
            from slim.eval import pagefirst

            pc = cfg["prefix_check"] | (setup.check if isinstance(setup.check, dict) else {})
            res["prefix_check"] = await pagefirst.gpu_check(setup, pc, out / f"{tag}_prefix.jsonl")
        half = [t for t in trace["trajectories"] if t["half"] == cfg["half"]]
        runs = []
        concs = (cfg["grid"][variant] if variant else {}).get("concurrency", cfg["concurrency"])
        for conc in concs:
            n = cfg["trajectories"][conc] if isinstance(cfg["trajectories"], dict) else len(half)
            sub = half[:n]
            hot = setup.hot and hot_set(sub, trace["pages"], setup.fmts["rerank"], setup.hot)
            reqs = prepare(sub, trace["pages"], setup.fmts, hot)
            if hot:  # the upper bound: these pages' states are in the cache before the clock starts
                er, lr = setup.lora("rerank")
                pre = [setup.fmts["rerank"].prefix(p, trace["pages"][p]) for p in hot]
                got = await asyncio.gather(*[er.warm(w, lr) for w in pre])
            peak.reset()
            log = await setup.replay(reqs, conc)
            s = summarize(log["questions"], log["requests"], cfg["warmup_requests"])
            s |= {
                "concurrency": conc,
                "trajectories": n,
                "wall_s": log["wall_s"],
                "peak_vram_mib": peak.mib,
                "rids": [t["rid"] for t in sub],
                "page_cache": cache_stats(log["requests"], cfg["warmup_requests"], setup.unit),
            }
            if hot:
                s["hot"] = {"pages": hot, "prefix_tokens": [len(w) for w in pre], "cached": got}
            runs.append(s)
            print(
                f"{tag} c={conc}",
                json.dumps(
                    {
                        k: s[k]
                        for k in (
                            "answers_per_hour",
                            "e2e_s",
                            "questions_kept",
                            "peak_vram_mib",
                            "out_tokens_mismatch",
                            "page_cache",
                        )
                    }
                ),
                flush=True,
            )
            (out / f"{tag}_c{conc}_log.json").write_text(json.dumps(log))
        res["runs"] = runs
    finally:
        setup.shutdown()
        peak.stop = True
    return res


def run(cfg_path: str, name: str, out: str, variant: str | None = None) -> None:
    cfg = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tp = Path(cfg["trace"])
    sha = tr.sha256_file(tp)
    if sha != cfg["trace_sha256"]:
        raise RuntimeError(f"trace sha256 {sha} != config {cfg['trace_sha256']}")
    trace = tr.load(tp)
    import torch
    import vllm

    res = asyncio.run(run_setup(cfg, name, out, trace, variant))
    res |= {
        "trace_sha256": sha,
        "vllm": vllm.__version__,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "commit": os.environ.get("GIT_SHA"),
        "agent_lora_note": cfg.get("agent_lora_note"),
    }
    tag = f"{name}-{variant}" if variant else name
    (out / f"{tag}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(f"{tag} done", flush=True)


def pairs(cfg_path: str, name: str, out: str, data: str, variant: str | None = None,
          limit: str = "0") -> None:  # fmt: skip
    cfg = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{name}-{variant}" if variant else name
    import torch
    import vllm

    f = out / f"{tag}_pairs.jsonl"
    res = asyncio.run(score_pairs(cfg, name, Path(data), f, variant, int(limit)))
    res |= {"setup": name, "variant": variant, "data": data, "vllm": vllm.__version__,
            "gpu": torch.cuda.get_device_name(), "commit": os.environ.get("GIT_SHA")}  # fmt: skip
    (out / f"{tag}_pairs.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(f"{tag} pairs done", flush=True)


# ---------------------------------------------------------------- W&B (local, after the pod)


def wandb_log(run_dir: str) -> None:
    import wandb
    from slim.eval.track import load_env
    from slim.train.cpt import ENTITY

    load_env()
    d = Path(run_dir)
    job = json.loads((d / "job.json").read_text())
    for f in sorted([*d.glob("[A-Z].json"), *d.glob("[A-Z]-*.json")]):
        if f.stem.endswith(("_log", "_pairs", "_parity")):
            continue
        r = json.loads(f.read_text(encoding="utf-8"))
        cfg = r["config"]
        name = f"{cfg['name']}/{f.stem}"
        rid = hashlib.sha1(f"{PROJECT}|{name}|{job['commit']}|{d.name}".encode()).hexdigest()[:12]
        w = wandb.init(
            entity=ENTITY,
            project=PROJECT,
            group=cfg["name"],
            name=name,
            id=rid,
            resume="allow",
            job_type="smoke" if cfg.get("smoke") else "replay",
            config={
                "setup": r["setup"],
                "variant": r.get("variant"),
                "commit": job["commit"],
                "dirty": job.get("dirty"),
                "seed": cfg["seed"],
                "trace_sha256": r["trace_sha256"],
                "gpu": r["gpu"],
                "usd_per_hr": job["usd_per_hr"],
                "vllm": r["vllm"],
                "torch": r["torch"],
                "engines": r.get("engines"),
                "run_dir": d.name,
                "pod": job.get("pod"),
                **cfg,
            },
        )
        for s in r.get("runs", []):
            flat = {
                "concurrency": s["concurrency"],
                "answers_per_hour": s["answers_per_hour"],
                "peak_vram_gib": s["peak_vram_mib"] / 1024,
                "usd_per_1k_questions": (
                    1000 * job["usd_per_hr"] / s["answers_per_hour"]
                    if s["answers_per_hour"]
                    else None
                ),
            }
            for k in (
                "e2e_s",
                "agent_ttft_s",
                "agent_tpot_s",
                "text_embed_s",
                "image_embed_s",
                "rerank_batch_s",
                "search_call_s",
            ):
                if k not in s:
                    continue
                flat |= {f"{k}/p50": s[k]["p50"], f"{k}/p95": s[k]["p95"]}
            pc = s.get("page_cache", {})
            flat |= {f"page_cache/{k}": v for k, v in pc.items() if not isinstance(v, dict)}
            w.log(flat)
        w.summary.update(
            {
                "vram_idle_gib": r.get("vram_idle_mib", 0) / 1024,
                "usd_job": job.get("usd"),
                "canary": r["engines"].get("canary"),
            }
        )
        par = d / f"{f.stem}_parity.json"  # slim.eval.exit_check parity: served vs HF ranking
        if par.exists():
            w.summary.update({"parity": json.loads(par.read_text(encoding="utf-8"))})
        print(name, w.url)
        w.finish()


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(*sys.argv[2:6])
    elif sys.argv[1] == "pairs":
        pairs(*sys.argv[2:8])
    elif sys.argv[1] == "wandb":
        wandb_log(sys.argv[2])
    else:
        sys.exit(__doc__)
