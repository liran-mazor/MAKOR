"""Continued pretraining of Qwen3.5-4B-Base on the report corpus (D26, D82, D83).

Full fine-tune of the text model on a packed stream of JSONL sources (field `text`):
- one report source (raw pages or synthetic rewrites) read once per pass, `passes` times;
- general sources (Hebrew web, English web, Python, math) sized per pass by their token share,
  so every pass has the same mix; all documents of a pass are shuffled together, so the mix is
  even from the first step (D83). `match_tokens_of` makes a run token-matched to another:
  same tokens per pass, steps and dose checkpoints. Synthetic (D79) fills the report share with
  rewrites cut to budget; the placebo has no report source.
Documents are joined with <|endoftext|> and cut into seq_len blocks with no cross-document
mask (plain pretraining packing; the Gated DeltaNet state also runs across a boundary).

Schedule: warmup-stable-decay (transformers.get_wsd_schedule), LR to 0 over the last
`decay_frac` of the steps. Dose d (in passes) means the model saw exactly d passes, the last
`decay_frac` of them decaying: the main run is dose `passes`; a decay branch for dose d starts
from the stable phase at step round(d * steps_per_pass) - its decay length (D82). Branches run
inline: the full state is saved at the branch point, the branch decays and exports, the state
is reloaded and the main run continues, so the main run is the same with or without branches.

Logged to W&B (project makor-cpt): config, git SHA, seed, tokens, GPU-hours, and per-step loss
split by source; `loss/report` is the seen-report training loss the D83 stop rule reads.
`eval_sets` (slim.data.cpt_eval_sets): mean token loss on fixed sets, before training (pass 0),
after every pass and at the end of every decay branch, logged as pass/eval/<set> and
branch<d>/eval/<set>; `eval/heldout` pools the held-out general-text sets (forgetting). Per-block
losses go to <out>/eval.jsonl for paired error bars.

    python -m slim.train.cpt configs/cpt/raw.yaml --seed 0 --out /out [--max-steps N] [--lr X]
"""

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import yaml

ENTITY = "liranm-slim"
SEP_TOKEN = "<|endoftext|>"
LIBS = {  # versions logged to W&B: distribution -> module
    "transformers": "transformers",
    "flash-linear-attention": "fla",
    "causal-conv1d": "causal_conv1d",
    "liger-kernel": "liger_kernel",
    "bitsandbytes": "bitsandbytes",
}


# ---------------------------------------------------------------- config + data (pure)


def load_config(path: str | Path) -> dict:
    path = Path(path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if cfg.get("match_tokens_of"):
        cfg["match_tokens_of"] = str(path.parent / cfg["match_tokens_of"])
    return cfg


def with_lr(cfg: dict, lr: float | None) -> dict:
    """`--lr` override (LR sweep): a copy of the config with that peak LR. None: unchanged."""
    return cfg if lr is None else cfg | {"lr": lr, "lr_override": lr}


def run_name(cfg: dict, seed: int) -> str:
    """<arm>-s<seed>, plus -lr<peak> when the LR was overridden, so sweep runs never share a
    W&B id or an output directory."""
    name = f"{cfg['arm']}-s{seed}"
    return name + (f"-lr{cfg['lr_override']:g}" if cfg.get("lr_override") is not None else "")


def report_source(cfg: dict) -> str | None:
    names = [n for n, s in cfg["sources"].items() if s.get("kind") == "report"]
    if len(names) > 1:
        raise ValueError(f"one report source at most, got {names}")
    return names[0] if names else None


def pass_budget(cfg: dict, report_tokens: int | None, pass_tokens: int | None = None) -> dict:
    """Tokens per source per pass. Report source, no `pass_tokens` (raw): the whole report
    corpus fills 1 - sum(general shares) of the pass. `pass_tokens` given (token-matched to
    another run): the report source, if any, gets 1 - sum(general shares) of it (synthetic);
    without one, the general shares sum to 1 (placebo)."""
    rep = report_source(cfg)
    general = {n: s["share"] for n, s in cfg["sources"].items() if n != rep}
    g = sum(general.values())
    if rep is not None and not 0 <= g < 1:
        raise ValueError(f"general shares sum to {g}")
    if rep is not None and pass_tokens is None:
        pass_tokens = round(report_tokens / (1 - g))
        out = {rep: report_tokens}
    elif pass_tokens is None:
        raise ValueError("pass_tokens must be set without a report source")
    elif rep is None:
        if abs(g - 1) > 1e-6:
            raise ValueError("placebo: general shares must sum to 1")
        out = {}
    else:
        out = {rep: round((1 - g) * pass_tokens)}
    out |= {n: round(share * pass_tokens) for n, share in general.items()}
    return out


def build_stream(
    docs: dict[str, list[np.ndarray]],
    budget: dict[str, int],
    report: str | None,
    passes: int,
    seed: int,
    wrap_ok: tuple[str, ...] = (),
) -> tuple[np.ndarray, np.ndarray, list[str], dict]:
    """Token stream and per-token source id over all passes. Each pass: the whole `report`
    source once, every other source cut to its budget from a seed-shuffled cursor, then every
    piece shuffled together. A cursor source that runs out raises (general text is never
    repeated) unless it is in `wrap_ok` (synthetic rewrites, which are read more than once):
    those reshuffle and continue, counted in stats["wraps"]."""
    names = sorted(budget)
    sid = {n: i for i, n in enumerate(names)}
    cursors = {
        n: [np.random.default_rng([seed, i, 0]).permutation(len(docs[n])), 0, 0]
        for n, i in sid.items()
        if n != report
    }
    stats = {"wraps": dict.fromkeys(cursors, 0), "tokens": dict.fromkeys(names, 0)}
    toks, srcs = [], []
    for p in range(passes):
        pieces = []
        if report is not None:
            pieces += [(report, d) for d in docs[report]]
        for n, cur in cursors.items():
            need = budget[n]
            while need > 0:
                order, pos, wraps = cur
                if pos == len(order):
                    if n not in wrap_ok:
                        raise ValueError(
                            f"{n}: {len(order)} docs run out in pass {p + 1}; need "
                            f"{budget[n] * passes} tokens over {passes} passes without repeats"
                        )
                    wraps += 1
                    order = np.random.default_rng([seed, sid[n], wraps]).permutation(len(order))
                    pos = 0
                    stats["wraps"][n] = wraps
                d = docs[n][order[pos]][:need]
                pieces.append((n, d))
                need -= len(d)
                cur[:] = [order, pos + 1, wraps]
        rng = np.random.default_rng([seed, 1_000_000 + p])
        for j in rng.permutation(len(pieces)):
            n, d = pieces[j]
            toks.append(d)
            srcs.append(np.full(len(d), sid[n], dtype=np.uint8))
            stats["tokens"][n] += len(d)
    tokens = np.concatenate(toks).astype(np.int32)
    src = np.concatenate(srcs)
    stats["sha"] = hashlib.sha256(tokens.tobytes() + src.tobytes()).hexdigest()[:16]
    return tokens, src, names, stats


def plan(total_steps: int, passes: int, doses: list[int], decay_frac: float, warmup: int) -> dict:
    """Step plan. Each entry: dose -> (start, decay): stable until `start`, then `decay` steps
    to LR 0, ending at round(dose * steps_per_pass). The main run is dose `passes`."""
    spp = total_steps / passes
    out = {}
    for d in [*doses, passes]:
        end = total_steps if d == passes else round(d * spp)
        decay = max(1, round(decay_frac * end))
        out[d] = (end - decay, decay)
        if end - decay <= warmup:
            raise ValueError(f"dose {d}: decay starts at {end - decay}, inside warmup {warmup}")
    return out


def pack_blocks(docs: list[np.ndarray], seq: int, max_blocks: int) -> np.ndarray:
    """Eval set: documents (each ending in the separator) joined in file order and cut into
    at most `max_blocks` blocks of `seq` tokens, as training packs them; the rest is dropped."""
    flat = np.concatenate(docs).astype(np.int32)
    n = min(len(flat) // seq, max_blocks)
    if n == 0:
        raise ValueError(f"eval set has {len(flat)} tokens, less than one block of {seq}")
    return flat[: n * seq].reshape(n, seq)


def sep_id(tok) -> int:
    sep = tok.convert_tokens_to_ids(SEP_TOKEN)
    if sep is None or sep == tok.unk_token_id:
        sep = tok.eos_token_id
    return sep


def eval_sets(cfg: dict, tok) -> dict[str, tuple[str, np.ndarray]]:
    """name -> (group, blocks) for every entry of `eval_sets` (none: {})."""
    sep = sep_id(tok)
    return {
        n: (s.get("group", n), pack_blocks(tokenize_jsonl(tok, s["path"], sep),
                                           cfg["seq_len"], cfg["eval_blocks"]))
        for n, s in (cfg.get("eval_sets") or {}).items()
    }  # fmt: skip


def tokenize_jsonl(tok, path: str | Path, sep: int) -> list[np.ndarray]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                ids = tok(json.loads(line)["text"], add_special_tokens=False)["input_ids"]
                out.append(np.asarray([*ids, sep], dtype=np.int32))
    return out


def stream_for(cfg: dict, tok, seed: int) -> tuple[np.ndarray, np.ndarray, list[str], dict]:
    sep = sep_id(tok)
    docs = {n: tokenize_jsonl(tok, s["path"], sep) for n, s in cfg["sources"].items()}
    rep = report_source(cfg)
    if not cfg.get("match_tokens_of"):
        budget = pass_budget(cfg, sum(len(d) for d in docs[rep]))
        tokens, src, names, stats = build_stream(docs, budget, rep, cfg["passes"], seed)
    else:  # synthetic, placebo: same tokens per pass (so same steps and doses) as the matched run
        m = load_config(cfg["match_tokens_of"])
        mrep = report_source(m)
        mtok = sum(len(d) for d in tokenize_jsonl(tok, m["sources"][mrep]["path"], sep))
        if m["passes"] != cfg["passes"]:
            raise ValueError("token-matched runs must have the same pass count")
        budget = pass_budget(cfg, None, sum(pass_budget(m, mtok).values()))
        # every source, the report one too, is cut to its budget from a cursor
        wrap = (rep,) if rep is not None else ()
        tokens, src, names, stats = build_stream(docs, budget, None, cfg["passes"], seed, wrap)
    if rep is not None:  # passes over this run's own report corpus (16 for raw)
        stats["report_corpus_passes"] = stats["tokens"][rep] / sum(len(d) for d in docs[rep])
    stats["budget_per_pass"] = budget
    stats["docs"] = {n: len(d) for n, d in docs.items()}
    return tokens, src, names, stats


# ---------------------------------------------------------------- training


def loss_by_source(ce, src, n: int):
    """Per-source sum of token losses and token counts (torch tensors, shape [n])."""
    import torch

    return (
        torch.bincount(src, weights=ce, minlength=n),
        torch.bincount(src, minlength=n).to(ce.dtype),
    )


def _ce_chunk(h, w, y):
    import torch.nn.functional as F

    return F.cross_entropy((h @ w.T).float(), y, reduction="none")


def chunked_ce(model, x, chunk: int):
    """Per-token next-token loss, [B*(T-1)], without the full [T, vocab] logits: hidden states
    from the text trunk, then lm_head + cross-entropy per chunk of tokens, each chunk
    checkpointed so its logits are rebuilt in backward. With vocab 248,320, fp32 logits of one
    4,096-token block are ~4 GiB plus their gradient; a 1,024-token chunk is ~1 GiB."""
    import torch
    from torch.utils.checkpoint import checkpoint

    h = model.model(input_ids=x, use_cache=False).last_hidden_state[:, :-1].flatten(0, 1)
    y = x[:, 1:].flatten()
    w = model.lm_head.weight
    return torch.cat(
        [
            checkpoint(_ce_chunk, h[i : i + chunk], w, y[i : i + chunk], use_reentrant=False)
            for i in range(0, len(y), chunk)
        ]
    )


def make_optimizer(params, cfg: dict, cuda: bool):
    """`optim: adamw` = torch AdamW, fp32 states (16 B/param with fp32 weights and grads);
    `adamw_8bit` = bitsandbytes AdamW8bit, blockwise 8-bit states ("8-bit Optimizers via
    Block-wise Quantization", arXiv 2110.02861), 10 B/param. CUDA only."""
    import torch

    kw = dict(lr=cfg["lr"], betas=tuple(cfg["betas"]), weight_decay=cfg["weight_decay"])
    if cfg.get("optim", "adamw") == "adamw_8bit":
        import bitsandbytes as bnb

        return bnb.optim.AdamW8bit(params, **kw)
    return torch.optim.AdamW(params, fused=cuda, **kw)


def require_fast_kernels():
    """Fail before training if the Gated DeltaNet layers would run transformers' pure-torch
    fallback (correct but far slower): resolve the same functions transformers imports."""
    from causal_conv1d import causal_conv1d_fn  # noqa: F401
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule  # noqa: F401


def apply_liger(cfg: dict):
    """`liger: true`: Liger Triton kernels for RMSNorm and SwiGLU (arXiv 2410.10989; no RoPE
    kernel for Qwen3.5),
    patched into the Qwen3.5 classes before the model is built. The loss stays chunked_ce
    (per-token losses are needed for the per-source split), so no Liger cross-entropy."""
    if cfg.get("liger"):
        from liger_kernel.transformers import apply_liger_kernel_to_qwen3_5

        apply_liger_kernel_to_qwen3_5(
            rope=False,  # liger has no RoPE kernel for Qwen3.5 (NotImplementedError)
            rms_norm=True,
            swiglu=True,
            cross_entropy=False,
            fused_linear_cross_entropy=False,
        )


def canonical(key: str) -> str:
    """Checkpoint key (model.language_model.X) and text-model key (model.X) -> X."""
    for p in ("model.language_model.", "model."):
        if key.startswith(p):
            return key[len(p) :]
    return key


def checkpoint_dtypes(model_dir: str | Path) -> dict[str, str]:
    """canonical key -> safetensors dtype ("BF16", "F32") in the starting checkpoint."""
    from safetensors import safe_open

    out = {}
    for f in Path(model_dir).glob("*.safetensors"):
        with safe_open(f, "pt") as h:
            for k in h.keys():
                out[canonical(k)] = h.get_slice(k).get_dtype()
    return out


def git_sha() -> str:
    if os.environ.get("GIT_SHA"):
        return os.environ["GIT_SHA"]
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
        return r.stdout.strip() or "unknown"
    except OSError:
        return "unknown"


class Run:
    """One seed of one arm. `log(dict)` receives every metric (W&B in main, a list in tests)."""

    def __init__(
        self, cfg, model, tokens, src, names, seed, out: Path, log, gpus=1, dtypes=None, evals=None
    ):
        import torch

        self.cfg, self.model, self.names, self.seed, self.out, self.log = (
            cfg,
            model,
            names,
            seed,
            out,
            log,
        )
        self.out.mkdir(parents=True, exist_ok=True)
        self.dtypes = dtypes or {}  # export dtype per key: F32 stays F32, the rest bf16
        self.evals = evals or {}  # name -> (group, [n, seq] token blocks); see eval_sets
        model.config.use_cache = False
        if cfg.get("grad_checkpointing", True):
            model.activation_checkpointing_enable(  # transformers 5 name; v6 drops the old one
                activation_checkpointing_kwargs={"use_reentrant": False}
            )
        model.train()  # from_pretrained returns eval mode; checkpointing only runs in train mode
        self.dev = next(model.parameters()).device
        self.seq = cfg["seq_len"]
        self.micro, self.accum = cfg["micro_batch"], cfg["grad_accum"]
        per_step = self.seq * self.micro * self.accum
        self.total = len(tokens) // per_step
        n = self.total * self.micro * self.accum
        self.blocks = torch.from_numpy(tokens[: n * self.seq].astype(np.int64)).view(n, self.seq)
        self.srcb = torch.from_numpy(src[: n * self.seq].astype(np.int64)).view(n, self.seq)
        self.dropped = len(tokens) - n * self.seq
        self.plan = plan(
            self.total, cfg["passes"], cfg.get("doses", []), cfg["decay_frac"], cfg["warmup_steps"]
        )
        self.spp = self.total / cfg["passes"]
        self.opt = make_optimizer(model.parameters(), cfg, self.dev.type == "cuda")
        self.gpus, self.t0, self.gpu_s0 = gpus, time.time(), 0.0
        self.progress_path = out / "progress.json"
        self.progress = (
            json.loads(self.progress_path.read_text())
            if self.progress_path.exists()
            else {"branches_done": []}
        )

    # -- schedule
    def scheduler(self, dose: int, step: int):
        from transformers import get_wsd_schedule

        start, decay = self.plan[dose]
        return get_wsd_schedule(
            self.opt,
            num_warmup_steps=self.cfg["warmup_steps"],
            num_decay_steps=decay,
            num_stable_steps=start - self.cfg["warmup_steps"],
            decay_type=self.cfg.get("decay_type", "1-sqrt"),
            min_lr_ratio=0.0,
            last_epoch=step - 1,
        )

    # -- state (model fp32 + optimizer); one file, written atomically
    def save_state(self, step: int):
        import torch

        tmp = self.out / "state.pt.tmp"
        torch.save(
            {
                "model": self.model.state_dict(),
                "opt": self.opt.state_dict(),
                "step": step,
                "gpu_s": self.gpu_seconds(),
            },
            tmp,
        )
        os.replace(tmp, self.out / "state.pt")

    def load_state(self) -> int:
        import torch

        # to CPU first: the live model and optimizer already fill the GPU. load_state_dict
        # copies the weights in place; the optimizer moves its state to each param's device.
        st = torch.load(self.out / "state.pt", map_location="cpu", weights_only=True)
        self.model.load_state_dict(st["model"])
        self.opt.load_state_dict(st["opt"])
        self.gpu_s0, self.t0, step = st["gpu_s"], time.time(), st["step"]
        del st
        return step

    def gpu_seconds(self) -> float:
        return self.gpu_s0 + (time.time() - self.t0) * self.gpus

    # -- one optimizer step
    def step(self, step: int, sched, prefix: str) -> dict:
        import torch

        n = len(self.names)
        sums = torch.zeros(n, dtype=torch.float64, device=self.dev)
        cnts = torch.zeros(n, dtype=torch.float64, device=self.dev)
        denom = (self.seq - 1) * self.micro * self.accum  # predicted tokens per step
        for a in range(self.accum):
            i = (step * self.accum + a) * self.micro
            x = self.blocks[i : i + self.micro].to(self.dev)
            s = self.srcb[i : i + self.micro, 1:].to(self.dev)
            with torch.autocast(
                self.dev.type, dtype=torch.bfloat16, enabled=self.dev.type == "cuda"
            ):
                ce = chunked_ce(self.model, x, self.cfg.get("loss_chunk", 1024))
            (ce.sum() / denom).backward()
            ss, cc = loss_by_source(ce.detach().double(), s.flatten(), n)
            sums += ss
            cnts += cc
        gn = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg["grad_clip"])
        lr = self.opt.param_groups[0]["lr"]
        self.opt.step()
        sched.step()
        self.opt.zero_grad(set_to_none=True)
        sums, cnts = sums.tolist(), cnts.tolist()
        rep = report_source(self.cfg)
        m = {
            f"{prefix}step": step + 1,
            f"{prefix}lr": lr,
            f"{prefix}grad_norm": float(gn),
            f"{prefix}loss": sum(sums) / max(1, sum(cnts)),
            f"{prefix}passes": (step + 1) / self.spp,
            f"{prefix}tokens": (step + 1) * self.seq * self.micro * self.accum,
        }
        for name, s_, c in zip(self.names, sums, cnts, strict=True):
            if c:
                m[f"{prefix}loss/{name}"] = s_ / c
        gen = [(s_, c) for name, s_, c in zip(self.names, sums, cnts, strict=True) if name != rep]
        if sum(c for _, c in gen):
            m[f"{prefix}loss/general"] = sum(s_ for s_, _ in gen) / sum(c for _, c in gen)
        if rep is not None and f"{prefix}loss/{rep}" in m:
            m[f"{prefix}loss/report"] = m[f"{prefix}loss/{rep}"]
        return m

    # -- loss on the eval sets (no gradient)
    def evaluate(self) -> dict[str, list[float]]:
        """Mean token loss of every block of every eval set."""
        import torch

        was = self.model.training
        self.model.eval()
        out = {}
        cuda = self.dev.type == "cuda"
        with torch.no_grad(), torch.autocast(self.dev.type, dtype=torch.bfloat16, enabled=cuda):
            for name, (_, blocks) in self.evals.items():
                losses = []
                for i in range(0, len(blocks), self.micro):
                    x = torch.from_numpy(blocks[i : i + self.micro].astype(np.int64)).to(self.dev)
                    ce = chunked_ce(self.model, x, self.cfg.get("loss_chunk", 1024))
                    losses += ce.view(len(x), -1).double().mean(1).tolist()
                out[name] = losses
        self.model.train(was)
        return out

    def eval_metrics(self, prefix: str, tag: str, step: int) -> dict:
        """Evaluate, append per-block losses to eval.jsonl, return {prefix}eval/* means."""
        if not self.evals:
            return {}
        res = self.evaluate()
        with (self.out / "eval.jsonl").open("a", encoding="utf-8") as f:
            for name, losses in res.items():
                row = {"tag": tag, "step": step, "set": name, "group": self.evals[name][0]}
                f.write(json.dumps(row | {"losses": losses}) + "\n")
        m = {f"{prefix}eval/{n}": float(np.mean(v)) for n, v in res.items()}
        held = [x for n, v in res.items() if self.evals[n][0] == "heldout" for x in v]
        if held:
            m[f"{prefix}eval/heldout"] = float(np.mean(held))
        return m

    def export(self, dose: int, tok) -> Path:
        """Weights in the starting checkpoint's key names (save_pretrained maps them) and
        dtypes: tensors stored F32 there (A_log, linear-attention norms) stay F32, rest bf16."""
        import torch

        d = self.out / f"dose-{dose:02d}"
        f32 = {k for k, v in self.dtypes.items() if v == "F32"}
        sd = {
            k: v.detach().to(torch.float32 if canonical(k) in f32 else torch.bfloat16)
            for k, v in self.model.state_dict().items()
        }
        if self.model.config.get_text_config().tie_word_embeddings:
            sd.pop("lm_head.weight", None)  # tied: the cast copy would otherwise save it twice
        self.model.save_pretrained(d, state_dict=sd)
        if tok is not None:
            tok.save_pretrained(d)
        (d / "cpt_meta.json").write_text(
            json.dumps(
                {
                    "dose_passes": dose,
                    "seed": self.seed,
                    "arm": self.cfg["arm"],
                    "sha": git_sha(),
                    "steps": self.plan[dose][0] + self.plan[dose][1],
                    "decay_steps": self.plan[dose][1],
                },
                indent=1,
            )
        )
        return d

    def branch(self, dose: int, tok, on_export):
        start, decay = self.plan[dose]
        sched = self.scheduler(dose, start)
        p = f"branch{dose}/"
        for s in range(start, start + decay):
            self.log(self.step(s, sched, p))
        if self.evals:
            end = start + decay
            self.log({f"{p}step": end} | self.eval_metrics(p, f"dose{dose}", end))
        on_export(dose, self.export(dose, tok))
        self.progress["branches_done"].append(dose)
        self.progress_path.write_text(json.dumps(self.progress))

    def train(
        self,
        tok=None,
        max_steps: int | None = None,
        on_export=lambda d, p: None,
        branches: bool | list[int] = True,
    ):
        main = self.cfg["passes"]
        step = self.load_state() if (self.out / "state.pt").exists() else 0
        # branches: True = every dose in the config, a list = only those doses, False = none
        doses = self.cfg.get("doses", []) if branches is True else (branches or [])
        starts = {self.plan[d][0]: d for d in doses}
        end = self.total if max_steps is None else min(self.total, max_steps)
        sched = self.scheduler(main, step)
        save_every = self.cfg["save_every_steps"]
        pass_sum = pass_n = 0.0
        if step == 0 and self.evals:  # the starting model: dose 0
            self.log({"pass/index": 0} | self.eval_metrics("pass/", "pass0", 0))
        while step < end:
            d = starts.get(step)
            if d is not None and d not in self.progress["branches_done"]:
                self.save_state(step)
                self.branch(d, tok, on_export)
                step = self.load_state()
                sched = self.scheduler(main, step)
            t = time.time()
            m = self.step(step, sched, "train/")
            step += 1
            m["train/gpu_hours"] = self.gpu_seconds() / 3600
            m["train/tokens_per_s"] = self.seq * self.micro * self.accum / (time.time() - t)
            if self.dev.type == "cuda":  # peak since start, branches and reloads included
                import torch

                m["train/gpu_mem_peak_gb"] = torch.cuda.max_memory_allocated() / 2**30
            if step % 10 == 0:
                print(json.dumps({k: round(v, 4) for k, v in m.items()}), flush=True)
            if "train/loss/report" in m:
                pass_sum, pass_n = pass_sum + m["train/loss/report"], pass_n + 1
            if math.floor(step / self.spp) > math.floor((step - 1) / self.spp):
                k = math.floor(step / self.spp)
                if pass_n:
                    m["pass/report_loss"] = pass_sum / pass_n  # mean over the pass just finished
                    pass_sum = pass_n = 0.0
                if "pass/report_loss" in m or self.evals:
                    m["pass/index"] = k
                m |= self.eval_metrics("pass/", f"pass{k}", step)
            self.log(m)
            if step % save_every == 0 and step < self.total:
                self.save_state(step)
        if step == self.total:
            on_export(main, self.export(main, tok))
        return step


# ---------------------------------------------------------------- entrypoint


def push(repo: str, run: str, dose: int, path: Path):
    from huggingface_hub import create_repo, upload_folder

    create_repo(repo, private=True, exist_ok=True)
    upload_folder(
        repo_id=repo,
        folder_path=str(path),
        path_in_repo=f"{run}/dose-{dose:02d}",
        commit_message=f"{run} dose {dose}",
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", default="data/processed/cpt/runs")
    ap.add_argument(
        "--max-steps", type=int, help="smoke: stop early, save+reload, export locally, no push"
    )
    ap.add_argument("--lr", type=float, help="peak LR override (LR sweep); names the run")
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = with_lr(load_config(a.config), a.lr)
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    name = run_name(cfg, a.seed)
    out = Path(a.out) / name
    tok = AutoTokenizer.from_pretrained(cfg["model"])
    tokens, src, names, stats = stream_for(cfg, tok, a.seed)
    evals = eval_sets(cfg, tok)
    stats["eval_blocks"] = {n: len(b) for n, (_, b) in evals.items()}
    if not a.max_steps and cfg.get("hf_repo") and not os.environ.get("HF_TOKEN"):
        raise SystemExit("HF_TOKEN missing: exported doses could not leave the pod")
    from huggingface_hub import snapshot_download

    dtypes = checkpoint_dtypes(snapshot_download(cfg["model"], allow_patterns=["*.safetensors"]))
    require_fast_kernels()
    apply_liger(cfg)
    model = AutoModelForCausalLM.from_pretrained(cfg["model"], dtype=torch.float32)
    model.to("cuda")

    import wandb

    sha = git_sha()
    run_cfg = cfg | {
        "seed": a.seed,
        "sha": sha,
        "stream": stats,
        "smoke": bool(a.max_steps),
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "libs": {
            dist: importlib.metadata.version(dist)
            for dist, mod in LIBS.items()
            if importlib.util.find_spec(mod)
        },
    }
    wb = wandb.init(
        entity=ENTITY,
        project=cfg.get("wandb_project", "makor-cpt"),
        id=hashlib.sha1(f"{name}|{sha}|{a.max_steps}".encode()).hexdigest()[:12],
        name=name,
        config=run_cfg,
        resume="allow",
        group=cfg["arm"],
    )
    wb.define_metric("train/step")
    wb.define_metric("train/*", step_metric="train/step")
    wb.define_metric("pass/*", step_metric="pass/index")
    for d in cfg.get("doses", []):
        wb.define_metric(f"branch{d}/step")
        wb.define_metric(f"branch{d}/*", step_metric=f"branch{d}/step")
    run = Run(cfg, model, tokens, src, names, a.seed, out, wb.log, dtypes=dtypes, evals=evals)
    wb.summary.update(
        {
            "total_steps": run.total,
            "dropped_tokens": run.dropped,
            "plan": {str(k): v for k, v in run.plan.items()},
        }
    )
    print(name, "steps", run.total, "plan", run.plan, "stream", stats, flush=True)

    def on_export(dose, path):
        wb.summary[f"gpu_hours_at_dose_{dose}"] = run.gpu_seconds() / 3600
        if cfg.get("hf_repo") and not a.max_steps:
            push(cfg["hf_repo"], name, dose, path)

    # branch_seeds: a list of seeds (every dose) or {seed: [doses]} (D90: seeds 1-2 get 1 and 4)
    bs = cfg.get("branch_seeds", [])
    branches = bs.get(a.seed, False) if isinstance(bs, dict) else a.seed in bs
    export_fn = on_export if not a.max_steps else lambda d, p: None
    step = run.train(tok, a.max_steps, export_fn, branches)
    if a.max_steps:  # smoke: the save/reload and export paths a full run takes, no weights pushed
        run.save_state(step)
        if run.load_state() != step:
            raise RuntimeError("state reload returned a different step")
        d = run.export(cfg["passes"], tok)
        (d / "SMOKE").write_text(f"weights after {step} steps, not dose {cfg['passes']}\n")
        wb.summary["smoke_export"] = str(d)
        if cfg.get("hf_repo") and os.environ.get("HF_TOKEN"):  # auth + write check, small files
            from huggingface_hub import create_repo, upload_folder

            create_repo(cfg["hf_repo"], private=True, exist_ok=True)
            upload_folder(
                repo_id=cfg["hf_repo"],
                folder_path=str(d),
                path_in_repo=f"smoke/{name}",
                allow_patterns=["*.json", "SMOKE"],
                commit_message=f"smoke {name}",
            )
    meta = {
        "run": name,
        "sha": sha,
        "seed": a.seed,
        "config": cfg,
        "stream": stats,
        "total_steps": run.total,
        "plan": run.plan,
        "gpu_hours": run.gpu_seconds() / 3600,
        "tokens_trained": run.total * cfg["seq_len"] * cfg["micro_batch"] * cfg["grad_accum"],
        "wandb": wb.url,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    wb.summary.update({"gpu_hours": meta["gpu_hours"], "tokens_trained": meta["tokens_trained"]})
    wb.finish()


if __name__ == "__main__":
    main()
