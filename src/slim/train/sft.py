"""LoRA SFT of the student (Qwen3.5-4B) on the kept teacher episodes, with logit distillation
(D27; data from slim.train.sft_teacher, run sft-teacher-v3).

Examples. One example per target turn, exactly as the teacher scored it: prompt = the history
the harness sent (earlier turns without their thinking), rendered by the student's template;
target = that turn's thinking + content + tool calls + <|im_end|>. A whole episode cannot be one
sequence: turn i's thinking is in its own target but not in turn i+1's history, so one causal
sequence would give later turns a context the teacher never scored and the student never sees
at inference. Each turn is re-rendered here and checked against the score index (prompt length,
prompt hash, target ids), so a template or tokenizer drift fails before training.

Loss, on target tokens only (prompt rows get none):
- CE on the teacher's sampled token.
- KL(teacher || student) on the teacher's top-k (k = 64), the tail as one bin: k + 1 bins,
  p = (p_1..p_k, 1 - sum p), q = (q_1..q_k, 1 - sum q) under the student's full softmax.
  Forward KL because the tokens are the teacher's (off-policy; reverse KL needs the student's own
  samples, which is D56's on-policy arm, and the teacher's mass outside the top k is unknown).
  The tail bin instead of renormalising the top k: it is the exact KL of the coarsened
  distributions, 0 iff the student matches the teacher there, and it does not tell the student
  the teacher's tail is empty (the top-k bias in "Sparse Logit Sampling", arXiv 2503.16870).
  The teacher's mean tail mass is 0.12% (v3 report), so the two differ little.
- loss = CE + kl_weight * KL per token, summed over the optimizer step and divided by its loss
  tokens. kl_weight 0 = the CE-only ablation (D27).
- Masked (no loss, still in the context): the text vLLM inserts at the 512-token thinking cap
  (D66), `"\\n\\n" + FORCED + "\\n</think>\\n\\n"` (harness_job.REASONING). The teacher did not
  choose these tokens and ranks many outside its top 64; the student is forced through them too.

Batching: one turn per forward (no padding; with right padding and no mask the result would be
the same, but sdpa with a mask would build an L x L tensor), gradients accumulated until a step
holds `step_tokens` loss tokens. Turns are shuffled by the seed each epoch. LM-head logits are
computed for target rows only, in checkpointed chunks (vocab 248,320).

Data selection (`split_ids`): one order of the number-correct ids, fixed by `data_seed`; the
first `val_episodes` of it that are in train_ids are held out for every run (both sets); the
`fraction` of the chosen set (train_ids or kept_ids) is a prefix of the rest, so 10% is inside
25% inside 50% inside 100%.

    python -m slim.train.sft CONFIG --data DIR --out DIR [--start DIR] [--max-steps N]
DATA holds the teacher run (episodes/, scores/, train_ids.txt, kept_ids.txt); START is the
starting checkpoint for raw / rewrite (CPT dose + chat vector, built by runs/runpod/sft.sh).
Streams to W&B (makor-sft); the adapter goes to the config's hf_repo under <name>/.
"""

import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import yaml

from slim.train.cpt import ENTITY, git_sha
from slim.train.vision_lora import lr_at


def forced_insert() -> str:
    from slim.eval.harness_job import REASONING

    return json.loads(REASONING)["reasoning_end_str"]


# ---------------------------------------------------------------- config + data (pure)


def load_config(path) -> dict:
    """A config, or `extends: other.yaml` (same folder) plus the keys it overrides."""
    path = Path(path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if "extends" in cfg:
        cfg = load_config(path.parent / cfg.pop("extends")) | cfg
    return cfg


def split_ids(kept: list[str], train: set[str], use: set[str], val_n: int, frac: float,
              data_seed: int) -> tuple[list[str], list[str]]:  # fmt: skip
    """-> (training ids, validation ids). `kept`: all number-correct ids; `train`: the SFT set
    (val is drawn from it); `use`: the set this run trains on. See the module doc."""
    srt = sorted(kept)
    order = [srt[i] for i in np.random.default_rng(data_seed).permutation(len(srt))]
    val = [i for i in order if i in train][:val_n]
    vs = set(val)
    pool = [i for i in order if i in use and i not in vs]
    return pool[: round(frac * len(pool))], val


def forced_mask(target_text: str, offsets: list[tuple[int, int]], insert: str) -> np.ndarray:
    """True for every target token whose characters overlap a forced insertion."""
    spans, i = [], target_text.find(insert)
    while i >= 0:
        spans.append((i, i + len(insert)))
        i = target_text.find(insert, i + 1)
    return np.array([any(a < e and b > s for s, e in spans) for a, b in offsets], dtype=bool)


def read_index(data: Path) -> dict[tuple[str, int], tuple[str, dict]]:
    """(id, turn) -> (shard stem, index entry); a turn scored in two shards (v3: 102 episodes on
    shard boundaries, same prompt hash) keeps its first."""
    out = {}
    for p in sorted((data / "scores").glob("part-*.index.jsonl")):
        for line in p.open(encoding="utf-8"):
            e = json.loads(line)
            out.setdefault((e["id"], e["turn"]), (p.name.removesuffix(".index.jsonl"), e))
    return out


def build(cfg: dict, data: Path, tok, ids: list[str], limit: int = 0) -> list[dict]:
    """One example per scored target turn of `ids`, re-rendered and checked against the index:
    {id, turn, x (prompt + target ids), P (prompt length), tgt, t_ids, t_lp, mask}."""
    from slim.train import sft_teacher as st

    want = set(ids[:limit] if limit else ids)
    recs = {r["id"]: r for r in st.read_jsonl(sorted((data / "episodes").glob("part-*.jsonl")))
            if r["id"] in want}  # fmt: skip
    assert len(recs) == len(want), f"{len(want) - len(recs)} ids have no episode"
    index, tools, insert = read_index(data), st.tools_for_render(), forced_insert()
    by_shard: dict[str, list] = {}
    for rid in sorted(want):
        for ex in st.turns(recs[rid], tok, tools, cfg["targets"]):
            shard, e = index[rid, ex["turn"]]  # KeyError: a target turn the teacher never scored
            by_shard.setdefault(shard, []).append((rid, ex, e))
    out = []
    for shard, todo in sorted(by_shard.items()):
        z = np.load(data / "scores" / f"{shard}.npz")
        ids_, lp, tgt = z["ids"], z["lp"], z["tgt"]
        for rid, ex, e in todo:
            p, t = st.encode(tok, ex)
            enc = tok(ex["target"], add_special_tokens=False, return_offsets_mapping=True)
            o, n = e["offset"], e["rows"]
            assert len(p) == e["prompt_len"] and st.prompt_hash(p) == e["prompt_sha"], (rid, ex)
            assert enc["input_ids"] == t and len(t) == n, (rid, ex["turn"])
            assert (tgt[o : o + n] == np.asarray(t)).all(), (rid, ex["turn"])
            mask = forced_mask(ex["target"], enc["offset_mapping"], insert)
            out.append({"id": rid, "turn": ex["turn"], "x": np.asarray(p + t, np.int32),
                        "P": len(p), "tgt": np.asarray(t, np.int64),
                        "t_ids": ids_[o : o + n].copy(), "t_lp": lp[o : o + n].copy(),
                        "mask": mask})  # fmt: skip
    return out


def plan_steps(exs: list[dict], step_tokens: int, epochs: int, seed: int) -> list[tuple]:
    """(epoch, example indices) per optimizer step: each epoch shuffled by the seed and cut
    whenever a step reaches `step_tokens` loss tokens; a short last step of an epoch is kept."""
    rng, out = random.Random(seed), []
    for e in range(1, epochs + 1):
        order = list(range(len(exs)))
        rng.shuffle(order)
        step, n = [], 0
        for i in order:
            step.append(i)
            n += int((~exs[i]["mask"]).sum())
            if n >= step_tokens:
                out.append((e, step))
                step, n = [], 0
        if step:
            out.append((e, step))
    return out


# ---------------------------------------------------------------- loss


def kd_loss(logits, tgt, t_ids, t_lp, mask, kl_weight: float):
    """Per-row sums over unmasked rows -> (loss, ce, kl) scalars. logits [n, V] (any float),
    tgt [n], t_ids [n, k] (-1 = empty), t_lp [n, k] teacher log-probs, mask [n] (True = no loss).
    KL(teacher || student) over the top k plus one tail bin (module doc)."""
    import torch

    logq = torch.log_softmax(logits.float(), -1)
    ce = -logq.gather(1, tgt[:, None]).squeeze(1)
    valid = t_ids >= 0
    lq = logq.gather(1, t_ids.clamp_min(0))
    p = torch.where(valid, t_lp.float().exp(), 0.0)
    p = p / p.sum(1, keepdim=True).clamp_min(1.0)  # fp16 storage can sum past 1
    p_tail = (1 - p.sum(1)).clamp_min(0.0)
    lse = torch.logsumexp(torch.where(valid, lq, -torch.inf), 1)
    lq_tail = torch.log((-torch.expm1(lse)).clamp_min(1e-30))  # log(1 - sum q_topk), exact
    kl = (torch.where(valid, torch.xlogy(p, p) - p * lq, 0.0).sum(1)
          + torch.xlogy(p_tail, p_tail) - p_tail * lq_tail)  # fmt: skip
    keep = ~mask
    ce, kl = torch.where(keep, ce, 0.0).sum(), torch.where(keep, kl, 0.0).sum()
    return ce + kl_weight * kl, ce, kl


def _chunk(h, w, tgt, t_ids, t_lp, mask, kl_weight):
    import torch

    return torch.stack(kd_loss(h @ w.T, tgt, t_ids, t_lp, mask, kl_weight))


def example_loss(lm, w, ex: dict, dev, kl_weight: float, chunk: int):
    """Sums (loss, ce, kl) over one example's target rows: hidden states of the whole sequence,
    then LM head + loss per chunk of target rows, each chunk checkpointed."""
    import torch
    from torch.utils.checkpoint import checkpoint

    x = torch.from_numpy(ex["x"].astype(np.int64))[None].to(dev)
    P, n = ex["P"], len(ex["tgt"])
    h = lm(input_ids=x, use_cache=False).last_hidden_state[0, P - 1 : P - 1 + n]
    arrs = [torch.from_numpy(np.asarray(a)).to(dev) for a in
            (ex["tgt"], ex["t_ids"].astype(np.int64), ex["t_lp"], ex["mask"])]  # fmt: skip
    tot = 0
    for i in range(0, n, chunk):
        sl = [a[i : i + chunk] for a in arrs]
        tot = tot + checkpoint(_chunk, h[i : i + chunk], w, *sl, kl_weight, use_reentrant=False)
    return tot


# ---------------------------------------------------------------- training


def evaluate(lm, w, exs: list[dict], dev, cfg: dict) -> dict:
    import torch

    s, n, cuda = torch.zeros(3, dtype=torch.float64), 0, dev.type == "cuda"
    with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=cuda):
        for ex in exs:
            s += example_loss(lm, w, ex, dev, cfg["kl_weight"], cfg["loss_chunk"]).double().cpu()
            n += int((~ex["mask"]).sum())
    return {f"val/{k}": float(v) / max(n, 1) for k, v in zip(("loss", "ce", "kl"), s, strict=True)}


def train(cfg: dict, model, exs: list[dict], val: list[dict], out: Path, log, max_steps=None,
          on_epoch=lambda e, d: None) -> dict:  # fmt: skip
    """The loop; `model` is the PEFT-wrapped model. Returns run stats."""
    import torch

    base = model.base_model.model
    lm, w = base.model.language_model, base.get_output_embeddings().weight
    dev = next(model.parameters()).device
    cuda = dev.type == "cuda"
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps = plan_steps(exs, cfg["step_tokens"], cfg["epochs"], cfg["seed"])
    total, t0, fwd, done_tok = len(steps), time.time(), 0, 0
    run = steps[:max_steps] if max_steps else steps
    model.train()
    if val:
        log({"step": 0} | evaluate(lm, w, val, dev, cfg))
    for step, (ep, idx) in enumerate(run):
        t = time.time()
        lr = lr_at(step, total, cfg["lr"], cfg["warmup"])
        for g in opt.param_groups:
            g["lr"] = lr
        denom = sum(int((~exs[i]["mask"]).sum()) for i in idx)
        s = torch.zeros(3, dtype=torch.float64)
        for i in idx:
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=cuda):
                tot = example_loss(lm, w, exs[i], dev, cfg["kl_weight"], cfg["loss_chunk"])
            (tot[0] / denom).backward()
            s += tot.detach().double().cpu()
            fwd += len(exs[i]["x"])
        gn = float(torch.nn.utils.clip_grad_norm_(params, cfg["clip"]))
        opt.step()
        opt.zero_grad(set_to_none=True)
        done_tok += denom
        m = {"step": step + 1, "train/loss": float(s[0]) / denom, "train/ce": float(s[1]) / denom,
             "train/kl": float(s[2]) / denom, "train/lr": lr, "train/grad_norm": gn,
             "train/epoch": ep, "train/loss_tokens": done_tok,
             "train/tokens": fwd, "train/sec": time.time() - t,
             "train/gpu_hours": (time.time() - t0) / 3600}  # fmt: skip
        if cuda:
            m["train/gpu_mem_peak_gb"] = torch.cuda.max_memory_allocated() / 2**30
        if step + 1 == len(run) or run[step + 1][0] != ep:  # an epoch's last step
            if val:
                m |= evaluate(lm, w, val, dev, cfg)
            d = out / ("adapter" if step + 1 == total else f"adapter_e{ep}")
            model.save_pretrained(d)
            on_epoch(ep, d)
        log(m)
        print(json.dumps({k: round(v, 4) for k, v in m.items()}), flush=True)
    return {"steps_total": total, "steps_done": len(run),
            "tokens_forward": fwd, "loss_tokens": done_tok,
            "gpu_hours": (time.time() - t0) / 3600}  # fmt: skip


def data_stats(exs: list[dict]) -> dict:
    L = np.array([len(e["x"]) for e in exs])
    forced = [int(e["mask"].sum()) for e in exs]
    return {"episodes": len({e["id"] for e in exs}), "turns": len(exs), "tokens": int(L.sum()),
            "loss_tokens": int(sum(len(e["tgt"]) for e in exs)) - sum(forced),
            "masked_forced_tokens": sum(forced), "forced_turns": sum(f > 0 for f in forced),
            "len_p50": int(np.median(L)), "len_max": int(L.max())}  # fmt: skip


def lora_model(cfg: dict, model):
    from peft import LoraConfig, get_peft_model

    lc = cfg["lora"]
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=lc["r"], lora_alpha=lc["alpha"],
                                             lora_dropout=lc["dropout"],
                                             target_modules=lc["target_regex"]))  # fmt: skip
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    return model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--start", help="local starting checkpoint (raw / rewrite); default: student")
    ap.add_argument("--max-steps", type=int, help="smoke: stop early, no push")
    a = ap.parse_args()

    import peft
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    import wandb
    from slim.train.cpt import require_fast_kernels

    cfg = load_config(a.config)
    if cfg["start"] != "instruct" and not a.start:
        raise SystemExit(f"start {cfg['start']}: pass --start DIR (CPT dose + chat vector)")
    if cfg.get("hf_repo") and not a.max_steps and not os.environ.get("HF_TOKEN"):
        raise SystemExit("HF_TOKEN missing: the adapter could not leave the pod")
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    name = cfg["name"] + ("-smoke" if a.max_steps else "")
    out = a.out / name
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(cfg["student"], revision=cfg["student_revision"])
    kept = (a.data / "kept_ids.txt").read_text(encoding="utf-8").split()
    tr = set((a.data / "train_ids.txt").read_text(encoding="utf-8").split())
    use = tr if cfg["ids"] == "train_ids" else set(kept)
    ids, val_ids = split_ids(kept, tr, use, cfg["val_episodes"], cfg["fraction"],
                             cfg["data_seed"])  # fmt: skip
    t = time.time()
    exs, val = build(cfg, a.data, tok, ids), build(cfg, a.data, tok, val_ids)
    keep = [e for e in exs if len(e["x"]) <= cfg["max_len"]]
    stats = {"train": data_stats(exs), "val": data_stats(val), "over_max_len": len(exs) - len(keep),
             "build_s": round(time.time() - t), "ids_sha": hashlib.sha1("\n".join(ids).encode())
             .hexdigest()[:12]}  # fmt: skip
    exs = keep
    print(json.dumps(stats), flush=True)
    (out / "ids.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")

    require_fast_kernels()
    src = a.start or cfg["student"]
    kw = {} if a.start else {"revision": cfg["student_revision"]}
    model = AutoModelForImageTextToText.from_pretrained(
        src, dtype=torch.bfloat16, attn_implementation=cfg["attn"], **kw).to("cuda")  # fmt: skip
    model = lora_model(cfg, model)
    n_lora = sum(p.numel() for p in model.parameters() if p.requires_grad)
    sha = git_sha()
    versions = {"torch": torch.__version__, "transformers": transformers.__version__,
                "peft": peft.__version__}  # fmt: skip
    wb = wandb.init(entity=ENTITY, project="makor-sft", group=cfg.get("group", "sft"), name=name,
                    id=hashlib.sha1(f"sft|{name}|{sha}".encode()).hexdigest()[:12],
                    resume="allow", job_type="train",
                    config=cfg | {"sha": sha, "smoke": bool(a.max_steps), "data": stats,
                                  "start_dir": a.start, "trainable_params": n_lora,
                                  "gpu": torch.cuda.get_device_name(),
                                  "versions": versions})  # fmt: skip

    def push(e, d):
        if cfg.get("hf_repo") and not a.max_steps:
            from huggingface_hub import create_repo, upload_folder

            create_repo(cfg["hf_repo"], private=True, exist_ok=True)
            upload_folder(repo_id=cfg["hf_repo"], folder_path=str(d),
                          path_in_repo=f"{name}/{d.name}",
                          # PEFT's README names the local start dir, which the Hub rejects
                          ignore_patterns=["README.md"],
                          commit_message=f"{name} epoch {e}")  # fmt: skip

    res = train(cfg, model, exs, val, out, wb.log, a.max_steps, push)
    meta = {"run": name, "sha": sha, "config": cfg, "data": stats, **res, "wandb": wb.url,
            "trainable_params": n_lora, "gpu": torch.cuda.get_device_name(),
            "max_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "versions": versions}  # fmt: skip
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    wb.summary.update({k: res[k] for k in ("gpu_hours", "tokens_forward", "loss_tokens")})
    wb.finish()


if __name__ == "__main__":
    main()
