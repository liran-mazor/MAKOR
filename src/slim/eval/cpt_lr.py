"""Peak-LR sweep for continued pretraining (D83 addendum): three short runs of the raw arm
(configs/cpt/lr_sweep.yaml, 2 passes + decay, seed 0) at different peak LRs, each scored
against the starting model (dose 0) on three things, dev and held-out data only:

- forgetting: loss on held-out general text (cpt.py eval_sets, eval.jsonl), pass 2 vs pass 0,
  paired per block;
- memorisation: loss on Phoenix dev pages (same file) and closed-book recall of Phoenix dev
  facts (slim.eval.rewrite_score items and prompt, greedy), trained vs base, paired per item;
- tool calls: after the chat vector, the frozen harness (variant b512, grep search, nsjail) on
  the first dev questions, vs the instruct model (dose 0 of the chat-vector line).

    uv run python -m slim.eval.cpt_lr prompts                       # recall prompts, laptop
    python -m slim.eval.cpt_lr generate MODEL_DIR PROMPTS OUT ARM   # pod, HF greedy
    uv run --extra track python -m slim.eval.cpt_lr report [--wandb]
"""

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SWEEP = ROOT / "data" / "processed" / "cpt" / "lr_sweep"
PROMPTS = SWEEP / "recall_prompts.jsonl"
DEV_REPORTS = ("phoenix_2025_FY", "phoenix_2026_Q1", "phoenixfin_2026_Q2")
BASE, INSTRUCT = "Qwen/Qwen3.5-4B-Base", "Qwen/Qwen3.5-4B"
TOOLS = {"search", "read_page", "python", "answer"}
N_BOOT, SEED = 10000, 0


# ---------------------------------------------------------------- recall (prompts on the laptop)


def write_prompts() -> None:
    from slim.eval.rewrite_score import ITEMS, prompt

    items = [json.loads(x) for x in ITEMS.open(encoding="utf-8") if x.strip()]
    bad = {it["report"] for it in items} - set(DEV_REPORTS)
    if bad:  # recall items must come from Phoenix's dev filings only
        raise SystemExit(f"recall items outside the Phoenix dev filings: {sorted(bad)}")
    SWEEP.mkdir(parents=True, exist_ok=True)
    with PROMPTS.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps({"id": it["id"], "prompt": prompt(it)}, ensure_ascii=False) + "\n")
    print(len(items), "prompts ->", PROMPTS)


def generate(model_dir: str, prompts: str, out: str, arm: str, max_new: int = 24) -> None:
    """Greedy completions, one prompt at a time (no padding through the Gated DeltaNet layers)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir)
    m = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16).to("cuda").eval()
    rows = [json.loads(x) for x in Path(prompts).open(encoding="utf-8") if x.strip()]
    with Path(out).open("w", encoding="utf-8") as f:
        for r in rows:
            x = tok(r["prompt"], return_tensors="pt", add_special_tokens=False).to("cuda")
            with torch.no_grad():
                y = m.generate(**x, max_new_tokens=max_new, do_sample=False)
            text = tok.decode(y[0, x["input_ids"].shape[1] :], skip_special_tokens=True)
            f.write(json.dumps({"id": r["id"], "arm": arm, "completion": text},
                               ensure_ascii=False) + "\n")  # fmt: skip
    print(len(rows), "completions ->", out, flush=True)


# ---------------------------------------------------------------- statistics (pure)


def paired_boot(a: list[float], b: list[float], n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Mean of b - a over paired units with a percentile bootstrap 95% CI."""
    if len(a) != len(b) or not a:
        raise ValueError("paired lists must be non-empty and the same length")
    d = [y - x for x, y in zip(a, b, strict=True)]
    rng, n = random.Random(seed), len(d)
    draws = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return {"mean": sum(d) / n, "lo": draws[int(0.025 * n_boot)],
            "hi": draws[min(n_boot - 1, int(0.975 * n_boot))], "n": n}  # fmt: skip


def eval_losses(path: Path, tag: str) -> dict[str, list[float]]:
    """set -> per-block losses at one eval point (pass0, pass2, ...); the last write wins."""
    out = {}
    for line in path.open(encoding="utf-8"):
        r = json.loads(line)
        if r["tag"] == tag:
            out[r["set"]] = r["losses"]
    return out


def heldout_pool(losses: dict[str, list[float]]) -> list[float]:
    return [x for name in sorted(losses) if name.startswith("heldout_") for x in losses[name]]


def tool_stats(recs: list[dict]) -> dict:
    """Tool-call format on harness records: share of assistant turns that carry a parsed tool
    call, calls with arguments that are not JSON or name no tool, answers accepted, accuracy."""
    turns = calls = bad_json = unknown = 0
    for r in recs:
        turns += sum(m["role"] == "assistant" for m in r["messages"])
        calls += sum(bool(m.get("tool_calls")) for m in r["messages"] if m["role"] == "assistant")
        bad_json += sum(c["args"] is None for c in r["tool_calls"])
        unknown += sum(c["name"] not in TOOLS for c in r["tool_calls"])
    n = len(recs)
    return {"questions": n, "turns": turns, "turns_with_call": calls / max(turns, 1),
            "bad_json": bad_json, "unknown_tool": unknown,
            "answered": sum(r["final"] is not None for r in recs) / max(n, 1),
            "accuracy": sum(r["grade"]["correct"] for r in recs) / max(n, 1)}  # fmt: skip


# ---------------------------------------------------------------- report (laptop)


def recall_right(path: Path, items: dict) -> dict[str, float]:
    from slim.eval.rewrite_score import grade

    return {g["id"]: float(grade(g["completion"], items[g["id"]]))
            for g in map(json.loads, path.open(encoding="utf-8")) if g["id"] in items}  # fmt: skip


def report(log_wandb: bool) -> dict:
    from slim.eval.cpt_poc_score import cluster_boot
    from slim.eval.rewrite_score import ITEMS

    items = {it["id"]: it for it in map(json.loads, ITEMS.open(encoding="utf-8"))}
    cl = {i: it["cluster"] for i, it in items.items()}
    base_recall = recall_right(SWEEP / "recall" / "base.jsonl", items)
    inst = [json.loads(x) for x in (SWEEP / "harness" / "instruct" / "b512-s0.jsonl").open(
        encoding="utf-8")]  # fmt: skip
    inst_by = {r["id"]: r for r in inst}
    res = {"base": {"recall": cluster_boot(base_recall, cl, N_BOOT, SEED),
                    "tools": tool_stats(inst)}}  # fmt: skip
    for run in sorted(p for p in SWEEP.glob("raw-lrsweep-s0-lr*") if p.is_dir()):
        arm = run.name.rsplit("-lr", 1)[1]
        l0, l2 = eval_losses(run / "eval.jsonl", "pass0"), eval_losses(run / "eval.jsonl", "pass2")
        r = {"heldout": paired_boot(heldout_pool(l0), heldout_pool(l2)),
             "heldout_base": sum(heldout_pool(l0)) / len(heldout_pool(l0)),
             "phoenix_dev_loss": paired_boot(l0["phoenix_dev"], l2["phoenix_dev"]),
             "phoenix_dev_base": sum(l0["phoenix_dev"]) / len(l0["phoenix_dev"])}  # fmt: skip
        r |= {f"heldout/{n}": paired_boot(l0[n], l2[n]) for n in l0 if n.startswith("heldout_")}
        rec = recall_right(SWEEP / "recall" / f"lr{arm}.jsonl", items)
        r["recall"] = cluster_boot(rec, cl, N_BOOT, SEED)
        r["recall_vs_base"] = cluster_boot(
            {i: rec[i] - base_recall[i] for i in rec if i in base_recall}, cl, N_BOOT, SEED
        )
        hp = SWEEP / "harness" / f"lr{arm}" / "b512-s0.jsonl"
        if hp.exists():
            recs = [json.loads(x) for x in hp.open(encoding="utf-8")]
            r["tools"] = tool_stats(recs)
            both = [q for q in recs if q["id"] in inst_by]
            r["accuracy_vs_instruct"] = paired_boot(
                [float(inst_by[q["id"]]["grade"]["correct"]) for q in both],
                [float(q["grade"]["correct"]) for q in both],
            )
        res[f"lr{arm}"] = r
    out = SWEEP / "report.json"
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))
    if log_wandb:
        log_to_wandb(res)
    return res


def flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out |= flatten(v, f"{prefix}{k}/")
        else:
            out[f"{prefix}{k}"] = v
    return out


def log_to_wandb(res: dict) -> None:
    """Scores into each training run's W&B summary (same run id as cpt.py), and the dose-0
    references into a run of their own."""
    import wandb
    from slim.eval.track import load_env, run_id

    load_env()
    for key, r in res.items():
        if key == "base":
            continue
        meta = json.loads((SWEEP / f"raw-lrsweep-s0-{key}" / "meta.json").read_text())
        rid = meta["wandb"].rstrip("/").rsplit("/", 1)[1]
        run = wandb.init(entity="liranm-slim", project="makor-cpt", id=rid, resume="must")
        run.summary.update({f"sweep/{k}": v for k, v in flatten(r).items()})
        run.finish()
    run = wandb.init(entity="liranm-slim", project="makor-cpt", group="raw-lrsweep",
                     id=run_id("lr-sweep-dose0", json.dumps(res["base"], sort_keys=True)),
                     name="lr-sweep-dose0", job_type="eval", resume="allow",
                     config={"base": BASE, "instruct": INSTRUCT})  # fmt: skip
    run.summary.update({f"sweep/{k}": v for k, v in flatten(res["base"]).items()})
    run.finish()


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    if cmd == "prompts":
        write_prompts()
    elif cmd == "generate":
        generate(*args)
    elif cmd == "report":
        report("--wandb" in args)
    else:
        raise SystemExit(__doc__)
