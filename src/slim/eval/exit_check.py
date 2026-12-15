"""Early-exit rerank, dev check (D89 rerank-cost test 3), exploratory and pre-registered: one
rerank LoRA trained with exits at layers 16 and 24 (slim.train.text_lora, `exit_layers`), read at
each exit, against the full-depth rerank LoRA on the teacher check's pairs: paper 2's 115
answerable dev questions x MAKOR-Embed's top 20 (slim.eval.teacher_check inputs).

    bash runs/runpod/exit_check.sh configs/p3/exit-check.yaml     # GPU: each arm scores the pairs
    uv run --extra track python -m slim.eval.exit_check configs/p3/exit-check.yaml [--wandb]
    uv run python -m slim.eval.exit_check configs/p3/exit-check.yaml --parity RUN_DIR C-exit16

Every arm of the job file is scored by `slim.eval.p3_heldout pairs` with its own training config
(an arm's `exit_layer` reads the score after that many layers). Metric: recall of the gold pages
in the top 1 / 5 / 10 (slim.eval.search_test.score), each arm minus the reference with a paired
bootstrap over questions. Gate (`verdict`): an exit passes if its r@5 and r@10 differences are
both at least `bar`, as point estimates; it is called non-inferior only if both CI lower ends
clear the bar too. The first passing arm of `serve` is the one served.

`--parity`: the served exit (`slim.serve.replay pairs`, the same pairs through the vLLM engine's
early-exit steps) against this job's HF ranking of the same arm. Rule (as D89's ranking-level
parity): r@5 and r@10 of the served ranking within 1.0 point of the HF ranking's.
"""

import json
import sys
from pathlib import Path

import yaml

KS = (1, 5, 10)


def verdict(d: dict, bar: float) -> dict:
    """`d`: k -> (difference, (lo, hi)) against the reference, for k = 5 and 10."""
    passes = all(d[k][0] >= bar for k in (5, 10))
    return {"passes": passes, "non_inferior": passes and all(d[k][1][0] >= bar for k in (5, 10))}


def served(order: list[str], passes: dict[str, bool]) -> str | None:
    return next((a for a in order if passes[a]), None)


def report(job_path: str, log_wandb: bool = False) -> dict:
    from slim.eval.search_test import PROC, bootstrap, score
    from slim.eval.teacher_check import _dev, _ranked

    job = yaml.safe_load(Path(job_path).read_text(encoding="utf-8"))
    d = PROC / "p3_eval" / job["name"]
    qs, rk = _dev()
    arms = {"no reranker": {q: rk["makor"][q]["first"] for q in rk["makor"]}}
    arms |= {a["name"]: _ranked(d / f"{a['name']}.jsonl") for a in job["arms"]}
    assert all(set(r) >= {q["id"] for q in qs} for r in arms.values()), "unscored questions"
    ref = arms[job["reference"]]
    gold = sum(len(q["gold"]) for q in qs)
    res = {"job": job["name"], "questions": len(qs), "reference": job["reference"],
           "gold_pages": gold, "bar": job["bar"], "arms": {}}  # fmt: skip
    for name, r in arms.items():
        s = score(r, qs)
        diff = {k: bootstrap(ref, r, qs, k) for k in KS}
        res["arms"][name] = {f"r@{k}": s[f"hit@{k}"] for k in KS} | {
            f"d_r@{k}": [diff[k][0], list(map(float, diff[k][1]))] for k in KS
        }
        if name in job["serve"]:
            res["arms"][name] |= verdict(diff, job["bar"])
    res["served"] = served(job["serve"], {a: res["arms"][a]["passes"] for a in job["serve"]})
    jf = d / "job.jsonl"  # one line per pod (a crashed pod's cost counts)
    pods = [json.loads(x) for x in jf.open(encoding="utf-8")] if jf.exists() else []
    res["cost"] = {"pods": len(pods), "usd": round(sum(p["usd"] for p in pods), 2),
                   "gpu_hours": round(sum(p["gpu_hours"] for p in pods), 3),
                   "commit": pods[-1]["commit"] if pods else "",
                   "gpu_type": pods[-1]["gpu_type"] if pods else ""}  # fmt: skip
    (d / "report.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    for name, a in res["arms"].items():
        gate = f"  passes {a['passes']} non-inferior {a['non_inferior']}" if "passes" in a else ""
        print(f"{name:12s} " + "  ".join(
            f"r@{k} {a[f'r@{k}']:.3f} d {a[f'd_r@{k}'][0]:+.3f} ({a[f'd_r@{k}'][1][0]:+.3f}, "
            f"{a[f'd_r@{k}'][1][1]:+.3f})" for k in KS) + gate)  # fmt: skip
    print("served:", res["served"], "| cost", {k: res["cost"].get(k) for k in ("usd", "gpu_hours")})
    if log_wandb:
        import wandb
        from slim.eval.track import ENTITY, load_env, run_id

        load_env()
        sha = res["cost"].get("commit", "")
        cfg = {"split": "dev", "questions": len(qs), "pairs": 20 * len(qs), "seed": 0,
               "candidates": "stage2/error_analysis_rankings_dev.json makor first (top 20)",
               "bootstrap": 10000, "commit": sha, "job": job,
               "plan": "docs/decisions/D89.md early-exit rerank"}  # fmt: skip
        rid = run_id("exit-check", "dev", job["name"], sha)
        run = wandb.init(entity=ENTITY, project="makor-search", id=rid, resume="allow",
                         name=f"p3-{job['name']}/dev", group="p3-exit-check",
                         job_type="dev-eval", tags=["exploratory", "dev"], config=cfg)  # fmt: skip
        summ = {"served": res["served"], "usd": res["cost"].get("usd"),
                "gpu_hours": res["cost"].get("gpu_hours")}  # fmt: skip
        for name, a in res["arms"].items():
            for k in KS:
                dd, (lo, hi) = a[f"d_r@{k}"]
                summ |= {f"{name}/r@{k}": a[f"r@{k}"], f"{name}/d_r@{k}": dd,
                         f"{name}/d_r@{k}_lo": lo, f"{name}/d_r@{k}_hi": hi}  # fmt: skip
            summ |= {f"{name}/{g}": a[g] for g in ("passes", "non_inferior") if g in a}
        run.summary.update(summ)
        art = wandb.Artifact(f"{job['name']}_dev", type="analysis")
        for f in ["report.json", *[f"{a['name']}.jsonl" for a in job["arms"]]]:
            art.add_file(str(d / f), name=f)
        run.log_artifact(art)
        run.finish()
        res["wandb"] = rid
        (d / "report.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        print(f"W&B run {ENTITY}/makor-search/{rid}")
    return res


def parity(job_path: str, run_dir: str, tag: str, tol: float = 0.01) -> dict:
    """RUN_DIR/<tag>_pairs.jsonl (served; tag = SETUP-ARM) against the job's <arm>.jsonl (HF)."""
    import numpy as np

    from slim.eval.search_test import PROC, score
    from slim.eval.teacher_check import _dev

    job = yaml.safe_load(Path(job_path).read_text(encoding="utf-8"))
    arm = tag.split("-", 1)[1]
    files = {"hf": PROC / "p3_eval" / job["name"] / f"{arm}.jsonl",
             "served": Path(run_dir) / f"{tag}_pairs.jsonl"}  # fmt: skip
    rows = {k: {r["qid"]: r["scores"] for r in map(json.loads, f.open(encoding="utf-8"))}
            for k, f in files.items()}  # fmt: skip
    qs, _ = _dev()
    assert all(set(r) >= {q["id"] for q in qs} for r in rows.values()), "unscored questions"
    sc = {k: score({q: [p for p, _ in v] for q, v in r.items()}, qs) for k, r in rows.items()}
    a, b = ([dict(r[q["id"]])[p] for q in qs for p, _ in rows["hf"][q["id"]]]
            for r in (rows["hf"], rows["served"]))  # fmt: skip
    res = {"arm": arm, "pairs": len(a)} | {
        f"{k}_r@{n}": sc[k][f"hit@{n}"] for k in ("hf", "served") for n in KS
    }
    res |= {f"d_r@{n}": round(sc["served"][f"hit@{n}"] - sc["hf"][f"hit@{n}"], 3) for n in KS}
    top1 = [rows["hf"][q["id"]][0][0] == rows["served"][q["id"]][0][0] for q in qs]
    res |= {
        "within_tolerance": all(abs(res[f"d_r@{n}"]) <= tol for n in (5, 10)),
        "tolerance": tol,
        "top1_same": float(np.mean(top1)),
        "score_pearson": float(np.corrcoef(a, b)[0, 1]),
        "score_mean_abs_diff": float(np.mean(np.abs(np.subtract(a, b)))),
    }
    (Path(run_dir) / f"{tag}_parity.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res))
    return res


if __name__ == "__main__":
    if "--parity" in sys.argv:
        parity(sys.argv[1], *sys.argv[sys.argv.index("--parity") + 1 :][:2])
    else:
        report(sys.argv[1], "--wandb" in sys.argv)
