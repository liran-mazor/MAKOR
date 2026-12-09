"""SFT teacher contest (D27), dev only: a candidate teacher through the frozen harness (b512, grep
search, all 165 dev questions, one pass, model-card sampling; the CPT dev check's main setup),
scored against Qwen3.5-4B instruct's run of that setup (cpt_dev, W&B a129af873c8e), paired over
questions with a bootstrap 95% CI. A lost episode counts as wrong (cpt_dev.per_question).
Records: data/processed/teacher_contest/<name>/b512-s0.jsonl (+ -api.json: spend, provider).

    uv run --extra track python -m slim.eval.teacher_contest <name> [--vs <name2>] [--wandb]
"""

import json
import subprocess
import sys

from slim.eval.cpt_dev import DIR, METRICS, per_question, vs
from slim.eval.cpt_lr import N_BOOT, ROOT, SEED, flatten, paired_boot, tool_stats

OUT = ROOT / "data" / "processed" / "teacher_contest"


def report(name: str, log_wandb: bool, other: str | None = None) -> dict:
    """other: a second teacher's run to compare against, paired the same way."""
    from slim.eval.harness import dev_set

    qtype = {q["id"]: q["type"] for q in dev_set()}
    load = lambda p: [json.loads(x) for x in p.open(encoding="utf-8") if x.strip()]  # noqa: E731
    inst = per_question(load(DIR / "harness" / "instruct" / "b512-s0.jsonl"), qtype)
    recs = load(OUT / name / "b512-s0.jsonl")
    new = per_question(recs, qtype)
    ids = sorted(new)
    res = vs(inst, new) | {
        "accuracy_ci": paired_boot([0.0] * len(ids), [new[i]["accuracy"] for i in ids]),
        "lost": int(sum(q["failed"] for q in new.values())),
        "tools": tool_stats(recs),
        "api": json.loads((OUT / name / "b512-s0-api.json").read_text()),
        "by_type": {t: sum(new[i]["accuracy"] for i in ids if qtype[i] == t)
                    / sum(qtype[i] == t for i in ids) for t in sorted(set(qtype.values()))},
    }  # fmt: skip
    if other:
        res[f"vs_{other}"] = vs(per_question(load(OUT / other / "b512-s0.jsonl"), qtype), new)
    (OUT / name / "report.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    show = ("accuracy_ci", "lost", "by_type")
    print(json.dumps({k: v for k, v in res.items()
                      if k in METRICS or k in show or k.startswith("vs_")}, indent=1))  # fmt: skip
    if log_wandb:
        import wandb
        from slim.eval.track import load_env, run_id

        load_env()
        git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True).stdout  # noqa: E731
        sha = git("rev-parse", "HEAD").strip() + ("-dirty" if git("status", "--porcelain") else "")
        w = wandb.init(entity="liranm-slim", project="makor-harness", group="teacher-contest",
                       job_type="eval", name=f"teacher/{name}",
                       id=run_id("teacher", name, json.dumps(res, sort_keys=True)),
                       resume="allow", config={"teacher": res["api"]["model"], "split": "dev",
                       "harness": "b512, grep search, all dev questions, k=1",
                       "reference": "Qwen3.5-4B instruct, cpt-dev16 a129af873c8e",
                       "n_boot": N_BOOT, "seed": SEED, "sha": sha})  # fmt: skip
        w.summary.update(flatten(res))
        rows = [[i, *(new[i].get(m) for m in METRICS), *(inst[i].get(m) for m in METRICS)]
                for i in ids]  # fmt: skip
        cols = ["id", *METRICS, *(f"instruct_{m}" for m in METRICS)]
        w.log({"per_question": wandb.Table(columns=cols, data=rows)})
        w.finish()
        print("W&B run:", w.id)
    return res


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    a = sys.argv[1:]
    report(a[0], "--wandb" in a, a[a.index("--vs") + 1] if "--vs" in a else None)
