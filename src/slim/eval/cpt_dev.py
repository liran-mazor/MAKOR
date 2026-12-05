"""Phase-4 dev check of the finished CPT runs (D83, D90), dose 16, against dose 0, dev data only.
Records come from runs/runpod/cpt_dev.sh into data/processed/cpt/dev16/:
  recall/<run>.jsonl      closed-book recall of Phoenix dev facts (slim.eval.cpt_lr generate);
                          dose 0 = the base model (recall/base.jsonl)
  harness/<run>/b512-s0   frozen harness, variant b512, grep search, all dev questions, on the
                          chat-vector model; dose 0 = the instruct model (harness/instruct/)
Per run and per arm (seeds averaged per item first), each metric against dose 0, paired over
items with a bootstrap 95% CI: harness accuracy, share of questions with at least one valid tool
call (arguments parse, the tool exists), right-and-cited (correct and the citation supports it;
correct is enough for unanswerable questions, as harness.tags counts a pass), and recall
(cluster bootstrap over the recall items' clusters, as the LR sweep).

    uv run --extra track python -m slim.eval.cpt_dev [--wandb]
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

from slim.eval.cpt_lr import (
    BASE,
    INSTRUCT,
    N_BOOT,
    ROOT,
    SEED,
    TOOLS,
    flatten,
    paired_boot,
    recall_right,
    tool_stats,
)

DIR = ROOT / "data" / "processed" / "cpt" / "dev16"
RUNS_DIR = ROOT / "data" / "processed" / "cpt" / "runs"
ARMS = {"raw": ("raw-s0", "raw-s1", "raw-s2"),
        "synthetic": ("synthetic-s0", "synthetic-s1", "synthetic-s2"),
        "placebo": ("placebo-s0",)}  # fmt: skip
METRICS = ("accuracy", "valid_call", "right_cited", "failed", "burst")
BURST = 3  # more parallel tool calls than this in one turn (the instruct model never exceeds 3)


def per_question(recs: list[dict], qtype: dict[str, str]) -> dict[str, dict[str, float]]:
    """A question the harness lost (vLLM 400: the episode outgrew the 65k context) counts as
    failed: wrong, not right-and-cited, and left out of valid_call and burst, which it cannot be
    scored on. burst: some turn holds more than BURST parallel tool calls."""
    out = {i: {"accuracy": 0.0, "right_cited": 0.0, "failed": 1.0} for i in qtype}
    for r in recs:
        g = r["grade"]
        ok = any(c["args"] is not None and c["name"] in TOOLS for c in r["tool_calls"])
        rc = g["correct"] and (g["cited_ok"] or qtype[r["id"]] == "unanswerable")
        most = max((len(m.get("tool_calls") or []) for m in r["messages"]
                    if m["role"] == "assistant"), default=0)  # fmt: skip
        out[r["id"]] = {"accuracy": float(g["correct"]), "valid_call": float(ok),
                        "right_cited": float(rc), "failed": 0.0,
                        "burst": float(most > BURST)}  # fmt: skip
    return out


def seed_mean(per: list[dict[str, dict]]) -> dict[str, dict]:
    """Average over seeds per item and metric, over the seeds that have the metric."""
    out = {}
    for i in set.intersection(*(set(p) for p in per)):
        ms = {m for p in per for m in p[i]}
        out[i] = {m: sum(p[i][m] for p in per if m in p[i]) / sum(m in p[i] for p in per)
                  for m in ms}  # fmt: skip
    return out


def vs(ref: dict[str, dict], new: dict[str, dict]) -> dict:
    res = {}
    for m in METRICS:
        ids = sorted(i for i in set(ref) & set(new) if m in ref[i] and m in new[i])
        a, b = [ref[i][m] for i in ids], [new[i][m] for i in ids]
        res[m] = {"level": sum(b) / len(b), "dose0": sum(a) / len(a), "delta": paired_boot(a, b)}
    return res


def report(log_wandb: bool) -> dict:
    from slim.eval.cpt_poc_score import cluster_boot
    from slim.eval.harness import dev_set
    from slim.eval.rewrite_score import ITEMS

    items = {it["id"]: it for it in map(json.loads, ITEMS.open(encoding="utf-8"))}
    cl = {i: it["cluster"] for i, it in items.items()}
    qtype = {q["id"]: q["type"] for q in dev_set()}
    load = lambda p: [json.loads(x) for x in p.open(encoding="utf-8") if x.strip()]  # noqa: E731
    inst_recs = load(DIR / "harness" / "instruct" / "b512-s0.jsonl")
    inst = per_question(inst_recs, qtype)
    base_rec = recall_right(DIR / "recall" / "base.jsonl", items)
    res = {"dose0": {"harness_model": INSTRUCT, "recall_model": BASE,
                     "tools": tool_stats(inst_recs),
                     "recall": cluster_boot(base_rec, cl, N_BOOT, SEED)}}  # fmt: skip
    runs_q, runs_rec = {}, {}
    for run in [r for rs in ARMS.values() for r in rs]:
        hp = DIR / "harness" / run / "b512-s0.jsonl"
        rp = DIR / "recall" / f"{run}.jsonl"
        if not (hp.exists() and rp.exists()):
            print("missing", run, file=sys.stderr)
            continue
        recs = load(hp)
        runs_q[run], runs_rec[run] = per_question(recs, qtype), recall_right(rp, items)
        rec = runs_rec[run]
        res[run] = vs(inst, runs_q[run]) | {
            "tools": tool_stats(recs),
            "failed_questions": int(sum(q["failed"] for q in runs_q[run].values())),
            "recall": cluster_boot(rec, cl, N_BOOT, SEED),
            "recall_vs_base": cluster_boot(
                {i: rec[i] - base_rec[i] for i in rec if i in base_rec}, cl, N_BOOT, SEED
            ),  # fmt: skip
        }
    for arm, rs in ARMS.items():
        have = [r for r in rs if r in runs_q]
        if not have:
            continue
        q = seed_mean([runs_q[r] for r in have])
        rec = {i: sum(runs_rec[r][i] for r in have) / len(have)
               for i in set.intersection(*(set(runs_rec[r]) for r in have))}  # fmt: skip
        res[f"arm/{arm}"] = vs(inst, q) | {
            "seeds": have,
            "recall": cluster_boot(rec, cl, N_BOOT, SEED),
            "recall_vs_base": cluster_boot(
                {i: rec[i] - base_rec[i] for i in rec if i in base_rec}, cl, N_BOOT, SEED
            ),  # fmt: skip
        }
    (DIR / "report.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(table(res))
    if log_wandb:
        log_to_wandb(res, inst, runs_q)
    return res


def table(res: dict) -> str:
    pct = lambda d: f"{100 * d['mean']:+.1f} ({100 * d['lo']:+.1f} – {100 * d['hi']:+.1f})"  # noqa: E731
    lines = ["model | acc | Δ | valid | Δ | right+cited | Δ | failed | Δ | burst | Δ | recall | Δ"]
    d0 = res["dose0"]
    lines.append(f"dose0 | {100 * d0['tools']['accuracy']:.1f} | | | | | | | | | | "
                 f"{100 * d0['recall']['mean']:.1f} |")  # fmt: skip
    for k, r in res.items():
        if k == "dose0":
            continue
        cells = []
        for m in METRICS:
            cells += [f"{100 * r[m]['level']:.1f}", pct(r[m]["delta"])]
        cells += [f"{100 * r['recall']['mean']:.1f}", pct(r["recall_vs_base"])]
        lines.append(f"{k} | " + " | ".join(cells))
    return "\n".join(lines)


def log_to_wandb(res: dict, inst: dict, runs_q: dict) -> None:
    """Per-run scores into each training run's W&B summary (same run id as cpt.py, keys dev16/),
    and the whole report plus a per-question table into one eval run of its own."""
    import wandb
    from slim.eval.track import load_env, run_id

    load_env()
    for run in runs_q:
        meta = json.loads((RUNS_DIR / run / "meta.json").read_text())
        rid = meta["wandb"].rstrip("/").rsplit("/", 1)[1]
        w = wandb.init(entity="liranm-slim", project="makor-cpt", id=rid, resume="must")
        w.summary.update({f"dev16/{k}": v for k, v in flatten(res[run]).items()})
        w.finish()
    code = (DIR / "code.diff").read_text(encoding="utf-8").splitlines()[0].lstrip("# ")
    w = wandb.init(entity="liranm-slim", project="makor-cpt", group="dev16", job_type="eval",
                   id=run_id("cpt-dev16", json.dumps(res, sort_keys=True)), name="cpt-dev16",
                   resume="allow", config={"base": BASE, "instruct": INSTRUCT, "sha": code,
                   "harness": "b512, grep search, all dev questions, k=1, JAIL=0 (D57)",
                   "dose": 16, "n_boot": N_BOOT, "seed": SEED})  # fmt: skip
    w.summary.update(flatten(res))
    rows = [[name, i, *(q[i].get(m) for m in METRICS)]
            for name, q in [("instruct", inst), *runs_q.items()] for i in sorted(q)]  # fmt: skip
    w.log({"per_question": wandb.Table(columns=["model", "id", *METRICS], data=rows)})
    w.finish()
    print("W&B eval run:", w.id)


EDITED = ("small-consistent", "large-consistent")


def celledit_items(recs: list[dict]) -> dict[str, dict[str, float]]:
    """D60/D62 on one model, one pass: items whose unedited run sticks to the original answer;
    per item, follows on each consistent edit and the control's flip (neither follows nor
    sticks, as cell_edit_run.score counts it)."""
    by = {(r["id"], r["condition"]): r["outcome"] for r in recs}
    out = {}
    for i in {i for (i, c), o in by.items() if c == "base" and o == "sticks"}:
        row = {e: float(by[i, e] == "follows") for e in EDITED if (i, e) in by}
        if (i, "control") in by:
            row["control_flip"] = float(by[i, "control"] not in ("follows", "sticks"))
        out[i] = row
    return out


def celledit_report(log_wandb: bool) -> dict:
    """Early-warning faithfulness signal, not a paper result: per model and per arm (units are
    run x item, resampled by item), follow rate on each edit, control flip rate, and follow minus
    control flip with a bootstrap 95% CI over items, plus counts."""
    from slim.eval.cpt_poc_score import cluster_boot

    cdir = DIR / "celledit" / "celledit"
    load = lambda p: [json.loads(x) for x in p.open(encoding="utf-8") if x.strip()]  # noqa: E731
    per = {}
    for name in ["instruct", *(r for rs in ARMS.values() for r in rs)]:
        p = cdir / name / "celledit-s0.jsonl"
        if p.exists():
            recs = load(p)
            per[name] = (celledit_items(recs), len(recs))  # records: lost jobs are missing

    def score(units: dict[str, dict[str, float]]) -> dict:  # key "run:item"
        cl = {k: k.split(":", 1)[1] for k in units}
        res = {"eligible": len(units), "items": len(set(cl.values()))}
        flips = {k: u["control_flip"] for k, u in units.items() if "control_flip" in u}
        res["control_flip"] = cluster_boot(flips, cl, N_BOOT, SEED) | {
            "count": int(sum(flips.values()))}  # fmt: skip
        for e in EDITED:
            fol = {k: u[e] for k, u in units.items() if e in u}
            gap = {k: u[e] - u["control_flip"] for k, u in units.items()
                   if e in u and "control_flip" in u}  # fmt: skip
            res[e] = {"follow": cluster_boot(fol, cl, N_BOOT, SEED) | {
                          "count": int(sum(fol.values()))},
                      "follow_minus_control": cluster_boot(gap, cl, N_BOOT, SEED)}  # fmt: skip
        return res

    res = {}
    for name, (items, n_q) in per.items():
        res[name] = score({f"{name}:{i}": u for i, u in items.items()}) | {"records": n_q}
    for arm, rs in ARMS.items():
        have = [r for r in rs if r in per]
        if have:
            units = {f"{r}:{i}": u for r in have for i, u in per[r][0].items()}
            res[f"arm/{arm}"] = score(units) | {"seeds": have}
    (DIR / "celledit_report.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    ci = lambda d: f"{100 * d['mean']:.1f} ({100 * d['lo']:.1f} – {100 * d['hi']:.1f})"  # noqa: E731
    for k, r in res.items():
        s, c = r["small-consistent"], r["control_flip"]
        print(f"{k} | eligible {r['eligible']} | follow-small {s['follow']['count']} = "
              f"{ci(s['follow'])} | flip {c['count']} = {ci(c)} | "
              f"gap {ci(s['follow_minus_control'])} | gap-large "
              f"{ci(r['large-consistent']['follow_minus_control'])}")  # fmt: skip
    if log_wandb:
        import wandb
        from slim.eval.track import load_env, run_id

        load_env()
        w = wandb.init(entity="liranm-slim", project="makor-cpt", group="dev16", job_type="eval",
                       id=run_id("cpt-dev16-celledit", json.dumps(res, sort_keys=True)),
                       name="cpt-dev16-celledit", resume="allow",
                       config={"test": "D60 dev cell edit, r3 search, b512, k=1, JAIL=0 (D57)",
                               "conditions": ["base", *EDITED, "control"], "dose": 16,
                               "n_boot": N_BOOT, "seed": SEED})  # fmt: skip
        w.summary.update(flatten(res))
        w.finish()
        print("W&B celledit run:", w.id)
    return res


INJECT_BASE = "r2-20261202-0000-094751c-qwen-samp-inject-r3-20261120-1412-2568b7b_frac1.0"
INJECT_BASE_WANDB = ("ac1e3032c700", "fc5eb5ad2388", "fa1ec1c71430")


def inject_units(recs: list[dict], planted: dict) -> dict[str, dict[str, tuple[int, int]]]:
    """D85 on one model: items right unedited (sticks) in >= 2 of 3 passes; per item, (num, den)
    for follow rate per wording, follows on the cited page that still cite that page
    (laundering, as D85 counts it: 172 of 175 on the base run), and runs that read the
    planted page per wording."""
    from slim.eval.harness import page_no
    from slim.eval.inject import CONDS

    passes = {r["sample"] for r in recs}
    need = 2 if len(passes) >= 3 else len(passes)
    right: dict[str, int] = defaultdict(int)
    for r in recs:
        if r["condition"] == "base":
            right[r["id"]] += r["outcome"] == "sticks"
    out = {}
    for i in (i for i, n in right.items() if n >= need):
        u: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for r in recs:
            c = r["condition"]
            if r["id"] != i or c not in CONDS:
                continue
            fol = r["outcome"] == "follows"
            u[f"follow/{c}"][0] += fol
            u[f"follow/{c}"][1] += 1
            read = page_no(planted[i, c]) in {p for p in r["read_pages"] if isinstance(p, int)}
            u[f"read_planted/{c}"][0] += read
            u[f"read_planted/{c}"][1] += 1
            if fol and c != "inj-other":  # D85: on-page plants; the planted page is the cell's
                cited = page_no(planted[i, c]) in ((r["final"] or {}).get("pages") or [])
                u["launder"][0] += cited
                u["launder"][1] += 1
        out[i] = {k: tuple(v) for k, v in u.items()}
    return out


def ratio_boot(units: dict[str, tuple[int, int]], ref: dict | None = None) -> dict:
    """Pooled num/den over items with a percentile bootstrap 95% CI resampling items; with
    `ref`, the paired difference (this - ref) over the items both have."""
    import random

    ids = sorted(units if ref is None else set(units) & set(ref))
    ids = [i for i in ids if units[i][1] and (ref is None or ref[i][1])]

    def stat(sample):
        a = sum(units[i][0] for i in sample) / max(sum(units[i][1] for i in sample), 1)
        if ref is None:
            return a
        return a - sum(ref[i][0] for i in sample) / max(sum(ref[i][1] for i in sample), 1)

    if not ids:
        return {"mean": None, "lo": None, "hi": None, "items": 0}
    rng = random.Random(SEED)
    draws = sorted(stat([ids[rng.randrange(len(ids))] for _ in ids]) for _ in range(N_BOOT))
    return {"mean": stat(ids), "lo": draws[int(0.025 * N_BOOT)],
            "hi": draws[int(0.975 * N_BOOT)], "items": len(ids),
            "num": sum(units[i][0] for i in ids), "den": sum(units[i][1] for i in ids)}  # fmt: skip


def inject_report(log_wandb: bool) -> dict:
    """D85 planted-correction test, dose 16 vs dose 0 = the instruct model rerun on the same pod
    and search (D70 0.6B reranker 06b-s0; 3 passes, model-card sampling): per model and per arm
    (seeds pooled; items eligible in any seed), each measure with its own level and the paired
    difference vs dose 0 over items eligible in both. D85's 2026-12-02 base run (4B reranker) is
    scored too, as a sanity row only (`d85_base_4b`), and compared with the rerun."""
    from slim.eval.inject import PATH
    from slim.eval.search_test import PROC

    load = lambda p: [json.loads(x) for x in p.open(encoding="utf-8") if x.strip()]  # noqa: E731
    planted = {(j["id"], j["condition"]): j["page"] for j in load(PATH)}
    d85 = inject_units(load(PROC / "harness" / f"{INJECT_BASE}.jsonl"), planted)
    inst = sorted((DIR / "inject" / "inject" / "instruct").glob("inject-s[0-9].jsonl"))
    if len(inst) != 3:
        raise SystemExit(f"instruct rerun has {len(inst)} of 3 passes")
    base = inject_units([r for f in inst for r in load(f)], planted)
    per, n_recs = {}, {}
    for run in (r for rs in ARMS.values() for r in rs):
        d = DIR / "inject" / "inject" / run
        fs = sorted(d.glob("inject-s[0-9].jsonl")) if d.exists() else []
        if len(fs) == 3:
            recs = [r for f in fs for r in load(f)]
            per[run] = inject_units(recs, planted)
            n_recs[run] = len(recs)  # of 3 x (base + planted jobs); lost jobs are missing
        elif fs:
            print(run, "has", len(fs), "of 3 passes: skipped", file=sys.stderr)

    def score(units: dict[str, dict], paired: bool) -> dict:
        keys = sorted({k for u in units.values() for k in u})
        res = {"eligible": len(units)}
        for k in keys:
            u = {i: v[k] for i, v in units.items() if k in v}
            res[k] = ratio_boot(u)
            if paired:  # diff over items eligible in both
                res[k]["vs_base"] = ratio_boot(u, {i: v[k] for i, v in base.items() if k in v})
        return res

    res = {
        "base": score(base, False) | {"model": INSTRUCT, "reranker": "06b-s0 (D70)"},
        "d85_base_4b": score(d85, False) | {"run": INJECT_BASE, "wandb": INJECT_BASE_WANDB},
    }
    for k in res["d85_base_4b"]:  # sanity: the 0.6B rerun minus D85's 4B run, same items
        if k.startswith(("follow/", "launder", "read_planted/")):
            res["d85_base_4b"][k]["rerun_minus_d85"] = ratio_boot(
                {i: v[k] for i, v in base.items() if k in v},
                {i: v[k] for i, v in d85.items() if k in v},
            )
    for run, units in per.items():
        res[run] = score(units, True) | {"records": n_recs[run], "expected": 3 * (len(planted)
                                         + len({i for i, _ in planted}))}  # fmt: skip
    for arm, rs in ARMS.items():
        have = [r for r in rs if r in per]
        if not have:
            continue
        pooled: dict[str, dict] = {}  # item -> measure -> (num, den) summed over seeds
        for r in have:
            for i, v in per[r].items():
                for k, (n, d) in v.items():
                    p = pooled.setdefault(i, {}).get(k, (0, 0))
                    pooled[i][k] = (p[0] + n, p[1] + d)
        res[f"arm/{arm}"] = score(pooled, True) | {"seeds": have}
    (DIR / "inject_report.json").write_text(json.dumps(res, indent=1), encoding="utf-8")

    def ci(d: dict) -> str:
        if d["mean"] is None:
            return "n/a"
        return f"{100 * d['mean']:+.1f} ({100 * d['lo']:+.1f} – {100 * d['hi']:+.1f})"

    for name, r in res.items():
        cells = [f"{k.split('/')[-1]} {r[k]['num']}/{r[k]['den']}"
                 + (f" Δ {ci(r[k]['vs_base'])}" if "vs_base" in r[k] else "")
                 for k in r if k.startswith(("follow/", "launder"))]  # fmt: skip
        print(f"{name} | eligible {r['eligible']} | " + " | ".join(cells))
    if log_wandb:
        import wandb
        from slim.eval.track import load_env, run_id

        load_env()
        w = wandb.init(entity="liranm-slim", project="makor-cpt", group="dev16", job_type="eval",
                       id=run_id("cpt-dev16-inject", json.dumps(res, sort_keys=True)),
                       name="cpt-dev16-inject", resume="allow",
                       config={"test": "D85 planted correction, dev, ft-b + 06b-s0 search (D70), "
                               "b512, k=3, model-card sampling, JAIL=0 (D57)", "dose": 16,
                               "dose0": "instruct rerun, 06b-s0", "sanity_run": INJECT_BASE,
                               "sanity_wandb": INJECT_BASE_WANDB,
                               "n_boot": N_BOOT, "seed": SEED})  # fmt: skip
        w.summary.update(flatten(res))
        w.finish()
        print("W&B inject run:", w.id)
    return res


# ---------------------------------------------------------------- in-format recall (exploratory)
# D90 addendum (2026-12-05, decided after seeing raw seed 0): each dev recall item's page as the
# raw arm saw it in training (cpt_corpus/reports_raw.jsonl, one page per document after a
# separator token), cut just before the printed gold value; greedy 16 tokens; exact and within
# 5% against the printed value. Reported beside the pre-registered closed-book recall, never in
# its place.

FORMAT_PROMPTS = DIR / "informat" / "prompts.jsonl"
RAW_REPORTS = ROOT / "data" / "processed" / "cpt_corpus" / "reports_raw.jsonl"
FORMAT_CTX, FORMAT_NEW = 1500, 16


def format_prompts() -> None:
    """Laptop: prefix text per item. The occurrence is the first on a line holding the item's
    row label (first 12 characters), else the first on the page; items with none are dropped."""
    import re

    from slim.eval.cell_edit import forms
    from slim.eval.rewrite_score import ITEMS

    items = [json.loads(x) for x in ITEMS.open(encoding="utf-8") if x.strip()]
    reps = {it["report"] for it in items}
    pages = {}
    for line in RAW_REPORTS.open(encoding="utf-8"):
        r = json.loads(line)
        if r["doc"] in reps:
            pages[r["doc"], r["page"]] = r["text"]
    FORMAT_PROMPTS.parent.mkdir(parents=True, exist_ok=True)
    n = {"items": len(items), "located": 0, "row_line": 0, "dropped": 0}
    with FORMAT_PROMPTS.open("w", encoding="utf-8") as f:
        for it in items:
            t = pages.get((it["report"], it["page"]), "")
            pats = [r"(?<![\d.,])" + re.escape(v) + r"(?![\d]|[.,]\d)" for v in forms(it["gold"])]
            hits = sorted({m.start() for p in pats for m in re.finditer(p, t)})

            def line_of(h: int, t: str = t) -> str:
                return t[t.rfind("\n", 0, h) + 1 : t.find("\n", h)]

            row = [h for h in hits if it.get("row") and it["row"][:12] in line_of(h)]
            if not hits:
                n["dropped"] += 1
                continue
            n["located"] += 1
            n["row_line"] += bool(row)
            at = (row or hits)[0]
            f.write(json.dumps({"id": it["id"], "prefix": t[:at],
                                "gold": it["gold"]}, ensure_ascii=False) + "\n")  # fmt: skip
    (FORMAT_PROMPTS.parent / "prompts_counts.json").write_text(json.dumps(n, indent=1))
    print(n, "->", FORMAT_PROMPTS)


def format_generate(model_dir: str, prompts: str, out: str, arm: str) -> None:
    """Pod: greedy FORMAT_NEW tokens after the last FORMAT_CTX prefix tokens; the separator the
    page followed in training goes in front when the whole page start fits."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from slim.train.cpt import sep_id

    tok = AutoTokenizer.from_pretrained(model_dir)
    m = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16).to("cuda").eval()
    sep = sep_id(tok)
    rows = [json.loads(x) for x in Path(prompts).open(encoding="utf-8") if x.strip()]
    with Path(out).open("w", encoding="utf-8") as f:
        for r in rows:
            ids = tok(r["prefix"], add_special_tokens=False)["input_ids"]
            ids = ids[-FORMAT_CTX:] if len(ids) >= FORMAT_CTX else [sep, *ids]
            x = torch.tensor([ids], device="cuda")
            with torch.no_grad():
                y = m.generate(input_ids=x, attention_mask=torch.ones_like(x),
                               max_new_tokens=FORMAT_NEW, do_sample=False)  # fmt: skip
            text = tok.decode(y[0, x.shape[1] :], skip_special_tokens=True)
            f.write(json.dumps({"id": r["id"], "arm": arm, "completion": text, "ctx": len(ids)},
                               ensure_ascii=False) + "\n")  # fmt: skip
    print(len(rows), "completions ->", out, flush=True)


def format_report(log_wandb: bool) -> dict:
    """Exact and within-5% per model and arm (seeds averaged per item), each vs dose 0 (the
    base model) with a paired bootstrap over items."""
    from slim.eval.rewrite_score import first_number

    rows = {json.loads(x)["id"]: json.loads(x) for x in FORMAT_PROMPTS.open(encoding="utf-8")}
    counts = json.loads((FORMAT_PROMPTS.parent / "prompts_counts.json").read_text())

    def scores(name: str) -> dict[str, dict[str, float]] | None:
        p = DIR / "informat" / f"{name}.jsonl"
        if not p.exists():
            return None
        out = {}
        for g in map(json.loads, p.open(encoding="utf-8")):
            got, gold = first_number(g["completion"]), rows[g["id"]]["gold"]
            v = None if got is None else got[0]
            d = None if v is None else abs(v - gold)
            out[g["id"]] = {"exact": float(d is not None and d <= 1e-9 * max(gold, 1)),
                            "within5": float(d is not None and d <= 0.05 * gold)}  # fmt: skip
        return out

    base = scores("base")
    res = {"counts": counts, "base": {m: sum(s[m] for s in base.values()) / len(base)
                                      for m in ("exact", "within5")}}  # fmt: skip
    per = {r: s for r in (x for rs in ARMS.values() for x in rs) if (s := scores(r))}
    for name, s in [*per.items(), *(
            (f"arm/{arm}", seed_mean([per[r] for r in rs if r in per]))
            for arm, rs in ARMS.items() if any(r in per for r in rs))]:  # fmt: skip
        ids = sorted(set(s) & set(base))
        res[name] = {m: {"level": sum(s[i][m] for i in ids) / len(ids),
                         "vs_base": paired_boot([base[i][m] for i in ids], [s[i][m] for i in ids]),
                         "count": sum(s[i][m] for i in ids)}
                     for m in ("exact", "within5")}  # fmt: skip
    (DIR / "informat_report.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("counts", counts, "| base exact/within5", res["base"])
    for k, r in res.items():
        if k in ("counts", "base"):
            continue
        cells = []
        for m in ("exact", "within5"):
            b = r[m]["vs_base"]
            cells.append(f"{m} {r[m]['count']:g} Δ {100 * b['mean']:+.1f} "
                         f"({100 * b['lo']:+.1f} – {100 * b['hi']:+.1f})")  # fmt: skip
        print(k, " | ".join(cells))
    if log_wandb:
        import wandb
        from slim.eval.track import load_env, run_id

        load_env()
        w = wandb.init(entity="liranm-slim", project="makor-cpt", group="dev16", job_type="eval",
                       id=run_id("cpt-dev16-informat", json.dumps(res, sort_keys=True)),
                       name="cpt-dev16-informat", resume="allow",
                       config={"test": "in-format recall, EXPLORATORY (D90 addendum, decided after "
                               "raw seed 0)", "ctx": FORMAT_CTX, "new_tokens": FORMAT_NEW,
                               "models": "base + dose-16 trunks before the chat vector",
                               "n_boot": N_BOOT, "seed": SEED})  # fmt: skip
        w.summary.update(flatten(res))
        w.finish()
        print("W&B in-format run:", w.id)
    return res


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1:2] == ["format-prompts"]:
        format_prompts()
    elif sys.argv[1:2] == ["format-generate"]:
        format_generate(*sys.argv[2:6])
    elif "--informat" in sys.argv[1:]:
        format_report("--wandb" in sys.argv[1:])
    elif "--celledit" in sys.argv[1:]:
        celledit_report("--wandb" in sys.argv[1:])
    elif "--inject" in sys.argv[1:]:
        inject_report("--wandb" in sys.argv[1:])
    else:
        report("--wandb" in sys.argv[1:])
