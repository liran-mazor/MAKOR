"""End-to-end report (D75, D77): the same agent on three search stacks, k samples per question.

Every number is an aggregate; nothing here prints or logs question text, ids or answers, so it
is safe on the sealed records. Metrics (D77 metric rules, from docs/notes/paper2_metrics.md):
  acc            answer right, answerable questions (mean over the k samples)
  pass^k, pass@k all k right / any of k right
  right+gold     right and cites a gold page
  cite_prec/rec  cited pages that are gold / gold pages cited (single-report answerable)
  shown          search showed a gold page in any result list
  acc|shown, acc|not shown, shown-but-wrong   is the answer gain a search gain?
  explained      share of the acc gain that more gold-shown explains (counterfactual: b's
                 accuracy given shown / not shown, weighted by a's shown rate)
  refuse_unans   says "not in the report" on unanswerable questions
  over_refusal   gives no answer on answerable questions
  combined       harmonic mean of acc and refuse_unans
  tokens/correct output tokens per right answer (all questions)
Error bars: paired bootstrap, 10,000 resamples, seed 0, reports then questions (the k samples
stay together); Holm over the two headline acc comparisons. Efficiency: median and p95 per
record of output tokens, turns, searches and seconds.

    uv run python -m slim.eval.e2e_report dev|sealed UNTRAINED MAKOR COMMERCIAL  # record stems
    uv run python -m slim.eval.e2e_report wandb dev|sealed
"""

import json
import sys
from pathlib import Path

import numpy as np

from slim.eval import harness as h
from slim.eval.sealed_run import holm, point, resamples
from slim.eval.search_test import PROC

STACKS = ("untrained", "makor", "commercial")
HEADS = {"makor - untrained": ("makor", "untrained"), "makor - commercial": ("makor", "commercial")}
MORE = {"commercial - untrained": ("commercial", "untrained")}


def _dir(split: str) -> Path:
    return PROC / "test" / "harness" if split == "sealed" else PROC / "harness"


def _questions(split: str) -> dict[str, dict]:
    one, cross = (h.sealed_set(), h.sealed_cross()) if split == "sealed" else (
        h.dev_set(), h.cross_set())  # fmt: skip
    qs = {q["id"]: q | {"set": q.get("set") or "d71"} for q in one}
    qs |= {q["id"]: q | {"set": "cross"} for q in cross}
    return qs


def _load(path: Path) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for line in path.open(encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            out.setdefault(r["id"], []).append(r)
    return out


def per_question(rs: list[dict], cross: bool) -> dict[str, float]:
    """Numerators and denominators for one question's k samples (each a mean over samples)."""
    k = len(rs)
    gold = set(rs[0]["gold_pages"] or [])
    ans = bool(gold)
    right = [bool(r["grade"]["correct"]) for r in rs]
    shown = [bool(set(r.get("seen_pages") or []) & gold) for r in rs]
    v = {"ans": float(ans), "unans": float(not ans), "one": 1.0}
    if not ans:
        return v | {"refuse": sum(right) / k}
    v |= {
        "acc": sum(right) / k,
        "all_k": float(all(right)),
        "any_k": float(any(right)),
        "right_gold": sum(
            c and bool(r["grade"].get("cited_gold")) for c, r in zip(right, rs, strict=True)
        )
        / k,
        "no_answer": sum(not r["grade"].get("answered") for r in rs) / k,
        "shown": sum(shown) / k,
        "shown_right": sum(s and c for s, c in zip(shown, right, strict=True)) / k,
        "unshown": sum(not s for s in shown) / k,
        "unshown_right": sum(c and not s for s, c in zip(shown, right, strict=True)) / k,
        "shown_wrong": sum(s and not c for s, c in zip(shown, right, strict=True)) / k,
    }
    if not cross:  # cross-report citations name pages in five reports: no page-level match
        cited = [set((r.get("final") or {}).get("pages") or []) for r in rs]
        with_pages = [c for c in cited if c]
        v |= {"cite_rec": sum(len(c & gold) / len(gold) for c in cited) / k, "single": 1.0}
        if with_pages:
            v |= {"cite_prec": float(np.mean([len(c & gold) / len(c) for c in with_pages])),
                  "has_cites": 1.0}  # fmt: skip
    return v


RATIOS = {  # metric: (numerator, denominator)
    "acc": ("acc", "ans"),
    "pass^k": ("all_k", "ans"),
    "pass@k": ("any_k", "ans"),
    "right+gold": ("right_gold", "ans"),
    "cite_prec": ("cite_prec", "has_cites"),
    "cite_rec": ("cite_rec", "single"),
    "shown": ("shown", "ans"),
    "acc|shown": ("shown_right", "shown"),
    "acc|not shown": ("unshown_right", "unshown"),
    "shown-but-wrong": ("shown_wrong", "shown"),
    "refuse_unans": ("refuse", "unans"),
    "over_refusal": ("no_answer", "ans"),
    "tokens/correct": ("tokens", "correct"),
}


def _r(V: dict, key: str, W: np.ndarray) -> np.ndarray:
    num, den = RATIOS[key]
    return (W @ V[num]) / np.maximum(W @ V[den], 1e-12)


def metric(V: dict, key: str, W: np.ndarray) -> np.ndarray:
    if key == "combined":
        a, r = _r(V, "acc", W), _r(V, "refuse_unans", W)
        return 2 * a * r / np.maximum(a + r, 1e-12)
    return _r(V, key, W)


def explained(A: dict, Bv: dict, W: np.ndarray) -> np.ndarray:
    """Share of acc(A) - acc(B) that A's higher gold-shown rate explains: B's conditional
    accuracies reweighted by A's shown rate, over the whole gap."""
    s_a = _r(A, "shown", W)
    cf = s_a * _r(Bv, "acc|shown", W) + (1 - s_a) * _r(Bv, "acc|not shown", W)
    gap = _r(A, "acc", W) - _r(Bv, "acc", W)
    return (cf - _r(Bv, "acc", W)) / np.where(np.abs(gap) < 1e-9, np.nan, gap)


METRICS = (*RATIOS, "combined")


def _contrast(A: dict, Bv: dict, Ws: dict) -> dict:
    out = {}
    for m in METRICS:
        r = {"a": float(metric(A, m, Ws["point"])), "b": float(metric(Bv, m, Ws["point"]))}
        r["d"] = r["a"] - r["b"]
        for name in ("clustered", "question"):
            d = metric(A, m, Ws[name]) - metric(Bv, m, Ws[name])
            r[f"ci_{name}"] = [float(x) for x in np.nanpercentile(d, [2.5, 97.5])]
            if name == "clustered":
                r["p"] = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
        out[m] = r
    e = explained(A, Bv, Ws["clustered"])
    ci = [float(x) for x in np.nanpercentile(e, [2.5, 97.5])]
    out["explained"] = {"d": float(explained(A, Bv, Ws["point"])), "ci_clustered": ci}
    return out


def _eff(recs: dict[str, list[dict]]) -> dict:
    rs = [r for v in recs.values() for r in v]
    cols = {
        "tokens_out": [r.get("tokens_out", 0) for r in rs],
        "turns": [r.get("turns", 0) for r in rs],
        "searches": [sum(c.get("name") == "search" for c in r.get("tool_calls") or []) for r in rs],
        "seconds": [r.get("seconds", 0) for r in rs],
    }
    return {k: {"median": float(np.median(v)), "p95": float(np.percentile(v, 95)),
                "mean": float(np.mean(v))} for k, v in cols.items()}  # fmt: skip


def report(split: str, *stems: str) -> None:
    assert len(stems) == 3, "give the untrained, MAKOR and commercial record stems"
    d = _dir(split)
    Q = _questions(split)
    R = {s: _load(d / f"{stem}.jsonl") for s, stem in zip(STACKS, stems, strict=True)}
    ids = sorted(set.intersection(*(set(r) for r in R.values())) & set(Q))
    k = {len(v) for r in R.values() for v in r.values()}
    res: dict = {"split": split, "records": dict(zip(STACKS, stems, strict=True)),
                 "questions": len(ids), "k": sorted(k),
                 "missing": {s: len(set(Q) - set(r)) for s, r in R.items()}}  # fmt: skip
    groups = {"pooled": ids}
    if split == "sealed":
        groups |= {"d71": [i for i in ids if Q[i]["set"] in ("d71", "cross")],
                   "d77": [i for i in ids if Q[i]["set"] == "d77"]}  # fmt: skip
    for g, gids in groups.items():
        qs = [{"id": i, "filing": Q[i]["filing"]} for i in gids]
        Ws = {"point": point(qs), "clustered": resamples(qs, True),
              "question": resamples(qs, False)}  # fmt: skip
        V = {}
        for s in STACKS:
            rows = [per_question(R[s][i], "filings" in Q[i]) for i in gids]
            for i, row in zip(gids, rows, strict=True):
                row["tokens"] = float(np.mean([r.get("tokens_out", 0) for r in R[s][i]]))
                row["correct"] = float(np.mean([bool(r["grade"]["correct"]) for r in R[s][i]]))
            keys = {x for row in rows for x in row}
            V[s] = {x: np.array([row.get(x, 0.0) for row in rows]) for x in keys}
            for x in {n for pair in RATIOS.values() for n in pair} - keys:
                V[s][x] = np.zeros(len(rows))
        out = {"questions": len(gids), "answerable": int(V["makor"]["ans"].sum()),
               "stacks": {s: {m: float(metric(V[s], m, Ws["point"])) for m in METRICS}
                          for s in STACKS}}  # fmt: skip
        out["headline"] = {n: _contrast(V[a], V[b], Ws) for n, (a, b) in HEADS.items()}
        out["more"] = {n: _contrast(V[a], V[b], Ws) for n, (a, b) in MORE.items()}
        for n, p in holm({n: c["acc"]["p"] for n, c in out["headline"].items()}).items():
            out["headline"][n]["acc"]["p_holm"] = p
        res[g] = out
    res["efficiency"] = {s: _eff({i: R[s][i] for i in ids}) for s in STACKS}
    path = d / f"e2e_report-{split}.json"
    path.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"{split}: {len(ids)} questions, k={res['k']} -> {path}")
    for g in groups:
        print(f"[{g}] {res[g]['questions']} questions")
        print(f"  {'metric':16}" + "".join(f"{s:>12}" for s in STACKS))
        for m in METRICS:
            print(f"  {m:16}" + "".join(f"{res[g]['stacks'][s][m]:12.3f}" for s in STACKS))
        for n, c in {**res[g]["headline"], **res[g]["more"]}.items():
            r = c["acc"]
            lo, hi = r["ci_clustered"]
            e = c["explained"]
            p = r.get("p_holm", r["p"])
            print(f"  {n}: acc {r['d']:+.3f} ({lo:+.3f} – {hi:+.3f}) p {p:.3f}"
                  f"; search explains {e['d']:.2f}")  # fmt: skip
    for s, e in res["efficiency"].items():
        cells = [f"{k} {v['median']:.0f}/{v['p95']:.0f}" for k, v in e.items()]
        print(f"  {s:11} " + "  ".join(cells))


def wandb(split: str) -> None:
    """One makor-harness run per e2e report: aggregates only (sealed-safe)."""
    import wandb as wb
    from slim.eval.track import ENTITY, load_env, run_id

    load_env()
    path = _dir(split) / f"e2e_report-{split}.json"
    res = json.loads(path.read_text(encoding="utf-8"))
    rid = run_id("e2e_report", split, *res["records"].values())
    run = wb.init(entity=ENTITY, project="makor-harness", id=rid, name=f"e2e-report-{split}",
                  group="e2e-report", job_type="e2e", resume="allow",
                  config={"split": split, "records": res["records"], "k": res["k"]})  # fmt: skip
    flat = {"questions": res["questions"]}
    for g in ("pooled", "d71", "d77"):
        if g not in res:
            continue
        for s, ms in res[g]["stacks"].items():
            flat |= {f"{g}/{s}/{m}": v for m, v in ms.items()}
        for sec in ("headline", "more"):
            for n, c in res[g][sec].items():
                for m, r in c.items():
                    key = f"{g}/{sec}/{n}/{m}"
                    lo, hi = r["ci_clustered"]
                    flat |= {f"{key}/d": r["d"], f"{key}/lo": lo, f"{key}/hi": hi}
                    flat |= {f"{key}/{x}": r[x] for x in ("p", "p_holm") if x in r}
    for s, e in res["efficiency"].items():
        for k, v in e.items():
            flat |= {f"efficiency/{s}/{k}/{x}": v[x] for x in ("median", "p95")}
    run.summary.update(flat)
    run.finish()
    print(f"W&B run {rid}")


if __name__ == "__main__":
    if sys.argv[1] == "wandb":
        wandb(sys.argv[2])
    else:
        report(*sys.argv[1:])
