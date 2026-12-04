"""Exploratory, added after the sealed look (2026-12-04): the Hebrew Semantic Retrieval National
Challenge 1st-place system (HebArabNlpProject/Semantic-Retrieval-1st-place, author victord),
untrained on our data, full pipeline as published (6 dense encoders + bm25s, z-scored fusion,
top 250 -> their fine-tuned bge-reranker-v2-m3, blended; their own 512 / 1,024 / 2,048-token
windows; per-query time budget off). Rankings from runs/modal_jobs/hebsr.py, top 20 per question.
Nothing pre-declared changes: the sealed report.json, b2_result.json (16 systems, tau-b) and the
B3 tau stay as they are; this system is a row outside them.
- sealed: r@10 / r@20 on the 615 search questions minus untrained BGE-M3 dense, sealed_run paired
  bootstrap (report-clustered, 10K, seed 0).
- B2: hit@10 any gold on the 292 analyst and 619 AI-written questions, as analyst_ranking.b2_report,
  descriptive only (no tau).
- SEC: hit@10 any gold on the 237 SEC staff-comment questions (B3 set), report-clustered CI,
  outside the B3 tau.
Only aggregates are printed or written.

    uv run python -m slim.eval.hebsr report
    uv run --extra track python -m slim.eval.hebsr wandb
"""

import hashlib
import json
import subprocess
import sys

import numpy as np

from slim.eval import analyst_ranking as ar
from slim.eval import sealed_run as sr
from slim.eval.runpod_extra import _b2_sets
from slim.eval.search_test import PROC

NAME = "hebsr-1st"
SYSTEM = "Hebrew Semantic Retrieval Challenge 1st place (victord), full pipeline, untrained"
LABEL = "exploratory, added after the sealed look (2026-12-04)"
SEALED_OUT = sr.out_dir("sealed") / "extra" / NAME
W = PROC / "extra_hebsr"
B2_OUT = ar.A / "b2_extra_hebsr.json"
SEC_Q = PROC / "sec_qs" / "dev_sec.jsonl"
SEC_SHA = "a65550370458e3c781dab3455c1bf1c3f03287c91809fbc501bcae2a35e697fb"
SEC_OUT = W / "sec_result.json"


def _ranked(path) -> dict[str, list[str]]:
    return {q: [p for p, _ in v] for q, v in json.loads(path.read_text())["ranked"].items()}


def sealed() -> dict:
    d = sr.out_dir("sealed")
    qs = sr._jl(d / "questions.jsonl")
    corpus = sr._jl(d / "corpus.jsonl")
    nums = {r["page_id"]: sr.page_numbers(r["text"]) for r in corpus}
    ranked = _ranked(SEALED_OUT / "ranked_sealed.json")
    assert set(ranked) == {q["id"] for q in qs}
    base = {q: [p for p, _ in v] for q, v in sr._load(d / "first.json.gz")["bgem3"].items()}
    Vh, Vb = sr._vals(ranked, qs, nums), sr._vals(base, qs, nums)
    Ws = {"point": sr.point(qs), "clustered": sr.resamples(qs, True),
          "question": sr.resamples(qs, False)}  # fmt: skip
    reported = json.loads((d / "report.json").read_text())["arms"]["bgem3"]["r@10"]
    b10 = float(sr._ratio(Vb, "r@10", Ws["point"]))
    assert abs(b10 - reported) < 1e-9, (b10, reported)  # the BGE-M3 row reproduces
    res = {"label": LABEL, "system": SYSTEM, "questions": len(qs),
           "bootstrap": "report-clustered, 10K, seed 0",
           "baseline": "untrained BGE-M3 dense (sealed report arm bgem3)",
           "list_depth": "their predict() top 20; every metric here needs at most 20",
           "arms": {NAME: {m: float(sr._ratio(Vh, m, Ws["point"])) for m in sr.METRICS},
                    "bgem3": {m: float(sr._ratio(Vb, m, Ws["point"])) for m in sr.METRICS}},
           "vs_bgem3": {m: sr.compare(Vh, Vb, m, Ws) for m in ("r@10", "r@20")}}  # fmt: skip
    (SEALED_OUT / "result.json").write_text(json.dumps(res, indent=1))
    return res


def _commit() -> str:
    out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout
    return out.strip()


def analyst() -> dict:
    sets = _b2_sets()
    h = _ranked(W / "ranked_b2.json")
    r = {s: {q["id"]: h[f"{s}|{q['id']}"] for q in qs} for s, qs in sets.items()}
    han, hq, dan, dai = sets["held_an"], sets["held_ai"], sets["dev_an"], sets["dev_ai"]
    ra = np.array([q["filing"] for q in han + dan])
    rb = np.array([q["filing"] for q in hq + dai])
    reps = sorted(set(ra))
    ga = [np.flatnonzero(ra == f) for f in reps]
    gb = [np.flatnonzero(rb == f) for f in reps]
    Ha = np.concatenate([ar._hits(r["held_an"], han, True), ar._hits(r["dev_an"], dan, True)])
    Hb = np.concatenate([ar._hits(r["held_ai"], hq, True), ar._hits(r["dev_ai"], dai, True)])
    bs = np.array([(Ha[ia].mean(), Hb[ib].mean()) for ia, ib in ar._boot(ga, gb, 10000, 0)])
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    row = {"analyst_hit@10": round(float(Ha.mean()), 4),
           "analyst_ci95": [round(float(lo[0]), 4), round(float(hi[0]), 4)],
           "ai_hit@10": round(float(Hb.mean()), 4),
           "ai_ci95": [round(float(lo[1]), 4), round(float(hi[1]), 4)],
           "dev_analyst_hit@10": round(float(Ha[len(han) :].mean()), 4),
           "dev_ai_hit@10": round(float(Hb[len(hq) :].mean()), 4),
           "held_analyst_hit@10": round(float(Ha[: len(han)].mean()), 4),
           "held_ai_hit@10": round(float(Hb[: len(hq)].mean()), 4)}  # fmt: skip
    res = {"label": LABEL, "descriptive_only": "no Kendall tau recomputed; b2_result.json "
           "(16 systems, tau-b 0.790) unchanged", "system": SYSTEM, "row": row,
           "questions": {"analyst": len(han) + len(dan), "ai": len(hq) + len(dai)},
           "metric": "hit@10, any gold page in the top 10",
           "bootstrap": "as b2_report: clustered by report (41), 10K, seed 0",
           "page_text": "held-out: ctx + page (D65); dev: sealed-run dev corpus (as B2)",
           "commit": _commit(), "seed": 0}  # fmt: skip
    B2_OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def sec() -> dict:
    got = hashlib.sha256(SEC_Q.read_bytes()).hexdigest()
    if got != SEC_SHA:
        sys.exit(f"SEC question file SHA-256 {got} != frozen {SEC_SHA}; stopping")
    qs = [json.loads(x) for x in SEC_Q.open(encoding="utf-8")]
    qs = [q | {"gold": set(q["gold"])} for q in qs]
    H = ar._hits(_ranked(W / "ranked_sec.json"), qs, True)
    rf = np.array([q["filing"] for q in qs])
    groups = [np.flatnonzero(rf == f) for f in sorted(set(rf))]
    bs = np.array([H[ia].mean() for ia, _ in ar._boot(groups, groups, 10000, 0)])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    res = {"label": LABEL, "system": SYSTEM, "outside_b3_tau": True, "questions": len(qs),
           "file_sha256": got, "metric": "hit@10, any gold page in the top 10",
           "hit@10": round(float(H.mean()), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)],
           "bootstrap": f"clustered by report ({len(groups)}), 10K, seed 0",
           "commit": _commit(), "seed": 0}  # fmt: skip
    SEC_OUT.write_text(json.dumps(res, indent=1))
    return res


def report() -> None:
    s = sealed()
    for m, c in s["vs_bgem3"].items():
        lo, hi = c["ci_clustered"]
        print(f"sealed {m}: {NAME} {c['a']:.3f} vs bgem3 {c['b']:.3f}, d {c['d']:+.3f} "
              f"({lo:+.3f} – {hi:+.3f}), p {c['p']:.4f}")  # fmt: skip
    print("b2", json.dumps(analyst()["row"]))
    x = sec()
    print(f"sec hit@10 {x['hit@10']:.3f} {x['ci95']}")


def wandb() -> None:
    import wandb as wb
    from slim.eval.track import ENTITY, load_env, run_id

    load_env()
    s = json.loads((SEALED_OUT / "result.json").read_text())
    a = json.loads(B2_OUT.read_text(encoding="utf-8"))
    x = json.loads(SEC_OUT.read_text())
    meta = json.loads((W / "meta.json").read_text())
    cfg = {k: v for k, v in meta.items() if k != "containers_meta"}
    cfg |= {"seed": 0, "label": LABEL, "approved": "Liran 2026-12-04", "system": SYSTEM}
    out = []

    def log(kind, name, group, tags, summary):
        rid = run_id(kind, NAME, meta["commit"])
        run = wb.init(entity=ENTITY, project="makor-search", id=rid, name=name, group=group,
                      tags=tags, resume="allow", config=cfg)  # fmt: skip
        run.summary.update(summary)
        run.finish()
        out.append(rid)

    flat = {f"arm/{n}/{m}": v for n, ms in s["arms"].items() for m, v in ms.items()}
    for m, c in s["vs_bgem3"].items():
        flat |= {f"vs_bgem3/{m}/d": c["d"], f"vs_bgem3/{m}/lo": c["ci_clustered"][0],
                 f"vs_bgem3/{m}/hi": c["ci_clustered"][1], f"vs_bgem3/{m}/p": c["p"]}  # fmt: skip
    log("sealed_extra", f"sealed-extra/{NAME}", "sealed-run",
        ["exploratory", "after-sealed-look"], flat | {"questions": s["questions"]})  # fmt: skip
    r = a["row"]
    log("analyst_b2_extra", f"analyst-questions/b2-extra-{NAME}", "human-checks",
        ["b2", "exploratory", "descriptive"],
        {"analyst_hit@10": r["analyst_hit@10"], "analyst_lo": r["analyst_ci95"][0],
         "analyst_hi": r["analyst_ci95"][1], "ai_hit@10": r["ai_hit@10"],
         "ai_lo": r["ai_ci95"][0], "ai_hi": r["ai_ci95"][1]} | a["questions"])  # fmt: skip
    log("sec_b3_extra", f"sec-questions/b3-extra-{NAME}", "human-checks",
        ["b3", "exploratory", "outside-tau"],
        {"sec_hit@10": x["hit@10"], "sec_lo": x["ci95"][0], "sec_hi": x["ci95"][1],
         "questions": x["questions"]})  # fmt: skip
    print("W&B runs", *out)


if __name__ == "__main__":
    {"report": report, "wandb": wandb}[sys.argv[1]]()
