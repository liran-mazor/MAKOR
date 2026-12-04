"""Exploratory, added after the sealed look (2026-12-04): Qwen3-Embedding-8B, untrained, dense.

Vectors from runs/modal_jobs/qwen3_8b_extra.py. Nothing pre-declared is changed: the sealed
report.json and the B2 result (16 systems, tau-b) stay as they are; no tau is recomputed.
- sealed: r@10 / r@20 on the 615 search questions, per-filing search as sealed_search.main_job,
  minus untrained BGE-M3 dense with the sealed_run paired bootstrap (report-clustered, 10K, seed 0).
- analyst: hit@10 any gold on the 292 analyst (60 held-out + 232 dev) and the 619 AI-written
  (504 held-out + 115 dev) questions, as analyst_ranking.b2_report, with its clustered CI.
Only aggregates are printed or written.

    uv run python -m slim.eval.qwen3_8b_extra report
    uv run --extra track python -m slim.eval.qwen3_8b_extra wandb
"""

import json
import subprocess
import sys

import numpy as np

from slim.eval import analyst_ranking as ar
from slim.eval import sealed_run as sr
from slim.eval.embed_compare import dense, held_questions

NAME = "qwen3-emb-8b"
LABEL = "exploratory, added after the sealed look (2026-12-04)"
SEALED_OUT = sr.out_dir("sealed") / "extra" / NAME
HELD_Q = ar.A / "work_qwen3_8b" / "q_held.npy"
B2_OUT = ar.A / "b2_extra_qwen3_8b.json"


def _norm(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def sealed() -> dict:
    d = sr.out_dir("sealed")
    qs = sr._jl(d / "questions.jsonl")
    corpus = sr._jl(d / "corpus.jsonl")
    nums = {r["page_id"]: sr.page_numbers(r["text"]) for r in corpus}
    ids = json.loads((SEALED_OUT / "ids.json").read_text())
    assert ids == [r["page_id"] for r in corpus]
    P, Q = _norm(np.load(SEALED_OUT / "pages.npy")), _norm(np.load(SEALED_OUT / "q.npy"))
    rows: dict[str, list[int]] = {}
    for i, r in enumerate(corpus):
        rows.setdefault(r["filing"], []).append(i)
    ranked = {}
    for qi, q in enumerate(qs):  # per filing, top 100 by cosine (sealed_search._top)
        c = rows[q["filing"]]
        ranked[q["id"]] = [ids[c[j]] for j in np.argsort(-(P[c] @ Q[qi]))[:100]]
    base = {q: [p for p, _ in v] for q, v in sr._load(d / "first.json.gz")["bgem3"].items()}
    Vq, Vb = sr._vals(ranked, qs, nums), sr._vals(base, qs, nums)
    Ws = {
        "point": sr.point(qs),
        "clustered": sr.resamples(qs, True),
        "question": sr.resamples(qs, False),
    }
    reported = json.loads((d / "report.json").read_text())["arms"]["bgem3"]["r@10"]
    b10 = float(sr._ratio(Vb, "r@10", Ws["point"]))
    assert abs(b10 - reported) < 1e-9, (b10, reported)  # the BGE-M3 row reproduces
    res = {
        "label": LABEL,
        "questions": len(qs),
        "bootstrap": "report-clustered, 10K, seed 0",
        "baseline": "untrained BGE-M3 dense (sealed report arm bgem3)",
        "arms": {
            NAME: {m: float(sr._ratio(Vq, m, Ws["point"])) for m in sr.METRICS},
            "bgem3": {m: float(sr._ratio(Vb, m, Ws["point"])) for m in sr.METRICS},
        },
        "vs_bgem3": {m: sr.compare(Vq, Vb, m, Ws) for m in ("r@10", "r@20")},
    }
    (SEALED_OUT / "result.json").write_text(json.dumps(res, indent=1))
    return res


def _hit(rank: dict, qs: list[dict]) -> np.ndarray:
    return ar._hits(rank, qs, True)


def analyst() -> dict:
    hq = held_questions()
    han = ar.analyst()
    dan, dai = ar._dev_sets()
    ids, P, Q504 = ar._cached(NAME)  # D65 held-out page and query vectors of this model
    Qh = _norm(np.load(HELD_Q))
    C = _norm(Q504[list(range(0, 504, ar.CHECK_EVERY))])
    cos = (Qh[60:] * C).sum(1)  # re-encoded check questions vs the cached held-out queries
    dev_ids, Pd, Qd = ar._dev_vecs(NAME)
    dev = dense(dev_ids, Pd, Qd, dan + dai)
    rows = {
        NAME: (dense(ids, P, Qh[:60], han), dense(ids, P, Q504, hq), dev, dev),
    }
    f_held = json.loads((ar.W / "first_stage.json").read_text())["bge-m3"]
    f_dev = json.loads((ar.WD / "first_stage.json").read_text())["bge-m3"]
    rows["bge-m3 (check)"] = (f_held, dense(*ar._cached("bge-m3"), hq), f_dev, f_dev)
    ra = np.array([q["filing"] for q in han + dan])
    rb = np.array([q["filing"] for q in hq + dai])
    reps = sorted(set(ra))
    ga = [np.flatnonzero(ra == f) for f in reps]
    gb = [np.flatnonzero(rb == f) for f in reps]
    out = {}
    for name, (a_held, b_held, a_dev, b_dev) in rows.items():
        Ha = np.concatenate([_hit(a_held, han), _hit(a_dev, dan)])
        Hb = np.concatenate([_hit(b_held, hq), _hit(b_dev, dai)])
        bs = np.array([(Ha[ia].mean(), Hb[ib].mean()) for ia, ib in ar._boot(ga, gb, 10000, 0)])
        lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
        out[name] = {
            "analyst_hit@10": round(float(Ha.mean()), 4),
            "analyst_ci95": [round(float(lo[0]), 4), round(float(hi[0]), 4)],
            "ai_hit@10": round(float(Hb.mean()), 4),
            "ai_ci95": [round(float(lo[1]), 4), round(float(hi[1]), 4)],
            "dev_analyst_hit@10": round(float(Ha[len(han) :].mean()), 4),
            "dev_ai_hit@10": round(float(Hb[len(hq) :].mean()), 4),
            "held_analyst_hit@10": round(float(Ha[: len(han)].mean()), 4),
            "held_ai_hit@10": round(float(Hb[: len(hq)].mean()), 4),
        }
    b2 = json.loads((ar.A / "b2_result.json").read_text(encoding="utf-8"))
    ref = b2["rows"]["BGE-M3 dense (untrained)"]
    chk = out.pop("bge-m3 (check)")
    assert all(chk[k] == ref[k] for k in chk), (chk, ref)  # the B2 BGE-M3 row reproduces
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout
    res = {
        "label": LABEL,
        "descriptive_only": "no Kendall tau recomputed; b2_result.json "
        "(16 systems, tau-b 0.790) unchanged",
        "system": "Qwen3-Embedding-8B (untrained, dense alone)",
        "row": out[NAME],
        "questions": {"analyst": len(han) + len(dan), "ai": len(hq) + len(dai)},
        "metric": "hit@10, any gold page in the top 10",
        "bootstrap": "as b2_report: clustered by report (41), 10K, seed 0",
        "bge_m3_row_reproduced": True,
        "check_query_cos": {"min": round(float(cos.min()), 4), "mean": round(float(cos.mean()), 4)},
        "held_out_vectors": "search_test/embed_out/qwen3-emb-8b/held (D65 industry run, "
        "runs/runpod/industry_open.py)",
        "commit": commit.strip(),
        "seed": 0,
    }
    B2_OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def report() -> None:
    s = sealed()
    for m, c in s["vs_bgem3"].items():
        lo, hi = c["ci_clustered"]
        print(
            f"sealed {m}: {NAME} {c['a']:.3f} vs bgem3 {c['b']:.3f}, d {c['d']:+.3f} "
            f"({lo:+.3f} – {hi:+.3f}), p {c['p']:.4f}"
        )
    a = analyst()
    print(json.dumps({k: a[k] for k in ("row", "check_query_cos")}, indent=1))


def wandb() -> None:
    import wandb as wb
    from slim.eval.track import ENTITY, load_env, run_id

    load_env()
    s = json.loads((SEALED_OUT / "result.json").read_text())
    a = json.loads(B2_OUT.read_text(encoding="utf-8"))
    meta = json.loads((ar.A / "work_qwen3_8b" / "meta.json").read_text())
    cfg = meta | {"seed": 0, "label": LABEL, "approved": "Liran 2026-12-04"}
    out = []
    rid = run_id("sealed_extra", NAME, meta["commit"])
    run = wb.init(
        entity=ENTITY,
        project="makor-search",
        id=rid,
        name=f"sealed-extra/{NAME}",
        group="sealed-run",
        tags=["exploratory", "after-sealed-look"],
        resume="allow",
        config=cfg,
    )
    flat = {f"arm/{n}/{m}": v for n, ms in s["arms"].items() for m, v in ms.items()}
    for m, c in s["vs_bgem3"].items():
        flat |= {
            f"vs_bgem3/{m}/d": c["d"],
            f"vs_bgem3/{m}/lo": c["ci_clustered"][0],
            f"vs_bgem3/{m}/hi": c["ci_clustered"][1],
            f"vs_bgem3/{m}/p": c["p"],
        }
    run.summary.update(flat | {"questions": s["questions"]})
    run.finish()
    out.append(rid)
    rid = run_id("analyst_b2_extra", NAME, meta["commit"])
    run = wb.init(
        entity=ENTITY,
        project="makor-search",
        id=rid,
        name=f"analyst-questions/b2-extra-{NAME}",
        group="human-checks",
        tags=["b2", "exploratory", "descriptive"],
        resume="allow",
        config=cfg,
    )
    r = a["row"]
    run.summary.update(
        {
            "analyst_hit@10": r["analyst_hit@10"],
            "analyst_lo": r["analyst_ci95"][0],
            "analyst_hi": r["analyst_ci95"][1],
            "ai_hit@10": r["ai_hit@10"],
            "ai_lo": r["ai_ci95"][0],
            "ai_hi": r["ai_ci95"][1],
        }
        | a["questions"]
    )
    run.finish()
    out.append(rid)
    print("W&B runs", *out)


if __name__ == "__main__":
    {"report": report, "wandb": wandb}[sys.argv[1]]()
