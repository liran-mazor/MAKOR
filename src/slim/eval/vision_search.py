"""Exploratory vision first stage on the held-out split (docs/notes/vision_search_plan.md).

The Modal job (runs/modal_jobs/vision_search.py) writes each question's top 100 pages from an
off-the-shelf page-image retriever; this module scores them against the existing held-out text
rankings with sealed_run's metric (one gold slot per cited page) and its report-clustered paired
bootstrap, then logs to W&B.

    uv run python -m slim.eval.vision_search report NAME      # -> vision_search/NAME/report.json
    uv run --extra track python -m slim.eval.vision_search wandb NAME
"""

import gzip
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from slim.eval.search_test import PROC

ROOT = PROC.parents[1]
OUT = PROC / "vision_search"
TRAIN_QS = PROC / "rerank_train_v2.jsonl"
TS = PROC / "train_search"
RR_RUN = TS / "runs" / "20261125-1255-de44580-06b-s0"
FTB = PROC / "search_test" / "embed_out" / "ft-b" / "held"  # MAKOR-Embed, seed 13
REPORT_METRICS = ("r@10", "r@20", "ndcg@10")


def held_questions() -> list[dict]:
    rows = [json.loads(x) for x in TRAIN_QS.open(encoding="utf-8")]
    return [r for r in rows if r["held_out"]]


def pdf_path(filing: str) -> Path:
    return ROOT / "data" / "raw" / f"{filing}.pdf"


def _dense(ids: list[str], P: np.ndarray, Q: np.ndarray, qs: list[dict]) -> dict:
    from slim.eval.embed_compare import dense

    return dense(ids, P, Q, qs)


def text_rows(qs: list[dict]) -> dict[str, dict[str, list[str]]]:
    """The existing held-out text rankings, question id -> ranked page ids (for qs)."""
    want, qs = qs, held_questions()  # the vector files hold every held-out question
    rows = {"hybrid bgem3+bm25": json.loads((TS / "hybrid+ctx.json").read_text("utf-8"))}
    d = TS / "bgem3"  # bgem3-train vectors cover every training question, in file order
    allq = [json.loads(x) for x in TRAIN_QS.open(encoding="utf-8")]
    keep = [i for i, q in enumerate(allq) if q["held_out"]]
    ids = json.loads((d / "ids.json").read_text())
    rows["bgem3 dense"] = _dense(ids, np.load(d / "pages_ctx.npy"), np.load(d / "q.npy")[keep], qs)
    qids = json.loads((FTB / "qids.json").read_text())
    assert qids == [q["id"] for q in qs], "ft-b held question order"
    ids = json.loads((FTB / "ids.json").read_text())
    rows["makor-embed ft-b dense"] = _dense(ids, np.load(FTB / "pages_ctx.npy"),
                                            np.load(FTB / "q.npy"), qs)  # fmt: skip
    # the 0.6B runs ranked the union of the D65 2x2 candidate lists; scores are pointwise, so the
    # hybrid top 50 in that order is exactly the reranker on the hybrid top 50
    hyb = rows["hybrid bgem3+bm25"]
    rr = {"hybrid -> 0.6B base @50": "base", "hybrid -> MAKOR-Rerank s0 @50": "scale1.0"}
    for arm, f in rr.items():
        union = json.loads((RR_RUN / f"frac1.0-{f}.json").read_text("utf-8"))
        rows[arm] = {}
        for q in qs:
            top = set(hyb[q["id"]][:50])
            rows[arm][q["id"]] = [p for p in union[q["id"]] if p in top]
            assert len(rows[arm][q["id"]]) == len(top), f"{arm} {q['id']}: page not ranked"
    return {k: {q["id"]: v[q["id"]] for q in want} for k, v in rows.items()}


def _sq(q: dict) -> dict:
    """A held-out row in sealed_run's question form (statement flags unused here)."""
    slots = [[p] for p in dict.fromkeys(q["positives"])]
    return {"id": q["id"], "filing": q["filing"], "gold": slots, "values": [],
            "statement": [False] * len(slots)}  # fmt: skip


def report(name: str, root: Path = OUT, extra: dict | None = None) -> None:
    """extra: more arms (name -> {qid: ranked page ids}) scored and compared like the text rows."""
    from slim.eval.sealed_run import compare, per_question, resamples

    d = Path(root) / name
    with gzip.open(d / "ranked.json.gz", "rt", encoding="utf-8") as f:
        vis = {k: [p for p, _ in v] for k, v in json.load(f).items()}
    qs = held_questions()
    if len(vis) < len(qs):  # smoke
        qs = [q for q in qs if q["id"] in vis]
    sq = [_sq(q) for q in qs]
    arms = {"vision " + name: vis} | text_rows(qs) | (extra or {})
    vals = {}
    for arm, ranked in arms.items():
        per = [per_question(ranked[q["id"]], q, defaultdict(set)) for q in sq]  # no values
        vals[arm] = {k: np.array([m[k] for m in per], dtype=np.float64) for k in per[0]}
    Ws = {"point": np.ones(len(sq)), "clustered": resamples(sq, True),
          "question": resamples(sq, False)}  # fmt: skip
    from slim.eval.sealed_run import _ratio

    point = {a: {m: float(_ratio(v, m, Ws["point"])) for m in REPORT_METRICS}
             for a, v in vals.items()}  # fmt: skip
    for a, v in vals.items():  # clustered 95% interval of each arm on its own
        for m in REPORT_METRICS:
            lo, hi = np.percentile(_ratio(v, m, Ws["clustered"]), [2.5, 97.5])
            point[a][f"{m}_ci"] = [float(lo), float(hi)]
    va = vals["vision " + name]
    cmp = {a: {m: compare(va, v, m, Ws) for m in REPORT_METRICS}
           for a, v in vals.items() if a != "vision " + name}  # fmt: skip
    by = {}  # per report r@10, vision vs hybrid: where Hebrew page images help or fail
    for f in sorted({q["filing"] for q in sq}):
        idx = [i for i, q in enumerate(sq) if q["filing"] == f]
        by[f] = {a: float(v["r@10"][idx].sum() / v["n_slots"][idx].sum()) for a, v in vals.items()}
    hub = {}  # largest share of a report's questions won (ranked first) by one page
    for f in sorted({q["filing"] for q in sq}):
        mine = [q["id"] for q in sq if q["filing"] == f]
        hub[f] = {}
        for a, ranked in arms.items():
            top1 = Counter(ranked[i][0] for i in mine).most_common(1)[0]
            hub[f][a] = {"page": top1[0], "share": top1[1] / len(mine)}
    two = [i for i, q in enumerate(qs) if q.get("two_page")]
    per_q = {q["id"]: {a: float(vals[a]["r@10"][i]) for a in vals} for i, q in enumerate(qs)}
    meta = json.loads((d / "meta.json").read_text())
    sha = {"ranked.json.gz": hashlib.sha256((d / "ranked.json.gz").read_bytes()).hexdigest()}
    res = {"name": name, "questions": len(qs), "slots": int(va["n_slots"].sum()), "arms": point,
           "vision_minus": cmp, "by_report_r@10": by, "top1_concentration": hub,
           "two_page_r@10": {a: float(v["r@10"][two].sum() / v["n_slots"][two].sum())
                             for a, v in vals.items()} if two else {},
           "inputs_sha256": sha, "meta": meta}  # fmt: skip
    (d / "report.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (d / "per_question_r10.json").write_text(json.dumps(per_q), encoding="utf-8")
    for a, p in point.items():
        lo, hi = p["r@10_ci"]
        print(f"{a:32s} r@10 {p['r@10']:.3f} ({lo:.3f} - {hi:.3f})  r@20 {p['r@20']:.3f}  "
              f"nDCG@10 {p['ndcg@10']:.3f}")  # fmt: skip
    for a, c in cmp.items():
        r = c["r@10"]
        print(f"vision - {a:30s} r@10 {r['d']:+.3f} clustered {r['ci_clustered'][0]:+.3f} - "
              f"{r['ci_clustered'][1]:+.3f}  question {r['ci_question'][0]:+.3f} - "
              f"{r['ci_question'][1]:+.3f}")  # fmt: skip
    print(json.dumps(by, indent=1))
    for f, v in hub.items():
        print(f, {a: f"{x['share']:.2f} {x['page'].rsplit('_', 1)[1]}" for a, x in v.items()})


def wandb(name: str) -> None:
    import wandb as wb
    from slim.eval.track import ENTITY, load_env, run_id

    load_env()
    d = OUT / name
    res = json.loads((d / "report.json").read_text(encoding="utf-8"))
    meta = res["meta"]
    rid = run_id("vision_search", name, res["inputs_sha256"]["ranked.json.gz"])
    run = wb.init(entity=ENTITY, project="makor-search", id=rid, name=f"vision/{name}",
                  group="vision", tags=["exploratory", "held-out", "vision"], resume="allow",
                  config={"model": meta["cfg"]["model"], "revision": meta["cfg"]["revision"],
                          "dpi": meta["cfg"]["dpi"],
                          "resolution": f"max_pixels {meta['cfg'].get('max_pixels') or 802816} "
                          "(pages rendered at dpi, then resized by the model's processor)",
                          "commit": meta["commit"], "dirty": meta["dirty"], "split": "held-out",
                          "questions": res["questions"], "cfg": meta["cfg"],
                          "versions": meta["versions"], "image_px": meta["image_px"]})  # fmt: skip
    t = wb.Table(columns=["arm", *REPORT_METRICS, "r@10 lo", "r@10 hi"])
    for a, p in res["arms"].items():
        t.add_data(a, *[p[m] for m in REPORT_METRICS], *p["r@10_ci"])
    run.log({"arms": t})
    flat = {}
    for a, c in res["vision_minus"].items():
        for m, r in c.items():
            k = f"vision_minus/{a}/{m}"
            flat |= {f"{k}/d": r["d"], f"{k}/lo": r["ci_clustered"][0],
                     f"{k}/hi": r["ci_clustered"][1], f"{k}/p": r["p"]}  # fmt: skip
    for a, p in res["arms"].items():
        flat |= {f"arm/{a}/{m}": p[m] for m in REPORT_METRICS}
    for f, v in res["by_report_r@10"].items():
        flat |= {f"by_report/{f}/{a}": x for a, x in v.items()}
    for f, v in res["top1_concentration"].items():
        flat |= {f"top1_share/{f}/{a}": x["share"] for a, x in v.items()}
    flat |= {f"timing/{k}": v for k, v in meta["timing"].items()} | {"wall_s": meta["wall_s"]}
    run.summary.update(flat | {"questions": res["questions"], "slots": res["slots"]})
    run.finish()
    print(f"W&B run {rid}")


if __name__ == "__main__":
    {"report": report, "wandb": wandb}[sys.argv[1]](*sys.argv[2:])
