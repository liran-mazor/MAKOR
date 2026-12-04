"""Exploratory, added after the sealed look (2026-12-04, Liran): three more untrained baselines
for paper 2, run on RunPod (runs/runpod/extra_baselines.sh). Nothing pre-declared changes: the
sealed report.json and b2_result.json (16 systems, tau-b) stay as they are; no tau is computed.

- harrier-27b: microsoft/harrier-oss-v1-27b, dense, as harrier-oss-v1-0.6b in the D65 / B2 runs
  (bf16, card prompt "web_search_query" on queries, none on pages, 8,192 tokens). On the sealed
  set its BM25 hybrid (RRF, c 60) is reported beside it, as sealed_run.arms does for every list.
- qwen3-rr-8b: Qwen/Qwen3-Reranker-8B (official repo) on the MAKOR-Embed hybrid top 20, scored
  exactly as the untrained Qwen3-Reranker-0.6B (06b-base): the search_report prompt and task,
  2,048-token window, page cut at 1,792 tokens; score = logit("yes") - logit("no") at the last
  token, which is what the seq-cls conversion of the 0.6B computes.
- hebsr-1st: HebArabNlpProject/Semantic-Retrieval-1st-place, the authors' model.py pipeline
  (6 dense retrievers + bm25s, z-scored fusion, top 250 -> their fine-tuned bge-reranker-v2-m3,
  blended), each report indexed alone. Their encoders read 512 tokens (Snowflake 1,024) and the
  reranker 2,048, with their 50%-overlap sliding windows and max-score per page. Their 1.85 s
  per-query reranking budget is turned off (time shim), so every candidate is reranked and the
  result does not depend on the GPU.

Scores: sealed r@10 (and the other sealed_run metrics) on the 615 questions minus untrained
BGE-M3 dense, sealed_run paired bootstrap (report-clustered, 10K, seed 0); analyst 292 / AI 619
hit@10 any gold as analyst_ranking.b2_report, with its clustered CI. Aggregates only.

    uv run python -m slim.eval.runpod_extra prep
    bash runs/runpod/extra_baselines.sh a   # H100: harrier-27b, Qwen3-Reranker-8B
    bash runs/runpod/extra_baselines.sh b   # L40S: the Hebrew 1st-place system
    uv run python -m slim.eval.runpod_extra report
    uv run --extra track python -m slim.eval.runpod_extra wandb
"""

import json
import subprocess
import sys

import numpy as np

from slim.eval import analyst_ranking as ar
from slim.eval import sealed_run as sr
from slim.eval.embed_compare import held_questions
from slim.eval.search_test import PROC

LABEL = "exploratory, added after the sealed look (2026-12-04)"
W = PROC / "extra_runpod"  # inputs (in/) and pod outputs (out_a/, out_b/), local only
SEALED_OUT = sr.out_dir("sealed") / "extra_runpod"
B2_OUT = ar.A / "b2_extra_runpod.json"
SYSTEMS = {
    "harrier-27b": "microsoft/harrier-oss-v1-27b (untrained, dense)",
    "hyb:harrier-27b": "hybrid BM25 + harrier-oss-v1-27b (RRF, c 60)",
    "qwen3-rr-8b@20:hyb:ft-b": "MAKOR-Embed hybrid top 20 -> Qwen3-Reranker-8B (untrained)",
    "hebsr-1st": "Hebrew Semantic Retrieval Challenge 1st place (victord), full pipeline",
}
B2_SYSTEMS = ("harrier-27b", "qwen3-rr-8b@20:hyb:ft-b", "hebsr-1st")


def _wjl(path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _b2_sets() -> dict[str, list[dict]]:
    """The four B2 question sets, in b2_report's order (hash-checked by analyst_ranking)."""
    dan, dai = ar._dev_sets()
    return {"held_an": ar.analyst(), "held_ai": held_questions(), "dev_an": dan, "dev_ai": dai}


def prep() -> None:
    """Pod inputs: B2 questions with each one's MAKOR-Embed hybrid top 20 (the lists B2's
    rerankers read), the held-out page text, and the sealed questions' hybrid ft-b top 20.
    Sealed question and page files are shipped as they are; nothing here prints them."""
    from slim.eval.stage2 import _grid_lists

    sets = _b2_sets()
    f_held = json.loads((ar.W / "first_stage.json").read_text())["ft-b@20"]
    f_dev = json.loads((ar.WD / "first_stage.json").read_text())["ft-b@20"]
    grid = _grid_lists()[1]["ft-b@20"]
    src = {"held_an": f_held, "held_ai": grid, "dev_an": f_dev, "dev_ai": f_dev}
    rows = [{"key": f"{s}|{q['id']}", "set": s, "id": q["id"], "filing": q["filing"],
             "question": q["question"], "cands": src[s][q["id"]]}
            for s, qs in sets.items() for q in qs]  # fmt: skip
    assert all(len(r["cands"]) == 20 for r in rows)
    _wjl(W / "in" / "b2_qs.jsonl", rows)
    held = {q["filing"] for s in ("held_an", "held_ai") for q in sets[s]}
    corpus = [
        {"page_id": r["page_id"], "filing": r["page_id"].rsplit("_p", 1)[0],
         "text": f"{r['ctx']}\n{r['text']}"}
        for r in map(json.loads, ar.CORPUS.open(encoding="utf-8"))
        if r["page_id"].rsplit("_p", 1)[0] in held
    ]  # fmt: skip
    _wjl(W / "in" / "held_corpus.jsonl", corpus)
    d = sr.out_dir("sealed")
    first = sr._load(d / "first.json.gz")
    qids = [q["id"] for q in sr._jl(d / "questions.jsonl")]
    cands = {q: [p for p, _ in sr.rrf(first["bm25"][q], first["ft-b"][q])][:20] for q in qids}
    (W / "in" / "sealed_cands.json").write_text(json.dumps(cands))
    n = {s: len(v) for s, v in sets.items()}
    print(f"b2 {n}; held pages {len(corpus)} in {len(held)} reports; sealed {len(qids)} lists")


# --- scoring ----------------------------------------------------------------------------------


def _norm(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def _dense(ids: list[str], filing: list[str], P, Q, qs: list[dict]) -> dict[str, list[str]]:
    rows: dict[str, list[int]] = {}
    for i, f in enumerate(filing):
        rows.setdefault(f, []).append(i)
    return {q["id"]: [ids[rows[q["filing"]][j]]
                      for j in np.argsort(-(P[rows[q["filing"]]] @ Q[i]))[:100]]
            for i, q in enumerate(qs)}  # fmt: skip


def _rr(scores: dict, cands: dict) -> dict[str, list[str]]:
    return {q: sorted(c, key=lambda p, s=dict(scores[q]): -s[p]) for q, c in cands.items()}


def sealed() -> dict:
    d = sr.out_dir("sealed")
    qs = sr._jl(d / "questions.jsonl")
    corpus = sr._jl(d / "corpus.jsonl")
    nums = {r["page_id"]: sr.page_numbers(r["text"]) for r in corpus}
    first = sr._load(d / "first.json.gz")
    A, B = W / "out_a" / "sealed", W / "out_b" / "sealed"
    B = B if (B / "hebsr.json").exists() else A  # one pod ran everything when GPUs were short
    ranked = {}
    if (A / "pages.npy").exists():
        ids = json.loads((A / "ids.json").read_text())
        assert ids == [r["page_id"] for r in corpus]
        lst = _dense(ids, [r["filing"] for r in corpus], _norm(np.load(A / "pages.npy")),
                     _norm(np.load(A / "q.npy")), qs)  # fmt: skip
        ranked["harrier-27b"] = lst
        ranked["hyb:harrier-27b"] = {  # rrf on [page, score] lists, as sealed_run.arms
            q["id"]: [p for p, _ in sr.rrf(first["bm25"][q["id"]], [[p, 0] for p in lst[q["id"]]])]
            for q in qs
        }  # fmt: skip
    if (A / "rr.json").exists():
        cands = json.loads((W / "in" / "sealed_cands.json").read_text())
        ranked["qwen3-rr-8b@20:hyb:ft-b"] = _rr(json.loads((A / "rr.json").read_text()), cands)
    if (B / "hebsr.json").exists():
        h = json.loads((B / "hebsr.json").read_text())
        ranked["hebsr-1st"] = {q: [p for p, _ in v] for q, v in h["ranked"].items()}
    base = {q: [p for p, _ in v] for q, v in first["bgem3"].items()}
    Vb = sr._vals(base, qs, nums)
    Ws = {"point": sr.point(qs), "clustered": sr.resamples(qs, True),
          "question": sr.resamples(qs, False)}  # fmt: skip
    reported = json.loads((d / "report.json").read_text())["arms"]
    assert abs(float(sr._ratio(Vb, "r@10", Ws["point"])) - reported["bgem3"]["r@10"]) < 1e-9
    res = {"label": LABEL, "questions": len(qs), "bootstrap": "report-clustered, 10K, seed 0",
           "baseline": "untrained BGE-M3 dense (sealed report arm bgem3)", "systems": {},
           "arms": {"bgem3": {m: float(sr._ratio(Vb, m, Ws["point"])) for m in sr.METRICS}},
           "vs_bgem3": {}}  # fmt: skip
    for name, r in ranked.items():
        assert set(r) == {q["id"] for q in qs}, name
        V = sr._vals(r, qs, nums)
        res["systems"][name] = SYSTEMS[name]
        res["arms"][name] = {m: float(sr._ratio(V, m, Ws["point"])) for m in sr.METRICS}
        res["vs_bgem3"][name] = {m: sr.compare(V, Vb, m, Ws) for m in ("r@10", "r@20")}
    SEALED_OUT.mkdir(parents=True, exist_ok=True)
    (SEALED_OUT / "result.json").write_text(json.dumps(res, indent=1))
    return res


def analyst() -> dict:
    sets = _b2_sets()
    rows = [json.loads(x) for x in (W / "in" / "b2_qs.jsonl").open(encoding="utf-8")]
    A, B = W / "out_a" / "b2", W / "out_b" / "b2"
    B = B if (B / "hebsr.json").exists() else A  # one pod ran everything when GPUs were short
    per = {}  # system -> {set: {qid: ranked}}
    if (A / "q.npy").exists():
        Q = _norm(np.load(A / "q.npy"))
        corp = {}
        for part in ("held", "dev"):
            ids = json.loads((A / f"{part}_ids.json").read_text())
            corp[part] = (ids, [p.rsplit("_p", 1)[0] for p in ids],
                          _norm(np.load(A / f"{part}_pages.npy")))  # fmt: skip
        per["harrier-27b"] = {}
        for s, qs in sets.items():
            idx = [i for i, r in enumerate(rows) if r["set"] == s]
            assert [rows[i]["id"] for i in idx] == [q["id"] for q in qs]
            ids, fil, P = corp[s.split("_")[0]]
            per["harrier-27b"][s] = _dense(ids, fil, P, Q[idx], qs)
    if (A / "rr.json").exists():
        sc = json.loads((A / "rr.json").read_text())
        per["qwen3-rr-8b@20:hyb:ft-b"] = {
            s: {r["id"]: sorted(r["cands"], key=lambda p, d=dict(sc[r["key"]]): -d[p])
                for r in rows if r["set"] == s} for s in sets
        }  # fmt: skip
    if (B / "hebsr.json").exists():
        h = json.loads((B / "hebsr.json").read_text())["ranked"]
        per["hebsr-1st"] = {s: {r["id"]: [p for p, _ in h[r["key"]]] for r in rows
                                if r["set"] == s} for s in sets}  # fmt: skip
    han, hq, dan, dai = sets["held_an"], sets["held_ai"], sets["dev_an"], sets["dev_ai"]
    ra = np.array([q["filing"] for q in han + dan])
    rb = np.array([q["filing"] for q in hq + dai])
    reps = sorted(set(ra))
    ga = [np.flatnonzero(ra == f) for f in reps]
    gb = [np.flatnonzero(rb == f) for f in reps]
    out = {}
    for name, r in per.items():
        Ha = np.concatenate([ar._hits(r["held_an"], han, True), ar._hits(r["dev_an"], dan, True)])
        Hb = np.concatenate([ar._hits(r["held_ai"], hq, True), ar._hits(r["dev_ai"], dai, True)])
        bs = np.array([(Ha[ia].mean(), Hb[ib].mean()) for ia, ib in ar._boot(ga, gb, 10000, 0)])
        lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
        out[name] = {"system": SYSTEMS[name], "analyst_hit@10": round(float(Ha.mean()), 4),
                     "analyst_ci95": [round(float(lo[0]), 4), round(float(hi[0]), 4)],
                     "ai_hit@10": round(float(Hb.mean()), 4),
                     "ai_ci95": [round(float(lo[1]), 4), round(float(hi[1]), 4)],
                     "dev_analyst_hit@10": round(float(Ha[len(han):].mean()), 4),
                     "dev_ai_hit@10": round(float(Hb[len(hq):].mean()), 4),
                     "held_analyst_hit@10": round(float(Ha[: len(han)].mean()), 4),
                     "held_ai_hit@10": round(float(Hb[: len(hq)].mean()), 4)}  # fmt: skip
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout
    res = {"label": LABEL, "descriptive_only": "no Kendall tau recomputed; b2_result.json "
           "(16 systems, tau-b 0.790) unchanged", "rows": out,
           "questions": {"analyst": len(han) + len(dan), "ai": len(hq) + len(dai)},
           "metric": "hit@10, any gold page in the top 10", "bootstrap": "as b2_report: "
           "clustered by report (41), 10K, seed 0", "commit": commit.strip(), "seed": 0,
           "reranker_list": "MAKOR-Embed run b seed 13 + BM25 (RRF, c 60), top 20, the lists "
           "B2's rerankers read", "page_text": "held-out: ctx + page (D65); dev: sealed-run dev "
           "corpus (as B2)"}  # fmt: skip
    B2_OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def check() -> dict:
    """Pod check: official Qwen3-Reranker-0.6B scored with the 8B's code vs B2's cached
    untrained 0.6B (seq-cls) scores on the same dev items: Pearson per item."""
    p = W / "out_a" / "check06b.json"
    if not p.exists():
        return {}
    new = json.loads(p.read_text())
    old = json.loads((ar.WD / "rerank_out.json").read_text())["06b-base"]
    rs, ov = [], []
    for k, v in new.items():
        a, b = dict(v), dict(old[k.split("|", 1)[1]])
        ps = list(a)
        rs.append(np.corrcoef([a[x] for x in ps], [b[x] for x in ps])[0, 1])
        ov.append(len(set(sorted(ps, key=lambda x: -a[x])[:10])
                      & set(sorted(ps, key=lambda x: -b[x])[:10])) / 10)  # fmt: skip
    return {"items": len(rs), "pearson_min": round(float(np.min(rs)), 4),
            "pearson_mean": round(float(np.mean(rs)), 4),
            "top10_overlap_mean": round(float(np.mean(ov)), 3)}  # fmt: skip


def report() -> None:
    c = check()
    if c:
        print("0.6B check (official repo, 8B code) vs cached seq-cls scores:", c)
        (W / "check06b_result.json").write_text(json.dumps(c, indent=1))
    s = sealed()
    for name, cmp in s["vs_bgem3"].items():
        for m, x in cmp.items():
            lo, hi = x["ci_clustered"]
            print(f"sealed {name} {m}: {x['a']:.3f} vs bgem3 {x['b']:.3f}, d {x['d']:+.3f} "
                  f"({lo:+.3f} – {hi:+.3f}), p {x['p']:.4f}")  # fmt: skip
    a = analyst()
    for name, r in a["rows"].items():
        print(f"b2 {name}: analyst {r['analyst_hit@10']:.3f} {r['analyst_ci95']}  "
              f"AI {r['ai_hit@10']:.3f} {r['ai_ci95']}")  # fmt: skip


def wandb() -> None:
    import wandb as wb
    from slim.eval.track import ENTITY, load_env, run_id

    load_env()
    s = json.loads((SEALED_OUT / "result.json").read_text())
    a = json.loads(B2_OUT.read_text(encoding="utf-8"))
    jobs = {p: json.loads((W / p / "job.json").read_text())
            for p in ("out_a", "out_b") if (W / p / "job.json").exists()}  # fmt: skip
    chk = W / "check06b_result.json"
    cfg = {"seed": 0, "label": LABEL, "approved": "Liran 2026-12-04", "systems": SYSTEMS,
           "jobs": jobs, "commit": a["commit"],
           "check_06b": json.loads(chk.read_text()) if chk.exists() else None}  # fmt: skip
    out = []
    for name in B2_SYSTEMS:
        if name not in s["arms"]:
            continue
        tag = name.split("@")[0].split(":")[-1]
        rid = run_id("runpod_extra", name, a["commit"])
        run = wb.init(entity=ENTITY, project="makor-search", id=rid, name=f"sealed-extra/{tag}",
                      group="sealed-run", tags=["exploratory", "after-sealed-look", "b2"],
                      resume="allow", config=cfg | {"system": SYSTEMS[name]})  # fmt: skip
        flat = {}
        for n in [name] + (["hyb:harrier-27b"] if name == "harrier-27b" else []):
            flat |= {f"sealed/{n}/{m}": v for m, v in s["arms"][n].items()}
            for m, c in s["vs_bgem3"][n].items():
                flat |= {f"sealed/{n}/vs_bgem3/{m}/d": c["d"],
                         f"sealed/{n}/vs_bgem3/{m}/lo": c["ci_clustered"][0],
                         f"sealed/{n}/vs_bgem3/{m}/hi": c["ci_clustered"][1],
                         f"sealed/{n}/vs_bgem3/{m}/p": c["p"]}  # fmt: skip
        r = a["rows"].get(name)
        if r:
            flat |= {"b2/analyst_hit@10": r["analyst_hit@10"],
                     "b2/analyst_lo": r["analyst_ci95"][0], "b2/analyst_hi": r["analyst_ci95"][1],
                     "b2/ai_hit@10": r["ai_hit@10"],
                     "b2/ai_lo": r["ai_ci95"][0], "b2/ai_hi": r["ai_ci95"][1]}  # fmt: skip
        run.summary.update(flat | {"questions_sealed": s["questions"]} | a["questions"])
        run.finish()
        out.append(rid)
    print("W&B runs", *out)


if __name__ == "__main__":
    {"prep": prep, "report": report, "wandb": wandb}[sys.argv[1]]()
