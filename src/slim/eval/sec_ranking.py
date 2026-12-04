"""D88 check B3, GPU / local systems and the declared numbers (plan:
docs/notes/human_checks_plan.md, section B3). The 12 open / local B2 systems on the 237 SEC
staff-comment questions, through the B2 path: same dev page text and B2 dev page vectors
(analyst_qs/work_b2/vec), only the queries are new, encoded by runs/modal_jobs/analyst_rank.py
`embed` (B2's models, prefixes, batch 16; vectors stored fp16 as B2). Rerankers score each
question's MAKOR-Embed hybrid top 20 in runs/modal_jobs/analyst_rank.py `rerank`.
The 4 API systems come from sec_qs/b3_api.json (the B3 API step in slim.eval.analyst_ranking).
14 B2 dev queries and 10 B2 dev rerank items ride along to check the setup against
B2's vectors and scores.

    uv run python -m slim.eval.sec_ranking prep
    uvx modal run runs/modal_jobs/analyst_rank.py --step embed --work work_b3
    uv run python -m slim.eval.sec_ranking cands
    uvx modal run runs/modal_jobs/analyst_rank.py --step rerank --work work_b3
    uv run python -m slim.eval.sec_ranking report
    uv run --extra track python -m slim.eval.sec_ranking wandb
"""

import json
import subprocess
import sys

import numpy as np

from slim.eval.analyst_ranking import (
    DEVRUN,
    OPEN_EMB,
    PAIRS,
    SSHA,
    SYSTEMS,
    WD,
    WS,
    A,
    _dev_corpus,
    _dev_rankings,
    _dev_sets,
    _held_rankings,
    _hitmat,
    _hits,
    _reranked,
    _sec_qs,
    analyst,
    sha,
)  # fmt: skip
from slim.eval.embed_compare import dense
from slim.eval.search_test import PROC, bm25_rank, rrf

W3 = A / "work_b3"  # the GPU step's work dir (analyst_rank.py resolves --work under analyst_qs)
SEC = PROC / "sec_qs"
API_OUT = SEC / "b3_api.json"
OUT = SEC / "b3_result.json"
CHK_Q = 25  # every 25th B2 dev query re-encoded (14 queries)
CHK_RR = 10  # first 10 B2 dev rerank items re-scored
API_SYS = ["Cohere embed-v5.0-pro", "OpenAI text-embedding-3-large", "Amazon Titan v2",
           "MAKOR-Embed hybrid top 20 -> Cohere rerank-v5.0-pro"]  # fmt: skip


def _b2_texts() -> list[str]:
    return json.loads((WD / "embed_in.json").read_text(encoding="utf-8"))["texts"]


def prep() -> None:
    qs = _sec_qs()
    corpus = _dev_corpus()
    known = {r["page_id"] for r in corpus}
    assert all(q["gold"] <= known for q in qs), "a gold page is not in the dev corpus"
    W3.mkdir(exist_ok=True)
    chk = _b2_texts()[::CHK_Q]
    (W3 / "embed_in.json").write_text(json.dumps([q["question"] for q in qs] + chk,
                                                 ensure_ascii=False), encoding="utf-8")  # fmt: skip
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout
    cfg = {
        "check": "D88 B3 (GPU / local systems + declared numbers)", "date": "2026-12-04",
        "plan": "docs/notes/human_checks_plan.md B3", "commit": commit.strip(), "seed": 0,
        "bootstrap": 10000, "sec_sha256": SSHA, "corpus_sha256": sha(DEVRUN / "corpus.jsonl"),
        "metric": "hit@10: any gold page in the top 10 (3-seed systems: averaged over seeds "
                  "per question)",
        "primary": "Kendall tau-b, 16 B2 systems' hit@10 order on 237 SEC vs 619 AI-written; "
                   "95% CI by a report-clustered bootstrap (resample the union of reports, then "
                   "each set's questions within each drawn report), 10K, seed 0; bar tau >= 0.6",
        "secondary": "(MAKOR-Embed - BGE-M3 dense) gap on AI-written minus the same gap on SEC, "
                     "CI as B2",
        "descriptive": ["tau-b SEC vs analyst 292", "per-system hit@10"],
        "systems": {k: {"kind": v[0], "source": v[1]} for k, v in SYSTEMS.items()},
        "open_systems_here": [n for n in SYSTEMS if n not in API_SYS],
        "api_systems_from": "data/processed/sec_qs/b3_api.json",
        "page_vectors": "analyst_qs/work_b2/vec (B2 dev page vectors, reused)",
        "query_check": f"B2 dev queries [::{CHK_Q}] re-encoded vs work_b2/vec/*/q.npy",
        "rerank_check": f"first {CHK_RR} B2 dev rerank items re-scored vs work_b2/rerank_out.json",
    }  # fmt: skip
    (W3 / "config.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False), "utf-8")
    print(f"{len(qs)} SEC + {len(chk)} check queries; config written")


def cands() -> None:
    qs = _sec_qs()
    n = len(qs)
    emb = json.loads((W3 / "embed_out.json").read_text())
    b2_idx = list(range(0, len(_b2_texts()), CHK_Q))
    page_ids = json.loads((WD / "page_ids.json").read_text())
    chk = {}
    lists = {}
    for name in OPEN_EMB:
        V = np.asarray(emb[name], dtype=np.float32).astype(np.float16)
        d = W3 / "vec" / name
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "q.npy", V[:n])
        old = np.load(WD / "vec" / name / "q.npy").astype(np.float32)[b2_idx]
        cos = (V[n:].astype(np.float32) * old).sum(1)
        chk[name] = {"cos_min": round(float(cos.min()), 5), "n": len(b2_idx)}
        P = np.load(WD / "vec" / name / "pages.npy").astype(np.float32)
        lists[name] = dense(page_ids, P, V[:n].astype(np.float32), qs)
    (W3 / "vec" / "versions.json").write_text(json.dumps(emb["_versions"]))
    corpus = _dev_corpus()
    pages: dict[str, list] = {}
    for r in corpus:
        pages.setdefault(r["filing"], []).append((r["page_id"], r["text"]))
    bm25 = bm25_rank(pages, qs, 100)
    lists["bm25"] = bm25
    lists["hybrid:bge-m3"] = rrf(bm25, lists["bge-m3"], k=100)
    lists["ft-b@20"] = {q: v[:20] for q, v in rrf(bm25, lists["ft-b"], k=100).items()}
    (W3 / "first_stage.json").write_text(json.dumps(lists))
    (W3 / "query_check.json").write_text(json.dumps(chk, indent=1))
    print(json.dumps(chk))
    b2 = json.loads((WD / "rerank_in.json").read_text(encoding="utf-8"))
    items = [{"qid": q["id"], "question": q["question"], "cands": lists["ft-b@20"][q["id"]]}
             for q in qs] + b2["items"][:CHK_RR]  # fmt: skip
    text = {r["page_id"]: r["text"] for r in corpus}
    need = {p for it in items for p in it["cands"]}
    (W3 / "rerank_in.json").write_text(
        json.dumps({"items": items, "text": {p: text[p] for p in need}}, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"{len(items)} rerank items, {len(need)} pages")


def _base_overlap(qs: list[dict]) -> dict:
    """GPU ft-b@20 (this step) vs the API step's CPU ft-b@20 (the Cohere reranker's list)."""
    p = WS / "first_stage.json"
    if not p.exists():
        return {"note": "API step's first_stage.json not found"}
    cpu = json.loads(p.read_text())["ft-b@20"]
    gpu = json.loads((W3 / "first_stage.json").read_text())["ft-b@20"]
    same_set = [set(cpu[q["id"]]) == set(gpu[q["id"]]) for q in qs]
    same_top10 = [cpu[q["id"]][:10] == gpu[q["id"]][:10] for q in qs]
    ov = [len(set(cpu[q["id"]]) & set(gpu[q["id"]])) / 20 for q in qs]
    return {"identical_top20_set": int(sum(same_set)),
            "identical_top10_order": int(sum(same_top10)),
            "mean_overlap": round(float(np.mean(ov)), 4), "min_overlap": float(min(ov)),
            "n": len(qs)}  # fmt: skip


def _rerank_check() -> dict:
    new = json.loads((W3 / "rerank_out.json").read_text())
    old = json.loads((WD / "rerank_out.json").read_text())
    ids = [it["qid"] for it in json.loads((WD / "rerank_in.json").read_text(encoding="utf-8"))[
        "items"][:CHK_RR]]  # fmt: skip
    res = {}
    for name in new:
        rs = []
        for q in ids:
            a, b = dict(new[name][q]), dict(old[name][q])
            ps = list(a)
            rs.append(np.corrcoef([a[p] for p in ps], [b[p] for p in ps])[0, 1])
        res[name] = {"pearson_min": round(float(np.min(rs)), 5), "n": len(rs)}
    return res


def _sec_rankings(qs: list[dict]) -> dict[str, list[dict]]:
    lists = json.loads((W3 / "first_stage.json").read_text())
    rr = json.loads((W3 / "rerank_out.json").read_text())
    base = {q["id"]: lists["ft-b@20"][q["id"]] for q in qs}
    out = {}
    for sysname, (kind, src, _, _) in SYSTEMS.items():
        if sysname in API_SYS:
            continue
        if kind == "bm25":
            out[sysname] = [lists["bm25"]]
        elif kind == "dense":
            out[sysname] = [lists[src]]
        elif kind == "hybrid":
            out[sysname] = [lists[f"hybrid:{src}"]]
        elif kind == "dense3":
            out[sysname] = [lists[r] for r in ("ft-b", "ft-b.14", "ft-b.15")]
        elif kind == "rr3":
            out[sysname] = [_reranked(rr[f"06b-s{s}"], base) for s in (0, 1, 2)]
        else:
            out[sysname] = [_reranked(rr[src], base)]
    return out


def _groups(r: np.ndarray, reps: list[str]) -> list[np.ndarray]:
    return [np.flatnonzero(r == f) for f in reps]


def _ci(x) -> list[float]:
    lo, hi = np.nanpercentile(x, [2.5, 97.5], axis=0)
    return lo, hi


def _r(x) -> float:
    return round(float(x), 4)


def report() -> None:
    from scipy.stats import kendalltau

    names = list(SYSTEMS)
    qs = _sec_qs()
    ids = [q["id"] for q in qs]
    api = json.loads(API_OUT.read_text(encoding="utf-8")) if API_OUT.exists() else {"rows": {}}
    have_api = [n for n in API_SYS if n in api.get("per_question", {})]
    sec = _sec_rankings(qs)
    Hs_rows = {n: np.mean([_hits(r, qs, True) for r in sec[n]], 0) for n in sec}
    for n in have_api:
        pq = api["per_question"][n]
        Hs_rows[n] = np.array([float(pq[i]) for i in ids])
    in_tau = [n for n in names if n in Hs_rows]
    missing = [n for n in names if n not in Hs_rows]

    # the B2 matrices, rebuilt exactly as b2_report, checked against b2_result.json
    hq, held = _held_rankings()
    han = analyst()
    from slim.eval.analyst_ranking import _analyst_rankings

    an60 = _analyst_rankings(han)
    dan, dai = _dev_sets()
    dev = _dev_rankings(dan + dai)
    dev_an = {n: [{q["id"]: r[q["id"]] for q in dan} for r in v] for n, v in dev.items()}
    dev_ai = {n: [{q["id"]: r[q["id"]] for q in dai} for r in v] for n, v in dev.items()}
    Ha = np.concatenate([_hitmat(an60, han, names), _hitmat(dev_an, dan, names)], 1)
    Hb = np.concatenate([_hitmat(held, hq, names), _hitmat(dev_ai, dai, names)], 1)
    ra = np.array([q["filing"] for q in han + dan])
    rb = np.array([q["filing"] for q in hq] + [q["filing"] for q in dai])
    b2 = json.loads((A / "b2_result.json").read_text(encoding="utf-8"))["rows"]
    b2_dev = max(max(abs(b2[n]["ai_hit@10"] - Hb[i].mean()), abs(b2[n]["analyst_hit@10"]
                 - Ha[i].mean())) for i, n in enumerate(names))  # fmt: skip
    assert b2_dev < 1e-4, f"B2 matrices do not reproduce b2_result.json ({b2_dev})"

    rs = np.array([q["filing"] for q in qs])
    reps = sorted(set(rb) | set(rs) | set(ra))
    gs, ga, gb = _groups(rs, reps), _groups(ra, reps), _groups(rb, reps)
    ix = [names.index(n) for n in in_tau]
    Hs = np.array([Hs_rows[n] for n in in_tau])
    HbT, HaT = Hb[ix], Ha[ix]
    p_i, p_j = in_tau.index(PAIRS["primary"][0]), in_tau.index(PAIRS["primary"][1])
    ds, db = Hs[p_i] - Hs[p_j], HbT[p_i] - HbT[p_j]

    # one joint resample per draw: reports from the union, then each set's questions within them
    rng = np.random.default_rng(0)
    k = len(reps)
    taus, taus_an, sys_s, gap = [], [], [], []
    for _ in range(10000):
        pick = rng.integers(0, k, k)
        i_s = np.concatenate([rng.choice(gs[g], len(gs[g])) for g in pick])
        i_b = np.concatenate([rng.choice(gb[g], len(gb[g])) for g in pick])
        i_a = np.concatenate([rng.choice(ga[g], len(ga[g])) for g in pick])
        x, y, z = Hs[:, i_s].mean(1), HbT[:, i_b].mean(1), HaT[:, i_a].mean(1)
        taus.append(kendalltau(x, y).statistic)
        taus_an.append(kendalltau(x, z).statistic)
        sys_s.append(x)
        gap.append((db[i_b].mean(), ds[i_s].mean(), db[i_b].mean() - ds[i_s].mean()))
    taus, taus_an, gap = np.array(taus), np.array(taus_an), np.array(gap)
    ms, mb, ma = Hs.mean(1), HbT.mean(1), HaT.mean(1)
    tau = float(kendalltau(ms, mb).statistic)
    tau_an = float(kendalltau(ms, ma).statistic)
    tlo, thi = _ci(taus)
    alo, ahi = _ci(taus_an)
    glo, ghi = _ci(gap)
    cs = np.percentile(np.array(sys_s), [2.5, 97.5], axis=0)
    rows = {n: {"sec_hit@10": _r(ms[i]), "sec_ci95": [_r(cs[0, i]), _r(cs[1, i])],
                "ai_hit@10": b2[n]["ai_hit@10"], "analyst_hit@10": b2[n]["analyst_hit@10"],
                "source": "b3_api.json" if n in API_SYS else "GPU / local (this step)"}
            for i, n in enumerate(in_tau)}  # fmt: skip

    # post-B2 systems (Qwen3-Embedding-8B, hebsr winner, harrier-27b, Qwen3-Reranker-8B) sit
    # outside tau; rows only if another job already wrote their SEC scores (none at report time)
    extra = {"note": "no SEC scores for the post-B2 systems existed under data/processed when "
                     "this report ran (extra_big/ holds only inputs); rows left out"}  # fmt: skip
    res = {
        "primary": {"tau_b": _r(tau), "ci95": [_r(tlo), _r(thi)], "bar": 0.6,
                    "passes": bool(tau >= 0.6), "ci_lower_above_bar": bool(tlo >= 0.6),
                    "n_systems": len(in_tau), "all_16": len(in_tau) == 16,
                    "nan_resamples": int(np.isnan(taus).sum())},
        "style_test": {"trained": PAIRS["primary"][0], "untrained": PAIRS["primary"][1],
                       "ai_gap": _r(db.mean()), "ai_gap_ci95": [_r(glo[0]), _r(ghi[0])],
                       "sec_gap": _r(ds.mean()), "sec_gap_ci95": [_r(glo[1]), _r(ghi[1])],
                       "ai_minus_sec": _r(db.mean() - ds.mean()),
                       "ai_minus_sec_ci95": [_r(glo[2]), _r(ghi[2])],
                       "style_effect": bool(glo[2] > 0)},
        "descriptive_tau_b_sec_vs_analyst": {"tau_b": _r(tau_an), "ci95": [_r(alo), _r(ahi)]},
        "top_sec": in_tau[int(ms.argmax())],
        "systems_missing": missing,
        "questions": {"sec": len(qs), "ai": int(Hb.shape[1]), "analyst": int(Ha.shape[1]),
                      "reports_sec": len(set(rs)), "reports_union": len(reps)},
        "rows": rows,
        "post_b2_rows": extra,
        "checks": {"b2_reproduced_max_abs_diff": float(b2_dev),
                   "query_vs_b2": json.loads((W3 / "query_check.json").read_text()),
                   "rerank_vs_b2": _rerank_check(), "ftb20_gpu_vs_api_cpu": _base_overlap(qs)},
        "config": json.loads((W3 / "config.json").read_text(encoding="utf-8")),
    }  # fmt: skip
    OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False), "utf-8")
    print(json.dumps({k: v for k, v in res.items() if k not in ("rows", "config")}, indent=1,
                     ensure_ascii=False))  # fmt: skip
    for n in sorted(in_tau, key=lambda n: -rows[n]["sec_hit@10"]):
        r = rows[n]
        print(f"{n[:60]:60} SEC {r['sec_hit@10']:.3f} {r['sec_ci95']}  AI {r['ai_hit@10']:.3f}  "
              f"an {r['analyst_hit@10']:.3f}")  # fmt: skip


def wandb() -> None:
    import wandb as wb
    from slim.eval.track import ENTITY, load_env, run_id

    load_env()
    res = json.loads(OUT.read_text(encoding="utf-8"))
    cfg = res["config"]
    rid = run_id("sec_b3", SSHA, cfg["commit"])
    run = wb.init(entity=ENTITY, project="makor-search", id=rid, name="sec-questions/check-B3",
                  group="human-checks", tags=["b3", "dev", "pre-declared"], resume="allow",
                  config=cfg)  # fmt: skip
    t = wb.Table(columns=["system", "SEC hit@10", "lo", "hi", "AI hit@10", "analyst hit@10"])
    for n, r in res["rows"].items():
        t.add_data(n, r["sec_hit@10"], *r["sec_ci95"], r["ai_hit@10"], r["analyst_hit@10"])
    run.log({"systems": t})
    p, s = res["primary"], res["style_test"]
    d = res["descriptive_tau_b_sec_vs_analyst"]
    run.summary.update(
        {"tau_b": p["tau_b"], "tau_lo": p["ci95"][0], "tau_hi": p["ci95"][1],
         "n_systems": p["n_systems"], "passes": p["passes"],
         "style/ai_gap": s["ai_gap"], "style/sec_gap": s["sec_gap"],
         "style/ai_minus_sec": s["ai_minus_sec"], "style/lo": s["ai_minus_sec_ci95"][0],
         "style/hi": s["ai_minus_sec_ci95"][1], "tau_b_sec_vs_analyst": d["tau_b"]}
        | {f"sys/{n}/sec_hit@10": r["sec_hit@10"] for n, r in res["rows"].items()}
    )  # fmt: skip
    run.finish()
    print(f"W&B run {rid}")


if __name__ == "__main__":
    {"prep": prep, "cands": cands, "report": report, "wandb": wandb}[sys.argv[1]]()
