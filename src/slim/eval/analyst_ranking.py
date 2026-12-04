"""D88 check B: do the 60 analyst-derived held-out questions rank the search systems the way
the 504 AI-written held-out questions do?

Systems, settings, page text and cached page vectors are those of the D65 held-out runs
(industry benchmark, run b, the 2x2 grid); only the 60 queries are new. Pre-declared in
`prep` (written to analyst_qs/work/config.json before any analyst number exists):
- analyst metric: hit@10, any gold page in the top 10, per question;
- AI-written metric: each system's strict held-out r@10 as reported;
- primary: Kendall tau-b between the two system orders, 95% CI by a bootstrap over analyst
  questions clustered by report (resample reports, then questions; 10K, seed 0), the
  AI-written order held fixed; bar tau >= 0.6.

    uv run python -m slim.eval.analyst_ranking prep
    uv run python -m slim.eval.analyst_ranking api          # commercial query vectors
    uvx modal run runs/modal_jobs/analyst_rank.py --step embed
    uv run python -m slim.eval.analyst_ranking cands        # MAKOR-Embed hybrid top 20 + Cohere
    uvx modal run runs/modal_jobs/analyst_rank.py --step rerank
    uv run python -m slim.eval.analyst_ranking report
    uv run --extra track python -m slim.eval.analyst_ranking wandb
"""

import hashlib
import json
import subprocess
import sys

import numpy as np

from slim.eval.embed_compare import corpus_pages, dense, held_questions, vectors
from slim.eval.search_test import PROC, bm25_rank, rrf

A = PROC / "analyst_qs"
QFILE = A / "held_out_analyst.jsonl"
SHA = "cefc82765b4d755ca8419c81a7480a50661592ea84222690d536012e53f0d699"
W = A / "work"
OUT = PROC / "search_test" / "embed_out"
GRID = PROC / "stage2" / "grid"
CORPUS = PROC / "train_search" / "kaggle" / "corpus.jsonl"
CHECK_EVERY = 50  # held-out questions 0, 50, ..., 500 re-encoded to check the query setup

# system -> (kind, source, strict held-out r@10 as reported, where it was reported)
SYSTEMS = {
    "BM25": ("bm25", None, 0.634, "embed_results.json held; W&B first-stage/bm25 ff058cd304a4"),
    "BGE-M3 dense (untrained)": ("dense", "bge-m3", 0.635, "industry.json; W&B 4a64c1930a50"),
    "Hybrid BM25 + BGE-M3 (untrained)": ("hybrid", "bge-m3", 0.682, "industry.json hybrid_r@10"),
    "Cohere embed-v5.0-pro": ("dense", "embed-v5.0-pro", 0.723, "industry.json"),
    "OpenAI text-embedding-3-large": ("dense", "text-embedding-3-large", 0.460, "industry.json"),
    "Amazon Titan v2": ("dense", "titan-v2", 0.399, "industry.json; W&B 2b1dd8390a49"),
    "harrier-oss-v1-0.6b": ("dense", "harrier-0.6b", 0.586, "industry.json"),
    "multilingual-e5-large-instruct": ("dense", "e5-large-instruct", 0.516, "industry.json"),
    "Qwen3-Embedding-0.6B": ("dense", "qwen3-emb-0.6b", 0.485, "industry.json"),
    "EmbeddingGemma 2": ("dense", "embeddinggemma-2", 0.470, "industry.json"),
    "MAKOR-Embed (3 seeds)": ("dense3", "ft-b", 0.830, "industry report; D65"),
    "MAKOR stack: MAKOR-Embed hybrid top 20 -> MAKOR-Rerank (3 seeds)":
        ("rr3", "06b", 0.850, "industry report; D65"),
    "MAKOR-Embed hybrid top 20 -> Cohere rerank-v5.0-pro":
        ("rr", "rerank-v5.0-pro", 0.804, "industry.json ft-b@20"),
    "MAKOR-Embed hybrid top 20 -> zerank-2": ("rr", "zerank-2", 0.756, "industry.json ft-b@20"),
    "MAKOR-Embed hybrid top 20 -> Qwen3-Reranker-0.6B (untrained)":
        ("rr", "06b-base", 0.752, "industry.json ft-b@20"),
    "MAKOR-Embed hybrid top 20 -> bge-reranker-v2-m3":
        ("rr", "bge-reranker-v2-m3", 0.723, "industry.json ft-b@20"),
}  # fmt: skip
NOT_RUN = {
    "BGE-M3 sparse / multi-vector / M3-all modes": "never scored on the 504 held-out questions "
    "(dev sweep and sealed run only), so there is no AI-written r@10 to rank against",
    "Dicta neodictabert-bilingual-embed": "dropped in D65: its held-out run gave NaN vectors",
    "Qwen3-Embedding-8B, Nemotron-3-Embed-8B, Qwen3-Reranker-8B, harrier 27B": "dropped from the "
    "D65 industry run (size, did not fit); no held-out r@10",
    "Voyage, Jina v3.5 rerankers": "added for the sealed run (D77) only; no held-out r@10",
    "Page-image retrievers, whole-report Sonnet": "excluded by the brief",
    "Gemini Embedding 2 (held-out r@10 0.759)": "API refused on 2026-12-03 (403: the Google "
    "billing account has an outstanding balance); dropped before any analyst number was "
    "computed. Rerun needs the balance paid",
    "Extended-qrels (other-pages) r@10": "held-out other-pages judging covered only MAKOR-Rerank's "
    "top-10 misses, not all systems, so no per-system extended r@10 exists",
}


def sha(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def analyst() -> list[dict]:
    got = sha(QFILE)
    if got != SHA:
        sys.exit(f"question file SHA-256 {got} != frozen {SHA}; stopping")
    qs = [json.loads(x) for x in QFILE.open(encoding="utf-8")]
    return [q | {"gold": set(q["gold"])} for q in qs]


def _check_qs() -> list[dict]:
    return held_questions()[::CHECK_EVERY]


def prep() -> None:
    qs = analyst()
    W.mkdir(exist_ok=True)
    texts = [q["question"] for q in qs] + [q["question"] for q in _check_qs()]
    (W / "embed_in.json").write_text(json.dumps(texts, ensure_ascii=False), encoding="utf-8")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout
    cfg = {
        "check": "D88 B", "date": "2026-12-03", "questions": len(qs), "question_sha256": SHA,
        "commit": commit.strip(), "seed": 0, "bootstrap": 10000,
        "analyst_metric": "hit@10: any gold page in the top 10, per question (multi-seed "
                          "systems: hit averaged over seeds per question)",
        "ai_metric": "strict held-out r@10 as reported (504 questions, 759 gold pages)",
        "primary": "Kendall tau-b, analyst hit@10 order vs AI-written r@10 order; 95% CI by "
                   "bootstrap over analyst questions clustered by report (resample the 3 "
                   "reports, then questions within each), AI-written order fixed",
        "bar": "tau >= 0.6",
        "secondary": ["top system same on both sets", "per-system analyst hit@10 with the "
                      "clustered CI", "mean gap analyst hit@10 - AI r@10 over systems",
                      "descriptive: AI-written hit@10 (same definition as analyst) and the gap "
                      "on it; tau with a question-level (unclustered) bootstrap"],
        "systems": {k: {"kind": v[0], "source": v[1], "ai_r@10": v[2], "reported": v[3]}
                    for k, v in SYSTEMS.items()},
        "not_run": NOT_RUN,
        "reranker_list": "MAKOR-Embed run b seed 13 + BM25 (RRF, c 60), top 20 (D65 ft-b@20)",
    }  # fmt: skip
    (W / "config.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False), "utf-8")
    print(f"{len(qs)} analyst questions, hash ok; {len(texts)} texts to encode; config written")


def api() -> None:
    from slim.eval import industry, titan_embed
    from slim.eval.track import load_env

    load_env()
    texts = json.loads((W / "embed_in.json").read_text(encoding="utf-8"))
    path = W / "api_q.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    errors = {}
    for name, fn in (("gemini-embedding-2", industry._gemini), ("embed-v5.0-pro", industry._cohere),
                     ("text-embedding-3-large", industry._openai),
                     ("titan-v2", lambda _n, t, _q: titan_embed.embed(t).tolist())):  # fmt: skip
        if name in out:
            continue
        try:
            out[name] = fn(name, texts, True)
            print(name, len(out[name]), flush=True)
        except Exception as e:  # noqa: BLE001 (a provider refusing is reported, not fatal)
            errors[name] = str(e)[:200]
            print(name, "FAILED", str(e)[:200], flush=True)
    path.write_text(json.dumps(out))
    (W / "api_errors.json").write_text(json.dumps(errors, indent=1))


def _qvecs() -> dict[str, np.ndarray]:
    """name -> query vectors for [60 analyst questions + check questions], normalized."""
    raw = json.loads((W / "api_q.json").read_text())
    raw |= {k: v for k, v in json.loads((W / "embed_out.json").read_text()).items() if k[0] != "_"}
    out = {}
    for k, v in raw.items():
        Q = np.asarray(v, dtype=np.float32)
        out[k] = Q / np.linalg.norm(Q, axis=1, keepdims=True)
    return out


def _cached(name: str) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Cached held-out (page ids, page vectors, 504 query vectors) for one embedder."""
    hq = held_questions()
    if name == "bge-m3":
        d = PROC / "train_search" / "bgem3"
        allq = [json.loads(x) for x in (PROC / "rerank_train_v2.jsonl").open(encoding="utf-8")]
        keep = [i for i, q in enumerate(allq) if q["held_out"]]
        return json.loads((d / "ids.json").read_text()), np.load(d / "pages_ctx.npy"), \
            np.load(d / "q.npy")[keep]  # fmt: skip
    return vectors(OUT / name / "held", hq)


def check_queries() -> dict:
    """Cosine between our re-encoded check questions and the cached held-out query vectors."""
    Qn = _qvecs()
    idx = list(range(0, 504, CHECK_EVERY))
    res = {}
    for name, Q in Qn.items():
        C = _cached(name)[2][idx].astype(np.float32)
        C /= np.linalg.norm(C, axis=1, keepdims=True)
        cos = (Q[60:] * C).sum(1)
        res[name] = {"min_cos": round(float(cos.min()), 4), "mean_cos": round(float(cos.mean()), 4)}
    return res


def _first_stage(qs: list[dict], Qn: dict) -> dict[str, dict]:
    """Every first-stage list for the analyst questions, as the held-out runs built them."""
    bm25 = bm25_rank(corpus_pages(CORPUS), qs, 100)
    lists = {"bm25": bm25}
    for name in ["bge-m3", "embed-v5.0-pro", "text-embedding-3-large",
                 "titan-v2", "harrier-0.6b", "e5-large-instruct", "qwen3-emb-0.6b",
                 "embeddinggemma-2", "ft-b", "ft-b.14", "ft-b.15"]:  # fmt: skip
        ids, P, _ = _cached(name)
        lists[name] = dense(ids, P, Qn[name][:60], qs)
    lists["hybrid:bge-m3"] = rrf(bm25, lists["bge-m3"], k=100)
    lists["ft-b@20"] = {q: v[:20] for q, v in rrf(bm25, lists["ft-b"], k=100).items()}
    return lists


def cands() -> None:
    import os

    from slim.data.rerank_train_data import _search_text
    from slim.eval.industry import _post
    from slim.eval.stage2 import _grid_lists
    from slim.eval.track import load_env

    qs = analyst()
    lists = _first_stage(qs, _qvecs())
    (W / "first_stage.json").write_text(json.dumps(lists))
    _, grid = _grid_lists()
    chk = _check_qs()
    items = [{"qid": q["id"], "question": q["question"], "cands": lists["ft-b@20"][q["id"]]}
             for q in qs]  # fmt: skip
    items += [{"qid": q["id"], "question": q["question"], "cands": grid["ft-b@20"][q["id"]]}
              for q in chk]  # fmt: skip
    text = _search_text()
    need = {p for it in items for p in it["cands"]}
    (W / "rerank_in.json").write_text(
        json.dumps({"items": items, "text": {p: text[p] for p in need}}, ensure_ascii=False),
        encoding="utf-8",
    )
    load_env()  # Cohere rerank, as industry.rerank: full page text, top_n = all
    key = {"Authorization": f"Bearer {os.environ['COHERE_API_PROD_KEY']}"}
    out, units = {}, 0
    for it in items:
        body = {"model": "rerank-v5.0-pro", "query": it["question"],
                "documents": [text[p] for p in it["cands"]], "top_n": len(it["cands"])}  # fmt: skip
        res = _post("https://api.cohere.com/v2/rerank", body, key)
        units += res.get("meta", {}).get("billed_units", {}).get("search_units", 0)
        out[it["qid"]] = [[it["cands"][r["index"]], r["relevance_score"]] for r in res["results"]]
    (W / "cohere_rerank.json").write_text(json.dumps({"scores": out, "search_units": units}))
    print(f"{len(items)} rerank items, {len(need)} pages; Cohere search units {units}")


def _hits(rank: dict, qs: list[dict], any_gold: bool) -> np.ndarray:
    if any_gold:
        return np.array([float(bool(q["gold"] & set(rank[q["id"]][:10]))) for q in qs])
    return np.array([sum(g in rank[q["id"]][:10] for g in q["gold"]) for q in qs], dtype=float)


def _reranked(scores: dict, base: dict) -> dict:
    s = {q: dict(v) for q, v in scores.items()}
    return {q: sorted(base[q], key=lambda p: -s[q][p]) for q in base}


def _held_rankings() -> tuple[list[dict], dict[str, list[dict]]]:
    """Every system's held-out rankings, from the cached runs (to recheck the reported r@10)."""
    from slim.eval.stage2 import _grid_lists

    hq = held_questions()
    bm25 = bm25_rank(corpus_pages(CORPUS), hq, 100)
    _, grid = _grid_lists()
    out = {}
    for sysname, (kind, src, _, _) in SYSTEMS.items():
        if kind == "bm25":
            out[sysname] = [bm25]
        elif kind == "dense":
            ids, P, Q = _cached(src)
            out[sysname] = [dense(ids, P, Q, hq)]
        elif kind == "hybrid":
            out[sysname] = [rrf(bm25, dense(*_cached(src), hq), k=100)]
        elif kind == "dense3":
            out[sysname] = [dense(*_cached(r), hq) for r in ("ft-b", "ft-b.14", "ft-b.15")]
        elif kind == "rr3":
            out[sysname] = [_reranked(json.loads((GRID / f"scores-06b.s{s}.json").read_text()),
                                      grid["ft-b@20"]) for s in (0, 1, 2)]  # fmt: skip
        else:
            sc = json.loads((GRID / f"scores-{src}.json").read_text())
            out[sysname] = [_reranked(sc, grid["ft-b@20"])]
    return hq, out


def _analyst_rankings(qs: list[dict]) -> dict[str, list[dict]]:
    lists = json.loads((W / "first_stage.json").read_text())
    rr = json.loads((W / "rerank_out.json").read_text())
    rr["rerank-v5.0-pro"] = json.loads((W / "cohere_rerank.json").read_text())["scores"]
    base = {q["id"]: lists["ft-b@20"][q["id"]] for q in qs}
    out = {}
    for sysname, (kind, src, _, _) in SYSTEMS.items():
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


def check_rerank() -> dict:
    """Our re-scored check questions vs the cached held-out scores: top-10 overlap per reranker
    (the 06b caches hold rank order only), Pearson r where the cache holds real scores."""
    rr = json.loads((W / "rerank_out.json").read_text())
    rr["rerank-v5.0-pro"] = json.loads((W / "cohere_rerank.json").read_text())["scores"]
    chk = [q["id"] for q in _check_qs()]
    res = {}
    for name, cache in (("06b-base", "06b-base"), ("06b-s0", "06b.s0"), ("06b-s1", "06b.s1"),
                        ("06b-s2", "06b.s2"), ("bge-reranker-v2-m3", "bge-reranker-v2-m3"),
                        ("zerank-2", "zerank-2"), ("rerank-v5.0-pro", "rerank-v5.0-pro")):  # fmt: skip  # noqa: E501
        old = {
            q: dict(v) for q, v in json.loads((GRID / f"scores-{cache}.json").read_text()).items()
        }
        ov, rs = [], []
        for q in chk:
            new = dict(rr[name][q])
            ps = list(new)
            a = sorted(ps, key=lambda p: -new[p])[:10]
            b = sorted(ps, key=lambda p: -old[q][p])[:10]
            ov.append(len(set(a) & set(b)) / 10)
            if not cache.startswith("06b"):
                rs.append(np.corrcoef([new[p] for p in ps], [old[q][p] for p in ps])[0, 1])
        res[name] = {"top10_overlap_mean": round(float(np.mean(ov)), 3),
                     "top10_overlap_min": round(float(np.min(ov)), 3)}  # fmt: skip
        if rs:
            res[name]["pearson_min"] = round(float(np.min(rs)), 4)
    return res


def report() -> None:
    from scipy.stats import kendalltau

    qs = analyst()
    names = list(SYSTEMS)
    ai = np.array([SYSTEMS[n][2] for n in names])
    hq, held = _held_rankings()
    ng = sum(len(q["gold"]) for q in hq)
    ai_recomputed = {n: float(np.mean([_hits(r, hq, False).sum() / ng for r in held[n]]))
                     for n in names}  # fmt: skip
    ai_hit = {n: float(np.mean([_hits(r, hq, True).mean() for r in held[n]])) for n in names}
    bad = {n: (round(v, 4), SYSTEMS[n][2]) for n, v in ai_recomputed.items()
           if round(v, 3) != SYSTEMS[n][2]}  # fmt: skip
    assert not bad, f"held-out r@10 does not reproduce: {bad}"
    an = _analyst_rankings(qs)
    H = np.array([np.mean([_hits(r, qs, True) for r in an[n]], 0) for n in names])  # sys x q
    hit = H.mean(1)
    tau = float(kendalltau(hit, ai).statistic)

    rep = np.array([q["filing"] for q in qs])
    groups = [np.flatnonzero(rep == f) for f in sorted(set(rep))]
    rng = np.random.default_rng(0)
    taus, tq, boots = np.empty(10000), np.empty(10000), np.empty((10000, len(names)))
    for b in range(10000):
        pick = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([rng.choice(groups[g], len(groups[g])) for g in pick])
        m = H[:, idx].mean(1)
        boots[b] = m
        taus[b] = kendalltau(m, ai).statistic
    rng2 = np.random.default_rng(0)
    for b in range(10000):
        m = H[:, rng2.integers(0, len(qs), len(qs))].mean(1)
        tq[b] = kendalltau(m, ai).statistic
    nan = int(np.isnan(taus).sum())
    lo, hi = np.nanpercentile(taus, [2.5, 97.5])
    qlo, qhi = np.nanpercentile(tq, [2.5, 97.5])
    ci_sys = np.percentile(boots, [2.5, 97.5], axis=0)
    top_ai = [names[i] for i in np.flatnonzero(ai == ai.max())]
    top_an = [names[i] for i in np.flatnonzero(hit == hit.max())]
    ai_hit_v = np.array([ai_hit[n] for n in names])
    tau_hit = float(kendalltau(hit, ai_hit_v).statistic)
    rows = {
        n: {"analyst_hit@10": round(float(hit[i]), 4),
            "analyst_ci95": [round(float(ci_sys[0, i]), 4), round(float(ci_sys[1, i]), 4)],
            "ai_r@10_reported": float(ai[i]), "ai_r@10_recomputed": round(ai_recomputed[n], 4),
            "ai_hit@10": round(ai_hit[n], 4), "reported_in": SYSTEMS[n][3]}
        for i, n in enumerate(names)
    }  # fmt: skip
    res = {
        "questions": len(qs), "question_sha256": SHA, "systems": len(names),
        "tau_b": round(tau, 4), "tau_ci95_clustered": [round(lo, 4), round(hi, 4)],
        "tau_nan_resamples": nan, "bar": 0.6, "pass": bool(tau >= 0.6),
        "tau_ci95_question_level": [round(qlo, 4), round(qhi, 4)],
        "top_ai": top_ai, "top_analyst": top_an, "top_same": top_ai == top_an,
        "mean_gap_hit_minus_ai_r@10": round(float((hit - ai).mean()), 4),
        "mean_gap_hit_minus_ai_hit@10": round(float((hit - ai_hit_v).mean()), 4),
        "tau_b_vs_ai_hit@10": round(tau_hit, 4),
        "extended_qrels": NOT_RUN["Extended-qrels (other-pages) r@10"],
        "rows": rows, "not_run": NOT_RUN,
        "query_check": check_queries(), "rerank_check": check_rerank(),
        "config": json.loads((W / "config.json").read_text(encoding="utf-8")),
    }  # fmt: skip
    (A / "ranking.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), "utf-8")
    print(json.dumps({k: v for k, v in res.items() if k not in ("rows", "config", "not_run")},
                     indent=1))  # fmt: skip
    for n in sorted(names, key=lambda n: -rows[n]["analyst_hit@10"]):
        r = rows[n]
        print(
            f"{n[:60]:60} {r['analyst_hit@10']:.3f} {r['analyst_ci95']}  AI {r['ai_r@10_reported']:.3f}"  # noqa: E501
        )


def wandb() -> None:
    import wandb as wb
    from slim.eval.track import ENTITY, load_env, run_id

    load_env()
    res = json.loads((A / "ranking.json").read_text(encoding="utf-8"))
    cfg = res["config"]
    rid = run_id("analyst_ranking", SHA, cfg["commit"])
    run = wb.init(entity=ENTITY, project="makor-search", id=rid, name="analyst-questions/check-B",
                  group="human-checks", tags=["analyst-questions", "held-out", "check-B"],
                  resume="allow", config=cfg | {"question_sha256": SHA, "seed": 0})  # fmt: skip
    t = wb.Table(columns=["system", "analyst hit@10", "lo", "hi", "AI r@10", "AI hit@10"])
    for n, r in res["rows"].items():
        t.add_data(n, r["analyst_hit@10"], *r["analyst_ci95"], r["ai_r@10_reported"],
                   r["ai_hit@10"])  # fmt: skip
    run.log({"systems": t})
    flat = {k: res[k] for k in ("tau_b", "pass", "top_same", "mean_gap_hit_minus_ai_r@10",
                                "mean_gap_hit_minus_ai_hit@10", "tau_b_vs_ai_hit@10",
                                "questions", "systems", "tau_nan_resamples")}  # fmt: skip
    flat |= {"tau_lo": res["tau_ci95_clustered"][0], "tau_hi": res["tau_ci95_clustered"][1],
             "tau_q_lo": res["tau_ci95_question_level"][0],
             "tau_q_hi": res["tau_ci95_question_level"][1]}  # fmt: skip
    flat |= {f"sys/{n}/analyst_hit@10": r["analyst_hit@10"] for n, r in res["rows"].items()}
    run.summary.update(flat)
    run.finish()
    print(f"W&B run {rid}")


# ---- D88 check B2 (pre-declared in docs/notes/human_checks_plan.md, section B2) ----
# The same 16 systems on the 232 dev analyst questions and the 115 dev AI-written questions (38
# dev filings, no MAKOR model trained on them), with the same settings; the held-out 60 / 504
# rankings above are reused. Dev page text is the sealed-run dev corpus (context line, heading,
# page, vision text: the held-out text's format), whose Cohere / OpenAI page vectors are reused.
#     uv run python -m slim.eval.analyst_ranking b2_prep
#     uv run --extra aws python -m slim.eval.analyst_ranking b2_api
#     uvx modal run runs/modal_jobs/analyst_rank.py --step embed_dev --work work_b2
#     uv run python -m slim.eval.analyst_ranking b2_cands
#     uvx modal run runs/modal_jobs/analyst_rank.py --step rerank --work work_b2
#     uv run python -m slim.eval.analyst_ranking b2_report
#     uv run --extra track python -m slim.eval.analyst_ranking b2_wandb
DQFILE = A / "dev_analyst.jsonl"
DSHA = "ff149aad121890333a01363b792855bdac8f487ca5ccca368ea45103cab8cafb"
WD = A / "work_b2"
DEVRUN = PROC / "sealed_run" / "dev"
OPEN_EMB = ["bge-m3", "ft-b", "ft-b.14", "ft-b.15", "e5-large-instruct", "qwen3-emb-0.6b",
            "embeddinggemma-2", "harrier-0.6b"]  # fmt: skip
API_PAGES = {"embed-v5.0-pro": "embed-v5.0-pro", "text-embedding-3-large": "text-embedding-3-large"}
PAIRS = {  # primary first; (trained, untrained)
    "primary": ("MAKOR-Embed (3 seeds)", "BGE-M3 dense (untrained)"),
    "stack_vs_hybrid": ("MAKOR stack: MAKOR-Embed hybrid top 20 -> MAKOR-Rerank (3 seeds)",
                        "Hybrid BM25 + BGE-M3 (untrained)"),
    "embed_vs_hybrid": ("MAKOR-Embed (3 seeds)", "Hybrid BM25 + BGE-M3 (untrained)"),
}  # fmt: skip


def _dev_sets() -> tuple[list[dict], list[dict]]:
    from slim.eval.search_test import dev_questions

    got = sha(DQFILE)
    if got != DSHA:
        sys.exit(f"dev question file SHA-256 {got} != frozen {DSHA}; stopping")
    an = [json.loads(x) for x in DQFILE.open(encoding="utf-8")]
    return [q | {"gold": set(q["gold"])} for q in an], dev_questions()


def _dev_corpus() -> list[dict]:
    return [json.loads(x) for x in (DEVRUN / "corpus.jsonl").open(encoding="utf-8")]


def b2_prep() -> None:
    analyst()  # held-out hash check
    dan, dai = _dev_sets()
    corpus = _dev_corpus()
    known = {r["page_id"] for r in corpus}
    assert all(q["gold"] <= known for q in dan + dai), "a gold page is not in the dev corpus"
    WD.mkdir(exist_ok=True)
    qs = dan + dai
    (WD / "embed_in.json").write_text(json.dumps(
        {"ids": [q["id"] for q in qs], "texts": [q["question"] for q in qs],
         "pages": [r["text"] for r in corpus], "page_ids": [r["page_id"] for r in corpus]},
        ensure_ascii=False), encoding="utf-8")  # fmt: skip
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout
    cfg = {
        "check": "D88 B2", "date": "2026-12-04", "plan": "docs/notes/human_checks_plan.md B2",
        "commit": commit.strip(), "seed": 0, "bootstrap": 10000,
        "held_out_analyst_sha256": SHA, "dev_analyst_sha256": DSHA,
        "corpus_sha256": sha(DEVRUN / "corpus.jsonl"),
        "sets": {"analyst": "60 held-out + 232 dev", "ai": "504 held-out + 115 dev"},
        "metric": "hit@10: any gold page in the top 10 (3-seed systems: averaged over seeds "
                  "per question)",
        "primary": "(MAKOR-Embed - BGE-M3 dense) gap on AI-written minus the same gap on "
                   "analyst; 95% CI by a bootstrap clustered by report (resample the 41 "
                   "reports, then each set's questions within each drawn report), 10K, seed 0; "
                   "style effect iff the CI is above 0",
        "sensitivity": "the primary on dev only: 232 analyst vs 115 AI-written (38 reports)",
        "secondary": ["the same for MAKOR stack - untrained hybrid and MAKOR-Embed - "
                      "untrained hybrid", "Kendall tau-b, 16-system hit@10 order on analyst "
                      "292 vs AI-written 619, clustered CI", "per-system hit@10 on both sets"],
        "systems": {k: {"kind": v[0], "source": v[1]} for k, v in SYSTEMS.items()},
        "not_run": NOT_RUN,
        "dev_page_text": "data/processed/sealed_run/dev/corpus.jsonl (11,079 pages, 38 filings)",
        "reranker_list": "MAKOR-Embed run b seed 13 + BM25 (RRF, c 60), top 20 (D65 ft-b@20)",
    }  # fmt: skip
    (WD / "config.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False), "utf-8")
    print(f"dev: {len(dan)} analyst + {len(dai)} AI-written, {len(corpus)} pages; config written")


def b2_api() -> None:
    """Query vectors for Cohere / OpenAI (page vectors reused), Titan pages + queries."""
    from slim.eval import industry, titan_embed
    from slim.eval.track import load_env

    load_env()
    inp = json.loads((WD / "embed_in.json").read_text(encoding="utf-8"))
    ids = json.loads((DEVRUN / "vectors" / "embed-v5.0-pro" / "ids.json").read_text())
    assert ids == inp["page_ids"], "dev page order differs from the cached page vectors"
    path = WD / "api_q.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    for name, fn in (("embed-v5.0-pro", industry._cohere),
                     ("text-embedding-3-large", industry._openai)):  # fmt: skip
        if name not in out:
            out[name] = fn(name, inp["texts"], True)
            print(name, len(out[name]), flush=True)
            path.write_text(json.dumps(out))
    td = WD / "vec" / "titan-v2"
    td.mkdir(parents=True, exist_ok=True)
    if not (td / "q.npy").exists():
        np.save(td / "q.npy", titan_embed.embed(inp["texts"]))
    part = td / "pages_partial.npy"
    if not (td / "pages.npy").exists():
        import time

        P = list(np.load(part)) if part.exists() else []
        pages = inp["pages"]
        cf = td / "cuts.json"
        cut = {int(k): v for k, v in json.loads(cf.read_text()).items()} if cf.exists() else {}
        # page index -> characters kept (Titan's 8,192-token cap; none on held-out)
        while len(P) < len(pages):  # the account is throttled: small chunks, wait and retry
            chunk = [pages[i][: cut.get(i, 50000)] for i in range(len(P), len(P) + 100)
                     if i < len(pages)]  # fmt: skip
            try:
                P += list(titan_embed.embed(chunk))
            except Exception as e:  # noqa: BLE001
                print("titan retry after", type(e).__name__, flush=True)
                if type(e).__name__ == "ValidationException":  # a page over the token cap
                    for j, t in enumerate(chunk):
                        try:
                            titan_embed.embed([t])
                        except Exception as e2:  # noqa: BLE001
                            if type(e2).__name__ == "ValidationException":
                                cut[len(P) + j] = int(len(t) * 0.8)  # as industry._openai
                                print("titan cut page", len(P) + j, "to", cut[len(P) + j])
                    (td / "cuts.json").write_text(json.dumps(cut))
                    continue
                time.sleep(60)
                continue
            np.save(part, np.array(P, dtype=np.float32))
            print("titan pages", len(P), flush=True)
        np.save(td / "pages.npy", np.array(P, dtype=np.float32))
        part.unlink()


def _dev_vecs(name: str) -> tuple[list[str], np.ndarray, np.ndarray]:
    """(page ids, page vectors, query vectors for [232 analyst + 115 AI]) on the dev corpus."""
    inp_ids = json.loads((WD / "page_ids.json").read_text())
    if name in API_PAGES:
        d = DEVRUN / "vectors" / API_PAGES[name]
        assert json.loads((d / "ids.json").read_text()) == inp_ids
        Q = np.asarray(json.loads((WD / "api_q.json").read_text())[name], dtype=np.float32)
        return inp_ids, np.load(d / "pages.npy"), Q / np.linalg.norm(Q, axis=1, keepdims=True)
    d = WD / "vec" / name
    return (
        inp_ids,
        np.load(d / "pages.npy").astype(np.float32),
        np.load(d / "q.npy").astype(np.float32),
    )


def _dev_first_stage(qs: list[dict]) -> dict[str, dict]:
    corpus = _dev_corpus()
    pages: dict[str, list] = {}
    for r in corpus:
        pages.setdefault(r["filing"], []).append((r["page_id"], r["text"]))
    bm25 = bm25_rank(pages, qs, 100)
    lists = {"bm25": bm25}
    for name in OPEN_EMB + list(API_PAGES) + ["titan-v2"]:
        if not (WD / "vec" / name / "pages.npy").exists() and name not in API_PAGES:
            print(name, "page vectors not there yet: added by b2_report", flush=True)
            continue
        ids, P, Q = _dev_vecs(name)
        assert len(Q) == len(qs), name
        lists[name] = dense(ids, P, Q, qs)
    lists["hybrid:bge-m3"] = rrf(bm25, lists["bge-m3"], k=100)
    lists["ft-b@20"] = {q: v[:20] for q, v in rrf(bm25, lists["ft-b"], k=100).items()}
    return lists


def b2_cands() -> None:
    import os

    from slim.eval.industry import _post
    from slim.eval.track import load_env

    dan, dai = _dev_sets()
    qs = dan + dai
    inp = json.loads((WD / "embed_in.json").read_text(encoding="utf-8"))
    assert inp["ids"] == [q["id"] for q in qs]
    (WD / "page_ids.json").write_text(json.dumps(inp["page_ids"]))
    lists = _dev_first_stage(qs)
    (WD / "first_stage.json").write_text(json.dumps(lists))
    items = [{"qid": q["id"], "question": q["question"], "cands": lists["ft-b@20"][q["id"]]}
             for q in qs]  # fmt: skip
    text = {r["page_id"]: r["text"] for r in _dev_corpus()}
    need = {p for it in items for p in it["cands"]}
    (WD / "rerank_in.json").write_text(
        json.dumps({"items": items, "text": {p: text[p] for p in need}}, ensure_ascii=False),
        encoding="utf-8",
    )
    load_env()
    key = {"Authorization": f"Bearer {os.environ['COHERE_API_PROD_KEY']}"}
    path = WD / "cohere_rerank.json"
    done = json.loads(path.read_text()) if path.exists() else {"scores": {}, "search_units": 0}
    for i, it in enumerate(items):
        if it["qid"] in done["scores"]:
            continue
        body = {"model": "rerank-v5.0-pro", "query": it["question"],
                "documents": [text[p] for p in it["cands"]], "top_n": len(it["cands"])}  # fmt: skip
        res = _post("https://api.cohere.com/v2/rerank", body, key)
        done["search_units"] += res.get("meta", {}).get("billed_units", {}).get("search_units", 0)
        done["scores"][it["qid"]] = [[it["cands"][r["index"]], r["relevance_score"]]
                                     for r in res["results"]]  # fmt: skip
        if i % 50 == 0:
            path.write_text(json.dumps(done))
    path.write_text(json.dumps(done))
    units = done["search_units"]
    print(f"{len(items)} rerank items, {len(need)} pages; Cohere search units {units}")


def _dev_rankings(qs: list[dict]) -> dict[str, list[dict]]:
    lists = json.loads((WD / "first_stage.json").read_text())
    if "titan-v2" not in lists:  # Titan (throttled account) finished after b2_cands
        lists["titan-v2"] = dense(*_dev_vecs("titan-v2"), qs)
        (WD / "first_stage.json").write_text(json.dumps(lists))
    rr = json.loads((WD / "rerank_out.json").read_text())
    rr["rerank-v5.0-pro"] = json.loads((WD / "cohere_rerank.json").read_text())["scores"]
    base = {q["id"]: lists["ft-b@20"][q["id"]] for q in qs}
    out = {}
    for sysname, (kind, src, _, _) in SYSTEMS.items():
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


def _dev_checks(dai: list[dict]) -> dict:
    """Our dev runs vs the sealed-run dev rehearsal (same models, same page text) on the 115
    AI-written questions: top-10 overlap of first stages, score correlation of rerankers."""
    import gzip

    first = json.loads(gzip.open(DEVRUN / "first.json.gz").read())
    first |= json.loads(gzip.open(DEVRUN / "first-api.json.gz").read())
    rr_old = json.loads(gzip.open(DEVRUN / "rerank.json.gz").read())["scores"]
    rr_old["rerank-v5.0-pro"] = json.loads(gzip.open(DEVRUN / "rerank-cohere.json.gz").read())[
        "scores"
    ]
    lists = json.loads((WD / "first_stage.json").read_text())
    rr = json.loads((WD / "rerank_out.json").read_text())
    rr["rerank-v5.0-pro"] = json.loads((WD / "cohere_rerank.json").read_text())["scores"]
    res = {}
    for ours, theirs in (("bm25", "bm25"), ("bge-m3", "bgem3"), ("ft-b", "ft-b"),
                         ("ft-b.14", "ft-b.14"), ("ft-b.15", "ft-b.15"),
                         ("embed-v5.0-pro", "cohere-embed"),
                         ("text-embedding-3-large", "openai")):  # fmt: skip
        ov = [len(set(lists[ours][q["id"]][:10]) & {p for p, _ in first[theirs][q["id"]][:10]})
              / 10 for q in dai]  # fmt: skip
        res[f"first/{ours}"] = {"top10_overlap_mean": round(float(np.mean(ov)), 3),
                                "top10_overlap_min": round(float(np.min(ov)), 3)}  # fmt: skip
    for name in ("06b-base", "06b-s0", "06b-s1", "06b-s2", "bge-reranker-v2-m3", "zerank-2",
                 "rerank-v5.0-pro"):  # fmt: skip
        rs = []
        for q in dai:
            old = dict(rr_old[name][q["id"]])
            new = dict(rr[name][q["id"]])
            ps = [p for p in new if p in old]
            if len(ps) > 2:
                rs.append(np.corrcoef([new[p] for p in ps], [old[p] for p in ps])[0, 1])
        res[f"rerank/{name}"] = {"pearson_min": round(float(np.min(rs)), 4),
                                 "pearson_mean": round(float(np.mean(rs)), 4),
                                 "n": len(rs)}  # fmt: skip
    return res


def _hitmat(rankings: dict, qs: list[dict], names: list[str]) -> np.ndarray:
    return np.array([np.mean([_hits(r, qs, True) for r in rankings[n]], 0) for n in names])


def _boot(groups_a: list, groups_b: list, n: int, seed: int):
    """Yield (analyst idx, AI idx) per resample: draw reports with replacement (shared between
    the two sets), then each set's questions with replacement within each drawn report."""
    rng = np.random.default_rng(seed)
    k = len(groups_a)
    for _ in range(n):
        pick = rng.integers(0, k, k)
        ia = np.concatenate([rng.choice(groups_a[g], len(groups_a[g])) for g in pick])
        ib = np.concatenate([rng.choice(groups_b[g], len(groups_b[g])) for g in pick])
        yield ia, ib


def _gap_test(Ha, Hb, ra, rb, names, pairs, n=10000) -> dict:
    """Ha / Hb: system x question hit matrices for analyst / AI; ra / rb: report per question."""
    reps = sorted(set(ra) | set(rb))
    assert set(ra) == set(rb), "every report needs questions in both sets"
    ga = [np.flatnonzero(ra == f) for f in reps]
    gb = [np.flatnonzero(rb == f) for f in reps]
    ix = {k: (names.index(a), names.index(b)) for k, (a, b) in pairs.items()}
    da = {k: Ha[i] - Ha[j] for k, (i, j) in ix.items()}
    db = {k: Hb[i] - Hb[j] for k, (i, j) in ix.items()}
    bs = {k: [] for k in pairs}
    for ia, ib in _boot(ga, gb, n, 0):
        for k in pairs:
            x, y = da[k][ia].mean(), db[k][ib].mean()
            bs[k].append((y, x, y - x))
    out = {}
    for k in pairs:
        B = np.array(bs[k])
        lo, hi = np.percentile(B, [2.5, 97.5], axis=0)
        ai_gap, an_gap = float(db[k].mean()), float(da[k].mean())
        out[k] = {"trained": pairs[k][0], "untrained": pairs[k][1],
                  "ai_gap": round(ai_gap, 4), "ai_gap_ci95": [round(lo[0], 4), round(hi[0], 4)],
                  "analyst_gap": round(an_gap, 4),
                  "analyst_gap_ci95": [round(lo[1], 4), round(hi[1], 4)],
                  "ai_minus_analyst": round(ai_gap - an_gap, 4),
                  "ai_minus_analyst_ci95": [round(lo[2], 4), round(hi[2], 4)],
                  "style_effect": bool(lo[2] > 0),
                  "n_analyst": int(Ha.shape[1]), "n_ai": int(Hb.shape[1]),
                  "reports": len(reps)}  # fmt: skip
    return out


def b2_report() -> None:
    from scipy.stats import kendalltau

    names = list(SYSTEMS)
    hq, held = _held_rankings()
    han = analyst()
    an60 = _analyst_rankings(han)
    dan, dai = _dev_sets()
    dev = _dev_rankings(dan + dai)
    dev_an = {n: [{q["id"]: r[q["id"]] for q in dan} for r in v] for n, v in dev.items()}
    dev_ai = {n: [{q["id"]: r[q["id"]] for q in dai} for r in v] for n, v in dev.items()}
    rep_held = np.array([q["filing"] for q in hq])
    assert set(rep_held) == {q["filing"] for q in han}, sorted(set(rep_held))
    Ha = np.concatenate([_hitmat(an60, han, names), _hitmat(dev_an, dan, names)], 1)
    Hb = np.concatenate([_hitmat(held, hq, names), _hitmat(dev_ai, dai, names)], 1)
    ra = np.array([q["filing"] for q in han + dan])
    rb = np.concatenate([rep_held, [q["filing"] for q in dai]])
    primary = _gap_test(Ha, Hb, ra, rb, names, PAIRS)
    nh_a, nh_b = len(han), len(hq)
    sens = _gap_test(Ha[:, nh_a:], Hb[:, nh_b:], ra[nh_a:], rb[nh_b:], names,
                     {"primary": PAIRS["primary"]})  # fmt: skip
    held_only = _gap_test(Ha[:, :nh_a], Hb[:, :nh_b], ra[:nh_a], rb[:nh_b], names, PAIRS)

    # tau-b of the 16-system hit@10 order, analyst vs AI-written, same clustered resampling
    reps = sorted(set(ra))
    ga = [np.flatnonzero(ra == f) for f in reps]
    gb = [np.flatnonzero(rb == f) for f in reps]
    ma, mb = Ha.mean(1), Hb.mean(1)
    tau = float(kendalltau(ma, mb).statistic)
    taus, sys_a, sys_b = [], [], []
    for ia, ib in _boot(ga, gb, 10000, 0):
        x, y = Ha[:, ia].mean(1), Hb[:, ib].mean(1)
        sys_a.append(x)
        sys_b.append(y)
        taus.append(kendalltau(x, y).statistic)
    taus = np.array(taus)
    tlo, thi = np.nanpercentile(taus, [2.5, 97.5])
    ca = np.percentile(sys_a, [2.5, 97.5], axis=0)
    cb = np.percentile(sys_b, [2.5, 97.5], axis=0)
    rows = {
        n: {"analyst_hit@10": round(float(ma[i]), 4),
            "analyst_ci95": [round(float(ca[0, i]), 4), round(float(ca[1, i]), 4)],
            "ai_hit@10": round(float(mb[i]), 4),
            "ai_ci95": [round(float(cb[0, i]), 4), round(float(cb[1, i]), 4)],
            "dev_analyst_hit@10": round(float(Ha[i, nh_a:].mean()), 4),
            "dev_ai_hit@10": round(float(Hb[i, nh_b:].mean()), 4),
            "held_analyst_hit@10": round(float(Ha[i, :nh_a].mean()), 4),
            "held_ai_hit@10": round(float(Hb[i, :nh_b].mean()), 4)}
        for i, n in enumerate(names)
    }  # fmt: skip
    dev_tau = float(kendalltau(Ha[:, nh_a:].mean(1), Hb[:, nh_b:].mean(1)).statistic)
    cohere = json.loads((WD / "cohere_rerank.json").read_text())["search_units"]
    res = {
        "primary": primary["primary"], "sensitivity_dev_only": sens["primary"],
        "secondary": {k: v for k, v in primary.items() if k != "primary"},
        "descriptive_held_out_only": held_only,
        "tau_b": round(tau, 4), "tau_ci95_clustered": [round(tlo, 4), round(thi, 4)],
        "tau_nan_resamples": int(np.isnan(taus).sum()),
        "descriptive_tau_b_dev_only": round(dev_tau, 4),
        "top_analyst": names[int(ma.argmax())], "top_ai": names[int(mb.argmax())],
        "questions": {"analyst": int(Ha.shape[1]), "ai": int(Hb.shape[1]),
                      "dev_analyst": len(dan), "dev_ai": len(dai)},
        "rows": rows, "dev_checks": _dev_checks(dai), "cohere_rerank_search_units": cohere,
        "config": json.loads((WD / "config.json").read_text(encoding="utf-8")),
    }  # fmt: skip
    (A / "b2_result.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), "utf-8")
    print(json.dumps({k: v for k, v in res.items() if k not in ("rows", "config")}, indent=1,
                     ensure_ascii=False))  # fmt: skip
    for n in sorted(names, key=lambda n: -rows[n]["analyst_hit@10"]):
        r = rows[n]
        print(f"{n[:60]:60} an {r['analyst_hit@10']:.3f} {r['analyst_ci95']}  "
              f"AI {r['ai_hit@10']:.3f} {r['ai_ci95']}")  # fmt: skip


def b2_wandb() -> None:
    import wandb as wb
    from slim.eval.track import ENTITY, load_env, run_id

    load_env()
    res = json.loads((A / "b2_result.json").read_text(encoding="utf-8"))
    cfg = res["config"]
    rid = run_id("analyst_b2", SHA, DSHA, cfg["commit"])
    run = wb.init(entity=ENTITY, project="makor-search", id=rid, name="analyst-questions/check-B2",
                  group="human-checks", tags=["b2", "dev", "pre-declared"], resume="allow",
                  config=cfg)  # fmt: skip
    t = wb.Table(columns=["system", "analyst hit@10", "lo", "hi", "AI hit@10", "lo", "hi"])
    for n, r in res["rows"].items():
        t.add_data(n, r["analyst_hit@10"], *r["analyst_ci95"], r["ai_hit@10"], *r["ai_ci95"])
    run.log({"systems": t})
    flat = {"tau_b": res["tau_b"], "tau_lo": res["tau_ci95_clustered"][0],
            "tau_hi": res["tau_ci95_clustered"][1]}  # fmt: skip
    for k, v in [("primary", res["primary"]), ("sensitivity", res["sensitivity_dev_only"])] + [
        (k, v) for k, v in res["secondary"].items()
    ]:
        flat |= {f"{k}/ai_gap": v["ai_gap"], f"{k}/analyst_gap": v["analyst_gap"],
                 f"{k}/ai_minus_analyst": v["ai_minus_analyst"],
                 f"{k}/lo": v["ai_minus_analyst_ci95"][0], f"{k}/hi": v["ai_minus_analyst_ci95"][1],
                 f"{k}/style_effect": v["style_effect"]}  # fmt: skip
    flat |= {f"sys/{n}/analyst_hit@10": r["analyst_hit@10"] for n, r in res["rows"].items()}
    flat |= {f"sys/{n}/ai_hit@10": r["ai_hit@10"] for n, r in res["rows"].items()}
    run.summary.update(flat)
    run.finish()
    print(f"W&B run {rid}")


# ---- D88 check B3, API systems (pre-declared in docs/notes/human_checks_plan.md, section B3) ----
# The B2 API systems on the 237 SEC staff-comment questions (same 38 dev filings, same dev page
# text and cached B2 / sealed-run page vectors; only the queries are new). The Cohere reranker
# scores each question's MAKOR-Embed hybrid top 20 (ft-b@20), whose MAKOR-Embed seed-13 query
# vectors are encoded on CPU from the local model copy (checked against B2's GPU vectors).
# zerank-2 ran as open weights on a GPU in B2, so it waits for the GPU step. tau is not computed.
#     uv run --extra aws --extra search python -m slim.eval.analyst_ranking b3_api
#     uv run --extra track python -m slim.eval.analyst_ranking b3_wandb
SQFILE = PROC / "sec_qs" / "dev_sec.jsonl"
SSHA = "a65550370458e3c781dab3455c1bf1c3f03287c91809fbc501bcae2a35e697fb"
WS = PROC / "sec_qs" / "work_b3"
B3_OUT = PROC / "sec_qs" / "b3_api.json"


def _sec_qs() -> list[dict]:
    got = sha(SQFILE)
    if got != SSHA:
        sys.exit(f"SEC question file SHA-256 {got} != frozen {SSHA}; stopping")
    qs = [json.loads(x) for x in SQFILE.open(encoding="utf-8")]
    return [q | {"gold": set(q["gold"])} for q in qs]


def b3_api() -> None:
    import os

    from slim.eval import industry, titan_embed
    from slim.eval.industry import _post
    from slim.eval.track import load_env

    qs = _sec_qs()
    texts = [q["question"] for q in qs]
    corpus = _dev_corpus()
    page_ids = [r["page_id"] for r in corpus]
    assert all(q["gold"] <= set(page_ids) for q in qs), "a gold page is not in the dev corpus"
    assert json.loads((WD / "page_ids.json").read_text()) == page_ids
    WS.mkdir(exist_ok=True)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout
    cfg = {"check": "D88 B3 (API systems)", "date": "2026-12-04",
           "plan": "docs/notes/human_checks_plan.md B3", "commit": commit.strip(), "seed": 0,
           "sec_sha256": SSHA, "corpus_sha256": sha(DEVRUN / "corpus.jsonl"),
           "metric": "hit@10: any gold page in the top 10",
           "systems": {k: {"kind": v[0], "source": v[1]} for k, v in SYSTEMS.items()
                       if v[1] in ("embed-v5.0-pro", "text-embedding-3-large", "titan-v2",
                                   "rerank-v5.0-pro")},
           "reranker_list": "MAKOR-Embed run b seed 13 + BM25 (RRF, c 60), top 20 (D65 ft-b@20); "
                            "ft-b query vectors on CPU, fp32, local model copy",
           "page_vectors": "reused: sealed_run/dev/vectors (Cohere, OpenAI), "
                           "analyst_qs/work_b2/vec (Titan, ft-b)",
           "not_here": {"zerank-2": "open weights on GPU in B2: waits for the GPU step",
                        "tau": "computed once all 16 systems are in"}}  # fmt: skip
    (WS / "config.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False), "utf-8")
    load_env()
    path = WS / "api_q.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    for name, fn in (("embed-v5.0-pro", industry._cohere),
                     ("text-embedding-3-large", industry._openai),
                     ("titan-v2", lambda _n, t, _q: titan_embed.embed(t).tolist())):  # fmt: skip
        if name not in out:
            out[name] = fn(name, texts, True)
            print(name, len(out[name]), flush=True)
            path.write_text(json.dumps(out))
    if "ft-b" not in out:
        from sentence_transformers import SentenceTransformer

        m = SentenceTransformer(str(PROC / "embed_model" / "ft-b" / "model"), device="cpu")
        m.max_seq_length = 8192
        out["ft-b"] = m.encode(texts, normalize_embeddings=True, batch_size=16).tolist()
        path.write_text(json.dumps(out))
    pages: dict[str, list] = {}
    for r in corpus:
        pages.setdefault(r["filing"], []).append((r["page_id"], r["text"]))
    bm25 = bm25_rank(pages, qs, 100)
    lists = {}
    for name in ("embed-v5.0-pro", "text-embedding-3-large", "titan-v2", "ft-b"):
        P = (np.load(DEVRUN / "vectors" / API_PAGES[name] / "pages.npy") if name in API_PAGES
             else np.load(WD / "vec" / name / "pages.npy"))  # fmt: skip
        Q = np.asarray(out[name], dtype=np.float32)
        lists[name] = dense(page_ids, P.astype(np.float32),
                            Q / np.linalg.norm(Q, axis=1, keepdims=True), qs)  # fmt: skip
    base = {q: v[:20] for q, v in rrf(bm25, lists["ft-b"], k=100).items()}
    (WS / "first_stage.json").write_text(json.dumps(lists | {"bm25": bm25, "ft-b@20": base}))
    text = {r["page_id"]: r["text"] for r in corpus}
    key = {"Authorization": f"Bearer {os.environ['COHERE_API_PROD_KEY']}"}
    rpath = WS / "cohere_rerank.json"
    done = json.loads(rpath.read_text()) if rpath.exists() else {"scores": {}, "input_tokens": 0}
    for i, q in enumerate(qs):
        if q["id"] in done["scores"]:
            continue
        c = base[q["id"]]
        body = {"model": "rerank-v5.0-pro", "query": q["question"],
                "documents": [text[p] for p in c], "top_n": len(c)}  # fmt: skip
        res = _post("https://api.cohere.com/v2/rerank", body, key)
        done["input_tokens"] += res.get("meta", {}).get("billed_units", {}).get("input_tokens", 0)
        done["scores"][q["id"]] = [[c[r["index"]], r["relevance_score"]] for r in res["results"]]
        if i % 25 == 0:
            rpath.write_text(json.dumps(done))
    rpath.write_text(json.dumps(done))
    ranks = {"Cohere embed-v5.0-pro": lists["embed-v5.0-pro"],
             "OpenAI text-embedding-3-large": lists["text-embedding-3-large"],
             "Amazon Titan v2": lists["titan-v2"],
             "MAKOR-Embed hybrid top 20 -> Cohere rerank-v5.0-pro":
                 _reranked(done["scores"], base)}  # fmt: skip
    res = {"rows": {n: {"hit@10": round(float(_hits(r, qs, True).mean()), 4), "n": len(qs)}
                    for n, r in ranks.items()},
           "per_question": {n: dict(zip([q["id"] for q in qs], _hits(r, qs, True).tolist(), strict=True))  # noqa: E501
                            for n, r in ranks.items()},
           "pending_gpu_step": ["MAKOR-Embed hybrid top 20 -> zerank-2", "the 11 open systems"],
           "cohere_rerank_input_tokens": done["input_tokens"], "config": cfg}  # fmt: skip
    B3_OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False), "utf-8")
    print("done:", {n: r["n"] for n, r in res["rows"].items()}, "rerank tokens",
          done["input_tokens"])  # fmt: skip


def b3_wandb() -> None:
    import wandb as wb
    from slim.eval.track import ENTITY, load_env, run_id

    load_env()
    res = json.loads(B3_OUT.read_text(encoding="utf-8"))
    cfg = res["config"]
    rid = run_id("sec_b3_api", SSHA, cfg["commit"])
    run = wb.init(entity=ENTITY, project="makor-search", id=rid, name="sec-questions/check-B3-api",
                  group="human-checks", tags=["b3", "dev", "pre-declared", "api"],
                  resume="allow", config=cfg)  # fmt: skip
    t = wb.Table(columns=["system", "hit@10", "n"])
    for n, r in res["rows"].items():
        t.add_data(n, r["hit@10"], r["n"])
    run.log({"systems": t})
    run.summary.update(
        {f"sys/{n}/sec_hit@10": r["hit@10"] for n, r in res["rows"].items()}
        | {"cohere_rerank_input_tokens": res["cohere_rerank_input_tokens"]}
    )
    run.finish()
    print(f"W&B run {rid}")


if __name__ == "__main__":
    cmds = {"prep": prep, "api": api, "cands": cands, "report": report, "wandb": wandb,
            "b2_prep": b2_prep, "b2_api": b2_api, "b2_cands": b2_cands,
            "b2_report": b2_report, "b2_wandb": b2_wandb, "b3_api": b3_api,
            "b3_wandb": b3_wandb}  # fmt: skip
    cmds[sys.argv[1]]()
