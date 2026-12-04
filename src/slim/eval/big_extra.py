"""Exploratory, added after the sealed look (2026-12-04, Liran): two more untrained baselines for
paper 2, run on Modal (runs/modal_jobs/big_extra.py). Nothing pre-declared changes: the sealed
report.json, b2_result.json (16 systems, tau-b) and the B3 tau stay as they are; no tau here.

- harrier-27b: microsoft/harrier-oss-v1-27b, dense alone (+ its BM25 hybrid on the sealed set,
  as sealed_run.arms builds every hybrid).
- qwen3-rr-8b: Qwen/Qwen3-Reranker-8B on the MAKOR-Embed hybrid top 20, scored as the untrained
  Qwen3-Reranker-0.6B (06b-base).

Scores (aggregates only; no question text is printed):
- sealed 615: r@10 / r@20 minus untrained BGE-M3 dense, sealed_run paired bootstrap
  (report-clustered, 10K, seed 0) -> test/sealed_run/extra/big_result.json
- B2: hit@10 any gold on the 292 analyst and 619 AI-written questions, clustered CI as
  analyst_ranking.b2_report, descriptive -> analyst_qs/b2_extra_big.json
- B3 SEC 237 (dev): hit@10 any gold, report-clustered CI (10K, seed 0), rows outside the B3 tau
  -> sec_qs/b3_extra_big.json

    uv run --extra search python -m slim.eval.big_extra prep
    uv run python -m slim.eval.big_extra report
    uv run --extra track python -m slim.eval.big_extra wandb
"""

import json
import subprocess
import sys

import numpy as np

from slim.eval import analyst_ranking as ar
from slim.eval import sealed_run as sr
from slim.eval.embed_compare import dense
from slim.eval.runpod_extra import _b2_sets, _norm
from slim.eval.search_test import PROC, bm25_rank, rrf

LABEL = "exploratory, added after the sealed look (2026-12-04)"
W = PROC / "extra_big"
WR = PROC / "extra_runpod" / "in"  # B2 rows, held-out pages, sealed top 20 (runpod_extra prep)
SEALED_X = sr.out_dir("sealed") / "extra"
SEALED_OUT = SEALED_X / "big_result.json"
B2_OUT = ar.A / "b2_extra_big.json"
B3_OUT = PROC / "sec_qs" / "b3_extra_big.json"
SYSTEMS = {
    "harrier-27b": "microsoft/harrier-oss-v1-27b (untrained, dense)",
    "hyb:harrier-27b": "hybrid BM25 + harrier-oss-v1-27b (RRF, c 60)",
    "qwen3-rr-8b@20:hyb:ft-b": "MAKOR-Embed hybrid top 20 -> Qwen3-Reranker-8B (untrained)",
}
REF_06B = "06b-base@20:hyb:ft-b"  # the 0.6B row the 8B is scored like (sealed report 0.8170)


def _commit() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()


def prep() -> None:
    """SEC rows for the reranker: each question's MAKOR-Embed hybrid top 20 on the dev corpus,
    built as analyst_ranking.b3_api does (BM25 top 100 on page text + MAKOR-Embed run b seed 13
    query vectors on CPU, fp32, local model copy; RRF c 60, top 20)."""
    from sentence_transformers import SentenceTransformer

    qs = ar._sec_qs()  # hash check
    corpus = ar._dev_corpus()
    page_ids = [r["page_id"] for r in corpus]
    assert json.loads((ar.WD / "page_ids.json").read_text()) == page_ids
    pages: dict[str, list] = {}
    for r in corpus:
        pages.setdefault(r["filing"], []).append((r["page_id"], r["text"]))
    bm25 = bm25_rank(pages, qs, 100)
    m = SentenceTransformer(str(PROC / "embed_model" / "ft-b" / "model"), device="cpu")
    m.max_seq_length = 8192
    Q = m.encode([q["question"] for q in qs], normalize_embeddings=True, batch_size=16)
    # setup check: the CPU copy reproduces B2's GPU query vectors on 20 dev analyst questions
    dan, _ = ar._dev_sets()
    Qd = m.encode([q["question"] for q in dan[:20]], normalize_embeddings=True, batch_size=16)
    cos = (Qd * np.load(ar.WD / "vec" / "ft-b" / "q.npy")[:20].astype(np.float32)).sum(1)
    P = np.load(ar.WD / "vec" / "ft-b" / "pages.npy").astype(np.float32)
    ftb = dense(page_ids, P, Q.astype(np.float32), qs)
    base = {q: v[:20] for q, v in rrf(bm25, ftb, k=100).items()}
    rows = [{"key": f"sec|{q['id']}", "set": "sec", "id": q["id"], "filing": q["filing"],
             "question": q["question"], "cands": base[q["id"]]} for q in qs]  # fmt: skip
    assert all(len(r["cands"]) == 20 for r in rows)
    (W / "in").mkdir(parents=True, exist_ok=True)
    with (W / "in" / "sec_qs.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (W / "in" / "sec_first.json").write_text(json.dumps({"bm25": bm25, "ft-b": ftb}))
    chk = {"ftb_cpu_vs_b2_gpu_cos_min": round(float(cos.min()), 5), "sec_questions": len(qs)}
    (W / "in" / "prep_check.json").write_text(json.dumps(chk, indent=1))
    print(chk)


# --- scoring ----------------------------------------------------------------------------------


def _rr(scores: dict, cands: dict) -> dict[str, list[str]]:
    return {q: sorted(c, key=lambda p, s=dict(scores[q]): -s[p]) for q, c in cands.items()}


def _harrier_dev() -> tuple[list[str], np.ndarray]:
    d = W / "out" / "harrier" / "dev"
    ids = json.loads((d / "ids.json").read_text())
    assert ids == json.loads((ar.WD / "page_ids.json").read_text())
    return ids, _norm(np.load(d / "pages.npy"))


def assemble() -> None:
    """Volume copy (extra_big/vol, from `modal volume get makor-big-extra /`) -> the files
    sealed() / analyst() / sec() read. Page chunks are put back in corpus order."""
    v = W / "vol"
    H, R = v / "harrier", v / "rr"
    out = W / "out"
    hd = out / "harrier"
    corp = {"sealed": [r["page_id"] for r in sr._jl(sr.out_dir("sealed") / "corpus.jsonl")],
            "dev": json.loads((ar.WD / "page_ids.json").read_text()),
            "held": [json.loads(x)["page_id"] for x in (WR / "held_corpus.jsonl").open(
                encoding="utf-8")]}  # fmt: skip
    dest = {"sealed": SEALED_X / "harrier-27b", "dev": hd / "dev", "held": hd / "held"}
    for part, ids in corp.items():
        files = sorted(H.glob(f"{part}[0-9].npy"))
        if not files:
            continue
        got, vecs = [], []
        for f in files:
            got += json.loads(f.with_name(f.stem + ".ids.json").read_text())
            vecs.append(np.load(f))
        if sorted(got) != sorted(ids):
            print(part, "incomplete:", len(got), "of", len(ids), "pages")
            continue
        row = {p: i for i, p in enumerate(got)}
        P = np.concatenate(vecs)[[row[p] for p in ids]]
        dest[part].mkdir(parents=True, exist_ok=True)
        np.save(dest[part] / "pages.npy", P)
        (dest[part] / "ids.json").write_text(json.dumps(ids))
    if (H / "q_sec.npy").exists():
        (SEALED_X / "harrier-27b").mkdir(parents=True, exist_ok=True)
        hd.mkdir(parents=True, exist_ok=True)
        np.save(SEALED_X / "harrier-27b" / "q_sealed.npy", np.load(H / "q_sealed.npy"))
        (SEALED_X / "harrier-27b" / "q_ms_sealed.json").write_text(
            (H / "q_ms_sealed.json").read_text()
        )
        for n in ("b2", "sec"):
            np.save(hd / f"q_{n}.npy", np.load(H / f"q_{n}.npy"))
    if (R / "sealed.json").exists():
        d = json.loads((R / "sealed.json").read_text())
        (SEALED_X / "qwen3-rr-8b").mkdir(parents=True, exist_ok=True)
        (SEALED_X / "qwen3-rr-8b" / "rr.json").write_text(json.dumps(d["scores"]))
        (SEALED_X / "qwen3-rr-8b" / "rr_ms.json").write_text(json.dumps(d["ms"]))
    for src, dst in (("b2", "rr8_b2"), ("sec", "rr8_sec"), ("sec_0.6B", "check06b")):
        if (R / f"{src}.json").exists():
            (out / f"{dst}.json").write_text((R / f"{src}.json").read_text())
    print("assembled")


def check_enc() -> dict:
    """harrier-0.6b through the Modal job's encoder vs B2's cached sentence-transformers
    vectors (20 dev pages, 20 dev queries): cosine per row."""
    d, v = W / "out" / "enc_check", ar.WD / "vec" / "harrier-0.6b"
    res = {}
    for k in ("pages", "q"):
        a = _norm(np.load(d / f"{k}.npy"))
        b = _norm(np.load(v / f"{k}.npy")[:20])
        cos = (a * b).sum(1)
        res[k] = {"min": round(float(cos.min()), 5), "mean": round(float(cos.mean()), 5)}
    (d / "result.json").write_text(json.dumps(res, indent=1))
    print(res)
    return res


def check06b() -> dict:
    """Official Qwen3-Reranker-0.6B through the 8B's code vs B2's cached untrained 0.6B
    (seq-cls) scores on the same 30 dev items."""
    p = W / "out" / "check06b.json"
    if not p.exists():
        return {}
    new = json.loads(p.read_text())["scores"]
    old = json.loads((ar.WD / "rerank_out.json").read_text())["06b-base"]
    rs, ov, mad = [], [], []
    for k, v in new.items():
        a, b = dict(v), dict(old[k.split("|", 1)[1]])
        ps = list(a)
        rs.append(np.corrcoef([a[x] for x in ps], [b[x] for x in ps])[0, 1])
        mad.append(max(abs(a[x] - b[x]) for x in ps))
        ov.append(len(set(sorted(ps, key=lambda x: -a[x])[:10])
                      & set(sorted(ps, key=lambda x: -b[x])[:10])) / 10)  # fmt: skip
    return {"items": len(rs), "pearson_min": round(float(np.min(rs)), 4),
            "pearson_mean": round(float(np.mean(rs)), 4),
            "max_abs_diff": round(float(np.max(mad)), 4),
            "top10_overlap_mean": round(float(np.mean(ov)), 3)}  # fmt: skip


def sealed() -> dict:
    d = sr.out_dir("sealed")
    qs = sr._jl(d / "questions.jsonl")
    corpus = sr._jl(d / "corpus.jsonl")
    nums = {r["page_id"]: sr.page_numbers(r["text"]) for r in corpus}
    first = sr._load(d / "first.json.gz")
    old = sr.arms(d, qs)
    cands = json.loads((WR / "sealed_cands.json").read_text())
    assert all(cands[q["id"]] == old["hyb:ft-b"][q["id"]][:20] for q in qs)  # same top 20
    ranked = {}
    H = SEALED_X / "harrier-27b"
    if (H / "pages.npy").exists() and (H / "q_sealed.npy").exists():
        ids = json.loads((H / "ids.json").read_text())
        assert ids == [r["page_id"] for r in corpus]
        lst = dense(ids, _norm(np.load(H / "pages.npy")), _norm(np.load(H / "q_sealed.npy")), qs)
        ranked["harrier-27b"] = lst
        ranked["hyb:harrier-27b"] = {  # rrf on [page, score] lists, as sealed_run.arms
            q["id"]: [p for p, _ in sr.rrf(first["bm25"][q["id"]], [[p, 0] for p in lst[q["id"]]])]
            for q in qs
        }  # fmt: skip
    R = SEALED_X / "qwen3-rr-8b" / "rr.json"
    if R.exists():
        ranked["qwen3-rr-8b@20:hyb:ft-b"] = _rr(json.loads(R.read_text()), cands)
    Vb = sr._vals(old["bgem3"], qs, nums)
    Ws = {"point": sr.point(qs), "clustered": sr.resamples(qs, True),
          "question": sr.resamples(qs, False)}  # fmt: skip
    rep = json.loads((d / "report.json").read_text())["arms"]
    for name in ("bgem3", REF_06B):  # the baseline and the 0.6B row reproduce the report
        got = float(sr._ratio(sr._vals(old[name], qs, nums), "r@10", Ws["point"]))
        assert abs(got - rep[name]["r@10"]) < 1e-9, (name, got, rep[name]["r@10"])
    V06 = sr._vals(old[REF_06B], qs, nums)
    res = {"label": LABEL, "questions": len(qs), "bootstrap": "report-clustered, 10K, seed 0",
           "baseline": "untrained BGE-M3 dense (sealed report arm bgem3)", "systems": {},
           "arms": {n: {m: float(sr._ratio(V, m, Ws["point"])) for m in sr.METRICS}
                    for n, V in (("bgem3", Vb), (REF_06B, V06))},
           "vs_bgem3": {}, "vs_06b_base": {}}  # fmt: skip
    for name, r in ranked.items():
        assert set(r) == {q["id"] for q in qs}, name
        V = sr._vals(r, qs, nums)
        res["systems"][name] = SYSTEMS[name]
        res["arms"][name] = {m: float(sr._ratio(V, m, Ws["point"])) for m in sr.METRICS}
        res["vs_bgem3"][name] = {m: sr.compare(V, Vb, m, Ws) for m in ("r@10", "r@20")}
        if name.startswith("qwen3-rr"):  # descriptive: same list, 8B vs 0.6B
            res["vs_06b_base"][name] = {"r@10": sr.compare(V, V06, "r@10", Ws)}
    SEALED_OUT.write_text(json.dumps(res, indent=1))
    return res


def _row(H: np.ndarray, groups: list, n: int = 10000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n):
        pick = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([rng.choice(groups[g], len(groups[g])) for g in pick])
        bs.append(H[idx].mean())
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"hit@10": round(float(H.mean()), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)]}


def analyst() -> dict:
    sets = _b2_sets()
    rows = [json.loads(x) for x in (WR / "b2_qs.jsonl").open(encoding="utf-8")]
    per = {}
    Hd = W / "out" / "harrier"
    if (Hd / "q_b2.npy").exists() and (Hd / "dev" / "pages.npy").exists():
        Q = _norm(np.load(Hd / "q_b2.npy"))
        corp = {"held": (json.loads((Hd / "held" / "ids.json").read_text()),
                         _norm(np.load(Hd / "held" / "pages.npy"))),
                "dev": _harrier_dev()}  # fmt: skip
        per["harrier-27b"] = {}
        for s, qs in sets.items():
            idx = [i for i, r in enumerate(rows) if r["set"] == s]
            assert [rows[i]["id"] for i in idx] == [q["id"] for q in qs]
            ids, P = corp[s.split("_")[0]]
            per["harrier-27b"][s] = dense(ids, P, Q[idx], qs)
    if (W / "out" / "rr8_b2.json").exists():
        sc = json.loads((W / "out" / "rr8_b2.json").read_text())["scores"]
        per["qwen3-rr-8b@20:hyb:ft-b"] = {
            s: {r["id"]: sorted(r["cands"], key=lambda p, d=dict(sc[r["key"]]): -d[p])
                for r in rows if r["set"] == s} for s in sets
        }  # fmt: skip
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
    b2 = json.loads((ar.A / "b2_result.json").read_text(encoding="utf-8"))["rows"]
    ref = {k: {x: b2[k][x] for x in ("analyst_hit@10", "ai_hit@10")} for k in
           ("BGE-M3 dense (untrained)",
            "MAKOR-Embed hybrid top 20 -> Qwen3-Reranker-0.6B (untrained)")}  # fmt: skip
    res = {"label": LABEL, "descriptive_only": "no Kendall tau recomputed; b2_result.json "
           "(16 systems, tau-b 0.790) unchanged", "rows": out, "b2_reference_rows": ref,
           "questions": {"analyst": len(han) + len(dan), "ai": len(hq) + len(dai)},
           "metric": "hit@10, any gold page in the top 10", "bootstrap": "as b2_report: "
           "clustered by report (41), 10K, seed 0", "commit": _commit(), "seed": 0,
           "reranker_list": "MAKOR-Embed run b seed 13 + BM25 (RRF, c 60), top 20, the lists "
           "B2's rerankers read", "page_text": "held-out: ctx + page (D65); dev: sealed-run dev "
           "corpus (as B2)"}  # fmt: skip
    B2_OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def sec() -> dict:
    qs = ar._sec_qs()
    rows = [json.loads(x) for x in (W / "in" / "sec_qs.jsonl").open(encoding="utf-8")]
    assert [r["id"] for r in rows] == [q["id"] for q in qs]
    rep = np.array([q["filing"] for q in qs])
    groups = [np.flatnonzero(rep == f) for f in sorted(set(rep))]
    ranks = {"MAKOR-Embed hybrid top 20 (the reranker's input list, reference)":
             {r["id"]: r["cands"] for r in rows}}  # fmt: skip
    Hd = W / "out" / "harrier"
    if (Hd / "q_sec.npy").exists() and (Hd / "dev" / "pages.npy").exists():
        ids, P = _harrier_dev()
        ranks["harrier-27b"] = dense(ids, P, _norm(np.load(Hd / "q_sec.npy")), qs)
    if (W / "out" / "rr8_sec.json").exists():
        sc = json.loads((W / "out" / "rr8_sec.json").read_text())["scores"]
        ranks["qwen3-rr-8b@20:hyb:ft-b"] = {
            r["id"]: sorted(r["cands"], key=lambda p, d=dict(sc[r["key"]]): -d[p]) for r in rows
        }
    out = {n: _row(ar._hits(r, qs, True), groups) for n, r in ranks.items()}
    res = {"label": LABEL, "plan": "docs/notes/human_checks_plan.md B3: systems added after B2 "
           "are rows only, outside tau", "rows": out, "questions": len(qs),
           "sec_sha256": ar.SSHA, "metric": "hit@10, any gold page in the top 10",
           "bootstrap": "clustered by report (38), 10K, seed 0", "commit": _commit(), "seed": 0,
           "reranker_list": "MAKOR-Embed run b seed 13 + BM25 (RRF, c 60), top 20, built as "
           "analyst_ranking.b3_api (extra_big/in/sec_qs.jsonl)",
           "prep_check": json.loads((W / "in" / "prep_check.json").read_text())}  # fmt: skip
    B3_OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def report() -> None:
    c = check06b()
    if c:
        print("0.6B check (official repo, 8B code) vs cached seq-cls scores:", c)
        (W / "out" / "check06b_result.json").write_text(json.dumps(c, indent=1))
    s = sealed()
    for name, cmp in s["vs_bgem3"].items():
        for m, x in cmp.items():
            lo, hi = x["ci_clustered"]
            print(f"sealed {name} {m}: {x['a']:.3f} vs bgem3 {x['b']:.3f}, d {x['d']:+.3f} "
                  f"({lo:+.3f} – {hi:+.3f}), p {x['p']:.4f}")  # fmt: skip
    for name, cmp in s["vs_06b_base"].items():
        x = cmp["r@10"]
        print(f"sealed {name} vs 06b-base r@10: d {x['d']:+.3f} {x['ci_clustered']}")
    a = analyst()
    for name, r in a["rows"].items():
        print(f"b2 {name}: analyst {r['analyst_hit@10']:.3f} {r['analyst_ci95']}  "
              f"AI {r['ai_hit@10']:.3f} {r['ai_ci95']}")  # fmt: skip
    for name, r in sec()["rows"].items():
        print(f"sec {name}: {r['hit@10']:.3f} {r['ci95']}")


def wandb() -> None:
    import wandb as wb
    from slim.eval.track import ENTITY, load_env, run_id

    load_env()
    s = json.loads(SEALED_OUT.read_text())
    a = json.loads(B2_OUT.read_text(encoding="utf-8"))
    b3 = json.loads(B3_OUT.read_text(encoding="utf-8"))
    jobs = {p.stem: json.loads(p.read_text()) for p in (W / "out").glob("job_*.json")}
    chk = W / "out" / "check06b_result.json"
    cfg = {"seed": 0, "label": LABEL, "approved": "Liran 2026-12-04", "jobs": jobs,
           "commit": a["commit"], "platform": "Modal H100",
           "check_06b": json.loads(chk.read_text()) if chk.exists() else None}  # fmt: skip
    out = []
    for name, tag in (("harrier-27b", "harrier-27b"), ("qwen3-rr-8b@20:hyb:ft-b", "qwen3-rr-8b")):
        if name not in s["arms"]:
            continue
        rid = run_id("big_extra", name, a["commit"])
        run = wb.init(entity=ENTITY, project="makor-search", id=rid, name=f"sealed-extra/{tag}",
                      group="sealed-run", tags=["exploratory", "after-sealed-look", "b2", "b3"],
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
        r = b3["rows"].get(name)
        if r:
            flat |= {"b3/sec_hit@10": r["hit@10"], "b3/sec_lo": r["ci95"][0],
                     "b3/sec_hi": r["ci95"][1]}  # fmt: skip
        run.summary.update(flat | {"questions_sealed": s["questions"], "questions_sec":
                                   b3["questions"]} | a["questions"])  # fmt: skip
        run.finish()
        out.append(rid)
    print("W&B runs", *out)


if __name__ == "__main__":
    cmds = {"prep": prep, "report": report, "wandb": wandb, "check_enc": check_enc,
            "assemble": assemble}  # fmt: skip
    cmds[sys.argv[1]]()
