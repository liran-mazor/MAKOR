"""Jina reranker v3.5 on the 504 held-out questions (2026-12-04, Liran approved RunPod), so the
paper 2 release leaderboard has no held-out blank. Run as on dev and sealed (D77,
runs/modal_jobs/sealed_search.py): listwise, reads its own list in hybrid order, "jina-v3.5" =
the MAKOR-Embed hybrid top 20 (ft-b@20, the list every held-out reranker read), "jina-v3.5-50" =
the top 50; held-out page text as the other held-out rerankers (modal/pages.json, then
stage2/grid/union_pages.json); page cut at MAX_LEN - 256 Jina tokens. No tuning. No sealed data.

Scores (local): r@10 and the other makor_search metrics on the release held-out questions, with
the paired bootstrap vs the untrained BGE-M3 dense run (sealed_run.compare: report-clustered,
10K, seed 0). Writes the TREC run files beside the other held-out runs.

    uv run python -m slim.eval.jina_held prep
    bash runs/runpod/jina_held.sh
    uv run python -m slim.eval.jina_held report
    uv run --extra track python -m slim.eval.jina_held wandb
"""

import gzip
import json
import sys

import numpy as np

from slim.data import makor_search as ms
from slim.data.release import OUT as REL
from slim.data.release import run_filename
from slim.eval import sealed_run as sr
from slim.eval.search_test import PROC

W = PROC / "jina_held"  # in/ (shipped to the pod) and out/ (brought back), local only
GRID = PROC / "stage2" / "grid"
DEV = sr.out_dir("dev")
ARMS = {"20": "jina-v3.5@20:hyb:ft-b", "50": "jina-v3.5-50@50:hyb:ft-b"}
CHECK_N = 10


def _wjl(path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def prep() -> None:
    from slim.eval.stage2 import _grid_lists

    qs, lists = _grid_lists()
    rows = [{"id": q["id"], "question": q["question"], "c20": lists["ft-b@20"][q["id"]],
             "c50": lists["ft-b@50"][q["id"]]} for q in qs]  # fmt: skip
    text = json.loads((PROC / "train_search/modal/pages.json").read_text(encoding="utf-8"))
    text |= json.loads((GRID / "union_pages.json").read_text(encoding="utf-8"))
    need = {p for r in rows for p in r["c50"]}
    assert all(r["c50"][:20] == r["c20"] for r in rows)
    _wjl(W / "in" / "held_qs.jsonl", rows)
    (W / "in" / "held_text.json").write_text(
        json.dumps({p: text[p] for p in sorted(need)}, ensure_ascii=False), encoding="utf-8"
    )
    # setup check: 10 dev questions, the dev run's own candidates and text (dev only)
    dq = sr._jl(DEV / "questions.jsonl")[:: len(sr._jl(DEV / "questions.jsonl")) // CHECK_N]
    dq = dq[:CHECK_N]
    cands = json.load(gzip.open(DEV / "cands.json.gz"))["jina-v3.5"]
    dtext = {r["page_id"]: r["text"] for r in sr._jl(DEV / "corpus.jsonl")}
    chk = [{"id": q["id"], "question": q["question"], "cands": cands[q["id"]]} for q in dq]
    _wjl(W / "in" / "dev_check.jsonl", chk)
    (W / "in" / "dev_text.json").write_text(
        json.dumps({p: dtext[p] for r in chk for p in r["cands"]}, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"{len(rows)} held-out questions, {len(need)} pages; {len(chk)} dev check questions")


def check() -> dict:
    got = json.loads((W / "out" / "check.json").read_text())["scores"]
    ref = json.load(gzip.open(DEV / "rerank.json.gz"))["scores"]["jina-v3.5"]
    diffs, same = [], 0
    for q, v in got.items():
        r = dict(ref[q])
        diffs += [abs(s - r[p]) for p, s in v]
        same += [p for p, _ in v] == [p for p, _ in sorted(ref[q], key=lambda x: -x[1])]
    return {"questions": len(got), "max_abs_diff": max(diffs), "same_order": same}


def _ranked(job: str) -> dict[str, list[str]]:
    s = json.loads((W / "out" / f"{job}.json").read_text())["scores"]
    c = {r["id"]: r[f"c{job}"] for r in sr._jl(W / "in" / "held_qs.jsonl")}
    return {q: sorted(c[q], key=lambda p, d=dict(s[q]): -d[p]) for q in c}


def _vals(qs, run, nums) -> dict[str, np.ndarray]:
    rows = [ms.per_question(run.get(q["id"], []), q["gold"], q.get("values", ()), nums)
            for q in qs]  # fmt: skip
    return {k: np.array([r[k] for r in rows], dtype=np.float64) for k in rows[0]}


def report() -> dict:
    d = REL / "held_out"
    qs, corpus = ms.load_questions(d), ms.load_corpus(d)
    assert len(qs) == 504
    nums = {p: ms.page_numbers(r["text"]) for p, r in corpus.items()}
    base = ms.read_run(REL / "runs" / "held_out" / "bgem3.trec")
    Ws = {"point": sr.point(qs), "clustered": sr.resamples(qs, True),
          "question": sr.resamples(qs, False)}  # fmt: skip
    Vb = _vals(qs, base, nums)
    metrics = ("r@10", "r@20", "ndcg@10", "mrr@10", "all@10", "value@10")
    res = {"questions": len(qs), "bootstrap": "report-clustered, 10K, seed 0",
           "baseline": "untrained BGE-M3 dense (release held_out/bgem3.trec)",
           "check": check(), "arms": {}, "vs_bgem3": {}, "ci": {}, "ms": {}}  # fmt: skip
    res["arms"]["bgem3"] = ms.score(qs, base, corpus)
    for job, arm in ARMS.items():
        if not (W / "out" / f"{job}.json").exists():
            continue
        run = _ranked(job)
        assert set(run) == {q["id"] for q in qs}, arm
        ms.write_run(REL / "runs" / "held_out" / run_filename(arm), run, tag=arm)
        back = ms.read_run(REL / "runs" / "held_out" / run_filename(arm))
        res["arms"][arm] = ms.score(qs, back, corpus)
        V = _vals(qs, back, nums)
        res["vs_bgem3"][arm] = {m: sr.compare(V, Vb, m, Ws) for m in metrics}
        lo, hi = np.percentile(sr._ratio(V, "r@10", Ws["clustered"]), [2.5, 97.5])
        res["ci"][arm] = {"r@10": res["arms"][arm]["r@10"], "lo": float(lo), "hi": float(hi)}
        t = list(json.loads((W / "out" / f"{job}.json").read_text())["ms"].values())
        res["ms"][arm] = {"mean": float(np.mean(t)), "p50": float(np.median(t)),
                          "p95": float(np.percentile(t, 95))}  # fmt: skip
    (W / "result.json").write_text(json.dumps(res, indent=1))
    print("dev setup check:", res["check"])
    for arm, c in res["ci"].items():
        x = res["vs_bgem3"][arm]["r@10"]
        print(f"{arm}: r@10 {c['r@10']:.4f} ({c['lo']:.4f} – {c['hi']:.4f}); vs bgem3 "
              f"{x['d']:+.4f} ({x['ci_clustered'][0]:+.4f} – {x['ci_clustered'][1]:+.4f}) "
              f"p {x['p']:.4f}; others {res['arms'][arm]}")  # fmt: skip
    return res


def wandb() -> None:
    import wandb as wb
    from slim.eval.track import ENTITY, load_env, run_id

    load_env()
    res = json.loads((W / "result.json").read_text())
    job = json.loads((W / "out" / "job.json").read_text())
    meta = {j: json.loads((W / "out" / f"meta_{j}.json").read_text()) for j in ARMS
            if (W / "out" / f"meta_{j}.json").exists()}  # fmt: skip
    commit = job["commit"]
    cfg = {"seed": 0, "bootstrap": 10000, "split": "held_out", "questions": res["questions"],
           "model": "jinaai/jina-reranker-v3.5", "arms": ARMS, "job": job, "meta": meta,
           "approved": "Liran 2026-12-04 (RunPod)", "commit": commit,
           "setup": "as sealed_search.py main_job jina* (D77); model.rerank, MAX_LEN-256 cut",
           "check_vs_dev_run": res["check"]}  # fmt: skip
    rid = run_id("jina_held", commit)
    run = wb.init(entity=ENTITY, project="makor-search", id=rid, name="held-out/jina-v3.5",
                  group="release", tags=["held-out", "release-fill"], resume="allow",
                  config=cfg)  # fmt: skip
    flat = {}
    for arm in res["ci"]:
        flat |= {f"held_out/{arm}/{m}": v for m, v in res["arms"][arm].items()}
        flat |= {f"held_out/{arm}/lo": res["ci"][arm]["lo"],
                 f"held_out/{arm}/hi": res["ci"][arm]["hi"]}  # fmt: skip
        for m, c in res["vs_bgem3"][arm].items():
            flat |= {f"held_out/{arm}/vs_bgem3/{m}/d": c["d"],
                     f"held_out/{arm}/vs_bgem3/{m}/lo": c["ci_clustered"][0],
                     f"held_out/{arm}/vs_bgem3/{m}/hi": c["ci_clustered"][1],
                     f"held_out/{arm}/vs_bgem3/{m}/p": c["p"]}  # fmt: skip
        flat |= {f"held_out/{arm}/ms_{k}": v for k, v in res["ms"][arm].items()}
    run.summary.update(flat | {"gpu_hours": job["gpu_hours"], "usd": job["usd"]})
    run.finish()
    print(f"W&B makor-search {rid}")


if __name__ == "__main__":
    {"prep": prep, "report": report, "wandb": wandb}[sys.argv[1]]()
