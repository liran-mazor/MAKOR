"""Paper 3 serving parity on dev (D89 pre-registered rule, exploratory).

The 4B page-image search LoRA ranks every page of each dev question's report, once through HF
transformers + PEFT (reference) and once through the one-engine vLLM build (`slim.serve`);
runs/runpod/serve_parity.sh writes both vector sets to data/processed/serve_parity/<run>/.
Rule: the 95% paired-bootstrap CI (reports, then questions within them; sealed_run's
resampler) of r@10(vLLM) - r@10(HF) must lie inside +-1.0 point; a wider CI is "inconclusive".
Cosine, top-1 agreement and rank correlation are diagnostics only.

    uv run python -m slim.eval.serve_parity prepare           # -> inputs/dev.json
    uv run python -m slim.eval.serve_parity report RUN        # -> RUN/report.json
    uv run --extra track python -m slim.eval.serve_parity wandb RUN
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from slim.eval.search_test import PROC, dev_questions

OUT = PROC / "serve_parity"
MARGIN = 0.01  # +-1.0 point on r@10
TOP = 100


def prepare(heldout: str = "") -> None:
    """`prepare` -> inputs/dev.json; `prepare heldout` -> inputs/dev_heldout.json (D89 enlarged
    set: dev + the 504 pilot held-out questions of rerank_train_v2.jsonl)."""
    import pymupdf

    qs = dev_questions()
    name = "dev"
    if heldout:
        name = "dev_heldout"
        for line in (PROC / "rerank_train_v2.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["held_out"]:
                qs.append({"id": r["id"], "filing": r["filing"], "question": r["question"],
                           "gold": r["positives"]})  # fmt: skip
    files = sorted({q["filing"] for q in qs})
    raw = PROC.parents[1] / "data" / "raw"
    pages = {f: len(pymupdf.open(raw / f"{f}.pdf")) for f in files}
    d = OUT / "inputs"
    d.mkdir(parents=True, exist_ok=True)
    rows = [{"id": q["id"], "filing": q["filing"], "question": q["question"],
             "gold": sorted(q["gold"])} for q in qs]  # fmt: skip
    blob = json.dumps({"questions": rows, "pages": pages}, ensure_ascii=False, indent=1)
    (d / f"{name}.json").write_text(blob, encoding="utf-8")
    pdfs = d / (f"pdfs_{name}.txt" if heldout else "pdfs.txt")
    pdfs.write_text("\n".join(f"data/raw/{f}.pdf" for f in files) + "\n")
    print(len(rows), "questions,", sum(len(r["gold"]) for r in rows), "gold pages,",
          len(files), "reports,", sum(pages.values()), "pages")  # fmt: skip


def load(d: Path) -> tuple[np.ndarray, np.ndarray, dict, dict]:
    ids, meta = (json.loads((d / f).read_text()) for f in ("ids.json", "meta.json"))
    return np.load(d / "q.npy"), np.load(d / "p.npy"), ids, meta


def rank(Q, P, ids, qs) -> tuple[dict, dict]:
    """Per question: its report's pages by cosine, top TOP ids, and the full score vector."""
    by = defaultdict(list)
    for j, p in enumerate(ids["p"]):
        by[p.rsplit("_p", 1)[0]].append(j)
    qi = {q: i for i, q in enumerate(ids["q"])}
    ranked, scores = {}, {}
    for q in qs:
        cand = np.array(by[q["filing"]])
        s = P[cand] @ Q[qi[q["id"]]]
        order = np.argsort(-s, kind="stable")
        ranked[q["id"]] = [ids["p"][cand[j]] for j in order[:TOP]]
        scores[q["id"]] = s
    return ranked, scores


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = a.argsort().argsort(), b.argsort().argsort()
    return float(np.corrcoef(ra, rb)[0, 1])


def verdict(ci: list[float], margin: float = MARGIN) -> str:
    return "pass" if -margin <= ci[0] and ci[1] <= margin else "inconclusive"


def report(run: str) -> dict:
    from slim.eval.sealed_run import compare, per_question, resamples

    d = OUT / run
    split = json.loads((d / "job.json").read_text()).get("set", "dev")
    qs = json.loads((OUT / "inputs" / f"{split}.json").read_text("utf-8"))["questions"]
    Qh, Ph, ih, mh = load(d / "hf")
    Qv, Pv, iv, mv = load(d / "vllm")
    assert ih == iv, "HF and vLLM item order differ"
    qs = [q for q in qs if q["id"] in set(ih["q"])]  # smoke: a subset
    rh, sh = rank(Qh, Ph, ih, qs)
    rv, sv = rank(Qv, Pv, iv, qs)
    sq = [{"id": q["id"], "filing": q["filing"], "gold": [[g] for g in q["gold"]], "values": [],
           "statement": [False] * len(q["gold"])} for q in qs]  # fmt: skip
    vals = {}
    for arm, rk in (("vllm", rv), ("hf", rh)):
        per = [per_question(rk[q["id"]], q, defaultdict(set)) for q in sq]
        vals[arm] = {k: np.array([m[k] for m in per], dtype=np.float64) for k in per[0]}
    Ws = {"point": np.ones(len(sq)), "clustered": resamples(sq, True),
          "question": resamples(sq, False)}  # fmt: skip
    cmp = {m: compare(vals["vllm"], vals["hf"], m, Ws) for m in ("r@10", "r@20", "ndcg@10")}
    c10 = cmp["r@10"]
    cos_q = (Qh * Qv).sum(1)
    cos_p = (Ph * Pv).sum(1)
    top1 = np.mean([rh[q["id"]][0] == rv[q["id"]][0] for q in qs])
    top10 = np.mean([len(set(rh[q["id"]][:10]) & set(rv[q["id"]][:10])) / 10 for q in qs])
    rho = [spearman(sh[q["id"]], sv[q["id"]]) for q in qs]
    tok_eq = {k: float(np.mean(np.array(mh[k]) == np.array(mv[k]))) for k in ("q_tokens",
              "p_tokens")}  # fmt: skip
    n_reports = len({q["filing"] for q in qs})
    thr = {e: {"pages_per_s": round(m["n_p"] / m["pages_s"], 2),
               "queries_per_s": round(m["n_q"] / m["queries_s"], 2)}
           for e, m in (("hf", mh), ("vllm", mv))}  # fmt: skip
    res = {"run": run, "questions": len(qs), "gold_slots": int(vals["hf"]["n_slots"].sum()),
           "reports": n_reports, "pages": len(ih["p"]),
           "r@10": {"hf": c10["b"], "vllm": c10["a"], "d": c10["d"],
                    "ci_clustered": c10["ci_clustered"], "ci_question": c10["ci_question"]},
           "verdict": verdict(c10["ci_clustered"]), "margin": MARGIN, "metrics": cmp,
           "diagnostics": {"cos_query": _dist(cos_q), "cos_page": _dist(cos_p),
                           "top1_agree": float(top1), "top10_overlap": float(top10),
                           "spearman_min": float(min(rho)), "spearman_median":
                           float(np.median(rho)), "token_counts_equal": tok_eq,
                           "per_question_r10_differs": int((vals["vllm"]["r@10"]
                                                            != vals["hf"]["r@10"]).sum())},
           "throughput": thr, "hf_meta": {k: v for k, v in mh.items() if "tokens" not in k},
           "vllm_meta": {k: v for k, v in mv.items() if "tokens" not in k}}  # fmt: skip
    (d / "report.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    r = res["r@10"]
    lo, hi = r["ci_clustered"]
    print(f"r@10 HF {r['hf']:.4f}  vLLM {r['vllm']:.4f}  d {r['d'] * 100:+.2f} pt  "
          f"CI {lo * 100:+.2f} - {hi * 100:+.2f} pt  -> {res['verdict']}")  # fmt: skip
    print(json.dumps(res["diagnostics"], indent=1))
    print(json.dumps(thr))
    return res


def _dist(c: np.ndarray) -> dict:
    return {"min": float(c.min()), "p01": float(np.percentile(c, 1)),
            "median": float(np.median(c)), "mean": float(c.mean())}  # fmt: skip


def wandb(run: str) -> None:
    import hashlib

    import wandb as wb
    from slim.eval.track import ENTITY, load_env

    load_env()
    d = OUT / run
    res = json.loads((d / "report.json").read_text(encoding="utf-8"))
    job = json.loads((d / "job.json").read_text())
    sha = hashlib.sha256((d / "vllm" / "p.npy").read_bytes() + (d / "hf" / "p.npy").read_bytes())
    rid = hashlib.sha1(f"serve_parity|{run}|{sha.hexdigest()}".encode()).hexdigest()[:12]
    vm = res["vllm_meta"]
    cfg = {"commit": job["commit"], "dirty": job["dirty"], "seed": 0, "gpu": vm["gpu"],
           "gpu_type_runpod": job.get("gpu_type"), "gpu_hours": job["gpu_hours"],
           "usd": job["usd"], "usd_per_hr": job["usd_per_hr"], "vllm": vm["vllm"],
           "engine_kwargs": vm["engine_kwargs"], "engine_config": vm["engine_config"],
           "cuda_graphs": vm["engine_config"]["cudagraph_mode"],
           "adapter": "data/processed/vision_pilot/pilot-35-4b/adapter",
           "split": job.get("set", "dev"),
           "rule": "D89: 95% paired-bootstrap CI (report-clustered) of r@10(vLLM)-r@10(HF) "
                   "inside +-1.0 pt; wider = inconclusive",
           "hf": {k: res["hf_meta"][k] for k in ("torch", "transformers", "peft",
                                                  "batch")}}  # fmt: skip
    r = wb.init(entity=ENTITY, project="makor-search", id=rid, name=f"serve-parity/{run}",
                group="serving", tags=["exploratory", "serving", "parity", job.get("set", "dev")],
                resume="allow", config=cfg)  # fmt: skip
    x = res["r@10"]
    flat = {"r@10/hf": x["hf"], "r@10/vllm": x["vllm"], "r@10/d": x["d"],
            "r@10/d_lo": x["ci_clustered"][0], "r@10/d_hi": x["ci_clustered"][1],
            "r@10/d_lo_question": x["ci_question"][0], "r@10/d_hi_question": x["ci_question"][1],
            "verdict": res["verdict"], "questions": res["questions"],
            "gold_slots": res["gold_slots"], "pages": res["pages"]}  # fmt: skip
    for k, v in res["diagnostics"].items():
        if isinstance(v, dict):
            flat |= {f"diag/{k}/{m}": y for m, y in v.items()}
        else:
            flat[f"diag/{k}"] = v
    for e, t in res["throughput"].items():
        flat |= {f"throughput/{e}/{m}": y for m, y in t.items()}
    flat |= {"vllm/load_s": vm["load_s"], "vllm/peak_gpu_used_gib": vm["peak_gpu_used_gib"],
             "hf/max_mem_gib": res["hf_meta"]["max_mem_gib"],
             "canary/search_cos_vs_base": vm["canary"]["search"]["cos_vs_base"],
             "canary/raw_peft_adapter_refused": vm["raw_adapter_canary"]["refused"],
             "mixed/gen_identical": all(vm["mixed"]["gen_identical"]),
             "mixed/gen_has_vector": any(vm["mixed"]["gen_has_vector"]),
             "mixed/pages_cos_min": vm["mixed"]["pages_cos_mixed_vs_alone_min"]}  # fmt: skip
    r.summary.update(flat)
    r.finish()
    print("W&B run", rid)


if __name__ == "__main__":
    {"prepare": prepare, "report": report, "wandb": wandb}[sys.argv[1]](*sys.argv[2:])
