"""Held-out scoring of paper 3's text-search and rerank adapters (D89), exploratory.

The page-image adapters rank the held-out reports inside their own training job
(slim.train.vision_lora); the text adapters are ranked here, on the same three held-out reports
and the same questions, so every job is scored one way.

GPU part (`rank`, on a pod: runs/runpod/p3_eval.sh). Every arm encodes through
slim.train.text_lora.Arm, the class it was trained with (same prompt, same page cut):
- an embed arm ranks every page of the question's report by cosine and keeps the top 100;
- a rerank arm scores the question's candidate pages, the hybrid top 50 (as D52), and sorts them.
An arm with no adapter is the untrained model through the same code.

Local part: `inputs` packs the held-out pages, questions and candidates; `report` scores the
rankings with sealed_run's metric and report-clustered paired bootstrap (as
vision_search.report); `wandb` logs the job and adds each trained arm's scores to its
training run.

    uv run python -m slim.eval.p3_heldout inputs                     # -> p3_eval/inputs/
    python -m slim.eval.p3_heldout rank JOB.yaml --data DIR --out DIR [--smoke]   # GPU job
    python -m slim.eval.p3_heldout pairs CFG --data DIR --out FILE [--adapter DIR]  # GPU, mining
    uv run python -m slim.eval.p3_heldout report JOB.yaml
    uv run --extra track python -m slim.eval.p3_heldout wandb JOB.yaml

Question ids: set A (Haiku, `rerank_train_v2`) keeps its ids; sets B and C (D92) get a `B:` /
`C:` prefix, because writers reuse batch names.
"""

import argparse
import gzip
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

METRICS = ("r@10", "r@20", "ndcg@10")
SMOKE_Q, SMOKE_CANDS = 6, 10


# ---------------------------------------------------------------- GPU: rank


def batches(lengths: list[int], budget: int) -> list[list[int]]:
    """Index batches, longest first, each at most `budget` padded tokens (one item if longer)."""
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    out, i = [], 0
    while i < len(order):
        j = i + max(1, budget // max(1, lengths[order[i]]))
        out.append(order[i:j])
        i = j
    return out


def top_pages(ids: list[str], scores, k: int) -> list[list]:
    """[[page_id, score]] best first; ties keep page order."""
    order = sorted(range(len(ids)), key=lambda i: (-scores[i], i))[:k]
    return [[ids[i], round(float(scores[i]), 5)] for i in order]


def _lengths(arm, texts: list[str]) -> list[int]:
    out = []
    for i in range(0, len(texts), 1024):
        enc = arm.tok(texts[i : i + 1024], add_special_tokens=arm.spec)
        out += [len(x) for x in enc["input_ids"]]
    return out


def _vectors(arm, texts: list[str], budget: int):
    import torch
    import torch.nn.functional as F

    out = [None] * len(texts)
    for idx in batches(_lengths(arm, texts), budget):
        v = F.normalize(arm.last_hidden([texts[i] for i in idx]).float(), dim=-1).cpu()
        for i, row in zip(idx, v, strict=True):
            out[i] = row
    return torch.stack(out)


def embed_rank(arm, pages: dict[str, str], qs: list[dict], job: dict) -> tuple[dict, dict]:
    import torch

    ids = sorted(pages)
    P = _vectors(arm, arm.pages([pages[p] for p in ids]), job["batch_tokens"])
    Q = _vectors(arm, arm.queries([q["question"] for q in qs]), job["batch_tokens"])
    if not (torch.isfinite(P).all() and torch.isfinite(Q).all()):
        raise FloatingPointError("non-finite vectors")
    by = defaultdict(list)
    for i, p in enumerate(ids):
        by[p.rsplit("_p", 1)[0]].append(i)
    ranked = {}
    for i, q in enumerate(qs):
        idx = by[q["filing"]]
        ranked[q["id"]] = top_pages([ids[j] for j in idx], (P[idx] @ Q[i]).tolist(), job["top_k"])
    return ranked, {"pages": len(ids), "questions": len(qs)}


def rerank(arm, pages: dict[str, str], qs: list[dict], cands: dict, job: dict) -> tuple[dict, dict]:
    from slim.train.text_lora import rerank_text

    qs = [q for q in qs if q["set"] in job["rerank_sets"]]
    cut = {}  # page id -> page cut to the arm's token limit, once
    pairs = [(q, p) for q in qs for p in cands[q["id"]][: job["rerank_top"]]]
    for _, p in pairs:
        if p not in cut:
            cut[p] = arm.cut(pages[p], arm.cfg["max_page_tokens"])
    pairs.sort(key=lambda x: -len(cut[x[1]]))  # near-uniform lengths inside a chunk
    scores = defaultdict(dict)
    for k in range(0, len(pairs), 2048):
        chunk = pairs[k : k + 2048]
        texts = [rerank_text(q["question"], cut[p]) for q, p in chunk]  # = arm.pair
        for idx in batches(_lengths(arm, texts), job["batch_tokens"]):
            s = arm.yes_no([texts[i] for i in idx]).tolist()
            for i, x in zip(idx, s, strict=True):
                scores[chunk[i][0]["id"]][chunk[i][1]] = x
        print(f"  {min(k + 2048, len(pairs))}/{len(pairs)} pairs", flush=True)
    ranked = {}
    for q in qs:
        c = cands[q["id"]][: job["rerank_top"]]
        s = [scores[q["id"]][p] for p in c]
        if not np.isfinite(s).all():
            raise FloatingPointError(f"{q['id']}: non-finite scores")
        ranked[q["id"]] = top_pages(c, s, len(c))
    return ranked, {"pairs": len(pairs), "questions": len(qs)}


def pairs(cfg_path: str, data: str, out: str, adapter: str | None = None, shard: str = "0/1",
          limit: int = 0) -> None:  # fmt: skip
    """Near-miss mining (slim.data.p3_sets): every (question, candidate page) pair of
    DATA/cands.jsonl through the arm of CFG, as the raw logit(yes) - logit(no). One line per
    question {qid, scores: [[page, logit]]}, best first, written every 64 questions; a rerun
    skips the questions already in OUT. `shard` i/n takes every n-th question from the i-th."""
    import torch
    from peft import PeftModel

    from slim.train import text_lora as tl

    cfg = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))
    pages = json.loads((Path(data) / "pages.json").read_text(encoding="utf-8"))
    rows = [json.loads(x) for x in (Path(data) / "cands.jsonl").open(encoding="utf-8")]
    i, n = map(int, shard.split("/"))
    out = Path(out)
    done = {json.loads(x)["qid"] for x in out.open(encoding="utf-8")} if out.exists() else set()
    rows = [r for r in rows[i::n] if r["qid"] not in done][: limit or None]
    tok, model = tl.load_base(cfg)
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    arm = tl.Arm(cfg, tok, model)
    cut, seen, t0 = {}, 0, time.time()
    with out.open("a", encoding="utf-8") as f, torch.no_grad(), \
            torch.autocast("cuda", dtype=torch.bfloat16):  # fmt: skip
        for k in range(0, len(rows), 64):
            block = rows[k : k + 64]
            pr = [(r, p) for r in block for p in r["cands"]]
            for _, p in pr:
                if p not in cut:
                    cut[p] = arm.cut(pages[p], cfg["max_page_tokens"])
            texts = [tl.rerank_text(r["question"], cut[p]) for r, p in pr]
            s = [None] * len(pr)
            for idx in batches(_lengths(arm, texts), 32768):
                for j, x in zip(idx, arm.yes_no([texts[j] for j in idx]).tolist(), strict=True):
                    s[j] = x
            if not np.isfinite(s).all():
                raise FloatingPointError(f"non-finite scores in block {k}")
            j = 0
            for r in block:
                mine = top_pages(r["cands"], s[j : j + len(r["cands"])], len(r["cands"]))
                j += len(r["cands"])
                f.write(json.dumps({"qid": r["qid"], "scores": mine}) + "\n")
            f.flush()
            seen += len(pr)
            print(f"{min(k + 64, len(rows))}/{len(rows)} questions, {seen} pairs, "
                  f"{seen / (time.time() - t0):.1f} pairs/s", flush=True)  # fmt: skip
    print(f"done: {seen} pairs in {time.time() - t0:.0f} s, peak "
          f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GB, {torch.cuda.get_device_name()}",
          flush=True)  # fmt: skip


def rank(job_path: str, data: str, out: str, smoke: bool = False) -> None:
    import peft
    import torch
    import transformers
    from peft import PeftModel

    from slim.train import text_lora as tl

    job = yaml.safe_load(Path(job_path).read_text(encoding="utf-8"))
    data, out = Path(data), Path(out)
    pages = json.loads((data / "pages.json").read_text(encoding="utf-8"))
    qs = [json.loads(x) for x in (data / "questions.jsonl").open(encoding="utf-8")]
    cands = json.loads((data / "cands.json").read_text(encoding="utf-8"))
    if smoke:  # a few questions and their candidate pages: checks every arm end to end
        qs = [q for q in qs if q["set"] == job["rerank_sets"][0]][:SMOKE_Q]
        cands = {q["id"]: cands[q["id"]][:SMOKE_CANDS] for q in qs}
        keep = {p for q in qs for p in cands[q["id"]] + q["positives"]}
        pages = {p: pages[p] for p in sorted(keep)}
    versions = {"torch": torch.__version__, "transformers": transformers.__version__,
                "peft": peft.__version__}  # fmt: skip
    for a in job["arms"]:
        d = out / a["name"]
        if (d / "ranked.json.gz").exists():
            continue
        cfg = yaml.safe_load(Path(a["config"]).read_text(encoding="utf-8"))
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        tok, model = tl.load_base(cfg)
        if a.get("adapter"):
            model = PeftModel.from_pretrained(model, a["adapter"])
        model.eval()
        arm = tl.Arm(cfg, tok, model)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):  # as in training
            if cfg["kind"] == "embed":
                ranked, n = embed_rank(arm, pages, qs, job)
            else:
                ranked, n = rerank(arm, pages, qs, cands, job)
        d.mkdir(parents=True, exist_ok=True)
        meta = {"arm": a["name"], "cfg": cfg, "adapter": a.get("adapter"), "smoke": smoke,
                "seconds": round(time.time() - t0, 1), "gpu": torch.cuda.get_device_name(),
                "max_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                "versions": versions, "commit": os.environ.get("GIT_SHA")} | n  # fmt: skip
        (d / "meta.json").write_text(json.dumps(meta, indent=1))
        with gzip.open(d / "ranked.json.gz.tmp", "wt", encoding="utf-8") as f:
            json.dump(ranked, f)
        os.replace(d / "ranked.json.gz.tmp", d / "ranked.json.gz")  # written whole or not at all
        print(a["name"], n, f"{meta['seconds']:.0f} s, peak {meta['max_mem_gb']} GB", flush=True)
        del arm, model
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- local: inputs, report, W&B


def _root() -> Path:
    from slim.eval.search_test import PROC

    return PROC / "p3_eval"


def held_rows() -> list[dict]:
    """Every writer's held-out questions (never trained on), with the set-unique id."""
    from slim.eval.search_test import PROC

    rows = []
    for s in ("A", "B", "C"):
        f = PROC / "writer_study" / "sets" / f"{s}.jsonl"
        for r in map(json.loads, f.open(encoding="utf-8")):
            if r["held_out"]:
                qid = r["id"] if s == "A" else f"{s}:{r['id']}"
                rows.append(r | {"id": qid, "set": s})
    return rows


def inputs() -> None:
    """Held-out pages in the searched text form (context line + heading + page, as the training
    pages), the three writers' held-out questions, and each question's hybrid top 50."""
    from slim.data.rerank_train_data import HELD_OUT, SEARCH, _search_text

    d = _root() / "inputs"
    d.mkdir(parents=True, exist_ok=True)
    pages = {p: t for p, t in _search_text().items() if p.split("_")[0] in HELD_OUT}
    rows = held_rows()
    assert all(p in pages for r in rows for p in r["positives"]), "gold page not held-out"
    cands = {}
    for f in (SEARCH / "hybrid+ctx.json", *sorted(d.glob("hybrid_*.json"))):  # A; B, C (item 4)
        cands |= json.loads(f.read_text(encoding="utf-8"))
    cands = {r["id"]: cands[r["id"]] for r in rows if r["id"] in cands}
    (d / "pages.json").write_text(json.dumps(pages, ensure_ascii=False), encoding="utf-8")
    (d / "cands.json").write_text(json.dumps(cands), encoding="utf-8")
    with (d / "questions.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    n = {s: sum(r["set"] == s for r in rows) for s in "ABC"}
    with_c = {s: sum(r["set"] == s and r["id"] in cands for r in rows) for s in "ABC"}
    print(f"{d}: {len(pages)} pages, questions {n}, with candidates {with_c}")


def _load_ranked(f: Path) -> dict[str, list[str]]:
    with gzip.open(f, "rt", encoding="utf-8") as fh:
        return {k: [p for p, _ in v] for k, v in json.load(fh).items()}


def _references(qs: list[dict], top: int) -> dict[str, dict]:
    """Set A only: the existing held-out rows (vision_search) and D52's untuned 4B reranker."""
    from slim.data.rerank_train_data import SEARCH
    from slim.eval import vision_search as vs

    rows = vs.text_rows(qs)
    hyb = rows["hybrid bgem3+bm25"]
    p4b = json.loads((SEARCH / "modal" / "4b-base.json").read_text(encoding="utf-8"))
    rows[f"hybrid -> Qwen3-Reranker-4B untuned (vLLM, D52) @{top}"] = {
        q["id"]: [p for p, _ in p4b[q["id"]] if p in set(hyb[q["id"]][:top])] for q in qs
    }
    return rows


def score_arms(arms: dict[str, dict], qs: list[dict], pairs: list[list[str]]) -> dict:
    """arms: name -> {qid: ranked page ids}. Point values with clustered and question-level 95%
    intervals, and a - b for each pair (paired, same resamples)."""
    from slim.eval.sealed_run import _ratio, compare, per_question, resamples
    from slim.eval.vision_search import _sq

    sq = [_sq(q) for q in qs]
    vals = {}
    for arm, ranked in arms.items():
        per = [per_question(ranked[q["id"]], q, defaultdict(set)) for q in sq]
        vals[arm] = {k: np.array([m[k] for m in per], dtype=np.float64) for k in per[0]}
    Ws = {"point": np.ones(len(sq)), "clustered": resamples(sq, True),
          "question": resamples(sq, False)}  # fmt: skip
    point = {}
    for a, v in vals.items():
        point[a] = {m: float(_ratio(v, m, Ws["point"])) for m in METRICS}
        for m in METRICS:
            for kind in ("clustered", "question"):
                lo, hi = np.percentile(_ratio(v, m, Ws[kind]), [2.5, 97.5])
                point[a][f"{m}_ci_{kind}"] = [float(lo), float(hi)]
    cmp = {f"{a} - {b}": {m: compare(vals[a], vals[b], m, Ws) for m in METRICS}
           for a, b in pairs if a in vals and b in vals}  # fmt: skip
    by = {}
    for f in sorted({q["filing"] for q in sq}):
        idx = [i for i, q in enumerate(sq) if q["filing"] == f]
        by[f] = {a: float(v["r@10"][idx].sum() / v["n_slots"][idx].sum()) for a, v in vals.items()}
    two = [i for i, q in enumerate(qs) if q.get("two_page")]
    return {"questions": len(qs), "slots": int(next(iter(vals.values()))["n_slots"].sum()),
            "arms": point, "compare": cmp, "by_report_r@10": by,
            "two_page_r@10": {a: float(v["r@10"][two].sum() / v["n_slots"][two].sum())
                              for a, v in vals.items()} if two else {},
            "per_question_r@10": {q["id"]: {a: float(vals[a]["r@10"][i]) for a in vals}
                                  for i, q in enumerate(qs)}}  # fmt: skip


def report(job_path: str) -> None:
    from slim.eval.search_test import ROOT

    job = yaml.safe_load(Path(job_path).read_text(encoding="utf-8"))
    d = _root() / job["name"]
    rows = [json.loads(x) for x in (_root() / "inputs" / "questions.jsonl").open(encoding="utf-8")]
    ranked, sha = {}, {}
    for a in job["arms"]:
        f = d / a["name"] / "ranked.json.gz"
        ranked[a["name"]] = _load_ranked(f)
        sha[a["name"]] = hashlib.sha256(f.read_bytes()).hexdigest()
    for name, f in (job.get("extra") or {}).items():  # other runs' rankings, e.g. page-image
        ranked[name] = _load_ranked(ROOT / f)
    res = {"name": job["name"], "inputs_sha256": sha, "sets": {}}
    for s in job.get("score_sets", ["A"]):
        qs = [r for r in rows if r["set"] == s]
        arms = {a: r for a, r in ranked.items() if all(q["id"] in r for q in qs)}
        if s == "A":
            arms |= _references(qs, job["rerank_top"])
        res["sets"][s] = out = score_arms(arms, qs, job.get("compare") or [])
        print(f"== set {s}: {out['questions']} questions, {out['slots']} gold pages")
        for a, p in out["arms"].items():
            lo, hi = p["r@10_ci_clustered"]
            print(f"{a:58s} r@10 {p['r@10']:.3f} ({lo:.3f} - {hi:.3f})  r@20 {p['r@20']:.3f}  "
                  f"nDCG@10 {p['ndcg@10']:.3f}")  # fmt: skip
        for pair, c in out["compare"].items():
            r = c["r@10"]
            print(f"{pair}: r@10 {r['d']:+.3f} clustered {r['ci_clustered'][0]:+.3f} - "
                  f"{r['ci_clustered'][1]:+.3f}  question {r['ci_question'][0]:+.3f} - "
                  f"{r['ci_question'][1]:+.3f}")  # fmt: skip
    (d / "report.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


def wandb(job_path: str) -> None:
    """One run for the job (every arm and comparison); a trained arm's scores also go into its
    training run's summary, so the adapter's run carries its held-out numbers."""
    import wandb as wb
    from slim.eval.search_test import ROOT
    from slim.eval.track import ENTITY, load_env, run_id

    load_env()
    job = yaml.safe_load(Path(job_path).read_text(encoding="utf-8"))
    d = _root() / job["name"]
    res = json.loads((d / "report.json").read_text(encoding="utf-8"))
    cost = json.loads((d / "job.json").read_text()) if (d / "job.json").exists() else {}
    flat = {}
    for s, r in res["sets"].items():
        for a, p in r["arms"].items():
            flat |= {f"{s}/{a}/{m}": p[m] for m in METRICS}
            flat |= {f"{s}/{a}/r@10_lo": p["r@10_ci_clustered"][0],
                     f"{s}/{a}/r@10_hi": p["r@10_ci_clustered"][1]}  # fmt: skip
        for pair, c in r["compare"].items():
            x = c["r@10"]
            flat |= {f"{s}/diff/{pair}/r@10": x["d"], f"{s}/diff/{pair}/lo": x["ci_clustered"][0],
                     f"{s}/diff/{pair}/hi": x["ci_clustered"][1]}  # fmt: skip
    rid = run_id("p3-heldout", job["name"], *sorted(res["inputs_sha256"].values()))
    run = wb.init(entity=ENTITY, project="makor-search", id=rid, name=f"p3-heldout/{job['name']}",
                  group="p3-heldout", tags=["held-out", "exploratory"], resume="allow",
                  config={"job": job, "commit": cost.get("commit"), "split": "held-out",
                          "gpu_hours": cost.get("gpu_hours"), "usd": cost.get("usd"),
                          "plan": "docs/decisions/D89.md"})  # fmt: skip
    run.summary.update(flat)
    run.finish()
    print(f"W&B run {rid}")
    for a in job["arms"]:
        if not a.get("adapter"):
            continue
        meta = json.loads((ROOT / a["adapter"]).with_name("meta.json").read_text())
        if not meta.get("wandb"):
            continue
        tid = meta["wandb"].rstrip("/").rsplit("/", 1)[1]
        run = wb.init(entity=ENTITY, project="makor-search", id=tid, resume="must")
        run.summary.update({f"heldout/{k}": v for k, v in flat.items()
                            if f"/{a['name']}/" in k} | {"heldout/run": rid})  # fmt: skip
        run.finish()
        print(f"{a['name']}: scores added to training run {tid}")


if __name__ == "__main__":
    if sys.argv[1] == "rank":
        ap = argparse.ArgumentParser()
        ap.add_argument("cmd")
        ap.add_argument("job")
        ap.add_argument("--data", required=True)
        ap.add_argument("--out", required=True)
        ap.add_argument("--smoke", action="store_true")
        a = ap.parse_args()
        rank(a.job, a.data, a.out, a.smoke)
    elif sys.argv[1] == "pairs":
        ap = argparse.ArgumentParser()
        ap.add_argument("cmd")
        ap.add_argument("cfg")
        ap.add_argument("--data", required=True)
        ap.add_argument("--out", required=True)
        ap.add_argument("--adapter")
        ap.add_argument("--shard", default="0/1")
        ap.add_argument("--limit", type=int, default=0)
        a = ap.parse_args()
        pairs(a.cfg, a.data, a.out, a.adapter, a.shard, a.limit)
    else:
        {"inputs": inputs, "report": report, "wandb": wandb}[sys.argv[1]](*sys.argv[2:])
