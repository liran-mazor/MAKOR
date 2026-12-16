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
    uv run python -m slim.eval.p3_heldout inputs haiku|27b           # -> p3_eval/inputs_<form>/
    python -m slim.eval.p3_heldout rank JOB.yaml --data DIR --out DIR [--smoke]   # GPU job
    python -m slim.eval.p3_heldout pairs CFG --data DIR --out FILE [--adapter DIR]  # GPU, mining
        [--exit-layer N]   # the score after the first N layers (slim.eval.exit_check)
    uv run python -m slim.eval.p3_heldout report JOB.yaml
    uv run --extra track python -m slim.eval.p3_heldout wandb JOB.yaml

The writer arms (D92) are scored on every question set with their own writer's page text:
`inputs haiku` and `inputs 27b` pack the held-out pages with that writer's context lines and
the hybrid top 50 of every held-out question on that text; an arm of a job names its directory
(`inputs:`) and the sets its reranker scores (`rerank_sets:`).

Question ids: set A (Haiku, `rerank_train_v2`) keeps its ids; sets B and C (D92) get a `B:` /
`C:` prefix, because writers reuse batch names; the analyst-derived questions (D88) are set H.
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
        texts = [
            rerank_text(q["question"], cut[p], arm.cfg.get("page_first", False)) for q, p in chunk
        ]  # = arm.pair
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
          limit: int = 0, exit_layer: int = 0) -> None:  # fmt: skip
    """Near-miss mining (slim.data.p3_sets): every (question, candidate page) pair of
    DATA/cands.jsonl through the arm of CFG, as the raw logit(yes) - logit(no). One line per
    question {qid, scores: [[page, logit]]}, best first, written every 64 questions; a rerun
    skips the questions already in OUT. `shard` i/n takes every n-th question from the i-th.
    `exit_layer` N reads the score after the model's first N layers (D89 early-exit rerank: one
    exit of an adapter trained with `exit_layers`, or a full-depth adapter cut there)."""
    import torch
    from peft import PeftModel

    from slim.train import text_lora as tl

    cfg = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))
    if exit_layer:
        cfg = {k: v for k, v in cfg.items() if k != "exit_layers"} | {"exit_layer": exit_layer}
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
            texts = [
                tl.rerank_text(r["question"], cut[p], cfg.get("page_first", False)) for r, p in pr
            ]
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
    loaded = {}  # inputs directory -> (pages, questions, candidates)

    def load(name: str | None) -> tuple[dict, list, dict]:
        """DATA, or the directory beside it that an arm names (`inputs:`)."""
        src = data.with_name(name) if name else data
        if src not in loaded:
            pages = json.loads((src / "pages.json").read_text(encoding="utf-8"))
            qs = [json.loads(x) for x in (src / "questions.jsonl").open(encoding="utf-8")]
            cands = json.loads((src / "cands.json").read_text(encoding="utf-8"))
            if smoke:  # a few questions and their candidate pages: checks every arm end to end
                qs = [q for q in qs if q["set"] == job["rerank_sets"][0]][:SMOKE_Q]
                cands = {q["id"]: cands[q["id"]][:SMOKE_CANDS] for q in qs}
                keep = {p for q in qs for p in cands[q["id"]] + q["positives"]}
                pages = {p: pages[p] for p in sorted(keep)}
            loaded[src] = pages, qs, cands
        return loaded[src]

    versions = {"torch": torch.__version__, "transformers": transformers.__version__,
                "peft": peft.__version__}  # fmt: skip
    for a in job["arms"]:
        d = out / a["name"]
        if (d / "ranked.json.gz").exists():
            continue
        pages, qs, cands = load(a.get("inputs"))
        # the sets a rerank arm scores: its own list, else the job's (a smoke: the job's first)
        sets = job["rerank_sets"][:1] if smoke else a.get("rerank_sets", job["rerank_sets"])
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
                ranked, n = rerank(arm, pages, qs, cands, job | {"rerank_sets": sets})
        d.mkdir(parents=True, exist_ok=True)
        meta = {"arm": a["name"], "cfg": cfg, "adapter": a.get("adapter"), "smoke": smoke,
                "inputs": a.get("inputs", data.name),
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


def held_rows(analyst: bool = False) -> list[dict]:
    """Every writer's held-out questions (never trained on), with the set-unique id. With
    `analyst`, also the 60 analyst-derived held-out questions (D88) as set H: each of their gold
    pages holds the whole answer, so `any` marks them (a hit is any gold page in the top k)."""
    from slim.eval.search_test import PROC

    rows = []
    for s in ("A", "B", "C"):
        f = PROC / "writer_study" / "sets" / f"{s}.jsonl"
        for r in map(json.loads, f.open(encoding="utf-8")):
            if r["held_out"]:
                qid = r["id"] if s == "A" else f"{s}:{r['id']}"
                rows.append(r | {"id": qid, "set": s})
    if analyst:
        f = PROC / "analyst_qs" / "held_out_analyst.jsonl"
        for r in map(json.loads, f.open(encoding="utf-8")):
            rows.append({"id": f"H:{r['id']}", "filing": r["filing"], "question": r["question"],
                         "positives": r["gold"], "two_page": False, "held_out": True,
                         "any": True, "set": "H"})  # fmt: skip
    return rows


def _question_vectors(rows: list[dict]) -> np.ndarray:
    """BGE-M3 vectors of held-out questions, in row order, from the run that embedded each set:
    set A's Kaggle kernel, the mining pod of B and C (slim.data.p3_sets), D88's analyst run."""
    from slim.eval.search_test import PROC

    def jl(f: Path) -> list[dict]:
        return [json.loads(x) for x in f.open(encoding="utf-8")]

    vec = {}
    Q = np.load(PROC / "train_search" / "bgem3" / "q.npy")
    vec |= {r["id"]: Q[i] for i, r in enumerate(jl(PROC / "rerank_train_v2.jsonl"))}
    for s in "BC":
        d = PROC / "p3_sets" / s
        Q = np.load(d / "search" / "bgem3" / "q.npy")
        vec |= {f"{s}:{r['id']}": Q[i] for i, r in enumerate(jl(d / "questions.jsonl"))}
    a = PROC / "analyst_qs"
    Q = json.loads((a / "work" / "embed_out.json").read_text())["bge-m3"]
    vec |= {f"H:{r['id']}": np.asarray(Q[i])
            for i, r in enumerate(jl(a / "held_out_analyst.jsonl"))}  # fmt: skip
    out = np.stack([vec[r["id"]] for r in rows]).astype(np.float32)
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def _writer_inputs(form: str) -> None:
    """p3_eval/inputs_<form>/: the held-out pages with one writer's context lines (`haiku`: set
    A's page text; `27b`: the same pages with the 27B's lines, D92) and the hybrid top 50 of
    every held-out question on that text, built by the function that built set A's
    (rerank_train_data.cands, pointed at a work directory). The question sets whose hybrid on
    this text exists already (A on Haiku's lines; B and C on the 27B's) must come out the same."""
    from slim.data import rerank_train_data as rt
    from slim.eval.search_test import PROC

    src = {"haiku": PROC / "train_search", "27b": PROC / "p3_sets" / "B" / "search"}[form]
    stored = {"haiku": [("A", "", PROC / "train_search" / "hybrid+ctx.json")],
              "27b": [(s, f"{s}:", PROC / "p3_sets" / s / "search" / "hybrid+ctx.json")
                      for s in "BC"]}[form]  # fmt: skip
    d = _root() / f"inputs_{form}"
    w = d / "work"
    (w / "search" / "kaggle").mkdir(parents=True, exist_ok=True)
    (w / "search" / "bgem3").mkdir(parents=True, exist_ok=True)

    def held(pid: str) -> bool:
        return pid.split("_")[0] in rt.HELD_OUT

    corpus = [r for r in map(json.loads, (src / "kaggle" / "corpus.jsonl").open(encoding="utf-8"))
              if held(r["page_id"])]  # fmt: skip
    ids = json.loads((src / "bgem3" / "ids.json").read_text())
    keep = [i for i, p in enumerate(ids) if held(p)]
    rows = held_rows(analyst=True)
    assert {r["page_id"] for r in corpus} >= {p for r in rows for p in r["positives"]}
    with (w / "search" / "kaggle" / "corpus.jsonl").open("w", encoding="utf-8") as f:
        for r in corpus:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    b = w / "search" / "bgem3"
    (b / "ids.json").write_text(json.dumps([ids[i] for i in keep]))
    np.save(b / "pages_ctx.npy", np.load(src / "bgem3" / "pages_ctx.npy")[keep])
    np.save(b / "q.npy", _question_vectors(rows))
    with (d / "questions.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    rt.OUT, rt.SEARCH = d / "questions.jsonl", w / "search"
    rt.cands()
    cands = json.loads((w / "search" / "hybrid+ctx.json").read_text(encoding="utf-8"))
    for s, pre, f in stored:
        old = json.loads(f.read_text(encoding="utf-8"))
        mine = [r["id"] for r in rows if r["set"] == s]
        bad = [q for q in mine if cands[q] != old[q[len(pre) :]]]
        assert not bad, f"set {s}: {len(bad)} questions differ from the stored hybrid"
        print(f"set {s}: {len(mine)} questions, the same top 50 as the stored hybrid")
    pages = {r["page_id"]: f"{r['ctx']}\n{r['text']}" for r in corpus}
    (d / "pages.json").write_text(json.dumps(pages, ensure_ascii=False), encoding="utf-8")
    (d / "cands.json").write_text(json.dumps(cands), encoding="utf-8")
    n = {s: sum(r["set"] == s for r in rows) for s in "ABCH"}
    print(f"{d}: {len(pages)} pages, questions {n}")


def inputs(form: str = "") -> None:
    """Held-out pages in the searched text form (context line + heading + page, as the training
    pages), the three writers' held-out questions, and each question's hybrid top 50. With a
    form (`haiku`, `27b`): the writer arms' inputs, see _writer_inputs."""
    from slim.data.rerank_train_data import HELD_OUT, SEARCH, _search_text

    if form:
        return _writer_inputs(form)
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


def _sq(q: dict) -> dict:
    """A held-out row in sealed_run's question form: one slot per gold page, or, for an `any`
    row (set H), one slot that any gold page fills, so its r@10 is hit@10."""
    pos = list(dict.fromkeys(q["positives"]))
    slots = [pos] if q.get("any") else [[p] for p in pos]
    return {"id": q["id"], "filing": q["filing"], "gold": slots, "values": [],
            "statement": [False] * len(slots)}  # fmt: skip


def score_arms(arms: dict[str, dict], qs: list[dict], pairs: list[list[str]]) -> dict:
    """arms: name -> {qid: ranked page ids}. Point values with clustered and question-level 95%
    intervals, and a - b for each pair (paired, same resamples)."""
    from slim.eval.sealed_run import _ratio, compare, per_question, resamples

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


def writer_readout(sets: dict, writers: dict, base: dict) -> dict:
    """D92's read-out for each job. writers: job -> {writer set: arm}; base: writer set -> the
    untrained first stage on that writer's page text; sets: question set -> score_arms output.
    Leave-own-out mean: the unweighted mean of an arm's r@10 on the two sets it did not write,
    and the same mean of (arm - base), because the sets are not equally hard and each arm is
    scored on a different pair of them. Local - Haiku: arm B (C) minus arm A on the set neither
    wrote (C for B, B for C), on Haiku's own set A and on the analyst questions H."""
    out = {}
    for kind, arm in writers.items():
        loo, gain = {}, {}
        for w, a in arm.items():
            on = [sets[s]["arms"] for s in "ABC" if s != w and a in sets[s]["arms"]]
            loo[w] = sum(x[a]["r@10"] for x in on) / 2 if len(on) == 2 else None
            gain[w] = (sum(x[a]["r@10"] - x[base[w]]["r@10"] for x in on) / 2
                       if len(on) == 2 else None)  # fmt: skip
        diff = {}
        for w, other in (("B", "C"), ("C", "B")):
            for s in (other, "A", "H"):
                c = sets.get(s, {}).get("compare", {}).get(f"{arm[w]} - {arm['A']}")
                if c:
                    diff[f"{w} - A on {s}"] = c["r@10"]
        out[kind] = {"leave_own_out_r@10": loo, "leave_own_out_gain_r@10": gain,
                     "local_minus_haiku_r@10": diff}  # fmt: skip
    return out


def report(job_path: str) -> None:
    from slim.eval.search_test import ROOT

    job = yaml.safe_load(Path(job_path).read_text(encoding="utf-8"))
    d = _root() / job["name"]
    qfile = _root() / job.get("inputs", "inputs") / "questions.jsonl"
    rows = [json.loads(x) for x in qfile.open(encoding="utf-8")]
    ranked, sha = {}, {}
    for a in job["arms"]:
        f = d / a["name"] / "ranked.json.gz"
        ranked[a["name"]] = _load_ranked(f)
        sha[a["name"]] = hashlib.sha256(f.read_bytes()).hexdigest()
    extra = job.get("extra") or []  # other runs' rankings ({name: file} or [[name, file]]); a
    for name, f in extra.items() if isinstance(extra, dict) else extra:  # repeated name adds
        ranked[name] = ranked.get(name, {}) | _load_ranked(ROOT / f)  # questions to that arm
    for name, src in (job.get("hybrids") or {}).items():  # the untrained first stage of an inputs
        ranked[name] = json.loads((_root() / src / "cands.json").read_text(encoding="utf-8"))
    writers = job.get("writers") or {}
    pairs = (job.get("compare") or []) + [[arm[w], arm["A"]] for arm in writers.values()
                                          for w in "BC"]  # fmt: skip
    res = {"name": job["name"], "inputs_sha256": sha, "sets": {}}
    for s in job.get("score_sets", ["A"]):
        qs = [r for r in rows if r["set"] == s]
        arms = {a: r for a, r in ranked.items() if all(q["id"] in r for q in qs)}
        if s == "A" and job.get("references", True):
            arms |= _references(qs, job["rerank_top"])
        res["sets"][s] = out = score_arms(arms, qs, pairs)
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
    if writers:
        res["writers"] = writer_readout(res["sets"], writers, job["writer_base"])
        for kind, w in res["writers"].items():
            loo, gain = ({k: None if v is None else round(v, 3) for k, v in w[key].items()}
                         for key in ("leave_own_out_r@10", "leave_own_out_gain_r@10"))  # fmt: skip
            print(f"== writers, {kind}: leave-own-out r@10 {loo}, over the first stage {gain}")
            for name, r in w["local_minus_haiku_r@10"].items():
                print(f"{name}: {r['d']:+.3f} clustered {r['ci_clustered'][0]:+.3f} - "
                      f"{r['ci_clustered'][1]:+.3f}  question {r['ci_question'][0]:+.3f} - "
                      f"{r['ci_question'][1]:+.3f}")  # fmt: skip
    d.mkdir(parents=True, exist_ok=True)  # a job with no arms only scores other runs' rankings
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
    for kind, w in (res.get("writers") or {}).items():
        flat |= {f"writers/{kind}/{key}/{k}": v
                 for key in ("leave_own_out_r@10", "leave_own_out_gain_r@10")
                 for k, v in w[key].items() if v is not None}  # fmt: skip
        for name, x in w["local_minus_haiku_r@10"].items():
            flat |= {f"writers/{kind}/{name}/r@10": x["d"],
                     f"writers/{kind}/{name}/lo": x["ci_clustered"][0],
                     f"writers/{kind}/{name}/hi": x["ci_clustered"][1]}  # fmt: skip
    rid = run_id("p3-heldout", job["name"], *sorted(res["inputs_sha256"].values()))
    run = wb.init(entity=ENTITY, project="makor-search", id=rid, name=f"p3-heldout/{job['name']}",
                  group="p3-heldout", tags=["held-out", "exploratory"], resume="allow",
                  config={"job": job, "commit": cost.get("commit"), "split": "held-out",
                          "gpu_hours": cost.get("gpu_hours"), "usd": cost.get("usd"),
                          "plan": job.get("plan", "docs/decisions/D89.md")})  # fmt: skip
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
        ap.add_argument("--exit-layer", type=int, default=0)
        a = ap.parse_args()
        pairs(a.cfg, a.data, a.out, a.adapter, a.shard, a.limit, a.exit_layer)
    else:
        {"inputs": inputs, "report": report, "wandb": wandb}[sys.argv[1]](*sys.argv[2:])
