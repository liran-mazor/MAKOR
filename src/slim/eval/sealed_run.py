"""Sealed search run (D75, amended by D77): every search-only arm, full logs, fixed metrics.

The same code runs on dev first (split "dev": the answerable dev questions over the dev pages)
and once on the sealed test (split "sealed": D71's answerable single-report questions plus D77's
491 search-only ones, over the 24 sealed reports). Sealed: never print question text, values or
answers; its files stay under the gitignored data/processed/test/.

Every list is logged in full (top 100 with scores), every reranker score on every page it read,
and per-question timings per stage, so any later metric is computed offline without a rerun.

    uv run python -m slim.eval.sealed_run prep SPLIT     # corpus.jsonl, questions.jsonl
    uv run python -m slim.eval.sealed_run api SPLIT      # Gemini / Cohere / OpenAI lists
    uvx modal run runs/modal_jobs/sealed_search.py --split SPLIT   # open models, all scores
    uv run python -m slim.eval.sealed_run rerank_api SPLIT cohere   # and: ... voyage
    uv run python -m slim.eval.sealed_run report SPLIT   # metrics and CIs -> report.json
    uv run --extra track python -m slim.eval.sealed_run wandb SPLIT
Agent-query replay (D77), after the end-to-end run, on the split SPLIT-replay:
    uv run python -m slim.eval.sealed_run replay SPLIT RECORDS.jsonl ...
    then api, the Modal job, cohere and report with SPLIT-replay (the three end-to-end stacks)

Metric rules, fixed before the sealed look (D77):
- A question has one gold slot per cited page; a slot written "7|29" is met by either page.
- r@k: met slots in the top k over all slots (the D65 metric). all@10: every slot met.
- nDCG@10: binary gain 1 at the first page that meets a not-yet-met slot; ideal = all slots on
  top. MRR@10: 1 / rank of the first page that meets any slot, 0 if none in the top 10.
- value@10: a needed value counts as found if a top-10 page prints that number (commas, spaces,
  brackets, %, the shekel sign and a leading minus dropped on both sides); share of values found.
- Error bars: paired bootstrap, 10,000 resamples, seed 0, resampling reports and then questions
  within each drawn report (primary); the question-level bootstrap is reported beside it.
- The headline MAKOR rows are the released models (ft-b seed 13, reranker 06b-s0); the mean over
  the three seeds of each is reported beside them.
"""

import csv
import gzip
import hashlib
import json
import re
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from slim.eval.search_test import DEV, PROC, load_pages

SEALED = PROC / "test"
KS = (10, 20)
B = 10_000
RRF_C = 60
UNION_K = 50  # every reranker reads up to the top 50 (D77: the reranker also on the top 50)
STACK_LISTS = ("bgem3", "ft-b", "ft-b.14", "ft-b.15", "gemini")  # hybrids the 0.6B reranks
API_EMBED = {"gemini": "gemini-embedding-2", "cohere-embed": "embed-v5.0-pro",
             "openai": "text-embedding-3-large", "voyage": "voyage-4-large"}  # fmt: skip
API_RR = {  # API rerankers on MAKOR-Embed's and Gemini's top 50 (Voyage: D77 addition)
    "cohere": ("rerank-v5.0-pro", "https://api.cohere.com/v2/rerank", "COHERE_API_PROD_KEY"),
    "voyage": ("rerank-3", "https://api.voyageai.com/v1/rerank", "VOYAGE_API_KEY"),
}
E2E = {  # D73 / D75 end-to-end stacks: (hybrid list, reranker), reranker reads 20
    "untrained": ("bgem3", "06b-base"),
    "makor": ("ft-b", "06b-s0"),
    "commercial": ("gemini", "cohere"),
}
_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")


def out_dir(split: str) -> Path:
    base, _, replay = split.partition("-")
    d = {"dev": PROC / "sealed_run" / "dev", "sealed": SEALED / "sealed_run"}[base]
    return d.with_name(d.name + "-replay") if replay else d


def _jl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text("utf-8").splitlines() if x.strip()]


def _wjl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _dump(path: Path, obj) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(obj, f)


def _load(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


# --- questions and pages ------------------------------------------------------------------


def _csv_questions(path: Path, tag: str) -> list[dict]:
    """Answerable single-report rows of a question CSV (dev_questions.csv header)."""
    out = []
    for r in csv.DictReader(path.open(encoding="utf-8-sig")):
        if r["type"] == "unanswerable":
            continue
        stem = r["file"].removesuffix(".pdf")
        slots = []
        for c in ("page_1", "page_2"):
            alts = [f"{stem}_p{int(p)}" for p in r[c].split("|") if p.strip()]
            if alts and alts not in slots:
                slots.append(alts)
        vals = [r[c] for c in ("value_1", "value_2") if r[c].strip()]
        out.append({"id": r["id"], "filing": stem, "question": r["question"], "gold": slots,
                    "values": vals, "set": tag})  # fmt: skip
    return out


def questions(split: str) -> list[dict]:
    if split == "dev":
        return _csv_questions(DEV, "dev")
    qs = _csv_questions(SEALED / "test_questions.csv", "d71")
    for r in _jl(SEALED / "search_questions.jsonl"):
        slots = [[p] for p in dict.fromkeys(r["positives"])]
        qs.append({"id": r["id"], "filing": r["filing"], "question": r["question"],
                   "gold": slots, "values": r["values"], "set": "d77"})  # fmt: skip
    return qs


def _root(split: str) -> Path:
    return PROC if split.startswith("dev") else SEALED


def prep(split: str) -> None:
    """corpus.jsonl (the text every arm searches: context line, heading, page, vision text) and
    questions.jsonl (with each gold page's main-statement flag, from its heading)."""
    from slim.eval.error_analysis import _STATEMENT

    root, d = _root(split), out_dir(split)
    pages = load_pages(True, root)  # KeyError = a page without its context line: fail loudly
    labels = csv.DictReader((root / "page_labels.csv").open(encoding="utf-8"))
    heading = {r["page_id"]: r["heading"] for r in labels}
    qs = questions(split)
    want = {q["filing"] for q in qs}  # search runs inside one report: only these are searched
    rows = [{"page_id": pid, "filing": f, "heading": heading[pid], "text": t}
            for f, v in pages.items() if f in want for pid, t in v]  # fmt: skip
    known = {r["page_id"] for r in rows}
    for q in qs:
        assert q["filing"] in pages, f"{q['id']}: filing not in the corpus"
        q["gold"] = [[p for p in s if p in known] for s in q["gold"]]
        assert all(q["gold"]), f"{q['id']}: a gold page is not in the corpus"
        q["statement"] = [bool(_STATEMENT.search(heading[s[0]])) for s in q["gold"]]
    _wjl(d / "corpus.jsonl", rows)
    _wjl(d / "questions.jsonl", qs)
    n2 = sum(len(q["gold"]) > 1 for q in qs)
    print(f"{split}: {len(rows)} pages, {len(qs)} questions ({n2} two-page) -> {d}")


def replay(split: str, *records: str) -> None:
    """Every search the agent made in the end-to-end records becomes a query, with the gold
    pages and values of the question it was made for (D77: agent queries through every stack)."""
    base, d = (
        {q["id"]: q for q in _jl(out_dir(split) / "questions.jsonl")},
        out_dir(f"{split}-replay"),
    )
    qs, seen = [], set()
    for path in records:
        for r in _jl(Path(path)):
            q = base.get(r["id"])
            if q is None:
                continue  # unanswerable or cross-report: not in the search-only set
            for c in r["tool_calls"]:
                text = str(c["args"].get("query", "")).strip()
                if c["name"] != "search" or not text or (q["id"], text) in seen:
                    continue
                seen.add((q["id"], text))
                qs.append(q | {"id": f"{q['id']}#{len(seen)}", "question": text,
                               "orig": q["id"], "sample": r.get("sample"),
                               "search_setup": r.get("search_setup")})  # fmt: skip
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy(out_dir(split) / "corpus.jsonl", d / "corpus.jsonl")
    _wjl(d / "questions.jsonl", qs)
    print(f"{len(qs)} distinct agent queries over {len({q['orig'] for q in qs})} questions -> {d}")


# --- API arms -------------------------------------------------------------------------------


def _ranked(ids: list[str], filing_of: dict, P: np.ndarray, Q: np.ndarray, qs: list[dict]):
    rows = defaultdict(list)
    for i, pid in enumerate(ids):
        rows[filing_of[pid]].append(i)
    out = {}
    for qi, q in enumerate(qs):
        c = rows[q["filing"]]
        s = P[c] @ Q[qi]
        out[q["id"]] = [[ids[c[j]], float(s[j])] for j in np.argsort(-s)[:100]]
    return out


def api(split: str, *only: str) -> None:
    """Commercial embedders (D75): page vectors once per corpus (cached, resumable), query
    vectors per question; cosine top 100 per question -> first-api.json.gz, raw vectors kept."""
    from slim.eval import industry as ind
    from slim.eval.track import load_env

    load_env()
    d = out_dir(split)
    vec = out_dir(split.split("-")[0]) / "vectors"  # replay reuses the split's page vectors
    corpus, qs = _jl(d / "corpus.jsonl"), _jl(d / "questions.jsonl")
    ids, filing_of = [r["page_id"] for r in corpus], {r["page_id"]: r["filing"] for r in corpus}
    path = d / "first-api.json.gz"
    first = _load(path) if path.exists() else {}
    timing = (
        json.loads((d / "timing-api.json").read_text()) if (d / "timing-api.json").exists() else {}
    )
    models = ("gemini",) if split.endswith("-replay") else only or tuple(API_EMBED)
    for name in models:
        model = API_EMBED[name]
        fn = {"gemini": ind._gemini, "openai": ind._openai, "voyage": ind._voyage}.get(
            name, ind._cohere
        )
        vd = vec / model
        vd.mkdir(parents=True, exist_ok=True)
        part = vd / "partial.json"
        done = json.loads(part.read_text()) if part.exists() else {}
        if not (vd / "pages.npy").exists():
            todo = [r for r in corpus if r["page_id"] not in done]
            t0 = time.time()
            for i in range(0, len(todo), 400):
                chunk = todo[i : i + 400]
                for r, v in zip(chunk, fn(model, [r["text"] for r in chunk], False), strict=True):
                    done[r["page_id"]] = v
                part.write_text(json.dumps(done))
            P = np.array([done[p] for p in ids], dtype=np.float32)
            np.save(vd / "pages.npy", P / np.linalg.norm(P, axis=1, keepdims=True))
            (vd / "ids.json").write_text(json.dumps(ids))
            timing[f"{name}/pages_s"] = round(time.time() - t0, 1)
            part.unlink()
        assert json.loads((vd / "ids.json").read_text()) == ids, "page order changed"
        if split.endswith("-replay"):  # thousands of queries; latency comes from the main split
            rows = fn(model, [q["question"] for q in qs], True)
        else:
            rows, timing[f"{name}/q_ms"] = [], {}
            for q in qs:  # one call per question: the latency a live search sees
                t0 = time.time()
                rows += fn(model, [q["question"]], True)
                timing[f"{name}/q_ms"][q["id"]] = round(1000 * (time.time() - t0), 1)
        Q = np.array(rows, dtype=np.float32)
        Q /= np.linalg.norm(Q, axis=1, keepdims=True)
        np.save(d / f"q-{name}.npy", Q)
        first[name] = _ranked(ids, filing_of, np.load(vd / "pages.npy"), Q, qs)
        timing[f"{name}/model"], timing[f"{name}/date"] = model, time.strftime("%Y-%m-%d")
        print(f"{name}: {len(qs)} questions ranked", flush=True)
        (d / "timing-api.json").write_text(json.dumps(timing, indent=1))  # a later crash keeps it
    _dump(path, first)
    (d / "timing-api.json").write_text(json.dumps(timing, indent=1))


def rerank_api(split: str, vendor: str = "cohere") -> None:
    """Cohere rerank-v5.0-pro (D75) or Voyage rerank-3 (D77), full page text, on each
    question's candidate set (written by the Modal job): one call per question, timed."""
    import os
    from concurrent.futures import ThreadPoolExecutor

    from slim.eval.industry import _post
    from slim.eval.track import load_env

    load_env()
    d = out_dir(split)
    text = {r["page_id"]: r["text"] for r in _jl(d / "corpus.jsonl")}
    qtext = {q["id"]: q["question"] for q in _jl(d / "questions.jsonl")}
    model, url, env = API_RR[vendor]
    cands = _load(d / "cands.json.gz")[vendor]
    path = d / f"rerank-{vendor}.json.gz"
    out = _load(path) if path.exists() else {"scores": {}, "ms": {}}
    key = {"Authorization": f"Bearer {os.environ[env]}"}

    def one(qid: str) -> tuple[str, list, float]:
        ids, t0 = cands[qid], time.time()
        body = {"model": model, "query": qtext[qid], "documents": [text[p] for p in ids]}
        if vendor == "cohere":
            body["top_n"] = len(ids)
        else:
            body["truncation"] = True
        res = _post(url, body, key)
        res = res["results"] if vendor == "cohere" else res["data"]
        return qid, [[ids[r["index"]], r["relevance_score"]] for r in res], time.time() - t0

    todo = [q for q in cands if q not in out["scores"]]
    with ThreadPoolExecutor(4) as ex:
        for i, (qid, s, dt) in enumerate(ex.map(one, todo), 1):
            out["scores"][qid], out["ms"][qid] = s, round(1000 * dt, 1)
            if i % 50 == 0 or i == len(todo):
                _dump(path, out | {"model": model, "date": time.strftime("%Y-%m-%d")})
                print(f"{vendor}: {len(out['scores'])}/{len(cands)}", flush=True)


# --- arms -----------------------------------------------------------------------------------


def rrf(*lists: list) -> list:
    """Reciprocal rank fusion (c = 60) of [[page, score], ...] lists -> [[page, rrf score], ...]."""
    s: dict[str, float] = defaultdict(float)
    for lst in lists:
        for rank, (pid, _) in enumerate(lst):
            s[pid] += 1 / (RRF_C + rank + 1)
    return [[p, s[p]] for p in sorted(s, key=s.get, reverse=True)[:100]]


def arms(d: Path, qs: list[dict]) -> dict[str, dict[str, list[str]]]:
    """Every arm's ranked page list per question, rebuilt from the logs."""
    first = _load(d / "first.json.gz")
    if (d / "first-api.json.gz").exists():
        first |= _load(d / "first-api.json.gz")
    rer = _load(d / "rerank.json.gz")["scores"]
    for vendor in API_RR:
        if (d / f"rerank-{vendor}.json.gz").exists():
            rer[vendor] = _load(d / f"rerank-{vendor}.json.gz")["scores"]
    ids = [q["id"] for q in qs]
    out = {name: {q: [p for p, _ in lst[q]] for q in ids} for name, lst in first.items()}
    for e in [e for e in first if e != "bm25"]:
        out[f"hyb:{e}"] = {q: [p for p, _ in rrf(first["bm25"][q], first[e][q])] for q in ids}
    for name, sc in rer.items():
        for e in STACK_LISTS + ("bgem3-mv",):
            if f"hyb:{e}" not in out:
                continue
            for k in (20, 50):
                if name.endswith("-50") and k == 20:
                    continue  # a listwise reranker's top-50 scores are not a top-20 ranking
                rows = {}
                for q in ids:
                    s = dict(sc.get(q, []))
                    top = out[f"hyb:{e}"][q][:k]
                    if not top or any(p not in s for p in top):
                        break  # this reranker did not score this list
                    rows[q] = sorted(top, key=lambda p: -s[p])
                else:
                    out[f"{name}@{k}:hyb:{e}"] = rows
    return out


# --- metrics --------------------------------------------------------------------------------


def _norm(v: str) -> str:
    v = re.sub(r"[\s,()%₪]", "", str(v)).lstrip("-−")
    return v.rstrip("0").rstrip(".") if "." in v else v


def page_numbers(text: str) -> set[str]:
    return {_norm(m) for m in _NUM.findall(text)}


def per_question(ranked: list[str], q: dict, nums: dict[str, set]) -> dict[str, float]:
    """Numerators per question; denominators are slots (r@k, statement), values, or 1."""
    slots = [set(s) for s in q["gold"]]
    met = [next((i for i, p in enumerate(ranked) if p in s), None) for s in slots]
    m = {f"r@{k}": sum(r is not None and r < k for r in met) for k in KS}
    m["all@10"] = float(all(r is not None and r < 10 for r in met))
    dcg, hit = 0.0, set()
    for i, p in enumerate(ranked[:10]):
        new = [j for j, s in enumerate(slots) if p in s and j not in hit]
        if new:
            hit.add(new[0])
            dcg += 1 / np.log2(i + 2)
    m["ndcg@10"] = dcg / sum(1 / np.log2(i + 2) for i in range(len(slots)))
    first = min((r for r in met if r is not None), default=None)
    m["mrr@10"] = 1 / (first + 1) if first is not None and first < 10 else 0.0
    top = set().union(*(nums[p] for p in ranked[:10])) if ranked else set()
    vals = [_norm(v) for v in q["values"] if _norm(v)]
    m["value@10"], m["n_values"] = sum(v in top for v in vals), len(vals)
    m["stmt_hit"] = sum(r is not None and r < 10 for r, s in zip(met, q["statement"], strict=True)
                        if s)  # fmt: skip
    m["stmt_n"] = sum(q["statement"])
    m["other_hit"], m["other_n"] = m["r@10"] - m["stmt_hit"], len(slots) - m["stmt_n"]
    m["n_slots"] = len(slots)
    return m


DEN = {"r@10": "n_slots", "r@20": "n_slots", "value@10": "n_values", "stmt_hit": "stmt_n",
       "other_hit": "other_n"}  # fmt: skip
METRICS = ("r@10", "r@20", "ndcg@10", "mrr@10", "all@10", "value@10")


def _units(qs: list[dict]) -> tuple[np.ndarray, list[list[int]]]:
    """units x questions weights (a replayed question weighs 1, split over its queries) and the
    units of each report."""
    unit = [q.get("orig", q["id"]) for q in qs]
    units = list(dict.fromkeys(unit))
    of = {u: i for i, u in enumerate(units)}
    w = np.zeros((len(units), len(qs)), dtype=np.float32)
    report = [""] * len(units)
    for j, (u, q) in enumerate(zip(unit, qs, strict=True)):
        w[of[u], j], report[of[u]] = 1, q["filing"]
    groups = defaultdict(list)
    for i, r in enumerate(report):
        groups[r].append(i)
    return w / w.sum(1, keepdims=True), list(groups.values())


def point(qs: list[dict]) -> np.ndarray:
    return _units(qs)[0].sum(0)


def resamples(qs: list[dict], clustered: bool, seed: int = 0) -> np.ndarray:
    """B x questions weights: draw reports, then questions within each drawn report (clustered),
    or questions alone."""
    rng = np.random.default_rng(seed)
    w, members = _units(qs)
    n = w.shape[0]
    C = np.zeros((B, n), dtype=np.float32)
    for b in range(B):
        if clustered:
            for g in rng.integers(0, len(members), len(members)):
                np.add.at(C[b], rng.choice(members[g], len(members[g])), 1)
        else:
            np.add.at(C[b], rng.integers(0, n, n), 1)
    return C @ w


def _ratio(vals: dict, metric: str, W: np.ndarray):
    num = vals[metric]
    den = vals[DEN[metric]] if metric in DEN else np.ones_like(num)
    return (W @ num) / (W @ den)


def compare(a: dict, b: dict, metric: str, Ws: dict) -> dict:
    """a - b on one metric, with the clustered (primary) and question-level 95% intervals;
    Ws["point"] holds the point-estimate weights."""
    out = {"a": float(_ratio(a, metric, Ws["point"])), "b": float(_ratio(b, metric, Ws["point"]))}
    out["d"] = out["a"] - out["b"]
    for name, W in Ws.items():
        if name != "point":
            d = _ratio(a, metric, W) - _ratio(b, metric, W)
            out[f"ci_{name}"] = [float(x) for x in np.percentile(d, [2.5, 97.5])]
            if name == "clustered":  # two-sided bootstrap p; smallest gain found 80% of the time
                out["p"] = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
                out["mde80"] = float(2.8 * d.std())
    return out


def holm(ps: dict[str, float]) -> dict[str, float]:
    """Holm-adjusted p-values (family-wise error) for the pre-registered headline family."""
    out, run = {}, 0.0
    for i, (k, p) in enumerate(sorted(ps.items(), key=lambda x: x[1])):
        run = max(run, min(1.0, (len(ps) - i) * p))
        out[k] = run
    return out


def bh(ps: dict[str, float]) -> dict[str, float]:
    """Benjamini-Hochberg q-values (false discovery rate) for the exploratory comparisons."""
    items = sorted(ps.items(), key=lambda x: x[1])
    out, run = {}, 1.0
    for i in range(len(items) - 1, -1, -1):
        k, p = items[i]
        run = min(run, p * len(items) / (i + 1))
        out[k] = run
    return out


GPU_HR = 1.95  # Modal L40S $/hr (COST_MODEL.md, 2026-11-23): open models' cost per 1K queries


def latency(d: Path) -> dict[str, dict]:
    """Per-stage query latency (ms, batch 1): p50, p95, mean; open stages also $ per 1K queries
    on the L40S. API embedders: per-query ms when logged one call at a time."""
    t = json.loads((d / "timing.json").read_text()) if (d / "timing.json").exists() else {}
    per = {k.removesuffix("/q_ms"): v for k, v in t.items() if k.endswith("/q_ms")}
    open_ = set(per)  # GPU-priced stages; API stages are priced per token in COST_MODEL.md
    if (d / "timing-api.json").exists():
        t = json.loads((d / "timing-api.json").read_text())
        per |= {k.removesuffix("/q_ms"): v for k, v in t.items() if k.endswith("/q_ms")}
    if (d / "rerank.json.gz").exists():
        ms = _load(d / "rerank.json.gz")["ms"]
        per |= {f"rerank/{k}": v for k, v in ms.items()}
        open_ |= {f"rerank/{k}" for k in ms}
    for vendor in API_RR:
        if (d / f"rerank-{vendor}.json.gz").exists():
            per[f"rerank/{vendor}"] = _load(d / f"rerank-{vendor}.json.gz")["ms"]
    out = {}
    for stage, v in per.items():
        x = np.array(list(v.values()), dtype=np.float64)
        out[stage] = {"p50": float(np.median(x)), "p95": float(np.percentile(x, 95)),
                      "mean": float(x.mean()), "n": len(x)}  # fmt: skip
        if stage in open_:
            out[stage]["usd_per_1k"] = float(x.mean() / 1000 / 3600 * GPU_HR * 1000)
    return out


def _vals(ranked: dict[str, list[str]], qs: list[dict], nums: dict) -> dict[str, np.ndarray]:
    rows = [per_question(ranked[q["id"]], q, nums) for q in qs]
    return {k: np.array([r[k] for r in rows], dtype=np.float64) for k in rows[0]}


def _mean(vs: list[dict]) -> dict:
    return {k: np.mean([v[k] for v in vs], 0) for k in vs[0]}


def report(split: str) -> None:
    from slim.eval.error_analysis import SECTOR

    d = out_dir(split)
    qs = _jl(d / "questions.jsonl")
    nums = {r["page_id"]: page_numbers(r["text"]) for r in _jl(d / "corpus.jsonl")}
    A = arms(d, qs)
    V = {name: _vals(r, qs, nums) for name, r in A.items()}
    seeds = {
        "ft-b (3 seeds)": [V[e] for e in ("ft-b", "ft-b.14", "ft-b.15") if e in V],
        "06b-s* (3 seeds)": [
            V[f"06b-s{s}@20:hyb:ft-b"] for s in (0, 1, 2) if f"06b-s{s}@20:hyb:ft-b" in V
        ],  # fmt: skip
    }
    V |= {k: _mean(v) for k, v in seeds.items() if len(v) == 3}
    Ws = {"point": point(qs), "clustered": resamples(qs, True), "question": resamples(qs, False)}
    res: dict = {"split": split, "questions": len(qs), "arms": {}, "headline": {}, "more": {}}
    for name, v in V.items():
        res["arms"][name] = {m: float(_ratio(v, m, Ws["point"])) for m in METRICS}
    if split.endswith("-replay"):
        heads = {"makor - untrained": ("e2e:makor", "e2e:untrained"),
                 "makor - commercial": ("e2e:makor", "e2e:commercial")}  # fmt: skip
        for stack, (e, rr) in E2E.items():
            if f"{rr}@20:hyb:{e}" in V:
                V[f"e2e:{stack}"] = V[f"{rr}@20:hyb:{e}"]
    else:
        heads = {  # D75's three headline comparisons, recall@10
            "MAKOR stack - untrained stack": ("06b-s0@20:hyb:ft-b", "06b-base@20:hyb:bgem3"),
            "MAKOR-Embed - Gemini Embedding 2": ("ft-b", "gemini"),
            "MAKOR-Rerank - Cohere rerank": ("06b-s0@20:hyb:ft-b", "cohere@20:hyb:ft-b"),
        }
        more = {
            "MAKOR-Embed (3 seeds) - Gemini Embedding 2": ("ft-b (3 seeds)", "gemini"),
            "MAKOR-Rerank (3 seeds) - Cohere rerank": ("06b-s* (3 seeds)", "cohere@20:hyb:ft-b"),
            "MAKOR stack - Gemini + Cohere": ("06b-s0@20:hyb:ft-b", "cohere@20:hyb:gemini"),
            "MAKOR-Embed - Voyage 4 large": ("ft-b", "voyage"),
            "MAKOR-Embed - Dicta neodictabert": ("ft-b", "dicta"),
            "MAKOR-Rerank - Voyage rerank-3": ("06b-s0@20:hyb:ft-b", "voyage@20:hyb:ft-b"),
            "MAKOR-Rerank - Jina reranker v3.5": ("06b-s0@20:hyb:ft-b", "jina-v3.5@20:hyb:ft-b"),
            "MAKOR-Embed - untrained BGE-M3": ("ft-b", "bgem3"),
            "MAKOR-Rerank - untrained 0.6B (on ft-b top 20)":
                ("06b-s0@20:hyb:ft-b", "06b-base@20:hyb:ft-b"),
            "D65: reranker on ft-b top 20 - on ft-b top 50":
                ("06b-s0@20:hyb:ft-b", "06b-s0@50:hyb:ft-b"),
            "D65: reranker on ft-b top 20 - on bgem3 top 50":
                ("06b-s0@20:hyb:ft-b", "06b-s0@50:hyb:bgem3"),
            "untrained multi-vector - untrained dense": ("bgem3-mv", "bgem3"),
            "BM25 alone - untrained dense": ("bm25", "bgem3"),
        }  # fmt: skip
        for name, (a, b) in more.items():
            if a in V and b in V:
                res["more"][name] = {m: compare(V[a], V[b], m, Ws) for m in METRICS}
    for name, (a, b) in heads.items():
        if a in V and b in V:
            res["headline"][name] = {m: compare(V[a], V[b], m, Ws) for m in METRICS}
    # D77 metric rules: Holm over the headline r@10 family, BH over the exploratory ones
    for sec, adj, key in (("headline", holm, "p_holm"), ("more", bh, "q_bh")):
        ps = {n: c["r@10"]["p"] for n, c in res[sec].items()}
        for n, p in adj(ps).items():
            res[sec][n]["r@10"][key] = p
    res["seed_spread"] = {  # min and max r@10 over the three training seeds
        k: [min(float(_ratio(x, "r@10", Ws["point"])) for x in v),
            max(float(_ratio(x, "r@10", Ws["point"])) for x in v)]
        for k, v in seeds.items() if len(v) == 3
    }  # fmt: skip
    res["latency_ms"] = latency(d)
    a, b = heads[next(iter(heads))]
    if a in V and b in V:  # pre-registered (D77): the training gain is larger on main statements
        va, vb = V[a], V[b]

        def gap(W):
            def r(v, h, n):
                return (W @ v[h]) / (W @ v[n])

            return (r(va, "stmt_hit", "stmt_n") - r(vb, "stmt_hit", "stmt_n")) - (
                r(va, "other_hit", "other_n") - r(vb, "other_hit", "other_n"))  # fmt: skip

        p = Ws["point"]
        res["statement_gap"] = {
            "statement_gain": float(_ratio(va, "stmt_hit", p) - _ratio(vb, "stmt_hit", p)),
            "other_gain": float(_ratio(va, "other_hit", p) - _ratio(vb, "other_hit", p)),
            "gap": float(gap(p)), "statement_pages": int(va["stmt_n"].sum()),
            **{f"ci_{n}": [float(x) for x in np.percentile(gap(W), [2.5, 97.5])]
               for n, W in Ws.items() if n != "point"},
        }  # fmt: skip
    groups: dict[str, list[int]] = defaultdict(list)
    for i, q in enumerate(qs):
        c = q["filing"].split("_")[0]
        sector = next((s for s, cs in SECTOR.items() if c in cs), "unknown")
        for g in (f"company/{c}", f"sector/{sector}", f"set/{q['set']}",
                  "two-page" if len(q["gold"]) > 1 else "one-page"):  # fmt: skip
            groups[g].append(i)
    for g, idx in sorted(groups.items()):
        sub = [qs[i] for i in idx]
        Wg = {"point": point(sub), "clustered": resamples(sub, True)}
        res.setdefault("groups", {})[g] = {"questions": len(idx)} | {
            name: compare({k: v[idx] for k, v in V[x].items()},
                          {k: v[idx] for k, v in V[y].items()}, "r@10", Wg)
            for name, (x, y) in heads.items() if x in V and y in V
        }  # fmt: skip
    logs = [f for f in sorted(d.glob("*.json*")) if f.name != "report.json"]
    res["inputs_sha256"] = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in logs}
    (d / "report.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"{split}: {len(qs)} questions, {len(A)} arms -> {d / 'report.json'}")
    print(f"{'arm':44} {'r@10':>6} {'r@20':>6} {'ndcg':>6} {'mrr':>6} {'all':>6} {'val':>6}")
    for name, m in res["arms"].items():
        print(f"{name:44} " + " ".join(f"{m[x]:6.3f}" for x in METRICS))
    for sec, key in (("headline", "p_holm"), ("more", "q_bh")):
        for name, c in res[sec].items():
            r = c["r@10"]
            lo, hi = r["ci_clustered"]
            print(f"{name}: r@10 {r['d']:+.3f} ({lo:+.3f} – {hi:+.3f}) "
                  f"{key} {r[key]:.3f} mde80 {r['mde80']:.3f}")  # fmt: skip
    for k, (lo, hi) in res["seed_spread"].items():
        print(f"{k}: r@10 {lo:.3f} – {hi:.3f}")
    for k, v in res["latency_ms"].items():
        usd = f" ${v['usd_per_1k']:.3f}/1K" if "usd_per_1k" in v else ""
        print(f"latency {k:28} p50 {v['p50']:8.1f} p95 {v['p95']:8.1f}{usd}")
    if "statement_gap" in res:
        s = res["statement_gap"]
        lo, hi = s["ci_clustered"]
        print(f"statement gap {s['gap']:+.3f} ({lo:+.3f} – {hi:+.3f})")


def wandb(split: str) -> None:
    """One makor-search run per report.json: arm metrics and comparisons, no question text."""
    import wandb as wb
    from slim.eval.track import ENTITY, load_env, run_id

    load_env()
    d = out_dir(split)
    res = json.loads((d / "report.json").read_text(encoding="utf-8"))
    meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
    rid = run_id("sealed_run", split, res["inputs_sha256"].get("rerank.json.gz", ""))
    run = wb.init(entity=ENTITY, project="makor-search", id=rid, name=f"sealed-run-{split}",
                  group="sealed-run", config={"split": split, **meta}, resume="allow")  # fmt: skip
    t = wb.Table(columns=["arm", *METRICS])
    for name, m in res["arms"].items():
        t.add_data(name, *[m[x] for x in METRICS])
    run.log({"arms": t})
    flat = {}
    for sec in ("headline", "more"):
        for name, c in res.get(sec, {}).items():
            for m, r in c.items():
                key = f"{sec}/{name}/{m}"
                lo, hi = r["ci_clustered"]
                flat |= {f"{key}/d": r["d"], f"{key}/lo": lo, f"{key}/hi": hi}
                flat |= {f"{key}/{x}": r[x] for x in ("p_holm", "q_bh", "mde80") if x in r}
    for stage, v in res.get("latency_ms", {}).items():
        flat |= {f"latency/{stage}/{x}": v[x] for x in ("p50", "p95", "usd_per_1k") if x in v}
    for k, (lo, hi) in res.get("seed_spread", {}).items():
        flat |= {f"seed_spread/{k}/min": lo, f"seed_spread/{k}/max": hi}
    run.summary.update(flat | {"questions": res["questions"]})
    run.finish()
    print(f"W&B run {rid}")


if __name__ == "__main__":
    cmds = {"prep": prep, "replay": replay, "api": api, "rerank_api": rerank_api}
    cmds["report"] = report
    cmds["wandb"] = wandb
    cmds[sys.argv[1]](*sys.argv[2:])
