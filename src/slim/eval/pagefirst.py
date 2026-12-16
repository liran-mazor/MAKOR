"""Page-first rerank test (D89 exploratory test "Serving: page-first rerank", rules set
2026-12-15 before any run): does a rerank LoRA trained with the page before the query keep dev
retrieval, and how much of a search call goes away when vLLM serves a page's prefix (attention
KV + Gated DeltaNet state) from its prefix cache instead of recomputing it?

Quality (dev only: paper 2's 115 answerable dev questions x MAKOR-Embed's top 20, the teacher
check's pairs): every arm of `ARMS` scores the same 2,300 pairs through `p3_heldout pairs`, each
in its own prompt order; r@1/5/10 with a paired bootstrap against rerank-4b.

    bash runs/runpod/pagefirst_dev.sh                                  # GPU: arms score the pairs
    uv run --extra track python -m slim.eval.pagefirst dev [--wandb]

Prefix check (`gpu_check`, on the serving pod inside `slim.serve.replay run`, for a variant with
`page_first.check`; the engine has no other load): per dev question, read its 20 page prefixes
into the cache, score the 20 pairs (they should come from the cache up to the page's end), then
score them again reading nothing from the cache. Cached tokens, both scores and the times.

    uv run --extra track python -m slim.eval.pagefirst check RUN_DIR TAG [--hf ARM] [--wandb]

Serving (configs/serving/pagefirst-l40s.yaml through runs/runpod/serve_bench.sh): the replay's
own numbers per variant and search calls and question times paired by question against a
control variant.

    uv run --extra track python -m slim.eval.pagefirst serve RUN_DIR [--wandb]
"""

import json
import time
from pathlib import Path

import numpy as np

BASE = "rerank-4b"  # the current LoRA: every difference is against it
ARMS = {  # arm -> (training config, adapter); the seed-1 run shows the seed-to-seed spread
    "rerank-4b": ("configs/p3/rerank-4b.yaml", "data/processed/p3/rerank-4b/adapter"),
    "rerank-4b-s1": ("configs/p3/rerank-4b-s1.yaml", "data/processed/p3/rerank-4b-s1/adapter"),
    "rerank-4b-pagefirst": (
        "configs/p3/rerank-4b-pagefirst.yaml",
        "data/processed/p3/rerank-4b-pagefirst/adapter",
    ),
}
# serving goes on if r@5 and r@10 minus rerank-4b's are both >= -2 points (point estimates)
GATE = ("rerank-4b-pagefirst", (5, 10), -0.02)
# prefix check: share of pairs that must hit; |logit(cached) - logit(cold)|: its median and the
# bound that `d_share` of the pairs must keep (bf16 logits near +-20 are 0.125 apart, so yes - no
# moves in steps of 0.125 to 0.25: one step, and four to eight), both raised to twice what two
# cold passes differ by (see check_stats); cached time / cold time; band for r@5(cached) -
# r@5(cold), as D89's parity rule
CHECK = {"hit": 0.99, "d_med": 0.25, "d_big": 1.0, "d_share": 0.99, "speed": 0.5, "parity": 0.01}


def _dir() -> Path:
    from slim.eval.search_test import PROC

    return PROC / "p3_eval" / "pagefirst"


# ---------------------------------------------------------------- dev quality (local)


def dev(log_wandb: bool = False) -> dict:
    from slim.eval.search_test import KS, bootstrap, score
    from slim.eval.teacher_check import _dev, _ranked

    d = _dir()
    qs, rk = _dev()
    arms = {a: _ranked(d / a / "scores.jsonl") for a in ARMS if (d / a / "scores.jsonl").exists()}
    assert BASE in arms and all(set(r) >= {q["id"] for q in qs} for r in arms.values())
    first = {q: rk["makor"][q]["first"] for q in rk["makor"]}
    res = {"questions": len(qs), "pairs": 20 * len(qs), "arms": {}}
    res["no_reranker"] = score(first, qs)
    for a, r in arms.items():
        res["arms"][a] = score(r, qs) | {
            f"d_r@{k}": bootstrap(arms[BASE], r, qs, k) for k in KS if a != BASE
        }
    arm, ks, margin = GATE
    if arm in arms:
        dd = {f"r@{k}": res["arms"][arm][f"d_r@{k}"][0] for k in ks}
        res["gate"] = {"arm": arm, "d": dd, "margin": margin,
                       "passes": bool(all(x >= margin for x in dd.values()))}  # fmt: skip
    jobs = [json.loads(x) for x in (d / "jobs.jsonl").open()] if (d / "jobs.jsonl").exists() else []
    res["cost"] = {"usd": round(sum(j.get("usd", 0) for j in jobs), 2), "jobs": jobs}
    (d / "report.json").write_text(json.dumps(res, indent=1, default=list), encoding="utf-8")
    print(f"{'no reranker (MAKOR-Embed top 20)':34s}", res["no_reranker"])
    for a, r in res["arms"].items():
        print(f"{a:34s}", {k: v for k, v in r.items() if k.startswith(("hit@", "d_r@"))})
    print("gate", res.get("gate"), "cost", res["cost"]["usd"])
    if log_wandb:
        import wandb
        from slim.eval.track import ENTITY, load_env, run_id

        load_env()
        sha = next((j["commit"] for j in jobs if j.get("commit") and not j.get("smoke")), "unknown")
        cfg = {"split": "dev", "questions": len(qs), "pairs": res["pairs"], "seed": 0,
               "candidates": "stage2/error_analysis_rankings_dev.json makor first (top 20)",
               "arms": {a: {"config": ARMS[a][0], "adapter": ARMS[a][1]} for a in arms},
               "baseline": BASE, "gate": GATE, "bootstrap": 10000, "commit": sha,
               "plan": "D89 exploratory test: Serving: page-first rerank"}  # fmt: skip
        rid = run_id("pagefirst-dev", sha, str(len(qs)), *sorted(arms))
        run = wandb.init(entity=ENTITY, project="makor-search", id=rid, resume="allow",
                         name="p3-pagefirst/dev", group="p3-pagefirst", job_type="dev-eval",
                         tags=["exploratory", "dev"], config=cfg)  # fmt: skip
        summ = {"usd": res["cost"]["usd"], "gate_passes": res.get("gate", {}).get("passes")}
        for a, r in res["arms"].items():
            for k in KS:
                summ[f"{a}/r@{k}"] = r[f"hit@{k}"]
                if f"d_r@{k}" in r:
                    dd, (lo, hi) = r[f"d_r@{k}"]
                    summ |= {f"{a}/d_r@{k}": dd, f"{a}/d_r@{k}_lo": lo, f"{a}/d_r@{k}_hi": hi}
        run.summary.update(summ)
        art = wandb.Artifact("pagefirst_dev", type="analysis")
        art.add_file(str(d / "report.json"))
        for a in arms:
            art.add_file(str(d / a / "scores.jsonl"), name=f"{a}_scores.jsonl")
        run.log_artifact(art)
        run.finish()
        res["wandb"] = rid
        print(f"W&B run {ENTITY}/makor-search/{rid}")
    return res


# ---------------------------------------------------------------- prefix check (pod, then local)


async def gpu_check(setup, pc: dict, out: Path) -> dict:
    """See the module text. `pc`: data (dir with cands.jsonl + pages.json); limit (questions,
    0 = all); noise (the first questions get a second cold pass, one pair at a time: what the
    same pair scores in another batch, the floor two computations differ by); lag (a question's
    pages are read this many questions before its pairs, so they must outlive what is computed
    in between); first (what puts a page into the cache: `prefix`, the page prefix alone, or
    `pair`, the page's pair with the next question's text, as a server that never warms pages
    would have it). One JSON line per question in OUT."""
    import asyncio

    from slim.serve.replay import hit_at

    er, lr = setup.lora("rerank")
    fr = setup.fmts["rerank"]
    data = Path(pc["data"])
    pages = json.loads((data / "pages.json").read_text(encoding="utf-8"))
    rows = [json.loads(x) for x in (data / "cands.jsonl").open(encoding="utf-8")]
    rows = rows[: pc.get("limit") or None]
    lag, first = pc.get("lag", 0), pc.get("first", "prefix")
    pre = [[fr.prefix(p, pages[p]) for p in r["cands"]] for r in rows]
    warm, n_hit, n = {}, 0, 0

    async def scores(pairs: list, cold: bool, alone: bool = False) -> dict:
        info = [{} for _ in pairs]
        t = time.perf_counter()
        calls = [er.score(x, lr, 0, i, cold) for x, i in zip(pairs, info, strict=True)]
        p = [await c for c in calls] if alone else await asyncio.gather(*calls)
        return {
            "t": time.perf_counter() - t,
            "p": p,  # the served score, P(yes): what ranks the pages
            # yes - no; None when one of the two fell outside the returned logprobs
            "logit": [i["logit"] if i["both"] else None for i in info],
            "cached": [i["cached"] for i in info],
        }

    async def read(k: int) -> None:  # question k's pages into the cache
        t = time.perf_counter()
        if first == "pair":
            other = rows[(k + 1) % len(rows)]["question"]
            got = await scores([fr.pair(other, p, pages[p]) for p in rows[k]["cands"]], False)
            got = got["cached"]
        else:
            got = await asyncio.gather(*[er.warm(w, lr) for w in pre[k]])
        warm[k] = {"warm_cached": got, "t_warm": time.perf_counter() - t}

    for k in range(min(lag, len(rows))):
        await read(k)
    with out.open("w", encoding="utf-8") as f:
        for k, r in enumerate(rows):
            if k + lag < len(rows):
                await read(k + lag)
            pairs = [fr.pair(r["question"], p, pages[p]) for p in r["cands"]]
            if any(x[: len(w)] != w for x, w in zip(pairs, pre[k], strict=True)):
                raise RuntimeError(f"{r['qid']}: a pair does not start with its page prefix")
            row = {"qid": r["qid"], "cands": r["cands"], "unit": setup.unit, "lag": lag,
                   "first": first, "prefix": [len(w) for w in pre[k]],
                   "tokens": [len(x) for x in pairs]}  # fmt: skip
            row["hit"] = await scores(pairs, False)
            row["cold"] = await scores(pairs, True)
            if k < pc.get("noise", 0):
                row["cold2"] = await scores(pairs, True, alone=True)
            row |= warm.pop(k)
            f.write(json.dumps(row) + "\n")
            f.flush()
            got = zip(row["hit"]["cached"], row["prefix"], strict=True)
            n_hit += sum(c >= hit_at(w, setup.unit) > 0 for c, w in got)
            n += len(pairs)
            t_hit, t_cold = row["hit"]["t"], row["cold"]["t"]
            print(f"prefix check {k + 1}/{len(rows)}: hits {n_hit}/{n}, {len(pairs)} pairs "
                  f"{t_hit:.2f} s cached vs {t_cold:.2f} s cold", flush=True)  # fmt: skip
    print(f"prefix check done: {n_hit} of {n} pairs hit", flush=True)
    return {"questions": len(rows), "pairs": n, "pairs_hit": n_hit, "lag": lag, "first": first,
            "file": out.name}  # fmt: skip


def check_stats(rows: list[dict]) -> dict:
    """The check's numbers (pure). A pair hits when its cached tokens reach `hit_at`: the last
    multiple of the match unit below its page prefix's end (pairs whose prefix is shorter than
    one unit have nothing to hit and are left out of the share). Scores agree when the logits
    are finite, their median |cached - cold| is at most CHECK[d_med] and CHECK[d_share] of the
    pairs are within CHECK[d_big]; each bound is raised to twice what two cold passes (all
    pairs at once, and one at a time) differ by (median, 99th percentile) when that is larger."""
    from slim.serve.replay import hit_at, lat

    def flat(rs, *keys) -> list:  # one list over all pairs
        vals = []
        for r in rs:
            for k in keys:
                r = r[k]
            vals += r
        return vals

    def gaps(a: list, b: list) -> tuple:  # |a - b| where both logits were returned (not None)
        both = np.array([x is not None and y is not None for x, y in zip(a, b, strict=True)])
        d = [abs(x - y) for x, y, k in zip(a, b, both, strict=True) if k]
        return np.array(d, dtype=float), both

    pre, cached = np.array(flat(rows, "prefix")), np.array(flat(rows, "hit", "cached"))
    unit = rows[0]["unit"]
    want = np.array([hit_at(int(w), unit) for w in pre])
    d, both = gaps(flat(rows, "hit", "logit"), flat(rows, "cold", "logit"))
    d = d if len(d) else np.array([np.nan])  # nothing to compare: not finite, so it fails
    twice = [r for r in rows if "cold2" in r]
    noise, _ = gaps(flat(twice, "cold2", "logit"), flat(twice, "cold", "logit"))
    floor = (
        {"median": float(np.median(noise)), "p99": float(np.percentile(noise, 99)),
         "max": float(noise.max()), "pairs": len(noise)}
        if len(noise)
        else None
    )  # fmt: skip
    d_med = max(CHECK["d_med"], 2 * floor["median"] if floor else 0)
    d_big = max(CHECK["d_big"], 2 * floor["p99"] if floor else 0)
    th, tc = (np.array([r[k]["t"] for r in rows]) for k in ("hit", "cold"))
    out = {
        "questions": len(rows),
        "pairs": len(pre),
        "unit": unit,
        "lag": rows[0].get("lag", 0),
        "first": rows[0].get("first", "prefix"),
        "hit_share": float(np.mean((cached >= want)[want > 0])),
        "any_hit_share": float(np.mean(cached > 0)),
        "past_prefix": int(np.sum(cached > pre)),  # another question that starts the same way
        "cached_token_share": float(cached.sum() / sum(flat(rows, "tokens"))),
        "cold_pass_cached_tokens": int(sum(flat(rows, "cold", "cached"))),
        "logit_pairs_share": float(both.mean()),  # yes and no both returned, in both passes
        "finite": bool(np.isfinite(d).all()),  # a NaN score after a cache hit fails here
        "d_logit": {
            "median": float(np.median(d)),
            "p95": float(np.percentile(d, 95)),
            "p99": float(np.percentile(d, 99)),
            "max": float(d.max()),
            "bounds": [d_med, d_big],
            "share_within": float(np.mean(d <= d_big)),
        },
        "d_logit_cold_vs_cold": floor,
        "t_hit_s": lat(th),
        "t_cold_s": lat(tc),
        "t_warm_s": lat(r["t_warm"] for r in rows),
        "warm_cached_token_share": float(sum(flat(rows, "warm_cached")) / pre.sum()),
        "speed": float(np.median(th) / np.median(tc)),
    }
    dl = out["d_logit"]
    out["passes"] = {
        "hit": bool(out["hit_share"] >= CHECK["hit"]),
        "scores": bool(
            out["finite"]
            and out["logit_pairs_share"] >= 0.9  # else there is too little to compare
            and dl["median"] <= d_med
            and dl["share_within"] >= CHECK["d_share"]
        ),
        "speed": bool(out["speed"] <= CHECK["speed"]),
    }
    return out


def band(d: dict, ks: tuple) -> str:
    """D89's parity rule on r@k differences (d, (lo, hi)): `pass` when every 95% interval lies
    inside +-CHECK[parity], `fail` when one lies wholly outside, else `inconclusive`."""
    b = CHECK["parity"]
    cis = [d[f"r@{k}"][1] for k in ks]
    if all(-b <= lo and hi <= b for lo, hi in cis):
        return "pass"
    return "fail" if any(lo > b or hi < -b for lo, hi in cis) else "inconclusive"


def check(run_dir: str, tag: str, hf: str | None = None, log_wandb: bool = False) -> dict:
    from slim.eval.p3_heldout import top_pages
    from slim.eval.search_test import KS, bootstrap, score
    from slim.eval.teacher_check import _dev, _ranked

    d = Path(run_dir)
    rows = [json.loads(x) for x in (d / f"{tag}_prefix.jsonl").open(encoding="utf-8")]
    res = check_stats(rows)
    got = {r["qid"] for r in rows}
    qs = [q for q in _dev()[0] if q["id"] in got]
    rank = {
        k: {r["qid"]: [p for p, _ in top_pages(r["cands"], r[k]["p"], 20)] for r in rows}  # all
        for k in ("hit", "cold")
    }
    res["retrieval"] = {k: score(v, qs) for k, v in rank.items()}
    res["retrieval"]["d_hit_vs_cold"] = {
        f"r@{k}": bootstrap(rank["cold"], rank["hit"], qs, k) for k in KS
    }
    res["parity"] = {"hit_vs_cold": band(res["retrieval"]["d_hit_vs_cold"], (5,))}
    if hf:  # the same adapter through HF + PEFT: the scores the dev quality numbers come from
        ref = _ranked(_dir() / hf / "scores.jsonl")
        res["retrieval"]["hf"] = score(ref, qs)
        res["retrieval"]["d_hit_vs_hf"] = {f"r@{k}": bootstrap(ref, rank["hit"], qs, k) for k in KS}
        res["parity"]["hit_vs_hf"] = band(res["retrieval"]["d_hit_vs_hf"], (5, 10))
    (d / f"prefix_report_{tag}.json").write_text(json.dumps(res, indent=1, default=list))
    print(json.dumps(res, indent=1, default=list))
    if log_wandb:
        import wandb
        from slim.eval.track import ENTITY, load_env, run_id
        from slim.serve.replay import PROJECT

        load_env()
        job = json.loads((d / "job.json").read_text())
        r = json.loads((d / f"{tag}.json").read_text(encoding="utf-8"))
        cfg = r["config"]
        rid = run_id(PROJECT, "prefix-check", cfg["name"], tag, job["commit"], d.name)
        run = wandb.init(
            entity=ENTITY, project=PROJECT, id=rid, resume="allow", group=cfg["name"],
            name=f"{cfg['name']}/{tag}_prefix", job_type="prefix-check",
            tags=["exploratory", "dev"],
            config={"variant": cfg["grid"][r["variant"]], "setup": r["setup"],
                    "prefix_check": r.get("prefix_check"), "commit": job["commit"],
                    "dirty": job.get("dirty"), "seed": cfg["seed"], "gpu": r["gpu"],
                    "vllm": r["vllm"], "torch": r["torch"], "run_dir": d.name,
                    "engines": r.get("engines"), "criteria": CHECK,
                    "usd_per_hr": job["usd_per_hr"], "pod": job.get("pod")},
        )  # fmt: skip

        def flat(x, pre=""):
            for k, v in x.items():
                if isinstance(v, dict):
                    yield from flat(v, f"{pre}{k}/")
                elif isinstance(v, (list, tuple)) and len(v) == 2 and isinstance(v[1], tuple):
                    yield f"{pre}{k}", v[0]  # a bootstrap: (d, (lo, hi))
                    yield f"{pre}{k}_lo", v[1][0]
                    yield f"{pre}{k}_hi", v[1][1]
                else:
                    yield f"{pre}{k}", v

        run.summary.update(dict(flat(res)) | {"usd_job": job.get("usd")})
        art = wandb.Artifact(f"prefix_check_{tag}", type="analysis")
        art.add_file(str(d / f"{tag}_prefix.jsonl"))
        run.log_artifact(art)
        run.finish()
        res["wandb"] = rid
        print(f"W&B run {ENTITY}/{PROJECT}/{rid}")
    return res


# ---------------------------------------------------------------- serving comparison (local)


def paired(a: dict, b: dict, q: float, n: int = 10000) -> tuple:
    """a, b: question -> its values in two variants (search-call seconds, or [question time]).
    Percentile q of b's pooled values minus a's, with a 95% interval from resampling the
    questions both hold (the same draw for both: paired, and a question's calls stay together)."""
    rids = sorted(set(a) & set(b))
    xa, xb = ([np.asarray(x[r], dtype=float) for r in rids] for x in (a, b))
    est = np.percentile(np.concatenate(xb), q) - np.percentile(np.concatenate(xa), q)
    rng = np.random.default_rng(0)
    ds = []
    for _ in range(n):
        idx = rng.integers(0, len(rids), len(rids))
        ds.append(np.percentile(np.concatenate([xb[i] for i in idx]), q)
                  - np.percentile(np.concatenate([xa[i] for i in idx]), q))  # fmt: skip
    lo, hi = np.percentile(ds, [2.5, 97.5])
    return round(float(est), 3), (round(float(lo), 3), round(float(hi), 3))


def by_question(log: dict, warmup: int) -> tuple[dict, dict]:
    """Kept questions of one replay log: question -> its search-call times, -> [its time]."""
    keep = {q["rid"]: q for q in log["questions"] if q["first_seq"] >= warmup}
    calls = {}
    for r in log["requests"]:
        if r["job"] == "search" and r["seq"] >= warmup and r.get("rid") in keep:
            calls.setdefault(r["rid"], []).append(r["t1"] - r["t0"])
    return calls, {k: [q["t1"] - q["t0"]] for k, q in keep.items()}


def serve(run_dir: str, log_wandb: bool = False) -> dict:
    d = Path(run_dir)
    job = json.loads((d / "job.json").read_text())
    runs = {}
    for f in sorted(d.glob("[A-Z]-*.json")):
        if f.stem.endswith("_log"):
            continue
        r = json.loads(f.read_text(encoding="utf-8"))
        if not r.get("runs"):  # a variant that only ran the prefix check
            continue
        s = r["runs"][0]
        log = json.loads((d / f"{f.stem}_c{s['concurrency']}_log.json").read_text())
        runs[r["variant"]] = (r, s, by_question(log, r["config"]["warmup_requests"]))
    cfg = next(iter(runs.values()))[0]["config"]
    res = {"run_dir": d.name, "commit": job["commit"], "variants": {}, "vs": {}}
    for v, (_, s, _) in runs.items():
        res["variants"][v] = {
            "answers_per_hour": s["answers_per_hour"],
            "peak_vram_mib": s["peak_vram_mib"],
            "questions_kept": s["questions_kept"],
            "page_cache": s.get("page_cache"),
            "hot": s.get("hot"),
        } | {k: s[k] for k in ("search_call_s", "rerank_batch_s", "text_embed_s", "image_embed_s",
                               "agent_ttft_s", "e2e_s")}  # fmt: skip
    for ctrl, v in cfg.get("compare", []):
        if ctrl in runs and v in runs:
            (ca, ea), (cb, eb) = runs[ctrl][2], runs[v][2]
            res["vs"][f"{v} - {ctrl}"] = {
                "questions": len(set(ea) & set(eb)),
                "search_p50_s": paired(ca, cb, 50),
                "search_p95_s": paired(ca, cb, 95),
                "question_p50_s": paired(ea, eb, 50),
            }
    (d / "pagefirst_report.json").write_text(json.dumps(res, indent=1, default=list))
    for v, x in res["variants"].items():
        pc = x["page_cache"] or {}
        print(
            f"{v:8s} answers/h {x['answers_per_hour']:6.1f}  search p50/p95 "
            f"{x['search_call_s']['p50']:.2f}/{x['search_call_s']['p95']:.2f} s  rerank "
            f"{x['rerank_batch_s']['p50']:.2f}/{x['rerank_batch_s']['p95']:.2f} s  agent ttft "
            f"p95 {x['agent_ttft_s']['p95']:.2f} s  question p50 {x['e2e_s']['p50']:.1f} s  "
            f"cached {pc.get('cached_share')}  prefix hits {pc.get('prefix_hit_share')}"
        )
    for k, x in res["vs"].items():
        print(k, x)
    if log_wandb:
        import wandb
        from slim.eval.track import ENTITY, load_env, run_id
        from slim.serve.replay import PROJECT, wandb_log

        wandb_log(run_dir)  # every variant's own run
        load_env()
        rid = run_id(PROJECT, "pagefirst-compare", cfg["name"], job["commit"], d.name)
        run = wandb.init(
            entity=ENTITY, project=PROJECT, id=rid, resume="allow", group=cfg["name"],
            name=f"{cfg['name']}/compare", job_type="analysis", tags=["exploratory"],
            config={"commit": job["commit"], "seed": cfg["seed"], "run_dir": d.name,
                    "compare": cfg.get("compare"), "bootstrap": 10000, "half": cfg["half"],
                    "trace_sha256": cfg["trace_sha256"], "pod": job.get("pod")},
        )  # fmt: skip
        summ = {"usd_job": job.get("usd")}
        for k, x in res["vs"].items():
            for m, y in x.items():
                if isinstance(y, tuple):
                    summ |= {f"{k}/{m}": y[0], f"{k}/{m}_lo": y[1][0], f"{k}/{m}_hi": y[1][1]}
        for v, x in res["variants"].items():
            summ |= {f"{v}/answers_per_hour": x["answers_per_hour"],
                     f"{v}/search_p50_s": x["search_call_s"]["p50"],
                     f"{v}/search_p95_s": x["search_call_s"]["p95"]}  # fmt: skip
        run.summary.update(summ)
        art = wandb.Artifact("pagefirst_serving", type="analysis")
        art.add_file(str(d / "pagefirst_report.json"))
        run.log_artifact(art)
        run.finish()
        res["wandb"] = rid
        print(f"W&B run {ENTITY}/{PROJECT}/{rid}")
    return res


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dev", "check", "serve"])
    ap.add_argument("run_dir", nargs="?")
    ap.add_argument("tag", nargs="?")
    ap.add_argument("--hf")
    ap.add_argument("--wandb", action="store_true")
    a = ap.parse_args()
    if a.cmd == "dev":
        dev(a.wandb)
    elif a.cmd == "check":
        check(a.run_dir, a.tag, a.hf, a.wandb)
    else:
        serve(a.run_dir, a.wandb)
