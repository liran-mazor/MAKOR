# Synthetic CPT rewrites by Claude Opus 5.5, paraphrase technique (D79, D83 update 2026-12-02).
# Local: Batch API only, no GPU. Every call is cached by request (slim.data.rewrite).
#
#   python runs/rewrite_opus.py pilot [--wandb] [--writer sonnet]  # 50 bake-off pages x 4 styles
#   python runs/rewrite_opus.py pilot --technique active_reading --group opus-techniques --wandb
#     # same 50 pages x 4 text calls (+ 1 plan call) for active_reading / entigraph, heading
#     # stripped for every technique so the writer sees the same page text
#   python runs/rewrite_opus.py stats  [--wandb]  # same numbers on the bake-off's Opus output
#   python runs/rewrite_opus.py full --dry-run      # the raw CPT arm's 31 reports: calls, $, tokens
#   python runs/rewrite_opus.py full --key-env ANTHROPIC_API_KEY_2 --stop-key 95 --stop-total 190
#     # the full corpus; spend logged per key in opus_full/spend.json; a stop exits cleanly and
#     # a rerun with the other key resumes from the request cache. Then --wandb on the last run.
#   python runs/rewrite_opus.py progress            # spend per key + kept tokens so far (cache)
#   Parallel batches (2026-12-03): `submit --key-env K --batches N` sends the next N x 1,000
#   first-pass calls not cached and not in flight (opus_full/batches.json); `register` records
#   a batch sent by `full`; `collect` waits for every batch in flight, caches its results and
#   logs its spend under its own key. `full` refuses to run while a batch is in flight.
#   python runs/rewrite_opus.py refilter [--wandb]  # no API calls: the full run's rewrites under
#     # the number check as it is now, cut to the raw arm's tokens (D83 update 2026-12-03);
#     # writes opus_full/<technique>_<tag>/ and leaves the first check's opus_full/<technique>/
#
# Output: data/processed/rewrite/<writer>_pilot/<technique>/{rewrites,steps}.jsonl, meta.json,
# stats.json
import argparse
import json
import re
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from slim.data import rewrite as rw  # noqa: E402

BAKEOFF = ROOT / "data/processed/rewrite/bakeoff"
OUT = ROOT / "data/processed/rewrite"
TECH, WRITER, NGRAM = "paraphrase_qa", "opus", 6


def words(t: str) -> list[str]:
    return re.findall(r"\w+", t)


def verbatim(text: str, page: str, n: int = NGRAM) -> float:
    """Share of the rewrite's n-word sequences that also appear on the page."""
    w, p = words(text), words(page)
    grams = [tuple(w[i : i + n]) for i in range(len(w) - n + 1)]
    if not grams:
        return 0.0
    pg = {tuple(p[i : i + n]) for i in range(len(p) - n + 1)}
    return sum(g in pg for g in grams) / len(grams)


def usd(tin: int, tout: int, w: dict) -> float:
    return (
        (tin * w["price_in_per_mtok"] + tout * w["price_out_per_mtok"]) / 1e6 * w["batch_discount"]
    )


def qwen_tokens(texts: list[str]) -> list[int]:
    """Tokens in the CPT model's tokenizer (configs/cpt/corpus.yaml)."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B-Base")
    return [len(tok(t)["input_ids"]) for t in texts]


def stats(d: Path, pages: dict[str, str], calls: list[dict], plan: list[dict] = ()) -> dict:
    """calls: every text result of the run (kept, dropped and cut off) as dicts; plan: the
    step-1 results (entities / strategies: paid for, not training text)."""
    cfg = rw.load_cfg()
    w = cfg["writers"][WRITER]
    recs = [json.loads(x) for x in (d / "rewrites.jsonl").open(encoding="utf-8")]
    strip = rw.load_cfg(TECH).get("strip_heading")
    src = {p: (t.split("\n", 1)[-1] if strip else t) for p, t in pages.items()}
    by_style: dict[int, list[float]] = {}
    for r in recs:
        r["verbatim"] = verbatim(r["text"], src[r["page_id"]])
        by_style.setdefault(r.get("style", 0), []).append(r["verbatim"])
    v = [r["verbatim"] for r in recs]
    tin = sum(c["tokens_in"] for c in calls)
    tout = sum(c["tokens_out"] for c in calls)
    pin = sum(c["tokens_in"] for c in plan)
    pout = sum(c["tokens_out"] for c in plan)
    q = qwen_tokens([r["text"] for r in recs])
    kept_q = sum(n for n, r in zip(q, recs, strict=True) if r["kept"])
    cut = sum(c["stop"] == "max_tokens" for c in calls)
    out = {
        "calls": len(calls),
        "truncated": cut,
        "truncation_rate": cut / len(calls) if calls else None,
        "errored": sum(not c["ok"] and c["stop"] != "max_tokens" for c in calls),
        "rewrites": len(recs),
        "kept": sum(r["kept"] for r in recs),
        "dropped_numbers": sum(not r["kept"] for r in recs),
        "drop_rate": sum(not r["kept"] for r in recs) / len(recs) if recs else None,
        "verbatim_mean": statistics.mean(v) if v else None,
        "verbatim_median": statistics.median(v) if v else None,
        "verbatim_over_50pct": sum(x > 0.5 for x in v) / len(v) if v else None,
        "verbatim_by_style": {k: round(statistics.mean(x), 4) for k, x in sorted(by_style.items())},
        "kept_chars": sum(len(r["text"]) for r in recs if r["kept"]),
        "tokens_in": tin,
        "tokens_out": tout,
        "usd_text": usd(tin, tout, w),
        "plan_calls": len(plan),
        "plan_failed": sum(not c["ok"] for c in plan),
        "plan_tokens_in": pin,
        "plan_tokens_out": pout,
        "usd": usd(tin + pin, tout + pout, w),
        "qwen_tokens_per_call": sum(q) / len(calls) if calls else None,
        "kept_qwen_tokens": kept_q,
        "kept_qwen_tokens_per_call": kept_q / len(calls) if calls else None,
        "kept_qwen_tokens_per_page": kept_q / len(pages),
        "usd_per_mtok_kept": usd(tin + pin, tout + pout, w) / kept_q * 1e6 if kept_q else None,
        "meta_talk": sum(
            bool(re.search(r"העמוד|הטקסט המקורי|ההוראות|בסגנון", r["text"])) for r in recs
        ),  # fmt: skip
    }
    (d / "stats.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), "utf-8")
    return out


def all_calls(
    pages: dict[str, str], counts: dict[str, int] | None
) -> tuple[list[dict], list[dict]]:
    """Every cached result for the run's (text, plan) jobs, incl. cut-off ones (not in
    rewrites.jsonl)."""
    cfg, tech = rw.load_cfg(), rw.load_cfg(TECH)
    if tech.get("strip_heading"):
        pages = {p: t.split("\n", 1)[-1] for p, t in pages.items()}
    wc = cfg["writers"][WRITER]
    w = rw.BACKENDS[wc["backend"]](WRITER, wc, ROOT / cfg["out"] / "cache")
    pj = rw.plan_jobs(tech, pages, cfg["reports"], cfg["budget"])
    pres = {j.page_id: r for j in pj if (r := w.cached(j))}
    plans = {p: x for p, r in pres.items() if r.ok and (x := rw.parse_plan(r.text, tech["name"]))}
    jobs = rw.text_jobs(tech, pages, cfg["reports"], cfg["budget"], plans, cfg["seed"], counts)
    return [r.__dict__ for j in jobs if (r := w.cached(j))], [r.__dict__ for r in pres.values()]


def log_wandb(name: str, cfg_extra: dict, summary: dict, group: str | None = None) -> str:
    import wandb
    from slim.eval.track import ENTITY, run_id

    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                         cwd=ROOT).stdout.strip()  # fmt: skip
    dirty = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True,
                                text=True, cwd=ROOT).stdout.strip())  # fmt: skip
    cfg = rw.load_cfg()
    run = wandb.init(entity=ENTITY, project="makor-rewrite", id=run_id(name, sha),
                     name=name, group=group or f"{WRITER}-paraphrase", job_type="rewrite",
                     resume="allow",
                     config={"writer": WRITER, "model": cfg["writers"][WRITER]["model"],
                             "technique": TECH, "seed": cfg["seed"], "commit": sha,
                             "commit_dirty": dirty, "budget": cfg["budget"],
                             "writer_cfg": cfg["writers"][WRITER],
                             "technique_config": rw.load_cfg(TECH), **cfg_extra})  # fmt: skip
    run.summary.update({k: v for k, v in summary.items() if not isinstance(v, dict)})
    for k, v in summary.get("verbatim_by_style", {}).items():
        run.summary[f"verbatim_style_{k}"] = v
    rid = run.id
    print("wandb", run.url, flush=True)
    run.finish()
    return rid


def pilot(log: bool, group: str | None) -> None:
    pages = json.loads((BAKEOFF / "pages.json").read_text("utf-8"))
    counts = {p: 4 for p in pages}  # every page x every style (4 text calls per page)
    c = rw.load_cfg()
    c["budget"]["topup_rounds"] = 0
    t = rw.load_cfg(TECH) | {"strip_heading": True}  # same page text for every technique
    load = rw.load_cfg
    rw.load_cfg = lambda name="run": c if name == "run" else t if name == TECH else load(name)
    d = OUT / f"{WRITER}_pilot" / TECH
    rw.run(TECH, WRITER, pages=pages, out_dir=d, counts=counts)
    calls, plan = all_calls(pages, counts)
    s = stats(d, pages, calls, plan)
    print(json.dumps(s, indent=1, ensure_ascii=False))
    if log:
        name = f"{WRITER}-paraphrase-pilot" if TECH == "paraphrase_qa" else f"{WRITER}-{TECH}-pilot"
        log_wandb(name, {"pages": sorted(pages), "calls_per_page": 4}, s, group)


def baseline(log: bool) -> None:
    """The bake-off's Opus paraphrase output under the same metrics (no API calls)."""
    pages = json.loads((BAKEOFF / "pages.json").read_text("utf-8"))
    d = BAKEOFF / WRITER / TECH
    calls = [json.loads(x) for x in (d / "rewrites.jsonl").open(encoding="utf-8")]
    calls = [c | {"ok": True} for c in calls]
    load = rw.load_cfg
    rw.load_cfg = lambda name="run": (
        json.loads((d / "meta.json").read_text("utf-8"))["technique_config"]
        if name == TECH else load(name)
    )  # fmt: skip
    s = stats(d, pages, calls)
    rw.load_cfg = load
    print(json.dumps(s, indent=1, ensure_ascii=False))


FULL = OUT / f"{WRITER}_full"


def full_cfg() -> dict:
    """run.yaml with the raw CPT arm's 31 reports (`full.titles`) and no upper-bound budget
    check: the per-key spend ledger guards spend instead."""
    c = rw.load_cfg()
    c["reports"] = c["full"]["titles"]
    c["budget"] |= c["full"].get("budget", {})
    c["writers"][WRITER]["budget_usd"] = float("inf")
    return c


def full_pages(c: dict) -> dict[str, str]:
    """The raw CPT arm's pages (slim.data.cpt_corpus, the source of truth: full length, no
    PAGE_CAP), minus near-empty ones. Cached in opus_full/pages.json."""
    import yaml

    from slim.data import cpt_corpus

    p = FULL / "pages.json"
    if p.exists():
        return json.loads(p.read_text("utf-8"))
    ccfg = yaml.safe_load((ROOT / c["full"]["corpus"]).read_text("utf-8"))
    rows, _ = cpt_corpus.build(ccfg)
    pages = {f"{r['doc']}_p{r['page']}": r["text"] for r in rows
             if len(r["text"].strip()) >= c["pages"]["min_chars"]}  # fmt: skip
    if set(rw.report_of(x) for x in pages) - set(c["reports"]):
        raise SystemExit("a corpus report has no title in run.yaml full.titles")
    FULL.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(pages, ensure_ascii=False), "utf-8")
    return pages


def patch_cfg(c: dict) -> None:
    t = rw.load_cfg(TECH)
    load = rw.load_cfg
    rw.load_cfg = lambda name="run": c if name == "run" else t if name == TECH else load(name)


def pilot_calls() -> list[tuple[int, bool, int, int]]:
    """(Qwen tokens, kept, Opus tokens in, Opus tokens out) of each pilot call."""
    recs = [json.loads(x) for x in
            (OUT / f"{WRITER}_pilot" / TECH / "rewrites.jsonl").open(encoding="utf-8")]  # fmt: skip
    q = qwen_tokens([r["text"] for r in recs])
    return [(n, r["kept"], r["tokens_in"], r["tokens_out"]) for n, r in zip(q, recs, strict=True)]


def dry_run(c: dict, pages: dict[str, str]) -> dict:
    """Calls, $ and kept Qwen tokens, first pass and after the one top-up, simulated by
    drawing each call's (tokens, kept, $) from the 200 pilot calls (seeded)."""
    import random

    b, w = c["budget"], c["writers"][WRITER]
    t = rw.load_cfg(TECH)
    src = {p: x.split("\n", 1)[-1] for p, x in pages.items()} if t.get("strip_heading") else pages
    pc = pilot_calls()
    # input tokens scale with the page: Opus tokens per prompt char, from the pilot
    pp = json.loads((BAKEOFF / "pages.json").read_text("utf-8"))
    pp = {p: x.split("\n", 1)[-1] for p, x in pp.items()}
    pj = rw.text_jobs(t, pp, c["reports"], b, {}, c["seed"], {p: 4 for p in pp})
    in_per_char = sum(x[2] for x in pc) / sum(len(j.system + j.user) for j in pj)
    jobs = rw.text_jobs(t, src, c["reports"], b, {}, c["seed"])
    in_tok = {}
    for j in jobs:
        in_tok[j.page_id] = len(j.system + j.user) * in_per_char
    out_mean = sum(x[3] for x in pc) / len(pc)
    rng = random.Random(0)
    n0 = {p: rw.n_calls(x, b) for p, x in src.items()}
    kept, okt = {}, {}
    for p, n in n0.items():
        for _ in range(n):
            q, k, _, _ = rng.choice(pc)
            okt.setdefault(p, []).append(q)
            kept[p] = kept.get(p, 0) + q * k
    more = rw.topup_counts(src, b, n0, kept, okt, b["topup_cap"])
    kept2 = dict(kept)
    for p, n in more.items():
        for _ in range(n - n0[p]):
            q, k, _, _ = rng.choice(pc)
            kept2[p] = kept2.get(p, 0) + q * k
    n_top = sum(n - n0[p] for p, n in more.items())

    def usd(calls: dict[str, int]) -> float:
        tin = sum(in_tok[p] * n for p, n in calls.items())
        return (tin * w["price_in_per_mtok"] + sum(calls.values()) * out_mean
                * w["price_out_per_mtok"]) / 1e6 * w["batch_discount"]  # fmt: skip

    info = {"reports": len({rw.report_of(p) for p in src}), "pages": len(src),
            "source_chars": sum(len(x) for x in src.values()),
            "page_budget_tokens": sum(rw.page_budget(x, b) for x in src.values()),
            "calls_first_pass": sum(n0.values()), "calls_topup": n_top,
            "pages_topped_up": len(more),
            "usd_first_pass": round(usd(n0), 1),
            "usd_with_topup": round(usd(n0) + usd({p: n - n0[p] for p, n in more.items()}), 1),
            "kept_qwen_first_pass": sum(kept.values()),
            "kept_qwen_with_topup": sum(kept2.values()),
            "opus_in_per_call": round(sum(in_tok[p] * n for p, n in n0.items()) / sum(n0.values())),
            "pilot_out_per_call": round(out_mean), "target": 8_407_621}  # fmt: skip
    print(json.dumps(info, indent=1))
    return info


def writer_opts(a) -> dict:
    return {"key_env": a.key_env, "ledger": FULL / "spend.json", "stop_key": a.stop_key,
            "stop_total": a.stop_total}  # fmt: skip


def per_report(recs: list[dict]) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in recs:
        if r["kept"]:
            out[r["report"]] = out.get(r["report"], 0) + rw.model_tokens(
                r["text"], rw.load_cfg()["budget"]["tokenizer"]
            )
    return out


def progress(c: dict, pages: dict[str, str]) -> dict:
    """Spend per key (ledger) and kept Qwen tokens of the first-pass calls cached so far."""
    from slim.data import numcheck

    t = rw.load_cfg(TECH)
    src = {p: x.split("\n", 1)[-1] for p, x in pages.items()} if t.get("strip_heading") else pages
    wc = c["writers"][WRITER]
    w = rw.BACKENDS[wc["backend"]](WRITER, wc, ROOT / c["out"] / "cache")
    jobs = rw.text_jobs(t, src, c["reports"], c["budget"], {}, c["seed"])
    ends = rw.period_dates()
    done = kept = kept_tok = cut = 0
    for j in jobs:
        r = w.cached(j)
        if not r:
            continue
        done += 1
        if not r.ok:
            cut += 1
            continue
        nums = numcheck.PageNumbers.of(src[j.page_id], ends.get(rw.report_of(j.page_id), ()))
        if not numcheck.check(r.text, nums):
            kept += 1
            kept_tok += rw.model_tokens(r.text, c["budget"]["tokenizer"])
    sp = FULL / "spend.json"
    led = json.loads(sp.read_text("utf-8")) if sp.exists() else {}
    info = {"first_pass_calls": len(jobs), "done": done, "cut_off": cut, "kept": kept,
            "drop_rate": round(1 - kept / max(1, done - cut), 4), "kept_qwen_tokens": kept_tok,
            "spend": {k: round(v["usd"], 2) for k, v in led.items()},
            "spend_total": round(sum(v["usd"] for v in led.values()), 2)}  # fmt: skip
    print(json.dumps(info, indent=1))
    return info


BATCHES = FULL / "batches.json"


def batches() -> list[dict]:
    return json.loads(BATCHES.read_text("utf-8")) if BATCHES.exists() else []


def save_batches(bs: list[dict]) -> None:
    BATCHES.write_text(json.dumps(bs, indent=1), "utf-8")


def todo(c: dict, pages: dict[str, str], w) -> list:
    """First-pass text jobs in order, minus cached ones and ones in a batch in flight."""
    t = rw.load_cfg(TECH)
    src = {p: x.split("\n", 1)[-1] for p, x in pages.items()} if t.get("strip_heading") else pages
    busy = {k for b in batches() if not b["collected"] for k in b["custom_ids"]}
    jobs = rw.text_jobs(t, src, c["reports"], c["budget"], {}, c["seed"])
    m = c["writers"][WRITER]["model"]
    return [j for j in jobs if w.cached(j) is None and j.key(m) not in busy]


def writer(c: dict, key_env: str):
    wc = c["writers"][WRITER]
    w = rw.BACKENDS[wc["backend"]](WRITER, wc, ROOT / c["out"] / "cache")
    w.key_env, w.ledger = key_env, FULL / "spend.json"
    return w


def register(c, pages, a) -> None:
    """Record a batch already sent (by `full`) as the first `--first` jobs of todo()."""
    w = writer(c, a.key_env)
    jobs = todo(c, pages, w)[: a.first]
    m = c["writers"][WRITER]["model"]
    bs = batches()
    assert a.batch_id not in {b["id"] for b in bs}
    bs.append({"id": a.batch_id, "key_env": a.key_env, "collected": False,
               "custom_ids": [j.key(m) for j in jobs]})  # fmt: skip
    save_batches(bs)
    print(f"registered {a.batch_id}: {len(jobs)} calls ({a.key_env})")


def submit(c, pages, a) -> None:
    w = writer(c, a.key_env)
    m = c["writers"][WRITER]["model"]
    for _ in range(a.batches):
        jobs = todo(c, pages, w)[: a.batch_size]
        if not jobs:
            break
        bid = w.submit(jobs)
        if bid is None:
            raise SystemExit(f"{a.key_env}: {w.halt}")
        bs = batches()
        bs.append({"id": bid, "key_env": a.key_env, "collected": False,
                   "custom_ids": [j.key(m) for j in jobs]})  # fmt: skip
        save_batches(bs)


def collect(c, pages) -> None:
    """Wait for every batch in flight; cache each one's results as it ends."""
    import time

    while open_ := [b for b in batches() if not b["collected"]]:
        for b in open_:
            w = writer(c, b["key_env"])
            if not w.ended(b["id"]):
                continue
            res = w.collect(b["id"])
            ids = set(b["custom_ids"])
            for k, r in res.items():
                assert k in ids, f"{k} not in {b['id']}"
                (w.cache / f"{k}.json").write_text(json.dumps(r.__dict__, ensure_ascii=False),
                                                   "utf-8")  # fmt: skip
            bs = batches()
            for x in bs:
                if x["id"] == b["id"]:
                    x["collected"] = True
            save_batches(bs)
            if w.halt:
                print(f"HALT {b['key_env']}: {w.halt}", flush=True)
        if any(not b["collected"] for b in batches()):
            time.sleep(c["writers"][WRITER]["poll_s"])
    progress(c, pages)


def refilter(c: dict, pages: dict[str, str], log: bool) -> None:
    """The cached full run under the number check as it is now (it changed after the run, D83
    update 2026-12-03), then cut to the raw arm's tokens (rw.trim). No API calls. Reads
    opus_full/<technique>/rewrites.jsonl, the first check's output, and leaves it as it is;
    writes opus_full/<technique>_<tag>/{rewrites.jsonl, stats.json, trimmed.jsonl}."""
    import hashlib

    from slim.data import numcheck

    rf = c["full"]["refilter"]
    src, d = FULL / TECH, FULL / f"{TECH}_{rf['tag']}"
    d.mkdir(parents=True, exist_ok=True)
    strip = rw.load_cfg(TECH).get("strip_heading")
    text = {p: (x.split("\n", 1)[-1] if strip else x) for p, x in pages.items()}
    ends = rw.period_dates()
    recs = [json.loads(x) for x in (src / "rewrites.jsonl").open(encoding="utf-8")]
    nums: dict[str, numcheck.PageNumbers] = {}
    for r in recs:
        p = r["page_id"]
        if p not in nums:
            nums[p] = numcheck.PageNumbers.of(text[p], ends.get(rw.report_of(p), ()))
        r["kept_first_check"] = r["kept"]
        r["bad_numbers"] = numcheck.check(r["text"], nums[p])
        r["kept"] = not r["bad_numbers"]
    with (d / "rewrites.jsonl").open("w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    meta = json.loads((src / "meta.json").read_text("utf-8"))
    calls, plan = all_calls(pages, meta["calls_per_page"])
    s = stats(d, pages, calls, plan)
    q = qwen_tokens([r["text"] for r in recs])

    def tokens(keep) -> int:
        return sum(n for n, r in zip(q, recs, strict=True) if keep(r))

    def uncovered(key: str, report: str | None = None) -> int:
        mine = {p for p in pages if report in (None, rw.report_of(p))}
        return len(mine - {r["page_id"] for r in recs if r[key]})

    s["first_check"] = {
        "kept": sum(r["kept_first_check"] for r in recs),
        "drop_rate": sum(not r["kept_first_check"] for r in recs) / len(recs),
        "kept_qwen_tokens": tokens(lambda r: r["kept_first_check"]),
        "pages_without_kept": uncovered("kept_first_check"),
    }
    s["pages"], s["pages_without_kept"] = len(pages), uncovered("kept")
    s["kept_before_dropped_now"] = sum(r["kept_first_check"] and not r["kept"] for r in recs)
    s["per_report"] = {}
    for rep in c["reports"]:
        mine = [r for r in recs if r["report"] == rep]
        if mine:
            s["per_report"][rep] = {
                "rewrites": len(mine),
                "drop_rate": sum(not r["kept"] for r in mine) / len(mine),
                "drop_rate_first_check": sum(not r["kept_first_check"] for r in mine) / len(mine),
                "kept_qwen_tokens": tokens(lambda r, rep=rep: r["kept"] and r["report"] == rep),
                "pages": sum(rw.report_of(p) == rep for p in pages),
                "pages_without_kept": uncovered("kept", rep),
            }
    s["target_qwen_tokens"] = rf["target_tokens"]
    code = Path(numcheck.__file__).read_bytes().replace(b"\r\n", b"\n")
    s["numcheck_sha256"] = hashlib.sha256(code).hexdigest()

    idx = rw.trim(recs, q, rf["target_tokens"], rf["seed"])
    rows = sorted(idx, key=lambda i: (list(c["reports"]).index(recs[i]["report"]),
                                      rw.page_no(recs[i]["page_id"]), recs[i]["i"]))  # fmt: skip
    with (d / "trimmed.jsonl").open("w", encoding="utf-8") as f:
        for i in rows:
            r = recs[i]
            row = {"doc": r["report"], "page": rw.page_no(r["page_id"]), "style": r["style"],
                   "i": r["i"], "tokens": q[i], "text": r["text"]}  # fmt: skip
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    n_pages = len({recs[i]["page_id"] for i in idx})
    styles = sorted({r["style"] for r in recs})
    s["trim"] = {
        "seed": rf["seed"],
        "rewrites": len(idx),
        "qwen_tokens": sum(q[i] for i in idx),
        "pages": n_pages,
        "second_or_later_rewrites": len(idx) - n_pages,
        "dropped_by_first_check": sum(not recs[i]["kept_first_check"] for i in idx),
        "tokens_dropped_by_first_check": sum(q[i] for i in idx if not recs[i]["kept_first_check"]),
        "rewrites_per_style": {k: sum(recs[i]["style"] == k for i in idx) for k in styles},
        "tokens_per_style": {k: sum(q[i] for i in idx if recs[i]["style"] == k) for k in styles},
        "tokens_per_report": {
            rep: sum(q[i] for i in idx if recs[i]["report"] == rep) for rep in s["per_report"]
        },
    }
    led = json.loads((FULL / "spend.json").read_text("utf-8"))
    s["usd_ledger"] = sum(v["usd"] for v in led.values())
    (d / "stats.json").write_text(json.dumps(s, indent=1, ensure_ascii=False), "utf-8")
    print(json.dumps({k: v for k, v in s.items() if k != "per_report"}, indent=1))
    if log:
        flat = {k: v for k, v in s.items() if not isinstance(v, dict)}
        flat |= {f"first_check/{k}": v for k, v in s["first_check"].items()}
        flat |= {f"trim/{k}": v for k, v in s["trim"].items() if not isinstance(v, dict)}
        for k in styles:
            flat[f"trim/rewrites_style_{k}"] = s["trim"]["rewrites_per_style"][k]
            flat[f"trim/tokens_style_{k}"] = s["trim"]["tokens_per_style"][k]
        for rep, v in s["per_report"].items():
            flat[f"kept_tokens/{rep}"] = v["kept_qwen_tokens"]
            flat[f"drop_rate/{rep}"] = v["drop_rate"]
            flat[f"trim_tokens/{rep}"] = s["trim"]["tokens_per_report"][rep]
        extra = {"reports": sorted(c["reports"]), "pages": len(pages), "refilter": rf,
                 "corpus": c["full"]["corpus"]}  # fmt: skip
        log_wandb(f"{WRITER}-paraphrase-full-{rf['tag']}", extra, flat, "opus-full")


def full(a) -> None:
    c = full_cfg()
    pages = full_pages(c)
    patch_cfg(c)
    if a.cmd == "refilter":
        refilter(c, pages, a.wandb)
        return
    if a.cmd in ("submit", "register", "collect"):
        {"submit": submit, "register": register}.get(a.cmd, lambda c, p, a: collect(c, p))(
            c, pages, a
        )
        return
    if a.cmd == "full" and not a.dry_run and any(not b["collected"] for b in batches()):
        raise SystemExit("batches in flight (opus_full/batches.json): run `collect` first")
    if a.dry_run:
        dry_run(c, pages)
        return
    if a.cmd == "progress":
        progress(c, pages)
        return
    d = FULL / TECH
    meta = rw.run(TECH, WRITER, pages=pages, out_dir=d, writer_opts=writer_opts(a))
    calls, plan = all_calls(pages, meta["calls_per_page"])
    s = stats(d, pages, calls, plan)
    recs = [json.loads(x) for x in (d / "rewrites.jsonl").open(encoding="utf-8")]
    s["kept_qwen_tokens_per_report"] = per_report(recs)
    s["target_qwen_tokens"] = 8_407_621
    led = json.loads((FULL / "spend.json").read_text("utf-8"))
    s["spend_per_key"] = {k: round(v["usd"], 2) for k, v in led.items()}
    s["usd_ledger"] = sum(v["usd"] for v in led.values())
    s["pages_topped_up"] = sum(n > rw.n_calls(pages[p], c["budget"])
                               for p, n in meta["calls_per_page"].items())  # fmt: skip
    (d / "stats.json").write_text(json.dumps(s, indent=1, ensure_ascii=False), "utf-8")
    print(json.dumps(s, indent=1, ensure_ascii=False))
    blind(d, pages)
    if a.wandb:
        flat = {**s, **{f"kept_tokens/{k}": v for k, v in s["kept_qwen_tokens_per_report"].items()},
                **{f"usd/{k}": v for k, v in s["spend_per_key"].items()}}  # fmt: skip
        extra = {"reports": sorted(c["reports"]), "pages": len(pages),
                 "corpus": c["full"]["corpus"]}  # fmt: skip
        log_wandb(f"{WRITER}-paraphrase-full", extra, flat, "opus-full")


def blind(d: Path, pages: dict[str, str], n: int = 20) -> None:
    """20 pages, one kept rewrite each (styles in turn), Phoenix dev and 2023-24 pages only
    (no sealed report), bake-off pages left out, seeded: for a later blind quality read."""
    import random

    dev = set(rw.load_cfg()["full"]["blind_reports"])
    bake = set(json.loads((BAKEOFF / "pages.json").read_text("utf-8")))
    recs = [json.loads(x) for x in (d / "rewrites.jsonl").open(encoding="utf-8")]
    by_page: dict[str, list[dict]] = {}
    for r in recs:
        if r["kept"] and r["report"] in dev and r["page_id"] not in bake:
            by_page.setdefault(r["page_id"], []).append(r)
    rng = random.Random(20261203)
    ids = rng.sample(sorted(by_page), min(n, len(by_page)))
    with (OUT / f"{WRITER}_full_blind.jsonl").open("w", encoding="utf-8") as f:
        for i, p in enumerate(ids):
            opts = by_page[p]
            r = next((x for x in opts if x["style"] == i % 4), rng.choice(opts))
            f.write(json.dumps({"n": i, "page_id": p, "page": pages[p].split("\n", 1)[-1],
                                "text": r["text"], "style": r["style"]},
                               ensure_ascii=False) + "\n")  # fmt: skip


def main() -> None:
    global WRITER, TECH
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "cmd",
        choices=["pilot", "baseline", "full", "progress", "submit", "register", "collect",
                 "refilter"],
    )  # fmt: skip
    ap.add_argument("--batches", type=int, default=1, help="submit: how many batches")
    ap.add_argument("--batch-size", type=int, default=1000)
    ap.add_argument("--batch-id", help="register: a batch already sent")
    ap.add_argument("--first", type=int, default=1000, help="register: its size")
    ap.add_argument("--dry-run", action="store_true", help="full: calls, $ and tokens, no calls")
    ap.add_argument("--key-env", default="ANTHROPIC_API_KEY", help="env var with the API key")
    ap.add_argument("--stop-key", type=float, help="full: stop once this key's spend nears $")
    ap.add_argument("--stop-total", type=float, help="full: stop once all keys' spend nears $")
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--writer", default="opus", help="a writers entry in configs/rewrite/run.yaml")
    ap.add_argument("--technique", default=TECH, choices=rw.load_cfg()["techniques"])
    ap.add_argument("--group", help="W&B group (default <writer>-paraphrase)")
    a = ap.parse_args()
    WRITER, TECH = a.writer, a.technique
    if a.cmd == "pilot":
        pilot(a.wandb, a.group)
    elif a.cmd in ("full", "progress", "submit", "register", "collect", "refilter"):
        full(a)
    else:
        baseline(a.wandb)


if __name__ == "__main__":
    main()
