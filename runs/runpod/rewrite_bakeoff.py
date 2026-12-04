# Writer bake-off for the synthetic CPT rewrites (D79, D83; Q20): which model writes them.
# 50 pages drawn with a fixed seed from the pages slim.data.rewrite takes as input (Phoenix's
# dev reports, served_pages), never a test or sealed report. Every writer runs every technique
# with the same prompts and token budget; top-up is off so each writer gets the same calls.
#
#   python runs/runpod/rewrite_bakeoff.py sample                 # local: draw the 50 pages
#   python runs/runpod/rewrite_bakeoff.py run --writer qwen27    # pod (vLLM) or local (opus)
#   python runs/runpod/rewrite_bakeoff.py probe --writer qwen27  # pod: output tok/s at batch
#   python runs/runpod/rewrite_bakeoff.py score [--wandb]        # local: table, W&B, blind file
#
# Output: data/processed/rewrite/bakeoff/<writer>/<technique>/{rewrites,steps}.jsonl, meta.json
import argparse
import hashlib
import json
import os
import random
import re
import string
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from slim.data import rewrite as rw  # noqa: E402

OUT = ROOT / "data/processed/rewrite/bakeoff"
SEED, N_PAGES = 20261202, 50
TECHS = ["active_reading", "entigraph", "paraphrase_qa"]
VLLM_BASE = {
    "backend": "vllm_offline",
    "engine": {"tensor_parallel_size": 1, "dtype": "bfloat16", "max_model_len": 10240,
               "gpu_memory_utilization": 0.92, "max_num_seqs": 256,
               "language_model_only": True, "seed": 0},
    "sampling": {"temperature": 0.7, "top_p": 0.8, "top_k": 20},  # Qwen3.5 non-thinking
    "chat_template_kwargs": {"enable_thinking": False},
    "chunk": 512, "gpu_usd_per_hr": 0.0, "budget_usd": 0,
}  # fmt: skip
WRITERS = {
    "qwen27": VLLM_BASE | {"model": "Qwen/Qwen3.5-27B"},
    "qwen9": VLLM_BASE | {"model": "Qwen/Qwen3.5-9B"},
}


_load = rw.load_cfg


def cfg() -> dict:
    c = _load()
    c["writers"] |= WRITERS
    c["writers"]["opus"] = c["writers"]["opus"] | {"budget_usd": 12}  # upper-bound guard only;
    # the $5 cap is enforced on actual usage in run_opus
    c["budget"]["topup_rounds"] = 0
    c["out"] = str(OUT.relative_to(ROOT))
    return c


def patch_cfg() -> None:
    c = cfg()
    rw.load_cfg = lambda name="run": c if name == "run" else _load(name)


def sample() -> None:
    pages = rw.served_pages(rw.load_cfg())
    ids = sorted(random.Random(SEED).sample(sorted(pages), N_PAGES))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "pages.json").write_text(
        json.dumps({p: pages[p] for p in ids}, ensure_ascii=False), "utf-8"
    )
    info = {"seed": SEED, "n": N_PAGES, "population": len(pages), "page_ids": ids,
            "reports": sorted(rw.load_cfg()["reports"])}  # fmt: skip
    (OUT / "sample.json").write_text(json.dumps(info, indent=1), "utf-8")
    print(json.dumps({k: v for k, v in info.items() if k != "page_ids"}), ids[:5], "...")


def pages() -> dict[str, str]:
    return json.loads((OUT / "pages.json").read_text("utf-8"))


def spent(writer: str) -> dict:
    """Tokens and USD so far for a writer, from its output files."""
    w = cfg()["writers"][writer]
    tin = tout = 0
    for t in TECHS:
        d = OUT / writer / t
        for f in ("rewrites.jsonl", "steps.jsonl"):
            if (d / f).exists():
                for line in (d / f).open(encoding="utf-8"):
                    r = json.loads(line)
                    r = (r.get("result") or {}) if f == "steps.jsonl" else r
                    tin, tout = tin + r.get("tokens_in", 0), tout + r.get("tokens_out", 0)
    usd = 0.0
    if w["backend"] == "anthropic_batch":
        usd = (tin * w["price_in_per_mtok"] + tout * w["price_out_per_mtok"]) / 1e6
        usd *= w["batch_discount"]
    return {"tokens_in": tin, "tokens_out": tout, "usd": usd}


def run(writer: str, cap_usd: float) -> None:
    patch_cfg()
    p = pages()
    calls = 0
    order = ["paraphrase_qa", "active_reading", "entigraph"]  # cheapest first: sets the rate
    for i, t in enumerate(order):
        n_next = sum(rw.n_calls(x, rw.load_cfg()["budget"]) for x in p.values())
        n_next += len(p) if t != "paraphrase_qa" else 0  # plan calls
        if writer == "opus" and i:  # project the next technique from actual usage so far
            s = spent(writer)
            proj = s["usd"] + s["usd"] / calls * n_next * 1.2
            print(f"opus spent ${s['usd']:.2f}; with {t}: ~${proj:.2f}", flush=True)
            if proj > cap_usd:
                print(f"STOP: {t} would pass the ${cap_usd} cap", flush=True)
                return
        calls += n_next
        t0 = time.time()
        meta = rw.run(t, writer, pages=p, out_dir=OUT / writer / t)
        meta["wall_total_s"] = round(time.time() - t0, 1)
        (OUT / writer / t / "meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=1), "utf-8"
        )
    print(writer, json.dumps(spent(writer)), flush=True)


def probe(writer: str, n: int) -> None:
    """Output tok/s with n requests in flight: the regime of the full run (chunks of 512)."""
    from vllm import LLM, SamplingParams

    c = cfg()["writers"][writer]
    tech = rw.load_cfg("paraphrase_qa")
    reps = rw.load_cfg()["reports"]
    p = list(pages().items())
    msgs = []
    for i in range(n):
        pid, text = p[i % len(p)]
        style = tech["styles"][i % len(tech["styles"])]
        user = tech["user"].format(report=reps[rw.report_of(pid)], page=text, style=style)
        msgs.append([{"role": "system", "content": tech["system"]},
                     {"role": "user", "content": user}])  # fmt: skip
    llm = rw.VLLMOffline.llm or LLM(model=c["model"], **c["engine"])
    sp = SamplingParams(max_tokens=1200, seed=1, **c["sampling"])
    t0 = time.time()
    outs = llm.chat(msgs, sp, use_tqdm=False, chat_template_kwargs=c["chat_template_kwargs"])
    wall = time.time() - t0
    tout = sum(len(o.outputs[0].token_ids) for o in outs)
    tin = sum(len(o.prompt_token_ids) for o in outs)
    res = {"writer": writer, "model": c["model"], "requests": n, "wall_s": round(wall, 1),
           "tokens_in": tin, "tokens_out": tout, "out_tok_s": round(tout / wall, 1),
           "gpu": subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                 capture_output=True, text=True).stdout.strip()}  # fmt: skip
    (OUT / writer).mkdir(parents=True, exist_ok=True)
    (OUT / writer / "probe.json").write_text(json.dumps(res, indent=1))
    print("PROBE", json.dumps(res), flush=True)


def enum_only(bad: list[str]) -> bool:
    """A drop whose flagged numbers are all bare integers <= 20 (list/question numbering)."""
    return bool(bad) and all(b.strip().isdigit() and int(b) <= 20 for b in bad)


def score(
    writers: list[str], pod_usd_hr: float, log: bool, blind_tech: str, rescore: str = ""
) -> None:
    """rescore: re-run the number check on the saved texts (current numcheck), not the
    verdicts stored at generation time."""
    from slim.data import numcheck
    from slim.eval.rewrite_metrics import coverage, number_match

    c, p = cfg(), pages()
    ends = rw.period_dates()
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                         cwd=ROOT).stdout.strip()  # fmt: skip
    dirty = bool(
        subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True, cwd=ROOT
        ).stdout.strip()
    )
    rows = {}
    for w in writers:
        wc = c["writers"][w]
        probe_f = OUT / w / "probe.json"
        pr = json.loads(probe_f.read_text()) if probe_f.exists() else None
        log_f, load_s = OUT / f"{w}.log", 0.0
        if log_f.exists():  # vLLM: "Model loading took X GiB memory and Y seconds",
            txt = log_f.read_text("utf-8", errors="replace")  # "init engine (...) took Z s"
            load_s = sum(map(float, re.findall(r"memory and ([\d.]+) seconds", txt)))
            load_s += sum(map(float, re.findall(r"init engine .*? took ([\d.]+) s", txt)))
        for t in TECHS:
            d = OUT / w / t
            if not (d / "rewrites.jsonl").exists():
                continue
            recs = [json.loads(x) for x in (d / "rewrites.jsonl").open(encoding="utf-8")]
            if rescore:
                for r in recs:
                    end = ends.get(rw.report_of(r["page_id"]), ())
                    r["bad_numbers"] = numcheck.check(r["text"], p[r["page_id"]], end)
                    r["kept"] = not r["bad_numbers"]
            steps = [json.loads(x) for x in (d / "steps.jsonl").open(encoding="utf-8")]
            meta = json.loads((d / "meta.json").read_text("utf-8"))
            sres = [s["result"] or {} for s in steps]
            tin = sum(r["tokens_in"] for r in recs) + sum(s.get("tokens_in", 0) for s in sres)
            tout = sum(r["tokens_out"] for r in recs) + sum(s.get("tokens_out", 0) for s in sres)
            if wc["backend"] == "anthropic_batch":
                usd = (tin * wc["price_in_per_mtok"] + tout * wc["price_out_per_mtok"]) / 1e6
                usd *= wc["batch_discount"]
            else:  # generation wall clock at the pod's rate; the engine is built (download,
                # load, compile) inside the first technique's first call: that is taken out
                gen_s = meta["wall_s"] - (load_s if t == "paraphrase_qa" else 0)
                meta["wall_s"] = round(gen_s, 1)
                usd = gen_s / 3600 * pod_usd_hr
            nm = number_match(recs, p)
            dropped = [r for r in recs if not r["kept"]]
            kept = {}
            for r in recs:
                if r["kept"]:
                    kept.setdefault(r["page_id"], []).append(r["text"])
            hits = facts = 0
            for pid in p:
                h, n = coverage(p[pid], kept.get(pid, []))
                hits, facts = hits + h, facts + n
            row = nm | {
                "failed_calls": meta["failed_calls"], "text_calls": meta["text_calls"],
                "plan_ok": meta["plan_ok"], "plan_calls": meta["plan_calls"],
                "mean_chars": sum(len(r["text"]) for r in recs) / max(1, len(recs)),
                "mean_tokens_out": sum(r["tokens_out"] for r in recs) / max(1, len(recs)),
                "drops_enum_only": sum(enum_only(r["bad_numbers"]) for r in dropped),
                "coverage": hits / facts if facts else None,
                "tokens_in": tin, "tokens_out": tout, "usd": usd, "wall_s": meta["wall_s"],
            }  # fmt: skip
            row["qualifies"] = bool(
                row["number_match"] is not None and row["number_match"] >= 0.95
                and row["drop_rate"] is not None and row["drop_rate"] <= 0.20
            )  # fmt: skip
            if pr:
                row["probe_out_tok_s"] = pr["out_tok_s"]
            rows[f"{w}/{t}"] = row
            print(f"{w:7s} {t:15s} match {row['number_match']:.3f} drop {row['drop_rate']:.3f} "
                  f"({row['kept']}/{row['rewrites']}, enum-only drops {row['drops_enum_only']}) "
                  f"len {row['mean_chars']:.0f} ch, in {tin} out {tout}, ${usd:.3f}, "
                  f"qualifies {row['qualifies']}")  # fmt: skip
            if log:
                import wandb
                from slim.eval.track import ENTITY, run_id

                tag = f"-{rescore}" if rescore else ""
                rid = run_id("bakeoff" + tag, w, t, sha)
                run = wandb.init(entity=ENTITY, project="makor-rewrite", id=rid,
                                 name=f"bakeoff-{t}-{w}{tag}", group="writer-bakeoff",
                                 tags=[rescore] if rescore else [],
                                 job_type="rewrite-bakeoff", resume="allow",
                                 config={"writer": w, "model": wc["model"], "technique": t,
                                         "seed": SEED, "n_pages": N_PAGES, "commit": sha,
                                         "commit_dirty": dirty, "rescore": rescore,
                                         "page_ids": sorted(p),
                                         "budget": c["budget"], "writer_cfg": wc,
                                         "pod_usd_hr": pod_usd_hr * ("gpu_usd_per_hr" in wc),
                                         "technique_config": meta["technique_config"]})  # fmt: skip
                run.summary.update(row)
                print("  wandb", run.url, flush=True)
                row["wandb"] = run.id
                run.finish()
    (OUT / f"scores{'_' + rescore if rescore else ''}.json").write_text(
        json.dumps(rows, indent=1), "utf-8"
    )
    blind(writers, blind_tech)


def blind(writers: list[str], tech: str, n: int = 10) -> None:
    """10 pages x each writer, first call (style 0), letters shuffled per page; key apart."""
    by = {}
    for w in writers:
        f = OUT / w / tech / "rewrites.jsonl"
        for line in f.open(encoding="utf-8"):
            r = json.loads(line)
            if r.get("i", 0) == 0:
                by.setdefault(r["page_id"], {})[w] = r
    full = sorted(pid for pid, d in by.items() if len(d) == len(writers))
    rng = random.Random(SEED + 1)
    pick = sorted(rng.sample(full, min(n, len(full))))
    p, out, key = pages(), [], {}
    for pid in pick:
        ws = writers[:]
        rng.shuffle(ws)
        key[pid] = {}
        for letter, w in zip(string.ascii_uppercase, ws, strict=False):
            out.append({"page_id": pid, "letter": letter, "technique": tech,
                        "page": p[pid], "text": by[pid][w]["text"]})  # fmt: skip
            key[pid][letter] = {"writer": w, "kept": by[pid][w]["kept"]}
    d = OUT / "blind"
    d.mkdir(exist_ok=True)
    with (d / f"{tech}_blind.jsonl").open("w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (d / f"{tech}_key.json").write_text(json.dumps(key, indent=1), "utf-8")
    print("blind:", d / f"{tech}_blind.jsonl", len(out), "texts; key:", d / f"{tech}_key.json")


CORRUPTIONS = ["digit", "scale", "swap", "sign", "year", "insert"]


def wilson(k: int, n: int) -> tuple[float, float]:
    if not n:
        return (0.0, 0.0)
    z, ph = 1.96, k / n
    c = (ph + z * z / (2 * n)) / (1 + z * z / n)
    h = z * ((ph * (1 - ph) + z * z / (4 * n)) / n) ** 0.5 / (1 + z * z / n)
    return (max(0.0, c - h), min(1.0, c + h))


def _fmt(v: float, like: str) -> str:
    dec = len(like.split(".")[1]) if "." in like else 0
    return f"{v:,.{dec}f}" if "," in like or v >= 10_000 else f"{v:.{dec}f}"


def _values(t: str) -> list[tuple[int, int, str, object]]:
    """(start, end, token, Num) of the values the check reads in t, outside dates and years."""
    from slim.data import numcheck as nc

    dates = [m.span() for rx in (nc._DATE_HE, nc._DATE_NUM) for m in rx.finditer(t)]
    out = []
    for m in nc._NUM.finditer(t):
        a, b = m.span()
        if any(x < b and a < y for x, y in dates):
            continue
        if len(m[0]) == 4 and m[0].isdigit() and 1990 <= int(m[0]) <= 2100:
            continue
        got = [n for n in nc.extract(t[max(0, a - 40) : b + 15])
               if n.raw.startswith(m[0]) and not n.date]  # fmt: skip
        if got:
            out.append((a, b, m[0], got[-1]))
    return out


def corrupt(kind: str, t: str, pg, rng: random.Random) -> str | None:
    """One realistic corruption of a rewrite's numbers, or None if this text has no target."""
    from slim.data import numcheck as nc

    nums = _values(t)
    page_vals = sorted({v for v, _, _ in pg.values if v >= 10})

    def sub(a: int, b: int, x: str) -> str:
        return t[:a] + x + t[b:]

    if kind == "digit" and nums:
        a, b, tok, _ = rng.choice(nums)
        idx = [i for i, ch in enumerate(tok) if ch.isdigit() and not (i == 0 and len(tok) > 1)]
        i = rng.choice(idx)
        d = rng.choice([x for x in "0123456789" if x != tok[i]])
        return sub(a, b, tok[:i] + d + tok[i + 1 :])
    if kind == "scale" and nums:
        a, b, tok, n = rng.choice(nums)
        v = n.value * 10 if rng.random() < 0.5 else n.value / 1000
        out = (
            _fmt(v, tok)
            if v * 10 ** (len(tok.split(".")[1]) if "." in tok else 0) % 1 == 0
            else f"{v:.6g}"
        )
        return sub(a, b, out)
    if kind == "swap" and nums and len(page_vals) > 1:
        a, b, tok, n = rng.choice(nums)
        v = rng.choice([v for v in page_vals if v != n.value])
        return sub(a, b, _fmt(v, tok) if v == int(v) else f"{v:g}")
    if kind == "sign":
        cand = [(a, b) for a, b, tok, n in nums if not n.loose and n.sign >= 0
                and t[max(0, a - 1) : a] not in ("(", "-", "−")]  # fmt: skip
        if cand:
            a, _ = rng.choice(cand)
            return t[:a] + "-" + t[a:]
        return None
    if kind == "year":  # only shifts to a date / year the page and the allowed set lack
        opts = []
        for he, rx in ((True, nc._DATE_HE), (False, nc._DATE_NUM)):
            for m in rx.finditer(t):
                d = int(m[1])
                mon = nc.MONTHS[m[2]] if he else int(m[3])
                yr = m[m.lastindex]
                ys, ye = m.span(m.lastindex)
                for dy in (-1, 1):
                    new = str(int(yr) + dy).zfill(len(yr))[-len(yr) :]
                    if (nc._year(new), mon, d) not in pg.dates:
                        opts.append(t[:ys] + new + t[ye:])
                        break
        vals = {v for v, _, _ in pg.values}
        for m in re.finditer(r"(?<![\d.,/])(19\d\d|20\d\d)(?![\d/]|\.\d)", t):
            for dy in (-1, 1):
                y2 = int(m[0]) + dy
                if y2 not in pg.years and y2 not in vals:
                    opts.append(sub(m.start(), m.end(), str(y2)))
                    break
        return rng.choice(opts) if opts else None
    if kind == "insert" and page_vals:
        on_page = {x for x, _, _ in pg.values}
        for _ in range(20):
            w = round(rng.choice(page_vals) * rng.uniform(0.5, 1.5))
            if w > 20 and w not in on_page:
                return t.rstrip() + f"\nבנוסף, סכום של {w:,} נרשם בתקופה.\n"
    return None


def plant(writers: list[str], seed: int, log: bool, tag: str = "") -> None:
    """Planted-error test of the number check: every kept rewrite gets one corrupted copy
    per corruption type; a copy is caught when the check flags any number. A 'year' copy is
    only made where the shifted date or year is not allowed, so its catch rate is a parser test.
    `tag` (--rescore) names a re-run after the check changed: its own plant_<tag>.json and W&B
    run, so the earlier record stays (numcheck2 = the 2026-12-03 check, D83)."""
    from slim.data import numcheck as nc

    p, ends = pages(), rw.period_dates()
    rng = random.Random(seed)
    res: dict[tuple[str, str], list[int]] = {}
    clean = clean_ok = 0
    for w in writers:
        for t in TECHS:
            f = OUT / w / t / "rewrites.jsonl"
            if not f.exists():
                continue
            for line in f.open(encoding="utf-8"):
                r = json.loads(line)
                allowed = ends.get(rw.report_of(r["page_id"]), ())
                pg = nc.PageNumbers.of(p[r["page_id"]], allowed)
                if nc.check(r["text"], pg):
                    continue  # dropped by the frozen check: not a clean rewrite
                text = nc.normalize(r["text"])
                clean += 1
                clean_ok += not nc.check(text, pg)
                for k in CORRUPTIONS:
                    c = corrupt(k, text, pg, rng)
                    if c is not None:
                        res.setdefault((w, k), []).append(int(bool(nc.check(c, pg))))
    rows = []
    for k in CORRUPTIONS:
        for w in [*writers, "all"]:
            xs = [x for (ww, kk), v in res.items() if kk == k and w in (ww, "all") for x in v]
            lo, hi = wilson(sum(xs), len(xs))
            rows.append({"corruption": k, "writer": w, "n": len(xs), "caught": sum(xs),
                         "rate": sum(xs) / len(xs) if xs else None,
                         "ci_lo": lo, "ci_hi": hi})  # fmt: skip
    for r in rows:
        if r["n"]:
            print(f"{r['corruption']:7s} {r['writer']:7s} {r['caught']:4d}/{r['n']:<4d} "
                  f"{r['rate']:.3f} ({r['ci_lo']:.3f} - {r['ci_hi']:.3f})")  # fmt: skip
    print(f"clean kept rewrites still passing: {clean_ok}/{clean}")
    out = {"seed": seed, "clean": clean, "clean_ok": clean_ok, "rows": rows}
    (OUT / f"plant{'_' + tag if tag else ''}.json").write_text(json.dumps(out, indent=1), "utf-8")
    if log:
        import wandb
        from slim.eval.track import ENTITY, run_id

        sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                             cwd=ROOT).stdout.strip()  # fmt: skip
        rid = run_id("plant", sha, str(seed), *([tag] if tag else []))
        # the check's own hash (line endings normalised): the commit may not hold it yet
        src = Path(nc.__file__).read_bytes().replace(b"\r\n", b"\n")
        run = wandb.init(entity=ENTITY, project="makor-rewrite", id=rid,
                         name="bakeoff-planted-errors" + (f"-{tag}" if tag else ""),
                         group="writer-bakeoff", job_type="numcheck-plant",
                         tags=[tag or "rescore4", "plant"], resume="allow",
                         config={"seed": seed, "commit": sha, "writers": writers, "tag": tag,
                                 "numcheck_sha256": hashlib.sha256(src).hexdigest(),
                                 "corruptions": CORRUPTIONS, "n_pages": N_PAGES})  # fmt: skip
        summ = {"clean": clean, "clean_ok": clean_ok}
        for r in rows:
            if r["n"]:
                summ[f"catch/{r['corruption']}/{r['writer']}"] = r["rate"]
                summ[f"n/{r['corruption']}/{r['writer']}"] = r["n"]
        run.summary.update(summ)
        cols = list(rows[0])
        run.log(
            {"catch_rates": wandb.Table(columns=cols, data=[[r[c] for c in cols] for r in rows])}
        )
        print("wandb", run.id)
        run.finish()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sample", "run", "probe", "runprobe", "score", "plant"])
    ap.add_argument("--writers", default="qwen27,qwen9,opus")
    ap.add_argument("--pod-usd-hr", type=float, default=0.0)
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--blind-tech", default="paraphrase_qa")
    ap.add_argument("--rescore", default="", help="tag: re-run the number check (rescore2)")
    ap.add_argument("--writer")
    ap.add_argument("--cap-usd", type=float, default=5.0)
    ap.add_argument("--n", type=int, default=256)
    a = ap.parse_args()
    env = ROOT / ".env"
    for line in env.read_text("utf-8").splitlines() if env.exists() else []:
        k, sep, v = line.partition("=")
        if sep and k.strip() and v.strip() and not k.startswith("#"):
            os.environ.setdefault(k.strip(), v.strip().strip('"'))
    if a.cmd == "sample":
        sample()
    if a.cmd in ("run", "runprobe"):
        run(a.writer, a.cap_usd)
    if a.cmd in ("probe", "runprobe"):
        probe(a.writer, a.n)
    if a.cmd == "score":
        score(a.writers.split(","), a.pod_usd_hr, a.wandb, a.blind_tech, a.rescore)
    if a.cmd == "plant":
        plant(a.writers.split(","), SEED, a.wandb, a.rescore)


if __name__ == "__main__":
    main()
