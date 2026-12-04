"""GEPA-style prompt search for the three rewrite techniques (D79, D83 point 4; Q20).

"GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning" (arXiv 2507.19457):
a writer runs candidate prompts on a small fixed slice, code scores each with feedback, a
stronger model (here Opus, by hand in the session) reads the failures and writes revised
prompts, and the best candidates are kept on a Pareto front. Here the writer is Qwen3.5-27B on
Kaggle (runs/kaggle/rewrite-qwen) and the slice is `slice.n` Phoenix dev pages, seed-fixed.

Scored only on the rewrites themselves, against their own page (no question, answer or recall
item is ever read here; the closed-book recall items are the pick metric, not a tuning signal):
- pass_rate: share of rewrites with every number on the page (strict numcheck), = 1 - drop;
- number_match: share of all rewrite numbers found on the page;
- coverage: share of the page's facts (numbers) that some kept rewrite states;
- length: kept output tokens / the page's token budget (raw-matched, run.yaml `budget`);
- plan_ok: share of pages whose step-1 plan (entities, strategies) parsed.

Layout: data/processed/rewrite/gepa/slice.json, round_<k>/candidates/<technique>__<variant>.yaml
(the prompts), round_<k>/out/... (kernel output), round_<k>/scores.json and
round_<k>/feedback/<technique>__<variant>.md (failures for the reflection step), best.json.

    uv run python -m slim.data.rewrite_gepa pack <k>          # dataset dir for the kernel
    uv run python -m slim.data.rewrite_gepa ingest <k> <kernel output dir> [--wandb]
    uv run python -m slim.data.rewrite_gepa pack-final        # all pages, best prompts
    uv run python -m slim.data.rewrite_gepa ingest-final <kernel output dir> [--wandb]
"""

import argparse
import hashlib
import json
import random
import shutil
from pathlib import Path

import yaml

from slim.data import numcheck
from slim.data.rewrite import ROOT, load_cfg, page_budget, report_of, served_pages

GEPA = ROOT / "data" / "processed" / "rewrite" / "gepa"
PACK = ROOT / "data" / "processed" / "rewrite" / "kaggle_input"
WRITER = "qwen_kaggle"
SLICE = {"n": 30, "seed": 0}
GATE = {"number_match": 0.95, "drop_rate": 0.20}  # the locked pick rule's gate (D83, 2026-12-02)

# ---------------------------------------------------------------- pure functions


def slice_ids(pages: dict[str, str], n: int, seed: int) -> list[str]:
    """n pages, as even across the reports as n allows, seeded; sorted."""
    by_rep: dict[str, list[str]] = {}
    for pid in sorted(pages):
        by_rep.setdefault(report_of(pid), []).append(pid)
    rng = random.Random(seed)
    reps = sorted(by_rep)
    out = []
    for i, rep in enumerate(reps):
        k = n // len(reps) + (i < n % len(reps))
        out += rng.sample(by_rep[rep], min(k, len(by_rep[rep])))
    return sorted(out)


def scores(recs: list[dict], steps: list[dict], pages: dict[str, str], b: dict) -> dict:
    """Round metrics for one candidate on its pages (see module doc)."""
    from slim.eval.rewrite_metrics import coverage

    nums = found = 0
    for r in recs:
        n = len(numcheck.extract(r["text"]))
        nums, found = nums + n, found + n - len(r["bad_numbers"])
    kept = [r for r in recs if r["kept"]]
    hit = facts = 0
    for pid, text in pages.items():
        h, f = coverage(text, [r["text"] for r in kept if r["page_id"] == pid])
        hit, facts = hit + h, facts + f
    budget = sum(page_budget(t, b) for t in pages.values())
    plans = [s for s in steps if s.get("result") is not None]
    return {
        "rewrites": len(recs),
        "kept": len(kept),
        "pass_rate": len(kept) / len(recs) if recs else 0.0,
        "drop_rate": 1 - len(kept) / len(recs) if recs else 1.0,
        "number_match": found / nums if nums else 1.0,
        "coverage": hit / facts if facts else 0.0,
        "length": sum(r["tokens_out"] for r in kept) / budget if budget else 0.0,
        "tokens_out": sum(r["tokens_out"] for r in recs),
        "kept_tokens": sum(r["tokens_out"] for r in kept),
        "plan_ok": (sum(1 for s in plans if s.get("plan")) / len(plans)) if plans else None,
    }


def qualifies(s: dict) -> bool:
    return s["number_match"] >= GATE["number_match"] and s["drop_rate"] <= GATE["drop_rate"]


OBJ = ("pass_rate", "number_match", "coverage")


def pareto(cands: dict[str, dict]) -> list[str]:
    """Names of the candidates no other candidate beats on every objective in OBJ."""

    def dominates(a: dict, b: dict) -> bool:
        return all(a[k] >= b[k] for k in OBJ) and any(a[k] > b[k] for k in OBJ)

    return sorted(n for n, s in cands.items() if not any(dominates(t, s) for t in cands.values()))


def best(cands: dict[str, dict]) -> str:
    """On the Pareto front: among candidates that pass the gate, the highest coverage (the
    proxy for facts carried into memory); if none pass, the highest pass rate. Ties: shorter
    name (earlier variant) first, so the pick is deterministic."""
    front = pareto(cands)
    ok = [n for n in front if qualifies(cands[n])]
    key = "coverage" if ok else "pass_rate"
    pool = ok or front
    return sorted(pool, key=lambda n: (-cands[n][key], -cands[n]["pass_rate"], len(n), n))[0]


def failures(recs: list[dict], pages: dict[str, str], k: int = 12, ctx: int = 60) -> list[dict]:
    """Up to k dropped rewrites' bad numbers, each with its context in the rewrite and the
    page lines that hold the same digits (so the reflection step sees why it failed)."""
    out = []
    for r in [r for r in recs if not r["kept"]][:k]:
        t = numcheck.normalize(r["text"])
        for raw in r["bad_numbers"][:3]:
            i = t.find(numcheck.normalize(raw))
            digits = "".join(c for c in raw if c.isdigit())[:6]
            lines = [
                ln.strip()[:160]
                for ln in pages[r["page_id"]].split("\n")
                if digits and digits in "".join(c for c in ln if c.isdigit())
            ][:2]
            out.append({"page_id": r["page_id"], "bad": raw,
                        "in_rewrite": t[max(0, i - ctx) : i + len(raw) + ctx] if i >= 0 else "",
                        "on_page": lines})  # fmt: skip
    return out


def prompt_sha(tech_cfg: dict) -> str:
    raw = json.dumps(tech_cfg, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode()).hexdigest()[:12]


# ---------------------------------------------------------------- pack / ingest


def _load_jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.open(encoding="utf-8") if x.strip()]


def _pack(name: str, items: list[dict], pages: dict[str, str], stop_h: float, cache: Path | None):
    if PACK.exists():
        shutil.rmtree(PACK)
    PACK.mkdir(parents=True)
    for f in ("rewrite.py", "numcheck.py"):
        shutil.copy(ROOT / "src" / "slim" / "data" / f, PACK / f)
    for y in (ROOT / "configs" / "rewrite").glob("*.yaml"):
        shutil.copy(y, PACK / y.name)
    need = sorted({p for it in items for p in it["page_ids"]})
    (PACK / "pages.json").write_text(
        json.dumps({p: pages[p] for p in need}, ensure_ascii=False), "utf-8"
    )
    task = {"name": name, "writer": WRITER, "stop_h": stop_h, "items": items}
    (PACK / "task.json").write_text(json.dumps(task, ensure_ascii=False, indent=1), "utf-8")
    if cache and cache.exists():
        shutil.copy(cache, PACK / "cache.tar.gz")
    meta = {"title": "slim-rewrite-input", "id": "liranmazor/slim-rewrite-input",
            "licenses": [{"name": "other"}]}  # fmt: skip
    (PACK / "dataset-metadata.json").write_text(json.dumps(meta), "utf-8")
    print(f"packed {name}: {len(items)} items, {len(need)} pages -> {PACK}")


def slice_pages(pages: dict[str, str]) -> list[str]:
    p = GEPA / "slice.json"
    if p.exists():
        return json.loads(p.read_text("utf-8"))["page_ids"]
    ids = slice_ids(pages, SLICE["n"], SLICE["seed"])
    GEPA.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({**SLICE, "page_ids": ids}, indent=1), "utf-8")
    return ids


def pack(k: int, stop_h: float) -> None:
    pages = served_pages(load_cfg())
    ids = slice_pages(pages)
    items = []
    for c in sorted((GEPA / f"round_{k}" / "candidates").glob("*.yaml")):
        tech, variant = c.stem.split("__")
        tc = yaml.safe_load(c.read_text("utf-8"))
        assert tc["name"] == tech, c
        items.append({"technique": tech, "variant": variant, "tech_cfg": tc, "page_ids": ids})
    prev = GEPA / f"round_{k - 1}" / "out" / "cache.tar.gz"
    _pack(f"gepa_r{k}", items, pages, stop_h, prev)


def ingest(k: int, src: Path, use_wandb: bool) -> dict:
    cfg = load_cfg()
    pages = served_pages(cfg)
    ids = slice_pages(pages)
    sl = {p: pages[p] for p in ids}
    rd = GEPA / f"round_{k}"
    if src.resolve() != (rd / "out").resolve():
        shutil.copytree(src, rd / "out", dirs_exist_ok=True)
    run = json.loads((rd / "out" / "run.json").read_text("utf-8"))
    res = {}
    (rd / "feedback").mkdir(exist_ok=True)
    for c in sorted((rd / "candidates").glob("*.yaml")):
        tech, variant = c.stem.split("__")
        d = rd / "out" / "out" / variant / tech
        recs, steps = _load_jsonl(d / "rewrites.jsonl"), _load_jsonl(d / "steps.jsonl")
        s = scores(recs, steps, sl, cfg["budget"])
        s["prompt_sha"] = prompt_sha(yaml.safe_load(c.read_text("utf-8")))
        res[c.stem] = s
        fb = failures(recs, sl)
        lines = [f"# {c.stem} (round {k})", "", json.dumps(s, ensure_ascii=False), ""]
        for f in fb:
            lines += [f"- {f['page_id']} bad `{f['bad']}`", f"  - rewrite: {f['in_rewrite']!r}"]
            lines += [f"  - page: {ln!r}" for ln in f["on_page"]]
        (rd / "feedback" / f"{c.stem}.md").write_text("\n".join(lines) + "\n", "utf-8")
    (rd / "scores.json").write_text(json.dumps(res, indent=1), "utf-8")
    for stem, s in res.items():
        print(stem, {k2: round(v, 3) if isinstance(v, float) else v for k2, v in s.items()})
    if use_wandb:
        _wandb(f"gepa-r{k}", res, run, {"round": k, "slice": SLICE, "page_ids": ids})
    return res


def update_best() -> dict:
    """Best candidate per technique over every scored round (the GEPA keep-the-best step)."""
    allc: dict[str, dict[str, dict]] = {}
    for sc in sorted(GEPA.glob("round_*/scores.json")):
        k = sc.parent.name
        for stem, s in json.loads(sc.read_text("utf-8")).items():
            allc.setdefault(stem.split("__")[0], {})[f"{k}/{stem}"] = s
    out = {}
    for tech, cands in allc.items():
        b = best(cands)
        out[tech] = {"candidate": b, "scores": cands[b], "pareto": pareto(cands),
                     "qualifies": qualifies(cands[b])}  # fmt: skip
    (GEPA / "best.json").write_text(json.dumps(out, indent=1), "utf-8")
    for tech, v in out.items():
        print(tech, v["candidate"], "qualifies" if v["qualifies"] else "below gate")
    return out


def pack_final(stop_h: float, cache: Path | None) -> None:
    pages = served_pages(load_cfg())
    items = []
    for tech, v in json.loads((GEPA / "best.json").read_text("utf-8")).items():
        rnd, stem = v["candidate"].split("/")
        tc = yaml.safe_load((GEPA / rnd / "candidates" / f"{stem}.yaml").read_text("utf-8"))
        items.append({"technique": tech, "variant": "final", "tech_cfg": tc,
                      "page_ids": sorted(pages)})  # fmt: skip
    _pack("final", items, pages, stop_h, cache)


def ingest_final(src: Path, use_wandb: bool) -> dict:
    """Kernel output of the full run -> data/processed/rewrite/<technique>/qwen_kaggle/ (the
    layout rewrite_metrics reads), plus per-technique stats in rewrite/stats-qwen_kaggle.json."""
    cfg = load_cfg()
    pages = served_pages(cfg)
    base = ROOT / cfg["out"]
    run = json.loads((src / "run.json").read_text("utf-8"))
    res = {}
    for d in sorted((src / "out" / "final").iterdir()):
        dst = base / d.name / WRITER
        shutil.copytree(d, dst, dirs_exist_ok=True)
        recs, steps = _load_jsonl(dst / "rewrites.jsonl"), _load_jsonl(dst / "steps.jsonl")
        meta = json.loads((dst / "meta.json").read_text("utf-8"))
        s = scores(recs, steps, pages, cfg["budget"])
        s |= {"pages": len(pages), "failed_calls": meta["failed_calls"],
              "text_calls": meta["text_calls"], "prompt_sha": prompt_sha(meta["technique_config"]),
              "pages_with_kept": len({r["page_id"] for r in recs if r["kept"]})}  # fmt: skip
        res[d.name] = s
        print(d.name, {k: round(v, 4) if isinstance(v, float) else v for k, v in s.items()})
    (base / f"stats-{WRITER}.json").write_text(json.dumps(res, indent=1), "utf-8")
    if use_wandb:
        _wandb("final", res, run, {"pages": len(pages)})
    return res


def _wandb(group: str, res: dict, run: dict, extra: dict) -> list[str]:
    from slim.eval.track import ENTITY, load_env, run_id

    load_env()
    import subprocess

    import wandb

    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                         text=True, cwd=ROOT).stdout.strip()  # fmt: skip
    timing = {(i["variant"], i["technique"]): i for i in run["items"]}
    ids = []
    for stem, s in res.items():
        tech, variant = stem.split("__") if "__" in stem else (stem, "final")
        rid = run_id("rewrite-gepa", group, stem, WRITER)
        r = wandb.init(entity=ENTITY, project="makor-rewrite", id=rid, name=f"{group}-{stem}",
                       group=group, job_type="rewrite", resume="allow",
                       config={"technique": tech, "variant": variant, "writer": WRITER,
                               "model": run["model"], "vllm": run["vllm"], "engine": run["engine"],
                               "commit": sha, "seed": load_cfg()["seed"], "gate": GATE,
                               "budget": load_cfg()["budget"], **extra})  # fmt: skip
        t = timing.get((variant, tech), {})
        r.summary.update(s | {"wall_s": t.get("wall_s"), "kernel_total_s": run["total_s"],
                              "gpu_hours_kernel": run["total_s"] / 3600})  # fmt: skip
        r.finish()
        ids.append(rid)
    print("wandb runs:", ids)
    return ids


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pack", "ingest", "best", "pack-final", "ingest-final"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--stop-h", type=float, default=1.5)
    ap.add_argument("--cache", type=Path)
    ap.add_argument("--wandb", action="store_true")
    a = ap.parse_args()
    if a.cmd == "pack":
        pack(int(a.args[0]), a.stop_h)
    elif a.cmd == "ingest":
        ingest(int(a.args[0]), Path(a.args[1]), a.wandb)
        update_best()
    elif a.cmd == "best":
        update_best()
    elif a.cmd == "pack-final":
        pack_final(a.stop_h, a.cache)
    else:
        ingest_final(Path(a.args[0]), a.wandb)


if __name__ == "__main__":
    main()
