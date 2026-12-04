"""Metrics for the rewrite test (D83 point 4): per technique and writer, from the files
slim.data.rewrite wrote. CPU only, no model calls.

- number match: share of rewrite numbers found on their page (before the drop) and the drop
  rate (share of rewrites with any number not on the page);
- coverage: share of a page's facts (its numbers, less years, dates and one-digit markers)
  that some kept rewrite of that page states; micro over all facts and mean over pages;
- variety: mean pairwise Jaccard of word 4-grams between rewrites of the same page (lower =
  more varied), distinct 4-gram share over the corpus, and copy rate (share of rewrite
  8-grams that are verbatim in the source page);
- cost per page from token counts (API price) or wall clock (GPU $/hr).

`--match` writes the token-matched corpora the short CPT runs train on: per page, every
technique keeps its kept rewrites, in generation order, up to the smallest kept total among
the techniques on that page (the last one cut at a word boundary) (configs/rewrite/test_runs.yaml).

    uv run python -m slim.eval.rewrite_metrics --writer opus [--match] [--wandb]
"""

import argparse
import itertools
import json
import re
from collections import defaultdict
from pathlib import Path

from slim.data import numcheck
from slim.data.rewrite import ROOT, est_tokens, load_cfg, served_pages

# ---------------------------------------------------------------- pure metrics


def words(text: str) -> list[str]:
    return re.findall(r"\w+", numcheck.normalize(text).lower())


def ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    w = words(text)
    return {tuple(w[i : i + n]) for i in range(len(w) - n + 1)}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def page_facts(text: str) -> list[numcheck.Num]:
    """The numbers a page states as facts: no dates, no years, no one-digit markers."""
    out, seen = [], set()
    for n in numcheck.extract(text):
        if n.date or (n.decimals == 0 and n.scale is None and 1900 <= n.value <= 2100):
            continue
        if n.decimals == 0 and n.value < 10:
            continue
        v = n.value * (n.scale or 1)
        if v not in seen:
            seen.add(v)
            out.append(n)
    return out


def coverage(page_text: str, rewrites: list[str]) -> tuple[int, int]:
    """(page facts stated by some rewrite, page facts)."""
    facts = page_facts(page_text)
    nums = [n for t in rewrites for n in numcheck.extract(t) if not n.date]
    hit = 0
    for f in facts:  # a mention: same value and scale word (sign is the number check's job)
        if any(n.value == f.value and (f.scale is None or n.scale == f.scale) for n in nums):
            hit += 1
    return hit, len(facts)


def number_match(recs: list[dict], pages: dict[str, str]) -> dict:
    found = total = 0
    for r in recs:
        n = numcheck.extract(r["text"])
        total += len(n)
        found += len(n) - len(r["bad_numbers"])
    kept = sum(r["kept"] for r in recs)
    return {"numbers": total, "number_match": found / total if total else None,
            "rewrites": len(recs), "kept": kept,
            "drop_rate": 1 - kept / len(recs) if recs else None}  # fmt: skip


def variety(by_page: dict[str, list[str]], sources: dict[str, str]) -> dict:
    pair_j, distinct, all_n = [], set(), 0
    copied = total8 = 0
    for pid, texts in by_page.items():
        g4 = [ngrams(t, 4) for t in texts]
        pair_j += [jaccard(a, b) for a, b in itertools.combinations(g4, 2)]
        for g in g4:
            distinct |= g
            all_n += len(g)
        src8 = ngrams(sources.get(pid, ""), 8)
        for t in texts:
            g8 = ngrams(t, 8)
            copied += len(g8 & src8)
            total8 += len(g8)
    return {"pairwise_jaccard4": sum(pair_j) / len(pair_j) if pair_j else None,
            "distinct4": len(distinct) / all_n if all_n else None,
            "copy_rate8": copied / total8 if total8 else None}  # fmt: skip


def cost(wcfg: dict, tokens_in: int, tokens_out: int, wall_s: float, pages: int) -> dict:
    if wcfg["backend"] == "anthropic_batch":
        usd = tokens_in * wcfg["price_in_per_mtok"] / 1e6
        usd += tokens_out * wcfg["price_out_per_mtok"] / 1e6
        usd *= wcfg["batch_discount"]
    else:
        usd = wcfg["gpu_usd_per_hr"] * wall_s / 3600
    return {"usd": usd, "usd_per_page": usd / pages if pages else None,
            "tokens_in": tokens_in, "tokens_out": tokens_out}  # fmt: skip


def match_tokens(
    by_tech: dict[str, dict[str, list[str]]], count=len
) -> dict[str, dict[str, list[str]]]:
    """Per page, keep each technique's texts in order up to the smallest technique total on
    that page, cutting the last one at a word boundary. A page missing from any technique (all
    its rewrites dropped) is left out of every corpus."""
    techs = list(by_tech)
    pids = set.intersection(*(set(v) for v in by_tech.values())) if techs else set()
    out: dict[str, dict[str, list[str]]] = {t: {} for t in techs}
    for pid in sorted(pids):
        target = min(sum(map(count, by_tech[t][pid])) for t in techs)
        for t in techs:
            keep, tot = [], 0
            for x in by_tech[t][pid]:
                if tot + count(x) > target:  # cut the last text at a word boundary
                    cut = x
                    while cut and tot + count(cut) > target:
                        cut = cut[: cut.rfind(" ")] if " " in cut else ""
                    if cut:
                        keep.append(cut)
                    break
                keep.append(x)
                tot += count(x)
            out[t][pid] = keep
    return out


# ---------------------------------------------------------------- CLI


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.open(encoding="utf-8") if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--writer", required=True)
    ap.add_argument("--match", action="store_true", help="write token-matched corpora")
    ap.add_argument("--wandb", action="store_true")
    a = ap.parse_args()
    cfg = load_cfg()
    cpt = cfg["budget"]["chars_per_token"]
    wcfg = cfg["writers"][a.writer]
    pages = served_pages(cfg)
    base = ROOT / cfg["out"]
    res, kept_by_tech = {}, {}
    for tech in cfg["techniques"]:
        d = base / tech / a.writer
        if not (d / "rewrites.jsonl").exists():
            print(f"{tech}: no rewrites yet")
            continue
        recs, meta = load_jsonl(d / "rewrites.jsonl"), json.loads((d / "meta.json").read_text())
        steps = load_jsonl(d / "steps.jsonl")
        kept = defaultdict(list)
        for r in sorted(recs, key=lambda r: (r["page_id"], r.get("i", 0))):
            if r["kept"]:
                kept[r["page_id"]].append(r["text"])
        kept_by_tech[tech] = dict(kept)
        hits = facts = 0
        per_page = []
        for pid in {r["page_id"] for r in recs}:
            h, n = coverage(pages[pid], kept.get(pid, []))
            hits, facts = hits + h, facts + n
            if n:
                per_page.append(h / n)
        tin = sum(r["tokens_in"] for r in recs) + sum(
            (s["result"] or {}).get("tokens_in", 0) for s in steps
        )
        tout = sum(r["tokens_out"] for r in recs) + sum(
            (s["result"] or {}).get("tokens_out", 0) for s in steps
        )
        res[tech] = (
            number_match(recs, pages)
            | {
                "coverage": hits / facts if facts else None,
                "coverage_page_mean": sum(per_page) / len(per_page) if per_page else None,
                "kept_tokens_est": sum(est_tokens(t, cpt) for v in kept.values() for t in v),
            }
            | variety(kept, pages)
            | cost(wcfg, tin, tout, meta["wall_s"], meta["pages"])
        )
        print(tech, json.dumps({k: round(v, 4) if isinstance(v, float) else v
                                for k, v in res[tech].items()}))  # fmt: skip
    out = base / f"metrics-{a.writer}.json"
    out.write_text(json.dumps(res, indent=1), "utf-8")
    if a.match and kept_by_tech:
        m = match_tokens(kept_by_tech, count=lambda t: est_tokens(t, cpt))
        cdir = base / "corpus" / a.writer
        cdir.mkdir(parents=True, exist_ok=True)
        for tech, by_page in m.items():
            with (cdir / f"{tech}.jsonl").open("w", encoding="utf-8") as f:
                for pid, texts in by_page.items():
                    for t in texts:
                        f.write(json.dumps({"page_id": pid, "text": t}, ensure_ascii=False))
                        f.write("\n")
            n = sum(est_tokens(t, cpt) for v in by_page.values() for t in v)
            print(f"corpus {tech}: ~{n:,} tokens")
    if a.wandb:
        from slim.eval.track import load_env, run_id

        load_env()
        import wandb

        for tech, r in res.items():
            run = wandb.init(entity="liranm-slim", project="makor-rewrite",
                             id=run_id("rewrite-metrics", tech, a.writer),
                             name=f"{tech}-{a.writer}",
                             group="metrics", job_type="rewrite", resume="allow",
                             config={"technique": tech, "writer": a.writer, "model": wcfg["model"],
                                     "budget": cfg["budget"]})  # fmt: skip
            run.summary.update(r)
            run.finish()
    print("wrote", out)


if __name__ == "__main__":
    main()
