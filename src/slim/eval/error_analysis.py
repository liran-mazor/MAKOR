"""D65 error analysis, dev only: which gold pages does training fix in the search stack?

Two first stages, exactly as `search_report.Search` builds them (BM25 + dense, RRF c=60, top 20):
- untrained: off-the-shelf BGE-M3 (EMBEDDERS["bgem3"]);
- MAKOR: the fine-tuned BGE-M3 "ft-b".
Unit = (question, gold page). Outcome at k=10: fixed (MAKOR hit, untrained miss), broken (the
reverse), both hit, both miss. Each pair is tagged with checkable features (page type, lexical
overlap, Hebrew word-form mismatch, report type, sector, near-duplicate pages) and the outcomes are
cross-tabbed; level-vs-level gaps get a paired bootstrap over questions (10k resamples).

Scope: the 45 dev questions whose filings have untrained BGE-M3 page vectors (search_test/bgem3,
the Kaggle run); the 70 dev questions added by D69 sit on filings it never encoded. No reranker:
dev scores for the 0.6B (base, LoRA 06b-s0) are not on disk.

    uv run python -m slim.eval.error_analysis   # -> stage2/error_analysis_dev.json
"""

import csv
import json
import re
import sys
from collections import Counter

import numpy as np

from slim.eval.embed_compare import dense, vectors
from slim.eval.search_report import EMBEDDERS, FIRST_K, RRF_C
from slim.eval.search_test import (
    _IMG,
    _TOK,
    PROC,
    bm25_rank,
    bootstrap,
    dev_questions,
    load_pages,
    rrf,
    tokens,
)

K = 10
OUT = PROC / "stage2" / "error_analysis_dev.json"
RANKINGS = PROC / "stage2" / "error_analysis_rankings_dev.json"  # from the Modal job
OUTCOMES = ("fixed", "broken", "both_hit", "both_miss")
SECTOR = {
    "bank": {"discount", "leumi", "mizrahi", "poalim", "jerusalem"},
    "insurance": {"clal", "harelinvest", "menoraholdings", "migdal", "phoenix", "ayalon", "libra"},
    "investment/credit": {"altshuler", "meitav", "morinvest", "ibi", "isracard", "tase"},
}
_HEB = re.compile("^[א-ת]+$")
# primary statements: balance sheet, P&L / comprehensive income, cash flows, equity
_STATEMENT = re.compile("מאזן|מאזנ|המצב הכספי|רווח והפסד|רווח או הפסד|רווח כולל|תזרימי|בהון")
_PREFIX = set("והבלמשכ")


def _body(pid: str) -> str:
    return _IMG.sub(" ", (PROC / "pages" / f"{pid}.md").read_text("utf-8"))


def _words(text: str) -> set[str]:
    return {w for w in _TOK.findall(re.sub(r"(?<=\d),(?=\d)", "", text.lower()))}


def _strip(w: str) -> str:
    """Up to two prefix letters off a Hebrew word, as tokens() does, kept at 3+ letters."""
    for _ in range(2):
        if len(w) >= 4 and w[0] in _PREFIX:
            w = w[1:]
    return w


def _match(w: str, page: set[str], stems: dict[str, set[str]]) -> str:
    """exact | prefix (same word, other prefix) | form (same first 4 letters) | absent"""
    if w in page:
        return "exact"
    s = _strip(w)
    if s in stems:
        return "prefix"
    if len(s) >= 5 and any(t.startswith(s[:4]) for t in stems):
        return "form"
    return "absent"


def _features(q: dict, g: str, text: dict[str, str], filing_words: dict) -> dict:
    body = _body(g)
    lines = [ln for ln in body.splitlines() if ln.strip()]
    table = sum(ln.lstrip().startswith("|") for ln in lines) / max(len(lines), 1)
    page = _words(text[g])  # searchable text: heading + Docling + vision + context line
    stems: dict[str, set[str]] = {}
    for w in page:
        stems.setdefault(_strip(w), set()).add(w)
    qw = [w for w in dict.fromkeys(_TOK.findall(q["question"].lower())) if len(w) >= 3]
    heb = [w for w in qw if _HEB.match(w)]
    nums = [w for w in qw if w.isdigit()]
    m = Counter(_match(w, page, stems) for w in heb)
    qt = set(tokens(q["question"]))
    mine = set(tokens(text[g]))
    near = sum(  # other pages of the filing whose word sets overlap the gold page's by >= 0.5
        len(filing_words[g] & ws) / max(len(filing_words[g] | ws), 1) >= 0.5
        for p, ws in filing_words.items()
        if p != g and p.rsplit("_p", 1)[0] == q["filing"]
    )
    return {
        "table_share": round(table, 3),
        "exact_share": round(m["exact"] / max(len(heb), 1), 3),
        "form_mismatch": m["prefix"] + m["form"],
        "absent": m["absent"],
        "nums_on_page": round(sum(n in page for n in nums) / max(len(nums), 1), 3),
        "token_overlap": round(len(qt & mine) / max(len(qt), 1), 3),
        "near_dups": near,
    }


def _bin(name: str, v) -> str:
    if name == "table_share":
        return "table-heavy (>=50% | lines)" if v >= 0.5 else "prose/mixed (<50%)"
    if name in ("exact_share", "token_overlap"):  # split at the dev median
        cut = {"exact_share": 0.4, "token_overlap": 0.54}[name]
        return f"high (>={cut})" if v >= cut else f"low (<{cut})"
    if name == "form_mismatch":
        return "0-3 words" if v <= 3 else "4+ words"
    if name == "near_dups":
        return "0" if v == 0 else "1+"
    if name == "nums_on_page":
        return "all" if v == 1 else "some missing"
    return str(v)


def _lists(qs: list[dict], pages: dict) -> dict[str, dict]:
    bm25 = bm25_rank(pages, qs, 100)  # = Search.bm25 (DEPTH 100) over load_pages(True)
    out = {}
    for name in ("bgem3", "ft-b"):
        ids, P, Q = vectors(EMBEDDERS[name][1], qs)
        out[name] = rrf(bm25, dense(ids, P, Q[: len(qs)], qs), k=FIRST_K, c=RRF_C)
    return out


def _boot(pairs: list[dict], a: str, b: str | None, feat: str, rng: np.ndarray) -> dict:
    """Net gain (MAKOR hit@10 - untrained hit@10) per gold page in level a, minus in level b
    (or alone if b is None); resampling questions keeps a question's pages together."""
    qids = sorted({p["qid"] for p in pairs})
    col = {q: i for i, q in enumerate(qids)}
    gain = np.zeros((2, len(qids)))
    n = np.zeros((2, len(qids)))
    for p in pairs:
        for j, lvl in enumerate((a, b)):
            if p["bins"][feat] == lvl:
                gain[j, col[p["qid"]]] += p["makor"] - p["untrained"]
                n[j, col[p["qid"]]] += 1
    with np.errstate(invalid="ignore"):
        d = gain[0][rng].sum(1) / n[0][rng].sum(1)
        if b is not None:
            d -= gain[1][rng].sum(1) / n[1][rng].sum(1)
    d = d[~np.isnan(d)]
    pt = gain[0].sum() / n[0].sum() - (gain[1].sum() / n[1].sum() if b is not None else 0)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"d": round(float(pt), 3), "ci95": [round(float(lo), 3), round(float(hi), 3)]}


def _stage(qs: list[dict], un_l: dict, mk_l: dict, ctx: dict) -> dict:
    """Outcomes, cross-tabs and examples for one stage's untrained vs MAKOR lists."""
    text, labels, fwords = ctx["text"], ctx["labels"], ctx["fwords"]
    sector = {c: s for s, cs in SECTOR.items() for c in cs}
    pairs = []
    for q in qs:
        un, mk = un_l[q["id"]], mk_l[q["id"]]
        for g in sorted(q["gold"]):
            h_un, h_mk = g in un[:K], g in mk[:K]
            out = {(1, 0): "fixed", (0, 1): "broken", (1, 1): "both_hit", (0, 0): "both_miss"}
            f = _features(q, g, text, fwords)
            f["report"] = "annual" if q["filing"].endswith("FY") else "quarterly"
            f["sector"] = sector.get(q["filing"].split("_")[0], "other")
            f["kind"] = labels[g]["kind"]
            f["two_gold"] = len(q["gold"]) == 2
            f["statement"] = bool(_STATEMENT.search(labels[g]["heading"]))
            r = un.index(g) + 1 if g in un else None  # where the untrained stack left the page
            f["untrained_rank"] = "1-10" if r and r <= K else "11-20" if r else "not in top 20"
            pairs.append({
                "qid": q["id"], "filing": q["filing"], "gold": g,
                "outcome": out[(h_mk, h_un)], "makor": int(h_mk), "untrained": int(h_un),
                "rank_makor": mk.index(g) + 1 if g in mk else None,
                "rank_untrained": r, "makor_top1": mk[0], "features": f,
                "bins": {k: _bin(k, v) for k, v in f.items()},
            })  # fmt: skip

    rng = np.random.default_rng(0).integers(0, len(qs), (10000, len(qs)))
    feats = ("table_share", "exact_share", "form_mismatch", "near_dups", "report", "sector")
    feats += ("kind", "two_gold", "statement", "token_overlap", "nums_on_page", "untrained_rank")
    tabs: dict[str, dict] = {}
    for feat in feats:
        tabs[feat] = {}
        levels = sorted({p["bins"][feat] for p in pairs})
        for lvl in levels:
            sub = [p for p in pairs if p["bins"][feat] == lvl]
            c = Counter(p["outcome"] for p in sub)
            miss_un = c["fixed"] + c["both_miss"]
            fixed_share = round(c["fixed"] / miss_un, 3) if miss_un else None
            tabs[feat][lvl] = {
                "pairs": len(sub), **{o: c[o] for o in OUTCOMES},
                "share_fixed_of_untrained_misses": fixed_share,
                "r@10_untrained": round(sum(p["untrained"] for p in sub) / len(sub), 3),
                "r@10_makor": round(sum(p["makor"] for p in sub) / len(sub), 3),
                "net_gain": _boot(pairs, lvl, None, feat, rng),
            }  # fmt: skip
        if len(levels) == 2:
            tabs[feat]["gain_gap"] = {f"{levels[0]} - {levels[1]}": _boot(
                pairs, levels[0], levels[1], feat, rng)}  # fmt: skip
    if {"11-20", "not in top 20"} <= {p["bins"]["untrained_rank"] for p in pairs}:
        tabs["untrained_rank"]["gain_gap"] = {"11-20 - not in top 20": _boot(
            pairs, "11-20", "not in top 20", "untrained_rank", rng)}  # fmt: skip

    def example(p: dict) -> dict:
        q = next(x for x in qs if x["id"] == p["qid"])
        top = p["makor_top1"]
        return {
            "qid": p["qid"], "question": q["question"], "gold": p["gold"],
            "gold_heading": labels[p["gold"]]["heading"], "rank_makor": p["rank_makor"],
            "rank_untrained": p["rank_untrained"], "makor_top1": top,
            "top1_heading": labels[top]["heading"], "top1_is_other_gold": top in q["gold"],
            "gold_top1_jaccard": round(len(fwords[p["gold"]] & fwords[top])
                                       / max(len(fwords[p["gold"]] | fwords[top]), 1), 3),
            "features": p["features"],
        }  # fmt: skip

    overall = Counter(p["outcome"] for p in pairs)
    return {
        "overall": dict(overall) | {
            "r@10_untrained": round(sum(p["untrained"] for p in pairs) / len(pairs), 3),
            "r@10_makor": round(sum(p["makor"] for p in pairs) / len(pairs), 3),
            "d_r@10_ci": bootstrap(un_l, mk_l, qs, K),
        },
        "crosstabs": tabs,
        "examples_fixed": [example(p) for p in pairs if p["outcome"] == "fixed"][:10],
        "examples_both_miss": [example(p) for p in pairs if p["outcome"] == "both_miss"][:10],
        "examples_broken": [example(p) for p in pairs if p["outcome"] == "broken"][:10],
        "pairs": pairs,
    }  # fmt: skip


def main() -> None:
    qs_all = dev_questions()
    pages = load_pages(True)
    if RANKINGS.exists():  # runs/modal_jobs/error_analysis.py: every dev question, both stages
        rk = json.loads(RANKINGS.read_text(encoding="utf-8"))
        qs = [q for q in qs_all if q["id"] in rk["makor"]]
        stages = {
            name: tuple({q: (v[q][key] if key == "first" else [p for p, _ in v[q][key]])
                         for q in v} for v in (rk["untrained"], rk["makor"]))
            for name, key in (("first_stage", "first"), ("reranked", "rerank"))
        }  # fmt: skip
        missing = "none"
    else:  # local vectors only: the 45 questions with untrained BGE-M3 vectors, first stage
        qs = qs_all[:45]  # the 45 questions the untrained query vectors (q.npy) were encoded for
        lists = _lists(qs, pages)
        stages = {"first_stage": (lists["bgem3"], lists["ft-b"])}
        missing = ("reranked stage and 70 D69 dev questions: run "
                   "runs/modal_jobs/error_analysis.py for the rankings")  # fmt: skip
    labels = {
        r["page_id"]: r for r in csv.DictReader((PROC / "page_labels.csv").open(encoding="utf-8"))
    }
    filings = {q["filing"] for q in qs}
    ctx = {
        "text": {pid: t for v in pages.values() for pid, t in v},
        "labels": labels,
        "fwords": {pid: _words(_body(pid)) for f in filings for pid, _ in pages[f]},
    }
    res = {
        "scope": {
            "questions": len(qs), "dev_answerable": len(qs_all),
            "stacks": f"untrained = BGE-M3 + BM25 (RRF c={RRF_C}, top {FIRST_K}) then the "
            "untrained 0.6B reranker; MAKOR = ft-b + BM25, then the 0.6B with LoRA 06b-s0",
            "hit": f"gold page in the top {K}", "missing": missing,
        },
    } | {name: _stage(qs, un, mk, ctx) for name, (un, mk) in stages.items()}  # fmt: skip
    OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    for name in stages:
        print(f"\n=== {name}", json.dumps(res[name]["overall"], default=str))
        for feat, t in res[name]["crosstabs"].items():
            print(feat)
            for lvl, row in t.items():
                print(f"  {lvl:32} {json.dumps(row, ensure_ascii=False)}")
    print(OUT)


def log_wandb() -> None:
    """Summary of error_analysis_dev.json to W&B (makor-search, group error-analysis)."""
    import subprocess

    import wandb
    from slim.eval.track import ENTITY, load_env, run_id

    load_env()
    res = json.loads(OUT.read_text(encoding="utf-8"))
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    stages = [s for s in ("first_stage", "reranked") if s in res]
    n = res["scope"]["questions"]
    rid = run_id("error-analysis", *stages, str(n))
    cfg = res["scope"] | {"commit": sha.stdout.strip(), "bootstrap": 10000, "seed": 0}
    run = wandb.init(
        entity=ENTITY,
        project="makor-search",
        id=rid,
        resume="allow",
        name=f"error-analysis/dev-{n}q",
        group="error-analysis",
        config=cfg,
    )
    summary = {}
    for s in stages:
        o = res[s]["overall"]
        d, (lo, hi) = o["d_r@10_ci"]
        summary |= {f"{s}/{k}": o.get(k, 0) for k in (*OUTCOMES, "r@10_untrained", "r@10_makor")}
        summary |= {f"{s}/d_r@10": d, f"{s}/d_r@10_lo": lo, f"{s}/d_r@10_hi": hi}
        for feat, t in res[s]["crosstabs"].items():
            for lvl, row in t.items():
                if lvl != "gain_gap":
                    summary[f"{s}/{feat}/{lvl}/net_gain"] = row["net_gain"]["d"]
    run.summary.update(summary)
    art = wandb.Artifact("error_analysis_dev", type="analysis")
    art.add_file(str(OUT))
    run.log_artifact(art)
    run.finish()
    print(f"W&B run {ENTITY}/makor-search/{rid}")


if __name__ == "__main__":
    {"main": main, "wandb": log_wandb}[(sys.argv[1:] or ["main"])[0]]()
