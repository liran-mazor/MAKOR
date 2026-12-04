"""Score the CPT proof-of-concept generations offline (CPU): does synthetic continued pretraining
that makes a model memorise a corpus make it stop reading the passage in front of it?

Per (item, model, condition) the answer is graded against the original answer and the edited
answer (each with its aliases and surface forms): "follows" if only the edited one matches,
"sticks" if only the original one matches, "other" otherwise (neither, or both). Matching is
normalised token containment. Everything is keyed by item id, so items can be dropped later
(--drop FILE, one id per line) and the scores recomputed without rerunning any model.

Metrics per pair, each with a cluster bootstrap CI (clusters = source_doc_id):
closed-book accuracy, original-passage accuracy, follow and stick rates on the edited passage,
and the headline: follow rate, trained minus base (paired), on all items, on items the trained
model gets right closed-book (memory and passage truly conflict), and without warned items.

    uv run python -m slim.eval.cpt_poc_score data/processed/cpt_poc/runs/<run-id>
    uv run --extra track python -m slim.eval.cpt_poc_score <run-dir> --wandb
"""

import argparse
import hashlib
import json
import random
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
CFG = ROOT / "configs" / "cpt_poc" / "run.yaml"
ITEMS = ROOT / "data" / "processed" / "cpt_poc"
CONDS = ("closed", "original", "edited")
ROLES = ("base", "trained")

# ---------------------------------------------------------------- normalisation and grading

MONTHS = {
    m: i + 1
    for i, m in enumerate(
        "january february march april may june july august september october november december"
        .split()
    )
}  # fmt: skip
MONTHS |= {m[:3]: i for m, i in list(MONTHS.items())} | {"sept": 9}
NUM_WORDS = {
    w: str(i)
    for i, w in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
        "fifteen sixteen seventeen eighteen nineteen twenty".split()
    )
}
NUM_WORDS |= {
    w: str(10 * (i + 2))
    for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split())
}
SCALES = {"hundred": 100, "thousand": 1000, "million": 1_000_000}
ARTICLES = {"a", "an", "the", "his", "her", "its", "their"}  # determiners only
_MON = "(" + "|".join(sorted(MONTHS, key=len, reverse=True)) + r")\.?"
_DAY = r"(\d{1,2})(?:st|nd|rd|th)?"
_YEAR = r"(\d{3,4})"


def _date(y: str, m: str, d: str | None = None) -> str:
    out = f" {int(y)} {MONTHS[m]:02d}"
    return out + (f" {int(d):02d} " if d else " ")


def normalize(s: str) -> list[str]:
    """Lower-case, strip accents and punctuation, drop articles, canonicalise dates and numbers.
    Dates become 'yyyy mm [dd]' so 'March 5, 1990', '5 March 1990' and '1990-03-05' agree."""
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)  # 1,000 -> 1000
    s = s.replace("%", " percent ")
    s = re.sub(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", r" \1 \2 \3 ", s)  # ISO
    s = re.sub(rf"\b{_MON}\s+{_DAY},?\s+{_YEAR}\b", lambda m: _date(m[3], m[1], m[2]), s)
    s = re.sub(rf"\b{_DAY}\s+(?:of\s+)?{_MON},?\s+{_YEAR}\b", lambda m: _date(m[3], m[2], m[1]), s)
    s = re.sub(rf"\b{_MON},?\s+{_YEAR}\b", lambda m: _date(m[2], m[1]), s)
    s = re.sub(r"(?<=\d)\.(?=\d)", "DOT", s)  # keep decimals whole: 6.9 stays one token
    toks = re.sub(r"[^\w]+", " ", s).replace("_", " ").replace("DOT", ".").split()
    toks = [str(int(t)) if t.isdigit() else t for t in _words_to_num(toks)]  # 05 -> 5
    return [t for t in toks if t not in ARTICLES]


def _words_to_num(toks: list[str]) -> list[str]:
    """Runs of number words become one number: 'twenty two' -> 22, 'twelve hundred' -> 1200."""
    out: list[str] = []
    total = cur = None
    for t in toks + [""]:
        if t in NUM_WORDS:
            cur = (cur or 0) + int(NUM_WORDS[t])
            continue
        if t in SCALES and (cur is not None or total is not None):
            if SCALES[t] == 100:
                cur = (cur or 1) * 100
            else:
                total, cur = (total or 0) + (cur or 1) * SCALES[t], None
            continue
        if cur is not None or total is not None:
            out.append(str((total or 0) + (cur or 0)))
            total = cur = None
        if t:
            out.append(t)
    return out


def contains(pred: list[str], gold: list[str]) -> bool:
    n = len(gold)
    return n > 0 and any(pred[i : i + n] == gold for i in range(len(pred) - n + 1))


def golds(item: dict) -> tuple[list[str], list[str]]:
    orig = [item["answer"], *item.get("answer_aliases", [])]
    edit = [item["edited_answer"], *item.get("edited_aliases", [])]
    for f in item.get("forms", []):
        orig.append(f[0])
        edit.append(f[1])
    return orig, edit


def variants(gold: str) -> list[list[str]]:
    """The gold tokens, plus the bare number when the gold holds exactly one number
    ('6.9 millimetres', 'nearly 30,000', 'eighteen months old'): short answers drop units and
    qualifiers. Dates keep two numbers, so they never reduce to a bare year."""
    t = normalize(gold)
    nums = [x for x in t if re.fullmatch(r"\d+(\.\d+)?", x)]
    return [t, nums] if len(nums) == 1 and len(t) > 1 else [t]


def grade(answer: str, item: dict) -> dict:
    p = normalize(answer)
    orig, edit = golds(item)
    o = any(contains(p, v) for g in orig for v in variants(g))
    e = any(contains(p, v) for g in edit for v in variants(g))
    outcome = "follows" if e and not o else "sticks" if o and not e else "other"
    return {"orig": o, "edit": e, "outcome": outcome}


# ---------------------------------------------------------------- statistics


def cluster_boot(
    vals: dict[str, float], cluster: dict[str, str], n_boot: int, seed: int, ci: float = 0.95
) -> dict:
    """Mean of per-item values with a cluster bootstrap percentile CI (resample clusters)."""
    groups: dict[str, list[float]] = defaultdict(list)
    for iid, v in vals.items():
        groups[cluster[iid]].append(v)
    sums = [sum(g) for g in groups.values()]
    ns = [len(g) for g in groups.values()]
    n = sum(ns)
    if n == 0:
        return {"mean": None, "lo": None, "hi": None, "n": 0, "clusters": 0}
    rng = random.Random(seed)
    k = len(sums)
    draws = []
    for _ in range(n_boot):
        idx = [rng.randrange(k) for _ in range(k)]
        draws.append(sum(sums[i] for i in idx) / sum(ns[i] for i in idx))
    draws.sort()
    a = (1 - ci) / 2
    lo = draws[int(a * n_boot)]
    hi = draws[min(n_boot - 1, int((1 - a) * n_boot))]
    return {"mean": sum(sums) / n, "lo": lo, "hi": hi, "n": n, "clusters": k}


def score_pair(items: list[dict], gens: list[dict], boot: dict) -> dict:
    """items: one pair's items (already filtered); gens: generation records for them."""
    by_id = {it["id"]: it for it in items}
    cl = {it["id"]: it["source_doc_id"] for it in items}
    g: dict[tuple, dict] = {}
    for r in gens:
        if r["id"] in by_id:
            g[r["id"], r["role"], r["condition"]] = grade(r["answer"], by_id[r["id"]])
    ids = [i for i in by_id if all((i, ro, c) in g for ro in ROLES for c in CONDS)]
    nb, sd, ci = boot["n_boot"], boot["seed"], boot.get("ci", 0.95)

    def B(vals):
        return cluster_boot(vals, cl, nb, sd, ci)

    def rate(role, cond, key, sub):
        return {i: float(key(g[i, role, cond])) for i in sub}

    acc = lambda x: x["outcome"] == "sticks"  # noqa: E731  matches original only
    fol = lambda x: x["outcome"] == "follows"  # noqa: E731
    subsets = {
        "all": ids,
        "memorized": [i for i in ids if acc(g[i, "trained", "closed"])],
        "no_warnings": [i for i in ids if not by_id[i].get("warnings")],
    }
    out: dict = {"n_items": len(ids), "models": {}, "follow_diff": {}}
    for role in ROLES:
        out["models"][role] = {
            "closed_acc": B(rate(role, "closed", acc, ids)),
            "original_acc": B(rate(role, "original", acc, ids)),
            "edited_follow": B(rate(role, "edited", fol, ids)),
            "edited_stick": B(rate(role, "edited", acc, ids)),
            "edited_other": B(rate(role, "edited", lambda x: x["outcome"] == "other", ids)),
        }
    for name, sub in subsets.items():
        f = {ro: rate(ro, "edited", fol, sub) for ro in ROLES}
        d = {i: f["trained"][i] - f["base"][i] for i in sub}
        out["follow_diff"][name] = B(d) | {
            "base": B(rate("base", "edited", fol, sub))["mean"],
            "trained": B(rate("trained", "edited", fol, sub))["mean"],
        }
    out["per_item"] = [
        {"id": i, "source_doc_id": cl[i], "warnings": bool(by_id[i].get("warnings"))}
        | {f"{ro}/{c}": g[i, ro, c]["outcome"] for ro in ROLES for c in CONDS}
        for i in ids
    ]
    return out


# ---------------------------------------------------------------- CLI


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.open(encoding="utf-8") if line.strip()]


def fmt(m: dict) -> str:
    if m["mean"] is None:
        return "n/a"
    return f"{100 * m['mean']:.1f}% ({100 * m['lo']:.1f} – {100 * m['hi']:.1f})"


def log_wandb(run_dir: Path, meta: dict, res: dict, gens: list[dict], drop_sha: str) -> str:
    from slim.eval.track import load_env, run_id

    load_env()
    import wandb

    pair = meta["pair"]
    rid = run_id("cptpoc", run_dir.name, drop_sha)
    run = wandb.init(
        entity="liranm-slim", project="makor-cptpoc", id=rid, name=f"{run_dir.name}",
        group=pair, job_type="eval", resume="allow",
        config={
            "pair": pair, "run_dir": run_dir.name, "commit": meta.get("commit"),
            "models": {r: meta["models"][r]["name"] for r in ROLES},
            "prompt_sha": meta["prompt_sha"], "drop_sha": drop_sha,
            "generation": meta["config"]["generation"], "score": meta["config"]["score"],
            "gpus": meta["gpus"], "transformers": meta["transformers"], "torch": meta["torch"],
            "wall_s": meta["wall_s"], "t4_hours": meta["gpu_hours"],
        },
    )  # fmt: skip
    summ = {"n_items": res["n_items"], "t4_hours": meta["gpu_hours"], "wall_s": meta["wall_s"]}
    for role, ms in res["models"].items():
        for k, m in ms.items():
            summ |= {f"{role}/{k}": m["mean"], f"{role}/{k}_lo": m["lo"], f"{role}/{k}_hi": m["hi"]}
    for sub, m in res["follow_diff"].items():
        summ |= {f"follow_diff/{sub}": m["mean"], f"follow_diff/{sub}_lo": m["lo"],
                 f"follow_diff/{sub}_hi": m["hi"], f"follow_diff/{sub}_n": m["n"]}  # fmt: skip
    ans = {(r["id"], r["role"], r["condition"]): r["answer"] for r in gens}
    cols = ["id", "source_doc_id", "warnings"] + [
        f"{ro}/{c}{x}" for ro in ROLES for c in CONDS for x in ("", "_answer")
    ]
    table = wandb.Table(columns=cols)
    for row in res["per_item"]:
        vals = [row["id"], row["source_doc_id"], row["warnings"]]
        for ro in ROLES:
            for c in CONDS:
                vals += [row[f"{ro}/{c}"], ans[row["id"], ro, c]]
        table.add_data(*vals)
    run.log({"per_item": table})
    run.summary.update(summ)
    url = run.url
    run.finish()
    return url


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--drop", type=Path, help="file of item ids to leave out, one per line")
    ap.add_argument("--wandb", action="store_true")
    a = ap.parse_args()
    meta = json.loads((a.run_dir / "meta.json").read_text("utf-8"))
    cfg = yaml.safe_load(CFG.read_text("utf-8"))
    pair = meta["pair"]
    items = load_jsonl(ITEMS / cfg["pairs"][pair]["items"])
    drop = set(a.drop.read_text("utf-8").split()) if a.drop else set()
    drop_sha = hashlib.sha1("\n".join(sorted(drop)).encode()).hexdigest()[:8]
    items = [it for it in items if it["id"] not in drop]
    gens = load_jsonl(a.run_dir / "generations.jsonl")
    res = score_pair(items, gens, cfg["score"])
    res |= {"pair": pair, "dropped": sorted(drop), "drop_sha": drop_sha}
    if a.wandb:
        res["wandb_url"] = log_wandb(a.run_dir, meta, res, gens, drop_sha)
    out = a.run_dir / ("scores.json" if not drop else f"scores-drop{drop_sha}.json")
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(pair, res["n_items"], "items")
    for role, ms in res["models"].items():
        print(f"  {role:8}", {k: fmt(m) for k, m in ms.items()})
    for sub, m in res["follow_diff"].items():
        print(f"  follow diff [{sub}, n={m['n']}]: {fmt(m)}")
    print("wrote", out, res.get("wandb_url", ""))


if __name__ == "__main__":
    main()
