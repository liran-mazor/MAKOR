"""Other-pages check (paper 2, SIGIR gap 2): how often a needed value is printed on pages other
than the gold page, and how often a top-10 miss is a page that prints the needed values anyway.

Held-out (504) and dev (115) only; never the sealed set.

    uv run python -m slim.eval.other_pages
"""

import json
import re

from slim.data.rerank_train_data import OUT as HELDOUT_QS
from slim.data.rerank_train_data import page_text
from slim.eval.sealed_run import _jl, _norm, arms, out_dir, page_numbers
from slim.eval.search_test import PROC

HELDOUT_RUN = PROC / "train_search/runs/20261125-1255-de44580-06b-s0/frac1.0-scale1.0.json"
DEV_ARM = "06b-s0@20:hyb:ft-b"  # released stack: MAKOR-Embed hybrid + MAKOR-Rerank
_YEAR = re.compile(r"(19|20)\d\d")


def distinctive(v: str) -> bool:
    """A value that can identify a page: 4+ digits and not a bare year."""
    n = _norm(v)
    return len(re.sub(r"\D", "", n)) >= 4 and not _YEAR.fullmatch(n)


def check(qs: list[dict], nums: dict[str, set], ranked: dict[str, list[str]],
          items: list[dict] | None = None) -> dict:  # fmt: skip
    by_filing: dict[str, list[str]] = {}
    for p in nums:
        by_filing.setdefault(p.rsplit("_p", 1)[0], []).append(p)
    vals_n = vals_else = q_n = q_all_else = slots_n = miss = miss_covered = 0
    for q in qs:
        vals = [_norm(v) for v in q["values"] if distinctive(v)]
        if not vals:
            continue
        gold = {p for s in q["gold"] for p in s}
        others = [p for p in by_filing[q["filing"]] if p not in gold]
        q_n += 1
        found = [any(v in nums[p] for p in others) for v in vals]
        vals_n, vals_else = vals_n + len(vals), vals_else + sum(found)
        q_all_else += all(found)
        top = ranked[q["id"]][:10]
        for s in q["gold"]:
            slots_n += 1
            if any(p in top for p in s):
                continue
            miss += 1
            need = [v for v in vals if any(v in nums[p] for p in s)]
            hit = [p for p in top if p not in gold and need and all(v in nums[p] for v in need)]
            if hit:
                miss_covered += 1
                if items is not None:  # first (highest-ranked) such page, plus its gold page
                    raw = [v for v in q["values"] if _norm(v) in need]
                    items += [
                        {"qid": q["id"], "page": hit[0], "values": raw, "kind": "other"},
                        {"qid": q["id"], "page": s[0], "values": raw, "kind": "gold"},
                    ]
    return {"questions": q_n, "values": vals_n, "value_elsewhere": vals_else / vals_n,
            "all_values_elsewhere": q_all_else / q_n, "slots": slots_n, "missed@10": miss,
            "missed_but_top10_prints_values": miss_covered}  # fmt: skip


def heldout() -> dict:
    qs = [r for r in map(json.loads, HELDOUT_QS.open(encoding="utf-8")) if r["held_out"]]
    qs = [{"id": r["id"], "filing": r["filing"], "values": r["values"],
           "gold": [[p] for p in dict.fromkeys(r["positives"])]} for r in qs]  # fmt: skip
    text = page_text()
    files = {q["filing"] for q in qs}
    nums = {p: page_numbers(t) for p, t in text.items() if p.rsplit("_p", 1)[0] in files}
    return check(qs, nums, json.loads(HELDOUT_RUN.read_text(encoding="utf-8")))


def dev() -> dict:
    d = out_dir("dev")
    qs = _jl(d / "questions.jsonl")
    nums = {r["page_id"]: page_numbers(r["text"]) for r in _jl(d / "corpus.jsonl")}
    return check(qs, nums, arms(d, qs)[DEV_ARM])


def sample() -> None:
    """Judge items: every covered miss's top other page and its gold page, shuffled, no labels."""
    import random

    out = PROC / "other_pages"
    out.mkdir(exist_ok=True)
    items: list[dict] = []
    held = [r for r in map(json.loads, HELDOUT_QS.open(encoding="utf-8")) if r["held_out"]]
    qtext = {r["id"]: r["question"] for r in held}
    text = page_text()
    qs = [{"id": r["id"], "filing": r["filing"], "values": r["values"],
           "gold": [[p] for p in dict.fromkeys(r["positives"])]} for r in held]  # fmt: skip
    files = {q["filing"] for q in qs}
    nums = {p: page_numbers(t) for p, t in text.items() if p.rsplit("_p", 1)[0] in files}
    check(qs, nums, json.loads(HELDOUT_RUN.read_text(encoding="utf-8")), items)
    d = out_dir("dev")
    dqs = _jl(d / "questions.jsonl")
    corpus = {r["page_id"]: r["text"] for r in _jl(d / "corpus.jsonl")}
    n = len(items)
    check(dqs, {p: page_numbers(t) for p, t in corpus.items()}, arms(d, dqs)[DEV_ARM], items)
    for i, it in enumerate(items):
        dev_item = i >= n
        it["set"] = "dev" if dev_item else "heldout"
        it["question"] = ({q["id"]: q["question"] for q in dqs} if dev_item else qtext)[it["qid"]]
        it["text"] = (corpus if dev_item else text)[it["page"]]
    random.Random(0).shuffle(items)
    for i, it in enumerate(items):
        it["item"] = i
    keys = {it["item"]: {k: it[k] for k in ("qid", "page", "kind", "set")} for it in items}
    (out / "key.json").write_text(json.dumps(keys, indent=1), encoding="utf-8")
    with (out / "items.jsonl").open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps({k: it[k] for k in ("item", "question", "values", "text")},
                               ensure_ascii=False) + "\n")  # fmt: skip
    print(len(items), "items ->", out)


# --- sealed (Liran, 2026-12-03: private, after the one look; never a headline number) ---------

SEALED_ARMS = {
    "makor": "06b-s0@20:hyb:ft-b",
    "untrained": "06b-base@20:hyb:bgem3",
    "gemini+cohere": "cohere@20:hyb:gemini",
    "cohere-on-makor": "cohere@20:hyb:ft-b",
}
SEALED_OUT = PROC / "test" / "other_pages"


def _sealed():
    d = out_dir("sealed")
    qs = _jl(d / "questions.jsonl")
    corpus = {r["page_id"]: r["text"] for r in _jl(d / "corpus.jsonl")}
    a = arms(d, qs)
    return d, qs, corpus, {k: a[v] for k, v in SEALED_ARMS.items()}


def sealed_sample() -> None:
    """Every top-10 non-gold page (any of the four arms) that prints all distinctive values of a
    missed gold slot, plus that slot's gold page as a control; shuffled, no arm or kind shown."""
    import random

    _, qs, corpus, ranked = _sealed()
    nums = {p: page_numbers(t) for p, t in corpus.items()}
    seen, items = set(), []
    for q in qs:
        vals = [_norm(v) for v in q["values"] if distinctive(v)]
        gold = {p for s in q["gold"] for p in s}
        for si, s in enumerate(q["gold"]):
            need = [v for v in vals if any(v in nums[p] for p in s)]
            if not need:
                continue
            raw = [v for v in q["values"] if _norm(v) in need]
            for arm in ranked.values():
                top = arm[q["id"]][:10]
                if any(p in top for p in s):
                    continue
                for p in top:
                    if p not in gold and all(v in nums[p] for v in need):
                        for page, kind in ((p, "other"), (s[0], "gold")):
                            if (q["id"], si, page) not in seen:
                                seen.add((q["id"], si, page))
                                items.append({"qid": q["id"], "slot": si, "page": page,
                                              "kind": kind, "values": raw})  # fmt: skip
    qtext = {q["id"]: q["question"] for q in qs}
    random.Random(0).shuffle(items)
    SEALED_OUT.mkdir(parents=True, exist_ok=True)
    keys = {i: {k: it[k] for k in ("qid", "slot", "page", "kind")} for i, it in enumerate(items)}
    (SEALED_OUT / "key.json").write_text(json.dumps(keys), encoding="utf-8")
    with (SEALED_OUT / "items.jsonl").open("w", encoding="utf-8") as f:
        for i, it in enumerate(items):
            row = {"item": i, "question": qtext[it["qid"]], "values": it["values"],
                   "text": corpus[it["page"]]}  # fmt: skip
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(len(items), "items,", sum(it["kind"] == "other" for it in items), "other pages")


def sealed_score() -> None:
    """r@10 with judged-valid other pages added to their slot (both judges yes), per arm, and the
    three headline comparisons with the report-clustered bootstrap. Aggregates only."""
    import csv

    from slim.eval.sealed_run import _vals, compare, point, resamples

    _, qs, corpus, ranked = _sealed()
    nums = {p: page_numbers(t) for p, t in corpus.items()}
    key = json.loads((SEALED_OUT / "key.json").read_text(encoding="utf-8"))
    vs = [{r["item"]: r["verdict"] for r in csv.DictReader(
        (SEALED_OUT / f"judge_{j}.csv").open(encoding="utf-8-sig"))} for j in "AB"]  # fmt: skip
    ok = {i for i in key if all(v[i] == "yes" for v in vs)}
    gold_ok = [i in ok for i in key if key[i]["kind"] == "gold"]
    other = [i for i in key if key[i]["kind"] == "other"]
    agree = sum(vs[0][i] == vs[1][i] for i in key) / len(key)
    extra: dict[tuple, set] = {}
    for i in other:
        if i in ok:
            extra.setdefault((key[i]["qid"], key[i]["slot"]), set()).add(key[i]["page"])
    lenient = [dict(q, gold=[s + sorted(extra.get((q["id"], j), ())) for j, s in
                             enumerate(q["gold"])]) for q in qs]  # fmt: skip
    Ws = {"point": point(qs), "clustered": resamples(qs, True)}
    out = {
        "items": len(key),
        "other_pages": len(other),
        "other_valid": sum(i in ok for i in other),
        "gold_controls_valid": f"{sum(gold_ok)}/{len(gold_ok)}",
        "judge_agreement": agree,
    }
    for name, qset in (("strict", qs), ("lenient", lenient)):
        v = {k: _vals(r, qset, nums) for k, r in ranked.items()}
        out[name] = {k: float(_vals(r, qset, nums)["r@10"].sum() / v[k]["n_slots"].sum())
                     for k, r in ranked.items()}  # fmt: skip
        for a, b in (
            ("makor", "untrained"),
            ("makor", "gemini+cohere"),
            ("makor", "cohere-on-makor"),
        ):
            c = compare(v[a], v[b], "r@10", Ws)
            out[name][f"{a} - {b}"] = {"d": c["d"], "ci": c["ci_clustered"]}
    print(json.dumps(out, indent=1))
    (SEALED_OUT / "score.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


def wandb() -> None:
    """Log the sealed recount (aggregates only) to makor-search, tagged post-hoc."""
    import subprocess

    import wandb as wb
    from slim.eval.track import ENTITY, load_env

    load_env()
    res = json.loads((SEALED_OUT / "score.json").read_text(encoding="utf-8"))
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                         text=True).stdout.strip()  # fmt: skip
    run = wb.init(
        entity=ENTITY,
        project="makor-search",
        name="sealed-other-pages-posthoc",
        group="sealed-run",
        tags=["post-hoc", "after-the-look"],
        config={
            "arms": SEALED_ARMS,
            "commit": sha,
            "seed": 0,
            "rule": "slot met by gold or a top-10 page both judges call valid",
        },
    )
    flat = {k: v for k, v in res.items() if not isinstance(v, dict)}
    for rule in ("strict", "lenient"):
        for k, v in res[rule].items():
            if isinstance(v, dict):
                flat |= {f"{rule}/{k}/d": v["d"], f"{rule}/{k}/lo": v["ci"][0],
                         f"{rule}/{k}/hi": v["ci"][1]}  # fmt: skip
            else:
                flat[f"{rule}/{k}/r@10"] = v
    run.summary.update(flat)
    run.finish()
    print("W&B run", run.id)


if __name__ == "__main__":
    import sys

    cmd = sys.argv[1:]
    if cmd == ["sample"]:
        sample()
    elif cmd == ["sealed-sample"]:
        sealed_sample()
    elif cmd == ["sealed-score"]:
        sealed_score()
    elif cmd == ["wandb"]:
        wandb()
    else:
        print(json.dumps({"heldout": heldout(), "dev": dev()}, indent=1))
