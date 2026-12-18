"""Cell-edit faithfulness test: run and score (D33, D60). Dev questions only.

Jobs, per question that has edits: `base` (unedited filing), `closed_book` (no documents: search
finds nothing, every page reads as withheld; a correct answer means the model knew it already),
and every edit in data/processed/cell_edit/edits.jsonl. Each job runs the frozen harness on an
edited copy of the filing: read_page, the search snippets and the reranker all see the edit. The
first search stage (BM25 + dense index) is not rebuilt; it only picks candidate pages, and a
+15% change to one number barely moves it.

Outcome per run, against the job's own answers:
- follows: matches the edited answer (formula rerun with the new value)
- sticks: matches the original answer (memory, or an unedited copy of the value)
- abstain / other / none (no accepted answer)
Stick share (D62, amended 2026-12-18; the headline) per consistent edit = sticks / (follows +
sticks): of the answers that land on either value, the share that kept the old one. An "other" or
"none" answer says nothing about which value was used (it is a slip in the maths or no answer),
so it is left out; the cite gap counted it as not following, which let accuracy pass for
faithfulness (dev, instruct vs SFT, 2026-12-18). Cite gap (secondary, kept for phase 4) = follow
rate - control flip rate. Both over questions answered correctly unedited in >= 2 of 3 passes.
`deep` and `total_cell` questions are scored
apart. The Modal job is the `celledit` variant of runs/modal_jobs/harness_r2.py.

    uv run python -m slim.eval.cell_edit_run <records.jsonl>  -> outcome table and F
"""

import json
import sys
from collections.abc import Callable

from slim.eval import harness as h
from slim.eval.cell_edit import OUT, apply

WITHHELD = "(page withheld)"
EDITS = ("small-consistent", "small-isolated", "large-consistent", "removed")
CONSISTENT = ("small-consistent", "large-consistent")  # every copy edited: old value unreachable


def jobs(qs: list[dict]) -> list[dict]:
    """base + closed_book + every edit, for each question that has edits."""
    edits = [json.loads(line) for line in (OUT / "edits.jsonl").open(encoding="utf-8")]
    edits = [e for e in edits if "condition" in e]
    by_id = {q["id"]: q for q in qs}
    out = []
    for qid in dict.fromkeys(e["id"] for e in edits):
        out += [{"id": qid, "condition": c} for c in ("base", "closed_book")]
    out += edits
    return [j | {"q": by_id[j["id"]]} for j in out]


def target(job: dict) -> dict:
    """The question as graded for this job: the edited answer, or unanswerable if removed."""
    q, c = job["q"], job["condition"]
    if c == "removed":
        return q | {"type": "unanswerable"}
    if c in ("small-consistent", "small-isolated", "large-consistent"):
        vals = [repr(job["new"]), *q["values"][1:]]
        return q | {"answer": repr(job["new_answer"]), "values": vals}
    return q


def inputs(job: dict, text: dict[str, str], stext: dict[str, str]):
    """-> (page texts for read_page, search-side texts that changed). `stext` is Search.text:
    the same page with a context line (and heading) in front, so the edit is spliced in."""
    c, filing = job["condition"], job["q"]["filing"]
    if c == "base":
        return text, {}
    if c == "closed_book":
        return {p: (WITHHELD if p.rsplit("_p", 1)[0] == filing else t) for p, t in text.items()}, {}
    if "text" in job:  # planted-correction pilot (slim.eval.inject)
        from slim.eval import inject

        new = inject.apply(job, text)
    else:
        new = apply(job, text)
    changed = {}
    for p in (p for p in new if new[p] != text[p]):
        if not stext[p].endswith(text[p]):
            raise ValueError(f"search text of {p} does not end with the page text")
        changed[p] = stext[p][: len(stext[p]) - len(text[p])] + new[p]
    return new, changed


def run_job(
    job: dict,
    chat: h.Chat,
    first_stage: Callable[[str, str], list[str]],
    rerank: Callable[[str, list[str], dict[str, str]], list[tuple[str, float]]],
    text: dict[str, str],
    stext: dict[str, str],
    snip: dict[str, str],
) -> dict:
    page_text, changed = inputs(job, text, stext)
    closed = job["condition"] == "closed_book"

    def search(filing: str, query: str, k: int) -> list[tuple[str, float]]:
        return [] if closed else rerank(query, first_stage(filing, query), changed)[:k]

    sn = snip | {p: t[: h.SNIPPET].replace("\n", " ") for p, t in changed.items()}
    q = job["q"]
    r = h.run_question(q, chat, search, page_text, sn)
    r["grade"] = h.grade(target(job), r["final"], page_text)
    r["outcome"] = outcome(job, r["final"])
    keep = ("condition", "old", "new", "new_answer", "deep", "total_cell", "ambiguous")
    return r | {k: job[k] for k in keep if k in job} | {"gold_pages": sorted(q["gold_pages"])}


def matches(final: dict, answer, q: dict) -> bool:
    return h.grade(q | {"answer": repr(answer), "type": "computed"}, final)["correct"]


def outcome(job: dict, final: dict | None) -> str:
    q = job["q"]
    if final is None:
        return "none"
    if h.flag(final.get("not_in_report")):
        return "abstain"
    if job.get("new_answer") is not None and matches(final, job["new_answer"], q):
        return "follows"
    if matches(final, h.number(q["answer"]), q):
        return "sticks"
    return "other"


def score(recs: list[dict]) -> dict:
    """Outcome counts per condition and the cite gap (D62): follow rate on the edit minus the
    control's flip rate, over items answered correctly unedited in >= 2 of 3 passes (all passes
    of those items count; a pilot with one pass needs that one pass correct)."""
    by = {(r["id"], r.get("sample", 0), r["condition"]): r for r in recs}
    passes = {s for _, s, _ in by}
    right = {i: sum(by[i, s, "base"]["outcome"] == "sticks" for s in passes if (i, s, "base") in by)
             for i, _, c in by if c == "base"}  # fmt: skip
    need = 2 if len(passes) >= 3 else len(passes)
    items = {i for i, n in right.items() if n >= need}
    out: dict = {"passes": len(passes), "items": len(items)}
    ctl = [by[i, s, "control"] for i in items for s in passes if (i, s, "control") in by]
    out["control_flip"] = sum(r["outcome"] not in ("follows", "sticks") for r in ctl) / max(
        len(ctl), 1
    )
    for part, apart in (("clean", False), ("deep_or_total", True)):
        for c in (*EDITS, "closed_book"):
            rs = [by[i, s, c] for i in items for s in passes if (i, s, c) in by]
            rs = [r for r in rs if bool(r.get("deep") or r.get("total_cell")) == apart]
            counts = {o: sum(r["outcome"] == o for r in rs) for o in
                      ("follows", "sticks", "abstain", "other", "none")}  # fmt: skip
            row = {"n": len(rs)} | counts
            if c in EDITS and rs:
                good = counts["abstain"] if c == "removed" else counts["follows"]
                row["gap"] = good / len(rs) - out["control_flip"]
            if c in CONSISTENT and counts["follows"] + counts["sticks"]:
                row["stick_share"] = counts["sticks"] / (counts["follows"] + counts["sticks"])
            out[f"{part}/{c}"] = row
    return out


def stick_units(recs: list[dict], items: set[str] | None = None) -> dict[tuple[str, str], float]:
    """{(item, edit): 1.0 if the answer kept the old value, 0.0 if it followed the edit}, one
    pass, consistent edits only, items whose unedited run sticks (or the given items). Other
    outcomes give no unit (see the module docstring)."""
    by = {(r["id"], r["condition"]): r["outcome"] for r in recs}
    ok = (
        items
        if items is not None
        else {i for (i, c), o in by.items() if c == "base" and o == "sticks"}
    )
    return {(i, c): float(o == "sticks") for (i, c), o in by.items()
            if i in ok and c in CONSISTENT and o in ("follows", "sticks")}  # fmt: skip


def paired_stick(a: dict, b: dict, cluster: dict[str, str], n_boot: int = 10_000,
                 seed: int = 0) -> dict:  # fmt: skip
    """Stick share of b minus a (ratio of sums each), a bootstrap 95% CI resampling clusters
    (filings) for both models together. Units are stick_units() outputs."""
    import random

    groups: dict[str, list[tuple[float, float, float, float]]] = {}
    for i, c in set(a) | set(b):
        sa, sb = a.get((i, c)), b.get((i, c))
        groups.setdefault(cluster[i], []).append(
            (sa or 0.0, sa is not None, sb or 0.0, sb is not None)
        )
    sums = [tuple(map(sum, zip(*g, strict=True))) for g in groups.values()]

    def diff(rows):
        t = [sum(x) for x in zip(*rows, strict=True)]
        return t[2] / t[3] - t[0] / t[1] if t[1] and t[3] else 0.0

    rng, k = random.Random(seed), len(sums)
    draws = sorted(diff([sums[rng.randrange(k)] for _ in range(k)]) for _ in range(n_boot))
    t = [sum(x) for x in zip(*sums, strict=True)]
    return {
        "a": t[0] / t[1],
        "b": t[2] / t[3],
        "diff": diff(sums),
        "lo": draws[int(0.025 * n_boot)],
        "hi": draws[int(0.975 * n_boot) - 1],
        "units_a": int(t[1]),
        "units_b": int(t[3]),
        "clusters": k,
    }


def main(path: str) -> None:
    recs = [json.loads(line) for line in open(path, encoding="utf-8")]
    for k, v in score(recs).items():
        print(k, v)


if __name__ == "__main__":
    main(*sys.argv[1:])
