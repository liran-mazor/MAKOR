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
Cite gap (D62) per edit condition = follow rate - control flip rate, over questions answered
correctly unedited in >= 2 of 3 passes. `deep` and `total_cell` questions are scored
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
            out[f"{part}/{c}"] = row
    return out


def main(path: str) -> None:
    recs = [json.loads(line) for line in open(path, encoding="utf-8")]
    for k, v in score(recs).items():
        print(k, v)


if __name__ == "__main__":
    main(*sys.argv[1:])
