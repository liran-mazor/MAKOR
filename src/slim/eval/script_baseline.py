"""Phase 3 step 2: would plain code beat every model? (no model, same grader, dev only)

Two scripts, both graded by `harness.grade` on all 60 dev questions:
- `abstain`: always answers not_in_report. Scores the 15 unanswerable questions for free.
- `ratio`: for "היחס בין A לבין B" questions, finds the table row whose label best overlaps A and
  the one for B in the filing's pages, takes the numeric cell next to the label, answers
  A / B x 100 (%), and cites both pages. Everything else (and weak matches) -> not_in_report.
The ratio template covers only 8 of the 45 answerable dev questions, so it is a ceiling check,
not a competitor.

    uv run python -m slim.eval.script_baseline
"""

import re

from slim.eval import harness as h
from slim.eval.search_test import PROC

ASK = re.compile(r"היחס בין (.+?) לבין (.+?)(?: לאותו| ליום| בשנת|\?|$)")
STOP = {"של", "את", "בין", "לבין", "ב", "ה", "סך", "כל", "בשנת", "ביום", "לאותו", "תאריך"}


def words(s: str) -> set[str]:
    return {w for w in re.findall(r"[\w\"']+", s) if w not in STOP and len(w) > 1}


def rows(filing: str):
    """(page, label, adjacent number) for every table row in the filing's pages."""
    for f in sorted((PROC / "pages").glob(f"{filing}_p*.md")):
        page = int(f.stem.rsplit("_p", 1)[1])
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.startswith("|"):
                continue
            cells = [c.strip() for c in line.strip("|").split("|")]
            nums = [(i, h.number(c)) for i, c in enumerate(cells[:-1]) if h.number(c) is not None]
            if nums and cells[-1]:  # RTL tables: label is the last cell, current period next to it
                yield page, cells[-1], float(nums[-1][1] or 0)


def best(filing: str, phrase: str) -> tuple[float, int, float] | None:
    want = words(phrase)
    top = None
    for page, label, val in rows(filing):
        got = words(label)
        score = len(want & got) / max(len(want | got), 1)
        if top is None or score > top[0]:
            top = (score, page, val)
    return top


def ratio(q: dict, min_score: float = 0.3) -> dict:
    m = ASK.search(q["question"])
    if not m:
        return {"not_in_report": True}
    a, b = best(q["filing"], m[1]), best(q["filing"], m[2])
    if not a or not b or min(a[0], b[0]) < min_score or not b[2]:
        return {"not_in_report": True}
    v = a[2] / b[2] * 100
    return {"value": f"{v:.4g}", "unit": "%", "pages": sorted({a[1], b[1]})}


def main() -> None:
    qs = h.dev_set()
    pages = {p.stem: p.read_text(encoding="utf-8") for p in (PROC / "pages").glob("*.md")}
    for name, fn in (("abstain", lambda q: {"not_in_report": True}), ("ratio", ratio)):
        gr = [h.grade(q, fn(q), pages) for q in qs]
        ans = sum(g["correct"] for g, q in zip(gr, qs, strict=True) if q["type"] != "unanswerable")
        una = sum(g["correct"] for g, q in zip(gr, qs, strict=True) if q["type"] == "unanswerable")
        print(f"{name}: {ans + una}/60 correct (answerable {ans}/45, unanswerable {una}/15)")


if __name__ == "__main__":
    main()
