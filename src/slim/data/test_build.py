"""Assemble D71's sealed test set from the checked drafts in data/processed/test_drafts/.

Same steps as dev (`slim.data.dev_grow`): drops go, fixes are applied, answers are recomputed at
full precision, and rows are picked by the locked mix, round-robin over filings, in draft order
(never by any model's results). On top of the checker's drops, Liran's strict rule (2026-11-26)
drops every row the checker passed but flagged against D15's two-table rule (`STRICT`), and
a third check of the assembled set (2026-11-26) drops 27 more against the same rule, listed by
file and question in the private `review_drops.csv` (values read from running text are kept).

The mix is D71's (one page 46, two pages 86, unanswerable 58, cross-company 40) minus Clal's
share: Clal is dropped (its Q3 2026 report was not out in time). `<stem>_extra.csv` drafts are
the one-page rows added after the strict drops; `<stem>_extra2.csv` replace the third-check drops.

The output stays private (gitignored); only its SHA-256 goes in DATA_CARD.

    uv run python -m slim.data.test_build          # dry run: counts per segment
    uv run python -m slim.data.test_build --write  # data/processed/test/*.csv + sha256
"""

import csv
import hashlib
import sys
from collections import defaultdict

from slim.data import dev_grow as g

DRAFTS = g.ROOT / "data" / "processed" / "test_drafts"
OUT = g.ROOT / "data" / "processed" / "test"
MIX = {"one_page": 44, "two_pages": 82, "unanswerable": 56, "cross_company": 40}
STRICT = {  # (draft stem, 1-based row): why it fails the spirit of D15
    ("libra_2026_Q3", 1): "same line, two period tables of one note (a growth rate)",
    ("libra_2026_Q3", 2): "same line, two period tables of one note (a growth rate)",
    ("menoraholdings_2026_Q3", 2): "same line, two period tables of one note (a growth rate)",
    ("benleumi_2026_Q3", 2): "same row, two period tables on one page (a growth rate)",
    ("morgemel_2026_Q3", 1): "adjusted box sits directly under the results table",
    ("morgemel_2026_Q3", 6): "denominator is also a sum of rows in the same table",
    ("ibi_2026_Q3", 1): "both values side by side in one segment table",
    ("ibi_2026_Q3", 2): "both values in one segment table",
    ("ibi_2026_Q3", 4): "both values in one row of the segment note",
    ("max_2026_Q3", 3): "both values in one row of the segment note",
    ("max_2026_Q3", 4): "both values in one segment table",
    ("tase_2026_Q3", 5): "an unlabeled cash-flow subtotal equals the denominator",
}


REVIEW = {(r["file"], r["question"]) for r in g.read(DRAFTS / "review_drops.csv")}


def checked(draft) -> list[dict]:
    """g.checked, minus the strict and third-check drops (rows keep their draft order)."""
    rows = g.checked(draft)
    chk = g.read(draft.with_name(draft.stem + ".check.csv")) if rows else []
    kept = [c for c in chk if c["verdict"].strip() != "drop" and 0 < int(c["row"])]
    return [r for r, c in zip(rows, kept, strict=True)
            if (draft.stem, int(c["row"])) not in STRICT
            and (r.get("file", ""), r["question"]) not in REVIEW]  # fmt: skip


def main(write: bool) -> None:
    pool = defaultdict(list)
    for p in sorted(DRAFTS.glob("*.csv")):
        if not p.name.endswith(".check.csv"):
            for r in checked(p):
                pool[g.segment(r)].append(r)
    chosen = {s: g.pick(pool[s], n, "files" if s == "cross_company" else "file")
              for s, n in MIX.items()}  # fmt: skip
    for s, rs in chosen.items():
        print(f"{s}: {len(rs)} of {MIX[s]} (pool {len(pool[s])})")
    if not write:
        return
    head, xhead = list(g.read(g.DEV)[0]), list(g.read(g.CROSS)[0])
    single, cross, n = [], [], 1
    for s in ("one_page", "two_pages", "unanswerable"):
        for r in chosen[s]:
            alts = [r[c] for c in ("page_1", "page_2") if "|" in r[c]]
            r |= {"id": f"T{n}", "verified": "model"}
            if r["type"] != "unanswerable":
                r["answer"] = g.exact(r["formula"], r["answer"])
            r |= {c: g.primary(r[c]) for c in ("page_1", "page_2")}
            if alts:
                r["notes"] += f"; same value also printed on pages {', '.join(alts)}"
            single.append({k: r.get(k, "") for k in head})
            n += 1
    for i, r in enumerate(chosen["cross_company"], 1):
        if r["type"] in ("sum", "gap", "avg"):
            r["answer"] = g.exact(r["formula"], r["answer"])
        cross.append({k: r.get(k, "") for k in xhead} | {"id": f"TX{i}", "verified": "model"})
    OUT.mkdir(parents=True, exist_ok=True)
    sums = []
    for name, rows, fields in (("test_questions.csv", single, head),
                               ("test_cross_company.csv", cross, xhead)):  # fmt: skip
        path = OUT / name
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        sums.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {name}")
    (OUT / "sha256.txt").write_text("\n".join(sums) + "\n")
    print(f"single {len(single)} + cross {len(cross)} = {len(single) + len(cross)}")
    print("\n".join(sums))


if __name__ == "__main__":
    main("--write" in sys.argv)
