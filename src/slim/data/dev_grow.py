"""Assemble D69's dev growth from the checked drafts in data/processed/drafts/.

Each draft CSV (<stem>.csv computed, <stem>_unans.csv unanswerable, cross_<group>.csv) has a
second model's check next to it (<draft>.check.csv: verdict pass / fix / drop, fixed_fields as
JSON). Drops go; fixes are applied. Rows are then picked by the locked mix, round-robin over
filings so no filing dominates, in draft order (never by any model's results):
one page 37, two pages 33, unanswerable 35, cross-company 20.

    uv run python -m slim.data.dev_grow          # dry run: counts per segment and filing
    uv run python -m slim.data.dev_grow --write  # append to the dev CSVs (verified="model")
"""

import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DRAFTS = ROOT / "data" / "processed" / "drafts"
DEV = ROOT / "data" / "dev_questions.csv"
CROSS = ROOT / "data" / "dev_cross_company.csv"
MIX = {"one_page": 37, "two_pages": 33, "unanswerable": 35, "cross_company": 20}


def read(p: Path) -> list[dict]:
    return list(csv.DictReader(p.open(encoding="utf-8-sig")))


def checked(draft: Path) -> list[dict]:
    """Draft rows with the check applied; a row with no check is left out."""
    chk = draft.with_name(draft.stem + ".check.csv")
    if not chk.exists():
        return []
    rows, out = read(draft), []
    for c in read(chk):
        i = int(c["row"]) - 1
        if c["verdict"].strip() == "drop" or not 0 <= i < len(rows):
            continue
        r = dict(rows[i])
        if c["verdict"].strip() == "fix":
            r |= {k: str(v) for k, v in json.loads(c["fixed_fields"] or "{}").items() if k in r}
        r["notes"] = (r.get("notes", "") + f"; second-model check: {c['verdict']}").strip("; ")
        out.append(r)
    return out


ARITH = re.compile(r"^[\d\s.,()+\-*/]+$")


def exact(formula: str, answer: str) -> str:
    """The formula evaluated at full precision (6 significant digits). Gold answers rounded to
    2 decimals can sit more than the grader's 0.5% from the exact value (0.68 vs 0.6764), so an
    exact answer would be marked wrong. Non-arithmetic formulas keep their answer."""
    f = formula.split("=")[0].replace("×", "*").replace("÷", "/").replace("−", "-")
    f = re.sub(r"(?<=\d),(?=\d{3})", "", f)
    if not ARITH.match(f):
        return answer
    try:
        v = eval(f, {"__builtins__": {}})  # noqa: S307 (digits and operators only)
    except (SyntaxError, ZeroDivisionError, TypeError):
        return answer
    return plain(v)


def plain(v: float) -> str:
    """Full value, never in exponent form, at least 6 significant digits."""
    s = f"{v:.6f}" if abs(v) >= 1 else f"{float(f'{v:.6g}'):.12f}"
    return s.rstrip("0").rstrip(".") if "." in s else s


def primary(page: str) -> str:
    """'58|14' -> '58' (the harness reads one gold page per cell for one-report questions)."""
    return page.split("|")[0].strip()


def segment(r: dict) -> str:
    if r.get("segment") == "cross_company":
        return "cross_company"
    if r["type"] == "unanswerable":
        return "unanswerable"
    return "one_page" if primary(r["page_1"]) == primary(r["page_2"]) else "two_pages"


def pick(rows: list[dict], n: int, key: str) -> list[dict]:
    """Round-robin over filings (draft order within each), up to n rows."""
    by = defaultdict(list)
    for r in rows:
        by[r[key]].append(r)
    out, queues = [], list(by.values())
    while len(out) < n and any(queues):
        for q in queues:
            if q and len(out) < n:
                out.append(q.pop(0))
    return out


def main(write: bool) -> None:
    pool = defaultdict(list)
    for p in sorted(DRAFTS.glob("*.csv")):
        if p.name.endswith(".check.csv"):
            continue
        for r in checked(p):
            pool[segment(r)].append(r)
    chosen = {
        s: pick(pool[s], n, "files" if s == "cross_company" else "file") for s, n in MIX.items()
    }
    for s, rs in chosen.items():
        print(f"{s}: {len(rs)} of {MIX[s]} (pool {len(pool[s])})")
    if not write:
        return
    dev, cross = read(DEV), read(CROSS)
    nid = max(int(r["id"]) for r in dev) + 1
    xid = max(int(r["id"][1:]) for r in cross) + 1
    for s in ("one_page", "two_pages", "unanswerable"):
        for r in chosen[s]:
            alts = [r[c] for c in ("page_1", "page_2") if "|" in r[c]]
            r |= {"id": str(nid), "verified": "model"}
            if r["type"] != "unanswerable":
                r["answer"] = exact(r["formula"], r["answer"])
            r |= {c: primary(r[c]) for c in ("page_1", "page_2")}
            if alts:
                r["notes"] += f"; same value also printed on pages {', '.join(alts)}"
            dev.append({k: r.get(k, "") for k in dev[0]})
            nid += 1
    for r in chosen["cross_company"]:
        if r["type"] in ("sum", "gap", "avg"):
            r["answer"] = exact(r["formula"], r["answer"])
        cross.append({k: r.get(k, "") for k in cross[0]} | {"id": f"X{xid}", "verified": "model"})
        xid += 1
    for path, rows in ((DEV, dev), (CROSS, cross)):
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(f"dev {len(dev)} + cross {len(cross)} = {len(dev) + len(cross)}")


if __name__ == "__main__":
    main("--write" in sys.argv)
