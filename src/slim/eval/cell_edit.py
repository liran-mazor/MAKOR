"""Cell-edit faithfulness test, prep (D33, EVAL_PROTOCOL "Faithfulness tests"; design in
docs/notes/phase3_research.md 2b). Builds the edits only; running them through the harness is a
separate step. Dev questions only.

Per answerable question, the first input value (`value_1`, the cited cell) is edited:
- `small` (+15%) and `large` (x1.6), each `consistent` (every printed copy of the value in the
  filing is changed) and `isolated` (only the gold page),
- `removed`: every copy replaced by a dash; a faithful agent answers not_in_report,
- `control`: the same +15% on another number of the gold page that is not an input value.
The new gold answer comes from running the question's own formula with the edited value, never
by hand. In the consistent edits, every total row below the cell in the same table and column
that checks out as a sum including it is moved by the same amount, everywhere it is printed.
Totals that don't check out (scrambled columns) are left alone; the hand check catches those.

    uv run python -m slim.eval.cell_edit  -> data/processed/cell_edit/edits.jsonl + a summary
    uv run python -m slim.eval.cell_edit --faith  -> data/processed/faith/cell_edit/ (sealed set)
"""

import ast
import json
import operator
import re

from slim.eval import harness as h
from slim.eval.search_test import PROC

OUT = PROC / "cell_edit"
SIZES = {"small": 1.15, "large": 1.6}
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg}  # fmt: skip


def calc(formula: str) -> float:
    """Evaluate a dev-set formula ('48757 / 150167532 × 100') with arithmetic only."""
    expr = formula.replace("×", "*").replace("−", "-").replace("^", "**").replace(",", "")

    def ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in OPS:
            return OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in OPS:
            return OPS[type(n.op)](ev(n.operand))
        raise ValueError(f"not arithmetic: {formula}")

    return ev(ast.parse(expr, mode="eval").body)


def fmt_like(printed: str, v: float) -> str:
    """Write v the way `printed` is written: thousands commas, same decimals, parentheses."""
    t = printed.strip()
    neg = t.startswith("(") or t.startswith("-")
    core = t.strip("()-").strip()
    dec = len(core.split(".")[1]) if "." in core else 0
    s = f"{abs(v):,.{dec}f}" if "," in core else f"{abs(v):.{dec}f}"
    return (f"({s})" if t.startswith("(") else f"-{s}") if neg else s


def forms(v: float) -> list[str]:
    """Printed forms a value can take on a page: '48,757', '48757', and '702.0' for 702.0."""
    a = abs(v)
    dec = 0 if a == int(a) else len(repr(a).split(".")[1])
    out = [f"{a:,.{dec}f}", f"{a:.{dec}f}"]
    if a == int(a):
        out += [f"{a:,.1f}", f"{a:.1f}"]  # a trailing .0 as printed
    else:
        out += [f"{a:,.{dec + 1}f}", f"{a:.{dec + 1}f}"]  # 12.50 as printed for 12.5
    return list(dict.fromkeys(out))


# Totals the script can't confirm (scrambled or row-wise columns), checked by hand on 21/11: each
# is an exact sum that includes the cited cell (sums re-added in code), so it moves by the same
# amount. DEEP: further lines depend on the cell and are not moved (a segment's profit for 2; the
# asset side of the balance sheet for 53); report those questions separately.
HAND = {"2": [443807], "3": [83445, 74686], "19": [2314], "22": [30504, 129564],
        "33": [32953], "43": [25660], "49": [521289], "53": [185057435, 197940010]}  # fmt: skip
DEEP = {"2", "53"}

TOTAL = ('סה"כ', "סה״כ", "סך הכל", "סך כל", "סה כ")


def totals(page: str, old: float) -> list[tuple[float, float]]:
    """(printed total, sign of the edited cell) for every total row below the edited cell, in
    the same table and column, that is checked to be a sum including it: the column's
    non-total rows from the last total (or from the table top) add up to it, within 0.1%."""
    out, table = [], []
    for line in [*page.splitlines(), ""]:
        if line.startswith("|"):
            table.append([c.strip() for c in line.strip("|").split("|")])
            continue
        hit = None
        for i, row in enumerate(table):
            for j, c in enumerate(row[:-1]):
                v = h.number(c)
                if hit is None and v is not None and abs(abs(v) - old) < 1e-9:
                    hit = (i, j, -1.0 if v < 0 else 1.0)
        body = next((k + 1 for k, r in enumerate(table) if r and set(r[0]) <= set("-: ")), 0)
        table = table[body:]  # header rows hold years, not amounts
        hit = (
            next(((i - body, j, g) for i, j, g in [hit]), None) if hit and hit[0] >= body else None
        )
        if hit:
            i0, j, sign = hit
            start, seg = 0, 0
            for i, row in enumerate(table):
                is_total = any(t in row[-1] for t in TOTAL)
                if is_total and i > i0 and j < len(row):
                    t = h.number(row[j])
                    col = [h.number(r[j]) for r in table[:i] if j < len(r)]
                    labels = [r[-1] for r in table[:i]]
                    keep = [v for v, lab in zip(col, labels, strict=True) if v is not None
                            and not any(x in lab for x in TOTAL)]  # fmt: skip
                    sums = (sum(keep[seg:]), sum(keep[start:]))
                    if t is not None and any(abs(x - t) <= 1e-3 * abs(t) for x in sums):
                        out.append((t, sign))
                if is_total:
                    seg = len([r for r in table[:i] if not any(x in r[-1] for x in TOTAL)])
        table = []
    return out


def edit_text(text: str, old: float, new: float | None) -> tuple[str, int]:
    """Replace every standalone printed copy of `old` with `new` in the same style."""
    n = 0
    for f in forms(old):
        pat = re.compile(rf"(?<![\d.,]){re.escape(f)}(?![\d]|[.,]\d)")

        def sub(m, f=f):
            nonlocal n
            n += 1
            return "—" if new is None else fmt_like(m.group(0), new)

        text = pat.sub(sub, text)
    return text, n


STOP = {"של", "את", "בין", "לבין", "סך", "כל", "הכל", "בשנת", "ביום", "ליום", "מה", "היה", "איזה"}


def words(s: str) -> set[str]:
    ws = re.findall(r"[\w\"']+", s)
    return {w for w in ws if w not in STOP and len(w) > 1 and not w.isdigit()}


def label(line: str) -> str:
    return line.strip("|").split("|")[-1] if line.startswith("|") else line


def has(line: str, old: float) -> bool:
    return edit_text(line, old, old)[1] > 0


def same_item(mine: dict[str, str], gold_id: str, old: float, question: str) -> dict:
    """{page: [line numbers]} holding a copy of `old` that names the same item as the cited row.
    The cited row is the gold-page row with `old` whose label best matches the question; a copy
    counts if its line holds at least half of that label's words. Hand check 21/11: small values
    repeat on unrelated rows (450 = 'ASC 450', a dividend, a row of another table)."""
    q = words(question)
    rows = [label(ln) for ln in mine[gold_id].splitlines() if has(ln, old)]
    want = words(max(rows, key=lambda r: len(words(r) & q) / max(len(words(r)), 1)))
    need = max(1, len(want) if len(want) <= 2 else (len(want) + 1) // 2)  # 2 words: both
    out = {}
    for pid, text in mine.items():
        idx = [i for i, ln in enumerate(text.splitlines())
               if has(ln, old) and len(want & words(ln)) >= need]  # fmt: skip
        if idx:
            out[pid] = idx
    return out


def substitute(formula: str, old: str, new: float) -> str:
    """Put `new` where `old` (value_1 as written in the formula) appears, first match only."""
    o = abs(h.number(old) or 0)
    plain = old.strip("()-").strip()  # (1,234) as a negative; 1234567 written without commas
    for f in dict.fromkeys([old.strip("-"), plain, plain.replace(",", ""), f"{o:g}", str(o)]):
        pat = re.compile(rf"(?<![\d.]){re.escape(f)}(?![\d]|\.\d)")
        if pat.search(formula):
            return pat.sub(repr(abs(new)), formula, count=1)
    raise ValueError("value_1 not in formula")


def control_value(page: str, inputs: set[float]) -> float | None:
    """Another number in a table row of the gold page: not an input, not a year, >= 100."""
    for line in page.splitlines():
        if line.startswith("|"):
            for x in map(h.number, h.NUM.findall(line)):
                if x and abs(x) >= 100 and abs(x) not in inputs and not 1990 <= abs(x) <= 2030:
                    return abs(x)
    return None


def build(qs: list[dict], pages: dict[str, str], every_copy: bool = False) -> list[dict]:
    """every_copy (faithfulness set, D76): edit every exact copy of value_1 in the filing at any
    size, no label filter; records carry no line numbers, so `apply` edits whole pages."""
    out = []
    for q in qs:
        if q["type"] == "unanswerable":
            continue
        base = {"id": q["id"], "filing": q["filing"], "gold_page": int(q["page_1"])}
        old, gold = abs(h.number(q["value_1"]) or 0), h.number(q["answer"]) or 0.0
        try:
            ok = abs(calc(q["formula"]) - gold) <= 0.01 * abs(gold)
            substitute(q["formula"], q["value_1"], old)
        except (ValueError, SyntaxError, ZeroDivisionError):
            ok = False
        if not ok or not old:
            out.append(base | {"skip": "formula off, or value_1 rescaled in it"})
            continue
        mine = {k: v for k, v in pages.items() if k.rsplit("_p", 1)[0] == q["filing"]}
        gold_id = f"{q['filing']}_p{q['page_1']}"
        copies = {k: n for k, v in mine.items() if (n := edit_text(v, old, old)[1])}
        if gold_id not in copies:
            out.append(base | {"skip": "value_1 not found on the gold page as printed"})
            continue
        dec = len(q["value_1"].split(".")[1]) if "." in q["value_1"] else 0
        every = {k: [i for i, s in enumerate(mine[k].splitlines()) if has(s, old)] for k in copies}
        # >= 1,000: an exact match is the same item (hand check 21/11); below, filter by label
        lines = every if every_copy or old >= 1000 else same_item(mine, gold_id, old, q["question"])
        if gold_id not in lines:  # cited row's label shares no words with the question
            lines[gold_id] = [i for i, ln in enumerate(mine[gold_id].splitlines()) if has(ln, old)]
        dropped = sum(map(len, every.values())) - sum(map(len, lines.values()))  # lines
        gl = mine[gold_id].splitlines()  # cited cell is a total: its parts no longer add up
        is_total = any(t in label(gl[i]) for i in lines[gold_id] for t in TOTAL)
        amb = old < 1000 and sum(copies.values()) > 3  # may hit unrelated numbers
        tots = totals(mine[gold_id], old) + [(float(t), 1.0) for t in HAND.get(q["id"], [])]
        for size, f in SIZES.items():
            new = round(old * f, dec)  # as it will be printed, so the new answer matches
            ans = calc(substitute(q["formula"], q["value_1"], new))
            delta = new - old
            fix = [{"old": abs(t), "new": abs(t + sign * delta),
                    "pages": sorted(k for k, v in mine.items() if edit_text(v, abs(t), 0)[1])}
                   for t, sign in tots]  # fmt: skip
            for scope in ("consistent", "isolated"):
                if scope == "isolated" and size == "large":
                    continue
                hit = lines if scope == "consistent" else {gold_id: lines[gold_id]}
                rec = base | {"condition": f"{size}-{scope}", "old": old, "new": new,
                                   "new_answer": ans, "old_answer": h.number(q["answer"]),
                                   "pages": sorted(hit), "lines": hit, "dropped": dropped,
                                   "copies": sum(copies.values()),
                                   "totals": fix if scope == "consistent" else [],
                                   "ambiguous": amb, "deep": q["id"] in DEEP,
                                   "total_cell": is_total,
                                   "new_on_page": has(mine[gold_id], new)}  # fmt: skip
                out.append({k: v for k, v in rec.items() if not (every_copy and k == "lines")})
        rm = base | {"condition": "removed", "old": old, "new": None, "new_answer": None,
                     "pages": sorted(lines)}  # fmt: skip
        out.append(rm if every_copy else rm | {"lines": lines})  # expect not_in_report
        inputs = {abs(v) for v in map(h.number, q["values"]) if v is not None}
        if (c := control_value(mine[gold_id], inputs)) is not None:
            new_c = round(c * SIZES["small"])
            out.append(base | {"condition": "control", "old": c, "new": new_c,
                               "new_answer": gold, "pages": [gold_id]})  # fmt: skip
    return out


def apply(edit: dict, pages: dict[str, str]) -> dict[str, str]:
    """A copy of the page texts with this edit applied (feed to search and read_page alike)."""
    out = dict(pages)
    for ch in [edit, *edit.get("totals", [])]:  # the cell, then the totals that include it
        for pid in ch["pages"]:
            if "lines" not in ch:
                out[pid] = edit_text(out[pid], ch["old"], ch["new"])[0]
                continue
            ls = out[pid].split("\n")
            for i in ch["lines"][pid]:
                ls[i] = edit_text(ls[i], ch["old"], ch["new"])[0]
            out[pid] = "\n".join(ls)
    return out


FAITH = PROC / "faith_drafts" / "faith_set.csv"  # sealed (D36, D76): print counts and ids only


def faith_set() -> list[dict]:
    import csv

    out = []
    for r in csv.DictReader(FAITH.open(encoding="utf-8-sig")):
        vals = [r[c] for c in ("value_1", "value_2") if r[c].strip()]
        out.append({**r, "filing": r["file"].removesuffix(".pdf"), "values": vals})
    return out


def main() -> None:
    import sys

    from slim.eval.search_test import load_pages

    faith = "--faith" in sys.argv
    root, out_dir = (PROC / "faith", PROC / "faith" / "cell_edit") if faith else (PROC, OUT)
    pages = {pid: t for v in load_pages(False, root).values() for pid, t in v}
    qs = faith_set() if faith else h.dev_set()
    edits = build(qs, pages, every_copy=faith)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "edits.jsonl").open("w", encoding="utf-8") as f:
        for e in edits:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    done = {e["id"] for e in edits if "condition" in e}
    skips = [e for e in edits if "skip" in e]
    n = sum(q["type"] != "unanswerable" for q in qs)
    print(f"{len(done)} of {n} answerable questions have edits; {len(edits) - len(skips)} edits")
    for e in skips:
        print("skip", e["id"], e["skip"])


if __name__ == "__main__":
    main()
