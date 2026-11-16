"""Score a parser's page output against verified gold cells (D22).

Three levels, each counted only on the gold page and on the same copy of the value:
1. found: the value as printed (sign and % placement may differ, no unit conversion);
2. label: the full row label is beside that copy (same row, or only numbers in between);
3. cell: level 2, plus the right column header and the unit caption.

A parse is plain text that may contain HTML or markdown tables. Table rows keep their
cells (HTML colspans are repeated so column indices line up); other lines are one cell.
"""

import html
import re
import unicodedata
from dataclasses import dataclass

_BIDI = re.compile("[‎‏‪-‮⁦-⁩﻿]")
_QUOTES = str.maketrans({"״": '"', "”": '"', "“": '"', "″": '"', "׳": "'", "’": "'"})
_DASHES = str.maketrans({"־": "-", "–": "-", "—": "-", "−": "-"})
_HEB = re.compile("[֐-׿]")
_NUM = re.compile(r"\d")


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", html.unescape(s))
    s = _BIDI.sub("", s).translate(_QUOTES).translate(_DASHES)
    s = re.sub(r"<[^>]+>", " ", s)  # stray inline tags
    s = s.replace("*", "")
    s = re.sub(r"(?<=\d),(?=\d)", "", s)  # thousands separators
    s = re.sub(r"\s+", " ", s).strip()
    return s.strip(" :")


def leaf(path: str) -> str:
    return norm(path.split(" > ")[-1])


def unit_text(caption: str) -> str:
    # unit_caption is 'printed unit (where it is printed)'
    return norm(re.sub(r"\s*\([^()]*\)\s*$", "", caption))


@dataclass
class Value:
    core: str  # digits and decimal point, no separators
    negative: bool
    percent: bool

    @classmethod
    def parse(cls, printed: str) -> "Value":
        p = norm(printed)
        neg = "(" in p or ")" in p or p.startswith("-") or p.endswith("-")
        core = re.sub(r"[^\d.]", "", p)
        return cls(core, neg, "%" in p)

    def finds(self, text: str) -> bool:
        pat = r"(?<![\d.])" + re.escape(self.core) + r"(?![\d]|\.\d)"
        for m in re.finditer(pat, text):
            before, after = text[max(0, m.start() - 2) : m.start()], text[m.end() : m.end() + 2]
            # a hyphen after a Hebrew prefix letter (ב-, ל-) is not a minus sign
            minus = after[:1] == "-" or (before[-1:] == "-" and not _HEB.match(before[:1] or " "))
            signed = "(" in before + after or ")" in before + after or minus
            if self.negative == signed:
                return True
        return False


def rows(parse: str) -> list[list[str]]:
    """Split a parse into rows of normalized cells, in output order."""
    out: list[list[str]] = []
    pos = 0
    for t in re.finditer(r"<table.*?</table>", parse, flags=re.S | re.I):
        out += _lines(parse[pos : t.start()])
        for tr in re.findall(r"<tr.*?</tr>", t.group(0), flags=re.S | re.I):
            cells: list[str] = []
            for attrs, body in re.findall(r"<t[hd]([^>]*)>(.*?)</t[hd]>", tr, flags=re.S | re.I):
                span = re.search(r'colspan\s*=\s*"?(\d+)', attrs)
                cells += [norm(body)] * (int(span.group(1)) if span else 1)
            out.append(cells)
        out.append([])  # table boundary
        pos = t.end()
    out += _lines(parse[pos:])
    return out


def _lines(text: str) -> list[list[str]]:
    out = []
    for line in text.splitlines():
        s = line.strip()
        if re.fullmatch(r"\|?[\s:|-]+\|?", s) and "-" in s:
            continue  # markdown separator row
        if s.startswith("|"):
            cells = s[1:-1] if s.endswith("|") else s[1:]
            out.append([norm(c) for c in cells.split("|")])
        elif s:
            out.append([norm(s)])
    return out


def _numeric_only(row: list[str]) -> bool:
    joined = " ".join(row)
    return bool(_NUM.search(joined)) and not _HEB.search(joined)


def _tight(s: str) -> str:
    # spacing inside words ('ס ה"כ') and mirrored brackets (')הפסד(') are right-to-left
    # rendering artifacts, not reading errors; compare without them
    return re.sub(r"[ ()]", "", s)


def _bare(s: str) -> str:
    return re.sub(r"[\W_]", "", norm(s))


def _has_label(row: list[str], label: str) -> bool:
    if len(row) > 1:
        return any(_tight(c) == _tight(label) for c in row)
    return _tight(label) in _tight(row[0])


@dataclass
class Score:
    found: bool = False
    label: bool = False
    cell: bool = False


def score(parse: str, gold: dict) -> Score:
    v = Value.parse(gold["value_printed"])
    s = Score()
    if gold["kind"] == "paragraph":
        flat = norm(parse)
        s.found = v.finds(flat)
        # same sentence: compare letters and digits only, since the text layer moves
        # punctuation around in right-to-left lines
        s.label = s.found and _bare(gold["row_label"]) in _bare(flat)
        return s
    rs = rows(parse)
    label = leaf(gold["row_label"])
    for i, r in enumerate(rs):
        hits = [j for j, c in enumerate(r) if v.finds(c)]
        if not hits:
            continue
        s.found = True
        if _has_label(r, label):
            row_ok = True
        else:  # a bare number row: its label on a nearby row, only numbers in between
            row_ok = _numeric_only(r) and _near_label(rs, i, label)
        if not row_ok:
            continue
        s.label = True
        if len(r) > 1 and any(_column_ok(rs, i, j, gold) for j in hits):
            s.cell = _tight(unit_text(gold["unit_caption"])) in _tight(norm(parse))
        if s.cell:
            break
    return s


def _near_label(rs: list[list[str]], i: int, label: str) -> bool:
    for step in (-1, 1):
        k = i + step
        while 0 <= k < len(rs) and rs[k] and _numeric_only(rs[k]):
            k += step
        if 0 <= k < len(rs) and rs[k] and _has_label(rs[k], label):
            # a label that wraps onto two lines counts as one
            return True
        if 0 <= k < len(rs) and rs[k] and 0 <= k + step < len(rs) and rs[k + step]:
            pair = (_tight(" ".join(rs[k + step] + rs[k])), _tight(" ".join(rs[k] + rs[k + step])))
            if any(_tight(label) in x for x in pair):
                return True
    return False


def _column_ok(rs: list[list[str]], i: int, j: int, gold: dict) -> bool:
    """The header cells above column j, in the same table, carry the column header."""
    levels = [norm(x) for x in gold["column_header"].split(" > ")]
    above: list[str] = []
    k = i - 1
    while k >= 0 and rs[k] and len(rs[k]) > 1:
        if j < len(rs[k]):
            above.append(rs[k][j])
        k -= 1
    if not any(_tight(levels[-1]) in _tight(c) for c in above):
        return False
    # upper levels (bands) often break across header cells, so match them word by word
    context = _tight(" ".join(" ".join(r) for r in rs[max(0, k - 10) : i]))
    return all(_tight(w) in context for lv in levels[:-1] for w in lv.split())
