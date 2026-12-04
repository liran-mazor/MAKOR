"""Number check for synthetic rewrites (D79): every number in a rewrite must appear on its
source page. A rewrite with any number not on the page is dropped.

Both sides go through the same extractor:
- digits of any script (Arabic-Indic, full-width ...) become ASCII; RLM/LRM marks are removed;
- thousands commas go ('1,234,567' -> 1234567); decimals stay ('4.29');
- sign comes from a mark only: '(1,234)', '( 1,234 )', '-1,234' and '−1,234' are negative.
  Parentheses count mirrored too (') 1,234 (': the parser flips them on right-to-left pages)
  and in two broken forms: an empty pair after the number ('648 ( )') and one parenthesis in a
  table cell that holds nothing else ('| ( 12,571 |'). A one- or two-digit integer in
  parentheses outside a table cell ('מצהיר כי: ( 1 ) בחנתי') is a footnote or list marker and
  carries no sign ('| (5) |' stays -5), and neither does a year ('חגעוז (2015) בע"מ'). Words
  set no sign: until 2026-12-03 a loss or profit word within 30 characters did, and it misread
  labels ('הפסדי אשראי חזויים ל-12 חודשים'). 'ב-2025', '2024-2025' and '150%-170%' are not
  minus signs, nor is a spaced dash outside a table cell (a markdown bullet '- 193,020', a
  prefix 'כ - 5,200'); '|  - 257,681' in a cell stays negative;
- only a minus mark in the rewrite is checked: it needs a negative page value. A number with
  no mark matches a page value of either sign, since prose states a table's '(1,234)' in words
  ('הוצאות של 1,234', 'ירד ב-1,234') and the check cannot read words (a known gap: 'רווח של
  1,234' for a loss of 1,234 passes). Two cases match either sign even with a mark: a number
  right after a loss or decline word ('הפסד בסך 350,321', 'ירידה של -5%') and a one- or
  two-digit number in parentheses in prose ('עמד על (11) מיליוני'). On the page, a plain number
  in a table row whose label is a loss ('הפסדים נטו מירידת ערך | 9,435') may be read either
  way, since tables print losses as positive amounts;
- enumerators are not numbers: a one- or two-digit '1.' / '2)' opening a line, and the number
  after 'שאלה' ('שאלה 4');
- '%' / 'אחוז' are dropped (the value is the number);
- a scale word right after the number ('מיליון', 'מיליארד', 'אלף', 'אלפי', 'million' ...);
  a unit header may carry a one-letter prefix ('במיליוני ש"ח');
- dates ('31.12.2025', '31/12/25', '31 בדצמבר 2025') become one canonical date, also in the
  forms the parser leaves in table headers and broken lines: tokens right to left ('2025
  בדצמבר 31', '2022 - בדצמבר 31', '2023 בינואר, 1'), year first ('2025 31 בדצמבר') and a stray
  space in the month word or after its prefix ('14 ב אוקטובר 2024', '12 במר ס 2025'). The
  report's period dates (from the manifest period, '2026_Q3' -> 30.9.2026; the same day a year
  earlier, 30.9.2025; the previous quarter end, 30.6.2026; the prior year-end, 31.12.2025; and
  1 January of the report year and of the year before, the opening balances) and their years
  may be stated even when the page does not print them; any other date must be on the page.
  A date with no year ('ליום 31 בדצמבר') passes when one of those dates has its day and month;
- digits glued to Latin letters ('Q1', 'IFRS17', 'A3B') are identifiers, not numbers.

Matching is strict, since the prompts ask for numbers exactly as printed: same value, same
scale word, no rounding and no unit conversion (sign: see above). A page number with its own
scale word needs that word, on the number itself or stated once anywhere in the rewrite as the
unit of a list ('הסכומים במיליוני ש"ח: 69, 234 ו-201'); a page number without one (a table
under an 'אלפי ש"ח' header) may carry no word or a scale word that the page itself prints
somewhere (its unit header). Numbers spelled as Hebrew words ('שלושה') are not checked (a
known gap: 'שלושה מיליארד' passes unseen).

Changed 2026-12-03 (D83): the first version dropped 44% of the full run's rewrites, almost all
for a page layout it could not read (dates printed right to left, negatives stated in words).
"""

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass

SCALE_WORDS = {
    "מיליארד": 1e9, "מיליארדי": 1e9, "מליארד": 1e9, "billion": 1e9, "billions": 1e9,
    "מיליון": 1e6, "מיליוני": 1e6, "מליון": 1e6, "מליוני": 1e6, "million": 1e6, "millions": 1e6,
    "מיליונים": 1e6, "מיליארדים": 1e9,
    "אלף": 1e3, "אלפי": 1e3, "אלפים": 1e3, "thousand": 1e3, "thousands": 1e3,
}  # fmt: skip
MONTHS = {
    "ינואר": 1, "פברואר": 2, "מרס": 3, "מרץ": 3, "אפריל": 4, "מאי": 5, "יוני": 6, "יולי": 7,
    "אוגוסט": 8, "ספטמבר": 9, "אוקטובר": 10, "נובמבר": 11, "דצמבר": 12,
}  # fmt: skip
_BIDI = dict.fromkeys(map(ord, "‎‏‪‫‬‭‮⁦⁧⁨⁩"))
_MON = "|".join(sorted(MONTHS, key=len, reverse=True))
# a Hebrew month may carry a one-letter prefix: בדצמבר, לדצמבר, מדצמבר, ודצמבר
_DATE_HE = re.compile(rf"(?<!\d)(\d{{1,2}})\s+(?:[בלמוה]-?)?({_MON})\s*,?\s+(\d{{4}})(?!\d)")
_DATE_NUM = re.compile(r"(?<![\d.,/])(\d{1,2})([./])(\d{1,2})\2(\d{4}|\d{2})(?![\d/]|\.\d)")
# The same Hebrew date as the parser leaves it in table headers and broken lines (groups d, m,
# y): a stray space in the month word or after its prefix ('14 ב אוקטובר 2024', '12 במר ס
# 2025'), tokens right to left ('2025 בדצמבר 31', '2022 - בדצמבר 31', '2023 בינואר, 1') and
# year first ('2025 31 בדצמבר'). Tried after _DATE_HE, on text it left unclaimed.
_MON_T = "|".join(" ?".join(k) for k in sorted(MONTHS, key=len, reverse=True))
_PFX_T = r"(?:[בלמוה] ?-? ?)?"
_DATE_ALT = [
    re.compile(p)
    for p in (
        rf"(?<!\d)(?P<d>\d{{1,2}})\s+{_PFX_T}(?P<m>{_MON_T})\s*,?\s*\.?\s*(?P<y>\d{{4}})(?!\d)",
        rf"(?<![\d.,/])(?P<y>\d{{4}})\s*[-־]?\s*{_PFX_T}(?P<m>{_MON_T})\s*,?\s+(?P<d>\d{{1,2}})"
        r"(?!\d|[.,/]\d)",
        rf"(?<![\d.,/])(?P<y>\d{{4}})\s+(?P<d>\d{{1,2}})\s+{_PFX_T}(?P<m>{_MON_T})(?![א-ת])",
    )
]
_DAY_MON = re.compile(rf"\s+(?:[בלמוה]-?)?({_MON})(?![א-ת])")  # after a day: '31 בדצמבר', no year
_NUM = re.compile(r"(?<![\d.,])\d{1,3}(?:,\d{3})+(?:\.\d+)?(?!\d)|(?<![\d.])\d+(?:\.\d+)?")
_LOSS = ("הפסד", "גירעון", "שלילי")
_PROFIT = ("רווח", "הרוויח", "הרווח")
# a loss or decline word right before the number: 'הפסד בסך 350,321', 'ההפסדים לכ - 83,668',
# 'ירידה של 6'. Tables print such amounts either way, so the sign is not checked.
_LOSS_RIGHT = re.compile(
    r"(?<![א-ת])[ובלמהכש]{0,2}(?:הפסד(?:ים|י)?|ירידה|ירידת|קיטון|גירעון)"
    r"(?:\s+(?:נטו|בסך|של|לכ|לכדי|כ|ב|ל|בכ))*\s*[-־]?\s*\Z"
)
_CLOSE = re.compile(r"\s*\)")
_SCALE_ALT = "|".join(sorted(SCALE_WORDS, key=len, reverse=True))
_SCALE = re.compile(r"\s*-?\s*(" + _SCALE_ALT + r")(?![א-תa-z])", re.IGNORECASE)
# a unit header may carry a one-letter prefix: 'במיליוני ש"ח', 'באלפי ש"ח'
_SCALE_ANY = re.compile(r"(?<![א-תa-z])[בלמוהכ]?(" + _SCALE_ALT + r")(?![א-תa-z])", re.IGNORECASE)
# enumerators, not values: '1.' / '2)' opening a line (after spaces, '-', '*', '#', '>'),
# and a number right after 'שאלה' ('**שאלה 4:**')
_ENUM_LINE = re.compile(r"[ \t*#>-]*")
_ENUM_AFTER = re.compile(r"[.)](?:\s|$)")
_ENUM_WORD = re.compile(r"שאלה\s*(?:מס['׳]?\s*)?[-־]?\s*\Z")


@dataclass(frozen=True)
class Num:
    value: float  # absolute value as printed, before any scale word
    decimals: int  # digits after the point as printed
    scale: float | None  # from a scale word right after it, else None
    raw: str
    date: tuple[int, int, int] | None = None  # (year, month, day) for a date
    sign: int = 0  # -1 from a minus mark (parentheses, '-'); 0 = no mark
    loose: bool = False  # matches a page value of either sign (loss word, prose '(11)')
    month: int | None = None  # set when the number is the day of a date with no year ('31 בדצמבר')


def normalize(text: str) -> str:
    """Any-script digits -> ASCII, bidi marks out, NBSP and thin spaces -> space."""
    out = []
    for c in text.translate(_BIDI):
        if c.isdigit() and not c.isascii():
            d = unicodedata.digit(c, None)
            out.append(str(d) if d is not None else c)
        elif c in "   ":
            out.append(" ")
        else:
            out.append(c)
    return "".join(out)


def _year(y: str) -> int:
    return int(y) if len(y) == 4 else 2000 + int(y)


def cue(text: str) -> int:
    """-1 for a loss word only, +1 for a profit word only, else 0 (a table row's label)."""
    loss, profit = any(w in text for w in _LOSS), any(w in text for w in _PROFIT)
    return -1 if loss and not profit else 1 if profit and not loss else 0


def _sign(s: str, a: int, b: int) -> int:
    """-1 if the number at s[a:b] carries a minus mark (parentheses or a minus sign), else 0."""
    i = a - 1
    while i >= 0 and s[i] == " ":
        i -= 1
    j = b
    while j < len(s) and s[j] == " ":
        j += 1
    left = s[i] if i >= 0 else ""
    right = s[j] if j < len(s) else ""
    if left + right in ("()", ")("):  # ') 1,234 (': mirrored by the parser on an RTL page
        k = i - 1
        while k >= 0 and s[k] == " ":
            k -= 1
        tok = s[a:b]  # a footnote marker '(1)' or a year '(2009) בע"מ', not an amount
        plain = tok.isdigit() and (len(tok) <= 2 or (len(tok) == 4 and 1900 <= int(tok) <= 2100))
        return 0 if plain and (k < 0 or s[k] not in "|") else -1
    paren = ("(", ")")
    if len(s[a:b]) > 2 and (left in paren or right in paren):  # an amount, not a '1 )' marker
        k = i - 1
        while k >= 0 and s[k] == " ":
            k -= 1
        m = j + 1
        while m < len(s) and s[m] == " ":
            m += 1
        before = s[k] if k >= 0 else ""  # the characters around left and right
        after = s[m] if m < len(s) else ""
        if right == "(" and after == ")":  # the pair printed after the number: '648 ( )'
            return -1
        # one parenthesis lost, the cell holds nothing else: '| ( 12,571 |', '| 241,092 ) |'
        if (left in paren and before == right == "|") or (right in paren and left == after == "|"):
            return -1
    if i >= 0 and s[i] in "-−":
        k = i - 1
        while k >= 0 and s[k] == " ":
            k -= 1
        if i == a - 1:  # glued: '-5%', '−1,234'; not 'ב-2025', '2024-2025' or '150%-170%'
            if s[i] == "−" or k < i - 1 or k < 0 or not (s[k].isalnum() or s[k] == "%"):
                return -1
        elif k >= 0 and s[k] == "|":  # spaced, alone in a table cell: '|  - 257,681'
            return -1
        # spaced elsewhere: a markdown bullet '- 193,020' or a prefix 'כ - 5,200'
    return 0


def extract(text: str) -> list[Num]:
    """Every number and date in the text, in order of appearance."""
    s = normalize(text)
    found: list[tuple[int, Num]] = []
    taken = [False] * len(s)

    def claim(a: int, b: int) -> None:
        for i in range(a, b):
            taken[i] = True

    for m in _DATE_HE.finditer(s):
        d, mon, y = int(m[1]), MONTHS[m[2]], int(m[3])
        if 1 <= d <= 31:
            found.append((m.start(), Num(0.0, 0, None, m[0], (y, mon, d))))
            claim(m.start(), m.end())
    for rx in _DATE_ALT:
        for m in rx.finditer(s):
            if any(taken[m.start() : m.end()]) or not 1 <= int(m["d"]) <= 31:
                continue
            date = (int(m["y"]), MONTHS[m["m"].replace(" ", "")], int(m["d"]))
            found.append((m.start(), Num(0.0, 0, None, m[0], date)))
            claim(m.start(), m.end())
    for m in _DATE_NUM.finditer(s):
        if any(taken[m.start() : m.end()]):
            continue
        d, mon = int(m[1]), int(m[3])
        if 1 <= d <= 31 and 1 <= mon <= 12:
            found.append((m.start(), Num(0.0, 0, None, m[0], (_year(m[4]), mon, d))))
            claim(m.start(), m.end())
    for m in _NUM.finditer(s):
        a, b = m.start(), m.end()
        if any(taken[a:b]):
            continue
        before = s[a - 1] if a else ""
        after = s[b] if b < len(s) else ""
        if (before.isascii() and before.isalpha()) or (after.isascii() and after.isalpha()):
            continue  # Q1, IFRS17, 3M: identifiers
        line = s[s.rfind("\n", 0, a) + 1 : a]
        if _ENUM_LINE.fullmatch(line) and _ENUM_AFTER.match(s, b) and len(m[0]) <= 2:
            continue  # '1.' / '2)' numbering a list line
        if _ENUM_WORD.search(s[max(0, a - 12) : a]) and len(m[0]) <= 2:
            continue  # 'שאלה 4': numbering a question
        tok = m[0].replace(",", "")
        dec = len(tok.split(".")[1]) if "." in tok else 0
        sm = _SCALE.match(s, b)
        scale = SCALE_WORDS[sm[1].lower()] if sm else None
        raw = m[0] + (sm[0] if sm else "")
        sign = _sign(s, a, b)
        prose_paren = (
            sign == 0 and len(m[0]) <= 2 and re.search(r"\(\s*\Z", s[max(0, a - 3) : a])
            and _CLOSE.match(s, b)
        )  # fmt: skip
        loose = bool(prose_paren or _LOSS_RIGHT.search(s[max(0, a - 40) : a]))
        dm = _DAY_MON.match(s, b) if tok.isdigit() and 1 <= int(tok) <= 31 else None
        month = MONTHS[dm[1]] if dm else None
        found.append((a, Num(float(tok), dec, scale, raw, sign=sign, loose=loose, month=month)))
    return [n for _, n in sorted(found, key=lambda x: x[0])]


@dataclass
class PageNumbers:
    values: set[tuple[float, float | None, int]]  # (value, scale word, sign); one per sign allowed
    dates: set[tuple[int, int, int]]
    years: set[int]
    scales: set[float]  # scale words printed anywhere on the page (unit headers)

    @classmethod
    def of(cls, text: str, allowed: Iterable[tuple[int, int, int]] = ()) -> "PageNumbers":
        """`allowed`: dates (year, month, day) a rewrite may state, in any form and with their
        years, though the page does not print them: the report's period dates (period_dates)."""
        vals: set[tuple[float, float | None, int]] = set()
        dates: set[tuple[int, int, int]] = set()
        for line in text.split("\n"):
            row_loss = False
            if line.lstrip().startswith("|"):  # table row: the label is in another cell
                label = " ".join(c for c in line.split("|") if not re.search(r"\d", c))
                row_loss = cue(label) == -1
            for n in extract(line):
                if n.date:
                    dates.add(n.date)
                    continue
                signs = {n.sign or 1} | ({-1} if row_loss else set())
                vals |= {(n.value, n.scale, sg) for sg in signs}
        scales = {SCALE_WORDS[m.lower()] for m in _SCALE_ANY.findall(normalize(text))}
        dates |= set(allowed)
        return cls(vals, dates, {d[0] for d in dates}, scales)


def matches(n: Num, page: PageNumbers, stated: Iterable[float] = ()) -> bool:
    """`stated`: the scale words the rewrite states anywhere (the unit it gives once for a list)."""
    if n.date:
        return n.date in page.dates
    if n.decimals == 0 and n.scale is None and n.value in page.years:
        return True  # a year that the page prints inside a date
    if n.month and any(d[1:] == (n.month, n.value) for d in page.dates):
        return True  # '31 בדצמבר' with no year: the page prints a date on that day
    for v, sc, sg in page.values:
        if v != n.value or (n.sign < 0 and sg > 0 and not n.loose):
            continue  # only a minus mark is checked: it needs a negative page value
        if sc is not None and (n.scale == sc or (n.scale is None and sc in stated)):
            return True
        if sc is None and (n.scale is None or n.scale in page.scales):
            return True
    return False


def period_end(period: str) -> tuple[int, int, int]:
    """(year, month, day) a report period ends on, from the manifest's `period` column:
    '2026_Q3' -> (2026, 9, 30), '2025_FY' -> (2025, 12, 31), '2026_H1' -> (2026, 6, 30)."""
    year, part = period.split("_")
    month = {"Q1": 3, "Q2": 6, "Q3": 9, "Q4": 12, "H1": 6, "H2": 12, "FY": 12}[part.upper()]
    day = _QEND[month]
    return int(year), month, day


_QEND = {3: 31, 6: 30, 9: 30, 12: 31}


def period_dates(period: str) -> set[tuple[int, int, int]]:
    """The dates a rewrite of this report may state without the page printing them: its own
    period end, the same day a year earlier, the prior year-end, 1 January of the report year
    and of the year before (opening balances), and (quarter or half-year reports) the previous
    quarter end. '2026_Q3' -> 30.9.2026, 30.9.2025, 30.6.2026, 31.12.2025, 1.1.2026, 1.1.2025;
    '2025_FY' -> 31.12.2025, 31.12.2024, 1.1.2025, 1.1.2024."""
    y, m, d = period_end(period)
    out = {(y, m, d), (y - 1, m, d), (y - 1, 12, 31), (y, 1, 1), (y - 1, 1, 1)}
    if not period.upper().endswith("FY"):
        py, pm = (y, m - 3) if m > 3 else (y - 1, 12)
        out.add((py, pm, _QEND[pm]))
    return out


def check(
    rewrite: str, page_text: str | PageNumbers, allowed: Iterable[tuple[int, int, int]] = ()
) -> list[str]:
    """The numbers in the rewrite not found on the page (raw text); [] means it passes.
    `allowed`: the report's period dates (period_dates), allowed with their years."""
    page = page_text if isinstance(page_text, PageNumbers) else PageNumbers.of(page_text, allowed)
    stated = {SCALE_WORDS[m.lower()] for m in _SCALE_ANY.findall(normalize(rewrite))}
    return [n.raw for n in extract(rewrite) if not matches(n, page, stated)]
