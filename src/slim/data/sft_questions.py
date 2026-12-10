"""SFT practice question pool (D24.1, phase 5 step 3): questions only; the teacher solves them
later.

Three writers in equal thirds (Liran, 2026-12-08, after the writer contest, W&B makor-harness
36c0a6d72b00): Gemma-4-31B, DeepSeek-V4-Pro, Qwen3.5-397B-A17B, each on one pinned fp8 provider,
no fallbacks, thinking off, as in the contest. Pages: table pages of the 15 D52 training reports
(held-out reports, dev, test, sealed, faithfulness and paper-3 fresh-test files never), the contest
pages excluded. The contest prompt, with three changes: the company is written as a placeholder that
code fills with its Hebrew name (the contest's main failure), the type mix follows dev (about 70%
two-value computed, 30% unanswerable, a few cross-period; no plain lookups), and several questions
per type. Gold answers are computed by code from the cited cells; code checks as in the contest; a
round trip by GLM-5.3-Flash (outside every writer family), first validated against GLM-5.1's
verdicts on the contest questions.

Pages are shuffled (seed 0) and visited in rounds: round r gives page i to writer (i + r) % 3, so
writers stay in equal thirds and a page's later questions are de-duplicated against its earlier
ones.

    uv run python -m slim.data.sft_questions validate      # GLM-5.3-Flash on the contest questions
    uv run python -m slim.data.sft_questions write --pages 72 [--round 0]
    uv run python -m slim.data.sft_questions check
    uv run --extra track python -m slim.data.sft_questions pool [--wandb]
"""

import collections
import csv
import json
import os
import random
import re
import sys
import urllib.error
from concurrent.futures import ThreadPoolExecutor

from slim.data import context_lines as cl
from slim.data import rerank_train_data as rt
from slim.data import writer_contest as wc
from slim.data.rerank_questions import _norm

POOL = os.environ.get("QPOOL", "sft_questions")  # grpo_questions: the GRPO pool (2026-12-09)
OUT = rt.PROC / POOL
SFT = rt.PROC / "sft_questions" / "pool.jsonl"  # the GRPO pool never repeats these
WRITERS = {  # contest pins (writer_contest.WRITERS)
    "gemma-4-31b": ("google/gemma-4-31b-it", "deepinfra/fp8"),
    "deepseek-v4-pro": ("deepseek/deepseek-v4-pro", "deepinfra/fp8"),
    "qwen3.5-397b": ("qwen/qwen3.5-397b-a17b", "deepinfra/fp8"),
}
NAMES = list(WRITERS)
CHECKER = ("z-ai/glm-5.3-flash", "z-ai/fp8")
CAP = float(os.environ.get("SFT_SPEND_CAP", "14"))  # $, whole task incl. validation
SEED, TOL = (0 if POOL == "sft_questions" else 1), 0.01
MIX = {"computed": 0.65, "cross_period": 0.05, "unanswerable": 0.30}  # final pool, as dev
PH = "<COMPANY>"
PROMPT_V = 3 if POOL == "sft_questions" else 4  # 4: v3 + the page's SFT questions to avoid
# prompt versions: 1: pilot (72 calls); 2: audit gates' rules (60); 3: 6 computed + 1 unanswerable

WRITER = """\
You write practice questions for an analyst agent over Hebrew financial reports (TASE filings).
Below is one page of the annual report for 2024 of {company}. Write exactly {n} questions about
this report, in Hebrew: {counts}.

Types:
- "computed": combines TWO DIFFERENT items printed on the page for the same period (a ratio,
  a difference, a sum, a share in percent, a per-unit figure). Each computed question uses a
  different pair of figures, and the two items belong together (a part and its total, two
  lines of one statement); no arbitrary combinations of unrelated rows.
- "cross_period": the SAME item in TWO DIFFERENT periods or dates printed on the page (a
  change, a growth rate in percent).
- "unanswerable": a question an analyst could ask about this company, close to this page's
  subject, that the report does not answer: a period the report does not cover, or a count,
  breakdown or detail the report does not give. Its only correct answer is "not in the report".
  Ask for something a full annual report would not contain at all (not a breakdown that another
  note of the report may hold), about 2024 or 2023; never just shift the year (another year, a
  prior-year balance). Each unanswerable question asks about something different.

Rules:
- Every figure must be printed on the page exactly. Copy it as printed in "value", with its row
  label and column header as printed.
- Write the company name as the placeholder {ph} (code replaces it with the company's name), and
  name the item, the period or date, and the segment or consolidated/company-only view when it
  matters, so each question has one right answer in the whole report.
- Ask as a person would, in your own words: do not copy the row label word for word.
- Never mention page numbers, table numbers, note numbers or "this page".
- Prefer figures and pairs that make financial sense. Skip figures you cannot tie to one row,
  column and period with confidence.
- In a difference or ratio, cell a is the item the question names first (a - b, a / b).
  A change over time is later minus earlier; a decline ("בכמה ירד") is asked as a positive
  amount (earlier minus later).
- When the question says "סך כל", the figure is the grand total row, not a sub-total.
- When both figures are percentages, ask for the change in percentage points ("בנקודות אחוז"),
  formula a - b, never a relative change of two percentages.
- A unit in percent needs "* 100" in the formula.
- Do not compute the answer: code computes it from your cells and formula.

Output: JSON lines only, one object per question, nothing else:
{{"type": "computed", "cells": [{{"row": "<row label>", "column": "<column header>", \
"value": "<figure as printed>"}}, {{...}}], "formula": "<arithmetic on a and b, the cells in \
order, e.g. a / b * 100>", "unit": "<unit of the answer>", "question": "<Hebrew question with \
{ph}>"}}
For "unanswerable", "cells": [], "formula": "" and add "missing": "<what the report lacks, \
in English>".
{avoid}
=== page ===
{page}
"""
AVOID = """
Questions already asked about this page; write different ones, on other figures or pairs:
{qs}
"""


def _company(c: str) -> str:
    return cl.COMPANY_HE[c]


def _counts(two_years: bool, v: int = PROMPT_V) -> dict[str, int]:
    comp, unans = (6, 1) if v >= 3 else (4, 2)
    return {"computed": comp, "cross_period": 1 if two_years else 0, "unanswerable": unans}


def _spent() -> float:
    """All this task has spent, from the saved call records (so the cap holds across runs)."""
    fs = [f for f in OUT.rglob("*.json")
          if f.parent.name in ("check", "validate") or f.parent.parent.name == "raw"]  # fmt: skip
    return sum(json.loads(f.read_text("utf-8")).get("cost", 0) for f in fs)


def _arm() -> None:
    wc.CAP = CAP
    wc.SPEND["usd"] = _spent()
    print(f"spent so far ${wc.SPEND['usd']:.4f}, cap ${CAP}")


# ---------- checker validation on the contest questions ----------


def validate(*args: str) -> None:
    """GLM-5.3-Flash on the exact contest listings (same ids and order); agreement with GLM-5.1."""
    _arm()
    d = OUT / "validate"
    d.mkdir(parents=True, exist_ok=True)
    ps = [p for p in wc._pages(False) if not (d / f"{p['page_id']}.json").exists()]

    def one(p):
        old = json.loads((wc.OUT / "check" / f"{p['page_id']}.json").read_text("utf-8"))
        qs = {(w, t): s["question"] for w in wc.WRITERS for t, s in wc.slots(w, p).items()
              if s["checks"].get("schema")}  # fmt: skip
        listing = "\n".join(f"{i}: {qs[tuple(wt)]}" for i, wt in old["ids"].items())
        r = wc.call(*CHECKER, wc.CHECK.format(page=wc._text(p["page_id"]), questions=listing),
                    reasoning={"enabled": True}, max_tokens=16000)  # fmt: skip
        r["ids"] = old["ids"]
        (d / f"{p['page_id']}.json").write_text(json.dumps(r, ensure_ascii=False), "utf-8")
        return p["page_id"], r["cost"], r["provider"], r["finish"]

    with ThreadPoolExecutor(8) as ex:
        for res in ex.map(one, ps):
            print(*res)
    agree = _agreement()
    (OUT / "validate_report.json").write_text(json.dumps(agree, indent=1), "utf-8")
    print(json.dumps(agree, indent=1))


def _verdicts(chk: dict, p: dict) -> dict:
    got = {}
    for a in wc._parse(chk["text"]):
        if a.get("id") in chk["ids"]:
            got[tuple(chk["ids"][a["id"]])] = a
    out = {}
    for w in wc.WRITERS:
        for t, s in wc.slots(w, p).items():
            if not s["checks"].get("schema"):
                continue
            a = got.get((w, t))
            if t == "unanswerable":
                ok = bool(a) and a.get("answer") is None
            else:
                ans = rt._num(a["answer"]) if a and a.get("answer") is not None else None
                ok = bool(a) and wc._same(ans, s.get("answer"))
            out[(w, t)] = ok
    return out


def _agreement() -> dict:
    n = agree = both_pass = old_only = new_only = 0
    by: dict[str, list[int]] = {}
    for p in wc._pages(False):
        old = _verdicts(
            json.loads((wc.OUT / "check" / f"{p['page_id']}.json").read_text("utf-8")), p
        )
        new = _verdicts(
            json.loads((OUT / "validate" / f"{p['page_id']}.json").read_text("utf-8")), p
        )
        for k, v in old.items():
            same = v == new[k]
            n, agree = n + 1, agree + same
            both_pass += v and new[k]
            old_only += v and not new[k]
            new_only += new[k] and not v
            kind = "unanswerable" if k[1] == "unanswerable" else "answerable"
            by.setdefault(kind, []).append(int(same))
    po = agree / n
    p_old = (both_pass + old_only) / n
    p_new = (both_pass + new_only) / n
    pe = p_old * p_new + (1 - p_old) * (1 - p_new)
    chk = list((OUT / "validate").glob("*.json"))
    return {"questions": n, "agreement": po, "kappa": (po - pe) / (1 - pe),
            "both_pass": both_pass, "glm51_only": old_only, "flash_only": new_only,
            "pass_rate_glm51": p_old, "pass_rate_flash": p_new,
            "by_kind": {k: sum(v) / len(v) for k, v in by.items()},
            "usd": sum(json.loads(f.read_text("utf-8"))["cost"] for f in chk),
            "providers": sorted({str(json.loads(f.read_text("utf-8"))["provider"])
                                 for f in chk})}  # fmt: skip


# ---------- pages, writing, checks ----------


def pages() -> list[dict]:
    """Table pages of the 15 training reports, as the contest's rule but 2023 not required (the
    cross-period question is asked only where both years are printed); contest pages excluded."""
    cl.use_train()
    contest = {p["page_id"] for p in wc._pages(False)}
    out = []
    for r in csv.DictReader(rt.LABELS.open(encoding="utf-8")):
        f = r["file"].removesuffix(".pdf")
        if r["kind"] != "table" or f.split("_")[0] in rt.HELD_OUT or r["page_id"] in contest:
            continue
        assert r["period"] == "2024_FY", r  # training reports only (D52)
        if cl.garbled(r):
            continue
        t = wc._text(r["page_id"])
        if 1500 <= len(t) <= 7000 and "2024" in t and len(re.findall(r"\d[\d,.]{2,}", t)) >= 15:
            out.append({"page_id": r["page_id"], "company": r["company"], "report": f,
                        "two_years": "2023" in t})  # fmt: skip
    out.sort(key=lambda p: p["page_id"])
    random.Random(SEED).shuffle(out)
    used = collections.Counter(p for p, v in _prior()[0].items() for _ in v)
    out.sort(key=lambda p: used[p["page_id"]])  # stable: GRPO starts on pages SFT used least
    return out


def _job_path(rnd: int, p: dict):
    return OUT / "raw" / f"r{rnd}" / f"{p['page_id']}.json"


def write(*args: str) -> None:
    a = list(args)
    n = int(a[a.index("--pages") + 1]) if "--pages" in a else None
    rnd = int(a[a.index("--round") + 1]) if "--round" in a else 0
    _arm()
    ps = pages()[:n]
    jobs = [(i, p, rnd) for i, p in enumerate(ps) if not _job_path(rnd, p).exists()]
    with ThreadPoolExecutor(12) as ex:
        for res in ex.map(_write_one, jobs):
            print(*res)
    print(f"total spent ${wc.SPEND['usd']:.4f}")


def _write_one(job: tuple) -> tuple:
    i, p, rnd = job
    w = NAMES[(i + rnd) % 3]
    cnt = _counts(p["two_years"])
    counts = ", ".join(f'{k} "{t}"' for t, k in cnt.items() if k)
    old = _prior()[0].get(p["page_id"], [])
    avoid = AVOID.format(qs="\n".join(f"- {q['question']}" for q in old)) if old else ""
    prompt = WRITER.format(company=_company(p["company"]), n=sum(cnt.values()), counts=counts,
                           ph=PH, page=wc._text(p["page_id"]), avoid=avoid)  # fmt: skip
    r = wc.call(*WRITERS[w], prompt, reasoning={"enabled": False}, max_tokens=4000)
    r |= {"writer": w, "round": rnd, "page": p, "prompt_v": PROMPT_V}
    _job_path(rnd, p).parent.mkdir(parents=True, exist_ok=True)
    _job_path(rnd, p).write_text(json.dumps(r, ensure_ascii=False), "utf-8")
    return w, p["page_id"], round(r["cost"], 5), r["provider"], r["out"], r["finish"]


def _safe_write(job: tuple) -> tuple:
    """A provider error after the retries skips the page (a rerun retries it); the cap stops."""
    try:
        return _write_one(job)
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
        return "skipped", job[1]["page_id"], type(e).__name__, getattr(e, "code", None)


TARGET = 8000  # pool size; per writer a third, per type the dev mix


def full(*args: str) -> None:
    """Rounds over all pages in chunks; a writer stops once its usable questions fill its share
    of every type; the whole run stops at the cap (SFT_SPEND_CAP) or when every writer is done."""
    _arm()
    ps, chunk = pages(), 120
    need = {t: round(TARGET / 3 * m) for t, m in MIX.items()}
    for rnd in range(3):
        for start in range(0, len(ps), chunk):
            have = collections.Counter((r["writer"], r["type"]) for r in table() if r["usable"])
            done = {w for w in NAMES if all(have[(w, t)] >= n for t, n in need.items())}
            print(f"round {rnd} page {start}: done {sorted(done)}, spent ${wc.SPEND['usd']:.2f}")
            if len(done) == 3:
                return
            jobs = [(i, ps[i], rnd) for i in range(start, min(start + chunk, len(ps)))
                    if NAMES[(i + rnd) % 3] not in done
                    and not _job_path(rnd, ps[i]).exists()]  # fmt: skip
            try:
                with ThreadPoolExecutor(8) as ex:
                    for res in ex.map(_safe_write, jobs):
                        print(*res, flush=True)
            except RuntimeError as e:  # spend cap
                print("stopped:", e)
                return


def _fill(q: str, company: str) -> tuple[str, str]:
    """Placeholder -> the company's Hebrew name; how the company got into the question."""
    name = _company(company)
    for ph in (PH, "<company>", "{COMPANY}", "[COMPANY]", "COMPANY"):
        if ph in q:
            return q.replace(ph, name), "placeholder"
    if any(x in q + " " for x in wc.ALIAS[company]):
        return q, "named"
    return f"ב{name}, {q}", "prefixed"


def questions(raw: dict, earlier: list[dict]) -> list[dict]:
    """A writer call -> its questions with code checks (as writer_contest.slots, several per type).
    `earlier`: questions already written on this page in earlier rounds, for the duplicate check."""
    p, w = raw["page"], raw["writer"]
    text, ntext = wc._text(p["page_id"]), _norm(wc._text(p["page_id"]))
    want, out, seen = _counts(p["two_years"], raw.get("prompt_v", 1)), [], list(earlier)
    have = dict.fromkeys(want, 0)
    for q in wc._parse(raw["text"]):
        t = q.get("type")
        if t not in want or have[t] >= want[t]:
            continue
        have[t] += 1
        question, how = _fill(str(q.get("question", "")), p["company"])
        cells = q.get("cells") or []
        s = {"id": f"{p['page_id']}-r{raw['round']}-{t[:2]}{have[t]}", "writer": w,
             "report": p["report"], "page": p["page_id"], "type": t, "question": question,
             "cells": cells if isinstance(cells, list) else [],
             "formula": str(q.get("formula", "")),
             "unit": str(q.get("unit", "")), "missing": str(q.get("missing", "")),
             "gold": None, "company_fill": how, "checks": {}}  # fmt: skip
        c = s["checks"]
        need = 0 if t == "unanswerable" else 2
        c["schema"] = (isinstance(cells, list) and len(cells) == need and
                       all(isinstance(x, dict) and x.get("value") for x in cells) and
                       bool(re.search(r"[֐-׿]{3}", question)))  # fmt: skip
        if not c["schema"]:
            out.append(s)
            continue
        vals = [str(x["value"]) for x in cells]
        c["on_page"] = all(_norm(v) and _norm(v) in ntext for v in vals) and all(
            sum(x in text for x in wc._words(str(y.get("row", ""))))
            >= 0.5 * max(1, len(wc._words(str(y.get("row", ""))))) for y in cells)  # fmt: skip
        if t == "unanswerable":
            c["computes"] = bool(s["missing"].strip())
        else:
            nums = [wc._num(v) for v in vals]
            s["gold"] = None if None in nums else wc._calc(s["formula"], nums)
            c["computes"] = s["gold"] is not None
        cols = [str(x.get("column", "")) + " " + str(x.get("row", "")) for x in cells]
        ys, qy = [wc._years(x) for x in cols], wc._years(question)
        ok = all(y <= qy for y in ys) and (bool(qy) or t != "unanswerable")
        rows = [_norm(str(x.get("row", ""))) for x in cells]
        if t == "computed":
            ok &= rows[0] != rows[1] and (not (ys[0] and ys[1]) or ys[0] == ys[1])
        if t == "cross_period":
            ok &= (ys[0] != ys[1]) if (ys[0] and ys[1]) else _norm(cols[0]) != _norm(cols[1])
        c["period"] = ok
        c["company"] = any(x in question + " " for x in wc.ALIAS[p["company"]])
        _gates(s, text)
        g = wc._grams(question)
        key = sorted(map(_norm, vals))
        c["not_dup"] = not any(
            (vals and key == o["key"]) or len(g & o["g"]) / max(1, len(g | o["g"])) >= 0.7
            for o in seen)  # fmt: skip
        seen.append({"key": key, "g": g})
        out.append(s)
    return out


CODE = ("schema", "on_page", "computes", "period", "company", "not_dup",
        "direction", "decline", "pct_change", "unit_scale", "not_year_shift")  # fmt: skip
STOP = {"של", "את", "על", "בין", "לבין", "מתוך", "סך", "כל", "הכל", "ליום", "בדצמבר", "שנת",
        "לשנה", "שהסתיימה", "ביום", "מהו", "מה", "היה", "היחס", "שיעור", "כמה", "בכמה",
        "סה"}  # fmt: skip
DECLINE = re.compile(r"ירידה|ירד|קיטון|קטנה|קטנו|הצטמצמ|פחתה|פחתו")  # not פחת: depreciation
PCT_UNIT = re.compile(r"%|אחוז|percent", re.I)
SHIFT = re.compile(r"השנה הקודמת|שנה קודמת|אשתקד|תחילת השנה|יתרת פתיחה|prior[- ]year|previous year"
                   r"|opening balance", re.I)  # fmt: skip
PRINTED = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _stem(w: str) -> str:
    for _ in range(2):
        if len(w) > 3 and w[0] in "והבלמשכ":
            w = w[1:]
    if len(w) > 4 and w[-2:] in ("ים", "ות"):
        w = w[:-2]
    return w


def _toks(s: str) -> list[str]:
    return [_stem(w) for w in re.findall(r"[א-ת]{2,}", s.replace('"', "").replace("״", ""))
            if w not in STOP]  # fmt: skip


def _first(formula: str) -> str | None:
    m = re.search(r"[ab]", formula.replace("abs", ""))
    return m.group(0) if m else None


def _own(cells: list[dict]) -> list[set[str]] | None:
    """The words that tell the two cells apart (row, else row and column); None if none do."""
    for part in (("row",), ("row", "column")):
        ts = [set(_toks(" ".join(str(c.get(k, "")) for k in part))) for c in cells]
        own = [ts[0] - ts[1], ts[1] - ts[0]]
        if own[0] and own[1]:
            return own
    return None


def _hit(w: str, o: set[str]) -> bool:
    return w in o or (len(w) >= 4 and any(len(x) >= 4 and x[:4] == w[:4] for x in o))


def _pos(q: list[str], o: set[str], start: int = 0) -> int | None:
    return next((i for i in range(start, len(q)) if _hit(q[i], o)), None)


def _named_first(question: str, cells: list[dict]) -> str | None:
    """Which cell ('a' or 'b') the question names first; None when unsure."""
    own, q = _own(cells), _toks(question)
    if own is None:
        return None
    pos = [_pos(q, o) for o in own]
    if None in pos or pos[0] == pos[1]:
        return None
    return "a" if pos[0] < pos[1] else "b"


TOTAL = re.compile(r'סך|סה"כ|סה״כ|total', re.I)
SHARE = re.compile(r"אחוז|שיעור|חלק|נתח|מהווה|מהוות")
DENOM = ("מתוך", "מסך", "ביחס", "לבין", "לעומת", "חלקי", "סך")  # raw words before the denominator


def _denominator(question: str, cells: list[dict]) -> str | None:
    """Which cell the question divides by: in a share, the one total among the two cells; else
    the cell named first after a 'from / relative to / and' word; None when unsure."""
    tot = [bool(TOTAL.search(str(c.get("row", "")) + " " + str(c.get("column", ""))))
           for c in cells]  # fmt: skip
    if SHARE.search(question) and tot[0] != tot[1]:
        return "a" if tot[0] else "b"
    own = _own(cells)
    if own is None:
        return None
    raw = re.findall(r"[א-ת]{2,}", question.replace('"', "").replace("״", ""))
    keep = [i for i, w in enumerate(raw) if w not in STOP]  # raw index of each _toks token
    q = _toks(question)
    for i, w in enumerate(raw):
        if w in DENOM or (w.startswith("מ") and w[1:] in ("סך",)):
            k = next((j for j, r in enumerate(keep) if r > i), None)
            if k is None:
                continue
            pos = [_pos(q, o, k) for o in own]
            if pos[0] is not None and (pos[1] is None or pos[0] < pos[1]):
                return "a"
            if pos[1] is not None:
                return "b"
    nf = _named_first(question, cells)
    return None if nf is None else ("b" if nf == "a" else "a")


def _second(formula: str) -> str | None:
    """The variable right after the first '/' (the denominator)."""
    m = re.search(r"/\(*(?:abs\()?([ab])", formula)
    return m.group(1) if m else None


def _printed(text: str) -> list[tuple[float, int]]:
    out = []
    for m in PRINTED.findall(text):
        x = rt._num(m)
        if x is not None and not (2000 <= x <= 2030 and "." not in m and "," not in m):
            out.append((x, len(m.split(".")[1]) if "." in m else 0))
    return out


def _gates(s: dict, text: str) -> None:
    """The hand-audit gates (2026-12-08, Liran's audit of 50 pilot questions)."""
    c, t, q, f = s["checks"], s["type"], s["question"], s["formula"].replace(" ", "")
    for k in CODE[6:]:
        c[k] = True
    s["direction_checked"] = True  # False only where a direction applies and the code is unsure
    if t == "unanswerable":
        ys = wc._years(q)
        c["not_year_shift"] = ys <= {"2024", "2023"} and not SHIFT.search(q + " " + s["missing"])
        return
    if s["gold"] is None:
        return
    vals = [str(x["value"]) for x in s["cells"]]
    is_pct = [("%" in v or "%" in str(x.get("row", "")) + str(x.get("column", "")))
              for v, x in zip(vals, s["cells"], strict=True)]  # fmt: skip
    rel = "/" in f and "-" in f or bool(re.search(r"/[ab]\)?-1", f))
    # 3. two percentages: only a percentage-point difference
    if all(is_pct) and rel:
        c["pct_change"] = False
    if all(is_pct) and "נקודות אחוז" in q and f not in ("a-b", "b-a"):
        c["pct_change"] = False
    # 4. unit in percent needs * 100 (a ratio is fixed by appending it)
    pts = all(is_pct) and "/" not in f
    if PCT_UNIT.search(s["unit"]) and "100" not in f and not pts:
        if "/" in f:
            s["formula"] = f"({s['formula']}) * 100"
            s["gold"] = s["gold"] * 100
            s["unit_fix"] = True
        else:
            c["unit_scale"] = False
    # 1. direction: the first operand of a difference or ratio is the item named first
    dec = bool(DECLINE.search(q))
    if "-" in f or "/" in f:
        first = _first(f)
        if t == "computed":  # unsure passes, tagged (Liran, 2026-12-08); reversed is rejected
            if "/" in f and "-" not in f:  # ratio or share: the question's denominator
                exp, got = _denominator(q, s["cells"]), _second(f)
            else:  # difference: the item named first is the minuend
                exp, got = _named_first(q, s["cells"]), first
            s["direction_checked"] = exp is not None
            c["direction"] = exp is None or exp == got
        elif not dec:  # cross-period: later minus earlier
            ys = [max(wc._years(str(x.get("column", "")) + " " + str(x.get("row", ""))) or {""})
                  for x in s["cells"]]  # fmt: skip
            later = "a" if ys[0] > ys[1] else "b" if ys[1] > ys[0] else None
            s["direction_checked"] = later is not None
            c["direction"] = later is None or later == first
    # 2. decline wording: the gold is a positive magnitude
    if dec and s["gold"] < 0:
        c["decline"] = False
    # 5. the answer is printed on the page: a lookup, kept but outside the computed quota
    g = s["gold"]
    if any(round(abs(g), d) == abs(x) for x, d in _printed(text) if x):
        s["type"] = "lookup"


def _code_ok(s: dict) -> bool:
    return all(s["checks"].get(k) for k in CODE)


def _all_raw() -> list[dict]:
    return [json.loads(f.read_text("utf-8")) for f in sorted((OUT / "raw").glob("r*/*.json"))]


def _key(s: dict) -> dict:
    return {"key": sorted(map(_norm, [str(x["value"]) for x in s["cells"]])),
            "g": wc._grams(s["question"])}  # fmt: skip


def _qnorm(q: str) -> str:
    return re.sub(r"[^\w]", "", q)


_PRIOR: list = []


def _prior() -> tuple[dict[str, list[dict]], set[str]]:
    """For the GRPO pool: the SFT pool's questions by page, and their normalized texts."""
    if not _PRIOR:
        by: dict[str, list[dict]] = {}
        if POOL != "sft_questions":
            for line in SFT.open(encoding="utf-8"):
                r = json.loads(line)
                by.setdefault(r["page"], []).append(r)
        _PRIOR.append((by, {_qnorm(r["question"]) for v in by.values() for r in v}))
    return _PRIOR[0]


def _by_page() -> dict[str, list[dict]]:
    """page -> its question records in round order; earlier rounds, and for the GRPO pool the
    SFT pool's questions on the page, feed the duplicate check (same figures or near-same text);
    a question whose normalized text is in the SFT pool anywhere is a duplicate too."""
    prior, texts = _prior()
    out: dict[str, list[dict]] = {}
    for raw in sorted(_all_raw(), key=lambda r: r["round"]):
        pid = raw["page"]["page_id"]
        prev = [_key(s) for s in prior.get(pid, []) + out.get(pid, []) if s["cells"] is not None
                and (s.get("checks") or {}).get("schema", True)]  # fmt: skip
        qs = questions(raw, prev)
        for s in qs:
            if s["checks"].get("schema") and _qnorm(s["question"]) in texts:
                s["checks"]["not_dup"] = False
        out.setdefault(pid, []).extend(qs)
    return out


def _check_path(qid_prefix: str):
    return OUT / "check" / f"{qid_prefix}.json"


def check(*args: str) -> None:
    """One GLM-5.3-Flash call per writer call: the page and its code-passing questions, shuffled."""
    _arm()
    jobs = []
    for qs in _by_page().values():
        for rnd in sorted({s["id"].split("-r")[-1].split("-")[0] for s in qs}):
            batch = [s for s in qs if f"-r{rnd}-" in s["id"] and _code_ok(s)]
            key = f"{qs[0]['page']}-r{rnd}"
            if batch and not _check_path(key).exists():
                jobs.append((key, batch))

    def one(job):
        key, batch = job
        batch = list(batch)
        random.Random(key).shuffle(batch)
        ids = {f"q{i + 1:02d}": s["id"] for i, s in enumerate(batch)}
        listing = "\n".join(f"q{i + 1:02d}: {s['question']}" for i, s in enumerate(batch))
        r = wc.call(*CHECKER, wc.CHECK.format(page=wc._text(batch[0]["page"]), questions=listing),
                    reasoning={"enabled": True}, max_tokens=16000)  # fmt: skip
        r["ids"] = ids
        _check_path(key).parent.mkdir(parents=True, exist_ok=True)
        _check_path(key).write_text(json.dumps(r, ensure_ascii=False), "utf-8")
        return key, round(r["cost"], 5), r["provider"], r["finish"], len(batch)

    with ThreadPoolExecutor(12) as ex:
        for res in ex.map(one, jobs):
            print(*res)
    print(f"total spent ${wc.SPEND['usd']:.4f}")


def table() -> list[dict]:
    """Code checks only (Liran, 2026-12-08): the LLM checker is dropped after it failed validation;
    the teacher-vs-code-gold filter at the solve step replaces it."""
    rows = []
    for qs in _by_page().values():
        for s in qs:
            s["usable"] = _code_ok(s)
            rows.append(s)
    return rows


AUDIT_N, AUDIT_UNANS = 50, 15


def audit(*args: str) -> None:
    """Random hand-audit sample of usable pilot questions (seed 0): 15 unanswerable, the rest
    answerable, each split as evenly as possible across the writers."""
    use = [r for r in table() if r["usable"]]
    rng, out = random.Random(SEED), []
    for kinds, n in ((("unanswerable",), AUDIT_UNANS),
                     (("computed", "cross_period"), AUDIT_N - AUDIT_UNANS)):  # fmt: skip
        for i, w in enumerate(NAMES):
            pool_ = [r for r in use if r["writer"] == w and r["type"] in kinds]
            k = n // 3 + (i < n % 3)
            out += rng.sample(pool_, min(k, len(pool_)))
    rng.shuffle(out)
    fields = ("id", "writer", "report", "page", "type", "question", "cells", "formula", "unit",
              "gold", "missing")  # fmt: skip
    OUT.joinpath("audit_sample.jsonl").write_text(
        "\n".join(json.dumps({k: r[k] for k in fields}, ensure_ascii=False) for r in out), "utf-8"
    )
    print(len(out), "->", OUT / "audit_sample.jsonl")


def _spend_by_writer() -> dict:
    sp = {w: 0.0 for w in WRITERS}
    for r in _all_raw():
        sp[r["writer"]] += r["cost"]
    sp["checker"] = sum(
        json.loads(f.read_text("utf-8"))["cost"] for f in (OUT / "check").glob("*.json")
    )
    return sp


def _repeats_sft() -> callable:
    """Predicate: the question repeats an SFT pool question (same normalized text, or same
    page and cited figures and formula). Always False for the SFT pool itself."""
    if POOL == "sft_questions":
        return lambda r: False
    prior, texts = _prior()
    keys = {(r["page"], tuple(_key(r)["key"]), r["formula"].replace(" ", ""))
            for v in prior.values() for r in v}  # fmt: skip

    def rep(r: dict) -> bool:
        k = tuple(_key(r)["key"])  # empty for unanswerables: those match on text only
        return _qnorm(r["question"]) in texts or (
            bool(k) and (r["page"], k, r["formula"].replace(" ", "")) in keys
        )

    return rep


def _overlap(final: list[dict]) -> int:
    rep = _repeats_sft()
    return sum(rep(r) for r in final)


def pool(*args: str) -> None:
    rows = table()
    OUT.joinpath("all.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows), "utf-8"
    )
    rep = _repeats_sft()
    use = [r for r in rows if r["usable"] and not rep(r)]
    # final pool: equal thirds by writer, then the dev type mix (seed 0)
    rng = random.Random(SEED)
    by = {
        (w, t): [r for r in use if r["writer"] == w and r["type"] == t]
        for w in WRITERS
        for t in MIX
    }
    for v in by.values():
        rng.shuffle(v)
    per_w = min(len([r for r in use if r["writer"] == w]) for w in WRITERS)
    n = per_w  # questions per writer, cut down until every type fits the mix
    while n and any(round(n * MIX[t]) > len(by[(w, t)]) for w in WRITERS for t in MIX):
        n -= 1
    final = [r for w in WRITERS for t in MIX for r in by[(w, t)][: round(n * MIX[t])]]
    fields = ("id", "writer", "report", "page", "type", "question", "cells", "formula", "unit",
              "gold", "missing", "direction_checked", "checks")  # fmt: skip
    OUT.joinpath("pool.jsonl").write_text(
        "\n".join(json.dumps({k: r[k] for k in fields}, ensure_ascii=False) for r in final), "utf-8"
    )
    sp = _spend_by_writer()
    calls = {w: sum(1 for r in _all_raw() if r["writer"] == w) for w in WRITERS}
    res = {"written": len(rows), "usable": len(use), "pool": len(final),
           "phoenix_dev_pages": sum(1 for r in final if not r["report"].endswith("2024_FY")),
           "sft_overlap": _overlap(final),
           "spend": sp, "spend_total": _spent(),
           "pool_by_type": {t: sum(r["type"] == t for r in final) for t in MIX},
           "pool_direction_unchecked": sum(not r.get("direction_checked", True)
                                           for r in final)}  # fmt: skip
    for w in WRITERS:
        r = [x for x in rows if x["writer"] == w]
        res[w] = {"calls": calls[w], "written": len(r), "usable": sum(x["usable"] for x in r),
                  "rate": sum(x["usable"] for x in r) / max(1, len(r)),
                  "by_type": {t: f"{sum(x['usable'] for x in r if x['type'] == t)}/"
                                 f"{sum(x['type'] == t for x in r)}" for t in MIX},
                  "fails": {k: sum(1 for x in r if not x["checks"].get(k, False))
                            for k in CODE},
                  "fill": {h: sum(x["company_fill"] == h for x in r)
                           for h in ("placeholder", "named", "prefixed")},
                  "usd": sp[w], "usd_per_usable": sp[w] / max(1, sum(x["usable"] for x in r)),
                  "pool": sum(x["writer"] == w for x in final)}  # fmt: skip
    u = len(use)
    res["usd_per_usable_all"] = (sum(sp.values())) / max(1, u)
    (OUT / "report.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), "utf-8")
    print(json.dumps(res, indent=1, ensure_ascii=False))
    if "--wandb" in args:
        import subprocess

        import wandb
        from slim.eval.track import load_env, run_id

        load_env()
        git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True).stdout  # noqa: E731
        sha = git("rev-parse", "HEAD").strip() + ("-dirty" if git("status", "--porcelain") else "")
        vf = OUT / "validate_report.json"  # the failed checker validation (SFT pool only)
        val = json.loads(vf.read_text("utf-8")) if vf.exists() else {}
        name = POOL.replace("_", "-")
        run = wandb.init(entity="liranm-slim", project="makor-harness", group=name,
                         job_type="data", name=name, id=run_id(name),
                         resume="allow", config={"writers": WRITERS, "checker": "none (code only)",
                         "seed": SEED, "mix": MIX, "tol": TOL, "cap": CAP,
                         "thinking": "off",
                         "sha": sha})  # fmt: skip
        flat = {f"{w}/{k}": v for w, d in res.items() if isinstance(d, dict)
                for k, v in d.items() if isinstance(v, (int, float))}  # fmt: skip
        flat |= {k: v for k, v in res.items() if isinstance(v, (int, float))}
        flat |= {
            f"checker_validation/{k}": v for k, v in val.items() if isinstance(v, (int, float))
        }
        run.summary.update(flat)
        cols = ["id", "writer", "type", "usable", "question", "formula", "gold"]
        run.log({"questions": wandb.Table(columns=cols, data=[[str(x.get(c)) for c in cols]
                                                              for x in rows])})  # fmt: skip
        run.finish()
        print("W&B run:", run.id)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cmds = {
        "validate": validate,
        "write": write,
        "full": full,
        "check": check,
        "pool": pool,
        "audit": audit,
    }
    if sys.argv[1] == "credits":
        print(f"balance ${wc.credits():.4f}")
    elif sys.argv[1] == "pages":
        ps = pages()
        print(len(ps), "pages,", sum(p["two_years"] for p in ps), "print 2023 too")
    else:
        cmds[sys.argv[1]](*sys.argv[2:])
