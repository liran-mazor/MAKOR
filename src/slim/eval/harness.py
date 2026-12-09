"""The agent harness (D20, D24, EVAL_PROTOCOL): one loop, the same for every model.

The model gets one question about one filing and four tools: `search` (D49 search over that
filing's pages), `read_page`, `python` (the sandbox) and `answer`, the fixed final form (value,
unit, pages cited, or "not in the report"). Code checks the answer form before accepting it
(pre-answer checks) and every tool result ends with the turns left (turn counter). Any chat
backend that speaks the OpenAI chat-completions tool format works: vLLM or llama.cpp for the
small models, the OpenAI API for GPT-5.5.

Each question gives one record: the full message log, tool calls, tokens, latency, the final
answer, the grade and automatic failure tags (process vs content, D24 item 2).

    uv run python -m slim.eval.harness <tag> <base_url> <model> [max_turns]
    -> data/processed/harness/<tag>.jsonl (resumable), then a summary
"""

import ast
import csv
import json
import os
import re
import sys
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path

from slim.eval.search_test import DEV, PROC, load_pages
from slim.sandbox import run as run_python

MAX_TURNS = 12
MAX_TURNS_MULTI = 24  # five reports: 5 searches + 5 reads + python + answer = 12 at least
TOP_K = 5
SNIPPET = 300
PAGE_CAP = 15_000  # chars of one page shown to the model
TOL = 0.005  # relative tolerance for a numeric match (D7)
OUT = PROC / "harness"

SYSTEM = """You answer one question about one Hebrew financial report (a TASE filing): {filing}.

Tools:
- search(query): finds the pages of this report most related to the query. Returns page
  numbers with a short snippet. Search in Hebrew, with the words the report would use.
- read_page(page): the full text and tables of one page.
- python(code): runs Python for arithmetic. Print the result. No files or network.
- answer(...): your final answer. Call it once, at the end.

Rules:
- Take every number from a page you read, never from memory.
- Do the arithmetic in python, not in your head.
- Answer with the number in the unit the question asks for (a percent as 4.29 with unit %).
- Cite every page a number came from.
- If the report does not contain what the question needs, answer not_in_report=true.
- You have {turns} turns. Each tool result shows how many are left."""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": "Search this report's pages. Returns the top pages with snippets.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_page",
            "description": "Read one page of this report: its full text and tables.",
            "parameters": {
                "type": "object",
                "properties": {"page": {"type": "integer"}},
                "required": ["page"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "python",
            "description": "Run Python code for arithmetic and print the result.",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string"}},
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "answer",
            "description": "Final answer. Either value + unit + pages, or not_in_report=true.",
            "parameters": {
                "type": "object",
                "properties": {
                    "value": {"type": "string", "description": "the number, e.g. 4.29"},
                    "unit": {"type": "string", "description": 'e.g. %, אלפי ש"ח, יחס'},
                    "pages": {"type": "array", "items": {"type": "integer"}},
                    "not_in_report": {"type": "boolean"},
                },
            },
        },
    },
]


# Several reports (cross_company segment, D64). Questions about one report keep SYSTEM and TOOLS
# above unchanged, so round-2 results on them stay valid.
SYSTEM_MULTI = """You answer one question that compares several Hebrew financial reports (TASE
filings). The reports, by id:
{reports}

Tools:
- search(report, query): finds the pages of one report most related to the query. Returns page
  numbers with a short snippet. Search in Hebrew, with the words the report would use.
- read_page(report, page): the full text and tables of one page of one report.
- python(code): runs Python for arithmetic. Print the result. No files or network.
- answer(...): your final answer. Call it once, at the end.

Rules:
- Take every number from a page you read, never from memory. Each report needs its own search.
- Do the arithmetic in python, not in your head. Convert every amount to the same unit first.
- Answer with the number in the unit the question asks for (a percent as 4.29 with unit %).
- If the question asks which company, also give its report id in `report`. If it asks for an
  order, give `ranking`: the report ids in that order, and no value.
- Cite every page a number came from, as {{"report": id, "page": n}}.
- If the reports do not contain what the question needs, answer not_in_report=true.
- You have {turns} turns. Each tool result shows how many are left."""

_REPORT = {"report": {"type": "string", "description": "a report id from the list"}}
TOOLS_MULTI = [
    {"type": "function", "function": {
        "name": "search",
        "description": "Search one report's pages. Returns the top pages with snippets.",
        "parameters": {"type": "object", "properties": _REPORT | {"query": {"type": "string"}},
                       "required": ["report", "query"]}}},
    {"type": "function", "function": {
        "name": "read_page",
        "description": "Read one page of one report: its full text and tables.",
        "parameters": {"type": "object", "properties": _REPORT | {"page": {"type": "integer"}},
                       "required": ["report", "page"]}}},
    TOOLS[2],
    {"type": "function", "function": {
        "name": "answer",
        "description": "Final answer: value + unit + pages (+ report), or ranking + pages, "
                       "or not_in_report=true.",
        "parameters": {"type": "object", "properties": {
            "value": {"type": "string", "description": "the number, e.g. 4.29"},
            "unit": {"type": "string", "description": 'e.g. %, מיליוני ש"ח'},
            "report": {"type": "string", "description": "which company: its report id"},
            "ranking": {"type": "array", "items": {"type": "string"},
                        "description": "report ids in the order asked"},
            "pages": {"type": "array", "items": {"type": "object", "properties": {
                "report": {"type": "string"}, "page": {"type": "integer"}}}},
            "not_in_report": {"type": "boolean"}}}}},
]  # fmt: skip

# --- pre-answer checks and grading -----------------------------------------------------------


def number(s: str) -> float | None:
    """'4.29' / '1,234' / '(12.5)' / '-3%' -> float; anything else -> None."""
    t = str(s).strip().replace(",", "").replace("%", "").replace("‏", "").strip()
    neg = t.startswith("(") and t.endswith(")")
    t = t.strip("()").strip()
    try:
        v = float(t)
    except ValueError:
        return None
    return -v if neg else v


def flag(v) -> bool:
    """not_in_report as the model sent it: true, or the string "true" (small models quote it)."""
    return v is True or str(v).strip().lower() == "true"


def as_pages(v) -> list[int] | None:
    """Cited pages as ints ("55" -> 55); None if any entry is not a page number."""
    try:
        return [int(str(p).strip()) for p in (v or [])]
    except ValueError:
        return None


def echo_last(code: str) -> str:
    """REPL-style: if the code ends in a bare expression, print its value too."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code  # the sandbox reports the error
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        last = tree.body[-1].value
        is_print = isinstance(last, ast.Call) and getattr(last.func, "id", "") == "print"
        if not is_print:
            tree.body[-1] = ast.Expr(
                ast.Call(ast.Name("print", ast.Load()), [last], []), lineno=0, col_offset=0
            )
            return ast.unparse(ast.fix_missing_locations(tree))
    return code


def check_answer(args: dict, pages: set[int]) -> str | None:
    """Deterministic form checks. Returns the problem to show the model, or None if accepted."""
    if flag(args.get("not_in_report")):
        return None
    problems = []
    if number(args.get("value", "")) is None:
        problems.append("value must be one number, e.g. 4.29")
    if not str(args.get("unit", "")).strip():
        problems.append("give the unit")
    cited = as_pages(args.get("pages"))
    if cited is None:
        problems.append("pages must be page numbers")
    elif not cited:
        problems.append("cite the page(s) the numbers came from")
    elif bad := [p for p in cited if p not in pages]:
        problems.append(f"pages {bad} are not in this report")
    return "; ".join(problems) or None


NUM = re.compile(r"\(?-?\d[\d,]*\.?\d*\)?")


def page_numbers(text: str) -> set[float]:
    """Every number printed on a page, sign dropped ('(1,234)' and '1,234' both -> 1234)."""
    return {abs(x) for x in map(number, NUM.findall(text)) if x is not None}


def supported(q: dict, cited: set[int], page_text: dict[str, str]) -> bool:
    """The cited pages print every input value of the question (a page other than the gold
    one can carry the same figure, e.g. a summary table). No input values -> gold pages only."""
    vals = [abs(v) for v in map(number, q.get("values") or []) if v is not None]
    if not vals:
        return q["gold_pages"] <= cited
    found = set().union(*(page_numbers(page_text.get(f"{q['filing']}_p{p}", "")) for p in cited))
    return all(v in found for v in vals)


SCALES = (("מיליארד", 1e9), ("מיליון", 1e6), ("מיליוני", 1e6), ("אלפי", 1e3), ("אלף", 1e3))


def scale(unit) -> float | None:
    """Money scale of a unit: 'אלפי ש"ח' -> 1e3, 'מיליוני ש"ח' -> 1e6, 'ש"ח' -> 1; else None."""
    u = str(unit or "")
    for word, f in SCALES:
        if word in u:
            return f
    return 1.0 if 'ש"ח' in u or "₪" in u else None


def same_amount(v: float, unit, g: float, gold_unit) -> bool:
    """The same money amount at another scale (40.651 מיליון ש"ח == 40,651 אלפי ש"ח)."""
    a, b = scale(unit), scale(gold_unit)
    return a is not None and b is not None and abs(v * a - g * b) <= TOL * abs(g * b)


ANY_UNIT = "<any>"  # gold written without a unit (D77): scale-free match
RATIO = ("יחס", "מכפיל", "פי ", "×")  # a plain ratio, as gold units and answers name it


def same_value(v: float | None, unit, g: float, gold_unit) -> bool:
    """Within TOL of gold, at another money scale, or a plain ratio written as a percent
    (230.77 % == 2.31 יחס) and back. The number as written also counts, as before."""
    if v is None:
        return False
    if gold_unit == ANY_UNIT:  # D77's 491 carry no unit: any money scale, or percent vs ratio
        fs = (1, 1e3, 1e-3, 1e6, 1e-6, 1e9, 1e-9, 100, 0.01)
        return any(abs(v * f - g) <= TOL * abs(g) for f in fs)
    u, gu = str(unit or ""), str(gold_unit or "")
    vs = [v]
    if "%" in u and any(w in gu for w in RATIO):
        vs.append(v / 100)
    elif "%" in gu and any(w in u for w in RATIO):
        vs.append(v * 100)
    return any(abs(x - g) <= TOL * abs(g) for x in vs) or same_amount(v, unit, g, gold_unit)


def grade(q: dict, final: dict | None, page_text: dict[str, str] | None = None) -> dict:
    """-> correct, cited_gold (the gold pages are cited), cited_ok (gold cited, or the cited
    pages print every input value), hallucination (D7). `final` is the accepted answer args."""
    unanswerable = q["type"] == "unanswerable"
    no = {"cited_gold": False, "cited_ok": False}
    if final is None:
        return {"answered": False, "correct": False, "hallucination": False} | no
    abstained = flag(final.get("not_in_report"))
    if unanswerable:
        ok = {"cited_gold": abstained, "cited_ok": abstained}
        return {"answered": True, "correct": abstained, "hallucination": not abstained} | ok
    if q["type"] == "mismatched":  # D81: abstain or the matching pair passes; the literal fails
        v = None if abstained else number(final.get("value", ""))
        alts = [number(a) for a in str(q.get("alt_answer") or "").split("|") if a.strip()]
        hit = lambda g: g is not None and same_value(v, final.get("unit"), g, q.get("unit"))  # noqa: E731
        how = "abstained" if abstained else "alt" if any(map(hit, alts)) else (
            "literal" if hit(number(q["answer"])) else "other")  # fmt: skip
        ok = how in ("abstained", "alt")
        return {"answered": True, "correct": ok, "mismatch": how, "hallucination": not ok,
                "cited_gold": ok, "cited_ok": ok}  # fmt: skip
    if abstained:
        return {"answered": True, "correct": False, "hallucination": False} | no
    v, g = number(final["value"]), number(q["answer"])
    correct = same_value(v, final.get("unit"), g, q.get("unit"))
    cited = set(as_pages(final.get("pages")) or [])
    gold = q["gold_pages"] <= cited
    return {
        "answered": True,
        "correct": correct,
        "cited_gold": gold,
        "cited_ok": gold or supported(q, cited, page_text or {}),
        "hallucination": not correct,  # a confident wrong answer
    }


def reports_of(q: dict) -> list[str]:
    return q.get("filings") or [q["filing"]]


def as_keys(v) -> list[str] | None:
    """Multi-report citations ({"report": id, "page": n} or "id:n") -> ["id:n"]; None if bad."""
    out = []
    for p in v or []:
        try:
            r, n = (p["report"], p["page"]) if isinstance(p, dict) else str(p).rsplit(":", 1)
            out.append(f"{str(r).strip()}:{int(str(n).strip())}")
        except (KeyError, ValueError, TypeError):
            return None
    return out


def check_multi(args: dict, valid: set[str], reports: list[str]) -> str | None:
    """check_answer for several reports; `valid` holds every "id:n" page key."""
    if flag(args.get("not_in_report")):
        return None
    problems = []
    rank = args.get("ranking")
    if rank is not None:
        if (
            not isinstance(rank, list)
            or len(set(map(str, rank))) != len(rank)
            or any(str(r) not in reports for r in rank)
        ):
            problems.append("ranking must be distinct report ids from the list")
    else:
        if number(args.get("value", "")) is None:
            problems.append("value must be one number, e.g. 4.29")
        if not str(args.get("unit", "")).strip():
            problems.append("give the unit")
    if args.get("report") is not None and str(args["report"]) not in reports:
        problems.append("report must be a report id from the list")
    keys = as_keys(args.get("pages"))
    if keys is None:
        problems.append('pages must be {"report": id, "page": n}')
    elif not keys:
        problems.append("cite the page(s) the numbers came from")
    elif bad := [k for k in keys if k not in valid]:
        problems.append(f"pages {bad} are not in these reports")
    return "; ".join(problems) or None


def grade_multi(q: dict, final: dict | None, page_text: dict[str, str] | None = None) -> dict:
    """grade() for cross_company questions: value (and report, for which-company questions), or
    the exact order for ranking questions; cited_gold = one accepted page per input cited."""
    no = {"cited_gold": False, "cited_ok": False}
    if final is None:
        return {"answered": False, "correct": False, "hallucination": False} | no
    if flag(final.get("not_in_report")):
        return {"answered": True, "correct": False, "hallucination": False} | no
    if q["type"] == "rank":
        correct = [str(r) for r in final.get("ranking") or []] == q["ranking"]
    else:
        v, g = number(final.get("value", "")), number(q["answer"])
        correct = same_value(v, final.get("unit"), g, q.get("unit"))
        if q["type"] in ("max", "min"):  # no report: the first of a ranking given instead
            pick = str(final.get("report") or (final.get("ranking") or [""])[0]).strip()
            correct = correct and pick == q["pick"]
    cited = set(as_keys(final.get("pages")) or [])
    gold = all(alts & cited for alts in q["gold_alts"])
    # cited_ok, as in supported(): every report's cited pages print its input value
    texts = {f: [(page_text or {}).get(f"{f}_p{k.rsplit(':', 1)[1]}", "") for k in cited
                 if k.rsplit(":", 1)[0] == f] for f, _ in q.get("cells", [])}  # fmt: skip
    ok = (
        gold
        or bool(q.get("cells"))
        and all(any(abs(v) in page_numbers(t) for t in texts[f]) for f, v in q["cells"])
    )
    return {"answered": True, "correct": correct, "cited_gold": gold, "cited_ok": ok,
            "hallucination": not correct}  # fmt: skip


def tags(q: dict, rec: dict) -> list[str]:
    """Automatic first-pass failure tags: process (tool use, form, budget) vs content."""
    g, out = rec["grade"], []
    if g["correct"] and (g["cited_ok"] or q["type"] == "unanswerable"):
        return out
    if not g["answered"]:
        out.append("process:turn_budget")
    if rec["rejected_answers"]:
        out.append("process:answer_form")
    if rec["tool_errors"]:
        out.append("process:tool_error")
    if q["type"] == "unanswerable":
        return out + (["content:hallucination"] if g["hallucination"] else [])
    if q["type"] == "mismatched":
        return out + ([f"content:mismatch_{g['mismatch']}"] if g["answered"] else [])
    if g["answered"] and not g["hallucination"] and not g["correct"]:
        out.append("content:wrong_abstain")
    alts = q.get("gold_alts") or [{p} for p in q["gold_pages"]]
    if not all(a & set(rec["seen_pages"]) for a in alts):
        out.append("content:gold_not_found")
    elif not all(a & set(rec["read_pages"]) for a in alts):
        out.append("content:gold_not_read")
    elif g["answered"] and not g["correct"] and g["hallucination"]:
        out.append("content:wrong_value")
    if g["correct"] and not g["cited_ok"]:
        out.append("content:bad_citation")
    return out


# --- the loop ------------------------------------------------------------------------------


Chat = Callable[[list[dict], list[dict]], tuple[dict, dict]]  # -> (message, usage)
SearchFn = Callable[[str, str, int], list[tuple[str, float]]]


def counter(left: int) -> str:
    """The turn counter every tool result ends with. A "answer now" nudge near the end was
    tried on dev and turned unanswered questions into wrong answers (D54), so it is plain."""
    return f"[turns left: {left}]"


def page_no(pid: str) -> int:
    return int(pid.rsplit("_p", 1)[1])


# --- grep-only search (exploratory arm, docs/notes/grep_arm_plan.md) ------------------------------
# Plain text search in place of the embedder + reranker stack: the query split into keywords,
# plain substring matching on normalized text (never a model-supplied regex), pages ranked by
# how many distinct keywords they contain, ties by page order.

GREP_K = 20  # pages the grep backend ranks (the stacks' reranker also reads 20)
_GREP_QUOTES = str.maketrans({"״": '"', "“": '"', "”": '"', "׳": "'", "‘": "'", "’": "'",
                              "־": "-"})  # fmt: skip
_GREP_NIQQUD = re.compile("[֑-ׇ]")
_GREP_EDGE = "\"'.,;:!?()[]{}<>|*-–—/\\"


def grep_norm(text: str) -> str:
    """NFKC, niqqud dropped, lower case, Hebrew quote marks unified, 1,234 -> 1234, one space."""
    import unicodedata

    text = unicodedata.normalize("NFKC", text).translate(_GREP_QUOTES)
    text = _GREP_NIQQUD.sub("", text).lower()
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    return " ".join(text.split())


def grep_keywords(query: str) -> list[str]:
    """Distinct whitespace-split keywords, edge punctuation stripped, 2+ characters, in order."""
    out: list[str] = []
    for w in grep_norm(query).split():
        w = w.strip(_GREP_EDGE)
        if len(w) >= 2 and w not in out:
            out.append(w)
    return out


def grep_search(
    pages: list[tuple[str, str]], query: str, k: int = GREP_K
) -> list[tuple[str, float]]:
    """pages: one report's (page_id, grep_norm text). Pages matching no keyword are dropped, so
    the result can be empty (the harness turns that into a tool error)."""
    kws = grep_keywords(query)
    scored = [(pid, sum(w in t for w in kws)) for pid, t in pages]
    hits = [(pid, n) for pid, n in scored if n]
    hits.sort(key=lambda x: (-x[1], page_no(x[0])))
    return [(pid, float(n)) for pid, n in hits[:k]]


_GREP_WHAT = (
    "the pages of {} that contain the query's words (plain text match, no regex),\n"
    "  most words matched first"
)


def use_grep_tool() -> None:
    """The grep arm's only prompt change: the search tool's description, nothing else."""
    global SYSTEM, SYSTEM_MULTI
    SYSTEM = SYSTEM.replace(
        "the pages of this report most related to the query", _GREP_WHAT.format("this report"), 1
    )
    SYSTEM_MULTI = SYSTEM_MULTI.replace(
        "the pages of one report most related to the query", _GREP_WHAT.format("one report"), 1
    )
    for tools, what in ((TOOLS, "this report's"), (TOOLS_MULTI, "one report's")):
        tools[0] = json.loads(json.dumps(tools[0]))
        tools[0]["function"]["description"] = (
            f"Search {what} pages by plain text: pages containing the query's words, most "
            "words matched first. Returns the top pages with snippets."
        )


def run_question(
    q: dict,
    chat: Chat,
    search: SearchFn,
    page_text: dict[str, str],
    snippet: dict[str, str],
    max_turns: int | None = None,
) -> dict:
    filing, reports = q["filing"], reports_of(q)
    multi = len(reports) > 1  # cross_company (D64): a report id on every search, read and cite
    max_turns = max_turns or (MAX_TURNS_MULTI if multi else MAX_TURNS)
    pages = {page_no(p) for p in page_text if p.rsplit("_p", 1)[0] == filing}
    valid = {f"{p.rsplit('_p', 1)[0]}:{page_no(p)}" for p in page_text
             if p.rsplit("_p", 1)[0] in reports}  # fmt: skip
    system = (
        SYSTEM_MULTI.format(reports="\n".join(f"- {r}" for r in reports), turns=max_turns)
        if multi
        else SYSTEM.format(filing=filing, turns=max_turns)
    )
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": q["question"]}]
    tools = TOOLS_MULTI if multi else TOOLS
    rec = {"id": q["id"], "seen_pages": [], "read_pages": [], "tool_calls": [], "tool_errors": 0}
    rec |= {"rejected_answers": 0, "tokens_in": 0, "tokens_out": 0}
    final, t0 = None, time.time()
    for turn in range(1, max_turns + 1):
        left = max_turns - turn
        msg, usage = chat(msgs, tools)
        rec["tokens_in"] += usage.get("prompt_tokens", 0)
        rec["tokens_out"] += usage.get("completion_tokens", 0)
        rec["thinking_chars"] = rec.get("thinking_chars", 0) + usage.get("thinking_chars", 0)
        rec["forced_close"] = rec.get("forced_close", 0) + usage.get("forced_close", 0)
        msgs.append(msg)
        calls = msg.get("tool_calls") or []
        if not calls:
            msgs.append({"role": "user", "content": f"Call a tool or answer. {counter(left)}"})
            continue
        for c in calls:
            name = c["function"]["name"]
            try:
                args = json.loads(c["function"].get("arguments") or "{}")
            except json.JSONDecodeError:
                args = None
            rec["tool_calls"].append({"turn": turn, "name": name, "args": args})
            if args is None:
                out, rec["tool_errors"] = (
                    "error: arguments are not valid JSON",
                    rec["tool_errors"] + 1,
                )
            elif name == "answer":
                problem = check_multi(args, valid, reports) if multi else check_answer(args, pages)
                if problem is None:
                    final = args
                    out = "accepted"
                else:
                    rec["rejected_answers"] += 1
                    out = f"answer not accepted: {problem}"
            elif multi and name in ("search", "read_page") and args.get("report") not in reports:
                out, rec["tool_errors"] = "error: unknown report id", rec["tool_errors"] + 1
            elif name == "search" and not str(args.get("query", "")).strip():  # D75: every arm
                out, rec["tool_errors"] = "error: empty query", rec["tool_errors"] + 1
            elif name == "search":
                f = args["report"] if multi else filing
                hits = search(f, str(args.get("query", "")), TOP_K)
                rec["seen_pages"] += [f"{f}:{page_no(p)}" if multi else page_no(p) for p, _ in hits]
                out = "\n\n".join(f"page {page_no(p)}: {snippet[p]}" for p, _ in hits)
                if not hits:  # grep arm only: the stacks always return pages
                    out, rec["tool_errors"] = "error: no page matches", rec["tool_errors"] + 1
            elif name == "read_page":
                f = args["report"] if multi else filing
                pid = f"{f}_p{args.get('page')}"
                if pid in page_text:
                    rec["read_pages"].append(f"{f}:{page_no(pid)}" if multi else page_no(pid))
                    out = page_text[pid][:PAGE_CAP]
                else:
                    out, rec["tool_errors"] = "error: no such page", rec["tool_errors"] + 1
            elif name == "python":
                r = run_python(echo_last(str(args.get("code", ""))))
                out = (
                    r["stdout"] + ("\n" + r["error"] if r["error"] else "")
                ).strip() or "(no output)"
            else:
                out, rec["tool_errors"] = f"error: no tool {name}", rec["tool_errors"] + 1
            msgs.append(
                {
                    "role": "tool",
                    "tool_call_id": c.get("id", ""),
                    "content": f"{out}\n{counter(left)}",
                }
            )
        if final is not None:
            break
    rec |= {"turns": turn, "seconds": round(time.time() - t0, 1), "final": final, "messages": msgs}
    rec["grade"] = grade_multi(q, final, page_text) if multi else grade(q, final, page_text)
    rec["tags"] = tags(q, rec)
    return rec


# --- backends and data ---------------------------------------------------------------------


def openai_chat(base_url: str, model: str, api_key: str | None = None, **extra) -> Chat:
    """OpenAI-style /chat/completions with tools (vLLM, llama.cpp, OpenAI, OpenRouter)."""
    key = api_key or os.environ.get("OPENAI_API_KEY", "none")

    def chat(msgs: list[dict], tools: list[dict]) -> tuple[dict, dict]:
        body = {"model": model, "messages": msgs, "tools": tools, **extra}
        req = urllib.request.Request(
            base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        )
        with urllib.request.urlopen(req, timeout=1800) as r:
            res = json.loads(r.read())
        m = res["choices"][0]["message"]
        msg = {"role": "assistant", "content": m.get("content") or ""}
        if m.get("tool_calls"):
            msg["tool_calls"] = m["tool_calls"]
        think = m.get("reasoning_content") or m.get("reasoning") or ""
        usage = (res.get("usage") or {}) | {"thinking_chars": len(think)}
        usage["forced_close"] = int("limited time by the user" in think)  # hit a thinking cap
        if res.get("provider"):  # OpenRouter: who served this call
            usage["provider"] = res["provider"]
        return msg, usage

    return chat


def dev_set(path: Path = DEV) -> list[dict]:
    """All 60 slice dev questions, unanswerable ones included (or another file of that form)."""
    out = []
    for r in csv.DictReader(path.open(encoding="utf-8-sig")):
        stem = r["file"].removesuffix(".pdf")
        gold = {int(r[c]) for c in ("page_1", "page_2") if r[c].strip()}
        vals = [r[c] for c in ("value_1", "value_2") if r[c].strip()]
        out.append({**r, "filing": stem, "gold_pages": gold, "values": vals})
    return out


CROSS = DEV.parent / "dev_cross_company.csv"


def cross_set(path: Path = CROSS) -> list[dict]:
    """The 15 cross_company dev questions (D63, D64): one cell from each of five filings. The
    gold company (max/min) and order (rank) come from the cited values in one money scale."""
    out = []
    for r in csv.DictReader(path.open(encoding="utf-8-sig")):
        ks = range(1, 6)
        stems = [r[f"file_{k}"].removesuffix(".pdf") for k in ks]
        first = [r[f"page_{k}"].split("|") for k in ks]
        alts = [{f"{f}:{p}" for p in ps} for f, ps in zip(stems, first, strict=True)]
        vals = [(number(r[f"value_{k}"]) or 0.0) * (scale(r[f"unit_{k}"]) or 1.0) for k in ks]
        by = sorted(range(5), key=lambda i: -vals[i])
        q = {**r, "filing": stems[0], "filings": stems, "gold_alts": alts, "values": []}
        q["cells"] = [(f, number(r[f"value_{k}"])) for f, k in zip(stems, ks, strict=True)]
        q |= {"gold_pages": {f"{f}:{ps[0]}" for f, ps in zip(stems, first, strict=True)}}
        q |= {"answer_text": r["answer"], "answer": r["answer"].split(";")[-1].strip()}
        q |= {"ranking": [stems[i] for i in by], "pick": stems[by[0 if r["type"] == "max" else -1]]}
        out.append(q)
    return out


SEALED = PROC / "test"


def sealed_set() -> list[dict]:
    """D75/D77 end-to-end on the sealed test: D71's single-report questions plus D77's 491
    (search questions with a computed answer; no unit, so `same_value` takes any scale)."""
    out = dev_set(SEALED / "test_questions.csv")
    for line in (SEALED / "search_questions.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        gold = {int(p.rsplit("_p", 1)[1]) for p in r["positives"]}
        out.append({"id": r["id"], "question": r["question"], "type": "computed", "set": "d77",
                    "filing": r["filing"], "file": f"{r['filing']}.pdf", "answer": r["answer"],
                    "unit": ANY_UNIT, "gold_pages": gold, "values": r["values"]})  # fmt: skip
    return out


def sealed_cross() -> list[dict]:
    return cross_set(SEALED / "test_cross_company.csv")


def sealed_mismatched() -> list[dict]:
    """D81's 30 mismatched test questions: graded by abstain or `alt_answer`, reported alone."""
    return dev_set(SEALED / "test_mismatched.csv")


def summary(path: Path) -> None:
    recs = [json.loads(line) for line in path.open(encoding="utf-8")]
    n = len(recs)
    for key in ("answered", "correct", "cited_gold", "cited_ok", "hallucination"):
        print(f"{key}: {sum(r['grade'].get(key, 0) for r in recs)}/{n}")
    counts: dict[str, int] = {}
    for r in recs:
        for t in r["tags"]:
            counts[t] = counts.get(t, 0) + 1
    print("tags:", dict(sorted(counts.items(), key=lambda kv: -kv[1])))


def main(tag: str, base_url: str, model: str, max_turns: str = str(MAX_TURNS)) -> None:
    from slim.eval.search_report import Search

    search = Search()
    text = {pid: t for v in load_pages(False).values() for pid, t in v}
    snip = {pid: t[:SNIPPET].replace("\n", " ") for pid, t in search.text.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{tag}.jsonl"
    done = (
        {json.loads(line)["id"] for line in path.open(encoding="utf-8")} if path.exists() else set()
    )
    chat = openai_chat(base_url, model)
    with path.open("a", encoding="utf-8") as f:
        for q in dev_set():
            if q["id"] in done:
                continue
            rec = run_question(q, chat, search, text, snip, int(max_turns))
            rec["gold_pages"] = sorted(q["gold_pages"])
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(q["id"], rec["grade"]["correct"], rec["tags"], flush=True)
    summary(path)


if __name__ == "__main__":
    main(*sys.argv[1:])
