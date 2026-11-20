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
    if abstained:
        return {"answered": True, "correct": False, "hallucination": False} | no
    v, g = number(final["value"]), number(q["answer"])
    correct = v is not None and (
        abs(v - g) <= TOL * abs(g) or same_amount(v, final.get("unit"), g, q.get("unit"))
    )
    cited = set(as_pages(final.get("pages")) or [])
    gold = q["gold_pages"] <= cited
    return {
        "answered": True,
        "correct": correct,
        "cited_gold": gold,
        "cited_ok": gold or supported(q, cited, page_text or {}),
        "hallucination": not correct,  # a confident wrong answer
    }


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
    if g["answered"] and not g["hallucination"] and not g["correct"]:
        out.append("content:wrong_abstain")
    gold = q["gold_pages"]
    if not gold <= set(rec["seen_pages"]):
        out.append("content:gold_not_found")
    elif not gold <= set(rec["read_pages"]):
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


def run_question(
    q: dict,
    chat: Chat,
    search: SearchFn,
    page_text: dict[str, str],
    snippet: dict[str, str],
    max_turns: int = MAX_TURNS,
) -> dict:
    filing = q["filing"]
    pages = {page_no(p) for p in page_text if p.rsplit("_p", 1)[0] == filing}
    msgs = [
        {"role": "system", "content": SYSTEM.format(filing=filing, turns=max_turns)},
        {"role": "user", "content": q["question"]},
    ]
    rec = {"id": q["id"], "seen_pages": [], "read_pages": [], "tool_calls": [], "tool_errors": 0}
    rec |= {"rejected_answers": 0, "tokens_in": 0, "tokens_out": 0}
    final, t0 = None, time.time()
    for turn in range(1, max_turns + 1):
        left = max_turns - turn
        msg, usage = chat(msgs, TOOLS)
        rec["tokens_in"] += usage.get("prompt_tokens", 0)
        rec["tokens_out"] += usage.get("completion_tokens", 0)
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
                problem = check_answer(args, pages)
                if problem is None:
                    final = args
                    out = "accepted"
                else:
                    rec["rejected_answers"] += 1
                    out = f"answer not accepted: {problem}"
            elif name == "search":
                hits = search(filing, str(args.get("query", "")), TOP_K)
                rec["seen_pages"] += [page_no(p) for p, _ in hits]
                out = "\n\n".join(f"page {page_no(p)}: {snippet[p]}" for p, _ in hits)
            elif name == "read_page":
                pid = f"{filing}_p{args.get('page')}"
                if pid in page_text:
                    rec["read_pages"].append(page_no(pid))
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
    rec["grade"] = grade(q, final, page_text)
    rec["tags"] = tags(q, rec)
    return rec


# --- backends and data ---------------------------------------------------------------------


def openai_chat(base_url: str, model: str, **extra) -> Chat:
    """OpenAI-style /chat/completions with tools (vLLM, llama.cpp, OpenAI)."""
    key = os.environ.get("OPENAI_API_KEY", "none")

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
        return msg, res.get("usage", {})

    return chat


def dev_set() -> list[dict]:
    """All 60 slice dev questions, unanswerable ones included."""
    out = []
    for r in csv.DictReader(DEV.open(encoding="utf-8-sig")):
        stem = r["file"].removesuffix(".pdf")
        gold = {int(r[c]) for c in ("page_1", "page_2") if r[c].strip()}
        vals = [r[c] for c in ("value_1", "value_2") if r[c].strip()]
        out.append({**r, "filing": stem, "gold_pages": gold, "values": vals})
    return out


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
