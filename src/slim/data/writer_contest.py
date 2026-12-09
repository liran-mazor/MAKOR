# ruff: noqa: E501
"""Writer contest (D24.1 practice questions for SFT): which model writes them. Exploratory.

Same 25 table pages from the 15 training reports of D52 (2024 annual reports; the 3 held-out
reports, dev, test and sealed files never), one call per page per writer, one prompt for all
(D92's writer rules, one question per type: lookup, computed, cross_period, unanswerable).
The writer copies the cells and writes a formula over them; the gold answer is computed by
code (D24.1). Every writer runs on OpenRouter with one pinned provider, no fallbacks, thinking
off (as D92's writers), each model's default sampling.

A slot (page x type) is usable if the writer's question of that type passes every code check
(schema, every value printed on the page, row label on the page, formula computes from the
cells only, period consistent with the cells, company named, not a near-duplicate on its page)
and a neutral round trip: GLM-5.1, outside every writer family, sees the page and all writers'
questions shuffled and unlabelled, and answers each; an answerable question must come back with
the code's answer (1%), an unanswerable one with null. The checker's
1-5 clarity grade is secondary and not in the usable rule.

    uv run python -m slim.data.writer_contest pages
    uv run python -m slim.data.writer_contest write [--smoke]     # writers, cached per page
    uv run python -m slim.data.writer_contest check [--smoke]     # GLM round trip, per page
    uv run --extra track python -m slim.data.writer_contest score [--wandb]
"""

import csv
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from slim.data import context_lines as cl
from slim.data import rerank_train_data as rt
from slim.data.rerank_questions import _norm

OUT = rt.PROC / "writer_contest"
URL = "https://openrouter.ai/api/v1"
CAP = 3.5  # hard cap for the whole contest, $ (summed from usage.cost)
WRITERS = {  # pins as harness_job.API where the model is there (checked 2026-12-08)
    "gemma-4-31b": ("google/gemma-4-31b-it", "deepinfra/fp8"),
    "qwen3.6-27b": ("qwen/qwen3.6-27b", "chutes/fp8"),
    "qwen3.5-397b": ("qwen/qwen3.5-397b-a17b", "deepinfra/fp8"),
    "deepseek-v4-pro": ("deepseek/deepseek-v4-pro", "deepinfra/fp8"),
    "sonnet-5.5": ("anthropic/claude-sonnet-5.5", "anthropic"),
}
CHECKER = ("z-ai/glm-5.1", "z-ai/fp8")
TYPES = ("lookup", "computed", "cross_period", "unanswerable")
N_PAGES, SEED, TOL = 25, 0, 0.01
ALIAS = {  # a distinctive word of each company's Hebrew name (context_lines.COMPANY_HE)
    "altshuler": ["אלטשולר"], "discount": ["דיסקונט"], "poalim": ["פועלים"],
    "harelinvest": ["הראל"], "ibi": ["אי.בי.אי", "אי בי אי", "IBI"], "isracard": ["ישראכרט"],
    "leumi": ["לאומי"], "libra": ["ליברה"], "menoraholdings": ["מנורה"], "migdal": ["מגדל"],
    "mizrahi": ["מזרחי"], "morinvest": ["מור "], "phoenix": ["פניקס"],
    "clal": ["כלל החזקות", "כלל ביטוח", "קבוצת כלל", "חברת כלל"],
    "tase": ["הבורסה"],
}  # fmt: skip

WRITER = """\
You write practice questions for an analyst agent over Hebrew financial reports (TASE filings).
Below is one page of the annual report for 2024 of {company}. Write exactly 4 questions about
this report, in Hebrew, one of each type:

1. "lookup": the answer is ONE figure printed on the page.
2. "computed": combines TWO DIFFERENT items printed on the page for the same period (a ratio,
   a difference, a sum, a share in percent, a per-unit figure).
3. "cross_period": the SAME item in TWO DIFFERENT periods or dates printed on the page (a
   change, a growth rate in percent).
4. "unanswerable": a question an analyst could ask about this company, close to this page's
   subject, that the report does not answer: a period the report does not cover, or a count,
   breakdown or detail the report does not give. Its only correct answer is "not in the report".

Rules:
- Every figure must be printed on the page exactly. Copy it as printed in "value", with its row
  label and column header as printed.
- Name the company, the item, the period or date, and the segment or consolidated/company-only
  view when it matters, so each question has one right answer in the whole report.
- Ask as a person would, in your own words: do not copy the row label word for word.
- Never mention page numbers, table numbers, note numbers or "this page".
- Prefer figures and pairs that make financial sense. Skip figures you cannot tie to one row,
  column and period with confidence.
- Do not compute the answer: code computes it from your cells and formula.

Output: JSON lines only, one object per question, nothing else:
{{"type": "computed", "cells": [{{"row": "<row label>", "column": "<column header>", "value": "<figure as printed>"}}, {{...}}], "formula": "<arithmetic on a and b, the cells in order, e.g. a / b * 100>", "unit": "<unit of the answer>", "question": "<Hebrew question>"}}
For "lookup", one cell and formula "a". For "unanswerable", "cells": [], "formula": "" and add
"missing": "<what the report lacks, in English>".

=== page ===
{page}
"""

CHECK = """\
Below is one page of a Hebrew annual report (TASE filing) and numbered questions about the
report. Answer each question using ONLY figures printed on this page; do the arithmetic exactly.
If the page does not answer a question, or it is ambiguous (two different right answers on the
page), answer null. Also grade each question's clarity 1-5: 5 = clear, natural Hebrew with
exactly one right answer (or clearly asking for something absent); 1 = unclear, broken or
ambiguous.

Output: JSON lines only, one per question, nothing else:
{{"id": "<question id>", "answer": <number or null>, "values": ["<figures used, as printed>"], "clear": <1-5>}}

=== page ===
{page}

Questions:
{questions}
"""

SPEND = {"usd": 0.0}
LOCK = threading.Lock()


def _key() -> str:
    from slim.eval.track import load_env

    load_env()
    return os.environ["OPENROUTER_API_KEY"]


def credits() -> float:
    req = urllib.request.Request(f"{URL}/credits", headers={"Authorization": f"Bearer {_key()}"})
    d = json.load(urllib.request.urlopen(req, timeout=60))["data"]
    return d["total_credits"] - d["total_usage"]


def call(model: str, provider: str, prompt: str, reasoning: dict, max_tokens: int) -> dict:
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "reasoning": reasoning,
            "provider": {"order": [provider], "allow_fallbacks": False,
                         "require_parameters": True}}  # fmt: skip
    for i in range(4):
        if SPEND["usd"] >= CAP:
            raise RuntimeError(f"spend cap ${CAP} reached")
        req = urllib.request.Request(f"{URL}/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json",
                                              "Authorization": f"Bearer {_key()}"})  # fmt: skip
        try:
            with urllib.request.urlopen(req, timeout=900) as r:
                res = json.loads(r.read())
            break
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
            code = getattr(e, "code", None)
            if i == 3 or (code is not None and code != 429 and code < 500):
                raise
            time.sleep(10 * (i + 1))
    u = res.get("usage") or {}
    with LOCK:
        SPEND["usd"] += float(u.get("cost") or 0)
    det = u.get("completion_tokens_details") or {}
    return {"text": res["choices"][0]["message"].get("content") or "",
            "provider": res.get("provider"), "cost": float(u.get("cost") or 0),
            "in": u.get("prompt_tokens"), "out": u.get("completion_tokens"),
            "reasoning": det.get("reasoning_tokens") or 0,
            "finish": res["choices"][0].get("finish_reason")}  # fmt: skip


def pages() -> None:
    """25 table pages, seed 0: the 15 training reports shuffled, 2 pages from the first 10 and
    1 from the rest; a page qualifies if it is readable, 1,500-7,000 characters, prints 2024
    and 2023 (so every type can be written) and at least 15 figures of 3+ digits."""
    cl.use_train()
    by: dict[str, list[dict]] = {}
    for r in csv.DictReader(rt.LABELS.open(encoding="utf-8")):
        f = r["file"].removesuffix(".pdf")
        if r["kind"] != "table" or f.split("_")[0] in rt.HELD_OUT or cl.garbled(r):
            continue
        t = (rt.PAGES / f"{r['page_id']}.md").read_text("utf-8")
        nums = re.findall(r"\d[\d,.]{2,}", t)
        if 1500 <= len(t) <= 7000 and "2024" in t and "2023" in t and len(nums) >= 15:
            by.setdefault(f, []).append(r)
    rng, out = random.Random(SEED), []
    files = sorted(by)
    assert len(files) == 15, files
    rng.shuffle(files)
    for i, f in enumerate(files):
        out += rng.sample(by[f], 2 if i < 10 else 1)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [{"page_id": r["page_id"], "company": r["company"]} for r in out]
    (OUT / "pages.json").write_text(json.dumps(rows, indent=1), "utf-8")
    print(f"{len(rows)} pages from {len(files)} reports -> {OUT / 'pages.json'}")


def _pages(smoke: bool) -> list[dict]:
    ps = json.loads((OUT / "pages.json").read_text("utf-8"))
    return ps[:1] if smoke else ps


def _text(pid: str) -> str:
    return (rt.PAGES / f"{pid}.md").read_text("utf-8")


def write(*args: str) -> None:
    jobs = [(w, p) for w in WRITERS for p in _pages("--smoke" in args)
            if not (OUT / "raw" / w / f"{p['page_id']}.json").exists()]  # fmt: skip

    def one(job):
        w, p = job
        model, prov = WRITERS[w]
        prompt = WRITER.format(company=cl.COMPANY_HE[p["company"]], page=_text(p["page_id"]))
        # Sonnet 5.5's endpoint refuses thinking off (400, 2026-12-08): lowest effort instead
        think = {"effort": "low"} if w == "sonnet-5.5" else {"enabled": False}
        r = call(model, prov, prompt, reasoning=think, max_tokens=4000)
        d = OUT / "raw" / w
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{p['page_id']}.json").write_text(json.dumps(r, ensure_ascii=False), "utf-8")
        return w, r["cost"], r["provider"], r["reasoning"], r["out"]

    with ThreadPoolExecutor(8) as ex:
        for res in ex.map(one, jobs):
            print(*res)
    print(f"spent this pass ${SPEND['usd']:.4f}")


def _parse(text: str) -> list[dict]:
    out = []
    text = re.sub(r"```(?:json)?", "", text)
    dec = json.JSONDecoder()
    i = 0
    while (i := text.find("{", i)) >= 0:
        try:
            obj, i = dec.raw_decode(text, i)
            if isinstance(obj, dict):
                out.append(obj)
        except json.JSONDecodeError:
            i += 1
    return out


def _years(s: str) -> set[str]:
    return set(re.findall(r"20\d\d", s))


def _words(s: str) -> list[str]:
    return [w for w in re.findall(r"[֐-׿A-Za-z]{2,}", s)]


def _calc(formula: str, vals: list[float]) -> float | None:
    f = formula.replace("×", "*").replace("−", "-").replace("÷", "/")
    g = f.replace("abs", "")
    if not re.fullmatch(r"[ab\d.\s+\-*/()]+", g) or (
        len(vals) == 2 and not ("a" in g and "b" in g)
    ):
        return None
    f = f.replace("abs", "ABS").replace("a", f"({vals[0]})")
    f = f.replace("b", f"({vals[1]})" if len(vals) > 1 else "x").replace("ABS", "abs")
    try:
        v = float(eval(f, {"__builtins__": {}, "abs": abs}))  # digits, a, b, abs, operators only
    except (SyntaxError, ZeroDivisionError, ValueError, NameError):
        return None
    return v if v == v and abs(v) != float("inf") else None


def _num(v: str) -> float | None:
    """A printed figure; (1,234) is negative, as in financial tables."""
    v = v.strip()
    neg = v.startswith("(") and v.endswith(")")
    x = rt._num(v.strip("()"))
    return -x if neg and x is not None else x


def _grams(s: str) -> set[str]:
    s = re.sub(r"\s+", " ", s)
    return {s[i : i + 3] for i in range(len(s) - 2)}


def slots(writer: str, page: dict) -> dict[str, dict]:
    """type -> the writer's first question of that type on the page, with its code checks."""
    raw = json.loads((OUT / "raw" / writer / f"{page['page_id']}.json").read_text("utf-8"))
    text, ntext = _text(page["page_id"]), _norm(_text(page["page_id"]))
    out: dict[str, dict] = {}
    for q in _parse(raw["text"]):
        t = q.get("type")
        if t not in TYPES or t in out:
            continue
        s = {"type": t, "question": str(q.get("question", "")), "checks": {}}
        c, cells = s["checks"], q.get("cells") or []
        need = {"lookup": 1, "computed": 2, "cross_period": 2, "unanswerable": 0}[t]
        c["schema"] = (isinstance(cells, list) and len(cells) == need and
                       all(isinstance(x, dict) and x.get("value") for x in cells) and
                       bool(re.search(r"[֐-׿]{3}", s["question"])))  # fmt: skip
        if not c["schema"]:
            out[t] = s
            continue
        vals = [str(x["value"]) for x in cells]
        s["values"], s["formula"] = vals, str(q.get("formula", ""))
        c["on_page"] = all(_norm(v) and _norm(v) in ntext for v in vals) and all(
            sum(w in text for w in _words(str(x.get("row", ""))))
            >= 0.5 * max(1, len(_words(str(x.get("row", ""))))) for x in cells)  # fmt: skip
        nums = [_num(v) for v in vals]
        if t == "unanswerable":
            c["computes"] = bool(str(q.get("missing", "")).strip())
            s["answer"] = None
        else:
            s["answer"] = None if None in nums else _calc(s["formula"], nums)
            c["computes"] = s["answer"] is not None
        cols = [str(x.get("column", "")) + " " + str(x.get("row", "")) for x in cells]
        ys, qy = [_years(x) for x in cols], _years(s["question"])
        ok = all(y <= qy for y in ys) and (bool(qy) or t != "unanswerable")
        rows = [_norm(str(x.get("row", ""))) for x in cells]
        if t == "computed":
            ok &= rows[0] != rows[1] and (not (ys[0] and ys[1]) or ys[0] == ys[1])
        if t == "cross_period":
            ok &= (ys[0] != ys[1]) if (ys[0] and ys[1]) else _norm(cols[0]) != _norm(cols[1])
        c["period"] = ok
        c["company"] = any(a in s["question"] + " " for a in ALIAS[page["company"]])
        out[t] = s
    seen: list[dict] = []  # near-duplicates: same cited figures, or 3-gram Jaccard >= 0.7
    for t in TYPES:
        if t not in out or not out[t]["checks"].get("schema"):
            continue
        s, g = out[t], _grams(out[t]["question"])
        s["checks"]["not_dup"] = not any(
            (s["values"] and sorted(map(_norm, s["values"])) == sorted(map(_norm, o["values"])))
            or len(g & _grams(o["question"])) / max(1, len(g | _grams(o["question"]))) >= 0.7
            for o in seen)  # fmt: skip
        seen.append(s)
    return out


def check(*args: str) -> None:
    """One GLM-5.1 call per page: all writers' questions on it, shuffled, ids anonymised."""
    jobs = [p for p in _pages("--smoke" in args)
            if not (OUT / "check" / f"{p['page_id']}.json").exists()]  # fmt: skip

    def one(p):
        qs = [(w, t, s["question"]) for w in WRITERS for t, s in slots(w, p).items()
              if s["checks"].get("schema")]  # fmt: skip
        random.Random(p["page_id"]).shuffle(qs)
        ids = {f"q{i + 1:02d}": (w, t) for i, (w, t, _) in enumerate(qs)}
        listing = "\n".join(f"q{i + 1:02d}: {q}" for i, (_, _, q) in enumerate(qs))
        r = call(*CHECKER, CHECK.format(page=_text(p["page_id"]), questions=listing),
                 reasoning={"enabled": True}, max_tokens=16000)  # fmt: skip
        r["ids"] = ids
        (OUT / "check").mkdir(parents=True, exist_ok=True)
        (OUT / "check" / f"{p['page_id']}.json").write_text(
            json.dumps(r, ensure_ascii=False), "utf-8"
        )
        return p["page_id"], r["cost"], r["provider"], r["reasoning"], len(qs)

    with ThreadPoolExecutor(8) as ex:
        for res in ex.map(one, jobs):
            print(*res)
    print(f"spent this pass ${SPEND['usd']:.4f}")


def _same(a: float | None, b: float | None) -> bool:
    return a is not None and b is not None and abs(a - b) <= TOL * max(abs(b), 1e-9)


def table() -> tuple[list[dict], dict]:
    """One row per writer x page x type slot; and per-writer writer spend."""
    rows, spend = [], {}
    for p in _pages(False):
        chk = json.loads((OUT / "check" / f"{p['page_id']}.json").read_text("utf-8"))
        got = {}
        for a in _parse(chk["text"]):
            if a.get("id") in chk["ids"]:
                got[tuple(chk["ids"][a["id"]])] = a
        for w in WRITERS:
            raw = json.loads((OUT / "raw" / w / f"{p['page_id']}.json").read_text("utf-8"))
            sp = spend.setdefault(w, {"usd": 0.0, "providers": set(), "out": 0, "reasoning": 0})
            sp["usd"] += raw["cost"]
            sp["providers"].add(raw["provider"])
            sp["out"] += raw["out"] or 0
            sp["reasoning"] += raw["reasoning"]
            sl = slots(w, p)
            for t in TYPES:
                s = sl.get(t)
                row = {"writer": w, "page": p["page_id"], "type": t, "written": s is not None}
                if s:
                    a = got.get((w, t), {})
                    ans = rt._num(a["answer"]) if a.get("answer") is not None else None
                    if t == "unanswerable":
                        rt_ok = bool(a) and a.get("answer") is None
                    else:
                        same_vals = sorted(map(_norm, map(str, a.get("values") or []))) == sorted(
                            map(_norm, s.get("values", []))
                        )
                        # the answer must match: cited figures alone let a wrong formula pass
                        rt_ok = bool(a) and _same(ans, s.get("answer"))
                        row["same_figures"] = same_vals
                    code = all(
                        s["checks"].get(k)
                        for k in ("schema", "on_page", "computes", "period", "company", "not_dup")
                    )
                    row |= {f"c_{k}": bool(v) for k, v in s["checks"].items()}
                    row |= {"code_ok": code, "round_trip": rt_ok, "usable": code and rt_ok,
                            "clear": a.get("clear"), "question": s["question"],
                            "values": s.get("values"), "formula": s.get("formula"),
                            "answer": s.get("answer"), "checker_answer": a.get("answer")}  # fmt: skip
                else:
                    row |= {"code_ok": False, "round_trip": False, "usable": False}
                rows.append(row)
    return rows, spend


def _boot(by_page: dict[str, list[float]], n: int = 2000) -> tuple[float, float]:
    """Page-clustered percentile bootstrap 95% CI of the mean."""
    pages_, rng, draws = list(by_page), random.Random(SEED), []
    for _ in range(n):
        pick = [by_page[pages_[rng.randrange(len(pages_))]] for _ in pages_]
        draws.append(sum(map(sum, pick)) / sum(map(len, pick)))
    draws.sort()
    return draws[int(0.025 * n)], draws[int(0.975 * n) - 1]


def score(*args: str) -> None:
    rows, spend = table()
    OUT.joinpath("slots.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows), "utf-8"
    )
    res = {}
    for w in WRITERS:
        r = [x for x in rows if x["writer"] == w]
        by = {}
        for x in r:
            by.setdefault(x["page"], []).append(float(x["usable"]))
        u = sum(x["usable"] for x in r)
        clear = [
            x["clear"]
            for x in r
            if isinstance(x.get("clear"), (int, float)) and x["type"] != "unanswerable"
        ]  # graded low by design when absent
        res[w] = {"usable": u, "slots": len(r), "rate": u / len(r), "ci": _boot(by),
                  "code_ok": sum(x["code_ok"] for x in r),
                  "round_trip_given_code": sum(x["usable"] for x in r) / max(1, sum(x["code_ok"] for x in r)),
                  "by_type": {t: sum(x["usable"] for x in r if x["type"] == t) for t in TYPES},
                  "fails": {k: sum(1 for x in r if x["written"] and not x.get(f"c_{k}", False))
                            for k in ("schema", "on_page", "computes", "period", "company",
                                      "not_dup")},
                  "usd": spend[w]["usd"], "usd_per_usable": spend[w]["usd"] / max(u, 1),
                  "usable_per_usd": u / spend[w]["usd"] if spend[w]["usd"] else None,
                  "providers": sorted(map(str, spend[w]["providers"])),
                  "out_tokens": spend[w]["out"], "reasoning_tokens": spend[w]["reasoning"],
                  "clear_mean": sum(clear) / max(1, len(clear)),
                  "clear_ge4": sum(c >= 4 for c in clear) / max(1, len(clear))}  # fmt: skip
    chk = [json.loads(f.read_text("utf-8")) for f in (OUT / "check").glob("*.json")]
    res["_checker"] = {
        "usd": sum(c["cost"] for c in chk),
        "providers": sorted({str(c["provider"]) for c in chk}),
    }
    open_ = [w for w in WRITERS if w != "sonnet-5.5"]
    best = max(open_, key=lambda w: res[w]["rate"])

    def pr(w):
        return {
            p: [float(x["usable"]) for x in rows if x["writer"] == w and x["page"] == p]
            for p in {x["page"] for x in rows}
        }

    a, b = pr(best), pr("sonnet-5.5")
    diff = {p: [sum(b[p]) / len(b[p]) - sum(a[p]) / len(a[p])] for p in a}
    res["_rule"] = {"best_open": best, "sonnet_minus_best_open": res["sonnet-5.5"]["rate"]
                    - res[best]["rate"], "ci": _boot(diff),
                    "per_usd_winner": max(WRITERS, key=lambda w: res[w]["usable_per_usd"] or 0)}  # fmt: skip
    (OUT / "report.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), "utf-8")
    print(json.dumps(res, indent=1, ensure_ascii=False))
    if "--wandb" in args:
        import subprocess

        import wandb
        from slim.eval.track import load_env, run_id

        load_env()
        git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True).stdout  # noqa: E731
        sha = git("rev-parse", "HEAD").strip() + ("-dirty" if git("status", "--porcelain") else "")
        run = wandb.init(entity="liranm-slim", project="makor-harness", group="writer-contest",
                         job_type="eval", name="writer-contest",
                         id=run_id("writer-contest", json.dumps(res, sort_keys=True)),
                         resume="allow", config={"writers": WRITERS, "checker": CHECKER,
                         "pages": [p["page_id"] for p in _pages(False)], "seed": SEED,
                         "thinking": "off (open writers), low effort (Sonnet: cannot be off), default (checker)", "tol": TOL,
                         "sha": sha})  # fmt: skip
        flat = {f"{w}/{k}": v for w, d in res.items() for k, v in d.items()
                if isinstance(v, (int, float, str))}  # fmt: skip
        run.summary.update(flat)
        cols = [
            "writer",
            "page",
            "type",
            "written",
            "code_ok",
            "round_trip",
            "usable",
            "clear",
            "question",
            "answer",
            "checker_answer",
        ]
        run.log({"slots": wandb.Table(columns=cols, data=[[str(x.get(c)) for c in cols]
                                                          for x in rows])})  # fmt: skip
        run.finish()
        print("W&B run:", run.id)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cmds = {"pages": pages, "write": write, "check": check, "score": score}
    if sys.argv[1] == "credits":
        print(f"balance ${credits():.4f}")
    else:
        cmds[sys.argv[1]](*sys.argv[2:])
