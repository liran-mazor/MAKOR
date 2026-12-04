"""Liran's spot-check of the analyst-derived held-out questions (D88 check B).

A stdlib-only local page: one question per screen, Hebrew right-to-left, gold pages with the
values highlighted, the agent's proposed fix, and a substring search over the report's pages.
Answers append to `spotcheck_liran.jsonl` with a timestamp; the page resumes at the first
question without a right/wrong verdict.

The 20 questions are a seeded draw (seed 0; 7 bank, 7 insurer, 6 asset) plus every question the
agent check flagged (verdict fix or drop) that the draw missed. Flagged questions come first.

Reads only `data/processed/analyst_qs/` and the held-out page corpus. No system output.

    uv run python -m slim.eval.spotcheck            # http://127.0.0.1:8768
"""

import html
import json
import random
import re
import sys
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[3]
AQ = ROOT / "data/processed/analyst_qs"
QUESTIONS = AQ / "held_out_analyst.jsonl"
PROPOSALS = AQ / "agent_check.jsonl"
ANSWERS = AQ / "spotcheck_liran.jsonl"
CORPUS = ROOT / "data/release/makor-search/held_out/corpus.jsonl"
PORT = 8768
SEED = 0
QUOTA = {"bank": 7, "insurer": 7, "asset": 6}
VERDICTS = {"right", "wrong"}
ACTIONS = VERDICTS | {"missing_page", "fix_accept", "fix_reject"}


def _jl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def draw(questions: list[dict], flagged: set[str], seed: int = SEED,
         quota: dict[str, int] = QUOTA) -> list[dict]:  # fmt: skip
    """Seeded stratified draw, then flagged questions first. Each item says why it is in."""
    rng = random.Random(seed)
    drawn: list[str] = []
    for sector, k in quota.items():
        ids = sorted(q["id"] for q in questions if q["sector"] == sector)
        drawn += rng.sample(ids, k)
    in_draw = set(drawn)
    order = [q["id"] for q in questions]  # file order for flagged extras
    flagged_first = [i for i in order if i in flagged]
    rest = [i for i in drawn if i not in flagged]
    items = []
    for i in flagged_first:
        items.append({"id": i, "why": "flagged, in draw" if i in in_draw else "flagged, added"})
    for i in rest:
        items.append({"id": i, "why": "draw"})
    return items


def append_answer(path: Path, rec: dict) -> dict:
    """Append one answer with a timestamp. Unknown actions are refused."""
    if rec.get("action") not in ACTIONS:
        raise ValueError(f"unknown action: {rec.get('action')}")
    rec = {"ts": datetime.now().isoformat(timespec="seconds"), **rec}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def fold(answers: list[dict]) -> dict[str, dict]:
    """Latest state per question: last verdict and fix decision win, missing pages accumulate."""
    state: dict[str, dict] = {}
    for a in answers:
        s = state.setdefault(a["id"], {"verdict": None, "note": "", "fix": None, "missing": []})
        if a["action"] in VERDICTS:
            s["verdict"], s["note"] = a["action"], a.get("note", "")
        elif a["action"] in ("fix_accept", "fix_reject"):
            s["fix"] = a["action"].removeprefix("fix_")
        elif a["action"] == "missing_page" and a.get("page_id") not in s["missing"]:
            s["missing"].append(a.get("page_id"))
    return state


def resume_index(items: list[dict], answers: list[dict]) -> int:
    """First item without a right/wrong verdict; the last item when all are done."""
    state = fold(answers)
    for n, it in enumerate(items):
        if not state.get(it["id"], {}).get("verdict"):
            return n
    return max(len(items) - 1, 0)


# ---------- page text and highlighting ----------

_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")


def value_tokens(values: list[str]) -> list[str]:
    """Numbers in the recorded values, minus page refs, years and bare 1-digit numbers."""
    out = []
    for v in values:
        v = re.sub(r"\bp\d+\b", " ", v)
        for m in _NUM.finditer(v):
            t = m.group().rstrip(".,")
            digits = re.sub(r"\D", "", t)
            if re.fullmatch(r"20\d\d", t) or len(digits) < 2:
                continue
            out.append(t)
    return sorted(set(out), key=len, reverse=True)


def _loose(s: str) -> str:
    """Regex for s that tolerates the extractor's stray spaces ('0.4 8 %', 'מי ליון')."""
    return r"\s?".join(re.escape(c) for c in s if not c.isspace())


def highlight(text: str, tokens: list[str]) -> str:
    """HTML-escaped text with every token (and its no-separator form) wrapped in <mark>."""
    alts = set()
    for t in tokens:
        alts.add(_loose(t))
        if "," in t:
            alts.add(_loose(t.replace(",", "")))
    if not alts:
        return html.escape(text)
    rx = re.compile(
        r"(?<![\d.,])(?:" + "|".join(sorted(alts, key=len, reverse=True)) + r")(?![\d]|[.,]\d)"
    )
    out, last = [], 0
    for m in rx.finditer(text):
        out += [html.escape(text[last : m.start()]), "<mark>", html.escape(m.group()), "</mark>"]
        last = m.end()
    out.append(html.escape(text[last:]))
    return "".join(out)


def search(pages: dict[str, dict], filing: str, query: str, limit: int = 60) -> list[dict]:
    """Substring search (space-tolerant) over one report's pages, in page order."""
    query = query.strip()
    if not query:
        return []
    rx = re.compile(_loose(query), re.IGNORECASE)
    hits = []
    for pid, p in pages.items():
        if p["filing"] != filing:
            continue
        m = rx.search(p["text"])
        if m:
            a, b = max(0, m.start() - 90), m.end() + 90
            snip = html.escape(p["text"][a : m.start()]) + "<mark>" + html.escape(m.group())
            snip += "</mark>" + html.escape(p["text"][m.end() : b])
            hits.append({"page_id": pid, "page": p["page"], "snippet": snip.replace("\n", " ")})
    hits.sort(key=lambda h: h["page"])
    return hits[:limit]


# ---------- server ----------


class App:
    def __init__(self, answers_path: Path = ANSWERS):
        self.answers_path = answers_path
        self.qs = {q["id"]: q for q in _jl(QUESTIONS)}
        self.props = {p["id"]: p for p in _jl(PROPOSALS)}
        flagged = {i for i, p in self.props.items() if p.get("verdict") in ("fix", "drop")}
        self.items = draw(list(self.qs.values()), flagged)
        self.pages = {}
        filings = {self.qs[it["id"]]["filing"] for it in self.items}
        with CORPUS.open(encoding="utf-8") as f:
            for line in f:
                p = json.loads(line)
                if p["filing"] in filings:
                    self.pages[p["page_id"]] = p

    def state(self) -> dict:
        answers = _jl(self.answers_path)
        st = fold(answers)
        return {
            "items": [{**it, "verdict": st.get(it["id"], {}).get("verdict")} for it in self.items],
            "pos": resume_index(self.items, answers),
        }

    def question(self, n: int) -> dict:
        it = self.items[n]
        q, prop = self.qs[it["id"]], self.props.get(it["id"])
        toks = value_tokens(q["values"])
        shown = list(q["gold"]) + [
            p for p in (prop or {}).get("add_pages", []) if p not in q["gold"]
        ]

        def page(pid: str) -> dict:
            p = self.pages.get(pid)
            if not p:
                return {"page_id": pid, "missing": True}
            role = "gold" if pid in q["gold"] else "proposed add"
            if prop and pid in prop.get("remove_pages", []):
                role = "gold, proposed remove"
            return {"page_id": pid, "role": role, "html": highlight(p["text"], toks)}

        return {
            "n": n, "why": it["why"], "id": q["id"], "filing": q["filing"], "sector": q["sector"],
            "question": q["question"], "values": q["values"], "how_found": q["how_found"],
            "proposal": prop, "pages": [page(p) for p in shown],
            "answer": fold(_jl(self.answers_path)).get(q["id"]),
        }  # fmt: skip

    def page(self, pid: str, values: list[str]) -> dict:
        p = self.pages.get(pid)
        if not p:
            return {"page_id": pid, "missing": True}
        return {
            "page_id": pid,
            "role": "search",
            "html": highlight(p["text"], value_tokens(values)),
        }


def make_handler(app: App):
    class H(BaseHTTPRequestHandler):
        def _send(self, body: bytes, ctype: str, code: int = 200):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code: int = 200):
            self._send(json.dumps(obj, ensure_ascii=False).encode(), "application/json", code)

        def log_message(self, *a):  # quiet
            pass

        def do_GET(self):
            u = urlparse(self.path)
            qs = {k: v[0] for k, v in parse_qs(u.query).items()}
            try:
                if u.path == "/":
                    self._send(PAGE.encode(), "text/html; charset=utf-8")
                elif u.path == "/api/state":
                    self._json(app.state())
                elif u.path == "/api/q":
                    self._json(app.question(int(qs["n"])))
                elif u.path == "/api/search":
                    self._json(search(app.pages, qs["filing"], qs.get("q", "")))
                elif u.path == "/api/page":
                    q = app.qs.get(qs.get("qid", ""), {})
                    self._json(app.page(qs["id"], q.get("values", [])))
                else:
                    self._json({"error": "not found"}, 404)
            except (KeyError, ValueError, IndexError) as e:
                self._json({"error": str(e)}, 400)

        def do_POST(self):
            if urlparse(self.path).path != "/api/answer":
                return self._json({"error": "not found"}, 404)
            try:
                rec = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if rec.get("id") not in {it["id"] for it in app.items}:
                    raise ValueError("unknown question id")
                keep = {k: rec[k] for k in ("id", "action", "note", "page_id") if rec.get(k)}
                self._json({"saved": append_answer(app.answers_path, keep), **app.state()})
            except (ValueError, KeyError, TypeError) as e:
                self._json({"error": str(e)}, 400)

    return H


PAGE = (Path(__file__).parent / "spotcheck.html").read_text(encoding="utf-8")


def main() -> None:
    port = int(sys.argv[1]) if len(sys.argv) > 1 else PORT
    app = App()
    tags = ", ".join(f"{it['id']} ({it['why']})" for it in app.items)
    print(f"{len(app.items)} questions: {tags}")
    print(f"answers -> {app.answers_path}")
    print(f"open http://127.0.0.1:{port}")
    ThreadingHTTPServer(("127.0.0.1", port), make_handler(app)).serve_forever()


if __name__ == "__main__":
    main()
