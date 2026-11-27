"""Context line per page (D39, contextual retrieval), written once at index time.

One or two Hebrew sentences saying what the page is (statement or section, company, period,
unit), from the page's cheap labels (labels.py), its Docling parse and, for chart and
image-only pages, its vision text (D47). Sent as one Message Batch to Claude Haiku 5.5;
results are appended to a JSONL file keyed by page_id, so a rerun only sends missing pages.

    uv run python -m slim.data.context_lines submit [N]  # send the batch (N = pilot sample)
    uv run python -m slim.data.context_lines collect  # wait for it, write results

Add --train for the 2024 reranker-training reports (D52); they have no vision text.
Add --test for the 24 sealed test reports (D71, D77): the same index step every arm searches;
pages only, never the questions.

Needs ANTHROPIC_API_KEY in the environment or in .env.
"""

import csv
import json
import os
import re
import sys
import time
from pathlib import Path

import anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request

ROOT = Path(__file__).resolve().parents[3]
PROC = ROOT / "data" / "processed"
LABELS = PROC / "page_labels.csv"
PAGES = PROC / "pages"
VISION = PROC / "vision" / "md"
OUT = PROC / "context_lines.jsonl"
STATE = PROC / "context_lines_batch.json"

MODEL = "claude-haiku-5-5"
MAX_TOKENS = 2000
_IMG = re.compile(r"!\[Image\]\(data:image/[a-z]+;base64,[A-Za-z0-9+/=]+\)")

SYSTEM = (
    "You index pages of Hebrew financial reports (TASE filings) for search. "
    "Given one page and its filing, write one or two short Hebrew sentences that say what "
    "the page is: the statement, note or section; the company; the report and period the "
    "figures refer to; and the unit if one is printed (e.g. אלפי ש\"ח). Use the company's "
    "Hebrew name given below. If the page prints no unit, say nothing about units. "
    "Keep it under 40 words. Do not list the page's numbers, do not summarise "
    "its findings, and do not add anything the page and its labels do not support. "
    "Output the sentences only."
)
COMPANY_HE = {
    "altshuler": "אלטשולר שחם פיננסים",
    "discount": "בנק דיסקונט",
    "poalim": "בנק הפועלים",
    "harelinvest": "הראל השקעות בביטוח ושירותים פיננסיים",
    "ibi": "אי.בי.אי. בית השקעות",
    "isracard": "ישראכרט",
    "jerusalem": "בנק ירושלים",
    "leumi": "בנק לאומי",
    "libra": "ליברה ביטוח",
    "menoraholdings": "מנורה מבטחים החזקות",
    "migdal": "מגדל אחזקות ביטוח ופיננסים",
    "mizrahi": "בנק מזרחי טפחות",
    "morinvest": "מור בית השקעות",
    "phoenix": "הפניקס אחזקות",
    "phoenixgamma": "הפניקס גמא",
    "ayalon": "איילון אחזקות",
    "clal": "כלל החזקות עסקי ביטוח",
    "meitav": "מיטב בית השקעות",
    "tase": "הבורסה לניירות ערך בתל אביב",
    # sealed test reports only (D71)
    "benleumi": "הבנק הבינלאומי הראשון לישראל",
    "max": "מקס איט פיננסים",
    "mimunyashir": "מימון ישיר",
    "morgemel": "מור גמל ופנסיה",
    "opal": "אופל בלנס השקעות",
    "peninsula": "פנינסולה גרופ",
}
REPORT_HE = {"annual": "דוח תקופתי שנתי", "quarterly": "דוח רבעוני"}


def use_train() -> None:
    """The 2024 reranker-training reports (D52): own labels, pages and output file."""
    global LABELS, PAGES, OUT, STATE
    LABELS, PAGES = PROC / "train_page_labels.csv", PROC / "train_pages"
    OUT, STATE = PROC / "train_context_lines.jsonl", PROC / "train_context_lines_batch.json"


def use_test() -> None:
    """The sealed test reports (D71): their own folder under data/processed/test/."""
    global LABELS, PAGES, VISION, OUT, STATE
    t = PROC / "test"
    LABELS, PAGES, VISION = t / "page_labels.csv", t / "pages", t / "vision" / "md"
    OUT, STATE = t / "context_lines.jsonl", t / "context_lines_batch.json"


def load_env() -> None:
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            k, _, v = line.partition("=")
            if k.strip() and v.strip() and not k.lstrip().startswith("#"):
                os.environ.setdefault(k.strip(), v.split("#")[0].strip())


def page_prompt(row: dict) -> str:
    pid = row["page_id"]
    text = _IMG.sub("[תמונה]", (PAGES / f"{pid}.md").read_text(encoding="utf-8")).strip()
    vision = VISION / f"{pid}.md"
    parts = [
        f"חברה: {COMPANY_HE[row['company']]}",
        f"סוג דוח: {REPORT_HE[row['report_type']]}, תקופה: {row['period']}",
        f"עמוד {row['page']}, סוג עמוד: {row['kind']}",
        f"כותרת הפרק האחרונה לפני העמוד: {row['heading'] or '-'}",
        "",
        "טקסט העמוד:",
        text or "(אין שכבת טקסט)",
    ]
    if vision.exists():
        parts += ["", "קריאת התרשימים והתמונות בעמוד:", vision.read_text(encoding="utf-8").strip()]
    return "\n".join(parts)


def done_ids() -> set[str]:
    if not OUT.exists():
        return set()
    return {json.loads(line)["page_id"] for line in OUT.open(encoding="utf-8")}


def submit(client: anthropic.Anthropic, limit: str = "") -> None:
    if STATE.exists():
        sys.exit(f"batch already submitted: {STATE.read_text()} (run collect)")
    done = done_ids()
    rows = [r for r in csv.DictReader(LABELS.open(encoding="utf-8")) if r["page_id"] not in done]
    if limit:  # pilot: a spread sample of pages
        rows = rows[:: max(1, len(rows) // int(limit))][: int(limit)]
    reqs = [
        Request(
            custom_id=r["page_id"],
            params=MessageCreateParamsNonStreaming(
                model=MODEL,
                max_tokens=MAX_TOKENS,
                system=SYSTEM,
                output_config={"effort": "low"},
                messages=[{"role": "user", "content": page_prompt(r)}],
            ),
        )
        for r in rows
    ]
    if not reqs:
        print("nothing to send")
        return
    batch = client.messages.batches.create(requests=reqs)
    STATE.write_text(json.dumps({"id": batch.id, "n": len(reqs), "model": MODEL}))
    print(f"submitted {len(reqs)} pages as {batch.id}")


def collect(client: anthropic.Anthropic) -> None:
    bid = json.loads(STATE.read_text())["id"]
    while (b := client.messages.batches.retrieve(bid)).processing_status != "ended":
        print(f"{b.processing_status}: {b.request_counts.processing} left", flush=True)
        time.sleep(60)
    ok = bad = tin = tout = 0
    with OUT.open("a", encoding="utf-8") as f:
        for res in client.messages.batches.results(bid):
            if res.result.type != "succeeded":
                bad += 1
                print(f"{res.custom_id}: {res.result.type}")
                continue
            m = res.result.message
            text = next((c.text for c in m.content if c.type == "text"), "").strip()
            if m.stop_reason != "end_turn" or not text:
                bad += 1
                print(f"{res.custom_id}: stop={m.stop_reason}")
                continue
            ok += 1
            tin += m.usage.input_tokens
            tout += m.usage.output_tokens
            row = {"page_id": res.custom_id, "context": text, "model": m.model, "batch": bid}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    STATE.unlink()
    print(f"ok {ok}, failed {bad} (rerun submit to retry), tokens in {tin:,} out {tout:,}")


AGENT = (
    SYSTEM
    + "\n\nBelow are several pages, each headed '=== page_id: <id> ==='. Write the sentences for "
    'every page. Output JSON lines only, one per page, in order: {"page_id": "<id>", '
    '"context": "<Hebrew sentences>"}'
)
FILE_CHARS = 150_000  # one subagent file stays well inside Haiku's context
_PLAIN = re.compile(r"[֐-׿A-Za-z0-9\s.,\-()%|:/\"'#*_=+\[\]!?;₪]")


def garbled(row: dict) -> bool:
    """Text layer in a broken font encoding (Menora 2024: 163 of 561 pages): over 20% of
    characters outside Hebrew, Latin, digits and punctuation. Such pages get a line built
    from their labels only, since the model cannot read them."""
    t = (PAGES / f"{row['page_id']}.md").read_text(encoding="utf-8")
    return len(t) > 200 and sum(not _PLAIN.match(c) for c in t) / len(t) > 0.2


def label_line(row: dict) -> str:
    return (
        f"עמוד {row['page']} ב{REPORT_HE[row['report_type']]} של {COMPANY_HE[row['company']]}"
        f" לתקופה {row['period']}."
    )


def files(out_dir: str) -> None:
    """Without API credit: prompt files for Claude Haiku subagents (subscription), same
    system text and page prompt as the batch. Garbled pages are left to merge."""
    d, done = Path(out_dir), done_ids()
    d.mkdir(parents=True, exist_ok=True)
    rows = [
        r
        for r in csv.DictReader(LABELS.open(encoding="utf-8"))
        if r["page_id"] not in done and not garbled(r)
    ]
    groups, cur, size = [], [], 0
    for r in rows:
        p = f"=== page_id: {r['page_id']} ===\n{page_prompt(r)}"
        if cur and size + len(p) > FILE_CHARS:
            groups.append(cur)
            cur, size = [], 0
        cur.append(p)
        size += len(p)
    groups += [cur] if cur else []
    for i, g in enumerate(groups):
        (d / f"p-{i:03d}.md").write_text(AGENT + "\n\n" + "\n\n".join(g), "utf-8")
    print(f"{len(rows)} pages in {len(groups)} files in {d}")


def merge(out_dir: str) -> None:
    """Subagent output (o-*.jsonl) -> OUT; pages missing or malformed are left for a rerun."""
    rows = list(csv.DictReader(LABELS.open(encoding="utf-8")))
    want = {r["page_id"] for r in rows}
    done, ok = done_ids(), 0
    with OUT.open("a", encoding="utf-8") as f:
        for r in rows:
            if r["page_id"] not in done and garbled(r):
                done.add(r["page_id"])
                row = {"page_id": r["page_id"], "context": label_line(r), "model": "labels"}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        for p in sorted(Path(out_dir).glob("o-*.jsonl")):
            for line in p.read_text("utf-8").splitlines():
                try:
                    r = json.loads(line)
                    pid, text = r["page_id"], r["context"].strip()
                except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
                    continue
                if pid in want and pid not in done and text:
                    done.add(pid)
                    ok += 1
                    row = {"page_id": pid, "context": text, "model": "claude-haiku-5-5 (subagent)"}
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"added {ok}; {len(want - done)} pages still missing")


if __name__ == "__main__":
    load_env()
    if "--train" in sys.argv:
        sys.argv.remove("--train")
        use_train()
    if "--test" in sys.argv:
        sys.argv.remove("--test")
        use_test()
    if sys.argv[1] in ("files", "merge"):
        {"files": files, "merge": merge}[sys.argv[1]](*sys.argv[2:])
    else:
        {"submit": submit, "collect": collect}[sys.argv[1]](anthropic.Anthropic(), *sys.argv[2:])
