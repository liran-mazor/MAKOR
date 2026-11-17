"""Reading check (D43): same page, two parses, does a small model read the cell right?

Needs a llama.cpp server with an OpenAI-style endpoint already running.

    uv run python -m slim.eval.reading_check <model_tag> <base_url> [max_tokens] [no_think]

Writes data/processed/reading_check/<model_tag>.jsonl (one line per question and arm,
resumable) and prints accuracy per arm and gold set.
"""

import csv
import json
import sys
import time
import urllib.request
from pathlib import Path

from slim.data.cellcheck import Value

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data"
PARSES = DATA / "processed" / "parse_check"
OUT = DATA / "processed" / "reading_check"
ARMS = {"text_md": "text_md", "docling_fix": "diag_docling_wordrev"}

PROMPT = """Below is one page from a Hebrew financial report.

<page>
{page}
</page>

In the table "{title}", row "{row}", column "{col}": what value is printed?
Reply with the value exactly as printed on the page, and nothing else."""


def questions() -> list[dict]:
    qs = []
    for split, name in [("unseen", "gold_cells_unseen.csv"), ("gold", "gold_cells.csv")]:
        for g in csv.DictReader((DATA / name).open(encoding="utf-8-sig")):
            if g["kind"] == "table":
                qs.append({**g, "split": split, "qid": f"{g['id']}.{g['src']}"})
    return qs


def ask(base_url: str, prompt: str, max_tokens: int, no_think: bool) -> tuple[str, dict]:
    body = {
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
    }
    if no_think:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=1800) as r:
        resp = json.load(r)
    msg = resp["choices"][0]["message"]
    return msg.get("content") or "", resp.get("usage", {})


def correct(answer: str, printed: str) -> bool:
    a, g = Value.parse(answer.split("</think>")[-1]), Value.parse(printed)
    return bool(a.core) and a.core == g.core and a.negative == g.negative


def main(tag: str, base_url: str, max_tokens: int = 64, no_think: bool = False) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    log = OUT / f"{tag}.jsonl"
    done = set()
    if log.exists():
        done = {(r["qid"], r["arm"]) for r in map(json.loads, log.open(encoding="utf-8"))}
    with log.open("a", encoding="utf-8") as f:
        for q in questions():
            for arm, folder in ARMS.items():
                if (q["qid"], arm) in done:
                    continue
                page = PARSES / folder / f"{Path(q['file']).stem}_p{q['page']}.md"
                prompt = PROMPT.format(
                    page=page.read_text(encoding="utf-8"),
                    title=q["table_title"].split(" > ")[-1],
                    row=q["row_label"],
                    col=q["column_header"].replace(" > ", " "),
                )
                t0 = time.time()
                answer, usage = ask(base_url, prompt, max_tokens, no_think)
                rec = {
                    "qid": q["qid"],
                    "split": q["split"],
                    "arm": arm,
                    "gold": q["value_printed"],
                    "answer": answer,
                    "correct": correct(answer, q["value_printed"]),
                    "sec": round(time.time() - t0, 1),
                    "usage": usage,
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                print(q["qid"], arm, rec["correct"], rec["sec"], flush=True)
    summary(log)


def summary(log: Path) -> None:
    recs = [json.loads(x) for x in log.open(encoding="utf-8")]
    for split in ["unseen", "gold", "all"]:
        for arm in ARMS:
            sub = [r for r in recs if r["arm"] == arm and split in ("all", r["split"])]
            if sub:
                k = sum(r["correct"] for r in sub)
                print(f"{split:6} {arm:12} {k}/{len(sub)}")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], int(a[2]) if len(a) > 2 else 64, len(a) > 3 and a[3] == "no_think")
