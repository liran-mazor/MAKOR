"""Check B4 set P (docs/notes/human_checks_plan.md, B4): search questions on the 38 dev reports,
written by the training pipeline exactly as `rerank_train_data` / `sealed_search` (D52, D77).

Claude Haiku subagents write from one batch of 12 table pages per report (3 key + 9 others,
seed 0), with the training writer prompt and only the report period swapped (as sealed_search
did); code checks (each value printed on its page, the formula gives the answer); a second Haiku
pass that sees only the cited pages must reach the same answer (round trip). Then 6 per report are
drawn at random (seed 0, about half two-page), never by any search result. Page text is the
released dev corpus (sealed_run/dev/corpus.jsonl), page kind and heading from page_labels.csv.

    uv run python -m slim.data.pipeline_dev write     # writer prompt files
    uv run python -m slim.data.pipeline_dev check     # checker prompt files
    uv run python -m slim.data.pipeline_dev collect   # -> pipeline_dev/dev_pipeline.jsonl
"""

import csv
import hashlib
import json
import random
import sys

from slim.data import rerank_train_data as rt
from slim.eval.search_test import PROC

CORPUS = PROC / "sealed_run" / "dev" / "corpus.jsonl"
LABELS = PROC / "page_labels.csv"
D = PROC / "pipeline_dev"
DRAFTS = D / "drafts"
OUT = D / "dev_pipeline.jsonl"
BATCHES, PER_REPORT = 1, 6

# report period -> (header, period-to-date, end date, quarter vs last year), Hebrew as sealed_search
_HE_Q = {"Q1": "הראשון", "Q2": "השני", "Q3": "השלישי"}
_CUM = {"Q1": "ברבעון הראשון של", "Q2": "במחצית הראשונה של", "Q3": "בתשעת החודשים הראשונים של"}
_END = {"Q1": "31 במרץ", "Q2": "30 ביוני", "Q3": "30 בספטמבר"}


def writer(filing: str) -> str:
    """The training writer prompt with only the period swapped for this report."""
    year, per = filing.split("_")[-2:]
    if per == "FY":
        y0 = str(int(year) - 1)
        subs = [("ONE annual report for 2024", f"ONE annual report for {year}"),
                ("בשנת 2024 לבין ההון העצמי שלה ליום 31 בדצמבר 2024",
                 f"בשנת {year} לבין ההון העצמי שלה ליום 31 בדצמבר {year}"),
                ("בשנת 2024 לעומת 2023", f"בשנת {year} לעומת {y0}"),
                ("בשנת 2024, כלומר", f"בשנת {year}, כלומר"),
                ("ליום 31 בדצמבר 2024?", f"ליום 31 בדצמבר {year}?")]  # fmt: skip
    else:
        cum, end = f"{_CUM[per]} {year}", f"{_END[per]} {year}"
        subs = [("ONE annual report for 2024", f"ONE quarterly report for {per} {year}"),
                ("בשנת 2024 לבין ההון העצמי שלה ליום 31 בדצמבר 2024",
                 f"{cum} לבין ההון העצמי שלה ליום {end}"),
                ("בשנת 2024 לעומת 2023",
                 f"ברבעון {_HE_Q[per]} של {year} לעומת הרבעון המקביל אשתקד"),
                ("בשנת 2024, כלומר", f"{cum}, כלומר"),
                ("ליום 31 בדצמבר 2024?", f"ליום {end}?")]  # fmt: skip
    w = rt.WRITER
    for a, b in subs:
        assert w.count(a) == 1, a
        w = w.replace(a, b)
    return w


def checker(filing: str) -> str:
    if filing.endswith("_FY"):
        return rt.CHECKER
    return rt.CHECKER.replace("annual report", "quarterly report")


def page_text() -> dict[str, str]:
    return {r["page_id"]: r["text"] for r in map(json.loads, CORPUS.open(encoding="utf-8"))}


def _labels() -> list[dict]:
    known = page_text()
    return [r for r in csv.DictReader(LABELS.open(encoding="utf-8")) if r["page_id"] in known]


def batches() -> list[tuple[str, list[str]]]:
    """One batch per report: 3 key pages + 9 other table pages, drawn at random (sealed_search)."""
    anchors: dict[str, list[str]] = {}
    others: dict[str, list[str]] = {}
    for r in _labels():
        if r["kind"] == "table":
            f = r["file"].removesuffix(".pdf")
            (anchors if rt.ANCHOR.search(r["heading"]) else others).setdefault(f, []).append(
                r["page_id"]
            )
    rng, n_other, out = random.Random(0), rt.PER_BATCH - rt.ANCHORS_PER_BATCH, []
    for f in sorted(others):
        pool = rng.sample(others[f], min(BATCHES * n_other, len(others[f])))
        anc = rng.sample(anchors.get(f, []), len(anchors.get(f, [])))
        for k, i in enumerate(range(0, len(pool), n_other)):
            a = [anc[(k * 3 + j) % len(anc)] for j in range(3)] if anc else []
            out.append((f"{f}-{k}", sorted(set(a + pool[i : i + n_other]))))
    return out


def _filing(batch: str) -> str:
    return batch.rsplit("-", 1)[0]


def write() -> None:
    text, key = page_text(), {r["page_id"] for r in _labels() if rt.ANCHOR.search(r["heading"])}
    DRAFTS.mkdir(parents=True, exist_ok=True)
    bs = batches()
    for b, ids in bs:
        block = rt._pages_block(ids, text, key)
        (DRAFTS / f"w-{b}.md").write_text(writer(_filing(b)) + "\n\n" + block, "utf-8")
    print(f"{len(bs)} writer files")


def check() -> None:
    text = page_text()
    qs, drop = rt._written(DRAFTS, text)
    by: dict[str, list[dict]] = {}
    for q in qs:
        by.setdefault(q["batch"], []).append(q)
    for b, group in by.items():
        ids = sorted({p for q in group for p in q["pages"]})
        listing = "\n".join(f"{q['id']}: {q['question']}" for q in group)
        (DRAFTS / f"c-{b}.md").write_text(
            checker(_filing(b)) + "\n\n" + rt._pages_block(ids, text) + "\n\nQuestions:\n"
            + listing, "utf-8")  # fmt: skip
    print(f"{len(qs)} passed the code checks, dropped {drop}; {len(by)} checker files")


def collect() -> None:
    qs, drop = rt._written(DRAFTS, page_text())
    written = drop["bad_json"] + drop["value_not_on_page"] + drop["formula"] + len(qs)
    checked = {}
    for f in DRAFTS.glob("c-*.jsonl"):
        for line in f.read_text("utf-8").splitlines():
            try:
                r = json.loads(line)
                checked[r["id"]] = rt._num(r["answer"]) if r["answer"] is not None else None
            except (json.JSONDecodeError, KeyError, TypeError):
                continue
    kept = [q for q in qs if rt._close(checked.get(q["id"]), rt._num(q["answer"]))]
    by: dict[str, list[dict]] = {}
    for q in kept:
        by.setdefault(q["pages"][0].rsplit("_p", 1)[0], []).append(q)
    rng, picked = random.Random(0), []
    for f in sorted(by):
        two = [q for q in by[f] if len(set(q["pages"])) > 1]
        one = [q for q in by[f] if len(set(q["pages"])) == 1]
        rng.shuffle(two)
        rng.shuffle(one)
        n2 = min(len(two), max(PER_REPORT - len(one), (PER_REPORT + 1) // 2))
        picked += [(f, q) for q in two[:n2] + one[: PER_REPORT - n2]]
    with OUT.open("w", encoding="utf-8") as o:
        for f, q in picked:
            row = {"id": q["id"], "filing": f, "question": q["question"], "positives": q["pages"],
                   "values": q["values"], "answer": q["answer"], "two_page": len(set(q["pages"])) > 1}  # fmt: skip  # noqa: E501
            o.write(json.dumps(row, ensure_ascii=False) + "\n")
    two = sum(len(set(q["pages"])) > 1 for _, q in picked)
    short = {f: len(v) for f, v in by.items() if len(v) < PER_REPORT}
    stats = {"written": written, "code_drops": drop, "passed_code": len(qs),
             "round_trip_fail": len(qs) - len(kept), "kept": len(kept), "drawn": len(picked),
             "drawn_two_page": two, "reports": len(by), "short": short,
             "sha256": hashlib.sha256(OUT.read_bytes()).hexdigest()}  # fmt: skip
    (D / "build_stats.json").write_text(json.dumps(stats, indent=1), "utf-8")
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    {"write": write, "check": check, "collect": collect}[sys.argv[1]](*sys.argv[2:])
