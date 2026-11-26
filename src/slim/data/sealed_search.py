"""Search-only questions on the 24 sealed test reports (D77), written like the 504 held-out ones.

Same pipeline as `rerank_train_data` (D52): Claude Haiku subagents write questions from
batches of 12 table pages (3 key pages + 9 others), code checks that every value is printed on
its page and the formula gives the answer, then a second Haiku pass that sees only the cited
pages must reach the same answer (round trip). Then 21 per report are drawn at random (seed 0,
about half two-page), never by any model's search results. Sealed: never print the questions;
the output stays under the gitignored data/processed/test/.

    uv run python -m slim.data.sealed_search write     # writer prompt files
    uv run python -m slim.data.sealed_search check     # checker prompt files
    uv run python -m slim.data.sealed_search collect   # -> test/search_questions.jsonl
"""

import csv
import hashlib
import json
import random
import re
import sys

from slim.data import rerank_train_data as rt
from slim.eval.search_test import PROC

TEST = PROC / "test"
PAGES, LABELS = TEST / "pages", TEST / "page_labels.csv"
DRAFTS = TEST / "search_drafts"
OUT = TEST / "search_questions.jsonl"
BATCHES, PER_REPORT = 3, 21

WRITER = (
    rt.WRITER.replace("ONE annual report for 2024", "ONE quarterly report for Q3 2026")
    .replace(
        "בשנת 2024 לבין ההון העצמי שלה ליום 31 בדצמבר 2024",
        "בתשעת החודשים הראשונים של 2026 לבין ההון העצמי שלה ליום 30 בספטמבר 2026",
    )  # fmt: skip  # noqa: E501
    .replace("בשנת 2024 לעומת 2023", "ברבעון השלישי של 2026 לעומת הרבעון המקביל אשתקד")
    .replace("בשנת 2024, כלומר", "בתשעת החודשים הראשונים של 2026, כלומר")
    .replace("ליום 31 בדצמבר 2024?", "ליום 30 בספטמבר 2026?")
)
CHECKER = rt.CHECKER.replace("annual report", "quarterly report")


def _labels() -> list[dict]:
    return list(csv.DictReader(LABELS.open(encoding="utf-8")))


def page_text() -> dict[str, str]:
    # base64 pictures stripped, as in rt.strip_images: they bloat the files past what a reader holds
    return {
        r["page_id"]: rt.IMAGE.sub("", (PAGES / f"{r['page_id']}.md").read_text("utf-8"))
        for r in _labels()
    }


def batches() -> list[tuple[str, list[str]]]:
    """BATCHES batches per report: 3 rotating key pages + 9 other table pages, drawn at random."""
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


def write() -> None:
    text, key = page_text(), {r["page_id"] for r in _labels() if rt.ANCHOR.search(r["heading"])}
    DRAFTS.mkdir(parents=True, exist_ok=True)
    bs = batches()
    for b, ids in bs:
        block = rt._pages_block(ids, text, key)
        (DRAFTS / f"w-{b}.md").write_text(WRITER + "\n\n" + block, "utf-8")
    print(f"{len(bs)} writer files")


def check(*only: str) -> None:
    text = page_text()
    qs, drop = rt._written(DRAFTS, text)
    by: dict[str, list[dict]] = {}
    for q in qs:
        by.setdefault(q["batch"], []).append(q)
    for b, group in by.items():
        if only and b not in only:
            continue
        ids = sorted({p for q in group for p in q["pages"]})
        listing = "\n".join(f"{q['id']}: {q['question']}" for q in group)
        (DRAFTS / f"c-{b}.md").write_text(
            CHECKER + "\n\n" + rt._pages_block(ids, text) + "\n\nQuestions:\n" + listing, "utf-8"
        )
    print(f"{len(qs)} passed the code checks, dropped {drop}; {len(by)} checker files")


def collect() -> None:
    qs, drop = rt._written(DRAFTS, page_text())
    checked = {}
    for f in DRAFTS.glob("c-*.jsonl"):
        for line in f.read_text("utf-8").splitlines():
            try:
                r = json.loads(line)
                checked[r["id"]] = rt._num(r["answer"]) if r["answer"] is not None else None
            except (json.JSONDecodeError, KeyError, TypeError):
                continue
    kept = [q for q in qs if rt._close(checked.get(q["id"]), rt._num(q["answer"]))]
    # numbers that showed up in a writer's report back (private list): their questions go
    leak = {rt._num(x) for x in (DRAFTS / "leaked.txt").read_text("utf-8").split()}
    nums = lambda q: [rt._num(re.sub(r"[()\s]", "", v)) for v in q["values"]]  # noqa: E731
    n0 = len(kept)
    # ids a checker flagged as ambiguous
    gone = set((DRAFTS / "drop_ids.txt").read_text("utf-8").split())
    kept = [q for q in kept if q["id"] not in gone]
    kept = [q for q in kept if not leak & set(nums(q))
            and not (len(set(q["pages"])) > 1 and len(set(nums(q))) == 1)]  # fmt: skip
    print(f"dropped {n0 - len(kept)} for a leaked number or a repeated value")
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
    print(f"code checks: {len(qs)} passed, dropped {drop}; round trip kept {len(kept)}")
    print(f"picked {len(picked)} ({two} two-page) over {len(by)} reports; short: {short}")
    print("sha256", hashlib.sha256(OUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    {"write": write, "check": check, "collect": collect}[sys.argv[1]](*sys.argv[2:])
