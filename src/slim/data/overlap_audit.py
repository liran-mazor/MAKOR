"""How much of each UNSEEN report page is already in the pretraining corpus (D26, D71, D83).

The unseen slice is only a control if the corpus does not carry its text. For every page of
every unseen test and faithfulness report: the share of its word 13-grams (mostly-number
n-grams ignored, as in the general-text filter) and of its 7+ digit numbers (commas removed)
that also appear anywhere in the corpus (reports + drawn general text). Reads report pages
only, never questions, answers or edits.

    uv run python -m slim.data.overlap_audit configs/cpt/corpus.yaml
    -> <out_dir>/overlap_audit_pages.csv (one row per page)
       <out_dir>/overlap_audit.csv (one row per report: pooled shares, pages over 20% / 50%)
"""

import csv
import json
import re
import sys
from collections.abc import Iterable
from pathlib import Path

import yaml

from slim.data.general_text import ngrams
from slim.eval.search_test import ROOT, load_pages

_NUM = re.compile(r"\d[\d,]*\d")
MIN_DIGITS = 7
LEVELS = (0.2, 0.5)


def numbers(text: str) -> set[str]:
    out = set()
    for m in _NUM.findall(text):
        d = m.replace(",", "")
        if len(d) >= MIN_DIGITS:
            out.add(d)
    return out


def unseen(split: Path) -> list[str]:
    rows = csv.DictReader(split.open(encoding="utf-8-sig"))
    return [r["company"] for r in rows if r["slice"] == "unseen"]


def audit(pages: dict[str, str], corpus: Iterable[str], n: int = 13) -> list[dict]:
    """pages: page id -> text. Index the unseen side (small), then stream the corpus once."""
    grams = {pid: set(ngrams(t, n)) for pid, t in pages.items()}
    nums = {pid: numbers(t) for pid, t in pages.items()}
    want_g = set().union(*grams.values()) if grams else set()
    want_n = set().union(*nums.values()) if nums else set()
    hit_g, hit_n = set(), set()
    for text in corpus:
        hit_g.update(g for g in ngrams(text, n) if g in want_g)
        hit_n.update(numbers(text) & want_n)
    rows = []
    for pid in pages:
        g, k = grams[pid], nums[pid]
        rows.append(
            {
                "doc": pid.rsplit("_p", 1)[0],
                "page": int(pid.rsplit("_p", 1)[1]),
                "ngrams": len(g),
                "ngrams_in_corpus": len(g & hit_g),
                "ngram_share": round(len(g & hit_g) / len(g), 4) if g else "",
                "numbers": len(k),
                "numbers_in_corpus": len(k & hit_n),
                "number_share": round(len(k & hit_n) / len(k), 4) if k else "",
            }
        )
    return rows


def per_report(rows: list[dict]) -> list[dict]:
    out = []
    for doc in sorted({r["doc"] for r in rows}):
        rs = [r for r in rows if r["doc"] == doc]
        g, gi = sum(r["ngrams"] for r in rs), sum(r["ngrams_in_corpus"] for r in rs)
        k, ki = sum(r["numbers"] for r in rs), sum(r["numbers_in_corpus"] for r in rs)
        rec = {"doc": doc, "pages": len(rs), "ngram_share": round(gi / g, 4) if g else ""}
        rec["number_share"] = round(ki / k, 4) if k else ""
        for lv in LEVELS:
            rec[f"pages_ngram_over_{int(lv * 100)}"] = sum(
                1 for r in rs if r["ngram_share"] != "" and r["ngram_share"] > lv
            )
        out.append(rec)
    return out


def corpus_texts(out: Path, sources: Iterable[str]) -> Iterable[str]:
    for name in ["reports_raw", *sources]:
        f = out / f"{name}.jsonl"
        if not f.exists():
            print(f"warning: {f.name} missing, not in the audit", flush=True)
            continue
        for line in f.open(encoding="utf-8"):
            yield json.loads(line)["text"]


def main(config: str) -> None:
    cfg = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    r, out = cfg["reports"], ROOT / cfg["out_dir"]
    pages = {}
    for split, root in (("test_split", "test_root"), ("faith_split", "faith_root")):
        docs = {f"{c}_2026_Q3" for c in unseen(ROOT / r[split])}
        for doc, ps in load_pages(False, ROOT / r[root]).items():
            if doc in docs:
                pages.update(ps)
    rows = audit(pages, corpus_texts(out, cfg["general"]["sources"]), cfg["general"]["ngram"])
    rows.sort(key=lambda x: (x["doc"], x["page"]))
    for name, data in (("overlap_audit_pages.csv", rows), ("overlap_audit.csv", per_report(rows))):
        with (out / name).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    for rec in per_report(rows):
        print(rec, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
