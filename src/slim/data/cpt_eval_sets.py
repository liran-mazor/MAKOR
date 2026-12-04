"""Loss sets for continued pretraining (D83): what cpt.py scores before training and after
every pass, so forgetting and memorisation are measured on every run.

- held-out general text (forgetting): per general source, the next pages of the same seeded
  draw past the training draw (slim.data.general_text): same row-group order, same filters
  (blocked domains, 13-gram overlap with any report page), and no id of the training draw.
  The training files cover 16 passes of the largest arm, read through a seed-shuffled cursor,
  so no slice of them is unused by every run; these pages are in no training file at all.
- Phoenix dev pages (memorisation): a seeded sample of the pages of Phoenix's three dev
  filings as the raw arm trains on them (reports_raw.jsonl). Dev only: never a sealed test or
  faithfulness report.

    uv run python -m slim.data.cpt_eval_sets configs/cpt/corpus.yaml
    -> <out_dir>/heldout_<source>.jsonl (+ _ids.csv), eval_phoenix_dev.jsonl, eval_sets_stats.json
"""

import csv
import json
import random
import sys
from pathlib import Path

import yaml

from slim.data.general_text import (
    ROOT,
    Overlap,
    S3Text,
    draw,
    report_texts,
    row_groups,
    stream,
)


def tail_groups(groups: list[tuple[str, int]], last: tuple[str, int]) -> list[tuple[str, int]]:
    """The row groups from the one holding the training draw's last page on, in draw order.
    Rows of that group before the last page were either kept (excluded by id) or filtered
    (filtered again), so the tail continues the draw exactly where training stopped."""
    return groups[groups.index(last) :]


def pick_pages(rows: list[dict], docs: list[str], budget: int, count, seed: int) -> list[dict]:
    """Pages of `docs` only, in a seeded order, until `budget` tokens; sorted by (doc, page)."""
    pool = sorted((r for r in rows if r["doc"] in docs), key=lambda r: (r["doc"], r["page"]))
    random.Random(seed).shuffle(pool)
    out, total = [], 0
    for r in pool:
        if total >= budget:
            break
        out.append(r)
        total += count(r["text"])
    return sorted(out, key=lambda r: (r["doc"], r["page"]))


def heldout_source(name: str, src: dict, gen: dict, out: Path, budget: int, overlap, count):
    with (out / f"{name}_ids.csv").open(encoding="utf-8") as f:
        train = list(csv.DictReader(f))
    ids = frozenset(r["id"] for r in train)
    last = (train[-1]["file"], int(train[-1]["row_group"]))
    fill, cols = None, [src["id"]]
    if t := src.get("text_from"):
        fill = S3Text(t["bucket"], t["prefix"], ROOT / t["cache"], src["id"])
        cols += t.get("columns", [])
    else:
        cols = ["text"] + cols
    cols += [c for c in (src.get("url"),) if c and c != src["id"]]
    cols += src.get("filter_fields", []) + src.get("log_fields", [])
    groups = tail_groups(row_groups(src["repo"], src["files"], gen["seed"]), last)
    with (out / f"heldout_{name}.jsonl").open("w", encoding="utf-8") as fj:

        def sink(r: dict, t: str) -> None:
            fj.write(json.dumps({"id": r["id"], "text": t}, ensure_ascii=False) + "\n")

        kept, why = draw(
            stream(groups, cols, gen["seed"], fill), src, budget, count,
            gen["blocked_domains"], overlap, gen["ngram_max_hits"], None, sink, ids,
        )  # fmt: skip
    with (out / f"heldout_{name}_ids.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(kept[0]))
        w.writeheader()
        w.writerows(kept)
    return {"pages": len(kept), "tokens": kept[-1]["cum_tokens"], **dict(why)}


def main(config: str) -> None:
    from transformers import AutoTokenizer

    cfg = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    gen, ev, out = cfg["general"], cfg["eval_sets"], ROOT / cfg["out_dir"]
    tok = AutoTokenizer.from_pretrained(cfg["tokenizer"])
    count = lambda t: len(tok(t, add_special_tokens=False)["input_ids"])  # noqa: E731
    stats = {"tokens_per_set": ev["tokens"], "sources": {}}
    overlap = Overlap(report_texts(ROOT / r for r in gen["ngram_roots"]), gen["ngram"])
    for name, src in gen["sources"].items():
        stats["sources"][name] = heldout_source(name, src, gen, out, ev["tokens"], overlap, count)
        print(name, stats["sources"][name], flush=True)
    rows = [json.loads(x) for x in (out / "reports_raw.jsonl").open(encoding="utf-8")]
    docs = cfg["reports"]["phoenix_dev"]
    pages = pick_pages(rows, docs, ev["tokens"], count, ev["seed"])
    with (out / "eval_phoenix_dev.jsonl").open("w", encoding="utf-8") as f:
        for r in pages:
            f.write(json.dumps({"doc": r["doc"], "page": r["page"], "text": r["text"]},
                               ensure_ascii=False) + "\n")  # fmt: skip
    stats["phoenix_dev"] = {"docs": docs, "pages": len(pages),
                            "tokens": sum(count(r["text"]) for r in pages)}  # fmt: skip
    print("phoenix_dev", stats["phoenix_dev"], flush=True)
    (out / "eval_sets_stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:])
