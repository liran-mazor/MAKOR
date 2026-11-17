"""Parse every gold page with one parser, cache the output, and score it (D20, D22).

    uv run python -m slim.data.parse_check text      # PDF text layer, plain lines
    uv run python -m slim.data.parse_check text_md   # PDF text layer as markdown tables
    uv run python -m slim.data.parse_check <name>    # any parser whose outputs are already cached
    uv run python -m slim.data.parse_check <name> unseen  # score on gold_cells_unseen.csv (D42)

Outputs go to data/processed/parse_check/<parser>/<file>_p<page>.md (one per page) and
data/processed/parse_check/<parser>_scores.csv (one row per gold cell).
"""

import csv
import sys
from collections import Counter
from pathlib import Path

from slim.data.cellcheck import score

ROOT = Path(__file__).resolve().parents[3]
GOLD = ROOT / "data" / "gold_cells.csv"
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed" / "parse_check"


def parse_text(pdf: Path, page: int) -> str:
    import pymupdf

    with pymupdf.open(pdf) as d:
        return d[page - 1].get_text()


def parse_text_md(pdf: Path, page: int) -> str:
    import pymupdf
    import pymupdf4llm

    with pymupdf.open(pdf) as d:
        return pymupdf4llm.to_markdown(d, pages=[page - 1], show_progress=False)


PARSERS = {"text": parse_text, "text_md": parse_text_md}


def page_path(parser: str, file: str, page: int) -> Path:
    return OUT / parser / f"{Path(file).stem}_p{page}.md"


def main(parser: str, split: str = "") -> None:
    gold_path = GOLD.with_name(f"gold_cells_{split}.csv") if split else GOLD
    gold = list(csv.DictReader(gold_path.open(encoding="utf-8-sig")))
    (OUT / parser).mkdir(parents=True, exist_ok=True)
    rows = []
    for g in gold:
        p = page_path(parser, g["file"], int(g["page"]))
        if not p.exists():
            if parser not in PARSERS:
                rows.append({**_key(g), "parsed": "n", "found": "", "label": "", "cell": ""})
                continue
            p.write_text(PARSERS[parser](RAW / g["file"], int(g["page"])), encoding="utf-8")
        s = score(p.read_text(encoding="utf-8"), g)
        rows.append(
            {
                **_key(g),
                "parsed": "y",
                "found": int(s.found),
                "label": int(s.label),
                "cell": int(s.cell),
            }
        )
    out = OUT / f"{parser}_scores{'_' + split if split else ''}.csv"
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary(rows)


def _key(g: dict) -> dict:
    return {k: g[k] for k in ("id", "src", "file", "page", "kind")}


def summary(rows: list[dict]) -> None:
    done = [r for r in rows if r["parsed"] == "y"]
    print(f"cells parsed: {len(done)}/{len(rows)}")
    for kind in ["all", *sorted(Counter(r["kind"] for r in done))]:
        sub = [r for r in done if kind == "all" or r["kind"] == kind]
        f, lab, c = (sum(r[k] for r in sub) for k in ("found", "label", "cell"))
        print(f"{kind:10} n={len(sub):3}  found={f:3}  label={lab:3}  cell={c:3}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
