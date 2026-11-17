"""Reverse word order inside Hebrew table cells of a cached parse (Docling bug, D42).

Frozen 2026-11-17 before the unseen-page check: do not edit until that check is scored.

    uv run python -m slim.data.wordfix <src_dir> <dst_dir>
"""

import re
import sys
from pathlib import Path

HEB = re.compile("[֐-׿]")


def fix_cell(c: str) -> str:
    return " ".join(reversed(c.split())) if HEB.search(c) else c


def fix_page(text: str) -> str:
    out = []
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("|"):
            line = "|" + "|".join(" " + fix_cell(c) + " " for c in s.strip("|").split("|")) + "|"
        out.append(line)
    return "\n".join(out)


def main(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.glob("*.md"):
        (dst / f.name).write_text(fix_page(f.read_text(encoding="utf-8")), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
