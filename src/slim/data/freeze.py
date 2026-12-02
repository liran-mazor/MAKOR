"""Freeze record of the sealed sets (D36, D71, D76, D77, D81): SHA-256 of every private sealed file,
the parsed page text the models read, and the sealed report PDFs. Contents are never committed.

    uv run python -m slim.data.freeze           # write data/sealed_sha256.txt
    uv run python -m slim.data.freeze --check   # before any sealed run: every hash still matches
"""

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "sealed_sha256.txt"
FILES = [
    "data/processed/test/test_questions.csv",
    "data/processed/test/test_cross_company.csv",
    "data/processed/test/test_mismatched.csv",  # D81
    "data/processed/test/search_questions.jsonl",
    "data/processed/faith_drafts/faith_set.csv",
    "data/processed/faith/cell_edit/edits.jsonl",
    "data/processed/faith/cell_edit/inject.jsonl",  # D85, planted-line slice
    "data/processed/test/context_lines.jsonl",
    "data/processed/test/page_labels.csv",
    "data/processed/faith/page_labels.csv",
]
FOLDERS = ["data/processed/test/pages", "data/processed/faith/pages"]
HEAD = [
    "# Sealed-set freeze record (D36, D71, D76, D77): SHA-256 of private files, never committed.",
    "# Folder lines: SHA-256 over (file name, file SHA-256) pairs of its .md files in name order.",
    "# Written and checked by `python -m slim.data.freeze [--check]`.",
]  # fmt: skip


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def folder(d: Path) -> tuple[str, int]:
    h, fs = hashlib.sha256(), sorted(d.glob("*.md"))
    for f in fs:
        h.update(f.name.encode() + b"\0" + hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest(), len(fs)


def lines() -> list[str]:
    out = [f"{sha(ROOT / p)}  {p}" for p in FILES]
    for d in FOLDERS:
        h, n = folder(ROOT / d)
        out.append(f"{h}  {d}/ ({n} pages)")
    pdfs = [p for d in ("test", "faith") for p in sorted((ROOT / "data/raw" / d).glob("*.pdf"))]
    return out + [f"{sha(p)}  {p.relative_to(ROOT).as_posix()}" for p in pdfs]


def main() -> None:
    now = lines()
    if "--check" in sys.argv:
        old = [ln for ln in OUT.read_text(encoding="utf-8").splitlines() if ln and ln[0] != "#"]
        bad = sorted(set(old) ^ set(now))
        print("all sealed hashes match" if not bad else f"MISMATCH in {len(bad)} lines:")
        for ln in bad:
            print(" ", ln.split("  ", 1)[1])
        sys.exit(1 if bad else 0)
    OUT.write_text("\n".join(HEAD + now) + "\n", encoding="utf-8")
    print(f"{len(now)} hashes written")


if __name__ == "__main__":
    main()
