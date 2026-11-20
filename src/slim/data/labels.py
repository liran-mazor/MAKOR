"""Cheap per-page labels for the search index (D39), no model calls.

Per page: company, period and report type from the manifest; page number; the section
heading (last markdown heading on the page, else carried from the page before); and the
page kind, which decides where vision runs (D25):

- image-only: the PDF has almost no text layer but an image covers most of the page;
- blank: no text layer and no image;
- chart: Docling exported an image at least CHART_MIN_SIDE px on its short side
  (logos and banners are thinner);
- table: at least two markdown table rows;
- text: everything else.

`has_table` is kept beside the kind, since a chart page can also hold a table.
"""

import base64
import csv
import re
import struct
import sys
from pathlib import Path

import pymupdf

CHART_MIN_SIDE = 150  # px; gold charts are >= 198, logos <= 71, other images <= 147
NO_TEXT_CHARS = 100  # PDF text-layer chars below which a page has "no text"
IMAGE_ONLY_COVER = 0.5  # share of the page covered by images

_IMG = re.compile(r"!\[Image\]\(data:image/png;base64,([A-Za-z0-9+/=]+)\)")
_HEAD = re.compile(r"^#{1,6}\s+(.+?)\s*$", re.M)


def png_size(b64: str) -> tuple[int, int]:
    head = base64.b64decode(b64[:44])
    return struct.unpack(">II", head[16:24])


def page_kind(md: str, pdf_chars: int, img_cover: float) -> tuple[str, bool]:
    text = _IMG.sub("", md)
    has_table = sum(1 for line in text.splitlines() if line.startswith("|")) >= 2
    if pdf_chars < NO_TEXT_CHARS and img_cover >= IMAGE_ONLY_COVER:
        return "image-only", has_table
    if pdf_chars < 20 and not text.strip():
        return "blank", False
    if any(min(png_size(b)) >= CHART_MIN_SIDE for b in _IMG.findall(md)):
        return "chart", has_table
    return ("table" if has_table else "text"), has_table


def last_heading(md: str) -> str | None:
    heads = _HEAD.findall(_IMG.sub("", md))
    return heads[-1].strip() if heads else None


def pdf_signals(page: pymupdf.Page) -> tuple[int, float]:
    area = page.rect.width * page.rect.height
    cover = 0.0
    for info in page.get_image_info():
        r = pymupdf.Rect(info["bbox"]) & page.rect
        cover += r.width * r.height
    return len(page.get_text().strip()), min(cover / area, 1.0)


def label_all(manifest: Path, raw: Path, pages: Path) -> list[dict]:
    rows = []
    for m in csv.DictReader(manifest.open(encoding="utf-8-sig")):
        stem = m["file"].removesuffix(".pdf")
        heading = ""
        for i, pg in enumerate(pymupdf.open(raw / m["file"]), start=1):
            md = (pages / f"{stem}_p{i}.md").read_text(encoding="utf-8")
            chars, cover = pdf_signals(pg)
            kind, has_table = page_kind(md, chars, cover)
            heading = last_heading(md) or heading
            rows.append(
                {
                    "page_id": f"{stem}_p{i}",
                    "file": m["file"],
                    "company": m["company"],
                    "period": m["period"],
                    "report_type": "annual" if m["period"].endswith("FY") else "quarterly",
                    "page": i,
                    "kind": kind,
                    "has_table": int(has_table),
                    "heading": heading,
                }
            )
    return rows


def main(manifest: Path, raw: Path, pages: Path, out: Path) -> None:
    rows = label_all(manifest, raw, pages)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} pages -> {out}")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:5]))
