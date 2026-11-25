# Docling 2.140.0 on every page of a set of filings, same settings as D20/D42/D45:
# one single-page PDF per page, --no-ocr --table-mode accurate --to md.
# PART/PARTS split the filings across parallel Kaggle sessions (filing i goes to i % PARTS).
# The word-order fix (slim.data.wordfix) is applied locally afterwards.
import glob
import os
import subprocess
import sys
import time

PART, PARTS = 0, 2
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "docling==2.140.0", "pypdfium2"], check=True
)
import pypdfium2 as pdfium

pdfs = sorted(glob.glob("/kaggle/input/**/*.pdf", recursive=True))[PART::PARTS]
print(len(pdfs), "filings:", [os.path.basename(p) for p in pdfs], flush=True)
pages = "/tmp/pages"
os.makedirs(pages, exist_ok=True)
n = 0
for p in pdfs:
    stem = os.path.splitext(os.path.basename(p))[0]
    src = pdfium.PdfDocument(p)
    for i in range(len(src)):
        out = pdfium.PdfDocument.new()
        out.import_pages(src, [i])
        out.save(f"{pages}/{stem}_p{i + 1}.pdf")
        n += 1
print(n, "pages", flush=True)
t0 = time.time()
r = subprocess.run(
    [
        "docling",
        "convert",
        pages,
        "--no-ocr",
        "--table-mode",
        "accurate",
        "--to",
        "md",
        "--output",
        "/kaggle/working/docling",
    ]
)
done = len(glob.glob("/kaggle/working/docling/*.md"))
print(f"exit {r.returncode}, {done}/{n} pages, {time.time() - t0:.0f}s", flush=True)
