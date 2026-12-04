#!/usr/bin/env bash
# Parse one filing locally (CPU) with the same Docling settings as runs/kaggle/docling (D20/D42/D45):
# one single-page PDF per page (pypdfium2, as on Kaggle), Docling 2.140.0, --no-ocr --table-mode accurate --to md,
# then the word-order fix (slim.data.wordfix). Used when the Kaggle queue is not worth it
# (phoenixfin_2026_Q2, phoenix_2023_FY). ~9 s/page on the laptop CPU.
#
#   bash runs/docling_local.sh data/raw/phoenix_2023_FY.pdf data/processed/pretrain
#   -> <root>/docling_raw/<stem>_p<i>.md, <root>/pages/<stem>_p<i>.md
# Page labels are a separate step once every filing of the root is parsed, e.g.
#   uv run python -m slim.data.labels <root>/manifest.csv data/raw <root>/pages <root>/page_labels.csv
set -euo pipefail
pdf=$1
root=$2
stem=$(basename "$pdf" .pdf)
split=$(mktemp -d)
trap 'rm -rf "$split"' EXIT
uv run --with pypdfium2 python -c "
import sys, pypdfium2 as pdfium
src = pdfium.PdfDocument(sys.argv[1])
for i in range(len(src)):
    out = pdfium.PdfDocument.new()
    out.import_pages(src, [i])
    out.save(f'{sys.argv[2]}/{sys.argv[3]}_p{i + 1}.pdf')
print(len(src), 'pages')
" "$pdf" "$split" "$stem"
mkdir -p "$root/docling_raw" "$root/pages"
time uvx --from docling==2.140.0 docling convert "$split" --no-ocr --table-mode accurate \
  --to md --output "$root/docling_raw"
uv run python -m slim.data.wordfix "$root/docling_raw" "$root/pages"
echo "$(ls "$root/pages" | grep -c "^${stem}_p") pages of $stem in $root/pages"
