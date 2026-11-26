#!/usr/bin/env bash
# Extract the text of a PDF (CPU job): GPUS=0 rcp/submit.sh pdftext <pdf> <out.txt>
# Installs pypdf into the container's /tmp only (README_TEAM §6: downloads in CPU jobs).
set -euo pipefail
pip install -q --target /tmp/pdfdeps pypdf
python -I -c "import sys; sys.path.insert(0, '/tmp/pdfdeps'); from pypdf import PdfReader; r = PdfReader(sys.argv[1]); open(sys.argv[2], 'w').write('\n'.join(f'=== page {i+1} ===\n' + (p.extract_text() or '') for i, p in enumerate(r.pages)))" "$1" "$2"
echo "[pdftext] done $(wc -c < "$2") chars"
