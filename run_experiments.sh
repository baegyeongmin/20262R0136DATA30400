#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python}"
# PROJECT_DATA may override the release location. Download stage reads no review files.
"$PYTHON" download_model.py
"$PYTHON" lexical.py --mode all
"$PYTHON" reviewaware.py --mode all
"$PYTHON" rerank.py --variant enhanced
"$PYTHON" dense.py --mode all
"$PYTHON" adapter.py
"$PYTHON" category.py
"$PYTHON" rerank.py --variant adapter
"$PYTHON" rare.py --mode dev
"$PYTHON" finalize.py
"$PYTHON" verify_submission.py output/2025320605_final.csv
"$PYTHON" audit_delivery.py
