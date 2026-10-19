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
"$PYTHON" rerank.py --variant dense
"$PYTHON" adapter.py
"$PYTHON" rerank.py --variant adapter
# Choose the final variant from dev results before running finalization/audit.
