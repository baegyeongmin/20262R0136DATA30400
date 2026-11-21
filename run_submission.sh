#!/usr/bin/env bash
# Reproduce the selected eight-source CSV from verified saved component scores.
# Usage: bash run_submission.sh DATA_DIR RESTORED_ARTIFACT_ROOT NEW_OUTPUT_DIR
set -euo pipefail
[[ $# -eq 3 ]] || { printf 'Usage: bash run_submission.sh DATA_DIR ARTIFACT_ROOT NEW_OUTPUT_DIR\n' >&2; exit 2; }
export PYTHONDONTWRITEBYTECODE=1 USE_TF=0 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
cd -- "$SCRIPT_DIR"
"${PYTHON_BIN:-python3}" -B replay_eight_nov20.py --data-dir "$1" --artifact-root "$2" --out-dir "$3"
