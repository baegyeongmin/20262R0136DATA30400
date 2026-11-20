#!/usr/bin/env bash
set -euo pipefail
# Run from the repository root, in a CUDA environment. Data stays local to that VM.
DATA_DIR="${1:-../project_release/project_release}"
RUN_DIR="${2:-gpu_runs/pretrained_repro}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
export PROJECT_DATA="$DATA_DIR"
export USE_TF=0
export HF_HUB_DISABLE_TELEMETRY=1
if [[ ! -f "$RUN_DIR/model/download.json" ]]; then
  "$PYTHON_BIN" gpu_ce_pretrained.py --run-dir "$RUN_DIR" download-model
fi
if [[ ! -f "$RUN_DIR/prepared.json" ]]; then
  "$PYTHON_BIN" gpu_ce_pretrained.py --data-dir "$DATA_DIR" --run-dir "$RUN_DIR" prepare
fi
if [[ ! -f "$RUN_DIR/selection.json" ]]; then
  resume=()
  if [[ -f "$RUN_DIR/checkpoints/last.pt" ]]; then resume=(--resume); fi
  "$PYTHON_BIN" gpu_ce_pretrained.py --data-dir "$DATA_DIR" --run-dir "$RUN_DIR" train \
    --epochs 2 --batch-size 2 --grad-accum 8 --eval-batch-size 64 \
    --save-every 100 --log-every 20 "${resume[@]}"
fi
# Validate reused model/data/source receipts even when the CSV already exists.
"$PYTHON_BIN" - "$DATA_DIR" "$RUN_DIR" <<'PY'
import argparse
from pathlib import Path
import gpu_ce_pretrained as model
model.ge.libs()
args=argparse.Namespace(data_dir=Path(__import__('sys').argv[1]).resolve(),
                        run_dir=Path(__import__('sys').argv[2]).resolve())
meta=model.load_prepared(args)
_, selection=model.selected(args,meta)
csv=args.run_dir/'predictions.csv'
if csv.exists():
    receipt=model.read_json(args.run_dir/'prediction_receipt.json')
    assert model.digest(csv)==receipt['csv_sha256']
    assert selection['checkpoint_sha256']==receipt['checkpoint_sha256']
PY
if [[ ! -f "$RUN_DIR/predictions.csv" ]]; then
  "$PYTHON_BIN" gpu_ce_pretrained.py --data-dir "$DATA_DIR" --run-dir "$RUN_DIR" predict \
    --eval-batch-size 64 --score-chunk 64
fi
"$PYTHON_BIN" verify_submission.py "$RUN_DIR/predictions.csv"
