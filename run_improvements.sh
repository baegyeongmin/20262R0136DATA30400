#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python}"
# First run run_experiments.sh to reproduce the v1 prerequisites and original split.
"$PYTHON" improve.py --stage dev
"$PYTHON" -c 'import joblib; from common import *; from consensus import retrieve; c,t,_=load_data(include_test=False); _,d,_=split_indices(t); s=joblib.load(CACHE/"rare.joblib"); [retrieve(s,[t[i] for i in d],"dev",m) for m in ["balanced","presence","strong_idf"]]'
"$PYTHON" ensemble.py --stage dev
"$PYTHON" improve.py --stage finish
"$PYTHON" ensemble.py --stage finish
"$PYTHON" audit_improvements.py
