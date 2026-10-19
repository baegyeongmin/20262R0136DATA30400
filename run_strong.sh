#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python}"
# Prerequisites: run_experiments.sh, then run_improvements.sh.
"$PYTHON" learned_words.py --stage dev
"$PYTHON" learned_words.py --stage finish
"$PYTHON" word_crossfit.py
"$PYTHON" crossfit_rank.py --stage dev
"$PYTHON" -c 'import joblib; from common import *; from rare import retrieve; from consensus import retrieve as presence; c,t,_=load_data(include_test=False); s=joblib.load(CACHE/"rare.joblib"); retrieve(s,t,"train"); presence(s,t,"train","presence")'
"$PYTHON" expanded_rank.py --stage dev
"$PYTHON" strong_select.py --stage dev
if "$PYTHON" -c 'import json; from common import OUT; raise SystemExit(0 if json.loads((OUT/"strong_selection.json").read_text())["best"]["weights"].get("crossfit") else 1)'; then
    "$PYTHON" crossfit_rank.py --stage finish
fi
if "$PYTHON" -c 'import json; from common import OUT; raise SystemExit(0 if json.loads((OUT/"strong_selection.json").read_text())["best"]["weights"].get("expanded") else 1)'; then
    "$PYTHON" expanded_rank.py --stage finish
fi
"$PYTHON" strong_select.py --stage finish
"$PYTHON" strong_validate.py
