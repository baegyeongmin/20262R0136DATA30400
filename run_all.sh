#!/usr/bin/env bash
# Reproduce the final submission (public Recall@10 0.90371) by re-running the final stage
# (pipeline/08_final_fusion/kaggle_v64) as a Kaggle CPU notebook, then compare it with submission/2025320605_final.csv.
# Needs: the kaggle CLI, logged in (~/.kaggle/kaggle.json), and read access to the Kaggle inputs listed in README.md.
# Optional: bash run_all.sh --baselines   also runs the course baselines (BM25, dense, fine-tuning, LambdaRank) locally.
set -euo pipefail
cd "$(dirname "$0")"
PY=$(command -v python3 || command -v python)

if [ "${1:-}" = "--baselines" ]; then
  (cd baselines && bash run_experiments.sh)
fi

USERNAME="${KAGGLE_USERNAME:-$(kaggle config view | awk -F': ' '/username/ {print $2}' | tr -d ' ')}"
SLUG="${USERNAME}/data304-final-repro"
WORK=$(mktemp -d)
cp pipeline/08_final_fusion/kaggle_v64/run.py "$WORK/run.py"
"$PY" - "$WORK" "$SLUG" <<'PYEOF'
import json, sys
work, slug = sys.argv[1], sys.argv[2]
meta = json.load(open('pipeline/08_final_fusion/kaggle_v64/kernel-metadata.json'))
meta.update(id=slug, title=slug.split('/')[1])
json.dump(meta, open(work + '/kernel-metadata.json', 'w'), indent=1)
PYEOF
kaggle kernels push -p "$WORK"
echo "Kaggle notebook $SLUG pushed; the final CSV is written after about 10 minutes, the whole run takes about 20 minutes."
while true; do
  sleep 60
  STATUS=$(kaggle kernels status "$SLUG" 2>&1 | tr '[:upper:]' '[:lower:]')
  case "$STATUS" in
    *complete*) break ;;
    *error*|*cancel*) echo "$STATUS"; exit 1 ;;
  esac
done
mkdir -p repro_output
kaggle kernels output "$SLUG" -p repro_output
cp repro_output/sub_v46_v59t5_L2.0_K0.9_T6.0_cap1.0_ins10.csv repro_output/2025320605_final.csv
"$PY" - <<'PYEOF'
import hashlib
md5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
a, b = md5('repro_output/2025320605_final.csv'), md5('submission/2025320605_final.csv')
print('reproduced', a, '| submitted', b, '->', 'IDENTICAL' if a == b else 'DIFFERENT')
PYEOF
