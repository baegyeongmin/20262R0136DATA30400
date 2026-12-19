#!/usr/bin/env bash
# Reproduce the final submission (public Recall@10 0.90462): re-run the final stage
# (pipeline/08_final_fusion/kaggle_v73) as a Kaggle CPU notebook and compare its output with submission/2025320605_final.csv.
# Needs: the kaggle CLI logged in (~/.kaggle/kaggle.json) and PROJECT_DATA = the folder with the course files
# train_gold.json and test_queries.json (they are uploaded to YOUR Kaggle account as a PRIVATE dataset, never made public).
# Optional: bash run_all.sh --baselines   also runs the course baselines (BM25, dense, fine-tuning, LambdaRank) locally first.
set -euo pipefail
cd "$(dirname "$0")"
PY=$(command -v python3 || command -v python)
: "${PROJECT_DATA:?set PROJECT_DATA to the folder that holds train_gold.json and test_queries.json}"

if [ "${1:-}" = "--baselines" ]; then
  (cd baselines && bash run_experiments.sh)
fi

USERNAME="${KAGGLE_USERNAME:-$(kaggle config view | awk -F': ' '/username/ {print $2}' | tr -d ' ')}"
DATA_SLUG="${USERNAME}/data304-course-data-20261219"
KERNEL_SLUG="${USERNAME}/data304-final-repro"
WORK=$(mktemp -d)

# 1) the two course files as a private Kaggle dataset (skipped if it already exists)
if ! kaggle datasets files "$DATA_SLUG" >/dev/null 2>&1; then
  mkdir -p "$WORK/data"
  cp "$PROJECT_DATA/train_gold.json" "$PROJECT_DATA/test_queries.json" "$WORK/data/"
  printf '{"title": "data304-course-data-20261219", "id": "%s", "licenses": [{"name": "unknown"}]}\n' "$DATA_SLUG" > "$WORK/data/dataset-metadata.json"
  kaggle datasets create -p "$WORK/data"
  until kaggle datasets status "$DATA_SLUG" 2>&1 | grep -qi ready; do sleep 20; done
fi

# 2) the final notebook, reading the released intermediate files plus your course-data dataset
mkdir -p "$WORK/kernel"
cp pipeline/08_final_fusion/kaggle_v73/run.py "$WORK/kernel/run.py"
"$PY" - "$WORK/kernel" "$KERNEL_SLUG" "$DATA_SLUG" <<'PYEOF'
import json, sys
work, slug, data = sys.argv[1:4]
meta = json.load(open('pipeline/08_final_fusion/kaggle_v73/kernel-metadata.json'))
meta.update(id=slug, title=slug.split('/')[1])
meta['dataset_sources'] = [d for d in meta['dataset_sources'] if 'course-data' not in d] + [data]
json.dump(meta, open(work + '/kernel-metadata.json', 'w'), indent=1)
PYEOF
kaggle kernels push -p "$WORK/kernel"
echo "Kaggle notebook $KERNEL_SLUG pushed; the final CSV is written after about 10 minutes, the whole run takes about 20 minutes."
while true; do
  sleep 60
  STATUS=$(kaggle kernels status "$KERNEL_SLUG" 2>&1 | tr '[:upper:]' '[:lower:]')
  case "$STATUS" in
    *complete*) break ;;
    *error*|*cancel*) echo "$STATUS"; exit 1 ;;
  esac
done

# 3) compare with the submitted file
mkdir -p repro_output
kaggle kernels output "$KERNEL_SLUG" -p repro_output
cp repro_output/sub_v46_v59e5Lrep_L2.0_K0.9_T6.0_cap1.0_ins10.csv repro_output/2025320605_final.csv
"$PY" - <<'PYEOF'
import hashlib
md5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
a, b = md5('repro_output/2025320605_final.csv'), md5('submission/2025320605_final.csv')
print('reproduced', a, '| submitted', b, '->', 'IDENTICAL' if a == b else 'DIFFERENT')
PYEOF
