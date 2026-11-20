#!/usr/bin/env bash
# Portable Linux entrypoint. NO Colab CLI/SSH/auth/allocation/purchases/background jobs.
# Usage: bash run_nov20.sh PROJECT_DATA ARTIFACT_ROOT [replay|scratch] [--resume]
# Default replay needs the completed, verified saved-run layout in README_NOV20.md.
# scratch is expensive and requires a CUDA GPU plus adequate CPU RAM/disk.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 USE_TF=0 TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_TELEMETRY=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
PYTHON_BIN="${PYTHON_BIN:-python3}"
LTR_RUNNER="${LTR_RUNNER:-gpu_ltr_memory_runner.py}"
die() { printf '{"error_code":2}\n' >&2; exit 2; }
[[ $# -ge 2 && $# -le 4 ]] || die
MODE="${3:-replay}"; RESUME=0
[[ "$MODE" == replay || "$MODE" == scratch ]] || die
if [[ $# -eq 4 ]]; then [[ "$4" == --resume && "$MODE" == scratch ]] || die; RESUME=1; fi
[[ "$LTR_RUNNER" == gpu_ltr_rebuild.py || "$LTR_RUNNER" == gpu_ltr_memory_runner.py ]] || die
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
cd -- "$SCRIPT_DIR"
DATA="$("$PYTHON_BIN" -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).expanduser().resolve())' "$1")"
ART="$("$PYTHON_BIN" -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).expanduser().resolve())' "$2")"
export PROJECT_DATA="$DATA"
for file in catalog.json train_gold.json test_queries.json; do [[ -f "$DATA/$file" ]] || die; done
# Preflight: isolated tree, pinned source/data receipt, actual environment recording.
"$PYTHON_BIN" - "$DATA" "$ART" "$MODE" "$RESUME" "$LTR_RUNNER" <<'PY'
import hashlib, importlib.metadata, json, os, platform, sys
from pathlib import Path
try:
    data,root=map(Path,sys.argv[1:3]); mode,resume,runner=sys.argv[3:]
    source=Path.cwd().resolve()
    protected=[data]+[source/n for n in ('cache','output','models','.git')]
    assert root!=source and source not in root.parents and root not in source.parents
    assert not any(root==p or p in root.parents or root in p.parents for p in protected)
    if mode=='scratch' and resume=='0': assert not root.exists() or not any(root.iterdir())
    if mode=='replay': assert root.is_dir()
    root.mkdir(parents=True,exist_ok=True)
    def sha(p):
        h=hashlib.sha256()
        with p.open('rb') as f:
            for b in iter(lambda:f.read(4<<20),b''): h.update(b)
        return h.hexdigest()
    config={'version':1,'data_hashes':{n:sha(data/n) for n in ('catalog.json','train_gold.json','test_queries.json')},
            'source_hashes':{p.name:sha(p) for p in sorted(source.glob('*.py'))},
            'entrypoint_sha256':sha(source/'run_nov20.sh'),'ltr_runner':runner}
    receipt=root/'reproduction_config.json'
    if receipt.exists(): assert json.loads(receipt.read_text())==config
    else: receipt.write_text(json.dumps(config,indent=2,sort_keys=True))
    packages=('numpy','scipy','scikit-learn','torch','transformers','lightgbm','joblib','huggingface-hub',
              'tokenizers','safetensors','threadpoolctl','psutil')
    versions={n:importlib.metadata.version(n) for n in packages}
    import torch
    if mode=='scratch': assert torch.cuda.is_available()
    environment={'python':platform.python_version(),'packages':versions,'cuda':torch.version.cuda,
        'gpu':[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        'precision':'fp16 for GPU encode/scoring/training; float32 stored vectors','threads':4}
    env=root/'environment_reproduction.json'
    if not env.exists(): env.write_text(json.dumps(environment,indent=2,sort_keys=True))
    print(json.dumps({'preflight_passed':1,'scratch':int(mode=='scratch')}))
except Exception:
    print('{"error_code":7}'); sys.exit(7)
PY
command -v flock >/dev/null || die
exec 9>"$ART/.run_nov20.lock"
flock -n 9 || { printf '{"error_code":8}\n'; exit 8; }
SPARSE="$ART/sparse400"; CATEGORY="$ART/category"; WORDS="$ART/words3"
CE="$ART/pretrained_ce_v1"; PARENT="$ART/parent600"; SWC="$ART/swc200"
E5="$ART/e5"; LTR="$ART/ltr312"; NN="$ART/nn312"
BASELINE="$ART/fusion_ltr"; NN_FUSION="$ART/fusion_nn"
FIT_ARCHIVE="$ART/fit_pool.tar.gz"

if [[ "$MODE" == scratch ]]; then
  printf '{"stage":1}\n'
  if [[ ! -f "$SPARSE/sparse.json" ]]; then
    "$PYTHON_BIN" gpu_expand.py --data-dir "$DATA" --sparse-run "$SPARSE" prepare-sparse --k 400
  fi
  if [[ ! -f "$CATEGORY/manifest.json" ]]; then
    "$PYTHON_BIN" gpu_category.py --data-dir "$DATA" --run-dir "$CATEGORY" fit \
      --alphas 1 --temperature .1 --kernel-batch 128 --threads 4 --memory-gb 9
  fi
  "$PYTHON_BIN" gpu_category.py --data-dir "$DATA" --run-dir "$CATEGORY" verify --check-data
  # Word fit requires a verified CE FIT pool, not a trained CE model.
  if [[ ! -f "$CE/model/download.json" ]]; then
    "$PYTHON_BIN" gpu_ce_pretrained.py --run-dir "$CE" download-model
  fi
  if [[ ! -f "$CE/prepared.json" ]]; then
    "$PYTHON_BIN" gpu_ce_pretrained.py --data-dir "$DATA" --run-dir "$CE" --reuse-sparse "$SPARSE" prepare \
      --k 400 --candidates 400 --max-length 512 --doc-length 160 --truncation head-tail
  fi
  "$PYTHON_BIN" - "$DATA" "$CE" "$FIT_ARCHIVE" <<'PY'
import argparse, json, os, sys, tarfile
from pathlib import Path
import gpu_ce_pretrained as cp
try:
    cp.ge.libs(); args=argparse.Namespace(data_dir=Path(sys.argv[1]),run_dir=Path(sys.argv[2]))
    cp.load_prepared(args)
    target=Path(sys.argv[3])
    if not target.exists():
        temp=target.with_name(target.name+'.tmp')
        with tarfile.open(temp,'w:gz',compresslevel=1) as out:
            for name in ('prepared.json','prepared/fit.npz'):
                out.add(args.run_dir/name,arcname='runs/pretrained_ce_v1/'+name)
        os.replace(temp,target)
    print(json.dumps({'fit_pool_archive_ready':1}))
except Exception:
    print('{"error_code":7}'); sys.exit(7)
PY
  printf '{"stage":2}\n'
  if [[ ! -f "$WORDS/fit_manifest.json" ]]; then
    "$PYTHON_BIN" gpu_words.py --data-dir "$DATA" --run-dir "$WORDS" fit \
      --epochs 3 --pool-size 100 --pool-archive "$FIT_ARCHIVE" \
      --pool-member runs/pretrained_ce_v1/prepared/fit.npz --memory-gb 9
  fi
  if [[ ! -f "$WORDS/prediction_manifest.json" ]]; then
    "$PYTHON_BIN" gpu_words.py --data-dir "$DATA" --run-dir "$WORDS" predict
  fi
  if [[ ! -f "$PARENT/pool.json" ]]; then
    "$PYTHON_BIN" gpu_postrank.py --data-dir "$DATA" --sparse-run "$SPARSE" --words-run "$WORDS" \
      --category-run "$CATEGORY" --run-dir "$PARENT" prepare-pool --base 400 --budget 600 --category-top 200
  fi
  printf '{"stage":3}\n'
  if [[ ! -f "$CE/selection.json" ]]; then
    ce_resume=()
    if [[ "$RESUME" == 1 && -f "$CE/checkpoints/last.pt" ]]; then ce_resume=(--resume); fi
    "$PYTHON_BIN" gpu_ce_pretrained.py --data-dir "$DATA" --run-dir "$CE" train \
      --epochs 2 --batch-size 2 --grad-accum 8 --hard-negatives 7 --negative-pool 30 \
      --lr 2e-5 --precision fp16 --eval-batch-size 64 --save-every 100 --log-every 20 "${ce_resume[@]}"
  fi
  # Do not coerce a different dev winner into the reference epoch-1 identity.
  "$PYTHON_BIN" - "$WORDS" "$CE" <<'PY'
import json,sys
from pathlib import Path
try:
    w,c=(json.loads((Path(p)/'selection.json').read_text()) for p in sys.argv[1:])
    assert w['epochs']==w['best_epoch']==3 and c['best_epoch']==1
    print('{"reference_epochs_verified":1}')
except Exception:
    print('{"error_code":7}'); sys.exit(7)
PY
  if [[ ! -f "$SWC/pool.json" ]]; then
    "$PYTHON_BIN" gpu_postrank_subset.py prepare --data-dir "$DATA" --pool-run "$PARENT" \
      --words-run "$WORDS" --category-run "$CATEGORY" --run-dir "$SWC" --k 200 --chunk 64
  fi
  for split in dev test; do
    if [[ ! -f "$SWC/${split}_scores.npz" ]]; then
      "$PYTHON_BIN" gpu_postrank.py --data-dir "$DATA" --run-dir "$SWC" --ce-run "$CE" "score-$split" \
        --checkpoint best --precision fp16 --eval-batch-size 64 --score-chunk 64
    fi
  done
  printf '{"stage":4}\n'
  if [[ ! -f "$E5/model/download.json" ]]; then "$PYTHON_BIN" gpu_e5_probe.py --run-dir "$E5" download-model; fi
  if [[ ! -f "$E5/prepared.json" ]]; then "$PYTHON_BIN" gpu_e5_probe.py --data-dir "$DATA" --run-dir "$E5" prepare; fi
  for split in products dev fit test; do
    "$PYTHON_BIN" gpu_e5_probe.py --data-dir "$DATA" --run-dir "$E5" encode \
      --split "$split" --device cuda --precision fp16 --batch-size 64 --chunk 256
  done
  for split in dev test; do
    if [[ ! -f "$E5/${split}_pool_scores.npz" ]]; then
      "$PYTHON_BIN" gpu_e5_probe.py --data-dir "$DATA" --run-dir "$E5" --pool-run "$PARENT" evaluate --split "$split" --device cuda
    fi
  done
  printf '{"stage":5}\n'
  if [[ ! -f "$LTR/prepare.json" ]]; then
    ltr_resume=()
    if [[ "$RESUME" == 1 && -f "$LTR/run.json" ]]; then ltr_resume=(--resume); fi
    "$PYTHON_BIN" "$LTR_RUNNER" --data-dir "$DATA" --words-run "$WORDS" --run-dir "$LTR" \
      --memory-gb 9 --chunk-size 32 --category-features 50000 prepare "${ltr_resume[@]}"
  fi
  if [[ ! -f "$LTR/selection.json" ]]; then
    "$PYTHON_BIN" "$LTR_RUNNER" --data-dir "$DATA" --words-run "$WORDS" --run-dir "$LTR" \
      --memory-gb 9 --chunk-size 32 --category-features 50000 train
  fi
  if [[ ! -f "$LTR/prediction_receipt.json" ]]; then
    "$PYTHON_BIN" "$LTR_RUNNER" --data-dir "$DATA" --words-run "$WORDS" --run-dir "$LTR" \
      --memory-gb 9 --chunk-size 32 --category-features 50000 predict
  fi
  printf '{"stage":6}\n'
  if [[ ! -f "$NN/selection.json" ]]; then
    nn_resume=()
    if [[ "$RESUME" == 1 && -f "$NN/run.json" ]]; then nn_resume=(--resume); fi
    "$PYTHON_BIN" gpu_neural_rerank.py --data-dir "$DATA" --ltr-run "$LTR" --run-dir "$NN" --memory-gb 3 \
      train --batch-size 64 --eval-batch-size 64 --save-every 50 "${nn_resume[@]}"
  fi
  if [[ ! -f "$NN/prediction_receipt.json" ]]; then
    "$PYTHON_BIN" gpu_neural_rerank.py --data-dir "$DATA" --ltr-run "$LTR" --run-dir "$NN" --memory-gb 3 \
      predict --eval-batch-size 64
  fi
fi

# Replay and scratch converge here. Verify saved-run receipts BEFORE fusion.
printf '{"stage":7}\n'
"$PYTHON_BIN" - "$DATA" "$ART" <<'PY'
import argparse,json,sys
from pathlib import Path
import gpu_experiment as ge
import gpu_expand as gx
import gpu_category as category
import gpu_words as words
import gpu_postrank as gp
import gpu_ce_pretrained as cp
import gpu_e5_probe as e5
import gpu_neural_rerank as nn
import gpu_late_fusion as glf
try:
    data,root=map(Path,sys.argv[1:]); ge.libs()
    ns=lambda **kw:argparse.Namespace(data_dir=data,**kw)
    _,word=words.load_run(ns(run_dir=root/'words3'))
    assert word['epochs']==word['best_epoch']==3
    gx.load_sparse(ns(sparse_run=root/'sparse400'),word['split_hash'])
    category.load_category_run(root/'category',data_dir=data)
    ids={}; pool_meta={}
    for run in ('parent600','swc200'):
        for split in ('dev','test'):
            pool_meta[run],arrays=gp.load_pool(ns(run_dir=root/run),split)
            if run=='parent600': ids[split]=arrays['query_ids'].tolist()
            del arrays
    ce_args=ns(run_dir=root/'pretrained_ce_v1')
    prepared=cp.load_prepared(ce_args); checkpoint,ce_selection=cp.selected(ce_args,prepared)
    assert ce_selection['best_epoch']==1
    del checkpoint
    for split in ('products','dev','fit','test'):
        encoded=e5.load_encoded(root/'e5',split,data_dir=data)
        encoded['vectors']._mmap.close()
    for split in ('dev','test'):
        for name,directory in (('ce','swc200'),('e5','e5')):
            filename=f'{split}_scores.npz' if name=='ce' else f'{split}_pool_scores.npz'
            _,_,meta=glf.load_extra(root/directory/filename,ids[split],word['source_hashes'])
            config=json.loads(meta['scoring_config_json'])
            if name=='ce':
                assert meta['checkpoint_sha256']==ce_selection['checkpoint_sha256']
                assert config['ce_prepared_fingerprint']==prepared['fingerprint']
                assert config['pool_fingerprint']==pool_meta['swc200']['fingerprint']
            else:
                assert meta['checkpoint_sha256']==e5.WEIGHTS_SHA and config['model']==e5.MODEL
                assert config['revision']==e5.REVISION and config['prepared_fingerprint']==encoded['meta']['fingerprint']
                assert config['pool_fingerprint']==pool_meta['parent600']['fingerprint']
    args=ns(ltr_run=root/'ltr312'); bundle=nn.inputs(args)
    nn.close_maps(bundle['arrays'].values())
    x,pool,ids=nn.verified_test(args,bundle); nn.close_maps((x,pool))
    selected=nn.read(root/'nn312/selection.json')
    assert selected['config']['batch_size']==64 and selected['config']['epochs']==12
    assert selected['source_fingerprint']==bundle['source']['fingerprint']
    assert nn.digest(root/'nn312/best.pt')==selected['best_sha256']
    assert nn.digest(root/'nn312/dev_scores.npz')==selected['dev_scores_sha256']
    nn.load_checkpoint(root/'nn312/best.pt',bundle['source'],selected['config'])
    proof=nn.read(root/'nn312/prediction_receipt.json')
    assert proof['best_sha256']==selected['best_sha256'] and proof['gold_injected'] is False
    assert nn.digest(root/'nn312/test_scores.npz')==proof['scores_sha256']
    print('{"saved_artifacts_verified":1}')
except Exception:
    print('{"error_code":7}'); sys.exit(7)
PY
for component in ltr nn; do
  if [[ "$component" == ltr ]]; then scores="$LTR/dev_scores.npz"; fusion="$BASELINE"; else scores="$NN/dev_scores.npz"; fusion="$NN_FUSION"; fi
  if [[ ! -f "$fusion/recipe.json" ]]; then
    "$PYTHON_BIN" gpu_multi_fusion.py --data-dir "$DATA" --pool-run "$PARENT" --words-run "$WORDS" \
      --category-run "$CATEGORY" --ce-scores "$SWC/dev_scores.npz" --ltr-scores "$scores" \
      --e5-scores "$E5/dev_pool_scores.npz" --run-dir "$fusion" dev
  fi
done
# Higher measured primary dev wins; exact tie -> LTR reference. No test labels.
"$PYTHON_BIN" - "$DATA" "$ART" <<'PY'
import argparse,csv,json,os,shutil,sys
from pathlib import Path
import gpu_multi_fusion as mf
try:
    data,root=map(Path,sys.argv[1:]); mf.ge.libs()
    recipes={n:mf.read_json(root/('fusion_'+n)/'recipe.json') for n in ('ltr','nn')}
    for name,value in recipes.items():
        mf.validate_recipe(value)
        dev=mf.read_json(root/('fusion_'+name)/'dev_receipt.json')
        assert dev['recipe_fingerprint']==value['fingerprint']
        model=root/('ltr312' if name=='ltr' else 'nn312')
        expected={'ce':root/'swc200/dev_scores.npz','ltr':model/'dev_scores.npz','e5':root/'e5/dev_pool_scores.npz'}
        assert dev['extra_files_sha256']=={n:mf.digest(p) for n,p in expected.items()}
    for n in ('ce','e5'):
        assert recipes['ltr']['provenance']['extras'][n]==recipes['nn']['provenance']['extras'][n]
    assert recipes['ltr']['provenance']['fusion']==recipes['nn']['provenance']['fusion']
    chosen='nn' if recipes['nn']['dev_recall_at_10']>recipes['ltr']['dev_recall_at_10'] else 'ltr'
    recipe=recipes[chosen]; run=root/('fusion_'+chosen); model=root/('nn312' if chosen=='nn' else 'ltr312')
    common_args=['--data-dir',str(data),'--pool-run',str(root/'parent600'),'--words-run',str(root/'words3'),
        '--category-run',str(root/'category'),'--ce-scores',str(root/'swc200/test_scores.npz'),
        '--ltr-scores',str(model/'test_scores.npz'),'--e5-scores',str(root/'e5/test_pool_scores.npz'),'--run-dir',str(run)]
    if not (run/'prediction_receipt.json').exists(): assert mf.main(common_args+['test'])==0
    proof=mf.read_json(run/'prediction_receipt.json')
    assert proof['recipe_fingerprint']==recipe['fingerprint'] and proof['provenance']==recipe['provenance']
    assert proof['gold_used'] is False and mf.digest(run/'predictions.csv')==proof['csv_sha256']
    assert proof['extra_files_sha256']=={n:mf.digest(p) for n,p in {
        'ce':root/'swc200/test_scores.npz','ltr':model/'test_scores.npz','e5':root/'e5/test_pool_scores.npz'}.items()}
    ns=argparse.Namespace(data_dir=data,run_dir=root/'repro_validation')
    _,catalog,_,rows,_=mf.ge.common_data(ns,test=True)
    assert len(catalog)==50000 and len(rows)==19858
    valid={str(r['item_id']) for r in catalog}
    def validate(path):
        with path.open(encoding='utf-8',newline='') as f:
            reader=csv.reader(f); assert next(reader)==['query_id']+[f'item_id_{i}' for i in range(1,11)]
            count=0
            for count,row in enumerate(reader,1):
                assert count<=len(rows) and len(row)==11 and row[0]==str(rows[count-1]['query_id'])
                assert len(set(row[1:]))==10 and all(v in valid for v in row[1:])
            assert count==19858
    validate(run/'predictions.csv')
    final=root/'nov20_final'; final.mkdir(exist_ok=True)
    names=('predictions.csv','2025320605_final.csv'); expected=proof['csv_sha256']
    for name in names:
        if (final/name).exists(): assert mf.digest(final/name)==expected
    for name in names:
        target=final/name
        if not target.exists():
            temp=target.with_name(target.name+'.tmp')
            with (run/'predictions.csv').open('rb') as src,temp.open('wb') as dst: shutil.copyfileobj(src,dst,4<<20)
            assert mf.digest(temp)==expected; os.replace(temp,target)
        validate(target)
    receipt={'version':1,'selected_nn':int(chosen=='nn'),'selected_recipe_fingerprint':recipe['fingerprint'],
        'selected_recipe_sha256':mf.digest(run/'recipe.json'),'dev_recall_at_10':recipe['dev_recall_at_10'],
        'csv_files':{n:mf.digest(final/n) for n in names},'rows':19858,'data_hashes':recipe['provenance']['fusion']['source_hashes'],
        'provenance':recipe['provenance'],'model_sha256':{n:m['checkpoint_sha256'] for n,m in recipe['provenance']['extras'].items() if m},
        'entrypoint_sha256':mf.digest(Path('run_nov20.sh')),'audit_used':False,'test_tuning':False,'kaggle_claim':False}
    if (final/'receipt.json').exists(): assert mf.read_json(final/'receipt.json')==receipt
    else: mf.atomic_json(final/'receipt.json',receipt)
    print(json.dumps({'reproduction_complete':1,'selected_nn':int(chosen=='nn'),'rows':19858,
                      'best_primary_dev':recipe['dev_recall_at_10']}))
except Exception:
    print('{"error_code":7}'); sys.exit(7)
PY
