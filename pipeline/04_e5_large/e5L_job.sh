# ku-bda-63 L4 (2026-12-19): catalog-only e5-large expert with leaf-puzzle batches, full epoch, rot5 TTA export.
cd /home/ec2-user/SageMaker/e5L; [ -f work/e5Lout/DONE ] && { echo "e5L already done, skip"; exit 0; }
mkdir -p in work
for f in catalog.json test_queries.json train_gold.json e5l1p_model.pt pr_in.npz q8col_test_pool_scores.npz; do cat up/$f.part* > in/$f; done
cp up/train_top30.npy up/pseudo_v2.npz in/; (cd in && sha256sum *) > sha_vm.txt
PY=$(ls -d /home/ec2-user/anaconda3/envs/pytorch*/bin/python 2>/dev/null | head -1); [ -z "$PY" ] && PY=python3; echo "PY $PY" > STATUS.env
$PY -m pip install -q "transformers<5" sentencepiece > pip.log 2>&1
echo RUN > STATUS; INP=$PWD/in OUT=$PWD/work TAG=e5L NOREV=1 LEAFB=1 NOSTEP0=1 TLIM=9000 $PY e5L_job.py > e5L.log 2>&1 || { echo FAIL > STATUS; exit 1; }
echo DONE > STATUS
