"""Four predeclared dev-only additions to the frozen seven-source recipe."""
from pathlib import Path
import argparse,contextlib,io,json
import gpu_seven_fusion as seven

root=Path(__file__).resolve().parent
out=root/'output/experiments/e5_lora_addition_dev.json'
assert not out.exists()
args=argparse.Namespace(data_dir=root.parent/'project_release/project_release',
    run_dir=root/'gpu_runs/lora_addition_probe_work',pool_run=root/'gpu_runs/postrank_nov20_v1',
    words_run=root/'gpu_runs/words_nov20_v1',category_run=root/'gpu_runs/category_nov19_v1',
    ce_scores=root/'output/swc200_resume2_backup/dev_scores.npz',
    ltr_scores=root/'output/final_pipeline_v1/cpu/nn/dev_scores.npz',
    tree_scores=root/'output/gpu_colab/ltr_rebuild_dev_scores.npz',
    e5_scores=root/'output/gpu_colab/e5_dev_pool_scores.npz',
    base_fusion_run=root/'gpu_runs/multi_ce200_nn_e5_pipeline_v1',chunk=64)
path=root/'gpu_runs/seven_nn_original_tree_v1/recipe.json'
base=seven.read_json(path)
seven.validate_seal(base)
seven.mf.ge.libs()
from threadpoolctl import threadpool_limits
with contextlib.redirect_stdout(io.StringIO()),threadpool_limits(limits=4):
    pool,ids,terms,provenance,receipt=seven.inputs(args,'dev')
    assert provenance==base['provenance']
    common,catalog,train,_,splits=seven.mf.ge.common_data(args,test=False)
    rows=[train[int(i)] for i in splits[1]]
    assert [str(r['query_id']) for r in rows]==list(ids)
    gold=common.gold_indices(catalog,rows)
    addition=root/'output/e5_query_lora_resume2_backup/dev_e5_lora_pool_scores.npz'
    before=seven.digest(addition)
    source,scores,meta=seven.mf.glf.load_extra(addition,ids,provenance['base']['provenance']['fusion']['source_hashes'])
    assert before==seven.digest(addition)
    assert json.loads(meta['scoring_config_json'])['kind']=='e5_query_lora_fixed_documents'
    term=seven.mf.glf.align(pool,source,seven.mf.glf.source_rrf(source,scores))
    trials=[]
    for weight in [0.,.25,.5,1.]:
        top=seven.mf.glf.fuse(pool,{**terms,'lora':term},{**base['weights'],'lora':weight})
        trials.append({'weight':weight,'dev_recall_at_10':seven.mf.glf.recall(top,gold)})
assert trials[0]['dev_recall_at_10']==base['dev_recall_at_10']
best=max(trials,key=lambda r:r['dev_recall_at_10'])
record={'base_recipe_sha256':seven.digest(path),'base_fingerprint':base['fingerprint'],
    'base_weights_frozen':base['weights'],'addition_metadata':meta,'addition_file_sha256':before,
    'trials':trials,'best':best,'accepted':best['dev_recall_at_10']>base['dev_recall_at_10'],
    'audit_used':False,'test_tuning':False,'selection_biased_dev':True,'inputs':receipt,
    'source_sha256':seven.digest(Path(__file__))}
out.parent.mkdir(parents=True,exist_ok=True)
seven.atomic_json(out,record)
print(json.dumps({'lora_addition_best_dev_recall_at_10':best['dev_recall_at_10'],
    'weight':best['weight'],'accepted':int(record['accepted']),'trials':len(trials)}),flush=True)
