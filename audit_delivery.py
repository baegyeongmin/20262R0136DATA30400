"""Verify saved artifacts and independently replay every final prediction."""
import csv
import json
import hashlib
import joblib
import numpy as np
from common import *
from rare import fused
from verify_submission import verify

def main():
    configuration=json.loads((ROOT/'final_config.json').read_text())
    assert configuration['method']=='fusion_adapter_rare'
    catalog,train,test=load_data()
    manifest_data=json.loads((OUT/'data_manifest.json').read_text())
    for name,digest in manifest_data['sha256'].items():
        assert hashlib.sha256((DATA/name).read_bytes()).hexdigest()==digest,'Dataset changed'
    for name,digest in configuration['artifact_sha256'].items():
        assert hashlib.sha256((CACHE/name).read_bytes()).hexdigest()==digest,'Selected model changed'
    embedding_checks={}
    for kind,n in [('products',50000),('train',20000),('test',19858)]:
        progress=json.loads((CACHE/f'dense_{kind}_progress.json').read_text())
        assert progress['completed']==progress['total']==n and progress['precision']=='int8'
        for family in ['dense','adapter']:
            x=np.load(CACHE/f'{family}_{kind}.npy',mmap_mode='r')
            assert x.shape==(n,384)
            error=0.
            for a in range(0,n,2048):
                block=np.asarray(x[a:a+2048]);assert np.isfinite(block).all()
                error=max(error,float(np.abs(np.linalg.norm(block,axis=1)-1).max()))
            assert error<1e-5
            embedding_checks[f'{family}_{kind}']={'rows':n,'max_unit_norm_error':error}
    model=joblib.load(CACHE/'ranker_adapter_final.joblib')
    selected_iterations=json.loads((OUT/'ranker_adapter_dev_metrics.json').read_text())['best_iteration']
    assert model.booster_.num_trees()==selected_iterations
    status=json.loads((CACHE/'features_adapter_test_progress_v2.json').read_text())
    assert status['completed']==status['total']==len(test)
    x=np.load(CACHE/'features_adapter_test.npy',mmap_mode='r')
    candidates=np.load(CACHE/'candidates_adapter_test.npy')
    replay=[]
    for a in range(0,len(test),256):
        block=np.asarray(x[a:a+256]);assert np.isfinite(block).all()
        scores=model.booster_.predict(block.reshape(-1,block.shape[-1]),num_threads=3).reshape(-1,200)
        assert np.isfinite(scores).all()
        order=np.argsort(-scores,axis=1,kind='stable')
        replay.append(np.take_along_axis(candidates[a:a+256],order,axis=1))
    ranked=np.concatenate(replay)
    assert np.array_equal(ranked,np.load(CACHE/'ranker_adapter_final_test_predictions.npy'))
    other=np.load(CACHE/'rare_test.npz')['idx']
    result=fused(ranked,other,configuration['fusion']['weight'],configuration['fusion']['offset'])
    path=OUT/'2025320605_final.csv'
    with path.open(encoding='utf-8',newline='') as f:rows=list(csv.DictReader(f))
    for row,indices in zip(rows,result):
        assert [row[f'item_id_{k}'] for k in range(1,11)]==[catalog[i]['item_id'] for i in indices]
    checks=verify(path)
    checks.update({'all_predictions_replayed':len(rows),'boosting_iterations':selected_iterations,
        'input_hashes_match':True,'selected_model_hashes_match':True,'embedding_checks':embedding_checks,
        'audit_metrics':json.loads((OUT/'final_audit.json').read_text()),'official_kaggle_score':None})
    save_json(OUT/'delivery_audit.json',checks)
    print('PASS: all 19858 predictions independently replayed; inputs/models match; all embeddings and features finite',flush=True)

if __name__=='__main__':main()
