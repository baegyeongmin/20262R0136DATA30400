"""Independent replay of improved submissions; no source text is ever logged."""
import csv
import hashlib
import json
import joblib
import numpy as np
from common import *
from verify_submission import verify


def independent_fusion(sources,weights,offset):
    result=[]
    for rows in zip(*sources):
        ids=np.concatenate(rows)
        score=np.concatenate([weight/(np.arange(len(row))+1+offset) for row,weight in zip(rows,weights)])
        unique,inverse=np.unique(ids,return_inverse=True)
        summed=np.bincount(inverse,weights=score)
        result.append(unique[np.lexsort((unique,-summed))[:10]])
    return np.asarray(result,dtype=np.int32)


def main():
    catalog,_,test=load_data()
    config=json.loads((OUT/'v2_selection.json').read_text())['best']
    model=joblib.load(CACHE/'ranker_v2_final.joblib')
    x=np.load(CACHE/'features_v2_test.npy',mmap_mode='r')
    candidates=np.load(CACHE/'candidates_adapter_test.npy')
    recorded=np.load(CACHE/'ranker_v2_final_test_predictions.npy')
    assert x.shape==(19858,200,88)
    assert model.booster_.num_trees()==config['iterations']
    for a in range(0,len(test),128):
        chunk=np.asarray(x[a:a+128]);assert np.isfinite(chunk).all()
        pred=model.booster_.predict(chunk.reshape(-1,chunk.shape[-1]),num_threads=3).reshape(-1,200)
        ordered=np.take_along_axis(candidates[a:a+128],np.argsort(-pred,axis=1,kind='stable'),axis=1)
        assert np.array_equal(ordered,recorded[a:a+128])
    rare=np.load(CACHE/'rare_test.npz')['idx']
    versions={'v2':independent_fusion([recorded,rare],[1,config['weight']],config['offset'])}
    if (OUT/'consensus_selection.json').exists():
        choice=json.loads((OUT/'consensus_selection.json').read_text())['best']
        extra=np.load(CACHE/f"consensus_{choice['mode']}_test.npz")['idx']
        versions['v3']=independent_fusion([recorded,rare,extra],[1,config['weight'],choice['extra_weight']],config['offset'])
    if (OUT/'ensemble_selection.json').exists():
        choice=json.loads((OUT/'ensemble_selection.json').read_text())
        weights=choice['best']['weights'];offset=choice['offset']
        sources={'original_ranker':np.load(CACHE/'ranker_adapter_final_test_predictions.npy'),
                 'rare':rare,'new_ranker':recorded}
        for mode in ['balanced','presence','strong_idf']:
            if weights[mode]:sources[mode]=np.load(CACHE/f'consensus_{mode}_test.npz')['idx']
        # Production uses numpy grouped sums; verify it here with independent dictionaries.
        out=[]
        for j in range(len(test)):
            scores={}
            for name,weight in weights.items():
                if not weight:continue
                for rank,idx in enumerate(sources[name][j]):
                    scores[int(idx)]=scores.get(int(idx),0)+weight/(offset+rank+1)
            out.append(sorted(scores,key=lambda idx:(-scores[idx],idx))[:10])
        versions['improved']=np.asarray(out,np.int32)
    ids={r['item_id']:i for i,r in enumerate(catalog)}
    results={}
    for version,pred in versions.items():
        path=OUT/version/'2025320605_final.csv'
        checked=verify(path,OUT/f'{version}_verification.json')
        with path.open(encoding='utf-8',newline='') as f:
            reader=csv.reader(f);next(reader)
            actual=np.array([[ids[item] for item in row[1:]] for row in reader])
        assert np.array_equal(actual,pred), 'Independent full-rank fusion does not match CSV'
        results[version]=checked|{'all_predictions_replayed':len(test),
            'fusion_implementation':'independent dictionary sum' if version=='improved' else 'independent numpy grouped sum'}
    manifest=json.loads((OUT/'data_manifest.json').read_text())['sha256']
    assert all(hashlib.sha256((DATA/name).read_bytes()).hexdigest()==digest for name,digest in manifest.items())
    old=OUT/'2025320605_final.csv'
    assert hashlib.sha256(old.read_bytes()).hexdigest()=='a4acd29b7cefb32d453aecea2b03f1e98a3229cb459a464bf43ee3101844d907'
    save_json(OUT/'improvements_audit.json',{'versions':results,'source_data_hashes_match':True,
        'baseline_csv_preserved':True,'feature_values_finite':True,
        'reproducibility_scope':'Complete saved-inference replay, not a second clean training run.'})
    print('INDEPENDENT IMPROVEMENT AUDIT PASSED',list(versions),len(test),'rows each',flush=True)


if __name__=='__main__':main()
