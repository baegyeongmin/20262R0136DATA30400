"""Freeze the development winner, audit once, refit, and verify final predictions."""
import json
import shutil
import joblib
import numpy as np
from common import *
from verify_submission import verify

def available_methods():
    methods={}
    for variant in ['enhanced','dense','adapter']:
        path=OUT/f'ranker_{variant}_dev_metrics.json'
        if path.exists():methods['ranker_'+variant]=json.loads(path.read_text())['recall@10']
    if (OUT/'reviewaware_dev_metrics.json').exists():
        state=joblib.load(CACHE/'reviewaware.joblib')
        results=json.loads((OUT/'reviewaware_dev_metrics.json').read_text())
        methods['reviewaware']=results[state['name']]['recall@10']
    return methods

def main():
    seed_all();catalog,train,_=load_data(include_test=False);_,dev,audit=split_indices(train)
    methods=available_methods();assert methods,'No completed development experiments'
    winner=max(methods,key=methods.get)
    selection={'method':winner,'dev_recall@10':methods[winner], 'compared_methods':methods,
        'selection_rule':'highest development Recall@10; audit never used for selection',
        'student_id':'2025320605','audit_queries':len(audit),
        'kaggle_score':None,'kaggle_status':'not submitted by this pipeline'}
    artifact=CACHE/(winner+'.joblib' if winner.startswith('ranker_') else 'reviewaware.joblib')
    selection['selected_model_sha256']=hashlib.sha256(artifact.read_bytes()).hexdigest()
    frozen=OUT/'final_selection.json'
    if frozen.exists():
        existing=json.loads(frozen.read_text())
        assert existing['method']==winner,'Selection already audited: do not silently retune on audit'
        assert existing['selected_model_sha256']==selection['selected_model_sha256'],'Audited model has changed'
    else:save_json(frozen,selection)
    audit_path=OUT/'final_audit.json'
    if audit_path.exists():
        assert json.loads(audit_path.read_text())['method']==winner,'Audit/selection mismatch'
    if winner.startswith('ranker_'):
        from rerank import features,evaluate,train_ranker
        variant=winner.removeprefix('ranker_')
        if not audit_path.exists():
            x,candidates=features(catalog,train,'train',variant)
            model=joblib.load(CACHE/f'ranker_{variant}.joblib')
            labels=gold_indices(catalog,train)
            metrics,pred=evaluate(model,x,candidates,labels,audit)
            metrics['candidate_recall@200']=recall(candidates[audit],labels[audit],200)
            metrics['method']=winner;save_json(audit_path,metrics)
            np.save(CACHE/'final_audit_predictions.npy',pred)
            print('FINAL HELD-OUT AUDIT',metrics,flush=True)
            del x,model
        train_ranker(variant,final=True)
        source=OUT/f'2025320605_{variant}_ranked.csv'
    else:
        from reviewaware import retrieve
        if not audit_path.exists():
            state=joblib.load(CACHE/'reviewaware.joblib')
            rows=[train[i] for i in audit]
            result=retrieve(state,rows,'audit')
            labels=gold_indices(catalog,rows)
            metrics={f'recall@{k}':recall(result['idx'],labels,k) for k in [1,10,50,150]}
            metrics['method']=winner;save_json(audit_path,metrics)
            print('FINAL HELD-OUT AUDIT',metrics,flush=True)
        source=OUT/'2025320605_reviewaware.csv'
    final=OUT/'2025320605_final.csv'
    shutil.copyfile(source,final)
    verify(final)
    print('Selected method',winner,'development Recall@10',methods[winner],flush=True)

if __name__=='__main__':main()
