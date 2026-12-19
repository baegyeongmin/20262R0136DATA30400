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
    if (OUT/'rare_dev_metrics.json').exists():
        result=json.loads((OUT/'rare_dev_metrics.json').read_text())
        if result['best']['weight']>0:methods['fusion_adapter_rare']=result['best']['recall@10']
    return methods

def main():
    seed_all();catalog,train,_=load_data(include_test=False);_,dev,audit=split_indices(train)
    methods=available_methods();assert methods,'No completed development experiments'
    winner=max(methods,key=methods.get)
    selection={'method':winner,'dev_recall@10':methods[winner], 'compared_methods':methods,
        'selection_rule':'highest development Recall@10; audit never used for selection',
        'student_id':'2025320605','audit_queries':len(audit),
        'kaggle_score':None,'kaggle_status':'not submitted by this pipeline'}
    is_fusion=winner=='fusion_adapter_rare'
    artifact_names=['ranker_adapter.joblib','rare.joblib'] if is_fusion else [winner+'.joblib' if winner.startswith('ranker_') else 'reviewaware.joblib']
    hashes={name:hashlib.sha256((CACHE/name).read_bytes()).hexdigest() for name in artifact_names}
    selection['artifact_sha256']=hashes
    if is_fusion:selection['fusion']=json.loads((OUT/'rare_dev_metrics.json').read_text())['best']
    selection['selected_model_sha256']=hashlib.sha256(json.dumps({'hashes':hashes,'fusion':selection.get('fusion')},sort_keys=True).encode()).hexdigest()
    frozen=OUT/'final_selection.json'
    if frozen.exists():
        existing=json.loads(frozen.read_text())
        assert existing['method']==winner,'Selection already audited: do not silently retune on audit'
        assert existing['selected_model_sha256']==selection['selected_model_sha256'],'Audited model has changed'
    else:save_json(frozen,selection)
    save_json(ROOT/'final_config.json',selection)
    audit_path=OUT/'final_audit.json'
    if audit_path.exists():
        assert json.loads(audit_path.read_text())['method']==winner,'Audit/selection mismatch'
    if winner.startswith('ranker_') or is_fusion:
        from rerank import features,evaluate,train_ranker
        variant='adapter' if is_fusion else winner.removeprefix('ranker_')
        if not audit_path.exists():
            x,candidates=features(catalog,train,'train',variant)
            model=joblib.load(CACHE/f'ranker_{variant}.joblib')
            labels=gold_indices(catalog,train)
            metrics,pred=evaluate(model,x,candidates,labels,audit)
            if is_fusion:
                from rare import retrieve,fused
                rare_state=joblib.load(CACHE/'rare.joblib')
                other=retrieve(rare_state,[train[i] for i in audit],'audit')['idx']
                pred=fused(pred,other,selection['fusion']['weight'],selection['fusion']['offset'])
                metrics={f'recall@{k}':recall(pred,labels[audit],k) for k in [1,10]}
                del rare_state
            else:metrics['candidate_recall@200']=recall(candidates[audit],labels[audit],200)
            metrics['method']=winner;save_json(audit_path,metrics)
            np.save(CACHE/'final_audit_predictions.npy',pred)
            print('FINAL HELD-OUT AUDIT',metrics,flush=True)
            del x,model,candidates,labels
        del catalog,train
        train_ranker(variant,final=True)
        source=OUT/f'2025320605_{variant}_ranked.csv'
        if is_fusion:
            from rare import retrieve,fused
            catalog,_,test=load_data()
            rare_state=joblib.load(CACHE/'rare.joblib')
            other=retrieve(rare_state,test,'test')['idx']
            base=np.load(CACHE/'ranker_adapter_final_test_predictions.npy')
            predictions=fused(base,other,selection['fusion']['weight'],selection['fusion']['offset'])
            source=OUT/'2025320605_fusion.csv';submit(catalog,test,predictions,source)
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
