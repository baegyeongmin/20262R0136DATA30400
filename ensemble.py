"""Combine complementary local rankings, selected only on development queries."""
import argparse
import hashlib
import itertools
import joblib
import numpy as np
from common import *
from consensus import retrieve
from audit_improvements import independent_fusion
from verify_submission import verify


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['dev','finish'],default='dev')
    args=parser.parse_args();catalog,train,test=load_data();_,dev,audit=split_indices(train)
    names=['original_ranker','rare','new_ranker','balanced','presence','strong_idf']
    if args.stage=='dev':
        sources=[np.load(CACHE/'ranker_adapter_dev_predictions.npy'),np.load(CACHE/'rare_dev.npz')['idx'],
                 np.load(CACHE/'ranker_v2_dev_predictions.npy')]
        sources += [np.load(CACHE/f'consensus_{mode}_dev.npz')['idx'] for mode in names[3:]]
        # Precompute one full-rank union, so every trial uses exactly the same evidence.
        width=sum(s.shape[1] for s in sources)
        ids=np.full((len(dev),width),50000,np.int32)
        rank_scores=np.zeros((len(dev),width,len(sources)),np.float64)
        for j in range(len(dev)):
            union=np.unique(np.concatenate([s[j] for s in sources]));ids[j,:len(union)]=union
            for n,source in enumerate(sources):
                position=np.searchsorted(union,source[j])
                rank_scores[j,position,n]=1/(31+np.arange(source.shape[1]))
        gold=gold_indices(catalog,[train[i] for i in dev])
        trials=[];best=None;best_pred=None
        weights_to_try=[]
        for new_weight in [0,.25,.5,1]:
            weights_to_try.append([1,.5,new_weight,0,0,0])
            for mode in range(3):
                for extra_weight in [.25,.5,.75]:
                    w=[1,.5,new_weight,0,0,0];w[3+mode]=extra_weight;weights_to_try.append(w)
        for weights in weights_to_try:
            scores=np.einsum('ijk,k->ij',rank_scores,np.asarray(weights))
            scores[ids==50000]=-np.inf
            # Stable numeric product-index tie breaking matches production fusion.
            order=np.argsort(-scores,axis=1,kind='stable')[:,:10]
            pred=np.take_along_axis(ids,order,axis=1)
            trial={'weights':dict(zip(names,weights)),'recall@10':recall(pred,gold)}
            trials.append(trial)
            if best is None or trial['recall@10']>best['recall@10']:best=trial;best_pred=pred
        assert abs(trials[0]['recall@10']-.583)<1e-12,'Baseline replay mismatch'
        before=independent_fusion(sources[:2],[1,.5],30)
        hit_before=np.any(before==gold[:,None],axis=1);hit_after=np.any(best_pred==gold[:,None],axis=1)
        result={'best':best,'offset':30,'trials':trials,'baseline_dev_recall@10':.583,
            'development_gained':int((hit_after&~hit_before).sum()),'development_lost':int((hit_before&~hit_after).sum()),
            'selection_data':'Original 2000 development queries only; no audit or Kaggle feedback tuning',
            'new_ranker_configuration':json.loads((OUT/'v2_dev_metrics.json').read_text())['best'],
            'model_hashes':{name:hashlib.sha256((CACHE/name).read_bytes()).hexdigest()
                            for name in ['ranker_adapter.joblib','ranker_v2.joblib']}}
        save_json(OUT/'ensemble_dev_metrics.json',result)
        np.save(CACHE/'ensemble_dev_predictions.npy',best_pred)
        print('ENSEMBLE DEVELOPMENT',best,'gained',result['development_gained'],'lost',result['development_lost'],flush=True)
    else:
        selected=json.loads((OUT/'ensemble_dev_metrics.json').read_text())
        assert selected['best']['recall@10']>selected['baseline_dev_recall@10']
        frozen=OUT/'ensemble_selection.json'
        if frozen.exists():assert json.loads(frozen.read_text())==selected,'Frozen selection changed'
        else:save_json(frozen,selected)
        for name,digest in selected['model_hashes'].items():assert hashlib.sha256((CACHE/name).read_bytes()).hexdigest()==digest
        weights=selected['best']['weights'];offset=selected['offset']
        state=joblib.load(CACHE/'rare.joblib')
        sources={'original_ranker':np.load(CACHE/'ranker_adapter_final_test_predictions.npy'),
                 'rare':np.load(CACHE/'rare_test.npz')['idx']}
        if weights['new_ranker']:
            assert (CACHE/'ranker_v2_final_test_predictions.npy').exists(),'Run improve.py --stage finish first'
            sources['new_ranker']=np.load(CACHE/'ranker_v2_final_test_predictions.npy')
        for mode in names[3:]:
            if weights[mode]:sources[mode]=retrieve(state,test,'test',mode)
        active=[name for name in names if weights[name]]
        pred=independent_fusion([sources[name] for name in active],[weights[name] for name in active],offset)
        path=OUT/'improved'/'2025320605_final.csv';path.parent.mkdir(exist_ok=True)
        submit(catalog,test,pred,path);result=verify(path,OUT/'improved_verification.json')
        # Secondary evaluation: this set was already inspected for v1. Never retune from it.
        if not (OUT/'ensemble_previous_holdout.json').exists():
            from rerank import evaluate
            cand=np.load(CACHE/'candidates_adapter_train.npy')
            labels=gold_indices(catalog,train)
            x=np.load(CACHE/'features_adapter_train.npy',mmap_mode='r')
            _,original=evaluate(joblib.load(CACHE/'ranker_adapter.joblib'),x,cand,labels,audit)
            hold={'original_ranker':original,'rare':np.load(CACHE/'rare_audit.npz')['idx']}
            if weights['new_ranker']:
                x=np.load(CACHE/'features_v2_train.npy',mmap_mode='r')
                _,hold['new_ranker']=evaluate(joblib.load(CACHE/'ranker_v2.joblib'),x,cand,labels,audit)
            for mode in names[3:]:
                if weights[mode]:hold[mode]=retrieve(state,[train[i] for i in audit],'audit',mode)
            prediction=independent_fusion([hold[n] for n in active],[weights[n] for n in active],offset)
            old=np.load(CACHE/'final_audit_predictions.npy')
            before=np.any(old==labels[audit,None],axis=1);after=np.any(prediction==labels[audit,None],axis=1)
            audit_result={'baseline_recall@10':float(before.mean()),'new_recall@10':float(after.mean()),
                'gained':int((after&~before).sum()),'lost':int((before&~after).sum()),
                'status':'Previously inspected v1 holdout; not a new untouched set; evaluated after v2/ensemble selection.'}
            save_json(OUT/'ensemble_previous_holdout.json',audit_result);print('PREVIOUS HOLDOUT',audit_result,flush=True)
        save_json(OUT/'improved_delivery.json',result|{'selection':selected['best'],'public_score':None,'baseline_public_score':.58747})


if __name__=='__main__':main()
