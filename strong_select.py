"""Select a stronger ensemble on development data, freeze, then evaluate once."""
import argparse
import hashlib
import itertools
import joblib
import numpy as np
from common import *
from audit_improvements import independent_fusion
from verify_submission import verify


def dev_sources(include_expanded):
    result={'original':np.load(CACHE/'ranker_adapter_dev_predictions.npy'),
            'v2':np.load(CACHE/'ranker_v2_dev_predictions.npy'),
            'rare':np.load(CACHE/'rare_dev.npz')['idx'],
            'presence':np.load(CACHE/'consensus_presence_dev.npz')['idx'],
            'words':np.load(CACHE/'learned_words_dev_predictions.npy'),
            'crossfit':np.load(CACHE/'ranker_crossfit_dev_predictions.npy')}
    if include_expanded:result['expanded']=np.load(CACHE/'ranker_expanded_dev_predictions.npy')
    return result


def select(probe=False):
    catalog,train,_=load_data(include_test=False);_,dev,_=split_indices(train);gold=gold_indices(catalog,train)[dev]
    sources=dev_sources(not probe);names=list(sources);width=sum(s.shape[1] for s in sources.values())
    ids=np.full((len(dev),width),50000,np.int32);score=np.zeros((len(dev),width,len(names)),np.float64)
    for j in range(len(dev)):
        union=np.unique(np.concatenate([s[j] for s in sources.values()]));ids[j,:len(union)]=union
        for n,s in enumerate(sources.values()):score[j,np.searchsorted(union,s[j]),n]=1/(31+np.arange(s.shape[1]))
    configurations=[{'original':1,'v2':1,'rare':.5,'presence':.5}]
    for w,r,p in itertools.product([0,.25,.5,.75],[0,.25,.5],[0,.25,.5]):
        configurations.append({'crossfit':1,'words':w,'rare':r,'presence':p})
    if not probe:
        for c,w,r,p in itertools.product([0,.5,1],[0,.25,.5],[0,.25,.5],[0,.25,.5]):
            configurations.append({'expanded':1,'crossfit':c,'words':w,'rare':r,'presence':p})
    best=None;trials=[]
    for config in configurations:
        value=np.einsum('ijk,k->ij',score,np.array([config.get(n,0) for n in names]))
        value[ids==50000]=-np.inf;order=np.argsort(-value,axis=1,kind='stable')[:,:10]
        pred=np.take_along_axis(ids,order,axis=1)
        trial={'weights':{n:float(w) for n,w in config.items() if w},'recall@10':recall(pred,gold)};trials.append(trial)
        if best is None or trial['recall@10']>best['recall@10']:best=trial;best_pred=pred
    assert abs(trials[0]['recall@10']-.5925)<1e-12
    old=np.load(CACHE/'ensemble_dev_predictions.npy');before=np.any(old==gold[:,None],axis=1);after=np.any(best_pred==gold[:,None],axis=1)
    result={'best':best,'offset':30,'baseline_dev_recall@10':.5925,'gained':int((after&~before).sum()),
        'lost':int((before&~after).sum()),'trials':trials,'probe_only':probe,
        'selection_split':'Original development only; no previously inspected holdout or new Kaggle score used'}
    if not probe:
        artifacts=['learned_words.pt','ranker_crossfit.joblib','ranker_expanded.joblib']
        result['model_sha256']={p:hashlib.sha256((CACHE/p).read_bytes()).hexdigest() for p in artifacts}
        frozen=OUT/'strong_selection.json'
        if frozen.exists():assert json.loads(frozen.read_text())==result,'Do not silently change a frozen selection'
        else:save_json(frozen,result)
        np.save(CACHE/'strong_dev_predictions.npy',best_pred)
    save_json(OUT/('strong_probe.json' if probe else 'strong_dev_metrics.json'),result)
    print('STRONG DEVELOPMENT',best,'gained',result['gained'],'lost',result['lost'],'probe',probe,flush=True)


def finish():
    selected=json.loads((OUT/'strong_selection.json').read_text());weights=selected['best']['weights']
    assert selected['best']['recall@10']>.5925 and not selected['probe_only']
    for name,digest in selected['model_sha256'].items():assert hashlib.sha256((CACHE/name).read_bytes()).hexdigest()==digest
    catalog,train,test=load_data();_,_,audit=split_indices(train);gold=gold_indices(catalog,train)
    paths={'original':'ranker_adapter_final_test_predictions.npy','v2':'ranker_v2_final_test_predictions.npy',
        'crossfit':'ranker_crossfit_final_test_predictions.npy','expanded':'ranker_expanded_final_test_predictions.npy',
        'words':'learned_words_test_predictions.npy'}
    source={n:np.load(CACHE/paths[n]) for n in weights if n in paths}
    if 'rare' in weights:source['rare']=np.load(CACHE/'rare_test.npz')['idx']
    if 'presence' in weights:source['presence']=np.load(CACHE/'consensus_presence_test.npz')['idx']
    names=list(weights);pred=independent_fusion([source[n] for n in names],[weights[n] for n in names],30)
    directory=OUT/'strong';directory.mkdir(exist_ok=True);path=directory/'2025320605_final.csv'
    submit(catalog,test,pred,path);verified=verify(path,OUT/'strong_verification.json')
    if not (OUT/'strong_previous_holdout.json').exists():
        from rerank import evaluate
        from expanded_rank import predict
        source={}
        for name,variant in [('original','adapter'),('v2','v2'),('crossfit','crossfit')]:
            if name in weights:
                model=joblib.load(CACHE/f'ranker_{variant}.joblib')
                x=np.load(CACHE/f'features_{variant}_train.npy',mmap_mode='r')
                _,source[name]=evaluate(model,x,np.load(CACHE/'candidates_adapter_train.npy'),gold,audit)
        if 'expanded' in weights:
            source['expanded']=predict(joblib.load(CACHE/'ranker_expanded.joblib'),
                np.load(CACHE/'features_expanded_train.npy',mmap_mode='r'),np.load(CACHE/'expanded_candidates_train.npy'),audit)
        if 'words' in weights:source['words']=np.load(CACHE/'learned_words_train_predictions.npy')[audit]
        if 'rare' in weights:source['rare']=np.load(CACHE/'rare_audit.npz')['idx']
        if 'presence' in weights:source['presence']=np.load(CACHE/'consensus_presence_audit.npz')['idx']
        prediction=independent_fusion([source[n] for n in names],[weights[n] for n in names],30)
        result={'recall@10':recall(prediction,gold[audit]),'recall@1':recall(prediction,gold[audit],1),
            'previous_v1':.5625,'previous_improved':.5695,
            'status':'Previously inspected holdout, evaluated after frozen selection; not a fresh untouched test.'}
        save_json(OUT/'strong_previous_holdout.json',result);print('STRONG PREVIOUS HOLDOUT',result,flush=True)
    save_json(OUT/'strong_delivery.json',verified|{'selected':selected['best'],'public_score':None,'baseline_public_score_user_reported':.58747})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['probe','dev','finish'],default='dev');a=p.parse_args()
    finish() if a.stage=='finish' else select(probe=a.stage=='probe')
