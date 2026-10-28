"""Development-only fusion and cross-validated stacking of three distinct rankers."""
import argparse
import hashlib
import itertools
import joblib
import lightgbm as lgb
import numpy as np
import torch
from sklearn.model_selection import KFold
from common import *
from context_features import Features
from next_neural import Ranker,transform
from audit_improvements import independent_fusion

HAND=np.array([46,54,78,84,85,103,106,107,113,114,115,152,155,156,158,173,176])


def sources():
    trees=[('next',json.loads((OUT/'next_rank_dev_metrics.json').read_text())['best']['recall@10']),
           ('context',json.loads((OUT/'context_rank_dev_metrics.json').read_text())['best']['recall@10'])]
    tree=max(trees,key=lambda x:x[1])[0]
    catalog,train,_=load_data(include_test=False);_,dev,_=split_indices(train);gold=gold_indices(catalog,train)[dev]
    neural=max(['next_neural','refined_neural'],key=lambda n:recall(np.load(CACHE/f'ranker_{n}_dev_predictions.npy'),gold))
    return {'old':'expanded','tree':tree,'neural':neural}


def feature_view(variant,tag):
    if variant=='context':return Features(tag)
    if variant=='refined_neural':return Features(tag,relative=False)
    return np.load(CACHE/f'features_{"expanded" if variant=="expanded" else "next"}_{tag}.npy',mmap_mode='r')


def model_path(variant,final=False):
    extension='pt' if 'neural' in variant else 'joblib'
    return CACHE/f'ranker_{variant}{"_final" if final else ""}.{extension}'


def scores(configuration,tag,indices,prefix='oct28'):
    final=tag=='test';data_tag='test' if final else 'train';result={};torch.set_num_threads(3)
    for role,variant in configuration.items():
        path=model_path(variant,final);digest=hashlib.sha256(path.read_bytes()).hexdigest()
        target=CACHE/f'{prefix}_{role}_{tag}_scores.npy';receipt=CACHE/f'{prefix}_{role}_{tag}_scores.json'
        provenance={'model_sha256':digest,'indices_sha256':hashlib.sha256(np.asarray(indices,np.int64).tobytes()).hexdigest()}
        if target.exists() and receipt.exists():
            assert json.loads(receipt.read_text())==provenance
            result[role]=np.load(target);continue
        x=feature_view(variant,data_tag);out=np.empty((len(indices),400),np.float64)
        if 'neural' in variant:
            checkpoint=torch.load(path,map_location='cpu',weights_only=False);model=Ranker(x.shape[-1]);model.load_state_dict(checkpoint['state_dict']);model.eval()
        else:model=joblib.load(path)
        with torch.inference_mode():
            for a in range(0,len(indices),64):
                ix=indices[a:a+64];chunk=np.asarray(x[ix])
                if 'neural' in variant:value=model(transform(chunk,checkpoint['mean'],checkpoint['std'])).numpy()
                else:value=model.booster_.predict(chunk.reshape(-1,x.shape[-1]),num_threads=4).reshape(-1,400)
                out[a:a+len(ix)]=value
                if (a+len(ix))%2048==0 or a+len(ix)==len(indices):
                    print('Scoring',prefix,tag,role,a+len(ix),'/',len(indices),flush=True)
        np.save(target,out);save_json(receipt,provenance);result[role]=out
        print('Ensemble source scored',tag,role,variant,len(indices),flush=True)
    return result


def meta_features(source,hand):
    features=[];ranks=[]
    for role in ['old','tree','neural']:
        values=source[role];order=np.argsort(-values,axis=1,kind='stable');rank=np.argsort(order,axis=1);ranks.append(rank)
        centered=values-values.mean(1,keepdims=True);sd=np.maximum(values.std(1,keepdims=True),1e-8)
        ordered=np.take_along_axis(values,order,axis=1);margin=ordered[:,0]-ordered[:,9]
        z=centered/sd;prob=np.exp(z-z.max(1,keepdims=True));prob/=prob.sum(1,keepdims=True)
        entropy=-(prob*np.log(np.maximum(prob,1e-12))).sum(1)
        features += [values,z,values-values.max(1,keepdims=True),1/(rank+31),1-rank/399,
                     np.broadcast_to(margin[:,None],values.shape),np.broadcast_to(entropy[:,None],values.shape)]
    rr=np.stack(ranks,axis=-1)
    features += [(rr<10).mean(-1),(rr<20).mean(-1),(rr<50).mean(-1),rr.mean(-1)/399,rr.std(-1)/399,rr.min(-1)/399,rr.max(-1)/399]
    out=np.concatenate([np.stack(features,axis=-1),hand],axis=-1).astype(np.float32)
    assert out.shape[-1]==45 and np.isfinite(out).all();return out


def sample_meta(x,y,indices):
    indices=indices[y[indices].any(1)];rng=np.random.default_rng(SEED)
    tx=np.empty((len(indices),96,x.shape[-1]),np.float32);ty=np.zeros((len(indices),96),np.int32);ty[:,0]=1
    for j,qi in enumerate(indices):
        positive=np.flatnonzero(y[qi]);negative=np.flatnonzero(~y[qi]);priority=x[qi,negative][:,[4,11,18]].max(1)
        negative=negative[np.argsort(-priority,kind='stable')]
        chosen=np.r_[positive,negative[:48],rng.choice(negative[48:],47,replace=False)];tx[j]=x[qi,chosen]
    return tx.reshape(-1,x.shape[-1]),ty.ravel(),[96]*len(indices)


def fit_meta(x,y,indices):
    tx,ty,groups=sample_meta(x,y,indices)
    model=lgb.LGBMRanker(objective='lambdarank',n_estimators=80,learning_rate=.04,num_leaves=7,
        min_child_samples=150,reg_lambda=30.,n_jobs=3,random_state=SEED,verbosity=-1,deterministic=True,
        force_col_wise=True,lambdarank_truncation_level=15)
    model.fit(tx,ty,group=groups);return model


def meta_predict(model,x,candidates):
    score=model.booster_.predict(x.reshape(-1,x.shape[-1]),num_threads=3).reshape(-1,400)
    return np.take_along_axis(candidates,np.argsort(-score,axis=1,kind='stable'),axis=1)


def dev():
    seed_all();catalog,train,_=load_data(include_test=False);_,indices,_=split_indices(train)
    gold=gold_indices(catalog,train)[indices];candidates=np.load(CACHE/'expanded_candidates_train.npy')[indices]
    configuration=sources();save_json(OUT/'oct28_sources.json',configuration);source=scores(configuration,'dev',indices)
    rankings={name:np.take_along_axis(candidates,np.argsort(-value,axis=1,kind='stable'),axis=1) for name,value in source.items()}
    rankings['presence']=np.load(CACHE/'consensus_presence_dev.npz')['idx'];names=list(rankings)
    size=sum(x.shape[1] for x in rankings.values());ids=np.full((len(indices),size),50000,np.int32)
    matrix=np.zeros((len(indices),size,len(names)),np.float64)
    for j in range(len(indices)):
        union=np.unique(np.concatenate([v[j] for v in rankings.values()]));ids[j,:len(union)]=union
        for k,values in enumerate(rankings.values()):matrix[j,np.searchsorted(union,values[j]),k]=1/(31+np.arange(values.shape[1]))
    best=None;trials=[]
    for old,tree,neural,presence in itertools.product([0,.5,1.],[0,.5,1.],[0,.5,1.],[0,.25]):
        weights=np.array([old,tree,neural,presence])
        if not weights[:3].any():continue
        values=np.einsum('ijk,k->ij',matrix,weights);values[ids==50000]=-np.inf
        pred=np.take_along_axis(ids,np.argsort(-values,axis=1,kind='stable')[:,:10],axis=1)
        trial={'kind':'rrf','weights':{n:float(w) for n,w in zip(names,weights) if w},'recall@10':recall(pred,gold)};trials.append(trial)
        if best is None or trial['recall@10']>best['recall@10']:best=trial;chosen=pred
    hand=np.load(CACHE/'features_next_train.npy',mmap_mode='r')[indices][:,:,HAND];x=meta_features(source,hand);y=candidates==gold[:,None]
    oof=np.empty_like(candidates);folds=[]
    for fold,(fitting,validation) in enumerate(KFold(n_splits=4,shuffle=True,random_state=611).split(indices)):
        model=fit_meta(x,y,fitting);oof[validation]=meta_predict(model,x[validation],candidates[validation])
        folds.append({'fold':fold,'training_development_rows':fitting.tolist(),'validation_development_rows':validation.tolist()})
        print('Meta cross-validation fold',fold,'completed',flush=True)
    for weight in [0,.25]:
        pred=independent_fusion([oof,rankings['presence']],[1.,weight],30)
        trial={'kind':'meta_cv','presence_weight':weight,'recall@10':recall(pred,gold)};trials.append(trial)
        if trial['recall@10']>best['recall@10']:best=trial;chosen=pred
    joblib.dump(fit_meta(x,y,np.arange(len(indices))),CACHE/'oct28_meta.joblib');np.save(CACHE/'oct28_meta_dev_oof_predictions.npy',oof)
    np.save(CACHE/'oct28_proposed_dev_predictions.npy',chosen);np.save(CACHE/'oct28_meta_features_dev.npy',x)
    save_json(OUT/'oct28_meta_folds.json',{'folds':folds,'fixed_meta_parameters':{'trees':80,'leaves':7},
        'limitation':'Base model choices used this development split; this is not an independent final evaluation.'})
    result={'best':best,'sources':configuration,'trials':trials,'baseline_dev_recall@10':.639,'baseline_public_user_reported':.63128,
        'target_public_score':.7,'previous_holdout_used':False}
    save_json(OUT/'oct28_dev_metrics.json',result);print('OCTOBER 28 DEVELOPMENT SELECTION',best,flush=True)


if __name__=='__main__':dev()
