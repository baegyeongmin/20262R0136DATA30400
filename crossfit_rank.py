"""Out-of-fold category evidence: never use a training pair to generate its own features.

All review processing is local. Logs contain aggregate metrics only.
"""
import argparse
import gc
import time
import joblib
import lightgbm as lgb
import numpy as np
from scipy.special import softmax
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import ComplementNB
from threadpoolctl import threadpool_limits
from common import *
from reviewaware import transform
from rerank import sample_training,recall_metric,evaluate,K


def probabilities(model,x,classes):
    out=np.empty((x.shape[0],len(classes)),np.float32)
    mapping=np.searchsorted(classes,model.classes_)
    for a in range(0,len(out),256):
        logits=np.full((min(256,len(out)-a),len(classes)),-1e4,np.float64)
        logits[:,mapping]=model.predict_log_proba(x[a:a+256])
        out[a:a+256]=softmax(logits/2,axis=1).astype(np.float32)
    return out


def pair_features(query,docs,candidates):
    """Temperature variants let a ranker use both broad and precise categories."""
    width=candidates.shape[1]
    out=np.empty((len(query),width,19),np.float32)
    for j in range(len(query)):
        q=query[j];d=docs[candidates[j]];fs=[]
        for power in [.5,1.,2.]:
            qp=q**power;qp/=max(qp.sum(),1e-20)
            dp=d**power;dp/=np.maximum(dp.sum(1,keepdims=True),1e-20)
            dot=dp@qp
            fs += [dot,dot/np.maximum(np.linalg.norm(dp,axis=1)*np.linalg.norm(qp),1e-20),
                   np.sqrt(dp)@np.sqrt(qp),qp[dp.argmax(1)],dp[:,qp.argmax()]]
        qtop=np.argsort(-q)[:5];dtop=np.argsort(-d,axis=1)[:,:5]
        fs += [(d.argmax(1)==q.argmax()).astype(np.float32),
               np.isin(dtop,qtop).mean(1),np.max(d,axis=1),np.full(width,q.max(),np.float32)]
        out[j]=np.stack(fs,axis=1)
    return out


class CategoryPairScorer:
    """Same pair features, with repeated catalog-only calculations cached once."""
    def __init__(self,docs):
        self.parts=[]
        for power in [.5,1.,2.]:
            dp=np.asarray(docs)**power
            dp/=np.maximum(dp.sum(1,keepdims=True),1e-20)
            self.parts.append((dp,np.linalg.norm(dp,axis=1),np.sqrt(dp),dp.argmax(1)))
        self.top=np.argsort(-np.asarray(docs),axis=1)[:,:5]
        self.argmax=np.asarray(docs).argmax(1)
        self.maximum=np.asarray(docs).max(1)

    def __call__(self,query,candidates):
        out=np.empty((len(query),candidates.shape[1],19),np.float32)
        for j,q in enumerate(query):
            ids=candidates[j];fs=[]
            for power,(values,norms,roots,argmax) in zip([.5,1.,2.],self.parts):
                qp=q**power;qp/=max(qp.sum(),1e-20)
                dp=values[ids];dot=dp@qp
                fs += [dot,dot/np.maximum(norms[ids]*np.linalg.norm(qp),1e-20),
                       roots[ids]@np.sqrt(qp),qp[argmax[ids]],dp[:,qp.argmax()]]
            fs += [(self.argmax[ids]==q.argmax()).astype(np.float32),
                   np.isin(self.top[ids],np.argsort(-q)[:5]).mean(1),
                   self.maximum[ids],np.full(len(ids),q.max(),np.float32)]
            out[j]=np.stack(fs,axis=1)
        return out


def build_train_features(candidate_path=None,prefix='crossfit_category'):
    done_path=CACHE/f'{prefix}_progress.json'
    done=json.loads(done_path.read_text()) if done_path.exists() else {'folds':[],'full':False}
    if len(done['folds'])==4 and done['full']:return
    catalog,train,_=load_data(include_test=False);fit,dev,audit=split_indices(train)
    state=joblib.load(CACHE/'rare.joblib')
    q=transform(state['vectorizer'].transform([query_text(r) for r in train]),state['idf'])
    d=state['docs'];labels=np.array([str(r['category_path']) for r in train]);classes=np.unique(labels)
    gold=gold_indices(catalog,train);candidates=np.load(candidate_path or CACHE/'candidates_adapter_train.npy')
    path=CACHE/f'{prefix}_train.npy'
    out=np.lib.format.open_memmap(path,mode='r+' if path.exists() else 'w+',dtype=np.float32,shape=(len(train),K,19))
    splitter=StratifiedKFold(n_splits=4,shuffle=True,random_state=SEED)
    fold_info=[]
    with threadpool_limits(limits=3):
        for fold,(train_local,valid_local) in enumerate(splitter.split(fit,labels[fit])):
            training,validation=fit[train_local],fit[valid_local]
            assert not np.intersect1d(training,validation).size
            fold_info.append({'fold':fold,'fit_indices':training.tolist(),'feature_indices':validation.tolist()})
            if fold in done['folds']:continue
            started=time.time();print('Cross-fit fold',fold,'training',len(training),'feature rows',len(validation),flush=True)
            qm=ComplementNB(alpha=.3).fit(q[training],labels[training])
            pq=probabilities(qm,q[validation],classes);del qm;gc.collect()
            dm=ComplementNB(alpha=.3).fit(d[gold[training]],labels[training])
            pd=probabilities(dm,d,classes);del dm;gc.collect()
            for a in range(0,len(validation),64):
                rows=validation[a:a+64]
                out[rows]=pair_features(pq[a:a+64],pd,candidates[rows])
            query_accuracy=float(np.mean(classes[pq.argmax(1)]==labels[validation]))
            product_accuracy=float(np.mean(classes[pd[gold[validation]].argmax(1)]==labels[validation]))
            out.flush();done['folds'].append(fold);save_json(done_path,done)
            print('Cross-fit completed',fold,'query accuracy',query_accuracy,'product accuracy',product_accuracy,
                  'seconds',round(time.time()-started),flush=True)
            del pq,pd;gc.collect()
        if not done['full']:
            pq=np.load(CACHE/'v2_category_train.npy',mmap_mode='r');pd=np.load(CACHE/'v2_category_products.npy',mmap_mode='r')
            for rows in [dev,audit]:
                for a in range(0,len(rows),64):
                    idx=rows[a:a+64];out[idx]=pair_features(pq[idx],pd,candidates[idx])
            out.flush();done['full']=True;save_json(done_path,done)
    save_json(OUT/f'{prefix}_fold_manifest.json',{'seed':SEED,'folds':fold_info,
        'development_and_audit_excluded_from_every_classifier':True,
        'training_feature_rule':'Each fitting query and its positive product excluded together from its classifier training fold'})


def combined(tag):
    base=np.load(CACHE/f'features_v2_{tag}.npy',mmap_mode='r')
    path=CACHE/f'crossfit_category_{tag}.npy'
    if tag=='test' and not path.exists():
        cq=np.load(CACHE/'v2_category_test.npy',mmap_mode='r');cd=np.load(CACHE/'v2_category_products.npy',mmap_mode='r')
        cand=np.load(CACHE/'candidates_adapter_test.npy')
        out=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=(len(cand),K,19))
        for a in range(0,len(cand),64):out[a:a+64]=pair_features(cq[a:a+64],cd,cand[a:a+64])
        out.flush()
    cat=np.load(path,mmap_mode='r')
    # Remove the old in-sample category features (columns 46..49).
    keep=np.r_[np.arange(46),np.arange(50,base.shape[-1])]
    out=np.lib.format.open_memmap(CACHE/f'features_crossfit_{tag}.npy',mode='w+',dtype=np.float32,
                                shape=(len(base),K,len(keep)+cat.shape[-1]))
    for a in range(0,len(base),128):out[a:a+128]=np.concatenate([base[a:a+128][:,:,keep],cat[a:a+128]],axis=2)
    out.flush();return out


def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['dev','finish'],default='dev');args=p.parse_args()
    seed_all()
    if args.stage=='dev':
        build_train_features();x=combined('train')
        catalog,train,_=load_data(include_test=False);fit,dev,_=split_indices(train)
        cand=np.load(CACHE/'candidates_adapter_train.npy');gold=gold_indices(catalog,train)
        labels=(cand==gold[:,None]).astype(np.int32);fit=fit[labels[fit].sum(1)>0]
        tx,ty,groups=sample_training(x,labels,fit,group_size=96)
        vx=np.asarray(x[dev]).reshape(-1,x.shape[-1]);vy=labels[dev].ravel()
        best=None;trials=[]
        for leaves in [31,63]:
            model=lgb.LGBMRanker(objective='lambdarank',metric='None',n_estimators=500,learning_rate=.035,
                num_leaves=leaves,min_child_samples=150,colsample_bytree=.9,reg_lambda=10.,n_jobs=3,
                random_state=SEED,lambdarank_truncation_level=15,verbosity=-1,deterministic=True,force_col_wise=True)
            model.fit(tx,ty,group=groups,eval_set=[(vx,vy)],eval_group=[[K]*len(dev)],eval_metric=recall_metric,
                callbacks=[lgb.early_stopping(55,first_metric_only=True),lgb.log_evaluation(25)])
            metrics,pred=evaluate(model,x,cand,gold,dev)
            trial={'leaves':leaves,'iterations':model.best_iteration_,**metrics};trials.append(trial)
            if best is None or trial['recall@10']>best['recall@10']:
                best=trial;joblib.dump(model,CACHE/'ranker_crossfit.joblib');np.save(CACHE/'ranker_crossfit_dev_predictions.npy',pred)
            print('CROSS-FIT DEVELOPMENT',trial,flush=True)
        save_json(OUT/'crossfit_dev_metrics.json',{'best':best,'trials':trials,'features':x.shape[-1],
            'validation':'Original development split; no previously inspected holdout tuning','sampling_group':96})
    else:
        catalog,train,test=load_data();x=np.load(CACHE/'features_crossfit_train.npy',mmap_mode='r')
        cand=np.load(CACHE/'candidates_adapter_train.npy');gold=gold_indices(catalog,train)
        y=(cand==gold[:,None]).astype(np.int32);indices=np.flatnonzero(y.sum(1)>0)
        choice=json.loads((OUT/'crossfit_dev_metrics.json').read_text())['best']
        params=joblib.load(CACHE/'ranker_crossfit.joblib').get_params();params['n_estimators']=choice['iterations']
        model=lgb.LGBMRanker(**params);tx,ty,groups=sample_training(x,y,indices,group_size=96)
        model.fit(tx,ty,group=groups);del tx,ty,x;gc.collect();joblib.dump(model,CACHE/'ranker_crossfit_final.joblib')
        xt=combined('test');ct=np.load(CACHE/'candidates_adapter_test.npy');pred=[]
        for a in range(0,len(test),128):
            score=model.booster_.predict(np.asarray(xt[a:a+128]).reshape(-1,xt.shape[-1]),num_threads=3).reshape(-1,K)
            pred.append(np.take_along_axis(ct[a:a+128],np.argsort(-score,axis=1,kind='stable'),axis=1))
        pred=np.concatenate(pred);np.save(CACHE/'ranker_crossfit_final_test_predictions.npy',pred)
        dest=OUT/'crossfit';dest.mkdir(exist_ok=True);submit(catalog,test,pred[:,:10],dest/'2025320605_final.csv')


if __name__=='__main__':main()
