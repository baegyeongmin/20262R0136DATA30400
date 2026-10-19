"""Learn candidate rankings from local per-review evidence with product-held-out validation."""
import argparse
import time
import joblib
import lightgbm as lgb
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from common import *
from lexical import build

K=200

class SparsePairScorer:
    """Score a handful of sparse queries against only their candidate documents.

    Avoid converting a 450k-row sparse transpose for every query. A reusable dense
    lookup is touched only at nonzero query positions; candidate document sums use
    bincount. Empty rows correctly receive zero.
    """
    def __init__(self,width):self.lookup=np.zeros(width,np.float32)
    def __call__(self,queries,documents):
        row_ids=np.repeat(np.arange(documents.shape[0]),np.diff(documents.indptr))
        result=np.empty((queries.shape[0],documents.shape[0]),np.float32)
        for j in range(queries.shape[0]):
            a,b=queries.indptr[j:j+2];cols=queries.indices[a:b]
            self.lookup[cols]=queries.data[a:b]
            weights=documents.data*self.lookup[documents.indices]
            result[j]=np.bincount(row_ids,weights=weights,minlength=documents.shape[0])
            self.lookup[cols]=0
        return result

def candidate_lists(tag, use_dense=False, use_adapter=False, enhanced=False, provided=None):
    lex=dict(np.load(CACHE/f'lexical_{tag}.npz'))
    sources={name:lex[name+'_idx'] for name in ['bm25','field','tfidf']}
    if enhanced: sources['reviewtf']=np.load(CACHE/f'reviewaware_{tag}.npz')['idx']
    if use_dense: sources['dense']=np.load(CACHE/f'dense_retrieval_{tag}.npz')['idx']
    if use_adapter: sources['adapter']=np.load(CACHE/f'adapter_retrieval_{tag}.npz')['idx']
    n=len(next(iter(sources.values())))
    if provided is not None:
        candidates=np.asarray(provided,dtype=np.int32)
        assert candidates.shape==(n,K)
        return candidates,sources
    candidates=np.empty((n,K),dtype=np.int32)
    for j in range(n):
        # Reciprocal-rank fusion; always retain the first 20 from each independent method.
        fusion={}; mandatory=set()
        for arr in sources.values():
            mandatory.update(arr[j,:20].tolist())
            for rank,idx in enumerate(arr[j]): fusion[int(idx)]=fusion.get(int(idx),0)+1/(30+rank)
        ordered=sorted(fusion,key=lambda x:(x not in mandatory,-fusion[x],x))
        if len(ordered)<K:
            ordered+= [i for i in range(50000) if i not in fusion][:K-len(ordered)]
        candidates[j]=ordered[:K]
    return candidates,sources

def build_char(catalog):
    path=CACHE/'char.joblib'
    if path.exists():return joblib.load(path)
    vec=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=3,
                        max_features=180000,sublinear_tf=True,dtype=np.float32)
    matrix=vec.fit_transform([r['title']+' '+r['store'] for r in catalog])
    joblib.dump((vec,matrix),path)
    return vec,matrix

def features(catalog,rows,tag,variant='lexical',namespace=None,candidates_override=None):
    cache_name=namespace or variant
    out=CACHE/f'features_{cache_name}_{tag}.npy'
    cpath=CACHE/f'candidates_{cache_name}_{tag}.npy'
    progress=CACHE/f'features_{cache_name}_{tag}_progress_v2.json'
    done=json.loads(progress.read_text())['completed'] if progress.exists() else 0
    if done==len(rows):return np.load(out,mmap_mode='r'),np.load(cpath)
    has_dense=variant in ('dense','adapter')
    enhanced=variant!='lexical'
    candidates,sources=candidate_lists(tag,has_dense,variant=='adapter',enhanced,provided=candidates_override)
    np.save(cpath,candidates)
    state=build(catalog);vec=state['vectorizer']
    keys=['bm25','title','tfidf']
    if enhanced:
        reviewstate=joblib.load(CACHE/'reviewaware.joblib')
        state['reviewtf']=reviewstate['docs'];reviewidf=reviewstate['idf']
        del reviewstate
        keys.append('reviewtf')
    char_vec,char_docs=build_char(catalog)
    word_scorer=SparsePairScorer(state['bm25'].shape[1])
    char_scorer=SparsePairScorer(char_docs.shape[1])
    names=[]
    for name in keys:
        names += [name+'_full',name+'_full_norm']
        names += [name+'_'+s for s in ['review_mean','review_max','review_min','review_std','review_mean_norm','review_max_norm']]
    names+=['char_title','title_length','metadata_length']
    for name in sources:names += [name+'_rrank']
    if has_dense:names+=['dense_cosine','dense_centered','dense_title_lexical_interaction']
    if variant=='adapter':names+=['adapter_cosine','adapter_centered','category_similarity','query_category_support','product_category_support','category_agreement']
    save_json(CACHE/f'feature_names_{cache_name}.json',names)
    n=len(rows)
    result=np.lib.format.open_memmap(out,mode='r+' if done else 'w+',dtype=np.float32,shape=(n,K,len(names)))
    lengths=np.array([[np.log1p(len(r['title'])),np.log1p(len(product_text(r)))] for r in catalog],np.float32)
    if has_dense:
        dq=np.load(CACHE/f'dense_{tag}.npy',mmap_mode='r');dd=np.load(CACHE/'dense_products.npy',mmap_mode='r')
    if variant=='adapter':
        aq=np.load(CACHE/f'adapter_{tag}.npy',mmap_mode='r');ad=np.load(CACHE/'adapter_products.npy',mmap_mode='r')
        cq=np.load(CACHE/f'category_{tag}.npy',mmap_mode='r');cd=np.load(CACHE/'category_products.npy',mmap_mode='r')
        doc_category=np.asarray(cd).argmax(1)
    start=time.time()
    for a in range(done,n,64):
        batch=rows[a:a+64]
        raw=vec.transform([rv['text'] for row in batch for rv in row['reviews']])
        qb=raw.copy();qb.data=1+np.log(qb.data)
        qt=state['tfidf'].transform(raw).astype(np.float32)
        full=vec.transform([query_text(row) for row in batch]);qfull=full.copy();qfull.data=1+np.log(qfull.data)
        tfull=state['tfidf'].transform(full).astype(np.float32)
        query_pairs=[('bm25',qb,qfull),('title',qb,qfull),('tfidf',qt,tfull)]
        if enhanced:
            from reviewaware import transform
            query_pairs.append(('reviewtf',transform(raw,reviewidf),transform(full,reviewidf)))
        charq=char_vec.transform([query_text(row) for row in batch])
        for j,row in enumerate(batch):
            qi=a+j;ids=candidates[qi];fs=[]
            for key,q,qf in query_pairs:
                docs=state['tfidf_docs' if key=='tfidf' else key][ids]
                scores=word_scorer(q[j*5:j*5+5],docs)
                fullscores=word_scorer(qf[j],docs).ravel()
                mean=scores.mean(0);maximum=scores.max(0)
                fs += [fullscores,fullscores/max(fullscores.max(),1e-6),mean,maximum,scores.min(0),scores.std(0),
                       mean/max(mean.max(),1e-6),maximum/max(maximum.max(),1e-6)]
            fs += [char_scorer(charq[j],char_docs[ids]).ravel(),lengths[ids,0],lengths[ids,1]]
            for key,arr in sources.items():
                ranks={int(item):1/(1+rank) for rank,item in enumerate(arr[qi])}
                fs.append(np.array([ranks.get(int(item),0) for item in ids]))
            if has_dense:
                cosine=np.asarray(dd[ids])@dq[qi]
                fs += [cosine,cosine-cosine.mean(),cosine*fs[9]]
            if variant=='adapter':
                cosine=np.asarray(ad[ids])@aq[qi]
                fs += [cosine,cosine-cosine.mean()]
                query_category=int(cq[qi].argmax())
                fs += [np.asarray(cd[ids])@cq[qi],cq[qi,doc_category[ids]],cd[ids,query_category],
                       (doc_category[ids]==query_category).astype(np.float32)]
            result[qi]=np.stack(fs,axis=1)
        completed=a+len(batch)
        if completed%512==0 or completed==n:
            result.flush();save_json(progress,{'completed':completed,'total':n,'features':len(names)})
            print('features',variant,tag,completed,'/',n,'seconds',round(time.time()-start),flush=True)
    return result,candidates

def evaluate(model,x,candidates,labels,indices):
    scores=model.booster_.predict(np.asarray(x[indices]).reshape(-1,x.shape[-1]),num_threads=3).reshape(len(indices),K)
    order=np.argsort(-scores,axis=1,kind='stable')
    pred=np.take_along_axis(candidates[indices],order,axis=1)
    return {f'recall@{k}':recall(pred,labels[indices],k) for k in [1,10,50,200]},pred

def sample_training(x,y,indices,group_size=64):
    """Keep the positive, hard leading candidates, and diverse tail negatives.

    This reduces memory while retaining full 200-candidate development evaluation.
    Candidate positions themselves are not features.
    """
    rng=np.random.default_rng(SEED)
    features=np.empty((len(indices),group_size,x.shape[-1]),dtype=np.float32)
    targets=np.zeros((len(indices),group_size),dtype=np.int32)
    targets[:,0]=1
    for j,qi in enumerate(indices):
        positive=np.flatnonzero(y[qi]);assert len(positive)==1
        negative=np.flatnonzero(y[qi]==0)
        hard=negative[:32]
        tail=rng.choice(negative[32:],group_size-1-len(hard),replace=False)
        chosen=np.concatenate([positive,hard,tail])
        features[j]=x[qi,chosen]
    return features.reshape(-1,x.shape[-1]),targets.ravel(),[group_size]*len(indices)

def recall_metric(y_true,y_pred):
    truth=np.asarray(y_true).reshape(-1,K)
    scores=np.asarray(y_pred).reshape(-1,K)
    top=np.argpartition(-scores,9,axis=1)[:,:10]
    score=float(np.mean(np.take_along_axis(truth,top,axis=1).max(1)))
    return 'recall_at_10',score,True

def train_ranker(variant='lexical',final=False,audit=False):
    catalog,train,_=load_data(include_test=False);fit,dev,audit_idx=split_indices(train)
    x,candidates=features(catalog,train,'train',variant)
    labels=gold_indices(catalog,train)
    y=(candidates==labels[:,None]).astype(np.int32)
    # No synthetic insertion of correct products: training and inference use identical retrieval.
    fit=fit[y[fit].sum(1)>0]
    score_path=OUT/f'ranker_{variant}_dev_metrics.json'
    if not final:
        model=lgb.LGBMRanker(objective='lambdarank',metric='None',n_estimators=350,
            learning_rate=.04,num_leaves=23,max_depth=-1,min_child_samples=80,
            colsample_bytree=.9,reg_lambda=5.,n_jobs=3,random_state=SEED,
            lambdarank_truncation_level=15,verbosity=-1,deterministic=True,force_col_wise=True)
        train_x,train_y,groups=sample_training(x,y,fit)
        model.fit(train_x,train_y,group=groups,
            eval_set=[(np.asarray(x[dev]).reshape(-1,x.shape[-1]),y[dev].ravel())],eval_group=[[K]*len(dev)],
            eval_metric=recall_metric,eval_at=[10],callbacks=[lgb.early_stopping(40,first_metric_only=True),lgb.log_evaluation(25)])
        del train_x,train_y
        metrics,pred=evaluate(model,x,candidates,labels,dev)
        metrics['candidate_recall@200']=recall(candidates[dev],labels[dev],K)
        metrics['best_iteration']=model.best_iteration_
        joblib.dump(model,CACHE/f'ranker_{variant}.joblib')
        np.save(CACHE/f'ranker_{variant}_dev_predictions.npy',pred)
        save_json(score_path,metrics);print('DEV',variant,metrics,flush=True)
        if audit:
            metrics,_=evaluate(model,x,candidates,labels,audit_idx)
            save_json(OUT/f'ranker_{variant}_audit_metrics.json',metrics);print('AUDIT',metrics,flush=True)
    else:
        iterations=json.loads(score_path.read_text())['best_iteration']
        model=joblib.load(CACHE/f'ranker_{variant}.joblib')
        params=model.get_params();params['n_estimators']=iterations
        model=lgb.LGBMRanker(**params)
        fit=np.flatnonzero(y.sum(1)>0)
        train_x,train_y,groups=sample_training(x,y,fit)
        model.fit(train_x,train_y,group=groups)
        del train_x,train_y
        joblib.dump(model,CACHE/f'ranker_{variant}_final.joblib')
        del x,candidates,y,labels,train,fit,dev,audit_idx
        test=json.loads((DATA/'test_queries.json').read_text(encoding='utf-8'))
        xt,ct=features(catalog,test,'test',variant)
        chunks=[]
        for a in range(0,len(test),256):
            scores=model.booster_.predict(np.asarray(xt[a:a+256]).reshape(-1,xt.shape[-1]),num_threads=3).reshape(-1,K)
            order=np.argsort(-scores,axis=1,kind='stable')
            chunks.append(np.take_along_axis(ct[a:a+256],order,axis=1))
        predictions=np.concatenate(chunks)
        np.save(CACHE/f'ranker_{variant}_final_test_predictions.npy',predictions)
        submit(catalog,test,predictions[:,:10],OUT/f'2025320605_{variant}_ranked.csv')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--variant',choices=['lexical','enhanced','dense','adapter'],default='lexical')
    p.add_argument('--final',action='store_true');p.add_argument('--audit',action='store_true')
    a=p.parse_args();train_ranker(a.variant,a.final,a.audit)
