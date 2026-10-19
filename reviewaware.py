"""Unsupervised domain-aware IDF suppresses generic words common in customer reviews."""
import argparse
import time
import joblib
import numpy as np
from sklearn.preprocessing import normalize
from common import *
from lexical import build

def transform(counts,idf):
    result=counts.astype(np.float32).copy()
    result.data=1+np.log(result.data)
    result.data*=idf[result.indices]
    return normalize(result,norm='l2').tocsr()

def fit(catalog,train,test):
    path=CACHE/'reviewaware.joblib'
    if path.exists():return joblib.load(path)
    state=build(catalog);vec=state['vectorizer'];old=state['tfidf'].idf_
    df_review=np.zeros(len(old),np.float64)
    rows=train+test
    # Unlabelled use of provided test reviews is explicitly allowed. No labels enter IDF.
    for a in range(0,len(rows),256):
        counts=vec.transform([query_text(r) for r in rows[a:a+256]])
        df_review+=np.asarray((counts>0).sum(0)).ravel()
    df_doc=(len(catalog)+1)/np.exp(old-1)-1
    freq=np.maximum((df_doc+1)/(len(catalog)+1),(df_review+1)/(len(rows)+1))
    new=(1-np.log(freq)).astype(np.float32)
    counts=vec.transform([product_text(r) for r in catalog])
    titles=vec.transform([r['title']+' '+r['store'] for r in catalog])
    _,dev,_=split_indices(train);queries=[train[i] for i in dev]
    qcounts=vec.transform([query_text(r) for r in queries]);labels=gold_indices(catalog,queries)
    configurations=[('title_tfidf',old,counts+2*titles),('review_tfidf',new,counts),('review_title_tfidf',new,counts+2*titles)]
    best=-1;chosen=None;metrics={}
    for name,idf,dc in configurations:
        docs=transform(dc,idf);q=transform(qcounts,idf);indices=[]
        for a in range(0,q.shape[0],32):
            idx,_=topk((q[a:a+32]@docs.T).toarray(),150);indices.append(idx)
        idx=np.concatenate(indices)
        result={f'recall@{k}':recall(idx,labels,k) for k in [1,10,50,150]}
        metrics[name]=result;print(name,result,flush=True)
        if result['recall@10']>best:
            best=result['recall@10'];chosen=dict(vectorizer=vec,idf=idf,docs=docs,name=name)
    save_json(OUT/'reviewaware_dev_metrics.json',metrics)
    joblib.dump(chosen,path,compress=0)
    return chosen

def retrieve(state,rows,tag):
    path=CACHE/f'reviewaware_{tag}.npz'
    if path.exists():return dict(np.load(path))
    indices=[];scores=[];start=time.time();dt=state['docs'].T.tocsr()
    for a in range(0,len(rows),32):
        counts=state['vectorizer'].transform([query_text(r) for r in rows[a:a+32]])
        q=transform(counts,state['idf'])
        idx,values=topk((q@dt).toarray(),150)
        indices.append(idx.astype(np.int32));scores.append(values)
        if a%2048==0:print('review-aware',tag,a,'/',len(rows),'sec',round(time.time()-start),flush=True)
    result={'idx':np.concatenate(indices),'score':np.concatenate(scores)}
    np.savez_compressed(path,**result);return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['dev','all'],default='all');a=p.parse_args()
    catalog,train,test=load_data();state=fit(catalog,train,test)
    if a.mode=='all':
        retrieve(state,train,'train');r=retrieve(state,test,'test')
        submit(catalog,test,r['idx'][:,:10],OUT/'2025320605_reviewaware.csv')

if __name__=='__main__':main()
