"""Sparse BM25, field-weighted BM25 and TF-IDF candidate retrieval."""
import argparse
import gc
import time
import joblib
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.preprocessing import normalize
from common import *

def bm25_matrix(counts, k1=1.2, b=.65):
    result = counts.astype(np.float32).tocsr()
    n = counts.shape[0]
    df = np.asarray((counts > 0).sum(axis=0)).ravel()
    idf = np.log1p((n-df+.5)/(df+.5)).astype(np.float32)
    lengths = np.asarray(counts.sum(axis=1)).ravel()
    norm = k1*(1-b+b*lengths/max(lengths.mean(),1))
    result.data *= (k1+1)/(result.data+np.repeat(norm,np.diff(result.indptr)))
    result.data *= idf[result.indices]
    return result

def build(catalog):
    cache = CACHE / 'lexical.joblib'
    if cache.exists():
        return joblib.load(cache)
    start = time.time()
    vectorizer = CountVectorizer(lowercase=True, strip_accents='unicode',
        token_pattern=r'(?u)\b[a-zA-Z0-9][a-zA-Z0-9]+\b', stop_words='english',
        ngram_range=(1,2), min_df=2, max_df=.7, max_features=450000, dtype=np.float32)
    counts = vectorizer.fit_transform([product_text(r) for r in catalog])
    print('Vocabulary',len(vectorizer.vocabulary_),'nonzeros',counts.nnz,flush=True)
    titles = vectorizer.transform([r['title']+' '+r['store'] for r in catalog])
    tfidf = TfidfTransformer(sublinear_tf=True)
    td = tfidf.fit_transform(counts).astype(np.float32)
    state = dict(vectorizer=vectorizer, tfidf=tfidf,
        bm25=bm25_matrix(counts), title=bm25_matrix(titles,b=.3), tfidf_docs=td)
    joblib.dump(state,cache,compress=0)
    print('Index built in',round(time.time()-start,1),'seconds',flush=True)
    return state

def queries(state, rows):
    count = state['vectorizer'].transform([query_text(r) for r in rows])
    q = count.copy(); q.data = 1+np.log(q.data)
    qt = state['tfidf'].transform(count).astype(np.float32)
    return q,qt

def retrieve(state,rows,tag,k=150):
    out = CACHE / f'lexical_{tag}.npz'
    if out.exists(): return dict(np.load(out))
    q,qt = queries(state,rows)
    bmt = state['bm25'].T.tocsr(); tit = state['title'].T.tocsr()
    tft = state['tfidf_docs'].T.tocsr()
    names = ['bm25','field','tfidf','hybrid']
    result = {n+'_idx':[] for n in names} | {n+'_score':[] for n in names}
    start=time.time()
    for a in range(0,len(rows),32):
        bm=(q[a:a+32]@bmt).toarray()
        title=(q[a:a+32]@tit).toarray()
        tf=(qt[a:a+32]@tft).toarray()
        field=bm+.8*title
        hybrid=field/np.maximum(field.max(axis=1,keepdims=True),1e-6)+.7*tf/np.maximum(tf.max(axis=1,keepdims=True),1e-6)
        for name,scores in zip(names,[bm,field,tf,hybrid]):
            idx,val=topk(scores,k)
            result[name+'_idx'].append(idx.astype(np.int32))
            result[name+'_score'].append(val.astype(np.float32))
        if a%1024==0: print(tag,a,'/',len(rows),'elapsed',round(time.time()-start),flush=True)
    result={n:np.concatenate(v) for n,v in result.items()}
    np.savez_compressed(out,**result)
    return result

def main():
    p=argparse.ArgumentParser(); p.add_argument('--mode',choices=['dev','train','test','all'],default='dev')
    args=p.parse_args()
    catalog,train,test=load_data(); manifest(catalog,train)
    fit,dev,audit=split_indices(train)
    state=build(catalog)
    if args.mode in ('dev','all'):
        rows=[train[i] for i in dev]; pred=retrieve(state,rows,'dev')
        labels=gold_indices(catalog,rows)
        metrics={n:{f'recall@{k}':recall(pred[n+'_idx'],labels,k) for k in [1,10,50,150]}
                 for n in ['bm25','field','tfidf','hybrid']}
        save_json(OUT/'lexical_dev_metrics.json',metrics)
        print(metrics,flush=True)
    if args.mode in ('train','all'): retrieve(state,train,'train')
    if args.mode in ('test','all'):
        pred=retrieve(state,test,'test')
        submit(catalog,test,pred['hybrid_idx'][:,:10],OUT/'2025320605_lexical.csv')
        submit(catalog,test,pred['bm25_idx'][:,:10],OUT/'2025320605_bm25.csv')
        submit(catalog,test,pred['tfidf_idx'][:,:10],OUT/'2025320605_tfidf.csv')

if __name__=='__main__': main()
