"""Retain singleton title/model terms omitted by the original min_df=2 index."""
import argparse
import joblib
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from common import *
from reviewaware import transform

def build_index(catalog,train,test):
    path=CACHE/'rare.joblib'
    if path.exists():return joblib.load(path)
    vec=CountVectorizer(lowercase=True,strip_accents='unicode',stop_words='english',
        token_pattern=r'(?u)\b[a-zA-Z0-9][a-zA-Z0-9]+\b',ngram_range=(1,1),min_df=1,max_df=.7,dtype=np.float32)
    docs=vec.fit_transform([product_text(r) for r in catalog])
    doc_freq=np.asarray((docs>0).sum(0)).ravel()
    review_freq=np.zeros(docs.shape[1],np.float32)
    rows=train+test
    for a in range(0,len(rows),256):
        counts=vec.transform([query_text(r) for r in rows[a:a+256]])
        review_freq+=np.asarray((counts>0).sum(0)).ravel()
    freq=np.maximum((doc_freq+1)/(len(catalog)+1),(review_freq+1)/(len(rows)+1))
    idf=(1-np.log(freq)).astype(np.float32)
    titles=vec.transform([r['title']+' '+r['store'] for r in catalog])
    state={'vectorizer':vec,'idf':idf,'docs':transform(docs+2*titles,idf)}
    joblib.dump(state,path,compress=0)
    print('Rare-term index vocabulary',docs.shape[1],'singleton terms',int((doc_freq==1).sum()),flush=True)
    return state

def retrieve(state,rows,tag):
    path=CACHE/f'rare_{tag}.npz'
    if path.exists():return dict(np.load(path))
    dt=state['docs'].T.tocsr();indices=[];scores=[]
    for a in range(0,len(rows),64):
        q=transform(state['vectorizer'].transform([query_text(r) for r in rows[a:a+64]]),state['idf'])
        idx,val=topk((q@dt).toarray(),200)
        indices.append(idx.astype(np.int32));scores.append(val)
        if a%4096==0:print('rare retrieval',tag,a,'/',len(rows),flush=True)
    result={'idx':np.concatenate(indices),'score':np.concatenate(scores)}
    np.savez_compressed(path,**result);return result

def fused(base,other,weight,offset):
    out=np.empty((len(base),10),np.int32)
    ranks=np.arange(base.shape[1],dtype=np.float64)+1+offset
    for j,(a,b) in enumerate(zip(base,other)):
        score={int(i):1/r for i,r in zip(a,ranks)}
        for i,r in zip(b,ranks):score[int(i)]=score.get(int(i),0)+weight/r
        out[j]=sorted(score,key=lambda i:(-score[i],i))[:10]
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['dev','test'],default='dev');a=p.parse_args()
    catalog,train,test=load_data();_,dev,_=split_indices(train);state=build_index(catalog,train,test)
    if a.mode=='test':
        pred=retrieve(state,test,'test');submit(catalog,test,pred['idx'][:,:10],OUT/'2025320605_rare.csv');return
    rows=[train[i] for i in dev];pred=retrieve(state,rows,'dev')['idx'];gold=gold_indices(catalog,rows)
    base=np.load(CACHE/'ranker_adapter_dev_predictions.npy')
    best={'recall@10':recall(base,gold),'weight':0.,'offset':0}
    trials=[]
    for offset in [1,5,15,30]:
        for weight in [.1,.2,.35,.5,.75,1.]:
            result=fused(base,pred,weight,offset);score=recall(result,gold)
            record={'weight':weight,'offset':offset,'recall@10':score};trials.append(record)
            if score>best['recall@10']:best=record
    metrics={'standalone_recall@10':recall(pred,gold),'base_recall@10':recall(base,gold),'best':best,'trials':trials,
        'audit_used':False,'vocabulary_note':'Only provided metadata and unlabelled provided reviews; singleton terms retained.'}
    save_json(OUT/'rare_dev_metrics.json',metrics);print(metrics,flush=True)

if __name__=='__main__':main()
