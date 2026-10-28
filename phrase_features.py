"""Singleton-preserving title phrases and per-review character matching."""
import argparse
import gc
import time
import joblib
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer,TfidfTransformer
from common import *
from reviewaware import transform
from lexical import bm25_matrix
from rerank import SparsePairScorer


def index(catalog,train,test):
    path=CACHE/'next_phrase_index.joblib'
    if path.exists():return joblib.load(path)
    titles=[r['title']+' '+r['store'] for r in catalog]
    vec=CountVectorizer(lowercase=True,strip_accents='unicode',token_pattern=r'(?u)\b\w+\b',
        ngram_range=(2,3),min_df=1,max_df=.7,dtype=np.float32)
    count=vec.fit_transform(titles);df=np.asarray((count>0).sum(0)).ravel();rf=np.zeros(len(df),np.float32)
    rows=train+test
    for a in range(0,len(rows),128):rf+=np.asarray((vec.transform([query_text(r) for r in rows[a:a+128]])>0).sum(0)).ravel()
    idf=(1-np.log(np.maximum((df+1)/(len(catalog)+1),(rf+1)/(len(rows)+1)))).astype(np.float32)
    binarized=count.copy();binarized.data[:]=1.;covered=binarized.multiply(idf).tocsr()
    char=CountVectorizer(analyzer='char_wb',ngram_range=(3,5),strip_accents='unicode',min_df=1,max_df=.8,dtype=np.float32)
    cc=char.fit_transform(titles);tf=TfidfTransformer(sublinear_tf=True);ct=tf.fit_transform(cc).astype(np.float32)
    state={'vec':vec,'idf':idf,'phrase':transform(count,idf),'bm25':bm25_matrix(count,b=.3),
           'covered':covered,'denom':np.asarray(covered.sum(1)).ravel(),'char':char,'char_tfidf':tf,'char_docs':ct}
    joblib.dump(state,path,compress=0)
    print('Phrase and character vocabulary sizes',count.shape[1],cc.shape[1],flush=True);return state


def main():
    p=argparse.ArgumentParser();p.add_argument('--tag',choices=['train','test'],default='train');a=p.parse_args()
    catalog,train,test=load_data();state=index(catalog,train,test);rows=train if a.tag=='train' else test
    candidates=np.load(CACHE/f'expanded_candidates_{a.tag}.npy');progress=CACHE/f'next_phrase_features_{a.tag}.json'
    done=json.loads(progress.read_text())['completed'] if progress.exists() else 0
    out=np.lib.format.open_memmap(CACHE/f'next_phrase_features_{a.tag}.npy',mode='r+' if done else 'w+',dtype=np.float32,shape=(len(rows),400,30))
    scorer=SparsePairScorer(len(state['idf']));chars=SparsePairScorer(state['char_docs'].shape[1]);started=time.time()
    for aa in range(done,len(rows),32):
        batch=rows[aa:aa+32];texts=[rv['text'] for r in batch for rv in r['reviews']];whole=[query_text(r) for r in batch]
        r=state['vec'].transform(texts);q=state['vec'].transform(whole);rn=transform(r,state['idf']);qn=transform(q,state['idf'])
        rb=r.copy();rb.data=1+np.log(rb.data);qb=q.copy();qb.data=1+np.log(qb.data)
        cr=state['char_tfidf'].transform(state['char'].transform(texts)).astype(np.float32)
        cq=state['char_tfidf'].transform(state['char'].transform(whole)).astype(np.float32)
        for j in range(len(batch)):
            qi=aa+j;ids=candidates[qi];fs=[]
            for doc,qr,qq,fn in [(state['phrase'],rn,qn,scorer),(state['bm25'],rb,qb,scorer),(state['char_docs'],cr,cq,chars)]:
                ss=fn(qr[j*5:j*5+5],doc[ids]);v=fn(qq[j],doc[ids]).ravel();ordered=np.sort(ss,axis=0)
                fs += [v,v/max(v.max(),1e-8),ss.mean(0),ss.max(0),ss.min(0),ss.std(0),ordered[-2],
                       (ss>=.5*np.maximum(ss.max(1,keepdims=True),1e-8)).mean(0),(ss>0).mean(0),
                       ss.max(0)/np.maximum(ss.mean(0),1e-8)]
            out[qi]=np.stack(fs,axis=1)
        end=aa+len(batch)
        if end%512==0 or end==len(rows):
            out.flush();save_json(progress,{'completed':end,'total':len(rows),'features':30});print('Phrase features',a.tag,end,'seconds',round(time.time()-started),flush=True)
    print('PHRASE FEATURES COMPLETE',a.tag,flush=True)


if __name__=='__main__':main()
