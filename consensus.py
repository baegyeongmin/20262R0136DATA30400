"""Development-only selection of a five-review-balanced lexical retriever.

All tokenization and ranking run locally. Never emit text, vocabulary, or review summaries.
"""
import argparse
import time
import joblib
import numpy as np
from scipy import sparse
from sklearn.preprocessing import normalize
from common import *
from reviewaware import transform
from rare import fused


def retrieve(state,rows,tag,mode):
    path=CACHE/f'consensus_{mode}_{tag}.npz'
    if path.exists():return np.load(path)['idx']
    docs=state['docs']
    # Only the provided metadata and unlabelled reviews affect these weights.
    idf=state['idf']
    if mode=='strong_idf':
        docs=normalize(docs.multiply(np.sqrt(idf)),norm='l2').tocsr()
        idf=idf**1.5
    dt=docs.T.tocsr();out=[];start=time.time()
    for a in range(0,len(rows),32):
        batch=rows[a:a+32]
        raw=state['vectorizer'].transform([r['text'] for q in batch for r in q['reviews']])
        reducer=sparse.csr_matrix((np.ones(5*len(batch),np.float32),
            (np.repeat(np.arange(len(batch)),5),np.arange(5*len(batch)))),shape=(len(batch),5*len(batch)))
        if mode in ('balanced','strong_idf'):
            query=normalize(reducer@transform(raw,idf),norm='l2').tocsr()
        else:
            raw.data[:]=1
            query=transform(reducer@raw,idf)
        scores=(query@dt).toarray();idx,_=topk(scores,200);out.append(idx.astype(np.int32))
        if (a+len(batch))%2048==0:print('consensus retrieval',mode,tag,a+len(batch),'seconds',round(time.time()-start),flush=True)
    result=np.concatenate(out);np.savez_compressed(path,idx=result);return result


def blend_three(base,rare,extra,weight,offset,extra_weight):
    """Always fuse full 200-rank sources, never an already truncated top ten."""
    out=np.empty((len(base),10),np.int32)
    ranks=offset+1+np.arange(200,dtype=np.float64)
    for j,(a,b,c) in enumerate(zip(base,rare,extra)):
        scores={int(idx):1/r for idx,r in zip(a,ranks)}
        for source,w in [(b,weight),(c,extra_weight)]:
            for idx,r in zip(source,ranks):scores[int(idx)]=scores.get(int(idx),0)+w/r
        out[j]=sorted(scores,key=lambda i:(-scores[i],i))[:10]
    return out


def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['dev','test'],default='dev');args=p.parse_args()
    catalog,train,test=load_data();_,dev,_=split_indices(train)
    state=joblib.load(CACHE/'rare.joblib')
    if args.stage=='dev':
        selected=json.loads((OUT/'v2_dev_metrics.json').read_text())['best']
        base=np.load(CACHE/'ranker_v2_dev_predictions.npy');rare=np.load(CACHE/'rare_dev.npz')['idx']
        gold=gold_indices(catalog,[train[i] for i in dev]);best={'recall@10':selected['recall@10'],'mode':None,'extra_weight':0}
        trials=[]
        for mode in ['balanced','presence','strong_idf']:
            pred=retrieve(state,[train[i] for i in dev],'dev',mode)
            for w in [.15,.3,.5]:
                combined=blend_three(base,rare,pred,selected['weight'],selected['offset'],w)
                trial={'mode':mode,'extra_weight':w,'recall@10':recall(combined,gold),
                       'standalone_recall@10':recall(pred,gold)}
                trials.append(trial)
                if trial['recall@10']>best['recall@10']:best=trial
            print('consensus dev',mode,trials[-3:],flush=True)
        save_json(OUT/'consensus_dev_metrics.json',{'base_v2':selected,'best':best,'trials':trials,'audit_used':False})
        print('CONSENSUS SELECTION',best,flush=True)
    else:
        result=json.loads((OUT/'consensus_dev_metrics.json').read_text());best=result['best'];base_config=result['base_v2']
        assert best['mode'] is not None,'No improvement selected'
        # Freeze configuration before any previous-holdout inspection.
        frozen=OUT/'consensus_selection.json'
        if frozen.exists():assert json.loads(frozen.read_text())==result
        else:save_json(frozen,result)
        other=retrieve(state,test,'test',best['mode'])
        base=np.load(CACHE/'ranker_v2_final_test_predictions.npy');rare=np.load(CACHE/'rare_test.npz')['idx']
        pred=blend_three(base,rare,other,base_config['weight'],base_config['offset'],best['extra_weight'])
        directory=OUT/'v3';directory.mkdir(exist_ok=True)
        path=directory/'2025320605_final.csv';submit(catalog,test,pred,path)
        from verify_submission import verify
        verify(path,OUT/'v3_verification.json')


if __name__=='__main__':main()
