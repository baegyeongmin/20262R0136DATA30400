"""Asymmetric retrieval: fixed catalog geometry and full-catalog contrastive learning."""
import time
import joblib
import numpy as np
import torch
from torch.nn import functional as F
from scipy import sparse
from common import *
from reviewaware import transform
from next_words import Encoder
from learned_words import encode,retrieve


def main():
    seed_all();torch.set_num_threads(4);catalog,train,_=load_data(include_test=False);fit,dev,_=split_indices(train)
    gold=gold_indices(catalog,train);state=joblib.load(CACHE/'rare.joblib');vec=state['vectorizer'];idf=state['idf']
    q=transform(vec.transform([query_text(r) for r in train]),idf)
    reviews=vec.transform([rv['text'] for row in train for rv in row['reviews']])
    initial=np.load(CACHE/'next_words_initial.npy');model=Encoder(initial,dropout=.3)
    docs=encode(model,state['docs'],'doc');np.save(CACHE/'fixed_words_products.npy',docs);dt=torch.from_numpy(docs.T.copy())
    optimizer=torch.optim.SparseAdam(list(model.words.parameters())+list(model.qgate.parameters()),lr=.0003)
    heads=torch.optim.AdamW(model.qhead.parameters(),lr=.0005,weight_decay=.05)
    rng=np.random.default_rng(SEED);best=-1;best_epoch=0;history=[]
    for epoch in range(9):
        start=time.time();losses=[]
        if epoch:
            model.train();order=rng.permutation(fit)
            for a in range(0,len(order),128):
                ids=order[a:a+128];n=len(ids);keep=rng.integers(2,6,size=n)
                mask=np.argsort(rng.random((n,5)),axis=1).argsort(1)<keep[:,None]
                rr=(ids[:,None]*5+np.arange(5)).ravel()
                combine=sparse.csr_matrix((mask.ravel().astype(np.float32),(np.repeat(np.arange(n),5),np.arange(n*5))),shape=(n,n*5))
                query=transform(combine@reviews[rr],idf);qe=model(query,'query')
                loss=F.cross_entropy(qe@dt/.07,torch.from_numpy(gold[ids].astype(np.int64)))
                optimizer.zero_grad();heads.zero_grad();loss.backward();optimizer.step();heads.step();losses.append(loss.item())
            print('Fixed-document encoder trained',epoch,'seconds',round(time.time()-start),flush=True)
        pred=retrieve(docs,encode(model,q[dev],'query'));score=recall(pred,gold[dev])
        row={'epoch':epoch,'recall@10':score,'recall@200':recall(pred,gold[dev],200),'loss':float(np.mean(losses)) if losses else None}
        history.append(row);print('FIXED WORDS DEVELOPMENT',row,flush=True)
        if score>best:
            best=score;best_epoch=epoch;np.save(CACHE/'fixed_words_dev_predictions.npy',pred)
            torch.save({'state_dict':model.state_dict(),'fit_indices':fit.tolist(),'epoch':epoch,'documents_are_fixed':True},CACHE/'fixed_words.pt')
        save_json(OUT/'fixed_words_dev_metrics.json',{'best_recall@10':best,'best_epoch':best_epoch,'history':history,'previous_holdout_used':False})
        if epoch-best_epoch>=3:break


if __name__=='__main__':main()
