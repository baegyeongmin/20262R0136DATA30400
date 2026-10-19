"""Train a local word-vector dual encoder on provided review/product pairs.

Supervised SVD initialization bridges the two vocabularies; contrastive learning
updates word embeddings, rather than reusing the frozen transformer representations.
No external data or inference service is used, and source text is never logged.
"""
import argparse
import gc
import time
import joblib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
from common import *
from reviewaware import transform


class WordEncoder(nn.Module):
    def __init__(self,initial):
        super().__init__()
        self.words=nn.EmbeddingBag.from_pretrained(torch.from_numpy(initial),freeze=False,
                                                 mode='sum',sparse=True,include_last_offset=True)
        dim=initial.shape[1]
        self.qhead=nn.Linear(dim,dim,bias=False);self.dhead=nn.Linear(dim,dim,bias=False)
        nn.init.zeros_(self.qhead.weight);nn.init.zeros_(self.dhead.weight)
    def forward(self,matrix,side):
        ids=torch.from_numpy(matrix.indices.astype(np.int64))
        offsets=torch.from_numpy(matrix.indptr.astype(np.int64))
        weight=torch.from_numpy(matrix.data.astype(np.float32))
        if self.training:weight=F.dropout(weight,p=.1,training=True)
        pooled=self.words(ids,offsets,per_sample_weights=weight)
        head=self.qhead if side=='query' else self.dhead
        return F.normalize(pooled+head(pooled),dim=1)


def encode(model,matrix,side):
    model.eval();out=[]
    with torch.inference_mode():
        for a in range(0,matrix.shape[0],256):out.append(model(matrix[a:a+256],side).numpy())
    return np.concatenate(out)


def retrieve(d,q):
    result=[];docs=torch.from_numpy(np.asarray(d))
    with torch.inference_mode():
        for a in range(0,len(q),64):
            scores=torch.from_numpy(np.asarray(q[a:a+64]))@docs.T
            result.append(scores.topk(200,dim=1).indices.numpy().astype(np.int32))
    return np.concatenate(result)


def matrices(catalog,train):
    state=joblib.load(CACHE/'rare.joblib')
    return state,transform(state['vectorizer'].transform([query_text(r) for r in train]),state['idf']),state['docs']


def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['dev','finish'],default='dev')
    p.add_argument('--epochs',type=int,default=15);args=p.parse_args()
    seed_all();torch.set_num_threads(3)
    catalog,train,test=load_data();fit,dev,_=split_indices(train);gold=gold_indices(catalog,train)
    state,q,d=matrices(catalog,train);initial_path=CACHE/'learned_words_initial.npy'
    if not initial_path.exists():
        # Only fitting labels align reviews with metadata. Development/holdout pairs excluded.
        paired=normalize(d[gold[fit]]+q[fit],norm='l2').tocsr()
        corpus=sparse.vstack([d,paired],format='csr')
        print('Fitting paired-text SVD',corpus.shape,'nonzeros',corpus.nnz,flush=True)
        with threadpool_limits(limits=3):
            svd=TruncatedSVD(n_components=256,n_iter=5,random_state=SEED)
            svd.fit(corpus)
        initial=svd.components_.T.copy().astype(np.float32)
        np.save(initial_path,initial);del paired,corpus,svd;gc.collect()
    initial=np.load(initial_path);model=WordEncoder(initial)
    if args.stage=='dev':
        lexical=np.load(CACHE/'lexical_train.npz')['tfidf_idx'][:,:60]
        dense=np.load(CACHE/'adapter_retrieval_train.npz')['idx'][:,:60]
        pool=np.concatenate([lexical,dense],axis=1)
        word_optimizer=torch.optim.SparseAdam(model.words.parameters(),lr=.001)
        head_optimizer=torch.optim.AdamW(list(model.qhead.parameters())+list(model.dhead.parameters()),lr=.001,weight_decay=.01)
        best=-1.;best_epoch=0;history=[];rng=np.random.default_rng(SEED)
        for epoch in range(args.epochs+1):
            start=time.time();losses=[]
            if epoch:
                model.train();order=rng.permutation(fit)
                for a in range(0,len(order),64):
                    indices=order[a:a+64];g=gold[indices];neg=[]
                    for row,positive in zip(pool[indices],g):
                        values=row[row!=positive];neg.extend(rng.choice(values,3,replace=False))
                    docs=np.concatenate([g,np.array(neg)])
                    qe=model(q[indices],'query');de=model(d[docs],'doc')
                    logits=qe@de.T/.05
                    duplicate=torch.from_numpy(docs[None,:]==g[:,None])
                    duplicate[torch.arange(len(g)),torch.arange(len(g))]=False
                    logits=logits.masked_fill(duplicate,-1e4)
                    loss=F.cross_entropy(logits,torch.arange(len(g)))
                    loss+=.25*F.cross_entropy(de[:len(g)]@qe.T/.05,torch.arange(len(g)))
                    word_optimizer.zero_grad();head_optimizer.zero_grad();loss.backward()
                    head_optimizer.step();word_optimizer.step();losses.append(loss.item())
                    if (a//64)%100==99:print('Word encoder epoch',epoch,'pairs',a+len(indices),'seconds',round(time.time()-start),flush=True)
            de=encode(model,d,'doc');qe=encode(model,q[dev],'query');pred=retrieve(de,qe)
            value=recall(pred,gold[dev]);record={'epoch':epoch,'recall@10':value,
                'recall@200':recall(pred,gold[dev],200),'loss':float(np.mean(losses)) if losses else None,
                'seconds':round(time.time()-start)}
            history.append(record);print('WORD ENCODER DEVELOPMENT',record,flush=True)
            if value>best:
                best=value;best_epoch=epoch
                torch.save({'state_dict':model.state_dict(),'dimension':256,'fit_indices':fit.tolist(),
                            'epoch':epoch},CACHE/'learned_words.pt')
                np.save(CACHE/'learned_words_dev_predictions.npy',pred)
                np.save(CACHE/'learned_words_products.npy',de)
            save_json(OUT/'learned_words_dev_metrics.json',{'best_recall@10':best,'best_epoch':best_epoch,
                'history':history,'training':'Provided fitting pairs only; trainable word embeddings and residual projection heads',
                'external_models_or_data':False,'previous_holdout_used':False})
            if epoch-best_epoch>=3:break
    else:
        checkpoint=torch.load(CACHE/'learned_words.pt',map_location='cpu',weights_only=False)
        model.load_state_dict(checkpoint['state_dict']);model.eval()
        de=encode(model,d,'doc');np.save(CACHE/'learned_words_products.npy',de)
        for tag,rows in [('train',train),('test',test)]:
            query=transform(state['vectorizer'].transform([query_text(r) for r in rows]),state['idf'])
            qe=encode(model,query,'query');np.save(CACHE/f'learned_words_{tag}.npy',qe)
            pred=retrieve(de,qe);np.save(CACHE/f'learned_words_{tag}_predictions.npy',pred)
            if tag=='test':
                dest=OUT/'learned_words';dest.mkdir(exist_ok=True);submit(catalog,test,pred[:,:10],dest/'2025320605_final.csv')


if __name__=='__main__':main()
