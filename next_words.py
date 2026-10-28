"""Local review-view augmentation and gated word retrieval. Never logs source text."""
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
from learned_words import encode,retrieve


class Encoder(nn.Module):
    def __init__(self,initial,dropout=.25):
        super().__init__();self.dropout=dropout
        self.words=nn.EmbeddingBag.from_pretrained(torch.from_numpy(initial),freeze=False,
            mode='sum',sparse=True,include_last_offset=True)
        self.qgate=nn.Embedding(len(initial),1,sparse=True);self.dgate=nn.Embedding(len(initial),1,sparse=True)
        nn.init.zeros_(self.qgate.weight);nn.init.zeros_(self.dgate.weight)
        self.qhead=nn.Linear(initial.shape[1],initial.shape[1],bias=False)
        self.dhead=nn.Linear(initial.shape[1],initial.shape[1],bias=False)
        nn.init.zeros_(self.qhead.weight);nn.init.zeros_(self.dhead.weight)

    def forward(self,matrix,side):
        ids=torch.from_numpy(matrix.indices.astype(np.int64));offsets=torch.from_numpy(matrix.indptr.astype(np.int64))
        weight=torch.from_numpy(matrix.data.astype(np.float32))
        gate=self.qgate if side=='query' else self.dgate
        weight=weight*torch.exp(gate(ids).flatten().clamp(-2,2))
        if self.training:weight=F.dropout(weight,p=self.dropout,training=True)
        value=self.words(ids,offsets,per_sample_weights=weight)
        head=self.qhead if side=='query' else self.dhead
        return F.normalize(value+head(value),dim=1)


def initial_vectors(d,q,gold,fit,dim,path):
    if path.exists():return np.load(path)
    paired=normalize(d[gold[fit]]+q[fit],norm='l2').tocsr()
    with threadpool_limits(limits=4):
        svd=TruncatedSVD(n_components=dim,n_iter=5,random_state=SEED)
        svd.fit(sparse.vstack([d,paired],format='csr'))
    initial=svd.components_.T.copy().astype(np.float32);np.save(path,initial)
    return initial


def train_model(model,q,review_counts,d,title,gold,fit,pool,idf,epochs,callback):
    rng=np.random.default_rng(SEED)
    words=torch.optim.SparseAdam(list(model.words.parameters())+list(model.qgate.parameters())+list(model.dgate.parameters()),lr=.0005)
    heads=torch.optim.AdamW(list(model.qhead.parameters())+list(model.dhead.parameters()),lr=.0005,weight_decay=.05)
    for epoch in range(epochs+1):
        start=time.time();losses=[]
        if epoch:
            model.train();order=rng.permutation(fit)
            for a in range(0,len(order),128):
                ids=order[a:a+128];g=gold[ids];n=len(ids)
                # Each query independently keeps 1..5 reviews; only fitting pairs enter optimization.
                keep=rng.integers(1,6,size=n);mask=np.argsort(rng.random((n,5)),axis=1).argsort(1)<keep[:,None]
                rr=(ids[:,None]*5+np.arange(5)).ravel()
                combine=sparse.csr_matrix((mask.ravel().astype(np.float32),(np.repeat(np.arange(n),5),np.arange(n*5))),shape=(n,n*5))
                query=transform(combine@review_counts[rr],idf)
                negatives=[]
                for row,pos in zip(pool[ids],g):negatives.extend(rng.choice(row[row!=pos],4,replace=False))
                docs=np.r_[g,negatives]
                qe=model(query,'query');de=model(d[docs],'doc');logits=qe@de.T/.07
                duplicate=torch.from_numpy(docs[None,:]==g[:,None]);duplicate[torch.arange(n),torch.arange(n)]=False
                logits=logits.masked_fill(duplicate,-1e4)
                loss=F.cross_entropy(logits,torch.arange(n))+.25*F.cross_entropy(de[:n]@qe.T/.07,torch.arange(n))
                # A title-only auxiliary view prevents reliance on long generic metadata.
                te=model(title[g],'doc')
                loss+=.15*F.cross_entropy(qe@te.T/.07,torch.arange(n))
                words.zero_grad();heads.zero_grad();loss.backward();heads.step();words.step();losses.append(loss.item())
            print('Augmented words trained epoch',epoch,'seconds',round(time.time()-start),flush=True)
        if callback(model,epoch,float(np.mean(losses)) if losses else None):break


def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['dev','finish'],default='dev');p.add_argument('--epochs',type=int,default=10)
    args=p.parse_args();seed_all();torch.set_num_threads(4)
    catalog,train,test=load_data();fit,dev,_=split_indices(train);gold=gold_indices(catalog,train)
    state=joblib.load(CACHE/'rare.joblib');vec=state['vectorizer'];idf=state['idf'];d=state['docs']
    q=transform(vec.transform([query_text(r) for r in train]),idf)
    initial=initial_vectors(d,q,gold,fit,512,CACHE/'next_words_initial.npy');model=Encoder(initial)
    if args.stage=='dev':
        reviews=vec.transform([rv['text'] for row in train for rv in row['reviews']])
        title=transform(vec.transform([r['title']+' '+r['store'] for r in catalog]),idf)
        pool=np.load(CACHE/'expanded_candidates_train.npy')[:,:100]
        record={'best_recall@10':-1,'best_epoch':0,'history':[],'fit_count':len(fit),'no_holdout_or_test_labels_used':True}
        def callback(m,epoch,loss):
            de=encode(m,d,'doc');qe=encode(m,q[dev],'query');pred=retrieve(de,qe)
            row={'epoch':epoch,'recall@10':recall(pred,gold[dev]),'recall@200':recall(pred,gold[dev],200),'loss':loss}
            record['history'].append(row);print('NEXT WORDS DEVELOPMENT',row,flush=True)
            if row['recall@10']>record['best_recall@10']:
                record.update(best_recall_at_10=row['recall@10']);record['best_recall@10']=row['recall@10'];record['best_epoch']=epoch
                torch.save({'state_dict':m.state_dict(),'fit_indices':fit.tolist(),'dimension':512,'epoch':epoch},CACHE/'next_words.pt')
                np.save(CACHE/'next_words_dev_predictions.npy',pred);np.save(CACHE/'next_words_products.npy',de)
            save_json(OUT/'next_words_dev_metrics.json',record)
            return epoch-record['best_epoch']>=3
        train_model(model,q,reviews,d,title,gold,fit,pool,idf,args.epochs,callback)
    else:
        checkpoint=torch.load(CACHE/'next_words.pt',map_location='cpu',weights_only=False);model.load_state_dict(checkpoint['state_dict'])
        de=encode(model,d,'doc');np.save(CACHE/'next_words_products.npy',de)
        for tag,rows in [('train',train),('test',test)]:
            query=transform(vec.transform([query_text(r) for r in rows]),idf);qe=encode(model,query,'query')
            np.save(CACHE/f'next_words_{tag}.npy',qe);np.save(CACHE/f'next_words_{tag}_predictions.npy',retrieve(de,qe))
            print('Next word encoding complete',tag,len(rows),flush=True)


if __name__=='__main__':main()
