"""Fine-tune residual retrieval heads using in-batch and mined hard negatives.

The pretrained transformer remains frozen. This is explicit adapter/head fine-tuning,
not a claim that transformer weights were updated.
"""
import argparse
import copy
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from common import *
from dense import retrieve_dense

class ResidualHead(nn.Module):
    def __init__(self,dim=384,width=192):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(dim,width),nn.GELU(),nn.Dropout(.1),nn.Linear(width,dim))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def forward(self,x):return F.normalize(x+self.net(x),dim=-1)

class DualHead(nn.Module):
    def __init__(self):
        super().__init__();self.query=ResidualHead();self.doc=ResidualHead()

def transform(head,x):
    head.eval();values=[]
    with torch.inference_mode():
        for a in range(0,len(x),1024):values.append(head(x[a:a+1024]).numpy())
    return np.concatenate(values)

def evaluate(model,q,d,indices,labels):
    docs=torch.from_numpy(transform(model.doc,d))
    queries=torch.from_numpy(transform(model.query,q[indices]))
    hits=[]
    with torch.inference_mode():
        for a in range(0,len(indices),64):
            idx=(queries[a:a+64]@docs.T).topk(10,dim=1).indices.numpy()
            hits.extend(np.any(idx==labels[indices[a:a+64],None],axis=1).tolist())
    return float(np.mean(hits))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--epochs',type=int,default=15)
    args=parser.parse_args();seed_all();catalog,train,test=load_data();fit,dev,audit=split_indices(train)
    for kind,expected in [('products',len(catalog)),('train',len(train)),('test',len(test))]:
        status=json.loads((CACHE/f'dense_{kind}_progress.json').read_text())
        assert status['completed']==expected,'Embeddings must be complete before fine-tuning.'
    q=torch.from_numpy(np.load(CACHE/'dense_train.npy'))
    d=torch.from_numpy(np.load(CACHE/'dense_products.npy'))
    labels=gold_indices(catalog,train)
    lexical=np.load(CACHE/'lexical_train.npz')['tfidf_idx'][:,:60]
    dense=np.load(CACHE/'dense_retrieval_train.npz')['idx'][:,:60]
    negatives=np.concatenate([lexical,dense],axis=1)
    rng=np.random.default_rng(SEED)
    model=DualHead();optimizer=torch.optim.AdamW(model.parameters(),lr=4e-4,weight_decay=.02)
    baseline=evaluate(model,q,d,dev,labels);best=baseline;best_state=copy.deepcopy(model.state_dict());best_epoch=0
    history=[{'epoch':0,'dev_recall@10':baseline}]
    print('Adapter baseline',baseline,flush=True)
    start=time.time()
    for epoch in range(1,args.epochs+1):
        model.train();order=rng.permutation(fit);losses=[]
        for a in range(0,len(order),128):
            ids=order[a:a+128];gold=labels[ids]
            # Three negatives per query, sampled from top retrieval results and excluding its gold.
            hard=[]
            for row,g in zip(negatives[ids],gold):
                pool=row[row!=g];hard.extend(rng.choice(pool,3,replace=False))
            candidate_ids=np.concatenate([gold,np.array(hard)])
            qe=model.query(q[ids]);de=model.doc(d[candidate_ids])
            logits=qe@de.T/.06
            duplicate=torch.from_numpy((candidate_ids[None,:]==gold[:,None]))
            duplicate[torch.arange(len(ids)),torch.arange(len(ids))]=False
            logits=logits.masked_fill(duplicate,-1e4)
            loss=F.cross_entropy(logits,torch.arange(len(ids)))
            # Symmetric positive-pair objective adds a stable in-batch training signal.
            reverse=de[:len(ids)]@qe.T/.06
            loss=loss+.25*F.cross_entropy(reverse,torch.arange(len(ids)))
            optimizer.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step();losses.append(loss.item())
        score=evaluate(model,q,d,dev,labels)
        record={'epoch':epoch,'loss':float(np.mean(losses)),'dev_recall@10':score,'elapsed_s':round(time.time()-start)}
        history.append(record);print(record,flush=True)
        if score>best:
            best=score;best_epoch=epoch;best_state=copy.deepcopy(model.state_dict())
        if epoch-best_epoch>=4:break
    model.load_state_dict(best_state);model.eval()
    torch.save({'state_dict':best_state,'best_epoch':best_epoch,'seed':SEED,'fit_indices':fit.tolist()},CACHE/'adapter.pt')
    save_json(OUT/'adapter_history.json',{'baseline':baseline,'best_recall@10':best,'best_epoch':best_epoch,'history':history,
        'training_scope':'16000 fit products only; dev and audit excluded',
        'fine_tuning':'Trainable residual query/document heads; pretrained encoder frozen'})
    products=transform(model.doc,d);np.save(CACHE/'adapter_products.npy',products)
    for tag,queries in [('train',q),('test',torch.from_numpy(np.load(CACHE/'dense_test.npy')))]:
        transformed=transform(model.query,queries);np.save(CACHE/f'adapter_{tag}.npy',transformed)
        # Keep distinct caches from the frozen encoder retrieval.
        result=retrieve_dense(products,transformed,'adapter_'+tag)
        np.savez_compressed(CACHE/f'adapter_retrieval_{tag}.npz',**result)
        if tag=='test':submit(catalog,test,result['idx'][:,:10],OUT/'2025320605_finetuned.csv')

if __name__=='__main__':main()
