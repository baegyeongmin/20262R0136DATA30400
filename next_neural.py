"""Query-relative neural reranking with hard-negative listwise training."""
import argparse
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from common import *
from audit_improvements import independent_fusion


class Ranker(nn.Module):
    def __init__(self,width):
        super().__init__();self.network=nn.Sequential(nn.Linear(width*2,64),nn.LayerNorm(64),nn.ReLU(),nn.Dropout(.15),
            nn.Linear(64,32),nn.ReLU(),nn.Linear(32,1))
    def forward(self,x):return self.network(x).squeeze(-1)


def transform(x,mean,std):
    z=np.sign(x)*np.log1p(np.abs(x))
    global_z=np.clip((z-mean)/std,-8,8)
    local_z=np.clip((z-z.mean(1,keepdims=True))/np.maximum(z.std(1,keepdims=True),.03),-8,8)
    return torch.from_numpy(np.concatenate([global_z,local_z],axis=2).astype(np.float32))


def predict(model,x,candidates,indices,mean,std):
    model.eval();result=[]
    with torch.inference_mode():
        for a in range(0,len(indices),64):
            ix=indices[a:a+64];scores=model(transform(np.asarray(x[ix]),mean,std)).numpy()
            result.append(np.take_along_axis(candidates[ix],np.argsort(-scores,axis=1,kind='stable'),axis=1))
    return np.concatenate(result)


def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['dev','refit','predict'],default='dev');args=p.parse_args()
    seed_all();torch.set_num_threads(3);catalog,train,test=load_data();fit,dev,_=split_indices(train)
    x=np.load(CACHE/'features_next_train.npy',mmap_mode='r');candidates=np.load(CACHE/'expanded_candidates_train.npy')
    gold=gold_indices(catalog,train);labels=(candidates==gold[:,None]);fit=fit[labels[fit].any(1)]
    sample=np.asarray(x[fit[:128]]);z=np.sign(sample)*np.log1p(np.abs(sample));mean=z.mean((0,1));std=np.maximum(z.std((0,1)),.03);del z,sample
    model=Ranker(x.shape[-1]);optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.02)
    base=np.load(CACHE/'ranker_expanded_dev_predictions.npy');presence=np.load(CACHE/'consensus_presence_dev.npz')['idx']
    best=-1;best_epoch=0;history=[];rng=np.random.default_rng(SEED)
    if args.stage=='predict':
        ck=torch.load(CACHE/'ranker_next_neural_final.pt',map_location='cpu',weights_only=False);model.load_state_dict(ck['state_dict'])
        xt=np.load(CACHE/'features_next_test.npy',mmap_mode='r');ct=np.load(CACHE/'expanded_candidates_test.npy')
        pred=predict(model,xt,ct,np.arange(len(test)),ck['mean'],ck['std']);np.save(CACHE/'ranker_next_neural_final_test_predictions.npy',pred);return
    epochs=10
    if args.stage=='refit':
        choice=json.loads((OUT/'next_neural_dev_metrics.json').read_text());epochs=choice['best_epoch'];fit=np.flatnonzero(labels.any(1))
        ck=torch.load(CACHE/'ranker_next_neural.pt',map_location='cpu',weights_only=False);mean=ck['mean'];std=ck['std']
    for epoch in range(1,epochs+1):
        started=time.time();model.train();losses=[]
        for a in range(0,len(fit),64):
            if a==0:order=rng.permutation(fit)
            ix=order[a:a+64];scores=model(transform(np.asarray(x[ix]),mean,std));mask=torch.from_numpy(labels[ix])
            positive=scores[mask].unsqueeze(1);negative=scores.masked_fill(mask,-1e4).topk(32,dim=1).values
            loss=F.cross_entropy(torch.cat([positive,negative],dim=1),torch.zeros(len(ix),dtype=torch.long))
            optimizer.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step();losses.append(loss.item())
        print('Neural rank epoch',epoch,'loss',float(np.mean(losses)),'seconds',round(time.time()-started),flush=True)
        if args.stage=='refit':continue
        pred=predict(model,x,candidates,dev,mean,std);trials=[]
        for weight in [.25,.5,1.]:
            fused=independent_fusion([base,presence,pred],[1.,.25,weight],30)
            trials.append({'weight':weight,'recall@10':recall(fused,gold[dev])})
        choice=max(trials,key=lambda r:r['recall@10']);row={'epoch':epoch,'standalone':recall(pred,gold[dev]),'best_fusion':choice};history.append(row)
        print('NEXT NEURAL DEVELOPMENT',row,flush=True)
        if choice['recall@10']>best:
            best=choice['recall@10'];best_epoch=epoch
            torch.save({'state_dict':model.state_dict(),'mean':mean,'std':std,'epoch':epoch,'fit_indices':fit.tolist()},CACHE/'ranker_next_neural.pt')
            np.save(CACHE/'ranker_next_neural_dev_predictions.npy',pred)
        save_json(OUT/'next_neural_dev_metrics.json',{'best_fusion':best,'best_epoch':best_epoch,'history':history,'previous_holdout_used':False})
        if epoch-best_epoch>=3:break
    if args.stage=='refit':torch.save({'state_dict':model.state_dict(),'mean':mean,'std':std,'epoch':epochs,'fit_indices':fit.tolist()},CACHE/'ranker_next_neural_final.pt')


if __name__=='__main__':main()
