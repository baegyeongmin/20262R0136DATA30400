"""Phrase-aware neural ranking with cosine scheduling and moving-average weights."""
import argparse
import copy
import gc
import time
import numpy as np
import torch
from torch.nn import functional as F
from common import *
from context_features import Features
from next_neural import Ranker,transform,predict
from audit_improvements import independent_fusion


def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['dev','refit','predict'],default='dev');a=p.parse_args()
    seed_all();torch.set_num_threads(3);catalog,train,test=load_data(include_test=a.stage=='predict');fit,dev,_=split_indices(train)
    x=Features('train',relative=False);cand=np.load(CACHE/'expanded_candidates_train.npy');gold=gold_indices(catalog,train)
    labels=cand==gold[:,None];fit=fit[labels[fit].any(1)]
    test_count=len(test);del catalog,train,test;gc.collect()
    values=x[fit[:128]];z=np.sign(values)*np.log1p(np.abs(values));mean=z.mean((0,1));std=np.maximum(z.std((0,1)),.03);del values,z
    model=Ranker(x.shape[-1]);ema=copy.deepcopy(model)
    for parameter in ema.parameters():parameter.requires_grad_(False)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.03)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=12,eta_min=.00005)
    if a.stage=='predict':
        ck=torch.load(CACHE/'ranker_refined_neural_final.pt',map_location='cpu',weights_only=False);model.load_state_dict(ck['state_dict'])
        xt=Features('test',relative=False);ct=np.load(CACHE/'expanded_candidates_test.npy')
        np.save(CACHE/'ranker_refined_neural_final_test_predictions.npy',predict(model,xt,ct,np.arange(test_count),ck['mean'],ck['std']));return
    epochs=12;chosen_variant=None
    if a.stage=='refit':
        selected=json.loads((OUT/'refined_neural_dev_metrics.json').read_text())['best'];epochs=selected['epoch'];chosen_variant=selected['variant']
        ck=torch.load(CACHE/'ranker_refined_neural.pt',map_location='cpu',weights_only=False);mean=ck['mean'];std=ck['std']
        fit=np.flatnonzero(labels.any(1))
    old=np.load(CACHE/'ranker_expanded_dev_predictions.npy');presence=np.load(CACHE/'consensus_presence_dev.npz')['idx']
    best=None;history=[];rng=np.random.default_rng(SEED)
    for epoch in range(1,epochs+1):
        started=time.time();model.train();losses=[];order=rng.permutation(fit)
        for offset in range(0,len(order),64):
            ix=order[offset:offset+64];scores=model(transform(x[ix],mean,std));mask=torch.from_numpy(labels[ix])
            positive=scores[mask].unsqueeze(1);neg=scores.masked_fill(mask,-1e4).topk(32,dim=1).values
            loss=.5*F.cross_entropy(torch.cat([positive,neg],dim=1),torch.zeros(len(ix),dtype=torch.long))
            loss+=.5*F.cross_entropy(scores,torch.from_numpy(labels[ix].argmax(1)))
            optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step()
            with torch.no_grad():
                for e,m in zip(ema.parameters(),model.parameters()):e.mul_(.995).add_(m,alpha=.005)
            losses.append(loss.item())
        schedule.step();print('Refined neural trained',epoch,'loss',float(np.mean(losses)),'seconds',round(time.time()-started),flush=True)
        if a.stage=='refit':continue
        for variant,network in [('raw',model),('ema',ema)]:
            pred=predict(network,x,cand,dev,mean,std);standalone=recall(pred,gold[dev]);fusion=[]
            for w in [.5,1.]:
                fused=independent_fusion([old,presence,pred],[1.,.25,w],30)
                fusion.append({'weight':w,'recall@10':recall(fused,gold[dev])})
            value=max([standalone]+[r['recall@10'] for r in fusion]);row={'epoch':epoch,'variant':variant,'standalone':standalone,'fusion':fusion,'selection_score':value}
            history.append(row);print('REFINED NEURAL DEVELOPMENT',row,flush=True)
            if best is None or value>best['selection_score']:
                best=row;np.save(CACHE/'ranker_refined_neural_dev_predictions.npy',pred)
                torch.save({'state_dict':network.state_dict(),'mean':mean,'std':std,'epoch':epoch,'variant':variant,'fit_indices':fit.tolist()},CACHE/'ranker_refined_neural.pt')
        save_json(OUT/'refined_neural_dev_metrics.json',{'best':best,'history':history,'previous_holdout_used':False,'features':x.shape[-1]})
        if epoch>=6 and epoch-best['epoch']>=4:break
    if a.stage=='refit':
        network=ema if chosen_variant=='ema' else model
        torch.save({'state_dict':network.state_dict(),'mean':mean,'std':std,'epoch':epochs,'variant':chosen_variant,'fit_indices':fit.tolist()},CACHE/'ranker_refined_neural_final.pt')
        print('Refined neural refit complete',epochs,chosen_variant,flush=True)


if __name__=='__main__':main()
