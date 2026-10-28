"""OOF augmented-word and token-level title matching features, entirely local."""
import argparse
import gc
import hashlib
import joblib
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
from common import *
from reviewaware import transform
from learned_words import encode
from next_words import Encoder,initial_vectors,train_model

WIDTH=23


def packed_titles(matrix,limit=20):
    ids=np.full((matrix.shape[0],limit),matrix.shape[1],np.int32);weight=np.zeros(ids.shape,np.float32)
    for j in range(matrix.shape[0]):
        a,b=matrix.indptr[j:j+2];order=np.argsort(-matrix.data[a:b],kind='stable')[:limit]
        ids[j,:len(order)]=matrix.indices[a:b][order];weight[j,:len(order)]=matrix.data[a:b][order]
    return ids,weight


def fill(out,indices,model,q,review_counts,d,title,ids,weights,idf,candidates):
    model.eval();docs=encode(model,d,'doc');titles=encode(model,title,'doc');queries=encode(model,q[indices],'query')
    review_rows=(indices[:,None]*5+np.arange(5)).ravel()
    reviews=encode(model,transform(review_counts[review_rows],idf),'query').reshape(-1,5,docs.shape[1])
    with torch.inference_mode():
        word=model.words.weight
        qw=F.normalize(word+model.qhead(word),dim=1).numpy().copy()
        dw=F.normalize(word+model.dhead(word),dim=1).numpy().copy()
        qgate=np.exp(model.qgate.weight.numpy().ravel().clip(-2,2));dgate=np.r_[np.exp(model.dgate.weight.numpy().ravel().clip(-2,2)),0.]
    dw=np.vstack([dw,np.zeros((1,dw.shape[1]),np.float32)])
    for j,qi in enumerate(indices):
        cand=candidates[qi];score=docs[cand]@queries[j];rs=docs[cand]@reviews[j].T;ts=titles[cand]@reviews[j].T
        fs=[score,score/max(score.max(),1e-8),score-score.mean(),rs.mean(1),rs.max(1),rs.min(1),rs.std(1),np.sort(rs,axis=1)[:,-2],
            (rs>=.5*np.maximum(rs.max(0,keepdims=True),1e-8)).mean(1),(rs>.2).mean(1),(rs>.4).mean(1),
            titles[cand]@queries[j],ts.mean(1),ts.max(1),ts.min(1)]
        a,b=q.indptr[qi:qi+2];qids=q.indices[a:b];qweights=q.data[a:b]*qgate[qids]
        order=np.argsort(-qweights,kind='stable')[:32];qids=qids[order];qweights=qweights[order]
        tids=ids[cand];tw=weights[cand]*dgate[tids];unique,inverse=np.unique(tids,return_inverse=True)
        if len(qids):
            sim=(qw[qids]@dw[unique].T)[:,inverse].reshape(len(qids),len(cand),tids.shape[1])
            sim=np.maximum(sim,0);qm=sim.max(2);dm=sim.max(0)
            qsum=max(qweights.sum(),1e-8);dsum=np.maximum(tw.sum(1),1e-8);valid=(tw>0)
            fs += [(qm*qweights[:,None]).sum(0)/qsum,qm.mean(0),qm.max(0),(dm*tw).sum(1)/dsum,
                (dm*valid).sum(1)/np.maximum(valid.sum(1),1),((dm>.6)*tw).sum(1)/dsum,
                ((qm>.6)*qweights[:,None]).sum(0)/qsum,((dm>.9)*tw).sum(1)/dsum]
        else:fs += [np.zeros(len(cand),np.float32)]*8
        out[qi]=np.stack(fs,axis=1)
        if (j+1)%512==0 or j+1==len(indices):
            out.flush();print('Next word features',j+1,'/',len(indices),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--tag',choices=['train','test'],default='train');a=p.parse_args()
    seed_all();torch.set_num_threads(3);catalog,train,test=load_data();fit,dev,audit=split_indices(train);gold=gold_indices(catalog,train)
    state=joblib.load(CACHE/'rare.joblib');vec=state['vectorizer'];idf=state['idf'];d=state['docs']
    rows=train if a.tag=='train' else test
    q=transform(vec.transform([query_text(r) for r in rows]),idf)
    reviews=vec.transform([rv['text'] for row in rows for rv in row['reviews']])
    title=transform(vec.transform([r['title']+' '+r['store'] for r in catalog]),idf);ids,weights=packed_titles(title)
    candidates=np.load(CACHE/f'expanded_candidates_{a.tag}.npy')
    path=CACHE/f'next_word_features_{a.tag}.npy';progress=CACHE/f'next_word_features_{a.tag}.json'
    checkpoint=torch.load(CACHE/'next_words.pt',map_location='cpu',weights_only=False);epochs=checkpoint['epoch']
    digest=hashlib.sha256((CACHE/'next_words.pt').read_bytes()).hexdigest()
    status=json.loads(progress.read_text()) if progress.exists() else {'folds':[],'full':False,'epochs':epochs,'model_sha256':digest}
    assert status['epochs']==epochs and status['model_sha256']==digest
    out=np.lib.format.open_memmap(path,mode='r+' if path.exists() else 'w+',dtype=np.float32,shape=(len(rows),400,WIDTH))
    with threadpool_limits(limits=3):
        if a.tag=='train':
            labels=np.array([str(r['category_path']) for r in train]);folds=StratifiedKFold(n_splits=4,shuffle=True,random_state=SEED);manifest=[]
            pool=candidates[:,:100]
            for fold,(aa,bb) in enumerate(folds.split(fit,labels[fit])):
                training,validation=fit[aa],fit[bb];manifest.append({'fold':fold,'training_indices':training.tolist(),'feature_indices':validation.tolist()})
                if fold in status['folds']:continue
                seed_all();torch.set_num_threads(3);print('Next word cross-fit',fold,flush=True)
                initial=initial_vectors(d,q,gold,training,512,CACHE/f'next_words_initial_fold{fold}.npy');model=Encoder(initial)
                saved=CACHE/f'next_words_fold{fold}.pt'
                if saved.exists():
                    ck=torch.load(saved,map_location='cpu',weights_only=False);assert ck['fit_indices']==training.tolist();model.load_state_dict(ck['state_dict'])
                else:
                    train_model(model,q,reviews,d,title,gold,training,pool,idf,epochs,lambda *args:False)
                    torch.save({'state_dict':model.state_dict(),'fit_indices':training.tolist(),'epoch':epochs},saved)
                gc.collect();fill(out,validation,model,q,reviews,d,title,ids,weights,idf,candidates)
                status['folds'].append(fold);save_json(progress,status);del model,initial;gc.collect()
            save_json(OUT/'next_word_fold_manifest.json',{'folds':manifest,'epoch':epochs,'development_and_previous_holdout_excluded':True})
        if not status['full']:
            model=Encoder(np.load(CACHE/'next_words_initial.npy'));model.load_state_dict(checkpoint['state_dict'])
            indices=np.r_[dev,audit] if a.tag=='train' else np.arange(len(test))
            fill(out,indices,model,q,reviews,d,title,ids,weights,idf,candidates)
            status['full']=True;save_json(progress,status)
    print('NEXT WORD FEATURES COMPLETE',a.tag,flush=True)


if __name__=='__main__':main()
