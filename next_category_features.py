"""Out-of-fold ridge-category and taxonomy features on existing 400 candidates."""
import argparse
import gc
import joblib
import numpy as np
from scipy import sparse
from scipy.special import softmax
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
from common import *
from reviewaware import transform
from crossfit_rank import CategoryPairScorer
from next_category import ridge

WIDTH=44


def hierarchy(classes):
    paths=[[part.strip() for part in str(c).split('>')] for c in classes]
    maps=[]
    for depth in [1,2,3]:
        labels=[' > '.join(p[:depth]) for p in paths];_,ids=np.unique(labels,return_inverse=True)
        maps.append(sparse.csr_matrix((np.ones(len(ids),np.float32),(np.arange(len(ids)),ids))))
    return maps


def fill(out,indices,query_scores,document_scores,candidates,maps,qt,dt):
    qp=softmax(query_scores/qt,axis=1);dp=softmax(document_scores/dt,axis=1)
    scorer=CategoryPairScorer(dp)
    parentq=[(m.T@qp.T).T for m in maps];parentd=[(m.T@dp.T).T for m in maps]
    dnorm=np.linalg.norm(document_scores,axis=1)
    for start in range(0,len(indices),64):
        ix=indices[start:start+64];local=np.arange(start,start+len(ix));cand=candidates[ix]
        out[ix,:,:19]=scorer(qp[local],cand)
        for j,(qi,li) in enumerate(zip(ix,local)):
            ids=candidates[qi];features=[]
            for pq,pd in zip(parentq,parentd):
                q=pq[li];d=pd[ids];dot=d@q
                features += [dot,dot/np.maximum(np.linalg.norm(d,axis=1)*np.linalg.norm(q),1e-12),
                    np.sqrt(d)@np.sqrt(q),q[d.argmax(1)],d[:,q.argmax()],(d.argmax(1)==q.argmax()).astype(np.float32)]
            q=query_scores[li];d=document_scores[ids];dot=d@q
            features += [dot,dot/np.maximum(dnorm[ids]*np.linalg.norm(q),1e-12),q[d.argmax(1)],d[:,q.argmax()],
                         d.max(1),np.full(len(ids),q.max(),np.float32),dnorm[ids]]
            out[qi,:,19:]=np.stack(features,axis=1)
        if (start+len(ix))%1024==0:print('Ridge category features',start+len(ix),'/',len(indices),flush=True)
    out.flush()


def main():
    p=argparse.ArgumentParser();p.add_argument('--tag',choices=['train','test'],default='train');a=p.parse_args()
    seed_all();catalog,train,test=load_data();fit,dev,audit=split_indices(train)
    state=joblib.load(CACHE/'rare.joblib');d=state['docs'];q=transform(state['vectorizer'].transform([query_text(r) for r in train]),state['idf'])
    labels=np.array([str(r['category_path']) for r in train]);classes=np.unique(labels);encoded=np.searchsorted(classes,labels)
    maps=hierarchy(classes);gold=gold_indices(catalog,train)
    rows=train if a.tag=='train' else test;candidates=np.load(CACHE/f'expanded_candidates_{a.tag}.npy')
    path=CACHE/f'next_category_features_{a.tag}.npy';progress=CACHE/f'next_category_features_{a.tag}.json'
    status=json.loads(progress.read_text()) if progress.exists() else {'folds':[],'full':False}
    out=np.lib.format.open_memmap(path,mode='r+' if path.exists() else 'w+',dtype=np.float32,shape=(len(rows),400,WIDTH))
    config=json.loads((OUT/'next_category_dev_metrics.json').read_text());qt=config['query_calibration']['temperature'];dt=config['product_calibration']['temperature']
    with threadpool_limits(limits=3):
        if a.tag=='train':
            folds=StratifiedKFold(n_splits=4,shuffle=True,random_state=SEED);manifest=[]
            for fold,(aa,bb) in enumerate(folds.split(fit,labels[fit])):
                training,validation=fit[aa],fit[bb]
                manifest.append({'fold':fold,'training_indices':training.tolist(),'feature_indices':validation.tolist()})
                if fold in status['folds']:continue
                print('Next category cross-fit',fold,flush=True)
                y=np.eye(len(classes),dtype=np.float32)[encoded[training]]
                qc=ridge(q[training],y);qs=q[validation]@qc;del qc;gc.collect()
                dc=ridge(d[gold[training]],y);ds=d@dc;del dc;gc.collect()
                print('OOF category accuracy',fold,float(np.mean(qs.argmax(1)==encoded[validation])),float(np.mean(ds[gold[validation]].argmax(1)==encoded[validation])),flush=True)
                fill(out,validation,qs,ds,candidates,maps,qt,dt)
                status['folds'].append(fold);save_json(progress,status);del qs,ds;gc.collect()
            save_json(OUT/'next_category_fold_manifest.json',{'folds':manifest,'development_and_previous_holdout_excluded':True})
        if not status['full']:
            indices=np.r_[dev,audit] if a.tag=='train' else np.arange(len(test))
            query=q[indices] if a.tag=='train' else transform(state['vectorizer'].transform([query_text(r) for r in test]),state['idf'])
            qc=np.load(CACHE/'next_category_querycoef.npy',mmap_mode='r')[:,:len(classes)]
            dc=np.load(CACHE/'next_category_doccoef.npy',mmap_mode='r')
            fill(out,indices,query@qc,d@dc,candidates,maps,qt,dt)
            status['full']=True;save_json(progress,status)
    print('NEXT CATEGORY FEATURES COMPLETE',a.tag,flush=True)


if __name__=='__main__':main()
