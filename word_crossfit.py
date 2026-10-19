"""Generate honest training-time word-encoder candidates and per-review features."""
import gc
import time
import joblib
import numpy as np
import torch
from torch.nn import functional as F
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
from common import *
from reviewaware import transform
from learned_words import WordEncoder,encode,retrieve


def main():
    seed_all();torch.set_num_threads(3);catalog,train,test=load_data();fit,_,_=split_indices(train)
    gold=gold_indices(catalog,train);labels=np.array([str(r['category_path']) for r in train])
    state=joblib.load(CACHE/'rare.joblib');d=state['docs']
    q=transform(state['vectorizer'].transform([query_text(r) for r in train]),state['idf'])
    qr=transform(state['vectorizer'].transform([rv['text'] for r in train for rv in r['reviews']]),state['idf'])
    selected=json.loads((OUT/'learned_words_dev_metrics.json').read_text())
    epochs=selected['best_epoch'];assert epochs>0
    status_path=CACHE/'word_crossfit_progress.json'
    status=json.loads(status_path.read_text()) if status_path.exists() else {'folds':[],'full_reviews':False,'epochs':epochs}
    assert status['epochs']==epochs
    qpath=CACHE/'words_oof_train.npy';rpath=CACHE/'words_oof_review_train.npy';ipath=CACHE/'words_oof_train_predictions.npy'
    if not qpath.exists():np.save(qpath,np.load(CACHE/'learned_words_train.npy'))
    if not ipath.exists():np.save(ipath,np.load(CACHE/'learned_words_train_predictions.npy'))
    qo=np.load(qpath,mmap_mode='r+');io=np.load(ipath,mmap_mode='r+')
    ro=np.lib.format.open_memmap(rpath,mode='r+' if rpath.exists() else 'w+',dtype=np.float32,shape=(len(train),5,256))
    if not status['full_reviews']:
        model=WordEncoder(np.load(CACHE/'learned_words_initial.npy'))
        model.load_state_dict(torch.load(CACHE/'learned_words.pt',map_location='cpu',weights_only=False)['state_dict'])
        ro[:]=encode(model,qr,'query').reshape(-1,5,256);ro.flush()
        tr=transform(state['vectorizer'].transform([rv['text'] for r in test for rv in r['reviews']]),state['idf'])
        np.save(CACHE/'words_review_test.npy',encode(model,tr,'query').reshape(-1,5,256));del tr,model;gc.collect()
        status['full_reviews']=True;save_json(status_path,status)
    pool=np.concatenate([np.load(CACHE/'lexical_train.npz')['tfidf_idx'][:,:60],
                         np.load(CACHE/'adapter_retrieval_train.npz')['idx'][:,:60]],axis=1)
    folds=StratifiedKFold(n_splits=4,shuffle=True,random_state=SEED)
    fold_ids=np.full(len(train),-1,np.int32)
    for fold,(a,b) in enumerate(folds.split(fit,labels[fit])):
        training,validation=fit[a],fit[b];fold_ids[validation]=fold
        if fold in status['folds']:continue
        seed_all();torch.set_num_threads(3);started=time.time()
        print('Word cross-fit starts',fold,'training',len(training),'held out',len(validation),flush=True)
        paired=normalize(d[gold[training]]+q[training],norm='l2').tocsr()
        with threadpool_limits(limits=3):
            svd=TruncatedSVD(n_components=256,n_iter=5,random_state=SEED)
            svd.fit(sparse.vstack([d,paired],format='csr'))
        model=WordEncoder(svd.components_.T.copy().astype(np.float32));del svd,paired;gc.collect()
        wo=torch.optim.SparseAdam(model.words.parameters(),lr=.001)
        ho=torch.optim.AdamW(list(model.qhead.parameters())+list(model.dhead.parameters()),lr=.001,weight_decay=.01)
        rng=np.random.default_rng(SEED)
        for epoch in range(epochs):
            model.train();order=rng.permutation(training)
            for start in range(0,len(order),64):
                ids=order[start:start+64];g=gold[ids];neg=[]
                for row,positive in zip(pool[ids],g):neg.extend(rng.choice(row[row!=positive],3,replace=False))
                docs=np.concatenate([g,np.array(neg)])
                qe=model(q[ids],'query');de=model(d[docs],'doc');scores=qe@de.T/.05
                duplicate=torch.from_numpy(docs[None,:]==g[:,None]);duplicate[torch.arange(len(g)),torch.arange(len(g))]=False
                scores=scores.masked_fill(duplicate,-1e4)
                loss=F.cross_entropy(scores,torch.arange(len(g)))+.25*F.cross_entropy(de[:len(g)]@qe.T/.05,torch.arange(len(g)))
                wo.zero_grad();ho.zero_grad();loss.backward();ho.step();wo.step()
        de=encode(model,d,'doc');qe=encode(model,q[validation],'query')
        np.save(CACHE/f'words_fold_{fold}_products.npy',de)
        qo[validation]=qe;io[validation]=retrieve(de,qe)
        rows=(validation[:,None]*5+np.arange(5)).ravel()
        ro[validation]=encode(model,qr[rows],'query').reshape(-1,5,256)
        qo.flush();io.flush();ro.flush();status['folds'].append(fold);save_json(status_path,status)
        print('Word cross-fit complete',fold,'seconds',round(time.time()-started),flush=True)
        del model,wo,ho,de,qe;gc.collect()
    np.save(CACHE/'words_fold_ids.npy',fold_ids)
    save_json(OUT/'word_crossfit_manifest.json',{'epochs':epochs,'seed':SEED,'folds':4,
        'training_rows':len(fit),'initializer_and_optimizer_exclude_each_feature_query_and_its_paired_product_label':True,
        'all_catalog_metadata_is_unlabelled_and_available':True})


if __name__=='__main__':main()
