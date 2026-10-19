"""Version 2: learn rare-term, review-consensus and sparse-category evidence locally.

Never log source text. Model selection uses the original development split only.
The previously inspected audit is not a fresh holdout and is not used for selection.
"""
import argparse
import gc
import time
import joblib
import lightgbm as lgb
import numpy as np
from scipy import sparse
from scipy.special import softmax
from sklearn.naive_bayes import ComplementNB
from sklearn.preprocessing import normalize
from common import *
from reviewaware import transform
from rerank import SparsePairScorer, sample_training, recall_metric, evaluate, K
from rare import fused
from verify_submission import verify


def category_features(catalog, train, test, state):
    """Separate text classifiers; train only on 16k fitting pairs, never dev/audit."""
    target = CACHE/'v2_category_products.npy'
    if target.exists() and (CACHE/'v2_category_test.npy').exists():
        return
    fit, _, _ = split_indices(train)
    labels = np.array([str(r['category_path']) for r in train])
    vec, idf = state['vectorizer'], state['idf']
    q = transform(vec.transform([query_text(r) for r in train]), idf)
    d = state['docs']
    gold = gold_indices(catalog, train)
    qm = ComplementNB(alpha=.3).fit(q[fit], labels[fit])
    dm = ComplementNB(alpha=.3).fit(d[gold[fit]], labels[fit])
    assert np.array_equal(qm.classes_, dm.classes_)
    joblib.dump((qm, dm), CACHE/'v2_category_models.joblib')
    for tag, model, matrix in [('products', dm, d), ('train', qm, q),
            ('test', qm, transform(vec.transform([query_text(r) for r in test]), idf))]:
        # Temperature prevents near-one-hot probabilities from hiding alternatives.
        result = []
        for a in range(0, matrix.shape[0], 512):
            logp = model.predict_log_proba(matrix[a:a+512])
            result.append(softmax(logp/2, axis=1).astype(np.float32))
        np.save(CACHE/f'v2_category_{tag}.npy', np.concatenate(result))
    print('Sparse category models fitted on', len(fit), 'queries; classes',len(qm.classes_),flush=True)


def extra_features(catalog, rows, tag, state, prefix='v2_extra', candidates_override=None):
    path = CACHE/f'{prefix}_{tag}.npy'
    progress = CACHE/f'{prefix}_{tag}_progress.json'
    done = json.loads(progress.read_text())['completed'] if progress.exists() else 0
    if done == len(rows): return np.load(path, mmap_mode='r')
    candidates = np.load(CACHE/f'candidates_adapter_{tag}.npy') if candidates_override is None else candidates_override
    assert candidates.shape==(len(rows),K)
    vec, idf = state['vectorizer'], state['idf']
    titles = vec.transform([r['title']+' '+r['store'] for r in catalog])
    docs = vec.transform([product_text(r) for r in catalog])
    title_tf = transform(titles, idf)
    # Matching probability weighted by review-domain rarity, with less length penalty.
    from lexical import bm25_matrix
    bm = bm25_matrix(docs)
    bt = bm25_matrix(titles,b=.3)
    binary_titles = titles.copy(); binary_titles.data[:] = 1
    title_idf = binary_titles.multiply(idf).tocsr()
    title_denom = np.asarray(title_idf.sum(1)).ravel()
    numeric = np.array([any(c.isdigit() for c in word) for word in vec.get_feature_names_out()],np.float32)
    numeric_titles = binary_titles.multiply(numeric*idf).tocsr()
    numeric_denom = np.asarray(numeric_titles.sum(1)).ravel()
    scorer = SparsePairScorer(len(idf))
    cq = np.load(CACHE/f'v2_category_{tag}.npy',mmap_mode='r')
    cd = np.load(CACHE/'v2_category_products.npy',mmap_mode='r')
    dcat = cd.argmax(1)
    names = []
    for key in ['rare_cosine','rare_title','rare_bm25','rare_title_bm25']:
        names += [key+'_'+s for s in ['full','relative','mean','max','min','std','second_best','consensus']]
    names += ['title_idf_coverage','numeric_idf_coverage','numeric_unmatched_idf',
        'shared_title_reviews_mean','shared_title_reviews_min','rare_consensus_cosine',
        'sparse_category_dot','sparse_category_cosine','sparse_query_category_support',
        'sparse_product_category_support','sparse_category_agreement']
    save_json(CACHE/'v2_extra_names.json',names)
    out = np.lib.format.open_memmap(path, mode='r+' if done else 'w+',dtype=np.float32,
                                    shape=(len(rows),K,len(names)))
    start=time.time()
    for a in range(done,len(rows),64):
        batch=rows[a:a+64]
        raw=vec.transform([rv['text'] for row in batch for rv in row['reviews']])
        full=vec.transform([query_text(row) for row in batch])
        rb=raw.copy(); rb.data=1+np.log(rb.data)
        fb=full.copy(); fb.data=1+np.log(fb.data)
        rt,ft=transform(raw,idf),transform(full,idf)
        rbin=raw.copy();rbin.data[:]=1
        fbin=full.copy();fbin.data[:]=1
        for j in range(len(batch)):
            qi=a+j; ids=candidates[qi]; fs=[]
            for matrix,q,qfull in [(state['docs'],rt,ft),(title_tf,rt,ft),(bm,rb,fb),(bt,rb,fb)]:
                ds=matrix[ids]
                scores=scorer(q[j*5:j*5+5],ds)
                whole=scorer(qfull[j],ds).ravel()
                sorted_scores=np.sort(scores,axis=0)
                fs += [whole,whole/max(whole.max(),1e-8),scores.mean(0),scores.max(0),
                       scores.min(0),scores.std(0),sorted_scores[-2],
                       (scores>=.5*np.maximum(scores.max(1,keepdims=True),1e-8)).mean(0)]
            covered=scorer(fbin[j],title_idf[ids]).ravel()
            num=scorer(fbin[j],numeric_titles[ids]).ravel()
            shared=scorer(rbin[j*5:j*5+5],title_idf[ids])
            # Give terms mentioned in multiple independent reviews more weight.
            consensus=sparse.csr_matrix(rbin[j*5:j*5+5].sum(0))
            consensus.data=consensus.data**1.5
            con=scorer(transform(consensus,idf),state['docs'][ids]).ravel()
            qcat=int(cq[qi].argmax()); dot=np.asarray(cd[ids])@cq[qi]
            denom=np.linalg.norm(cd[ids],axis=1)*np.linalg.norm(cq[qi])
            fs += [covered/np.maximum(title_denom[ids],1e-8),num/np.maximum(numeric_denom[ids],1e-8),
                   numeric_denom[ids]-num,shared.mean(0)/np.maximum(title_denom[ids],1e-8),
                   shared.min(0)/np.maximum(title_denom[ids],1e-8),con,dot,
                   dot/np.maximum(denom,1e-8),cq[qi,dcat[ids]],cd[ids,qcat],(dcat[ids]==qcat).astype(np.float32)]
            out[qi]=np.stack(fs,axis=1)
        completed=a+len(batch)
        if completed%512==0 or completed==len(rows):
            out.flush();save_json(progress,{'completed':completed,'total':len(rows),'features':len(names)})
            print('v2 features',tag,completed,'/',len(rows),'seconds',round(time.time()-start),flush=True)
    return out


def combine(tag):
    path=CACHE/f'features_v2_{tag}.npy'
    base=np.load(CACHE/f'features_adapter_{tag}.npy',mmap_mode='r')
    extra=np.load(CACHE/f'v2_extra_{tag}.npy',mmap_mode='r')
    assert json.loads((CACHE/f'v2_extra_{tag}_progress.json').read_text())['completed']==len(base)
    # The five sparse category stacking features failed development validation.
    # Keep their cached ablation available, but exclude them from the selected model.
    extra_width=extra.shape[2]-5
    out=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,
        shape=base.shape[:2]+(base.shape[2]+extra_width,))
    for a in range(0,len(base),128):out[a:a+128]=np.concatenate([base[a:a+128],extra[a:a+128,:,:extra_width]],axis=2)
    out.flush();return out


def train_dev():
    seed_all();catalog,train,test=load_data();fit,dev,_=split_indices(train)
    state=joblib.load(CACHE/'rare.joblib')
    category_features(catalog,train,test,state)
    extra_features(catalog,train,'train',state)
    del state,test;gc.collect()
    x=combine('train');cand=np.load(CACHE/'candidates_adapter_train.npy')
    labels=gold_indices(catalog,train);y=(cand==labels[:,None]).astype(np.int32)
    fit=fit[y[fit].sum(1)>0]
    tx,ty,groups=sample_training(x,y,fit)
    vx=np.asarray(x[dev]).reshape(-1,x.shape[-1]);vy=y[dev].ravel()
    rare=np.load(CACHE/'rare_dev.npz')['idx']
    trials=[];best=None
    for leaves in [23,47]:
        model=lgb.LGBMRanker(objective='lambdarank',metric='None',n_estimators=500,
            learning_rate=.035,num_leaves=leaves,min_child_samples=100,
            colsample_bytree=.9,reg_lambda=8.,n_jobs=3,random_state=SEED,
            lambdarank_truncation_level=15,verbosity=-1,deterministic=True,force_col_wise=True)
        model.fit(tx,ty,group=groups,eval_set=[(vx,vy)],eval_group=[[K]*len(dev)],
            eval_metric=recall_metric,callbacks=[lgb.early_stopping(50,first_metric_only=True),lgb.log_evaluation(25)])
        metrics,pred=evaluate(model,x,cand,labels,dev)
        for offset in [15,30,60]:
            for weight in [0,.15,.3,.5,.75]:
                p=fused(pred,rare,weight,offset)
                trial={'leaves':leaves,'iterations':model.best_iteration_,'weight':weight,'offset':offset,
                       'recall@10':recall(p,labels[dev]),'ranker_recall@10':metrics['recall@10']}
                trials.append(trial)
                if best is None or trial['recall@10']>best['recall@10']:
                    best=trial.copy();joblib.dump(model,CACHE/'ranker_v2.joblib')
                    np.save(CACHE/'ranker_v2_dev_predictions.npy',pred)
        print('v2 development',leaves,metrics,'best fusion',best,flush=True)
    record={'best':best,'trials':trials,'baseline_dev_recall@10':.583,
            'baseline_public_score':.58747,'public_score_source':'user reported 2026-10-19',
            'selection_split':'original 2000 development queries only',
            'audit_used_for_selection':False,'encoder_finetuned':False,
            'excluded_features':'Five sparse category features rejected after development-only ablation'}
    save_json(OUT/'v2_dev_metrics.json',record)
    importance=model.feature_importances_.tolist()
    save_json(OUT/'v2_last_model_importance.json',importance)
    print('V2 SELECTION',best,flush=True)


def finish():
    """Freeze the dev choice, check old holdout once, refit ranker and generate v2 CSV."""
    seed_all();selection=json.loads((OUT/'v2_dev_metrics.json').read_text())
    ensemble_path=OUT/'ensemble_dev_metrics.json'
    ensemble_improved=(ensemble_path.exists() and json.loads(ensemble_path.read_text())['best']['recall@10']>.583)
    assert selection['best']['recall@10']>selection['baseline_dev_recall@10'] or ensemble_improved,'No measured improvement'
    if ensemble_improved:
        ensemble_selection=json.loads(ensemble_path.read_text())
        ensemble_frozen=OUT/'ensemble_selection.json'
        if ensemble_frozen.exists():assert json.loads(ensemble_frozen.read_text())==ensemble_selection
        else:save_json(ensemble_frozen,ensemble_selection)
    chosen=selection['best'];model=joblib.load(CACHE/'ranker_v2.joblib')
    selection['model_sha256']=hashlib.sha256((CACHE/'ranker_v2.joblib').read_bytes()).hexdigest()
    frozen=OUT/'v2_selection.json'
    if frozen.exists():assert json.loads(frozen.read_text())==selection,'Do not change a frozen, evaluated selection'
    else:save_json(frozen,selection)
    catalog,train,test=load_data();_,dev,audit=split_indices(train)
    labels=gold_indices(catalog,train)
    x=np.load(CACHE/'features_v2_train.npy',mmap_mode='r');cand=np.load(CACHE/'candidates_adapter_train.npy')
    if not (OUT/'v2_audit.json').exists():
        _,pred=evaluate(model,x,cand,labels,audit)
        rare=np.load(CACHE/'rare_audit.npz')['idx']
        pred=fused(pred,rare,chosen['weight'],chosen['offset'])
        old=np.load(CACHE/'final_audit_predictions.npy')
        before=np.any(old==labels[audit,None],axis=1);after=np.any(pred==labels[audit,None],axis=1)
        result={'recall@10':float(after.mean()),'baseline_recall@10':float(before.mean()),
                'gained':int((after&~before).sum()),'lost':int((before&~after).sum()),
                'status':'Previously inspected v1 holdout; not a new untouched audit. Not used for v2 selection.'}
        save_json(OUT/'v2_audit.json',result);print('V2 PREVIOUS HOLDOUT',result,flush=True)
    params=model.get_params();params['n_estimators']=chosen['iterations']
    final=lgb.LGBMRanker(**params)
    y=(cand==labels[:,None]).astype(np.int32);fit=np.flatnonzero(y.sum(1)>0)
    tx,ty,groups=sample_training(x,y,fit);final.fit(tx,ty,group=groups)
    del tx,ty,x,y,cand;gc.collect()
    joblib.dump(final,CACHE/'ranker_v2_final.joblib')
    state=joblib.load(CACHE/'rare.joblib');extra_features(catalog,test,'test',state)
    del state;gc.collect()
    xt=combine('test');ct=np.load(CACHE/'candidates_adapter_test.npy');chunks=[]
    for a in range(0,len(test),128):
        score=final.booster_.predict(np.asarray(xt[a:a+128]).reshape(-1,xt.shape[-1]),num_threads=3).reshape(-1,K)
        chunks.append(np.take_along_axis(ct[a:a+128],np.argsort(-score,axis=1,kind='stable'),axis=1))
    pred=np.concatenate(chunks);np.save(CACHE/'ranker_v2_final_test_predictions.npy',pred)
    rare=np.load(CACHE/'rare_test.npz')['idx']
    final_pred=fused(pred,rare,chosen['weight'],chosen['offset'])
    destination=OUT/'v2'/'2025320605_final.csv';destination.parent.mkdir(exist_ok=True)
    submit(catalog,test,final_pred,destination);verify(destination,OUT/'v2_verification.json')
    save_json(OUT/'v2_delivery.json',{'file':str(destination),'sha256':hashlib.sha256(destination.read_bytes()).hexdigest(),
        'rows':len(test),'selection':chosen,'official_kaggle_score':None,
        'v1_public_score':.58747,'privacy':'No external LLM calls; no source review text in logs.'})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['dev','finish'],default='dev')
    args=p.parse_args();train_dev() if args.stage=='dev' else finish()
