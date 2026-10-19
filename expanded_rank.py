"""Rank 400 candidates with out-of-fold semantic and category evidence.

Preserves all 200 original candidates and adds 200 from independent learned-word,
rare-word and review-presence retrieval. No correct product is inserted by label.
"""
import argparse
import gc
import time
from itertools import islice
import joblib
import lightgbm as lgb
import numpy as np
from threadpoolctl import threadpool_limits
from common import *
from rerank import features,sample_training
from improve import extra_features
from crossfit_rank import build_train_features,CategoryPairScorer

WIDTH=400


def sources(tag):
    words=np.load(CACHE/('words_oof_train_predictions.npy' if tag=='train' else 'learned_words_test_predictions.npy'))
    rare=np.load(CACHE/f'rare_{tag}.npz')['idx']
    presence=np.load(CACHE/f'consensus_presence_{tag}.npz')['idx']
    return {'words':words,'rare':rare,'presence':presence}


def candidates(tag):
    path=CACHE/f'expanded_candidates_{tag}.npy'
    if path.exists():return np.load(path)
    original=np.load(CACHE/f'candidates_adapter_{tag}.npy');retrievers=sources(tag)
    out=np.empty((len(original),WIDTH),np.int32);out[:,:200]=original
    for j,row in enumerate(original):
        seen=set(row.tolist());scores={};mandatory=set()
        for key,arr in retrievers.items():
            weight=1. if key=='words' else .5
            mandatory.update(int(idx) for idx in arr[j,:50] if idx not in seen)
            for rank,idx in enumerate(arr[j]):
                idx=int(idx)
                if idx not in seen:scores[idx]=scores.get(idx,0)+weight/(31+rank)
        order=sorted(scores,key=lambda idx:(idx not in mandatory,-scores[idx],idx))
        if len(order)<200:order += list(islice((i for i in range(50000) if i not in seen and i not in scores),200-len(order)))
        out[j,200:]=order[:200]
        assert len(set(out[j].tolist()))==WIDTH
    np.save(path,out);np.save(CACHE/f'candidates_expansion_tail_{tag}.npy',out[:,200:]);return out


def build_features(tag):
    result_path=CACHE/f'features_expanded_{tag}.npy';progress_path=CACHE/f'features_expanded_{tag}_progress.json'
    done=json.loads(progress_path.read_text())['completed'] if progress_path.exists() else 0
    catalog,train,test=load_data();rows=train if tag=='train' else test
    if done==len(rows):return np.load(result_path,mmap_mode='r')
    cand=candidates(tag);tail=cand[:,200:]
    features(catalog,rows,tag,'adapter',namespace='expansion_tail',candidates_override=tail)
    state=joblib.load(CACHE/'rare.joblib')
    extra_features(catalog,rows,tag,state,prefix='expansion_rare',candidates_override=tail)
    del state;gc.collect()
    if tag=='train':
        build_train_features(CACHE/'candidates_expansion_tail_train.npy',prefix='expansion_category')
        cats=[np.load(CACHE/'crossfit_category_train.npy',mmap_mode='r'),np.load(CACHE/'expansion_category_train.npy',mmap_mode='r')]
        query=np.load(CACHE/'words_oof_train.npy',mmap_mode='r');reviews=np.load(CACHE/'words_oof_review_train.npy',mmap_mode='r')
        fold_ids=np.load(CACHE/'words_fold_ids.npy')
    else:
        cats=None;query=np.load(CACHE/'learned_words_test.npy',mmap_mode='r');reviews=np.load(CACHE/'words_review_test.npy',mmap_mode='r')
        fold_ids=np.full(len(rows),-1,np.int32)
        cq=np.load(CACHE/'v2_category_test.npy',mmap_mode='r');cd=np.load(CACHE/'v2_category_products.npy',mmap_mode='r')
        with threadpool_limits(limits=3):category_scorer=CategoryPairScorer(cd)
    docs={-1:np.load(CACHE/'learned_words_products.npy',mmap_mode='r')}
    if tag=='train':docs.update({i:np.load(CACHE/f'words_fold_{i}_products.npy',mmap_mode='r') for i in range(4)})
    base=[np.load(CACHE/f'features_adapter_{tag}.npy',mmap_mode='r'),np.load(CACHE/f'features_expansion_tail_{tag}.npy',mmap_mode='r')]
    extra=[np.load(CACHE/f'v2_extra_{tag}.npy',mmap_mode='r'),np.load(CACHE/f'expansion_rare_{tag}.npy',mmap_mode='r')]
    retrieval=sources(tag)
    out=np.lib.format.open_memmap(result_path,mode='r+' if done else 'w+',dtype=np.float32,shape=(len(rows),WIDTH,114))
    started=time.time()
    with threadpool_limits(limits=3):
        for a in range(done,len(rows),64):
            b=min(a+64,len(rows));basic=np.concatenate([np.concatenate([base[n][a:b,:,:46],extra[n][a:b,:,:38]],axis=2) for n in range(2)],axis=1)
            # Make global relative scores comparable across the two candidate pools.
            for offset in [0,8,16,24]:
                for value,target in [(0,1),(2,6),(3,7)]:
                    basic[:,:,offset+target]=basic[:,:,offset+value]/np.maximum(basic[:,:,offset+value].max(1,keepdims=True),1e-8)
            for offset in [46,54,62,70]:basic[:,:,offset+1]=basic[:,:,offset]/np.maximum(basic[:,:,offset].max(1,keepdims=True),1e-8)
            basic[:,:,42]=basic[:,:,41]-basic[:,:,41].mean(1,keepdims=True)
            basic[:,:,45]=basic[:,:,44]-basic[:,:,44].mean(1,keepdims=True)
            category=np.concatenate([cat[a:b] for cat in cats],axis=1) if cats else category_scorer(cq[a:b],cand[a:b])
            out[a:b,:,:103]=np.concatenate([basic,category],axis=2)
            for qi in range(a,b):
                ids=cand[qi];document=np.asarray(docs[int(fold_ids[qi])][ids])
                score=document@query[qi];review_scores=document@reviews[qi].T
                fs=[score,score/max(score.max(),1e-8),score-score.mean(),review_scores.mean(1),review_scores.max(1),
                    review_scores.min(1),review_scores.std(1),np.sort(review_scores,axis=1)[:,-2]]
                for method in ['words','rare','presence']:
                    rank={int(idx):1/(r+1) for r,idx in enumerate(retrieval[method][qi])}
                    fs.append(np.array([rank.get(int(idx),0) for idx in ids]))
                out[qi,:,103:]=np.stack(fs,axis=1)
            if b%512==0 or b==len(rows):
                out.flush();save_json(progress_path,{'completed':b,'total':len(rows),'features':114,'candidates':WIDTH})
                print('Expanded feature assembly',tag,b,'seconds',round(time.time()-started),flush=True)
    return out


def metric(y_true,y_pred):
    truth=np.asarray(y_true).reshape(-1,WIDTH);score=np.asarray(y_pred).reshape(-1,WIDTH)
    top=np.argpartition(-score,9,axis=1)[:,:10]
    return 'recall_at_10',float(np.mean(np.take_along_axis(truth,top,axis=1).max(1))),True


def predict(model,x,cand,indices):
    result=[]
    for a in range(0,len(indices),128):
        ix=indices[a:a+128]
        score=model.booster_.predict(np.asarray(x[ix]).reshape(-1,x.shape[-1]),num_threads=3).reshape(-1,WIDTH)
        result.append(np.take_along_axis(cand[ix],np.argsort(-score,axis=1,kind='stable'),axis=1))
    return np.concatenate(result)


def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['dev','refit','predict','finish'],default='dev');args=p.parse_args()
    seed_all();x=build_features('train');catalog,train,test=load_data();fit,dev,_=split_indices(train)
    cand=candidates('train');gold=gold_indices(catalog,train);y=(cand==gold[:,None]).astype(np.int32)
    if args.stage=='dev':
        print('Expanded development candidate recall',recall(cand[dev],gold[dev],WIDTH),flush=True)
        fit=fit[y[fit].sum(1)>0];tx,ty,groups=sample_training(x,y,fit,group_size=128)
        vx=np.asarray(x[dev]).reshape(-1,x.shape[-1]);vy=y[dev].ravel();best=None;trials=[]
        for leaves in [31,63]:
            model=lgb.LGBMRanker(objective='lambdarank',metric='None',n_estimators=650,learning_rate=.035,
                num_leaves=leaves,min_child_samples=150,colsample_bytree=.9,reg_lambda=10.,n_jobs=3,
                random_state=SEED,lambdarank_truncation_level=15,verbosity=-1,deterministic=True,force_col_wise=True)
            model.fit(tx,ty,group=groups,eval_set=[(vx,vy)],eval_group=[[WIDTH]*len(dev)],eval_metric=metric,
                callbacks=[lgb.early_stopping(65,first_metric_only=True),lgb.log_evaluation(25)])
            pred=predict(model,x,cand,dev)
            trial={'leaves':leaves,'iterations':model.best_iteration_,'recall@10':recall(pred,gold[dev]),'recall@1':recall(pred,gold[dev],1)}
            trials.append(trial)
            if best is None or trial['recall@10']>best['recall@10']:
                best=trial;joblib.dump(model,CACHE/'ranker_expanded.joblib');np.save(CACHE/'ranker_expanded_dev_predictions.npy',pred)
            print('EXPANDED DEVELOPMENT',trial,flush=True)
        save_json(OUT/'expanded_dev_metrics.json',{'best':best,'trials':trials,'candidate_recall@400':recall(cand[dev],gold[dev],WIDTH),
            'training_features':'Out-of-fold new word encoder and category classifiers; legacy lexical/encoder features retained',
            'previous_holdout_used':False})
    else:
        if args.stage!='predict':
            choice=json.loads((OUT/'expanded_dev_metrics.json').read_text())['best']
            params=joblib.load(CACHE/'ranker_expanded.joblib').get_params();params['n_estimators']=choice['iterations']
            model=lgb.LGBMRanker(**params);indices=np.flatnonzero(y.sum(1)>0)
            tx,ty,groups=sample_training(x,y,indices,group_size=128);model.fit(tx,ty,group=groups)
            del tx,ty;joblib.dump(model,CACHE/'ranker_expanded_final.joblib')
            print('Expanded final ranker refitted',choice['iterations'],'iterations',flush=True)
        else:model=joblib.load(CACHE/'ranker_expanded_final.joblib')
        del x,y;gc.collect()
        if args.stage=='refit':return
        xt=build_features('test');ct=candidates('test');pred=predict(model,xt,ct,np.arange(len(test)))
        np.save(CACHE/'ranker_expanded_final_test_predictions.npy',pred)
        folder=OUT/'expanded';folder.mkdir(exist_ok=True);submit(catalog,test,pred[:,:10],folder/'2025320605_final.csv')


if __name__=='__main__':main()
