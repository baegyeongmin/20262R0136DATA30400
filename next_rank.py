"""Combine preserved features with OOF category and late-interaction evidence."""
import argparse
import gc
import joblib
import lightgbm as lgb
import numpy as np
from common import *
from rerank import sample_training
from expanded_rank import metric,predict


def features(tag):
    base=np.load(CACHE/f'features_expanded_{tag}.npy',mmap_mode='r')
    extras=[]
    for name in ['category','word']:
        status=json.loads((CACHE/f'next_{name}_features_{tag}.json').read_text())
        assert status['full'] and (tag=='test' or len(status['folds'])==4)
        extras.append(np.load(CACHE/f'next_{name}_features_{tag}.npy',mmap_mode='r'))
    path=CACHE/f'features_next_{tag}.npy';progress=CACHE/f'features_next_{tag}.json'
    done=json.loads(progress.read_text())['completed'] if progress.exists() else 0
    width=base.shape[-1]+sum(x.shape[-1] for x in extras)
    if done==len(base):return np.load(path,mmap_mode='r')
    out=np.lib.format.open_memmap(path,mode='r+' if done else 'w+',dtype=np.float32,shape=(len(base),400,width))
    for a in range(done,len(base),128):
        b=min(a+128,len(base));chunk=np.concatenate([x[a:b] for x in [base]+extras],axis=2)
        assert np.isfinite(chunk).all();out[a:b]=chunk
        if b%1024==0 or b==len(base):out.flush();save_json(progress,{'completed':b,'features':width})
    print('Next rank features assembled',tag,width,flush=True);return out


def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['dev','refit','predict','finish'],default='dev');args=p.parse_args()
    seed_all();catalog,train,test=load_data();fit,dev,_=split_indices(train)
    x=features('train');cand=np.load(CACHE/'expanded_candidates_train.npy');gold=gold_indices(catalog,train)
    y=(cand==gold[:,None]).astype(np.int32)
    if args.stage=='dev':
        fit=fit[y[fit].sum(1)>0];tx,ty,groups=sample_training(x,y,fit,group_size=128)
        vx=np.asarray(x[dev]).reshape(-1,x.shape[-1]);vy=y[dev].ravel();trials=[];best=None
        for objective,leaves,reg in [('lambdarank',63,10.),('lambdarank',31,20.),('rank_xendcg',63,10.)]:
            model=lgb.LGBMRanker(objective=objective,metric='None',n_estimators=650,learning_rate=.035,
                num_leaves=leaves,min_child_samples=150,colsample_bytree=.9,reg_lambda=reg,n_jobs=4,
                random_state=SEED,lambdarank_truncation_level=15,verbosity=-1,deterministic=True,force_col_wise=True)
            model.fit(tx,ty,group=groups,eval_set=[(vx,vy)],eval_group=[[400]*len(dev)],eval_metric=metric,
                callbacks=[lgb.early_stopping(65,first_metric_only=True),lgb.log_evaluation(25)])
            pred=predict(model,x,cand,dev);trial={'objective':objective,'leaves':leaves,'reg_lambda':reg,'iterations':model.best_iteration_,
                'recall@10':recall(pred,gold[dev]),'recall@1':recall(pred,gold[dev],1)}
            trials.append(trial)
            name=f'next_{objective}_{leaves}';joblib.dump(model,CACHE/f'ranker_{name}.joblib');np.save(CACHE/f'ranker_{name}_dev_predictions.npy',pred)
            if best is None or trial['recall@10']>best['recall@10']:
                best=trial;joblib.dump(model,CACHE/'ranker_next.joblib');np.save(CACHE/'ranker_next_dev_predictions.npy',pred)
            save_json(OUT/'next_rank_dev_metrics.json',{'best':best,'trials':trials,'features':x.shape[-1],'previous_holdout_used':False})
            print('NEXT RANK DEVELOPMENT',trial,flush=True)
    else:
        if args.stage!='predict':
            choice=json.loads((OUT/'next_rank_dev_metrics.json').read_text())['best']
            params=joblib.load(CACHE/'ranker_next.joblib').get_params();params['n_estimators']=choice['iterations']
            model=lgb.LGBMRanker(**params);indices=np.flatnonzero(y.sum(1)>0)
            tx,ty,groups=sample_training(x,y,indices,group_size=128);model.fit(tx,ty,group=groups)
            joblib.dump(model,CACHE/'ranker_next_final.joblib');del tx,ty
            print('Next final ranker refitted',choice['iterations'],flush=True)
        else:model=joblib.load(CACHE/'ranker_next_final.joblib')
        del x,y;gc.collect()
        if args.stage=='refit':return
        xt=features('test');ct=np.load(CACHE/'expanded_candidates_test.npy');pred=predict(model,xt,ct,np.arange(len(test)))
        np.save(CACHE/'ranker_next_final_test_predictions.npy',pred)
        directory=OUT/'next_rank';directory.mkdir(exist_ok=True);submit(catalog,test,pred[:,:10],directory/'2025320605_final.csv')


if __name__=='__main__':main()
