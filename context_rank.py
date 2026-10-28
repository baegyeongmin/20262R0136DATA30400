"""Context-normalized phrase and semantic ranking."""
import argparse
import gc
import joblib
import lightgbm as lgb
import numpy as np
from common import *
from rerank import sample_training
from expanded_rank import metric,predict
from context_features import Features


def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['dev','refit','predict'],default='dev');args=p.parse_args()
    seed_all();catalog,train,test=load_data(include_test=args.stage=='predict');fit,dev,_=split_indices(train)
    x=Features('train');cand=np.load(CACHE/'expanded_candidates_train.npy');gold=gold_indices(catalog,train)
    del catalog,train;gc.collect()
    y=(cand==gold[:,None]).astype(np.int32)
    if args.stage=='predict':
        model=joblib.load(CACHE/'ranker_context_final.joblib');xt=Features('test');ct=np.load(CACHE/'expanded_candidates_test.npy')
        np.save(CACHE/'ranker_context_final_test_predictions.npy',predict(model,xt,ct,np.arange(len(test))));return
    if args.stage=='refit':
        config=json.loads((OUT/'context_rank_dev_metrics.json').read_text())['best'];params=joblib.load(CACHE/'ranker_context.joblib').get_params()
        params['n_estimators']=config['iterations'];model=lgb.LGBMRanker(**params)
        tx,ty,groups=sample_training(x,y,np.flatnonzero(y.sum(1)>0),group_size=96);model.fit(tx,ty,group=groups)
        joblib.dump(model,CACHE/'ranker_context_final.joblib');print('Context ranker refitted',flush=True);return
    fit=fit[y[fit].sum(1)>0];tx,ty,groups=sample_training(x,y,fit,group_size=96)
    vx=x[dev].reshape(-1,x.shape[-1]);vy=y[dev].ravel();best=None;trials=[]
    for leaves in [63,31]:
        model=lgb.LGBMRanker(objective='lambdarank',metric='None',n_estimators=650,learning_rate=.035,
            num_leaves=leaves,min_child_samples=150,colsample_bytree=.85,reg_lambda=15.,n_jobs=4,
            random_state=SEED,lambdarank_truncation_level=15,verbosity=-1,deterministic=True,force_col_wise=True)
        model.fit(tx,ty,group=groups,eval_set=[(vx,vy)],eval_group=[[400]*len(dev)],eval_metric=metric,
            callbacks=[lgb.early_stopping(65,first_metric_only=True),lgb.log_evaluation(25)])
        pred=predict(model,x,cand,dev);trial={'leaves':leaves,'iterations':model.best_iteration_,
            'recall@10':recall(pred,gold[dev]),'recall@1':recall(pred,gold[dev],1)};trials.append(trial)
        joblib.dump(model,CACHE/f'ranker_context_{leaves}.joblib');np.save(CACHE/f'ranker_context_{leaves}_dev_predictions.npy',pred)
        if best is None or trial['recall@10']>best['recall@10']:
            best=trial;joblib.dump(model,CACHE/'ranker_context.joblib');np.save(CACHE/'ranker_context_dev_predictions.npy',pred)
        save_json(OUT/'context_rank_dev_metrics.json',{'best':best,'trials':trials,'features':x.shape[-1],'previous_holdout_used':False})
        print('CONTEXT RANK DEVELOPMENT',trial,flush=True)


if __name__=='__main__':main()
