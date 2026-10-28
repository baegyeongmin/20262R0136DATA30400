"""Development ablation: isolate the contribution of improved category evidence."""
import joblib
import lightgbm as lgb
import numpy as np
from common import *
from rerank import sample_training
from expanded_rank import metric


def main():
    seed_all();catalog,train,_=load_data(include_test=False);fit,dev,_=split_indices(train)
    candidates=np.load(CACHE/'expanded_candidates_train.npy');gold=gold_indices(catalog,train)
    labels=(candidates==gold[:,None]).astype(np.int32);fit=fit[labels[fit].sum(1)>0]
    status=json.loads((CACHE/'next_category_features_train.json').read_text());assert status['full'] and len(status['folds'])==4
    base=np.load(CACHE/'features_expanded_train.npy',mmap_mode='r');extra=np.load(CACHE/'next_category_features_train.npy',mmap_mode='r')
    bx,by,groups=sample_training(base,labels,fit,group_size=96)
    ex,ey,_=sample_training(extra,labels,fit,group_size=96);assert np.array_equal(by,ey)
    tx=np.concatenate([bx,ex],axis=1);del bx,ex
    vx=np.concatenate([base[dev],extra[dev]],axis=2).reshape(-1,158)
    model=lgb.LGBMRanker(objective='lambdarank',metric='None',n_estimators=650,learning_rate=.035,
        num_leaves=63,min_child_samples=150,colsample_bytree=.9,reg_lambda=10.,n_jobs=4,
        random_state=SEED,lambdarank_truncation_level=15,verbosity=-1,deterministic=True,force_col_wise=True)
    model.fit(tx,by,group=groups,eval_set=[(vx,labels[dev].ravel())],eval_group=[[400]*len(dev)],eval_metric=metric,
        callbacks=[lgb.early_stopping(65,first_metric_only=True),lgb.log_evaluation(25)])
    score=model.booster_.predict(vx,num_threads=4).reshape(-1,400)
    pred=np.take_along_axis(candidates[dev],np.argsort(-score,axis=1,kind='stable'),axis=1)
    joblib.dump(model,CACHE/'ranker_next_category.joblib');np.save(CACHE/'ranker_next_category_dev_predictions.npy',pred)
    result={'recall@10':recall(pred,gold[dev]),'recall@1':recall(pred,gold[dev],1),'iterations':model.best_iteration_,
            'features':158,'previous_holdout_used':False,'ablation':'Existing 114 features plus 44 OOF ridge category features'}
    save_json(OUT/'next_category_rank_dev_metrics.json',result);print('NEXT CATEGORY RANK DEVELOPMENT',result,flush=True)


if __name__=='__main__':main()
