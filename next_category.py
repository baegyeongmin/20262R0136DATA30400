"""Local sparse ridge category and cross-view semantic predictors."""
import gc
import time
import joblib
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.special import softmax
from threadpoolctl import threadpool_limits
from common import *
from reviewaware import transform
from learned_words import retrieve


def ridge(x,y,alpha=1.):
    started=time.time()
    with threadpool_limits(limits=4):
        gram=(x@x.T).toarray(order='F')
        gram.flat[::len(gram)+1]+=alpha
        factor=cho_factor(gram,lower=True,overwrite_a=True,check_finite=False)
        dual=cho_solve(factor,np.asarray(y,dtype=np.float32,order='F'),overwrite_b=False,check_finite=False)
        coefficient=np.asarray(x.T@dual,dtype=np.float32)
        assert np.allclose(x[:8]@coefficient,(x[:8]@x.T)@dual,atol=2e-5)
    print('Sparse ridge fit',x.shape[0],y.shape[1],'targets seconds',round(time.time()-started),flush=True)
    return coefficient


def calibration(scores,truth):
    trials=[]
    for temperature in [.03,.06,.1,.2]:
        prob=softmax(scores/temperature,axis=1)
        loss=float(-np.log(np.maximum(prob[np.arange(len(truth)),truth],1e-12)).mean())
        trials.append({'temperature':temperature,'negative_log_likelihood':loss})
    return min(trials,key=lambda x:x['negative_log_likelihood']),trials


def main():
    seed_all();catalog,train,_=load_data(include_test=False);fit,dev,_=split_indices(train)
    state=joblib.load(CACHE/'rare.joblib');d=state['docs']
    q=transform(state['vectorizer'].transform([query_text(r) for r in train]),state['idf'])
    labels=np.array([str(r['category_path']) for r in train]);classes=np.unique(labels);label=np.searchsorted(classes,labels)
    gold=gold_indices(catalog,train);target=np.eye(len(classes),dtype=np.float32)[label[fit]]
    semantic=np.load(CACHE/'learned_words_products.npy')
    querycoef=ridge(q[fit],np.concatenate([target,semantic[gold[fit]]],axis=1))
    np.save(CACHE/'next_category_querycoef.npy',querycoef)
    doccoef=ridge(d[gold[fit]],target);np.save(CACHE/'next_category_doccoef.npy',doccoef)
    qs=q[dev]@querycoef[:,:len(classes)];ds=d[gold[dev]]@doccoef
    qc,qt=calibration(qs,label[dev]);dc,dt=calibration(ds,label[dev])
    vector=q[dev]@querycoef[:,len(classes):];vector/=np.maximum(np.linalg.norm(vector,axis=1,keepdims=True),1e-8)
    pred=retrieve(semantic,vector);np.save(CACHE/'next_ridge_dev_predictions.npy',pred)
    result={'query_accuracy':float(np.mean(qs.argmax(1)==label[dev])),
            'product_accuracy':float(np.mean(ds.argmax(1)==label[dev])),
            'query_calibration':qc,'product_calibration':dc,'calibration_trials':{'query':qt,'product':dt},
            'semantic_recall@10':recall(pred,gold[dev]),'semantic_recall@200':recall(pred,gold[dev],200),
            'alpha':1.,'classes':len(classes),'fit_count':len(fit),'previous_holdout_used':False}
    save_json(OUT/'next_category_dev_metrics.json',result)
    print('NEXT CATEGORY DEVELOPMENT',result,flush=True)


if __name__=='__main__':main()
