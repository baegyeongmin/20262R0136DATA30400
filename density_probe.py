"""Label-free score calibration for products repeatedly favored across queries.

No product exclusion or one-to-one assignment is imposed. Labels are used only
to select calibration parameters on development data.
"""
import numpy as np
from scipy.special import softmax
from common import *
from oct28_ensemble import scores


def adjust(values,candidates,temperature,weight,smoothing,catalog_size=50000):
    probability=softmax(values/temperature,axis=1)
    mass=np.bincount(candidates.ravel(),weights=probability.ravel(),minlength=catalog_size)
    prior=smoothing*len(candidates)/catalog_size
    return values/temperature-weight*np.log(mass[candidates]+prior)


def main():
    catalog,train,_=load_data(include_test=False);_,dev,_=split_indices(train);gold=gold_indices(catalog,train)[dev]
    cand=np.load(CACHE/'expanded_candidates_train.npy')[dev]
    configuration={'old':'expanded','tree':'context','neural':'next_neural'}
    source=scores(configuration,'dev',dev,prefix='density_probe');best=None;trials=[]
    for name,values in source.items():
        for temperature in [.5,1.,2.]:
            for weight in [0,.25,.5,.75,1.]:
                for smoothing in [.25,1.,4.]:
                    calibrated=adjust(values,cand,temperature,weight,smoothing)
                    top=np.argpartition(-calibrated,9,axis=1)[:,:10];pred=np.take_along_axis(cand,top,axis=1)
                    trial={'model':configuration[name],'temperature':temperature,'weight':weight,'smoothing':smoothing,'recall@10':recall(pred,gold)}
                    trials.append(trial)
                    if best is None or trial['recall@10']>best['recall@10']:
                        best=trial;best_pred=np.take_along_axis(cand,np.argsort(-calibrated,axis=1,kind='stable'),axis=1)
        print('DENSITY PROBE',name,'best so far',best,flush=True)
    np.save(CACHE/'density_probe_dev_predictions.npy',best_pred)
    save_json(OUT/'density_probe_dev_metrics.json',{'best':best,'trials':trials,'previous_holdout_used':False,
        'transductive':'Product score mass estimated solely from unlabelled query scores; no product is excluded.'})
    order=np.random.default_rng(SEED).permutation(len(dev))
    name=next(k for k,v in configuration.items() if v==best['model']);v=source[name]
    reference=adjust(v,cand,best['temperature'],best['weight'],best['smoothing'])
    assert np.allclose(adjust(v[order],cand[order],best['temperature'],best['weight'],best['smoothing']),reference[order],atol=1e-10)
    print('PASS: density calibration does not depend on query order',flush=True)


if __name__=='__main__':main()
