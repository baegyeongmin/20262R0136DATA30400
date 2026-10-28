"""Final development-only selection and immutable pre-audit configuration."""
import itertools
import numpy as np
from common import *
from oct28_ensemble import scores, model_path
from density_probe import adjust


def blend(source, weights, normalization):
    result = np.zeros_like(next(iter(source.values())))
    for role, weight in weights.items():
        values = source[role]
        if normalization == 'z':
            values = (values-values.mean(1, keepdims=True))/np.maximum(values.std(1, keepdims=True), 1e-8)
        result += weight*values
    return result


def main():
    target = OUT/'oct28_frozen_config.json'
    assert not target.exists(), 'Selection already frozen; do not tune after auditing.'
    previous=json.loads((OUT/'oct28_dev_metrics.json').read_text())
    catalog,train,_=load_data(include_test=False);_,dev,_=split_indices(train)
    gold=gold_indices(catalog,train)[dev];cand=np.load(CACHE/'expanded_candidates_train.npy')[dev]
    source=scores(previous['sources'],'dev',dev)
    best=previous['best'];chosen=np.load(CACHE/'oct28_proposed_dev_predictions.npy');trials=[]
    for normalization in ['raw','z']:
        for old,tree in itertools.product([0,.1,.25,.5,1.],[0,.1,.25,.5,1.]):
            weights={'old':old,'tree':tree,'neural':1.};values=blend(source,weights,normalization)
            pred=np.take_along_axis(cand,np.argsort(-values,axis=1,kind='stable'),axis=1)
            trial={'kind':'score_blend','normalization':normalization,'weights':weights,'recall@10':recall(pred,gold)}
            trials.append(trial)
            if trial['recall@10']>best['recall@10']:best=trial;chosen=pred
    # Calibrate only the selected raw score combination; no labels enter adjust().
    starting=best.copy()
    if starting['kind']=='score_blend':
        values=blend(source,starting['weights'],starting['normalization'])
    else:
        values=source['neural'];starting={'kind':'score_blend','normalization':'raw','weights':{'neural':1.}}
    for temperature,weight,smoothing in itertools.product([.5,1.,2.],[0,.05,.1,.25,.5],[1.,4.]):
        calibrated=adjust(values,cand,temperature,weight,smoothing)
        pred=np.take_along_axis(cand,np.argsort(-calibrated,axis=1,kind='stable'),axis=1)
        trial={**starting,'density':{'temperature':temperature,'weight':weight,'smoothing':smoothing},'recall@10':recall(pred,gold)}
        trials.append(trial)
        if trial['recall@10']>best['recall@10']:best=trial;chosen=pred
    best={**best,'sources':previous['sources']}
    hashes={role:hashlib.sha256(model_path(variant).read_bytes()).hexdigest() for role,variant in best['sources'].items()}
    best['development_model_sha256']=hashes
    best['meta_sha256']=hashlib.sha256((CACHE/'oct28_meta.joblib').read_bytes()).hexdigest()
    best['previously_inspected_holdout_used_for_this_selection']=False
    best['target_public_score']=.7;best['public_score']=None
    save_json(OUT/'oct28_score_blend_trials.json',trials)
    save_json(target,best);np.save(CACHE/'oct28_selected_dev_predictions.npy',chosen)
    print('FROZEN DEVELOPMENT SELECTION',best,flush=True)


if __name__=='__main__':main()
