"""Evaluate the frozen recipe, then create and replay a separate submission."""
import argparse
import csv
import gc
import joblib
import numpy as np
import torch
from common import *
from oct28_ensemble import scores,model_path,meta_features,meta_predict,HAND
from oct28_select import blend
from density_probe import adjust
from audit_improvements import independent_fusion
from verify_submission import verify


def configuration():
    selected=json.loads((OUT/'oct28_frozen_config.json').read_text())
    for role,variant in selected['sources'].items():
        assert hashlib.sha256(model_path(variant).read_bytes()).hexdigest()==selected['development_model_sha256'][role]
    assert hashlib.sha256((CACHE/'oct28_meta.joblib').read_bytes()).hexdigest()==selected['meta_sha256']
    return selected


def active_sources(selected):
    if selected['kind']=='meta_cv':return selected['sources']
    return {role:variant for role,variant in selected['sources'].items() if selected['weights'].get(role,0)>0}


def prediction(selected,source,candidates,presence,tag,indices):
    if selected['kind']=='rrf':
        rankings={n:np.take_along_axis(candidates,np.argsort(-s,axis=1,kind='stable'),axis=1) for n,s in source.items()}
        rankings['presence']=presence;weights=selected['weights'];names=list(weights)
        return independent_fusion([rankings[n] for n in names],[weights[n] for n in names],30)
    if selected['kind']=='meta_cv':
        hand=np.load(CACHE/f'features_next_{tag}.npy',mmap_mode='r')[indices][:,:,HAND]
        pred=meta_predict(joblib.load(CACHE/'oct28_meta.joblib'),meta_features(source,hand),candidates)
        return independent_fusion([pred,presence],[1.,selected['presence_weight']],30)
    value=blend(source,selected['weights'],selected['normalization'])
    if 'density' in selected:value=adjust(value,candidates,**selected['density'])
    return np.take_along_axis(candidates,np.argsort(-value,axis=1,kind='stable')[:,:10],axis=1)


def audit():
    selected=configuration();target=OUT/'oct28_previous_holdout.json'
    assert not target.exists(),'Secondary evaluation already recorded; do not tune against it.'
    catalog,train,_=load_data(include_test=False);_,_,indices=split_indices(train);gold=gold_indices(catalog,train)[indices]
    cand=np.load(CACHE/'expanded_candidates_train.npy')[indices]
    source=scores(selected['sources'],'audit',indices);presence=np.load(CACHE/'consensus_presence_audit.npz')['idx']
    pred=prediction(selected,source,cand,presence,'train',indices)
    old=np.take_along_axis(cand,np.argsort(-source['old'],axis=1,kind='stable'),axis=1)
    baseline=independent_fusion([old,presence],[1.,.25],30)
    assert recall(baseline,gold)==.616
    before=np.any(baseline==gold[:,None],1);after=np.any(pred==gold[:,None],1)
    rng=np.random.default_rng(42);difference=after.astype(float)-before
    boots=np.array([difference[rng.integers(0,len(indices),len(indices))].mean() for _ in range(3000)])
    result={'recall@10':recall(pred,gold),'recall@1':recall(pred,gold,1),'baseline_recall@10':recall(baseline,gold),
        'gained':int((after&~before).sum()),'lost':int((before&~after).sum()),
        'paired_bootstrap_gain_95_percent_interval':np.quantile(boots,[.025,.975]).tolist(),
        'selection_sha256':hashlib.sha256((OUT/'oct28_frozen_config.json').read_bytes()).hexdigest(),
        'status':'Previously inspected holdout; recipe frozen before this evaluation. Not a fresh untouched test.',
        'used_for_this_round_of_selection':False,'public_kaggle_score':None}
    np.save(CACHE/'oct28_previous_holdout_predictions.npy',pred);save_json(target,result)
    print('FROZEN RECIPE SECONDARY EVALUATION',result,flush=True)


def finish():
    selected=configuration();assert (OUT/'oct28_previous_holdout.json').exists()
    catalog,train,test=load_data()
    catalog=[{'item_id':r['item_id']} for r in catalog];test=[{'query_id':r['query_id']} for r in test]
    del train;gc.collect()
    indices=np.arange(len(test));cand=np.load(CACHE/'expanded_candidates_test.npy')
    source=scores(active_sources(selected),'test',indices);presence=np.load(CACHE/'consensus_presence_test.npz')['idx']
    pred=prediction(selected,source,cand,presence,'test',indices)
    directory=OUT/'oct28';directory.mkdir(exist_ok=True);path=directory/'2025320605_final.csv'
    submit(catalog,test,pred,path);np.save(CACHE/'oct28_final_test_predictions.npy',pred)
    checked=verify(path,OUT/'oct28_verification.json')
    save_json(OUT/'oct28_delivery.json',checked|{'selected':selected,'public_score':None,'baseline_public_score_user_reported':.63128})


def replay():
    selected=configuration();catalog,train,test=load_data();indices=np.arange(len(test))
    catalog=[{'item_id':r['item_id']} for r in catalog];train=[{'item_id':r['item_id']} for r in train]
    test=[{'query_id':r['query_id']} for r in test];gc.collect()
    data_hashes=json.loads((OUT/'data_manifest.json').read_text())['sha256']
    for name,digest in data_hashes.items():assert hashlib.sha256((DATA/name).read_bytes()).hexdigest()==digest
    # New cache prefix forces every selected model to score every test row again.
    source=scores(active_sources(selected),'test',indices,prefix='oct28_replay')
    for role,value in source.items():assert np.array_equal(value,np.load(CACHE/f'oct28_{role}_test_scores.npy'))
    cand=np.load(CACHE/'expanded_candidates_test.npy');presence=np.load(CACHE/'consensus_presence_test.npz')['idx']
    pred=prediction(selected,source,cand,presence,'test',indices)
    assert np.array_equal(pred,np.load(CACHE/'oct28_final_test_predictions.npy'))
    if selected['kind']=='rrf':
        ranked={n:np.take_along_axis(cand,np.argsort(-s,axis=1,kind='stable'),axis=1) for n,s in source.items()};ranked['presence']=presence
        for j in indices:
            total={}
            for name,w in selected['weights'].items():
                for rank,item in enumerate(ranked[name][j]):total[int(item)]=total.get(int(item),0.)+w/(rank+31)
            assert sorted(total,key=lambda k:(-total[k],k))[:10]==pred[j].tolist()
    path=OUT/'oct28'/'2025320605_final.csv';lookup={r['item_id']:i for i,r in enumerate(catalog)}
    with path.open(encoding='utf-8',newline='') as f:
        reader=csv.reader(f);next(reader);actual=np.array([[lookup[v] for v in row[1:]] for row in reader])
    assert np.array_equal(pred,actual)
    originals={'2025320605_final.csv':'a4acd29b7cefb32d453aecea2b03f1e98a3229cb459a464bf43ee3101844d907',
        'improved/2025320605_final.csv':'8b96c3a7894a00215a18eae037f45aa0f436887737a7204d0cb16e4cbd025cfb',
        'strong/2025320605_final.csv':'970e76b1832249b3963ee04db46f3cc6e0e97c8b814275f2018728c8bf16d264'}
    for name,digest in originals.items():assert hashlib.sha256((OUT/name).read_bytes()).hexdigest()==digest
    for name in ['next_category_features_test','next_word_features_test','next_phrase_features_test','features_next_test']:
        values=np.load(CACHE/f'{name}.npy',mmap_mode='r')
        for a in range(0,len(values),128):assert np.isfinite(values[a:a+128]).all()
    fit,dev,holdout=split_indices(train)
    word_checkpoint=torch.load(CACHE/'next_words.pt',map_location='cpu',weights_only=False)
    assert sorted(word_checkpoint['fit_indices'])==sorted(fit.tolist())
    word_hash=hashlib.sha256((CACHE/'next_words.pt').read_bytes()).hexdigest()
    for tag in ['train','test']:
        status=json.loads((CACHE/f'next_word_features_{tag}.json').read_text())
        assert status['full'] and status['model_sha256']==word_hash
    if selected['sources']['neural']=='refined_neural':
        checkpoint=torch.load(model_path('refined_neural',True),map_location='cpu',weights_only=False)
        choice=json.loads((OUT/'refined_neural_dev_metrics.json').read_text())['best']
        assert checkpoint['epoch']==choice['epoch'] and checkpoint['variant']==choice['variant']
        gold=gold_indices(catalog,train);training_candidates=np.load(CACHE/'expanded_candidates_train.npy')
        assert checkpoint['fit_indices']==np.flatnonzero((training_candidates==gold[:,None]).any(1)).tolist()
    if 'tree' in active_sources(selected) and selected['sources']['tree']=='context':
        tree=joblib.load(model_path('context',True));choice=json.loads((OUT/'context_rank_dev_metrics.json').read_text())['best']
        assert tree.booster_.current_iteration()==choice['iterations']
        assert tree.get_params()['num_leaves']==choice['leaves'] and tree.n_features_in_==275
    for name in ['next_category_fold_manifest.json','next_word_fold_manifest.json']:
        manifest=json.loads((OUT/name).read_text());covered=[]
        for fold in manifest['folds']:
            fitting=set(fold['training_indices']);validation=set(fold['feature_indices'])
            assert not fitting&validation and fitting|validation==set(fit)
            assert not fitting&set(np.r_[dev,holdout]);covered.extend(validation)
        assert sorted(covered)==sorted(fit.tolist())
    checked=verify(path,OUT/'oct28_verification.json')
    result=checked|{'all_predictions_replayed':len(test),'data_hashes_match':True,'baseline_files_preserved':True,
        'new_supervised_features_crossfit_verified':True,'all_new_test_features_finite':True,
        'word_descriptor_sha256':word_hash,'final_neural_training_indices_verified':True,
        'rankers_replayed_from_cached_features':True,'independent_dictionary_fusion_matches':selected['kind']=='rrf',
        'final_model_sha256':{role:hashlib.sha256(model_path(v,True).read_bytes()).hexdigest() for role,v in active_sources(selected).items()},
        'clean_end_to_end_retraining_performed':False,'public_kaggle_score':None}
    save_json(OUT/'oct28_audit.json',result);print('OCT28 DELIVERY AUDIT PASSED',len(test),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['audit','finish','replay'],required=True)
    {'audit':audit,'finish':finish,'replay':replay}[parser.parse_args().stage]()
