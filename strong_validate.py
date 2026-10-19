"""Replay selected inference and check split provenance, data hashes and every CSV row."""
import csv
import hashlib
import joblib
import numpy as np
import torch
from common import *
from learned_words import WordEncoder,encode,retrieve
from reviewaware import transform
from verify_submission import verify


def main():
    seed_all();torch.set_num_threads(3)
    selection=json.loads((OUT/'strong_selection.json').read_text());weights=selection['best']['weights']
    catalog,train,test=load_data();fit,dev,audit=split_indices(train)
    for name,digest in selection['model_sha256'].items():assert hashlib.sha256((CACHE/name).read_bytes()).hexdigest()==digest
    manifest=json.loads((OUT/'data_manifest.json').read_text())['sha256']
    for name,digest in manifest.items():assert hashlib.sha256((DATA/name).read_bytes()).hexdigest()==digest
    fold_ids=np.load(CACHE/'words_fold_ids.npy')
    assert np.all(fold_ids[fit]>=0) and np.all(fold_ids[dev]==-1) and np.all(fold_ids[audit]==-1)
    status=json.loads((CACHE/'word_crossfit_progress.json').read_text());assert sorted(status['folds'])==[0,1,2,3]
    checkpoint=torch.load(CACHE/'learned_words.pt',map_location='cpu',weights_only=False)
    assert np.array_equal(np.sort(checkpoint['fit_indices']),np.sort(fit))
    state=joblib.load(CACHE/'rare.joblib');encoder=WordEncoder(np.load(CACHE/'learned_words_initial.npy'))
    encoder.load_state_dict(checkpoint['state_dict']);encoder.eval()
    docs=encode(encoder,state['docs'],'doc')
    q=transform(state['vectorizer'].transform([query_text(r) for r in test]),state['idf'])
    query=encode(encoder,q,'query')
    assert np.allclose(docs,np.load(CACHE/'learned_words_products.npy'),atol=1e-6)
    assert np.allclose(query,np.load(CACHE/'learned_words_test.npy'),atol=1e-6)
    word_predictions=retrieve(docs,query)
    assert np.array_equal(word_predictions,np.load(CACHE/'learned_words_test_predictions.npy'))
    print('All word-encoder test rankings replayed from saved weights and local source data',flush=True)
    sources={'words':word_predictions}
    final_hashes={};category_reference_pairs=0
    mapping={'original':'adapter','v2':'v2','crossfit':'crossfit','expanded':'expanded'}
    for name,variant in mapping.items():
        if name not in weights:continue
        model=joblib.load(CACHE/f'ranker_{variant}_final.joblib')
        final_hashes[variant]=hashlib.sha256((CACHE/f'ranker_{variant}_final.joblib').read_bytes()).hexdigest()
        x=np.load(CACHE/f'features_{variant}_test.npy',mmap_mode='r')
        cand=np.load(CACHE/('expanded_candidates_test.npy' if name=='expanded' else 'candidates_adapter_test.npy'))
        saved=np.load(CACHE/f'ranker_{variant}_final_test_predictions.npy')
        if name=='expanded':
            from crossfit_rank import pair_features
            from threadpoolctl import threadpool_limits
            indices=np.arange(0,len(test),257)
            cq=np.load(CACHE/'v2_category_test.npy',mmap_mode='r')
            cd=np.load(CACHE/'v2_category_products.npy',mmap_mode='r')
            with threadpool_limits(limits=3):reference=pair_features(cq[indices],cd,cand[indices])
            assert np.array_equal(reference,np.asarray(x[indices,:,84:103]))
            category_reference_pairs=int(len(indices)*cand.shape[1])
            print('Cached category features exactly match reference',category_reference_pairs,'pairs',flush=True)
        for a in range(0,len(test),128):
            chunk=np.asarray(x[a:a+128]);assert np.isfinite(chunk).all()
            score=model.booster_.predict(chunk.reshape(-1,chunk.shape[-1]),num_threads=6).reshape(-1,cand.shape[1])
            pred=np.take_along_axis(cand[a:a+128],np.argsort(-score,axis=1,kind='stable'),axis=1)
            assert np.array_equal(pred,saved[a:a+128])
        sources[name]=saved
        print('All selected ranker predictions replayed',name,flush=True)
    if 'rare' in weights:sources['rare']=np.load(CACHE/'rare_test.npz')['idx']
    if 'presence' in weights:sources['presence']=np.load(CACHE/'consensus_presence_test.npz')['idx']
    predictions=[]
    for j in range(len(test)):
        score={}
        for name,weight in weights.items():
            for rank,idx in enumerate(sources[name][j]):score[int(idx)]=score.get(int(idx),0)+weight/(rank+31)
        predictions.append(sorted(score,key=lambda idx:(-score[idx],idx))[:10])
    predictions=np.asarray(predictions,np.int32)
    path=OUT/'strong'/'2025320605_final.csv';checked=verify(path,OUT/'strong_verification.json')
    mapping={r['item_id']:i for i,r in enumerate(catalog)}
    with path.open(encoding='utf-8',newline='') as f:
        reader=csv.reader(f);next(reader);actual=np.array([[mapping[v] for v in row[1:]] for row in reader])
    assert np.array_equal(actual,predictions)
    original=OUT/'2025320605_final.csv';previous=OUT/'improved'/'2025320605_final.csv'
    assert hashlib.sha256(original.read_bytes()).hexdigest()=='a4acd29b7cefb32d453aecea2b03f1e98a3229cb459a464bf43ee3101844d907'
    assert hashlib.sha256(previous.read_bytes()).hexdigest()=='8b96c3a7894a00215a18eae037f45aa0f436887737a7204d0cb16e4cbd025cfb'
    save_json(OUT/'strong_audit.json',checked|{'all_predictions_replayed':len(test),'baseline_files_preserved':True,
        'data_hashes_match':True,'training_fit_indices_match':True,'word_encoder_reencoded_from_source':True,
        'rankers_replayed_from_cached_features':True,'independent_dictionary_fusion_matches':True,
        'final_model_sha256':final_hashes,'category_reference_pairs':category_reference_pairs,
        'clean_training_rerun_performed':False})
    print('STRONG DELIVERY AUDIT PASSED',len(test),'predictions',flush=True)


if __name__=='__main__':main()
