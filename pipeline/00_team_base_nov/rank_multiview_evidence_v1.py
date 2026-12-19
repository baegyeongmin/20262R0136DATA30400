"""FIT-only CPU ranker over frozen generic multiview and candidate-local evidence.

run --prepared-dir P --prepared-sha SHA --encoder-dir E --encoder-sha SHA
    --pools candidate_pool_v1.npz --pools-sha SHA --generic-dir G
    --seal-sha SHA --output-dir NEW [--max-seconds 7200] [--num-threads 4]
self-test: fabricated arrays, tokens and labels only; no supplied inputs.

The new preparer manifest is multiview_prepared.json; the encoder manifest is
manifest.json. Pools contain fit_pool/dev_pool int32[N,464] and corresponding
fit_lexical_rank/dev_lexical_rank int16 arrays. Unique candidates precede right
padding -1; lexical ranks are zero-based, missing/padding -1. Root owns the
label-free pool-generation proof; the exact NPZ is hash-bound here.

Only FIT-train14400 labels train LightGBM. The fixed 100/200/400-tree checkpoints
use internal1600 Recall@10, earliest strict maximum. DEV is decoded and scored
after selection; it never trains or selects trees. The selected model and
anonymous DEV pool/scores are retained even if DEV fails the strict1493-hit gate.
No TEST consumer, CSV writer, leaderboard tuning or original-data text logging.
"""
from __future__ import annotations
import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy import sparse

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
CORE_SHA = '203d24f6d5c6991464d8de83ad53d1f3457f1a2a2671912495def2d4396917c8'
BATCH_SHA = '1fe6ecdedea78fcef68ca87e5145a49f4798cf0bed52a86057713daceef14b4c'
SEAL_SHA = '4ca3222f5b33709a94d4a3517afe98f3db8971018ff34eb45a9f0cc713f7f033'
MODEL = 'intfloat/e5-base-v2'
REVISION = 'f52bf8ec8c7124536f0efb74aca902b2995e5bcd'
WEIGHTS_SHA = 'd0d559c47d5f71b1d280b13b62a2657f3e3bc70c0786f9ab91a36545e6a8f693'
CHECKPOINTS = (100, 200, 400)
COUNTS = {'documents':50000, 'fit':16000, 'dev':2000}
ENCODER_FILES = {'documents':'catalog_chunk_vectors.npy', 'fit':'fit_review_vectors.npy',
                 'dev':'dev_review_vectors.npy'}
SPECIAL_EXCLUDE = (0, 100, 101, 102, 103)
LOCAL_NAMES = tuple(f'{family}_{aggregate}' for family in
    ('local_weighted_coverage','local_rare_matched_mass_per_known_term','known_unmatched_fraction')
    for aggregate in ('mean','max','min','std','top2_mean')) + ('unsupported_query_fraction_mean_diagnostic',)
FEATURE_NAMES = ('generic_bundle_cosine',) + tuple(f'review{v}_chunk{c}_cosine' for v in range(5) for c in range(3)) + (
    'max_chunk_mean_review_cosine','mean_chunk_mean_review_cosine','mean_review_best_chunk_cosine',
    'max_review_best_chunk_cosine','min_review_best_chunk_cosine','std_review_best_chunk_cosine',
    'top2_review_best_chunk_cosine','valid_chunk_count','valid_review_count','lexical_reciprocal_rank') + LOCAL_NAMES
PARAMS = {'objective':'lambdarank', 'metric':'None', 'learning_rate':.05, 'num_leaves':15,
          'max_depth':4, 'min_data_in_leaf':100, 'feature_fraction':1., 'bagging_fraction':1.,
          'bagging_freq':0, 'seed':42, 'feature_fraction_seed':42, 'bagging_seed':42,
          'data_random_seed':42, 'deterministic':True, 'force_col_wise':True,
          'verbosity':-1, 'label_gain':[0,1], 'lambdarank_truncation_level':10}


class Error(Exception):
    def __init__(self, code=7): self.code = code


def need(value, code=7):
    if not value: raise Error(code)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8 << 20), b''): digest.update(block)
    return digest.hexdigest()


def valid_sha(value):
    return isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value)


def read(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def record(path):
    path = Path(path)
    return {'size':path.stat().st_size,'sha256':sha(path)}


def verify(path, expected):
    path = Path(path)
    need(path.is_file() and not path.is_symlink(),3)
    need(valid_sha(expected))
    need(sha(path)==expected)


def atomic_json(path,value):
    path = Path(path); need(not path.exists(),4)
    temporary = path.with_name(path.name+'.tmp')
    with temporary.open('x',encoding='utf8',newline='\n') as f:
        json.dump(value,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(temporary,path)


def emit(**value): print(json.dumps(value,sort_keys=True,allow_nan=False),flush=True)


class Clock:
    def __init__(self, cap): self.start,self.cap,self.last = time.monotonic(),float(cap),0.
    def elapsed(self): return time.monotonic()-self.start
    def check(self): need(self.elapsed()<self.cap,4)
    def beat(self, force=False, **value):
        self.check(); now=self.elapsed()
        if force or now-self.last>=30:
            emit(elapsed_seconds=round(now,3),**value);self.last=now


def source_module(name,filename,expected):
    path=ROOT/filename;verify(path,expected)
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    verify(path,expected);return module


def local_adapter_class():
    core=source_module('candidate_local_evidence','candidate_local_evidence.py',CORE_SHA)
    batch=source_module('ranker_candidate_local_batch','candidate_local_evidence_batch.py',BATCH_SHA)
    need(tuple(core.FEATURE_NAMES)==LOCAL_NAMES and tuple(batch.FEATURE_NAMES)==LOCAL_NAMES)
    return batch.CandidateLocalEvidenceBatch


def validate_pool(pool,lexical,catalog_count,width=None):
    need(pool.dtype==np.int32 and pool.ndim==2 and lexical.dtype==np.int16 and lexical.shape==pool.shape)
    if width is not None: need(pool.shape[1]==width)
    valid=pool>=0;lengths=valid.sum(1).astype(np.int32)
    need(bool((lengths>0).all()) and bool((pool[valid]<catalog_count).all()))
    need(bool((pool[~valid]==-1).all() and (lexical[~valid]==-1).all()))
    need(bool((valid==(np.arange(pool.shape[1])[None,:]<lengths[:,None])).all()))
    need(bool(((lexical>=-1)&(lexical<400)).all()))
    for row,ranks in zip(pool,lexical):
        ids=row[row>=0];lr=ranks[ranks>=0]
        need(len(np.unique(ids))==len(ids) and len(np.unique(lr))==len(lr))
    return lengths


def validate_vectors(array,valid,shape,dtype):
    need(array.shape==shape and array.dtype==dtype and valid.shape==shape[:-1])
    for start in range(0,len(array),512):
        block=np.asarray(array[start:start+512],dtype=np.float32);flags=np.asarray(valid[start:start+512],dtype=bool)
        need(bool(np.isfinite(block).all()) and bool((block[~flags]==0).all()),6)
        norms=np.linalg.norm(block,axis=-1)
        need(bool((np.abs(norms[flags]-1)<.005).all()),6)


def token_presence(ids,mask,vocab):
    """One CSR row per first axis; union all token views, excluding native specials."""
    need(ids.shape==mask.shape and ids.ndim>=2 and ids.dtype.kind in 'iu')
    need(mask.dtype.kind in 'biu' and bool(((mask==0)|(mask==1)).all()))
    need(vocab>max(SPECIAL_EXCLUDE) and bool(((ids>=0)&(ids<vocab)).all()))
    columns=[];indptr=[0]
    for row,flags in zip(ids,mask):
        terms=np.unique(row[flags.astype(bool)])
        terms=terms[~np.isin(terms,SPECIAL_EXCLUDE)].astype(np.int32,copy=False)
        columns.append(terms);indptr.append(indptr[-1]+len(terms))
    indices=np.concatenate(columns) if columns else np.empty(0,np.int32)
    return sparse.csr_matrix((np.ones(len(indices),np.uint8),indices,np.asarray(indptr,np.int64)),shape=(len(ids),vocab))


def dense_features(query_reviews,chunk_vectors,review_valid,chunk_valid,bundle_query,bundle_docs,lexical_rank):
    """Pure pair features; invalid views never participate in maxima or means."""
    q=np.asarray(query_reviews,np.float32);d=np.asarray(chunk_vectors,np.float32)
    rv=np.asarray(review_valid,dtype=bool);cv=np.asarray(chunk_valid,dtype=bool)
    need(q.ndim==2 and q.shape[0]==5 and d.ndim==3 and d.shape[1]==3 and q.shape[-1]==d.shape[-1])
    k=len(d);need(rv.shape==(5,) and cv.shape==(k,3) and rv.any() and cv.any(1).all())
    need(np.asarray(bundle_query).shape==(q.shape[-1],) and np.asarray(bundle_docs).shape==(k,q.shape[-1]))
    need(np.asarray(lexical_rank).shape==(k,))
    cosine=(d.reshape(k*3,-1)@q.T).reshape(k,3,5).transpose(0,2,1)
    valid=rv[None,:,None]&cv[:,None,:]
    raw=np.where(valid,cosine,0.)
    chunk_mean=raw.sum(1)/int(rv.sum())
    max_chunk_mean=np.where(cv,chunk_mean,-np.inf).max(1)
    mean_chunk_mean=(chunk_mean*cv).sum(1)/cv.sum(1)
    best=np.where(valid,cosine,-np.inf).max(2)[:,rv]
    summary=np.column_stack((max_chunk_mean,mean_chunk_mean,best.mean(1),best.max(1),best.min(1),
                             best.std(1),np.sort(best,axis=1)[:,-min(2,best.shape[1]):].mean(1),
                             cv.sum(1),np.full(k,int(rv.sum())),
                             np.where(np.asarray(lexical_rank)>=0,1./(np.asarray(lexical_rank,dtype=np.float32)+1).clip(1),0.)))
    bundle=np.asarray(bundle_docs,np.float32)@np.asarray(bundle_query,np.float32)
    result=np.column_stack((bundle,raw.reshape(k,15),summary)).astype(np.float32)
    need(result.shape==(k,26) and bool(np.isfinite(result).all()),6)
    return result


def extract_features(section,query_indices,pool,lexical,documents,review_vectors,chunk_vectors,
                     bundle_queries,bundle_docs,adapter,vocab,path,clock):
    """One bounded Kx3xD block per query; output groups follow query_indices exactly."""
    indices=np.asarray(query_indices,dtype=np.int32)
    groups=(pool[indices]>=0).sum(1).astype(np.int32)
    offsets=np.r_[0,np.cumsum(groups,dtype=np.int64)]
    features=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=(int(offsets[-1]),len(FEATURE_NAMES)))
    for j,qi in enumerate(indices):
        clock.check();k=int(groups[j]);candidates=pool[qi,:k]
        dense=dense_features(review_vectors[qi],chunk_vectors[candidates],section['view_valid'][qi],
                             documents['view_valid'][candidates],bundle_queries[qi],bundle_docs[candidates],lexical[qi,:k])
        query_csr=token_presence(section['input_ids'][qi],section['attention_mask'][qi],vocab)
        local=adapter.features(query_csr,candidates)
        need(local.shape==(k,16) and bool(np.isfinite(local).all()),6)
        features[offsets[j]:offsets[j+1]]=np.column_stack((dense,local))
        clock.beat(stage='features',done=j+1,total=len(indices))
    features.flush();clock.beat(force=True,stage='features_complete',queries=len(indices),rows=int(offsets[-1]))
    return features,groups


def flat_labels(pool,gold,query_indices):
    parts=[(pool[qi,pool[qi]>=0]==gold[qi]).astype(np.int8) for qi in np.asarray(query_indices)]
    return np.concatenate(parts)


def recall_counts(scores,pool,groups,gold,query_indices):
    """Catalog index resolves exact score ties, including at the top10 boundary."""
    scores=np.asarray(scores,dtype=np.float32);groups=np.asarray(groups);query_indices=np.asarray(query_indices)
    need(groups.ndim==query_indices.ndim==1 and len(groups)==len(query_indices) and bool((groups>0).all()))
    need(pool.ndim==2 and bool((groups<=pool.shape[1]).all()) and bool(((query_indices>=0)&(query_indices<len(pool))).all()))
    need(scores.ndim==1 and int(groups.sum())==len(scores) and bool(np.isfinite(scores).all()),6)
    hit1=hit10=coverage=offset=0
    for group,qi in zip(groups,query_indices):
        k=int(group);candidates=pool[qi,:k];part=scores[offset:offset+k];offset+=k
        need(len(candidates)==k and bool((candidates>=0).all()))
        ranked=candidates[np.lexsort((candidates,-part))]
        hit1+=int(ranked[0]==gold[qi]);hit10+=int(np.any(ranked[:10]==gold[qi]));coverage+=int(np.any(candidates==gold[qi]))
    n=len(groups);need(n>0)
    return {'queries':n,'hits_at_1':hit1,'hits_at_10':hit10,'candidate_hits':coverage,
            'recall_at_1':hit1/n,'recall_at_10':hit10/n,'candidate_coverage':coverage/n}


def train_ranker(train_x,train_y,train_groups,valid_x,valid_pool,valid_groups,valid_gold,valid_indices,
                 threads,clock,checkpoints=CHECKPOINTS,lgb_module=None):
    """No DEV argument exists: only train labels enter the training Dataset."""
    if lgb_module is None:
        import lightgbm as lgb_module
    need(lgb_module.__version__=='4.6.0')
    need(len(train_x)==len(train_y)==int(np.sum(train_groups)))
    need(bool(np.isfinite(train_x).all()) and bool(((train_y==0)|(train_y==1)).all()),6)
    params={**PARAMS,'num_threads':int(threads)};safe_stdout=sys.stdout
    data=lgb_module.Dataset(train_x,label=train_y,group=train_groups,feature_name=list(FEATURE_NAMES),free_raw_data=False)
    selection={'selected_trees':None,'best_hits':-1,'history':[],'model_text':None}
    def checkpoint(env):
        clock.check();iteration=env.iteration+1
        with contextlib.redirect_stdout(safe_stdout):
            clock.beat(stage='training',trees=iteration,total_trees=max(checkpoints))
        if iteration not in checkpoints:return
        prediction=env.model.predict(valid_x,num_iteration=iteration,num_threads=threads)
        metrics=recall_counts(prediction,valid_pool,valid_groups,valid_gold,valid_indices)
        selection['history'].append({'trees':iteration,**metrics})
        if metrics['hits_at_10']>selection['best_hits']:
            selection.update(selected_trees=iteration,best_hits=metrics['hits_at_10'],
                             model_text=env.model.model_to_string(num_iteration=iteration))
        with contextlib.redirect_stdout(safe_stdout):
            clock.beat(force=True,stage='internal_validation',trees=iteration,**metrics)
    checkpoint.order=20;checkpoint.before_iteration=False
    with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
        lgb_module.train(params,data,num_boost_round=max(checkpoints),callbacks=[checkpoint],keep_training_booster=True)
    need(selection['selected_trees'] in checkpoints and len(selection['history'])==len(checkpoints))
    clock.beat(force=True,stage='selected',trees=selection['selected_trees'],hits_at_10=selection['best_hits'])
    return selection,params


def load_generic(directory,expected_seal,prepared_manifest):
    root=Path(directory);need(expected_seal==SEAL_SHA);verify(root/'seal.json',expected_seal);seal=read(root/'seal.json')
    meta=seal['e5_meta']
    need(meta['model']==MODEL and meta['revision']==REVISION and meta['weights_sha256']==WEIGHTS_SHA
         and meta['policy']['fine_tuned_here'] is False)
    for name in ('catalog','fit','dev'):
        need(meta['order_sha256'][name]==prepared_manifest['legacy_alignment'][name+'_order_sha256'])
    arrays={}
    for split,rows in (('products',50000),('fit',16000),('dev',2000)):
        filename='vectors_'+split+'.npy';rec=seal['files'][filename];path=root/filename
        verify(path,rec['sha256']);need(path.stat().st_size==rec['size'])
        arrays[split]=path
    return seal,arrays


def generic_array(path,rows):
    array=np.load(path,mmap_mode='r',allow_pickle=False)
    validate_vectors(array,np.ones(rows,bool),(rows,768),np.dtype('float32'))
    return array


def load_encoder(directory,expected,prepared_sha):
    root=Path(directory);verify(root/'manifest.json',expected);m=read(root/'manifest.json')
    need(m['version']==1 and m['kind']=='multiview_evidence_vectors_v1')
    need(all(m[k] is False for k in ('labels_used','audit_used','test_used','training','metrics')))
    identity=m['identity'];need(identity['prepared_sha256']==prepared_sha and identity['sections']==['documents','fit','dev'])
    model=identity['model'];need(model['id']==MODEL and model['revision']==REVISION and model['pins']['model.safetensors']==WEIGHTS_SHA)
    need(model['pins']['config.json']=='01cc39aa39538a8179aa131c8a16adc03b506c92009f091502e4eb0c702f5f78')
    need(m['identity_sha256']==hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest())
    need(set(m['arrays'])==set(ENCODER_FILES))
    files={}
    for split,filename in ENCODER_FILES.items():
        rec=m['arrays'][split];views=3 if split=='documents' else 5
        need(rec['file']==filename and rec['shape']==[COUNTS[split],views,768] and rec['dtype']=='float16')
        files[split]=root/filename;verify(files[split],rec['sha256'])
    return m,files


def load_pools(path,expected,split,catalog_count):
    verify(path,expected)
    names={'fit_pool','dev_pool','fit_lexical_rank','dev_lexical_rank'}
    with np.load(path,allow_pickle=False) as z:
        need(set(z.files)==names)
        pool=z[split+'_pool'];lexical=z[split+'_lexical_rank']
    need(pool.shape==(COUNTS[split],464))
    lengths=validate_pool(pool,lexical,catalog_count,464)
    need(bool((lengths>=400).all()) and bool(((lexical>=0).sum(1)==400).all()))
    return pool,lexical


def run(args):
    need(0<args.max_seconds<=14400 and 1<=args.num_threads<=8,2)
    clock=Clock(args.max_seconds);out=Path(args.output_dir).absolute()
    need(not out.exists(),4);out.mkdir(parents=True)
    p=Path(args.prepared_dir);verify(p/'multiview_prepared.json',args.prepared_sha)
    pm=read(p/'multiview_prepared.json');source_pin=pm['source_sha256']
    prep=source_module('ranker_multiview_preparer','prepare_multiview_evidence_v1.py',source_pin)
    prepared=prep.load_prepared(p,args.prepared_sha,sections=('documents','fit'))
    need(prepared['manifest']==pm and len(prepared['fit']['gold'])==16000)
    encoder,encoder_files=load_encoder(args.encoder_dir,args.encoder_sha,args.prepared_sha)
    seal,generic_files=load_generic(args.generic_dir,args.seal_sha,pm)
    need(encoder['identity']['preparer_sha256']==source_pin)
    adapter_class=local_adapter_class();documents=prepared['documents'];fit=prepared['fit']
    flags=fit['internal_validation'];need(flags.dtype==np.uint8 and set(np.unique(flags))=={0,1})
    train_indices=np.flatnonzero(flags==0).astype(np.int32);valid_indices=np.flatnonzero(flags==1).astype(np.int32)
    need(len(train_indices)==14400 and len(valid_indices)==1600)
    need(not np.isin(np.unique(fit['gold'][train_indices]),np.unique(fit['gold'][valid_indices])).any())
    vocab=int(encoder['identity']['vocab_size']);need(vocab==30522)
    catalog_csr=token_presence(documents['input_ids'],documents['attention_mask'],vocab)
    catalog_df=np.bincount(catalog_csr.indices,minlength=vocab)
    idf=np.log((len(documents['input_ids'])+1.)/(catalog_df+1.))+1.
    adapter=adapter_class(catalog_csr,idf);del catalog_csr
    chunks=np.load(encoder_files['documents'],mmap_mode='r',allow_pickle=False)
    reviews=np.load(encoder_files['fit'],mmap_mode='r',allow_pickle=False)
    validate_vectors(chunks,documents['view_valid'],(50000,3,768),np.dtype('float16'))
    validate_vectors(reviews,fit['view_valid'],(16000,5,768),np.dtype('float16'))
    bundle_docs=generic_array(generic_files['products'],50000);bundle_queries=generic_array(generic_files['fit'],16000)
    fit_pool,fit_lexical=load_pools(args.pools,args.pools_sha,'fit',50000)
    identity={'ranker_sha256':sha(__file__),'preparer_sha256':source_pin,'prepared_sha256':args.prepared_sha,
              'encoder_sha256':args.encoder_sha,'pools_sha256':args.pools_sha,'generic_seal_sha256':args.seal_sha,
              'candidate_local_core_sha256':CORE_SHA,'candidate_local_batch_sha256':BATCH_SHA,
              'feature_names':list(FEATURE_NAMES),'token_excluded_ids':list(SPECIAL_EXCLUDE),
              'global_idf':'log((catalog_count+1)/(catalog_document_frequency+1))+1',
              'num_threads':args.num_threads,'max_seconds':args.max_seconds,'checkpoints':list(CHECKPOINTS),
              'numpy_version':np.__version__,'tie_policy':'ascending_catalog_index',
              'audit_used':False,'test_used':False,'dev_used_in_training':False,
              'incumbent_components_used_in_fit':False,'gold_injected':False}
    atomic_json(out/'identity.json',identity)
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=args.num_threads):
        tx,tg=extract_features(fit,train_indices,fit_pool,fit_lexical,documents,reviews,chunks,bundle_queries,bundle_docs,adapter,vocab,out/'scratch_train_features.npy',clock)
        vx,vg=extract_features(fit,valid_indices,fit_pool,fit_lexical,documents,reviews,chunks,bundle_queries,bundle_docs,adapter,vocab,out/'scratch_valid_features.npy',clock)
        ty=flat_labels(fit_pool,fit['gold'],train_indices)
        selection,params=train_ranker(tx,ty,tg,vx,fit_pool,vg,fit['gold'],valid_indices,args.num_threads,clock)
        model_path=out/'selected_model.txt'
        with model_path.open('x',encoding='utf8',newline='\n') as f:f.write(selection.pop('model_text'))
        atomic_json(out/'selection.json',{'version':1,'identity_sha256':sha(out/'identity.json'),**selection,
                    'criterion':'internal Recall@10 earliest strict maximum','fit_train_queries':14400,'internal_validation_queries':1600,
                    'dev_seen_for_selection':False,'model':record(model_path),'params':params})
        del tx,vx,ty,reviews,bundle_queries
        # DEV labels and representations are decoded only after selected_model + selection are frozen.
        selected_model_sha=sha(model_path);selected_receipt_sha=sha(out/'selection.json')
        dev=prep.load_prepared(p,args.prepared_sha,sections=('dev',))['dev']
        dev_pool,dev_lexical=load_pools(args.pools,args.pools_sha,'dev',50000)
        dev_reviews=np.load(encoder_files['dev'],mmap_mode='r',allow_pickle=False)
        validate_vectors(dev_reviews,dev['view_valid'],(2000,5,768),np.dtype('float16'))
        dev_bundle=generic_array(generic_files['dev'],2000);dev_indices=np.arange(2000,dtype=np.int32)
        dx,dg=extract_features(dev,dev_indices,dev_pool,dev_lexical,documents,dev_reviews,chunks,dev_bundle,bundle_docs,adapter,vocab,out/'scratch_dev_features.npy',clock)
        import lightgbm as lgb
        selected=lgb.Booster(model_file=str(model_path))
        prediction=np.asarray(selected.predict(dx,num_iteration=selection['selected_trees'],num_threads=args.num_threads),np.float32)
        metrics=recall_counts(prediction,dev_pool,dg,dev['gold'],dev_indices)
        scores=np.full(dev_pool.shape,-np.inf,np.float32);offset=0
        for qi,k in enumerate(dg):scores[qi,:k]=prediction[offset:offset+k];offset+=int(k)
        np.savez_compressed(out/'dev_scores.npz',pool=dev_pool,scores=scores)
        del dx
    need(sha(model_path)==selected_model_sha and sha(out/'selection.json')==selected_receipt_sha)
    for filename,pin in (('prepare_multiview_evidence_v1.py',source_pin),('candidate_local_evidence.py',CORE_SHA),('candidate_local_evidence_batch.py',BATCH_SHA)):
        verify(ROOT/filename,pin)
    need(sha(__file__)==identity['ranker_sha256'])
    completion={'version':1,'kind':'multiview_evidence_ranker_v1','identity_sha256':sha(out/'identity.json'),
                'selection_sha256':selected_receipt_sha,'selected_trees':selection['selected_trees'],
                'dev':metrics,'accepted':metrics['hits_at_10']>1493,'acceptance_rule':'DEV hits_at_10 strictly greater than1493/2000',
                'selection_biased_dev':True,'audit_used':False,'test_used':False,'dev_training':False,
                'artifacts':{'selected_model.txt':record(model_path),'dev_scores.npz':record(out/'dev_scores.npz')},
                'feature_scratch_files':['scratch_train_features.npy','scratch_valid_features.npy','scratch_dev_features.npy'],
                'elapsed_seconds':clock.elapsed()}
    atomic_json(out/'completion.json',completion);clock.beat(force=True,stage='complete',accepted=int(completion['accepted']),**metrics)


def self_test():
    """Independent scalar cosine reference and tiny synthetic learned ranking."""
    import tempfile
    checks=0
    def check(value):
        nonlocal checks
        if not value:raise AssertionError('synthetic check failed')
        checks+=1
    def rejects(fn):
        try:fn()
        except Error:check(True)
        else:raise AssertionError('synthetic rejection missing')
    rng=np.random.default_rng(42);q=rng.normal(size=(5,7)).astype(np.float32);d=rng.normal(size=(4,3,7)).astype(np.float32)
    q/=np.linalg.norm(q,axis=1,keepdims=True);d/=np.linalg.norm(d,axis=2,keepdims=True)
    rv=np.array([1,0,1,0,0],np.uint8);cv=np.array([[1,1,0],[0,1,0],[1,0,1],[1,1,1]],np.uint8)
    d[cv==0]=0;q[rv==0]=0;bq=rng.normal(size=7).astype(np.float32);bd=rng.normal(size=(4,7)).astype(np.float32)
    ranks=np.array([0,-1,9,399],np.int16);got=dense_features(q,d,rv,cv,bq,bd,ranks)
    expected=[]
    for k in range(4):
        matrix=np.zeros((5,3),np.float64)
        for v in range(5):
            for c in range(3):
                if rv[v] and cv[k,c]:matrix[v,c]=sum(float(q[v,j])*float(d[k,c,j]) for j in range(7))
        chunk_mean=[sum(matrix[v,c] for v in range(5) if rv[v])/int(rv.sum()) for c in range(3) if cv[k,c]]
        best=[max(matrix[v,c] for c in range(3) if cv[k,c]) for v in range(5) if rv[v]]
        expected.append([float(bq@bd[k]),*matrix.reshape(-1),max(chunk_mean),np.mean(chunk_mean),np.mean(best),max(best),min(best),np.std(best),np.mean(sorted(best)[-2:]),int(cv[k].sum()),int(rv.sum()),1/(int(ranks[k])+1) if ranks[k]>=0 else 0.])
    check(got.shape==(4,26) and np.allclose(got,expected,atol=2e-7,rtol=1e-6))
    # Negative valid cosine must beat invalid zeros in the maxima correctly.
    neg=dense_features(np.array([[1.,0.]]+[[0.,0.]]*4),np.array([[[-1.,0.],[0.,0.],[0.,0.]]]),
                       [1,0,0,0,0],[[1,0,0]],[1.,0.],[[-1.,0.]],np.array([-1],np.int16))
    check(neg[0,16]==-1 and neg[0,18]==-1 and neg[0,-1]==0)
    rejects(lambda:dense_features(q,d,np.zeros(5),cv,bq,bd,ranks))
    bad=cv.copy();bad[0]=0;rejects(lambda:dense_features(q,d,rv,bad,bq,bd,ranks))
    # Sparse wordpiece incidence is binary; duplicate chunk tokens/specials do not leak mass.
    ids=np.array([[[101,7,7,0],[7,8,102,0]],[[100,9,103,0],[0,0,0,0]]],np.int32)
    mask=(ids!=0).astype(np.uint8);incidence=token_presence(ids,mask,128)
    check(incidence.shape==(2,128) and incidence.dtype==np.uint8 and set(incidence[0].indices)=={7,8} and set(incidence[1].indices)=={9})
    check(np.all(incidence.data==1) and len(FEATURE_NAMES)==42 and len(set(FEATURE_NAMES))==42)
    pool=np.array([[2,1,0,-1],[3,4,-1,-1]],np.int32);lex=np.array([[0,1,-1,-1],[2,3,-1,-1]],np.int16)
    check(np.array_equal(validate_pool(pool,lex,5),[3,2]))
    for bad in (np.array([[1,-1,2,-1],[3,4,-1,-1]],np.int32),np.array([[1,1,2,-1],[3,4,-1,-1]],np.int32)):
        rejects(lambda bad=bad:validate_pool(bad,lex,5))
    badlex=lex.copy();badlex[0,-1]=2;rejects(lambda:validate_pool(pool,badlex,5))
    gold=np.array([1,4],np.int32);indices=np.array([0,1],np.int32);groups=np.array([3,2],np.int32)
    metrics=recall_counts([.5,.5,.5,1.,0.],pool,groups,gold,indices)
    check(metrics['hits_at_1']==0 and metrics['hits_at_10']==2 and metrics['candidate_hits']==2)
    # Query0 tie resolves to catalog0, not pool first position2; query1 ranks3 first.
    check(np.array_equal(flat_labels(pool,gold,indices),[0,1,0,0,1]))
    gold_absent=gold.copy();gold_absent[1]=0
    check(recall_counts([.5,.5,.5,1.,0.],pool,groups,gold_absent,indices)['hits_at_10']==1)
    adapter=local_adapter_class()(incidence,np.ones(128))
    review_ids=np.array([[7,9,0],[8,0,0],[0,0,0],[7,0,0],[9,0,0]],np.int32)
    review_csr=token_presence(review_ids,(review_ids!=0).astype(np.uint8),128)
    before=(incidence.data.copy(),incidence.indices.copy(),incidence.indptr.copy())
    local=adapter.features(review_csr,np.array([0,1],np.int32))
    check(local.shape==(2,16) and all(np.array_equal(a,b) for a,b in zip(before,(incidence.data,incidence.indices,incidence.indptr))))
    # Fake backend verifies only train labels/groups reach Dataset; earliest ties stay frozen.
    class FakeData:
        def __init__(self,x,label,group,**kwargs):
            check(x is train_x and label is train_y and group is train_groups)
    class FakeModel:
        def predict(self,x,**kwargs):check(x is valid_x);return np.array([1.,0.,0.,1.,0.])
        def model_to_string(self,**kwargs):return 'synthetic '+str(kwargs['num_iteration'])
    class FakeLGB:
        __version__='4.6.0';Dataset=FakeData
        @staticmethod
        def train(params,data,num_boost_round,callbacks,**kwargs):
            check(num_boost_round==400 and params['objective']=='lambdarank')
            for iteration in (99,199,399):
                env=type('Env',(),{'iteration':iteration,'model':FakeModel()})();callbacks[0](env)
    train_x=np.zeros((6,42),np.float32);train_y=np.array([1,0,0,0,1,0],np.int8);train_groups=np.array([3,3],np.int32)
    valid_x=np.zeros((5,42),np.float32)
    with contextlib.redirect_stdout(io.StringIO()):
        selected,_=train_ranker(train_x,train_y,train_groups,valid_x,pool,groups,gold,indices,1,Clock(60),lgb_module=FakeLGB)
    check(selected['selected_trees']==100 and selected['model_text']=='synthetic 100' and len(selected['history'])==3)
    # Actual LightGBM learns fabricated relevance; no supplied features or labels.
    import lightgbm as lgb
    train_queries=200;k=16;synthetic_x=rng.normal(size=(train_queries*k,42)).astype(np.float32)
    synthetic_y=np.tile(np.r_[np.zeros(k-1,dtype=np.int8),1],train_queries).astype(np.int8)
    synthetic_x[:,0]=synthetic_y
    validation=rng.normal(size=(16*k,42)).astype(np.float32);validation[:,0]=np.tile(np.r_[np.zeros(k-1),1],16)
    synthetic_pool=np.tile(np.arange(k,dtype=np.int32),(16,1));synthetic_gold=np.full(16,k-1,np.int32)
    check(recall_counts(np.zeros(16*k),synthetic_pool,np.full(16,k),synthetic_gold,np.arange(16))['hits_at_10']==0)
    with contextlib.redirect_stdout(io.StringIO()):
        learned,_=train_ranker(synthetic_x,synthetic_y,np.full(train_queries,k,np.int32),validation,synthetic_pool,np.full(16,k,np.int32),synthetic_gold,np.arange(16),1,Clock(60),checkpoints=(2,4,6),lgb_module=lgb)
    check(learned['best_hits']==16 and learned['selected_trees']==2 and learned['history'][0]['hits_at_1']==16)
    with tempfile.TemporaryDirectory(prefix='synthetic_multiview_ranker_') as temporary:
        path=Path(temporary)/'numeric.json';atomic_json(path,{'checks':checks});check(read(path)['checks']==checks)
        rejects(lambda:atomic_json(path,{}))
        # End-to-end extraction preserves query and candidate order and appends exact frozen local features.
        doc_ids=np.zeros((4,3,4),np.int32)
        for di in range(4):
            for ci in range(3):
                if cv[di,ci]:doc_ids[di,ci,:2]=[7+di,11+ci]
        doc_mask=(doc_ids!=0).astype(np.uint8)
        docs={'input_ids':doc_ids,'attention_mask':doc_mask,'view_valid':cv}
        query_ids=np.zeros((2,5,3),np.int32);query_ids[:,0,:2]=[7,9];query_ids[:,2,0]=12
        query_mask=(query_ids!=0).astype(np.uint8)
        section={'input_ids':query_ids,'attention_mask':query_mask,'view_valid':np.stack((rv,rv))}
        epool=np.array([[3,1,0,-1],[2,0,1,3]],np.int32);elr=np.array([[-1,1,0,-1],[2,0,1,3]],np.int16)
        doc_csr=token_presence(doc_ids,doc_mask,128);extract_adapter=local_adapter_class()(doc_csr,np.ones(128))
        query_vectors=np.stack((q,q));bundles=np.stack((bq,bq));eindices=np.array([1,0],np.int32)
        before_ids=doc_ids.copy();before_queries=query_ids.copy()
        with contextlib.redirect_stdout(io.StringIO()):
            x,xgroups=extract_features(section,eindices,epool,elr,docs,query_vectors,d,bundles,bd,extract_adapter,128,Path(temporary)/'features.npy',Clock(60))
        check(x.shape==(7,42) and np.array_equal(xgroups,[4,3]))
        expected_dense=dense_features(q,d[epool[1]],rv,cv[epool[1]],bq,bd[epool[1]],elr[1])
        expected_local=extract_adapter.features(token_presence(query_ids[1],query_mask[1],128),epool[1])
        check(np.array_equal(x[:4,:26],expected_dense) and np.array_equal(x[:4,26:],expected_local))
        check(np.array_equal(doc_ids,before_ids) and np.array_equal(query_ids,before_queries))
        saved=np.load(Path(temporary)/'features.npy',allow_pickle=False)
        check(np.array_equal(x,saved));del x
        wrong=np.array([[1.,0.]],np.float32)
        rejects(lambda:validate_vectors(wrong,np.array([False]),(1,2),np.dtype('float32')))
        rejects(lambda:validate_vectors(np.array([[.5,0]],np.float32),np.array([True]),(1,2),np.dtype('float32')))
    return {'self_test_passed':True,'checks':checks,'features':len(FEATURE_NAMES),
            'actual_data_used':False,'gpu_used':False,'network_used':False,'synthetic_lightgbm_training':True}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    sub.add_parser('self-test');runp=sub.add_parser('run')
    for name in ('prepared-dir','prepared-sha','encoder-dir','encoder-sha','pools','pools-sha','generic-dir','seal-sha','output-dir'):
        runp.add_argument('--'+name,required=True)
    runp.add_argument('--max-seconds',type=int,default=7200);runp.add_argument('--num-threads',type=int,default=4)
    args=p.parse_args(argv)
    if args.command=='self-test':emit(**self_test())
    else:run(args)


if __name__=='__main__':
    try:main()
    except Exception as exc:
        emit(error_type=type(exc).__name__,error_code=getattr(exc,'code',7))
        raise SystemExit(getattr(exc,'code',7))
