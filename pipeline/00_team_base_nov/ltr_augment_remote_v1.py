"""Root-only remote354 stream receiver and paired fixed400-tree CPU trainer.

build --stream-code CODE --stream-code-sha SHA --source-fd FD --audit-sha SHA
 --acceptance-fingerprint SHA --context JSON --context-sha SHA --output-dir NEW
 --plan JSON --plan-sha SHA --max-seconds N
train --stream-code CODE --stream-code-sha SHA --frame-dir F --frame-sha SHA
 --plan JSON --plan-sha SHA --output-dir NEW --max-seconds N
self-test: tiny fabricated streams + mock feature/model implementations only.
Never uploads/downloads, reads protected archives, or imports old training live code.
"""
from __future__ import annotations
import argparse
import contextlib
import gc
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import signal
import struct
import sys
import tempfile
import time
import numpy as np

sys.dont_write_bytecode=True
ENGINE_SHA='ad9906ca8de1d6d53a235fa623326ddb0f8968195ee723b037767efc098889e5'
CORE_SHA='203d24f6d5c6991464d8de83ad53d1f3457f1a2a2671912495def2d4396917c8'
BATCH_SHA='1fe6ecdedea78fcef68ca87e5145a49f4798cf0bed52a86057713daceef14b4c'
LEGACY_WIDTH,NEW_WIDTH=312,42
GiB=1024**3


class Error(Exception):
    def __init__(self,code=7):self.code=code


def need(v,code=7):
    if not v:raise Error(code)


def canonical(v):return json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def digest(b):return hashlib.sha256(b).hexdigest()
def read_json(p):return json.loads(Path(p).read_bytes())


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()


def record(p):return {'size':Path(p).stat().st_size,'sha256':sha(p)}


def atomic_json(p,v):
    p=Path(p);need(not p.exists(),4);tmp=p.with_name(p.name+'.tmp')
    with tmp.open('xb') as f:f.write(canonical(v)+b'\n');f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)


def load_source(name,path,expected):
    p=Path(path);need(p.is_file() and not p.is_symlink() and sha(p)==expected)
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);sys.modules[name]=m
    with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):spec.loader.exec_module(m)
    need(sha(p)==expected);return m


class Clock:
    def __init__(self,cap):need(type(cap)in(int,float) and 0<cap<=86400,2);self.start=time.monotonic();self.cap=cap;self.last=0
    def check(self):need(time.monotonic()-self.start<self.cap,4)
    def beat(self,**numbers):
        self.check();now=time.monotonic()-self.start
        if now-self.last>=30 or numbers.get('complete'):
            need(all(type(v)in(int,float,bool) and np.isfinite(v) for v in numbers.values()))
            print(json.dumps({'elapsed_seconds':now,**numbers},sort_keys=True),flush=True);self.last=now


def resource_gate(stage,estimated=0,path=None):
    import psutil
    available=psutil.virtual_memory().available;rss=psutil.Process().memory_info().rss
    need(available>=GiB and rss<=(2*GiB if stage=='build' else 9*GiB),9)
    if estimated:need(available>=estimated+GiB,9)
    if path is not None:need(shutil.disk_usage(path).free>=4*GiB,9)


def close_map(v):
    if getattr(v,'_mmap',None)is not None:v._mmap.close()


class Frozen42:
    """Verified ad9906 primitives + unchanged frozen candidate-local adapter.

    Root supplies context paths on the REMOTE host, never source Windows paths.
    No call to the old engine's run()/train_ranker()/extract_features().
    """
    def __init__(self,context,expected_context_sha,clock):
        p=Path(context);need(sha(p)==expected_context_sha);self.config=cfg=read_json(p);self.clock=clock
        need(cfg['version']==1 and cfg['kind']=='ltr_augment_feature_context_v1')
        root=Path(cfg['engine_dir'])
        for name,h in (('rank_multiview_evidence_v1.py',ENGINE_SHA),('candidate_local_evidence.py',CORE_SHA),('candidate_local_evidence_batch.py',BATCH_SHA)):
            need(sha(root/name)==h)
        e=load_source('ltr_augment_frozen42',root/'rank_multiview_evidence_v1.py',ENGINE_SHA);self.e=e
        pm_path=Path(cfg['prepared_dir'])/'multiview_prepared.json';e.verify(pm_path,cfg['prepared_sha']);pm=e.read(pm_path)
        prep=e.source_module('ltr_augment_preparer','prepare_multiview_evidence_v1.py',pm['source_sha256'])
        prepared=prep.load_prepared(cfg['prepared_dir'],cfg['prepared_sha'],sections=('documents','fit','dev'))
        need(prepared['manifest']==pm);self.prepared=prepared;self.pm=pm;self.docs=prepared['documents']
        encoder,files=e.load_encoder(cfg['encoder_dir'],cfg['encoder_sha'],cfg['prepared_sha'])
        need(encoder['identity']['preparer_sha256']==pm['source_sha256'])
        _,generic=e.load_generic(cfg['generic_dir'],cfg['seal_sha'],pm)
        vocab=int(encoder['identity']['vocab_size']);need(vocab==30522);self.vocab=vocab
        csr=e.token_presence(self.docs['input_ids'],self.docs['attention_mask'],vocab)
        from scipy import sparse
        need(sparse.isspmatrix_csr(csr));df=np.bincount(csr.indices,minlength=vocab)
        idf=np.log((len(self.docs['input_ids'])+1.)/(df+1.))+1.
        self.adapter=e.local_adapter_class()(csr,idf);del csr
        self.chunks=np.load(files['documents'],mmap_mode='r',allow_pickle=False)
        e.validate_vectors(self.chunks,self.docs['view_valid'],(50000,3,768),np.dtype('float16'))
        self.reviews={};self.bundle={};self.lex={}
        for split,n in (('fit',16000),('dev',2000)):
            reviews=np.load(files[split],mmap_mode='r',allow_pickle=False)
            e.validate_vectors(reviews,prepared[split]['view_valid'],(n,5,768),np.dtype('float16'));self.reviews[split]=reviews
            self.bundle[split]=e.generic_array(generic[split],n)
            self.lex[split]=e.load_pools(cfg['pools'],cfg['pools_sha'],split,50000)
        self.bundle_docs=e.generic_array(generic['products'],50000)
        self.identity={'context_sha256':expected_context_sha,'engine_sha256':ENGINE_SHA,'core_sha256':CORE_SHA,'batch_sha256':BATCH_SHA,
            'prepared_sha256':cfg['prepared_sha'],'encoder_sha256':cfg['encoder_sha'],'seal_sha256':cfg['seal_sha'],
            'lexical_source_sha256':cfg['pools_sha'],'feature_names':list(e.FEATURE_NAMES),'full_pool_context':400,
            'new_audit_access':False,'test_used':False,'generic_vectors_frozen':True}
    def bind(self,audit,metadata):
        need(audit['alignment']==self.pm['alignment'])
        for split in ('fit','dev'):need(np.array_equal(metadata[split+'_gold'],self.prepared[split]['gold']))
    def features(self,split,row,pool):
        self.clock.check();e=self.e;section=self.prepared[split];source,ranks=self.lex[split]
        lookup={int(d):int(r) for d,r in zip(source[row],ranks[row]) if r>=0}
        need(len(lookup)==400 and set(lookup.values())==set(range(400)))
        lexical=np.array([lookup.get(int(d),-1) for d in pool],np.int16)
        dense=e.dense_features(self.reviews[split][row],self.chunks[pool],section['view_valid'][row],
            self.docs['view_valid'][pool],self.bundle[split][row],self.bundle_docs[pool],lexical)
        q=e.token_presence(section['input_ids'][row],section['attention_mask'][row],self.vocab)
        local=self.adapter.features(q,pool)
        out=np.column_stack((dense,local)).astype(np.float32)
        need(out.shape==(400,42) and bool(np.isfinite(out).all()),6);return out
    def close(self):
        for a in [self.chunks,self.bundle_docs,*self.reviews.values(),*self.bundle.values()]:close_map(a)
        self.prepared=None;self.docs=None;self.adapter=None;self.lex=None;gc.collect()


def parse_metadata(payload,audit,spec):
    need(digest(payload)==audit['metadata']['sha256'] and len(payload)==audit['metadata']['size'])
    with np.load(io.BytesIO(payload),allow_pickle=False) as z:m={k:z[k].copy() for k in z.files}
    need(set(m)=={'fit_pool','dev_pool','fit_gold','dev_gold','fit_rows','fit_positions'})
    for split,n in (('fit',spec.fit),('dev',spec.dev)):
        pool,gold=m[split+'_pool'],m[split+'_gold']
        need(pool.shape==(n,spec.pool) and pool.dtype==np.int32 and gold.shape==(n,) and gold.dtype==np.int32)
        need(bool(((pool>=0)&(pool<spec.catalog)).all()) and bool((np.diff(np.sort(pool,axis=1),axis=1)>0).all()))
    for a in m.values():a.flags.writeable=False
    return m


def consume_stream(source,output_dir,feature_engine,stream_code,expected_audit_sha,expected_acceptance_fingerprint,
                   expected_plan_sha,clock,*,spec=None,gate=resource_gate):
    """One354 frame. Only FINAL end seal permits a frame_manifest.json."""
    s=stream_code;spec=s.PRODUCTION if spec is None else spec
    out=Path(output_dir);need(not out.exists(),4);out.parent.mkdir(parents=True,exist_ok=True)
    gate('build',path=out.parent);h=hashlib.sha256();wire=0
    def read(n,hashed=True):
        nonlocal wire
        b=s.exact(source,n)
        if hashed:h.update(b);wire+=len(b)
        return b
    need(read(len(s.MAGIC))==s.MAGIC)
    def frame():
        size_raw=s.exact(source,4);n=int.from_bytes(size_raw,'little');need(0<n<=1<<20)
        raw=s.exact(source,n);head=json.loads(raw);length=head['payload_bytes'];need(type(length)is int and 0<=length<=s.META_MAX)
        payload=s.exact(source,length);need(digest(payload)==head['payload_sha256'])
        if head['kind']!='end':
            nonlocal wire
            h.update(size_raw+raw+payload);wire+=4+n+length
        return head,payload
    head,payload=frame();need(head['kind']=='metadata' and head['version']==1 and head['audit_sha256']==expected_audit_sha)
    audit=head['audit'];acceptance=head['acceptance']
    need(digest(canonical(audit)+b'\n')==expected_audit_sha and digest(canonical(acceptance))==expected_acceptance_fingerprint)
    need(audit['source_sha256']==sha(s.__file__) and audit['plan_sha256']==expected_plan_sha)
    need(audit['archive']=={'size':spec.archive_size,'sha256':spec.archive_sha})
    need(audit['spec']=={k:getattr(spec,k) for k in ('fit','dev','catalog','pool','width','group','hard','covered')})
    s.check_acceptance(acceptance,audit,expected_audit_sha);metadata=parse_metadata(payload,audit,spec)
    rows,pos=s.select_positions(metadata['fit_pool'],metadata['fit_gold'],spec)
    need(np.array_equal(rows,metadata['fit_rows']) and np.array_equal(pos,metadata['fit_positions']))
    feature_engine.bind(audit,metadata)
    out.mkdir();(out/'audit_metadata.npz').write_bytes(payload)
    width=spec.width+NEW_WIDTH;train_n=spec.covered*spec.group;dev_n=spec.dev*spec.pool
    maps={'fit':np.lib.format.open_memmap(out/'train_features.npy',mode='w+',dtype='<f4',shape=(train_n,width)),
          'dev':np.lib.format.open_memmap(out/'dev_features.npy',mode='w+',dtype='<f4',shape=(dev_n,width))}
    counts={'fit':0,'dev':0};legacy={k:hashlib.sha256() for k in counts};end=None
    try:
        while True:
            clock.check();head,payload=frame()
            if head['kind']=='end':end=head;break
            need(head['kind']=='rows' and head['split']in counts);split=head['split'];i=counts[split]
            query=int(metadata['fit_rows'][i]) if split=='fit' and i<spec.covered else i
            n=spec.group if split=='fit' else spec.pool
            need(i<(spec.covered if split=='fit' else spec.dev) and head['query_row']==query)
            need(head['rows']==n and head['columns']==spec.width and head['dtype']=='<f4' and len(payload)==n*spec.width*4)
            old=np.frombuffer(payload,'<f4').reshape(n,spec.width);need(bool(np.isfinite(old).all()),6)
            pool=metadata[split+'_pool'][query];fresh=feature_engine.features(split,query,pool)
            need(fresh.shape==(spec.pool,NEW_WIDTH) and fresh.dtype==np.float32 and bool(np.isfinite(fresh).all()),6)
            chosen=metadata['fit_positions'][i] if split=='fit' else np.arange(spec.pool)
            target=maps[split][i*n:(i+1)*n];target[:,:spec.width]=old;target[:,spec.width:]=fresh[chosen]
            need(target[:,:spec.width].tobytes()==payload)
            legacy[split].update(payload);counts[split]+=1
            if sum(counts.values())%8==0:gate('build')
            clock.beat(queries=sum(counts.values()),total_queries=spec.covered+spec.dev)
        need(end['complete']is True and end['source_verified']is True and end['stream_sha256']==h.hexdigest() and end['preceding_bytes']==wire)
        need(counts==end['queries']=={'fit':spec.covered,'dev':spec.dev})
        need(end['legacy_slice_sha256']=={k:v.hexdigest() for k,v in legacy.items()})
        need(source.read(1)==b'')
        for a in maps.values():a.flush()
    finally:
        for a in maps.values():close_map(a)
    files={n:record(out/n) for n in ('train_features.npy','dev_features.npy','audit_metadata.npz')}
    manifest={'version':1,'kind':'ltr_augment_frame_v1','complete':True,'source_sha256':sha(__file__),
        'stream_source_sha256':sha(s.__file__),'audit_sha256':expected_audit_sha,'audit':audit,
        'acceptance_fingerprint':expected_acceptance_fingerprint,'acceptance':acceptance,'plan_sha256':expected_plan_sha,
        'feature_context':feature_engine.identity,'files':files,'legacy_slice_sha256':end['legacy_slice_sha256'],
        'shape':{'train':[train_n,width],'dev':[dev_n,width]},'legacy_width':spec.width,'new_width':NEW_WIDTH,
        'dtype':'<f4','dev_used_in_training':False,'internal_validation_used':False,'new_audit_access':False,'test_used':False}
    atomic_json(out/'frame_manifest.json',manifest);return manifest


def fit_one(lgb,train_x,train_y,groups,clock,gate=resource_gate):
    """No DEV inputs/eval_set/early stopping. One fixed400 schedule."""
    need(lgb.__version__=='4.6.0')
    model=lgb.LGBMRanker(objective='lambdarank',metric='None',n_estimators=400,num_leaves=63,
        learning_rate=.035,min_child_samples=30,subsample=1.,colsample_bytree=.9,reg_lambda=1.,
        n_jobs=4,random_state=42,deterministic=True,force_col_wise=True,verbosity=-1)
    stream=sys.stdout
    def beat(env):
        clock.check()
        if (env.iteration+1)%50==0:gate('train')
        with contextlib.redirect_stdout(stream):clock.beat(trees=env.iteration+1,total_trees=400)
    with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
        model.fit(train_x,train_y,group=groups,callbacks=[beat])
    need(model.booster_.current_iteration()==400);return model.booster_


def counts(scores,pool,gold):
    need(scores.shape==pool.shape and len(gold)==len(pool))
    hits1=hits10=covered=0
    for values,ids,label in zip(scores,pool,gold):
        order=np.argsort(-values,kind='stable');top=ids[order[:10]]
        hits1+=int(top[0]==label);hits10+=int(np.any(top==label));covered+=int(np.any(ids==label))
    return {'queries':len(pool),'hits_at_1':hits1,'hits_at_10':hits10,'candidate_hits':covered,'recall_at_10':hits10/len(pool)}


def train_paired(frame_dir,frame_sha,output_dir,stream_code,plan_sha,clock,*,spec=None,lgb=None,gate=resource_gate):
    s=stream_code;spec=s.PRODUCTION if spec is None else spec;root=Path(frame_dir)
    need(sha(root/'frame_manifest.json')==frame_sha);m=read_json(root/'frame_manifest.json')
    need(m['complete']is True and m['kind']=='ltr_augment_frame_v1' and m['plan_sha256']==plan_sha)
    need(m['source_sha256']==sha(__file__) and m['stream_source_sha256']==sha(s.__file__))
    for n,r in m['files'].items():need(n in ('train_features.npy','dev_features.npy','audit_metadata.npz') and record(root/n)==r)
    need(set(m['files'])=={'train_features.npy','dev_features.npy','audit_metadata.npz'})
    out=Path(output_dir);need(not out.exists(),4);out.mkdir(parents=True)
    tx=np.load(root/'train_features.npy',mmap_mode='r',allow_pickle=False)
    need(tx.dtype==np.float32 and tx.shape==(spec.covered*spec.group,spec.width+NEW_WIDTH))
    with np.load(root/'audit_metadata.npz',allow_pickle=False) as z:
        rows=z['fit_rows'];positions=z['fit_positions'];fit_pool=z['fit_pool'];fit_gold=z['fit_gold']
    rr,pp=s.select_positions(fit_pool,fit_gold,spec);need(np.array_equal(rows,rr) and np.array_equal(positions,pp))
    targets=np.zeros(len(tx),np.int32);targets[::spec.group]=1;groups=[spec.group]*spec.covered
    if lgb is None:import lightgbm as lgb
    models={};model_files={}
    try:
        for name,width in (('baseline312',spec.width),('candidate354',spec.width+NEW_WIDTH)):
            clock.check();estimate=len(tx)*width*4*3+spec.dev*spec.pool*width*4*2+1536*1024**2
            gate('train',estimated=estimate)
            booster=fit_one(lgb,tx[:,:width],targets,groups,clock,gate)
            path=out/(name+'.txt');booster.save_model(str(path),num_iteration=400);model_files[name]=record(path)
            del booster;gc.collect();clock.beat(models_frozen=len(model_files))
        atomic_json(out/'models_frozen.json',{'version':1,'models':model_files,'frame_sha256':frame_sha,'plan_sha256':plan_sha,
            'fit_queries_eligible':spec.fit,'fit_positive_groups':spec.covered,'missing_positive_excluded':spec.fit-spec.covered,
            'trees':400,'dev_loaded_for_evaluation':False,'internal_validation_used':False})
    finally:close_map(tx)
    # Single joint evaluation phase after BOTH immutable models have been saved.
    vx=np.load(root/'dev_features.npy',mmap_mode='r',allow_pickle=False)
    need(vx.dtype==np.float32 and vx.shape==(spec.dev*spec.pool,spec.width+NEW_WIDTH))
    with np.load(root/'audit_metadata.npz',allow_pickle=False) as z:pool,gold=z['dev_pool'],z['dev_gold']
    scores={k:np.empty((spec.dev,spec.pool),np.float32) for k in model_files}
    try:
        for name,width in (('baseline312',spec.width),('candidate354',spec.width+NEW_WIDTH)):
            need(record(out/(name+'.txt'))==model_files[name]);model=lgb.Booster(model_file=str(out/(name+'.txt')))
            for start in range(0,spec.dev,32):
                clock.check();end=min(spec.dev,start+32)
                with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
                    values=model.predict(vx[start*spec.pool:end*spec.pool,:width],num_iteration=400,num_threads=4)
                need(np.asarray(values).shape==((end-start)*spec.pool,) and bool(np.isfinite(values).all()),6)
                scores[name][start:end]=np.asarray(values,np.float32).reshape(end-start,spec.pool)
            del model;gc.collect()
    finally:close_map(vx)
    metrics={name:counts(value,pool,gold) for name,value in scores.items()}
    for name,value in scores.items():
        config={'version':1,'kind':'ltr_augment_'+name,'frame_sha256':frame_sha,'plan_sha256':plan_sha,'trees':400,
            'legacy_width':spec.width,'new_width':0 if name=='baseline312' else NEW_WIDTH,
            'alignment':m['audit']['alignment'],'recipe_sha256':m['acceptance']['recipe_sha256'],
            'original_ltr_slot':m['acceptance']['original_ltr_slot'],'replacement_weight':1,'selection_biased_dev':True}
        with (out/(name+'_dev_scores.npz')).open('xb') as f:
            np.savez_compressed(f,pool=pool,scores=value,query_rows=np.arange(spec.dev,dtype=np.int32),
                model_sha256=np.array(model_files[name]['sha256']),checkpoint_sha256=np.array(model_files[name]['sha256']),
                data_hashes_json=np.array(canonical(m['files']).decode()),scoring_config_json=np.array(canonical(config).decode()))
    complete={'version':1,'kind':'ltr_augment_paired_completion_v1','complete':True,'source_sha256':sha(__file__),
        'frame_sha256':frame_sha,'plan_sha256':plan_sha,'models':model_files,'metrics':metrics,
        'files':{n:record(out/n) for n in ('models_frozen.json','baseline312_dev_scores.npz','candidate354_dev_scores.npz')},
        'dev_evaluation_phases':1,'dev_used_in_training':False,'internal_validation_used':False,
        'selection_biased_dev':True,'test_used':False,'new_audit_access':False,'recipe_fusion_executed':False,'csv_created':False}
    atomic_json(out/'completion.json',complete);return complete


def self_test():
    from types import SimpleNamespace
    s=load_source('ltr_augment_stream_test',Path(__file__).with_name('ltr_augment_stream_v1.py'),sha(Path(__file__).with_name('ltr_augment_stream_v1.py')))
    checks=0
    def check(v):
        nonlocal checks
        assert v;checks+=1
    def reject(fn):
        try:fn()
        except (Error,s.Error,ValueError,KeyError):check(True)
        else:check(False)
    clock=SimpleNamespace(check=lambda:None,beat=lambda **k:None);gate=lambda *a,**k:None
    with tempfile.TemporaryDirectory(prefix='ltr_remote_synthetic_') as td:
        root=Path(td);archive,spec,original=s.synthetic_fixture(root)
        audit=s.audit_archive(archive,root/'audit','f'*64,spec=spec);audit_sha=sha(root/'audit/audit.json')
        acceptance=s.synthetic_acceptance(audit,audit_sha);sink=io.BytesIO()
        s.compact_archive(archive,root/'audit',audit_sha,acceptance,sink,spec=spec)
        raw=sink.getvalue();_,meta=s.load_audit(root/'audit',audit_sha,spec)
        class Features:
            identity={'synthetic':True,'full_pool_context':8,'feature_names':['f'+str(i) for i in range(42)]}
            def __init__(self):self.calls=[]
            def bind(self,a,m):check(a==audit and np.array_equal(m['fit_rows'],meta['fit_rows']))
            def features(self,split,row,pool):
                check(len(pool)==8 and not pool.flags.writeable);self.calls.append((split,row,len(pool)))
                # Candidate-background-sensitive fixture: full8 context is different from selected4.
                output=np.broadcast_to(pool[:,None]+float(pool.mean())+np.arange(42)[None,:],(8,42)).astype(np.float32)
                return output
        features=Features()
        frame=consume_stream(io.BytesIO(raw),root/'frame',features,s,audit_sha,digest(canonical(acceptance)),'f'*64,clock,spec=spec,gate=gate)
        check(frame['complete'] and len(features.calls)==spec.covered+spec.dev)
        tx=np.load(root/'frame/train_features.npy',allow_pickle=False);vx=np.load(root/'frame/dev_features.npy',allow_pickle=False)
        expected=np.concatenate([original['fit_features'][r,p] for r,p in zip(meta['fit_rows'],meta['fit_positions'])])
        check(np.array_equal(tx[:,:3],expected));check(np.array_equal(vx[:,:3],original['dev_features'].reshape(-1,3)))
        full=np.arange(8,dtype=np.float32);selected=meta['fit_positions'][0]
        check(np.array_equal(tx[:4,3],full[selected]+full.mean()))
        check(not np.array_equal(tx[:4,3],full[selected]+full[selected].mean()))
        check({p.name for p in (root/'frame').iterdir()}=={'train_features.npy','dev_features.npy','audit_metadata.npz','frame_manifest.json'})
        # Deliberately truncate final seal: incomplete frame cannot be trained.
        reject(lambda:consume_stream(io.BytesIO(raw[:-10]),root/'truncated',Features(),s,audit_sha,digest(canonical(acceptance)),'f'*64,clock,spec=spec,gate=gate))
        check(not(root/'truncated/frame_manifest.json').exists())
        reject(lambda:consume_stream(io.BytesIO(raw),root/'wrong_acceptance',Features(),s,audit_sha,'0'*64,'f'*64,clock,spec=spec,gate=gate))
        trained=[];predict_calls=[];params=[]
        class Booster:
            def __init__(self,width=None,model_file=None):self.width=read_json(model_file)['width'] if model_file else width
            def current_iteration(self):return 400
            def save_model(self,path,num_iteration):
                check(num_iteration==400);Path(path).write_bytes(canonical({'width':self.width}))
            def predict(self,x,num_iteration,num_threads):
                check(len(trained)==2 and num_iteration==400 and num_threads==4)
                predict_calls.append(self.width);return np.asarray(x[:,0] if self.width==3 else x[:,3],np.float32)
        class Ranker:
            def __init__(self,**kw):params.append(kw)
            def fit(self,x,y,**kw):
                check(set(kw)=={'group','callbacks'} and kw['group']==[4]*5)
                check(np.array_equal(y,np.tile([1,0,0,0],5)))
                check(x.shape[0]==20 and x.shape[1]in(3,45));trained.append(x.shape[1]);self.booster_=Booster(width=x.shape[1])
                for cb in kw['callbacks']:cb(SimpleNamespace(iteration=399))
                return self
        fake=SimpleNamespace(__version__='4.6.0',LGBMRanker=Ranker,Booster=Booster)
        result=train_paired(root/'frame',sha(root/'frame/frame_manifest.json'),root/'trained',s,'f'*64,clock,spec=spec,lgb=fake,gate=gate)
        check(trained==[3,45] and predict_calls==[3,45])
        check(all(p['n_estimators']==400 and p['num_leaves']==63 and p['learning_rate']==.035 and p['colsample_bytree']==.9 for p in params))
        check(result['complete'] and result['dev_evaluation_phases']==1 and result['recipe_fusion_executed']is False)
        check(all(v['hits_at_10']==0 for v in result['metrics'].values()))
        check(all((root/'trained'/n).exists() for n in ('baseline312.txt','candidate354.txt','baseline312_dev_scores.npz','candidate354_dev_scores.npz','models_frozen.json')))
        for name in ('baseline312','candidate354'):
            with np.load(root/'trained'/(name+'_dev_scores.npz'),allow_pickle=False) as z:
                check(np.array_equal(z['pool'],meta['dev_pool']) and z['scores'].shape==(2,8))
                check(z['query_rows'].tolist()==[0,1])
        reject(lambda:train_paired(root/'frame','0'*64,root/'never',s,'f'*64,clock,spec=spec,lgb=fake,gate=gate))
        frame_before=record(root/'frame/train_features.npy');check(frame_before==frame['files']['train_features.npy'])
    return {'checks':checks,'provided_data':0,'actual_archive':0,'real_model_training':0,'network':0,'gpu':0}


class Parser(argparse.ArgumentParser):
    def error(self,message):raise Error(2)


def parser():
    p=Parser(description=__doc__);sub=p.add_subparsers(dest='command',required=True,parser_class=Parser);sub.add_parser('self-test')
    for kind in ('build','train'):
        a=sub.add_parser(kind)
        for n in ('stream-code','stream-code-sha','plan','plan-sha','output-dir'):a.add_argument('--'+n,required=True)
        a.add_argument('--max-seconds',required=True,type=int)
        if kind=='build':
            for n in ('audit-sha','acceptance-fingerprint','context','context-sha'):a.add_argument('--'+n,required=True)
            a.add_argument('--source-fd',required=True,type=int)
        else:a.add_argument('--frame-dir',required=True);a.add_argument('--frame-sha',required=True)
    return p


def main(argv=None):
    try:
        a=parser().parse_args(argv)
        if a.command=='self-test':v=self_test()
        else:
            s=load_source('ltr_augment_stream',a.stream_code,a.stream_code_sha)
            need(sha(a.plan)==a.plan_sha and read_json(a.plan)['protocol']==s.PROTOCOL);clock=Clock(a.max_seconds)
            need(hasattr(signal,'setitimer'),2)
            signal.signal(signal.SIGALRM,lambda *args:(_ for _ in ()).throw(Error(4)))
            signal.setitimer(signal.ITIMER_REAL,a.max_seconds)
            if a.command=='build':
                need(a.source_fd>=3,2)
                resource_gate('build')
                with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
                    features=Frozen42(a.context,a.context_sha,clock)
                try:
                    from threadpoolctl import threadpool_limits
                    with os.fdopen(os.dup(a.source_fd),'rb') as source:
                        with threadpool_limits(limits=4):
                            consume_stream(source,a.output_dir,features,s,a.audit_sha,a.acceptance_fingerprint,a.plan_sha,clock)
                finally:features.close()
                v={'frame_complete':1}
            else:
                train_paired(a.frame_dir,a.frame_sha,a.output_dir,s,a.plan_sha,clock);v={'paired_complete':1,'models':2,'trees':400}
        print(json.dumps(v,sort_keys=True));return 0
    except BaseException as e:
        code=getattr(e,'code',1);code=code if type(code)is int and 0<code<256 else 1
        print(json.dumps({'error_code':code},sort_keys=True));return code


if __name__=='__main__':raise SystemExit(main())
