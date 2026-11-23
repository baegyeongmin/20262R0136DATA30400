"""Offline true-five-view MiniLM-L12 grouped cross-encoder. Source-only until PM activation.

train --input-dir P --prepared-sha SHA --model-dir M --run-dir NEW
self-test uses fabricated CPU tensors/arrays, never provided data/assets/GPU.
Only selected DEV-accepted model/devtop10 export; no TEST consumer or submission.
"""
from __future__ import annotations
import argparse
import contextlib
import copy
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import random
import signal
import sys
import time
import numpy as np

sys.dont_write_bytecode = True
os.environ['HF_HUB_OFFLINE'] = '1'; os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
ROOT = Path(__file__).resolve().parent
T0 = time.monotonic()
PLAN_FILE = 'GPU_CE_FIVE_VIEW_V1_PLAN.json'
PLAN_SHA = '74e928b00961adc4d9716665dc4bee8c02031d6ee6c533d562ddbd1443451d2f'
MODEL = 'cross-encoder/ms-marco-MiniLM-L12-v2'
REVISION = '7b0235231ca2674cb8ca8f022859a6eba2b1c968'
WEIGHTS_SHA = '1ed84b90cdf3518f76ec9bb93a16f97887eea7c4e7ee5dfb03cc297e394fbbc3'
WEIGHTS_SIZE = 133469020
METADATA_SHA = '15c4b6f0af8bbe00e95c8ef5c63526c0897c4924d91aa3c870af0c93bf093846'
BACKEND_POLICY = 'native_PyTorch_SDPA_all_backends_enabled_no_deterministic_requirement'
PINS = {'transformers':'4.57.3','huggingface-hub':'0.36.2','tokenizers':'0.22.2','safetensors':'0.8.0'}
WORLD, VIEWS, QLEN, DLEN, PAIR_LEN = 2, 5, 128, 124, 256
TRAIN, VALID, FIT, DEV, CATALOG, DEPTH = 14400, 1600, 16000, 2000, 50000, 50
ACCUM, GROUP, EPOCH_ATTEMPTS, TOTAL_ATTEMPTS = 16, 8, 450, 900
INFERENCE_BATCH, INFERENCE_PAIRS, CHILD_CAP, BASELINE = 64, 6664500, 31800, .7465
SPECIAL = {'pad':0,'cls':101,'sep':102,'unk':100,'mask':103}
STAGE = 0


class Error(Exception):
    def __init__(self, code=7): self.code = code


def need(value, code=7):
    if not value: raise Error(code)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''): h.update(b)
    return h.hexdigest()


def valid_sha(s): return isinstance(s,str) and len(s)==64 and all(c in '0123456789abcdef' for c in s)


def atomic_json(path,value,replace=False):
    path=Path(path); need(replace or not path.exists(),4); tmp=path.with_name(path.name+'.tmp')
    with tmp.open('x',encoding='utf8') as f:
        json.dump(value,f,sort_keys=True,indent=2,allow_nan=False); f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)


def plan_check():
    need(sha(ROOT/PLAN_FILE)==PLAN_SHA)
    p=json.loads((ROOT/PLAN_FILE).read_bytes())
    need(p['training']['total_attempts']==900 and p['training']['gradient_accumulation']==16
        and p['resource']['child_seconds']==31800 and p['packing']['pair_length']==256)
    return p


def load_inputs(args,sections):
    """Only the approved portable preparer is imported, after manifest/source checks."""
    path=Path(args.input_dir)/'ce_five_view_prepared.json'
    need(valid_sha(args.prepared_sha) and sha(path)==args.prepared_sha)
    manifest=json.loads(path.read_bytes()); expected=manifest['source_sha256']
    source=ROOT/'prepare_ce_five_view_v1.py';need(valid_sha(expected) and sha(source)==expected)
    spec=importlib.util.spec_from_file_location('ce_five_view_prepared_loader',source)
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    need(sha(source)==expected)
    value=module.load_prepared(args.input_dir,args.prepared_sha,PLAN_SHA,sections=tuple(sections))
    need(set(value)=={'manifest',*sections} and value['manifest']==manifest)
    need(manifest['plan_sha256']==PLAN_SHA and manifest['audit_used'] is False and manifest['test_used'] is False)
    return value


def pack_pairs(queries,documents,query_indices,document_indices,view_indices,special):
    """Content arrays -> nativeBERT [CLS]review[SEP]doc[SEP]pad256, no rebudgeting."""
    need(special==SPECIAL)
    qi,di,vi=(np.asarray(a,dtype=np.int64) for a in (query_indices,document_indices,view_indices))
    need(qi.ndim==di.ndim==vi.ndim==1 and qi.shape==di.shape==vi.shape and len(qi)>0)
    need(bool(((vi>=0)&(vi<VIEWS)).all()))
    need(bool(((qi>=0)&(qi<len(queries['input_ids']))).all()) and bool(((di>=0)&(di<len(documents['input_ids']))).all()))
    q=queries['input_ids'][qi,vi]; qm=queries['attention_mask'][qi,vi]
    d=documents['input_ids'][di]; dm=documents['attention_mask'][di]
    qn=qm.sum(1).astype(np.int64);dn=dm.sum(1).astype(np.int64)
    need(q.shape==(len(qi),QLEN) and d.shape==(len(qi),DLEN))
    pos=np.broadcast_to(np.arange(PAIR_LEN),(len(qi),PAIR_LEN)); ds=qn[:,None]+2
    qvalues=np.take_along_axis(q,np.clip(pos-1,0,QLEN-1),1)
    dvalues=np.take_along_axis(d,np.clip(pos-ds,0,DLEN-1),1)
    qwhere=(pos>=1)&(pos<=qn[:,None]);dwhere=(pos>=ds)&(pos<ds+dn[:,None])
    ids=np.where(qwhere,qvalues,np.where(dwhere,dvalues,0)).astype(np.int64)
    final=qn+dn+2;rows=np.arange(len(qi));ids[:,0]=special['cls'];ids[rows,qn+1]=special['sep'];ids[rows,final]=special['sep']
    attention=(pos<=final[:,None]).astype(np.int64)
    types=(dwhere|(pos==final[:,None])).astype(np.int64)
    need(bool((final<PAIR_LEN).all()))
    return {'input_ids':ids,'attention_mask':attention,'token_type_ids':types}


def mean_view_logits(logits,valid,candidates):
    import torch
    need(valid.ndim==2 and valid.shape[1]==VIEWS and bool(((valid==0)|(valid==1)).all()) and bool(valid.any(1).all()))
    need(logits.numel()==len(valid)*candidates*VIEWS)
    x=logits.float().reshape(len(valid),candidates,VIEWS)
    return (x*valid[:,None,:].float()).sum(-1)/valid.sum(-1).float()[:,None]


def grouped_loss(logits,valid,candidates=GROUP):
    import torch
    scores=mean_view_logits(logits,valid,candidates)
    return torch.nn.functional.cross_entropy(scores,torch.zeros(len(valid),dtype=torch.long,device=scores.device))


def pair_tensors(packed,device):
    import torch
    return {k:torch.as_tensor(v,device=device) for k,v in packed.items()}


def sync(device):
    import torch
    if device.type=='cuda':torch.cuda.synchronize(device)


def reduce_number(value,device,minimum=False):
    import torch
    import torch.distributed as dist
    if not dist.is_initialized():return float(value)
    x=torch.tensor(float(value),device=device,dtype=torch.float64)
    dist.all_reduce(x,op=dist.ReduceOp.MIN if minimum else dist.ReduceOp.MAX);return float(x)


def gather(value):
    import torch.distributed as dist
    if not dist.is_initialized():return [value]
    out=[None]*WORLD;dist.all_gather_object(out,value);return out


def barrier():
    import torch.distributed as dist
    if dist.is_initialized():dist.barrier()


def seed_all(seed=42):
    import torch
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)


def rng_state(cuda=True):
    import torch
    return {'python':random.getstate(),'numpy':np.random.get_state(),'cpu':torch.get_rng_state().clone(),
        'cuda':torch.cuda.get_rng_state_all() if cuda else []}


def restore_rng(value):
    import torch
    random.setstate(value['python']);np.random.set_state(value['numpy']);torch.set_rng_state(value['cpu'])
    if value['cuda']:torch.cuda.set_rng_state_all(value['cuda'])


def state_cpu(model):return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}


def state_digest(state):
    h=hashlib.sha256()
    for k in sorted(state):
        v=state[k].detach().cpu().contiguous();h.update(k.encode());h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode());h.update(v.numpy().tobytes())
    return h.hexdigest()


def reset_profile_state(encoder,pristine,initial_rng,expected_hash):
    encoder.load_state_dict(pristine,strict=True);restore_rng(initial_rng);encoder.eval()
    need(state_digest(state_cpu(encoder))==expected_hash)


def model_metadata_check(metadata,snapshot):
    need(metadata['version']==1 and metadata['model']=={'id':MODEL,'revision':REVISION})
    files=metadata['files'];names={'config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json','vocab.txt','model.safetensors'}
    need(set(files)==names and files['model.safetensors']=={'sha256':WEIGHTS_SHA,'size':WEIGHTS_SIZE})
    snapshot=Path(snapshot);extras={p.name for p in snapshot.iterdir()}-names
    need(extras.issubset({'model_metadata.json'}))
    if extras:need(sha(snapshot/'model_metadata.json')==METADATA_SHA and json.loads((snapshot/'model_metadata.json').read_bytes())==metadata)
    for name,rec in files.items():
        path=snapshot/name;need(path.is_file() and not path.is_symlink() and type(rec['size']) is int and rec['size']>0 and valid_sha(rec['sha256']))
        need(path.stat().st_size==rec['size'] and sha(path)==rec['sha256'])


def loaded_model_check(model,info,production=True):
    need(not info['missing_keys'] and not info['unexpected_keys'] and not info['mismatched_keys'])
    need(model.config.num_labels==1 and hasattr(model,'classifier') and model.classifier.weight.shape[0]==1)
    if production:
        c=model.config
        need(c.model_type=='bert' and c.hidden_size==384 and c.num_hidden_layers==12 and c.num_attention_heads==12
            and c.intermediate_size==1536 and c.vocab_size==30522 and model.classifier.weight.shape==(1,384))


def load_model(snapshot,metadata,device):
    model_metadata_check(metadata,snapshot)
    from transformers import AutoModelForSequenceClassification
    model,info=AutoModelForSequenceClassification.from_pretrained(str(snapshot),local_files_only=True,
        output_loading_info=True,ignore_mismatched_sizes=False)
    loaded_model_check(model,info)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model.config.use_cache=False;model.to(device);return model


def configure_cuda(device):
    import torch
    need(os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8',2)
    need(torch.cuda.device_count()==2 and 'T4' in torch.cuda.get_device_name(device),5)
    need(all(importlib.metadata.version(k)==v for k,v in PINS.items()),5)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.enable_flash_sdp(True);torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_cudnn_sdp(True);torch.backends.cuda.enable_math_sdp(True)
    torch.use_deterministic_algorithms(False)


def lr_multiplier(applied):
    next_update=applied+1
    return next_update/90 if next_update<=90 else max(0.,(900-next_update)/810)


def optimizer_new(model,device):
    import torch
    optimizer=torch.optim.AdamW(model.parameters(),lr=2e-5,weight_decay=.01,betas=(.9,.999),eps=1e-8)
    scaler=torch.amp.GradScaler(device.type,enabled=True)
    return optimizer,scaler


def applied_update(model,optimizer,scaler,device):
    import torch
    scaler.unscale_(optimizer);norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
    finite=reduce_number(float(bool(torch.isfinite(norm))),device,minimum=True)==1.
    if finite:scaler.step(optimizer);scaler.update()
    else:scaler.update(new_scale=max(1.,float(scaler.get_scale())/2))
    return finite


def train_attempt(model,optimizer,scaler,fit,documents,positions,epoch,applied,rank,device,special,clock):
    """One attempt=16 local queries x40pairs, global32 queries; loss/16 then DDP mean."""
    import torch
    need(len(positions)==32)
    model.train();optimizer.zero_grad(set_to_none=True)
    for group in optimizer.param_groups:group['lr']=2e-5*lr_multiplier(applied)
    loss_sum=0.;sync(device);begin=time.monotonic()
    for position in positions[rank::WORLD]:
        clock.check();q=int(fit['train_indices'][position])
        candidates=np.r_[fit['gold_catalog_index'][q],fit['train_negatives'][epoch,position]]
        qi=np.full(GROUP*VIEWS,q,np.int64);di=np.repeat(candidates,VIEWS);vi=np.tile(np.arange(VIEWS),GROUP)
        inputs=pair_tensors(pack_pairs(fit,documents,qi,di,vi,special),device)
        # Last local query alone synchronizes all accumulated gradients.
        last=position==positions[rank::WORLD][-1]
        context=model.no_sync() if hasattr(model,'no_sync') and not last else contextlib.nullcontext()
        with context:
            with torch.autocast(device.type,dtype=torch.float16,enabled=device.type=='cuda'):
                logits=model(**inputs).logits.squeeze(-1)
                valid=torch.as_tensor(fit['view_valid'][q:q+1],device=device)
                loss=grouped_loss(logits,valid)
            need(reduce_number(float(bool(torch.isfinite(loss))),device,minimum=True)==1.,6)
            loss_sum+=float(loss.detach());scaler.scale(loss/ACCUM).backward()
    update=applied_update(model,optimizer,scaler,device);sync(device)
    return {'applied':int(update),'loss':loss_sum/ACCUM,'seconds':time.monotonic()-begin}


def query_schedules(fit):
    need(fit['train_indices'].shape==(TRAIN,) and fit['train_negatives'].shape==(2,TRAIN,7))
    need(np.array_equal(fit['train_indices'],np.flatnonzero(fit['internal_validation']==0)))
    need(int(fit['internal_validation'].sum())==VALID)
    rng=np.random.default_rng(42)
    return [rng.permutation(TRAIN).reshape(EPOCH_ATTEMPTS,32) for _ in range(2)]


def score_rows(model,queries,documents,indices,candidates,device,special,clock):
    """All5views, fixed64pair batches; returns only in-process float32 product logits."""
    import torch
    indices=np.asarray(indices,np.int64);pool=candidates[indices]
    need(pool.shape==(len(indices),DEPTH))
    qi=np.repeat(indices,DEPTH*VIEWS);di=np.repeat(pool.reshape(-1),VIEWS);vi=np.tile(np.arange(VIEWS),len(indices)*DEPTH)
    raw=np.empty(len(qi),np.float32);model.eval()
    with torch.inference_mode():
        for start in range(0,len(qi),INFERENCE_BATCH):
            clock.check();stop=start+INFERENCE_BATCH
            inputs=pair_tensors(pack_pairs(queries,documents,qi[start:stop],di[start:stop],vi[start:stop],special),device)
            with torch.autocast(device.type,dtype=torch.float16,enabled=device.type=='cuda'):
                logits=model(**inputs).logits.float().squeeze(-1)
            need(bool(torch.isfinite(logits).all()),6);raw[start:start+len(logits)]=logits.cpu().numpy()
    valid=queries['view_valid'][indices].astype(np.float32)
    need(bool((valid.sum(1)>0).all()))
    return (raw.reshape(len(indices),DEPTH,VIEWS)*valid[:,None,:]).sum(-1,dtype=np.float32)/valid.sum(1)[:,None]


def inference_profile(model,fit,documents,rank,device,special,clock):
    chosen=fit['train_indices'][:32];indices=np.array_split(chosen,WORLD)[rank];cycles=[]
    for cycle in range(3):
        barrier();sync(device);start=time.monotonic()
        scores=score_rows(model,fit,documents,indices,fit['clean_top50'],device,special,clock)
        buffer=io.BytesIO();np.save(buffer,scores,allow_pickle=False);raw=buffer.getvalue();sync(device)
        cycles.append({'seconds':time.monotonic()-start,'pairs':len(indices)*DEPTH*VIEWS,
            'serialized_bytes':len(raw),'scores_sha256':hashlib.sha256(raw).hexdigest()})
    rows=gather({'rank':rank,'cycles':cycles})
    rates=[sum(r['cycles'][c]['pairs'] for r in rows)/max(r['cycles'][c]['seconds'] for r in rows) for c in range(3)]
    return min(rates),{'ranks':rows,'aggregate_pairs_per_second':rates,'minimum_pairs_per_second':min(rates),
        'packing_transfers_serialization_included':True,'fit_train_only':True,'quality_evaluated':False,
        'score_hash_equality_required':False,'attention_backend_policy':BACKEND_POLICY}


def budget(profile_times,rate,elapsed):
    need(len(profile_times)==6 and all(math.isfinite(t) and t>0 for t in profile_times) and math.isfinite(rate) and rate>0)
    forecast=elapsed+1.5*(TOTAL_ATTEMPTS*max(profile_times[3:])+INFERENCE_PAIRS/rate)+900
    return {'cold_step_seconds':profile_times[:3],'steady_step_seconds':profile_times[3:],
        'maximum_steady_train_seconds':max(profile_times[3:]),'minimum_two_gpu_pairs_per_second':rate,
        'training_attempts_budgeted':900,'inference_pairs_budgeted':6664500,'elapsed_seconds':elapsed,
        'factor':1.5,'reserve_seconds':900,'projected_total_seconds':forecast,'child_seconds':31800,'feasible':forecast<=31800}


class Clock:
    def elapsed(self):return time.monotonic()-T0
    def check(self):need(self.elapsed()<CHILD_CAP,4)


def metrics_from_counts(counts):
    n,r1,r10,covered=(int(v) for v in counts)
    need(n>0 and 0<=r1<=r10<=covered<=n)
    return {'queries':n,'hits_at_1':r1,'hits_at_10':r10,'candidate_hits_at_50':covered,
        'recall_at_1':r1/n,'recall_at_10':r10/n,'candidate_recall_at_50':covered/n}


def accepted_dev(metric):
    need(metric['queries']==DEV and metric['recall_at_10']==metric['hits_at_10']/DEV)
    return metric['hits_at_10']>1493


def evaluate(model,queries,documents,positions,candidates,rank,device,special,clock):
    import torch
    import torch.distributed as dist
    positions=np.asarray(positions,np.int64);owned=np.array_split(positions,WORLD)[rank]
    scores=score_rows(model,queries,documents,owned,candidates,device,special,clock)
    order=np.argsort(-scores,axis=1,kind='stable')[:,:10]
    top=np.take_along_axis(candidates[owned],order,axis=1).astype(np.int32)
    gold=queries['gold_catalog_index'][owned]
    counts=torch.tensor([len(owned),np.sum(top[:,0]==gold),np.sum(np.any(top==gold[:,None],1)),
        np.sum(np.any(candidates[owned]==gold[:,None],1))],dtype=torch.int64,device=device)
    dist.all_reduce(counts)
    need(int(counts[0])==len(positions))
    metric=metrics_from_counts(counts)
    return metric,top


def selected_epoch(history):
    need([r['epoch'] for r in history]==[0,1,2])
    return max(range(3),key=lambda i:history[i]['recall_at_10'])


def run(args):
    global STAGE
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    rank=int(os.environ.get('RANK','-1'));local=int(os.environ.get('LOCAL_RANK','-1'))
    need(rank in(0,1) and local==rank and os.environ.get('WORLD_SIZE')=='2',2)
    device=torch.device('cuda',local);torch.cuda.set_device(device);dist.init_process_group('nccl')
    clock=Clock();out=Path(args.run_dir);identity={};train={'attempted':0,'applied':0,'skipped':0,'consecutive_skips':0};profile={}
    def progress(**extra):
        if rank==0:atomic_json(out/'progress.json',{**identity,'stage':STAGE,'elapsed_seconds':clock.elapsed(),'training':train.copy(),**extra},replace=True)
    signal.signal(signal.SIGTERM,lambda signum,frame:(_ for _ in ()).throw(Error(4)))
    try:
        STAGE=1;plan_check();configure_cuda(device)
        data=load_inputs(args,('documents','fit'));manifest=data['manifest'];documents,fit=data['documents'],data['fit']
        special=manifest['tokenizer_proof']['special_ids'];need(special==SPECIAL)
        need(manifest['tokenizer_proof']['vocab_size']==30522)
        schedules=query_schedules(fit);validation=np.flatnonzero(fit['internal_validation']==1)
        identity={'version':1,'kind':'ce_five_view_run_v1','trainer_sha256':sha(__file__),
            'preparer_sha256':manifest['source_sha256'],'plan_sha256':PLAN_SHA,'prepared_sha256':args.prepared_sha,
            'pretrained_weights_sha256':WEIGHTS_SHA,'audit_used':False,'test_used':False,'selection_biased_dev':True,
            'teacher_used':False,'five_view_joint_crossattention':True,'attention_backend_policy':BACKEND_POLICY}
        if rank==0:need(not out.exists(),4);out.mkdir(parents=True)
        barrier();progress(phase='loading')
        STAGE=2;seed_all();encoder=load_model(args.model_dir,manifest['model_metadata'],device)
        pristine=state_cpu(encoder);pristine_hash=state_digest(pristine);seed_all();initial_rng=rng_state()
        wrapped=DDP(encoder,device_ids=[local],output_device=local,broadcast_buffers=False,find_unused_parameters=False)
        STAGE=3;profile_opt,profile_scaler=optimizer_new(wrapped,device);profile_applied=profile_skipped=0;times=[]
        for batch in schedules[0][:6]:
            result=train_attempt(wrapped,profile_opt,profile_scaler,fit,documents,batch,0,profile_applied,rank,device,special,clock)
            profile_applied+=result['applied'];profile_skipped+=1-result['applied']
            times.append(reduce_number(result['seconds'],device))
            statuses=gather((profile_applied,profile_skipped,float(profile_scaler.get_scale())));need(len(set(statuses))==1)
            progress(phase='isolated_profile',profile_attempted=len(times),profile_applied=profile_applied,profile_skipped=profile_skipped)
        need(profile_applied>0,6)
        profile_opt.zero_grad(set_to_none=True);del profile_opt,profile_scaler
        reset_profile_state(encoder,pristine,initial_rng,pristine_hash)
        rate,infer=inference_profile(wrapped,fit,documents,rank,device,special,clock)
        reset_profile_state(encoder,pristine,initial_rng,pristine_hash)
        optimizer,scaler=optimizer_new(wrapped,device)
        profile={**budget(times,rate,reduce_number(clock.elapsed(),device)), 'isolated_discarded_attempts':6,
            'isolated_applied':profile_applied,'isolated_skipped':profile_skipped,'pristine_state_sha256':pristine_hash,
            'weights_rng_optimizer_scaler_reset':True,'inference':infer,'quality_evaluated':False,'attention_backend_policy':BACKEND_POLICY}
        progress(phase='resource_gate',resource=profile);need(profile['feasible'],5)
        STAGE=4;history=[];best_state=pristine;best_r10=-1.;best_epoch=0
        metric,_=evaluate(wrapped,fit,documents,validation,fit['clean_top50'],rank,device,special,clock)
        history.append({'epoch':0,**metric});best_r10=metric['recall_at_10'];progress(phase='internal_epoch0',internal_history=history)
        for epoch in range(2):
            STAGE=5
            for batch in schedules[epoch]:
                clock.check();result=train_attempt(wrapped,optimizer,scaler,fit,documents,batch,epoch,train['applied'],rank,device,special,clock)
                train['attempted']+=1;train['applied']+=result['applied'];train['skipped']+=1-result['applied']
                train['consecutive_skips']=0 if result['applied'] else train['consecutive_skips']+1
                statuses=gather((train['attempted'],train['applied'],train['skipped'],float(scaler.get_scale())))
                need(len(set(statuses))==1 and train['consecutive_skips']<8,6)
                if train['attempted']%25==0:progress(phase='training',epoch=epoch+1,mean_local_micro_loss=result['loss'])
            need(train['attempted']==(epoch+1)*EPOCH_ATTEMPTS)
            STAGE=6;metric,_=evaluate(wrapped,fit,documents,validation,fit['clean_top50'],rank,device,special,clock)
            history.append({'epoch':epoch+1,**metric})
            if metric['recall_at_10']>best_r10:best_r10=metric['recall_at_10'];best_epoch=epoch+1;best_state=state_cpu(encoder)
            progress(phase='internal_selection',internal_history=history)
        need(train['attempted']==900 and train['applied']>0 and best_epoch==selected_epoch(history))
        STAGE=7;encoder.load_state_dict(best_state,strict=True);encoder.eval()
        dev=load_inputs(args,('dev',))['dev'];baseline=float(np.mean(np.any(dev['incumbent_top50'][:,:10]==dev['gold_catalog_index'][:,None],1)))
        need(baseline==BASELINE)
        dev_metric,local_top=evaluate(wrapped,dev,documents,np.arange(DEV),dev['incumbent_top50'],rank,device,special,clock)
        accepted=accepted_dev(dev_metric);exports={}
        if accepted:
            pieces=gather(local_top)
            if rank==0:
                top=np.concatenate(pieces);need(top.shape==(DEV,10) and top.dtype==np.int32)
                need(bool(((top>=0)&(top<CATALOG)).all()) and bool((np.diff(np.sort(top,axis=1),axis=1)>0).all()))
                with (out/'dev_top10.npy').open('xb') as f:np.save(f,top,allow_pickle=False)
                torch.save(best_state,out/'selected_encoder.pt')
                exports={name:{'size':(out/name).stat().st_size,'sha256':sha(out/name)} for name in ('dev_top10.npy','selected_encoder.pt')}
        STAGE=8;clock.check();need(sha(__file__)==identity['trainer_sha256'] and sha(ROOT/PLAN_FILE)==PLAN_SHA)
        if rank==0:
            atomic_json(out/'completion.json',{**identity,'complete':True,'accepted':accepted,'selected_epoch':best_epoch,
                'selected_state_sha256':state_digest(best_state),'internal_history':history,'original_dev':dev_metric,
                'parent_dev_recall_at_10':baseline,'original_dev_passes':1,'training':train,'resource_profile':profile,
                'exports':exports,'conditional_test_consumer_implemented':False,'csv_created':False,'public_submission':False,
                'elapsed_seconds':clock.elapsed()})
            print(json.dumps({'complete':True,'accepted':accepted,'selected_epoch':best_epoch,'dev_recall_at_10':dev_metric['recall_at_10']}),flush=True)
        barrier()
    except BaseException as error:
        code=getattr(error,'code',1);code=code if type(code)is int and 0<code<256 else 1
        if rank==0 and out.is_dir() and not (out/'completion.json').exists():
            atomic_json(out/'completion.json',{**identity,'complete':False,'accepted':None,'stage':STAGE,'error_code':code,
                'error_type':type(error).__name__,'training':train,'resource_profile':profile,'elapsed_seconds':clock.elapsed()})
        raise
    finally:
        if dist.is_initialized():dist.destroy_process_group()


def self_test():
    import torch
    import tempfile
    from types import SimpleNamespace
    from unittest import mock
    torch.set_num_threads(1);checks=0
    def check(v):
        nonlocal checks
        need(v);checks+=1
    def reject(call):
        nonlocal checks
        try:call()
        except (Error,ValueError,TypeError):checks+=1
        else:raise AssertionError('missing synthetic refusal')
    q={'input_ids':np.zeros((2,5,128),np.int32),'attention_mask':np.zeros((2,5,128),np.uint8)}
    d={'input_ids':np.zeros((3,124),np.int32),'attention_mask':np.zeros((3,124),np.uint8)}
    q['input_ids'][0,0,:3]=[11,12,13];q['attention_mask'][0,0,:3]=1;d['input_ids'][1,:2]=[21,22];d['attention_mask'][1,:2]=1
    packed=pack_pairs(q,d,[0],[1],[0],SPECIAL)
    check(packed['input_ids'][0,:8].tolist()==[101,11,12,13,102,21,22,102])
    check(packed['token_type_ids'][0,:9].tolist()==[0,0,0,0,0,1,1,1,0])
    check(packed['attention_mask'][0].sum()==8 and (packed['input_ids'][0,8:]==0).all())
    q['input_ids'][1,4]=np.arange(200,328);q['attention_mask'][1,4]=1;d['input_ids'][2]=np.arange(500,624);d['attention_mask'][2]=1
    full=pack_pairs(q,d,[1],[2],[4],SPECIAL)
    check(full['attention_mask'].sum()==255 and full['input_ids'][0,254]==102 and full['input_ids'][0,255]==0)
    check((full['token_type_ids'][0,130:255]==1).all() and full['token_type_ids'][0,255]==0)
    empty=pack_pairs(q,d,[0],[1],[1],SPECIAL);check(empty['input_ids'][0,:5].tolist()==[101,102,21,22,102])
    reject(lambda:pack_pairs(q,d,[0],[1],[5],SPECIAL))
    reject(lambda:pack_pairs(q,d,[-1],[1],[0],SPECIAL))
    reject(lambda:pack_pairs(q,d,[0],[-1],[0],SPECIAL))
    logits=torch.arange(40,dtype=torch.float32,requires_grad=True);valid=torch.tensor([[1,0,1,1,0]],dtype=torch.uint8)
    means=mean_view_logits(logits,valid,8);check(torch.equal(means[0],logits.reshape(8,5)[:,[0,2,3]].mean(1)))
    loss=grouped_loss(logits,valid);loss.backward();check(torch.isfinite(loss) and logits.grad is not None)
    check(bool((logits.grad.reshape(8,5)[:,[1,4]]==0).all()))
    reject(lambda:mean_view_logits(logits,torch.zeros(1,5),8))
    check(lr_multiplier(0)==1/90 and lr_multiplier(89)==1 and lr_multiplier(899)==0)
    check(lr_multiplier(449)>lr_multiplier(450)>0)
    profile=budget([99,2,1,.4,.6,.5],1000,100)
    check(profile['maximum_steady_train_seconds']==.6 and profile['projected_total_seconds']==100+1.5*(900*.6+6664500/1000)+900)
    check(profile['feasible'] and not budget([99,2,1,100,100,100],1,100)['feasible'])
    history=[{'epoch':i,'recall_at_10':.5} for i in range(3)];check(selected_epoch(history)==0)
    history[1]['recall_at_10']=.6;check(selected_epoch(history)==1)
    exact=metrics_from_counts([2000,500,1493,1800]);check(exact['recall_at_10']==BASELINE and not accepted_dev(exact))
    check(accepted_dev(metrics_from_counts([2000,500,1494,1800])))
    model=torch.nn.Linear(2,1);optimizer,scaler=optimizer_new(model,torch.device('cpu'))
    optimizer.zero_grad();value=model(torch.ones(1,2)).square().sum();scaler.scale(value).backward()
    before=state_cpu(model);check(applied_update(model,optimizer,scaler,torch.device('cpu')))
    check(state_digest(state_cpu(model))!=state_digest(before))
    optimizer.zero_grad();value=(model(torch.ones(1,2))*float('nan')).sum();scaler.scale(value).backward()
    before=state_cpu(model);check(not applied_update(model,optimizer,scaler,torch.device('cpu')))
    check(state_digest(state_cpu(model))==state_digest(before))
    initial=state_cpu(model);seed_all();rng=rng_state(cuda=False);expected=torch.rand(3);torch.rand(10);model.weight.data.add_(1)
    model.load_state_dict(initial);restore_rng(rng);check(torch.equal(torch.rand(3),expected) and state_digest(state_cpu(model))==state_digest(initial))
    info={'missing_keys':[],'unexpected_keys':[],'mismatched_keys':[]};fake=SimpleNamespace(config=SimpleNamespace(num_labels=1),classifier=SimpleNamespace(weight=torch.zeros(1,2)))
    loaded_model_check(fake,info,production=False);checks+=1
    reject(lambda:loaded_model_check(fake,{**info,'missing_keys':['classifier.weight']},production=False))
    reject(lambda:loaded_model_check(fake,{**info,'unexpected_keys':['head.weight']},production=False))
    reject(lambda:loaded_model_check(fake,{**info,'mismatched_keys':['classifier.weight']},production=False))
    # Actual reset helper after genuine CPU training restores stochastic stream
    # and weights; brand-new optimizer/scaler contain no isolated profile state.
    stochastic=torch.nn.Sequential(torch.nn.Dropout(.2),torch.nn.Linear(2,1));pristine=state_cpu(stochastic)
    seed_all();saved_rng=rng_state(cuda=False);expected_draw=torch.rand(5);restore_rng(saved_rng)
    opt_profile,scale_profile=optimizer_new(stochastic,torch.device('cpu'))
    for _ in range(3):
        opt_profile.zero_grad();loss=stochastic(torch.ones(3,2)).square().mean();scale_profile.scale(loss).backward()
        need(applied_update(stochastic,opt_profile,scale_profile,torch.device('cpu')))
    check(len(opt_profile.state)>0 and state_digest(state_cpu(stochastic))!=state_digest(pristine))
    reset_profile_state(stochastic,pristine,saved_rng,state_digest(pristine))
    check(torch.equal(torch.rand(5),expected_draw) and not stochastic.training)
    opt_fresh,scale_fresh=optimizer_new(stochastic,torch.device('cpu'))
    check(len(opt_fresh.state)==0 and scale_fresh.get_scale()==65536 and state_digest(state_cpu(stochastic))==state_digest(pristine))
    # Real strict loading seam with fabricated six-file metadata and a mocked
    # HF model: no actual tokenizer/config/weight asset or network is used.
    with tempfile.TemporaryDirectory(prefix='ce_five_view_assets_synthetic_') as temp:
        folder=Path(temp);records={}
        for name in ('config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json','vocab.txt','model.safetensors'):
            path=folder/name;path.write_bytes(b'synthetic-only');records[name]={'size':path.stat().st_size,'sha256':sha(path)}
        metadata={'version':1,'model':{'id':MODEL,'revision':REVISION},'files':records};calls=[]
        class FakeHF:
            def __init__(self):
                self.classifier=SimpleNamespace(weight=torch.zeros(1,384))
                self.config=SimpleNamespace(num_labels=1,model_type='bert',hidden_size=384,num_hidden_layers=12,num_attention_heads=12,intermediate_size=1536,vocab_size=30522)
            def gradient_checkpointing_enable(self,**kw):calls.append(kw)
            def to(self,device):calls.append(str(device));return self
        hf=FakeHF()
        with mock.patch.multiple(sys.modules[__name__],WEIGHTS_SHA=records['model.safetensors']['sha256'],WEIGHTS_SIZE=records['model.safetensors']['size']), \
                mock.patch('transformers.AutoModelForSequenceClassification.from_pretrained',return_value=(hf,info)) as loader:
            actual=load_model(folder,metadata,torch.device('cpu'))
            check(actual is hf and actual.config.use_cache is False)
            check(loader.call_args.kwargs['local_files_only'] is True and loader.call_args.kwargs['ignore_mismatched_sizes'] is False
                and loader.call_args.kwargs['output_loading_info'] is True)
            check(calls==[{'gradient_checkpointing_kwargs':{'use_reentrant':False}},'cpu'])
        with mock.patch.multiple(sys.modules[__name__],WEIGHTS_SHA=records['model.safetensors']['sha256'],WEIGHTS_SIZE=records['model.safetensors']['size']), \
                mock.patch('transformers.AutoModelForSequenceClassification.from_pretrained',return_value=(hf,{**info,'missing_keys':['classifier.bias']})):
            reject(lambda:load_model(folder,metadata,torch.device('cpu')))
    return {'self_test_passed':True,'checks':checks,'actual_data_used':False,'network_used':False,'gpu_used':False}


def parser():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    sub.add_parser('self-test');t=sub.add_parser('train')
    for name in ('input-dir','prepared-sha','model-dir','run-dir'):t.add_argument('--'+name,required=True)
    return p


def main(argv=None):
    try:
        args=parser().parse_args(argv)
        if args.command=='self-test':print(json.dumps(self_test(),sort_keys=True))
        else:run(args)
        return 0
    except BaseException as error:
        code=getattr(error,'code',1);code=code if type(code)is int and 0<code<256 else 1
        print(json.dumps({'error_code':code,'error_type':type(error).__name__,'stage':STAGE}),flush=True);return code


if __name__=='__main__':sys.exit(main())
