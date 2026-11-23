"""Conditional offline TEST inference for the identical DEV-accepted five-view model.

Source and synthetic tests do not authorize activation. No training, DEV evaluation,
public model weight acquisition, CSV mapping, network or submission functionality.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
import numpy as np

sys.dont_write_bytecode=True
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
ROOT=Path(__file__).resolve().parent
START=time.monotonic()
PLAN_SHA='74e928b00961adc4d9716665dc4bee8c02031d6ee6c533d562ddbd1443451d2f'
ABI_SHA='0c0f11407e377af702fda4d5ba1bf84b50c48481de38f1bff52149547a7b0306'
BASE_SHA='ad029ea0fca29ceefb0213ce4479323d23f2a0c7efd4cf4f20c1283ee18aa35d'
ORIGINAL_PREPARER_SHA='8b226962371053274759aebbe26fdf88ac1797f6827e2ac3794b9d04f15459c9'
ORIGINAL_PREPARED_SHA='6e0f157460be947daba49a702fa39957f6e44a05505ac0fb0c1fcb17fb7c755a'
BINDING_SHA='5b9100c35a1c11820157f8689efa8a4809ec4bbf9a21569ba42e2ac428fa4647'
KERNEL='pure30101/data304-five-view-l12-20261123/3'
OBSERVER_SHA='6c352046012483733a560b05f5a20911bb3c7d413bd37bd28815b384b3c17304'
CANCELLED_BINDING_SHA='c5832c79c1271fd45cf7190f4fac2a29fa2fc4db9c1e7068392d10540fbb40ee'
CANCEL_RECEIPT_SHA='b9476bf72d09db191622b95f9b34588232e1c01498f9c1b795ab4c5b24180fc2'
METADATA_SHA='15c4b6f0af8bbe00e95c8ef5c63526c0897c4924d91aa3c870af0c93bf093846'
MODEL='cross-encoder/ms-marco-MiniLM-L12-v2'
REVISION='7b0235231ca2674cb8ca8f022859a6eba2b1c968'
PUBLIC_WEIGHTS_SHA='1ed84b90cdf3518f76ec9bb93a16f97887eea7c4e7ee5dfb03cc297e394fbbc3'
SMALL={'config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json','vocab.txt'}
WORLD,TEST,CATALOG,DEPTH,INFERENCE_PAIRS=2,19858,50000,50,4964500
STAGE=0


class Error(Exception):
    def __init__(self,code=7):self.code=code


def need(value,code=7):
    if not value:raise Error(code)


def valid_sha(value):return isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value)


def sha(path):
    with Path(path).open('rb') as stream:return stream_sha(stream)


def stream_sha(stream):
    h=hashlib.sha256()
    for block in iter(lambda:stream.read(4<<20),b''):h.update(block)
    return h.hexdigest()


def record(path):return {'size':Path(path).stat().st_size,'sha256':sha(path)}


def import_checked(name,path,expected):
    path=Path(path);need(valid_sha(expected) and sha(path)==expected)
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    need(sha(path)==expected);return module


def base_module():return import_checked('five_view_immutable_training_helpers',ROOT/'gpu_ce_five_view_v1.py',BASE_SHA)


def load_inputs(args):
    path=Path(args.input_dir)/'ce_five_view_test_prepared.json'
    need(valid_sha(args.prepared_sha) and sha(path)==args.prepared_sha)
    manifest=json.loads(path.read_bytes());expected=manifest['source_sha256']
    loader=import_checked('five_view_test_retry_portable_loader',ROOT/'prepare_ce_five_view_test_retry_v1.py',expected)
    data=loader.load_prepared(args.input_dir,args.prepared_sha,PLAN_SHA)
    need(set(data)=={'manifest','documents','test','profile'} and data['manifest']==manifest)
    manifest_check(manifest)
    return data


def manifest_check(m):
    need(m['version']==1 and m['kind']=='ce_five_view_test_prepared_v1' and m['science_plan_sha256']==PLAN_SHA)
    need(m['audit_used'] is False and m['test_labels'] is False and m['no_quality_evaluation'] is True)
    need(m['producer']=={'binding_sha256':BINDING_SHA,'kernel':KERNEL,
        'prepared_sha256':ORIGINAL_PREPARED_SHA,'preparer_sha256':ORIGINAL_PREPARER_SHA,'trainer_sha256':BASE_SHA,
        'observer_sha256':OBSERVER_SHA,'cancelled_parent_binding_sha256':CANCELLED_BINDING_SHA,'cancel_receipt_sha256':CANCEL_RECEIPT_SHA})
    need(valid_sha(m['accepted_completion_sha256']) and valid_sha(m['selected_state_content_sha256']))
    rec=m['selected_state_export'];need(set(rec)=={'size','sha256'} and type(rec['size']) is int and rec['size']>0 and valid_sha(rec['sha256']))
    need(valid_sha(m['parent_replay_receipt_sha256']) and valid_sha(m['order_sha256']))
    need(set(m['alignment'])=={'catalog_order_sha256','test_order_sha256'} and all(valid_sha(v) for v in m['alignment'].values()))


def producer_completion_check(v,m):
    need(v['version']==1 and v['kind']=='ce_five_view_run_v1' and v['plan_sha256']==PLAN_SHA)
    need(v['trainer_sha256']==BASE_SHA and v['preparer_sha256']==ORIGINAL_PREPARER_SHA and v['prepared_sha256']==ORIGINAL_PREPARED_SHA)
    need(v['complete'] is True and v['accepted'] is True and v['original_dev_passes']==1)
    need(v['audit_used'] is False and v['test_used'] is False and v['teacher_used'] is False
        and v['five_view_joint_crossattention'] is True and v['selection_biased_dev'] is True)
    need(v['conditional_test_consumer_implemented'] is False and v['csv_created'] is False and v['public_submission'] is False)
    need(v['parent_dev_recall_at_10']==.7465)
    metric=v['original_dev'];need(metric['queries']==2000 and type(metric['hits_at_10']) is int and 1493<metric['hits_at_10']<=2000
        and metric['recall_at_10']==metric['hits_at_10']/2000)
    training=v['training'];need(training['attempted']==900 and 0<training['applied']<=900 and training['applied']+training['skipped']==900
        and 0<=training['consecutive_skips']<8)
    history=v['internal_history'];need([h['epoch'] for h in history]==[0,1,2])
    for h in history:need(h['queries']==1600 and type(h['hits_at_10']) is int and 0<=h['hits_at_10']<=1600 and h['recall_at_10']==h['hits_at_10']/1600)
    need(v['selected_epoch']==max(range(3),key=lambda i:history[i]['hits_at_10']))
    need(v['resource_profile']['feasible'] is True and v['resource_profile']['weights_rng_optimizer_scaler_reset'] is True)
    need(set(v['exports'])=={'selected_encoder.pt','dev_top10.npy'} and v['exports']['selected_encoder.pt']==m['selected_state_export'])
    need(v['selected_state_sha256']==m['selected_state_content_sha256'])


def read_producer(args,manifest):
    path=Path(args.producer_dir)/'completion.json'
    need(valid_sha(args.producer_completion_sha) and args.producer_completion_sha==manifest['accepted_completion_sha256'])
    raw=path.read_bytes();need(hashlib.sha256(raw).hexdigest()==args.producer_completion_sha)
    value=json.loads(raw);producer_completion_check(value,manifest);return value


def small_assets_check(snapshot,metadata):
    snapshot=Path(snapshot)
    need(metadata['version']==1 and metadata['model']=={'id':MODEL,'revision':REVISION})
    files=metadata['files'];need(set(files)==SMALL|{'model.safetensors'})
    need(files['model.safetensors']=={'size':133469020,'sha256':PUBLIC_WEIGHTS_SHA})
    need({p.name for p in snapshot.iterdir()}==SMALL|{'model_metadata.json'})
    need(sha(snapshot/'model_metadata.json')==METADATA_SHA and json.loads((snapshot/'model_metadata.json').read_bytes())==metadata)
    for name in SMALL:
        path=snapshot/name;rec=files[name]
        need(path.is_file() and not path.is_symlink() and set(rec)=={'size','sha256'} and type(rec['size']) is int and rec['size']>0 and valid_sha(rec['sha256']))
        need(record(path)==rec)


def validate_state(state,expected,expected_digest,digest):
    import torch
    need(type(state) is dict and set(state)==set(expected) and bool(state))
    for key,value in state.items():
        reference=expected[key]
        need(type(key) is str and type(value) is torch.Tensor and value.device.type=='cpu' and value.layout==torch.strided)
        need(value.shape==reference.shape and value.dtype==reference.dtype)
        if value.is_floating_point():need(bool(torch.isfinite(value).all()))
    need(valid_sha(expected_digest) and digest(state)==expected_digest)


def state_from_verified_file(path,expected):
    """Raw byte verification precedes the sole weights-only deserialize call."""
    import torch
    path=Path(path);need(path.is_file() and not path.is_symlink())
    with path.open('rb') as stream:
        need(os.fstat(stream.fileno()).st_size==expected['size'] and stream_sha(stream)==expected['sha256'])
        stream.seek(0);state=torch.load(stream,weights_only=True,map_location='cpu')
        stream.seek(0);need(os.fstat(stream.fileno()).st_size==expected['size'] and stream_sha(stream)==expected['sha256'])
    return state


def load_selected(args,manifest,base,device):
    from transformers import BertConfig,BertForSequenceClassification
    small_assets_check(args.model_dir,manifest['model_metadata'])
    config=BertConfig.from_json_file(str(Path(args.model_dir)/'config.json'))
    config._attn_implementation='sdpa'
    model=BertForSequenceClassification(config)
    base.loaded_model_check(model,{'missing_keys':[],'unexpected_keys':[],'mismatched_keys':[]})
    state=state_from_verified_file(Path(args.producer_dir)/'selected_encoder.pt',manifest['selected_state_export'])
    validate_state(state,model.state_dict(),manifest['selected_state_content_sha256'],base.state_digest)
    result=model.load_state_dict(state,strict=True);need(not result.missing_keys and not result.unexpected_keys)
    need(base.state_digest(base.state_cpu(model))==manifest['selected_state_content_sha256'])
    model.config.use_cache=False;model.eval();model.to(device);return model


def resource_estimate(rate,elapsed,seconds):
    need(type(seconds) is int and 0<seconds<=31800 and math.isfinite(rate) and rate>0 and math.isfinite(elapsed) and elapsed>=0)
    forecast=elapsed+1.5*INFERENCE_PAIRS/rate+600
    return {'minimum_two_gpu_pairs_per_second':rate,'elapsed_seconds':elapsed,
        'inference_pairs_budgeted':INFERENCE_PAIRS,'factor':1.5,'reserve_seconds':600,
        'child_seconds':seconds,'projected_total_seconds':forecast,'feasible':forecast<=seconds,
        'fit_train_profile_only':True,'test_evaluated_before_gate':False}


def top10_from_scores(scores,candidates):
    need(scores.shape==candidates.shape and scores.ndim==2 and scores.shape[1]==DEPTH and np.isfinite(scores).all())
    order=np.argsort(-scores,axis=1,kind='stable')[:,:10]
    top=np.take_along_axis(candidates,order,axis=1).astype(np.int32)
    need(bool(((top>=0)&(top<CATALOG)).all()) and bool((np.diff(np.sort(top,axis=1),axis=1)>0).all()))
    return top


class Clock:
    def __init__(self,seconds,callback=None):self.seconds=seconds;self.callback=callback;self.last=0.
    def elapsed(self):return time.monotonic()-START
    def check(self):
        elapsed=self.elapsed();need(elapsed<self.seconds,4)
        if self.callback and elapsed-self.last>=60:self.last=elapsed;self.callback()


def run(args):
    global STAGE
    import torch
    import torch.distributed as dist
    need(type(args.seconds) is int and 0<args.seconds<=31800,2)
    rank=int(os.environ.get('RANK','-1'));local=int(os.environ.get('LOCAL_RANK','-1'))
    need(rank in (0,1) and rank==local and os.environ.get('WORLD_SIZE')=='2',2)
    device=torch.device('cuda',local);torch.cuda.set_device(device);dist.init_process_group('nccl')
    base=base_module();out=Path(args.run_dir);identity={};resource={};test_passes=0
    clock=Clock(args.seconds)
    def progress():
        if rank==0:base.atomic_json(out/'progress.json',{**identity,'stage':STAGE,'elapsed_seconds':clock.elapsed(),
            'resource':resource,'test_passes':test_passes},replace=True)
    signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(Error(4)))
    try:
        STAGE=1;base.plan_check();base.configure_cuda(device);base.seed_all()
        data=load_inputs(args);manifest=data['manifest'];producer=read_producer(args,manifest)
        special=manifest['tokenizer_proof']['special_ids'];need(special==base.SPECIAL and manifest['tokenizer_proof']['vocab_size']==30522)
        identity={'version':1,'kind':'ce_five_view_test_run_v1','source_sha256':sha(__file__),
            'base_source_sha256':BASE_SHA,'preparer_sha256':manifest['source_sha256'],
            'science_plan_sha256':PLAN_SHA,'test_abi_sha256':ABI_SHA,'prepared_sha256':args.prepared_sha,
            'producer':manifest['producer'],'accepted_completion_sha256':args.producer_completion_sha,
            'selected_state_export':manifest['selected_state_export'],'selected_state_content_sha256':manifest['selected_state_content_sha256'],
            'parent_replay_receipt_sha256':manifest['parent_replay_receipt_sha256'],'order_sha256':manifest['order_sha256'],
            'alignment':manifest['alignment'],'attention_backend_policy':base.BACKEND_POLICY,
            'child_seconds':args.seconds,'audit_used':False,'test_labels_used':False,'dev_used':False,'training_performed':False,
            'csv_created':False,'public_submission':False,'model_downloaded':False}
        if rank==0:need(not out.exists(),4);out.mkdir(parents=True)
        base.barrier();clock.callback=progress;progress();clock.check()
        STAGE=2;model=load_selected(args,manifest,base,device)
        need(len(set(base.gather(base.state_digest(base.state_cpu(model)))))==1)
        STAGE=3;progress()
        rate,inference=base.inference_profile(model,data['profile'],data['documents'],rank,device,special,clock)
        resource=resource_estimate(rate,base.reduce_number(clock.elapsed(),device),args.seconds)
        resource['inference']=inference;progress();need(resource['feasible'],4)
        STAGE=4;test_passes=1;progress()
        owned=np.array_split(np.arange(TEST,dtype=np.int64),WORLD)[rank];need(len(owned)==9929)
        test=data['test'];candidates=test['incumbent_top50']
        scores=base.score_rows(model,test,data['documents'],owned,candidates,device,special,clock)
        local_top=top10_from_scores(scores,candidates[owned]);pieces=base.gather(local_top)
        clock.check();need(all(p.shape==(9929,10) and p.dtype==np.int32 for p in pieces))
        need(sha(__file__)==identity['source_sha256'] and sha(ROOT/'gpu_ce_five_view_v1.py')==BASE_SHA)
        need(sha(Path(args.producer_dir)/'completion.json')==args.producer_completion_sha)
        need(base.state_digest(base.state_cpu(model))==manifest['selected_state_content_sha256'])
        STAGE=5
        if rank==0:
            top=np.concatenate(pieces);need(top.shape==(TEST,10) and top.dtype==np.int32)
            path=out/'test_top10.npy'
            with path.open('xb') as stream:np.save(stream,top,allow_pickle=False)
            clock.check()
            base.atomic_json(out/'completion.json',{**identity,'complete':True,'accepted':True,'producer_accepted':True,
                'test_passes':1,'rows':TEST,'resource_profile':resource,'exports':{'test_top10.npy':record(path)},
                'elapsed_seconds':clock.elapsed()})
            print(json.dumps({'complete':True,'accepted':True,'rows':TEST,'test_passes':1}),flush=True)
        base.barrier()
    except BaseException as error:
        code=getattr(error,'code',1);code=code if type(code)is int and 0<code<256 else 1
        if rank==0 and out.is_dir() and not (out/'completion.json').exists():
            partial=out/'test_top10.npy'
            if partial.exists():partial.unlink()
            base.atomic_json(out/'completion.json',{**identity,'complete':False,'accepted':None,'stage':STAGE,
                'test_passes':test_passes,'resource_profile':resource,'error_code':code,'error_type':type(error).__name__,
                'elapsed_seconds':clock.elapsed()})
        raise
    finally:
        if dist.is_initialized():dist.destroy_process_group()


def self_test():
    import copy
    import tempfile
    import torch
    from types import SimpleNamespace
    from unittest.mock import patch
    from transformers import BertConfig,BertForSequenceClassification,AutoModelForSequenceClassification
    torch.set_num_threads(1);checks=0;base=base_module()
    def check(value):
        nonlocal checks
        need(value);checks+=1
    def reject(call):
        nonlocal checks
        try:call()
        except (Error,ValueError,TypeError,KeyError,RuntimeError):checks+=1
        else:raise AssertionError('missing synthetic refusal')
    resource=resource_estimate(1000.,100.,9000)
    check(resource['feasible'] and resource['projected_total_seconds']==100+1.5*4964500/1000+600)
    check(not resource_estimate(1.,100.,9000)['feasible'])
    for rate,elapsed,cap in [(float('inf'),0,9000),(0.,0,9000),(100.,float('nan'),9000),(100.,0,0),(100.,0,31801),(100.,0,True)]:
        reject(lambda:resource_estimate(rate,elapsed,cap))
    candidates=np.arange(50,dtype=np.int32)[None,:]
    check(np.array_equal(top10_from_scores(np.zeros((1,50),np.float32),candidates),candidates[:,:10]))
    check(np.array_equal(top10_from_scores(np.arange(50,dtype=np.float32)[None,:],candidates),np.arange(49,39,-1,dtype=np.int32)[None,:]))
    reject(lambda:top10_from_scores(np.full((1,50),np.nan),candidates))
    reject(lambda:top10_from_scores(np.zeros((1,50)),np.zeros((1,50),np.int32)))
    manifest={'selected_state_export':{'size':123,'sha256':'1'*64},'selected_state_content_sha256':'2'*64}
    producer={'version':1,'kind':'ce_five_view_run_v1','plan_sha256':PLAN_SHA,
        'trainer_sha256':BASE_SHA,'preparer_sha256':ORIGINAL_PREPARER_SHA,'prepared_sha256':ORIGINAL_PREPARED_SHA,
        'complete':True,'accepted':True,'original_dev_passes':1,'audit_used':False,'test_used':False,
        'teacher_used':False,'five_view_joint_crossattention':True,'selection_biased_dev':True,
        'conditional_test_consumer_implemented':False,'csv_created':False,'public_submission':False,
        'parent_dev_recall_at_10':.7465,'original_dev':{'queries':2000,'hits_at_10':1494,'recall_at_10':1494/2000},
        'training':{'attempted':900,'applied':899,'skipped':1,'consecutive_skips':0},
        'internal_history':[{'epoch':i,'queries':1600,'hits_at_10':h,'recall_at_10':h/1600} for i,h in enumerate([100,200,200])],
        'selected_epoch':1,'resource_profile':{'feasible':True,'weights_rng_optimizer_scaler_reset':True},
        'exports':{'selected_encoder.pt':manifest['selected_state_export'],'dev_top10.npy':{'size':100,'sha256':'3'*64}},
        'selected_state_sha256':'2'*64}
    producer_completion_check(producer,manifest);check(True)
    for mutate in [lambda x:x.update(accepted=False),lambda x:x['original_dev'].update(hits_at_10=1493,recall_at_10=1493/2000),
        lambda x:x.update(original_dev_passes=2),lambda x:x.update(selected_epoch=2),lambda x:x.update(test_used=True),
        lambda x:x.update(prepared_sha256='4'*64),lambda x:x['training'].update(attempted=899),
        lambda x:x['resource_profile'].update(feasible=False),lambda x:x.update(selected_state_sha256='4'*64)]:
        value=copy.deepcopy(producer);mutate(value);reject(lambda:producer_completion_check(value,manifest))
    state={'weight':torch.tensor([[1.,2.]]),'buffer':torch.tensor([1],dtype=torch.int64)}
    digest=base.state_digest(state);validate_state(state,state,digest,base.state_digest);check(True)
    for mutate in [lambda x:x.pop('buffer'),lambda x:x.update(extra=torch.zeros(1)),
        lambda x:x.update(weight=torch.ones(1,3)),lambda x:x.update(weight=x['weight'].double()),
        lambda x:x.update(weight=torch.tensor([[float('nan'),1.]])),lambda x:x.update(weight=torch.nn.Parameter(x['weight']))]:
        value=copy.deepcopy(state);mutate(value);reject(lambda:validate_state(value,state,digest,base.state_digest))
    reject(lambda:validate_state(state,state,'0'*64,base.state_digest))
    with tempfile.TemporaryDirectory(prefix='synthetic_fiveview_test_') as folder:
        folder=Path(folder);statefile=folder/'synthetic.pt';torch.save(state,statefile);rec=record(statefile)
        actual_load=torch.load
        with patch.object(torch,'load',wraps=actual_load) as mocked:
            loaded=state_from_verified_file(statefile,rec)
            check(mocked.call_count==1 and mocked.call_args.kwargs=={'weights_only':True,'map_location':'cpu'})
        check(base.state_digest(loaded)==digest)
        with patch.object(torch,'load',side_effect=AssertionError('must verify raw bytes first')) as mocked:
            reject(lambda:state_from_verified_file(statefile,dict(rec,sha256='0'*64)))
            reject(lambda:state_from_verified_file(statefile,dict(rec,size=rec['size']+1)))
            check(mocked.call_count==0)
        completion=folder/'completion.json';raw=json.dumps(producer).encode();completion.write_bytes(raw)
        psha=hashlib.sha256(raw).hexdigest();manifest['accepted_completion_sha256']=psha
        args=SimpleNamespace(producer_dir=str(folder),producer_completion_sha=psha)
        check(read_producer(args,manifest)==producer)
        reject(lambda:read_producer(SimpleNamespace(producer_dir=str(folder),producer_completion_sha='0'*64),manifest))
        completion.write_bytes(raw+b' ');reject(lambda:read_producer(args,manifest))
        small=folder/'small';small.mkdir();files={}
        for name in SMALL:
            (small/name).write_bytes(('synthetic '+name).encode());files[name]=record(small/name)
        files['model.safetensors']={'size':133469020,'sha256':PUBLIC_WEIGHTS_SHA}
        metadata={'version':1,'model':{'id':MODEL,'revision':REVISION},'files':files}
        (small/'model_metadata.json').write_text(json.dumps(metadata));fake_meta_sha=sha(small/'model_metadata.json')
        with patch.dict(globals(),{'METADATA_SHA':fake_meta_sha}):
            small_assets_check(small,metadata);check(True)
            (small/'model.safetensors').write_bytes(b'not allowed')
            reject(lambda:small_assets_check(small,metadata));(small/'model.safetensors').unlink()
            old=(small/'config.json').read_bytes();(small/'config.json').write_bytes(old+b'changed')
            reject(lambda:small_assets_check(small,metadata));(small/'config.json').write_bytes(old)
            (small/'model_metadata.json').write_text(json.dumps(metadata)+' ')
            reject(lambda:small_assets_check(small,metadata))
        # Prove native BERT config+strict state reconstruction agrees with the
        # generic training constructor path, using a tiny entirely synthetic model.
        tiny=folder/'tiny';config=BertConfig(vocab_size=200,hidden_size=24,num_hidden_layers=1,
            num_attention_heads=4,intermediate_size=48,num_labels=1,hidden_dropout_prob=0.,attention_probs_dropout_prob=0.)
        torch.manual_seed(42);original=BertForSequenceClassification(config).eval();original.save_pretrained(tiny)
        standard=AutoModelForSequenceClassification.from_pretrained(tiny,local_files_only=True).eval()
        restored_config=BertConfig.from_json_file(str(tiny/'config.json'));restored_config._attn_implementation='sdpa'
        restored=BertForSequenceClassification(restored_config).eval()
        frozen=base.state_cpu(original);validate_state(frozen,restored.state_dict(),base.state_digest(frozen),base.state_digest)
        restored.load_state_dict(frozen,strict=True)
        inputs={'input_ids':torch.tensor([[101,11,102,21,102,0]]),
            'attention_mask':torch.tensor([[1,1,1,1,1,0]]),'token_type_ids':torch.tensor([[0,0,0,1,1,0]])}
        with torch.inference_mode():a=standard(**inputs).logits;b=restored(**inputs).logits
        check(standard.config._attn_implementation==restored.config._attn_implementation=='sdpa')
        check(torch.equal(a,b) and not a.requires_grad)
        check(base.state_digest(base.state_cpu(standard))==base.state_digest(base.state_cpu(restored)))
    queries={'input_ids':np.zeros((1,5,128),np.int32),'attention_mask':np.zeros((1,5,128),np.uint8),
        'view_valid':np.array([[1,0,1,0,0]],np.uint8)}
    documents={'input_ids':np.zeros((50,124),np.int32),'attention_mask':np.zeros((50,124),np.uint8)}
    documents['input_ids'][:,0]=np.arange(1,51);documents['attention_mask'][:,0]=1
    batches=[]
    class Tiny(torch.nn.Module):
        def forward(self,input_ids,attention_mask,token_type_ids):
            batches.append(len(input_ids));return SimpleNamespace(logits=(input_ids*token_type_ids).sum(1,keepdim=True).float())
    scores=base.score_rows(Tiny(),queries,documents,[0],candidates,torch.device('cpu'),base.SPECIAL,SimpleNamespace(check=lambda:None))
    check(batches==[64,64,64,58])
    check(np.array_equal(scores,np.arange(103,153,dtype=np.float32)[None,:]))
    check(np.array_equal(top10_from_scores(scores,candidates),np.arange(49,39,-1,dtype=np.int32)[None,:]))
    # Directly exercise three-cycle helper delegation with no real model or data.
    fake_profile={'train_indices':np.arange(32,dtype=np.int32),'clean_top50':np.tile(np.arange(50,dtype=np.int32),(32,1))}
    cycles=[]
    def fake_score(*args):cycles.append(len(args[3]));return np.zeros((16,50),np.float32)
    def two_ranks(value):return [value,dict(value,rank=1)]
    with patch.object(base,'score_rows',side_effect=fake_score),patch.object(base,'gather',side_effect=two_ranks),patch.object(base.time,'monotonic',side_effect=[0.,1.,2.,3.,4.,5.]):
        rate,proof=base.inference_profile(Tiny(),fake_profile,documents,0,torch.device('cpu'),base.SPECIAL,SimpleNamespace(check=lambda:None))
    check(cycles==[16,16,16] and rate>0 and len(proof['ranks'])==2)
    check(all(c['pairs']==4000 for r in proof['ranks'] for c in r['cycles']))
    check(proof['fit_train_only'] and not proof['quality_evaluated'] and proof['packing_transfers_serialization_included'])
    # Operational retry lineage only: the cancelled v2 producer is ineligible.
    retry_manifest={'version':1,'kind':'ce_five_view_test_prepared_v1','science_plan_sha256':PLAN_SHA,
        'audit_used':False,'test_labels':False,'no_quality_evaluation':True,
        'producer':{'binding_sha256':BINDING_SHA,'kernel':KERNEL,'prepared_sha256':ORIGINAL_PREPARED_SHA,
            'preparer_sha256':ORIGINAL_PREPARER_SHA,'trainer_sha256':BASE_SHA,'observer_sha256':OBSERVER_SHA,
            'cancelled_parent_binding_sha256':CANCELLED_BINDING_SHA,'cancel_receipt_sha256':CANCEL_RECEIPT_SHA},
        'accepted_completion_sha256':'1'*64,'selected_state_content_sha256':'2'*64,
        'selected_state_export':{'size':123,'sha256':'3'*64},'parent_replay_receipt_sha256':'4'*64,
        'order_sha256':'5'*64,'alignment':{'catalog_order_sha256':'6'*64,'test_order_sha256':'7'*64}}
    manifest_check(retry_manifest);check(True)
    legacy=copy.deepcopy(retry_manifest);legacy['producer'].update(binding_sha256=CANCELLED_BINDING_SHA,kernel=KERNEL[:-1]+'2')
    reject(lambda:manifest_check(legacy))
    missing=copy.deepcopy(retry_manifest);missing['producer'].pop('observer_sha256');reject(lambda:manifest_check(missing))
    wrong_cancel=copy.deepcopy(retry_manifest);wrong_cancel['producer']['cancel_receipt_sha256']='0'*64;reject(lambda:manifest_check(wrong_cancel))
    print(json.dumps({'self_test':'PASS','checks':checks,'source_sha256':sha(__file__),
        'base_source_sha256':BASE_SHA,'actual_inputs_opened':False,'network_or_gpu_used':False}),flush=True)


def main():
    parser=argparse.ArgumentParser();commands=parser.add_subparsers(dest='command',required=True)
    infer=commands.add_parser('infer')
    for name in ('input-dir','prepared-sha','producer-dir','producer-completion-sha','model-dir','run-dir'):infer.add_argument('--'+name,required=True)
    infer.add_argument('--seconds',type=int,required=True);commands.add_parser('self-test')
    args=parser.parse_args()
    return self_test() if args.command=='self-test' else run(args)


if __name__=='__main__':
    sys.excepthook=lambda kind,value,tb:print(json.dumps({'error_type':kind.__name__}))
    try:main()
    except Error as error:sys.exit(error.code)
