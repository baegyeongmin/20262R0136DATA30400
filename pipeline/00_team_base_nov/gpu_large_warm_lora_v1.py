"""Own warm E5-Large Q/V LoRA hard-negative adaptation. No download/TEST/CSV.
run: explicit verified prepared/warm/anchor/public-config/native-DEV600/plan paths.
self-test: fabricated CPU models/tensors only; no assets or provided inputs.
"""
from __future__ import annotations
import argparse, copy, hashlib, importlib.metadata, importlib.util, json, math, os
from pathlib import Path
import random, sys, tempfile, time
if __name__ == "__main__" and sys.argv[1:] == ["self-test"]:os.environ["CUDA_VISIBLE_DEVICES"]=""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

MODEL, REVISION = "intfloat/e5-large-v2", "f169b11e22de13617baa190a028a32f3493550b6"
WARM_SHA = "4a57d5327132021533fc3cb80d70c5e2ebf4105595ed4a844873ee46b933bb12"
WARM_SIZE = 1336496589
ANCHORS_SHA = "9ff9d9f555c8d74ed11b27fef235d4de79578a8c3c749ee7604e13425f6b15c7"
ANCHORS_SIZE = 204800128
PREPARER_SHA = "757b2763128090fa555e18f353e0c91d15658d09e618c254a3a2a69a54cebeef"
PARENT_KERNEL = "pure30101/data304-large-query-20261123/2"
PARENT_PROOFS = {"parent_manifest": "593c0d8930b786e76e37ff3af2888cd989a9fcc76228154f7bf530539a829922",
    "parent_selection": "74515f330e37df74b6c55d328cea5d97c546e81837258c11ab2291383e268a35",
    "anchor_derivation": "8ac1d2b2d5b06771f8a00325d09da82bee5adcd02c337b6c2a9aedb3dbb57021"}
SMALL = {"config.json": "2394ce5c9ffac96c88496de5d7a92f5d3fec1015b9d25f9f85545f13dfd7a269",
    "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    "tokenizer_config.json": "ae83fa6ca0333117ff12606020af925d648667ef70d92ff7f27d781ba0ca4544",
    "special_tokens_map.json": "b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3"}
PINS = {"transformers": "4.57.3", "huggingface-hub": "0.36.2", "tokenizers": "0.22.2", "safetensors": "0.8.0"}
CONFIG = {"kind": "e5_large_own_warm_lora_hard_v1", "seed": 42, "rank": 8, "alpha": 16, "dropout": 0.,
    "query_content": 505, "review_caps": [101]*5, "query_length": 512, "attention": "eager", "precision": "fp16",
    "query_microbatch_global": 8, "batch": 32, "updates": 500, "train_rows": 16000,
    "hard_pool": 32, "negatives": 7, "temperature": .03, "reverse_loss": False,
    "lr": 1e-4, "weight_decay": .01, "warmup": 50, "clip": 1., "replay_tolerance": 1e-5,
    "forecast_factor": 1.5, "reserve_seconds": 900, "max_seconds": 10200,
    "equivalence_policy": "exact_frozen_large_anchor_row_bytes",
    "amp_skip": "same_batch_rng_retry_max7", "dev_selection": False, "test_used": False}

class Error(Exception):
    def __init__(self, code=7): self.code = code
class BudgetStop(Exception): pass
def need(ok, code=7):
    if not ok: raise Error(code)
def emit(**values):
    need(all(type(v) in (int,float) and math.isfinite(v) for v in values.values()), 6)
    print(json.dumps(values, sort_keys=True), flush=True)
def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(8<<20),b""): h.update(b)
    return h.hexdigest()
def signature(x): return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()
def record(path): return {"size":Path(path).stat().st_size,"sha256":sha(path)}
def read(path): return json.loads(Path(path).read_bytes())
def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_name(path.name+".tmp")
    with temp.open("w",encoding="utf-8") as f: json.dump(value,f,sort_keys=True,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
    os.replace(temp,path)
def atomic_torch(path,value):
    path=Path(path);temp=path.with_name(path.name+".tmp")
    with temp.open("wb") as f: torch.save(value,f);f.flush();os.fsync(f.fileno())
    os.replace(temp,path)
def atomic_npz(path,**values):
    path=Path(path);temp=path.with_name(path.name+".tmp")
    with temp.open("wb") as f: np.savez(f,**values);f.flush();os.fsync(f.fileno())
    os.replace(temp,path)
def seed_all():
    random.seed(42);np.random.seed(42);torch.manual_seed(42)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(42)
def capture_rng():
    return {"python":random.getstate(),"numpy":np.random.get_state(),"cpu":torch.get_rng_state().clone(),
        "cuda":[v.clone() for v in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else []}
def restore_rng(s):
    random.setstate(s["python"]);np.random.set_state(s["numpy"]);torch.set_rng_state(s["cpu"])
    if s["cuda"]:need(len(s["cuda"])==torch.cuda.device_count());torch.cuda.set_rng_state_all(s["cuda"])
def base_model(m):return m.module if isinstance(m,nn.DataParallel) else m

class LoRALinear(nn.Module):
    def __init__(self,base,rank=8,alpha=16,dropout=0.):
        super().__init__();self.base=base;self.base.requires_grad_(False);self.scale=alpha/rank;self.drop=nn.Dropout(dropout)
        self.lora_a=nn.Parameter(torch.empty(rank,base.in_features,device=base.weight.device,dtype=base.weight.dtype))
        self.lora_b=nn.Parameter(torch.zeros(base.out_features,rank,device=base.weight.device,dtype=base.weight.dtype))
        nn.init.kaiming_uniform_(self.lora_a,a=math.sqrt(5))
    def forward(self,x):return self.base(x)+(self.drop(x)@self.lora_a.T@self.lora_b.T)*self.scale
def inject_lora(model,production=True):
    model.requires_grad_(False)
    for layer in model.encoder.layer:
        layer.attention.self.query=LoRALinear(layer.attention.self.query)
        layer.attention.self.value=LoRALinear(layer.attention.self.value)
    named=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
    need(all(n.endswith(("lora_a","lora_b")) for n,p in named))
    if production:need(len(named)==96 and sum(p.numel() for _,p in named)==786432)
    return model
def adapter_state(model):return {n:v.detach().cpu().clone() for n,v in base_model(model).state_dict().items() if ".lora_" in n}
def load_adapter(model,state):
    params=dict(base_model(model).named_parameters());expected={n for n,p in params.items() if p.requires_grad}
    need(set(state)==expected)
    with torch.no_grad():
        for n,v in state.items():need(v.shape==params[n].shape);params[n].copy_(v)
def frozen_hash(model):
    h=hashlib.sha256()
    for n,p in base_model(model).named_parameters():
        if not p.requires_grad:h.update(n.encode());h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def parameters(model):return [p for p in model.parameters() if p.requires_grad]
def pack_505(content,attention_mask,prefix):
    need(content.ndim==3 and content.shape[1:]==(5,192) and attention_mask.shape==content.shape and len(prefix)==2,6)
    need(np.isin(attention_mask,[0,1]).all() and (attention_mask[:,:,1:]<=attention_mask[:,:,:-1]).all(),6)
    ids=np.zeros((len(content),512),np.int32);mask=np.zeros(ids.shape,np.uint8)
    for row in range(len(content)):
        body=[]
        for v in range(5):
            values=content[row,v,:int(attention_mask[row,v].sum())].tolist()
            body.extend(values if len(values)<=101 else values[:51]+values[-50:])
        need(body,6);seq=[101,*prefix,*body,102];need(len(seq)<=509,6)
        ids[row,:len(seq)]=seq;mask[row,:len(seq)]=1
    return {"ids":ids,"mask":mask}
def pool_hidden(hidden,mask):
    weights=mask.unsqueeze(-1).float();return F.normalize((hidden.float()*weights).sum(1)/weights.sum(1).clamp_min(1),dim=-1)
def encode_pool(model,batch):return pool_hidden(model(input_ids=batch["ids"],attention_mask=batch["mask"]).last_hidden_state,batch["mask"])
def autocast(device,precision):return torch.autocast(device.type,dtype=torch.float16,enabled=device.type=="cuda" and precision=="fp16")
def batches_for(packed,rows,device,micro=8):
    return [{"ids":torch.as_tensor(packed["ids"][idx],device=device).long(),"mask":torch.as_tensor(packed["mask"][idx],device=device).long()}
        for idx in [rows[i:i+micro] for i in range(0,len(rows),micro)]]

def forward_loss(q,docs,gold_ids,bank_ids,query_groups,bank_groups,temperature=.03):
    need(q.ndim==docs.ndim==2 and q.shape[1]==docs.shape[1] and not docs.requires_grad)
    gold_ids=torch.as_tensor(gold_ids,device=q.device);bank_ids=torch.as_tensor(bank_ids,device=q.device)
    query_groups=torch.as_tensor(query_groups,device=q.device);bank_groups=torch.as_tensor(bank_groups,device=q.device)
    positive=gold_ids[:,None].eq(bank_ids[None])|query_groups[:,None].eq(bank_groups[None]);need(bool(positive.any(1).all()),6)
    with torch.autocast(q.device.type,enabled=False):
        logits=q.float()@docs.detach().float().T/temperature
        return (torch.logsumexp(logits,1)-torch.logsumexp(logits.masked_fill(~positive,-torch.inf),1)).mean()
def gradcache_backward(model,batches,docs,gold_ids,bank_ids,query_groups,bank_groups,scaler,precision="fp16",check=None):
    need(model.training and batches and not docs.requires_grad);cached=[];states=[];device=batches[0]["ids"].device
    with torch.no_grad():
        for batch in batches:
            if check:check()
            states.append(capture_rng())
            with autocast(device,precision):cached.append(encode_pool(model,batch).detach().float())
    final=capture_rng();latent=torch.cat(cached).requires_grad_(True)
    loss=forward_loss(latent,docs,gold_ids,bank_ids,query_groups,bank_groups);need(bool(torch.isfinite(loss)),6)
    grads=torch.autograd.grad(loss,latent)[0].split([len(v) for v in cached]);maximum=0.
    try:
        for batch,state,old,gradient in zip(batches,states,cached,grads):
            if check:check()
            restore_rng(state)
            with autocast(device,precision):current=encode_pool(model,batch)
            delta=float((current.detach().float()-old).abs().max());maximum=max(maximum,delta);need(math.isfinite(delta) and delta<=1e-5,8)
            scaler.scale((current.float()*gradient).sum()).backward()
    finally:restore_rng(final)
    return {"loss":float(loss.detach()),"replay_max_abs":maximum}
def optimizer_for(model,cuda):
    opt=torch.optim.AdamW(parameters(model),lr=1e-4,weight_decay=.01,foreach=False)
    def rate(step):return (step+1)/50 if step<50 else .5*(1+math.cos(math.pi*min(1.,(step-50)/450)))
    return opt,torch.optim.lr_scheduler.LambdaLR(opt,rate),torch.amp.GradScaler("cuda",enabled=cuda)
def optimizer_update(model,opt,schedule,scaler):
    scaler.unscale_(opt);norm=torch.nn.utils.clip_grad_norm_(parameters(model),1.);before=scaler.get_scale()
    scaler.step(opt);scaler.update();applied=int(scaler.get_scale()>=before)
    if applied:schedule.step()
    return applied,float(norm) if torch.isfinite(norm) else 0.
def save_checkpoint(path,model,opt,schedule,scaler,state,identity):
    atomic_torch(path,{"identity":identity,"adapter":adapter_state(model),"optimizer":opt.state_dict(),
        "scheduler":schedule.state_dict(),"scaler":scaler.state_dict(),"state":state,"rng":capture_rng()})
def load_checkpoint(path,model,opt,schedule,scaler,identity):
    value=torch.load(path,map_location="cpu",weights_only=False);need(value["identity"]==identity);load_adapter(model,value["adapter"])
    opt.load_state_dict(value["optimizer"]);schedule.load_state_dict(value["scheduler"]);scaler.load_state_dict(value["scaler"])
    restore_rng(value["rng"]);return value["state"]

def anchor_groups(anchors):
    """Exact supplied F32 row bytes, without normalization/re-encoding; not native-input identity."""
    need(isinstance(anchors,np.ndarray) and anchors.ndim==2 and anchors.dtype==np.float32,6)
    lookup={};groups=np.empty(len(anchors),np.int32)
    for i in range(len(anchors)):
        key=hashlib.sha256(anchors[i].tobytes(order="C")).digest()
        if key not in lookup:lookup[key]=len(lookup)
        groups[i]=lookup[key]
    return groups

@torch.inference_mode()
def encode_rows(model,packed,rows,device,clock=None):
    model.eval();values=[]
    for batch in batches_for(packed,rows,device):
        if clock:clock.check()
        with autocast(device,"fp16"):value=encode_pool(model,batch).float()
        need(bool(torch.isfinite(value).all()) and bool(torch.allclose(value.norm(dim=1),torch.ones(len(value),device=device),atol=.001)),6)
        values.append(value)
    return torch.cat(values)
@torch.inference_mode()
def hard_top32(q,anchors,gold,groups,k=32):
    need(q.ndim==anchors.ndim==2 and len(q)==len(gold) and len(groups)==len(anchors),6)
    labels=torch.as_tensor(gold,device=q.device).long();g=torch.as_tensor(groups,device=q.device).long()
    scores=q.float()@anchors.float().T;scores.masked_fill_(g[None].eq(g[labels,None]),-torch.inf)
    need(bool(torch.isfinite(scores).sum(1).ge(k).all()),6)
    return torch.argsort(scores,dim=1,descending=True,stable=True)[:,:k].cpu().numpy().astype(np.int32)
def sample_bank(pool,gold):
    need(pool.shape==(len(gold),32),6)
    return np.stack([np.r_[g,np.random.choice(row,7,replace=False)] for row,g in zip(pool,gold)]).astype(np.int64).reshape(-1)
def forecast(profile,updates=500,mining_queries=16000,dev_queries=2000):
    need(len(profile["update_seconds"])==3 and all(math.isfinite(v) and v>0 for v in profile["update_seconds"])
        and all(math.isfinite(profile[k]) and profile[k]>0 for k in ("mining_seconds_per_query","dev_seconds_per_query","checkpoint_seconds")))
    seconds=updates*max(profile["update_seconds"])+mining_queries*profile["mining_seconds_per_query"]
    seconds+=dev_queries*profile["dev_seconds_per_query"]+profile["checkpoint_seconds"]*14
    return 1.5*seconds+900
class Deadline:
    def __init__(self,seconds):self.seconds=seconds;self.prior=0.;self.start=time.monotonic()
    def elapsed(self):return self.prior+time.monotonic()-self.start
    def check(self):
        if self.elapsed()>=self.seconds:raise BudgetStop

def import_preparer(path,expected):
    need(expected==PREPARER_SHA and sha(path)==expected)
    spec=importlib.util.spec_from_file_location("warm_lora_preparer",path);m=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=m;spec.loader.exec_module(m);need(sha(path)==expected);return m
def check_parent_proofs(args):
    proofs={}
    for name,digest in PARENT_PROOFS.items():
        path=getattr(args,name)
        if path:need(sha(path)==digest);proofs[name]=read(path)
    if "parent_manifest" in proofs:
        files=proofs["parent_manifest"]["files"]
        need(files["best_encoder.pt"]=={"sha256":WARM_SHA,"size":WARM_SIZE}
            and files["anchors/products.npy"]=={"sha256":ANCHORS_SHA,"size":ANCHORS_SIZE})
    if "parent_selection" in proofs:need(proofs["parent_selection"]["checkpoint_sha256"]==WARM_SHA and proofs["parent_selection"]["selected_epoch"]==3)
    if "anchor_derivation" in proofs:
        d=proofs["anchor_derivation"];need(d["sealed"] is True and d["derived_by_pristine_encoder"] is True
            and d["products_trainable"] is False and d["files"]["products.npy"]=={"sha256":ANCHORS_SHA,"size":ANCHORS_SIZE})
    return {k:PARENT_PROOFS[k] for k in proofs}
def load_warm(args,device):
    need(args.warm_sha==WARM_SHA and record(args.warm_state)=={"sha256":WARM_SHA,"size":WARM_SIZE})
    need(args.anchors_sha==ANCHORS_SHA and record(args.anchors)=={"sha256":ANCHORS_SHA,"size":ANCHORS_SIZE})
    need(all(importlib.metadata.version(k)==v for k,v in PINS.items()))
    public=Path(args.public_dir)
    for name,digest in SMALL.items():need(sha(public/name)==digest)
    from transformers import BertConfig,BertModel,BertTokenizerFast
    config=BertConfig.from_json_file(str(public/"config.json"));config._attn_implementation="eager"
    need(config.hidden_size==1024 and config.num_hidden_layers==24 and config.num_attention_heads==16 and config.vocab_size==30522)
    tokenizer=BertTokenizerFast.from_pretrained(public,local_files_only=True)
    prefix=tokenizer("query: ",add_special_tokens=False)["input_ids"]
    need(len(prefix)==2 and tokenizer.cls_token_id==101 and tokenizer.sep_token_id==102 and tokenizer.pad_token_id==0)
    # Meta construction avoids a second random 1.3GB CPU model. Nonpersistent BERT buffers must be materialized.
    with torch.device("meta"):model=BertModel(config,add_pooling_layer=False)
    state=torch.load(args.warm_state,map_location="cpu",weights_only=True,mmap=True)
    model.load_state_dict(state,strict=True,assign=True);del state
    model.embeddings.register_buffer("position_ids",torch.arange(config.max_position_embeddings).reshape(1,-1),persistent=False)
    model.embeddings.register_buffer("token_type_ids",torch.zeros((1,config.max_position_embeddings),dtype=torch.long),persistent=False)
    model.requires_grad_(False);model.to(device).eval()
    return model,prefix

def mine_fit(root,model,packed,gold,anchors,groups,identity,clock):
    path=root/"mined_fit_top32.npz";proof=root/"mining.json";start=0;out=np.full((len(gold),32),-1,np.int32)
    if proof.exists():
        p=read(proof);need(p["identity"]==signature(identity) and p["file"]==record(path));start=p["cursor"]
        with np.load(path,allow_pickle=False) as z:out=z["negatives"]
        need(out.shape==(len(gold),32) and 0<=start<=len(gold))
    device=anchors.device
    for begin in range(start,len(gold),64):
        clock.check();rows=np.arange(begin,min(len(gold),begin+64))
        q=encode_rows(model,packed,rows,device,clock);out[rows]=hard_top32(q,anchors,gold[rows],groups)
        stop=begin+len(rows)
        if stop%256==0 or stop==len(gold):
            atomic_npz(path,negatives=out);atomic_json(proof,{"identity":signature(identity),"cursor":stop,"file":record(path),"train_only":True})
            emit(mined_fit_queries=stop,total_fit_queries=len(gold))
    need((out>=0).all() and (out<len(groups)).all()
        and all(len(set(row.tolist()))==32 for row in out) and not (groups[out]==groups[gold,None]).any(),6)
    return out

@torch.inference_mode()
def evaluate_vectors(q,anchors,gold,pool=None):
    need(bool(torch.isfinite(q).all()) and q.ndim==anchors.ndim==2 and q.shape[1]==anchors.shape[1] and len(q)==len(gold),6)
    hits={1:0,10:0,200:0};scores_out=[];index=torch.arange(len(anchors),device=q.device)
    for start in range(0,len(q),32):
        part=q[start:start+32];scores=part.float()@anchors.float().T;g=torch.as_tensor(gold[start:start+len(part)],device=q.device).long()
        target=scores.gather(1,g[:,None]);rank=(scores>target).sum(1)+((scores==target)&(index[None]<g[:,None])).sum(1)
        for k in hits:hits[k]+=int((rank<k).sum())
        if pool is not None:
            ids=torch.as_tensor(pool[start:start+len(part)],device=q.device).long()
            values=scores.gather(1,ids.clamp_min(0));values.masked_fill_(ids<0,-torch.inf);scores_out.append(values.cpu().numpy())
    metrics={"full_r"+str(k):v/len(q) for k,v in hits.items()}
    if pool is not None:
        values=np.concatenate(scores_out);top=np.argsort(-values,axis=1,kind="stable")[:,:10]
        metrics["pool_r10"]=float((np.take_along_axis(pool,top,1)==np.asarray(gold)[:,None]).any(1).mean())
        return metrics,values
    return metrics

def finish_dev(root,model,preparer,args,identity,prefix,anchors,clock):
    adapter=root/"adapter_terminal.pt";need(adapter.is_file())
    adapter_sha=sha(adapter);proof=read(root/"terminal.json")
    need(proof["identity"]==identity and proof["applied"]==500 and proof["adapter_sha256"]==adapter_sha)
    if (root/"dev_receipt.json").exists():
        receipt=read(root/"dev_receipt.json");need(receipt["identity"]==signature(identity) and receipt["adapter_sha256"]==adapter_sha
            and receipt["file"]==record(root/"dev_scores.npz") and receipt["metrics_sha256"]==sha(root/"dev_metrics.json"))
    else:
        load_adapter(model,torch.load(adapter,map_location="cpu",weights_only=True));model.eval()
        loaded=preparer.load_prepared(args.input_dir,args.prepared_sha,sections=("dev",));dev=loaded["dev"]
        need(sha(args.dev_pool)==args.dev_pool_sha)
        with np.load(args.dev_pool,allow_pickle=False) as z:pool=z["pool"];order=z["query_ids"]
        need(pool.shape==(2000,600) and np.issubdtype(pool.dtype,np.integer) and (pool>=-1).all() and (pool<50000).all()
            and ((pool>=0).sum(1)>=10).all() and all(len(np.unique(row[row>=0]))==int((row>=0).sum()) for row in pool)
            and signature(order.astype(str).tolist())==loaded["manifest"]["legacy_alignment"]["dev_order_sha256"],6)
        packed=pack_505(dev["input_ids"],dev["attention_mask"],prefix);q=[]
        for start in range(0,2000,64):q.append(encode_rows(model,packed,np.arange(start,min(2000,start+64)),anchors.device,clock).cpu())
        q=torch.cat(q).to(anchors.device);metrics,values=evaluate_vectors(q,anchors,dev["gold"],pool)
        config={**identity,"adapter_sha256":adapter_sha,"model_sha256":signature({"warm":WARM_SHA,"adapter":adapter_sha,"config":CONFIG}),
            "applied_updates":500,"terminal_only":True,"selection_biased_dev":True,"parent_dev_selected":True,"anonymous_rows":True}
        atomic_npz(root/"dev_scores.npz",pool=pool.astype(np.int32),scores=values.astype(np.float32),query_embeddings=q.cpu().numpy(),
            checkpoint_sha256=np.array(adapter_sha),model_sha256=np.array(config["model_sha256"]),scoring_config_json=np.array(json.dumps(config,sort_keys=True)))
        atomic_json(root/"dev_metrics.json",{**metrics,"selection_biased_dev":True,"parent_dev_selected":True,"checkpoint_selected_on_dev":False})
        atomic_json(root/"dev_receipt.json",{"identity":signature(identity),"adapter_sha256":adapter_sha,"file":record(root/"dev_scores.npz"),
            "metrics_sha256":sha(root/"dev_metrics.json"),"test_used":False})
        emit(dev_complete=1,**metrics)
    atomic_json(root/"completion.json",{"identity":identity,"adapter_sha256":adapter_sha,
        "dev_receipt_sha256":sha(root/"dev_receipt.json"),"updates":500,"dev_selected":False,"test_used":False})

def run(args):
    need(0<args.max_seconds<=10200 and torch.cuda.is_available() and torch.cuda.device_count()>=args.gpus,5)
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;seed_all();clock=Deadline(args.max_seconds);device=torch.device("cuda:0")
    need(sha(args.plan)==args.plan_sha and sha(args.dev_pool)==args.dev_pool_sha)
    need(args.anchors_sha==ANCHORS_SHA and record(args.anchors)=={"sha256":ANCHORS_SHA,"size":ANCHORS_SIZE})
    parent=check_parent_proofs(args);preparer=import_preparer(args.preparer,args.preparer_sha)
    data=preparer.load_prepared(args.input_dir,args.prepared_sha,sections=("fit",));fit=data["fit"]
    need(np.asarray(fit["gold"]).shape==(16000,),6)
    anchors_array=np.load(args.anchors,mmap_mode="r",allow_pickle=False)
    need(anchors_array.shape==(50000,1024) and anchors_array.dtype==np.float32,6)
    for n in range(0,50000,1024):
        part=anchors_array[n:n+1024];need(np.isfinite(part).all() and np.allclose(np.linalg.norm(part,axis=1),1,atol=.001),6)
    groups=anchor_groups(anchors_array)
    # Verify the complete SHA/size BEFORE creating a model or using any anchor values for learning.
    model,prefix=load_warm(args,device)
    model=nn.DataParallel(model,device_ids=list(range(args.gpus))) if args.gpus>1 else model
    anchors=torch.tensor(np.asarray(anchors_array),device=device);del anchors_array
    packed=pack_505(fit["input_ids"],fit["attention_mask"],prefix);manifest=data["manifest"]
    identity={"version":1,"kind":CONFIG["kind"],"model":MODEL,"revision":REVISION,"public_assets_sha256":SMALL,
        "code_sha256":sha(__file__),"config":CONFIG,"plan_sha256":args.plan_sha,
        "prepared_sha256":args.prepared_sha,"preparer_sha256":args.preparer_sha,"warm_sha256":WARM_SHA,"anchors_sha256":ANCHORS_SHA,
        "parent_kernel":PARENT_KERNEL,"parent_metadata":parent,"dev_pool_sha256":args.dev_pool_sha,"prefix_ids":prefix,
        "group_sha256":hashlib.sha256(groups.astype("<i4").tobytes()).hexdigest(),"gpus":args.gpus,"visible_cuda_devices":torch.cuda.device_count(),
        "precision":"fp16","attention":"eager","torch":torch.__version__,"cuda":torch.version.cuda,"pins":PINS,"max_seconds":args.max_seconds}
    root=Path(args.run_dir);root.mkdir(parents=True,exist_ok=True)
    if (root/"identity.json").exists():need(read(root/"identity.json")==identity)
    else:need(not any(root.iterdir()),4);atomic_json(root/"identity.json",identity)
    if (root/"completion.json").exists():
        proof=read(root/"completion.json");need(proof["identity"]==identity and proof["adapter_sha256"]==sha(root/"adapter_terminal.pt")
            and proof["dev_receipt_sha256"]==sha(root/"dev_receipt.json"))
        receipt=read(root/"dev_receipt.json");need(receipt["file"]==record(root/"dev_scores.npz")
            and receipt["metrics_sha256"]==sha(root/"dev_metrics.json"));emit(already_complete=1);return
    # FIT-only warm/zero-adapter parity before any training or DEV load.
    rows=np.arange(64);teacher=encode_rows(model,packed,rows,device,clock)
    inject_lora(base_model(model))
    zero=encode_rows(model,packed,rows,device,clock);delta=float((teacher-zero).abs().max());need(delta<=1e-5,8)
    initial_adapter=adapter_state(model);initial_rng=capture_rng();base_hash=frozen_hash(model)
    opt,schedule,scaler=optimizer_for(model,True)
    if not (root/"benchmark.json").exists():
        torch.cuda.synchronize();started=time.monotonic();teacher=encode_rows(model,packed,rows,device,clock)
        pilot_pool=hard_top32(teacher,anchors,fit["gold"][rows],groups);torch.cuda.synchronize();mining_rate=(time.monotonic()-started)/64
        torch.cuda.synchronize();started=time.monotonic()
        evaluate_vectors(teacher,anchors,fit["gold"][rows]);torch.cuda.synchronize();rank_rate=(time.monotonic()-started)/64
        times=[]
        for n in range(3):
            idx=rows[(n%2)*32:(n%2+1)*32];before=capture_rng();bank=sample_bank(pilot_pool[(n%2)*32:(n%2+1)*32],fit["gold"][idx]);attempts=0
            torch.cuda.synchronize();started=time.monotonic()
            while True:
                clock.check();model.train();opt.zero_grad(set_to_none=True)
                values=gradcache_backward(model,batches_for(packed,idx,device),anchors[torch.tensor(bank,device=device)],fit["gold"][idx],bank,
                    groups[fit["gold"][idx]],groups[bank],scaler,check=clock.check)
                applied,norm=optimizer_update(model,opt,schedule,scaler)
                if applied:break
                attempts+=1;need(attempts<8,8);restore_rng(before)
            torch.cuda.synchronize();times.append(time.monotonic()-started);emit(profile_step=n+1,seconds=times[-1],**values)
        torch.cuda.synchronize();started=time.monotonic();save_checkpoint(root/"profile_checkpoint.pt",model,opt,schedule,scaler,{"profile":True},identity)
        load_checkpoint(root/"profile_checkpoint.pt",model,opt,schedule,scaler,identity);torch.cuda.synchronize();checkpoint_seconds=time.monotonic()-started
        need(frozen_hash(model)==base_hash);load_adapter(model,initial_adapter);opt,schedule,scaler=optimizer_for(model,True);restore_rng(initial_rng)
        atomic_json(root/"benchmark.json",{"identity":signature(identity),"update_seconds":times,"mining_seconds_per_query":mining_rate,
            "dev_seconds_per_query":mining_rate+rank_rate,"checkpoint_seconds":checkpoint_seconds,"zero_adapter_fit_max_abs":delta,
            "frozen_parameter_sha256":base_hash,"reset_verified":True,"dev_used":False})
    profile=read(root/"benchmark.json");need(profile["identity"]==signature(identity) and profile["frozen_parameter_sha256"]==base_hash and profile["reset_verified"] is True)
    if (root/"runtime_budget.json").exists():
        previous=read(root/"runtime_budget.json");need(previous["identity"]==signature(identity));clock.prior=previous["elapsed"]
    state={"cursor":0,"attempted":0,"applied":0,"skipped":0,"consecutive_skips":0,
        "order":np.random.default_rng(42).permutation(16000),"phase":"train","elapsed":clock.elapsed()}
    def save():
        state["elapsed"]=clock.elapsed();save_checkpoint(root/"last.pt",model,opt,schedule,scaler,state,identity)
        atomic_json(root/"runtime_budget.json",{"identity":signature(identity),"elapsed":state["elapsed"]})
        atomic_json(root/"progress.json",{k:state[k] for k in ("cursor","attempted","applied","skipped","phase","elapsed")})
    if (root/"last.pt").exists():
        state=load_checkpoint(root/"last.pt",model,opt,schedule,scaler,identity);clock.prior=max(clock.prior,state["elapsed"])
    try:
        mining_cursor=read(root/"mining.json")["cursor"] if (root/"mining.json").exists() else 0
        need(mining_cursor==16000 or state["applied"]==0)
        estimate=forecast(profile,updates=500-state["applied"],mining_queries=16000-mining_cursor,
            dev_queries=0 if (root/"dev_receipt.json").exists() else 2000)
        atomic_json(root/"budget.json",{"estimated_seconds":estimate,"remaining_seconds":args.max_seconds-clock.elapsed(),"reserve_seconds":900})
        if estimate>args.max_seconds-clock.elapsed():emit(budget_rejected=1,estimated_seconds=estimate);raise Error(4)
        negative=mine_fit(root,model,packed,fit["gold"],anchors,groups,identity,clock)
        need(np.array_equal(state["order"],np.random.default_rng(42).permutation(16000)))
        while state["cursor"]<500:
            clock.check();idx=state["order"][state["cursor"]*32:(state["cursor"]+1)*32];before=capture_rng();bank=sample_bank(negative[idx],fit["gold"][idx])
            model.train();opt.zero_grad(set_to_none=True)
            try:values=gradcache_backward(model,batches_for(packed,idx,device),anchors[torch.tensor(bank,device=device)],fit["gold"][idx],bank,
                groups[fit["gold"][idx]],groups[bank],scaler,check=clock.check)
            except BudgetStop:restore_rng(before);opt.zero_grad(set_to_none=True);raise
            applied,norm=optimizer_update(model,opt,schedule,scaler);state["attempted"]+=1;state["applied"]+=applied;state["skipped"]+=1-applied
            if not applied:
                state["consecutive_skips"]+=1;need(state["consecutive_skips"]<8,8);restore_rng(before);save();continue
            state["consecutive_skips"]=0;state["cursor"]+=1
            if state["cursor"]%50==0:emit(updates=state["cursor"],attempted=state["attempted"],skipped=state["skipped"],gradient_norm=norm,**values);save()
        need(state["applied"]==500 and schedule.last_epoch==500);state["phase"]="dev";save()
        if not (root/"adapter_terminal.pt").exists():atomic_torch(root/"adapter_terminal.pt",adapter_state(model))
        else:
            retained=torch.load(root/"adapter_terminal.pt",map_location="cpu",weights_only=True);current=adapter_state(model)
            need(set(retained)==set(current) and all(torch.equal(retained[k],current[k]) for k in current))
        atomic_json(root/"terminal.json",{"identity":identity,"applied":500,"attempted":state["attempted"],
            "adapter_sha256":sha(root/"adapter_terminal.pt"),"selection_biased_dev":True,"parent_dev_selected":True,"dev_used_for_training":False})
        atomic_json(root/"input_proofs.json",{"identity":identity,"prepared_manifest":manifest,"mined_fit32":record(root/"mined_fit_top32.npz")})
        finish_dev(root,model,preparer,args,identity,prefix,anchors,clock);state["phase"]="done";save()
    except BudgetStop:
        save();atomic_json(root/"budget_stop.json",{"elapsed":clock.elapsed(),"applied":state["applied"]});emit(budget_stop=1,updates=state["applied"])
        raise Error(4)
def self_test():
    import ast
    from transformers import BertConfig,BertModel
    torch.set_num_threads(1);seed_all();checks=0
    def check(ok):
        nonlocal checks
        need(ok);checks+=1
    def fails(call):
        nonlocal checks
        try:call()
        except Exception:checks+=1
        else:raise AssertionError("missing synthetic rejection")
    config=BertConfig(vocab_size=80,hidden_size=16,num_hidden_layers=2,num_attention_heads=2,intermediate_size=32,
        max_position_embeddings=32,hidden_dropout_prob=.2,attention_probs_dropout_prob=.15,attn_implementation="eager")
    warm=BertModel(config,add_pooling_layer=False).eval()
    batch={"ids":torch.randint(1,80,(4,9)),"mask":torch.ones(4,9,dtype=torch.long)}
    with torch.no_grad():before=encode_pool(warm,batch)
    inject_lora(warm,production=False)
    with torch.no_grad():after=encode_pool(warm,batch)
    check(torch.equal(before,after))
    named=[(n,p) for n,p in warm.named_parameters() if p.requires_grad]
    check(len(named)==8 and sum(p.numel() for n,p in named)==1024 and all(n.endswith(("lora_a","lora_b")) for n,p in named))
    check(all(not p.requires_grad for n,p in warm.named_parameters() if ".lora_" not in n))
    # Compare cached and uncached with identical dropout/microbatch RNG stream.
    a=copy.deepcopy(warm).train();b=copy.deepcopy(warm).train();frozen=frozen_hash(a)
    batches=[{k:v[i:i+2] for k,v in batch.items()} for i in (0,2)]
    docs=F.normalize(torch.randn(32,16),dim=-1);gold=torch.tensor([0,1,2,3]);bank=torch.arange(32)
    docs[5]=docs[0];groups=torch.as_tensor(anchor_groups(docs.numpy())) # exact anchor alias is positive
    origin=capture_rng();q=torch.cat([encode_pool(a,x) for x in batches]);loss=forward_loss(q,docs,gold,bank,groups[gold],groups)
    loss.backward();post=capture_rng();restore_rng(origin);scaler=torch.amp.GradScaler("cuda",enabled=False)
    result=gradcache_backward(b,batches,docs,gold,bank,groups[gold],groups,scaler,precision="fp32")
    gradient_difference=max(float((p.grad-dict(b.named_parameters())[n].grad).abs().max()) for n,p in a.named_parameters() if p.requires_grad)
    check(gradient_difference<2e-6 and result["replay_max_abs"]==0)
    check(torch.equal(post["cpu"],capture_rng()["cpu"]) and frozen_hash(a)==frozen_hash(b)==frozen)
    check(all(p.grad is None for p in a.parameters() if not p.requires_grad) and docs.grad is None)
    logits=q.detach()@docs.T/.03;positive=gold[:,None].eq(bank[None])|groups[gold,None].eq(groups[None])
    expected=(torch.logsumexp(logits,1)-torch.logsumexp(logits.masked_fill(~positive,-torch.inf),1)).mean()
    check(torch.equal(loss.detach(),expected) and bool(positive[0,5]))
    fails(lambda:forward_loss(q,docs,torch.arange(40,44),bank,torch.arange(40,44),groups))
    # Exact old ge.shorten oracle, extracted as a pure function (no old module import).
    old=Path(__file__).resolve().parent/"gpu_experiment.py"
    node=next(n for n in ast.parse(old.read_text(encoding="utf-8")).body if isinstance(n,ast.FunctionDef) and n.name=="shorten")
    namespace={};exec(compile(ast.Module(body=[node],type_ignores=[]),str(old),"exec"),namespace)
    originals=[list(range(1,n+1)) for n in (0,5,101,193,601)]
    content=np.zeros((1,5,192),np.int32);mask=np.zeros(content.shape,np.uint8)
    for i,values in enumerate(originals):
        kept=namespace["shorten"](values,192,"head-tail");content[0,i,:len(kept)]=kept;mask[0,i,:len(kept)]=1
    packed=pack_505(content,mask,[7,8]);expected=[101,7,8]+[t for values in originals for t in namespace["shorten"](values,101,"head-tail")]+[102]
    check(packed["ids"][0,:len(expected)].tolist()==expected and int(packed["mask"].sum())==len(expected))
    long=np.tile(np.arange(1,193,dtype=np.int32),(1,5,1));longmask=np.ones(long.shape,np.uint8)
    full=pack_505(long,longmask,[7,8]);check(int(full["mask"].sum())==509 and not full["ids"][0,509:].any())
    fails(lambda:pack_505(np.zeros_like(content),np.zeros_like(mask),[7,8]))
    # Anchor identity can disagree with new content chunks in BOTH directions.
    document={"input_ids":np.zeros((40,3,252),np.int32),"attention_mask":np.zeros((40,3,252),np.uint8),"view_valid":np.ones((40,3),np.uint8)}
    for i in range(40):document["input_ids"][i,:,0]=i+1;document["attention_mask"][i,:,0]=1
    document["input_ids"][1]=document["input_ids"][0]
    anchors=F.normalize(torch.randn(40,16),dim=1);anchors[3]=anchors[2];g=anchor_groups(anchors.numpy())
    check(np.array_equal(document["input_ids"][0],document["input_ids"][1]) and g[0]!=g[1])
    check(not np.array_equal(document["input_ids"][2],document["input_ids"][3]) and g[2]==g[3])
    check(len(np.unique(g))==39)
    query=anchors[:3].clone();top=hard_top32(query,anchors,np.array([0,1,2]),g)
    check(top.shape==(3,32) and not (g[top]==g[np.array([0,1,2]),None]).any())
    check(all(len(set(row.tolist()))==32 for row in top))
    tied=torch.zeros((1,16));tie=hard_top32(tied,anchors,np.array([0]),g,k=3)
    check(tie[0].tolist()==[1,2,3])
    hard=hard_top32(anchors[2:3],anchors,np.array([0]),g,k=3)
    check(int(hard[0,0])==2) # another FIT/held-out product is not globally filtered; own aliases alone are excluded
    chosen=sample_bank(np.tile(np.arange(8,40),(4,1)),np.arange(4)).reshape(4,8)
    check((chosen[:,0]==np.arange(4)).all() and all(len(set(row))==8 for row in chosen))
    order=np.random.default_rng(42).permutation(16000);check(len(np.unique(order))==16000 and order.reshape(500,32).size==16000)
    # CPU checkpoint resumes LoRA/Adam/numpy/dropout exactly, frozen backbone identical.
    initial=copy.deepcopy(warm).train();one=copy.deepcopy(initial);two=copy.deepcopy(initial)
    o1,s1,c1=optimizer_for(one,False);o2,s2,c2=optimizer_for(two,False)
    def step(model,opt,schedule,sc):
        changed=[{k:v.clone() for k,v in x.items()} for x in batches];changed[0]["ids"][0,0]=int(np.random.randint(1,79))
        opt.zero_grad(set_to_none=True);gradcache_backward(model,changed,docs,gold,bank,groups[gold],groups,sc,precision="fp32")
        optimizer_update(model,opt,schedule,sc)
    rng=capture_rng();step(one,o1,s1,c1);step(one,o1,s1,c1);restore_rng(rng);step(two,o2,s2,c2)
    with tempfile.TemporaryDirectory(prefix="warm_lora_synthetic_") as temporary:
        path=Path(temporary)/"last.pt";save_checkpoint(path,two,o2,s2,c2,{"cursor":1},{"synthetic":True})
        resumed=copy.deepcopy(initial);o3,s3,c3=optimizer_for(resumed,False)
        state=load_checkpoint(path,resumed,o3,s3,c3,{"synthetic":True});step(resumed,o3,s3,c3)
        check(state["cursor"]==1 and all(torch.equal(v,adapter_state(resumed)[k]) for k,v in adapter_state(one).items()))
        check(frozen_hash(resumed)==frozen_hash(initial) and s1.last_epoch==s3.last_epoch==2)
        fails(lambda:load_checkpoint(path,resumed,o3,s3,c3,{"synthetic":False}))
    # Fixed horizon, real applied updates only. No DEV-dependent schedule.
    test=copy.deepcopy(initial);opt,schedule,sc=optimizer_for(test,False)
    for _ in range(500):
        opt.zero_grad(set_to_none=True)
        for p in parameters(test):p.grad=torch.zeros_like(p)
        need(optimizer_update(test,opt,schedule,sc)[0]==1)
    check(schedule.last_epoch==500 and opt.param_groups[0]["lr"]==0. and frozen_hash(test)==frozen_hash(initial))
    estimate=forecast({"update_seconds":[1.,2.,3.],"mining_seconds_per_query":.01,"dev_seconds_per_query":.02,"checkpoint_seconds":1.})
    check(estimate==1.5*(1500+160+40+14)+900)
    # Full catalog ties choose lower catalog index; no gold insertion/pool rewriting.
    q=F.normalize(torch.ones(2,16),dim=1);d=F.normalize(torch.ones(40,16),dim=1)
    metrics,score=evaluate_vectors(q,d,np.array([0,39]),np.tile(np.arange(40),(2,1)))
    check(metrics["full_r1"]==.5 and metrics["full_r10"]==.5 and metrics["full_r200"]==1 and score.shape==(2,40))
    emit(self_test_passed=1,checks=checks,max_gradient_difference=gradient_difference,provided_data_used=0,model_assets_used=0,gpu_used=0,network_used=0)

def main(argv=None):
    class Parser(argparse.ArgumentParser):
        def error(self,message):raise Error(2)
    try:
        p=Parser(description=__doc__);sub=p.add_subparsers(dest="command",required=True);sub.add_parser("self-test");r=sub.add_parser("run")
        for name in ("input-dir","prepared-sha","preparer","preparer-sha","warm-state","warm-sha","anchors","anchors-sha","public-dir","dev-pool","dev-pool-sha","plan","plan-sha","run-dir"):
            r.add_argument("--"+name,required=True)
        for name in PARENT_PROOFS:r.add_argument("--"+name.replace("_","-"))
        r.add_argument("--max-seconds",type=float,default=10200.);r.add_argument("--gpus",type=int,choices=(1,2),default=2)
        args=p.parse_args(argv)
        if args.command=="self-test":self_test()
        else:run(args)
        return 0
    except KeyboardInterrupt:emit(error_code=130);return 130
    except Exception as e:emit(error_code=getattr(e,"code",1));return getattr(e,"code",1)
if __name__=="__main__":sys.exit(main())
