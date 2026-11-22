"""Private, provided-numeric-inputs-only shared E5 FULL GradCache fine-tuning.

Default Kaggle invocation (including kernel -f argv) runs the experiment.
Explicit CLI: run --input-dir /kaggle/input --run-dir /kaggle/working/e5_dual
             self-test  (synthetic CPU only; no installs/download/data access).
Root owns remote execution. No tokenizer, raw text, vocabulary or audit is read.
Never print exception strings, token values, IDs or paths. Only numeric progress
and private metadata receipts. Outputs are private, as are reversible input tokens.

Export NPZ: pool,scores,query_ids,model_sha256,checkpoint_sha256,
data_hashes_json,scoring_config_json; pads=-inf. Config identical across dev/test:
kind=e5_dual_gradcache, version=1, code_sha256,plan_sha256,base_weights_sha256,
revision,selected_epoch,pool_fingerprint,catalog_order_sha256,input_fingerprint,
selected_checkpoint_sha256. Split token/pool SHA belongs to the export receipt.
No test encoding unless a frozen selected epoch strictly improves epoch zero.
"""
from __future__ import annotations
import argparse, contextlib, copy, hashlib, importlib.metadata, json, math, os
from pathlib import Path
import random, shutil, stat, subprocess, sys, tempfile, time, traceback, zipfile
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
PLAN_SHA = "b718d280b6992862aa095cd0514d0ae8edfdcfda38f5ecd3f7168ef161f06079"
MODEL = "intfloat/e5-base-v2"
REVISION = "f52bf8ec8c7124536f0efb74aca902b2995e5bcd"
WEIGHTS_SHA = "d0d559c47d5f71b1d280b13b62a2657f3e3bc70c0786f9ab91a36545e6a8f693"
WEIGHTS_SIZE = 437955512
FILES = tuple([f"tokens_{s}.npz" for s in ("products","fit","dev","test")]
    + ["labels.npz","order.npz","pool_dev.npz","pool_test.npz"]
    + [f"frozen_{s}.npy" for s in ("products","fit","dev")])
COUNTS = {"products":50000,"fit":16000,"dev":2000,"test":19858}
REFERENCE = {"full_r1":.2295,"full_r10":.4995,"full_r200":.909,"pool_r10":.5105}
REPLAY_TOL = 1e-5
BASELINE_TOL = 1e-12
EVAL_EXPORT_RESERVE = 3600.
STAGE = 0

class Error(Exception):
    def __init__(self, code=7): self.code=code
class BudgetStop(Exception): pass
def require(value,code=7):
    if not value: raise Error(code)
def emit(**values):
    require(all(type(v) in (int,float) and math.isfinite(v) for v in values.values()),6)
    print(json.dumps(values,sort_keys=True),flush=True)
def read(path):
    with Path(path).open(encoding="utf-8-sig") as f: return json.load(f)
def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(4<<20),b""): h.update(b)
    return h.hexdigest()
def signature(x): return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()
def record(path): return {"size":Path(path).stat().st_size,"sha256":sha(path)}
def verify(path,expected): require(record(path)=={n:expected[n] for n in ("size","sha256")})
def atomic_json(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+".tmp"); tmp.write_text(json.dumps(value,sort_keys=True,indent=2,allow_nan=False),encoding="utf-8"); os.replace(tmp,path)
def atomic_npz(path,**values):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+".tmp")
    with tmp.open("wb") as f: np.savez(f,**values)
    os.replace(tmp,path)
def cpu_tree(x):
    if torch.is_tensor(x): return x.detach().cpu()
    if isinstance(x,dict): return {k:cpu_tree(v) for k,v in x.items()}
    if isinstance(x,list): return [cpu_tree(v) for v in x]
    if isinstance(x,tuple): return tuple(cpu_tree(v) for v in x)
    return x
def atomic_torch(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+".tmp")
    torch.save(cpu_tree(value),tmp);os.replace(tmp,path)
def seed_all(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
def rng_state():
    return {"python":random.getstate(),"numpy":np.random.get_state(),"cpu":torch.get_rng_state().clone(),
        "cuda":[x.clone() for x in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else []}
def restore_rng(state):
    random.setstate(state["python"]); np.random.set_state(state["numpy"]); torch.set_rng_state(state["cpu"])
    if state["cuda"]:
        require(len(state["cuda"])==torch.cuda.device_count()); torch.cuda.set_rng_state_all(state["cuda"])
def base_model(model): return model.module if isinstance(model,nn.DataParallel) else model
def parameter_hash(model):
    h=hashlib.sha256()
    for name,value in sorted(base_model(model).state_dict().items()):
        a=value.detach().cpu().contiguous().numpy();h.update(name.encode());h.update(str(a.dtype).encode());h.update(a.tobytes())
    return h.hexdigest()
def autocast(device,precision):
    return torch.autocast("cuda",dtype=torch.float16) if device.type=="cuda" and precision=="fp16" else contextlib.nullcontext()
def pooling(hidden,mask):
    mask=mask.unsqueeze(-1).float()
    return F.normalize((hidden.float()*mask).sum(1)/mask.sum(1).clamp_min(1),p=2,dim=-1)
def encode_pool(model,batch):
    return pooling(model(input_ids=batch["ids"],attention_mask=batch["mask"]).last_hidden_state,batch["mask"])
def token_batch(tokens,indices,device):
    ids=torch.as_tensor(np.asarray(tokens["ids"][indices],dtype=np.int64),device=device)
    mask=torch.as_tensor(np.asarray(tokens["mask"][indices],dtype=np.int64),device=device)
    width=int(mask.sum(1).max().item());require(width>0)
    return {"ids":ids[:,:width],"mask":mask[:,:width]}
def micro_batches(tokens,indices,device,micro):
    return [token_batch(tokens,indices[i:i+micro],device) for i in range(0,len(indices),micro)]

def multi_positive_loss(q,d,q_ids,d_ids,positive_count=None,temperature=.03):
    """IDs may be private token-content group IDs; every duplicate is positive."""
    q_ids=torch.as_tensor(q_ids,device=q.device); d_ids=torch.as_tensor(d_ids,device=q.device)
    require(q.ndim==d.ndim==2 and q.shape[1]==d.shape[1] and len(q_ids)==len(q) and len(d_ids)==len(d))
    positive=q_ids[:,None].eq(d_ids[None,:]);require(bool(positive.any(1).all()))
    with torch.autocast(q.device.type,enabled=False):
        logits=q.float()@d.float().T/temperature
        forward=(torch.logsumexp(logits,1)-torch.logsumexp(logits.masked_fill(~positive,-torch.inf),1)).mean()
        n=len(q) if positive_count is None else positive_count
        require(0<n<=len(d)); back=d_ids[:n,None].eq(q_ids[None,:]); require(bool(back.any(1).all()))
        reverse=logits[:,:n].T
        return forward+.25*(torch.logsumexp(reverse,1)-torch.logsumexp(reverse.masked_fill(~back,-torch.inf),1)).mean()

def gradcache_backward(model,q_batches,d_batches,q_ids,d_ids,scaler,precision="fp32",replay_tol=REPLAY_TOL,check=None,loss_fn=multi_positive_loss):
    """Unscaled FP32 latent loss; exactly one scaling per replay surrogate, no /micro."""
    require(model.training and q_batches and d_batches)
    device=q_batches[0]["ids"].device; cached=[]; states=[]
    with torch.no_grad():
        for batch in [*q_batches,*d_batches]:
            if check: check()
            states.append(rng_state())
            with autocast(device,precision): values=encode_pool(model,batch)
            cached.append(values.detach().float())
    final_rng=rng_state(); nq=len(q_batches)
    q=torch.cat(cached[:nq]).detach().requires_grad_(True); d=torch.cat(cached[nq:]).detach().requires_grad_(True)
    loss=loss_fn(q,d,q_ids,d_ids);require(bool(torch.isfinite(loss)),6)
    qg,dg=torch.autograd.grad(loss,(q,d)); grads=list(qg.split([len(x) for x in cached[:nq]]))+list(dg.split([len(x) for x in cached[nq:]]))
    maximum=0.
    try:
        for batch,state,previous,gradient in zip([*q_batches,*d_batches],states,cached,grads):
            if check: check()
            restore_rng(state)
            with autocast(device,precision): current=encode_pool(model,batch)
            delta=float((current.detach().float()-previous).abs().max()); maximum=max(maximum,delta)
            require(math.isfinite(delta) and delta<=replay_tol,8)
            scaler.scale((current.float()*gradient).sum()).backward()
    finally: restore_rng(final_rng)
    return {"loss":float(loss.detach()),"replay_max_abs":maximum}

def optimizer_update(model,optimizer,scaler,scheduler=None):
    scaler.unscale_(optimizer)
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
    before=scaler.get_scale();scaler.step(optimizer);scaler.update()
    applied=scaler.get_scale()>=before
    if applied and scheduler is not None: scheduler.step()
    return int(applied),float(norm)
def optimizer_for(model):
    opt=torch.optim.AdamW(model.parameters(),lr=2e-5,weight_decay=.01)
    warm=math.ceil(.05*750)
    def rate(step):
        if step<warm: return (step+1)/warm
        return .5*(1+math.cos(math.pi*min(1.,(step-warm)/(750-warm))))
    return opt,torch.optim.lr_scheduler.LambdaLR(opt,rate),torch.amp.GradScaler("cuda",enabled=torch.cuda.is_available())
def save_checkpoint(path,model,optimizer,scaler,scheduler,state,identity):
    atomic_torch(path,{"identity":identity,"model":base_model(model).state_dict(),"optimizer":optimizer.state_dict(),
        "scaler":scaler.state_dict(),"scheduler":scheduler.state_dict(),"state":state,"rng":rng_state()})
def load_checkpoint(path,model,optimizer,scaler,scheduler,identity):
    value=torch.load(path,map_location="cpu",weights_only=False);require(value["identity"]==identity)
    base_model(model).load_state_dict(value["model"],strict=True);optimizer.load_state_dict(value["optimizer"])
    scaler.load_state_dict(value["scaler"]);scheduler.load_state_dict(value["scheduler"]);restore_rng(value["rng"])
    return value["state"]
def baseline_gate(metrics,tolerance=BASELINE_TOL):
    if not all(abs(metrics[n]-v)<=tolerance for n,v in REFERENCE.items()):
        emit(gate_failed=1,**{n:float(metrics[n]) for n in REFERENCE})
        raise Error(9)
def cosine_minimum(fresh,frozen):
    require(fresh.shape==frozen.shape and fresh.ndim==2 and len(fresh)>0)
    minimum=float("inf")
    for start in range(0,len(fresh),1024):
        cosine=(fresh[start:start+1024]*np.asarray(frozen[start:start+1024])).sum(1)
        require(np.isfinite(cosine).all(),6);minimum=min(minimum,float(cosine.min()))
    if minimum<.99999:
        emit(failed_min_cosine=minimum)
        raise Error(9)
    return minimum
def epoch3_allowed(history):
    return history[2]["pool_r10"]>history[1]["pool_r10"]
def budget_estimate(durations,remaining,updates=750,reserve=EVAL_EXPORT_RESERVE):
    require(len(durations)==3 and all(math.isfinite(x) and x>0 for x in durations))
    seconds=float(np.median(durations))*updates+reserve
    return {"median_step_seconds":float(np.median(durations)),"updates_budgeted":updates,
        "eval_export_checkpoint_reserve_seconds":reserve,"estimated_seconds":seconds,
        "remaining_seconds":remaining,"accepted":seconds<=remaining}

class Deadline:
    def __init__(self,seconds): self.start=time.monotonic();self.seconds=seconds;self.prior=0.
    def elapsed(self): return self.prior+time.monotonic()-self.start
    def check(self):
        if self.elapsed()>=self.seconds: raise BudgetStop()

def dependency_pins():
    pins={"transformers":"4.57.3","huggingface-hub":"0.36.2","tokenizers":"0.22.2","safetensors":"0.8.0"}
    missing=[]
    for name,version in pins.items():
        try: current=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: current=None
        if current!=version: missing.append(name+"=="+version)
    if missing:
        subprocess.run([sys.executable,"-m","pip","install","--no-cache-dir",*missing],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    return pins

def locate_inputs(source,target):
    candidates=[p for p in source.rglob("input_manifest.json") if all((p.parent/n).is_file() for n in (*FILES,"experiment_plan.json"))]
    if candidates:
        require(len(candidates)==1); return candidates[0].parent
    archives=list(source.rglob("provided_inputs.zip"));require(len(archives)==1,3)
    target.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archives[0]) as z:
        names=z.namelist();require(len(names)==len(set(names)) and set(names)==set(FILES)|{"input_manifest.json","experiment_plan.json"})
        for info in z.infolist(): require(Path(info.filename).name==info.filename and not stat.S_ISLNK(info.external_attr>>16))
        require(z.getinfo("input_manifest.json").file_size<2<<20 and z.getinfo("experiment_plan.json").file_size<1<<20)
        manifest=json.loads(z.read("input_manifest.json"));require(set(manifest["files"])==set(FILES))
        require(sum(x["size"] for x in manifest["files"].values())<2_000_000_000)
        for name in names:
            dest=target/name
            if name in FILES and dest.exists(): verify(dest,manifest["files"][name]);continue
            if name in FILES: require(z.getinfo(name).file_size==manifest["files"][name]["size"])
            tmp=dest.with_name(dest.name+".tmp")
            with z.open(name) as src,tmp.open("wb") as out: shutil.copyfileobj(src,out,4<<20)
            if name in FILES: verify(tmp,manifest["files"][name])
            os.replace(tmp,dest)
    return target

def load_inputs(root):
    manifest=read(root/"input_manifest.json")
    require(set(manifest["files"])==set(FILES) and manifest["audit_included"] is False and manifest["provided_data_only"] is True)
    require(sha(root/"experiment_plan.json")==PLAN_SHA)
    plan=read(root/"experiment_plan.json");require(plan["revision"]==REVISION and plan["weights_sha256"]==WEIGHTS_SHA)
    for name,item in manifest["files"].items(): verify(root/name,item)
    with np.load(root/"order.npz",allow_pickle=False) as z: order={s:z[s+"_ids"] for s in COUNTS}
    tokens={}
    for split,count in COUNTS.items():
        with np.load(root/f"tokens_{split}.npz",allow_pickle=False) as z:
            key="item_ids" if split=="products" else "query_ids"
            require(set(z.files)=={"ids","mask",key});tokens[split]={"ids":z["ids"],"mask":z["mask"]}
            require(np.array_equal(z[key],order[split]))
        ids,mask=tokens[split]["ids"],tokens[split]["mask"]
        require(ids.shape==mask.shape==(count,512) and ids.dtype==np.int32 and mask.dtype==np.uint8
            and len(order[split])==len(np.unique(order[split]))==count and ids.min()>=0
            and np.isin(mask,[0,1]).all() and (mask.sum(1)>1).all() and (np.diff(mask.astype(np.int8),axis=1)<=0).all())
    with np.load(root/"labels.npz",allow_pickle=False) as z:
        require(set(z.files)=={"fit_labels","dev_labels"});labels={s:z[s+"_labels"] for s in ("fit","dev")}
    for split in labels:
        a=labels[split];require(a.shape==(COUNTS[split],) and np.issubdtype(a.dtype,np.integer) and a.min()>=0 and a.max()<50000)
    pools={}
    for split in ("dev","test"):
        with np.load(root/f"pool_{split}.npz",allow_pickle=False) as z:
            require(set(z.files)=={"pool","query_ids"} and np.array_equal(z["query_ids"],order[split]));pools[split]=z["pool"]
        a=pools[split];require(a.shape==(COUNTS[split],600) and np.issubdtype(a.dtype,np.integer)
            and a.min()>=-1 and a.max()<50000 and ((a>=0).sum(1)>=10).all()
            and all(len(np.unique(row[row>=0]))==int((row>=0).sum()) for row in a))
    frozen={s:np.load(root/f"frozen_{s}.npy",mmap_mode="r",allow_pickle=False) for s in ("products","fit","dev")}
    for split,a in frozen.items():
        require(a.shape==(COUNTS[split],768) and a.dtype==np.float32)
        for start in range(0,len(a),1024): require(np.isfinite(a[start:start+1024]).all() and np.allclose(np.linalg.norm(a[start:start+1024],axis=1),1,atol=1e-3))
    require(manifest["e5_meta"]["revision"]==REVISION and manifest["e5_meta"]["weights_sha256"]==WEIGHTS_SHA)
    return {"manifest":manifest,"root":root,"tokens":tokens,"order":order,"labels":labels,"pools":pools,"frozen":frozen}

def content_groups(tokens):
    lookup={}; groups=np.empty(len(tokens["ids"]),np.int64)
    for i,(ids,mask) in enumerate(zip(tokens["ids"],tokens["mask"])):
        value=hashlib.sha256(ids.tobytes()+mask.tobytes()).digest()
        if value not in lookup: lookup[value]=len(lookup)
        groups[i]=lookup[value]
    return groups

def download_base():
    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import disable_progress_bars
    from transformers import AutoModel
    from transformers.utils import logging
    logging.set_verbosity_error();disable_progress_bars()
    snapshot=Path(snapshot_download(MODEL,revision=REVISION,allow_patterns=["config.json","model.safetensors"]))
    require(snapshot.name==REVISION and (snapshot/"model.safetensors").stat().st_size==WEIGHTS_SIZE and sha(snapshot/"model.safetensors")==WEIGHTS_SHA)
    config=read(snapshot/"config.json");require(config["model_type"]=="bert" and config["hidden_size"]==768 and config["num_hidden_layers"]==12)
    return snapshot
def model_for(snapshot,device,gpus,checkpointing=False):
    from transformers import AutoModel
    model,info=AutoModel.from_pretrained(snapshot,local_files_only=True,add_pooling_layer=False,attn_implementation="eager",output_loading_info=True)
    require(not info["missing_keys"] and not info["mismatched_keys"] and all(k.startswith("pooler.") for k in info["unexpected_keys"]))
    for p in model.parameters(): p.requires_grad_(True)
    if checkpointing: model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False,"preserve_rng_state":True})
    model=model.to(device)
    return nn.DataParallel(model,device_ids=list(range(gpus))) if gpus>1 else model

def mine_negatives(bundle,groups,device,deadline):
    docs=torch.as_tensor(np.array(bundle["frozen"]["products"]),device=device); dg=torch.as_tensor(groups,device=device)
    out=np.empty((16000,16),np.int32);gold=bundle["labels"]["fit"]
    with torch.no_grad():
        for start in range(0,16000,128):
            deadline.check();q=torch.as_tensor(np.array(bundle["frozen"]["fit"][start:start+128]),device=device)
            scores=q@docs.T;mask=dg[None,:].eq(dg[torch.as_tensor(gold[start:start+len(q)],device=device)][:,None])
            scores.masked_fill_(mask,-torch.inf); vals,indices=torch.topk(scores,16,dim=1)
            require(bool(torch.isfinite(vals).all()));out[start:start+len(q)]=indices.cpu().numpy()
    return out

def encode_all(model,tokens,order,device,batch,folder,key,deadline):
    folder.mkdir(parents=True,exist_ok=True); stamp=signature(key)
    if (folder/"manifest.json").exists(): require(read(folder/"manifest.json")==key)
    else: atomic_json(folder/"manifest.json",key)
    model.eval(); result=np.empty((len(order),768),np.float32)
    with torch.no_grad():
        for start in range(0,len(order),256):
            deadline.check();end=min(len(order),start+256);path=folder/f"{start:06d}.npz";receipt=path.with_suffix(".json")
            if receipt.exists():
                proof=read(receipt);require(proof["stamp"]==stamp);verify(path,proof["file"])
                with np.load(path,allow_pickle=False) as z:
                    require(np.array_equal(z["order_ids"],order[start:end]));values=z["vectors"]
            else:
                parts=[]
                for pos in range(start,end,batch):
                    deadline.check()
                    with autocast(device,"fp16"): v=encode_pool(model,token_batch(tokens,slice(pos,min(end,pos+batch)),device))
                    parts.append(v.detach().cpu().numpy())
                values=np.concatenate(parts)
                atomic_npz(path,vectors=values,order_ids=order[start:end]);atomic_json(receipt,{"stamp":stamp,"file":record(path)})
            require(values.shape==(end-start,768) and np.isfinite(values).all() and np.allclose(np.linalg.norm(values,axis=1),1,atol=1e-3),6)
            result[start:end]=values
            if start%2048==0: emit(encoded_rows=end,total_rows=len(order))
    return result

def pool_scores(q,docs,pool):
    scores=np.full(pool.shape,-np.inf,np.float32)
    for start in range(0,len(q),16):
        part=pool[start:start+16];values=np.einsum("bd,bkd->bk",q[start:start+16],docs[np.where(part>=0,part,0)])
        scores[start:start+len(part)]=np.where(part>=0,values,-np.inf)
    return scores
def evaluate(q,docs,pool,gold,device,deadline):
    d=torch.as_tensor(np.asarray(docs).copy(),device=device);ranks=[]
    with torch.no_grad():
        for start in range(0,len(q),64):
            deadline.check();values=torch.as_tensor(q[start:start+64],device=device)@d.T
            g=torch.as_tensor(gold[start:start+len(values)],device=device);gs=values.gather(1,g[:,None])
            rank=(values>gs).sum(1)+((values==gs)&(torch.arange(len(d),device=device)[None,:]<g[:,None])).sum(1)
            ranks.extend(rank.cpu().tolist())
    ranks=np.asarray(ranks);scores=pool_scores(q,docs,pool);top=np.take_along_axis(pool,np.argsort(-scores,axis=1,kind="stable")[:,:10],1)
    return {"full_r1":float((ranks<1).mean()),"full_r10":float((ranks<10).mean()),"full_r200":float((ranks<200).mean()),"pool_r10":float(np.any(top==gold[:,None],axis=1).mean())}

def write_manifest(root,state):
    names=("best_encoder.pt","last.pt","best_products.npy","best_dev.npy","selection.json","progress.json","environment.json","identity.json","amendment.json","benchmark.json","budget_estimate.json","epoch0_comparison.json","negative_pool.npz","negative_pool.json","dev_pool_scores.npz","test_pool_scores.npz","dev_export.json","test_export.json")
    atomic_json(root/"checkpoint_manifest.json",{"files":{n:record(root/n) for n in names if (root/n).is_file()},"step":state.get("applied",0),"epoch":state.get("epoch",0)})
def save_npy(path,values):
    tmp=path.with_name(path.name+".tmp")
    with tmp.open("wb") as f: np.save(f,values,allow_pickle=False)
    os.replace(tmp,path)

def export_scores(root,split,bundle,q,docs,selection,identity):
    checkpoint=sha(root/"best_encoder.pt")
    require(checkpoint==selection["checkpoint_sha256"] and selection["selected_epoch"]>0)
    cfg={"kind":"e5_dual_gradcache","version":1,"model":MODEL,"revision":REVISION,"code_sha256":identity["code_sha256"],
        "plan_sha256":PLAN_SHA,"base_weights_sha256":WEIGHTS_SHA,"selected_epoch":selection["selected_epoch"],
        "pool_fingerprint":bundle["manifest"]["pool_fingerprint"],"catalog_order_sha256":signature(bundle["order"]["products"].tolist()),
        "input_fingerprint":identity["input_fingerprint"],"selected_checkpoint_sha256":checkpoint,"similarity":"cosine",
        "amendment_fingerprint":identity["amendment_fingerprint"],"selection_receipt_sha256":sha(root/"selection.json")}
    scores=pool_scores(q,docs,bundle["pools"][split]);require(np.isfinite(scores[bundle["pools"][split]>=0]).all(),6)
    target=root/f"{split}_pool_scores.npz"
    atomic_npz(target,pool=bundle["pools"][split],scores=scores,query_ids=bundle["order"][split],model_sha256=np.array(checkpoint),
        checkpoint_sha256=np.array(checkpoint),data_hashes_json=np.array(json.dumps(bundle["manifest"]["data_hashes"],sort_keys=True)),scoring_config_json=np.array(json.dumps(cfg,sort_keys=True)))
    atomic_json(root/f"{split}_export.json",{"file":record(target),"checkpoint_sha256":checkpoint,"scoring_config":cfg,
        "tokens_file":bundle["manifest"]["files"][f"tokens_{split}.npz"],"pool_file":bundle["manifest"]["files"][f"pool_{split}.npz"],"test_labels_used":False})

def training_batches(bundle,groups,negatives,state,device,micro):
    indices=state["order"][state["cursor"]:state["cursor"]+64]
    gold=bundle["labels"]["fit"][indices]
    negative=negatives[indices,np.random.randint(16,size=len(indices))]
    doc=np.concatenate([gold,negative])
    require((groups[gold]!=groups[negative]).all())
    return micro_batches(bundle["tokens"]["fit"],indices,device,micro),micro_batches(bundle["tokens"]["products"],doc,device,micro),groups[gold],groups[doc]

def experiment(args):
    global STAGE
    deadline=Deadline(args.max_seconds);root=args.run_dir;root.mkdir(parents=True,exist_ok=True)
    STAGE=1;pins=dependency_pins();input_dir=locate_inputs(args.input_dir,args.extract_dir);bundle=load_inputs(input_dir)
    require(torch.cuda.is_available(),5);gpus=min(2,torch.cuda.device_count()) if not args.single_gpu else 1
    device=torch.device("cuda:0");micro=8*gpus
    os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8";torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.set_num_threads(4)
    amendment={"version":1,"plan_sha256":PLAN_SHA,"content_duplicates":"private token-row+mask SHA groups; group-equivalent positives and negative exclusion",
        "epoch3_rule":"epoch2 pool R10 strictly greater than epoch1", "schedule_updates":750,"per_device_microbatch":8,
        "weight_decay":"all encoder parameters including bias and LayerNorm", "replay_tolerance":REPLAY_TOL,"baseline_tolerance":BASELINE_TOL,
        "eval_export_checkpoint_reserve_seconds":EVAL_EXPORT_RESERVE,
        "epoch0_amendment":"encode all 50000 products through same encode_all path; frozen-product AND fresh-product metrics must pass REFERENCE; fresh path is selection baseline",
        "full_frozen_cosine_gate":{"products":50000,"dev":2000,"minimum":.99999},
        "encode_order":"all query microbatches then positive+negative document microbatches", "gradient_checkpointing":False}
    identity={"version":1,"code_sha256":sha(Path(__file__)),"plan_sha256":PLAN_SHA,"input_fingerprint":signature(bundle["manifest"]),
        "input_manifest_sha256":sha(input_dir/"input_manifest.json"),"base_weights_sha256":WEIGHTS_SHA,"amendment_fingerprint":signature(amendment),
        "gpus":gpus,"microbatch":micro,"encode_order":amendment["encode_order"],"precision":"fp16","pins":pins,"torch":torch.__version__}
    if (root/"identity.json").exists(): require(read(root/"identity.json")==identity)
    else:
        require(not any(root.iterdir()));atomic_json(root/"identity.json",identity);atomic_json(root/"amendment.json",amendment)
    atomic_json(root/"environment.json",{"python":sys.version,"torch":torch.__version__,"numpy":np.__version__,"pins":pins,
        "cuda":torch.version.cuda,"gpus":[torch.cuda.get_device_name(i) for i in range(gpus)],"microbatch_total":micro,"per_device_microbatch":8,
        "precision":"fp16","all_encoder_parameters_trainable":True,"input_arrays_copied_to_run":False,"audit_included":False})
    STAGE=2;groups=content_groups(bundle["tokens"]["products"]);emit(content_duplicate_products=50000-len(np.unique(groups)))
    snapshot=download_base();seed_all();model=model_for(snapshot,device,gpus);pristine=parameter_hash(model)
    neg_path=root/"negative_pool.npz"
    if neg_path.exists():
        proof=read(root/"negative_pool.json");require(proof["identity"]==signature(identity));verify(neg_path,proof["file"])
        with np.load(neg_path,allow_pickle=False) as z: negatives=z["negatives"]
    else:
        negatives=mine_negatives(bundle,groups,device,deadline);atomic_npz(neg_path,negatives=negatives)
        atomic_json(root/"negative_pool.json",{"identity":signature(identity),"file":record(neg_path)})
    require(negatives.shape==(16000,16) and (groups[negatives]!=groups[bundle["labels"]["fit"]][:,None]).all())
    STAGE=3
    if not (root/"benchmark.json").exists():
        opt,schedule,scaler=optimizer_for(model);model.train();bench={"order":np.arange(16000),"cursor":0};durations=[]
        for _ in range(3):
            deadline.check();torch.cuda.synchronize();start=time.monotonic();opt.zero_grad(set_to_none=True)
            q,d,qi,di=training_batches(bundle,groups,negatives,bench,device,micro)
            values=gradcache_backward(model,q,d,qi,di,scaler,"fp16",check=deadline.check);optimizer_update(model,opt,scaler,schedule)
            torch.cuda.synchronize();durations.append(time.monotonic()-start);bench["cursor"]+=64;emit(benchmark_step=len(durations),seconds=durations[-1],**values)
        atomic_json(root/"benchmark.json",{"steps":3,"seconds":durations,"pristine_parameter_hash":pristine,"identity":signature(identity)})
        del model,opt,schedule,scaler,q,d;torch.cuda.empty_cache();model=model_for(snapshot,device,gpus)
    require(parameter_hash(model)==pristine==read(root/"benchmark.json")["pristine_parameter_hash"])
    opt,schedule,scaler=optimizer_for(model);seed_all()
    model.eval()
    with torch.no_grad():
        fresh=[]
        for start in range(0,128,64):
            with autocast(device,"fp16"): fresh.append(encode_pool(model,token_batch(bundle["tokens"]["products"],slice(start,start+64),device)).cpu().numpy())
        cosine=(np.concatenate(fresh)*np.asarray(bundle["frozen"]["products"][:128])).sum(1)
        require(float(cosine.min())>=.99999,9);emit(calibration_min_cosine=float(cosine.min()))
    state={"epoch":0,"cursor":0,"order":np.arange(16000),"attempted":0,"applied":0,"skipped":0,"history":[],"best":None,"phase":"evaluate","elapsed":0.}
    if (root/"last.pt").exists():
        state=load_checkpoint(root/"last.pt",model,opt,scaler,schedule,identity);deadline.prior=state["elapsed"]
    estimate=budget_estimate(read(root/"benchmark.json")["seconds"],deadline.seconds-deadline.elapsed(),
        updates=0 if state["phase"]=="done" else max(0,750-state["attempted"]))
    atomic_json(root/"budget_estimate.json",estimate)
    if not estimate["accepted"]:
        emit(benchmark_budget_rejected=1,estimated_seconds=estimate["estimated_seconds"],remaining_seconds=estimate["remaining_seconds"])
        return
    def save():
        state["elapsed"]=deadline.elapsed();save_checkpoint(root/"last.pt",model,opt,scaler,schedule,state,identity)
        atomic_json(root/"progress.json",{k:state[k] for k in ("epoch","cursor","attempted","applied","skipped","phase","elapsed")});write_manifest(root,state)
    STAGE=4
    try:
        while state["phase"]!="done":
            deadline.check()
            if state["phase"]=="evaluate":
                save();model_hash=parameter_hash(model);key={"identity":signature(identity),"epoch":state["epoch"],"model":model_hash}
                dev=encode_all(model,bundle["tokens"]["dev"],bundle["order"]["dev"],device,64,root/"eval"/str(state["epoch"])/"dev",{**key,"split":"dev"},deadline)
                docs=encode_all(model,bundle["tokens"]["products"],bundle["order"]["products"],device,64,root/"eval"/str(state["epoch"])/"products",{**key,"split":"products"},deadline)
                if state["epoch"]==0:
                    frozen_metrics=evaluate(dev,bundle["frozen"]["products"],bundle["pools"]["dev"],bundle["labels"]["dev"],device,deadline)
                    baseline_gate(frozen_metrics)
                    product_cosine=cosine_minimum(docs,bundle["frozen"]["products"])
                    dev_cosine=cosine_minimum(dev,bundle["frozen"]["dev"])
                    emit(epoch0_product_min_cosine=product_cosine,epoch0_dev_min_cosine=dev_cosine)
                metrics=evaluate(dev,docs,bundle["pools"]["dev"],bundle["labels"]["dev"],device,deadline)
                if state["epoch"]==0:
                    baseline_gate(metrics)
                    atomic_json(root/"epoch0_comparison.json",{"frozen_product_metrics":frozen_metrics,"fresh_product_metrics":metrics,
                        "product_min_cosine":product_cosine,"dev_min_cosine":dev_cosine,"products_checked":50000,"dev_checked":2000,
                        "reference_tolerance":BASELINE_TOL,"cosine_threshold":.99999,"selection_baseline":"fresh products and fresh dev"})
                state["history"].append(metrics)
                improved=state["best"] is None or metrics["pool_r10"]>state["best"]["pool_r10"]
                if improved:
                    atomic_torch(root/"best_encoder.pt",base_model(model).state_dict());save_npy(root/"best_products.npy",docs);save_npy(root/"best_dev.npy",dev)
                    state["best"]={"epoch":state["epoch"],**metrics,"checkpoint_sha256":sha(root/"best_encoder.pt")}
                emit(epoch=state["epoch"],best_epoch=state["best"]["epoch"],**metrics)
                stop=state["epoch"]==3 or (state["epoch"]==2 and not epoch3_allowed(state["history"]))
                if stop: state["phase"]="done"
                else:
                    state["epoch"]+=1;state["cursor"]=0;state["order"]=np.random.default_rng(42+state["epoch"]).permutation(16000);state["phase"]="train"
                save();del dev,docs
            else:
                model.train()
                while state["cursor"]<16000:
                    deadline.check();before=rng_state();opt.zero_grad(set_to_none=True)
                    try:
                        q,d,qi,di=training_batches(bundle,groups,negatives,state,device,micro)
                        values=gradcache_backward(model,q,d,qi,di,scaler,"fp16",check=deadline.check)
                        applied,norm=optimizer_update(model,opt,scaler,schedule)
                    except BudgetStop:
                        restore_rng(before);opt.zero_grad(set_to_none=True);raise
                    state["attempted"]+=1;state["applied"]+=applied;state["skipped"]+=1-applied;state["cursor"]+=64
                    emit(epoch=state["epoch"],attempted=state["attempted"],applied=state["applied"],skipped=state["skipped"],**values)
                    if state["attempted"]%25==0: save()
                state["phase"]="evaluate";save()
        selection={"selected_epoch":state["best"]["epoch"],"checkpoint_sha256":state["best"]["checkpoint_sha256"],
            "accepted":state["best"]["pool_r10"]>state["history"][0]["pool_r10"],"best":state["best"],"history":state["history"],
            "identity":identity,"selection_biased_dev":True,"audit_used":False,"fixed_schedule_updates":750}
        atomic_json(root/"selection.json",selection);write_manifest(root,state)
        if selection["accepted"]:
            require(sha(root/"best_encoder.pt")==selection["checkpoint_sha256"])
            base_model(model).load_state_dict(torch.load(root/"best_encoder.pt",map_location="cpu",weights_only=True),strict=True)
            docs=np.load(root/"best_products.npy",mmap_mode="r",allow_pickle=False);dev=np.load(root/"best_dev.npy",allow_pickle=False)
            export_scores(root,"dev",bundle,dev,docs,selection,identity)
            test=encode_all(model,bundle["tokens"]["test"],bundle["order"]["test"],device,64,root/"test",{"identity":signature(identity),"checkpoint":selection["checkpoint_sha256"]},deadline)
            export_scores(root,"test",bundle,test,docs,selection,identity);write_manifest(root,state)
        emit(experiment_complete=1,accepted=int(selection["accepted"]),selected_epoch=selection["selected_epoch"])
    except BudgetStop:
        save();atomic_json(root/"budget_stop.json",{"budget_exhausted":1,"elapsed":deadline.elapsed(),"phase":state["phase"],"epoch":state["epoch"],"cursor":state["cursor"]});emit(budget_exhausted=1)

def self_test():
    import io
    torch.set_num_threads(4)
    if (ROOT/"GPU_E5_DUAL_PLAN.json").is_file(): require(sha(ROOT/"GPU_E5_DUAL_PLAN.json")==PLAN_SHA)
    class Tiny(nn.Module):
        def __init__(self):
            super().__init__();self.embedding=nn.Embedding(31,8);self.dropout=nn.Dropout(.3);self.linear=nn.Linear(8,8)
        def forward(self,input_ids,attention_mask):
            return type("Out",(),{"last_hidden_state":self.linear(self.dropout(self.embedding(input_ids)))})()
    def batches(n):
        return [{"ids":torch.randint(1,31,(min(2,n-i),5)),"mask":torch.ones(min(2,n-i),5,dtype=torch.long)} for i in range(0,n,2)]
    def reference(model,qb,db,qi,di):
        q=torch.cat([encode_pool(model,x) for x in qb]);d=torch.cat([encode_pool(model,x) for x in db]);loss=multi_positive_loss(q,d,qi,di);loss.backward();return float(loss.detach())
    checks=0;seed_all();a=Tiny().train();b=copy.deepcopy(a);qb,db=batches(4),batches(8);qi=torch.tensor([1,1,2,3]);di=torch.tensor([1,1,2,3,5,1,7,8])
    initial=rng_state();loss=reference(a,qb,db,qi,di);after=rng_state();restore_rng(initial)
    scaler=torch.amp.GradScaler("cuda",enabled=False)
    got=gradcache_backward(b,qb,db,qi,di,scaler)
    maximum=max(float((x.grad-y.grad).abs().max()) for x,y in zip(a.parameters(),b.parameters()))
    require(abs(loss-got["loss"])<1e-6 and maximum<3e-5 and torch.equal(after["cpu"],rng_state()["cpu"]));checks+=1
    try: multi_positive_loss(torch.randn(2,8),torch.randn(2,8),[1,2],[8,9])
    except Error: checks+=1
    else: require(False)
    normalized=F.normalize(torch.arange(1.,25.).reshape(3,8),dim=1).numpy()
    require(cosine_minimum(normalized,normalized)>=.99999)
    try:
        with contextlib.redirect_stdout(io.StringIO()): cosine_minimum(normalized,-normalized)
    except Error: checks+=1
    else: require(False)
    estimate=budget_estimate([1.,2.,3.],5100.)
    require(estimate["accepted"] and estimate["estimated_seconds"]==5100. and not budget_estimate([1.,2.,3.],5099.)["accepted"]);checks+=1
    require(epoch3_allowed([{}, {"pool_r10":.5},{"pool_r10":.6}]) and not epoch3_allowed([{}, {"pool_r10":.5},{"pool_r10":.5}]));checks+=1
    baseline_gate(REFERENCE)
    try:
        with contextlib.redirect_stdout(io.StringIO()): baseline_gate({**REFERENCE,"pool_r10":.51})
    except Error: checks+=1
    else: require(False)
    # Negative controls: wrong RNG and an extra /n_micro cannot match reference.
    restore_rng(initial);bad=copy.deepcopy(b);bad.zero_grad();reference(bad,qb,db,qi,di)
    require(any(not torch.allclose(x.grad/len(qb+db),y.grad) for x,y in zip(a.parameters(),bad.parameters())));checks+=1
    bad.zero_grad();restore_rng(initial)
    with torch.no_grad(): [encode_pool(bad,x) for x in qb+db]
    reference(bad,qb,db,qi,di);require(any(not torch.allclose(x.grad,y.grad) for x,y in zip(a.parameters(),bad.parameters())));checks+=1
    # Exact interrupted/resumed optimizer/RNG stream, no real model or data.
    with tempfile.TemporaryDirectory(prefix="dual_synthetic_") as tmp:
        seed_all();one=Tiny().train();two=copy.deepcopy(one)
        o1=torch.optim.AdamW(one.parameters(),lr=.001);o2=torch.optim.AdamW(two.parameters(),lr=.001)
        s1=torch.optim.lr_scheduler.LambdaLR(o1,lambda x:1.);s2=torch.optim.lr_scheduler.LambdaLR(o2,lambda x:1.)
        c1=torch.amp.GradScaler("cuda",enabled=False);c2=torch.amp.GradScaler("cuda",enabled=False)
        origin=rng_state()
        def step(m,o,c,s):
            o.zero_grad();gradcache_backward(m,qb,db,qi,di,c);optimizer_update(m,o,c,s)
        step(one,o1,c1,s1);step(one,o1,c1,s1);expected=parameter_hash(one)
        restore_rng(origin);step(two,o2,c2,s2);path=Path(tmp)/"last.pt"
        save_checkpoint(path,two,o2,c2,s2,{"cursor":64},{"synthetic":1})
        resumed=Tiny().train();o3=torch.optim.AdamW(resumed.parameters(),lr=.001);s3=torch.optim.lr_scheduler.LambdaLR(o3,lambda x:1.);c3=torch.amp.GradScaler("cuda",enabled=False)
        state=load_checkpoint(path,resumed,o3,c3,s3,{"synthetic":1});step(resumed,o3,c3,s3)
        require(state["cursor"]==64 and expected==parameter_hash(resumed));checks+=1
    # Dev-label mutation cannot change fit-only sampling, RNG or first gradients.
    fit_tokens={"ids":np.arange(20,dtype=np.int32).reshape(4,5)%29+1,"mask":np.ones((4,5),np.uint8)}
    doc_tokens={"ids":np.arange(160,dtype=np.int32).reshape(32,5)%29+1,"mask":np.ones((32,5),np.uint8)}
    fake={"tokens":{"fit":fit_tokens,"products":doc_tokens},"labels":{"fit":np.array([1,2,3,4]),"dev":np.array([5,6])}}
    groups=np.arange(32);negative=np.tile(np.arange(8,24),(4,1));cursor={"order":np.arange(4),"cursor":0}
    first=Tiny().train();second=copy.deepcopy(first);start=rng_state()
    b1=training_batches(fake,groups,negative,cursor,torch.device("cpu"),2)
    gradcache_backward(first,*b1,scaler);end1=rng_state()
    restore_rng(start);fake["labels"]["dev"]=np.array([31,0])
    b2=training_batches(fake,groups,negative,cursor,torch.device("cpu"),2)
    gradcache_backward(second,*b2,scaler);end2=rng_state()
    require(all(torch.equal(x.grad,y.grad) for x,y in zip(first.parameters(),second.parameters()))
        and torch.equal(end1["cpu"],end2["cpu"]) and np.array_equal(end1["numpy"][1],end2["numpy"][1]));checks+=1
    duplicate={"ids":np.array([[1,2,0],[3,4,0],[1,2,0]],np.int32),"mask":np.array([[1,1,0]]*3,np.uint8)}
    require(np.array_equal(content_groups(duplicate),[0,1,0]));checks+=1
    with tempfile.TemporaryDirectory(prefix="dual_zip_synthetic_") as tmp:
        root=Path(tmp);source=root/"source";source.mkdir();target=root/"extracted"
        # A manifest companion without extracted numeric files must NOT hide ZIP.
        (source/"input_manifest.json").write_text("{}")
        payload=b"synthetic numeric fixture";manifest={"files":{n:{"size":len(payload),"sha256":hashlib.sha256(payload).hexdigest()} for n in FILES}}
        with zipfile.ZipFile(source/"provided_inputs.zip","w") as z:
            z.writestr("input_manifest.json",json.dumps(manifest));z.writestr("experiment_plan.json","{}")
            for name in FILES: z.writestr(name,payload)
        require(locate_inputs(source,target)==target and all(record(target/n)==manifest["files"][n] for n in FILES));checks+=1
    with tempfile.TemporaryDirectory(prefix="dual_export_synthetic_") as tmp:
        root=Path(tmp);(root/"best_encoder.pt").write_bytes(b"synthetic weights, not an actual checkpoint")
        selection={"selected_epoch":1,"checkpoint_sha256":sha(root/"best_encoder.pt")};atomic_json(root/"selection.json",selection)
        unit=F.normalize(torch.arange(1.,25.).reshape(3,8),dim=1).numpy()
        bundle={"manifest":{"pool_fingerprint":"synthetic-pool","data_hashes":{"synthetic":"provided-only"},
            "files":{n:{"size":0,"sha256":signature(n)} for n in ("tokens_dev.npz","tokens_test.npz","pool_dev.npz","pool_test.npz")}},
            "order":{"products":np.array(["synthetic_p0","synthetic_p1","synthetic_p2"]),"dev":np.array(["synthetic_d0","synthetic_d1"]),"test":np.array(["synthetic_t0","synthetic_t1"])},
            "pools":{s:np.array([[0,1,-1],[0,2,-1]],np.int32) for s in ("dev","test")}}
        identity={"code_sha256":sha(Path(__file__)),"input_fingerprint":"synthetic-input","amendment_fingerprint":"synthetic-amendment"}
        for split in ("dev","test"): export_scores(root,split,bundle,unit[:2],unit,selection,identity)
        with np.load(root/"dev_pool_scores.npz",allow_pickle=False) as d,np.load(root/"test_pool_scores.npz",allow_pickle=False) as t:
            require(str(d["scoring_config_json"])==str(t["scoring_config_json"])
                and json.loads(str(d["scoring_config_json"]))["selection_receipt_sha256"]==sha(root/"selection.json")
                and str(d["checkpoint_sha256"])==str(t["model_sha256"])==selection["checkpoint_sha256"]
                and np.isneginf(t["scores"][:,-1]).all());checks+=1
    emit(self_test_passed=1,checks=checks,max_gradient_difference=maximum)

def main(argv=None):
    global STAGE
    argsv=list(sys.argv[1:] if argv is None else argv)
    if "-f" in argsv:
        i=argsv.index("-f");del argsv[i:i+2]
    if not argsv or argsv[0].startswith("--"): argsv.insert(0,"run")
    parser=argparse.ArgumentParser(add_help=True);parser.add_argument("command",choices=("run","self-test"))
    parser.add_argument("--input-dir",type=Path,default=Path("/kaggle/input"));parser.add_argument("--run-dir",type=Path,default=Path("/kaggle/working/e5_dual"))
    parser.add_argument("--extract-dir",type=Path,default=Path("/kaggle/temp/e5_dual_inputs"));parser.add_argument("--max-seconds",type=float,default=14400.)
    parser.add_argument("--single-gpu",action="store_true")
    try:
        args=parser.parse_args(argsv)
        if args.command=="self-test": self_test();return 0
        require(0<args.max_seconds<=14400.,2);experiment(args);return 0
    except KeyboardInterrupt: emit(interrupted=1,stage=STAGE);return 130
    except Exception as error:
        code=getattr(error,"code",1)
        payload={"error_code":code,"stage":STAGE,"type":type(error).__name__,
            "frames":[{"source":Path(x.filename).name,"line":x.lineno} for x in traceback.extract_tb(error.__traceback__)]}
        if argsv[0]!="self-test":
            try: atomic_json(Path("/kaggle/working/e5_dual_error.json"),payload)
            except Exception: pass
        emit(error_code=code,stage=STAGE);return code
if __name__=="__main__": sys.exit(main())
