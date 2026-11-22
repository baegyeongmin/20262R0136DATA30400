"""Conditional offline E5-LARGE query-only FULL GradCache fine-tuning.

Default Kaggle invocation (including kernel -f argv) runs the experiment.
Explicit CLI: run --input-dir /kaggle/input --run-dir /kaggle/working/e5_large_query
             self-test  (synthetic CPU only; no installs/download/data access).
Root owns remote execution. No tokenizer, raw text, vocabulary or audit is read.
Never print exception strings, token values, IDs or paths. Only numeric progress
and private metadata receipts. Outputs are private, as are reversible input tokens.

Export NPZ: pool,scores,query_ids,model_sha256,checkpoint_sha256,
data_hashes_json,scoring_config_json; pads=-inf. Config identical across dev/test:
kind=e5_large_query_full_gradcache, version=1, code_sha256,plan_sha256,base_weights_sha256,
revision,selected_epoch,pool_fingerprint,catalog_order_sha256,input_fingerprint,
selected_checkpoint_sha256. Split token/pool SHA belongs to the export receipt.
Pristine LARGE products/dev reference are derived once BEFORE the benchmark.
Derived 1024-D products are SHA-sealed read-only and never updated thereafter.
Supplied BASE 768-D vectors are used ONLY for negative mining, never anchors.
No test encoding unless a completed selected epoch strictly improves epoch zero.
PM supplies --model-dir (or E5_MODEL_DIR), an offline snapshot named REVISION.
No dependencies are installed and no model is downloaded by this script.
"""
from __future__ import annotations
import argparse, contextlib, copy, hashlib, importlib.metadata, json, math, os
from pathlib import Path
import random, shutil, stat, sys, tempfile, time, traceback, zipfile
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
PLAN_SHA = "9171fe05c185dfc73f80aaec0b0eac9681645f621cef8685780de22c85557015"
ORIGINAL_DATASET_PLAN_SHA = "b718d280b6992862aa095cd0514d0ae8edfdcfda38f5ecd3f7168ef161f06079"
INPUT_FINGERPRINT = "5045d483c646806337cfd67950e60d446738384043b62db94448cc3e6233d271"
INPUT_MANIFEST_SHA = "56d7ba8bad7f88a61b785dc4349f5d6cd487d26a7147c750f47eba698ace3d65"
HELPER_SOURCE_SHA = "50e02e4ddd87d0ddb13fb020966258cebd7b33d03811f882847850fc455ef30b"
PARITY_AMENDMENT_SHA = "d2e0eefce49cf3982b40e9f5de901d846d6fef674695f4af7101c47b354e8bac"
POLICY_SOURCE_SHA = "9acabb7ae0887bafc24e639d381c45eaeba7bcb8de342ae18f388ced3b997aeb"
PORTABILITY_POLICY = {"min_mean_cosine":.9999,"max_abs_diff":.005,"max_pool_recall_gap":.002}
MINIMUM_ROW_COSINE = .99999
DATA_MODEL = "intfloat/e5-base-v2"
MODEL = "intfloat/e5-large-v2"
DATA_REVISION = "f52bf8ec8c7124536f0efb74aca902b2995e5bcd"
REVISION = "f169b11e22de13617baa190a028a32f3493550b6"
DATA_WEIGHTS_SHA = "d0d559c47d5f71b1d280b13b62a2657f3e3bc70c0786f9ab91a36545e6a8f693"
WEIGHTS_SHA = "d741c1a688a6169af0ecb5a047c44645cd992c31e1bf431269f98bba9ae2911a"
WEIGHTS_SIZE = 1340616616
DIM = 1024
BASE_DIM = 768
EVAL_BATCH = 64
TOKENIZER_PROOF_SHA = "c4c56ad33331763e129c4c02b65f9efbf98a5a435f07f57a31341c1e5f297fd4"
TOKENIZER_PROOF_BYTES = b'{\r\n  "model": "intfloat/e5-large-v2",\r\n  "revision": "f169b11e22de13617baa190a028a32f3493550b6",\r\n  "weights_sha256": "d741c1a688a6169af0ecb5a047c44645cd992c31e1bf431269f98bba9ae2911a",\r\n  "weights_size": 1340616616,\r\n  "hidden_size": 1024,\r\n  "layers": 24,\r\n  "vocab_size": 30522,\r\n  "model_api_source": "https://huggingface.co/api/models/intfloat/e5-large-v2/revision/f169b11e22de13617baa190a028a32f3493550b6?blobs=true",\r\n  "tokenizer_compatibility": {\r\n    "tokenizer.json": {\r\n      "base_sha256": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",\r\n      "large_sha256": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",\r\n      "semantic_compatibility": true\r\n    },\r\n    "tokenizer_config.json": {\r\n      "base_sha256": "ae83fa6ca0333117ff12606020af925d648667ef70d92ff7f27d781ba0ca4544",\r\n      "large_sha256": "ae83fa6ca0333117ff12606020af925d648667ef70d92ff7f27d781ba0ca4544",\r\n      "semantic_compatibility": true\r\n    },\r\n    "special_tokens_map.json": {\r\n      "base_sha256": "b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3",\r\n      "large_sha256": "b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3",\r\n      "semantic_compatibility": true\r\n    }\r\n  },\r\n  "provided_token_arrays_reusable": true,\r\n  "weights_downloaded": false,\r\n  "provided_data_read": false\r\n}'
FILES = tuple([f"tokens_{s}.npz" for s in ("products","fit","dev","test")]
    + ["labels.npz","order.npz","pool_dev.npz","pool_test.npz"]
    + [f"frozen_{s}.npy" for s in ("products","fit","dev")])
COUNTS = {"products":50000,"fit":16000,"dev":2000,"test":19858}
METRIC_NAMES = ("full_r1","full_r10","full_r200","pool_r10")
REPLAY_TOL = 1e-5
EVAL_EXPORT_RESERVE = 5400.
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

def gradcache_backward(model,q_batches,frozen_docs,q_ids,d_ids,scaler,precision="fp32",replay_tol=REPLAY_TOL,check=None,loss_fn=multi_positive_loss):
    """Only query gradients; documents are immutable detached constants in both terms."""
    require(model.training and q_batches and torch.is_tensor(frozen_docs) and not frozen_docs.requires_grad)
    device=q_batches[0]["ids"].device;cached=[];states=[]
    require(frozen_docs.device==device and frozen_docs.ndim==2)
    with torch.no_grad():
        for batch in q_batches:
            if check: check()
            states.append(rng_state())
            with autocast(device,precision): values=encode_pool(model,batch)
            cached.append(values.detach().float())
    final_rng=rng_state();q=torch.cat(cached).detach().requires_grad_(True)
    loss=loss_fn(q,frozen_docs.detach().float(),q_ids,d_ids);require(bool(torch.isfinite(loss)),6)
    gradients=torch.autograd.grad(loss,q)[0].split([len(x) for x in cached]);maximum=0.
    try:
        for batch,state,previous,gradient in zip(q_batches,states,cached,gradients):
            if check: check()
            restore_rng(state)
            with autocast(device,precision): current=encode_pool(model,batch)
            delta=float((current.detach().float()-previous).abs().max());maximum=max(maximum,delta)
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
def baseline_gate(metrics):
    """Schema only; the LARGE baseline is measured against its own pristine reference."""
    require(set(metrics)==set(METRIC_NAMES) and all(type(v) in (int,float) and math.isfinite(v) and 0<=v<=1 for v in metrics.values()),9)

def vector_parity(fresh,frozen):
    require(fresh.shape==frozen.shape and fresh.ndim==2 and len(fresh)>0)
    total=0.;minimum=float("inf");maximum=0.
    for start in range(0,len(fresh),1024):
        new=torch.as_tensor(np.array(fresh[start:start+1024]),dtype=torch.float32)
        old=torch.as_tensor(np.array(frozen[start:start+1024]),dtype=torch.float32)
        require(bool(torch.isfinite(new).all() and torch.isfinite(old).all()),6)
        require(bool((new.norm(dim=1)>0).all() and (old.norm(dim=1)>0).all()),9)
        cosine=(F.normalize(new,dim=1)*F.normalize(old,dim=1)).sum(1).clamp(-1.,1.)
        total+=float(cosine.double().sum());minimum=min(minimum,float(cosine.min()))
        maximum=max(maximum,float((new-old).abs().max()))
    return {"mean_cosine":total/len(fresh),"min_cosine":minimum,"max_abs_diff":maximum}

def pool_gap_allowed(first,second):
    """Fixed dev2000: inclusive .002 means exactly at most four net hits."""
    hits=[]
    for value in (first,second):
        require(isinstance(value,(int,float,np.integer,np.floating)) and not isinstance(value,(bool,np.bool_))
            and math.isfinite(value) and 0<=value<=1,9)
        count=int(round(float(value)*2000))
        require(abs(float(value)-count/2000)<=1e-12,9)
        hits.append(count)
    return abs(hits[0]-hits[1])<=4

def portability_gate(query_parity,product_parity,frozen_metrics,mixed_metrics,fresh_metrics):
    for metrics in (frozen_metrics,mixed_metrics,fresh_metrics): baseline_gate(metrics)
    for code,stats in enumerate((query_parity,product_parity)):
        require(set(stats)=={"mean_cosine","min_cosine","max_abs_diff"} and all(math.isfinite(v) for v in stats.values())
            and -1<=stats["mean_cosine"]<=1 and -1<=stats["min_cosine"]<=1 and stats["max_abs_diff"]>=0,9)
        passed=(stats["mean_cosine"]>PORTABILITY_POLICY["min_mean_cosine"]
            and stats["max_abs_diff"]<PORTABILITY_POLICY["max_abs_diff"]
            and stats["min_cosine"]>=MINIMUM_ROW_COSINE)
        if not passed:
            emit(parity_failed=1,vector_split=code,**stats);raise Error(9)
    mixed_gap=abs(mixed_metrics["pool_r10"]-frozen_metrics["pool_r10"])
    fresh_gap=abs(fresh_metrics["pool_r10"]-frozen_metrics["pool_r10"])
    mixed_allowed=pool_gap_allowed(mixed_metrics["pool_r10"],frozen_metrics["pool_r10"])
    fresh_allowed=pool_gap_allowed(fresh_metrics["pool_r10"],frozen_metrics["pool_r10"])
    if not mixed_allowed or not fresh_allowed:
        emit(parity_failed=1,fresh_query_pool_gap=mixed_gap,all_fresh_pool_gap=fresh_gap);raise Error(9)
    return mixed_gap,fresh_gap

def parity_receipt(root,identity,frozen_metrics,mixed_metrics,fresh_metrics,query_parity,product_parity,diagnostics=None):
    portability_gate(query_parity,product_parity,frozen_metrics,mixed_metrics,fresh_metrics)
    require(fresh_metrics==mixed_metrics and product_parity=={"mean_cosine":1.,"min_cosine":1.,"max_abs_diff":0.},9)
    validate_anchor_receipt(root,identity)
    receipt={"version":2,"frozen_metrics":frozen_metrics,"fresh_query_frozen_product_metrics":mixed_metrics,
        "fresh_product_metrics":fresh_metrics,"query_parity":query_parity,"product_parity":product_parity,
        "portability_policy":PORTABILITY_POLICY,"minimum_row_cosine":MINIMUM_ROW_COSINE,
        "parity_amendment_sha256":PARITY_AMENDMENT_SHA,"accepted":True,"products_checked":50000,"dev_checked":2000,
        "identity_fingerprint":signature(identity),"product_identity_only":True,"products_encoded":COUNTS["products"],
        "products_encoded_during_training":0,"products_derived_once":True,"embedding_dimension":DIM,
        "frozen_products_sha256":identity["frozen_products_sha256"],"original_dataset_plan_sha256":ORIGINAL_DATASET_PLAN_SHA,
        "derived_products_sha256":identity["derived_products_sha256"],"anchor_receipt_sha256":identity["anchor_receipt_sha256"],
        "epoch0_reference_sha256":identity["epoch0_reference_sha256"],"tokenizer_compatibility_sha256":TOKENIZER_PROOF_SHA}
    if diagnostics is not None: receipt["boundary_diagnostics"]=diagnostics
    path=root/"epoch0_comparison.json"
    if path.exists(): require(read(path)==receipt)
    else: atomic_json(path,receipt)
    return sha(path)
def cosine_minimum(fresh,frozen):
    require(fresh.shape==frozen.shape and fresh.ndim==2 and len(fresh)>0)
    minimum=float("inf")
    for start in range(0,len(fresh),1024):
        cosine=(fresh[start:start+1024]*np.asarray(frozen[start:start+1024])).sum(1)
        require(np.isfinite(cosine).all(),6);minimum=min(minimum,float(cosine.min()))
    if minimum<MINIMUM_ROW_COSINE:
        emit(failed_min_cosine=minimum)
        raise Error(9)
    return minimum
def epoch3_allowed(history):
    return history[2]["pool_r10"]>history[1]["pool_r10"]
def budget_estimate(durations,remaining,updates=750,reserve=EVAL_EXPORT_RESERVE):
    require(len(durations)==3 and all(math.isfinite(x) and x>0 for x in durations))
    require(type(updates) is int and updates>=0 and math.isfinite(remaining) and math.isfinite(reserve) and reserve>=0)
    cold_steps=int(updates>0);steady_updates=max(0,updates-cold_steps)
    cold=float(durations[0]);steady=float(max(durations[1:]))
    seconds=cold*cold_steps+steady*steady_updates+reserve
    return {"cold_step_seconds":cold,"steady_step_seconds":steady,"cold_steps_budgeted":cold_steps,
        "steady_updates_budgeted":steady_updates,"updates_budgeted":updates,
        "eval_export_checkpoint_reserve_seconds":reserve,"estimated_seconds":seconds,
        "remaining_seconds":remaining,"accepted":seconds<=remaining}

class Deadline:
    def __init__(self,seconds):
        self.start=time.monotonic();self.seconds=seconds;self.prior=0.;self.heartbeat=None;self.last_heartbeat=0.
    def elapsed(self): return self.prior+time.monotonic()-self.start
    def check(self):
        if self.heartbeat is not None and self.elapsed()-self.last_heartbeat>=30:
            self.last_heartbeat=self.elapsed();self.heartbeat()
        if self.elapsed()>=self.seconds: raise BudgetStop()

def dependency_pins():
    """Offline preflight only. PM provisions dependencies; this script never installs."""
    pins={"transformers":"4.57.3","huggingface-hub":"0.36.2","tokenizers":"0.22.2","safetensors":"0.8.0"}
    for name,version in pins.items():
        try: current=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: raise Error(4)
        require(current==version,4)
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
    require(signature(manifest)==INPUT_FINGERPRINT and sha(root/"input_manifest.json")==INPUT_MANIFEST_SHA)
    require(sha(root/"experiment_plan.json")==ORIGINAL_DATASET_PLAN_SHA)
    plan=read(root/"experiment_plan.json");require(plan["revision"]==DATA_REVISION and plan["weights_sha256"]==DATA_WEIGHTS_SHA)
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
            and len(order[split])==len(np.unique(order[split]))==count and ids.min()>=0 and ids.max()<30522
            and np.isin(mask,[0,1]).all() and (mask.sum(1)>1).all() and (np.diff(mask.astype(np.int8),axis=1)<=0).all())
    with np.load(root/"labels.npz",allow_pickle=False) as z:
        require(set(z.files)=={"fit_labels","dev_labels"});labels={s:z[s+"_labels"] for s in ("fit","dev")}
    for split in labels:
        a=labels[split];require(a.shape==(COUNTS[split],) and np.issubdtype(a.dtype,np.integer) and a.min()>=0 and a.max()<50000)
    require(np.intersect1d(labels["fit"],labels["dev"]).size==0)
    require(np.intersect1d(order["fit"],order["dev"]).size==0)
    pools={}
    for split in ("dev","test"):
        with np.load(root/f"pool_{split}.npz",allow_pickle=False) as z:
            require(set(z.files)=={"pool","query_ids"} and np.array_equal(z["query_ids"],order[split]));pools[split]=z["pool"]
        a=pools[split];require(a.shape==(COUNTS[split],600) and np.issubdtype(a.dtype,np.integer)
            and a.min()>=-1 and a.max()<50000 and ((a>=0).sum(1)>=10).all()
            and all(len(np.unique(row[row>=0]))==int((row>=0).sum()) for row in a))
    frozen={s:np.load(root/f"frozen_{s}.npy",mmap_mode="r",allow_pickle=False) for s in ("products","fit","dev")}
    for split,a in frozen.items():
        require(a.shape==(COUNTS[split],BASE_DIM) and a.dtype==np.float32)
        for start in range(0,len(a),1024): require(np.isfinite(a[start:start+1024]).all() and np.allclose(np.linalg.norm(a[start:start+1024],axis=1),1,atol=1e-3))
    require(manifest["e5_meta"]["revision"]==DATA_REVISION and manifest["e5_meta"]["weights_sha256"]==DATA_WEIGHTS_SHA)
    verify_tokenizer_compatibility(manifest["e5_meta"])
    return {"manifest":manifest,"root":root,"tokens":tokens,"order":order,"labels":labels,"pools":pools,"frozen":frozen}

def content_groups(tokens):
    lookup={}; groups=np.empty(len(tokens["ids"]),np.int64)
    for i,(ids,mask) in enumerate(zip(tokens["ids"],tokens["mask"])):
        value=hashlib.sha256(ids.tobytes()+mask.tobytes()).digest()
        if value not in lookup: lookup[value]=len(lookup)
        groups[i]=lookup[value]
    return groups

def check_large_config(config):
    require(config.get("model_type")=="bert" and config.get("hidden_size")==DIM
        and config.get("num_hidden_layers")==24 and config.get("vocab_size")==30522
        and config.get("num_attention_heads")==16 and config.get("max_position_embeddings",0)>=512)

def verify_tokenizer_compatibility(meta,config=None,proof_bytes=TOKENIZER_PROOF_BYTES):
    require(hashlib.sha256(proof_bytes).hexdigest()==TOKENIZER_PROOF_SHA)
    proof=json.loads(proof_bytes)
    require(proof["model"]==MODEL and proof["revision"]==REVISION and proof["weights_sha256"]==WEIGHTS_SHA
        and proof["weights_size"]==WEIGHTS_SIZE and proof["hidden_size"]==DIM
        and proof["layers"]==24 and proof["vocab_size"]==30522 and proof["provided_token_arrays_reusable"] is True)
    require(meta["model"]==DATA_MODEL and meta["revision"]==DATA_REVISION and meta["weights_sha256"]==DATA_WEIGHTS_SHA)
    names={"tokenizer.json","tokenizer_config.json","special_tokens_map.json"}
    require(set(proof["tokenizer_compatibility"])==names)
    for name in names:
        item=proof["tokenizer_compatibility"][name]
        require(item["semantic_compatibility"] is True and item["base_sha256"]==item["large_sha256"]
            and meta["model_files"][name]["sha256"]==item["base_sha256"])
    if config is not None: check_large_config(config)
    return TOKENIZER_PROOF_SHA

def validate_vectors(values,rows,readonly=False):
    require(values.shape==(rows,DIM) and values.dtype==np.float32)
    if readonly: require(not values.flags.writeable)
    for start in range(0,rows,1024):
        part=values[start:start+1024]
        require(np.isfinite(part).all() and np.allclose(np.linalg.norm(part,axis=1),1,atol=1e-3),6)

def local_base(snapshot):
    """Explicit offline snapshot only: no HF download, cache mutation or network."""
    require(snapshot is not None,4);snapshot=Path(snapshot).resolve()
    require(snapshot.name==REVISION and (snapshot/"model.safetensors").stat().st_size==WEIGHTS_SIZE
        and sha(snapshot/"model.safetensors")==WEIGHTS_SHA)
    config=read(snapshot/"config.json");check_large_config(config)
    from transformers.utils import logging
    logging.set_verbosity_error()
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
    require(bundle["frozen"]["products"].ndim==2 and bundle["frozen"]["products"].shape[1]==BASE_DIM
        and bundle["frozen"]["fit"].shape==(16000,BASE_DIM))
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
    model.eval(); result=np.empty((len(order),DIM),np.float32)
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
            require(values.shape==(end-start,DIM) and np.isfinite(values).all() and np.allclose(np.linalg.norm(values,axis=1),1,atol=1e-3),6)
            result[start:end]=values
            if start%2048==0: emit(encoded_rows=end,total_rows=len(order))
    return result

def pool_scores(q,docs,pool):
    require(q.ndim==docs.ndim==2 and q.shape[1]==docs.shape[1]==DIM and len(q)==len(pool))
    scores=np.full(pool.shape,-np.inf,np.float32)
    for start in range(0,len(q),16):
        part=pool[start:start+16];values=np.einsum("bd,bkd->bk",q[start:start+16],docs[np.where(part>=0,part,0)])
        scores[start:start+len(part)]=np.where(part>=0,values,-np.inf)
    return scores

def score_boundary_summary(old,new,gold_columns,boundaries,valid=None):
    """Numeric only; both gold and competitor can move, hence a 2*delta bound."""
    old=old.detach();new=new.detach();columns=torch.as_tensor(gold_columns,device=old.device,dtype=torch.long)
    require(old.shape==new.shape and old.ndim==2 and len(columns)==len(old))
    valid=torch.isfinite(old)&torch.isfinite(new) if valid is None else valid.to(old.device)
    delta=torch.where(valid,(new.double()-old.double()).abs(),torch.zeros((),device=old.device,dtype=torch.float64)).max(1).values
    active=columns>=0;c=columns.clamp_min(0);index=torch.arange(old.shape[1],device=old.device)[None,:]
    og=old.gather(1,c[:,None]);ng=new.gather(1,c[:,None])
    oldrank=((old>og)|((old==og)&(index<c[:,None]))).sum(1)
    newrank=((new>ng)|((new==ng)&(index<c[:,None]))).sum(1)
    others=old.clone();others.scatter_(1,c[:,None],-torch.inf)
    competitors=torch.topk(others,max(boundaries),dim=1,sorted=True).values
    result={}
    for k in boundaries:
        flipped=active&((oldrank<k)!=(newrank<k));margin=(og[:,0].double()-competitors[:,k-1].double()).abs()
        result[str(k)]={"rows_checked":int(active.sum()),"crossings":int(flipped.sum()),
            "max_abs_score_delta":float(delta[active].max()) if bool(active.any()) else 0.,
            "max_abs_score_delta_at_crossings":float(delta[flipped].max()) if bool(flipped.any()) else 0.,
            "max_abs_frozen_margin_at_crossings":float(margin[flipped].max()) if bool(flipped.any()) else 0.,
            "margin_exceeds_twice_delta":int((flipped&(margin>2*delta)).sum())}
    return result

def boundary_diagnostics(frozen_q,frozen_d,fresh_q,fresh_d,pool,gold,device,deadline):
    olddocs=torch.as_tensor(np.array(frozen_d),device=device);newdocs=torch.as_tensor(np.array(fresh_d),device=device)
    result={"fresh_query_frozen_product":{},"fresh_query_fresh_product":{}}
    def merge(target,part):
        for boundary,stats in part.items():
            if boundary not in target: target[boundary]=stats;continue
            for name,value in stats.items():
                if name.startswith("max_"): target[boundary][name]=max(target[boundary][name],value)
                else: target[boundary][name]+=value
    with torch.no_grad():
        for start in range(0,len(gold),64):
            deadline.check();end=min(len(gold),start+64)
            old=torch.as_tensor(np.array(frozen_q[start:end]),device=device)@olddocs.T
            mixed=torch.as_tensor(np.array(fresh_q[start:end]),device=device)@olddocs.T
            fresh=torch.as_tensor(np.array(fresh_q[start:end]),device=device)@newdocs.T
            for name,values in (("fresh_query_frozen_product",mixed),("fresh_query_fresh_product",fresh)):
                merge(result[name].setdefault("full_catalog",{}),score_boundary_summary(old,values,gold[start:end],(1,10,200)))
    del olddocs,newdocs
    original_pool=pool_scores(frozen_q,frozen_d,pool)
    mixed_pool=pool_scores(fresh_q,frozen_d,pool);fresh_pool=pool_scores(fresh_q,fresh_d,pool)
    mask=pool==gold[:,None];columns=np.where(mask.any(1),mask.argmax(1),-1)
    for name,values in (("fresh_query_frozen_product",mixed_pool),("fresh_query_fresh_product",fresh_pool)):
        result[name]["pool"]=score_boundary_summary(torch.from_numpy(original_pool),torch.from_numpy(values),columns,(10,),torch.from_numpy(pool>=0))
    return result
def evaluate(q,docs,pool,gold,device,deadline):
    validate_vectors(q,len(gold));validate_vectors(docs,len(docs),readonly=True)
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
    names=("best_encoder.pt","last.pt","best_dev.npy","selection.json","progress.json","environment.json","identity.json","preparation_identity.json","runtime_budget.json","amendment.json","benchmark.json","budget_estimate.json","epoch0_comparison.json","negative_pool.npz","negative_pool.json","dev_pool_scores.npz","test_pool_scores.npz","dev_export.json","test_export.json","anchors/derivation.json","anchors/products.npy","anchors/dev_reference.npy")
    atomic_json(root/"checkpoint_manifest.json",{"files":{n:record(root/n) for n in names if (root/n).is_file()},"step":state.get("applied",0),"epoch":state.get("epoch",0)})
def save_npy(path,values):
    tmp=path.with_name(path.name+".tmp")
    with tmp.open("wb") as f: np.save(f,values,allow_pickle=False)
    os.replace(tmp,path)

def reference_key(preparation,pristine,bundle,batch):
    return {"version":1,"preparation_identity":preparation,"pristine_parameter_hash":pristine,"dimension":DIM,
        "eval_batch":batch,"precision":"fp16","product_rows":COUNTS["products"],"dev_rows":COUNTS["dev"],
        "product_tokens_file":bundle["manifest"]["files"]["tokens_products.npz"],
        "dev_tokens_file":bundle["manifest"]["files"]["tokens_dev.npz"],
        "catalog_order_sha256":signature(bundle["order"]["products"].tolist()),
        "dev_order_sha256":signature(bundle["order"]["dev"].tolist())}

def load_large_references(root,preparation,pristine,bundle,batch):
    folder=root/"anchors";receipt=read(folder/"derivation.json")
    require(receipt["key"]==reference_key(preparation,pristine,bundle,batch) and receipt["sealed"] is True
        and receipt["products_trainable"] is False and receipt["derived_by_pristine_encoder"] is True)
    arrays={}
    for name,split in (("products.npy","products"),("dev_reference.npy","dev")):
        path=folder/name;verify(path,receipt["files"][name])
        arrays[split]=np.load(path,mmap_mode="r",allow_pickle=False)
        validate_vectors(arrays[split],COUNTS[split],readonly=True)
    return {**arrays,"receipt_sha256":sha(folder/"derivation.json"),
        "product_sha256":receipt["files"]["products.npy"]["sha256"],
        "dev_reference_sha256":receipt["files"]["dev_reference.npy"]["sha256"]}

def derive_large_references(root,preparation,pristine,bundle,model,device,batch,deadline):
    require(parameter_hash(model)==pristine)
    folder=root/"anchors";key=reference_key(preparation,pristine,bundle,batch)
    if not (folder/"derivation.json").exists():
        folder.mkdir(parents=True,exist_ok=True)
        # Only these two calls can encode product tokens; the pristine hash gates both.
        for split,name in (("products","products.npy"),("dev","dev_reference.npy")):
            deadline.check();require(parameter_hash(model)==pristine)
            values=encode_all(model,bundle["tokens"][split],bundle["order"][split],device,batch,
                folder/"chunks"/split,{**key,"split":split},deadline)
            validate_vectors(values,COUNTS[split]);target=folder/name
            if target.exists():
                previous=np.load(target,mmap_mode="r",allow_pickle=False)
                validate_vectors(previous,COUNTS[split],readonly=True);require(np.array_equal(previous,values))
                del previous
            else: save_npy(target,values)
            os.chmod(target,stat.S_IRUSR|stat.S_IRGRP|stat.S_IROTH)
        require(parameter_hash(model)==pristine)
        atomic_json(folder/"derivation.json",{"key":key,"sealed":True,"products_trainable":False,
            "derived_by_pristine_encoder":True,"files":{n:record(folder/n) for n in ("products.npy","dev_reference.npy")}})
    return load_large_references(root,preparation,pristine,bundle,batch)

def validate_anchor_receipt(root,identity):
    path=root/"anchors"/"derivation.json";require(sha(path)==identity["anchor_receipt_sha256"])
    receipt=read(path);key=receipt["key"];preparation=key["preparation_identity"]
    require(receipt["sealed"] is True and receipt["products_trainable"] is False
        and receipt["derived_by_pristine_encoder"] is True and key["dimension"]==DIM
        and key["product_rows"]==COUNTS["products"] and key["dev_rows"]==COUNTS["dev"]
        and all(identity[k]==v for k,v in preparation.items())
        and signature(preparation)==identity["preparation_identity_fingerprint"]
        and key["pristine_parameter_hash"]==identity["pristine_parameter_hash"])
    for name,field in (("products.npy","derived_products_sha256"),("dev_reference.npy","epoch0_reference_sha256")):
        verify(path.parent/name,receipt["files"][name]);require(receipt["files"][name]["sha256"]==identity[field])
    require(identity["derived_products_sha256"]==identity["frozen_products_sha256"])
    return receipt

def export_scores(root,split,bundle,q,docs,selection,identity):
    validate_selection(root,selection,identity)
    validate_anchor_receipt(root,identity)
    require(docs is bundle["anchors"]["products"] and not docs.flags.writeable)
    validate_vectors(q,len(bundle["order"][split]));validate_vectors(docs,len(bundle["order"]["products"]),readonly=True)
    checkpoint=sha(root/"best_encoder.pt")
    require(checkpoint==selection["checkpoint_sha256"] and selection["selected_epoch"]>0)
    require(selection["epoch0_parity_sha256"]==sha(root/"epoch0_comparison.json")
        and selection["parity_amendment_sha256"]==PARITY_AMENDMENT_SHA)
    cfg={"kind":"e5_large_query_full_gradcache","version":1,"model":MODEL,"revision":REVISION,"code_sha256":identity["code_sha256"],
        "plan_sha256":PLAN_SHA,"base_weights_sha256":WEIGHTS_SHA,"selected_epoch":selection["selected_epoch"],
        "pool_fingerprint":bundle["manifest"]["pool_fingerprint"],"catalog_order_sha256":signature(bundle["order"]["products"].tolist()),
        "input_fingerprint":identity["input_fingerprint"],"selected_checkpoint_sha256":checkpoint,"similarity":"cosine",
        "amendment_fingerprint":identity["amendment_fingerprint"],"selection_receipt_sha256":sha(root/"selection.json"),
        "epoch0_parity_sha256":selection["epoch0_parity_sha256"],"parity_amendment_sha256":PARITY_AMENDMENT_SHA,
        "input_manifest_sha256":identity["input_manifest_sha256"],"frozen_products_sha256":identity["frozen_products_sha256"],
        "original_dataset_plan_sha256":ORIGINAL_DATASET_PLAN_SHA,"embedding_dimension":DIM,
        "derived_products_sha256":identity["derived_products_sha256"],"anchor_receipt_sha256":identity["anchor_receipt_sha256"],
        "epoch0_reference_sha256":identity["epoch0_reference_sha256"],"tokenizer_compatibility_sha256":TOKENIZER_PROOF_SHA,
        "model_config_sha256":identity["model_config_sha256"],"pristine_parameter_hash":identity["pristine_parameter_hash"],
        "provided_base_products_sha256":identity["provided_base_products_sha256"],"provided_base_fit_sha256":identity["provided_base_fit_sha256"]}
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
    doc=np.concatenate([gold,negative]);require((groups[gold]!=groups[negative]).all())
    anchors=bundle["anchors"]["products"]
    require(anchors.ndim==2 and anchors.shape[1]==DIM and not anchors.flags.writeable)
    frozen=torch.as_tensor(np.array(anchors[doc],copy=True),device=device,dtype=torch.float32)
    return micro_batches(bundle["tokens"]["fit"],indices,device,micro),frozen,groups[gold],groups[doc]

def validate_selection(root,selection,identity):
    require(read(root/"selection.json")==selection and selection["identity"]==identity)
    require(identity["code_sha256"]==sha(Path(__file__)) and identity["plan_sha256"]==PLAN_SHA
        and identity["base_weights_sha256"]==WEIGHTS_SHA and identity["input_fingerprint"]==INPUT_FINGERPRINT
        and identity["input_manifest_sha256"]==INPUT_MANIFEST_SHA
        and identity["original_dataset_plan_sha256"]==ORIGINAL_DATASET_PLAN_SHA
        and identity["tokenizer_compatibility_sha256"]==TOKENIZER_PROOF_SHA and identity["embedding_dimension"]==DIM)
    validate_anchor_receipt(root,identity)
    history=selection["history"];require(len(history) in (3,4))
    for metrics in history: baseline_gate(metrics)
    require((len(history)==4)==epoch3_allowed(history))
    epoch=max(range(len(history)),key=lambda i:history[i]["pool_r10"])
    require(epoch==selection["selected_epoch"]==selection["best"]["epoch"] and epoch>0
        and selection["accepted"] is True and history[epoch]["pool_r10"]>history[0]["pool_r10"]
        and selection["audit_used"] is False and selection["selection_biased_dev"] is True
        and selection["fixed_schedule_updates"]==750)
    require(all(selection["best"][k]==v for k,v in history[epoch].items()))
    require(selection["checkpoint_sha256"]==selection["best"]["checkpoint_sha256"]==sha(root/"best_encoder.pt"))
    require(selection["epoch0_parity_sha256"]==sha(root/"epoch0_comparison.json")
        and selection["parity_amendment_sha256"]==PARITY_AMENDMENT_SHA)
    receipt=read(root/"epoch0_comparison.json")
    require(receipt["version"]==2 and receipt["accepted"] is True and receipt["product_identity_only"] is True
        and receipt["fresh_query_frozen_product_metrics"]==receipt["fresh_product_metrics"]==history[0]
        and receipt["identity_fingerprint"]==signature(identity)
        and receipt["frozen_products_sha256"]==identity["frozen_products_sha256"]
        and receipt["original_dataset_plan_sha256"]==ORIGINAL_DATASET_PLAN_SHA
        and receipt["portability_policy"]==PORTABILITY_POLICY and receipt["minimum_row_cosine"]==MINIMUM_ROW_COSINE
        and receipt["parity_amendment_sha256"]==PARITY_AMENDMENT_SHA
        and receipt["derived_products_sha256"]==identity["derived_products_sha256"]
        and receipt["anchor_receipt_sha256"]==identity["anchor_receipt_sha256"]
        and receipt["epoch0_reference_sha256"]==identity["epoch0_reference_sha256"]
        and receipt["tokenizer_compatibility_sha256"]==TOKENIZER_PROOF_SHA
        and receipt["embedding_dimension"]==DIM and receipt["products_encoded_during_training"]==0)
    require(receipt["product_parity"]=={"mean_cosine":1.,"min_cosine":1.,"max_abs_diff":0.})
    portability_gate(receipt["query_parity"],receipt["product_parity"],receipt["frozen_metrics"],history[0],history[0])

def experiment(args):
    global STAGE
    require(0<args.max_seconds<=14400.,2)
    deadline=Deadline(args.max_seconds);root=args.run_dir;root.mkdir(parents=True,exist_ok=True)
    budget_path=root/"runtime_budget.json"
    budget_identity={"code_sha256":sha(Path(__file__)),"plan_sha256":PLAN_SHA,"max_seconds":args.max_seconds}
    if budget_path.exists():
        previous=read(budget_path);require(previous["identity"]==budget_identity and previous["elapsed"]>=0)
        deadline.prior=previous["elapsed"]
    else: require(not any(root.iterdir()))
    def save_budget(): atomic_json(budget_path,{"identity":budget_identity,"elapsed":deadline.elapsed()})
    deadline.heartbeat=save_budget
    save_budget()
    try: deadline.check();run_experiment(args,deadline)
    except BudgetStop:
        atomic_json(root/"budget_stop.json",{"budget_exhausted":1,"elapsed":deadline.elapsed(),"stage":STAGE})
        emit(budget_exhausted=1,stage=STAGE)
    finally:
        save_budget()
        write_manifest(root,read(root/"progress.json") if (root/"progress.json").exists() else {})

def run_experiment(args,deadline):
    global STAGE
    # Force offline loading even if the parent bootstrap used an online environment.
    os.environ["HF_HUB_OFFLINE"]="1";os.environ["TRANSFORMERS_OFFLINE"]="1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"]="1";os.environ["TOKENIZERS_PARALLELISM"]="false"
    require(sha(ROOT/"GPU_E5_LARGE_QUERY_PLAN.json")==PLAN_SHA)
    root=args.run_dir
    STAGE=1;pins=dependency_pins();input_dir=locate_inputs(args.input_dir,args.extract_dir);bundle=load_inputs(input_dir)
    require(torch.cuda.is_available(),5);gpus=min(2,torch.cuda.device_count()) if not args.single_gpu else 1
    require(all("T4" in torch.cuda.get_device_name(i) for i in range(gpus)),5)
    device=torch.device("cuda:0");micro=4*gpus
    os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8";torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.set_num_threads(4)
    amendment={"version":2,"plan_sha256":PLAN_SHA,"parity_amendment_sha256":PARITY_AMENDMENT_SHA,
        "original_dataset_plan_sha256":ORIGINAL_DATASET_PLAN_SHA,"helper_source_sha256":HELPER_SOURCE_SHA,
        "content_duplicates":"private token-row+mask SHA groups; group-equivalent positives and negative exclusion",
        "epoch3_rule":"epoch2 pool R10 strictly greater than epoch1","schedule_updates":750,"per_device_microbatch":4,
        "weight_decay":"all query encoder parameters including bias and LayerNorm","replay_tolerance":REPLAY_TOL,
        "eval_export_checkpoint_reserve_seconds":EVAL_EXPORT_RESERVE,"portability_policy":PORTABILITY_POLICY,
        "minimum_row_cosine":MINIMUM_ROW_COSINE,"policy_source_sha256":POLICY_SOURCE_SHA,
        "attention_implementation":"eager","reference_attention_implementation":"eager",
        "epoch0_amendment":"fresh LARGE queries versus pristine LARGE reference; exact derived product identity",
        "encode_order":"query microbatches only; pristine-derived LARGE frozen product vectors","gradient_checkpointing":False,
        "product_encoding_during_training":0,"runtime_cap_seconds":14400,"eval_batch":EVAL_BATCH,
        "pristine_product_derivation":True,"embedding_dimension":DIM,"tokenizer_compatibility_sha256":TOKENIZER_PROOF_SHA}
    snapshot=local_base(args.model_dir)
    verify_tokenizer_compatibility(bundle["manifest"]["e5_meta"],read(snapshot/"config.json"))
    preparation={"version":1,"code_sha256":sha(Path(__file__)),"plan_sha256":PLAN_SHA,"model":MODEL,"revision":REVISION,
        "input_fingerprint":signature(bundle["manifest"]),"input_manifest_sha256":sha(input_dir/"input_manifest.json"),
        "base_weights_sha256":WEIGHTS_SHA,"model_config_sha256":sha(snapshot/"config.json"),
        "amendment_fingerprint":signature(amendment),"parity_amendment_sha256":PARITY_AMENDMENT_SHA,
        "original_dataset_plan_sha256":ORIGINAL_DATASET_PLAN_SHA,"tokenizer_compatibility_sha256":TOKENIZER_PROOF_SHA,
        "provided_base_products_sha256":bundle["manifest"]["files"]["frozen_products.npy"]["sha256"],
        "provided_base_fit_sha256":bundle["manifest"]["files"]["frozen_fit.npy"]["sha256"],"embedding_dimension":DIM,
        "gpus":gpus,"microbatch":micro,"eval_batch":EVAL_BATCH,"encode_order":amendment["encode_order"],
        "precision":"fp16","pins":pins,"torch":torch.__version__}
    if (root/"preparation_identity.json").exists():
        require(read(root/"preparation_identity.json")==preparation and read(root/"amendment.json")==amendment)
    else:
        require(set(p.name for p in root.iterdir())<={"runtime_budget.json"})
        atomic_json(root/"preparation_identity.json",preparation);atomic_json(root/"amendment.json",amendment)
    atomic_json(root/"environment.json",{"python":sys.version,"torch":torch.__version__,"numpy":np.__version__,"pins":pins,
        "cuda":torch.version.cuda,"gpus":[torch.cuda.get_device_name(i) for i in range(gpus)],"microbatch_total":micro,
        "per_device_microbatch":4,"eval_batch_total":EVAL_BATCH,"precision":"fp16","all_encoder_parameters_trainable":True,
        "products_frozen_after_pristine_derivation":True,"product_encoding_during_training":0,
        "input_arrays_copied_to_run":False,"audit_included":False,"offline":True,"embedding_dimension":DIM})
    STAGE=2;groups=content_groups(bundle["tokens"]["products"]);emit(content_duplicate_products=50000-len(np.unique(groups)))
    seed_all();model=model_for(snapshot,device,gpus);pristine=parameter_hash(model)
    require(all(p.requires_grad for p in model.parameters()))
    bundle["anchors"]=derive_large_references(root,preparation,pristine,bundle,model,device,EVAL_BATCH,deadline)
    identity={**preparation,"preparation_identity_fingerprint":signature(preparation),"pristine_parameter_hash":pristine,
        "frozen_products_sha256":bundle["anchors"]["product_sha256"],"derived_products_sha256":bundle["anchors"]["product_sha256"],
        "epoch0_reference_sha256":bundle["anchors"]["dev_reference_sha256"],"anchor_receipt_sha256":bundle["anchors"]["receipt_sha256"]}
    if (root/"identity.json").exists(): require(read(root/"identity.json")==identity)
    else: atomic_json(root/"identity.json",identity)
    validate_anchor_receipt(root,identity)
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
            values=gradcache_backward(model,q,d,qi,di,scaler,"fp16",check=deadline.check)
            applied,norm=optimizer_update(model,opt,scaler,schedule);require(applied==1,8)
            torch.cuda.synchronize();durations.append(time.monotonic()-start);bench["cursor"]+=64
            emit(benchmark_step=len(durations),seconds=durations[-1],**values)
        atomic_json(root/"benchmark.json",{"steps":3,"applied_updates":3,"seconds":durations,"pristine_parameter_hash":pristine,"identity":signature(identity)})
        del model,opt,schedule,scaler,q,d;torch.cuda.empty_cache();model=model_for(snapshot,device,gpus)
    benchmark=read(root/"benchmark.json")
    require(benchmark["steps"]==benchmark["applied_updates"]==3 and benchmark["identity"]==signature(identity)
        and parameter_hash(model)==pristine==benchmark["pristine_parameter_hash"])
    opt,schedule,scaler=optimizer_for(model);seed_all()
    state={"epoch":0,"cursor":0,"order":np.arange(16000),"attempted":0,"applied":0,"skipped":0,
        "history":[],"best":None,"phase":"evaluate","elapsed":0.}
    if (root/"last.pt").exists():
        state=load_checkpoint(root/"last.pt",model,opt,scaler,schedule,identity)
        require(deadline.elapsed()>=state["elapsed"])
    estimate=budget_estimate(benchmark["seconds"],deadline.seconds-deadline.elapsed(),
        updates=0 if state["phase"]=="done" else max(0,750-state["attempted"]))
    atomic_json(root/"budget_estimate.json",estimate)
    if not estimate["accepted"]:
        emit(benchmark_budget_rejected=1,estimated_seconds=estimate["estimated_seconds"],remaining_seconds=estimate["remaining_seconds"])
        return
    def save():
        state["elapsed"]=deadline.elapsed()
        budget=read(root/"runtime_budget.json");budget["elapsed"]=deadline.elapsed();atomic_json(root/"runtime_budget.json",budget)
        save_checkpoint(root/"last.pt",model,opt,scaler,schedule,state,identity)
        atomic_json(root/"progress.json",{k:state[k] for k in ("epoch","cursor","attempted","applied","skipped","phase","elapsed")})
        write_manifest(root,state)
    STAGE=4
    try:
        while state["phase"]!="done":
            deadline.check()
            if state["phase"]=="evaluate":
                save();validate_anchor_receipt(root,identity)
                model_hash=parameter_hash(model);key={"identity":signature(identity),"epoch":state["epoch"],"model":model_hash}
                dev=encode_all(model,bundle["tokens"]["dev"],bundle["order"]["dev"],device,EVAL_BATCH,
                    root/"eval"/str(state["epoch"])/"dev",{**key,"split":"dev"},deadline)
                docs=bundle["anchors"]["products"]
                metrics=evaluate(dev,docs,bundle["pools"]["dev"],bundle["labels"]["dev"],device,deadline)
                if state["epoch"]==0:
                    frozen_metrics=evaluate(bundle["anchors"]["dev"],docs,bundle["pools"]["dev"],bundle["labels"]["dev"],device,deadline)
                    query_parity=vector_parity(dev,bundle["anchors"]["dev"])
                    product_parity={"mean_cosine":1.,"min_cosine":1.,"max_abs_diff":0.}
                    diagnostics=boundary_diagnostics(bundle["anchors"]["dev"],docs,dev,docs,bundle["pools"]["dev"],bundle["labels"]["dev"],device,deadline)
                    state["epoch0_parity_sha256"]=parity_receipt(root,identity,frozen_metrics,metrics,metrics,query_parity,product_parity,diagnostics)
                    emit(epoch0_dev_min_cosine=query_parity["min_cosine"],frozen_pool_r10=frozen_metrics["pool_r10"],actual_baseline_pool_r10=metrics["pool_r10"])
                state["history"].append(metrics)
                if state["best"] is None or metrics["pool_r10"]>state["best"]["pool_r10"]:
                    atomic_torch(root/"best_encoder.pt",base_model(model).state_dict());save_npy(root/"best_dev.npy",dev)
                    state["best"]={"epoch":state["epoch"],**metrics,"checkpoint_sha256":sha(root/"best_encoder.pt"),
                        "dev_vectors_sha256":sha(root/"best_dev.npy")}
                emit(epoch=state["epoch"],best_epoch=state["best"]["epoch"],**metrics)
                stop=state["epoch"]==3 or (state["epoch"]==2 and not epoch3_allowed(state["history"]))
                if stop: state["phase"]="done"
                else:
                    state["epoch"]+=1;state["cursor"]=0;state["order"]=np.random.default_rng(42+state["epoch"]).permutation(16000);state["phase"]="train"
                save();del dev,docs
            else:
                parity=read(root/"epoch0_comparison.json")
                require(sha(root/"epoch0_comparison.json")==state["epoch0_parity_sha256"] and parity["accepted"] is True
                    and parity["identity_fingerprint"]==signature(identity) and parity["fresh_product_metrics"]==state["history"][0])
                validate_anchor_receipt(root,identity)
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
            "identity":identity,"selection_biased_dev":True,"audit_used":False,"fixed_schedule_updates":750,
            "epoch0_parity_sha256":state["epoch0_parity_sha256"],"parity_amendment_sha256":PARITY_AMENDMENT_SHA}
        atomic_json(root/"selection.json",selection);write_manifest(root,state)
        if selection["accepted"]:
            validate_selection(root,selection,identity);validate_anchor_receipt(root,identity)
            base_model(model).load_state_dict(torch.load(root/"best_encoder.pt",map_location="cpu",weights_only=True),strict=True)
            require(sha(root/"best_dev.npy")==state["best"]["dev_vectors_sha256"])
            docs=bundle["anchors"]["products"];dev=np.load(root/"best_dev.npy",allow_pickle=False)
            export_scores(root,"dev",bundle,dev,docs,selection,identity)
            test=encode_all(model,bundle["tokens"]["test"],bundle["order"]["test"],device,EVAL_BATCH,root/"test",
                {"identity":signature(identity),"checkpoint":selection["checkpoint_sha256"]},deadline)
            export_scores(root,"test",bundle,test,docs,selection,identity);write_manifest(root,state)
        emit(experiment_complete=1,accepted=int(selection["accepted"]),selected_epoch=selection["selected_epoch"])
    except BudgetStop:
        save();atomic_json(root/"budget_stop.json",{"budget_exhausted":1,"elapsed":deadline.elapsed(),"phase":state["phase"],
            "epoch":state["epoch"],"cursor":state["cursor"]});emit(budget_exhausted=1)

def self_test():
    """Fabricated tiny CPU tensors only; never loads supplied input/model files."""
    import io
    torch.set_num_threads(4)
    require(sha(ROOT/"GPU_E5_LARGE_QUERY_PLAN.json")==PLAN_SHA)
    class Tiny(nn.Module):
        def __init__(self,width=8):
            super().__init__();self.embedding=nn.Embedding(31,8);self.dropout=nn.Dropout(.3);self.linear=nn.Linear(8,width);self.calls=0
        def forward(self,input_ids,attention_mask):
            self.calls+=1
            return type("Out",(),{"last_hidden_state":self.linear(self.dropout(self.embedding(input_ids)))})()
    def batches(n):
        return [{"ids":torch.randint(1,31,(min(2,n-i),5)),"mask":torch.ones(min(2,n-i),5,dtype=torch.long)} for i in range(0,n,2)]
    def reference(model,qb,docs,qi,di):
        q=torch.cat([encode_pool(model,x) for x in qb]);loss=multi_positive_loss(q,docs.detach(),qi,di)
        loss.backward();return float(loss.detach())
    checks=0
    def rejects(call,code=None):
        nonlocal checks
        try:
            with contextlib.redirect_stdout(io.StringIO()): call()
        except Error as e:
            require(code is None or e.code==code);checks+=1
        else: require(False)
    seed_all();a=Tiny().train();b=copy.deepcopy(a);qb=batches(4)
    docs=F.normalize(torch.randn(8,8),dim=1);original_docs=docs.clone()
    qi=torch.tensor([1,1,2,3]);di=torch.tensor([1,1,2,3,5,1,7,8])
    initial=rng_state();loss=reference(a,qb,docs,qi,di);after=rng_state();restore_rng(initial)
    scaler=torch.amp.GradScaler("cuda",enabled=False);got=gradcache_backward(b,qb,docs,qi,di,scaler)
    maximum=max(float((x.grad-y.grad).abs().max()) for x,y in zip(a.parameters(),b.parameters()))
    require(abs(loss-got["loss"])<1e-6 and maximum<3e-5 and got["replay_max_abs"]==0
        and torch.equal(after["cpu"],rng_state()["cpu"]) and a.calls==len(qb) and b.calls==2*len(qb)
        and all(x.grad is not None and bool(torch.isfinite(x.grad).all()) for x in b.parameters()))
    checks+=1
    require(docs.grad is None and torch.equal(docs,original_docs));checks+=1
    # Repeat the reference comparison at the production output width, without a real BERT.
    large_a=Tiny(DIM).train();large_b=copy.deepcopy(large_a)
    large_docs=F.normalize(torch.randn(8,DIM),dim=1);large_origin=rng_state()
    large_loss=reference(large_a,qb,large_docs,qi,di);large_after=rng_state();restore_rng(large_origin)
    large_got=gradcache_backward(large_b,qb,large_docs,qi,di,scaler)
    large_maximum=max(float((x.grad-y.grad).abs().max()) for x,y in zip(large_a.parameters(),large_b.parameters()))
    require(abs(large_loss-large_got["loss"])<1e-6 and large_maximum<3e-5
        and large_docs.grad is None and torch.equal(large_after["cpu"],rng_state()["cpu"]));checks+=1
    # Three synthetic benchmark updates must be discarded, including optimizer/RNG state.
    bench=Tiny(DIM).train();pristine_state=copy.deepcopy(bench.state_dict());pristine_hash=parameter_hash(bench)
    bench_opt=torch.optim.AdamW(bench.parameters(),lr=2e-5,weight_decay=.01)
    seed_all();reset_rng=rng_state()
    for _ in range(3):
        bench_opt.zero_grad();gradcache_backward(bench,qb,large_docs,qi,di,scaler)
        require(optimizer_update(bench,bench_opt,scaler)[0]==1)
    require(parameter_hash(bench)!=pristine_hash)
    reset=Tiny(DIM).train();reset.load_state_dict(pristine_state);fresh_opt=torch.optim.AdamW(reset.parameters(),lr=2e-5,weight_decay=.01)
    seed_all();require(parameter_hash(reset)==pristine_hash and not fresh_opt.state
        and torch.equal(reset_rng["cpu"],rng_state()["cpu"]));checks+=1
    rejects(lambda:gradcache_backward(b,qb,docs.clone().requires_grad_(),qi,di,scaler))
    rejects(lambda:multi_positive_loss(torch.randn(2,8),torch.randn(2,8),[1,2],[8,9]))
    # Check the complete multi-positive formula and nonzero reverse-term query gradient.
    latent=F.normalize(torch.randn(4,8),dim=1).requires_grad_();logits=latent@docs.T/.03
    positive=qi[:,None]==di[None,:];reverse=di[:4,None]==qi[None,:]
    forward=(torch.logsumexp(logits,1)-torch.logsumexp(logits.masked_fill(~positive,-torch.inf),1)).mean()
    back=(torch.logsumexp(logits[:,:4].T,1)-torch.logsumexp(logits[:,:4].T.masked_fill(~reverse,-torch.inf),1)).mean()
    require(torch.allclose(multi_positive_loss(latent,docs,qi,di),forward+.25*back)
        and float(torch.autograd.grad(back,latent,retain_graph=True)[0].abs().max())>0);checks+=1
    # Missing RNG replay and an extra microbatch divisor must both be detectable.
    bad=copy.deepcopy(b);bad.zero_grad();restore_rng(initial);reference(bad,qb,docs,qi,di)
    require(any(not torch.allclose(x.grad/len(qb),y.grad) for x,y in zip(a.parameters(),bad.parameters())));checks+=1
    bad.zero_grad();restore_rng(initial)
    with torch.no_grad(): [encode_pool(bad,x) for x in qb]
    reference(bad,qb,docs,qi,di);require(any(not torch.allclose(x.grad,y.grad) for x,y in zip(a.parameters(),bad.parameters())));checks+=1
    # Budget interruption during replay restores the RNG stream after query caching.
    restore_rng(initial);interrupted=Tiny().train();interrupted.load_state_dict(a.state_dict());restore_rng(initial)
    calls=0
    def stop_replay():
        nonlocal calls
        calls+=1
        if calls>len(qb): raise BudgetStop()
    try: gradcache_backward(interrupted,qb,docs,qi,di,scaler,check=stop_replay)
    except BudgetStop: require(torch.equal(after["cpu"],rng_state()["cpu"]));checks+=1
    else: require(False)
    with tempfile.TemporaryDirectory(prefix="query_full_resume_synthetic_") as tmp:
        seed_all();one=Tiny().train();two=copy.deepcopy(one)
        def setup(m):
            o=torch.optim.AdamW(m.parameters(),lr=.001)
            return o,torch.optim.lr_scheduler.LambdaLR(o,lambda x:1.),torch.amp.GradScaler("cuda",enabled=False)
        o1,s1,c1=setup(one);o2,s2,c2=setup(two);origin=rng_state()
        def step(m,o,c,s):
            # Exercise all three saved RNG streams in the update sequence.
            random.random();np.random.randint(16);o.zero_grad();gradcache_backward(m,qb,docs,qi,di,c);optimizer_update(m,o,c,s)
        step(one,o1,c1,s1);step(one,o1,c1,s1);expected=parameter_hash(one);expected_rng=rng_state()
        restore_rng(origin);step(two,o2,c2,s2);path=Path(tmp)/"last.pt"
        save_checkpoint(path,two,o2,c2,s2,{"cursor":64},{"synthetic":1})
        resumed=Tiny().train();o3,s3,c3=setup(resumed)
        state=load_checkpoint(path,resumed,o3,c3,s3,{"synthetic":1});step(resumed,o3,c3,s3);observed=rng_state()
        require(state["cursor"]==64 and expected==parameter_hash(resumed) and s1.state_dict()==s3.state_dict()
            and torch.equal(expected_rng["cpu"],observed["cpu"]) and expected_rng["python"]==observed["python"]
            and np.array_equal(expected_rng["numpy"][1],observed["numpy"][1])
            and expected_rng["numpy"][2:]==observed["numpy"][2:]);checks+=1
        rejects(lambda:load_checkpoint(path,resumed,o3,c3,s3,{"synthetic":2}))
    fit_tokens={"ids":np.arange(20,dtype=np.int32).reshape(4,5)%29+1,"mask":np.ones((4,5),np.uint8)}
    frozen=F.normalize(torch.randn(32,DIM),dim=1).numpy();frozen.setflags(write=False)
    fake={"tokens":{"fit":fit_tokens},"anchors":{"products":frozen},"labels":{"fit":np.array([1,2,3,4]),"dev":np.array([5,6])}}
    groups=np.arange(32);negative=np.tile(np.arange(8,24),(4,1));cursor={"order":np.arange(4),"cursor":0}
    first=Tiny(DIM).train();second=copy.deepcopy(first);start=rng_state()
    b1=training_batches(fake,groups,negative,cursor,torch.device("cpu"),2);gradcache_backward(first,*b1,scaler);end1=rng_state()
    restore_rng(start);fake["labels"]["dev"]=np.array([31,0])
    b2=training_batches(fake,groups,negative,cursor,torch.device("cpu"),2);gradcache_backward(second,*b2,scaler);end2=rng_state()
    require(all(torch.equal(x.grad,y.grad) for x,y in zip(first.parameters(),second.parameters()))
        and torch.equal(end1["cpu"],end2["cpu"]) and np.array_equal(end1["numpy"][1],end2["numpy"][1])
        and b1[1].shape==(8,DIM) and not b1[1].requires_grad);checks+=1
    duplicate={"ids":np.array([[1,2,0],[3,4,0],[1,2,0]],np.int32),"mask":np.array([[1,1,0]]*3,np.uint8)}
    require(np.array_equal(content_groups(duplicate),[0,1,0]));checks+=1
    wrong=negative.copy();wrong[:,0]=fake["labels"]["fit"]
    # Force every sampled column to a duplicate gold group, independent of RNG.
    wrong[:]=fake["labels"]["fit"][:,None]
    rejects(lambda:training_batches(fake,groups,wrong,cursor,torch.device("cpu"),2))
    # Synthetic full-catalog mining: gold-content twins are never among top16.
    mini=F.normalize(torch.randn(32,BASE_DIM),dim=1).numpy();mini_groups=np.arange(32);mini_groups[1]=mini_groups[0]
    mining={"frozen":{"products":mini,"fit":np.repeat(mini[:1],16000,axis=0)},"labels":{"fit":np.zeros(16000,np.int32)}}
    mined=mine_negatives(mining,mini_groups,torch.device("cpu"),Deadline(60))
    require(mined.shape==(16000,16) and (mini_groups[mined]!=mini_groups[0]).all());checks+=1
    good={"mean_cosine":1.,"min_cosine":1.,"max_abs_diff":0.}
    metrics={"full_r1":.2,"full_r10":.4,"full_r200":.8,"pool_r10":.5105}
    require(pool_gap_allowed(.5125,.5105) and pool_gap_allowed(.5105,.5085)
        and not pool_gap_allowed(.513,.5105) and not pool_gap_allowed(.5105,.508));checks+=1
    portability_gate(good,good,metrics,{**metrics,"pool_r10":.5125},{**metrics,"pool_r10":.5085});checks+=1
    rejects(lambda:pool_gap_allowed(.510500000002,.5105),9)
    require(pool_gap_allowed(.5105000000005,.5105));checks+=1
    portability_gate({**good,"min_cosine":.99999},good,metrics,metrics,metrics);checks+=1
    with tempfile.TemporaryDirectory(prefix="query_full_policy_synthetic_") as tmp:
        root=Path(tmp);identity={"frozen_products_sha256":signature("synthetic")}
        for split in (0,1):
            for field,value in (("mean_cosine",.9999),("max_abs_diff",.005),("min_cosine",.999989)):
                stats=[dict(good),dict(good)];stats[split][field]=value
                rejects(lambda:parity_receipt(root,identity,metrics,metrics,metrics,*stats),9)
                require(not (root/"epoch0_comparison.json").exists())
        rejects(lambda:parity_receipt(root,identity,metrics,{**metrics,"pool_r10":.513},metrics,good,good),9)
        rejects(lambda:parity_receipt(root,identity,metrics,metrics,{**metrics,"pool_r10":.508},good,good),9)
    normalized=F.normalize(torch.arange(1.,25.).reshape(3,8),dim=1).numpy()
    stats=vector_parity(normalized,normalized);require(stats["mean_cosine"]<=1 and stats["min_cosine"]<=1);checks+=1
    require(epoch3_allowed([{}, {"pool_r10":.5},{"pool_r10":.6}])
        and not epoch3_allowed([{}, {"pool_r10":.5},{"pool_r10":.5}]));checks+=1
    estimate=budget_estimate([1.,2.,3.],7648.)
    require(estimate["accepted"] and estimate["estimated_seconds"]==7648.
        and estimate["cold_steps_budgeted"]==1 and estimate["steady_updates_budgeted"]==749
        and not budget_estimate([1.,2.,3.],7647.)["accepted"]);checks+=1
    estimate=budget_estimate([4.206,2.094,2.044],14400.)
    require(abs(estimate["estimated_seconds"]-(4.206+749*2.094+5400))<1e-9
        and estimate["updates_budgeted"]==750 and estimate["steady_step_seconds"]==2.094);checks+=1
    require(budget_estimate([100.,2.,3.],5400.,updates=0)["estimated_seconds"]==5400.
        and budget_estimate([100.,2.,3.],5500.,updates=1)["estimated_seconds"]==5500.);checks+=1
    from unittest.mock import patch
    proof=json.loads(TOKENIZER_PROOF_BYTES)
    meta={"model":DATA_MODEL,"revision":DATA_REVISION,"weights_sha256":DATA_WEIGHTS_SHA,
        "model_files":{n:{"sha256":x["base_sha256"]} for n,x in proof["tokenizer_compatibility"].items()}}
    config={"model_type":"bert","hidden_size":DIM,"num_hidden_layers":24,"vocab_size":30522,
        "num_attention_heads":16,"max_position_embeddings":512}
    require(verify_tokenizer_compatibility(meta,config)==TOKENIZER_PROOF_SHA);checks+=1
    rejects(lambda:verify_tokenizer_compatibility(meta,config,TOKENIZER_PROOF_BYTES+b" "))
    for name in proof["tokenizer_compatibility"]:
        wrong=copy.deepcopy(meta);wrong["model_files"][name]["sha256"]="0"*64
        rejects(lambda:verify_tokenizer_compatibility(wrong,config))
    rejects(lambda:verify_tokenizer_compatibility({**meta,"revision":REVISION},config))
    for key,value in (("hidden_size",BASE_DIM),("num_hidden_layers",12),("vocab_size",30523),("num_attention_heads",12)):
        rejects(lambda:verify_tokenizer_compatibility(meta,{**config,key:value}))
    rejects(lambda:validate_vectors(np.zeros((3,BASE_DIM),np.float32),3))
    rejects(lambda:pool_scores(np.zeros((2,DIM),np.float32),np.zeros((3,BASE_DIM),np.float32),np.zeros((2,2),np.int32)))
    bad_anchor={**fake,"anchors":{"products":np.zeros((32,BASE_DIM),np.float32)}}
    rejects(lambda:training_batches(bad_anchor,groups,negative,cursor,torch.device("cpu"),2))
    with tempfile.TemporaryDirectory(prefix="large_anchors_export_synthetic_") as tmp,patch.dict(COUNTS,{"products":3,"dev":2}):
        root=Path(tmp);(root/"best_encoder.pt").write_bytes(b"synthetic checkpoint")
        preparation={"code_sha256":sha(Path(__file__)),"plan_sha256":PLAN_SHA,"model":MODEL,"revision":REVISION,
            "input_fingerprint":INPUT_FINGERPRINT,"input_manifest_sha256":INPUT_MANIFEST_SHA,"base_weights_sha256":WEIGHTS_SHA,
            "amendment_fingerprint":signature("synthetic amendment"),"model_config_sha256":signature(config),
            "original_dataset_plan_sha256":ORIGINAL_DATASET_PLAN_SHA,"embedding_dimension":DIM,
            "tokenizer_compatibility_sha256":TOKENIZER_PROOF_SHA,
            "provided_base_products_sha256":signature("base product mining only"),"provided_base_fit_sha256":signature("base fit mining only")}
        token_record={"size":0,"sha256":signature("synthetic tokens")}
        bundle={"manifest":{"pool_fingerprint":"synthetic-pool","data_hashes":{"synthetic":"provided-only"},
            "files":{n:token_record for n in ("tokens_products.npz","tokens_dev.npz","tokens_test.npz","pool_dev.npz","pool_test.npz")}},
            "tokens":{"products":{"ids":np.arange(15,dtype=np.int32).reshape(3,5)%29+1,"mask":np.ones((3,5),np.uint8)},
                "dev":{"ids":np.arange(10,dtype=np.int32).reshape(2,5)%29+1,"mask":np.ones((2,5),np.uint8)}},
            "order":{"products":np.arange(3),"dev":np.arange(2),"test":np.arange(2)},
            "pools":{x:np.array([[0,1,-1],[0,2,-1]],np.int32) for x in ("dev","test")}}
        pristine_model=Tiny(DIM).eval();pristine=parameter_hash(pristine_model)
        anchors=derive_large_references(root,preparation,pristine,bundle,pristine_model,torch.device("cpu"),2,Deadline(60))
        bundle["anchors"]=anchors;original_calls=pristine_model.calls
        repeated=derive_large_references(root,preparation,pristine,bundle,pristine_model,torch.device("cpu"),2,Deadline(60))
        require(pristine_model.calls==original_calls and not anchors["products"].flags.writeable
            and not anchors["dev"].flags.writeable and anchors["products"].shape==(3,DIM)
            and anchors["receipt_sha256"]==repeated["receipt_sha256"] and parameter_hash(pristine_model)==pristine);checks+=1
        changed=copy.deepcopy(pristine_model)
        with torch.no_grad(): next(changed.parameters()).add_(.01)
        rejects(lambda:derive_large_references(root,preparation,pristine,bundle,changed,torch.device("cpu"),2,Deadline(60)))
        rejects(lambda:load_large_references(root,{**preparation,"plan_sha256":"0"*64},pristine,bundle,2))
        identity={**preparation,"preparation_identity_fingerprint":signature(preparation),"pristine_parameter_hash":pristine,
            "frozen_products_sha256":anchors["product_sha256"],"derived_products_sha256":anchors["product_sha256"],
            "epoch0_reference_sha256":anchors["dev_reference_sha256"],"anchor_receipt_sha256":anchors["receipt_sha256"]}
        fresh={**metrics,"pool_r10":.511};epoch1={**fresh,"pool_r10":.6}
        parity_sha=parity_receipt(root,identity,metrics,fresh,fresh,good,good)
        selection={"selected_epoch":1,"checkpoint_sha256":sha(root/"best_encoder.pt"),"accepted":True,
            "audit_used":False,"selection_biased_dev":True,"fixed_schedule_updates":750,
            "history":[fresh,epoch1,epoch1],"best":{"epoch":1,**epoch1,"checkpoint_sha256":sha(root/"best_encoder.pt")},
            "identity":identity,"epoch0_parity_sha256":parity_sha,"parity_amendment_sha256":PARITY_AMENDMENT_SHA}
        atomic_json(root/"selection.json",selection)
        for split in ("dev","test"): export_scores(root,split,bundle,anchors["dev"],anchors["products"],selection,identity)
        schema={"pool","scores","query_ids","model_sha256","checkpoint_sha256","data_hashes_json","scoring_config_json"}
        with np.load(root/"dev_pool_scores.npz",allow_pickle=False) as d,np.load(root/"test_pool_scores.npz",allow_pickle=False) as t:
            cfg=json.loads(str(d["scoring_config_json"]))
            require(set(d.files)==set(t.files)==schema and str(d["scoring_config_json"])==str(t["scoring_config_json"])
                and cfg["selection_receipt_sha256"]==sha(root/"selection.json") and cfg["plan_sha256"]==PLAN_SHA
                and cfg["code_sha256"]==sha(Path(__file__)) and cfg["frozen_products_sha256"]==anchors["product_sha256"]
                and cfg["derived_products_sha256"]==anchors["product_sha256"] and cfg["embedding_dimension"]==DIM
                and cfg["epoch0_reference_sha256"]==anchors["dev_reference_sha256"]
                and cfg["anchor_receipt_sha256"]==anchors["receipt_sha256"] and cfg["tokenizer_compatibility_sha256"]==TOKENIZER_PROOF_SHA
                and cfg["original_dataset_plan_sha256"]==ORIGINAL_DATASET_PLAN_SHA and cfg["kind"]=="e5_large_query_full_gradcache"
                and cfg["epoch0_parity_sha256"]==parity_sha and cfg["version"]==1
                and str(d["checkpoint_sha256"])==str(t["model_sha256"])==selection["checkpoint_sha256"]
                and np.isneginf(t["scores"][:,-1]).all());checks+=1
        for field,value in (("accepted",False),("audit_used",True),("fixed_schedule_updates",500),("selected_epoch",2)):
            wrong=copy.deepcopy(selection);wrong[field]=value;atomic_json(root/"selection.json",wrong)
            rejects(lambda:validate_selection(root,wrong,identity))
        wrong=copy.deepcopy(selection);wrong["history"]=wrong["history"][:2];atomic_json(root/"selection.json",wrong)
        rejects(lambda:validate_selection(root,wrong,identity))
        wrong=copy.deepcopy(selection);wrong["history"][2]={**epoch1,"pool_r10":.6005};atomic_json(root/"selection.json",wrong)
        rejects(lambda:validate_selection(root,wrong,identity))
        atomic_json(root/"selection.json",selection)
        third=copy.deepcopy(selection);third["history"]=[fresh,epoch1,{**epoch1,"pool_r10":.6005},{**epoch1,"pool_r10":.6005}]
        third["selected_epoch"]=2;third["best"]={"epoch":2,**third["history"][2],"checkpoint_sha256":selection["checkpoint_sha256"]}
        atomic_json(root/"selection.json",third);validate_selection(root,third,identity);checks+=1
        atomic_json(root/"selection.json",selection)
        rejects(lambda:export_scores(root,"test",bundle,anchors["dev"],anchors["products"].copy(),selection,identity))
        for field in ("code_sha256","plan_sha256","input_manifest_sha256","original_dataset_plan_sha256",
                      "derived_products_sha256","epoch0_reference_sha256","anchor_receipt_sha256","tokenizer_compatibility_sha256"):
            wrong_identity={**identity,field:"0"*64};wrong=copy.deepcopy(selection);wrong["identity"]=wrong_identity
            atomic_json(root/"selection.json",wrong);rejects(lambda:validate_selection(root,wrong,wrong_identity))
        atomic_json(root/"selection.json",selection)
        receipt=read(root/"epoch0_comparison.json");receipt["fresh_product_metrics"]["pool_r10"]=.5
        atomic_json(root/"epoch0_comparison.json",receipt);rejects(lambda:validate_selection(root,selection,identity))
        # A sealed file alteration fails before any cache reuse or export.
        for reference in (anchors,repeated):
            for split in ("products","dev"): reference[split]._mmap.close()
        path=root/"anchors"/"products.npy";os.chmod(path,stat.S_IRUSR|stat.S_IWUSR)
        with path.open("r+b") as f:
            f.seek(-1,2);last=f.read(1);f.seek(-1,2);f.write(bytes([last[0]^1]))
        rejects(lambda:load_large_references(root,preparation,pristine,bundle,2))
    # CLI tests stub orchestration: no real input/model/GPU/environment work occurs.
    from unittest.mock import patch
    with tempfile.TemporaryDirectory(prefix="large_budget_synthetic_") as tmp:
        args=argparse.Namespace(max_seconds=14400.,run_dir=Path(tmp));priors=[]
        with patch(__name__+".run_experiment",side_effect=lambda args,deadline:priors.append(deadline.prior)):
            experiment(args);experiment(args)
        require(priors[0]==0 and priors[1]>0 and read(args.run_dir/"runtime_budget.json")["elapsed"]>=priors[1]);checks+=1
        with patch(__name__+".run_experiment",side_effect=BudgetStop()),contextlib.redirect_stdout(io.StringIO()): experiment(args)
        require(read(args.run_dir/"budget_stop.json")["budget_exhausted"]==1);checks+=1
    ticks=[];clock=Deadline(14400);clock.prior=31;clock.heartbeat=lambda:ticks.append(1);clock.check()
    require(ticks==[1]);checks+=1
    for argv in ([],["-f","synthetic.json"],["run","--single-gpu","--max-seconds","7000","--model-dir","synthetic"],
                 ["--input-dir","synthetic-input","--run-dir","synthetic-output","--extract-dir","synthetic-extract"]):
        with patch(__name__+".experiment") as run:
            require(main(argv)==0 and run.call_count==1)
            args=run.call_args.args[0];require(0<args.max_seconds<=14400)
            if "--single-gpu" in argv: require(args.single_gpu and args.model_dir==Path("synthetic"))
        checks+=1
    with patch.dict(os.environ,{"E5_MODEL_DIR":"synthetic-offline"}),patch(__name__+".experiment") as run:
        require(main([])==0 and run.call_args.args[0].model_dir==Path("synthetic-offline"));checks+=1
    for argv in (["run","--max-seconds","14401"],["run","--max-seconds","0"],["run","--max-seconds","nan"],
                 ["run","--unknown-argument"],["-f"]):
        output=io.StringIO()
        with patch(__name__+".experiment") as run,patch(__name__+".atomic_json"),contextlib.redirect_stdout(output):
            require(main(argv)==2 and run.call_count==0)
        require(all(type(v) in (int,float) for v in json.loads(output.getvalue()).values()));checks+=1
    emit(self_test_passed=1,checks=checks,max_gradient_difference=max(maximum,large_maximum))

def main(argv=None):
    global STAGE
    import io
    argsv=list(sys.argv[1:] if argv is None else argv)
    if "-f" in argsv:
        i=argsv.index("-f")
        if i+1==len(argsv): argsv=["invalid"]
        else: del argsv[i:i+2]
    if not argsv or argsv[0].startswith("--"): argsv.insert(0,"run")
    class NumericParser(argparse.ArgumentParser):
        def error(self,message): raise Error(2)
    parser=NumericParser(add_help=True);parser.add_argument("command",choices=("run","self-test"))
    parser.add_argument("--input-dir",type=Path,default=Path("/kaggle/input"))
    parser.add_argument("--run-dir",type=Path,default=Path("/kaggle/working/e5_large_query"))
    parser.add_argument("--extract-dir",type=Path,default=Path("/kaggle/temp/e5_large_query_inputs"))
    parser.add_argument("--model-dir",type=Path,default=os.environ.get("E5_MODEL_DIR"))
    parser.add_argument("--max-seconds",type=float,default=14400.)
    parser.add_argument("--single-gpu",action="store_true")
    try:
        args=parser.parse_args(argsv)
        if args.command=="self-test":
            os.environ["CUDA_VISIBLE_DEVICES"]="";self_test();return 0
        require(0<args.max_seconds<=14400.,2)
        # Library warning strings never go to runtime logs; our own stdout is numeric.
        with contextlib.redirect_stderr(io.StringIO()): experiment(args)
        return 0
    except KeyboardInterrupt: emit(interrupted=1,stage=STAGE);return 130
    except Exception as error:
        code=getattr(error,"code",1)
        payload={"error_code":code,"stage":STAGE,"type":type(error).__name__,
            "frames":[{"source":Path(x.filename).name,"line":x.lineno} for x in traceback.extract_tb(error.__traceback__)]}
        if argsv[0]!="self-test":
            try: atomic_json(Path("/kaggle/working/e5_large_query_error.json"),payload)
            except Exception: pass
        emit(error_code=code,stage=STAGE);return code
if __name__=="__main__": sys.exit(main())

