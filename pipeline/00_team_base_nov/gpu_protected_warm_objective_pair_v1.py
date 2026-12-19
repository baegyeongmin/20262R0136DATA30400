"""Paired query-only continuation of PROTECTED terminal500; no catalog-B lineage.

run: frozen1203 warm/anchor/preparer/public/parent proof arguments, plus
 --protected-adapter PT --protected-adapter-sha H
 --protected-completion J --protected-completion-sha H
 --mined-fit NPZ --mined-fit-sha H --mining-proof J --mining-proof-sha H
 --plan J --plan-sha H --run-dir NEW --max-seconds 13800 --gpus 2.
C256 and F50000 share the SAME protected adapter, anchors, seed and draw trace.
Both250 terminals freeze before ONE native DEV2000 scoring pass each. No TEST.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, math, os, sys, tempfile, time
from pathlib import Path
PROCESS_START=time.monotonic()
os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
sys.dont_write_bytecode=True
if __name__=="__main__" and sys.argv[1:]==["self-test"]: os.environ["CUDA_VISIBLE_DEVICES"]=""
ROOT=Path(__file__).resolve().parent
CORE=("gpu_large_warm_lora_v1.py","1203c0440bc9c8c36861c37ee96e906817aff4a903ed13851d41e1601d179d6c")
PREPARER=("prepare_multiview_evidence_v1.py","757b2763128090fa555e18f353e0c91d15658d09e618c254a3a2a69a54cebeef")
COMPANION=("prepare_ce_five_view_v1.py","8b226962371053274759aebbe26fdf88ac1797f6827e2ac3794b9d04f15459c9")
PREPARED_SHA="b5e8a5b91bac66f56b0a6870d85c9ef5076caaa81c6dbd972b545fa7e9295be9"
PROTECTED_ADAPTER_SHA="f7771b448d120a1135db03d0e88b8bf8d4d121b3f78cb9f9d5bbbe2755d5a5a4"
PROTECTED_COMPLETION_SHA="7f549c85f595dd21856ec2752d42a25f075f7329c21582b4d1fc923d1f5fe76e"
MINED_FIT_SHA="28b00878bd8fd20da77a3999891551b23af56d39fd4ca217ba5c249f8f0ad945"
MINING_PROOF_SHA="89f048e9482736688af9cb7840a69b736ee6eac31247f8d208cc4e91737067a3"
PROTECTED_DEV_SCORES_SHA="2cd32aea3bf203ff256ce02039bff8b64a7294c88d6cfa17cdfea76a13e52dcf"
PREDECLARATION_SHA="d43386b2a6418f0debaaa2ef7c0873d36094f838d6a4997eab6fa53393a86db5"
NATIVE_DEV_POOL_SHA="cbb1c1ac845b2765af83cdd0ba612bba9f38cf0bffdd09e83217ea7fa1a19632"
PROTECTED_KERNEL="pure30101/data304-large-warm-lora-20261125/6"
PROTECTED_DEV_RESULT_SHA="5dee340f3b69507ef52932c9be95155eb834e7c6a40c517ea95211c7deb12ba0"
CHILD_MAX_CAP,OUTER_CAP,GPU_COUNT=13800,14400,2
CONFIG={"kind":"protected_warm_objective_pair_v1","version":1,"core_sha256":CORE[1],"preparer_sha256":PREPARER[1],
    "prepared_sha256":PREPARED_SHA,"protected_adapter_sha256":PROTECTED_ADAPTER_SHA,
    "protected_completion_sha256":PROTECTED_COMPLETION_SHA,"protected_kernel":PROTECTED_KERNEL,
    "mined_fit_sha256":MINED_FIT_SHA,"mining_proof_sha256":MINING_PROOF_SHA,
    "protected_dev_scores_sha256":PROTECTED_DEV_SCORES_SHA,"predeclaration_sha256":PREDECLARATION_SHA,
    "new_mining":False,"seed":42,"batch":32,"micro_global":8,
    "updates_per_arm":250,"warmup":25,"lr":0.0001,"weight_decay":0.01,"clip":1.0,"temperature":0.03,
    "c_bank_positions":256,"f_bank_positions":50000,"sampled_negatives":7,"hard_pool":32,
    "f_consumes_same_negative_draws":True,"query_order":"default_rng42_permutation16000_first8000",
    "equivalence_policy":"exact_frozen_large_anchor_row_bytes","reverse_loss":False,
    "rank":8,"alpha":16,"lora_dropout":0.0,"backbone_dropout":"inherited_train_mode",
    "precision":"fp16_autocast_fp32_pool_and_loss","anchor_dtype":"float32_no_renormalization",
    "amp_skip":"same_batch_rng_retry_max7","replay_tolerance":0.00001,
    "both_terminals_before_dev":True,"internal_holdout_claim":False,"parent_saw_all_fit":True,
    "parent_dev_selected":True,"selection_biased_dev":True,"dev_rows":2000,"pool_width":600,
    "dev_evaluation_per_arm":1,"dev_checkpoint_selection":False,"dev_gold_read":False,"dev_metrics_computed":False,
    "parent_dev_score_replay_rows":2000,"parent_dev_score_tolerance":0.0001,"test_used":False,"audit_used":False,
    "forecast_factor":1.5,"reserve_seconds":900,"profile_updates_per_arm":3,
    "gpu_count":2,"child_seconds":13800,"outer_seconds":14400,"paid":False,
    "recipe":"original_public_full12_replace_only_large","slot_index":10,"large_weight":2.0,
    "rrf_offset":30,"sum_dtype":"float32","lambda_tree_used":False,"recipe_export_only":True,
    "automatic_test":False,"automatic_public_submission":False}


class Error(Exception):
    def __init__(self,code=7): self.code=code
def need(v,code=7):
    if not v: raise Error(code)
def valid_sha(v): return type(v) is str and len(v)==64 and all(c in "0123456789abcdef" for c in v)
def canonical(v): return json.dumps(v,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def signature(v): return hashlib.sha256(canonical(v)).hexdigest()
def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(8<<20),b""): h.update(b)
    return h.hexdigest()
def record(path):
    p=Path(path); need(p.is_file() and not any(x.is_symlink() for x in (p,*p.parents)),3)
    return {"sha256":sha(p),"size":p.stat().st_size}
def verify(path,digest):
    need(valid_sha(digest),2); r=record(path); need(r["sha256"]==digest); return r
def read(path):
    need(Path(path).stat().st_size<=8<<20,3)
    return json.loads(Path(path).read_text(encoding="utf-8-sig"),parse_constant=lambda _:need(False,6))
def subset(body,expected):
    need(type(body) is type(expected))
    if type(expected) is dict:
        for k,v in expected.items(): need(k in body); subset(body[k],v)
    elif type(expected) is list:
        need(len(body)==len(expected))
        for a,b in zip(body,expected): subset(a,b)
    else: need(body==expected)
def emit(**v):
    need(all(type(x) in (int,float) and math.isfinite(x) for x in v.values()),6)
    print(json.dumps(v,sort_keys=True,allow_nan=False),flush=True)
def write_json(path,value):
    with Path(path).open("xb") as f: f.write(canonical(value)+b"\n"); f.flush(); os.fsync(f.fileno())
    return record(path)
def load_core():
    path=ROOT/CORE[0]; verify(path,CORE[1]); spec=importlib.util.spec_from_file_location("_protected_pair_warm_core",path)
    c=importlib.util.module_from_spec(spec); sys.modules[spec.name]=c; spec.loader.exec_module(c); verify(path,CORE[1]); return c
class Clock:
    def __init__(self,cap=CHILD_MAX_CAP,start=PROCESS_START):
        need(type(cap) in (int,float) and math.isfinite(cap) and 0<cap<=CHILD_MAX_CAP,2); self.cap=cap; self.start=start
    def remaining(self): return self.cap-(time.monotonic()-self.start)
    def check(self): need(self.remaining()>0,4)


def check_plan(p,args=None):
    subset(p,{"version":1,"kind":"protected_warm_objective_pair_plan_v1","signed_by":"PM",
        "source_sha256":sha(__file__),"core_sha256":CORE[1],"preparer_sha256":PREPARER[1],
        "prepared_sha256":PREPARED_SHA,"protocol":CONFIG,
        "protected_adapter_sha256":PROTECTED_ADAPTER_SHA,"protected_completion_sha256":PROTECTED_COMPLETION_SHA,
        "mined_fit_sha256":MINED_FIT_SHA,"native_dev_pool_sha256":NATIVE_DEV_POOL_SHA,
        "mining_proof_sha256":MINING_PROOF_SHA,"protected_dev_scores_sha256":PROTECTED_DEV_SCORES_SHA,
        "predeclaration_sha256":PREDECLARATION_SHA,
        "protected_dev_result_sha256":PROTECTED_DEV_RESULT_SHA,
        "resource":{"gpu_count":2,"child_seconds":13800,"outer_seconds":14400,"paid":False},
        "new_mining":False,"internal_holdout_claim":False,"test_used":False,"audit_used":False})
    need(valid_sha(p["mining_proof_sha256"]))
    if args:
        for key in ("protected_adapter","protected_completion","protected_dev_scores","mined_fit","mining_proof"):
            need(getattr(args,key+"_sha")==p[key+"_sha256"])
        need(args.dev_pool_sha==NATIVE_DEV_POOL_SHA and args.prepared_sha==PREPARED_SHA and args.preparer_sha==PREPARER[1])


def check_parent(c,complete,mining,records):
    subset(complete,{"updates":500,"dev_selected":False,"test_used":False,"adapter_sha256":PROTECTED_ADAPTER_SHA})
    identity=complete["identity"]
    subset(identity,{"code_sha256":CORE[1],"config":c.CONFIG,"prepared_sha256":PREPARED_SHA,
        "preparer_sha256":PREPARER[1],"warm_sha256":c.WARM_SHA,"anchors_sha256":c.ANCHORS_SHA,
        "parent_kernel":c.PARENT_KERNEL,"dev_pool_sha256":NATIVE_DEV_POOL_SHA,"gpus":2,"visible_cuda_devices":2})
    need(records["protected_adapter"]["sha256"]==complete["adapter_sha256"])
    subset(mining,{"identity":c.signature(identity),"cursor":16000,"file":records["mined_fit"],"train_only":True})
    return identity


class Sampler:
    def __init__(self,c,fit,negatives,seed=42):
        self.c=c; self.fit=fit; self.negatives=negatives; self.order=c.np.random.default_rng(seed).permutation(len(fit["gold"])); self.cursor=0
    def next(self):
        need(self.cursor+32<=len(self.order),6)
        rows=self.order[self.cursor:self.cursor+32]; self.cursor+=32
        drawn=self.c.sample_bank(self.negatives[rows],self.fit["gold"][rows]).astype(self.c.np.int64)
        return rows,drawn


def optimizer(c,net,device,total=250,warmup=25):
    opt=c.torch.optim.AdamW(c.parameters(net),lr=1e-4,weight_decay=.01,foreach=False)
    def rate(step): return (step+1)/warmup if step<warmup else .5*(1+math.cos(math.pi*min(1.,(step-warmup)/(total-warmup))))
    return opt,c.torch.optim.lr_scheduler.LambdaLR(opt,rate),c.torch.amp.GradScaler("cuda",enabled=device.type=="cuda")


def step(c,net,packed,fit,groups,anchors,sampler,state,mode,device,clock,precision="fp16"):
    rows,drawn=sampler.next(); np=c.np; torch=c.torch
    ids=drawn if mode=="c" else np.arange(len(groups),dtype=np.int64)
    need(mode in ("c","f")); docs=anchors[torch.as_tensor(ids,device=device)] if mode=="c" else anchors
    need(not docs.requires_grad and docs.dtype==torch.float32)
    before=c.capture_rng(); opt,schedule,scaler=state; skipped=0
    while True:
        clock.check(); c.restore_rng(before); net.train(); opt.zero_grad(set_to_none=True)
        result=c.gradcache_backward(net,c.batches_for(packed,rows,device,8),docs,fit["gold"][rows],ids,
            groups[fit["gold"][rows]],groups[ids],scaler,precision=precision,check=clock.check)
        applied,norm=c.optimizer_update(net,opt,schedule,scaler)
        if applied: break
        skipped+=1; need(skipped<=7,8)
    return rows,drawn,result,skipped,norm


def train_arm(c,net,packed,fit,negative,groups,anchors,mode,device,clock,updates=250,production=True):
    sampler=Sampler(c,fit,negative); state=optimizer(c,net,device); trace=hashlib.sha256(); skipped=0; visited=set()
    for update in range(updates):
        rows,drawn,values,n,norm=step(c,net,packed,fit,groups,anchors,sampler,state,mode,device,clock,
            precision="fp16" if production else "fp32")
        trace.update(rows.astype("<i8").tobytes()); trace.update(drawn.astype("<i8").tobytes())
        skipped+=n; visited.update(rows.tolist())
        if (update+1)%50==0: emit(stage=2,arm=0 if mode=="c" else 1,applied=update+1,attempted=update+1+skipped,
            skipped=skipped,loss=values["loss"],replay_max_abs=values["replay_max_abs"],elapsed_seconds=time.monotonic()-clock.start)
    need(state[1].last_epoch==updates)
    return {"applied":updates,"attempted":updates+skipped,"skipped":skipped,"unique_train_rows":len(visited),
        "batch_sequence_sha256":trace.hexdigest(),"bank_positions":256 if mode=="c" else len(groups),"last_fit_loss":values["loss"]}


def same_adapter(c,a,b): return set(a)==set(b) and all(c.torch.equal(a[k],b[k]) for k in a)
def same_rng(c,a,b):
    return (a["python"]==b["python"] and a["numpy"][0]==b["numpy"][0] and c.np.array_equal(a["numpy"][1],b["numpy"][1])
        and a["numpy"][2:]==b["numpy"][2:] and c.torch.equal(a["cpu"],b["cpu"])
        and len(a["cuda"])==len(b["cuda"]) and all(c.torch.equal(x,y) for x,y in zip(a["cuda"],b["cuda"])))


def profile_pair(c,net,packed,fit,negative,groups,anchors,device,clock,out,production=True):
    initial=c.adapter_state(net); origin=c.capture_rng(); timing={}; traces={}; rates=[]; base_hash=c.frozen_hash(net)
    def timed(fn):
        clock.check()
        if production: c.torch.cuda.synchronize()
        t=time.perf_counter(); value=fn()
        if production: c.torch.cuda.synchronize()
        return value,float(time.perf_counter()-t)
    for mode in ("c","f"):
        c.load_adapter(net,initial); c.restore_rng(origin); sampler=Sampler(c,fit,negative); state=optimizer(c,net,device)
        timing[mode]=[]; traces[mode]=hashlib.sha256()
        for _ in range(3):
            (rows,drawn,values,n,norm),seconds=timed(lambda:step(c,net,packed,fit,groups,anchors,sampler,state,mode,device,clock,
                precision="fp16" if production else "fp32")); timing[mode].append(seconds)
            traces[mode].update(rows.astype("<i8").tobytes()); traces[mode].update(drawn.astype("<i8").tobytes())
            # Timing only: FIT queries and full frozen-bank dot products; no DEV/labels.
            def inference():
                q=c.encode_rows(net,packed,rows,device,clock); return q.float()@anchors.float().T
            _,seconds=timed(inference); rates.append(seconds/len(rows))
    need(traces["c"].hexdigest()==traces["f"].hexdigest())
    temp=Path(out)/".profile_adapter.pt"
    def checkpoint():
        saved=c.adapter_state(net); c.atomic_torch(temp,saved); loaded=c.torch.load(temp,map_location="cpu",weights_only=True)
        need(same_adapter(c,saved,loaded)); record(temp); temp.unlink()
    _,checkpoint_seconds=timed(checkpoint)
    c.load_adapter(net,initial); c.restore_rng(origin)
    need(same_adapter(c,c.adapter_state(net),initial) and same_rng(c,c.capture_rng(),origin) and c.frozen_hash(net)==base_hash)
    return {"c_seconds":timing["c"],"f_seconds":timing["f"],"dev_seconds_per_row":rates,
        "checkpoint_seconds":checkpoint_seconds,"profile_trace_sha256":traces["c"].hexdigest(),
        "discarded_updates_per_arm":3,"exact_adapter_rng_reset":True,"fresh_optimizers_and_samplers":True,
        "frozen_parameter_sha256":base_hash,"dev_decoded":False}


def forecast(profile,hash_seconds,dev_rows=2000):
    def steady(k):
        v=profile[k]; need(len(v)==3 and all(type(x) is float and math.isfinite(x) and x>0 for x in v),6); return max(v[-2:])
    rates=profile["dev_seconds_per_row"]
    need(len(rates)==6 and all(type(x) is float and math.isfinite(x) and x>0 for x in rates),6)
    need(math.isfinite(hash_seconds) and hash_seconds>0 and profile["checkpoint_seconds"]>0,6)
    raw=250*(steady("c_seconds")+steady("f_seconds"))+3*dev_rows*max(rates[1:3]+rates[4:6])
    raw+=6*profile["checkpoint_seconds"]+2*hash_seconds
    return 1.5*raw+900


def scoring_config(own,args,mode,adapter_sha,c):
    return {"kind":"protected_warm_objective_scoring_v1","version":1,"source_sha256":own,"core_sha256":CORE[1],
        "preparer_sha256":PREPARER[1],"model":c.MODEL,"revision":c.REVISION,"warm_sha256":c.WARM_SHA,
        "anchors_sha256":c.ANCHORS_SHA,"parent_adapter_sha256":PROTECTED_ADAPTER_SHA,"adapter_sha256":adapter_sha,
        "arm":mode,"continuation_updates":250,"bank_positions":256 if mode=="c" else 50000,
        "plan_sha256":args.plan_sha,"query_packing":"1203_pack_505","precision":CONFIG["precision"],
        "micro_global":8,"gpu_count":2,"similarity":"cosine","anchor_dtype":"float32_no_renormalization"}


def score_pool(c,q,anchors,pool,clock):
    values=[]; torch=c.torch
    with torch.no_grad():
        for start in range(0,len(q),32):
            clock.check(); part=q[start:start+32]; scores=part.float()@anchors.float().T
            ids=torch.as_tensor(pool[start:start+len(part)],device=q.device).long()
            gathered=scores.gather(1,ids.clamp_min(0)); gathered.masked_fill_(ids<0,-torch.inf)
            values.append(gathered.cpu().numpy())
    return c.np.concatenate(values).astype(c.np.float32)


def dev_parity(c,actual,reference,pool):
    np=c.np; valid=pool>=0
    need(actual.shape==reference.shape==pool.shape and actual.dtype==reference.dtype==np.float32)
    need(np.isfinite(actual[valid]).all() and np.isfinite(reference[valid]).all()
        and np.isneginf(actual[~valid]).all() and np.isneginf(reference[~valid]).all(),6)
    error=float(np.max(np.abs(actual[valid].astype(np.float64)-reference[valid].astype(np.float64))))
    need(math.isfinite(error) and error<=0.0001,6)
    return error


def run(args):
    c=load_core(); np=c.np; torch=c.torch; device=torch.device("cuda:0"); clock=Clock(args.max_seconds)
    need(args.max_seconds==CHILD_MAX_CAP and type(args.gpus) is int and args.gpus==2,2)
    need(args.protected_adapter_sha==PROTECTED_ADAPTER_SHA and args.protected_completion_sha==PROTECTED_COMPLETION_SHA
         and args.mined_fit_sha==MINED_FIT_SHA)
    records={k:verify(getattr(args,k),getattr(args,k+"_sha")) for k in ("protected_adapter","protected_completion","protected_dev_scores","mined_fit","mining_proof","plan")}
    records["source"]=record(__file__); plan=read(args.plan); check_plan(plan,args)
    complete=read(args.protected_completion); parent=check_parent(c,complete,read(args.mining_proof),records)
    for pair in (CORE,PREPARER,COMPANION): verify(ROOT/pair[0],pair[1])
    prep=c.import_preparer(args.preparer,args.preparer_sha); need(Path(args.preparer).resolve()==(ROOT/PREPARER[0]).resolve())
    out=Path(args.run_dir); need(not out.exists(),4); out.mkdir(parents=True); begin=time.perf_counter()
    parent_proofs=c.check_parent_proofs(args); need(parent_proofs==c.PARENT_PROOFS)
    records["parent_proofs"]={k:record(getattr(args,k)) for k in c.PARENT_PROOFS}
    data=prep.load_prepared(args.input_dir,args.prepared_sha,sections=("fit",)); fit=data["fit"]; manifest=data["manifest"]
    need(fit["gold"].shape==(16000,))
    records["warm_state"]=verify(args.warm_state,c.WARM_SHA); records["anchors"]=verify(args.anchors,c.ANCHORS_SHA)
    need(records["warm_state"]["size"]==c.WARM_SIZE and records["anchors"]["size"]==c.ANCHORS_SIZE)
    raw=np.load(args.anchors,mmap_mode="r",allow_pickle=False); need(raw.shape==(50000,1024) and raw.dtype==np.float32,6)
    for i in range(0,len(raw),1024): need(np.isfinite(raw[i:i+1024]).all() and np.allclose(np.linalg.norm(raw[i:i+1024],axis=1),1,atol=.001),6)
    groups=c.anchor_groups(raw)
    with np.load(args.mined_fit,allow_pickle=False) as z: need(set(z.files)=={"negatives"}); negative=z["negatives"].copy()
    need(negative.dtype==np.int32 and negative.shape==(16000,32) and ((negative>=0)&(negative<50000)).all(),6)
    need(all(len(set(r.tolist()))==32 for r in negative) and not (groups[negative]==groups[fit["gold"],None]).any(),6)
    need(torch.cuda.is_available() and torch.cuda.device_count()==2 and all("T4" in torch.cuda.get_device_name(i) for i in range(2)),5)
    torch.set_num_threads(4); torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True); c.seed_all()
    model,prefix=c.load_warm(args,device); c.inject_lora(model); model=torch.nn.DataParallel(model,device_ids=[0,1])
    start=torch.load(args.protected_adapter,map_location="cpu",weights_only=True)
    need(type(start) is dict and len(start)==96 and all(isinstance(v,torch.Tensor) and bool(torch.isfinite(v).all()) for v in start.values()),6)
    c.load_adapter(model,start); need(same_adapter(c,c.adapter_state(model),start)); model.eval()
    anchors=torch.as_tensor(np.asarray(raw),device=device).clone().detach(); del raw
    need(not anchors.requires_grad and anchors.dtype==torch.float32)
    packed=c.pack_505(fit["input_ids"],fit["attention_mask"],prefix); origin=c.capture_rng()
    records["public_assets"]={name:verify(Path(args.public_dir)/name,digest) for name,digest in c.SMALL.items()}
    identity={"version":1,"source_sha256":sha(__file__),"core_sha256":CORE[1],"preparer_sha256":PREPARER[1],
        "protocol":CONFIG,"inputs":records,"parent_identity":parent,"prepared_manifest_sha256":args.prepared_sha,
        "prepared_files":manifest["files"],"prefix_ids":prefix,"group_sha256":hashlib.sha256(groups.astype("<i4").tobytes()).hexdigest(),
        "anchors_frozen":True,"protected_terminal500_start":True,"internal_holdout_claim":False,"gpus":2}
    write_json(out/"identity.json",identity)
    profile=profile_pair(c,model,packed,fit,negative,groups,anchors,device,clock,out)
    hash_seconds=float(time.perf_counter()-begin); estimate=forecast(profile,hash_seconds)
    clock.check(); admitted=estimate<=clock.remaining()
    write_json(out/"profile.json",{"identity_sha256":signature(identity),"profile":profile,"estimated_seconds":estimate,
        "remaining_seconds":clock.remaining(),"admitted":admitted,"dev_decoded":False})
    emit(stage=1,admitted=int(admitted),estimated_seconds=estimate,remaining_seconds=clock.remaining()); need(admitted,4)
    stats={}; adapters={}; terminals={}
    for mode in ("c","f"):
        c.load_adapter(model,start); c.restore_rng(origin); need(same_adapter(c,c.adapter_state(model),start))
        stats[mode]=train_arm(c,model,packed,fit,negative,groups,anchors,mode,device,clock)
        adapters[mode]=c.adapter_state(model)
        need(c.frozen_hash(model)==profile["frozen_parameter_sha256"])
        c.atomic_torch(out/(mode+"_adapter_terminal.pt"),adapters[mode]); terminals[mode]=record(out/(mode+"_adapter_terminal.pt"))
    need(stats["c"]["batch_sequence_sha256"]==stats["f"]["batch_sequence_sha256"])
    frozen=write_json(out/"models_frozen.json",{"identity_sha256":signature(identity),"models":terminals,
        "stats":stats,"dev_decoded":False,"protected_adapter":records["protected_adapter"]})
    # First requested DEV decode is strictly AFTER both250 terminals and temporal proof.
    # Selective NPZ keys: no DEV gold, bundle, candidate labels or metrics decoded.
    dev_file=Path(args.input_dir)/"dev.npz"; rec=manifest["files"]["dev.npz"]; prep.verify(dev_file,rec["sha256"],rec["size"])
    with np.load(dev_file,allow_pickle=False) as z:
        dev_content=z["input_ids"].copy(); dev_attention=z["attention_mask"].copy()
    need(dev_content.dtype==np.int32 and dev_attention.dtype==np.uint8 and dev_content.shape==dev_attention.shape==(2000,5,192),6)
    dev_packed=c.pack_505(dev_content,dev_attention,prefix)
    verify(args.dev_pool,NATIVE_DEV_POOL_SHA)
    with np.load(args.dev_pool,allow_pickle=False) as z: pool=z["pool"].copy(); qids=z["query_ids"].astype(str)
    need(pool.dtype==np.int32 and pool.shape==(2000,600) and ((pool>=-1)&(pool<50000)).all()
         and ((pool>=0).sum(1)>=10).all() and all(len(set(r[r>=0].tolist()))==int((r>=0).sum()) for r in pool),6)
    need(qids.shape==(2000,) and len(set(qids.tolist()))==2000 and c.signature(qids.tolist())==manifest["legacy_alignment"]["dev_order_sha256"])
    # Independent protected500 re-encoding after BOTH terminals, before any C/F DEV export.
    c.load_adapter(model,start); parent_q=c.encode_rows(model,dev_packed,np.arange(2000),device,clock)
    parent_scores=score_pool(c,parent_q,anchors,pool,clock)
    with np.load(args.protected_dev_scores,allow_pickle=False) as z:
        need(set(z.files)=={"pool","scores","query_embeddings","checkpoint_sha256","model_sha256","scoring_config_json"})
        need(np.array_equal(z["pool"],pool) and str(z["checkpoint_sha256"])==PROTECTED_ADAPTER_SHA)
        old_cfg={**parent,"adapter_sha256":PROTECTED_ADAPTER_SHA,
            "model_sha256":c.signature({"warm":c.WARM_SHA,"adapter":PROTECTED_ADAPTER_SHA,"config":c.CONFIG}),
            "applied_updates":500,"terminal_only":True,"selection_biased_dev":True,"parent_dev_selected":True,"anonymous_rows":True}
        need(str(z["scoring_config_json"])==json.dumps(old_cfg,sort_keys=True) and str(z["model_sha256"])==old_cfg["model_sha256"])
        parity_error=dev_parity(c,parent_scores,z["scores"],pool)
    parity_record=write_json(out/"parent_dev_parity.json",{"identity_sha256":signature(identity),"rows":2000,
        "max_abs_score":parity_error,"tolerance":0.0001,"all_rows_verified":True,"models_frozen":frozen,
        "protected_dev_scores":records["protected_dev_scores"],"candidate_scores_exported":False,"dev_gold_read":False})
    emit(stage=3,parent_dev_parity_passed=1,rows=2000,max_abs_score=parity_error)
    export_files={}
    for mode in ("c","f"):
        c.load_adapter(model,adapters[mode]); q=c.encode_rows(model,dev_packed,np.arange(2000),device,clock)
        scores=score_pool(c,q,anchors,pool,clock)
        cfg=scoring_config(sha(__file__),args,mode,terminals[mode]["sha256"],c); model_sha=signature(cfg)
        c.atomic_npz(out/(mode+"_dev_scores.npz"),pool=pool,scores=scores.astype(np.float32),query_ids=qids,
            checkpoint_sha256=np.array(terminals[mode]["sha256"]),model_sha256=np.array(model_sha),
            scoring_config_json=np.array(canonical(cfg).decode()),data_hashes_json=np.array(canonical(prep.DATA_SHA).decode()))
        export_files[mode]=record(out/(mode+"_dev_scores.npz"))
        write_json(out/(mode+"_dev_receipt.json"),{"kind":"protected_warm_objective_dev_export_v1","version":1,"arm":mode,
            "source_sha256":sha(__file__),"scoring_config_sha256":model_sha,
            "identity_sha256":signature(identity),"models_frozen":frozen,"checkpoint_sha256":terminals[mode]["sha256"],
            "model_sha256":model_sha,"file":export_files[mode],"rows":2000,"pool_width":600,
            "parent_dev_parity":parity_record,"dev_gold_read":False,"metrics_computed":False,
            "selection_biased_dev":True,"internal_holdout_claim":False,"test_used":False,"complete":True})
    # Recheck opaque inputs/model closure before release; no DEV-based checkpoint changes.
    for key in ("protected_adapter","protected_completion","protected_dev_scores","mined_fit","mining_proof","plan"):
        need(record(getattr(args,key))==records[key])
    need(record(args.warm_state)==records["warm_state"] and record(args.anchors)==records["anchors"])
    for name,r in records["public_assets"].items(): need(record(Path(args.public_dir)/name)==r)
    for key,r in records["parent_proofs"].items(): need(record(getattr(args,key))==r)
    prep.verify(Path(args.input_dir)/prep.MANIFEST,args.prepared_sha)
    for name,r in manifest["files"].items(): prep.verify(Path(args.input_dir)/name,r["sha256"],r["size"])
    for pair in (CORE,PREPARER,COMPANION): verify(ROOT/pair[0],pair[1])
    need(sha(__file__)==records["source"]["sha256"]); clock.check()
    write_json(out/"completion.json",{"kind":"protected_warm_objective_pair_complete_v1","version":1,"complete":True,
        "source_sha256":sha(__file__),"plan_sha256":args.plan_sha,"protected_adapter_sha256":PROTECTED_ADAPTER_SHA,
        "both_terminals_frozen_before_dev":True,"identity":identity,"stats":stats,"models_frozen":frozen,
        "parent_dev_parity":parity_record,"matched_query_draw_trace":True,
        "equal_compute_claim":False,"internal_holdout_claim":False,"parent_saw_all_fit":True,"selection_biased_dev":True,
        "recipe_export":{k:CONFIG[k] for k in ("recipe","slot_index","large_weight","rrf_offset","sum_dtype","lambda_tree_used")},
        "fixed_fusion_computed":False,"dev_gold_read":False,"dev_metrics_computed":False,"dev_checkpoint_selection":False,"test_used":False,"audit_used":False,
        "automatic_test":False,"automatic_public_submission":False,
        "files":{p.name:record(p) for p in out.iterdir() if p.is_file()},"elapsed_seconds":time.monotonic()-clock.start})
    emit(stage=4,complete=1,rows=2000,elapsed_seconds=time.monotonic()-clock.start)


def self_test():
    c=load_core(); torch=c.torch; np=c.np; torch.set_num_threads(1); c.seed_all(); count=0
    def ok(v):
        nonlocal count
        need(v,99); count+=1
    def reject(fn):
        try: fn()
        except Exception as e: need(type(getattr(e,"code",None)) is int,99); ok(True)
        else: ok(False)
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.embedding=torch.nn.Embedding(40,8); self.embedding.requires_grad_(False)
            self.layer=c.LoRALinear(torch.nn.Linear(8,8)); self.layer.base.requires_grad_(False)
        def forward(self,input_ids,attention_mask):
            from types import SimpleNamespace
            return SimpleNamespace(last_hidden_state=self.layer(self.embedding(input_ids)))
    net=Tiny(); packed={"ids":np.tile(np.arange(1,7,dtype=np.int32),(128,1)),"mask":np.ones((128,6),np.uint8)}
    fit={"gold":np.arange(128,dtype=np.int32)}; negative=np.tile(np.arange(128,160,dtype=np.int32),(128,1))
    anchors=torch.nn.functional.normalize(torch.randn(180,8),dim=-1).detach(); anchors[1]=anchors[0]
    groups=c.anchor_groups(anchors.numpy()); initial=c.adapter_state(net); rng=c.capture_rng(); device=torch.device("cpu")
    # Both branches consume exactly the same first3 row/negative batches.
    traces=[]
    for mode in ("c","f"):
        c.restore_rng(rng); sampler=Sampler(c,fit,negative); h=hashlib.sha256()
        for _ in range(3):
            rows,drawn=sampler.next(); h.update(rows.tobytes()); h.update(drawn.tobytes()); ok(len(drawn)==256)
        traces.append(h.hexdigest())
    ok(traces[0]==traces[1])
    # Full-bank GradCache equals uncached gradients and keeps docs/frozen weights gradient-free.
    rows=np.arange(4); batches=c.batches_for(packed,rows,device,micro=2); net.train(); origin=c.capture_rng()
    q=torch.cat([c.encode_pool(net,b) for b in batches]); ids=np.arange(180,dtype=np.int64)
    loss=c.forward_loss(q,anchors,fit["gold"][rows],ids,groups[fit["gold"][rows]],groups); loss.backward()
    expected={n:p.grad.clone() for n,p in net.named_parameters() if p.requires_grad}; net.zero_grad(set_to_none=True); c.restore_rng(origin)
    cache=c.gradcache_backward(net,batches,anchors,fit["gold"][rows],ids,groups[fit["gold"][rows]],groups,
        torch.amp.GradScaler("cuda",enabled=False),precision="fp32")
    diff=max(float((p.grad-expected[n]).abs().max()) for n,p in net.named_parameters() if p.requires_grad)
    ok(diff<2e-6 and abs(cache["loss"]-float(loss.detach()))<1e-6 and anchors.grad is None)
    ok(all(p.grad is None for p in net.parameters() if not p.requires_grad))
    with tempfile.TemporaryDirectory() as td:
        c.load_adapter(net,initial); c.restore_rng(rng); before=c.capture_rng()
        measured=profile_pair(c,net,packed,fit,negative,groups,anchors,device,Clock(start=time.monotonic()),td,production=False)
        ok(measured["exact_adapter_rng_reset"] and same_rng(c,c.capture_rng(),before) and same_adapter(c,c.adapter_state(net),initial))
        ok(not (Path(td)/".profile_adapter.pt").exists())
        stats={}
        for mode in ("c","f"):
            c.load_adapter(net,initial); c.restore_rng(rng)
            stats[mode]=train_arm(c,net,packed,fit,negative,groups,anchors,mode,device,Clock(start=time.monotonic()),updates=2,production=False)
        ok(stats["c"]["batch_sequence_sha256"]==stats["f"]["batch_sequence_sha256"] and stats["c"]["unique_train_rows"]==64)
    p={"c_seconds":[99.,2.,3.],"f_seconds":[99.,4.,5.],"dev_seconds_per_row":[99.,1.,2.,99.,3.,4.],"checkpoint_seconds":2.}
    ok(forecast(p,2.,dev_rows=2)==1.5*(250*8+6*4+12+4)+900)
    reject(lambda:forecast({**p,"c_seconds":[float("nan"),1.,2.]},2.))
    pp=np.array([[0,1,-1],[2,3,4]],np.int32); ss=np.array([[.1,.2,-np.inf],[.3,.4,.5]],np.float32)
    ok(dev_parity(c,ss.copy(),ss,pp)==0.)
    bad=ss.copy(); bad[0,0]+=.001; reject(lambda:dev_parity(c,bad,ss,pp))
    bad=ss.copy(); bad[0,2]=0.; reject(lambda:dev_parity(c,bad,ss,pp))
    plan={"version":1,"kind":"protected_warm_objective_pair_plan_v1","signed_by":"PM","source_sha256":sha(__file__),
        "core_sha256":CORE[1],"preparer_sha256":PREPARER[1],"prepared_sha256":PREPARED_SHA,"protocol":CONFIG,
        "protected_adapter_sha256":PROTECTED_ADAPTER_SHA,"protected_completion_sha256":PROTECTED_COMPLETION_SHA,
        "mined_fit_sha256":MINED_FIT_SHA,"mining_proof_sha256":MINING_PROOF_SHA,"native_dev_pool_sha256":NATIVE_DEV_POOL_SHA,
        "predeclaration_sha256":PREDECLARATION_SHA,"protected_dev_scores_sha256":PROTECTED_DEV_SCORES_SHA,
        "protected_dev_result_sha256":PROTECTED_DEV_RESULT_SHA,"resource":{"gpu_count":2,"child_seconds":13800,"outer_seconds":14400,"paid":False},
        "new_mining":False,"internal_holdout_claim":False,"test_used":False,"audit_used":False}
    check_plan(plan); ok(True)
    reject(lambda:check_plan({**plan,"internal_holdout_claim":True})); reject(lambda:check_plan({**plan,"protected_adapter_sha256":"b"*64}))
    fake={**plan,"resource":{**plan["resource"],"gpu_count":True}}; reject(lambda:check_plan(fake))
    emit(self_test=1,checks=count,max_gradient_diff=diff,actual_data=0,model_assets=0,network=0,gpu=0)


def main(argv=None):
    class Parser(argparse.ArgumentParser):
        def error(self,message): raise Error(2)
    try:
        p=Parser(description=__doc__); sub=p.add_subparsers(dest="command",required=True); sub.add_parser("self-test")
        cp=sub.add_parser("check-plan"); cp.add_argument("--plan",required=True); cp.add_argument("--plan-sha",required=True)
        r=sub.add_parser("run")
        for key in ("input-dir","prepared-sha","preparer","preparer-sha","warm-state","warm-sha","anchors","anchors-sha","public-dir",
            "dev-pool","dev-pool-sha","parent-manifest","parent-selection","anchor-derivation","protected-adapter","protected-adapter-sha",
            "protected-completion","protected-completion-sha","protected-dev-scores","protected-dev-scores-sha","mined-fit","mined-fit-sha","plan","plan-sha","run-dir"):
            r.add_argument("--"+key,required=True)
        r.add_argument("--mining-proof","--mined-proof",dest="mining_proof",required=True)
        r.add_argument("--mining-proof-sha","--mined-proof-sha",dest="mining_proof_sha",required=True)
        r.add_argument("--max-seconds",type=float,default=13800.); r.add_argument("--gpus",type=int,choices=(2,),default=2)
        a=p.parse_args(argv)
        if a.command=="check-plan": verify(a.plan,a.plan_sha); check_plan(read(a.plan)); emit(plan_valid=1)
        elif a.command=="self-test": self_test()
        else: run(a)
        return 0
    except Exception as ex:
        code=5 if type(ex).__name__=="OutOfMemoryError" else getattr(ex,"code",8)
        code=code if type(code) is int and 1<=code<=99 else 8; emit(error=code); return code


if __name__=="__main__": raise SystemExit(main())
