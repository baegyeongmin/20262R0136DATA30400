"""ONE fixed all20k final continuation: former DEV/audit are TRAINING labels.
No clean validation, quality metric, checkpoint selection, TEST or CSV.
Old protected1203 warm/parent/mined/public CLI + supplement-dir/sha,
supplement-preparer/sha, authorization/sha, predeclaration/sha; cap7800,gpus2.
"""
from __future__ import annotations
import argparse, contextlib, hashlib, importlib.util, json, math, os, sys, tempfile, time
from pathlib import Path
PROCESS_START=time.monotonic()
os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
sys.dont_write_bytecode=True
if __name__=="__main__" and sys.argv[1:]==["self-test"]: os.environ["CUDA_VISIBLE_DEVICES"]=""
ROOT=Path(__file__).resolve().parent
HELPER=("gpu_protected_warm_objective_pair_v1.py","b426980e1ccbb0533996c343cc217e9f74cf1d3828a08a97160a9fd3d6c0aabb")
CORE=("gpu_large_warm_lora_v1.py","1203c0440bc9c8c36861c37ee96e906817aff4a903ed13851d41e1601d179d6c")
PREPARER=("prepare_multiview_evidence_v1.py","757b2763128090fa555e18f353e0c91d15658d09e618c254a3a2a69a54cebeef")
COMPANION=("prepare_ce_five_view_v1.py","8b226962371053274759aebbe26fdf88ac1797f6827e2ac3794b9d04f15459c9")
SUPPLEMENT_PREPARER=("prepare_protected_all20k_v1.py","59121493ba3a6a82333db90946b497f7e9a06dadd0c5c5a3ca23d1da4997c8d4")
PREDECLARATION_SHA="9795c8f52d70bdb815538a6cbe564d179d52ec7bb7886e6789a4186e7657b069"
DELEGATION_SHA="b202f0be14b07726ef1c384cb027d089c677456817ec854f702e385b2a4569a4"
PREPARED_SHA="b5e8a5b91bac66f56b0a6870d85c9ef5076caaa81c6dbd972b545fa7e9295be9"
PROTECTED_ADAPTER_SHA="f7771b448d120a1135db03d0e88b8bf8d4d121b3f78cb9f9d5bbbe2755d5a5a4"
PROTECTED_COMPLETION_SHA="7f549c85f595dd21856ec2752d42a25f075f7329c21582b4d1fc923d1f5fe76e"
MINED_FIT_SHA="28b00878bd8fd20da77a3999891551b23af56d39fd4ca217ba5c249f8f0ad945"
MINING_PROOF_SHA="89f048e9482736688af9cb7840a69b736ee6eac31247f8d208cc4e91737067a3"
PROTECTED_DEV_SCORES_SHA="2cd32aea3bf203ff256ce02039bff8b64a7294c88d6cfa17cdfea76a13e52dcf"
NATIVE_DEV_POOL_SHA="cbb1c1ac845b2765af83cdd0ba612bba9f38cf0bffdd09e83217ea7fa1a19632"
CHILD_MAX_CAP,OUTER_CAP,GPU_COUNT=7800,8400,2
CONFIG={"kind":"protected_all20k_final_v1","version":1,"core_sha256":CORE[1],"helper_sha256":HELPER[1],
    "base_preparer_sha256":PREPARER[1],"supplement_preparer_sha256":SUPPLEMENT_PREPARER[1],
    "predeclaration_sha256":PREDECLARATION_SHA,"delegated_by_sha256":DELEGATION_SHA,
    "rows":20000,"retained_fit_rows":16000,"added_rows":4000,"bank_positions":256,"hard_pool":32,"negatives":7,
    "seed":42,"batch":32,"micro_global":8,"updates":625,"warmup":63,"lr":0.0001,"weight_decay":0.01,
    "temperature":0.03,"clip":1.0,"rank":8,"alpha":16,"lora_dropout":0.0,"backbone_dropout":"inherited_train_mode",
    "query_order":"default_rng42_permutation20000_one_complete_epoch","objective":"original_1203_alias_multipos_C256",
    "equivalence_policy":"exact_original_f32_anchor_row_bytes_9ff9","retained_mining_rows":16000,"new_mining_rows":4000,
    "new_mining_teacher":"original_4a57_no_lora","full_catalog_fallback":False,
    "precision":"original_fp16_autocast_fp32_pool_loss","amp_skip":"same_batch_rng_retry_max7",
    "dev_labels_used_for_training":True,"audit_labels_used_for_training":True,"heldout_validation":False,
    "quality_computed":False,"dev_or_audit_metric_selection":False,"test_labels_used":False,"test_data_read":False,
    "profile_discarded_updates":3,"parent_dev_parity_rows":2000,"parent_dev_score_tolerance":0.0001,
    "forecast_factor":1.5,"reserve_seconds":900,"child_seconds":7800,"outer_seconds":8400,"gpu_count":2,"paid":False,
    "terminal_only":True,"conditional_test_outer_seconds":3600,"conditional_cpu_seconds":1800,
    "deadline_unix":1796079600,"latest_training_push_unix":1796065800,
    "recipe":"original_public_full12_replace_only_large","slot_index":10,"weight":2.0,"rrf_offset":30,
    "sum_dtype":"float32","lambda_tree_used":False,"public_tuning":False}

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
def subset(a,b):
    need(type(a) is type(b))
    if type(b) is dict:
        for k,v in b.items(): need(k in a); subset(a[k],v)
    elif type(b) is list:
        need(len(a)==len(b))
        for x,y in zip(a,b): subset(x,y)
    else: need(a==b)
def emit(**v):
    need(all(type(x) in (int,float) and math.isfinite(x) for x in v.values()),6)
    print(json.dumps(v,sort_keys=True,allow_nan=False),flush=True)
def write_json(path,value):
    with Path(path).open("xb") as f: f.write(canonical(value)+b"\n"); f.flush(); os.fsync(f.fileno())
    return record(path)
def load_module(pair,alias):
    p=ROOT/pair[0]; verify(p,pair[1]); spec=importlib.util.spec_from_file_location(alias,p)
    m=importlib.util.module_from_spec(spec); sys.modules[alias]=m; spec.loader.exec_module(m); verify(p,pair[1]); return m
class Clock:
    def __init__(self,cap=CHILD_MAX_CAP,start=PROCESS_START):
        need(type(cap) in (int,float) and math.isfinite(cap) and 0<cap<=CHILD_MAX_CAP,2); self.cap=cap; self.start=start
    def remaining(self): return min(self.cap-(time.monotonic()-self.start),CONFIG["deadline_unix"]-time.time()-5400)
    def check(self): need(self.remaining()>0,4)


def check_plan(p,args=None):
    subset(p,{"kind":"protected_all20k_final_plan_v1","version":1,"signed_by":"PM","source_sha256":sha(__file__),
        "core_sha256":CORE[1],"helper_sha256":HELPER[1],"preparer_sha256":PREPARER[1],
        "supplement_preparer_sha256":SUPPLEMENT_PREPARER[1],"predeclaration_sha256":PREDECLARATION_SHA,
        "delegated_by_sha256":DELEGATION_SHA,"prepared_sha256":PREPARED_SHA,"protocol":CONFIG,
        "protected_adapter_sha256":PROTECTED_ADAPTER_SHA,"protected_completion_sha256":PROTECTED_COMPLETION_SHA,
        "mined_fit_sha256":MINED_FIT_SHA,"mining_proof_sha256":MINING_PROOF_SHA,
        "protected_dev_scores_sha256":PROTECTED_DEV_SCORES_SHA,"native_dev_pool_sha256":NATIVE_DEV_POOL_SHA,
        "resource":{"gpu_count":2,"child_seconds":7800,"outer_seconds":8400,"paid":False},
        "dev_labels_used_for_training":True,"audit_labels_used_for_training":True,"heldout_validation":False,
        "test_labels_used":False,"public_tuning":False})
    need(valid_sha(p["supplement_sha256"]))
    if args:
        for k in ("protected_adapter","protected_completion","protected_dev_scores","mined_fit","mining_proof"):
            need(getattr(args,k+"_sha")==p[k+"_sha256"])
        need(args.supplement_sha==p["supplement_sha256"] and args.prepared_sha==PREPARED_SHA
             and args.preparer_sha==PREPARER[1] and args.supplement_preparer_sha==SUPPLEMENT_PREPARER[1]
             and args.dev_pool_sha==NATIVE_DEV_POOL_SHA)


@contextlib.contextmanager
def no_lora_teacher(c,model):
    """Actual original warm modules, not a cast/reinitialized/zero-adapter teacher."""
    saved=[]
    try:
        for layer in c.base_model(model).encoder.layer:
            attention=layer.attention.self
            for name in ("query","value"):
                wrapper=getattr(attention,name); need(isinstance(wrapper,c.LoRALinear))
                saved.append((attention,name,wrapper)); setattr(attention,name,wrapper.base)
        model.eval(); yield model
    finally:
        for attention,name,wrapper in saved: setattr(attention,name,wrapper)


def optimizer(c,net,device):
    opt=c.torch.optim.AdamW(c.parameters(net),lr=1e-4,weight_decay=.01,foreach=False)
    def rate(step): return (step+1)/63 if step<63 else .5*(1+math.cos(math.pi*min(1.,(step-63)/562)))
    return opt,c.torch.optim.lr_scheduler.LambdaLR(opt,rate),c.torch.amp.GradScaler("cuda",enabled=device.type=="cuda")


def scoring_config(own,args,adapter_sha,c):
    return {"kind":"protected_all20k_scoring_v1","version":1,"source_sha256":own,"core_sha256":CORE[1],
        "base_preparer_sha256":PREPARER[1],"supplement_preparer_sha256":SUPPLEMENT_PREPARER[1],
        "model":c.MODEL,"revision":c.REVISION,"warm_sha256":c.WARM_SHA,"anchors_sha256":c.ANCHORS_SHA,
        "parent_adapter_sha256":PROTECTED_ADAPTER_SHA,"adapter_sha256":adapter_sha,"supplement_sha256":args.supplement_sha,
        "plan_sha256":args.plan_sha,"predeclaration_sha256":PREDECLARATION_SHA,"delegated_by_sha256":DELEGATION_SHA,
        "training_rows":20000,"updates":625,"bank_positions":256,"query_packing":"original_1203_505",
        "precision":CONFIG["precision"],"micro_global":8,"gpu_count":2,"score_chunk":32,
        "similarity":"cosine","anchor_dtype":"float32_no_renormalization",
        "dev_labels_used_for_training":True,"audit_labels_used_for_training":True,"heldout_validation":False}


def forecast(profile,hash_seconds):
    def steady(key):
        x=profile[key]; need(len(x)==3 and all(type(v) is float and math.isfinite(v) and v>0 for v in x),6); return max(x[-2:])
    need(math.isfinite(hash_seconds) and hash_seconds>0 and profile["checkpoint_seconds"]>0 and profile["parent_replay_seconds"]>0,6)
    raw=625*steady("update_seconds")+4000*steady("mining_seconds_per_row")
    raw+=2000*steady("reference_seconds_per_row")+profile["parent_replay_seconds"]
    raw+=6*profile["checkpoint_seconds"]+2*hash_seconds
    return 1.5*raw+900


def mining_rows(c,model,packed,rows,gold,anchors,groups,device,clock):
    with c.torch.no_grad():
        q=c.encode_rows(model,packed,rows,device,clock)
        return c.hard_top32(q,anchors,gold[rows],groups)


def rehash(args,c,p,s,records,manifest):
    for k in ("protected_adapter","protected_completion","protected_dev_scores","mined_fit","mining_proof","plan","authorization","predeclaration"):
        need(record(getattr(args,k))==records[k])
    need(record(args.warm_state)==records["warm_state"] and record(args.anchors)==records["anchors"])
    for name,r in records["public_assets"].items(): need(record(Path(args.public_dir)/name)==r)
    for name,r in records["parent_proofs"].items(): need(record(getattr(args,name))==r)
    p.verify(Path(args.input_dir)/p.MANIFEST,PREPARED_SHA)
    for name,r in manifest["files"].items(): p.verify(Path(args.input_dir)/name,r["sha256"],r["size"])
    verify(Path(args.supplement_dir)/s.MANIFEST,args.supplement_sha)
    for name,r in records["supplement_files"].items(): need(record(Path(args.supplement_dir)/name)==r)
    for pair in (HELPER,CORE,PREPARER,COMPANION,SUPPLEMENT_PREPARER): verify(ROOT/pair[0],pair[1])
    need(sha(__file__)==records["source"]["sha256"])


def run(args):
    need(args.max_seconds==7800 and args.gpus==2 and args.authorization_sha==DELEGATION_SHA and args.predeclaration_sha==PREDECLARATION_SHA,2)
    h=load_module(HELPER,"_all20k_protected_functions"); c=h.load_core(); torch=c.torch; np=c.np; clock=Clock(args.max_seconds)
    need(Path(args.supplement_preparer).resolve()==(ROOT/SUPPLEMENT_PREPARER[0]).resolve() and args.supplement_preparer_sha==SUPPLEMENT_PREPARER[1])
    s=load_module(SUPPLEMENT_PREPARER,"_all20k_supplement_loader")
    p=c.import_preparer(args.preparer,args.preparer_sha); need(Path(args.preparer).resolve()==(ROOT/PREPARER[0]).resolve())
    keys=("protected_adapter","protected_completion","protected_dev_scores","mined_fit","mining_proof","plan","authorization","predeclaration")
    records={k:verify(getattr(args,k),getattr(args,k+"_sha")) for k in keys}; records["source"]=record(__file__)
    check_plan(read(args.plan),args)
    subset(read(args.authorization),{"kind":"root_codex_overnight_delegation_v1","signed_by":"PM","operator":"/root/night_package_finalizer"})
    declaration=read(args.predeclaration)
    subset(declaration,{"kind":"protected_all20k_final_predeclaration_v1","signed_by":"PM","delegated_by_sha256":DELEGATION_SHA,
        "data":{"dev_labels_used_for_training":True,"audit_labels_used_for_training":True,"heldout_validation":False,"test_labels_used":False}})
    complete=read(args.protected_completion); parent=h.check_parent(c,complete,read(args.mining_proof),records)
    need(args.protected_adapter_sha==PROTECTED_ADAPTER_SHA and args.protected_completion_sha==PROTECTED_COMPLETION_SHA
         and args.mined_fit_sha==MINED_FIT_SHA and args.mining_proof_sha==MINING_PROOF_SHA and args.protected_dev_scores_sha==PROTECTED_DEV_SCORES_SHA)
    out=Path(args.run_dir); need(not out.exists(),4); out.mkdir(parents=True); begin=time.perf_counter(); clock.check()
    need(c.check_parent_proofs(args)==c.PARENT_PROOFS)
    records["parent_proofs"]={k:record(getattr(args,k)) for k in c.PARENT_PROOFS}
    loaded=p.load_prepared(args.input_dir,args.prepared_sha,sections=("fit",)); fit=loaded["fit"]; manifest=loaded["manifest"]
    supplement=s.load_supplement(args.supplement_dir,args.supplement_sha); extra=supplement["supplement"]
    records["supplement_manifest"]=record(Path(args.supplement_dir)/s.MANIFEST); records["supplement_files"]=supplement["manifest"]["files"]
    need(supplement["manifest"]["prefix_ids"]==[23032,1024] and supplement["manifest"]["fit_order_sha256"]==manifest["alignment"]["fit_order_sha256"])
    records["warm_state"]=verify(args.warm_state,c.WARM_SHA); records["anchors"]=verify(args.anchors,c.ANCHORS_SHA)
    need(records["warm_state"]["size"]==c.WARM_SIZE and records["anchors"]["size"]==c.ANCHORS_SIZE)
    raw=np.load(args.anchors,mmap_mode="r",allow_pickle=False); need(raw.shape==(50000,1024) and raw.dtype==np.float32,6)
    for i in range(0,50000,1024): need(np.isfinite(raw[i:i+1024]).all() and np.allclose(np.linalg.norm(raw[i:i+1024],axis=1),1,atol=.001),6)
    groups=c.anchor_groups(raw)
    with np.load(args.mined_fit,allow_pickle=False) as z: need(set(z.files)=={"negatives"}); retained=z["negatives"].copy()
    need(retained.dtype==np.int32 and retained.shape==(16000,32) and ((retained>=0)&(retained<50000)).all(),6)
    gold=np.r_[fit["gold"],extra["gold"]].astype(np.int32); need(gold.shape==(20000,))
    need(all(len(set(r.tolist()))==32 for r in retained) and not (groups[retained]==groups[gold[:16000],None]).any(),6)
    need(torch.cuda.is_available() and torch.cuda.device_count()==2 and all("T4" in torch.cuda.get_device_name(i) for i in range(2)),5)
    torch.set_num_threads(4); torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False; torch.use_deterministic_algorithms(True); c.seed_all()
    model,prefix=c.load_warm(args,torch.device("cuda:0")); device=torch.device("cuda:0")
    model=torch.nn.DataParallel(model,device_ids=[0,1]); anchors=torch.as_tensor(np.asarray(raw),device=device).clone().detach(); del raw
    fit_pack=c.pack_505(fit["input_ids"],fit["attention_mask"],prefix)
    added={"ids":extra["ids"],"mask":extra["mask"]}
    packed={k:np.concatenate([fit_pack[k],added[k]]) for k in ("ids","mask")}; all_fit={"gold":gold}
    negative=np.full((20000,32),-1,np.int32); negative[:16000]=retained
    # Profile rows must have real original-teacher negatives, not fake candidate banks.
    order=np.random.default_rng(42).permutation(20000); required=np.unique(np.r_[np.arange(64),order[:96][order[:96]>=16000]-16000])
    profile={"mining_seconds_per_row":[],"update_seconds":[],"reference_seconds_per_row":[]}
    def timed(fn):
        clock.check(); torch.cuda.synchronize(); t=time.perf_counter(); value=fn(); torch.cuda.synchronize(); return value,float(time.perf_counter()-t)
    for _ in range(3):
        _,elapsed=timed(lambda:mining_rows(c,model,added,np.arange(64),extra["gold"],anchors,groups,device,clock))
        profile["mining_seconds_per_row"].append(elapsed/64)
    negative[16000+required]=mining_rows(c,model,added,required,extra["gold"],anchors,groups,device,clock)
    # Now inject EXACT protected adapters; teacher above had no LoRA modules at all.
    c.inject_lora(c.base_model(model)); start=torch.load(args.protected_adapter,map_location="cpu",weights_only=True)
    need(type(start) is dict and len(start)==96 and all(isinstance(v,torch.Tensor) and bool(torch.isfinite(v).all()) for v in start.values()),6)
    c.load_adapter(model,start); need(h.same_adapter(c,c.adapter_state(model),start)); model.eval()
    verify(args.dev_pool,NATIVE_DEV_POOL_SHA)
    with np.load(args.dev_pool,allow_pickle=False) as z: pool=z["pool"].copy(); qids=z["query_ids"].astype(str)
    need(pool.dtype==np.int32 and pool.shape==(2000,600) and ((pool>=-1)&(pool<50000)).all()
         and ((pool>=0).sum(1)>=10).all() and all(len(set(r[r>=0].tolist()))==int((r>=0).sum()) for r in pool),6)
    need(c.signature(qids.tolist())==manifest["legacy_alignment"]["dev_order_sha256"])
    former_dev={k:added[k][:2000] for k in ("ids","mask")}
    def parent_replay():
        q=c.encode_rows(model,former_dev,np.arange(2000),device,clock); values=h.score_pool(c,q,anchors,pool,clock)
        with np.load(args.protected_dev_scores,allow_pickle=False) as z:
            need(set(z.files)=={"pool","scores","query_embeddings","checkpoint_sha256","model_sha256","scoring_config_json"})
            need(np.array_equal(z["pool"],pool) and str(z["checkpoint_sha256"])==PROTECTED_ADAPTER_SHA)
            cfg={**parent,"adapter_sha256":PROTECTED_ADAPTER_SHA,
                "model_sha256":c.signature({"warm":c.WARM_SHA,"adapter":PROTECTED_ADAPTER_SHA,"config":c.CONFIG}),
                "applied_updates":500,"terminal_only":True,"selection_biased_dev":True,"parent_dev_selected":True,"anonymous_rows":True}
            need(str(z["scoring_config_json"])==json.dumps(cfg,sort_keys=True) and str(z["model_sha256"])==cfg["model_sha256"])
            return h.dev_parity(c,values,z["scores"],pool)
    error,profile["parent_replay_seconds"]=timed(parent_replay)
    parent_parity=write_json(out/"parent_dev_parity.json",{"rows":2000,"max_abs_score":error,"tolerance":0.0001,
        "all_rows_verified":True,"before_training":True,"protected_dev_scores":records["protected_dev_scores"],"quality_computed":False})
    emit(stage=1,parent_dev_parity_passed=1,rows=2000,max_abs_score=error)
    c.seed_all(); origin=c.capture_rng(); base_hash=c.frozen_hash(model)
    sampler=h.Sampler(c,all_fit,negative); state=optimizer(c,model,device); trace=hashlib.sha256()
    synthetic=np.tile(np.arange(600,dtype=np.int32),(32,1))
    for _ in range(3):
        (rows,drawn,values,n,norm),elapsed=timed(lambda:h.step(c,model,packed,all_fit,groups,anchors,sampler,state,"c",device,clock))
        profile["update_seconds"].append(elapsed); trace.update(rows.astype("<i8").tobytes()); trace.update(drawn.astype("<i8").tobytes())
        def reference_timing():
            q=c.encode_rows(model,packed,rows,device,clock); return h.score_pool(c,q,anchors,synthetic,clock)
        _,elapsed=timed(reference_timing); profile["reference_seconds_per_row"].append(elapsed/32)
    temp=out/".profile_adapter.pt"
    def checkpoint():
        saved=c.adapter_state(model); c.atomic_torch(temp,saved); restored=torch.load(temp,map_location="cpu",weights_only=True)
        need(h.same_adapter(c,saved,restored)); record(temp); temp.unlink()
    _,profile["checkpoint_seconds"]=timed(checkpoint)
    c.load_adapter(model,start); c.restore_rng(origin)
    need(h.same_adapter(c,c.adapter_state(model),start) and h.same_rng(c,c.capture_rng(),origin) and c.frozen_hash(model)==base_hash)
    del state,sampler
    profile.update(profile_trace_sha256=trace.hexdigest(),discarded_updates=3,exact_adapter_rng_reset=True,fresh_optimizer_sampler=True,
        frozen_parameter_sha256=base_hash,quality_computed=False)
    records["public_assets"]={name:verify(Path(args.public_dir)/name,digest) for name,digest in c.SMALL.items()}
    identity={"version":1,"source_sha256":sha(__file__),"protocol":CONFIG,"inputs":records,"parent_identity":parent,
        "prepared_files":manifest["files"],"supplement_manifest":supplement["manifest"],"group_sha256":hashlib.sha256(groups.astype("<i4").tobytes()).hexdigest(),
        "prefix_ids":prefix,"dev_labels_used_for_training":True,"audit_labels_used_for_training":True,"heldout_validation":False,"test_labels_used":False}
    write_json(out/"identity.json",identity)
    estimate=forecast(profile,float(time.perf_counter()-begin)); rehash(args,c,p,s,records,manifest); clock.check()
    admitted=estimate<=clock.remaining()
    write_json(out/"profile.json",{"identity_sha256":signature(identity),"profile":profile,"estimated_seconds":estimate,
        "remaining_seconds":clock.remaining(),"admitted":admitted,"training_updates_applied":0})
    emit(stage=2,admitted=int(admitted),estimated_seconds=estimate,remaining_seconds=clock.remaining()); need(admitted,4)
    # Mine ONLY the newly added4000 using physically unwrapped original warm Q/V.
    with no_lora_teacher(c,model):
        for first in range(0,4000,64):
            rows=np.arange(first,min(first+64,4000))
            negative[16000+rows]=mining_rows(c,model,added,rows,extra["gold"],anchors,groups,device,clock)
            if (first+len(rows))%512==0 or first+len(rows)==4000: emit(stage=3,mined_added_rows=first+len(rows),total_added_rows=4000)
    need(h.same_adapter(c,c.adapter_state(model),start) and c.frozen_hash(model)==base_hash)
    need(np.array_equal(negative[:16000],retained) and ((negative>=0)&(negative<50000)).all()
         and all(len(set(r.tolist()))==32 for r in negative) and not (groups[negative]==groups[gold,None]).any(),6)
    c.atomic_npz(out/"added_mined_top32.npz",negatives=negative[16000:])
    added_mining=write_json(out/"added_mining.json",{"teacher":"original_4a57_no_lora","rows":4000,"retained_rows_unchanged":True,
        "file":record(out/"added_mined_top32.npz"),"original16k":records["mined_fit"],"group_sha256":identity["group_sha256"],"quality_computed":False})
    c.load_adapter(model,start); c.restore_rng(origin); state=optimizer(c,model,device); sampler=h.Sampler(c,all_fit,negative)
    sequence=hashlib.sha256(); skipped=0; seen=set()
    for update in range(625):
        rows,drawn,values,n,norm=h.step(c,model,packed,all_fit,groups,anchors,sampler,state,"c",device,clock)
        sequence.update(rows.astype("<i8").tobytes()); sequence.update(drawn.astype("<i8").tobytes()); skipped+=n; seen.update(rows.tolist())
        if (update+1)%50==0 or update==624: emit(stage=4,applied=update+1,attempted=update+1+skipped,skipped=skipped,loss=values["loss"],replay_max_abs=values["replay_max_abs"])
    need(len(seen)==20000 and state[1].last_epoch==625 and c.frozen_hash(model)==base_hash)
    stats={"applied":625,"attempted":625+skipped,"skipped":skipped,"unique_train_rows":20000,"bank_positions":256,
        "batch_sequence_sha256":sequence.hexdigest(),"last_training_loss":values["loss"]}
    c.atomic_torch(out/"terminal_adapter.pt",c.adapter_state(model)); terminal=record(out/"terminal_adapter.pt")
    frozen=write_json(out/"model_frozen.json",{"identity_sha256":signature(identity),"terminal_adapter":terminal,"stats":stats,
        "engineering_reference_created":False,"test_used":False,"terminal_only":True,"dev_or_audit_metric_selection":False})
    # Former DEV is training data now: this is NUMERICAL reference only, no gold/metric.
    q=c.encode_rows(model,former_dev,np.arange(2000),device,clock); scores=h.score_pool(c,q,anchors,pool,clock)
    cfg=scoring_config(sha(__file__),args,terminal["sha256"],c); model_sha=signature(cfg)
    c.atomic_npz(out/"engineering_dev_scores.npz",pool=pool,scores=scores.astype(np.float32),query_ids=qids,
        checkpoint_sha256=np.array(terminal["sha256"]),model_sha256=np.array(model_sha),
        scoring_config_json=np.array(canonical(cfg).decode()),data_hashes_json=np.array(canonical(s.DATA_HASHES).decode()))
    reference=write_json(out/"reference_receipt.json",{"kind":"protected_all20k_engineering_reference_v1","version":1,
        "source_sha256":sha(__file__),"identity_sha256":signature(identity),"model_frozen":frozen,"file":record(out/"engineering_dev_scores.npz"),
        "checkpoint_sha256":terminal["sha256"],"model_sha256":model_sha,"scoring_config_sha256":model_sha,"rows":2000,"pool_width":600,
        "engineering_only":True,"quality_computed":False,"heldout_validation":False,"dev_labels_used_for_training":True,
        "audit_labels_used_for_training":True,"test_labels_used":False,"complete":True})
    rehash(args,c,p,s,records,manifest); need(c.frozen_hash(model)==base_hash); clock.check()
    write_json(out/"completion.json",{"kind":"protected_all20k_final_complete_v1","version":1,"complete":True,"source_sha256":sha(__file__),
        "identity":identity,"plan_sha256":args.plan_sha,"predeclaration_sha256":PREDECLARATION_SHA,"delegated_by_sha256":DELEGATION_SHA,
        "stats":stats,"terminal_adapter":terminal,"model_frozen":frozen,"reference_receipt":reference,"parent_dev_parity":parent_parity,
        "added_mining":added_mining,"checkpoint_sha256":terminal["sha256"],"model_sha256":model_sha,
        "dev_labels_used_for_training":True,"audit_labels_used_for_training":True,"heldout_validation":False,"quality_computed":False,
        "dev_or_audit_metric_selection":False,"test_labels_used":False,"test_data_read":False,"terminal_only":True,
        "files":{path.name:record(path) for path in out.iterdir() if path.is_file()},"elapsed_seconds":time.monotonic()-clock.start})
    emit(stage=5,complete=1,applied=625,attempted=625+skipped,skipped=skipped,training_rows=20000)


def self_test():
    h=load_module(HELPER,"_all20k_test_utilities"); c=h.load_core(); torch=c.torch; np=c.np; torch.set_num_threads(1); c.seed_all(); checks=0
    def ok(v):
        nonlocal checks
        need(v,99); checks+=1
    def reject(fn):
        try: fn()
        except Exception as ex: need(type(getattr(ex,"code",None)) is int,99); ok(True)
        else: ok(False)
    # Teacher mode removes actual LoRA modules and restores them even on exception.
    from types import SimpleNamespace
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.layer=torch.nn.Module(); self.layer.query=c.LoRALinear(torch.nn.Linear(8,8)); self.layer.value=c.LoRALinear(torch.nn.Linear(8,8))
            self.encoder=SimpleNamespace(layer=[SimpleNamespace(attention=SimpleNamespace(self=self.layer))])
        def forward(self,x): return self.layer.query(x)+self.layer.value(x)
    net=Tiny(); original=net.layer.query; x=torch.randn(2,8)
    with torch.no_grad(): original.lora_b.fill_(.3)
    altered=net(x).detach(); base=original.base(x)+net.layer.value.base(x)
    with no_lora_teacher(c,net): ok(type(net.layer.query) is torch.nn.Linear and torch.equal(net(x),base))
    ok(net.layer.query is original and torch.equal(net(x),altered))
    try:
        with no_lora_teacher(c,net): raise Error(8)
    except Error: ok(net.layer.query is original)
    state=optimizer(c,net,torch.device("cpu"))
    for _ in range(625):
        state[0].zero_grad(set_to_none=True)
        for p in c.parameters(net): p.grad=torch.zeros_like(p)
        need(c.optimizer_update(net,*state)[0]==1)
    ok(state[1].last_epoch==625 and state[0].param_groups[0]["lr"]==0.)
    fit={"gold":np.arange(20000,dtype=np.int32)}; negatives=np.tile(np.arange(20001,20033,dtype=np.int32),(20000,1))
    sampler=h.Sampler(c,fit,negatives); seen=[]
    for _ in range(625): rows,bank=sampler.next(); seen.extend(rows.tolist()); need(len(bank)==256)
    ok(len(set(seen))==20000 and np.array_equal(np.asarray(seen),np.random.default_rng(42).permutation(20000)))
    profile={"update_seconds":[99.,1.,2.],"mining_seconds_per_row":[99.,.01,.02],"reference_seconds_per_row":[99.,.03,.04],
        "checkpoint_seconds":2.,"parent_replay_seconds":3.}
    ok(forecast(profile,2.)==1.5*(625*2+4000*.02+2000*.04+3+12+4)+900)
    reject(lambda:forecast({**profile,"update_seconds":[float("nan"),1.,2.]},2.))
    args=SimpleNamespace(plan_sha="a"*64,supplement_sha="b"*64); cfg=scoring_config("c"*64,args,"d"*64,c)
    ok("split" not in cfg and cfg["training_rows"]==20000 and cfg["heldout_validation"] is False)
    plan={"kind":"protected_all20k_final_plan_v1","version":1,"signed_by":"PM","source_sha256":sha(__file__),"core_sha256":CORE[1],
        "helper_sha256":HELPER[1],"preparer_sha256":PREPARER[1],"supplement_preparer_sha256":SUPPLEMENT_PREPARER[1],
        "predeclaration_sha256":PREDECLARATION_SHA,"delegated_by_sha256":DELEGATION_SHA,"prepared_sha256":PREPARED_SHA,"protocol":CONFIG,
        "protected_adapter_sha256":PROTECTED_ADAPTER_SHA,"protected_completion_sha256":PROTECTED_COMPLETION_SHA,
        "mined_fit_sha256":MINED_FIT_SHA,"mining_proof_sha256":MINING_PROOF_SHA,"protected_dev_scores_sha256":PROTECTED_DEV_SCORES_SHA,
        "native_dev_pool_sha256":NATIVE_DEV_POOL_SHA,"supplement_sha256":"e"*64,
        "resource":{"gpu_count":2,"child_seconds":7800,"outer_seconds":8400,"paid":False},
        "dev_labels_used_for_training":True,"audit_labels_used_for_training":True,"heldout_validation":False,"test_labels_used":False,"public_tuning":False}
    check_plan(plan); ok(True)
    reject(lambda:check_plan({**plan,"heldout_validation":True})); reject(lambda:check_plan({**plan,"protocol":{**CONFIG,"updates":624}}))
    emit(self_test=1,checks=checks,actual_data=0,model_assets=0,network=0,gpu=0)
def main(argv=None):
    class Parser(argparse.ArgumentParser):
        def error(self,message): raise Error(2)
    try:
        p=Parser(description=__doc__); sub=p.add_subparsers(dest="command",required=True); sub.add_parser("self-test")
        cp=sub.add_parser("check-plan"); cp.add_argument("--plan",required=True); cp.add_argument("--plan-sha",required=True)
        r=sub.add_parser("run")
        for k in ("input-dir","prepared-sha","preparer","preparer-sha","warm-state","warm-sha","anchors","anchors-sha","public-dir",
            "dev-pool","dev-pool-sha","parent-manifest","parent-selection","anchor-derivation","protected-adapter","protected-adapter-sha",
            "protected-completion","protected-completion-sha","protected-dev-scores","protected-dev-scores-sha","mined-fit","mined-fit-sha",
            "supplement-dir","supplement-sha","supplement-preparer","supplement-preparer-sha","authorization","authorization-sha",
            "predeclaration","predeclaration-sha","plan","plan-sha","run-dir"):
            r.add_argument("--"+k,required=True)
        r.add_argument("--mined-proof","--mining-proof",dest="mining_proof",required=True)
        r.add_argument("--mined-proof-sha","--mining-proof-sha",dest="mining_proof_sha",required=True)
        r.add_argument("--max-seconds",type=float,default=7800.); r.add_argument("--gpus",type=int,choices=(2,),default=2)
        a=p.parse_args(argv)
        if a.command=="self-test": self_test()
        elif a.command=="check-plan": verify(a.plan,a.plan_sha); check_plan(read(a.plan)); emit(plan_valid=1)
        else: run(a)
        return 0
    except Exception as ex:
        code=5 if type(ex).__name__=="OutOfMemoryError" else getattr(ex,"code",8)
        code=code if type(code) is int and 1<=code<=99 else 8; emit(error=code); return code
if __name__=="__main__": raise SystemExit(main())
