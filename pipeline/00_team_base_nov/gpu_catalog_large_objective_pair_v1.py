"""Offline matched Large-B query continuation:512-bank control vs full catalog.
run --prepared-dir D --prepared-sha H --model-dir M --model-proof J --model-proof-sha H
 --completion J --completion-sha H --models-frozen J --models-frozen-sha H
 --b-terminal PT --b-terminal-sha H --b-anchors NPY --b-anchors-sha H
 --plan J --plan-sha H --run-dir NEW --max-seconds13800
check-plan --plan J --plan-sha H reads source+JSON only. No DEV/TEST/training downloads.
"""
from __future__ import annotations
import argparse, copy, hashlib, importlib.util, json, math, os, sys, tempfile, time
from pathlib import Path
PROCESS_START=time.monotonic()
os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
sys.dont_write_bytecode=True
if __name__=="__main__" and sys.argv[1:]==["self-test"]: os.environ["CUDA_VISIBLE_DEVICES"]=""
CORE=("gpu_catalog_identity_large_pilot_v1.py","b1873c163f53d454c0d08d47d3019669116652e8de43e3a4e6f8030fc81994df")
PREPARER=("catalog_identity_prepare_v1.py","beb0bde4b37774197ff272a9ed11a343bccb34187a93e742b16d50f8f3b7cd2c")
MODEL_PROOF_SHA="218447068fce7e764fe7af1504cafcd1bda5c412076a434aaec465af61579858"
PREPARED_SHA="ed2d964223ffd886af405ef22ce937891ae262f437569eed94f07c42048acbe2"
PREDECLARATION_SHA="65cdcecb370aa3ec5abca08baf64fe000de4d78074155a325698f15b6fe5b86d"
MODEL_REPO="intfloat/e5-large-v2"
MODEL_REVISION="f169b11e22de13617baa190a028a32f3493550b6"
WEIGHTS_SHA="d741c1a688a6169af0ecb5a047c44645cd992c31e1bf431269f98bba9ae2911a"
WEIGHTS_SIZE=1340616616
CHILD_MAX_CAP,OUTER_CAP=13800,14400
GPU_COUNT=2
CONFIG={"kind":"catalog_large_objective_pair_v1","version":1,"seed":42,
    "predeclaration_sha256":PREDECLARATION_SHA,
    "core_sha256":CORE[1],"preparer_sha256":PREPARER[1],"model_proof_sha256":MODEL_PROOF_SHA,
    "prepared_sha256":PREPARED_SHA,"model":MODEL_REPO,"revision":MODEL_REVISION,"weights_sha256":WEIGHTS_SHA,
    "arms":["c","f"],"continuation_updates":250,"warmup":25,"batch":64,"micro_global":8,
    "temperature":0.03,"lr":0.0001,"weight_decay":0.01,"clip":1.0,"schedule":"fresh_warmup_cosine",
    "rank":8,"alpha":16,"trainable_parameters":786432,"trainable_tensors":96,"modules":["query","value"],
    "dropout":0.0,"precision":"fp16_autocast_fp32_pool_loss","data_parallel":True,"gpu_count":2,
    "anchors":"same_frozen_parent_b_float16_renormalized_float32","catalog_rows":50000,"dim":1024,
    "c_bank_positions":512,"f_bank_positions":50000,"full_bank_rows":"unique_catalog_rows_no_deduplication",
    "positives":"exact_native_d_content_alias","query_direction_only":True,
    "f_consumes_same_seven_negative_draws":True,"identical_query_and_bank_trace":True,
    "row_policy":"same_b187_eligible_train_rows_exclude_report_fewer_than_seven",
    "internal_validation":1600,"internal_selection_biased":True,"base_hits10":1038,
    "selection_order":["b","c","f"],"promotion_hits10_min":1070,
    "promotion_rule":"earliest_max_b_c_f_at_least1070","f_minus_c_diagnostic_only":True,
    "both_terminals_before_internal":True,"profile_updates_per_arm":3,"evaluation_batch":64,
    "forecast_factor":1.5,"reserve_seconds":900,"peak_cuda_bytes_per_gpu":13958643712,
    "product_updates":False,"ssl_updates":0,"new_mining":False,"no_fallback":True,
    "training_query_split":"same_parent14400_product_id_split",
    "dev_used":False,"test_used":False,"audit_used":False,"automatic_dev_or_test":False}


class Error(Exception):
    def __init__(self,code=7): self.code=code
def need(v,code=7):
    if not v: raise Error(code)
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
def read(path):
    need(Path(path).stat().st_size<=4<<20,3)
    return json.loads(Path(path).read_text(encoding="utf-8-sig"),parse_constant=lambda _:need(False,6))
def valid_sha(v): return type(v) is str and len(v)==64 and all(c in "0123456789abcdef" for c in v)
def verify(path,digest):
    need(valid_sha(digest),2); rec=record(path); need(rec["sha256"]==digest); return rec
def typed(body,expected):
    need(type(body) is type(expected))
    if type(expected) is dict:
        for k,v in expected.items(): need(k in body); typed(body[k],v)
    elif type(expected) is list:
        need(len(body)==len(expected))
        for a,b in zip(body,expected): typed(a,b)
    else: need(body==expected)
def emit(**v):
    need(all(type(x) in (int,float) and math.isfinite(x) for x in v.values()),6)
    print(json.dumps(v,sort_keys=True,allow_nan=False),flush=True)
def load_module(pair,alias):
    path=Path(__file__).with_name(pair[0]); verify(path,pair[1])
    spec=importlib.util.spec_from_file_location(alias,path); module=importlib.util.module_from_spec(spec)
    sys.modules[alias]=module; spec.loader.exec_module(module); verify(path,pair[1]); return module
class Clock:
    def __init__(self,seconds=CHILD_MAX_CAP,start=PROCESS_START): self.seconds=seconds; self.start=start
    def remaining(self): return self.seconds-(time.monotonic()-self.start)
    def check(self): need(self.remaining()>0,4)


def check_plan(plan,args=None):
    typed(plan,{"version":1,"kind":"catalog_large_objective_pair_plan_v1","signed_by":"PM",
        "source_sha256":sha(__file__),"core_sha256":CORE[1],"preparer_sha256":PREPARER[1],
        "model_proof_sha256":MODEL_PROOF_SHA,"prepared_sha256":PREPARED_SHA,"config":CONFIG,
        "resource":{"gpu_count":2,"child_seconds":13800,"outer_seconds":14400,"paid":False},
        "dev_used":False,"test_used":False,"audit_used":False})
    need(plan["config"]==CONFIG)
    for key in ("completion_sha256","models_frozen_sha256","b_terminal_sha256","b_anchors_sha256"):
        need(valid_sha(plan.get(key)))
    if args is not None:
        need(args.prepared_sha==PREPARED_SHA and args.model_proof_sha==MODEL_PROOF_SHA)
        for key in ("completion","models_frozen","b_terminal","b_anchors"):
            need(getattr(args,key+"_sha")==plan[key+"_sha256"])


def check_parent(comp,frozen,records):
    typed(comp,{"version":1,"kind":"catalog_identity_large_paired_complete_v1","complete":True,
        "dev_used":False,"test_used":False,"audit_used":False,"promote_internal_only":True,
        "arms":{"a":{"catalog_updates":0,"query_updates":250},"b":{"catalog_updates":782,"query_updates":250}},
        "metrics":{"a":{"hits10":978},"b":{"hits10":1038}}})
    typed(comp["identity"],{"source_sha256":CORE[1],"preparer_sha256":PREPARER[1],"prepared_sha256":PREPARED_SHA})
    need(comp["identity"]["model_proof_record"]["sha256"]==MODEL_PROOF_SHA)
    for key,name in (("models_frozen","models_frozen.json"),("b_terminal","b_terminal.pt"),("b_anchors","b_anchors.npy")):
        need(comp["files"][name]==records[key])
    typed(frozen,{"validation_used":False}); need(frozen["identity"]==comp["identity"])
    need(frozen["models"]=={k:comp["files"][k] for k in ("a_terminal.pt","b_terminal.pt")})


def step(core,net,fit,aliases,fullbank,sampler,state,mode,device,clock):
    import numpy as np
    rows,bank_ids=sampler.batch()  # F deliberately consumes exactly the same RNG draws.
    need(bool((fit["internal_validation"][rows]==0).all()))
    if mode=="c": bank=fullbank[core.torch.as_tensor(bank_ids.astype(np.int64),device=device)]; ids=bank_ids
    else:
        need(mode=="f"); bank=fullbank; ids=np.arange(len(aliases),dtype=np.int32)
    need(not bank.requires_grad and bank.dtype==core.torch.float32)
    positive=core.positive_groups(aliases,fit["gold"][rows],ids,device)
    loss,skipped=core.update(net,state,[(fit["query_ids"][rows],fit["query_mask"][rows])],positive,
        device,bank=bank,micro=8,clock=clock)
    return rows,bank_ids,loss,skipped


def train_arm(core,net,fit,aliases,fullbank,mode,device,clock,*,updates=None,warmup=None,production=True):
    total=CONFIG["continuation_updates"] if updates is None else updates
    warm=CONFIG["warmup"] if warmup is None else warmup
    sampler=core.QuerySampler(fit,aliases,seed=42); state=core.optimizer(net,total,warm,device)
    sequence=hashlib.sha256(); skipped=0; visited=set()
    for update in range(total):
        clock.check(); rows,ids,loss,n=step(core,net,fit,aliases,fullbank,sampler,state,mode,device,clock)
        sequence.update(rows.astype("<i8").tobytes()); sequence.update(ids.astype("<i4").tobytes())
        skipped+=n; visited.update(rows.tolist())
        if production: core.resources()
        if (update+1)%50==0:
            emit(stage=2,arm=0 if mode=="c" else 1,applied=update+1,attempted=update+1+skipped,
                 skipped=skipped,loss=loss,elapsed_seconds=time.monotonic()-clock.start)
    return {"applied":total,"attempted":total+skipped,"skipped":skipped,"last_fit_loss":loss,
        "unique_train_rows":len(visited),"eligibility":sampler.eligibility,"batch_sequence_sha256":sequence.hexdigest(),
        "bank_positions":512 if mode=="c" else len(aliases)}


def same_rng(core,a,b):
    import numpy as np
    return (a["python"]==b["python"] and a["numpy"][0]==b["numpy"][0]
        and np.array_equal(a["numpy"][1],b["numpy"][1]) and a["numpy"][2:]==b["numpy"][2:]
        and core.torch.equal(a["torch"],b["torch"]) and len(a["cuda"])==len(b["cuda"])
        and all(core.torch.equal(x,y) for x,y in zip(a["cuda"],b["cuda"])))


def profile_pair(core,net,fit,aliases,fullbank,anchors,device,clock,out,*,production=True):
    import numpy as np
    original=core.adapter_state(net); original_hash=core.adapter_hash(original); rng=core.capture_rng()
    times={}; traces={}; query_rates=[]; rank_rates=[]
    def timed(callback):
        clock.check()
        if production: core.torch.cuda.synchronize()
        start=time.perf_counter(); value=callback()
        if production: core.torch.cuda.synchronize()
        return value,float(time.perf_counter()-start)
    for mode in ("c","f"):
        core.restore_adapter(net,original); core.restore_rng(rng)
        sampler=core.QuerySampler(fit,aliases,seed=42)
        state=core.optimizer(net,250,25,device); times[mode]=[]; traces[mode]=hashlib.sha256()
        for _ in range(3):
            (rows,ids,loss,n),seconds=timed(lambda:step(core,net,fit,aliases,fullbank,sampler,state,mode,device,clock))
            times[mode].append(seconds)
            traces[mode].update(rows.astype("<i8").tobytes()); traces[mode].update(ids.astype("<i4").tobytes())
            with core.torch.no_grad():
                queries,seconds=timed(lambda:core.encode(net,fit["query_ids"][rows],fit["query_mask"][rows],device,64,clock))
            query_rates.append(seconds/len(rows))
            _,seconds=timed(lambda:core.rank_full(queries,anchors,device,clock)); rank_rates.append(seconds/len(rows))
            if production: core.resources()
    need(traces["c"].hexdigest()==traces["f"].hexdigest())
    temp=Path(out)/".checkpoint_profile.pt"
    def checkpoint():
        core.atomic_torch(temp,{"adapter":core.adapter_state(net)})
        loaded=core.torch.load(temp,map_location="cpu",weights_only=True)
        need(core.same_tree(loaded["adapter"],core.adapter_state(net))); sha(temp); temp.unlink()
    _,checkpoint_seconds=timed(checkpoint)
    core.restore_adapter(net,original); core.restore_rng(rng)
    need(core.adapter_hash(core.adapter_state(net))==original_hash and same_rng(core,core.capture_rng(),rng))
    return {"c_seconds":times["c"],"f_seconds":times["f"],"query_seconds_per_row":query_rates,
        "rank_seconds_per_row":rank_rates,"checkpoint_seconds":checkpoint_seconds,
        "profile_trace_sha256":traces["c"].hexdigest(),"initial_adapter_sha256":original_hash,
        "exact_adapter_rng_reset":True,"fresh_optimizers_and_samplers":True,
        "discarded_updates_per_arm":3,"internal_validation_used":False}


def forecast(profile,hash_seconds,validation=1600):
    def steady(key):
        values=profile[key]; need(len(values)==3 and all(type(x) is float and math.isfinite(x) and x>0 for x in values),6)
        return max(values[-2:])
    q,s=profile["query_seconds_per_row"],profile["rank_seconds_per_row"]
    need(len(q)==len(s)==6 and all(math.isfinite(x) and x>0 for x in q+s),6)
    need(math.isfinite(hash_seconds) and hash_seconds>0 and profile["checkpoint_seconds"]>0,6)
    raw=250*(steady("c_seconds")+steady("f_seconds"))
    raw+=2*validation*(max(q[1:3]+q[4:6])+max(s[1:3]+s[4:6]))
    raw+=5*profile["checkpoint_seconds"]+2*hash_seconds
    return 1.5*raw+900


def select(c_hits,f_hits):
    need(type(c_hits) is int and type(f_hits) is int and 0<=c_hits<=1600 and 0<=f_hits<=1600)
    hits={"b":1038,"c":c_hits,"f":f_hits}; winner=max(("b","c","f"),key=lambda x:hits[x])
    return {"selected_arm":winner,"selected_hits10":hits[winner],"promote_internal_only":hits[winner]>=1070,
        "parent_hits10":1038,"c_hits10":c_hits,"f_hits10":f_hits,"f_minus_c_hits10":f_hits-c_hits,
        "c_minus_b_hits10":c_hits-1038,"f_minus_b_hits10":f_hits-1038,"tie_order":["b","c","f"]}


def rehash(args,p,core,records,manifest,assets):
    for key in ("completion","models_frozen","b_terminal","b_anchors","plan"):
        need(record(getattr(args,key))==records[key])
    need(sha(__file__)==records["source"]["sha256"])
    for pair in (CORE,PREPARER): verify(Path(__file__).with_name(pair[0]),pair[1])
    p.verify(Path(args.prepared_dir)/p.MANIFEST,PREPARED_SHA)
    for name,rec in manifest["files"].items(): need(p.record(Path(args.prepared_dir)/name)==rec)
    need(core.verify_assets(p,args.model_dir)==assets and core.verify_model_proof(p,args.model_proof,args.model_proof_sha)==records["model_proof"])


def run(args):
    import numpy as np
    clock=Clock(); need(args.max_seconds==13800,4)
    core=load_module(CORE,"_catalog_objective_core"); p=core.load_preparer(Path(__file__).with_name(PREPARER[0]),PREPARER[1])
    torch=core.torch
    records={k:verify(getattr(args,k),getattr(args,k+"_sha")) for k in ("completion","models_frozen","b_terminal","b_anchors","plan")}
    records["source"]=record(__file__); plan=read(args.plan); check_plan(plan,args)
    comp=read(args.completion); check_parent(comp,read(args.models_frozen),records)
    need(comp["identity"]["protocol"]==core.CONFIG)
    need(not Path(args.run_dir).exists(),4); out=Path(args.run_dir); out.mkdir(parents=True)
    begin=time.perf_counter(); records["model_proof"]=core.verify_model_proof(p,args.model_proof,args.model_proof_sha)
    assets=core.verify_assets(p,args.model_dir)
    need(records["model_proof"]==comp["identity"]["model_proof_record"] and assets==comp["identity"]["model_records"])
    data=p.load_prepared(args.prepared_dir,PREPARED_SHA,sections=("fit",)); fit=data["fit"]; manifest=data["manifest"]
    cat=Path(args.prepared_dir)/"catalog.npz"; rec=manifest["files"]["catalog.npz"]; p.verify(cat,rec["sha256"],rec["size"])
    with np.load(cat,allow_pickle=False) as z: aliases=z["product_alias"].copy()
    need(aliases.dtype==np.int32 and aliases.shape==(50000,) and ((aliases>=0)&(aliases<50000)).all())
    anchors=np.load(args.b_anchors,mmap_mode="r",allow_pickle=False)
    need(anchors.dtype==np.float16 and anchors.shape==(50000,1024))
    for begin_row in range(0,len(anchors),1024):
        a=anchors[begin_row:begin_row+1024].astype(np.float32)
        need(np.isfinite(a).all() and (np.linalg.norm(a,axis=1)>0).all(),6)
    hash_seconds=float(time.perf_counter()-begin)
    need(torch.cuda.is_available() and torch.cuda.device_count()==2 and all("T4" in torch.cuda.get_device_name(i) for i in range(2)),5)
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False; torch.use_deterministic_algorithms(True)
    for i in range(2): torch.cuda.reset_peak_memory_stats(i)
    net=core.load_model(args.model_dir); device=torch.device("cuda:0")
    payload=torch.load(args.b_terminal,map_location="cpu",weights_only=True)
    need(payload["identity"]==comp["identity"] and payload["validation_used"] is False and payload["stats"]["applied"]==250)
    parent=payload["adapter"]; core.restore_adapter(net,parent); initial_hash=core.adapter_hash(core.adapter_state(net))
    need(all(bool(torch.isfinite(v).all()) for v in parent.values()),6)
    need(initial_hash==core.adapter_hash(parent))
    fullbank=core.normalize_anchors(torch.as_tensor(np.asarray(anchors),device=device)).detach()
    need(fullbank.shape==(50000,1024) and fullbank.dtype==torch.float32 and not fullbank.requires_grad)
    # Same fresh stochastic state for profiles, then for each full arm.
    core.random.seed(42); np.random.seed(42); torch.manual_seed(42); torch.cuda.manual_seed_all(42)
    origin=core.capture_rng()
    identity={"source_sha256":sha(__file__),"core_sha256":CORE[1],"preparer_sha256":PREPARER[1],"config":CONFIG,
        "inputs":records,"prepared_files":manifest["files"],"assets":assets,"parent_adapter_sha256":initial_hash,
        "alias_sha256":hashlib.sha256(aliases.tobytes()).hexdigest(),"anchors_frozen":True}
    p.atomic_json(out/"run_identity.json",identity)
    profile=profile_pair(core,net,fit,aliases,fullbank,anchors,device,clock,out)
    estimate=forecast(profile,hash_seconds); rehash(args,p,core,records,manifest,assets); clock.check()
    admitted=estimate<=clock.remaining()
    p.atomic_json(out/"profile.json",{"identity":identity,"profile":profile,"estimated_seconds":estimate,
        "remaining_seconds":clock.remaining(),"admitted":admitted,"internal_validation_used":False})
    emit(stage=1,admitted=int(admitted),estimated_seconds=estimate,remaining_seconds=clock.remaining())
    need(admitted,4)
    stats={}; adapters={}; model_records={}
    for mode in ("c","f"):
        core.restore_adapter(net,parent); core.restore_rng(origin); need(core.adapter_hash(core.adapter_state(net))==initial_hash)
        stats[mode]=train_arm(core,net,fit,aliases,fullbank,mode,device,clock)
        adapters[mode]=core.adapter_state(net)
        core.atomic_torch(out/(mode+"_terminal.pt"),{"identity":identity,"adapter":adapters[mode],"stats":stats[mode],"validation_used":False})
        model_records[mode]=p.record(out/(mode+"_terminal.pt"))
    need(stats["c"]["batch_sequence_sha256"]==stats["f"]["batch_sequence_sha256"] and stats["c"]["eligibility"]==stats["f"]["eligibility"])
    p.atomic_json(out/"models_frozen.json",{"identity":identity,"validation_used":False,"parent_b":records["b_terminal"],"models":model_records})
    # ONLY NOW do new query representations/ranks use the internal1600 rows.
    rows=np.flatnonzero(fit["internal_validation"]==1); need(len(rows)==1600)
    metrics={}; hits={}
    for mode in ("c","f"):
        core.restore_adapter(net,adapters[mode])
        with torch.no_grad(): queries=core.encode(net,fit["query_ids"][rows],fit["query_mask"][rows],device,64,clock)
        top=core.rank_full(queries,anchors,device,clock)
        p.atomic_npz(out/(mode+"_internal_top200.npz"),rows=rows.astype(np.int32),top200=top)
        metrics[mode]={"hits"+str(k):int((top[:,:k]==fit["gold"][rows,None]).any(1).sum()) for k in (1,10,200)}
        hits[mode]=(top[:,:10]==fit["gold"][rows,None]).any(1)
    selection=select(metrics["c"]["hits10"],metrics["f"]["hits10"])
    rehash(args,p,core,records,manifest,assets); clock.check(); core.resources()
    result={"version":1,"kind":"catalog_large_objective_pair_complete_v1","complete":True,"identity":identity,
        "metrics":metrics,"selection":selection,"stats":stats,"internal_selection_biased":True,
        "f_vs_c_wins":int((~hits["c"]&hits["f"]).sum()),"f_vs_c_losses":int((hits["c"]&~hits["f"]).sum()),
        "equal_compute_claim":False,"matched_updates_and_query_trace":True,"dev_used":False,"test_used":False,"audit_used":False,
        "automatic_dev_or_test":False,"files":{x.name:p.record(x) for x in out.iterdir() if x.is_file()},
        "elapsed_seconds":time.monotonic()-clock.start}
    p.atomic_json(out/"completion.json",result)
    emit(stage=3,complete=1,c_hits10=metrics["c"]["hits10"],f_hits10=metrics["f"]["hits10"],
        selected_arm=("b","c","f").index(selection["selected_arm"]),promote=int(selection["promote_internal_only"]),
        f_minus_c_hits10=selection["f_minus_c_hits10"],elapsed_seconds=time.monotonic()-clock.start)


def self_test():
    import numpy as np
    core=load_module(CORE,"_catalog_objective_fake_core"); torch=core.torch
    torch.set_num_threads(1); torch.manual_seed(42); count=0
    def ok(v):
        nonlocal count
        need(v,99); count+=1
    def reject(fn):
        try: fn()
        except (Error,core.Error): ok(True)
        else: ok(False)
    ok(select(1070,1060)["selected_arm"]=="c" and select(1070,1060)["promote_internal_only"])
    ok(select(1070,1070)["selected_arm"]=="c")
    ok(select(1038,1038)["selected_arm"]=="b" and not select(1038,1038)["promote_internal_only"])
    ok(select(1069,1068)["promote_internal_only"] is False)
    ok(select(1070,1080)["selected_arm"]=="f")
    class Tiny(torch.nn.Module):
        def __init__(self): super().__init__(); self.embedding=torch.nn.Embedding(32,4)
        def forward(self,ids,mask):
            v=self.embedding(ids)*(mask.float()[:,:,None]); return torch.nn.functional.normalize(v.sum(1)/mask.sum(1)[:,None],dim=-1)
    net=Tiny().eval(); ids=np.tile(np.array([[1,2,3]],np.int32),(6,1)); masks=np.ones_like(ids,np.uint8)
    fit={"query_ids":ids,"query_mask":masks,"gold":np.arange(6,dtype=np.int32),
         "internal_validation":np.array([0,0,0,0,0,1],np.uint8),"pool":np.tile(np.arange(10,60,dtype=np.int32),(6,1))}
    aliases=np.arange(80,dtype=np.int32); aliases[1]=aliases[0]
    bank=torch.nn.functional.normalize(torch.randn(80,4),dim=-1).detach()
    positive=core.positive_groups(aliases,fit["gold"][:2],np.arange(80,dtype=np.int32),"cpu")
    ok(positive.shape==(2,80) and positive[:,:2].all() and not bank.requires_grad)
    ref=core.info_loss(net(torch.as_tensor(ids[:2]).long(),torch.as_tensor(masks[:2]).long()),bank,positive); ref.backward()
    expected=[p.grad.clone() for p in net.parameters()]
    net.zero_grad(set_to_none=True); scaler=torch.amp.GradScaler("cuda",enabled=False)
    cached=core.gradcache(net,[(ids[:2],masks[:2])],positive,"cpu",scaler,bank=bank,micro=1)
    error=max(float((a-p.grad).abs().max()) for a,p in zip(expected,net.parameters()))
    ok(abs(float(ref.detach())-cached)<1e-6 and error<2e-5 and bank.grad is None)
    start=core.adapter_state(net); rng=core.capture_rng(); stats={}
    for mode in ("c","f"):
        core.restore_adapter(net,start); core.restore_rng(rng)
        stats[mode]=train_arm(core,net,fit,aliases,bank,mode,"cpu",Clock(start=time.monotonic()),updates=2,warmup=1,production=False)
    ok(stats["c"]["batch_sequence_sha256"]==stats["f"]["batch_sequence_sha256"])
    ok(stats["c"]["unique_train_rows"]==5 and stats["f"]["unique_train_rows"]==5)
    with tempfile.TemporaryDirectory() as td:
        core.restore_adapter(net,start); core.restore_rng(rng)
        before=core.capture_rng()
        measured=profile_pair(core,net,fit,aliases,bank,bank.numpy().astype(np.float16),"cpu",
            Clock(start=time.monotonic()),td,production=False)
        ok(measured["exact_adapter_rng_reset"] and same_rng(core,core.capture_rng(),before))
        ok(core.same_tree(core.adapter_state(net),start))
        ok(len(measured["c_seconds"])==len(measured["f_seconds"])==3 and not measured["internal_validation_used"])
        ok(not (Path(td)/".checkpoint_profile.pt").exists())
    p={"c_seconds":[99.,2.,3.],"f_seconds":[99.,4.,5.],"query_seconds_per_row":[99.,1.,2.,99.,3.,4.],
       "rank_seconds_per_row":[99.,1.,2.,99.,3.,4.],"checkpoint_seconds":2.}
    ok(forecast(p,2.,validation=2)==1.5*(250*8+4*8+10+4)+900)
    reject(lambda:forecast({**p,"c_seconds":[float("nan"),1.,2.]},2.))
    plan={"version":1,"kind":"catalog_large_objective_pair_plan_v1","signed_by":"PM","source_sha256":sha(__file__),
        "core_sha256":CORE[1],"preparer_sha256":PREPARER[1],"model_proof_sha256":MODEL_PROOF_SHA,"prepared_sha256":PREPARED_SHA,
        "config":CONFIG,"resource":{"gpu_count":2,"child_seconds":13800,"outer_seconds":14400,"paid":False},
        "dev_used":False,"test_used":False,"audit_used":False,
        **{k:"a"*64 for k in ("completion_sha256","models_frozen_sha256","b_terminal_sha256","b_anchors_sha256")}}
    check_plan(plan); ok(True)
    for key,value in (("gpu_count",True),("paid",True)):
        bad=copy.deepcopy(plan); bad["resource"][key]=value; reject(lambda:check_plan(bad))
    emit(self_test=1,checks=count,max_gradient_diff=error,actual_data=0,model_assets=0,network=0,gpu=0)


def main(argv=None):
    class Parser(argparse.ArgumentParser):
        def error(self,message): raise Error(2)
    try:
        p=Parser(description=__doc__); sub=p.add_subparsers(dest="command",required=True); sub.add_parser("self-test")
        c=sub.add_parser("check-plan"); c.add_argument("--plan",required=True); c.add_argument("--plan-sha",required=True)
        r=sub.add_parser("run")
        for key in ("prepared-dir","prepared-sha","model-dir","model-proof","model-proof-sha","completion","completion-sha",
            "models-frozen","models-frozen-sha","b-terminal","b-terminal-sha","b-anchors","b-anchors-sha","plan","plan-sha","run-dir"):
            r.add_argument("--"+key,required=True)
        r.add_argument("--max-seconds",type=float,default=13800.)
        args=p.parse_args(argv)
        if args.command=="check-plan": verify(args.plan,args.plan_sha); check_plan(read(args.plan)); emit(plan_valid=1)
        elif args.command=="self-test": self_test()
        else: run(args)
        return 0
    except Exception as e:
        code=5 if type(e).__name__=="OutOfMemoryError" else getattr(e,"code",8)
        code=code if type(code) is int and 1<=code<=99 else 8; emit(error=code); return code


if __name__=="__main__": raise SystemExit(main())
