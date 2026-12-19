"""Frozen selected-F DEV export: FULL internal1600 bitwise replay before DEV bytes.
run --model-dir M --model-proof J --model-proof-sha H --prepared-dir D --prepared-sha H
 --completion J --completion-sha H --collection-receipt J --collection-receipt-sha H
 --models-frozen J --models-frozen-sha H --f-terminal PT --f-terminal-sha H
 --f-top200 NPZ --f-top200-sha H --b-anchors NPY --b-anchors-sha H
 --decision J --decision-sha H --run-dir NEW --max-seconds900
 plus SAME358 parent-directory or archive arguments. No training/DEV gold/TEST.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, math, os, sys, tempfile, time
from pathlib import Path
PROCESS_START=time.monotonic()
os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
sys.dont_write_bytecode=True
if __name__=="__main__" and sys.argv[1:]==["self-test"]: os.environ["CUDA_VISIBLE_DEVICES"]=""
DEV_HELPER=("gpu_catalog_large_b_dev_export_v1.py","358099e97cf2a5506a59512335ae09c35d0296ce012239f4486855322a3c2f0a")
CORE=("gpu_catalog_identity_large_pilot_v1.py","b1873c163f53d454c0d08d47d3019669116652e8de43e3a4e6f8030fc81994df")
PREPARER=("catalog_identity_prepare_v1.py","beb0bde4b37774197ff272a9ed11a343bccb34187a93e742b16d50f8f3b7cd2c")
PAIR_SOURCE_SHA="cacd4b8673a39c728a01bfce1bb6a452ac62e9cc9dac603c7f7ba5bcdaf0bf91"
PAIR_PLAN_SHA="7d7e0f332f9f4d94259b6fce1c78270685b4fa60c6d4d1db988ec52c37b04db7"
WATCHER_SHA="0fe1c816761d11a1afc9f36262f65a083f2c1e964a89b641712550759fcd5ffe"
PAIR_RUN_SHA="72d41a215bdde39a9a517614b12061014d3be235d120d1532e529e158462768e"
PREDECLARATION_SHA="56a5c25c34c2eff25effee26bf6c73d18a1907ee39876ae03ab05d1ea5e50b2a"
COMPLETION_SHA="d60d565398860ae730c44a9b467d8b1158c3ef83da7bcbdee401add0f076c3ad"
COLLECTION_SHA="e579b46f7606d8d71a0b23c393dcbff272f408b4e3f95250d0ccadcfa6ebb518"
FROZEN_SHA="9b1c41b07b606008d03953d77807bce0668d6b8e70d0266e4f50b992b588292f"
F_TERMINAL=("ae23b29359f6c29d7426f087f4d7ac8a4418493f737f131bf73716b2e34515b2",3182595)
F_TOP200=("ddf6eca61031a0231cd06cf10c8d7fab34186970cffa4c2fa0e97e95bfb9957f",1286906)
B_ANCHORS=("6b8e23b391a8399c6ca90887b5c77f79be04cc6e1aaa6dbc08f3a96ad81d5d3b",102400128)
MODEL_PROOF_SHA="218447068fce7e764fe7af1504cafcd1bda5c412076a434aaec465af61579858"
PREPARED_SHA="ed2d964223ffd886af405ef22ce937891ae262f437569eed94f07c42048acbe2"
MODEL="intfloat/e5-large-v2"
REVISION="f169b11e22de13617baa190a028a32f3493550b6"
WEIGHTS_SHA="d741c1a688a6169af0ecb5a047c44645cd992c31e1bf431269f98bba9ae2911a"
CHILD_MAX_CAP,OUTER_CAP=900,1500
COUNTS={"internal":1600,"dev":2000,"catalog":50000,"pool":600,"dim":1024,"top":200}
CONFIG={"kind":"catalog_objective_f_dev_export_v1","version":1,"core_sha256":CORE[1],"preparer_sha256":PREPARER[1],
    "helper_sha256":DEV_HELPER[1],"pair_source_sha256":PAIR_SOURCE_SHA,"pair_plan_sha256":PAIR_PLAN_SHA,
    "predeclaration_sha256":PREDECLARATION_SHA,"model":MODEL,"revision":REVISION,"weights_sha256":WEIGHTS_SHA,
    "model_proof_sha256":MODEL_PROOF_SHA,"prepared_sha256":PREPARED_SHA,"export_arm":"f","replayed_arm":"f",
    "selected_hits10":1079,"internal_c_hits10":1052,"internal_b_hits10":1038,"internal_threshold":1070,
    "encode_batch":64,"precision":"fp16_autocast_fp32_pool_loss","data_parallel":True,"gpu_count":2,
    "anchor_dtype":"float16_renorm_float32","similarity":"cosine","dev_pool":"native_dev600",
    "query_packing":"beb0_pack_query_five101_native512","profile":"fit_train_only_plus_synthetic_pool",
    "profile_repeats":3,"forecast_factor":1.5,"reserve_seconds":300,"child_seconds":900,"outer_seconds":1500,
    "future_use":"original_public_tree_recipe_replace_only_large_slot10_weight2","future_accept_strictly_greater_than":1502,
    "public_parent_hits10":1500,"lambda_tree_used":False,"future_rrf_offset":30,"future_large_weight":2.0,
    "internal_metrics_seen":True,"original_dev_candidate_metrics_seen":False,"dev_gold_read":False,
    "training":False,"test_used":False,"automatic_test":False,"automatic_public_submission":False}
ROOT=Path(__file__).resolve().parent


class Error(Exception):
    def __init__(self,code=7): self.code=code
def need(v,code=7):
    if not v: raise Error(code)
def canonical(v): return json.dumps(v,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def signature(v): return hashlib.sha256(canonical(v)).hexdigest()
def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(8<<20),b""): h.update(block)
    return h.hexdigest()
def record(path):
    p=Path(path); need(p.is_file() and not any(x.is_symlink() for x in (p,*p.parents)),3)
    return {"sha256":sha(p),"size":p.stat().st_size}
def valid_sha(v): return type(v) is str and len(v)==64 and all(c in "0123456789abcdef" for c in v)
def verify(path,digest,size=None):
    need(valid_sha(digest),2); rec=record(path); need(rec["sha256"]==digest and (size is None or rec["size"]==size)); return rec
def read(path):
    need(Path(path).stat().st_size<=8<<20,3)
    return json.loads(Path(path).read_text(encoding="utf-8-sig"),parse_constant=lambda _:need(False,6))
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
def write_json(path,value):
    with Path(path).open("xb") as f: f.write(canonical(value)+b"\n"); f.flush(); os.fsync(f.fileno())
    return sha(path)
def load_module(pair,alias):
    path=ROOT/pair[0]; verify(path,pair[1]); spec=importlib.util.spec_from_file_location(alias,path)
    m=importlib.util.module_from_spec(spec); sys.modules[alias]=m; spec.loader.exec_module(m); verify(path,pair[1]); return m
class Clock:
    def __init__(self,cap=CHILD_MAX_CAP,start=PROCESS_START):
        need(type(cap) in (float,int) and math.isfinite(cap) and 0<cap<=CHILD_MAX_CAP,2); self.cap=cap; self.start=start
    def remaining(self): return self.cap-(time.monotonic()-self.start)
    def check(self): need(self.remaining()>0,4)


def check_gate(comp,coll,frozen,decision,inputs,own):
    typed(coll,{"version":1,"kind":"catalog_large_objective_pair_collection_v1","complete":True,
        "reference":"pure30101/data304-catalog-large-objective-pair-20261130/2","watcher_sha256":WATCHER_SHA,
        "run_receipt_sha256":PAIR_RUN_SHA,"plan_sha256":PAIR_PLAN_SHA,"array_tensor_decoded":False,
        "summary":{"c_hits10":1052,"f_hits10":1079,"selected_arm":2,"selected_hits10":1079,
            "promote_internal_only":1,"f_minus_c_hits10":27}})
    need(coll["files"]["completion.json"]==inputs["completion"] and coll["files"]["models_frozen.json"]==inputs["models_frozen"]
         and coll["files"]["f_terminal.pt"]==inputs["f_terminal"])
    typed(comp,{"version":1,"kind":"catalog_large_objective_pair_complete_v1","complete":True,
        "internal_selection_biased":True,"equal_compute_claim":False,"matched_updates_and_query_trace":True,
        "dev_used":False,"test_used":False,"audit_used":False,"automatic_dev_or_test":False,
        "metrics":{"c":{"hits10":1052},"f":{"hits10":1079}},
        "selection":{"selected_arm":"f","selected_hits10":1079,"promote_internal_only":True,
            "parent_hits10":1038,"c_hits10":1052,"f_hits10":1079,"f_minus_c_hits10":27,
            "c_minus_b_hits10":14,"f_minus_b_hits10":41,"tie_order":["b","c","f"]}})
    typed(comp["identity"],{"source_sha256":PAIR_SOURCE_SHA,"core_sha256":CORE[1],"preparer_sha256":PREPARER[1],"anchors_frozen":True})
    typed(comp["identity"]["config"],{"kind":"catalog_large_objective_pair_v1","continuation_updates":250,
        "c_bank_positions":512,"f_bank_positions":50000,"both_terminals_before_internal":True,"promotion_hits10_min":1070})
    need(comp["identity"]["inputs"]["b_anchors"]==inputs["b_anchors"])
    need(comp["identity"]["inputs"]["model_proof"]["sha256"]==MODEL_PROOF_SHA)
    for key,name in (("f_terminal","f_terminal.pt"),("models_frozen","models_frozen.json"),("f_top200","f_internal_top200.npz")):
        need(comp["files"][name]==inputs[key])
    for name in ("run_identity.json","profile.json","models_frozen.json","c_terminal.pt","f_terminal.pt"):
        need(coll["files"][name]==comp["files"][name])
    typed(frozen,{"validation_used":False}); need(frozen["identity"]==comp["identity"])
    need(frozen["models"]=={mode:comp["files"][mode+"_terminal.pt"] for mode in ("c","f")})
    need(frozen["parent_b"]==comp["identity"]["inputs"]["b_terminal"])
    for mode,positions in (("c",512),("f",50000)):
        typed(comp["stats"][mode],{"applied":250,"bank_positions":positions})
    need(comp["stats"]["c"]["batch_sequence_sha256"]==comp["stats"]["f"]["batch_sequence_sha256"])
    typed(decision,{"version":1,"kind":"catalog_objective_f_dev_export_decision_v1","signed_by":"PM",
        "source_sha256":own,"helper_sha256":DEV_HELPER[1],"core_sha256":CORE[1],"preparer_sha256":PREPARER[1],
        "pair_source_sha256":PAIR_SOURCE_SHA,"pair_plan_sha256":PAIR_PLAN_SHA,"model_proof_sha256":MODEL_PROOF_SHA,
        "predeclaration_sha256":PREDECLARATION_SHA,"prepared_sha256":PREPARED_SHA,
        **{key+"_sha256":inputs[key]["sha256"] for key in ("completion","collection_receipt","models_frozen","f_terminal","f_top200","b_anchors")},
        "selected_arm":"f","internal_b_hits10":1038,"internal_c_hits10":1052,"internal_f_hits10":1079,
        "internal_threshold":1070,"internal_metrics_seen":True,"original_dev_candidate_metrics_seen":False,
        "future_use":CONFIG["future_use"],"future_accept_strictly_greater_than":1502,"public_parent_hits10":1500,
        "lambda_tree_used":False,"allow_dev_export":True,"dev_gold_read":False,"training":False,"test_used":False})


def scoring_config(own,args,assets):
    return {"kind":"catalog_objective_f_scoring_v1","version":1,"source_sha256":own,"helper_sha256":DEV_HELPER[1],
        "core_sha256":CORE[1],"preparer_sha256":PREPARER[1],"pair_source_sha256":PAIR_SOURCE_SHA,
        "pair_plan_sha256":PAIR_PLAN_SHA,"pair_completion_sha256":args.completion_sha,"prepared_sha256":args.prepared_sha,
        "model":MODEL,"revision":REVISION,"base_weights":assets.get("model.safetensors"),"arm":"f",
        "f_terminal_sha256":args.f_terminal_sha,"b_anchors_sha256":args.b_anchors_sha,
        "catalog_rows":50000,"dim":1024,"encode_batch":64,"precision":CONFIG["precision"],
        "data_parallel":True,"anchor_dtype":CONFIG["anchor_dtype"],"similarity":"cosine",
        "query_packing":CONFIG["query_packing"],"query_prefix":[23032,1024]}


def forecast(profile,hash_seconds,counts=COUNTS):
    for values in profile.values(): need(len(values)==3 and all(type(x) is float and math.isfinite(x) and x>0 for x in values),6)
    need(math.isfinite(hash_seconds) and hash_seconds>0,6)
    steady={k:max(v[-2:]) for k,v in profile.items()}
    raw=math.ceil(counts["internal"]/64)*(steady["encode64"]+steady["rank64"])
    raw+=math.ceil(counts["dev"]/64)*(steady["encode64"]+steady["score64"])+2*hash_seconds
    return 1.5*raw+300


def load_f(e,path,comp):
    payload=e.torch.load(path,map_location="cpu",weights_only=True)
    need(payload["validation_used"] is False and payload["identity"]==comp["identity"] and payload["stats"]==comp["stats"]["f"])
    adapter=payload["adapter"]
    need(type(adapter) is dict and all(type(k) is str and isinstance(v,e.torch.Tensor) and bool(e.torch.isfinite(v).all()) for k,v in adapter.items()),6)
    return adapter


def execute(args,e,core,prep,*,model_factory=None,load_fit=None,production=True,counts=COUNTS,pins=None,start=PROCESS_START):
    import numpy as np
    torch=e.torch; pins=e.PINS if pins is None else pins
    clock=Clock(args.max_seconds,start); own=sha(__file__); e.parent_mode(args)
    out=Path(args.run_dir); need(not out.exists(),4); began=time.perf_counter()
    keys=("completion","collection_receipt","models_frozen","f_terminal","f_top200","b_anchors","decision")
    records={k:verify(getattr(args,k),getattr(args,k+"_sha")) for k in keys}
    if production:
        need(args.prepared_sha==PREPARED_SHA and args.model_proof_sha==MODEL_PROOF_SHA)
        for key,pin in (("completion",COMPLETION_SHA),("collection_receipt",COLLECTION_SHA),("models_frozen",FROZEN_SHA)):
            need(records[key]["sha256"]==pin)
        for key,pin in (("f_terminal",F_TERMINAL),("f_top200",F_TOP200),("b_anchors",B_ANCHORS)):
            need(records[key]=={"sha256":pin[0],"size":pin[1]})
    comp=read(args.completion); check_gate(comp,read(args.collection_receipt),read(args.models_frozen),read(args.decision),records,own)
    if production:
        proof=core.verify_model_proof(prep,args.model_proof,args.model_proof_sha); assets=core.verify_assets(prep,args.model_dir)
        need(proof==comp["identity"]["inputs"]["model_proof"] and assets==comp["identity"]["assets"])
    else: proof=None; assets={}
    fit=load_fit() if load_fit is not None else prep.load_prepared(args.prepared_dir,args.prepared_sha,sections=("fit",))["fit"]
    anchors=e.load_anchors(args.b_anchors,counts["catalog"],counts["dim"])
    rows=np.flatnonzero(fit["internal_validation"]==1); need(len(rows)==counts["internal"])
    expected=e.load_top200(args.f_top200,rows,counts["top"])
    if production:
        need(torch.cuda.is_available() and torch.cuda.device_count()==2 and all("T4" in torch.cuda.get_device_name(i) for i in range(2)),5)
        torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(42); np.random.seed(42); torch.use_deterministic_algorithms(True)
    device=torch.device("cuda:0" if production else "cpu")
    net=(model_factory or core.load_model)(args.model_dir); adapter=load_f(e,args.f_terminal,comp); core.restore_adapter(net,adapter); net.eval()
    need(core.adapter_hash(core.adapter_state(net))==core.adapter_hash(adapter))
    norm=core.normalize_anchors(torch.as_tensor(anchors,device=device))
    hash_seconds=max(float(time.perf_counter()-began),1e-6)
    out.mkdir(parents=True)
    write_json(out/"attempt.json",{"kind":"catalog_objective_f_dev_export_attempt_v1","source_sha256":own,
        "inputs":records,"protocol":CONFIG,"dev_opened":False,"dev_gold_read":False,"training":False})
    train=np.flatnonzero(fit["internal_validation"]==0); need(len(train)>0)
    probe=np.resize(train,64)
    synthetic=np.stack([np.random.default_rng(42+i).permutation(counts["catalog"])[:counts["pool"]] for i in range(len(probe))]).astype(np.int32)
    profile={"encode64":[],"rank64":[],"score64":[]}
    def timed(fn):
        clock.check()
        if production: torch.cuda.synchronize()
        begin=time.perf_counter(); value=fn()
        if production: torch.cuda.synchronize()
        return value,float(time.perf_counter()-begin)
    for _ in range(3):
        with torch.no_grad(): q,seconds=timed(lambda:core.encode(net,fit["query_ids"][probe],fit["query_mask"][probe],device,64,clock))
        profile["encode64"].append(seconds)
        _,seconds=timed(lambda:core.rank_full(q,anchors,device,clock)); profile["rank64"].append(seconds)
        _,seconds=timed(lambda:e.score_pool(q,norm,synthetic,device,clock)); profile["score64"].append(seconds)
    estimate=forecast(profile,hash_seconds,counts); admitted=estimate<=clock.remaining()
    write_json(out/"profile.json",{"profile":profile,"estimated_seconds":estimate,"remaining_seconds":clock.remaining(),
        "admitted":admitted,"dev_opened":False,"internal_labels_used":False})
    emit(stage=1,admitted=int(admitted),estimated_seconds=estimate,remaining_seconds=clock.remaining()); need(admitted,4)
    # FULL F1600 top200 proof MUST precede every original DEV hash/open/extraction.
    with torch.no_grad(): query=core.encode(net,fit["query_ids"][rows],fit["query_mask"][rows],device,64,clock)
    actual=core.rank_full(query,anchors,device,clock)
    need(actual.dtype==np.int32 and actual.shape==expected.shape and actual.tobytes()==expected.tobytes())
    replay=write_json(out/"replay_proof.json",{"kind":"catalog_objective_f_internal_replay_v1","arm":"f","rows":len(rows),
        "top":counts["top"],"top200_bit_equal":True,"f_top200":records["f_top200"],"f_terminal":records["f_terminal"],
        "b_anchors":records["b_anchors"],"dev_opened":False})
    emit(stage=2,replay_bit_equal=1,rows=len(rows))
    parent,pool_path,archive_record=e.parent_inputs(args,out,pins)
    parent_rec=verify(parent/"multiview_prepared.json",*pins["parent_manifest"]); pm=read(parent/"multiview_prepared.json")
    need(pm["files"]["dev.npz"]=={"sha256":pins["dev_npz"][0],"size":pins["dev_npz"][1]}
         and pm["legacy_alignment"]["dev_order_sha256"]==pins["dev_order_legacy"])
    dev_rec=verify(parent/"dev.npz",*pins["dev_npz"]); pool_rec=verify(pool_path,*pins["pool"])
    with np.load(parent/"dev.npz",allow_pickle=False) as z: content,attention=z["input_ids"].copy(),z["attention_mask"].copy()
    need(content.shape==attention.shape==(counts["dev"],5,192))
    ids,masks=prep.pack_query(content,attention,[23032,1024]); prep.validate_native(ids,masks,(counts["dev"],512),[23032,1024])
    with np.load(pool_path,allow_pickle=False) as z: pool,qids=z["pool"].copy(),z["query_ids"].astype(str)
    need(pool.dtype==np.int32 and pool.shape==(counts["dev"],counts["pool"]) and ((pool>=-1)&(pool<counts["catalog"])).all())
    need(all(len(set(r[r>=0].tolist()))==int((r>=0).sum()) for r in pool))
    need(len(set(qids.tolist()))==counts["dev"] and e.legacy_signature(qids.tolist())==pins["dev_order_legacy"])
    with torch.no_grad(): queries=core.encode(net,ids,masks,device,64,clock)
    scores=e.score_pool(queries,norm,pool,device,clock)
    for key in keys: need(record(getattr(args,key))==records[key])
    need(record(parent/"multiview_prepared.json")==parent_rec and record(parent/"dev.npz")==dev_rec and record(pool_path)==pool_rec)
    if archive_record is not None: need(record(args.parent_archive)==archive_record)
    if production:
        need(core.verify_assets(prep,args.model_dir)==assets and core.verify_model_proof(prep,args.model_proof,args.model_proof_sha)==proof)
        prep.verify(Path(args.prepared_dir)/prep.MANIFEST,args.prepared_sha)
        manifest=prep.read(Path(args.prepared_dir)/prep.MANIFEST)
        rec=manifest["files"]["fit.npz"]; prep.verify(Path(args.prepared_dir)/"fit.npz",rec["sha256"],rec["size"])
    need(core.adapter_hash(core.adapter_state(net))==core.adapter_hash(adapter))
    for pair in (DEV_HELPER,CORE,PREPARER): verify(ROOT/pair[0],pair[1])
    need(sha(__file__)==own); clock.check()
    cfg=scoring_config(own,args,assets); model_sha=signature(cfg)
    with (out/"dev_scores.npz").open("xb") as f:
        np.savez(f,pool=pool,scores=scores,query_ids=qids,checkpoint_sha256=np.array(args.f_terminal_sha),
            model_sha256=np.array(model_sha),scoring_config_json=np.array(canonical(cfg).decode()),
            data_hashes_json=np.array(canonical(e.DATA_HASHES).decode())); f.flush(); os.fsync(f.fileno())
    receipt={"kind":"catalog_objective_f_dev_export_receipt_v1","version":1,"complete":True,"source_sha256":own,"split":"dev",
        "protocol":CONFIG,"model_sha256":model_sha,"scoring_config_sha256":model_sha,"checkpoint_sha256":args.f_terminal_sha,
        "file":record(out/"dev_scores.npz"),"replay_proof_sha256":replay,"inputs":records,"model_proof":proof,"assets":assets,
        "parent_inputs":{"manifest":parent_rec,"dev_npz":dev_rec,"native_pool":pool_rec,"archive":archive_record},
        "rows":counts["dev"],"pool_width":counts["pool"],"internal_metrics_seen":True,"original_dev_candidate_metrics_seen":False,
        "dev_gold_read":False,"training":False,"test_used":False,"csv_created":False,"quality_seen":False}
    result=write_json(out/"dev_receipt.json",receipt)
    emit(stage=3,complete=1,rows=counts["dev"],elapsed_seconds=time.monotonic()-clock.start); return result


def run(args):
    e=load_module(DEV_HELPER,"_objective_f_dev_helper"); core=e.load_module(CORE,"_objective_f_model_core")
    prep=core.load_preparer(ROOT/PREPARER[0],PREPARER[1]); return execute(args,e,core,prep)


def self_test():
    import numpy as np
    from types import SimpleNamespace as NS
    e=load_module(DEV_HELPER,"_objective_f_fake_helper"); core=e.load_module(CORE,"_objective_f_fake_core")
    prep=core.load_preparer(ROOT/PREPARER[0],PREPARER[1]); torch=e.torch; torch.set_num_threads(1); checks=0
    def ok(v):
        nonlocal checks
        need(v,99); checks+=1
    def reject(fn):
        try: fn()
        except (Error,e.Error,core.Error): ok(True)
        else: ok(False)
    counts={"internal":2,"dev":3,"catalog":210,"pool":12,"dim":4,"top":200}
    class Tiny(torch.nn.Module):
        def __init__(self): super().__init__(); self.weight=torch.nn.Parameter(torch.eye(4))
        def forward(self,ids,mask):
            raw=torch.stack([(ids.float()*mask).sum(1),mask.float().sum(1),(ids.float()%7*mask).sum(1),torch.ones(len(ids))],1)
            return torch.nn.functional.normalize(raw@self.weight,dim=-1)
    def factory(_): return Tiny().eval()
    rng=np.random.default_rng(42); anchor=rng.normal(size=(210,4)).astype(np.float16)
    content=np.zeros((6,5,192),np.int32); attention=np.zeros_like(content,np.uint8)
    content[:,:,:4]=np.arange(1,5); attention[:,:,:4]=1
    fq,fm=prep.pack_query(content,attention,[23032,1024]); flags=np.array([0,0,0,0,1,1],np.uint8)
    fit={"query_ids":fq,"query_mask":fm,"internal_validation":flags}; rows=np.flatnonzero(flags)
    net=factory(None); state=core.adapter_state(net)
    with torch.no_grad(): expected=core.rank_full(core.encode(net,fq[rows],fm[rows],"cpu",64),anchor,"cpu")
    with tempfile.TemporaryDirectory() as td:
        t=Path(td); parent=t/"parent"; parent.mkdir()
        np.savez(parent/"dev.npz",input_ids=content[:3],attention_mask=attention[:3],gold=np.zeros(3,np.int32))
        pool=np.tile(np.arange(12,dtype=np.int32),(3,1)); pool[0,-1]=-1; qids=np.array(["synthetic0","synthetic1","synthetic2"])
        np.savez(t/"pool.npz",pool=pool,query_ids=qids)
        pins={"dev_npz":(sha(parent/"dev.npz"),(parent/"dev.npz").stat().st_size),"pool":(sha(t/"pool.npz"),(t/"pool.npz").stat().st_size),"dev_order_legacy":e.legacy_signature(qids.tolist())}
        write_json(parent/"multiview_prepared.json",{"files":{"dev.npz":{"sha256":pins["dev_npz"][0],"size":pins["dev_npz"][1]}},"legacy_alignment":{"dev_order_sha256":pins["dev_order_legacy"]}})
        pins["parent_manifest"]=(sha(parent/"multiview_prepared.json"),(parent/"multiview_prepared.json").stat().st_size)
        np.save(t/"b.npy",anchor); np.savez(t/"top.npz",rows=rows.astype(np.int32),top200=expected)
        stats={m:{"applied":250,"bank_positions":512 if m=="c" else 50000,"batch_sequence_sha256":"a"*64} for m in ("c","f")}
        identity={"source_sha256":PAIR_SOURCE_SHA,"core_sha256":CORE[1],"preparer_sha256":PREPARER[1],"anchors_frozen":True,
            "inputs":{"b_anchors":record(t/"b.npy"),"model_proof":{"sha256":MODEL_PROOF_SHA,"size":1},"b_terminal":{"sha256":"b"*64,"size":1}},
            "config":{"kind":"catalog_large_objective_pair_v1","continuation_updates":250,"c_bank_positions":512,"f_bank_positions":50000,
                "both_terminals_before_internal":True,"promotion_hits10_min":1070}}
        torch.save({"identity":identity,"validation_used":False,"adapter":state,"stats":stats["f"]},t/"f.pt")
        comp={"version":1,"kind":"catalog_large_objective_pair_complete_v1","complete":True,"identity":identity,
            "internal_selection_biased":True,"equal_compute_claim":False,"matched_updates_and_query_trace":True,
            "dev_used":False,"test_used":False,"audit_used":False,"automatic_dev_or_test":False,
            "metrics":{"c":{"hits10":1052},"f":{"hits10":1079}},"stats":stats,
            "selection":{"selected_arm":"f","selected_hits10":1079,"promote_internal_only":True,"parent_hits10":1038,
                "c_hits10":1052,"f_hits10":1079,"f_minus_c_hits10":27,"c_minus_b_hits10":14,"f_minus_b_hits10":41,"tie_order":["b","c","f"]},
            "files":{"f_terminal.pt":record(t/"f.pt"),"f_internal_top200.npz":record(t/"top.npz"),
                "c_terminal.pt":{"sha256":"c"*64,"size":1},"profile.json":{"sha256":"d"*64,"size":1},"run_identity.json":{"sha256":"e"*64,"size":1}}}
        frozen={"identity":identity,"validation_used":False,"parent_b":identity["inputs"]["b_terminal"],
            "models":{m:comp["files"][m+"_terminal.pt"] for m in ("c","f")}}
        write_json(t/"frozen.json",frozen); comp["files"]["models_frozen.json"]=record(t/"frozen.json"); write_json(t/"comp.json",comp)
        coll={"version":1,"kind":"catalog_large_objective_pair_collection_v1","complete":True,"reference":"pure30101/data304-catalog-large-objective-pair-20261130/2",
            "watcher_sha256":WATCHER_SHA,"run_receipt_sha256":PAIR_RUN_SHA,"plan_sha256":PAIR_PLAN_SHA,"array_tensor_decoded":False,
            "summary":{"c_hits10":1052,"f_hits10":1079,"selected_arm":2,"selected_hits10":1079,"promote_internal_only":1,"f_minus_c_hits10":27},
            "files":{**comp["files"],"completion.json":record(t/"comp.json")}}
        write_json(t/"coll.json",coll)
        paths={"completion":t/"comp.json","collection_receipt":t/"coll.json","models_frozen":t/"frozen.json","f_terminal":t/"f.pt","f_top200":t/"top.npz","b_anchors":t/"b.npy"}
        recs={k:record(v) for k,v in paths.items()}
        decision={"version":1,"kind":"catalog_objective_f_dev_export_decision_v1","signed_by":"PM","source_sha256":sha(__file__),
            "helper_sha256":DEV_HELPER[1],"core_sha256":CORE[1],"preparer_sha256":PREPARER[1],"pair_source_sha256":PAIR_SOURCE_SHA,
            "pair_plan_sha256":PAIR_PLAN_SHA,"model_proof_sha256":MODEL_PROOF_SHA,"predeclaration_sha256":PREDECLARATION_SHA,"prepared_sha256":PREPARED_SHA,
            **{k+"_sha256":r["sha256"] for k,r in recs.items()},"selected_arm":"f","internal_b_hits10":1038,"internal_c_hits10":1052,
            "internal_f_hits10":1079,"internal_threshold":1070,"internal_metrics_seen":True,"original_dev_candidate_metrics_seen":False,
            "future_use":CONFIG["future_use"],"future_accept_strictly_greater_than":1502,"public_parent_hits10":1500,
            "lambda_tree_used":False,"allow_dev_export":True,"dev_gold_read":False,"training":False,"test_used":False}
        write_json(t/"decision.json",decision); paths["decision"]=t/"decision.json"
        a=NS(**paths,**{k+"_sha":sha(v) for k,v in paths.items()},prepared_sha=PREPARED_SHA,model_dir="unused",model_proof="unused",
            model_proof_sha=MODEL_PROOF_SHA,run_dir=t/"out",max_seconds=900.,parent_prepared_dir=parent,native_dev_pool=t/"pool.npz",
            parent_archive=None,parent_archive_sha=None,parent_extract_dir=None)
        check_gate(comp,coll,frozen,decision,recs,sha(__file__)); ok(True)
        reject(lambda:check_gate(comp,coll,frozen,{**decision,"internal_metrics_seen":False},recs,sha(__file__)))
        reject(lambda:check_gate(comp,coll,frozen,{**decision,"lambda_tree_used":True},recs,sha(__file__)))
        events=[]; original=np.load
        def guarded(path,*args,**kwargs):
            if Path(path)==parent/"dev.npz":
                need((Path(a.run_dir)/"replay_proof.json").exists(),99); events.append("dev_after_replay")
            return original(path,*args,**kwargs)
        np.load=guarded
        try: execute(a,e,core,prep,model_factory=factory,load_fit=lambda:fit,production=False,counts=counts,pins=pins,start=time.monotonic())
        finally: np.load=original
        ok(events==["dev_after_replay"])
        with np.load(Path(a.run_dir)/"dev_scores.npz",allow_pickle=False) as z:
            ok(set(z.files)=={"pool","scores","query_ids","checkpoint_sha256","model_sha256","scoring_config_json","data_hashes_json"})
            cfg=json.loads(str(z["scoring_config_json"])); ok("split" not in cfg and "pool" not in cfg and cfg["arm"]=="f")
            ok(str(z["checkpoint_sha256"])==a.f_terminal_sha and str(z["model_sha256"])==signature(cfg))
            ok(np.isneginf(z["scores"][pool<0]).all())
        changed=expected.copy(); changed[0,0]=(changed[0,0]+1)%210; np.savez(t/"badtop.npz",rows=rows.astype(np.int32),top200=changed)
        badcomp=json.loads(json.dumps(comp)); badcomp["files"]["f_internal_top200.npz"]=record(t/"badtop.npz")
        write_json(t/"badcomp.json",badcomp)
        badcoll=json.loads(json.dumps(coll)); badcoll["files"]["completion.json"]=record(t/"badcomp.json"); write_json(t/"badcoll.json",badcoll)
        b=NS(**vars(a)); b.completion=t/"badcomp.json"; b.completion_sha=sha(b.completion); b.collection_receipt=t/"badcoll.json"; b.collection_receipt_sha=sha(b.collection_receipt)
        b.f_top200=t/"badtop.npz"; b.f_top200_sha=sha(b.f_top200); b.run_dir=t/"badout"
        d={**decision,"completion_sha256":b.completion_sha,"collection_receipt_sha256":b.collection_receipt_sha,"f_top200_sha256":b.f_top200_sha}
        write_json(t/"baddec.json",d); b.decision=t/"baddec.json"; b.decision_sha=sha(b.decision)
        seen=[]
        def refused(path,*args,**kwargs):
            if Path(path)==parent/"dev.npz": seen.append(1); raise Error(99)
            return original(path,*args,**kwargs)
        np.load=refused
        try: reject(lambda:execute(b,e,core,prep,model_factory=factory,load_fit=lambda:fit,production=False,counts=counts,pins=pins,start=time.monotonic()))
        finally: np.load=original
        ok(not seen and not (b.run_dir/"dev_scores.npz").exists())
        ok(forecast({"encode64":[99.,1.,2.],"rank64":[99.,1.,2.],"score64":[99.,1.,2.]},1.,counts)==1.5*(4+4+2)+300)
    emit(self_test=1,checks=checks,actual_data=0,model_assets=0,network=0,gpu=0)


def main(argv=None):
    class Parser(argparse.ArgumentParser):
        def error(self,message): raise Error(2)
    try:
        p=Parser(description=__doc__); sub=p.add_subparsers(dest="command",required=True); sub.add_parser("self-test")
        r=sub.add_parser("run")
        for key in ("model-dir","model-proof","model-proof-sha","prepared-dir","prepared-sha","completion","completion-sha",
            "collection-receipt","collection-receipt-sha","models-frozen","models-frozen-sha","f-terminal","f-terminal-sha",
            "f-top200","f-top200-sha","b-anchors","b-anchors-sha","decision","decision-sha","run-dir"):
            r.add_argument("--"+key,required=True)
        for key in ("parent-prepared-dir","native-dev-pool","parent-archive","parent-archive-sha","parent-extract-dir"): r.add_argument("--"+key)
        r.add_argument("--max-seconds",type=float,default=900.)
        a=p.parse_args(argv)
        if a.command=="self-test": self_test()
        else: run(a)
        return 0
    except Exception as e:
        code=5 if type(e).__name__=="OutOfMemoryError" else getattr(e,"code",8)
        code=code if type(code) is int and 0<code<=99 else 8; emit(error=code); return code


if __name__=="__main__": raise SystemExit(main())
