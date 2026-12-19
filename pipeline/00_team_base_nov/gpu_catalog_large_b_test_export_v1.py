"""Explicit-user-override Large catalog-B TEST inference; no training/labels.

run --training-completion J --training-completion-sha H --b-terminal PT
 --b-terminal-sha H --b-anchors NPY --b-anchors-sha H --dev-run-dir DEV2
 --dev-receipt-sha H --private-inputs HISTORICAL --model-dir LOCAL
 --model-proof J --model-proof-sha H --decision J --decision-sha H
 --authorization J --authorization-sha H --run-dir NEW --max-seconds 6600
The rejected DEV result is not relabeled accepted. Same seven-key model config
as358 DEV; TEST source/override live in receipt. No CSV/submission in this child.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, math, os, sys, tempfile, time
from pathlib import Path
PROCESS_START=time.monotonic()
os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
sys.dont_write_bytecode=True
if __name__=="__main__" and sys.argv[1:]==["self-test"]: os.environ["CUDA_VISIBLE_DEVICES"]=""
import numpy as np

DEV_EXPORTER=("gpu_catalog_large_b_dev_export_v1.py","358099e97cf2a5506a59512335ae09c35d0296ce012239f4486855322a3c2f0a")
CORE=("gpu_catalog_identity_large_pilot_v1.py","b1873c163f53d454c0d08d47d3019669116652e8de43e3a4e6f8030fc81994df")
PREPARER=("catalog_identity_prepare_v1.py","beb0bde4b37774197ff272a9ed11a343bccb34187a93e742b16d50f8f3b7cd2c")
MODEL_PROOF_SHA="218447068fce7e764fe7af1504cafcd1bda5c412076a434aaec465af61579858"
PREPARED_SHA="ed2d964223ffd886af405ef22ce937891ae262f437569eed94f07c42048acbe2"
AUTHORIZATION_SHA="14d048cb9163c191882cdab2d190515f043e612773cd2b5e44dd9ce3264fa0c0"
INPUT_MANIFEST_SHA="56d7ba8bad7f88a61b785dc4349f5d6cd487d26a7147c750f47eba698ace3d65"
TEST_ORDER_SHA="4928c4b1b8f612ed5adbe796791225faf82cbc9f4b5caa599c40274ae0bfe437"
TEST_POOL_SHA="074d226a64094f788853b7f9f7bba9b69404264cd2012b09475ab9baf4ff92b1"
CHILD_MAX_CAP,OUTER_CAP=6600,7200
NDEV,NTEST,WIDTH,DIM,CATALOG,LENGTH,BATCH,SHARD=2000,19858,600,1024,50000,512,64,256
TOL=1e-4
PREFIX=[23032,1024]
SCHEMA={"pool","scores","query_ids","checkpoint_sha256","model_sha256","scoring_config_json","data_hashes_json"}
CONFIG={"kind":"catalog_large_b_test_export_v1","version":1,"dev_export_source_sha256":DEV_EXPORTER[1],
    "core_sha256":CORE[1],"preparer_sha256":PREPARER[1],"model_proof_sha256":MODEL_PROOF_SHA,
    "prepared_sha256":PREPARED_SHA,"arm":"b","query_updates":250,"internal_net_hits10":60,
    "encode_batch":64,"score_chunk":64,"shard_rows":256,"gpu_count":2,"data_parallel":True,
    "precision":"fp16_autocast_fp32_pool_loss","dev_score_tolerance":0.0001,
    "dev_rows":2000,"test_rows":19858,"pool_width":600,"forecast_factor":1.5,"reserve_seconds":900,
    "child_seconds":6600,"outer_seconds":7200,"user_override":True,"original_dev_rejected":True,
    "base_public":0.77016,"base_dev":1500,"candidate_dev":1490,"slot":"large","index":10,"weight":2.0,
    "offset":30,"fixed_other_weights":True,"no_lambda":True,"training":False,"test_labels_used":False}
ROOT=Path(__file__).resolve().parent


class Error(Exception):
    def __init__(self,code=7): self.code=code
def need(v,code=7):
    if not v: raise Error(code)
def canonical(v): return json.dumps(v,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def signature(v): return hashlib.sha256(canonical(v)).hexdigest()
def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(8<<20),b""): h.update(b)
    return h.hexdigest()
def record(p):
    p=Path(p); need(p.is_file() and not any(x.is_symlink() for x in (p,*p.parents)),3)
    return {"sha256":sha(p),"size":p.stat().st_size}
def valid_sha(v): return type(v) is str and len(v)==64 and all(c in "0123456789abcdef" for c in v)
def verify(p,h,size=None):
    need(valid_sha(h),2); r=record(p); need(r["sha256"]==h and (size is None or r["size"]==size)); return r
def read(p):
    need(Path(p).stat().st_size<=8<<20,3)
    return json.loads(Path(p).read_text(encoding="utf-8-sig"),parse_constant=lambda x:need(False,6))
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
    return sha(path)
def write_npz(path,**arrays):
    p=Path(path); temp=p.with_name(p.name+".partial"); need(not p.exists() and not temp.exists(),4)
    with temp.open("xb") as f: np.savez(f,**arrays); f.flush(); os.fsync(f.fileno())
    os.replace(temp,p); return record(p)
def load_module(pair,alias):
    path=ROOT/pair[0]; verify(path,pair[1])
    spec=importlib.util.spec_from_file_location(alias,path); mod=importlib.util.module_from_spec(spec)
    sys.modules[alias]=mod; spec.loader.exec_module(mod); verify(path,pair[1]); return mod
class Clock:
    def __init__(self,cap=CHILD_MAX_CAP,start=PROCESS_START): self.cap=cap; self.start=start
    def remaining(self): return self.cap-(time.monotonic()-self.start)
    def check(self): need(self.remaining()>0,4)


def check_override(dec,inputs,own):
    subset(dec,{"version":1,"kind":"catalog_large_b_test_user_override_v1","signed_by":"PM","user_override":True,
        "base_public":0.77016,"base_dev":1500,"candidate_dev":1490,"candidate_dev_rejected":True,
        "slot":"large","index":10,"weight":2.0,"offset":30,"fixed_other_weights":True,"no_lambda":True,
        "source_sha256":own,"dev_export_source_sha256":DEV_EXPORTER[1],"core_sha256":CORE[1],"preparer_sha256":PREPARER[1],
        "model_proof_sha256":MODEL_PROOF_SHA,"user_authorization_sha256":AUTHORIZATION_SHA,
        "training_completion_sha256":inputs["training_completion"]["sha256"],
        "b_terminal_sha256":inputs["b_terminal"]["sha256"],"b_anchors_sha256":inputs["b_anchors"]["sha256"],
        "dev_receipt_sha256":inputs["dev_receipt"]["sha256"],"dev_scores_sha256":inputs["dev_scores"]["sha256"],
        "allow_test_inference":True,"allow_submission":True,"test_labels_used":False,"training":False})


def check_provenance(comp,receipt,replay,inputs,e):
    subset(comp,{"version":1,"kind":"catalog_identity_large_paired_complete_v1","complete":True,
        "promote_internal_only":True,"dev_used":False,"test_used":False,"audit_used":False,
        "arms":{"a":{"catalog_updates":0,"query_updates":250},"b":{"catalog_updates":782,"query_updates":250}}})
    subset(comp["identity"],{"source_sha256":CORE[1],"preparer_sha256":PREPARER[1],"prepared_sha256":PREPARED_SHA})
    need(comp["identity"]["model_proof_record"]["sha256"]==MODEL_PROOF_SHA)
    a,b=(comp["metrics"][arm]["hits10"] for arm in ("a","b"))
    need(type(a) is int and type(b) is int and b-a==60)
    need(comp["files"]["b_terminal.pt"]==inputs["b_terminal"] and comp["files"]["b_anchors.npy"]==inputs["b_anchors"])
    subset(receipt,{"version":1,"kind":"catalog_large_b_dev_export_receipt_v1","source_sha256":DEV_EXPORTER[1],
        "protocol":e.CONFIG,"complete":True,"training":False,"dev_gold_read":False,"quality_seen":False,
        "csv_created":False,"test_used":False,"rows":2000,"pool_width":600,
        "checkpoint_sha256":inputs["b_terminal"]["sha256"],"completion_sha256":inputs["training_completion"]["sha256"]})
    need(receipt["file"]==inputs["dev_scores"] and receipt["replay_proof_sha256"]==inputs["replay_proof"]["sha256"])
    for key in ("b_terminal","b_anchors"): need(receipt["inputs"][key]==inputs[key])
    need(receipt["inputs"]["completion"]==inputs["training_completion"])
    need(receipt["model_proof"]==comp["identity"]["model_proof_record"])
    need(receipt["inputs"]["native_dev_pool"]=={"sha256":e.PINS["pool"][0],"size":e.PINS["pool"][1]})
    subset(replay,{"kind":"catalog_large_internal_replay_v1","rows":1600,"top":200,"export_arm":"b","dev_opened":False})
    for arm in ("a","b"):
        subset(replay["arms"][arm],{"top200_bit_equal":True,
            "top200_sha256":comp["files"][arm+"_internal_top200.npz"]["sha256"]})


def legacy_signature(v): return hashlib.sha256(json.dumps(v,sort_keys=True).encode()).hexdigest()
def legacy_pool_hash(pool):
    h=hashlib.sha256(); h.update(b"[")
    for i,row in enumerate(pool):
        if i: h.update(b", ")
        h.update(json.dumps(row.tolist(),sort_keys=True).encode())
    h.update(b"]"); return h.hexdigest()


def load_dev_reference(path,e,args,assets,inputs):
    with np.load(path,allow_pickle=False) as z:
        need(set(z.files)==SCHEMA)
        ref={k:z[k].copy() for k in z.files}
    cfg_raw=str(ref["scoring_config_json"]); cfg=json.loads(cfg_raw)
    expected=e.scoring_config(DEV_EXPORTER[1],args,assets,inputs["b_terminal"]["sha256"],inputs["b_anchors"]["sha256"])
    need(cfg_raw==canonical(expected).decode() and canonical(cfg)==canonical(expected))
    need(str(ref["checkpoint_sha256"])==inputs["b_terminal"]["sha256"] and str(ref["model_sha256"])==signature(cfg))
    need(str(ref["data_hashes_json"])==canonical(e.DATA_HASHES).decode())
    pool,scores,qids=ref["pool"],ref["scores"],ref["query_ids"].astype(str)
    validate_pool(pool,NDEV,WIDTH,CATALOG); need(scores.dtype==np.float32 and scores.shape==pool.shape)
    need(np.isfinite(scores[pool>=0]).all() and np.isneginf(scores[pool<0]).all(),6)
    need(len(set(qids.tolist()))==NDEV and legacy_signature(qids.tolist())==e.PINS["dev_order_legacy"])
    return ref


def validate_pool(pool,rows,width,catalog):
    need(pool.dtype==np.int32 and pool.shape==(rows,width) and ((pool>=-1)&(pool<catalog)).all())
    need(all(len(np.unique(r[r>=0]))==int((r>=0).sum()) for r in pool))


def dev_parity(actual,reference,pool,rows=NDEV):
    need(actual.shape==reference.shape==pool.shape and len(pool)==rows)
    valid=pool>=0
    need(np.isfinite(actual[valid]).all() and np.isfinite(reference[valid]).all()
         and np.isneginf(actual[~valid]).all() and np.isneginf(reference[~valid]).all(),6)
    error=float(np.max(np.abs(actual[valid].astype(np.float64)-reference[valid].astype(np.float64))))
    need(math.isfinite(error) and error<=TOL,6)
    return {"rows":rows,"max_abs_score":error,"tolerance":TOL,"all_rows_verified":True,"test_opened":False,
        "embedding_reference_available":False}


def after_parity(proof,load_test,rows=NDEV):
    subset(proof,{"rows":rows,"tolerance":TOL,"all_rows_verified":True,"test_opened":False})
    need(type(proof["max_abs_score"]) is float and math.isfinite(proof["max_abs_score"]) and proof["max_abs_score"]<=TOL,6)
    return load_test()


def load_test(root,manifest,prep):
    # Called ONLY after the durable all-2000 DEV parity proof.
    with np.load(root/"order.npz",allow_pickle=False) as z: qids=z["test_ids"].astype(str)
    need(qids.shape==(NTEST,) and len(set(qids.tolist()))==NTEST and legacy_signature(qids.tolist())==TEST_ORDER_SHA)
    with np.load(root/"tokens_test.npz",allow_pickle=False) as z:
        need(set(z.files)=={"ids","mask","query_ids"}); ids,mask=z["ids"].copy(),z["mask"].copy()
        need(np.array_equal(z["query_ids"].astype(str),qids))
    prep.validate_native(ids,mask,(NTEST,512),PREFIX); need((mask.sum(1)<=509).all())
    with np.load(root/"pool_test.npz",allow_pickle=False) as z:
        need(set(z.files)=={"pool","query_ids"}); pool=z["pool"].copy(); need(np.array_equal(z["query_ids"].astype(str),qids))
    validate_pool(pool,NTEST,WIDTH,CATALOG); need(legacy_pool_hash(pool)==TEST_POOL_SHA)
    return ids,mask,pool,qids


def forecast(profile,hash_seconds,io_seconds,remaining,dev=NDEV,test=NTEST):
    need(all(len(v)==3 and all(type(x) is float and math.isfinite(x) and x>0 for x in v) for v in profile.values()),6)
    encode=max(profile["encode64"][-2:]); score=max(profile["score64"][-2:])
    cold=profile["encode64"][0]+profile["score64"][0]
    chunks=math.ceil(dev/64)+math.ceil(test/64)
    estimate=1.5*(cold+chunks*(encode+score)+2*hash_seconds+2*math.ceil(test/SHARD)*io_seconds)+900
    return {"estimated_seconds":estimate,"remaining_seconds":remaining,"admitted":estimate<=remaining,
        "test_rows":test,"test_pool_width":600,"test_decoded":False}


def run_shards(encode,score,ids,mask,pool,out,identity,clock):
    folder=Path(out)/"shards"; folder.mkdir(); records=[]
    for number,start in enumerate(range(0,len(ids),SHARD)):
        clock.check(); end=min(start+SHARD,len(ids)); values=score(encode(ids[start:end],mask[start:end]),pool[start:end])
        need(values.dtype==np.float32 and values.shape==pool[start:end].shape,6)
        need(np.isfinite(values[pool[start:end]>=0]).all() and np.isneginf(values[pool[start:end]<0]).all(),6)
        path=folder/("scores_%03d.npz"%number); rec=write_npz(path,scores=values)
        proof={"identity_sha256":identity,"rows":[start,end],"file":rec}
        write_json(path.with_suffix(".json"),proof); records.append(proof)
        emit(stage=3,shards=number+1,rows=end,elapsed_seconds=time.monotonic()-clock.start)
    scores=np.empty(pool.shape,np.float32)
    for number,rec in enumerate(records):
        path=folder/("scores_%03d.npz"%number); need(record(path)==rec["file"])
        with np.load(path,allow_pickle=False) as z: need(set(z.files)=={"scores"}); values=z["scores"]
        start,end=rec["rows"]; need(values.shape==(end-start,pool.shape[1]) and values.dtype==np.float32)
        scores[start:end]=values
    return scores,records


def run(args):
    clock=Clock(); need(args.max_seconds==CHILD_MAX_CAP,4); own=sha(__file__)
    need(args.authorization_sha==AUTHORIZATION_SHA and args.model_proof_sha==MODEL_PROOF_SHA)
    e=load_module(DEV_EXPORTER,"_catalog_large_dev_source"); core=e.load_module(CORE,"_catalog_large_test_core")
    prep=core.load_preparer(ROOT/PREPARER[0],PREPARER[1]); torch=e.torch
    out=Path(args.run_dir); need(not out.exists(),4)
    paths={"training_completion":Path(args.training_completion),"b_terminal":Path(args.b_terminal),"b_anchors":Path(args.b_anchors),
        "dev_receipt":Path(args.dev_run_dir)/"dev_receipt.json","dev_scores":Path(args.dev_run_dir)/"dev_scores.npz",
        "replay_proof":Path(args.dev_run_dir)/"replay_proof.json","decision":Path(args.decision),"authorization":Path(args.authorization)}
    start=time.perf_counter()
    inputs={k:verify(paths[k],getattr(args,k+"_sha")) for k in ("training_completion","b_terminal","b_anchors","dev_receipt","decision","authorization")}
    receipt=read(paths["dev_receipt"])
    inputs["dev_scores"]=verify(paths["dev_scores"],receipt["file"]["sha256"],receipt["file"]["size"])
    inputs["replay_proof"]=verify(paths["replay_proof"],receipt["replay_proof_sha256"])
    check_override(read(args.decision),inputs,own)
    comp=read(args.training_completion); check_provenance(comp,receipt,read(paths["replay_proof"]),inputs,e)
    proof=core.verify_model_proof(prep,args.model_proof,args.model_proof_sha); assets=core.verify_assets(prep,args.model_dir)
    need(proof==comp["identity"]["model_proof_record"] and assets==comp["identity"]["model_records"])
    root=Path(args.private_inputs); inputs["input_manifest"]=verify(root/"input_manifest.json",INPUT_MANIFEST_SHA)
    manifest=read(root/"input_manifest.json")
    need(manifest["audit_included"] is False and manifest["provided_data_only"] is True and manifest["data_hashes"]==e.DATA_HASHES)
    historical=("tokens_dev.npz","tokens_test.npz","pool_dev.npz","pool_test.npz","order.npz")
    for name in historical: inputs[name]=verify(root/name,manifest["files"][name]["sha256"],manifest["files"][name]["size"])
    need(inputs["pool_dev.npz"]=={"sha256":e.PINS["pool"][0],"size":e.PINS["pool"][1]})
    args.prepared_sha=PREPARED_SHA
    ref=load_dev_reference(paths["dev_scores"],e,args,assets,inputs)
    need(receipt["model_sha256"]==str(ref["model_sha256"]) and receipt["scoring_config_sha256"]==str(ref["model_sha256"]))
    with np.load(root/"pool_dev.npz",allow_pickle=False) as z:
        need(set(z.files)=={"pool","query_ids"} and np.array_equal(z["pool"],ref["pool"])
             and np.array_equal(z["query_ids"].astype(str),ref["query_ids"].astype(str)))
    with np.load(root/"tokens_dev.npz",allow_pickle=False) as z:
        need(set(z.files)=={"ids","mask","query_ids"}); dev_ids,dev_mask=z["ids"].copy(),z["mask"].copy()
        need(np.array_equal(z["query_ids"].astype(str),ref["query_ids"].astype(str)))
    prep.validate_native(dev_ids,dev_mask,(NDEV,512),PREFIX); need((dev_mask.sum(1)<=509).all())
    need(torch.cuda.is_available() and torch.cuda.device_count()==2 and all("T4" in torch.cuda.get_device_name(i) for i in range(2)),5)
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False; torch.use_deterministic_algorithms(True)
    net=core.load_model(args.model_dir); adapter=e.load_terminal(args.b_terminal,comp); core.restore_adapter(net,adapter); net.eval()
    need(core.adapter_hash(core.adapter_state(net))==core.adapter_hash(adapter))
    anchor=e.load_anchors(args.b_anchors,CATALOG,DIM); device=torch.device("cuda:0")
    norm=core.normalize_anchors(torch.as_tensor(anchor,device=device)); del anchor
    def encode(ids,mask):
        with torch.no_grad(): return core.encode(net,ids,mask,device,BATCH,clock)
    def score(q,pool): return e.score_pool(q,norm,pool,device,clock)
    hash_seconds=float(time.perf_counter()-start); out.mkdir(parents=True)
    identity={"source_sha256":own,"sources":dict((x[0],x[1]) for x in (DEV_EXPORTER,CORE,PREPARER)),"protocol":CONFIG,
        "inputs":inputs,"model_proof":proof,"assets":assets,"model_sha256":str(ref["model_sha256"]),
        "checkpoint_sha256":inputs["b_terminal"]["sha256"],"user_override":True,"original_dev_rejected":True,
        "base_dev_hits":1500,"candidate_dev_hits":1490,"internal_net_hits10":60,"gpu_count":2}
    write_json(out/"identity.json",identity); identity_sha=signature(identity)
    prof={"encode64":[],"score64":[]}
    for _ in range(3):
        clock.check(); torch.cuda.synchronize(); begin=time.perf_counter(); q=encode(dev_ids[:64],dev_mask[:64]); torch.cuda.synchronize()
        prof["encode64"].append(float(time.perf_counter()-begin))
        begin=time.perf_counter(); score(q,ref["pool"][:64]); torch.cuda.synchronize(); prof["score64"].append(float(time.perf_counter()-begin))
    temp=out/".profile_io.npz"; begin=time.perf_counter(); write_npz(temp,scores=np.zeros((SHARD,WIDTH),np.float32)); record(temp); temp.unlink()
    budget=forecast(prof,hash_seconds,float(time.perf_counter()-begin),clock.remaining())
    write_json(out/"profile.json",{"profile":prof,**budget,"identity_sha256":identity_sha})
    emit(stage=1,admitted=int(budget["admitted"]),estimated_seconds=budget["estimated_seconds"],remaining_seconds=clock.remaining())
    need(budget["admitted"],4)
    actual=score(encode(dev_ids,dev_mask),ref["pool"])
    parity=dev_parity(actual,ref["scores"],ref["pool"]); del actual
    parity_sha=write_json(out/"dev_parity.json",{**parity,"identity_sha256":identity_sha,"dev_scores":inputs["dev_scores"]})
    emit(stage=2,dev_parity_passed=1,rows=NDEV,max_abs_score=parity["max_abs_score"])
    ids,mask,pool,qids=after_parity(parity,lambda:load_test(root,manifest,prep))
    values,shards=run_shards(encode,score,ids,mask,pool,out,identity_sha,clock)
    for k,p in paths.items(): need(record(p)==inputs[k])
    for name in historical: need(record(root/name)==inputs[name])
    need(record(root/"input_manifest.json")==inputs["input_manifest"] and sha(__file__)==own)
    need(core.verify_model_proof(prep,args.model_proof,args.model_proof_sha)==proof and core.verify_assets(prep,args.model_dir)==assets)
    for pair in (DEV_EXPORTER,CORE,PREPARER): verify(ROOT/pair[0],pair[1])
    clock.check()
    result=write_npz(out/"test_pool_scores.npz",pool=pool,scores=values,query_ids=qids,
        checkpoint_sha256=ref["checkpoint_sha256"],model_sha256=ref["model_sha256"],
        scoring_config_json=ref["scoring_config_json"],data_hashes_json=ref["data_hashes_json"])
    write_json(out/"test_receipt.json",{"kind":"catalog_large_b_test_export_receipt_v1","version":1,"complete":True,
        "source_sha256":own,"split":"test","identity":identity,"identity_sha256":identity_sha,"dev_parity_sha256":parity_sha,
        "model_sha256":str(ref["model_sha256"]),"checkpoint_sha256":str(ref["checkpoint_sha256"]),"file":result,
        "scoring_config_sha256":str(ref["model_sha256"]),"override_sha256":inputs["decision"]["sha256"],
        "completion_sha256":inputs["training_completion"]["sha256"],"dev_export_receipt_sha256":inputs["dev_receipt"]["sha256"],
        "rows":NTEST,"pool_width":WIDTH,"shards":shards,"scoring_config_byte_identical_to_dev":True,
        "training":False,"test_labels_used":False,"csv_created":False,"public_submission":False,
        "elapsed_seconds":time.monotonic()-clock.start})
    emit(stage=4,complete=1,rows=NTEST,elapsed_seconds=time.monotonic()-clock.start)


def self_test():
    from types import SimpleNamespace as NS
    checks=0
    def ok(v):
        nonlocal checks
        need(v,99); checks+=1
    def reject(fn):
        try: fn()
        except Error: ok(True)
        else: ok(False)
    fake={k:{"sha256":str(i)*64,"size":1} for i,k in enumerate(("training_completion","b_terminal","b_anchors","dev_receipt","dev_scores"),1)}
    dec={"version":1,"kind":"catalog_large_b_test_user_override_v1","signed_by":"PM","user_override":True,
        "base_public":.77016,"base_dev":1500,"candidate_dev":1490,"candidate_dev_rejected":True,"slot":"large","index":10,
        "weight":2.0,"offset":30,"fixed_other_weights":True,"no_lambda":True,"source_sha256":sha(__file__),
        "dev_export_source_sha256":DEV_EXPORTER[1],"core_sha256":CORE[1],"preparer_sha256":PREPARER[1],"model_proof_sha256":MODEL_PROOF_SHA,
        "user_authorization_sha256":AUTHORIZATION_SHA,"training_completion_sha256":fake["training_completion"]["sha256"],
        "b_terminal_sha256":fake["b_terminal"]["sha256"],"b_anchors_sha256":fake["b_anchors"]["sha256"],
        "dev_receipt_sha256":fake["dev_receipt"]["sha256"],"dev_scores_sha256":fake["dev_scores"]["sha256"],
        "allow_test_inference":True,"allow_submission":True,"test_labels_used":False,"training":False}
    check_override(dec,fake,sha(__file__)); ok(True)
    for key,value in (("user_override",False),("candidate_dev_rejected",False),("base_dev",1502),("weight",2),
                      ("no_lambda",False),("index",True),("source_sha256","0"*64),("allow_test_inference",False)):
        reject(lambda key=key,value=value:check_override({**dec,key:value},fake,sha(__file__)))
    pool=np.array([[1,2,-1],[3,4,5]],np.int32); ref=np.array([[.1,.2,-np.inf],[.3,.4,.5]],np.float32)
    parity=dev_parity(ref.copy(),ref,pool,2); ok(parity["max_abs_score"]==0.)
    bad=ref.copy(); bad[0,0]+=.001; reject(lambda:dev_parity(bad,ref,pool,2))
    called=[]; ok(after_parity(parity,lambda:called.append(1) or 9,2)==9 and called==[1])
    reject(lambda:after_parity({**parity,"max_abs_score":.01},lambda:called.append(2),2)); ok(called==[1])
    validate_pool(pool,2,3,8); ok(True); reject(lambda:validate_pool(np.array([[1,1,2]],np.int32),1,3,8))
    f={"encode64":[10.,1.,2.],"score64":[10.,1.,2.]}
    ok(forecast(f,2.,.5,6600,dev=2,test=7)["admitted"])
    ok(not forecast(f,2.,.5,1.,dev=2,test=7)["admitted"])
    with tempfile.TemporaryDirectory() as td:
        out=Path(td); ids=np.zeros((7,512),np.int32); mask=np.ones_like(ids,np.uint8); p=np.tile(np.array([0,1,-1],np.int32),(7,1))
        def score(q,p):
            a=np.zeros(p.shape,np.float32); a[p<0]=-np.inf; return a
        values,records=run_shards(lambda a,b:a,score,ids,mask,p,out,"a"*64,Clock(start=time.monotonic()))
        ok(values.shape==(7,3) and len(records)==1 and np.isneginf(values[:,2]).all())
        cfg=np.array('{"source":"dev358","split_independent":true}')
        path=out/"export.npz"; write_npz(path,pool=p,scores=values,query_ids=np.array(["x"]*7),
            checkpoint_sha256=np.array("b"*64),model_sha256=np.array("c"*64),scoring_config_json=cfg,data_hashes_json=np.array("{}"))
        with np.load(path,allow_pickle=False) as z: ok(set(z.files)==SCHEMA and str(z["scoring_config_json"])==str(cfg))
        reject(lambda:write_npz(path,pool=p))
    e=load_module(DEV_EXPORTER,"_dev_source_fake_checks"); core=e.load_module(CORE,"_test_source_core"); prep=core.load_preparer(ROOT/PREPARER[0],PREPARER[1])
    content=np.zeros((2,5,192),np.int32); attention=np.zeros_like(content,np.uint8)
    content[:,:,:150]=11; attention[:,:,:150]=1; ids,masks=prep.pack_query(content,attention,PREFIX)
    prep.validate_native(ids,masks,(2,512),PREFIX); ok((masks.sum(1)==509).all())
    torch=e.torch; q=torch.nn.functional.normalize(torch.randn(2,4),dim=-1); anchors=torch.nn.functional.normalize(torch.randn(8,4),dim=-1)
    scored=e.score_pool(q,anchors,pool,"cpu"); ok(scored.dtype==np.float32 and np.isneginf(scored[0,2]))
    direct=(q[:,None,:]*anchors[torch.as_tensor(pool.clip(0))]).sum(-1).numpy(); direct[pool<0]=-np.inf
    ok(np.allclose(scored[pool>=0],direct[pool>=0],atol=1e-7))
    emit(self_test=1,checks=checks,actual_data=0,model_assets=0,network=0,gpu=0)


def main(argv=None):
    class Parser(argparse.ArgumentParser):
        def error(self,message): raise Error(2)
    try:
        p=Parser(description=__doc__); sub=p.add_subparsers(dest="command",required=True); sub.add_parser("self-test")
        r=sub.add_parser("run")
        for key in ("training-completion","training-completion-sha","b-terminal","b-terminal-sha","b-anchors","b-anchors-sha",
            "dev-run-dir","dev-receipt-sha","private-inputs","model-dir","model-proof","model-proof-sha",
            "decision","decision-sha","authorization","authorization-sha","run-dir"):
            r.add_argument("--"+key,required=True)
        r.add_argument("--max-seconds",type=float,default=6600.)
        args=p.parse_args(argv)
        if args.command=="self-test": self_test()
        else: run(args)
        return 0
    except Exception as e:
        code=5 if type(e).__name__=="OutOfMemoryError" else getattr(e,"code",8)
        code=code if type(code) is int and 1<=code<=99 else 8; emit(error=code); return code


if __name__=="__main__": raise SystemExit(main())
