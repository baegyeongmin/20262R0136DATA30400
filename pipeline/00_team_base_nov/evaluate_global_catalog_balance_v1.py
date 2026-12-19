"""One fixed global soft-column DEV balance; source-only author, no fit/API.
evaluate --parent-args J --parent-args-sha H --decision J --decision-sha H
 --output-dir NEW [--max-seconds1200]. Parent JSON keys are DEV_ARGS below.
Core pin remains None until the independent NumPy owner freezes its real ABI.
"""
from __future__ import annotations
import argparse, contextlib, hashlib, importlib.util, json, math, os, shutil, sys, tempfile, time
from pathlib import Path
from types import SimpleNamespace as NS
PROCESS_START=time.monotonic()
os.environ.update(OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",NUMEXPR_NUM_THREADS="2")
import numpy as np
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
REPLAY=("evaluate_protected_ce_top10_compat_v1.py","8b66229534b3254813450ee3dcafc895c0bf37c70b49792cec247fc4a940d6a3")
CORE=("global_catalog_balance_v1.py","e73f79ef2cca9d763d53065df76426d7e2037ae47c77fe4881d040a286769664")
DECL=("PM_GLOBAL_CATALOG_BALANCE_PREDECLARATION_20261201.json","0f75bca8447985de78dc6d4e489a10fff5fc470b16e9a62dbb1ff73b161fc7e8")
AUTH=("output/continuous_20261201/ROOT_CODEX_CONTINUOUS_PARALLEL_DELEGATION_20261201.json","c504aa4c76fad8d63fba1185a0d692efa8b8d54f0c5e1117ba61391ad3a6ec2f")
DEV_ARGS=("root","large_run","large_completion_sha","large_decision","large_decision_sha","large_result","global_result")
MAX_SECONDS,RSS_CAP,DISK_FLOOR=1200,2<<30,8<<30
class Error(Exception):
    def __init__(self,code=7): self.code=code
def need(x,code=7):
    if not x: raise Error(code)
def canonical(v): return json.dumps(v,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def valid_sha(v): return type(v) is str and len(v)==64 and all(x in "0123456789abcdef" for x in v)
def record(p,h=None,cap=None):
    p=Path(p); need(p.is_file() and not any(q.is_symlink() for q in (p,*p.parents)),3); size=p.stat().st_size
    need(size>0 and (cap is None or size<=cap),3); digest=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(4<<20),b""): digest.update(b)
    result={"sha256":digest.hexdigest(),"size":size}; need(h is None or valid_sha(h) and result["sha256"]==h); return result
def read(p):
    record(p,cap=8<<20)
    return json.loads(Path(p).read_text(encoding="utf-8-sig"),parse_constant=lambda _:need(False,6))
def subset(v,e):
    need(type(v) is dict)
    for k,x in e.items(): need(k in v and type(v[k]) is type(x) and canonical(v[k])==canonical(x))
def write(p,v):
    with Path(p).open("xb") as f: f.write(canonical(v)+b"\n"); f.flush(); os.fsync(f.fileno())
    return record(p)
def load(pair,alias):
    need(valid_sha(pair[1]),3); record(ROOT/pair[0],pair[1]); s=importlib.util.spec_from_file_location(alias,ROOT/pair[0]); m=importlib.util.module_from_spec(s)
    sys.modules[s.name]=m; s.loader.exec_module(m); record(ROOT/pair[0],pair[1]); return m
def top10(pool,scores):
    need(pool.ndim==2 and pool.shape==scores.shape and pool.dtype==np.int32 and len(pool)>0)
    out=np.empty((len(pool),10),np.int32)
    for i in range(len(pool)):
        ix=np.flatnonzero(pool[i]>=0); need(len(ix)>=10 and np.isfinite(scores[i,ix]).all(),6)
        need(len(np.unique(pool[i,ix]))==len(ix) and (pool[i,ix]<50000).all())
        order=np.lexsort((pool[i,ix],-scores[i,ix])); out[i]=pool[i,ix[order[:10]]]
    return out
def array_record(a):
    h=hashlib.sha256(canonical({"shape":list(a.shape),"dtype":a.dtype.str}))
    for i in range(0,len(a),256): h.update(a[i:i+256].tobytes(order="C"))
    return {"sha256":h.hexdigest(),"shape":list(a.shape),"dtype":a.dtype.str}
class Phase:
    def __init__(self,seconds=MAX_SECONDS,start=PROCESS_START):
        need(type(seconds) in (int,float) and math.isfinite(seconds) and 0<seconds<=MAX_SECONDS,2)
        self.start,self.deadline=start,start+seconds
        import psutil
        self.process=psutil.Process()
    def remaining(self): return self.deadline-time.monotonic()
    def elapsed(self): return time.monotonic()-self.start
    def __call__(self):
        need(self.remaining()>0 and self.process.memory_info().rss<=RSS_CAP and shutil.disk_usage(ROOT).free>=DISK_FLOOR,4)
        need(read(ROOT/"PM_USER_HOLD_20261126.json")["active"] is False,4)
    check=__call__
def authority():
    d=read_checked(ROOT/DECL[0],DECL[1]); a=read_checked(ROOT/AUTH[0],AUTH[1])
    subset(d,{"kind":"global_catalog_balance_predeclaration_v1","version":1,"signed_by":"PM","delegated_by_sha256":AUTH[1],"new_candidate_metrics_seen_before_declaration":False})
    subset(a,{"kind":"root_codex_continuous_delegation_v2","version":2,"signed_by":"PM"})
    subset(d["resource"],{"cpu_cores":2,"rss_cap_bytes":RSS_CAP,"max_seconds_per_phase":MAX_SECONDS,"disk_floor_bytes":DISK_FLOOR,"gpu_count":0,"paid":False})
    return d
def read_checked(p,h): record(p,h); return read(p)
def fresh_output(p):
    p=Path(p).absolute(); need(not p.exists() and p.resolve().is_relative_to((ROOT/"output").resolve()) and p.resolve()!=(ROOT/"output").resolve(),4)
    need(not any(q.is_symlink() for q in (p,*p.parents)),4); return p
def balanced(pool,scores,phase,decl,profile_path):
    core=load(CORE,"_fixed_global_catalog_balance"); need(canonical(core.CONFIG)==canonical(decl["protocol"]))
    need(scores.dtype==np.float32 and pool.shape==scores.shape and pool.shape[1]==600)
    phase(); before=(array_record(pool),array_record(scores))
    prepared=scores.copy(); prepared[pool<0]=-np.inf
    # Padded entries are not edges. Preserve EVERY valid F32 score bit; only
    # normalize the legacy sum's unused padding to the solver's -inf ABI.
    need(np.array_equal(prepared[pool>=0],scores[pool>=0]))
    control=core.parent_control(pool,prepared); need(control.dtype==np.float32 and control.tobytes()==prepared.tobytes())
    del control
    def profile_hook(profile):
        phase(); write(profile_path,{"kind":"global_catalog_balance_profile_v1","version":1,"core_sha256":CORE[1],
            "predeclaration_sha256":DECL[1],"profile":profile,"quality_computed":False})
        need(profile["forecast_seconds_with_reserve"]<=phase.remaining(),4)
    adjusted,proof=core.balance(pool,prepared,check=phase,clock=phase.elapsed,profile_hook=profile_hook)
    phase(); need(adjusted.dtype==np.float64 and adjusted.shape==pool.shape and np.isfinite(adjusted[pool>=0]).all(),6)
    need(before==(array_record(pool),array_record(scores)),7)
    # Actual final proof keys are bound at the core freeze; never accept a draft.
    check_certificate(proof)
    need(proof["rows"]==len(pool) and proof["edges"]==int((pool>=0).sum()))
    return adjusted,proof
def check_certificate(proof):
    need(valid_sha(CORE[1]),3)
    subset(proof,{"admitted":1,"complete":1,"profile_iterations":3,"retained_iterations":100,"iterations":100,
        "reset_verified":1,"catalog_size":50000,"row_constant_removed":1})
    for k in ("row_sum_error","kkt_error","initial_primal","final_primal","primal_abs_term_sum","primal_tolerance","global_scale",
        "elapsed_seconds_before_retained","remaining_seconds","forecast_seconds_with_reserve","elapsed_seconds","target_mass","column_mass_max"):
        need(type(proof[k]) in (int,float) and math.isfinite(proof[k]),6)
    need(0<=proof["row_sum_error"]<=1e-10 and 0<=proof["kkt_error"]<=1e-6,6)
    tolerance=256*np.finfo(np.float64).eps*max(1.,abs(proof["initial_primal"]),abs(proof["final_primal"]),proof["primal_abs_term_sum"])
    need(proof["primal_abs_term_sum"]>=0 and proof["primal_tolerance"]==tolerance and proof["final_primal"]<=proof["initial_primal"]+tolerance,6)
    timings=proof["profile_seconds"]; need(type(timings) is list and len(timings)==3 and all(type(v) is float and math.isfinite(v) and v>0 for v in timings),6)
    need(proof["forecast_seconds_with_reserve"]==100*max(timings)*1.5+120 and proof["forecast_seconds_with_reserve"]<=proof["remaining_seconds"])
    need(proof["remaining_seconds"]==1200-proof["elapsed_seconds_before_retained"] and 0<=proof["elapsed_seconds_before_retained"]<=proof["elapsed_seconds"]<1200)
    need(proof["global_scale"]>=1e-6 and type(proof["peak_rss_bytes"]) is int and 0<=proof["peak_rss_bytes"]<=RSS_CAP)
    for k in ("rows","edges","nonempty_columns","empty_columns"): need(type(proof[k]) is int and proof[k]>=0)
    need(0<proof["rows"]<=19858 and proof["rows"]*10<=proof["edges"]<=proof["rows"]*600)
    need(proof["nonempty_columns"]>0 and proof["nonempty_columns"]+proof["empty_columns"]==50000 and proof["target_mass"]==proof["rows"]/50000.)
def parent_namespace(path,h,keys):
    body=read_checked(path,h)
    if body.get("kind")=="global_catalog_balance_input_metadata_v1":
        subset(body,{"version":1,"arrays_decoded":False,"api_calls":0,"models_loaded":False,"historical_deadline_constants_overridden":False})
        body=body["dev_args"]; need(type(body) is dict and set(keys)<=set(body),3); body={k:body[k] for k in keys}
    need(type(body) is dict and set(body)==set(keys) and all(type(v) is str and v for v in body.values()),3)
    return NS(**body)
def evaluate(a):
    need(valid_sha(CORE[1]),3); phase=Phase(a.max_seconds); phase(); decl=authority(); out=fresh_output(a.output_dir)
    own=record(__file__); parent=load(REPLAY,"_global_dev_exact_parent"); tracker=parent.ap.Inputs()
    paths={"self":Path(__file__),"predeclaration":ROOT/DECL[0],"authority":ROOT/AUTH[0],"core":ROOT/CORE[0],"parent_args":Path(a.parent_args),"decision":Path(a.decision)}
    records={k:record(p) for k,p in paths.items()}; need(records["parent_args"]["sha256"]==a.parent_args_sha and records["decision"]["sha256"]==a.decision_sha)
    d=read(a.decision); subset(d,{"kind":"global_catalog_balance_dev_decision_v1","version":1,"signed_by":"PM","delegated_by_sha256":AUTH[1],
        "predeclaration_sha256":DECL[1],"source_sha256":own["sha256"],"core_sha256":CORE[1],"parent_args_sha256":a.parent_args_sha,
        "parent_hits":1500,"incumbent_hits":1502,"configurations":1,"allow_quality_release":True,"new_candidate_metrics_seen_before_declaration":False,"test_used":False})
    args=parent_namespace(a.parent_args,a.parent_args_sha,DEV_ARGS)
    math_fns,inputs,large,native=parent.ap.load_parent(args,tracker)
    running,parent_top=parent.ap.replay_parent(math_fns,inputs,large)
    need(running.dtype==np.float32 and running.shape==(2000,600) and np.array_equal(top10(inputs["pool"],running),parent_top))
    body=read(a.parent_args)
    if body.get("kind")=="global_catalog_balance_input_metadata_v1":
        incargs=body["dev_args"]
        inc=read(tracker.add("incumbent/result",incargs["incumbent_result"],parent.sib.INCUMBENT_RESULT_SHA))
        tracker.add("incumbent/top10",incargs["incumbent_top10"],parent.sib.INCUMBENT_TOP10["sha256"])
        need(tracker.records["incumbent/top10"]==parent.sib.INCUMBENT_TOP10)
        parent.sib.check_incumbent(inc,tracker.records["incumbent/top10"],incargs["lambda_decision_sha"])
    def rehash():
        phase(); tracker.rehash()
        for k,p in paths.items(): need(record(p)==records[k])
        phase()
    rehash(); out.mkdir(parents=True)
    parents=write(out/"parents_reproduced.json",{"version":1,"source_sha256":own["sha256"],"predeclaration_sha256":DECL[1],"parent_args":records["parent_args"],
        "historical1493_bit_equal":True,"public1500_bit_equal":True,"lambda0_bypass_bit_equal":True,"candidate_solver_started":False,
        "pool":array_record(inputs["pool"]),"scores":array_record(running),"inputs":tracker.records})
    adjusted,proof=balanced(inputs["pool"],running,phase,decl,out/"solver_profile.json"); rehash()
    candidate=top10(inputs["pool"],adjusted); rehash()
    # First new quality calculation only after certified solver completion.
    gold=inputs["gold"]; before=(parent_top==gold[:,None]).any(1); after=(candidate==gold[:,None]).any(1)
    hits=int(after.sum()); wins=int((~before&after).sum()); losses=int((before&~after).sum()); need(int(before.sum())==1500 and hits-1500==wins-losses)
    with (out/"dev_top10.npz").open("xb") as f: np.savez_compressed(f,parent=parent_top,candidate=candidate); f.flush(); os.fsync(f.fileno())
    rehash(); result={"kind":"global_catalog_balance_dev_result_v1","version":1,"complete":True,"source_sha256":own["sha256"],"core_sha256":CORE[1],
        "predeclaration_sha256":DECL[1],"decision_sha256":a.decision_sha,"parent_hits":1500,"incumbent_hits":1502,"candidate_hits":hits,
        "wins_vs_public_parent":wins,"losses_vs_public_parent":losses,"strict_gain":hits>1502,"configurations":1,"protocol":decl["protocol"],
        "parents_reproduced":parents,"solver":proof,"inputs":{**records,**tracker.records},"files":{"dev_top10.npz":record(out/"dev_top10.npz"),"solver_profile.json":record(out/"solver_profile.json")},
        "selection_biased_dev":True,"test_used":False,"hard_exclusion":False,"new_model_training":False,"csv_created":False}
    write(out/"result.json",result); return {"complete":1,"parent_hits":1500,"candidate_hits":hits,"strict_gain":int(hits>1502)}
def self_test():
    import ast, copy
    n=0
    def ok(v):
        nonlocal n
        need(v,99); n+=1
    p=np.array([[12,4,8,2,11,5,7,9,0,6,1,3]],np.int32); s=np.zeros(p.shape,np.float32)
    ok(np.array_equal(top10(p,s),np.arange(10,dtype=np.int32)[None,:]))
    for perm in (np.arange(12)[::-1],np.roll(np.arange(12),4)): ok(np.array_equal(top10(p[:,perm],s[:,perm]),top10(p,s)))
    ok(array_record(s)==array_record(s.copy()))
    def reject(fn):
        try: fn()
        except Exception: ok(True)
        else: ok(False)
    core=load(CORE,"_global_wrapper_synthetic_core")
    pool=np.full((3,600),-1,np.int32); pool[:,:12]=np.arange(12,dtype=np.int32)
    scores=np.full(pool.shape,-np.inf,np.float32); scores[:,:12]=0.
    adjusted,proof=core.balance(pool,scores,clock=lambda:0.,resource_hook=lambda:{"rss_bytes":0,"disk_free_bytes":16<<30})
    check_certificate(proof); ok(True)
    ok(np.array_equal(top10(pool,adjusted),top10(pool,scores)))
    control=core.parent_control(pool,scores); ok(control.tobytes()==scores.tobytes() and not np.shares_memory(control,scores))
    for k,v in (("kkt_error",.000002),("row_sum_error",1e-9),("initial_primal",float("nan")),("reset_verified",0),("admitted",False),
        ("final_primal",proof["initial_primal"]+10),("forecast_seconds_with_reserve",1201.)):
        bad=copy.deepcopy(proof); bad[k]=v; reject(lambda bad=bad:check_certificate(bad))
    with tempfile.TemporaryDirectory(prefix="global_balance_wrapper_fake_",dir=ROOT/"output") as td:
        p=Path(td)/"args.json"; body={k:"fabricated" for k in DEV_ARGS}; write(p,body)
        ok(vars(parent_namespace(p,record(p)["sha256"],DEV_ARGS))==body)
        p2=Path(td)/"metadata.json"; write(p2,{"kind":"global_catalog_balance_input_metadata_v1","version":1,"arrays_decoded":False,
            "api_calls":0,"models_loaded":False,"historical_deadline_constants_overridden":False,"dev_args":{**body,"unused":"notopened"}})
        ok(vars(parent_namespace(p2,record(p2)["sha256"],DEV_ARGS))==body)
        reject(lambda:parent_namespace(p2,"0"*64,DEV_ARGS))
    # Execute the actual nested guard with a fake hash crossing the deadline.
    tree=ast.parse(Path(__file__).read_text(encoding="utf-8-sig")); fn=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=="evaluate")
    rehash=next(x for x in fn.body if isinstance(x,ast.FunctionDef) and x.name=="rehash"); late=[False]
    def phase(): need(not late[0],4)
    ns={"phase":phase,"tracker":NS(rehash=lambda:late.__setitem__(0,True)),"paths":{"fake":None},"records":{"fake":{}},"record":lambda p:{},"need":need}
    exec(compile(ast.Module(body=[rehash],type_ignores=[]),"actual_late_hash_guard","exec"),ns)
    reject(ns["rehash"])
    return {"checks":n,"api_calls":0,"actual_data_reads":0}
def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="command",required=True); sub.add_parser("self-test"); e=sub.add_parser("evaluate")
    for k in ("parent-args","parent-args-sha","decision","decision-sha","output-dir"): e.add_argument("--"+k,required=True)
    e.add_argument("--max-seconds",type=float,default=1200.)
    try:
        a=p.parse_args(); r=self_test() if a.command=="self-test" else evaluate(a); print(json.dumps(r,sort_keys=True,allow_nan=False)); return 0
    except BaseException as e:
        code=getattr(e,"code",7); code=code if type(code) is int and 0<code<=99 else 7; print(json.dumps({"error_code":code})); return code
if __name__=="__main__": raise SystemExit(main())
