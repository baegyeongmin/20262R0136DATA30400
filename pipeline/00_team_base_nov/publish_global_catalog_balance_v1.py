"""Conditional current-all20k TEST balancing; no API/model/text/label loading.
publish --parent-args J --parent-args-sha H --parent-csv CSV --parent-receipt J
 --dev-result J --dev-result-sha H --release J --release-sha H --output-dir NEW
 [--max-seconds1200]. Strict C890 parent namespace, ORIGINAL proof chain intact.
"""
from __future__ import annotations
import argparse, contextlib, hashlib, importlib.util, json, math, os, sys, tempfile, time
from pathlib import Path
from types import SimpleNamespace as NS
PROCESS_START=time.monotonic()
os.environ.update(OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",NUMEXPR_NUM_THREADS="2")
import numpy as np
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
EVALUATOR=("evaluate_global_catalog_balance_v1.py","5a36a9cde6a901644c5363107d3dee37344f42d00cf7680a35501fce0df81e1a")
PARENT=("publish_protected_all20k_test_v1.py","c890a09428d4be6e61eeb7196adb29becbcc7a1f60d22e78c600c1d1ebc22d05")
PARENT_CSV_SHA="ac80c4753df6c116cd695adbb1e14af0a2ec00683fd6b37dc9aade21f4eb831c"
PARENT_RECEIPT_SHA="48232c01dc6f005d2df8e51aec327585bb0ade2a0bd0c0524c4c546e613a6daa"
PARENT_ARGS=("root","dev_result","dev_result_sha","test_dir","test_receipt_sha","test_child_sha","decision","decision_sha",
    "published_csv","published_receipt","published_receipt_sha","train_dir","train_completion_sha","reference_receipt_sha",
    "new_export","new_test_receipt_sha","release","release_sha","authorization","authorization_sha","predeclaration","predeclaration_sha")
CSV_OFFICIAL,CSV_ALIAS,TOP_FILE="2025320605_final.csv","predictions.csv","global_catalog_balance_top10.npz"


def load_evaluator():
    if type(EVALUATOR[1]) is not str or hashlib.sha256((ROOT/EVALUATOR[0]).read_bytes()).hexdigest()!=EVALUATOR[1]: raise RuntimeError("unfrozen evaluator")
    s=importlib.util.spec_from_file_location("_global_balance_fixed_evaluator",ROOT/EVALUATOR[0]); m=importlib.util.module_from_spec(s); sys.modules[s.name]=m; s.loader.exec_module(m)
    m.record(ROOT/EVALUATOR[0],EVALUATOR[1]); return m


@contextlib.contextmanager
def scoped_callback(parent,callback):
    original=parent.publish; parent.publish=callback
    try: yield
    finally: parent.publish=original


def parent_namespace(h,a,out):
    body=h.read_checked(a.parent_args,a.parent_args_sha)
    if body.get("kind")=="global_catalog_balance_input_metadata_v1":
        h.subset(body,{"version":1,"arrays_decoded":False,"api_calls":0,"models_loaded":False,"historical_deadline_constants_overridden":False})
        h.need(not(set(body["test_historical_args"])&set(body["test_all20k_args"]))); body={**body["test_historical_args"],**body["test_all20k_args"]}
    h.need(type(body) is dict and set(PARENT_ARGS)<=set(body) and set(body)<=set(PARENT_ARGS)|{"ltr_result","ltr_result_sha","output_dir"})
    h.need(all(type(body[k]) is str and body[k] for k in PARENT_ARGS))
    body={**body,"ltr_result":body.get("ltr_result"),"ltr_result_sha":body.get("ltr_result_sha"),"output_dir":str(out)}
    h.need((body["ltr_result"] is None)==(body["ltr_result_sha"] is None))
    return NS(**body)


def capture_current(h,parent,args,csv,preserved,phase):
    """C890 checks EVERY historical source/release/input unchanged. No clock guard
    is modified. Its private publication callback returns verified RAM scores.
    """
    def capture(rt,state,load_new,ignored_output,metadata,records,rehash):
        phase(); pool,scores=load_new()  # C890 actual all20k seven-key validator.
        term=state["math_fn"]["align"](state["pool"],pool,state["math_fn"]["source_rrf"](pool,scores))
        full=rt.split_sum(state["prefix"],term,state["cont_term"])
        h.need(full.dtype==np.float32 and full.shape==(19858,600))
        top50=rt.top_k(state["math_fn"],state["pool"],full,k=rt.fr.DEPTH); top=top50[:,:10].copy()
        h.subset(preserved,{"kind":"protected_all20k_prediction_v1","version":1,"source_sha256":PARENT[1],"complete":True,
            "csv_sha256":PARENT_CSV_SHA,"eligibility":"fixed_final_refit_no_heldout_selection","train_rows":20000,"updates":625,
            "former_dev_labels_used_in_training":True,"former_audit_labels_used_in_training":True,"heldout_dev_available":False,
            "selected_by_dev":False,"tree_source":"original_tree","lambda_tree_used":False,"all_other_terms_frozen":True,
            "slot":"large","slot_index":10,"slot_weight":2.0,"offset":30,"full_recompute":True,"sum_dtype":"float32",
            "term_order":list(rt.ORDER),"weights":rt.WEIGHTS,"parent_csv_sha256":parent.b.PUBLISHED_CSV_SHA,"parent_csv_byte_parity":True})
        h.need(preserved["inputs"]==records)
        for k,v in metadata.items(): h.need(k in preserved and type(preserved[k]) is type(v) and h.canonical(preserved[k])==h.canonical(v))
        h.need(rt.fr.compare_preserved_csv(csv,state["products"],state["ids"],top50)==19858)
        h.need(rt.csv_bytes_sha(state["products"],state["ids"],top)==PARENT_CSV_SHA)
        h.need(np.array_equal(h.top10(state["pool"],full),top))
        rehash(); state["rehash_parent"](); phase()
        return {"rt":rt,"pool":state["pool"],"scores":full,"parent_top":top,"products":state["products"],"ids":state["ids"],
            "records":records,"rehash":rehash,"rehash_historical":state["rehash_parent"]}
    with scoped_callback(parent,capture): return parent.run(args)


def publish(a):
    h=load_evaluator(); h.need(h.valid_sha(h.CORE[1]),3); phase=h.Phase(a.max_seconds,start=PROCESS_START); phase(); decl=h.authority()
    h.need(decl["conditional_test"]["parent_csv_sha256"]==PARENT_CSV_SHA and decl["conditional_test"]["parent_prediction_receipt_sha256"]==PARENT_RECEIPT_SHA)
    out=h.fresh_output(a.output_dir)
    paths={"self":Path(__file__),"evaluator":ROOT/EVALUATOR[0],"core":ROOT/h.CORE[0],"parent_source":ROOT/PARENT[0],
        "predeclaration":ROOT/h.DECL[0],"authority":ROOT/h.AUTH[0],"parent_args":Path(a.parent_args),"parent_csv":Path(a.parent_csv),
        "parent_receipt":Path(a.parent_receipt),"dev_result":Path(a.dev_result),"release":Path(a.release)}
    records={k:h.record(p) for k,p in paths.items()}
    for k,digest in (("self",records["self"]["sha256"]),("evaluator",EVALUATOR[1]),("core",h.CORE[1]),("parent_source",PARENT[1]),
        ("parent_args",a.parent_args_sha),("parent_csv",PARENT_CSV_SHA),("parent_receipt",PARENT_RECEIPT_SHA),
        ("dev_result",a.dev_result_sha),("release",a.release_sha)): h.need(records[k]["sha256"]==digest)
    d=h.read(a.release); dev=h.read(a.dev_result); h.subset(dev,{"kind":"global_catalog_balance_dev_result_v1","version":1,"complete":True,
        "source_sha256":EVALUATOR[1],"core_sha256":h.CORE[1],"predeclaration_sha256":h.DECL[1],"parent_hits":1500,"incumbent_hits":1502,
        "strict_gain":True,"configurations":1,"protocol":decl["protocol"],"test_used":False,"hard_exclusion":False,"new_model_training":False})
    h.need(type(dev["candidate_hits"]) is int and 1502<dev["candidate_hits"]<=2000); h.check_certificate(dev["solver"])
    h.subset(d,{"kind":"global_catalog_balance_test_release_v1","version":1,"signed_by":"PM","delegated_by_sha256":h.AUTH[1],
        "predeclaration_sha256":h.DECL[1],"publisher_source_sha256":records["self"]["sha256"],"evaluator_source_sha256":EVALUATOR[1],
        "core_sha256":h.CORE[1],"dev_result_sha256":a.dev_result_sha,"dev_candidate_hits":dev["candidate_hits"],"strict_gain":True,
        "parent_args_sha256":a.parent_args_sha,"parent_csv_sha256":PARENT_CSV_SHA,"parent_prediction_receipt_sha256":PARENT_RECEIPT_SHA,
        "protocol":decl["protocol"],"configurations":1,"allow_test_postprocessing":True,"test_labels_used":False,"training":False,"paid":False})
    for p in paths.values(): h.need(not(out.resolve().is_relative_to(p.resolve()) or p.resolve().is_relative_to(out.resolve())),4)
    parent=h.load(PARENT,"_exact_c890_current_parent"); args=parent_namespace(h,a,out)
    state=capture_current(h,parent,args,Path(a.parent_csv),h.read(a.parent_receipt),phase)
    def rehash():
        phase(); state["rehash"](); state["rehash_historical"]()
        for k,p in paths.items(): h.need(h.record(p)==records[k])
        phase()
    rehash(); out.mkdir(parents=True)
    parents=h.write(out/"parents_reproduced.json",{"version":1,"source_sha256":records["self"]["sha256"],"historical1493_and_a376_reproduced":True,
        "current_ac80_csv_byte_equal":True,"all19858_top10_equal":True,"lambda0_bypass_bit_equal":True,"candidate_solver_started":False,
        "current_parent_no_heldout_dev_claim":True,"parent_csv":records["parent_csv"],"parent_receipt":records["parent_receipt"],
        "pool":h.array_record(state["pool"]),"scores":h.array_record(state["scores"]),"historical_inputs":state["records"]})
    adjusted,proof=h.balanced(state["pool"],state["scores"],phase,decl,out/"solver_profile.json"); rehash(); top=h.top10(state["pool"],adjusted)
    rt=state["rt"]
    with tempfile.TemporaryDirectory(prefix=".global_balance_csv_",dir=out.parent) as td:
        tmp=Path(td); first,alias=tmp/CSV_OFFICIAL,tmp/CSV_ALIAS
        rt.write_csv(first,state["products"],state["ids"],top); rt.copy_fsync(first,alias)
        h.need(rt.validate_csv(first,state["products"],state["ids"],top)==19858)
        h.need(rt.validate_csv(alias,state["products"],state["ids"],top)==19858 and h.record(first)==h.record(alias))
        with (tmp/TOP_FILE).open("xb") as f: np.savez_compressed(f,parent=state["parent_top"],balanced=top); f.flush(); os.fsync(f.fileno())
        files={n:h.record(tmp/n) for n in (CSV_OFFICIAL,CSV_ALIAS,TOP_FILE)}; files["solver_profile.json"]=h.record(out/"solver_profile.json"); rehash()
        receipt={"kind":"global_catalog_balance_prediction_v1","version":1,"complete":True,"source_sha256":records["self"]["sha256"],
            "evaluator_source_sha256":EVALUATOR[1],"core_sha256":h.CORE[1],"predeclaration_sha256":h.DECL[1],"release_sha256":a.release_sha,
            "dev_result_sha256":a.dev_result_sha,"selection_biased_dev":True,"validation_parent_hits":1500,"dev_candidate_hits":dev["candidate_hits"],
            "test_parent_kind":"all20k_final_refit_no_heldout_dev","parent_public_score":.77036,"parent_csv_sha256":PARENT_CSV_SHA,
            "parent_prediction_receipt_sha256":PARENT_RECEIPT_SHA,"parent_csv_byte_parity":True,"previous_best_preserved":True,
            "protocol":decl["protocol"],"solver":proof,"parents_reproduced":parents,"rows":19858,"items_per_row":10,
            "csv_sha256":files[CSV_OFFICIAL]["sha256"],"files":files,"inputs":{**state["records"],**records},
            "diff_summary":rt.diff_summary(state["parent_top"],top),"new_model_training":False,"new_text_processing":False,"test_labels_used":False,
            "hard_exclusion":False,"hard_uniqueness":False,"public_submission":False,"kaggle_score_claim":False}
        h.write(tmp/"prediction_receipt.json",receipt); rehash()
        for n in (CSV_OFFICIAL,CSV_ALIAS,TOP_FILE,"prediction_receipt.json"): os.replace(tmp/n,out/n)
    return {"published":1,"rows":19858,"csv_sha256":files[CSV_OFFICIAL]["sha256"],"receipt_sha256":h.record(out/"prediction_receipt.json")["sha256"]}


def self_test():
    import ast
    h=load_evaluator()
    n=0
    def ok(v):
        nonlocal n
        h.need(v,99); n+=1
    def reject(fn):
        try: fn()
        except BaseException: ok(True)
        else: ok(False)
    class Fake: publish=object()
    p=Fake(); original=p.publish
    try:
        with scoped_callback(p,lambda:None):
            if p.publish is original: raise AssertionError()
            raise KeyboardInterrupt()
    except KeyboardInterrupt: pass
    if p.publish is not original: raise AssertionError()
    n+=1
    with tempfile.TemporaryDirectory(prefix="global_pub_fake_",dir=ROOT/"output") as td:
        root=Path(td); args={k:"fabricated" for k in PARENT_ARGS}; path=root/"metadata.json"
        historical={k:v for k,v in args.items() if k in ("root","dev_result","dev_result_sha","test_dir","test_receipt_sha","test_child_sha","decision","decision_sha")}
        h.write(path,{"kind":"global_catalog_balance_input_metadata_v1","version":1,"arrays_decoded":False,"api_calls":0,"models_loaded":False,
            "historical_deadline_constants_overridden":False,"test_historical_args":historical,"test_all20k_args":{k:v for k,v in args.items() if k not in historical}})
        a=NS(parent_args=str(path),parent_args_sha=h.record(path)["sha256"]); out=root/"out"
        loaded=parent_namespace(h,a,out); ok(loaded.output_dir==str(out) and loaded.ltr_result is None and loaded.root=="fabricated")
        reject(lambda:parent_namespace(h,NS(parent_args=str(path),parent_args_sha="0"*64),out))
        # Full production row/width ABI, broadcast synthetic arrays: <few MiB,
        # no actual inputs. Replay succeeds before any solver can be called.
        pool=np.broadcast_to(np.arange(600,dtype=np.int32),(19858,600)); values=np.broadcast_to(np.zeros(600,np.float32),pool.shape)
        top=np.broadcast_to(np.arange(10,dtype=np.int32),(19858,10)); top50=np.broadcast_to(np.arange(50,dtype=np.int32),(19858,50)); trace=[]; fail_csv=[False]
        rt=NS(ORDER=("large",),WEIGHTS={"large":2.},split_sum=lambda *a:values,top_k=lambda *a,**kw:top50 if kw.get("k")==50 else top,
            fr=NS(DEPTH=50,compare_preserved_csv=lambda *a:0 if fail_csv[0] or a[-1].shape!=(19858,50) else trace.append("ac80_top10") or 19858),
            csv_bytes_sha=lambda *a:trace.append("ac80_bytes") or PARENT_CSV_SHA)
        state={"pool":pool,"prefix":None,"cont_term":None,"parent_top10":top,"products":None,"ids":None,
            "math_fn":{"source_rrf":lambda *a:None,"align":lambda *a:None},"rehash_parent":lambda:trace.append("rehash_historical")}
        records={"fixture":{"sha256":"1"*64,"size":9}}; metadata={"fixture":True}
        old=object(); parent=NS(publish=old,b=NS(PUBLISHED_CSV_SHA="a376"))
        def run(args):
            trace.append("historical1493_a376")
            return parent.publish(rt,state,lambda:trace.append("all20k_decode") or (pool,values),None,metadata,records,lambda:trace.append("rehash_current"))
        parent.run=run
        receipt={"kind":"protected_all20k_prediction_v1","version":1,"source_sha256":PARENT[1],"complete":True,"csv_sha256":PARENT_CSV_SHA,
            "eligibility":"fixed_final_refit_no_heldout_selection","train_rows":20000,"updates":625,"former_dev_labels_used_in_training":True,
            "former_audit_labels_used_in_training":True,"heldout_dev_available":False,"selected_by_dev":False,"tree_source":"original_tree",
            "lambda_tree_used":False,"all_other_terms_frozen":True,"slot":"large","slot_index":10,"slot_weight":2.0,"offset":30,"full_recompute":True,
            "sum_dtype":"float32","term_order":["large"],"weights":{"large":2.},"parent_csv_sha256":"a376","parent_csv_byte_parity":True,
            "inputs":records,**metadata}
        result=capture_current(h,parent,NS(),root/"fake.csv",receipt,lambda:None)
        ok(result["scores"] is values and parent.publish is old)
        ok(trace.index("historical1493_a376")<trace.index("all20k_decode")<trace.index("ac80_top10")<trace.index("ac80_bytes"))
        fail_csv[0]=True; trace.clear(); reject(lambda:capture_current(h,parent,NS(),root/"fake.csv",receipt,lambda:None))
        ok(parent.publish is old and "ac80_bytes" not in trace)
        trace.clear(); reject(lambda:capture_current(h,parent,NS(),root/"fake.csv",receipt,lambda:(_ for _ in ()).throw(h.Error(4))))
        ok(parent.publish is old and "all20k_decode" not in trace)
        # Exact frozen7629 comparator function, tiny fabricated row count only.
        import csv
        comparator=ROOT/"replay_incumbent_test_v1.py"; h.record(comparator,"7629c54a668252736c43cdc79c08a492be54ed08fc1a07e521bb7dc75761aa44")
        node=next(x for x in ast.parse(comparator.read_text(encoding="utf-8-sig")).body if isinstance(x,ast.FunctionDef) and x.name=="compare_preserved_csv")
        ns={"np":np,"Path":Path,"csv":csv,"need":h.need,"ROWS":2,"DEPTH":50}; exec(compile(ast.Module(body=[node],type_ignores=[]),"actual_7629_comparator","exec"),ns)
        products=np.array(["fabricated-item-"+str(i) for i in range(50)]); ids=np.array(["fabricated-q0","fabricated-q1"])
        small=np.tile(np.arange(50,dtype=np.int32),(2,1)); path=root/"shape.csv"
        with path.open("w",encoding="utf-8",newline="") as f:
            writer=csv.writer(f); writer.writerow(["query_id"]+["item_id_"+str(i) for i in range(1,11)])
            for i in range(2): writer.writerow([ids[i],*products[small[i,:10]].tolist()])
        ok(ns["compare_preserved_csv"](path,products,ids,small)==2)
        reject(lambda:ns["compare_preserved_csv"](path,products,ids,small[:,:10]))
    tree=ast.parse(Path(__file__).read_text(encoding="utf-8-sig")); fn=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=="publish")
    node=next(x for x in fn.body if isinstance(x,ast.FunctionDef) and x.name=="rehash"); late=[False]
    def phase(): h.need(not late[0],4)
    ns={"phase":phase,"state":{"rehash":lambda:late.__setitem__(0,True),"rehash_historical":lambda:None},"paths":{},"records":{},"h":h}
    exec(compile(ast.Module(body=[node],type_ignores=[]),"actual_publisher_late_hash_guard","exec"),ns); reject(ns["rehash"])
    return {"checks":n,"api_calls":0,"actual_data_reads":0}
def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="command",required=True); sub.add_parser("self-test"); e=sub.add_parser("publish")
    for k in ("parent-args","parent-args-sha","parent-csv","parent-receipt","dev-result","dev-result-sha","release","release-sha","output-dir"): e.add_argument("--"+k,required=True)
    e.add_argument("--max-seconds",type=float,default=1200.)
    try:
        a=p.parse_args(); r=self_test() if a.command=="self-test" else publish(a); print(json.dumps(r,sort_keys=True,allow_nan=False)); return 0
    except BaseException as e:
        code=getattr(e,"code",7); code=code if type(code) is int and 0<code<=99 else 7; print(json.dumps({"error_code":code})); return code
if __name__=="__main__": raise SystemExit(main())
