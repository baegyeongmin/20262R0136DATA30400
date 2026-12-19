"""Durable LOCAL coordinator for already-authorized Nov20 final artifacts.

SOURCE ONLY until Root reviews and launches. No VM allocation/stopping, no NN
train restart, no new grid, no source changes. ONE guarded CPU SSH/SCP operation
at a time. Root must finish any other CPU SSH helper before starting this driver.

    python colab_final_pipeline.py self-test
    python colab_final_pipeline.py --data-dir D --pool-run P --words-run W --category-run C --once
    python colab_final_pipeline.py --data-dir D --pool-run P --words-run W --category-run C

--once is a READ-ONLY single remote probe: no job launch, transfer, local fusion.
Normal mode probes every120s (serial transfers may extend an iteration), starts
unchanged gpu_neural_rerank predict once after completed NN selection+LTR test,
mirrors sealed completed artifacts by guarded colab_scp.transfer, verifies SHA/
size before atomic local replacement, and freezes the higher dev recipe between
the existing .7035 baseline and one NN108 grid (ties choose baseline). Raw frozen
E5 only. A CPU failure incl error9 stops; absent processes get one grace poll;
no blind restarts. The lease uses an OS lock, released even after a crash.

Default paths are under final_project: state/output final_pipeline_v1; new NN
fusion gpu_runs/multi_ce200_nn_e5_pipeline_v1; baseline
gpu_runs/multi_ce200_ltr_e5_nov20_v1; final output/nov20_final/predictions.csv
and byte-identical official Kaggle filename2025320605_final.csv, both receipted.
CE200 files come ONLY from the existing swc200_score_backup mirror, verified
against BOTH its checkpoint_manifest.remote.json and mirror_state.json.

Final CSV validation uses common locally, requires19858 ordered query rows,
10 unique valid catalog IDs per row, no IDs/reviews printed. receipt.json links
selected recipe/CSV/model/data/provenance hashes. All prior outputs preserved.
Numeric logs only. Network errors are bounded retries; assignment-guard errors
stop. Once the selected CSV is published the driver still mirrors the completed
NN test before declaring all_done, so its independent authorized job is retained.
No data or network on import/self-test; tests fabricate state/files/transport.
"""
from __future__ import annotations
import argparse
import contextlib
import csv
import gc
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
REMOTE_BASE="/content/final_cpu_20261120"
REMOTE_MANIFEST=REMOTE_BASE+"/final_pipeline/transfer_manifest.json"
FROZEN_MULTI="08e674cfdfca5bbab240b22f2afe6922a1a1eec198ce9b5e6cb5349a2748b468"
KAGGLE_FILENAME="2025320605_final.csv"
SOURCES=("gpu_ltr_rebuild.py","common.py","lexical.py","reviewaware.py","learned_words.py","next_words.py",
         "rerank.py","rare.py","verify_submission.py","improve.py","crossfit_rank.py","gpu_words.py",
         "gpu_expand.py","gpu_experiment.py","gpu_crossencoder.py","gpu_neural_rerank.py","next_neural.py","refined_neural.py")
ARTIFACTS={**{f"ltr/{n}":REMOTE_BASE+"/runs/ltr_rebuild_v1/"+n for n in
              ("selection.json","dev_scores.npz","prediction_receipt.json","test_scores.npz")},
           **{f"nn/{n}":REMOTE_BASE+"/runs/neural_rerank_v1/"+n for n in
              ("selection.json","dev_scores.npz","best.pt","prediction_receipt.json","test_scores.npz")}}


class Failure(Exception):
    def __init__(self,code): self.code=int(code)


def need(value,code=7):
    if not value: raise Failure(code)


def emit(**value):
    need(all(type(v) in (int,float) for v in value.values()))
    print(json.dumps(value,sort_keys=True,allow_nan=False),flush=True)


def read(path): return json.loads(Path(path).read_text(encoding="utf-8-sig"))
def signature(value): return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()
def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(4<<20),b""): h.update(block)
    return h.hexdigest()


def atomic(path,value):
    path.parent.mkdir(parents=True,exist_ok=True); temp=path.with_name(path.name+".tmp")
    temp.write_text(json.dumps(value,sort_keys=True,indent=2,allow_nan=False),encoding="utf-8"); os.replace(temp,path)


def checked_copy(source,target,expected=None):
    target.parent.mkdir(parents=True,exist_ok=True)
    expected=expected or sha(source)
    if target.exists(): need(sha(target)==expected,4); return
    temp=target.with_name(target.name+".tmp")
    with Path(source).open("rb") as src,temp.open("wb") as dst: shutil.copyfileobj(src,dst,4<<20)
    need(sha(temp)==expected); os.replace(temp,target)


def publish_csvs(source,final_dir,expected):
    targets=[final_dir/"predictions.csv",final_dir/KAGGLE_FILENAME]
    # Check both destinations before creating either; existing different bytes
    # are never replaced. Identical existing files are retained untouched.
    for target in targets:
        if target.exists(): need(sha(target)==expected,4)
    for target in targets: checked_copy(source,target,expected)
    files={target.name:sha(target) for target in targets}
    need(all(value==expected for value in files.values()))
    return files


@contextlib.contextmanager
def lease(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("a+b") as handle:
        if handle.seek(0,2)==0: handle.write(b"0"); handle.flush()
        handle.seek(0)
        try:
            if os.name=="nt":
                import msvcrt
                msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError: raise Failure(8)
        try: yield
        finally:
            handle.seek(0)
            if os.name=="nt": msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)
            else: fcntl.flock(handle,fcntl.LOCK_UN)


class Transport:
    def __init__(self,args): self.args=args
    def probe(self,launch):
        helper=(ROOT/"colab_final_pipeline_remote.py").read_bytes().decode("utf-8")
        request={"base":REMOTE_BASE,"probe_id":time.time_ns(),"launch_if_ready":bool(launch),
                 "helper_source":helper,"helper_sha256":hashlib.sha256(helper.encode()).hexdigest(),
                 "source_hashes":{n:sha(ROOT/n) for n in SOURCES},"nn_train_logs":self.args.nn_train_log}
        marker="from __future__ import annotations"
        need(helper.count(marker)==1)
        script=helper.replace(marker,marker+"\nPIPELINE_REQUEST = "+repr(request),1)
        with tempfile.TemporaryDirectory(prefix="final_pipeline_probe_") as temp:
            path=Path(temp)/"probe.py"; path.write_text(script,encoding="utf-8")
            try:
                result=subprocess.run([sys.executable,str(ROOT/"colab_ssh_task.py"),"cpu",str(path)],
                    capture_output=True,text=True,encoding="utf-8",errors="replace",timeout=300)
            except subprocess.TimeoutExpired: raise Failure(10)
        messages=[]
        for line in result.stdout.splitlines():
            try: value=json.loads(line)
            except ValueError: continue  # never echo remote text or service errors
            if isinstance(value,dict): messages.append(value)
        if any(m.get("assignment_guard_rejected") for m in messages): raise Failure(8)
        errors=[m["error_code"] for m in messages if "error_code" in m]
        if errors: raise Failure(errors[-1])
        need(result.returncode==0,10)
        flags=next((m for m in reversed(messages) if "probe_id" in m),None)
        need(flags is not None and flags["probe_id"]==request["probe_id"]
             and all(type(v) is int and v>=0 for v in flags.values()))
        return flags,request
    def transfer(self,target,remote):
        from colab_scp import transfer
        try: transfer("cpu","download",target,remote)
        except Exception: raise Failure(10)


def validate_csv(path,catalog,queries,expected_rows=19858):
    need(len(queries)==expected_rows and len({str(r["query_id"]) for r in queries})==expected_rows)
    valid={str(r["item_id"]) for r in catalog}; need(len(valid)==len(catalog))
    with Path(path).open(encoding="utf-8",newline="") as f:
        reader=csv.reader(f); need(next(reader)==["query_id"]+[f"item_id_{i}" for i in range(1,11)])
        count=0
        for count,row in enumerate(reader,1):
            need(count<=expected_rows and len(row)==11 and row[0]==str(queries[count-1]["query_id"])
                 and len(set(row[1:]))==10 and all(v in valid for v in row[1:]))
        need(count==expected_rows)
    return count


def fusion_args(args,run,split,ltr):
    return ["--data-dir",str(args.data_dir),"--pool-run",str(args.pool_run),"--words-run",str(args.words_run),
            "--category-run",str(args.category_run),"--run-dir",str(run),"--ce-scores",str(args.ce_dir/f"{split}_scores.npz"),
            "--ltr-scores",str(ltr),"--e5-scores",str(args.e5_dev if split=="dev" else args.e5_test),split]


def score_meta(path):
    import numpy as np
    with np.load(path,allow_pickle=False) as z:
        return {"checkpoint_sha256":str(z["checkpoint_sha256"]),
                "scoring_config_json":str(z["scoring_config_json"]),
                "data_hashes":json.loads(str(z["data_hashes_json"]))}


class Actions:
    def __init__(self,args): self.args=args
    def recipe(self,path):
        import gpu_multi_fusion as mf
        value=read(path/"recipe.json")
        try: mf.validate_recipe(value)
        except mf.ge.ExperimentError as e: raise Failure(e.code)
        return value
    def fusion_dev(self,ltr):
        import gpu_multi_fusion as mf
        baseline=self.recipe(self.args.baseline_run)
        extras=baseline["provenance"]["extras"]
        need(json.loads(extras["e5"]["scoring_config_json"]).get("model")=="intfloat/e5-base-v2")
        need(score_meta(self.args.e5_dev)==extras["e5"]==score_meta(self.args.e5_test)
             and score_meta(self.args.ce_dir/"dev_scores.npz")==extras["ce"])
        if not (self.args.nn_fusion_run/"recipe.json").exists():
            with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
                code=mf.main(fusion_args(self.args,self.args.nn_fusion_run,"dev",ltr))
            need(code==0,code or 1)
        selected=self.recipe(self.args.nn_fusion_run)
        need(selected["provenance"]["fusion"]==baseline["provenance"]["fusion"]
             and all(selected["provenance"]["extras"][n]==extras[n] for n in ("ce","e5"))
             and selected["provenance"]["extras"]["ltr"]==score_meta(ltr))
        return selected
    def fusion_test(self,run,ltr):
        import gpu_multi_fusion as mf
        if not (run/"prediction_receipt.json").exists():
            need(not (run/"predictions.csv").exists(),4)
            with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
                code=mf.main(fusion_args(self.args,run,"test",ltr))
            need(code==0,code or 1)
        recipe=self.recipe(run); receipt=read(run/"prediction_receipt.json")
        need(receipt["recipe_fingerprint"]==recipe["fingerprint"] and receipt["provenance"]==recipe["provenance"]
             and sha(run/"predictions.csv")==receipt["csv_sha256"] and receipt["gold_used"] is False)
        return recipe,receipt
    def publish(self,run,selection,recipe,prediction):
        import gpu_experiment as ge
        ge.libs()
        ns=argparse.Namespace(data_dir=self.args.data_dir,run_dir=self.args.run_dir/"csv_validation")
        with contextlib.redirect_stdout(io.StringIO()): common,catalog,_,queries,_=ge.common_data(ns,test=True)
        need(len(catalog)==50000)
        count=validate_csv(run/"predictions.csv",catalog,queries)
        hashes={n:sha(self.args.data_dir/n) for n in ("catalog.json","train_gold.json","test_queries.json")}
        need(hashes==recipe["provenance"]["fusion"]["source_hashes"])
        files=publish_csvs(run/"predictions.csv",self.args.final_dir,prediction["csv_sha256"])
        for name in files: validate_csv(self.args.final_dir/name,catalog,queries)
        receipt={"version":1,"selected_run":str(run),"selected_nn":selection["selected_nn"],
            "selected_recipe_fingerprint":recipe["fingerprint"],"selected_recipe_sha256":sha(run/"recipe.json"),
            "source_csv_sha256":prediction["csv_sha256"],"csv_sha256":files["predictions.csv"],"csv_files":files,"rows":count,
            "items_per_row":10,"data_hashes":hashes,"provenance":recipe["provenance"],
            "model_sha256":{n:v["checkpoint_sha256"] for n,v in recipe["provenance"]["extras"].items() if v is not None},
            "source_prediction_receipt_sha256":sha(run/"prediction_receipt.json"),
            "pipeline_code_sha256":sha(Path(__file__)),"selection_biased_dev":True,"test_tuning":False,
            "audit_used":False,"kaggle_claim":False}
        path=self.args.final_dir/"receipt.json"
        if path.exists(): need(read(path)==receipt)
        else: atomic(path,receipt)
        del catalog,queries; gc.collect()
        return receipt


class Driver:
    def __init__(self,args,transport=None,actions=None):
        self.args=args; self.transport=transport or Transport(args); self.actions=actions or Actions(args)
        self.root=args.run_dir; self.path=self.root/"state.json"
        sources={n:sha(ROOT/n) for n in (Path(__file__).name,"colab_final_pipeline_remote.py","gpu_multi_fusion.py",
                    "colab_ssh_task.py","colab_scp.py","colab_transport.py")}
        need(sources["gpu_multi_fusion.py"]==FROZEN_MULTI)
        baseline=self.actions.recipe(args.baseline_run)
        config={"version":1,"paths":{n:str(getattr(args,n)) for n in ("data_dir","pool_run","words_run","category_run",
                 "baseline_run","nn_fusion_run","ce_dir","e5_dev","e5_test","final_dir")},"sources":sources,
                 "baseline_recipe":baseline["fingerprint"],"baseline_dev":baseline["dev_recall_at_10"],
                 "nn_train_logs":args.nn_train_log}
        self.fingerprint=signature(config)
        if self.path.exists():
            self.state=read(self.path); need(self.state["config"]==config and self.state["fingerprint"]==self.fingerprint)
        else:
            self.state={"config":config,"fingerprint":self.fingerprint,"files":{},"ticks":0,"missing":{},"network_retries":0}
            self.save()
    def save(self): atomic(self.path,self.state)
    def local(self,key): return self.root/"cpu"/key
    def mirror(self,flags,request):
        target=self.root/"transfer_manifest.json"; temp=target.with_name(target.name+".part")
        self.transport.transfer(temp,REMOTE_MANIFEST)
        manifest=read(temp)
        need(manifest["probe_id"]==flags["probe_id"] and manifest["flags"]==flags
             and manifest["helper_sha256"]==request["helper_sha256"] and manifest["source_hashes"]==request["source_hashes"])
        os.replace(temp,target)
        for key,record in manifest["files"].items():
            need(key in ARTIFACTS and record["remote"]==ARTIFACTS[key]
                 and re.fullmatch(r"[a-f0-9]{64}",record["sha256"]) and type(record["size"]) is int and record["size"]>=0)
            if key.startswith("nn/"): need(flags["nn_selection_complete"]==1)
            if key.endswith("test_scores.npz") or key.endswith("prediction_receipt.json"):
                need(flags["nn_prediction_complete" if key.startswith("nn/") else "ltr_prediction_complete"]==1)
            path=self.local(key); cached=self.state["files"].get(key)
            if path.exists() and path.stat().st_size==record["size"]:
                stamp=path.stat().st_mtime_ns
                if cached and cached["sha256"]==record["sha256"] and cached["mtime_ns"]==stamp: continue
                if sha(path)==record["sha256"]:
                    self.state["files"][key]={"sha256":record["sha256"],"size":record["size"],"mtime_ns":stamp}; self.save(); continue
            path.parent.mkdir(parents=True,exist_ok=True); part=path.with_name(path.name+".part")
            if part.exists(): part.unlink()  # own uncommitted transfer only
            cached=getattr(self.args,"ltr_dev_cache",None) if key=="ltr/dev_scores.npz" else None
            if cached is not None and cached.is_file() and cached.stat().st_size==record["size"] and sha(cached)==record["sha256"]:
                checked_copy(cached,part,record["sha256"])
            else: self.transport.transfer(part,record["remote"])
            need(part.stat().st_size==record["size"] and sha(part)==record["sha256"])
            os.replace(part,path)
            self.state["files"][key]={"sha256":record["sha256"],"size":record["size"],"mtime_ns":path.stat().st_mtime_ns}
            self.save(); emit(cpu_artifact_verified=1,artifacts=len(self.state["files"]),bytes=record["size"])
    def has(self,key):
        if key not in self.state["files"] or not self.local(key).is_file(): return False
        value=self.state["files"][key]; path=self.local(key)
        need(path.stat().st_size==value["size"])
        if path.stat().st_mtime_ns!=value["mtime_ns"]: need(sha(path)==value["sha256"])
        return True
    def ce_ready(self,split):
        path=self.args.ce_dir/f"{split}_scores.npz"
        remote=self.args.ce_dir/"checkpoint_manifest.remote.json"; state=self.args.ce_dir/"mirror_state.json"
        if not all(p.exists() for p in (path,remote,state)): return False
        record=read(remote).get("files",{}).get(path.name); local=read(state).get("files",{}).get(path.name)
        if not record or not local or record["sha256"]!=local["sha256"]: return False
        need(path.stat().st_size==record["size"] and sha(path)==record["sha256"])
        return True
    def tick(self,once=False):
        flags,request=self.transport.probe(not once)
        emit(**flags)
        if once: return False
        for key in ("ltr_error","nn_train_error","nn_predict_error"):
            if flags[key]: raise Failure(flags[key])
        conditions={"ltr":not flags["ltr_prediction_complete"] and not flags["ltr_predict_running"],
                    "train":not flags["nn_selection_complete"] and not flags["nn_train_running"],
                    "predict":flags["nn_selection_complete"] and flags["ltr_prediction_complete"] and not flags["nn_train_running"]
                         and not (flags["nn_prediction_complete"] or flags["nn_predict_running"] or flags["nn_predict_launched"])}
        for key,missing in conditions.items():
            self.state["missing"][key]=self.state["missing"].get(key,0)+1 if missing else 0
            need(self.state["missing"][key]<2,1)
        self.mirror(flags,request); self.state["network_retries"]=0; self.state["ticks"]+=1; self.save()
        if self.has("nn/dev_scores.npz") and self.has("nn/selection.json") and "selection" not in self.state and self.ce_ready("dev"):
            nn=self.actions.fusion_dev(self.local("nn/dev_scores.npz"))
            baseline=self.actions.recipe(self.args.baseline_run)
            need(baseline["fingerprint"]==self.state["config"]["baseline_recipe"])
            selected=int(nn["dev_recall_at_10"]>baseline["dev_recall_at_10"])
            self.state["selection"]={"selected_nn":selected,"nn_recipe":nn["fingerprint"],"baseline_recipe":baseline["fingerprint"],
                                     "nn_dev":nn["dev_recall_at_10"],"baseline_dev":baseline["dev_recall_at_10"]}
            self.save(); emit(selection_frozen=1,**{k:v for k,v in self.state["selection"].items() if type(v) in (int,float)})
        if "selection" in self.state:
            selection=self.state["selection"]; component="nn" if selection["selected_nn"] else "ltr"
            if self.has(component+"/test_scores.npz") and self.ce_ready("test"):
                run=self.args.nn_fusion_run if selection["selected_nn"] else self.args.baseline_run
                selected_recipe=self.actions.recipe(run)
                need(selected_recipe["fingerprint"]==selection["nn_recipe" if selection["selected_nn"] else "baseline_recipe"])
                recipe,prediction=self.actions.fusion_test(run,self.local(component+"/test_scores.npz"))
                receipt=self.actions.publish(run,selection,recipe,prediction)
                if not self.state.get("csv_published"):
                    self.state["csv_published"]=1; self.state["published_csv_sha256"]=receipt["csv_sha256"]
                    self.save(); emit(final_csv_validated=1,rows=receipt["rows"])
        done=bool(self.state.get("csv_published")) and self.has("nn/test_scores.npz") and self.has("ltr/test_scores.npz")
        if done: self.state["all_done"]=1; self.save(); emit(all_done=1)
        return done


def parser_for():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command",nargs="?",choices=("run","self-test"),default="run")
    p.add_argument("--data-dir",type=Path,default=Path(os.environ.get("PROJECT_DATA",ROOT.parent/"project_release/project_release")))
    for name in ("pool-run","words-run","category-run"): p.add_argument("--"+name,type=Path)
    p.add_argument("--run-dir",type=Path,default=ROOT/"output/final_pipeline_v1")
    p.add_argument("--final-dir",type=Path,default=ROOT/"output/nov20_final")
    p.add_argument("--baseline-run",type=Path,default=ROOT/"gpu_runs/multi_ce200_ltr_e5_nov20_v1")
    p.add_argument("--nn-fusion-run",type=Path,default=ROOT/"gpu_runs/multi_ce200_nn_e5_pipeline_v1")
    p.add_argument("--ce-dir",type=Path,default=ROOT/"output/swc200_score_backup")
    p.add_argument("--e5-dev",type=Path,default=ROOT/"output/gpu_colab/e5_dev_pool_scores.npz")
    p.add_argument("--e5-test",type=Path,default=ROOT/"output/gpu_colab/e5_test_pool_scores.npz")
    p.add_argument("--nn-train-log",action="append",default=[])
    p.add_argument("--interval",type=float,default=120.)
    p.add_argument("--once",action="store_true")
    return p


def main(argv=None):
    try:
        args=parser_for().parse_args(argv)
        if args.command=="self-test": return self_test()
        for name,value in vars(args).items():
            if isinstance(value,Path): setattr(args,name,value.expanduser().resolve())
        need(args.interval>=120,2)
        if not args.once:
            need(all(getattr(args,n) is not None for n in ("pool_run","words_run","category_run")),2)
            readonly=[args.data_dir,args.pool_run,args.words_run,args.category_run,args.ce_dir,args.baseline_run]
            for out in (args.run_dir,args.nn_fusion_run,args.final_dir):
                need(not any(out==v or v in out.parents or out in v.parents for v in readonly),2)
            need(len({args.run_dir,args.nn_fusion_run,args.final_dir})==3,2)
        args.nn_train_log=args.nn_train_log or [REMOTE_BASE+"/nn_logs/train.log",REMOTE_BASE+"/nn_train.log",REMOTE_BASE+"/neural_train.log"]
        args.ltr_dev_cache=ROOT/"output/gpu_colab/ltr_rebuild_dev_scores.npz"
        with lease(ROOT/"output/colab_final_pipeline.lock"):
            if args.once:
                flags,_=Transport(args).probe(False); emit(**flags); return 0
            driver=Driver(args)
            if driver.state.get("all_done"):
                receipt=read(args.final_dir/"receipt.json")
                need(sha(args.final_dir/"predictions.csv")==driver.state["published_csv_sha256"]
                     ==receipt["csv_sha256"] and set(receipt["csv_files"])=={"predictions.csv",KAGGLE_FILENAME}
                     and all(sha(args.final_dir/name)==value==receipt["csv_sha256"]
                             for name,value in receipt["csv_files"].items()))
                emit(already_complete=1); return 0
            while True:
                started=time.monotonic()
                try:
                    done=driver.tick(args.once)
                    if done or args.once: return 0
                except Failure as e:
                    if e.code!=10: raise
                    driver.state["network_retries"]+=1; driver.save()
                    emit(transport_retry=driver.state["network_retries"])
                    need(driver.state["network_retries"]<3,10)
                time.sleep(max(0,args.interval-(time.monotonic()-started)))
    except Failure as e: code=e.code
    except KeyboardInterrupt: emit(interrupted=1); return 130
    except Exception: code=1
    emit(error_code=code); return code


def self_test():
    """Mocked state machine only. No real transport/data."""
    return synthetic_tests()


def synthetic_tests():
    import importlib.util
    import types
    from unittest.mock import patch
    checks=0
    def fails(call,code):
        try: call()
        except Failure as e: need(e.code==code)
        else: raise Failure(code)
    with tempfile.TemporaryDirectory(prefix="final_pipeline_synthetic_") as temp:
        root=Path(temp)
        args=argparse.Namespace(**{n:root/n for n in ("run_dir","data_dir","pool_run","words_run","category_run",
             "baseline_run","nn_fusion_run","ce_dir","e5_dev","e5_test","final_dir")},nn_train_log=[])
        baseline={"fingerprint":"baseline","dev_recall_at_10":.7035}
        class FakeActions:
            def __init__(self,score=.7045): self.score=score; self.dev_calls=0; self.test_calls=0; self.published=0
            def recipe(self,path):
                return baseline if path==args.baseline_run else {"fingerprint":"nn","dev_recall_at_10":self.score}
            def fusion_dev(self,path): self.dev_calls+=1; return self.recipe(args.nn_fusion_run)
            def fusion_test(self,run,ltr): self.test_calls+=1; return self.recipe(run),{}
            def publish(self,run,selection,recipe,prediction):
                self.published+=1; args.final_dir.mkdir(exist_ok=True)
                p=root/"synthetic_source.csv"; p.write_bytes(b"synthetic complete csv")
                files=publish_csvs(p,args.final_dir,sha(p))
                receipt={"rows":19858,"csv_sha256":sha(p),"csv_files":files}; atomic(args.final_dir/"receipt.json",receipt)
                return receipt
        def flags(stage,probe_id):
            return {"probe_id":probe_id,"ltr_prediction_complete":int(stage>=1),"nn_selection_complete":int(stage>=1),
                    "nn_prediction_complete":int(stage>=3),"ltr_predict_running":int(stage==0),
                    "nn_train_running":int(stage==0),"nn_predict_running":int(stage==2),
                    "nn_predict_launched":int(stage==1),"ltr_error":0,"nn_train_error":0,"nn_predict_error":0}
        class FakeTransport:
            def __init__(self): self.stage=0; self.probes=0; self.downloads=[]; self.bad=False; self.launch=[]
            def probe(self,launch):
                self.launch.append(launch); self.probes+=1; value=flags(self.stage,self.probes)
                request={"helper_sha256":"helper","source_hashes":{}}
                files={}
                for key,remote in ARTIFACTS.items():
                    if key.startswith("nn/") and self.stage<1: continue
                    if "test_scores" in key or "prediction_receipt" in key:
                        if self.stage<(3 if key.startswith("nn/") else 1): continue
                    raw=key.encode()
                    files[key]={"remote":remote,"size":len(raw),"sha256":hashlib.sha256(raw).hexdigest()}
                self.manifest={"probe_id":self.probes,"flags":value,**request,"files":files}
                return value,request
            def transfer(self,target,remote):
                self.downloads.append(remote); target.parent.mkdir(parents=True,exist_ok=True)
                if remote==REMOTE_MANIFEST: target.write_text(json.dumps(self.manifest)); return
                key=next(k for k,v in ARTIFACTS.items() if v==remote)
                target.write_bytes(b"tamper" if self.bad else key.encode())
        transport,actions=FakeTransport(),FakeActions()
        driver=Driver(args,transport,actions); ready={"dev":True,"test":False}
        driver.ce_ready=lambda split:ready[split]
        with contextlib.redirect_stdout(io.StringIO()):
            need(not driver.tick() and actions.dev_calls==0); checks+=1
            transport.stage=1
            need(not driver.tick() and driver.state["selection"]["selected_nn"]==1 and actions.dev_calls==1); checks+=1
            driver=Driver(args,transport,actions); driver.ce_ready=lambda split:ready[split]
            transport.stage=2
            need(not driver.tick() and actions.dev_calls==1 and actions.published==0); checks+=1
            transport.stage=3
            need(not driver.tick() and driver.has("nn/test_scores.npz") and actions.published==0); checks+=1
            ready["test"]=True
            need(driver.tick() and driver.state["all_done"]==1 and actions.published==1); checks+=1
        # Immutable file reuse: each artifact transferred exactly once, manifest may repeat.
        need(all(transport.downloads.count(remote)==1 for remote in ARTIFACTS.values())); checks+=1
        # --once is a pure remote probe: no launch, transfer or fusion operation.
        before=len(transport.downloads)
        with contextlib.redirect_stdout(io.StringIO()): driver.tick(once=True)
        need(transport.launch[-1] is False and len(transport.downloads)==before); checks+=1
        # Tie goes to baseline in a distinct, fully isolated state directory.
        args.run_dir=root/"tie_state"; actions=FakeActions(.7035); transport=FakeTransport(); transport.stage=1
        driver=Driver(args,transport,actions); driver.ce_ready=lambda split:True
        with contextlib.redirect_stdout(io.StringIO()): driver.tick()
        need(driver.state["selection"]["selected_nn"]==0); checks+=1
        # Download hash mismatch cannot replace or record a trusted artifact.
        args.run_dir=root/"tamper_state"; transport=FakeTransport(); transport.bad=True
        driver=Driver(args,transport,FakeActions())
        with contextlib.redirect_stdout(io.StringIO()): fails(driver.tick,7)
        need(not driver.has("ltr/dev_scores.npz")); checks+=1
        # Remote code9 halts before any transfer or job retry.
        args.run_dir=root/"failure_state"; transport=FakeTransport()
        original_probe=transport.probe
        def bad_probe(launch):
            f,r=original_probe(launch); f["ltr_error"]=9; return f,r
        transport.probe=bad_probe; driver=Driver(args,transport,FakeActions())
        with contextlib.redirect_stdout(io.StringIO()): fails(driver.tick,9)
        need(not transport.downloads); checks+=1
        # CSV checks do not print identifiers; reject ordering, duplicates and invalid products.
        catalog=[{"item_id":str(i)} for i in range(12)]; queries=[{"query_id":"a"},{"query_id":"b"}]
        csv_path=root/"tiny.csv"; header="query_id,"+",".join(f"item_id_{i}" for i in range(1,11))+"\n"
        good=header+"a,"+",".join(map(str,range(10)))+"\n"+"b,"+",".join(map(str,range(10)))+"\n"
        csv_path.write_text(good); need(validate_csv(csv_path,catalog,queries,2)==2)
        for bad in (good.replace("a,","z,",1),good.replace("0,1,","0,0,",1),good.replace("0,1,","999,1,",1)):
            csv_path.write_text(bad); fails(lambda:validate_csv(csv_path,catalog,queries,2),7)
        csv_path.write_text(good); destination=root/"name_integrity"
        files=publish_csvs(csv_path,destination,sha(csv_path))
        need(set(files)=={"predictions.csv","2025320605_final.csv"}
             and set(files.values())=={sha(csv_path)})
        stamps={name:(destination/name).stat().st_mtime_ns for name in files}
        need(publish_csvs(csv_path,destination,sha(csv_path))==files
             and all((destination/name).stat().st_mtime_ns==stamp for name,stamp in stamps.items()))
        official=destination/KAGGLE_FILENAME; official.write_bytes(b"existing different output")
        fails(lambda:publish_csvs(csv_path,destination,sha(csv_path)),4)
        need(official.read_bytes()==b"existing different output" and sha(destination/"predictions.csv")==sha(csv_path))
        checks+=1
        # Probe payload compiles with __future__ still in its legal position.
        helper=(ROOT/"colab_final_pipeline_remote.py").read_bytes().decode()
        marker="from __future__ import annotations"
        compile(helper.replace(marker,marker+"\nPIPELINE_REQUEST = "+repr({"probe_id":1}),1),"probe","exec"); checks+=1
        # Real remote launch/probe state machine on fabricated files and processes.
        spec=importlib.util.spec_from_file_location("_pipeline_remote_test",ROOT/"colab_final_pipeline_remote.py")
        remote=importlib.util.module_from_spec(spec); spec.loader.exec_module(remote)
        base=root/"remote"; ltr=base/"runs/ltr_rebuild_v1"; nn=base/"runs/neural_rerank_v1"
        for path in (ltr,nn,base/"source"): path.mkdir(parents=True)
        for path in (ltr/"ranker.txt",ltr/"dev_scores.npz",ltr/"test_scores.npy",ltr/"test_scores.npz",ltr/"predictions.csv",
                     nn/"best.pt",nn/"dev_scores.npz",nn/"normalization.npz"):
            path.write_bytes(path.name.encode())
        atomic(ltr/"selection.json",{"model_sha256":sha(ltr/"ranker.txt"),"dev_scores_sha256":sha(ltr/"dev_scores.npz")})
        atomic(ltr/"prediction_receipt.json",{"model_sha256":sha(ltr/"ranker.txt"),"gold_injected":False,
               "csv_sha256":sha(ltr/"predictions.csv"),"scores_sha256":sha(ltr/"test_scores.npy")})
        atomic(nn/"selection.json",{"best_sha256":sha(nn/"best.pt"),"dev_scores_sha256":sha(nn/"dev_scores.npz"),
            "normalization_sha256":sha(nn/"normalization.npz"),"config":{"memory_gb":3,"eval_batch_size":64}})
        request={"base":str(base),"synthetic":True,"probe_id":1,"source_hashes":{},"launch_if_ready":True,
                 "helper_source":helper,"helper_sha256":hashlib.sha256(helper.encode()).hexdigest()}
        launches=[]
        def fake_popen(argv,**kwargs): launches.append(argv); return types.SimpleNamespace(pid=99)
        fake_fcntl=types.SimpleNamespace(LOCK_EX=1,LOCK_NB=2,flock=lambda *a:None)
        with patch.dict(sys.modules,{"fcntl":fake_fcntl}):
            value=remote.probe(request,lambda *a:[],fake_popen)
            need(value["nn_predict_launched"]==1 and value["ltr_prediction_complete"]==1)
            remote.probe(request,lambda *a:[],fake_popen)
            need(len(launches)==1); checks+=1
            atomic(base/"final_pipeline/nn_predict_exit.json",{"exit_code":9})
            value=remote.probe(request,lambda *a:[],fake_popen)
            need(value["nn_predict_error"]==9 and len(launches)==1); checks+=1
        # PID matching requires exact script/stage AND exact --run-dir.
        proc=root/"proc"; (proc/"11").mkdir(parents=True); (proc/"12").mkdir()
        (proc/"11/cmdline").write_bytes(b"python\0gpu_neural_rerank.py\0predict\0--run-dir\0"+str(nn).encode()+b"\0")
        (proc/"12/cmdline").write_bytes(b"python\0gpu_neural_rerank.py\0predict\0--run-dir\0/wrong\0")
        need(remote.processes("gpu_neural_rerank.py",nn,"predict",proc)==[11]); checks+=1
        lock_path=root/"local_lease"
        def second_lease():
            with lease(lock_path): pass
        with lease(lock_path): fails(second_lease,8)
        with lease(lock_path): pass  # released OS lease, no stale lock-file blockage
        checks+=1
    emit(self_test_passed=1,checks=checks)
    return 0


if __name__=="__main__": sys.exit(main())
