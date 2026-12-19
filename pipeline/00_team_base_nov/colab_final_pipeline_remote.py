"""Private numeric probe / idempotent NN-predict launcher for the final CPU run.

Sent on stdin ONLY through existing colab_ssh_task's assignment guard. No model
imports, dataset decoding, SSH, allocation, training restart, or source edits.
Writes transfer_manifest.json under its OWN final_pipeline directory; stdout is
numeric flags only. The manifest carries safe artifact paths/SHA/size separately.
The detached supervisor runs the unchanged NN predict argv and atomically records
its exit code. Existing exact run/script/stage processes are reused, never killed.
This module has no effects on import. Root launches the LOCAL driver after review.
"""
from __future__ import annotations
import contextlib
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


class Failure(Exception):
    def __init__(self,code): self.code=code


def need(value,code=7):
    if not value: raise Failure(code)


def read(path): return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+".tmp")
    temp.write_text(json.dumps(value,sort_keys=True,allow_nan=False),encoding="utf-8"); os.replace(temp,path)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(4<<20),b""): h.update(block)
    return h.hexdigest()


def record(path):
    before=path.stat(); digest=sha(path); after=path.stat()
    need((before.st_size,before.st_mtime_ns,before.st_ino)==(after.st_size,after.st_mtime_ns,after.st_ino))
    return {"sha256":digest,"size":after.st_size}


def processes(script,run,stage,proc=Path("/proc")):
    found=[]
    for p in proc.iterdir():
        if not p.name.isdigit(): continue
        try:
            words=[v.decode("utf-8",errors="replace") for v in (p/"cmdline").read_bytes().split(b"\0") if v]
            if stage not in words or not any(Path(v).name==script for v in words): continue
            i=words.index("--run-dir")
            if Path(words[i+1]).resolve()==run.resolve(): found.append(int(p.name))
        except (OSError,ValueError,IndexError): pass
    return found


def log_error(paths):
    for path in paths:
        try:
            with path.open("rb") as f:
                f.seek(max(0,path.stat().st_size-65536)); raw=f.read()
            for line in reversed(raw.decode("utf-8",errors="replace").splitlines()):
                try: value=json.loads(line)
                except ValueError: continue
                code=value.get("error_code") if isinstance(value,dict) else None
                if type(code) is int and code>0: return code
        except OSError: pass
    return 0


def artifact_paths(base):
    ltr,nn=base/"runs/ltr_rebuild_v1",base/"runs/neural_rerank_v1"
    return {f"{kind}/{name}":root/name for kind,root,names in (
        ("ltr",ltr,("selection.json","dev_scores.npz","prediction_receipt.json","test_scores.npz")),
        ("nn",nn,("selection.json","dev_scores.npz","best.pt","prediction_receipt.json","test_scores.npz"))) for name in names}


def worker(job_path):
    job=read(job_path); own=Path(job_path).parent
    atomic(own/"nn_predict_started.json",{"supervisor_pid":os.getpid(),"started":int(time.time())})
    try:
        env=os.environ.copy(); env.update(OMP_NUM_THREADS="4",OPENBLAS_NUM_THREADS="4",MKL_NUM_THREADS="4",USE_TF="0")
        with (own/"nn_predict.log").open("ab") as log:
            child=subprocess.Popen(job["argv"],cwd=job["cwd"],env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            atomic(own/"nn_predict_pid.json",{"pid":child.pid,"supervisor_pid":os.getpid()})
            code=child.wait()
        if code<0: code=9 if code==-9 else 1
    except Exception: code=1
    atomic(own/"nn_predict_exit.json",{"exit_code":int(code),"finished":int(time.time())})
    return code


def probe(request,process_fn=processes,popen=subprocess.Popen):
    base=Path(request["base"]); need(base==Path("/content/final_cpu_20261120") or request.get("synthetic") is True,2)
    own=base/"final_pipeline"; own.mkdir(parents=True,exist_ok=True)
    import fcntl
    with (own/"probe.lock").open("a+b") as lease:
        try: fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: raise Failure(8)
        # This is a NEW helper, not a change to any active/frozen ML source.
        for name,expected in request["source_hashes"].items():
            need(Path(name).name==name and sha(base/"source"/name)==expected)
        ltr,nn=base/"runs/ltr_rebuild_v1",base/"runs/neural_rerank_v1"
        active={"ltr":process_fn("gpu_ltr_rebuild.py",ltr,"predict"),
                "train":process_fn("gpu_neural_rerank.py",nn,"train"),
                "predict":process_fn("gpu_neural_rerank.py",nn,"predict")}
        need(all(len(v)<=1 for v in active.values()),8)
        flags={"probe_id":int(request["probe_id"]),"ltr_prediction_complete":0,"nn_selection_complete":0,
               "nn_prediction_complete":0,"ltr_predict_running":int(bool(active["ltr"])),
               "nn_train_running":int(bool(active["train"])),"nn_predict_running":int(bool(active["predict"])),
               "nn_predict_launched":0,"ltr_error":0,"nn_train_error":0,"nn_predict_error":0}
        records={}; allowed=artifact_paths(base)
        def add(key):
            path=allowed[key]; value=record(path)
            records[key]={**value,"remote":str(path)}; return value["sha256"]
        ltr_selected=read(ltr/"selection.json") if (ltr/"selection.json").exists() else None
        if ltr_selected:
            need(ltr_selected["model_sha256"]==sha(ltr/"ranker.txt")
                 and ltr_selected["dev_scores_sha256"]==add("ltr/dev_scores.npz"))
            add("ltr/selection.json")
        if (ltr/"prediction_receipt.json").exists():
            proof=read(ltr/"prediction_receipt.json")
            need(ltr_selected is not None and proof["model_sha256"]==ltr_selected["model_sha256"]
                 and proof["gold_injected"] is False and proof["csv_sha256"]==sha(ltr/"predictions.csv")
                 and proof["scores_sha256"]==sha(ltr/"test_scores.npy"))
            add("ltr/test_scores.npz"); add("ltr/prediction_receipt.json"); flags["ltr_prediction_complete"]=1
        nn_selected=read(nn/"selection.json") if (nn/"selection.json").exists() else None
        if nn_selected:
            need(nn_selected["best_sha256"]==add("nn/best.pt")
                 and nn_selected["dev_scores_sha256"]==add("nn/dev_scores.npz")
                 and nn_selected["normalization_sha256"]==sha(nn/"normalization.npz"))
            add("nn/selection.json"); flags["nn_selection_complete"]=1
        if (nn/"prediction_receipt.json").exists():
            proof=read(nn/"prediction_receipt.json")
            need(nn_selected is not None and proof["best_sha256"]==nn_selected["best_sha256"]
                 and proof["scoring_config"]==nn_selected["scoring_config"] and proof["gold_injected"] is False
                 and proof["csv_sha256"]==sha(nn/"predictions.csv")
                 and proof["scores_sha256"]==add("nn/test_scores.npz"))
            add("nn/prediction_receipt.json"); flags["nn_prediction_complete"]=1
        if not flags["ltr_prediction_complete"] and not active["ltr"]:
            flags["ltr_error"]=log_error([base/"ltr_logs/predict.log"])
        if not nn_selected and not active["train"]:
            logs=[Path(p) for p in request.get("nn_train_logs",[])]
            flags["nn_train_error"]=log_error(logs)
        if not flags["nn_prediction_complete"] and (own/"nn_predict_exit.json").exists():
            flags["nn_predict_error"]=read(own/"nn_predict_exit.json")["exit_code"] or 3
        # A prior launch receipt is NEVER a license to relaunch a failed job.
        launch=bool(request.get("launch_if_ready")) and nn_selected and flags["ltr_prediction_complete"] and not active["train"]
        if launch and not flags["nn_prediction_complete"] and not flags["nn_predict_error"] and not active["predict"]:
            if (own/"nn_predict_job.json").exists():
                # Supervisor might be between Popen and child creation; driver
                # gives one missing-process grace poll, never launches twice.
                pass
            else:
                need(not (nn/"predictions.csv").exists(),4)  # partial final CSV needs manual recovery
                source=request["helper_source"]; need(hashlib.sha256(source.encode()).hexdigest()==request["helper_sha256"])
                helper=own/"colab_final_pipeline_remote.py"
                helper.write_text(source,encoding="utf-8")
                argv=[sys.executable,"-u","gpu_neural_rerank.py","--data-dir",str(base/"data"),
                      "--ltr-run",str(ltr),"--run-dir",str(nn),"--memory-gb",str(nn_selected["config"]["memory_gb"]),
                      "predict","--eval-batch-size",str(nn_selected["config"]["eval_batch_size"])]
                job={"argv":argv,"cwd":str(base/"source"),"best_sha256":nn_selected["best_sha256"]}
                atomic(own/"nn_predict_job.json",job)
                with (own/"supervisor.log").open("ab") as log:
                    child=popen([sys.executable,str(helper),"worker",str(own/"nn_predict_job.json")],
                        stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                atomic(own/"nn_predict_launcher.json",{"pid":child.pid})
                flags["nn_predict_launched"]=1
        # Final receipt is commit marker; transfer metadata is a separate file,
        # never mixed with numeric probe stdout or printed by the local driver.
        atomic(own/"transfer_manifest.json",{"version":1,"probe_id":flags["probe_id"],"flags":flags,
               "helper_sha256":request["helper_sha256"],"source_hashes":request["source_hashes"],"files":records})
        return flags


def main(request=None):
    try:
        if len(sys.argv)>1 and sys.argv[1]=="worker": return worker(Path(sys.argv[2]))
        need(isinstance(request,dict),2)
        flags=probe(request)
        print(json.dumps(flags,sort_keys=True),flush=True); return 0
    except Failure as e: code=e.code
    except Exception: code=1
    print(json.dumps({"error_code":code}),flush=True); return code


if __name__=="__main__": sys.exit(main(globals().get("PIPELINE_REQUEST")))
