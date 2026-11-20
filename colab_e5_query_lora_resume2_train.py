"""NEW remote stage/check/launcher on the recorded resume2 T4; no allocation.

Normally invoked by the reviewed local queue via guarded exec. Root may stage
the prefetched numeric assets with --stage-only after uploading upload.json and
its parts to /content. --restore-model restores ONLY the pinned public E5 cache
at the ORIGINAL receipt path; it does not rewrite prepared/model/seal receipts.
Frozen engines are hash-checked and NEVER overwritten: existing identical files
are skipped; any mismatch stops. A new output run/log tree preserves old jobs.
No raw JSON datasets are needed; arrays are verified locally by the frozen APIs.
LoRA is never launched while a scoring/encoding/training process is active.
No network/model work on import or source self-tests.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile

BASE=Path("/content/final_gpu_20261120")
LAUNCHER="colab_e5_query_lora_resume2_train.py"
STAGE="e5_lora_resume2_stage.json"; UPLOAD="e5_lora_resume2_upload.json"
ACTIVE={"session":"final-gpu-resume2-20261120","assignment_id":"gpu-t4-s-usw4a1-1g74dzgabbwsl","hardware":"T4"}


class Error(Exception):
    def __init__(self,code=7): self.code=code


def need(v,code=7):
    if not v: raise Error(code)


def emit(**v): print(json.dumps(v,sort_keys=True,allow_nan=False),flush=True)
def read(path): return json.loads(path.read_text(encoding="utf-8-sig"))
def sig(v): return hashlib.sha256(json.dumps(v,sort_keys=True).encode()).hexdigest()
def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(4<<20),b""): h.update(b)
    return h.hexdigest()


def unsigned(v):
    u=dict(v); fp=u.pop("fingerprint",None); need(sig(u)==fp); return fp


def relative(name):
    p=PurePosixPath(name)
    need(not p.is_absolute() and p.as_posix()==name and ".." not in p.parts and "\\" not in name and ":" not in name)
    need(p.parts[0] in ("source","runs") and all(not n.startswith(".") for n in p.parts))
    return p


def verify(path,expected):
    need(path.is_file() and path.stat().st_size==expected["size"] and sha(path)==expected["sha256"],3)


def stage_assets(parts_dir,expected_fp,base=BASE):
    upload=read(parts_dir/UPLOAD); unsigned(upload)
    plan=upload["plan"]; unsigned(plan)
    need(plan["fingerprint"]==expected_fp and plan["runtime"]==ACTIVE and plan["remote_base"]==BASE.as_posix())
    own=base/"e5_lora_resume2_logs"; own.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="stage_",dir=own) as temp:
        archive=Path(temp)/"assets.tar.gz"
        with archive.open("xb") as out:
            for index,part in enumerate(upload["parts"]):
                need(part["name"]==f"e5_lora_resume2_assets.part{index:03d}" and 0<part["size"]<=32*1024**2)
                path=parts_dir/part["name"]; need(not path.is_symlink()); verify(path,part)
                with path.open("rb") as src: shutil.copyfileobj(src,out,4<<20)
        verify(archive,{"sha256":upload["archive_sha256"],"size":upload["archive_size"]})
        expected={**plan["files"],"source/"+STAGE:None}; materialized={}
        with tarfile.open(archive,"r:gz") as bundle:
            members=bundle.getmembers()
            need(len(members)==len(expected) and {m.name for m in members}==set(expected))
            for member in members:
                relative(member.name); need(member.isfile() and not member.issym() and not member.islnk())
                if expected[member.name] is not None: need(member.size==expected[member.name]["size"])
                else: need(member.size<2<<20)
                p=Path(temp)/"files"/member.name; p.parent.mkdir(parents=True,exist_ok=True)
                source=bundle.extractfile(member); need(source is not None)
                with source,p.open("xb") as out: shutil.copyfileobj(source,out,4<<20)
                if expected[member.name] is not None: verify(p,expected[member.name])
                else: need(read(p)==plan)
                materialized[member.name]=p
        # Check ALL existing destinations before installing any missing file.
        for name,p in materialized.items():
            dest=base.joinpath(*relative(name).parts)
            need(dest.resolve().is_relative_to(base.resolve()) and not dest.is_symlink())
            if dest.exists(): need(dest.is_file() and sha(dest)==sha(p))
        for name,p in materialized.items():
            dest=base/name
            if not dest.exists(): dest.parent.mkdir(parents=True,exist_ok=True); os.replace(p,dest)
        for name,alias in plan["aliases"].items():
            relative(name); relative(alias["target"])
            target=base/alias["target"]; verify(target,alias); dest=base/name
            need(not dest.is_symlink() and dest.resolve().is_relative_to(base.resolve()))
            if dest.exists(): verify(dest,alias)
            else:
                dest.parent.mkdir(parents=True,exist_ok=True)
                try: os.link(target,dest)
                except OSError: shutil.copyfile(target,dest)
                verify(dest,alias)
    emit(lora_assets_staged=1,files=len(materialized),aliases=len(plan["aliases"]))
    return plan


def gpu_idle_processes(proc=Path("/proc")):
    names={"gpu_postrank.py","gpu_ce_pretrained.py","gpu_ce_view_continue.py","gpu_e5_probe.py","gpu_e5_query_lora.py"}
    for entry in proc.iterdir():
        if not entry.name.isdigit(): continue
        try: words=[w.decode(errors="replace") for w in (entry/"cmdline").read_bytes().split(b"\0") if w]
        except OSError: continue
        if any(Path(w).name in names for w in words) and any(w in words for w in ("train","test","encode","evaluate","score-test","score-dev")):
            return False
    return True


def restore_model(plan,allow_download):
    import gpu_e5_probe as e5
    args=argparse.Namespace(run_dir=BASE/"runs/e5_probe_v1")
    receipt=plan["public_model"]; snapshot=Path(receipt["snapshot_path"])
    need(receipt["model"]==e5.MODEL and receipt["revision"]==e5.REVISION and snapshot.name==e5.REVISION)
    if not all((snapshot/n).is_file() for n in receipt["files"]):
        need(allow_download,3)
        from huggingface_hub import snapshot_download
        from huggingface_hub.utils import disable_progress_bars
        disable_progress_bars()
        os.environ.pop("HF_HUB_OFFLINE",None); os.environ.pop("TRANSFORMERS_OFFLINE",None)
        need(snapshot.parent.name=="snapshots" and snapshot.parent.parent.name=="models--intfloat--e5-base-v2")
        found=Path(snapshot_download(repo_id=e5.MODEL,revision=e5.REVISION,cache_dir=str(snapshot.parents[2]),
            allow_patterns=list(receipt["files"]),max_workers=2))
        need(found.resolve()==snapshot.resolve())
    for name,entry in receipt["files"].items(): verify(snapshot/name,entry)
    need(e5.verify_model(args)["files"]==receipt["files"])
    emit(pinned_public_cache_verified=1,weights_bytes=receipt["files"]["model.safetensors"]["size"])


def run(request):
    need(request["runtime"]==ACTIVE and request["ce_verified"]["runtime"]==ACTIVE
         and re.fullmatch(r"[a-f0-9]{64}",request["ce_verified"]["sha256"]))
    need(gpu_idle_processes(),8)
    os.environ["USE_TF"]="0"; os.environ["HF_HUB_DISABLE_PROGRESS_BARS"]="1"
    # Data/source staging involves no GPU inference and skips identical old code.
    plan_path=BASE/"source"/STAGE
    if not plan_path.exists(): stage_assets(Path(request.get("parts_dir","/content")),request["plan_fingerprint"])
    plan=read(plan_path); unsigned(plan); need(plan["fingerprint"]==request["plan_fingerprint"])
    for name,expected in plan["sources"].items(): need(sha(BASE/"source"/name)==expected)
    need(sha(BASE/"source"/LAUNCHER)==plan["wrappers"][LAUNCHER])
    sys.path.insert(0,str(BASE/"source")); os.chdir(BASE/"source")
    import torch
    need(torch.cuda.is_available() and re.search(r"\bT4\b",torch.cuda.get_device_name(0)),5)
    emit(active_t4_verified=1)
    restore_model(plan,request.get("restore_model",False))
    import gpu_e5_query_lora as lora
    lora.ge.libs()
    args=argparse.Namespace(e5_run=BASE/"runs/e5_probe_v1",seal_dir=BASE/"runs/e5_seal_v1")
    bundle=lora.verified_inputs(args,("fit","dev","test"))
    need(bundle["key"]["e5_fingerprint"]==plan["e5_fingerprint"] and bundle["key"]["seal_fingerprint"]==plan["seal_fingerprint"])
    emit(lora_resume2_preflight_passed=1,fit_queries=len(bundle["labels"]["fit"]),dev_queries=len(bundle["labels"]["dev"]))
    del bundle
    if request["mode"]=="check": return 0
    need(request["mode"]=="run",2)
    run_dir=BASE/"runs/e5_query_lora_resume2_v1"; logs=BASE/"e5_lora_resume2_logs"; logs.mkdir(exist_ok=True)
    command=[sys.executable,"-u","gpu_e5_query_lora.py","--e5-run",str(args.e5_run),"--seal-dir",str(args.seal_dir),
             "--run-dir",str(run_dir),"--device","cuda","--precision","fp16"]
    for phase in ("train","test"):
        selection=run_dir/"selection.json"
        if phase=="train" and selection.exists(): continue
        if phase=="test":
            need(selection.exists(),3)
            if not read(selection)["accepted"]: emit(lora_rejected=1); break
            if (run_dir/"test_e5_lora_pool_scores.npz").exists(): continue
        argv=command+[phase]
        if phase=="train" and run_dir.exists() and any(run_dir.iterdir()):
            need((run_dir/"checkpoints/last.pt").is_file(),3); argv.append("--resume")
        with (logs/(phase+".log")).open("a",encoding="utf-8") as log:
            child=subprocess.Popen(argv,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            for line in child.stdout:
                log.write(line); log.flush()
                try: event=json.loads(line)
                except ValueError: continue
                if isinstance(event,dict) and all(type(v) in (int,float) for v in event.values()): emit(**event)
            need(child.wait()==0,1)
    emit(lora_resume2_pipeline_complete=1); return 0


def main(request=None):
    try:
        if request is None:
            p=argparse.ArgumentParser(description=__doc__); p.add_argument("--stage-only",action="store_true")
            p.add_argument("--parts-dir",type=Path,default=Path("/content")); args=p.parse_args()
            need(args.stage_only,2)
            value=read(args.parts_dir/UPLOAD); unsigned(value)
            stage_assets(args.parts_dir,value["plan"]["fingerprint"]); return 0
        return run(request)
    except Error as e: code=e.code
    except Exception as e: code=getattr(e,"code",1)
    emit(error_code=code); return code


if __name__=="__main__": sys.exit(main(globals().get("LORA_RESUME2_REQUEST")))
