"""Resume2 T4 LoRA queue + minimal numeric-asset prefetch pack (NEW wrappers only).

    python colab_e5_lora_resume2_queue.py plan
    python colab_e5_lora_resume2_queue.py pack
    # Existing original archives may be restored directly; no new pack is needed.
    # Optional future packs use32MiB parts for the REST/base64 payload ceiling.
    python colab_e5_lora_resume2_queue.py run --restore-model
    python colab_e5_lora_resume2_queue.py run --once
    python colab_e5_lora_resume2_queue.py self-test

plan reads JSON receipts, source bytes and file STATs only: no arrays/vocabulary,
datasets or archives. pack is Root's explicit future action: streams numeric
files against their receipt hashes, builds a private tar/chunks, no network.
run guards active_gpu.json AND the actual status for the exact reviewed resume2
assignment/T4. It waits for LOCAL full CE test SHA/size/remote_verified+report
proof and T4 IDLE, then runs remote check followed by the unchanged LoRA engine.
No final_pipeline receipt/CSV dependency; detached CPU inference is independent.
No run/new/stop/allocation/purchase commands, no raw CLI output/token logging.

--restore-model explicitly authorizes the remote helper to restore ONLY the
pinned public E5 snapshot AFTER the CE gate, preserving all original receipts.
Without it missing HF files stop cleanly. Run/backup have NEW directories and
marker records active assignment+verified CE export hash. No blind relaunch.
Root must review/start this; import/self-test has no real data/network/jobs.
"""
from __future__ import annotations
import argparse
import contextlib
import gzip
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
ACTIVE={"session":"final-gpu-resume2-20261120","assignment_id":"gpu-t4-s-usw4a1-1g74dzgabbwsl","hardware":"T4"}
BASE="/content/final_gpu_20261120"
MODEL="intfloat/e5-base-v2"; REVISION="f52bf8ec8c7124536f0efb74aca902b2995e5bcd"
WEIGHT="d0d559c47d5f71b1d280b13b62a2657f3e3bc70c0786f9ab91a36545e6a8f693"
LAUNCHER="colab_e5_query_lora_resume2_train.py"
BACKUP="colab_e5_lora_resume2_backup.py"
STAGE="e5_lora_resume2_stage.json"
UPLOAD="e5_lora_resume2_upload.json"
OLD_SOURCES=("gpu_e5_query_lora.py","GPU_E5_QUERY_LORA_PLAN.json","gpu_e5_adapter.py","gpu_e5_probe.py","gpu_experiment.py","common.py")
PART_SIZE=32*1024**2


class Error(Exception):
    def __init__(self,code): self.code=int(code)


def need(v,code=7):
    if not v: raise Error(code)


def emit(**v):
    need(all(type(x) in (int,float) for x in v.values()))
    print(json.dumps(v,sort_keys=True,allow_nan=False),flush=True)


def read(path): return json.loads(Path(path).read_text(encoding="utf-8-sig"))
def sig(v): return hashlib.sha256(json.dumps(v,sort_keys=True).encode()).hexdigest()
def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(4<<20),b""): h.update(b)
    return h.hexdigest()


def atomic(path,value):
    path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_name(path.name+".tmp")
    tmp.write_text(json.dumps(value,sort_keys=True,indent=2,allow_nan=False),encoding="utf-8"); os.replace(tmp,path)


def unsigned(v):
    value=dict(v); fp=value.pop("fingerprint",None); need(fp==sig(value)); return fp


def runtime(path):
    v=read(path); result={n:v[n] for n in ACTIVE}; need(result==ACTIVE,8); return result


class Transport:
    def __init__(self,args,runner=None): self.args=args; self.runner=runner or subprocess.run
    def raw(self,argv,**kwargs):
        try:
            return self.runner(argv,stdin=subprocess.DEVNULL,capture_output=True,text=True,encoding="utf-8",
                errors="replace",shell=False,timeout=kwargs.pop("timeout",60),**kwargs)
        except (OSError,subprocess.TimeoutExpired): raise Error(3)
    def guard(self):
        active=runtime(self.args.active_gpu)
        result=self.raw(["wsl","-d","Ubuntu","--","/home/pure3/.local/bin/colab","status","--session",active["session"]])
        if result.returncode:
            gone=re.search(r"session[^\n]*(?:not found|expired|terminated|does not exist)",result.stdout+result.stderr,re.I)
            raise Error(8 if gone else 3)
        need(active["assignment_id"] in result.stdout and "Hardware: T4" in result.stdout,8)
        return active,bool(re.search(r"\bStatus:\s*IDLE\b",result.stdout))
    def execute(self,request):
        _,idle=self.guard(); need(idle,8)
        source=(ROOT/LAUNCHER).read_bytes().decode("utf-8"); marker="from __future__ import annotations"
        need(source.count(marker)==1)
        payload=source.replace(marker,marker+"\nLORA_RESUME2_REQUEST = "+repr(request),1)
        from colab_transport import wsl_path
        with tempfile.TemporaryDirectory(prefix="lora_resume2_exec_") as tmp:
            path=Path(tmp)/"launch.py"; path.write_text(payload,encoding="utf-8")
            result=self.raw(["wsl","-d","Ubuntu","--","/home/pure3/.local/bin/colab","exec","--session",ACTIVE["session"],
                "--timeout","14400","-f",wsl_path(path)],timeout=14500)
        # Forward ONLY numeric JSON events; never CLI banners/stderr/secrets.
        for line in result.stdout.splitlines():
            try: v=json.loads(line)
            except ValueError: continue
            if isinstance(v,dict) and v and all(type(x) in (int,float) for x in v.values()): emit(**v)
        need(result.returncode==0,3)


def build_plan(args):
    old=read(args.old_stage); need(set(old["sources"])==set(OLD_SOURCES))
    prepared=read(args.e5_run/"prepared.json"); unsigned(prepared)
    seal=read(args.seal_dir/"seal.json"); unsigned(seal)
    download=read(args.e5_run/"model/download.json")
    need(prepared["model"]==download["model"]==MODEL and prepared["revision"]==download["revision"]==REVISION)
    need(download["files"]["model.safetensors"]=={"sha256":WEIGHT,"size":437955512}
         and seal["e5_meta"]["fingerprint"]==prepared["fingerprint"] and seal["e5_meta"]["model_files"]==prepared["model_files"]==download["files"]
         and seal["audit_sealed"] is False and set(seal["splits"])=={"products","fit","dev","test"}
         and set(seal["pools"])=={"dev","test"})
    files={}
    def add(local,relative,expected=None):
        p=PurePosixPath(relative); need(not p.is_absolute() and ".." not in p.parts and "\\" not in relative and ":" not in relative)
        need(local.is_file() and not local.is_symlink(),3)
        # Only code/JSON metadata are read here; numeric arrays use receipt SHA+STAT.
        digest=expected or sha(local)
        need(re.fullmatch(r"[a-f0-9]{64}",digest))
        files[relative]={"local":str(local.resolve()),"sha256":digest,"size":local.stat().st_size}
    for name,expected in old["sources"].items():
        need(sha(ROOT/name)==expected); add(ROOT/name,"source/"+name,expected)
    for name,expected in prepared["code_hashes"].items(): need(old["sources"][name]==expected)
    add(ROOT/LAUNCHER,"source/"+LAUNCHER)
    add(args.e5_run/"prepared.json","runs/e5_probe_v1/prepared.json")
    add(args.e5_run/"model/download.json","runs/e5_probe_v1/model/download.json")
    need(set(prepared["artifacts"])=={"products.npz","fit.npz","dev.npz","test.npz","dev_labels.npz"})
    for name,expected in prepared["artifacts"].items(): add(args.e5_run/"prepared"/name,"runs/e5_probe_v1/prepared/"+name,expected)
    for split in ("products","dev"):
        v=read(args.e5_run/"vectors"/(split+".json"))
        need(v["key"]["prepared"]==prepared["fingerprint"] and v["key"]["weights_sha256"]==WEIGHT
             and v["sha256"]==seal["splits"][split]["vector_sha256"] and v["dimension"]==768)
        add(args.e5_run/"vectors"/(split+".json"),"runs/e5_probe_v1/vectors/"+split+".json")
    add(args.seal_dir/"seal.json","runs/e5_seal_v1/seal.json")
    need(set(seal["files"])=={"labels.npz","order.npz","pool_dev.npz","pool_test.npz",
           "vectors_products.npy","vectors_fit.npy","vectors_dev.npy","vectors_test.npy"})
    for name,expected in seal["files"].items():
        add(args.seal_dir/name,"runs/e5_seal_v1/"+name,expected["sha256"])
        need(files["runs/e5_seal_v1/"+name]["size"]==expected["size"])
    aliases={"runs/e5_probe_v1/vectors/"+s+".npy":{"target":"runs/e5_seal_v1/vectors_"+s+".npy",
              **seal["files"]["vectors_"+s+".npy"]} for s in ("products","dev")}
    wrappers={n:sha(ROOT/n) for n in (Path(__file__).name,BACKUP,LAUNCHER)}
    plan={"version":1,"runtime":runtime(args.active_gpu),"remote_base":BASE,"sources":old["sources"],"wrappers":wrappers,
          "e5_fingerprint":prepared["fingerprint"],"seal_fingerprint":seal["fingerprint"],"files":files,"aliases":aliases,
          "public_model":download,"public_model_cache_must_be_restored":True,"data_json_required":False}
    plan["fingerprint"]=sig(plan); return plan


def plan_command(args):
    value=build_plan(args)
    if args.plan.exists(): need(read(args.plan)==value,4)
    else: atomic(args.plan,value)
    emit(staging_plan_ready=1,files=len(value["files"]),aliases=len(value["aliases"]),
         upload_bytes=sum(v["size"] for v in value["files"].values()),public_model_bytes=sum(v["size"] for v in value["public_model"]["files"].values()))


def pack_command(args):
    plan=read(args.plan); unsigned(plan)
    for name,expected in {**plan["sources"],**plan["wrappers"]}.items(): need(sha(ROOT/name)==expected)
    args.parts_dir.mkdir(parents=True,exist_ok=True)
    manifest=args.parts_dir/UPLOAD
    if manifest.exists():
        v=read(manifest); unsigned(v); need(v["plan"]["fingerprint"]==plan["fingerprint"],4)
        for part in v["parts"]:
            p=args.parts_dir/part["name"]; need(p.stat().st_size==part["size"] and sha(p)==part["sha256"])
        emit(prefetch_pack_already_verified=1,parts=len(v["parts"])); return
    with tempfile.TemporaryDirectory(prefix="lora_pack_",dir=args.parts_dir) as temp:
        archive=Path(temp)/"assets.tar.gz"
        entries={name:Path(v["local"]) for name,v in plan["files"].items()}
        entries["source/"+STAGE]=args.plan
        with archive.open("wb") as f,gzip.GzipFile(filename="",mode="wb",fileobj=f,mtime=0,compresslevel=1) as gz:
            with tarfile.open(fileobj=gz,mode="w|") as bundle:
                for name,path in sorted(entries.items()):
                    expected=plan["files"].get(name)
                    need(not path.is_symlink() and path.is_file(),3)
                    if expected: need(path.stat().st_size==expected["size"] and sha(path)==expected["sha256"])
                    info=tarfile.TarInfo(name); info.size=path.stat().st_size; info.mode=0o600
                    with path.open("rb") as src: bundle.addfile(info,src)
                    if expected: need(sha(path)==expected["sha256"])
        parts=[]
        with archive.open("rb") as src:
            index=0
            while True:
                raw=src.read(PART_SIZE)
                if not raw: break
                name=f"e5_lora_resume2_assets.part{index:03d}"; target=args.parts_dir/name
                need(not target.exists(),4); target.write_bytes(raw)
                parts.append({"name":name,"sha256":hashlib.sha256(raw).hexdigest(),"size":len(raw)}); index+=1
        value={"version":1,"plan":plan,"archive_sha256":sha(archive),"archive_size":archive.stat().st_size,"parts":parts}
        value["fingerprint"]=sig(value); atomic(manifest,value)
    emit(prefetch_pack_ready=1,parts=len(parts),bytes=sum(v["size"] for v in parts))


def ce_ready(directory,active):
    path=directory/"test_scores.npz"
    required=(path,directory/"test_scores.json",directory/"checkpoint_manifest.remote.json",directory/"mirror_state.json")
    if not all(p.is_file() for p in required): return None
    state=read(required[3]); need(state["source"]["session"]==active["session"])
    observed=read(required[2])["files"].get(path.name); saved=state["files"].get(path.name)
    if not observed or not saved or observed["sha256"]!=saved["sha256"]: return None
    need(saved["remote_verified"]==1 and saved["size"]==observed["size"] and path.stat().st_size==observed["size"])
    digest=sha(path); report=read(required[1])
    need(digest==observed["sha256"]==report["export_sha256"] and report["queries"]==19858
         and re.fullmatch(r"[a-f0-9]{64}",report["checkpoint_sha256"]))
    return {"sha256":digest,"size":observed["size"],"checkpoint_sha256":report["checkpoint_sha256"],"runtime":active}


def run_queue(args,transport=None):
    from colab_final_pipeline import lease
    tr=transport or Transport(args); plan=read(args.plan); unsigned(plan)
    need(plan["runtime"]==runtime(args.active_gpu))
    for name,digest in {**plan["sources"],**plan["wrappers"]}.items(): need(sha(ROOT/name)==digest)
    args.state_dir.mkdir(parents=True,exist_ok=True)
    with lease(args.state_dir/"queue.lock"):
        marker=args.state_dir/"launched.json"; need(not marker.exists(),4)
        while True:
            active,idle=tr.guard(); ce=ce_ready(args.ce_backup_dir,active)
            emit(waiting_ce=int(ce is None),gpu_idle=int(idle))
            if args.once: return
            if ce is not None and idle: break
            time.sleep(args.interval)
        request={"plan_fingerprint":plan["fingerprint"],"runtime":active,"ce_verified":ce,
                 "restore_model":args.restore_model,"mode":"check"}
        tr.execute(request)  # staged files, public cache and real T4 preflight BEFORE launch marker
        atomic(marker,{"runtime":active,"verified_ce_test_export":ce,"stage_fingerprint":plan["fingerprint"],
                       "sources":plan["sources"],"wrappers":plan["wrappers"]})
        with (args.state_dir/"backup.log").open("ab") as log:
            subprocess.Popen([sys.executable,"-u",str(ROOT/BACKUP),"--active-gpu",str(args.active_gpu)],
                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        emit(lora_resume2_launching=1)
        tr.execute({**request,"mode":"run","restore_model":False})
        atomic(args.state_dir/"completed.json",{"stage_fingerprint":plan["fingerprint"],"runtime":active,"cli_complete":1})
        emit(lora_resume2_queue_complete=1)


def parser_for():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command",choices=("plan","pack","run","self-test"))
    p.add_argument("--active-gpu",type=Path,default=ROOT/"output/gpu_colab/active_gpu.json")
    p.add_argument("--plan",type=Path,default=ROOT/"output/gpu_colab"/STAGE)
    p.add_argument("--old-stage",type=Path,default=ROOT/"output/gpu_colab/e5_lora_stage.json")
    p.add_argument("--e5-run",type=Path,default=ROOT/"gpu_runs/e5_transfer_v1/runs/e5_probe_v1")
    p.add_argument("--seal-dir",type=Path,default=ROOT/"gpu_runs/e5_seal_v1")
    p.add_argument("--parts-dir",type=Path,default=ROOT/"output/e5_lora_resume2_prefetch")
    p.add_argument("--state-dir",type=Path,default=ROOT/"output/e5_query_lora_resume2_queue")
    p.add_argument("--ce-backup-dir",type=Path,default=ROOT/"output/swc200_resume2_backup")
    p.add_argument("--interval",type=float,default=45.)
    p.add_argument("--restore-model",action="store_true"); p.add_argument("--once",action="store_true")
    return p


def main(argv=None):
    try:
        args=parser_for().parse_args(argv)
        for n,v in vars(args).items():
            if isinstance(v,Path): setattr(args,n,v.expanduser().resolve())
        need(args.interval>=15,2)
        if args.command=="self-test": return self_test()
        {"plan":plan_command,"pack":pack_command,"run":run_queue}[args.command](args)
        return 0
    except Error as e: code=e.code
    except KeyboardInterrupt: emit(interrupted=1); return 130
    except Exception: code=1
    emit(error_code=code); return code


def self_test(): return synthetic_tests()


def synthetic_tests():
    import importlib.util
    import types
    from unittest.mock import patch
    checks=0
    def fails(call,code=7):
        try: call()
        except Error as e: need(e.code==code)
        else: raise Error(code)
    with tempfile.TemporaryDirectory(prefix="lora_resume2_synthetic_") as temporary:
        root=Path(temporary); e5=root/"e5"; seal=root/"seal"; e5.mkdir(); seal.mkdir()
        (e5/"model").mkdir(); (e5/"prepared").mkdir(); (e5/"vectors").mkdir()
        active=root/"active.json"; atomic(active,ACTIVE)
        old=root/"old.json"; sources={n:sha(ROOT/n) for n in OLD_SOURCES}; atomic(old,{"sources":sources})
        model={"model":MODEL,"revision":REVISION,"snapshot_path":"/root/.cache/huggingface/hub/models--intfloat--e5-base-v2/snapshots/"+REVISION,
               "files":{"model.safetensors":{"sha256":WEIGHT,"size":437955512},"config.json":{"sha256":"c"*64,"size":1}}}
        atomic(e5/"model/download.json",model)
        artifacts={}
        for name in ("products.npz","fit.npz","dev.npz","test.npz","dev_labels.npz"):
            (e5/"prepared"/name).write_bytes(b"synthetic tokens"); artifacts[name]=sha(e5/"prepared"/name)
        prepared={"model":MODEL,"revision":REVISION,"model_files":model["files"],"artifacts":artifacts,
                  "code_hashes":{n:sources[n] for n in ("common.py","gpu_e5_probe.py","gpu_experiment.py")}}
        prepared["fingerprint"]=sig(prepared); atomic(e5/"prepared.json",prepared)
        seal_files={}
        for name in ("labels.npz","order.npz","pool_dev.npz","pool_test.npz","vectors_products.npy","vectors_fit.npy","vectors_dev.npy","vectors_test.npy"):
            (seal/name).write_bytes(("synthetic "+name).encode())
            seal_files[name]={"sha256":sha(seal/name),"size":(seal/name).stat().st_size}
        sealed={"e5_meta":{"fingerprint":prepared["fingerprint"],"model_files":model["files"]},"audit_sealed":False,
            "splits":{s:{"vector_sha256":seal_files["vectors_"+s+".npy"]["sha256"]} for s in ("products","fit","dev","test")},
            "pools":["dev","test"],"files":seal_files}
        sealed["fingerprint"]=sig(sealed); atomic(seal/"seal.json",sealed)
        for split in ("products","dev"):
            atomic(e5/"vectors"/(split+".json"),{"key":{"prepared":prepared["fingerprint"],"weights_sha256":WEIGHT},
                "sha256":seal_files["vectors_"+split+".npy"]["sha256"],"dimension":768})
        args=argparse.Namespace(old_stage=old,e5_run=e5,seal_dir=seal,active_gpu=active,plan=root/"plan.json",parts_dir=root/"parts",
            state_dir=root/"queue",ce_backup_dir=root/"ce",restore_model=True,once=False,interval=45.)
        plan=build_plan(args); need(len(plan["files"])==25 and len(plan["aliases"])==2 and plan["data_json_required"] is False); checks+=1
        atomic(args.plan,plan)
        with patch(__name__+".PART_SIZE",8192),contextlib.redirect_stdout(io.StringIO()): pack_command(args)
        upload=read(args.parts_dir/UPLOAD); unsigned(upload)
        need(len(upload["parts"])>1 and all(p["size"]<=8192 for p in upload["parts"])); checks+=1
        with contextlib.redirect_stdout(io.StringIO()): pack_command(args)
        need(read(args.parts_dir/UPLOAD)==upload); checks+=1
        spec=importlib.util.spec_from_file_location("_lora_resume2_remote_test",ROOT/LAUNCHER)
        remote=importlib.util.module_from_spec(spec); spec.loader.exec_module(remote)
        remote_base=root/"remote"
        with contextlib.redirect_stdout(io.StringIO()): remote.stage_assets(args.parts_dir,plan["fingerprint"],remote_base)
        need(sha(remote_base/"runs/e5_probe_v1/vectors/products.npy")==seal_files["vectors_products.npy"]["sha256"]); checks+=1
        code_path=remote_base/"source/gpu_e5_query_lora.py"; before=sha(code_path)
        with contextlib.redirect_stdout(io.StringIO()): remote.stage_assets(args.parts_dir,plan["fingerprint"],remote_base)
        need(sha(code_path)==before); checks+=1
        # Existing mismatched frozen engine is never overwritten.
        code_path.write_bytes(b"existing different source")
        try: remote.stage_assets(args.parts_dir,plan["fingerprint"],remote_base)
        except remote.Error as e: need(e.code==7)
        else: raise Error(7)
        need(code_path.read_bytes()==b"existing different source"); checks+=1
        # Guard uses the active JSON AND actual assignment/T4, never allocation.
        calls=[]
        def runner(argv,**kwargs):
            calls.append(argv)
            if argv[5]=="status": return types.SimpleNamespace(returncode=0,stdout=ACTIVE['assignment_id']+' Hardware: T4 Status: IDLE',stderr='')
            need(argv[5]=="exec")
            return types.SimpleNamespace(returncode=0,stdout='private_token=not_logged\n{"mock_remote_event":1}\n',stderr='private')
        transport=Transport(args,runner); need(transport.guard()==(ACTIVE,True)); checks+=1
        with contextlib.redirect_stdout(io.StringIO()) as events: transport.execute({"synthetic":1})
        need(events.getvalue().strip()=='{"mock_remote_event": 1}' and all(c[5] in ("status","exec") for c in calls)); checks+=1
        atomic(active,{**ACTIVE,"assignment_id":"wrong"}); fails(transport.guard,8); atomic(active,ACTIVE); checks+=1
        wrong=lambda *a,**k:types.SimpleNamespace(returncode=0,stdout=ACTIVE['assignment_id']+' Hardware: CPU Status: IDLE',stderr='')
        fails(Transport(args,wrong).guard,8); checks+=1
        args.ce_backup_dir.mkdir(); ce_file=args.ce_backup_dir/"test_scores.npz"; ce_file.write_bytes(b"synthetic complete CE export")
        entry={"sha256":sha(ce_file),"size":ce_file.stat().st_size}
        atomic(args.ce_backup_dir/"test_scores.json",{"export_sha256":entry["sha256"],"queries":19858,"checkpoint_sha256":"0b"+"1"*62})
        atomic(args.ce_backup_dir/"checkpoint_manifest.remote.json",{"files":{"test_scores.npz":entry}})
        atomic(args.ce_backup_dir/"mirror_state.json",{"source":{"session":ACTIVE["session"]},"files":{"test_scores.npz":{**entry,"remote_verified":1}}})
        proof=ce_ready(args.ce_backup_dir,ACTIVE); need(proof["sha256"]==entry["sha256"] and proof["runtime"]==ACTIVE); checks+=1
        # Full CE + IDLE launches exactly once; NO final receipt/CSV exists or is read.
        class Fake:
            def __init__(self): self.requests=[]
            def guard(self): return ACTIVE,True
            def execute(self,request): self.requests.append(request)
        fake=Fake(); launches=[]
        with patch.object(subprocess,"Popen",side_effect=lambda *a,**k:launches.append(a) or types.SimpleNamespace(pid=1)),contextlib.redirect_stdout(io.StringIO()):
            run_queue(args,fake)
        marker=read(args.state_dir/"launched.json")
        need(marker["runtime"]==ACTIVE and marker["verified_ce_test_export"]["sha256"]==entry["sha256"]
             and len(fake.requests)==2 and [v["mode"] for v in fake.requests]==["check","run"]
             and fake.requests[0]["restore_model"] is True and fake.requests[1]["restore_model"] is False and len(launches)==1); checks+=1
        fails(lambda:run_queue(args,fake),4); checks+=1
        args.state_dir=root/"probe"; args.ce_backup_dir=root/"not_ready"; args.once=True
        fake=Fake()
        with contextlib.redirect_stdout(io.StringIO()): run_queue(args,fake)
        need(not fake.requests and not (args.state_dir/"launched.json").exists()); checks+=1
        # Backup delegates only to the frozen verified streaming mirror, using active runtime.
        import colab_e5_lora_resume2_backup as backup
        bargs=argparse.Namespace(active_gpu=active,local_dir=root/"backup",once=True)
        seen=[]
        def fake_watch(values):
            seen.append(values)
            t=backup.sync.Transport(values,run=lambda *a,**k:types.SimpleNamespace(returncode=0,stdout='checkpoint_manifest.json',stderr=''))
            t.call('ls','/synthetic')
            return 0
        with patch.object(backup.sync,"watch",side_effect=fake_watch): need(backup.watch(bargs,runner)==0)
        need(seen[0].session==ACTIVE['session'] and seen[0].remote_run.endswith('e5_query_lora_resume2_v1') and seen[0].last_interval==300); checks+=1
    emit(self_test_passed=1,checks=checks)
    return 0


if __name__=="__main__": sys.exit(main())
