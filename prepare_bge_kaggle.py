"""PM-only BGE packaging. Explicit stage is local; self-test uses fabricated files.

No acquisition/upload/job command runs from this utility. The generated wrapper
contains a future PM-authorized bootstrap, never executed by staging/self-test.
"""
from __future__ import annotations
import argparse, ast, base64, contextlib, hashlib, importlib.metadata, inspect, io, json, math, os
from pathlib import Path, PurePosixPath
import re, shutil, signal, stat, subprocess, sys, tempfile, threading, time, traceback, zipfile, zlib
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
APPROVED_CHILD_SHA="a0a98747a534ea01fd71d6469d7a4acf82da2320c8e32bffb43a895989e1c886"
APPROVED_PLAN_SHA="409cbbd3039941dfdd038bfa94faf3b9060294bfa8ffe959830d7163a8ecb50b"
RANK_PACK_SHA="f1a1e2526e803c19a233c7ab3b8ba9141249668e9bfa3db3060325757a9f967f"
MODEL="BAAI/bge-reranker-base"
REVISION="2cfc18c9415c912f9d8155881c133215df768a70"
WEIGHTS_SHA="ced967c45fd1902eb92716c9ceeca7c95a936770ea9db611f5a841b926e33fbd"
WEIGHTS_SIZE=1112206140
PINS={"transformers":"4.57.3","huggingface-hub":"0.36.2","tokenizers":"0.22.2","safetensors":"0.8.0"}
ASSET_PINS={
    "config.json":{"size":799,"sha256":"289adf7ada1eb6b4afa7589a48a032d45a076cf2e46dcdb3b4cabc33be14f708"},
    "tokenizer.json":{"size":17098107,"sha256":"9eb652ac4e40cc093272bbbe0f55d521cf67570060227109b5cdc20945a4489e"},
    "tokenizer_config.json":{"size":443,"sha256":"a1d6bc8734a6f635dc158508bef000f8e2e5a759c7d92f984b2c86e5ff53425b"},
    "special_tokens_map.json":{"size":279,"sha256":"d5469a60db23249c7f8945013d78df30b44b6bf686c6bb4740f4223f77b1b535"}}
OPTIONAL_SPM={"size":5069051,"sha256":"cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865"}
PREPARED_FILES={"documents.npz","fit.npz","dev.npz","test.npz","order.npz","incumbent_dev.npz",
    "incumbent_test.npz","compatibility.json","incumbent.json","model_metadata.json"}
KERNEL_ID="pure30101/data304-bge-rerank-20261123"
DATASET_ID="pure30101/data304-bge-private-inputs-20261123"
CODE_NAME="kaggle_bge_rerank.py"
CHILD_SECONDS=14100
OUTER_SECONDS=14400
ACTIVE_PROCESS=None


class Error(Exception):
    def __init__(self,code=7): self.code=code

def require(value,code=7):
    if not value: raise Error(code)

def emit(**values):
    require(all(type(v) in (int,float) and math.isfinite(v) for v in values.values()))
    print(json.dumps(values,sort_keys=True),flush=True)

def sha(path):
    value=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""): value.update(block)
    return value.hexdigest()

def sha_bytes(value): return hashlib.sha256(value).hexdigest()
def signature(value): return sha_bytes(json.dumps(value,sort_keys=True).encode())
def read(path): return json.loads(Path(path).read_bytes())
def valid_sha(value): return type(value) is str and re.fullmatch("[a-f0-9]{64}",value) is not None
def record(path): return {"size":Path(path).stat().st_size,"sha256":sha(path)}

def verify(path,item,allow_symlink=False):
    path=Path(path)
    require(set(item)=={"size","sha256"} and type(item["size"]) is int and item["size"]>=0
        and valid_sha(item["sha256"]) and path.is_file() and (allow_symlink or not path.is_symlink()))
    require(record(path)==item)

def atomic_bytes(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+".tmp")
    require(not temporary.exists())
    with temporary.open("xb") as stream: stream.write(value);stream.flush();os.fsync(stream.fileno())
    os.replace(temporary,path)

def atomic_json(path,value): atomic_bytes(path,(json.dumps(value,sort_keys=True,indent=2)+"\n").encode())

def validate_metadata(metadata):
    require(metadata["version"]==1 and metadata["model"]==MODEL and metadata["revision"]==REVISION)
    files=metadata["files"];required=set(ASSET_PINS)|{"model.safetensors"}
    require(required<=set(files)<=required|{"sentencepiece.bpe.model"})
    require(all(files[n]==v for n,v in ASSET_PINS.items())
        and files["model.safetensors"]=={"size":WEIGHTS_SIZE,"sha256":WEIGHTS_SHA})
    if "sentencepiece.bpe.model" in files: require(files["sentencepiece.bpe.model"]==OPTIONAL_SPM)
    return files

def validate_prepared(root,expected_sha,extra_files=()):
    """Verify sealed opaque files/metadata only; never load numeric arrays or parents."""
    root=Path(root);require(valid_sha(expected_sha) and root.is_dir() and not root.is_symlink())
    require({p.name for p in root.iterdir()}==PREPARED_FILES|{"prepared.json"}|set(extra_files))
    require(all(p.is_file() and not p.is_symlink() for p in root.iterdir()))
    require(sha(root/"prepared.json")==expected_sha)
    manifest=read(root/"prepared.json");body=dict(manifest);fingerprint=body.pop("fingerprint")
    require(signature(body)==fingerprint and body["version"]==1 and body["kind"]=="ce_bge_prepared_v1"
        and body["code_sha256"]==APPROVED_CHILD_SHA and body["plan_sha256"]==APPROVED_PLAN_SHA
        and body["rank_pack_manifest_sha256"]==RANK_PACK_SHA and body["pins"]==PINS
        and body["counts"]=={"products":50000,"fit":16000,"dev":2000,"test":19858}
        and body["fresh_bge_arrays"] is True and body["audit_used"] is False and body["test_labels"] is False
        and body["heldout_labels_used_for_negatives"] is False and set(body["files"])==PREPARED_FILES)
    for name,item in body["files"].items(): verify(root/name,item)
    require(body["model_metadata_sha256"]==sha(root/"model_metadata.json")
        and body["tokenizer_proof_sha256"]==sha(root/"compatibility.json")
        and body["incumbent_sha256"]==sha(root/"incumbent.json"))
    metadata=read(root/"model_metadata.json");validate_metadata(metadata)
    proof=read(root/"compatibility.json")
    require(proof["kind"]=="fresh_bge_xlmr_packing_v1" and proof["model"]==MODEL and proof["revision"]==REVISION
        and proof["code_sha256"]==APPROVED_CHILD_SHA and proof["plan_sha256"]==APPROVED_PLAN_SHA
        and proof["model_metadata_sha256"]==body["model_metadata_sha256"] and proof["pins"]==PINS
        and proof["reuse_bert_arrays"] is False and proof["reuse_e5_arrays"] is False)
    # All other split/token/packing invariants are independently checked by the
    # frozen data-only child loader before any GPU model quality operation.
    return manifest,metadata

def make_zip(root,path,expected_sha):
    validate_prepared(root,expected_sha);root=Path(root);path=Path(path)
    temporary=path.with_name(path.name+".tmp");require(not path.exists() and not temporary.exists())
    with zipfile.ZipFile(temporary,"x",compression=zipfile.ZIP_DEFLATED,allowZip64=True) as archive:
        for name in sorted(PREPARED_FILES|{"prepared.json"}):
            info=zipfile.ZipInfo(name,date_time=(1980,1,1,0,0,0));info.create_system=3
            info.external_attr=(stat.S_IFREG|0o600)<<16;info.compress_type=zipfile.ZIP_DEFLATED
            with (root/name).open("rb") as source,archive.open(info,"w",force_zip64=True) as target:
                shutil.copyfileobj(source,target,1024*1024)
    validate_prepared(root,expected_sha)
    os.replace(temporary,path);return record(path)

def extract_zip(path,destination,expected_sha):
    """Only the exact flat eleven regular files; verify before atomic publication."""
    path=Path(path);destination=Path(destination);require(not destination.exists())
    destination.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(path) as archive:
        items=archive.infolist();names=[x.filename for x in items]
        require(len(names)==11 and len(set(names))==11 and set(names)==PREPARED_FILES|{"prepared.json"})
        for item in items:
            name=item.filename;mode=item.external_attr>>16
            require(name==PurePosixPath(name).name and "\\" not in name and not item.is_dir()
                and not (item.flag_bits&1) and stat.S_IFMT(mode) in (0,stat.S_IFREG))
        # Manifest first: bound every declared uncompressed size before extraction.
        entry=archive.getinfo("prepared.json");require(0<entry.file_size<=8*1024*1024)
        raw=archive.read(entry);require(sha_bytes(raw)==expected_sha)
        manifest=json.loads(raw);require(set(manifest["files"])==PREPARED_FILES)
        for name,item in manifest["files"].items(): require(archive.getinfo(name).file_size==item["size"])
        with tempfile.TemporaryDirectory(prefix=".bge_extract_",dir=destination.parent) as tmp:
            target=Path(tmp)
            for item in items:
                with archive.open(item) as source,(target/item.filename).open("xb") as output:
                    shutil.copyfileobj(source,output,1024*1024)
            validate_prepared(target,expected_sha);target.rename(destination)
    return destination

def find_payload(input_root,working,expected_sha):
    """Resolve one dataset mount, allowing Kaggle's ZIP or auto-extracted form."""
    input_root=Path(input_root);working=Path(working)
    mounts=[p for p in input_root.iterdir() if p.is_dir() and not p.is_symlink()]
    matches=[]
    for mount in mounts:
        roots=[p.parent for p in mount.rglob("prepared.json") if p.is_file() and not p.is_symlink() and sha(p)==expected_sha]
        archives=[]
        for path in mount.rglob("*.zip"):
            require(not path.is_symlink())
            with zipfile.ZipFile(path) as z:
                infos=[x for x in z.infolist() if x.filename=="prepared.json"]
                if len(infos)==1 and 0<infos[0].file_size<=8*1024*1024 and sha_bytes(z.read(infos[0]))==expected_sha:
                    archives.append(path)
        if roots or archives: matches.append((roots,archives))
    require(len(matches)==1,8);roots,archives=matches[0]
    require(len(roots)<=1 and len(archives)<=1,8)
    if archives:
        target=extract_zip(archives[0],working/"bge_payload",expected_sha)
        if roots:
            extras=set()
            if archives[0].parent==roots[0]: extras.add(archives[0].name)
            if (roots[0]/"dataset-metadata.json").exists():
                require(read(roots[0]/"dataset-metadata.json")==dataset_metadata());extras.add("dataset-metadata.json")
            validate_prepared(roots[0],expected_sha,extras)
        return target
    validate_prepared(roots[0],expected_sha);return roots[0]

def kernel_metadata():
    return {"id":KERNEL_ID,"title":"data304 bge rerank 20261123","code_file":CODE_NAME,
        "language":"python","kernel_type":"script","is_private":True,"enable_gpu":True,
        "enable_tpu":False,"enable_internet":True,"dataset_sources":[DATASET_ID],
        "competition_sources":[],"kernel_sources":[],"model_sources":[]}

def dataset_metadata():
    return {"id":DATASET_ID,"title":"data304 bge private inputs 20261123","licenses":[{"name":"unknown"}]}

def restore_code(working,encoded_child,encoded_plan):
    directory=Path(working)/"bge_code";directory.mkdir(parents=True,exist_ok=True)
    result=[]
    for name,encoded,digest in (("gpu_ce_bge_rank.py",encoded_child,APPROVED_CHILD_SHA),
                              ("GPU_CE_BGE_PLAN.json",encoded_plan,APPROVED_PLAN_SHA)):
        raw=zlib.decompress(base64.b64decode(encoded,validate=True));require(sha_bytes(raw)==digest)
        path=directory/name
        if path.exists(): require(sha(path)==digest)
        else: atomic_bytes(path,raw)
        require(sha(path)==digest);result.append(path)
    return result

def kill_group(process):
    if process is None: return
    try:
        if os.name=="posix":
            # The launcher can already have exited while workers remain alive.
            os.killpg(process.pid,signal.SIGTERM)
            try: process.wait(timeout=2)
            except subprocess.TimeoutExpired: pass
            os.killpg(process.pid,signal.SIGKILL)
            process.wait(timeout=2)
        elif process.poll() is None:
            process.terminate()
            try: process.wait(timeout=2)
            except subprocess.TimeoutExpired: process.kill();process.wait(timeout=2)
    except ProcessLookupError: pass

def forward_numeric(stream):
    # Drop stderr and nonnumeric stdout entirely: never expose URL/error messages.
    while True:
        try: line=stream.readline(4097)
        except (OSError,ValueError): return
        if not line: return
        if len(line)>4096:
            while line and not line.endswith(b"\n"): line=stream.readline(4097)
            continue
        try:
            value=json.loads(line)
            if type(value) is dict and value and all(re.fullmatch("[A-Za-z][A-Za-z0-9_]{0,63}",k)
                    and type(v) in (int,float) and math.isfinite(v) for k,v in value.items()): emit(**value)
        except (ValueError,TypeError,OverflowError): pass

def run_bounded(argv,deadline,env=None):
    global ACTIVE_PROCESS
    require(time.monotonic()<deadline,124)
    flags={"start_new_session":True} if os.name=="posix" else {"creationflags":subprocess.CREATE_NEW_PROCESS_GROUP}
    process=subprocess.Popen(argv,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,env=env,**flags)
    ACTIVE_PROCESS=process;reader=threading.Thread(target=forward_numeric,args=(process.stdout,),daemon=True);reader.start()
    try:
        try: code=process.wait(timeout=max(.001,deadline-time.monotonic()))
        except subprocess.TimeoutExpired: kill_group(process);raise Error(124)
        reader.join(timeout=1);require(code==0,10);return code
    finally:
        kill_group(process);ACTIVE_PROCESS=None;process.stdout.close()

def launch_command(child,payload,snapshot,working,prepared_sha):
    return [sys.executable,"-m","torch.distributed.run","--standalone","--nnodes=1","--nproc_per_node=2",
        str(child),"train","--input-dir",str(payload),"--prepared-sha",prepared_sha,"--model-dir",str(snapshot),
        "--run-dir",str(Path(working)/"bge_run"),"--max-seconds",str(CHILD_SECONDS)]

def validate_completion(root,expected_sha):
    root=Path(root);completion=read(root/"completion.json");identity=read(root/"identity.json")
    selection=read(root/"selection.json")
    require(completion["identity"]==identity==selection["identity"]
        and identity["code_sha256"]==APPROVED_CHILD_SHA and identity["plan_sha256"]==APPROVED_PLAN_SHA
        and identity["model"]==MODEL and identity["revision"]==REVISION and identity["world_size"]==2
        and identity["prepared_sha256"]==expected_sha and identity["base_weights_sha256"]==WEIGHTS_SHA
        and identity["max_seconds"]==CHILD_SECONDS and completion["selection_sha256"]==sha(root/"selection.json"))
    history=selection["history"];require(len(history)==8 and [(x["epoch"],x["new_rrf_weight"]) for x in history]
        ==[(e,w) for e in (0,1) for w in (0,1,2,4)] and all(type(x["fused_r10"]) in (int,float)
        and math.isfinite(x["fused_r10"]) and 0<=x["fused_r10"]<=1 for x in history)
        and all(x["fused_r10"]==.7395 for x in history if x["new_rrf_weight"]==0))
    best=max(history,key=lambda x:x["fused_r10"]);accepted=best["fused_r10"]>.7395
    require(selection["best"]==best and selection["selected_epoch"]==best["epoch"]
        and selection["new_rrf_weight"]==best["new_rrf_weight"] and selection["accepted"] is accepted
        and completion["accepted"] is accepted and selection["baseline_r10"]==.7395
        and selection["audit_used"] is False and selection["test_tuning"] is False and selection["selection_biased_dev"] is True
        and selection["attempted"]==250 and type(selection["applied"]) is int and 0<=selection["applied"]<=250
        and selection["skipped"]==250-selection["applied"] and selection["updates"]==selection["applied"]
        and selection["schedule_max_updates"]==250)
    result={"completion_sha256":sha(root/"completion.json"),"selection_sha256":sha(root/"selection.json"),"accepted":accepted}
    if accepted:
        require(best["new_rrf_weight"] in (1,2,4) and sha(root/"best_model.pt")==selection["checkpoint_sha256"])
        configs=[];exports={}
        for split in ("dev","test"):
            proof=read(root/(split+"_export.json"));cfg=proof["scoring_config"]
            require(cfg["kind"]=="ce_bge_fixed_rrf_addition" and cfg["code_sha256"]==APPROVED_CHILD_SHA
                and cfg["plan_sha256"]==APPROVED_PLAN_SHA and cfg["prepared_sha256"]==expected_sha
                and cfg["selection_receipt_sha256"]==result["selection_sha256"] and cfg["topk"]==50
                and cfg["selected_checkpoint_sha256"]==selection["checkpoint_sha256"]
                and cfg["new_rrf_weight"]==best["new_rrf_weight"] and cfg["selected_epoch"]==best["epoch"]
                and cfg["dev_trial_count"]==8 and proof["test_labels_used"] is False)
            for key,name in (("source",split+"_scores.npz"),("fused","fused_"+split+"_scores.npz")):
                verify(root/name,proof[key]);exports[name]=proof[key]
            configs.append(cfg)
        require(configs[0]==configs[1]);result.update(checkpoint_sha256=selection["checkpoint_sha256"],exports=exports)
    else: require(not (root/"test_export.json").exists() and not (root/"test_scores.npz").exists())
    return result

def numeric_failure(error,stage,working=None):
    code=getattr(error,"code",1);code=code if type(code) is int and 0<code<=255 else 1
    proof={"error_code":code,"stage":stage,"exception_type":type(error).__name__,
        "frames":[{"source":Path(f.filename).name,"line":f.lineno} for f in traceback.extract_tb(error.__traceback__)]}
    if working is not None:
        try: atomic_json(Path(working)/"bge_bootstrap_error.json",proof)
        except Exception: pass
    emit(error_code=code,stage=stage);return code


BOOTSTRAP=r'''
def bootstrap():
    global ACTIVE_PROCESS
    started=time.monotonic();deadline=started+OUTER_SECONDS;working=Path("/kaggle/working");stage=0
    def expired():
        try:
            kill_group(ACTIVE_PROCESS)
            atomic_json(working/"bge_watchdog.json",{"deadline_exhausted":1,"outer_seconds":OUTER_SECONDS})
        finally: os._exit(124)
    watchdog=threading.Timer(OUTER_SECONDS,expired);watchdog.daemon=True;watchdog.start()
    try:
        stage=1
        child,plan=restore_code(working,ENCODED_CHILD,ENCODED_PLAN)
        payload=find_payload(Path("/kaggle/input"),working,EXPECTED_PREPARED_SHA)
        manifest,metadata=validate_prepared(payload,EXPECTED_PREPARED_SHA)
        require(manifest["fingerprint"]==EXPECTED_PREPARED_FINGERPRINT)
        for name in ("HF_HUB_DISABLE_TELEMETRY","HF_HUB_DISABLE_PROGRESS_BARS","HF_HUB_DISABLE_XET"):
            os.environ[name]="1"
        os.environ["HF_HUB_OFFLINE"]="0";os.environ["TRANSFORMERS_OFFLINE"]="0"
        os.environ["TOKENIZERS_PARALLELISM"]="false"
        stage=2
        mismatch=False
        for name,version in PINS.items():
            try: actual=importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError: actual=None
            mismatch=mismatch or actual!=version
        if mismatch:
            run_bounded([sys.executable,"-m","pip","install","--quiet","--disable-pip-version-check","--no-cache-dir"]
                +[name+"=="+version for name,version in PINS.items()],deadline-30)
        require(all(importlib.metadata.version(n)==v for n,v in PINS.items()),4)
        stage=3
        # Suppress library progress/error messages too, including embedded URLs.
        with open(os.devnull,"w") as sink,contextlib.redirect_stdout(sink),contextlib.redirect_stderr(sink):
            from huggingface_hub import snapshot_download
            from huggingface_hub.utils import disable_progress_bars
            disable_progress_bars()
            snapshot=Path(snapshot_download(repo_id=MODEL,revision=REVISION,allow_patterns=sorted(metadata["files"])))
        require(snapshot.name==REVISION)
        for name,item in validate_metadata(metadata).items(): verify(snapshot/name,item,allow_symlink=True)
        if (snapshot/"sentencepiece.bpe.model").exists(): verify(snapshot/"sentencepiece.bpe.model",OPTIONAL_SPM,allow_symlink=True)
        stage=4
        with open(os.devnull,"w") as sink,contextlib.redirect_stdout(sink),contextlib.redirect_stderr(sink):
            import torch
        require(torch.cuda.is_available() and torch.cuda.device_count()==2
            and all("T4" in torch.cuda.get_device_name(i) for i in range(2)),5)
        require(time.monotonic()+CHILD_SECONDS+30<=deadline,124)
        env=os.environ.copy();env.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1")
        argv=launch_command(child,payload,snapshot,working,EXPECTED_PREPARED_SHA)
        receipt={"version":1,"child_sha256":APPROVED_CHILD_SHA,"plan_sha256":APPROVED_PLAN_SHA,
            "packager_sha256":PACKAGER_SHA,"wrapper_sha256":sha(Path(__file__)),"kernel_metadata_sha256":KERNEL_METADATA_SHA,
            "prepared_sha256":EXPECTED_PREPARED_SHA,"prepared_fingerprint":manifest["fingerprint"],
            "declaration_sha256":DECLARATION_SHA,"dataset_id":DATASET_ID,"private_required":True,
            "model":MODEL,"revision":REVISION,"assets":metadata["files"],"pins":PINS,
            "torch":torch.__version__,"cuda":torch.version.cuda,"gpu_count":2,"argv":argv,
            "bootstrap_elapsed":time.monotonic()-started,"child_seconds":CHILD_SECONDS,"outer_seconds":OUTER_SECONDS}
        atomic_json(working/"bge_bootstrap_receipt.json",receipt)
        emit(bootstrap_complete=1,child_max_seconds=CHILD_SECONDS,gpu_count=2)
        run_bounded(argv,deadline-15,env)
        stage=5
        receipt.update(validate_completion(working/"bge_run",EXPECTED_PREPARED_SHA))
        receipt.update(process_returncode=0,total_elapsed=time.monotonic()-started)
        atomic_json(working/"bge_bootstrap_receipt.json",receipt)
        emit(wrapper_complete=1,accepted=int(receipt["accepted"]))
        return 0
    except KeyboardInterrupt: return numeric_failure(Error(130),stage,working)
    except Exception as error: return numeric_failure(error,stage,working)
    finally: kill_group(ACTIVE_PROCESS);watchdog.cancel()

if __name__=="__main__": sys.exit(bootstrap())
'''

RUNTIME_FUNCTIONS=(Error,require,emit,sha,sha_bytes,signature,read,valid_sha,record,verify,atomic_bytes,atomic_json,
    validate_metadata,validate_prepared,extract_zip,find_payload,dataset_metadata,restore_code,kill_group,forward_numeric,run_bounded,
    launch_command,validate_completion,numeric_failure)

def literal_assignments(source):
    out={}
    for node in ast.parse(source).body:
        if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name):
            try: out[node.targets[0].id]=ast.literal_eval(node.value)
            except (ValueError,TypeError): pass
    return out

def wrapper_bytes(child,plan,prepared_sha,fingerprint,declaration_sha,metadata_sha):
    constants={name:globals()[name] for name in ("APPROVED_CHILD_SHA","APPROVED_PLAN_SHA","RANK_PACK_SHA","MODEL","REVISION",
        "WEIGHTS_SHA","WEIGHTS_SIZE","PINS","ASSET_PINS","OPTIONAL_SPM","PREPARED_FILES","DATASET_ID","CHILD_SECONDS","OUTER_SECONDS")}
    constants.update(ACTIVE_PROCESS=None,EXPECTED_PREPARED_SHA=prepared_sha,EXPECTED_PREPARED_FINGERPRINT=fingerprint,
        PACKAGER_SHA=sha(Path(__file__)),KERNEL_METADATA_SHA=metadata_sha,DECLARATION_SHA=declaration_sha,
        ENCODED_CHILD=base64.b64encode(zlib.compress(child,9)).decode(),ENCODED_PLAN=base64.b64encode(zlib.compress(plan,9)).decode())
    header="import base64,contextlib,hashlib,importlib.metadata,json,math,os,re,shutil,signal,stat,subprocess,sys,tempfile,threading,time,traceback,zipfile,zlib\nfrom pathlib import Path,PurePosixPath\nsys.dont_write_bytecode=True\n"
    value=header+"\n".join(k+"="+repr(v) for k,v in constants.items())+"\n\n"
    value+="\n\n".join(inspect.getsource(f) for f in RUNTIME_FUNCTIONS)+"\n"+BOOTSTRAP
    ast.parse(value);return value.encode()

def stage(child_path,plan_path,prepared,output,child_sha,plan_sha,prepared_sha,declaration_sha):
    require(child_sha==APPROVED_CHILD_SHA and plan_sha==APPROVED_PLAN_SHA
        and valid_sha(prepared_sha) and valid_sha(declaration_sha),2)
    child_path=Path(child_path).resolve();plan_path=Path(plan_path).resolve();prepared=Path(prepared).resolve();output=Path(output).resolve()
    require(not output.exists(),4)
    for source in (child_path,plan_path,prepared):
        require(output!=source and not output.is_relative_to(source) and not source.is_relative_to(output),2)
    child=child_path.read_bytes();plan=plan_path.read_bytes()
    require(sha_bytes(child)==child_sha and sha_bytes(plan)==plan_sha)
    constants=literal_assignments(child)
    require(constants["PLAN_SHA"]==plan_sha and constants["MODEL"]==MODEL and constants["REVISION"]==REVISION
        and constants["WEIGHTS_SHA"]==WEIGHTS_SHA and constants["WEIGHTS_SIZE"]==WEIGHTS_SIZE
        and constants["ASSET_PINS"]==ASSET_PINS and constants["PINS"]==PINS)
    require(json.loads(plan)["model"]==MODEL and json.loads(plan)["revision"]==REVISION)
    manifest,metadata=validate_prepared(prepared,prepared_sha)
    kernel=(json.dumps(kernel_metadata(),sort_keys=True,indent=2)+"\n").encode()
    wrapper=wrapper_bytes(child,plan,prepared_sha,manifest["fingerprint"],declaration_sha,sha_bytes(kernel))
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".bge_stage_",dir=output.parent) as tmp:
        target=Path(tmp);(target/"kernel").mkdir();(target/"dataset").mkdir()
        atomic_bytes(target/"kernel"/CODE_NAME,wrapper);atomic_bytes(target/"kernel/kernel-metadata.json",kernel)
        atomic_json(target/"dataset/dataset-metadata.json",dataset_metadata())
        archive=make_zip(prepared,target/"dataset/bge_prepared.zip",prepared_sha)
        proof={"version":1,"child_sha256":child_sha,"plan_sha256":plan_sha,"prepared_sha256":prepared_sha,
            "prepared_fingerprint":manifest["fingerprint"],"declaration_sha256":declaration_sha,
            "packager_sha256":sha(Path(__file__)),"wrapper_sha256":sha_bytes(wrapper),"kernel_metadata_sha256":sha_bytes(kernel),
            "dataset_metadata":record(target/"dataset/dataset-metadata.json"),"archive":archive,"archive_files":11,
            "dataset_id":DATASET_ID,"kernel_id":KERNEL_ID,"private_required":True,"license":"unknown",
            "model":MODEL,"revision":REVISION,"model_asset_records":metadata["files"],"pins":PINS,
            "child_seconds":CHILD_SECONDS,"outer_seconds":OUTER_SECONDS,"data_embedded_in_code":False,
            "source_only_code_payload":True,"network_executed":False,"model_loaded":False,"job_launched":False}
        atomic_json(target/"stage_receipt.json",proof)
        validate_prepared(prepared,prepared_sha)
        require(child_path.read_bytes()==child and plan_path.read_bytes()==plan and sha(target/"kernel"/CODE_NAME)==proof["wrapper_sha256"])
        target.rename(output)
    return proof

def self_test():
    """All payloads are fabricated; frozen source/plan are read only as code bytes."""
    from unittest.mock import patch,MagicMock
    checks=0
    def passed(value):
        nonlocal checks
        require(value);checks+=1
    def fails(call,code=None):
        nonlocal checks
        try: call()
        except Error as error: require(code is None or error.code==code);checks+=1
        else: require(False)
    def fixture(root):
        root.mkdir();sentinel=b"PRIVATE_SYNTHETIC_OPAQUE_PAYLOAD_976145"
        for name in PREPARED_FILES:
            if name.endswith(".npz"): atomic_bytes(root/name,sentinel+name.encode())
        metadata={"version":1,"model":MODEL,"revision":REVISION,"files":{**ASSET_PINS,
            "model.safetensors":{"size":WEIGHTS_SIZE,"sha256":WEIGHTS_SHA}}}
        atomic_json(root/"model_metadata.json",metadata)
        atomic_json(root/"compatibility.json",{"kind":"fresh_bge_xlmr_packing_v1","model":MODEL,"revision":REVISION,
            "code_sha256":APPROVED_CHILD_SHA,"plan_sha256":APPROVED_PLAN_SHA,"pins":PINS,
            "model_metadata_sha256":sha(root/"model_metadata.json"),"reuse_bert_arrays":False,"reuse_e5_arrays":False})
        atomic_json(root/"incumbent.json",{"synthetic_metadata_only":1})
        body={"version":1,"kind":"ce_bge_prepared_v1","code_sha256":APPROVED_CHILD_SHA,"plan_sha256":APPROVED_PLAN_SHA,
            "rank_pack_manifest_sha256":RANK_PACK_SHA,"pins":PINS,"counts":{"products":50000,"fit":16000,"dev":2000,"test":19858},
            "fresh_bge_arrays":True,"audit_used":False,"test_labels":False,"heldout_labels_used_for_negatives":False,
            "files":{n:record(root/n) for n in PREPARED_FILES},"model_metadata_sha256":sha(root/"model_metadata.json"),
            "tokenizer_proof_sha256":sha(root/"compatibility.json"),"incumbent_sha256":sha(root/"incumbent.json")}
        atomic_json(root/"prepared.json",{**body,"fingerprint":signature(body)})
        return sha(root/"prepared.json"),sentinel
    def zip_variant(source,path,change):
        import warnings
        with zipfile.ZipFile(source) as original,zipfile.ZipFile(path,"w") as out,warnings.catch_warnings():
            warnings.simplefilter("ignore")
            items=[(info,original.read(info)) for info in original.infolist()]
            for info,raw in change(items): out.writestr(info,raw)
    with tempfile.TemporaryDirectory(prefix="bge_packager_synthetic_") as tmp:
        root=Path(tmp);prepared=root/"prepared";digest,sentinel=fixture(prepared)
        manifest,_=validate_prepared(prepared,digest);passed(manifest["code_sha256"]==APPROVED_CHILD_SHA)
        fails(lambda:validate_prepared(prepared,"0"*64))
        original=(prepared/"fit.npz").read_bytes();(prepared/"fit.npz").write_bytes(b"tampered")
        fails(lambda:validate_prepared(prepared,digest));(prepared/"fit.npz").write_bytes(original)
        item=record(prepared/"fit.npz")
        with patch.object(Path,"is_symlink",return_value=True):
            fails(lambda:verify(prepared/"fit.npz",item))
            verify(prepared/"fit.npz",item,allow_symlink=True);checks+=1
        atomic_bytes(prepared/"raw_reviews.json",b"synthetic forbidden extra")
        fails(lambda:validate_prepared(prepared,digest));(prepared/"raw_reviews.json").unlink()
        bad=read(prepared/"prepared.json");bad["audit_used"]=True
        atomic_json(root/"bad_manifest.json",bad)
        good_manifest=(prepared/"prepared.json").read_bytes();(prepared/"prepared.json").write_bytes((root/"bad_manifest.json").read_bytes())
        fails(lambda:validate_prepared(prepared,sha(prepared/"prepared.json")));(prepared/"prepared.json").write_bytes(good_manifest)
        child_path=ROOT/"gpu_ce_bge_rank.py";plan_path=ROOT/"GPU_CE_BGE_PLAN.json";output=root/"staged"
        declaration=signature("synthetic declaration")
        with patch("subprocess.Popen",side_effect=AssertionError("no bootstrap allowed")):
            proof=stage(child_path,plan_path,prepared,output,APPROVED_CHILD_SHA,APPROVED_PLAN_SHA,digest,declaration)
        passed(proof["archive_files"]==11 and proof["job_launched"] is False and proof["network_executed"] is False)
        source=(output/"kernel"/CODE_NAME).read_bytes();constants=literal_assignments(source)
        passed(zlib.decompress(base64.b64decode(constants["ENCODED_CHILD"]))==child_path.read_bytes())
        passed(zlib.decompress(base64.b64decode(constants["ENCODED_PLAN"]))==plan_path.read_bytes())
        passed(constants["EXPECTED_PREPARED_SHA"]==digest and sentinel not in source and good_manifest not in source
            and constants["PACKAGER_SHA"]==sha(Path(__file__)))
        passed(read(output/"kernel/kernel-metadata.json")==kernel_metadata() and kernel_metadata()["is_private"] is True
            and kernel_metadata()["dataset_sources"]==[DATASET_ID] and kernel_metadata()["kernel_sources"]==[]
            and kernel_metadata()["enable_gpu"] is True and kernel_metadata()["enable_tpu"] is False
            and kernel_metadata()["enable_internet"] is True)
        passed(read(output/"dataset/dataset-metadata.json")==dataset_metadata() and dataset_metadata()["licenses"]==[{"name":"unknown"}])
        fails(lambda:stage(child_path,plan_path,prepared,output,APPROVED_CHILD_SHA,APPROVED_PLAN_SHA,digest,declaration),4)
        fails(lambda:stage(child_path,plan_path,prepared,root/"wrong", "0"*64,APPROVED_PLAN_SHA,digest,declaration),2)
        fails(lambda:stage(child_path,plan_path,prepared,root/"wrong",APPROVED_CHILD_SHA,"0"*64,digest,declaration),2)
        fails(lambda:stage(child_path,plan_path,prepared,root/"wrong",APPROVED_CHILD_SHA,APPROVED_PLAN_SHA,"0"*64,declaration))
        passed(not (root/"wrong").exists())
        archive=output/"dataset/bge_prepared.zip"
        extracted=extract_zip(archive,root/"extracted",digest)
        passed(all((extracted/n).read_bytes()==(prepared/n).read_bytes() for n in PREPARED_FILES|{"prepared.json"}))
        with zipfile.ZipFile(archive) as z:
            passed(len(z.infolist())==11 and all(PurePosixPath(n).name==n for n in z.namelist())
                and record(archive)==proof["archive"])
        zip_variant(archive,root/"traversal.zip",lambda xs:xs+[("../outside",b"x")])
        fails(lambda:extract_zip(root/"traversal.zip",root/"bad_extract",digest))
        zip_variant(archive,root/"duplicate.zip",lambda xs:xs+[xs[0]])
        fails(lambda:extract_zip(root/"duplicate.zip",root/"bad_extract",digest))
        def symlink(xs):
            xs[0][0].external_attr=(stat.S_IFLNK|0o777)<<16;return xs
        zip_variant(archive,root/"symlink.zip",symlink)
        fails(lambda:extract_zip(root/"symlink.zip",root/"bad_extract",digest))
        zip_variant(archive,root/"size.zip",lambda xs:[(i,b"bad size" if i.filename=="fit.npz" else b) for i,b in xs])
        fails(lambda:extract_zip(root/"size.zip",root/"bad_extract",digest))
        passed(not (root/"bad_extract").exists() and not (root/"outside").exists())
        # Runtime definitions are standalone and import only stdlib before bootstrap.
        runtime={"__name__":"synthetic_bge_wrapper","__file__":str(output/"kernel"/CODE_NAME)}
        exec(compile(source,CODE_NAME,"exec"),runtime)
        restored=runtime["restore_code"](root/"restore",constants["ENCODED_CHILD"],constants["ENCODED_PLAN"])
        passed(sha(restored[0])==APPROVED_CHILD_SHA and sha(restored[1])==APPROVED_PLAN_SHA)
        bad_code=base64.b64encode(zlib.compress(b"tampered source")).decode()
        fails(lambda:restore_code(root/"wrong_restore",bad_code,constants["ENCODED_PLAN"]))
        inputs=root/"inputs";mount=inputs/"private-mount";mount.mkdir(parents=True);shutil.copyfile(archive,mount/"bge_prepared.zip")
        found=runtime["find_payload"](inputs,root/"runtime_work",digest)
        passed(sha(found/"prepared.json")==digest)
        # Both ZIP and auto-extracted files in one mount are supported and crosschecked.
        for n in PREPARED_FILES|{"prepared.json"}: shutil.copyfile(prepared/n,mount/n)
        atomic_json(mount/"dataset-metadata.json",dataset_metadata())
        passed(sha(runtime["find_payload"](inputs,root/"both_work",digest)/"prepared.json")==digest)
        (mount/"bge_prepared.zip").unlink();(mount/"dataset-metadata.json").unlink()
        passed(runtime["find_payload"](inputs,root/"auto_work",digest)==mount)
        shutil.copytree(mount,inputs/"ambiguous")
        fails(lambda:find_payload(inputs,root/"ambiguous_work",digest),8)
        empty=root/"empty_inputs";empty.mkdir();fails(lambda:find_payload(empty,root/"missing_work",digest),8)
        command=launch_command(Path("child.py"),Path("payload"),Path("model"),Path("work"),digest)
        passed(command[:7]==[sys.executable,"-m","torch.distributed.run","--standalone","--nnodes=1","--nproc_per_node=2","child.py"]
            and command[-2:]==["--max-seconds","14100"] and "--prepared-sha" in command)
        captured=io.StringIO()
        with contextlib.redirect_stdout(captured):
            forward_numeric(io.BytesIO(b'URL https://invalid.example\n{"loss":1.5,"attempted":2}\n{"text":"secret"}\n'+b'x'*5000+b'\n'))
        passed(json.loads(captured.getvalue())=={"loss":1.5,"attempted":2} and "https" not in captured.getvalue())
        process=MagicMock();process.stdout=io.BytesIO(b'{"applied":1}\n');process.wait.return_value=0
        with patch("subprocess.Popen",return_value=process) as popen,patch(__name__+".kill_group"),contextlib.redirect_stdout(io.StringIO()):
            passed(run_bounded(command,time.monotonic()+10,{"HF_HUB_OFFLINE":"1"})==0)
            passed(popen.call_args.kwargs["stderr"]==subprocess.DEVNULL and popen.call_args.kwargs["env"]=={"HF_HUB_OFFLINE":"1"})
        process=MagicMock();process.stdout=io.BytesIO(b"");process.wait.side_effect=subprocess.TimeoutExpired(command,1)
        with patch("subprocess.Popen",return_value=process),patch(__name__+".kill_group") as killed:
            fails(lambda:run_bounded(command,time.monotonic()+10),124);passed(killed.called)
        process=MagicMock();process.pid=123456;process.poll.return_value=0
        with patch("os.name","posix"),patch("signal.SIGKILL",9,create=True),patch("os.killpg",create=True) as killed:
            kill_group(process);passed([c.args for c in killed.call_args_list]==[(123456,signal.SIGTERM),(123456,signal.SIGKILL)])
        run=root/"run";run.mkdir();atomic_bytes(run/"best_model.pt",b"synthetic checkpoint")
        identity={"code_sha256":APPROVED_CHILD_SHA,"plan_sha256":APPROVED_PLAN_SHA,"prepared_sha256":digest,
            "base_weights_sha256":WEIGHTS_SHA,"model":MODEL,"revision":REVISION,"world_size":2,"max_seconds":14100}
        history=[{"epoch":e,"new_rrf_weight":w,"fused_r10":.7395 if w==0 else .75} for e in (0,1) for w in (0,1,2,4)]
        best=history[1]
        selection={"identity":identity,"history":history,"best":best,"accepted":True,"baseline_r10":.7395,
            "selected_epoch":best["epoch"],"new_rrf_weight":best["new_rrf_weight"],"checkpoint_sha256":sha(run/"best_model.pt"),
            "audit_used":False,"test_tuning":False,"selection_biased_dev":True,"attempted":250,"applied":249,"skipped":1,
            "updates":249,"schedule_max_updates":250}
        atomic_json(run/"identity.json",identity);atomic_json(run/"selection.json",selection)
        completion={"identity":identity,"selection_sha256":sha(run/"selection.json"),"accepted":True}
        atomic_json(run/"completion.json",completion)
        cfg={"kind":"ce_bge_fixed_rrf_addition","code_sha256":APPROVED_CHILD_SHA,"plan_sha256":APPROVED_PLAN_SHA,
            "prepared_sha256":digest,"selection_receipt_sha256":sha(run/"selection.json"),"topk":50,
            "selected_checkpoint_sha256":sha(run/"best_model.pt"),"new_rrf_weight":1,"selected_epoch":0,"dev_trial_count":8}
        for split in ("dev","test"):
            atomic_bytes(run/(split+"_scores.npz"),b"synthetic export");atomic_bytes(run/("fused_"+split+"_scores.npz"),b"synthetic fused")
            atomic_json(run/(split+"_export.json"),{"source":record(run/(split+"_scores.npz")),"fused":record(run/("fused_"+split+"_scores.npz")),
                "scoring_config":cfg,"test_labels_used":False})
        passed(runtime["validate_completion"](run,digest)["accepted"] is True)
        (run/"completion.json").rename(run/"not_complete.json")
        try: validate_completion(run,digest)
        except FileNotFoundError: checks+=1
        else: require(False)
        (run/"not_complete.json").rename(run/"completion.json")
        test_proof=read(run/"test_export.json");wrong=json.loads(json.dumps(test_proof));wrong["scoring_config"]["topk"]=100
        atomic_json(run/"test_export.json",wrong);fails(lambda:validate_completion(run,digest));atomic_json(run/"test_export.json",test_proof)
        (run/"test_scores.npz").write_bytes(b"tampered export");fails(lambda:validate_completion(run,digest))
        # Rejection is a completed protocol without test artifacts, not an error.
        for x in history: x["fused_r10"]=.7395
        selection.update(history=history,best=history[0],selected_epoch=0,new_rrf_weight=0,accepted=False)
        atomic_json(run/"selection.json",selection);completion.update(accepted=False,selection_sha256=sha(run/"selection.json"))
        atomic_json(run/"completion.json",completion);(run/"test_export.json").unlink();(run/"test_scores.npz").unlink()
        passed(validate_completion(run,digest)["accepted"] is False)
        # Numeric failure payload excludes exception messages/URLs entirely.
        captured=io.StringIO()
        with contextlib.redirect_stdout(captured): numeric_failure(RuntimeError("https://private.invalid/secret"),3,root/"errors")
        failure=(root/"errors/bge_bootstrap_error.json").read_text()
        passed("https" not in failure and "secret" not in failure and "exception_type" in failure
            and json.loads(captured.getvalue())=={"error_code":1,"stage":3})
        # Exercise the complete generated bootstrap with fake modules/processes.
        # No installed HF/torch module, asset acquisition or worker is invoked.
        from types import ModuleType,SimpleNamespace
        hub=ModuleType("huggingface_hub");utils=ModuleType("huggingface_hub.utils")
        snapshot=root/"fake_model"/REVISION;snapshot.mkdir(parents=True)
        hub.snapshot_download=MagicMock(return_value=str(snapshot));utils.disable_progress_bars=MagicMock()
        torch=ModuleType("torch");torch.__version__="synthetic";torch.version=SimpleNamespace(cuda="synthetic")
        torch.cuda=SimpleNamespace(is_available=lambda:True,device_count=lambda:2,get_device_name=lambda i:"synthetic T4")
        real_verify=runtime["verify"];verified=[];calls=[];installed=[False]
        def mocked_verify(path,item,allow_symlink=False):
            if Path(path).parent==snapshot: verified.append((Path(path).name,item,allow_symlink))
            else: real_verify(path,item,allow_symlink)
        def mocked_run(argv,deadline,env=None):
            calls.append((argv,deadline,env))
            if "pip" in argv: installed[0]=True
            return 0
        actual_path=Path;work=root/"mock_bootstrap"
        def mapped_path(value):
            return work if str(value)=="/kaggle/working" else (inputs if str(value)=="/kaggle/input" else actual_path(value))
        fake_clock=SimpleNamespace(monotonic=MagicMock(return_value=100.))
        timer=MagicMock()
        with patch.dict(runtime,{"Path":mapped_path,"find_payload":lambda *args:prepared,"verify":mocked_verify,
                "run_bounded":mocked_run,"time":fake_clock,"validate_completion":lambda *args:{"accepted":True}}),\
             patch.dict(sys.modules,{"huggingface_hub":hub,"huggingface_hub.utils":utils,"torch":torch}),\
             patch("threading.Timer",return_value=timer) as timer_factory,patch.dict(os.environ,dict(os.environ)),\
             patch("importlib.metadata.version",side_effect=lambda n:PINS[n] if installed[0] else "synthetic-mismatch"),\
             contextlib.redirect_stdout(io.StringIO()):
            passed(runtime["bootstrap"]()==0)
            passed(len(calls)==2 and calls[0][0][:3]==[sys.executable,"-m","pip"]
                and set(calls[0][0][7:])=={k+"=="+v for k,v in PINS.items()} and not any(x.startswith("torch==") for x in calls[0][0]))
            passed(hub.snapshot_download.call_args.kwargs=={"repo_id":MODEL,"revision":REVISION,
                "allow_patterns":sorted(set(ASSET_PINS)|{"model.safetensors"})}
                and len(verified)==5 and all(x[2] is True for x in verified))
            passed(calls[1][0][-2:]==["--max-seconds","14100"] and calls[1][2]["HF_HUB_OFFLINE"]=="1"
                and calls[1][2]["TRANSFORMERS_OFFLINE"]=="1"
                and calls[1][2].get("CUDA_VISIBLE_DEVICES")==os.environ.get("CUDA_VISIBLE_DEVICES"))
            passed(timer_factory.call_args.args[0]==14400 and timer.start.called and timer.cancel.called
                and read(work/"bge_bootstrap_receipt.json")["process_returncode"]==0)
            # A slow bootstrap must refuse the fixed14100-second child cap.
            calls.clear();fake_clock.monotonic.side_effect=[0.,400.]
            passed(runtime["bootstrap"]()==124 and not calls)
            # Deadline callback kills the process group before exit; mocked exit only.
            with patch.dict(runtime,{"kill_group":MagicMock()}),patch("os._exit",side_effect=SystemExit(124)) as exited:
                try: timer_factory.call_args.args[1]()
                except SystemExit as error: require(error.code==124)
                passed(exited.call_args.args==(124,) and read(work/"bge_watchdog.json")["deadline_exhausted"]==1)
        for argv in ([],["stage"],["unknown"]):
            with contextlib.redirect_stdout(io.StringIO()): passed(main(argv)==2)
        passed(sha(child_path)==APPROVED_CHILD_SHA and sha(plan_path)==APPROVED_PLAN_SHA)
    emit(self_test_passed=1,checks=checks,real_bootstrap_executed=0,real_staging_executed=0)

def main(argv=None):
    class Parser(argparse.ArgumentParser):
        def error(self,message): raise Error(2)
    try:
        parser=Parser();commands=parser.add_subparsers(dest="command",required=True,parser_class=Parser)
        commands.add_parser("self-test")
        p=commands.add_parser("stage")
        p.add_argument("--child-source",type=Path,default=ROOT/"gpu_ce_bge_rank.py")
        p.add_argument("--training-plan",type=Path,default=ROOT/"GPU_CE_BGE_PLAN.json")
        p.add_argument("--prepared-dir",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True)
        for name in ("child","plan","prepared"): p.add_argument("--expected-"+name+"-sha",required=True)
        p.add_argument("--declaration-sha",required=True)
        args=parser.parse_args(argv)
        if args.command=="self-test": self_test()
        else:
            result=stage(args.child_source,args.training_plan,args.prepared_dir,args.output_dir,
                args.expected_child_sha,args.expected_plan_sha,args.expected_prepared_sha,args.declaration_sha)
            emit(stage_complete=1,archive_files=11,archive_bytes=result["archive"]["size"],job_launched=0)
        return 0
    except KeyboardInterrupt: return numeric_failure(Error(130),0)
    except Exception as error: return numeric_failure(error,0)

if __name__=="__main__": sys.exit(main())
