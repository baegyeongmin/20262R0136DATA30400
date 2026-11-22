"""PM-only BGE Large12 packaging. Explicit local stage; synthetic self-test.

No acquisition/upload/job command runs here. Generated bootstrap is future PM
execution only. Four frozen code/plan files are restored without rewriting bytes.
"""
from __future__ import annotations
import argparse, ast, base64, contextlib, hashlib, importlib.metadata, inspect, io, json, math, os
from pathlib import Path, PurePosixPath
import re, shutil, signal, stat, subprocess, sys, tempfile, threading, time, traceback, zipfile, zlib
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
PARENT_PACKAGER_SHA="7e127efa125cc344785b7aeca76b655627d7028837d816db88817059141bcda1"
SOURCE_PINS={
    "gpu_ce_bge_large_12h.py":"6fa8aa5879a98213f6003f10149034a880fdfde305ba5e9351399f86d930d50f",
    "GPU_CE_BGE_LARGE_12H_PLAN.json":"e6a23ba449b1430f090e0f34489853e83726777b34e0da6a28f52219b661474d",
    "gpu_ce_bge_rank.py":"a0a98747a534ea01fd71d6469d7a4acf82da2320c8e32bffb43a895989e1c886",
    "GPU_CE_BGE_PLAN.json":"409cbbd3039941dfdd038bfa94faf3b9060294bfa8ffe959830d7163a8ecb50b"}
ORIGIN_SHA="d5faef1b220d18a9113dd5a16913eaea9e88589a06dd0a5f3187307bce959695"
ORIGIN_FP="81e41f892b6a9d40e3ca0a57e5976ea49aaa01677c97d8a33f7d91384d4b25d4"
SIDECAR_SHA="fd38204e7f0c8c067b5f13be7e6a1d1bab618c717895ffe7efa6a99dcfed6bd3"
SIDECAR_FP="f7c1867be140b4deb6a362dff2f99ccbff8d98f822b2094bbc297da2e7a42f4c"
LARGE_METADATA_SHA="2dc037bee72e431918717ac7c41cf4df012122901fe0ce9d4013b516dcb3e8e5"
MODEL="BAAI/bge-reranker-large"
REVISION="55611d7bca2a7133960a6d3b71e083071bbfc312"
WEIGHTS_SHA="c5ae4e262c60ed2fb507ec587358285377ec36ee0a2e6da029f0534272b06d36"
WEIGHTS_SIZE=2239618772
TOKEN_ASSETS={
    "tokenizer.json":{"size":17098107,"sha256":"9eb652ac4e40cc093272bbbe0f55d521cf67570060227109b5cdc20945a4489e"},
    "tokenizer_config.json":{"size":443,"sha256":"a1d6bc8734a6f635dc158508bef000f8e2e5a759c7d92f984b2c86e5ff53425b"},
    "special_tokens_map.json":{"size":279,"sha256":"d5469a60db23249c7f8945013d78df30b44b6bf686c6bb4740f4223f77b1b535"}}
LARGE_ASSETS={**TOKEN_ASSETS,"config.json":{"size":801,"sha256":"25dda0319f57e9de243c32eb7ecefa0768271afac6b5d8a94ba7f779198ab102"},
    "model.safetensors":{"size":WEIGHTS_SIZE,"sha256":WEIGHTS_SHA}}
BASE_ASSETS={**TOKEN_ASSETS,"config.json":{"size":799,"sha256":"289adf7ada1eb6b4afa7589a48a032d45a076cf2e46dcdb3b4cabc33be14f708"},
    "model.safetensors":{"size":1112206140,"sha256":"ced967c45fd1902eb92716c9ceeca7c95a936770ea9db611f5a841b926e33fbd"}}
OPTIONAL_SPM={"size":5069051,"sha256":"cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865"}
PINS={"transformers":"4.57.3","huggingface-hub":"0.36.2","tokenizers":"0.22.2","safetensors":"0.8.0"}
BASE_FILES=frozenset(("documents.npz","fit.npz","dev.npz","test.npz","order.npz","incumbent_dev.npz",
    "incumbent_test.npz","compatibility.json","incumbent.json","model_metadata.json"))
SIDECAR_FILES=frozenset(("large_model_metadata.json","dev_candidates.npz","test_candidates.npz"))
SELECTOR={"kind":"fixed_incumbent_top100_v1","k":100,"parent_width":600,"ties":"stable_parent_position"}
RUNTIME={"world_size":2,"effective_queries":64,"attempts":250,"train_pairs_per_micro":8,"accumulation":32,
    "eval_pairs_per_gpu_micro":32,"attention":"sdpa","checkpoint_reentrant":False,"preserve_rng_state":True,
    "gradient_as_bucket_view":True,"foreach":False,"fused":False,"zero_grad_set_to_none":False}
BASE_DATASET="pure30101/data304-bge-private-inputs-20261123"
SIDECAR_DATASET="pure30101/data304-bge-large12-sidecar-20261123"
KERNEL_ID="pure30101/data304-bge-large12-rerank-20261123"
CODE_NAME="kaggle_bge_large12_rerank.py"
WORKING_ROOT="/kaggle/working"
CACHE_ROOT="/tmp/pm_bge_large_cache"
CHILD_SECONDS=42600
OUTER_SECONDS=43200
ACTIVE_PROCESS=None


class Error(Exception):
    def __init__(self,code=7): self.code=code

def require(value,code=7):
    if not value: raise Error(code)

def emit(**values):
    require(all(type(v) in (int,float) and math.isfinite(v) for v in values.values()))
    print(json.dumps(values,sort_keys=True),flush=True)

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

def numeric_failure(error,stage,working=None):
    code=getattr(error,"code",1);code=code if type(code) is int and 0<code<=255 else 1
    proof={"error_code":code,"stage":stage,"exception_type":type(error).__name__,
        "frames":[{"source":Path(f.filename).name,"line":f.lineno} for f in traceback.extract_tb(error.__traceback__)]}
    if working is not None:
        try: atomic_json(Path(working)/"bge_large_bootstrap_error.json",proof)
        except Exception: pass
    emit(error_code=code,stage=stage);return code

def sha(path,deadline=None):
    value=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""):
            require(deadline is None or time.monotonic()<deadline,124);value.update(block)
    return value.hexdigest()

def inventory(root,members,extra=()):
    root=Path(root)
    require(root.is_dir() and not root.is_symlink() and {p.name for p in root.iterdir()}==set(members)|set(extra))
    require(all(p.is_file() and not p.is_symlink() for p in root.iterdir()))

def metadata_check(meta,large=True):
    wanted=LARGE_ASSETS if large else BASE_ASSETS
    require(meta["version"]==1 and meta["model"]==(MODEL if large else "BAAI/bge-reranker-base")
        and meta["revision"]==(REVISION if large else "2cfc18c9415c912f9d8155881c133215df768a70")
        and set(wanted)<=set(meta["files"])<=set(wanted)|{"sentencepiece.bpe.model"}
        and all(meta["files"][n]==v for n,v in wanted.items()))
    if "sentencepiece.bpe.model" in meta["files"]: require(meta["files"]["sentencepiece.bpe.model"]==OPTIONAL_SPM)
    return meta["files"]

def manifest_body(root,name,digest,members,extra=()):
    inventory(root,set(members)|{name},extra);require(valid_sha(digest) and sha(Path(root)/name)==digest)
    manifest=read(Path(root)/name);body=dict(manifest);fp=body.pop("fingerprint")
    require(signature(body)==fp and set(body["files"])==set(members))
    for file,item in body["files"].items(): verify(Path(root)/file,item)
    return manifest

def validate_origin(root,digest,extra=()):
    require(digest==ORIGIN_SHA)
    m=manifest_body(root,"prepared.json",digest,BASE_FILES,extra)
    require(m["version"]==1 and m["kind"]=="ce_bge_prepared_v1" and m["fingerprint"]==ORIGIN_FP
        and m["code_sha256"]==SOURCE_PINS["gpu_ce_bge_rank.py"] and m["plan_sha256"]==SOURCE_PINS["GPU_CE_BGE_PLAN.json"]
        and m["pins"]==PINS and m["counts"]=={"products":50000,"fit":16000,"dev":2000,"test":19858}
        and m["fresh_bge_arrays"] is True and m["audit_used"] is False and m["test_labels"] is False
        and m["heldout_labels_used_for_negatives"] is False)
    meta=read(Path(root)/"model_metadata.json");metadata_check(meta,False)
    proof=read(Path(root)/"compatibility.json")
    require(m["model_metadata_sha256"]==sha(Path(root)/"model_metadata.json")==proof["model_metadata_sha256"]
        and m["tokenizer_proof_sha256"]==sha(Path(root)/"compatibility.json")
        and m["incumbent_sha256"]==sha(Path(root)/"incumbent.json")
        and proof["kind"]=="fresh_bge_xlmr_packing_v1" and proof["model"]==meta["model"] and proof["revision"]==meta["revision"]
        and proof["code_sha256"]==SOURCE_PINS["gpu_ce_bge_rank.py"] and proof["plan_sha256"]==SOURCE_PINS["GPU_CE_BGE_PLAN.json"]
        and proof["reuse_bert_arrays"] is False and proof["reuse_e5_arrays"] is False and proof["pins"]==PINS
        and all(proof["assets"][n]==v for n,v in TOKEN_ASSETS.items()))
    return {"manifest":m,"metadata":meta,"compatibility":proof}

def shared_tokens(origin):
    proof=origin["compatibility"]
    return {"tokenizer_files":TOKEN_ASSETS,"special_ids":proof["special_ids"],"native_pair_template":proof["native_pair_template"],
        "packing":proof["packing"],"origin_compatibility_sha256":origin["manifest"]["tokenizer_proof_sha256"]}

def validate_sidecar(root,digest,origin,extra=()):
    require(digest==SIDECAR_SHA)
    m=manifest_body(root,"large_prepared.json",digest,SIDECAR_FILES,extra)
    require(m["version"]==1 and m["kind"]=="ce_bge_large_sidecar_v1"
        and m["fingerprint"]==SIDECAR_FP and m["code_sha256"]==SOURCE_PINS["gpu_ce_bge_large_12h.py"]
        and m["plan_sha256"]==SOURCE_PINS["GPU_CE_BGE_LARGE_12H_PLAN.json"]
        and m["base_source_sha256"]==SOURCE_PINS["gpu_ce_bge_rank.py"] and m["base_plan_sha256"]==SOURCE_PINS["GPU_CE_BGE_PLAN.json"]
        and m["base_prepared_sha256"]==ORIGIN_SHA and m["base_prepared_fingerprint"]==ORIGIN_FP==origin["manifest"]["fingerprint"]
        and m["shared_tokenizer"]==shared_tokens(origin) and m["selector"]==SELECTOR
        and m["fit_file"]==origin["manifest"]["files"]["fit.npz"] and m["incumbent_sha256"]==origin["manifest"]["incumbent_sha256"]
        and m["audit_used"] is False and m["test_labels"] is False
        and m["large_metadata_sha256"]==LARGE_METADATA_SHA==sha(Path(root)/"large_model_metadata.json"))
    meta=read(Path(root)/"large_model_metadata.json");metadata_check(meta,True)
    return {"manifest":m,"metadata":meta}

def validate_payload(root,kind,digest,origin=None,extra=()):
    require(kind in ("base","sidecar"))
    return validate_origin(root,digest,extra) if kind=="base" else validate_sidecar(root,digest,origin,extra)

def spec(kind):
    require(kind in ("base","sidecar"))
    return ("prepared.json",BASE_FILES) if kind=="base" else ("large_prepared.json",SIDECAR_FILES)

def make_sidecar_zip(root,path,digest,origin):
    validate_sidecar(root,digest,origin);path=Path(path);temporary=path.with_name(path.name+".tmp")
    require(not path.exists() and not temporary.exists())
    with zipfile.ZipFile(temporary,"x",compression=zipfile.ZIP_DEFLATED,allowZip64=True) as z:
        for name in sorted(set(SIDECAR_FILES)|{"large_prepared.json"}):
            info=zipfile.ZipInfo(name,date_time=(1980,1,1,0,0,0));info.create_system=3
            info.external_attr=(stat.S_IFREG|0o600)<<16;info.compress_type=zipfile.ZIP_DEFLATED
            with (Path(root)/name).open("rb") as source,z.open(info,"w",force_zip64=True) as target:
                shutil.copyfileobj(source,target,1024*1024)
    validate_sidecar(root,digest,origin);os.replace(temporary,path);return record(path)

def extract_payload(path,destination,kind,digest,origin=None):
    destination=Path(destination);require(not destination.exists());destination.parent.mkdir(parents=True,exist_ok=True)
    name,members=spec(kind);wanted=set(members)|{name}
    with zipfile.ZipFile(path) as z:
        items=z.infolist();names=[x.filename for x in items]
        require(len(names)==len(wanted) and len(set(names))==len(wanted) and set(names)==wanted)
        for item in items:
            require(item.filename==PurePosixPath(item.filename).name and "\\" not in item.filename and not item.is_dir()
                and not item.flag_bits&1 and stat.S_IFMT(item.external_attr>>16) in (0,stat.S_IFREG))
        entry=z.getinfo(name);require(0<entry.file_size<=8*1024*1024)
        raw=z.read(entry);require(sha_bytes(raw)==digest);m=json.loads(raw)
        require(set(m["files"])==set(members))
        for file,item in m["files"].items(): require(z.getinfo(file).file_size==item["size"])
        with tempfile.TemporaryDirectory(prefix=".large_extract_",dir=destination.parent) as tmp:
            root=Path(tmp)
            for item in items:
                with z.open(item) as source,(root/item.filename).open("xb") as target: shutil.copyfileobj(source,target,1024*1024)
            validate_payload(root,kind,digest,origin);root.rename(destination)
    return destination

def dataset_metadata():
    return {"id":SIDECAR_DATASET,"title":"data304 bge large12 sidecar 20261123","licenses":[{"name":"unknown"}]}

def find_payload(inputs,cache,kind,digest,origin=None):
    name,_=spec(kind);matches=[]
    for mount in Path(inputs).iterdir():
        if not mount.is_dir() or mount.is_symlink(): continue
        roots=[p.parent for p in mount.rglob(name) if p.is_file() and not p.is_symlink() and sha(p)==digest]
        archives=[]
        for path in mount.rglob("*.zip"):
            require(not path.is_symlink())
            with zipfile.ZipFile(path) as z:
                entries=[x for x in z.infolist() if x.filename==name]
                if len(entries)==1 and 0<entries[0].file_size<=8*1024*1024 and sha_bytes(z.read(entries[0]))==digest: archives.append(path)
        if roots or archives: matches.append((roots,archives))
    require(len(matches)==1,8);roots,archives=matches[0];require(len(roots)<=1 and len(archives)<=1,8)
    if archives:
        target=extract_payload(archives[0],Path(cache)/(kind+"_payload"),kind,digest,origin)
        if roots:
            extra={archives[0].name} if archives[0].parent==roots[0] else set()
            metadata=roots[0]/"dataset-metadata.json"
            if metadata.exists():
                expected=dataset_metadata() if kind=="sidecar" else {"id":BASE_DATASET,"title":"data304 bge private inputs 20261123","licenses":[{"name":"unknown"}]}
                require(read(metadata)==expected);extra.add(metadata.name)
            validate_payload(roots[0],kind,digest,origin,extra)
        return target
    validate_payload(roots[0],kind,digest,origin);return roots[0]

def kernel_metadata():
    return {"id":KERNEL_ID,"title":"data304 bge large12 rerank 20261123","code_file":CODE_NAME,"language":"python",
        "kernel_type":"script","is_private":True,"enable_gpu":True,"enable_tpu":False,"enable_internet":True,
        "dataset_sources":[BASE_DATASET,SIDECAR_DATASET],"kernel_sources":[],"competition_sources":[],"model_sources":[]}

def restore_sources(working,payloads):
    require(set(payloads)==set(SOURCE_PINS));root=Path(working)/"bge_large_code";root.mkdir(parents=True,exist_ok=True)
    require(not root.is_symlink() and root.resolve().is_relative_to(Path(working).resolve()))
    for name in sorted(SOURCE_PINS):
        raw=zlib.decompress(base64.b64decode(payloads[name],validate=True));require(sha_bytes(raw)==SOURCE_PINS[name])
        path=root/name
        if path.exists(): require(not path.is_symlink() and sha(path)==SOURCE_PINS[name])
        else: atomic_bytes(path,raw)
        require(sha(path)==SOURCE_PINS[name])
    inventory(root,SOURCE_PINS)
    return root

def launch_command(code,base,sidecar,sidecar_sha,model,working):
    return [sys.executable,"-m","torch.distributed.run","--standalone","--nnodes=1","--nproc_per_node=2",
        str(Path(code)/"gpu_ce_bge_large_12h.py"),"train","--base-prepared-dir",str(base),"--input-dir",str(sidecar),
        "--sidecar-sha",sidecar_sha,"--base-code",str(Path(code)/"gpu_ce_bge_rank.py"),"--model-dir",str(model),
        "--run-dir",str(Path(working)/"bge_large_run"),"--max-seconds",str(CHILD_SECONDS)]

def finite(value,low=0.,high=None):
    try: return type(value) in (int,float) and math.isfinite(value) and value>=low and (high is None or value<=high)
    except OverflowError: return False

def validate_profile(profile,identity):
    require(profile["identity_fingerprint"]==signature(identity) and profile["attempted"]==3
        and type(profile["applied"]) is int and 1<=profile["applied"]<=3 and profile["skipped"]==3-profile["applied"]
        and profile["inference_microbatch"]==32 and profile["padding"]==512 and profile["post_adam_inference"] is True
        and profile["full_checkpoint_restore_passed"] is True and profile["quality_metrics_computed"] is False
        and profile["profile_checkpoint_removed"] is True and valid_sha(profile["pristine_parameter_hash"])
        and valid_sha(profile["checkpoint_file"]["sha256"]) and type(profile["checkpoint_file"]["size"]) is int
        and profile["checkpoint_file"]["size"]>0 and len(profile["resource_checks"])==8)
    for name in ("training_seconds","inference_pairs_per_second"):
        require(len(profile[name])==3 and all(finite(x) and x>0 for x in profile[name]))
    require(all(finite(profile[n]) and profile[n]>0 for n in ("checkpoint_write_seconds","checkpoint_restore_seconds")))
    for ranks in profile["resource_checks"]:
        require(len(ranks)==2)
        for x in ranks:
            require(all(finite(x[n]) for n in ("gpu_free","gpu_total","gpu_peak_reserved","gpu_peak_allocated",
                "host_available","host_peak_rss","disk_free")) and finite(x.get("resident_checkpoint_bytes",0)))
            require(x["gpu_free"]>=805306368 and max(x["gpu_peak_reserved"],x["gpu_peak_allocated"])<=x["gpu_total"]-805306368
                and x["host_available"]>=2147483648 and x["host_peak_rss"]>0
                and x["disk_free"]+x.get("resident_checkpoint_bytes",0)>=2*profile["checkpoint_file"]["size"]+559891457*4+1073741824)

def validate_completion(root,sidecar_sha,origin,sidecar):
    """Metadata + opaque artifact records only. No last.pt/NPZ/ML deserialization."""
    root=Path(root);require(root.is_dir() and not root.is_symlink())
    require(not any((root/n).exists() for n in ("budget_stop.json","error_rank0.json","error_rank1.json")),9)
    completion=read(root/"completion.json");selection=read(root/"selection.json");identity=read(root/"identity.json")
    progress=read(root/"progress.json");profile=read(root/"benchmark.json");budget=read(root/"budget_estimate.json")
    require(completion["identity"]==identity==selection["identity"] and identity["code_sha256"]==SOURCE_PINS["gpu_ce_bge_large_12h.py"]
        and identity["plan_sha256"]==SOURCE_PINS["GPU_CE_BGE_LARGE_12H_PLAN.json"] and identity["model"]==MODEL
        and identity["revision"]==REVISION and identity["weights_sha256"]==WEIGHTS_SHA and identity["runtime"]==RUNTIME
        and identity["sidecar_sha256"]==sidecar_sha and identity["base_prepared_sha256"]==ORIGIN_SHA
        and identity["base_prepared_fingerprint"]==ORIGIN_FP and identity["base_source_sha256"]==SOURCE_PINS["gpu_ce_bge_rank.py"]
        and identity["base_plan_sha256"]==SOURCE_PINS["GPU_CE_BGE_PLAN.json"] and identity["pins"]==PINS
        and identity["large_metadata_sha256"]==sidecar["manifest"]["large_metadata_sha256"]
        and identity["selector"]==SELECTOR and identity["max_seconds"]==CHILD_SECONDS)
    validate_profile(profile,identity)
    require(budget["accepted"] is True and budget["inference_pairs_per_gpu_microbatch"]==32
        and budget["inference_pairs"]==2385800 and budget["reserve_seconds"]==3600 and budget["attempts"]==250
        and finite(budget["estimated_seconds"]) and finite(budget["remaining_seconds"])
        and budget["estimated_seconds"]<=budget["remaining_seconds"]<=CHILD_SECONDS)
    require(selection["benchmark_sha256"]==sha(root/"benchmark.json") and selection["baseline_r10"]==.7395
        and selection["incumbent_sha256"]==origin["manifest"]["incumbent_sha256"]
        and selection["audit_used"] is False and selection["test_tuning"] is False and selection["public_tuning"] is False
        and selection["selection_biased_dev"] is True and selection["attempted"]==250
        and type(selection["applied"]) is int and 0<=selection["applied"]<=250 and selection["skipped"]==250-selection["applied"]
        and selection["schedule_max_updates"]==250 and progress["phase"]=="done" and progress["cursor"]==250
        and all(progress[k]==selection[k] for k in ("attempted","applied","skipped")))
    history=selection["history"]
    require(len(history)==8 and [(x["epoch"],x["new_rrf_weight"]) for x in history]==[(e,w) for e in (0,1) for w in (0,1,2,4)]
        and all(set(x)=={"epoch","new_rrf_weight","ce_r1","ce_r10","fused_r10"} for x in history)
        and all(finite(x[n],0,1) for x in history for n in ("ce_r1","ce_r10","fused_r10"))
        and all(x["fused_r10"]==.7395 for x in history if x["new_rrf_weight"]==0))
    best=max(history,key=lambda x:x["fused_r10"]);accepted=best["fused_r10"]>.7395
    require(selection["best"]==best and selection["accepted"] is accepted and completion["accepted"] is accepted
        and selection["selected_epoch"]==best["epoch"] and selection["new_rrf_weight"]==best["new_rrf_weight"]
        and completion["selection_sha256"]==sha(root/"selection.json")
        and sha(root/"best_model.pt")==selection["checkpoint_sha256"] and sha(root/"best_dev.npz")==selection["best_dev_sha256"])
    exports={};configs=[];receipts={}
    if accepted:
        require(best["new_rrf_weight"] in (1,2,4))
        for split in ("dev","test"):
            name=split+"_export.json";proof=read(root/name);cfg=proof["scoring_config"]
            require(proof["test_labels_used"] is False and cfg["kind"]=="ce_bge_large_incumbent100_rrf_addition"
                and cfg["model"]==MODEL and cfg["revision"]==REVISION and cfg["base_weights_sha256"]==WEIGHTS_SHA
                and cfg["code_sha256"]==identity["code_sha256"] and cfg["plan_sha256"]==identity["plan_sha256"]
                and cfg["base_companion_sha256"]==SOURCE_PINS["gpu_ce_bge_rank.py"]
                and cfg["base_companion_plan_sha256"]==SOURCE_PINS["GPU_CE_BGE_PLAN.json"]
                and cfg["base_prepared_sha256"]==ORIGIN_SHA and cfg["base_prepared_fingerprint"]==ORIGIN_FP
                and cfg["sidecar_sha256"]==sidecar_sha and cfg["large_metadata_sha256"]==identity["large_metadata_sha256"]
                and cfg["shared_tokenizer"]==sidecar["manifest"]["shared_tokenizer"] and cfg["selector"]==SELECTOR
                and cfg["fit_file_sha256"]==origin["manifest"]["files"]["fit.npz"]["sha256"]
                and cfg["incumbent_sha256"]==selection["incumbent_sha256"] and cfg["runtime"]==RUNTIME
                and cfg["selected_checkpoint_sha256"]==selection["checkpoint_sha256"]
                and cfg["selected_epoch"]==best["epoch"] and cfg["new_rrf_weight"]==best["new_rrf_weight"]
                and cfg["selection_receipt_sha256"]==sha(root/"selection.json")
                and cfg["benchmark_sha256"]==sha(root/"benchmark.json")
                and all(cfg[k]==selection[k] for k in ("attempted","applied","skipped")))
            for key,file in (("source",split+"_scores.npz"),("fused","fused_"+split+"_scores.npz")):
                verify(root/file,proof[key]);exports[file]=proof[key]
            configs.append(cfg);receipts[name]=record(root/name)
        require(configs[0]==configs[1])
    else:
        require(not any((root/n).exists() for n in ("dev_export.json","test_export.json","dev_scores.npz","test_scores.npz",
            "fused_dev_scores.npz","fused_test_scores.npz")))
    require(completion["export_receipts"]=={k.removesuffix("_export.json"):v for k,v in receipts.items()})
    return {"accepted":accepted,"completion_sha256":sha(root/"completion.json"),"selection_sha256":sha(root/"selection.json"),
        "identity_sha256":sha(root/"identity.json"),"benchmark_sha256":sha(root/"benchmark.json"),
        "checkpoint_sha256":selection["checkpoint_sha256"],"best_dev_sha256":selection["best_dev_sha256"],
        "export_receipts":receipts,"exports":exports}

def fsync_parent(path):
    if os.name=="posix":
        handle=os.open(str(Path(path).parent),os.O_RDONLY|os.O_DIRECTORY)
        try: os.fsync(handle)
        finally: os.close(handle)

def file_state(path):
    s=Path(path).stat();return (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_nlink)

def completed_retention(summary,sidecar_sha,origin,sidecar,deadline):
    """Optional postvalidation policy: only this exact completed-run last.pt."""
    working=Path(WORKING_ROOT);root=working/"bge_large_run";target=root/"last.pt"
    require(working.is_absolute() and working.resolve()==working and root.resolve()==root and not root.is_symlink())
    require(validate_completion(root,sidecar_sha,origin,sidecar)==summary)
    require(target.is_file() and not target.is_symlink() and target.resolve()==target and target.stat().st_nlink==1)
    receipt=working/"bge_large_retention_receipt.json";require(not receipt.exists())
    state=file_state(target)
    proof={"version":1,"policy":"completed_only_last_pt_v1","target":str(target),"size":state[2],"removed":False,
        "validation":summary,"child_sha256":SOURCE_PINS["gpu_ce_bge_large_12h.py"],"plan_sha256":SOURCE_PINS["GPU_CE_BGE_LARGE_12H_PLAN.json"]}
    try:
        require(time.monotonic()+30<deadline,124)
        proof["sha256"]=sha(target,deadline-30);require(file_state(target)==state)
        atomic_json(receipt,proof);fsync_parent(receipt)
        require(file_state(target)==state and time.monotonic()+30<deadline,124)
    except Error as error:
        if error.code!=124: raise
        proof["skipped_budget"]=True;atomic_json(receipt,proof);fsync_parent(receipt);return proof
    try: target.unlink()
    except OSError:
        proof["unlink_failed"]=True;atomic_json(receipt,proof);fsync_parent(receipt);return proof
    proof.update(removed=not target.exists(),reclaimed_bytes=state[2]);atomic_json(receipt,proof);fsync_parent(receipt)
    require(validate_completion(root,sidecar_sha,origin,sidecar)==summary)
    return proof

def materialize_model(snapshot,destination,meta):
    files=metadata_check(meta,True);destination=Path(destination);require(not destination.exists())
    destination.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".large_model_",dir=destination.parent) as tmp:
        target=Path(tmp)
        for name,item in sorted(files.items()):
            verify(Path(snapshot)/name,item,allow_symlink=True)
            shutil.copyfile(Path(snapshot)/name,target/name)  # regular COPY, never a blob symlink
            verify(target/name,item)
        inventory(target,files);target.rename(destination)
    return destination

BOOTSTRAP=r'''
def bootstrap():
    started=time.monotonic();deadline=started+OUTER_SECONDS;working=Path(WORKING_ROOT);stage=0
    def expired():
        try:
            kill_group(ACTIVE_PROCESS)
            atomic_json(working/"bge_large_watchdog.json",{"deadline_exhausted":1,"outer_seconds":OUTER_SECONDS})
        finally: os._exit(124)
    watchdog=threading.Timer(OUTER_SECONDS,expired);watchdog.daemon=True;watchdog.start()
    try:
        stage=1;code=restore_sources(working,ENCODED_SOURCES)
        cache=Path(CACHE_ROOT);require(cache.is_absolute() and cache.resolve()==cache
            and not cache.is_relative_to(working.resolve()) and not working.resolve().is_relative_to(cache))
        require(not cache.exists());cache.mkdir(parents=True)
        base=find_payload(Path("/kaggle/input"),cache,"base",ORIGIN_SHA)
        origin=validate_origin(base,ORIGIN_SHA)
        side=find_payload(Path("/kaggle/input"),cache,"sidecar",EXPECTED_SIDECAR_SHA,origin)
        sidecar=validate_sidecar(side,EXPECTED_SIDECAR_SHA,origin)
        require(sidecar["manifest"]["fingerprint"]==EXPECTED_SIDECAR_FINGERPRINT)
        stage=2
        for name in ("HF_HUB_DISABLE_TELEMETRY","HF_HUB_DISABLE_PROGRESS_BARS","HF_HUB_DISABLE_XET"):
            os.environ[name]="1"
        os.environ.update(HF_HOME=str(cache/"hf"),HF_HUB_CACHE=str(cache/"hf/hub"),
            HF_HUB_OFFLINE="0",TRANSFORMERS_OFFLINE="0",TOKENIZERS_PARALLELISM="false")
        # Respect no inherited transformer cache pointing into output working.
        os.environ.pop("TRANSFORMERS_CACHE",None)
        mismatch=False
        for name,version in PINS.items():
            try: current=importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError: current=None
            mismatch=mismatch or current!=version
        if mismatch:
            run_bounded([sys.executable,"-m","pip","install","--quiet","--disable-pip-version-check","--no-cache-dir"]
                +[n+"=="+v for n,v in sorted(PINS.items())],deadline-30)
        require(all(importlib.metadata.version(n)==v for n,v in PINS.items()),4)
        stage=3
        with open(os.devnull,"w") as sink,contextlib.redirect_stdout(sink),contextlib.redirect_stderr(sink):
            from huggingface_hub import snapshot_download
            from huggingface_hub.utils import disable_progress_bars
            disable_progress_bars()
            snapshot=Path(snapshot_download(repo_id=MODEL,revision=REVISION,cache_dir=str(cache/"hf/hub"),
                allow_patterns=sorted(sidecar["metadata"]["files"])))
        require(snapshot.name==REVISION and snapshot.resolve().is_relative_to(cache))
        model=materialize_model(snapshot,cache/"verified_large",sidecar["metadata"])
        stage=4
        with open(os.devnull,"w") as sink,contextlib.redirect_stdout(sink),contextlib.redirect_stderr(sink):
            import torch
        require(torch.cuda.is_available() and torch.cuda.device_count()==2
            and all("T4" in torch.cuda.get_device_name(i) for i in range(2)),5)
        require(time.monotonic()+CHILD_SECONDS+30<=deadline,124)  # setup <=570s; cap never adapts
        run=working/"bge_large_run";require(not run.exists() or (run.is_dir() and not any(run.iterdir())))
        env=os.environ.copy();env.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1")
        argv=launch_command(code,base,side,EXPECTED_SIDECAR_SHA,model,working)
        receipt={"version":1,"wrapper_sha256":sha(Path(__file__)),"packager_sha256":PACKAGER_SHA,
            "source_sha256":SOURCE_PINS,"kernel_metadata_sha256":KERNEL_METADATA_SHA,"declaration_sha256":DECLARATION_SHA,
            "base_dataset":BASE_DATASET,"sidecar_dataset":SIDECAR_DATASET,"private_required":True,
            "base_prepared_sha256":ORIGIN_SHA,"base_prepared_fingerprint":ORIGIN_FP,
            "sidecar_sha256":EXPECTED_SIDECAR_SHA,"sidecar_fingerprint":sidecar["manifest"]["fingerprint"],
            "model":MODEL,"revision":REVISION,"assets":sidecar["metadata"]["files"],"pins":PINS,
            "cache_root":str(cache),"model_dir":str(model),"gpu_count":2,"torch":torch.__version__,"cuda":torch.version.cuda,
            "argv":argv,"bootstrap_elapsed":time.monotonic()-started,"child_seconds":CHILD_SECONDS,"outer_seconds":OUTER_SECONDS,
            "remove_completed_last":REMOVE_COMPLETED_LAST}
        atomic_json(working/"bge_large_bootstrap_receipt.json",receipt)
        emit(bootstrap_complete=1,child_max_seconds=CHILD_SECONDS,gpu_count=2)
        run_bounded(argv,deadline-15,env)
        stage=5;summary=validate_completion(run,EXPECTED_SIDECAR_SHA,origin,sidecar)
        receipt.update(validation=summary,process_returncode=0)
        atomic_json(working/"bge_large_bootstrap_receipt.json",receipt)
        if REMOVE_COMPLETED_LAST:
            stage=6;retained=completed_retention(summary,EXPECTED_SIDECAR_SHA,origin,sidecar,deadline)
            receipt["retention_receipt_sha256"]=sha(working/"bge_large_retention_receipt.json")
            receipt["last_removed"]=retained["removed"]
        receipt["total_elapsed"]=time.monotonic()-started
        atomic_json(working/"bge_large_bootstrap_receipt.json",receipt)
        emit(wrapper_complete=1,accepted=int(summary["accepted"]),last_removed=int(receipt.get("last_removed",False)))
        return 0
    except KeyboardInterrupt: return numeric_failure(Error(130),stage,working)
    except Exception as error: return numeric_failure(error,stage,working)
    finally: kill_group(ACTIVE_PROCESS);watchdog.cancel()

if __name__=="__main__": sys.exit(bootstrap())
'''

RUNTIME_FUNCTIONS=(Error,require,emit,sha,sha_bytes,signature,read,valid_sha,record,verify,atomic_bytes,atomic_json,
    inventory,metadata_check,manifest_body,validate_origin,shared_tokens,validate_sidecar,validate_payload,spec,extract_payload,
    dataset_metadata,find_payload,restore_sources,launch_command,finite,validate_profile,validate_completion,fsync_parent,file_state,
    completed_retention,materialize_model,kill_group,forward_numeric,run_bounded,numeric_failure)

def literals(source):
    value={}
    for n in ast.parse(source).body:
        if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name):
            try: value[n.targets[0].id]=ast.literal_eval(n.value)
            except (ValueError,TypeError): pass
    return value

def verify_sources(paths):
    require(set(paths)==set(SOURCE_PINS));raw={}
    for name,digest in SOURCE_PINS.items():
        path=Path(paths[name]);require(path.is_file() and not path.is_symlink() and sha(path)==digest)
        raw[name]=path.read_bytes();require(sha_bytes(raw[name])==digest)
    large=literals(raw["gpu_ce_bge_large_12h.py"]);base=literals(raw["gpu_ce_bge_rank.py"])
    require(large["PLAN_SHA"]==SOURCE_PINS["GPU_CE_BGE_LARGE_12H_PLAN.json"] and large["BASE_SHA"]==SOURCE_PINS["gpu_ce_bge_rank.py"]
        and large["BASE_PLAN_SHA"]==SOURCE_PINS["GPU_CE_BGE_PLAN.json"] and large["MODEL"]==MODEL
        and large["REVISION"]==REVISION and large["WEIGHTS_SHA"]==WEIGHTS_SHA and large["WEIGHTS_SIZE"]==WEIGHTS_SIZE
        and large["RUNTIME"]==RUNTIME and large["PINS"]==PINS and base["PLAN_SHA"]==SOURCE_PINS["GPU_CE_BGE_PLAN.json"])
    return raw

def canonical(value):
    if isinstance(value,dict): return {k:canonical(value[k]) for k in sorted(value)}
    if isinstance(value,(set,frozenset)): return sorted((canonical(x) for x in value),key=lambda x:json.dumps(x,sort_keys=True))
    if isinstance(value,(tuple,list)): return [canonical(x) for x in value]
    require(value is None or type(value) in (str,int,float,bool));return value

def wrapper_bytes(sources,sidecar_sha,fingerprint,declaration_sha,metadata_sha,remove_last=False):
    constants={n:globals()[n] for n in ("SOURCE_PINS","ORIGIN_SHA","ORIGIN_FP","SIDECAR_SHA","SIDECAR_FP","LARGE_METADATA_SHA","MODEL","REVISION","WEIGHTS_SHA","WEIGHTS_SIZE",
        "TOKEN_ASSETS","LARGE_ASSETS","BASE_ASSETS","OPTIONAL_SPM","PINS","BASE_FILES","SIDECAR_FILES","SELECTOR","RUNTIME",
        "BASE_DATASET","SIDECAR_DATASET","WORKING_ROOT","CACHE_ROOT","CHILD_SECONDS","OUTER_SECONDS")}
    constants.update(ACTIVE_PROCESS=None,EXPECTED_SIDECAR_SHA=sidecar_sha,EXPECTED_SIDECAR_FINGERPRINT=fingerprint,
        DECLARATION_SHA=declaration_sha,KERNEL_METADATA_SHA=metadata_sha,PACKAGER_SHA=sha(Path(__file__)),
        REMOVE_COMPLETED_LAST=remove_last,ENCODED_SOURCES={n:base64.b64encode(zlib.compress(raw,9)).decode() for n,raw in sources.items()})
    # No repr(set)/iteration-order literals. Exact model sources stay compressed BYTES.
    config=json.dumps(canonical(constants),sort_keys=True,separators=(",",":"),allow_nan=False)
    header="import base64,contextlib,hashlib,importlib.metadata,json,math,os,re,shutil,signal,stat,subprocess,sys,tempfile,threading,time,traceback,zipfile,zlib\nfrom pathlib import Path,PurePosixPath\nsys.dont_write_bytecode=True\n"
    value=header+"CONFIG_JSON="+repr(config)+"\nglobals().update(json.loads(CONFIG_JSON))\n\n"
    value+="\n\n".join(inspect.getsource(f) for f in RUNTIME_FUNCTIONS)+"\n"+BOOTSTRAP
    ast.parse(value);return value.encode()

def stage(paths,base,sidecar,output,child_sha,plan_sha,base_sha,sidecar_sha,declaration_sha,remove_last=False):
    require(child_sha==SOURCE_PINS["gpu_ce_bge_large_12h.py"] and plan_sha==SOURCE_PINS["GPU_CE_BGE_LARGE_12H_PLAN.json"]
        and base_sha==ORIGIN_SHA and sidecar_sha==SIDECAR_SHA and valid_sha(declaration_sha) and type(remove_last) is bool,2)
    output=Path(output).resolve();base=Path(base).resolve();sidecar=Path(sidecar).resolve();require(not output.exists(),4)
    for path in [base,sidecar,*map(Path,paths.values())]:
        path=path.resolve();require(path!=output and not output.is_relative_to(path) and not path.is_relative_to(output),2)
    sources=verify_sources(paths);origin=validate_origin(base,base_sha);info=validate_sidecar(sidecar,sidecar_sha,origin)
    kernel=(json.dumps(kernel_metadata(),sort_keys=True,indent=2)+"\n").encode()
    wrapper=wrapper_bytes(sources,sidecar_sha,info["manifest"]["fingerprint"],declaration_sha,sha_bytes(kernel),remove_last)
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".bge_large_stage_",dir=output.parent) as tmp:
        root=Path(tmp);(root/"kernel").mkdir();(root/"dataset").mkdir()
        atomic_bytes(root/"kernel"/CODE_NAME,wrapper);atomic_bytes(root/"kernel/kernel-metadata.json",kernel)
        atomic_json(root/"dataset/dataset-metadata.json",dataset_metadata())
        archive=make_sidecar_zip(sidecar,root/"dataset/bge_large_sidecar.zip",sidecar_sha,origin)
        proof={"version":1,"source_sha256":SOURCE_PINS,"packager_sha256":sha(Path(__file__)),"wrapper_sha256":sha_bytes(wrapper),
            "kernel_metadata_sha256":sha_bytes(kernel),"dataset_metadata":record(root/"dataset/dataset-metadata.json"),
            "base_prepared_sha256":base_sha,"base_prepared_fingerprint":ORIGIN_FP,"sidecar_sha256":sidecar_sha,
            "sidecar_fingerprint":info["manifest"]["fingerprint"],"declaration_sha256":declaration_sha,"archive":archive,
            "archive_files":4,"kernel_id":KERNEL_ID,"dataset_sources":[BASE_DATASET,SIDECAR_DATASET],"private_required":True,
            "base_payload_repackaged":False,"data_embedded_in_code":False,"pins":PINS,"assets":info["metadata"]["files"],
            "child_seconds":CHILD_SECONDS,"outer_seconds":OUTER_SECONDS,"remove_completed_last":remove_last,
            "network_executed":False,"model_loaded":False,"job_launched":False}
        atomic_json(root/"stage_receipt.json",proof)
        require(verify_sources(paths)==sources);validate_origin(base,base_sha);validate_sidecar(sidecar,sidecar_sha,origin)
        require(sha(root/"kernel"/CODE_NAME)==proof["wrapper_sha256"]);root.rename(output)
    return proof

def _clone_delta_proof():
    """Exact production-byte comparison to approved7h; self-test additions excluded."""
    parent=(ROOT/"prepare_bge_large_kaggle.py").read_bytes();require(sha_bytes(parent)==PARENT_PACKAGER_SHA)
    value=parent.decode()
    replacements=json.loads('{"05b758d653177514c3a1fd00f8fb45a9a1cd54f6a0e0481eeb0e8cea637f8e40":"fd38204e7f0c8c067b5f13be7e6a1d1bab618c717895ffe7efa6a99dcfed6bd3","1bf6deb0d066aff577608e83c6fdbab6da1bd823e3d940be74be6cc223b17a6e":"6fa8aa5879a98213f6003f10149034a880fdfde305ba5e9351399f86d930d50f","24600":"42600","25200":"43200","408cda3a37e9108cdb0a8af490ab671dd4e374658e7be5bea3f67bf9892d7e53":"f7c1867be140b4deb6a362dff2f99ccbff8d98f822b2094bbc297da2e7a42f4c","8e4fb9157e1dfa483a6156e8504a3223520ddec70e882363dc9d35672f3a012a":"e6a23ba449b1430f090e0f34489853e83726777b34e0da6a28f52219b661474d","GPU_CE_BGE_LARGE_PLAN.json":"GPU_CE_BGE_LARGE_12H_PLAN.json","PM-only BGE Large packaging.":"PM-only BGE Large12 packaging.","data304 bge large rerank 20261123":"data304 bge large12 rerank 20261123","data304 bge large sidecar 20261123":"data304 bge large12 sidecar 20261123","gpu_ce_bge_large_rank.py":"gpu_ce_bge_large_12h.py","kaggle_bge_large_rerank.py":"kaggle_bge_large12_rerank.py","prepare_bge_large_kaggle":"prepare_bge_large12_kaggle","pure30101/data304-bge-large-rerank-20261123":"pure30101/data304-bge-large12-rerank-20261123","pure30101/data304-bge-large-sidecar-20261123":"pure30101/data304-bge-large12-sidecar-20261123"}')
    for old,new in replacements.items(): value=value.replace(old,new)
    current=Path(__file__).read_bytes().decode()
    current=current.replace('PARENT_PACKAGER_SHA="'+PARENT_PACKAGER_SHA+'"\n',"",1)
    expected_prefix=value[:value.index("\ndef self_test():")+1]
    actual_prefix=current[:current.index("\ndef _clone_delta_proof():")+1]
    require(expected_prefix==actual_prefix)
    expected_suffix=value[value.rindex("\ndef main(argv=None):")+1:]
    actual_suffix=current[current.rindex("\ndef main(argv=None):")+1:]
    require(expected_suffix==actual_suffix)
    return {"production_prefix_sha256":sha_bytes(actual_prefix.encode()),"production_suffix_sha256":sha_bytes(actual_suffix.encode())}

def self_test():
    """Fabricated opaque bytes + mocked bootstrap only; never imports ML engines."""
    from unittest.mock import patch,MagicMock
    from types import ModuleType,SimpleNamespace
    checks=0
    def check(value):
        nonlocal checks
        require(value);checks+=1
    def fails(call,code=None):
        nonlocal checks
        try: call()
        except Error as e: require(code is None or e.code==code);checks+=1
        else: require(False)
    paths={n:ROOT/n for n in SOURCE_PINS};sources=verify_sources(paths)
    check(bool(_clone_delta_proof()))
    check(CHILD_SECONDS==42600 and CHILD_SECONDS+570+30==OUTER_SECONDS==43200)
    check(SIDECAR_SHA=="fd38204e7f0c8c067b5f13be7e6a1d1bab618c717895ffe7efa6a99dcfed6bd3"
        and SIDECAR_FP=="f7c1867be140b4deb6a362dff2f99ccbff8d98f822b2094bbc297da2e7a42f4c"
        and LARGE_METADATA_SHA=="2dc037bee72e431918717ac7c41cf4df012122901fe0ce9d4013b516dcb3e8e5")
    check(literals(sources["gpu_ce_bge_large_12h.py"])["ORIGIN_SHA"]==ORIGIN_SHA)
    sentinel=b"PRIVATE_SYNTHETIC_OPAQUE_NO_REAL_ARRAYS_619732"
    def fixture_base(root):
        root.mkdir()
        for n in BASE_FILES:
            if n.endswith(".npz"): atomic_bytes(root/n,sentinel+n.encode())
        meta={"version":1,"model":"BAAI/bge-reranker-base","revision":"2cfc18c9415c912f9d8155881c133215df768a70","files":BASE_ASSETS}
        atomic_json(root/"model_metadata.json",meta)
        proof={"kind":"fresh_bge_xlmr_packing_v1","model":meta["model"],"revision":meta["revision"],
            "code_sha256":SOURCE_PINS["gpu_ce_bge_rank.py"],"plan_sha256":SOURCE_PINS["GPU_CE_BGE_PLAN.json"],
            "model_metadata_sha256":sha(root/"model_metadata.json"),"pins":PINS,"reuse_bert_arrays":False,"reuse_e5_arrays":False,
            "assets":{k:v for k,v in BASE_ASSETS.items() if k!="model.safetensors"},"special_ids":{"bos":0,"sep":2,"pad":1},
            "native_pair_template":[0,"query",2,2,"product",2],"packing":{"max_length":512,"query_length":344,"doc_length":160}}
        atomic_json(root/"compatibility.json",proof);atomic_json(root/"incumbent.json",{"synthetic_metadata":1})
        body={"version":1,"kind":"ce_bge_prepared_v1","code_sha256":SOURCE_PINS["gpu_ce_bge_rank.py"],
            "plan_sha256":SOURCE_PINS["GPU_CE_BGE_PLAN.json"],"pins":PINS,"counts":{"products":50000,"fit":16000,"dev":2000,"test":19858},
            "fresh_bge_arrays":True,"audit_used":False,"test_labels":False,"heldout_labels_used_for_negatives":False,
            "files":{n:record(root/n) for n in BASE_FILES},"model_metadata_sha256":sha(root/"model_metadata.json"),
            "tokenizer_proof_sha256":sha(root/"compatibility.json"),"incumbent_sha256":sha(root/"incumbent.json")}
        atomic_json(root/"prepared.json",{**body,"fingerprint":signature(body)})
        return sha(root/"prepared.json"),signature(body)
    def fixture_side(root,origin):
        root.mkdir();atomic_json(root/"large_model_metadata.json",{"version":1,"model":MODEL,"revision":REVISION,"files":LARGE_ASSETS})
        for n in ("dev_candidates.npz","test_candidates.npz"): atomic_bytes(root/n,sentinel+n.encode())
        body={"version":1,"kind":"ce_bge_large_sidecar_v1","code_sha256":SOURCE_PINS["gpu_ce_bge_large_12h.py"],
            "plan_sha256":SOURCE_PINS["GPU_CE_BGE_LARGE_12H_PLAN.json"],"base_source_sha256":SOURCE_PINS["gpu_ce_bge_rank.py"],
            "base_plan_sha256":SOURCE_PINS["GPU_CE_BGE_PLAN.json"],"base_prepared_sha256":ORIGIN_SHA,"base_prepared_fingerprint":ORIGIN_FP,
            "shared_tokenizer":shared_tokens(origin),"large_metadata_sha256":sha(root/"large_model_metadata.json"),"selector":SELECTOR,
            "files":{n:record(root/n) for n in SIDECAR_FILES},"fit_file":origin["manifest"]["files"]["fit.npz"],
            "incumbent_sha256":origin["manifest"]["incumbent_sha256"],"audit_used":False,"test_labels":False}
        atomic_json(root/"large_prepared.json",{**body,"fingerprint":signature(body)});return sha(root/"large_prepared.json")
    def fixture_run(root,origin,side,side_sha,gain=True):
        root.mkdir(parents=True);atomic_bytes(root/"best_model.pt",b"fake selected model");atomic_bytes(root/"best_dev.npz",b"fake selected scores")
        identity={"code_sha256":SOURCE_PINS["gpu_ce_bge_large_12h.py"],"plan_sha256":SOURCE_PINS["GPU_CE_BGE_LARGE_12H_PLAN.json"],
            "model":MODEL,"revision":REVISION,"weights_sha256":WEIGHTS_SHA,"runtime":RUNTIME,"sidecar_sha256":side_sha,
            "base_prepared_sha256":ORIGIN_SHA,"base_prepared_fingerprint":ORIGIN_FP,"base_source_sha256":SOURCE_PINS["gpu_ce_bge_rank.py"],
            "base_plan_sha256":SOURCE_PINS["GPU_CE_BGE_PLAN.json"],"pins":PINS,"max_seconds":CHILD_SECONDS,
            "large_metadata_sha256":side["manifest"]["large_metadata_sha256"],"selector":SELECTOR}
        stat_={"gpu_free":2**30,"gpu_total":16*2**30,"gpu_peak_reserved":10*2**30,"gpu_peak_allocated":9*2**30,
            "host_available":8*2**30,"host_peak_rss":2**30,"disk_free":100*2**30,"resident_checkpoint_bytes":0}
        profile={"identity_fingerprint":signature(identity),"attempted":3,"applied":2,"skipped":1,"inference_microbatch":32,"padding":512,
            "post_adam_inference":True,"full_checkpoint_restore_passed":True,"quality_metrics_computed":False,"profile_checkpoint_removed":True,
            "pristine_parameter_hash":"1"*64,"checkpoint_file":{"sha256":"2"*64,"size":1000},"resource_checks":[[stat_,stat_] for _ in range(8)],
            "training_seconds":[4.,2.,2.5],"inference_pairs_per_second":[300.,250.,275.],"checkpoint_write_seconds":1.,"checkpoint_restore_seconds":2.}
        atomic_json(root/"identity.json",identity);atomic_json(root/"benchmark.json",profile)
        atomic_json(root/"budget_estimate.json",{"accepted":True,"inference_pairs_per_gpu_microbatch":32,"inference_pairs":2385800,
            "reserve_seconds":3600,"attempts":250,"estimated_seconds":15000.,"remaining_seconds":24000.})
        history=[{"epoch":e,"new_rrf_weight":w,"ce_r1":.2,"ce_r10":.7,"fused_r10":.75 if gain and w else .7395}
            for e in (0,1) for w in (0,1,2,4)]
        best=max(history,key=lambda x:x["fused_r10"])
        selection={"identity":identity,"history":history,"best":best,"accepted":gain,"selected_epoch":best["epoch"],"new_rrf_weight":best["new_rrf_weight"],
            "baseline_r10":.7395,"benchmark_sha256":sha(root/"benchmark.json"),"incumbent_sha256":origin["manifest"]["incumbent_sha256"],
            "audit_used":False,"test_tuning":False,"public_tuning":False,"selection_biased_dev":True,"attempted":250,"applied":249,"skipped":1,
            "schedule_max_updates":250,"checkpoint_sha256":sha(root/"best_model.pt"),"best_dev_sha256":sha(root/"best_dev.npz")}
        atomic_json(root/"selection.json",selection);atomic_json(root/"progress.json",{"phase":"done","cursor":250,"attempted":250,"applied":249,"skipped":1})
        receipts={}
        if gain:
            cfg={"kind":"ce_bge_large_incumbent100_rrf_addition","model":MODEL,"revision":REVISION,"base_weights_sha256":WEIGHTS_SHA,
                "code_sha256":identity["code_sha256"],"plan_sha256":identity["plan_sha256"],"base_companion_sha256":SOURCE_PINS["gpu_ce_bge_rank.py"],
                "base_companion_plan_sha256":SOURCE_PINS["GPU_CE_BGE_PLAN.json"],"base_prepared_sha256":ORIGIN_SHA,"base_prepared_fingerprint":ORIGIN_FP,
                "sidecar_sha256":side_sha,"large_metadata_sha256":identity["large_metadata_sha256"],"shared_tokenizer":side["manifest"]["shared_tokenizer"],
                "selector":SELECTOR,"fit_file_sha256":origin["manifest"]["files"]["fit.npz"]["sha256"],"incumbent_sha256":selection["incumbent_sha256"],
                "runtime":RUNTIME,"selected_checkpoint_sha256":selection["checkpoint_sha256"],"selected_epoch":best["epoch"],"new_rrf_weight":best["new_rrf_weight"],
                "selection_receipt_sha256":sha(root/"selection.json"),"benchmark_sha256":sha(root/"benchmark.json"),"attempted":250,"applied":249,"skipped":1}
            for split in ("dev","test"):
                atomic_bytes(root/(split+"_scores.npz"),b"fake source");atomic_bytes(root/("fused_"+split+"_scores.npz"),b"fake fused")
                name=split+"_export.json";atomic_json(root/name,{"source":record(root/(split+"_scores.npz")),
                    "fused":record(root/("fused_"+split+"_scores.npz")),"scoring_config":cfg,"test_labels_used":False});receipts[split]=record(root/name)
        atomic_json(root/"completion.json",{"identity":identity,"selection_sha256":sha(root/"selection.json"),"accepted":gain,"export_receipts":receipts})
        atomic_bytes(root/"last.pt",b"only fabricated temporary optimizer resume")
    with tempfile.TemporaryDirectory(prefix="bge_large_packager_synthetic_") as tmp:
        root=Path(tmp);base=root/"base";base_sha,base_fp=fixture_base(base)
        # Only utility identities are substituted for fabricated bytes. No child
        # module is imported and NO Base/Large globals/source bytes are patched.
        with patch.multiple(sys.modules[__name__],ORIGIN_SHA=base_sha,ORIGIN_FP=base_fp),contextlib.ExitStack() as declarations:
            origin=validate_origin(base,base_sha);side=root/"sidecar";side_sha=fixture_side(side,origin)
            declarations.enter_context(patch.multiple(sys.modules[__name__],SIDECAR_SHA=side_sha,
                SIDECAR_FP=read(side/"large_prepared.json")["fingerprint"],LARGE_METADATA_SHA=sha(side/"large_model_metadata.json")))
            info=validate_sidecar(side,side_sha,origin)
            # A matching/re-signed7h sidecar still cannot substitute its producer.
            stale=root/"old7h_sidecar";shutil.copytree(side,stale)
            body=read(stale/"large_prepared.json");body.pop("fingerprint")
            body["code_sha256"]="1bf6deb0d066aff577608e83c6fdbab6da1bd823e3d940be74be6cc223b17a6e"
            body["plan_sha256"]="8e4fb9157e1dfa483a6156e8504a3223520ddec70e882363dc9d35672f3a012a"
            body["fingerprint"]=signature(body);atomic_json(stale/"large_prepared.json",body)
            with patch.multiple(sys.modules[__name__],SIDECAR_SHA=sha(stale/"large_prepared.json"),SIDECAR_FP=body["fingerprint"]):
                fails(lambda:validate_sidecar(stale,sha(stale/"large_prepared.json"),origin))
            fails(lambda:verify_sources({**paths,"gpu_ce_bge_large_12h.py":ROOT/"gpu_ce_bge_large_rank.py"}))
            check(info["manifest"]["fit_file"]==origin["manifest"]["files"]["fit.npz"])
            fails(lambda:validate_origin(base,"0"*64));fails(lambda:validate_sidecar(side,"0"*64,origin))
            original=(side/"dev_candidates.npz").read_bytes();(side/"dev_candidates.npz").write_bytes(b"tampered")
            fails(lambda:validate_sidecar(side,side_sha,origin));(side/"dev_candidates.npz").write_bytes(original)
            atomic_bytes(side/"fit.npz",b"forbidden duplicate token/fit file");fails(lambda:validate_sidecar(side,side_sha,origin));(side/"fit.npz").unlink()
            fails(lambda:metadata_check(origin["metadata"],True))
            check(all(BASE_ASSETS[n]==LARGE_ASSETS[n] for n in TOKEN_ASSETS) and BASE_ASSETS["config.json"]!=LARGE_ASSETS["config.json"])
            declaration="a"*64;out=root/"staged"
            with patch("subprocess.Popen",side_effect=AssertionError("no live launch")):
                proof=stage(paths,base,side,out,SOURCE_PINS["gpu_ce_bge_large_12h.py"],SOURCE_PINS["GPU_CE_BGE_LARGE_12H_PLAN.json"],base_sha,side_sha,declaration)
            check(proof["archive_files"]==4 and proof["base_payload_repackaged"] is False and proof["job_launched"] is False)
            wrapper=(out/"kernel"/CODE_NAME).read_bytes();constants=literals(wrapper);config=json.loads(constants["CONFIG_JSON"])
            check(set(config["ENCODED_SOURCES"])==set(SOURCE_PINS) and all(
                zlib.decompress(base64.b64decode(config["ENCODED_SOURCES"][n]))==sources[n] for n in SOURCE_PINS))
            check(sentinel not in wrapper and (base/"prepared.json").read_bytes() not in wrapper and (side/"large_prepared.json").read_bytes() not in wrapper)
            check(config["CHILD_SECONDS"]==42600 and config["OUTER_SECONDS"]==43200 and config["REMOVE_COMPLETED_LAST"] is False)
            check(config["BASE_FILES"]==sorted(BASE_FILES) and config["SIDECAR_FILES"]==sorted(SIDECAR_FILES))
            reversed_sources=dict(reversed(list(sources.items())))
            check(wrapper==wrapper_bytes(reversed_sources,side_sha,info["manifest"]["fingerprint"],declaration,proof["kernel_metadata_sha256"]))
            enabled=literals(wrapper_bytes(sources,side_sha,info["manifest"]["fingerprint"],declaration,proof["kernel_metadata_sha256"],True))
            check(json.loads(enabled["CONFIG_JSON"])["REMOVE_COMPLETED_LAST"] is True)
            check(read(out/"kernel/kernel-metadata.json")==kernel_metadata() and kernel_metadata()["dataset_sources"]==[BASE_DATASET,SIDECAR_DATASET]
                and kernel_metadata()["kernel_sources"]==[] and kernel_metadata()["competition_sources"]==[] and kernel_metadata()["model_sources"]==[]
                and kernel_metadata()["is_private"] is True and kernel_metadata()["enable_gpu"] is True
                and kernel_metadata()["enable_internet"] is True and kernel_metadata()["enable_tpu"] is False)
            check(read(out/"dataset/dataset-metadata.json")["licenses"]==[{"name":"unknown"}])
            check({p.name for p in (out/"dataset").iterdir()}=={"bge_large_sidecar.zip","dataset-metadata.json"})
            archive=out/"dataset/bge_large_sidecar.zip";extracted=extract_payload(archive,root/"extracted","sidecar",side_sha,origin)
            check(all((side/n).read_bytes()==(extracted/n).read_bytes() for n in set(SIDECAR_FILES)|{"large_prepared.json"}))
            base_zip=root/"fabricated_base.zip"
            with zipfile.ZipFile(base_zip,"w") as z:
                for name in sorted(set(BASE_FILES)|{"prepared.json"}): z.write(base/name,name)
            moved_base=extract_payload(base_zip,root/"extracted_base","base",base_sha)
            check(all((base/n).read_bytes()==(moved_base/n).read_bytes() for n in set(BASE_FILES)|{"prepared.json"}))
            fails(lambda:stage(paths,base,side,root/"wrong","f"*64,SOURCE_PINS["GPU_CE_BGE_LARGE_12H_PLAN.json"],base_sha,side_sha,declaration),2)
            fails(lambda:stage(paths,base,side,out,SOURCE_PINS["gpu_ce_bge_large_12h.py"],SOURCE_PINS["GPU_CE_BGE_LARGE_12H_PLAN.json"],base_sha,side_sha,declaration),4)
            check(not (root/"wrong").exists())
            changed=root/"wrong_base_source.py";changed.write_bytes(sources["gpu_ce_bge_rank.py"]+b"\n# tamper\n")
            fails(lambda:verify_sources({**paths,"gpu_ce_bge_rank.py":changed}))
            corrupted=root/"changed_shared";shutil.copytree(side,corrupted)
            value=read(corrupted/"large_prepared.json");value.pop("fingerprint")
            value["shared_tokenizer"]["tokenizer_files"]["tokenizer_config.json"]["sha256"]="f"*64
            value["fingerprint"]=signature(value);atomic_json(corrupted/"large_prepared.json",value)
            with patch.multiple(sys.modules[__name__],SIDECAR_SHA=sha(corrupted/"large_prepared.json"),SIDECAR_FP=value["fingerprint"]):
                fails(lambda:validate_sidecar(corrupted,sha(corrupted/"large_prepared.json"),origin))
            # Malformed archives: traversal,duplicate,symlink,size mismatch.
            import warnings
            def bad_zip(name,mode):
                path=root/(name+".zip")
                with zipfile.ZipFile(archive) as z,zipfile.ZipFile(path,"w") as target,warnings.catch_warnings():
                    warnings.simplefilter("ignore");entries=[(i,z.read(i)) for i in z.infolist()]
                    if mode=="path": entries.append(("../outside",b"x"))
                    if mode=="duplicate": entries.append(entries[0])
                    if mode=="symlink": entries[0][0].external_attr=(stat.S_IFLNK|0o777)<<16
                    for i,raw in entries: target.writestr(i,b"wrong" if mode=="size" and getattr(i,"filename",None)=="dev_candidates.npz" else raw)
                return path
            for mode in ("path","duplicate","symlink","size"):
                bad=bad_zip("bad_"+mode,mode);fails(lambda:extract_payload(bad,root/("reject_"+mode),"sidecar",side_sha,origin))
            check(not (root/"outside").exists())
            runtime={"__name__":"synthetic_large_wrapper","__file__":str(out/"kernel"/CODE_NAME)};exec(compile(wrapper,CODE_NAME,"exec"),runtime)
            relocated=runtime["restore_sources"](root/"relocated",config["ENCODED_SOURCES"])
            check(all(sha(relocated/n)==v for n,v in SOURCE_PINS.items()))
            atomic_bytes(relocated/"forbidden.py",b"synthetic forbidden companion")
            fails(lambda:restore_sources(root/"relocated",config["ENCODED_SOURCES"]));(relocated/"forbidden.py").unlink()
            bad_payload=dict(config["ENCODED_SOURCES"]);bad_payload["gpu_ce_bge_rank.py"]=base64.b64encode(zlib.compress(b"wrong companion")).decode()
            fails(lambda:restore_sources(root/"bad_sources",bad_payload))
            inputs=root/"inputs";mount=inputs/"private_sidecar";mount.mkdir(parents=True);shutil.copyfile(archive,mount/"sidecar.zip")
            found=runtime["find_payload"](inputs,root/"input_cache","sidecar",side_sha,origin);check(sha(found/"large_prepared.json")==side_sha)
            for n in set(SIDECAR_FILES)|{"large_prepared.json"}: shutil.copyfile(side/n,mount/n)
            check(sha(runtime["find_payload"](inputs,root/"both_cache","sidecar",side_sha,origin)/"large_prepared.json")==side_sha)
            (mount/"sidecar.zip").unlink();check(find_payload(inputs,root/"auto_cache","sidecar",side_sha,origin)==mount)
            shutil.copytree(mount,inputs/"ambiguous");fails(lambda:find_payload(inputs,root/"ambiguous_cache","sidecar",side_sha,origin),8)
            empty=root/"empty_inputs";empty.mkdir();fails(lambda:find_payload(empty,root/"none_cache","sidecar",side_sha,origin),8)
            command=launch_command(relocated,base,side,side_sha,root/"model",root/"work")
            check(command[:6]==[sys.executable,"-m","torch.distributed.run","--standalone","--nnodes=1","--nproc_per_node=2"]
                and command[-2:]==["--max-seconds","42600"] and command[command.index("--base-code")+1]==str(relocated/"gpu_ce_bge_rank.py"))
            # Completion and optional retention use actual synthetic files only.
            complete=root/"complete";fixture_run(complete,origin,info,side_sha)
            summary=validate_completion(complete,side_sha,origin,info);check(summary["accepted"] is True)
            atomic_json(complete/"budget_stop.json",{"stage":3});fails(lambda:validate_completion(complete,side_sha,origin,info),9);(complete/"budget_stop.json").unlink()
            p=read(complete/"benchmark.json");bad=json.loads(json.dumps(p));bad["inference_microbatch"]=8
            fails(lambda:validate_profile(bad,read(complete/"identity.json")))
            for field,val in (("applied",0),("full_checkpoint_restore_passed",False),("quality_metrics_computed",True)):
                fails(lambda:validate_profile({**p,field:val},read(complete/"identity.json")))
            raw=(complete/"test_scores.npz").read_bytes();(complete/"test_scores.npz").write_bytes(b"tampered")
            fails(lambda:validate_completion(complete,side_sha,origin,info));(complete/"test_scores.npz").write_bytes(raw)
            for case in ("remove","budget","incomplete"):
                work=root/("retention_"+case);work.mkdir();run=work/"bge_large_run";shutil.copytree(complete,run)
                protected={n.name:record(n) for n in run.iterdir() if n.name!="last.pt"};last=record(run/"last.pt")
                with patch(__name__+".WORKING_ROOT",str(work)):
                    if case=="incomplete":
                        atomic_json(run/"budget_stop.json",{"stage":3});fails(lambda:completed_retention(summary,side_sha,origin,info,time.monotonic()+300),9)
                        check((run/"last.pt").exists() and not (work/"bge_large_retention_receipt.json").exists());continue
                    result=completed_retention(summary,side_sha,origin,info,time.monotonic()+(20 if case=="budget" else 300))
                check(result["removed"] is (case=="remove") and (run/"last.pt").exists() is (case!="remove"))
                check(all(record(run/n)==v for n,v in protected.items()))
                if case=="remove":
                    check(result["sha256"]==last["sha256"] and result["size"]==last["size"] and result["reclaimed_bytes"]==last["size"])
                    check(validate_completion(run,side_sha,origin,info)==summary)
                else: check(result["skipped_budget"] is True)
            negative=root/"negative";fixture_run(negative,origin,info,side_sha,False)
            check(validate_completion(negative,side_sha,origin,info)["accepted"] is False)
            work=root/"unlink_refused";work.mkdir();run=work/"bge_large_run";shutil.copytree(complete,run)
            real_unlink=Path.unlink;attempts=[]
            def blocked_unlink(path,*args,**kwargs):
                if path==run/"last.pt": attempts.append(path);raise PermissionError()
                return real_unlink(path,*args,**kwargs)
            with patch(__name__+".WORKING_ROOT",str(work)),patch.object(Path,"unlink",blocked_unlink):
                refused=completed_retention(summary,side_sha,origin,info,time.monotonic()+300)
            check(refused["removed"] is False and refused["unlink_failed"] is True and attempts==[run/"last.pt"] and (run/"last.pt").exists())
            # Regular-file materialization tests use tiny public-like fake bytes.
            snapshot=root/"tiny_snapshot";snapshot.mkdir();(snapshot/"fake.bin").write_bytes(b"fake public model bytes")
            files={"fake.bin":record(snapshot/"fake.bin")}
            with patch(__name__+".metadata_check",return_value=files):
                copied=materialize_model(snapshot,root/"tiny_regular",{})
            check((copied/"fake.bin").read_bytes()==(snapshot/"fake.bin").read_bytes() and not (copied/"fake.bin").is_symlink())
            # Full generated bootstrap is mocked below; no live install/HF/GPU.
            hub=ModuleType("huggingface_hub");utils=ModuleType("huggingface_hub.utils");utils.disable_progress_bars=MagicMock()
            torch=ModuleType("torch");torch.__version__="synthetic";torch.version=SimpleNamespace(cuda="synthetic")
            torch.cuda=SimpleNamespace(is_available=lambda:True,device_count=lambda:2,get_device_name=lambda i:"synthetic T4")
            fake_clock=SimpleNamespace(monotonic=MagicMock(return_value=100.));timer=MagicMock();calls=[];installed=[False]
            runtime["WORKING_ROOT"]=str(root/"mock_work");runtime["CACHE_ROOT"]=str(root/"mock_cache")
            def download(**kwargs):
                path=Path(runtime["CACHE_ROOT"])/"hf/hub/snapshots"/REVISION;path.mkdir(parents=True);return str(path)
            hub.snapshot_download=MagicMock(side_effect=download)
            def model_copy(snapshot,dest,meta): Path(dest).mkdir();return Path(dest)
            def fake_run(argv,deadline,env=None):
                calls.append((argv,deadline,env))
                if "pip" in argv: installed[0]=True
                return 0
            with patch.dict(runtime,{"find_payload":lambda inputs,cache,kind,*rest:base if kind=="base" else side,
                    "materialize_model":model_copy,"run_bounded":fake_run,"time":fake_clock,"validate_completion":lambda *args:summary}),\
                 patch.dict(sys.modules,{"huggingface_hub":hub,"huggingface_hub.utils":utils,"torch":torch}),\
                 patch("threading.Timer",return_value=timer) as timers,patch.dict(os.environ,dict(os.environ)),\
                 patch("importlib.metadata.version",side_effect=lambda n:PINS[n] if installed[0] else "synthetic-mismatch"),\
                 contextlib.redirect_stdout(io.StringIO()):
                check(runtime["bootstrap"]()==0 and len(calls)==2)
                check(set(calls[0][0][7:])=={n+"=="+v for n,v in PINS.items()} and not any(x.startswith("torch==") for x in calls[0][0]))
                requested=hub.snapshot_download.call_args.kwargs
                check(requested["repo_id"]==MODEL and requested["revision"]==REVISION and len(requested["allow_patterns"])==5
                    and Path(requested["cache_dir"]).is_relative_to(Path(runtime["CACHE_ROOT"])))
                check(calls[1][0][-2:]==["--max-seconds","42600"] and calls[1][2]["HF_HUB_OFFLINE"]=="1"
                    and calls[1][2]["TRANSFORMERS_OFFLINE"]=="1"
                    and calls[1][2].get("CUDA_VISIBLE_DEVICES")==os.environ.get("CUDA_VISIBLE_DEVICES"))
                check(timers.call_args.args[0]==43200 and timer.start.called and timer.cancel.called)
                calls.clear();runtime["CACHE_ROOT"]=str(root/"slow_cache");fake_clock.monotonic.side_effect=[0.,571.]
                check(runtime["bootstrap"]()==124 and not calls)
            captured=io.StringIO()
            with contextlib.redirect_stdout(captured): numeric_failure(RuntimeError("https://private.invalid/secret"),3,root/"safe_error")
            check("https" not in (root/"safe_error/bge_large_bootstrap_error.json").read_text() and "secret" not in captured.getvalue())
        check(verify_sources(paths)==sources)
        check(sha(ROOT/"prepare_bge_large_kaggle.py")==PARENT_PACKAGER_SHA)
        # Rendering must be invariant across actual interpreter hash seeds too.
        helper="import prepare_bge_large12_kaggle as m; p={n:b'synthetic source bytes' for n in m.SOURCE_PINS}; print(m.sha_bytes(m.wrapper_bytes(p,'0'*64,'1'*64,'2'*64,'3'*64)))"
        generated=[]
        for seed in (1,271):
            env=dict(os.environ);env["PYTHONHASHSEED"]=str(seed)
            result=subprocess.run([sys.executable,"-B","-c",helper],cwd=ROOT,env=env,capture_output=True,timeout=15,check=True)
            generated.append(result.stdout.decode().strip());require(valid_sha(generated[-1]))
        check(generated[0]==generated[1])
        for argv in ([],["stage"],["unknown"]):
            with contextlib.redirect_stdout(io.StringIO()): check(main(argv)==2)
    emit(self_test_passed=1,checks=checks,real_staging_executed=0,network_executed=0,model_loaded=0)

def main(argv=None):
    class Parser(argparse.ArgumentParser):
        def error(self,message): raise Error(2)
    try:
        parser=Parser();commands=parser.add_subparsers(dest="command",required=True,parser_class=Parser)
        commands.add_parser("self-test");p=commands.add_parser("stage")
        p.add_argument("--large-child-source",type=Path,default=ROOT/"gpu_ce_bge_large_12h.py")
        p.add_argument("--large-plan",type=Path,default=ROOT/"GPU_CE_BGE_LARGE_12H_PLAN.json")
        p.add_argument("--base-code",type=Path,default=ROOT/"gpu_ce_bge_rank.py")
        p.add_argument("--base-plan",type=Path,default=ROOT/"GPU_CE_BGE_PLAN.json")
        for name in ("base-prepared-dir","sidecar-dir","output-dir"): p.add_argument("--"+name,type=Path,required=True)
        for name in ("child","plan","base","sidecar"): p.add_argument("--expected-"+name+"-sha",required=True)
        p.add_argument("--declaration-sha",required=True);p.add_argument("--remove-completed-last",action="store_true")
        args=parser.parse_args(argv)
        if args.command=="self-test": self_test()
        else:
            paths={"gpu_ce_bge_large_12h.py":args.large_child_source,"GPU_CE_BGE_LARGE_12H_PLAN.json":args.large_plan,
                "gpu_ce_bge_rank.py":args.base_code,"GPU_CE_BGE_PLAN.json":args.base_plan}
            result=stage(paths,args.base_prepared_dir,args.sidecar_dir,args.output_dir,args.expected_child_sha,args.expected_plan_sha,
                args.expected_base_sha,args.expected_sidecar_sha,args.declaration_sha,args.remove_completed_last)
            emit(stage_complete=1,archive_files=4,archive_bytes=result["archive"]["size"],job_launched=0)
        return 0
    except KeyboardInterrupt: return numeric_failure(Error(130),0)
    except Exception as error: return numeric_failure(error,0)

if __name__=="__main__": sys.exit(main())
