"""Opaque, source-pinned ColBERT hard-negative V2 timing-protocol packaging with exact existing private input reuse; stage is PM-only.

No imports of experiment code, arrays, model libraries or the Kaggle SDK.
`self-test` uses fabricated bytes only; generated runtime is never executed.
"""
from __future__ import annotations
import argparse
import ast
import base64
import hashlib
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import traceback
from types import SimpleNamespace
import zipfile
import zlib

MODEL = "colbert-ir/colbertv2.0"
REVISION = "c1e84128e85ef755c096a95bdb06b47793b13acf"
PLAN_SHA = "a14083ef677bcd5e0e6a4cac8643313337ebebcefaabd6a08bee20ef0709d089"
DATA_PLAN_SHA = "8c1b224995ba09f50452fe7b5084081fdeafe7b8d4b673c6f9ee00d914a716b5"
PREPARED_SHA = "58ddb220d881f4612ca77a632c33808661246a1edb08ae1f49eec9a8b9064014"
PUBLIC_SHA = "62f06151191ee7a284edea21398dcafc1f000298a81e43a7ea971c83b786bbe8"
WEIGHTS_SHA = "3f58890b1dfdfec066ef12ba431fa9d56992da9e30a53489242c4156e37e9017"
WEIGHTS_SIZE = 438349816
PINS = {"transformers": "4.57.3", "huggingface-hub": "0.36.2", "tokenizers": "0.22.2", "safetensors": "0.8.0"}
SOURCE_NAMES = ("gpu_colbert_core.py", "prepare_colbert_train_v1.py", "gpu_colbert_train_v1.py", "GPU_COLBERT_TRAIN_V1_PLAN.json", "gpu_colbert_hard_v2.py", "GPU_COLBERT_HARD_V2_PLAN.json")
PAYLOAD_NAMES = ("colbert_train_prepared.json", "tokens_catalog.npz", "tokens_fit.npz", "tokens_dev.npz", "tokens_test.npz")
ASSET_NAMES = ("config.json", "artifact.metadata", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt", "model.safetensors")
MAX_PAYLOAD = 256 << 20
DATASET = "pure30101/data304-colbert-train-inputs-20261123"
KERNEL = "pure30101/data304-colbert-hard2-20261123"
FIXED_SOURCE_SHA = {SOURCE_NAMES[0]: "d994f1b2f70fffbd777bb3e2c87b1f3c04a3957670faa312ced26a1955a88003", SOURCE_NAMES[1]: "52aedcfa0f1a9e46dc8dcfce5cfd147ac7d5be0f91d9b44376048a533ac4562f", SOURCE_NAMES[2]: "43f47c48c693d2d8666607bfb954efa6a4c0c31df3740998fd0e222237427492", SOURCE_NAMES[3]: DATA_PLAN_SHA}


class Error(Exception):
    def __init__(self, code=7): self.code = code


class Parser(argparse.ArgumentParser):
    def error(self, message): raise Error(2)


def need(value, code=7):
    if not value: raise Error(code)


def digest(value): return hashlib.sha256(value).hexdigest()
def valid_sha(value): return type(value) is str and len(value) == 64 and all(c in "0123456789abcdef" for c in value)
def json_bytes(value): return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def read_regular(path, expected=None, maximum=MAX_PAYLOAD):
    path = Path(path)
    need(not any(p.is_symlink() for p in (path,*path.parents)) and path.is_file() and path.stat().st_size <= maximum, 3)
    value = path.read_bytes()
    if expected is not None: need(valid_sha(expected) and digest(value) == expected)
    return value


def file_record(path):
    value = read_regular(path)
    return {"sha256": digest(value), "size": len(value)}


def validate_public(raw):
    """Read HASHES only, never tokenizer/config/vocabulary content."""
    value = json.loads(raw)
    need(value.get("model") == MODEL and value.get("revision") == REVISION)
    records = {name: value.get("files", {}).get(name) for name in ASSET_NAMES[:-1]}
    records["model.safetensors"] = value.get("safetensors_lfs")
    for name, item in records.items():
        need(type(item) is dict and valid_sha(item.get("sha256")) and type(item.get("size")) is int and item["size"] > 0)
        need(item["size"] <= (2 << 20) if name != "model.safetensors" else item == {"sha256": WEIGHTS_SHA, "size": WEIGHTS_SIZE})
    return records


def payload_records(directory, expected):
    directory = Path(directory)
    need(directory.is_dir() and not directory.is_symlink(), 3)
    need({p.name for p in directory.iterdir()} == set(PAYLOAD_NAMES))
    records = {name: file_record(directory / name) for name in PAYLOAD_NAMES}
    need(valid_sha(expected) and records["colbert_train_prepared.json"]["sha256"] == expected)
    need(sum(r["size"] for r in records.values()) <= MAX_PAYLOAD)
    # Semantic array/shape/provenance validation belongs to the pinned preparer
    # and its PM acceptance receipt. This utility never parses private arrays.
    json.loads(read_regular(directory / "colbert_train_prepared.json"))
    return records


def validate_prepared_metadata(raw, records, sources, assets):
    """Bind opaque files and source lineage; never parse NPZ members/arrays."""
    value=json.loads(raw)
    need(value.get('fingerprint')==digest(json.dumps({k:v for k,v in value.items() if k!='fingerprint'},sort_keys=True,separators=(',',':'),allow_nan=False).encode()))
    need(value.get('version')==1 and value.get('kind')=='colbert_one_epoch_prepared_v1')
    need(all(value.get(k) is False for k in ('audit_used','old_score_inputs','test_labels','quality_evaluated')))
    need(value.get('counts')=={'catalog':50000,'fit':16000,'dev':2000,'test':19858,'views':5})
    need(value.get('packing')=={'query_length':128,'document_length':180,'views':5,'dimension':128,'native_mask_attention':False,'all_128_query_slots_scored':True,'document_punctuation_mask':True,'view_aggregation':'mean_nonempty','token_aggregation':'mean_fixed128_maxsim'})
    for key,name in (('core',SOURCE_NAMES[0]),('source',SOURCE_NAMES[1]),('plan',SOURCE_NAMES[3])):
        need(value.get(key)=={'name':name,'size':len(sources[name]),'sha256':digest(sources[name])})
    need(value.get('files')=={n:{'name':n,**records[n]} for n in PAYLOAD_NAMES[1:]})
    need(value.get('model')=={'id':MODEL,'revision':REVISION})
    def evidence(r):
        need(type(r) is dict and set(r)=={'name','size','sha256'})
        need(type(r['name']) is str and r['name'] not in ('','.','..') and '/' not in r['name'] and '\\' not in r['name'])
        need(type(r['size']) is int and r['size']>0 and valid_sha(r['sha256']))
    order=value.get('order');evidence(order)
    need(order['size']==2261042 and order['sha256']=='ea184bafcecd6e712cf7df1adeafdd455c72724793ffe703d5157e069f2061a4')
    need(set(value.get('inputs',{}))=={'catalog.json','train_gold.json','test_queries.json'})
    for name,r in value['inputs'].items():evidence(r);need(r['name']==name)
    tokenizer=value.get('tokenizer',{})
    need(tokenizer.get('model')==MODEL and tokenizer.get('revision')==REVISION and tokenizer.get('pins')==PINS)
    need(tokenizer.get('assets')=={n:assets[n] for n in ASSET_NAMES[:-1]})
    need(set(value.get('alignment',{}))=={s+'_order_sha256' for s in ('catalog','fit','dev','test')})
    need(all(valid_sha(v) for v in value['alignment'].values()))
    original=value.get('original_split',{})
    need(set(original)=={'fit_dev_product_disjoint','fit_gold_sha256','dev_gold_sha256'} and original['fit_dev_product_disjoint'] is True)
    need(valid_sha(original['fit_gold_sha256']) and valid_sha(original['dev_gold_sha256']))
    sp=value.get('split',{})
    need(set(sp)=={'seed','fraction','train_queries','validation_queries','train_products','validation_products','total_products','product_disjoint','validation_products_sha256','gold_catalog_index_sha256','internal_validation_sha256'})
    need(sp['seed']==42 and sp['fraction']==0.1 and sp['product_disjoint'] is True)
    need(all(type(sp[k]) is int and sp[k]>0 for k in ('train_queries','validation_queries','train_products','validation_products','total_products')))
    need(sp['train_queries']+sp['validation_queries']==16000 and sp['train_products']+sp['validation_products']==sp['total_products']<=16000)
    need(sp['validation_products']==(sp['total_products']+9)//10)
    need(all(valid_sha(sp[k]) for k in ('validation_products_sha256','gold_catalog_index_sha256','internal_validation_sha256')))


def safe_zip(path, records):
    with zipfile.ZipFile(path) as z:
        members = z.infolist()
        need(len(members) == len(records) and {m.filename for m in members} == set(records))
        need(sum(m.file_size for m in members) <= MAX_PAYLOAD)
        for m in members:
            need(m.filename in records and "/" not in m.filename and "\\" not in m.filename and not m.is_dir())
            need(not m.flag_bits & 1 and stat.S_IFMT(m.external_attr >> 16) in (0, stat.S_IFREG))
            need(m.file_size == records[m.filename]["size"])
            need(digest(z.read(m)) == records[m.filename]["sha256"])


def kernel_metadata():
    return {"id": KERNEL, "title": "data304 colbert hard2 20261123", "code_file": "kaggle_colbert_hard2.py",
        "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True,
        "enable_tpu": False, "enable_internet": True, "dataset_sources": [DATASET],
        "competition_sources": [], "kernel_sources": [], "model_sources": []}


def dataset_context():
    return {"ref":DATASET,"id":13592235,"version":1,
        "privacy_and_remote_content_checked_by_bootstrap":False}


RUNTIME = r'''"""Bounded PM-only bootstrap. No raw child stdout/stderr is forwarded."""
import base64, hashlib, importlib.metadata, json, os, shutil, signal, stat, subprocess, sys, time, traceback, zipfile, zlib
from pathlib import Path
sys.dont_write_bytecode = True
CONFIG = @CONFIG@
SOURCES = @SOURCES@
PUBLIC_MANIFEST = @PUBLIC_MANIFEST@
START = time.monotonic()
STAGE = 0
WORK = Path('/kaggle/working')

class Error(Exception):
    def __init__(self, code=7): self.code = code
def need(v, code=7):
    if not v: raise Error(code)
def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(4 << 20), b''): h.update(b)
    return h.hexdigest()
def json_out(path, value):
    raw = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False)+'\n').encode()
    tmp = path.with_name(path.name+'.tmp')
    with tmp.open('xb') as f: f.write(raw); f.flush(); os.fsync(f.fileno())
    need(not path.exists(), 4); os.replace(tmp, path)
def check_file(p, r):
    need(p.is_file() and not p.is_symlink() and p.stat().st_size == r['size'] and sha(p) == r['sha256'])
def restore(p, raw, expected):
    need(hashlib.sha256(raw).hexdigest() == expected)
    if p.exists(): need(not p.is_symlink() and sha(p) == expected)
    else:
        with p.open('xb') as f: f.write(raw)
    need(sha(p) == expected)
def remaining_setup():
    r = 570 - (time.monotonic()-START); need(r > 0, 4); return r
def stop(p):
    if p.poll() is None:
        os.killpg(p.pid, signal.SIGTERM)
        try: p.wait(timeout=10)
        except subprocess.TimeoutExpired: os.killpg(p.pid, signal.SIGKILL); p.wait(timeout=10)
def child(command, timeout):
    p = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    try: code = p.wait(timeout=timeout)
    finally: stop(p)
    need(code == 0, 4)
def discover(root=Path('/kaggle/input'), target=Path('/tmp/colbert_hard_prepared')):
    records = CONFIG['payload']
    root=Path(root); target=Path(target); need(root.is_dir() and not root.is_symlink(), 3)
    archives, prepared = [], []
    # Search names, then compare EXACT pinned bytes. No first-glob selection.
    for p in root.rglob('colbert_train_payload.zip'):
        need(not any(q.is_symlink() for q in (p,*p.parents)) and root.resolve() in p.resolve().parents)
        archives.append(p)
    for p in root.rglob('colbert_train_prepared.json'):
        need(not any(q.is_symlink() for q in (p,*p.parents)) and root.resolve() in p.resolve().parents)
        prepared.append(p.parent)
    need(len(archives) <= 1 and len(prepared) <= 1 and bool(archives or prepared), 3)
    need(not target.exists() and not target.is_symlink(), 4); target.mkdir()
    if archives:
        zpath = archives[0]; check_file(zpath, CONFIG['archive'])
        with zipfile.ZipFile(zpath) as z:
            members = z.infolist()
            need(len(members) == len(records) and {m.filename for m in members} == set(records))
            need(sum(m.file_size for m in members) <= CONFIG['max_payload'])
            for m in members:
                need('/' not in m.filename and '\\' not in m.filename and not m.is_dir() and not m.flag_bits & 1)
                need(stat.S_IFMT(m.external_attr >> 16) in (0,stat.S_IFREG) and m.file_size == records[m.filename]['size'])
                raw=z.read(m); restore(target/m.filename, raw, records[m.filename]['sha256'])
    if prepared:
        parent=prepared[0]
        need({p.name for p in parent.iterdir()} == set(records))
        for name, r in records.items():
            p=parent/name; need(not any(q.is_symlink() for q in (p,*p.parents)));check_file(p,r)
            restore(target/name,p.read_bytes(),r['sha256'])
    for name,r in records.items(): check_file(target/name,r)
    return target
def setup_worker(code, model):
    # Only setup worker imports the hub. Main enforces a total570s setup wall cap.
    os.environ['HF_HUB_DISABLE_TELEMETRY']='1'; os.environ['HF_HUB_DISABLE_PROGRESS_BARS']='1'
    os.environ['HF_HUB_DISABLE_XET']='1'; os.environ['TOKENIZERS_PARALLELISM']='false'
    different=False
    for k,v in CONFIG['pins'].items():
        try: actual=importlib.metadata.version(k)
        except importlib.metadata.PackageNotFoundError: actual=None
        different |= actual != v
    if different:
        subprocess.run([sys.executable,'-m','pip','install','--no-cache-dir','--disable-pip-version-check']+
            [k+'=='+v for k,v in CONFIG['pins'].items()],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    need(all(importlib.metadata.version(k)==v for k,v in CONFIG['pins'].items()))
    from huggingface_hub import snapshot_download
    snapshot=Path(snapshot_download(repo_id=CONFIG['model'],revision=CONFIG['revision'],
        allow_patterns=list(CONFIG['assets']),cache_dir='/tmp/colbert_hf_cache'))
    need(snapshot.name==CONFIG['revision'])
    need(not model.exists(),4); model.mkdir()
    for name,r in CONFIG['assets'].items():
        src=snapshot/name
        # HF cache links are read from a fixed public revision; materialize REGULAR files.
        need(src.is_file() and src.resolve().is_relative_to(Path('/tmp/colbert_hf_cache').resolve()))
        need(src.stat().st_size==r['size'] and sha(src)==r['sha256'])
        with src.open('rb') as inp, (model/name).open('xb') as out: shutil.copyfileobj(inp,out,4<<20)
        check_file(model/name,r)
def bootstrap():
    global STAGE
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    need(hashlib.sha256(zlib.decompress(base64.b64decode(PUBLIC_MANIFEST))).hexdigest()==CONFIG['public_metadata_sha256'])
    if len(sys.argv)==4 and sys.argv[1]=='--setup-worker':
        setup_worker(Path(sys.argv[2]),Path(sys.argv[3])); return
    STAGE=1
    code=WORK/'colbert_hard_code'; need(not code.exists(),4); code.mkdir()
    for name, record in SOURCES.items():
        raw=zlib.decompress(base64.b64decode(record['body'],validate=True)); restore(code/name,raw,record['sha256'])
    raw=zlib.decompress(base64.b64decode(PUBLIC_MANIFEST,validate=True))
    restore(code/'colbert_public_manifest.json',raw,CONFIG['public_metadata_sha256'])
    STAGE=2; prepared=discover(); remaining_setup()
    STAGE=3; model=Path('/tmp/colbert_cache')
    child([sys.executable,str(Path(__file__).resolve()),'--setup-worker',str(code),str(model)],remaining_setup())
    remaining_setup()
    STAGE=4
    os.environ['HF_HUB_OFFLINE']='1'; os.environ['TRANSFORMERS_OFFLINE']='1'; os.environ['TOKENIZERS_PARALLELISM']='false'
    command=[sys.executable,'-m','torch.distributed.run','--standalone','--nnodes=1','--nproc_per_node=2',
        str(code/'gpu_colbert_hard_v2.py'),'run','--input-dir',str(prepared),'--prepared-sha',CONFIG['prepared_sha256'],
        '--model-dir',str(model),'--run-dir',str(WORK/'colbert_hard_run'),'--core-sha',SOURCES['gpu_colbert_core.py']['sha256'],
        '--preparer-sha',SOURCES['prepare_colbert_train_v1.py']['sha256'],
        '--base-sha',SOURCES['gpu_colbert_train_v1.py']['sha256'],
        '--data-plan',str(code/'GPU_COLBERT_TRAIN_V1_PLAN.json'),'--data-plan-sha',SOURCES['GPU_COLBERT_TRAIN_V1_PLAN.json']['sha256'],
        '--plan',str(code/'GPU_COLBERT_HARD_V2_PLAN.json'),'--plan-sha',SOURCES['GPU_COLBERT_HARD_V2_PLAN.json']['sha256'],
        '--max-seconds','28200']
    json_out(WORK/'colbert_hard_bootstrap_receipt.json',{'version':1,'source_sha256':{n:r['sha256'] for n,r in SOURCES.items()},
        'public_metadata_sha256':CONFIG['public_metadata_sha256'],'prepared_sha256':CONFIG['prepared_sha256'],
        'archive_sha256':CONFIG['archive']['sha256'],'assets':CONFIG['assets'],'setup_seconds':time.monotonic()-START,
        'data_plan_sha256':SOURCES['GPU_COLBERT_TRAIN_V1_PLAN.json']['sha256'],
        'science_plan_sha256':SOURCES['GPU_COLBERT_HARD_V2_PLAN.json']['sha256'],'dataset':CONFIG['dataset'],
        'child_max_seconds':28200,'outer_max_seconds':28800,'setup_max_seconds':570,'shutdown_reserve_seconds':30,
        'world_size':2,'quality_evaluated_by_bootstrap':False})
    child(command,min(28200,28770-(time.monotonic()-START)))
    need(time.monotonic()-START<28800,4)
    print(json.dumps({'bootstrap_complete':1,'world_size':2,'child_exit_success':1}),flush=True)
if __name__=='__main__':
    def interrupted(signum, frame): raise Error(4)
    try:
        signal.signal(signal.SIGTERM, interrupted)
        bootstrap()
    except BaseException as e:
        code=getattr(e,'code',1)
        if type(code) is not int or not 0<code<256: code=1
        proof={'error_type':type(e).__name__,'error_code':code,'stage':STAGE,
            'frames':[{'file':Path(f.filename).name,'line':f.lineno,'function':f.name} for f in traceback.extract_tb(e.__traceback__)]}
        try: json_out(WORK/'colbert_hard_bootstrap_error.json',proof)
        except BaseException: pass
        print(json.dumps({'bootstrap_failed':1,'error_code':code,'stage':STAGE}),flush=True)
        raise SystemExit(code) from None
'''


def wrapper_bytes(sources, public_raw, records, archive, prepared_sha):
    need(set(sources)==set(SOURCE_NAMES) and set(records)==set(PAYLOAD_NAMES))
    assets = {name:{'sha256':r['sha256'],'size':r['size']} for name,r in validate_public(public_raw).items()}
    # Normalize BOTH role/name order and nested field order. A JSON receipt
    # roundtrip must reproduce byte-identical code, including fit/dev ordering.
    records={name:{'sha256':records[name]['sha256'],'size':records[name]['size']} for name in PAYLOAD_NAMES}
    archive={'sha256':archive['sha256'],'size':archive['size']}
    config = {"model": MODEL, "revision": REVISION, "pins": PINS, "assets": assets,
        "payload": records, "archive": archive, "max_payload": MAX_PAYLOAD,
        "prepared_sha256": prepared_sha, "public_metadata_sha256": digest(public_raw),'dataset':dataset_context()}
    body = {n: {"sha256": digest(sources[n]), "body": base64.b64encode(zlib.compress(sources[n], 9)).decode("ascii")} for n in SOURCE_NAMES}
    raw = RUNTIME.replace("@CONFIG@", repr(config)).replace("@SOURCES@", repr(body)).replace(
        "@PUBLIC_MANIFEST@", repr(base64.b64encode(zlib.compress(public_raw, 9)).decode("ascii"))).encode("utf-8")
    ast.parse(raw); return raw


def stage(args):
    need(args.expected_plan_sha == PLAN_SHA and args.expected_data_plan_sha==DATA_PLAN_SHA)
    need(args.expected_prepared_sha==PREPARED_SHA and args.expected_public_metadata_sha==PUBLIC_SHA)
    paths = (args.core,args.preparer,args.base,args.data_plan,args.trainer,args.plan)
    hashes = (args.expected_core_sha,args.expected_preparer_sha,args.expected_base_sha,args.expected_data_plan_sha,args.expected_trainer_sha,args.expected_plan_sha)
    sources = {}
    for name,path,expected in zip(SOURCE_NAMES,paths,hashes):
        need(Path(path).name == name and valid_sha(expected),2)
        raw = read_regular(path,expected,2<<20)
        if name.endswith('.py'): ast.parse(raw)
        sources[name]=raw
    need(all(digest(sources[name])==expected for name,expected in FIXED_SOURCE_SHA.items()))
    plan=json.loads(sources[SOURCE_NAMES[-1]])
    need(plan.get('model',{}).get('id')==MODEL and plan['model'].get('revision')==REVISION)
    need(plan.get('core_sha256')==args.expected_core_sha)
    need(plan.get('base_trainer_sha256')==args.expected_base_sha)
    lineage=plan['data']
    need(lineage['parent_plan_sha256']==DATA_PLAN_SHA and lineage['preparer_sha256']==args.expected_preparer_sha)
    need(lineage['prepared_manifest_sha256']==PREPARED_SHA and lineage['reuse_without_relabeling'] is True)
    need(lineage['dataset']==DATASET and lineage['dataset_id']==13592235 and lineage['dataset_version']==1)
    public=read_regular(args.public_metadata,args.expected_public_metadata_sha,2<<20);assets=validate_public(public)
    records=payload_records(args.prepared_dir,args.expected_prepared_sha)
    validate_prepared_metadata(read_regular(Path(args.prepared_dir)/PAYLOAD_NAMES[0]),records,sources,assets)
    output=Path(args.output_dir).absolute(); need(not output.exists() and not output.is_symlink(),4)
    archive=Path(args.archive);need(archive.name=='colbert_train_payload.zip',2)
    archive_raw=read_regular(archive,args.expected_archive_sha)
    archive_record={'sha256':digest(archive_raw),'size':len(archive_raw)};del archive_raw
    safe_zip(archive,records)
    protected=[Path(p).resolve() for p in paths]+[Path(args.public_metadata).resolve(),Path(args.prepared_dir).resolve(),archive.resolve()]
    need(not any(p.is_relative_to(output.resolve()) or output.resolve().is_relative_to(p) for p in protected),2)
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.colbert_stage_',dir=output.parent) as temporary:
        folder=Path(temporary);kernel=folder/'kernel';kernel.mkdir()
        wrapper=wrapper_bytes(sources,public,records,archive_record,args.expected_prepared_sha)
        (kernel/'kaggle_colbert_hard2.py').write_bytes(wrapper)
        (kernel/'kernel-metadata.json').write_bytes(json_bytes(kernel_metadata()))
        receipt={'version':1,'source_sha256':{n:digest(b) for n,b in sources.items()},'public_metadata_sha256':digest(public),
            'payload':records,'archive':archive_record,'wrapper_sha256':digest(wrapper),'wrapper_bytes':len(wrapper),
            'kernel_metadata_sha256':digest(json_bytes(kernel_metadata())),'dataset':dataset_context(),
            'data_plan_sha256':DATA_PLAN_SHA,'science_plan_sha256':PLAN_SHA,
            'existing_archive_reused':True,'archive_created':False,'archive_copied':False,'dataset_directory_created':False,
            'private_required':True,'opaque_payload_only':True,'semantic_prepared_validation_by_packager':False,
            'network_executed':False,'job_launched':False,'quality_evaluated':False}
        (folder/'staging_receipt.json').write_bytes(json_bytes(receipt))
        need(all(read_regular(path,expected)==sources[name] for name,path,expected in zip(SOURCE_NAMES,paths,hashes)))
        need(payload_records(args.prepared_dir,args.expected_prepared_sha)==records)
        need(file_record(archive)==archive_record)
        # Exclusive directory reservation: never replace an existing POSIX directory.
        output.mkdir()
        (folder/'kernel').rename(output/'kernel')
        (folder/'staging_receipt.json').rename(output/'staging_receipt.json')
    return receipt


def self_test():
    """Only fabricated opaque files and mocked runtime helpers. No real inputs."""
    checks=0
    def check(v):
        nonlocal checks
        need(v);checks+=1
    def rejects(fn):
        nonlocal checks
        try:fn()
        except (Error,ValueError,KeyError,zipfile.BadZipFile):checks+=1
        else:raise Error()
    def fixture_zip(path,prepared,records):
        # This fixture constructor is NEVER called by stage().
        with zipfile.ZipFile(path,'x') as z:
            for name in sorted(records):
                info=zipfile.ZipInfo(name,(2026,1,1,0,0,0));info.create_system=3
                info.external_attr=(stat.S_IFREG|0o600)<<16
                z.writestr(info,(prepared/name).read_bytes())
        safe_zip(path,records)
    def seal(m):
        m=dict(m);m['fingerprint']=digest(json.dumps({k:v for k,v in m.items() if k!='fingerprint'},sort_keys=True,separators=(',',':'),allow_nan=False).encode());return m
    public={'model':MODEL,'revision':REVISION,'files':{n:{'sha256':'a'*64,'size':1} for n in ASSET_NAMES[:-1]},
        'safetensors_lfs':{'sha256':WEIGHTS_SHA,'size':WEIGHTS_SIZE}}
    pr=json_bytes(public);assets=validate_public(pr);check(len(assets)==7)
    rejects(lambda:validate_public(json_bytes({**public,'revision':'wrong'})))
    rejects(lambda:validate_public(json_bytes({**public,'safetensors_lfs':{'sha256':'0'*64,'size':WEIGHTS_SIZE}})))
    global PLAN_SHA,DATA_PLAN_SHA,PREPARED_SHA,PUBLIC_SHA,FIXED_SOURCE_SHA
    saved=(PLAN_SHA,DATA_PLAN_SHA,PREPARED_SHA,PUBLIC_SHA,FIXED_SOURCE_SHA)
    try:
        with tempfile.TemporaryDirectory(prefix='hard_package_fabricated_') as td:
            root=Path(td);prepared=root/'prepared';prepared.mkdir()
            sources={n:'# fabricated UTF-8: ??\nVALUE = 1\n'.encode('utf-8') for n in SOURCE_NAMES if n.endswith('.py')}
            sources[SOURCE_NAMES[3]]=json_bytes({'model':{'id':MODEL,'revision':REVISION},'core_sha256':digest(sources[SOURCE_NAMES[0]])})
            DATA_PLAN_SHA=digest(sources[SOURCE_NAMES[3]])
            for n in PAYLOAD_NAMES[1:]:(prepared/n).write_bytes(('opaque fixture '+n).encode()+b'\x00\xff')
            meta={'version':1,'kind':'colbert_one_epoch_prepared_v1','audit_used':False,'old_score_inputs':False,'test_labels':False,'quality_evaluated':False,
                'counts':{'catalog':50000,'fit':16000,'dev':2000,'test':19858,'views':5},
                'packing':{'query_length':128,'document_length':180,'views':5,'dimension':128,'native_mask_attention':False,'all_128_query_slots_scored':True,'document_punctuation_mask':True,'view_aggregation':'mean_nonempty','token_aggregation':'mean_fixed128_maxsim'},
                'model':{'id':MODEL,'revision':REVISION},
                'order':{'name':'order.npz','size':2261042,'sha256':'ea184bafcecd6e712cf7df1adeafdd455c72724793ffe703d5157e069f2061a4'},
                'files':{n:{'name':n,**file_record(prepared/n)} for n in PAYLOAD_NAMES[1:]},
                'inputs':{n:{'name':n,'size':1,'sha256':'b'*64} for n in ('catalog.json','train_gold.json','test_queries.json')},
                'alignment':{n+'_order_sha256':'c'*64 for n in ('catalog','fit','dev','test')},
                'tokenizer':{'model':MODEL,'revision':REVISION,'pins':PINS,'assets':{n:assets[n] for n in ASSET_NAMES[:-1]}},
                'original_split':{'fit_dev_product_disjoint':True,'fit_gold_sha256':'d'*64,'dev_gold_sha256':'e'*64},
                'split':{'seed':42,'fraction':0.1,'train_queries':14400,'validation_queries':1600,'train_products':14400,'validation_products':1600,'total_products':16000,'product_disjoint':True,'validation_products_sha256':'f'*64,'gold_catalog_index_sha256':'a'*64,'internal_validation_sha256':'b'*64}}
            for key,name in (('core',SOURCE_NAMES[0]),('source',SOURCE_NAMES[1]),('plan',SOURCE_NAMES[3])):meta[key]={'name':name,'size':len(sources[name]),'sha256':digest(sources[name])}
            meta=seal(meta);(prepared/PAYLOAD_NAMES[0]).write_bytes(json_bytes(meta));PREPARED_SHA=digest(json_bytes(meta));PUBLIC_SHA=digest(pr)
            sources[SOURCE_NAMES[5]]=json_bytes({'model':{'id':MODEL,'revision':REVISION},'core_sha256':digest(sources[SOURCE_NAMES[0]]),
                'base_trainer_sha256':digest(sources[SOURCE_NAMES[2]]),'data':{'parent_plan_sha256':DATA_PLAN_SHA,'preparer_sha256':digest(sources[SOURCE_NAMES[1]]),
                    'prepared_manifest_sha256':PREPARED_SHA,'reuse_without_relabeling':True,'dataset':DATASET,'dataset_id':13592235,'dataset_version':1}})
            PLAN_SHA=digest(sources[SOURCE_NAMES[5]]);FIXED_SOURCE_SHA={n:digest(sources[n]) for n in SOURCE_NAMES[:4]}
            for n,b in sources.items():(root/n).write_bytes(b)
            (root/'public.json').write_bytes(pr)
            records=payload_records(prepared,PREPARED_SHA);check(len(records)==5)
            validate_prepared_metadata(json_bytes(meta),records,sources,assets);check(True)
            archive=root/'colbert_train_payload.zip';fixture_zip(archive,prepared,records);archive_record=file_record(archive)
            before=archive.read_bytes();source=wrapper_bytes(sources,pr,records,archive_record,PREPARED_SHA);tree=ast.parse(source)
            shuffled_sources=dict(reversed(list(sources.items())))
            shuffled_records={n:dict(reversed(list(r.items()))) for n,r in json.loads(json_bytes(records)).items()}
            check(source==wrapper_bytes(shuffled_sources,pr,shuffled_records,dict(reversed(list(archive_record.items()))),PREPARED_SHA))
            values={n.targets[0].id:ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ('CONFIG','SOURCES','PUBLIC_MANIFEST')}
            check(tuple(values['SOURCES'])==SOURCE_NAMES and tuple(values['CONFIG']['payload'])==PAYLOAD_NAMES)
            check(all(set(item)=={'sha256','size'} for item in values['CONFIG']['payload'].values()))
            check(b'opaque fixture tokens_' not in source)
            for n,b in sources.items():
                item=values['SOURCES'][n];check(zlib.decompress(base64.b64decode(item['body']))==b);check(item['sha256']==digest(b))
            check(values['SOURCES'][SOURCE_NAMES[3]]['sha256']==DATA_PLAN_SHA!=PLAN_SHA)
            check(zlib.decompress(base64.b64decode(values['PUBLIC_MANIFEST']))==pr)
            check(values['CONFIG']['dataset']==dataset_context())
            check(kernel_metadata()['id']==KERNEL and kernel_metadata()['is_private'] is True and kernel_metadata()['dataset_sources']==[DATASET])
            check(kernel_metadata()['kernel_sources']==kernel_metadata()['competition_sources']==kernel_metadata()['model_sources']==[])
            check(b"'--base-sha'" in source and b"'--data-plan'" in source and b"'--data-plan-sha'" in source)
            check(b"'child_max_seconds':28200,'outer_max_seconds':28800,'setup_max_seconds':570" in source)
            check(b"'colbert_hard_bootstrap_receipt.json'" in source and b"'colbert_train_payload.zip'" in source)
            roles=('core','preparer','base','data_plan','trainer','plan');args=SimpleNamespace()
            for role,name in zip(roles,SOURCE_NAMES):setattr(args,role,str(root/name));setattr(args,'expected_'+role+'_sha',digest(sources[name]))
            args.public_metadata=str(root/'public.json');args.expected_public_metadata_sha=PUBLIC_SHA;args.prepared_dir=str(prepared);args.expected_prepared_sha=PREPARED_SHA
            args.archive=str(archive);args.expected_archive_sha=archive_record['sha256'];args.output_dir=str(root/'stage')
            proof=stage(args);check(proof['existing_archive_reused'] and not proof['archive_created'] and not proof['archive_copied'])
            check({p.name for p in (root/'stage').iterdir()}=={'kernel','staging_receipt.json'})
            check({p.name for p in (root/'stage/kernel').iterdir()}=={'kaggle_colbert_hard2.py','kernel-metadata.json'})
            check(archive.read_bytes()==before and len(list(root.rglob('*.zip')))==1)
            receipt=json.loads((root/'stage/staging_receipt.json').read_bytes())
            check((root/'stage/kernel/kaggle_colbert_hard2.py').read_bytes()==wrapper_bytes(sources,pr,receipt['payload'],receipt['archive'],PREPARED_SHA))
            check(proof['data_plan_sha256']==DATA_PLAN_SHA and proof['science_plan_sha256']==PLAN_SHA)
            rejects(lambda:stage(args))
            for key in ('expected_core_sha','expected_preparer_sha','expected_base_sha','expected_data_plan_sha','expected_trainer_sha','expected_plan_sha','expected_public_metadata_sha','expected_prepared_sha','expected_archive_sha'):
                wrong=SimpleNamespace(**vars(args));setattr(wrong,key,'0'*64);wrong.output_dir=str(root/('wrong_'+key))
                rejects(lambda:stage(wrong));check(not Path(wrong.output_dir).exists())
            swapped=SimpleNamespace(**vars(args));swapped.base,swapped.trainer=swapped.trainer,swapped.base;swapped.output_dir=str(root/'swapped');rejects(lambda:stage(swapped))
            bad_plan={'name':SOURCE_NAMES[5],'size':len(sources[SOURCE_NAMES[5]]),'sha256':PLAN_SHA}
            rejects(lambda:validate_prepared_metadata(json_bytes(seal({**meta,'plan':bad_plan})),records,sources,assets))
            for key,bad in (('audit_used',True),('test_labels',True),('split',{**meta['split'],'product_disjoint':False}),('files',{}),('model',{})):
                rejects(lambda:validate_prepared_metadata(json_bytes(seal({**meta,key:bad})),records,sources,assets))
            for name,kind in (('../escape',stat.S_IFREG),('nested/x',stat.S_IFREG),('tokens_fit.npz',stat.S_IFLNK)):
                bad=root/('bad'+str(checks)+'.zip')
                with zipfile.ZipFile(bad,'x') as z:
                    for n in PAYLOAD_NAMES:
                        info=zipfile.ZipInfo(name if n=='tokens_fit.npz' else n);info.create_system=3;info.external_attr=(kind|0o600)<<16;z.writestr(info,(prepared/n).read_bytes())
                rejects(lambda:safe_zip(bad,records))
            env={'__name__':'synthetic_runtime'};exec(compile(source,'synthetic_runtime','exec'),env);runtime_error=env['Error']
            def runtime_reject(fn):
                nonlocal checks
                try:fn()
                except runtime_error:checks+=1
                else:raise Error()
            mounted=root/'mounted';mounted.mkdir();(mounted/archive.name).write_bytes(before)
            target=env['discover'](mounted,root/'extracted');check(all(file_record(target/n)==records[n] for n in PAYLOAD_NAMES))
            duplicate=mounted/'duplicate';duplicate.mkdir();(duplicate/archive.name).write_bytes(before);runtime_reject(lambda:env['discover'](mounted,root/'bad_duplicate'))
            (duplicate/archive.name).unlink();duplicate.rmdir();(mounted/archive.name).unlink()
            auto=mounted/'auto';auto.mkdir()
            for n in PAYLOAD_NAMES:(auto/n).write_bytes((prepared/n).read_bytes())
            check(env['discover'](mounted,root/'auto_extract').is_dir())
            (auto/'extra').write_bytes(b'extra');runtime_reject(lambda:env['discover'](mounted,root/'bad_extra'))
            old_os,old_sys,old_worker=env['os'],env['sys'],env['setup_worker'];seen=[]
            env['os']=SimpleNamespace(environ={});env['sys']=SimpleNamespace(argv=['synthetic','--setup-worker','unused','unused'])
            env['setup_worker']=lambda *a:seen.append(env['os'].environ.get('CUBLAS_WORKSPACE_CONFIG'))
            try:env['bootstrap']();check(seen==[':4096:8'])
            finally:env['os'],env['sys'],env['setup_worker']=old_os,old_sys,old_worker
            old_time,old_start=env['time'],env['START'];env['time']=SimpleNamespace(monotonic=lambda:571.);env['START']=0
            try:runtime_reject(env['remaining_setup'])
            finally:env['time'],env['START']=old_time,old_start
            old_sub,old_os,old_signal=env['subprocess'],env['os'],env['signal'];launches=[];signals=[]
            class Process:
                pid=123456
                def __init__(self,exit_code=0,timeouts=0):self.exit_code=exit_code;self.timeouts=timeouts;self.live=True
                def wait(self,timeout):
                    if self.timeouts:self.timeouts-=1;raise old_sub.TimeoutExpired('synthetic',timeout)
                    self.live=False;return self.exit_code
                def poll(self):return None if self.live else self.exit_code
            process=Process()
            def popen(command,**kw):launches.append(kw);return process
            env['subprocess']=SimpleNamespace(Popen=popen,DEVNULL=old_sub.DEVNULL,TimeoutExpired=old_sub.TimeoutExpired);env['os']=SimpleNamespace(killpg=lambda p,s:signals.append(s));env['signal']=SimpleNamespace(SIGTERM=15,SIGKILL=9)
            try:
                env['child'](['synthetic'],1);check(len(launches)==1 and launches[-1]['start_new_session'])
                process=Process(exit_code=1);runtime_reject(lambda:env['child'](['synthetic'],1))
                process=Process(timeouts=2)
                try:env['child'](['synthetic'],1)
                except old_sub.TimeoutExpired:check(signals==[15,9] and len(launches)==3)
                else:raise Error()
            finally:env['subprocess'],env['os'],env['signal']=old_sub,old_os,old_signal
            rejects(lambda:parser().parse_args(['stage','--unexpected','synthetic']))
    finally:PLAN_SHA,DATA_PLAN_SHA,PREPARED_SHA,PUBLIC_SHA,FIXED_SOURCE_SHA=saved
    check(PLAN_SHA=='a14083ef677bcd5e0e6a4cac8643313337ebebcefaabd6a08bee20ef0709d089')
    check(DATA_PLAN_SHA=='8c1b224995ba09f50452fe7b5084081fdeafe7b8d4b673c6f9ee00d914a716b5' and PREPARED_SHA=='58ddb220d881f4612ca77a632c33808661246a1edb08ae1f49eec9a8b9064014')
    check(PUBLIC_SHA=='62f06151191ee7a284edea21398dcafc1f000298a81e43a7ea971c83b786bbe8' and FIXED_SOURCE_SHA[SOURCE_NAMES[3]]==DATA_PLAN_SHA)
    return {'self_test_passed':True,'checks':checks,'real_inputs_read':False,'network_used':False,'real_runtime_executed':False}


def parser():
    p=Parser(description=__doc__);sub=p.add_subparsers(dest='command',required=True,parser_class=Parser)
    sub.add_parser('self-test');s=sub.add_parser('stage')
    for name in ('core','preparer','base','data-plan','trainer','plan'):
        s.add_argument('--'+name,required=True);s.add_argument('--expected-'+name+'-sha',required=True)
    for name in ('public-metadata','prepared-dir','expected-public-metadata-sha','expected-prepared-sha','archive','expected-archive-sha','output-dir'):s.add_argument('--'+name,required=True)
    return p


if __name__=='__main__':
    try:
        args=parser().parse_args();result=self_test() if args.command=='self-test' else stage(args)
        print(json.dumps({'self_test_passed':result['self_test_passed'],'checks':result['checks']} if args.command=='self-test' else
            {'staged':1,'files':5,'payload_bytes':sum(v['size'] for v in result['payload'].values()),'wrapper_sha256':result['wrapper_sha256']},sort_keys=True))
    except BaseException as error:
        if isinstance(error,SystemExit) and error.code in (0,None):raise
        code=getattr(error,'code',1)
        if type(code) is not int or not 0<code<256:code=1
        print(json.dumps({'error_code':code,'error_type':type(error).__name__,'frames':[{'file':Path(f.filename).name,'line':f.lineno,'function':f.name} for f in traceback.extract_tb(error.__traceback__)]},sort_keys=True))
        raise SystemExit(code) from None
