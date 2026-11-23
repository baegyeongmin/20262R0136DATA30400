"""Opaque, source-pinned ColBERT feasibility packaging; stage is PM-only.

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
PLAN_SHA = "fa7dac8fd8c1d271f99206d7774ad9722a4247cbe073ddaaab2664ba10af733a"
WEIGHTS_SHA = "3f58890b1dfdfec066ef12ba431fa9d56992da9e30a53489242c4156e37e9017"
WEIGHTS_SIZE = 438349816
PINS = {"transformers": "4.57.3", "huggingface-hub": "0.36.2", "tokenizers": "0.22.2", "safetensors": "0.8.0"}
SOURCE_NAMES = ("gpu_colbert_core.py", "prepare_colbert_probe.py", "gpu_colbert_probe.py", "GPU_COLBERT_PROBE_PLAN.json")
PAYLOAD_NAMES = ("probe_prepared.json", "tokens_catalog_sample.npz", "tokens_fit_sample.npz")
ASSET_NAMES = ("config.json", "artifact.metadata", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt", "model.safetensors")
MAX_PAYLOAD = 64 << 20
DATASET = "pure30101/data304-colbert-probe-inputs-20261123"
KERNEL = "pure30101/data304-colbert-probe-20261123"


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
    need(valid_sha(expected) and records["probe_prepared.json"]["sha256"] == expected)
    need(sum(r["size"] for r in records.values()) <= MAX_PAYLOAD)
    # Semantic array/shape/provenance validation belongs to the pinned preparer
    # and its PM acceptance receipt. This utility never parses private arrays.
    json.loads(read_regular(directory / "probe_prepared.json"))
    return records


def validate_prepared_metadata(raw, records, sources):
    """Bind opaque files and source lineage; never parse NPZ members/arrays."""
    value=json.loads(raw)
    need(value.get('version')==1 and value.get('kind')=='colbert_fit_only_cost_probe')
    need(all(value.get(k) is False for k in ('labels_used','dev_used','test_used','audit_used')))
    need(value.get('counts')=={'catalog':50000,'fit_population':16000,'catalog_sample':2048,'fit_sample':32,'views':5})
    need(value.get('packing')=={'query_maxlen':128,'document_maxlen':180,'native_head':True,'query_mask_attention':False})
    for key,name in (('core',SOURCE_NAMES[0]),('source',SOURCE_NAMES[1]),('plan',SOURCE_NAMES[3])):
        need(value.get(key)=={'name':name,'size':len(sources[name]),'sha256':digest(sources[name])})
    need(value.get('files')=={n:{'name':n,**records[n]} for n in PAYLOAD_NAMES[1:]})
    need(value.get('model')=={'id':MODEL,'revision':REVISION,'weights_file':'model.safetensors','weights_size':WEIGHTS_SIZE,'weights_sha256':WEIGHTS_SHA})
    need(value.get('order')=={'name':'order.npz','size':2261042,'sha256':'ea184bafcecd6e712cf7df1adeafdd455c72724793ffe703d5157e069f2061a4'})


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


def write_zip(path, directory, records):
    with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for name in sorted(records):
            raw = read_regular(Path(directory) / name, records[name]["sha256"])
            info = zipfile.ZipInfo(name, (2026, 1, 1, 0, 0, 0))
            info.create_system = 3; info.external_attr = (stat.S_IFREG | 0o600) << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, raw, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
    safe_zip(path, records)


def kernel_metadata():
    return {"id": KERNEL, "title": "data304 colbert probe 20261123", "code_file": "kaggle_colbert_probe.py",
        "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True,
        "enable_tpu": False, "enable_internet": True, "dataset_sources": [DATASET],
        "competition_sources": [], "kernel_sources": [], "model_sources": []}


def dataset_metadata():
    return {"id": DATASET, "title": "data304 colbert probe inputs 20261123", "isPrivate": True,
        "licenses": [{"name": "other"}], "resources": [{"path": "colbert_probe_payload.zip", "description": "Private numeric fit-only feasibility payload"}]}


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
    r = 870 - (time.monotonic()-START); need(r > 0, 4); return r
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
def discover(root=Path('/kaggle/input'), target=Path('/tmp/colbert_prepared')):
    records = CONFIG['payload']
    root=Path(root); target=Path(target); need(root.is_dir() and not root.is_symlink(), 3)
    archives, prepared = [], []
    # Search names, then compare EXACT pinned bytes. No first-glob selection.
    for p in root.rglob('colbert_probe_payload.zip'):
        need(not any(q.is_symlink() for q in (p,*p.parents)) and root.resolve() in p.resolve().parents)
        archives.append(p)
    for p in root.rglob('probe_prepared.json'):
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
    # Only setup worker imports the hub. Main enforces a total870s setup wall cap.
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
    code=WORK/'colbert_code'; need(not code.exists(),4); code.mkdir()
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
        str(code/'gpu_colbert_probe.py'),'run','--input-dir',str(prepared),'--prepared-sha',CONFIG['prepared_sha256'],
        '--model-dir',str(model),'--run-dir',str(WORK/'colbert_probe_run'),'--core-sha',SOURCES['gpu_colbert_core.py']['sha256'],
        '--preparer-sha',SOURCES['prepare_colbert_probe.py']['sha256'],
        '--plan',str(code/'GPU_COLBERT_PROBE_PLAN.json'),'--plan-sha',SOURCES['GPU_COLBERT_PROBE_PLAN.json']['sha256'],
        '--max-seconds','2700']
    json_out(WORK/'colbert_bootstrap_receipt.json',{'version':1,'source_sha256':{n:r['sha256'] for n,r in SOURCES.items()},
        'public_metadata_sha256':CONFIG['public_metadata_sha256'],'prepared_sha256':CONFIG['prepared_sha256'],
        'archive_sha256':CONFIG['archive']['sha256'],'assets':CONFIG['assets'],'setup_seconds':time.monotonic()-START,
        'child_max_seconds':2700,'outer_max_seconds':3600,'setup_max_seconds':870,'shutdown_reserve_seconds':30,
        'world_size':2,'quality_evaluated':False})
    child(command,min(2700,3570-(time.monotonic()-START)))
    need(time.monotonic()-START<3600,4)
    print(json.dumps({'bootstrap_complete':1,'world_size':2,'quality_evaluated':0}),flush=True)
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
        try: json_out(WORK/'colbert_bootstrap_error.json',proof)
        except BaseException: pass
        print(json.dumps({'bootstrap_failed':1,'error_code':code,'stage':STAGE}),flush=True)
        raise SystemExit(code) from None
'''


def wrapper_bytes(sources, public_raw, records, archive, prepared_sha):
    assets = validate_public(public_raw)
    config = {"model": MODEL, "revision": REVISION, "pins": PINS, "assets": assets,
        "payload": records, "archive": archive, "max_payload": MAX_PAYLOAD,
        "prepared_sha256": prepared_sha, "public_metadata_sha256": digest(public_raw)}
    body = {n: {"sha256": digest(b), "body": base64.b64encode(zlib.compress(b, 9)).decode("ascii")} for n,b in sources.items()}
    raw = RUNTIME.replace("@CONFIG@", repr(config)).replace("@SOURCES@", repr(body)).replace(
        "@PUBLIC_MANIFEST@", repr(base64.b64encode(zlib.compress(public_raw, 9)).decode("ascii"))).encode("utf-8")
    ast.parse(raw); return raw


def stage(args):
    need(args.expected_plan_sha == PLAN_SHA)
    paths = (args.core, args.preparer, args.probe, args.plan)
    hashes = (args.expected_core_sha, args.expected_preparer_sha, args.expected_probe_sha, args.expected_plan_sha)
    sources = {}
    for name,path,expected in zip(SOURCE_NAMES,paths,hashes):
        need(Path(path).name == name and valid_sha(expected),2)
        raw = read_regular(path,expected,2<<20)
        if name.endswith('.py'): ast.parse(raw)
        sources[name]=raw
    plan=json.loads(sources[SOURCE_NAMES[-1]])
    need(plan.get('model',{}).get('id')==MODEL and plan['model'].get('revision')==REVISION)
    public=read_regular(args.public_metadata,args.expected_public_metadata_sha,2<<20); validate_public(public)
    records=payload_records(args.prepared_dir,args.expected_prepared_sha)
    validate_prepared_metadata(read_regular(Path(args.prepared_dir)/PAYLOAD_NAMES[0]),records,sources)
    output=Path(args.output_dir).absolute(); need(not output.exists() and not output.is_symlink(),4)
    protected=[Path(p).resolve() for p in paths]+[Path(args.public_metadata).resolve(),Path(args.prepared_dir).resolve()]
    need(not any(p.is_relative_to(output.resolve()) or output.resolve().is_relative_to(p) for p in protected),2)
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.colbert_stage_',dir=output.parent) as temporary:
        folder=Path(temporary); data=folder/'dataset'; kernel=folder/'kernel'; data.mkdir();kernel.mkdir()
        archive=data/'colbert_probe_payload.zip'; write_zip(archive,args.prepared_dir,records)
        archive_record=file_record(archive)
        wrapper=wrapper_bytes(sources,public,records,archive_record,args.expected_prepared_sha)
        (kernel/'kaggle_colbert_probe.py').write_bytes(wrapper)
        (kernel/'kernel-metadata.json').write_bytes(json_bytes(kernel_metadata()))
        (data/'dataset-metadata.json').write_bytes(json_bytes(dataset_metadata()))
        receipt={'version':1,'source_sha256':{n:digest(b) for n,b in sources.items()},'public_metadata_sha256':digest(public),
            'payload':records,'archive':archive_record,'wrapper_sha256':digest(wrapper),'wrapper_bytes':len(wrapper),
            'kernel_metadata_sha256':digest(json_bytes(kernel_metadata())),'dataset_metadata_sha256':digest(json_bytes(dataset_metadata())),
            'private_required':True,'opaque_payload_only':True,'semantic_prepared_validation_by_packager':False,
            'network_executed':False,'job_launched':False,'quality_evaluated':False}
        (folder/'staging_receipt.json').write_bytes(json_bytes(receipt))
        need(all(read_regular(path,expected)==sources[name] for name,path,expected in zip(SOURCE_NAMES,paths,hashes)))
        need(payload_records(args.prepared_dir,args.expected_prepared_sha)==records)
        # Exclusive directory reservation: never replace an existing POSIX directory.
        output.mkdir()
        (folder/'dataset').rename(output/'dataset')
        (folder/'kernel').rename(output/'kernel')
        (folder/'staging_receipt.json').rename(output/'staging_receipt.json')
    return receipt


def self_test():
    checks=0
    def check(v):
        nonlocal checks
        need(v);checks+=1
    def rejects(fn):
        nonlocal checks
        try: fn()
        except (Error,ValueError,KeyError,zipfile.BadZipFile): checks+=1
        else: raise Error()
    public={'model':MODEL,'revision':REVISION,'files':{n:{'sha256':'a'*64,'size':1} for n in ASSET_NAMES[:-1]},
        'safetensors_lfs':{'sha256':WEIGHTS_SHA,'size':WEIGHTS_SIZE}}
    pr=json_bytes(public);check(len(validate_public(pr))==7)
    rejects(lambda: validate_public(json_bytes({**public,'revision':'wrong'})))
    rejects(lambda: validate_public(json_bytes({**public,'safetensors_lfs':{'sha256':'a'*64,'size':WEIGHTS_SIZE}})))
    sources={n:(b'# fabricated UTF-8: \xed\x95\x9c\xea\xb8\x80\nVALUE = 1\n' if n.endswith('.py') else b'{"fabricated":true}\n') for n in SOURCE_NAMES}
    with tempfile.TemporaryDirectory() as t:
        root=Path(t);p=root/'prepared';p.mkdir()
        for n in PAYLOAD_NAMES: (p/n).write_bytes(b'{}\n' if n.endswith('.json') else b'fabricated opaque binary\x00\xff')
        expected=digest((p/PAYLOAD_NAMES[0]).read_bytes());records=payload_records(p,expected);check(len(records)==3)
        rejects(lambda:payload_records(p,'0'*64))
        (p/'extra').write_bytes(b'bad');rejects(lambda:payload_records(p,expected));(p/'extra').unlink()
        z=root/'a.zip';z2=root/'b.zip';write_zip(z,p,records);write_zip(z2,p,records);check(z.read_bytes()==z2.read_bytes())
        source=wrapper_bytes(sources,pr,records,file_record(z),expected);tree=ast.parse(source)
        assignments={node.targets[0].id:ast.literal_eval(node.value) for node in tree.body if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name) and node.targets[0].id in ('CONFIG','SOURCES','PUBLIC_MANIFEST')}
        for n,b in sources.items():
            entry=assignments['SOURCES'][n];check(zlib.decompress(base64.b64decode(entry['body']))==b);check(entry['sha256']==digest(b))
        check(zlib.decompress(base64.b64decode(assignments['PUBLIC_MANIFEST']))==pr)
        check(assignments['CONFIG']['payload']==records)
        check(kernel_metadata()['is_private'] is True and kernel_metadata()['dataset_sources']==[DATASET])
        check(kernel_metadata()['enable_gpu'] is True and kernel_metadata()['enable_tpu'] is False and kernel_metadata()['kernel_sources']==[])
        check(dataset_metadata()['isPrivate'] is True)
        for name,mode in (('../escape',stat.S_IFREG),('nested/x',stat.S_IFREG),('tokens_fit_sample.npz',stat.S_IFLNK)):
            bad=root/('bad'+str(checks)+'.zip')
            with zipfile.ZipFile(bad,'w') as out:
                for n in PAYLOAD_NAMES:
                    item=zipfile.ZipInfo(name if n=='tokens_fit_sample.npz' else n);item.external_attr=(mode|0o600)<<16
                    out.writestr(item,(p/n).read_bytes())
            rejects(lambda:safe_zip(bad,records))
        (p/'tokens_fit_sample.npz').write_bytes(b'changed');rejects(lambda:safe_zip(z,{**records,'tokens_fit_sample.npz':file_record(p/'tokens_fit_sample.npz')}))
        check(b"'--nproc_per_node=2'" in source and b"'2700'" in source)
        check(b"snapshot_download" in source and b"'model.safetensors'" in source and b"'torch'" not in repr(PINS).encode())
        check('start_new_session=True' in source.decode() and 'os.killpg' in source.decode())
        rejects(lambda:read_regular(z,'0'*64))
        rejects(lambda:read_regular(z,maximum=1))
        # Execute ONLY stdlib helper definitions, with __main__ disabled. No
        # bootstrap, worker, install, download, torch or experiment import runs.
        env={'__name__':'synthetic_runtime'};exec(compile(source,'synthetic_wrapper','exec'),env)
        saved_os,saved_sys,saved_worker=env['os'],env['sys'],env['setup_worker'];entry=[]
        env['os']=SimpleNamespace(environ={})
        env['sys']=SimpleNamespace(argv=['synthetic','--setup-worker','unused','unused'])
        env['setup_worker']=lambda *args:entry.append(env['os'].environ.get('CUBLAS_WORKSPACE_CONFIG'))
        try:env['bootstrap']();check(entry==[':4096:8'])
        finally:env['os'],env['sys'],env['setup_worker']=saved_os,saved_sys,saved_worker
        runtime_error=env['Error']
        def runtime_reject(fn):
            nonlocal checks
            try:fn()
            except runtime_error:checks+=1
            else:raise Error()
        mounted=root/'mounted';mounted.mkdir();(mounted/'colbert_probe_payload.zip').write_bytes(z.read_bytes())
        extracted=env['discover'](mounted,root/'extracted');check(all((extracted/n).read_bytes()==zfile for n,zfile in
            ((n,zipfile.ZipFile(z).read(n)) for n in PAYLOAD_NAMES)))
        runtime_reject(lambda:env['discover'](mounted,extracted))
        extra=mounted/'duplicate';extra.mkdir();(extra/'colbert_probe_payload.zip').write_bytes(z.read_bytes())
        runtime_reject(lambda:env['discover'](mounted,root/'duplicate_output'))
        (extra/'colbert_probe_payload.zip').unlink();extra.rmdir()
        (mounted/'colbert_probe_payload.zip').unlink()
        auto=mounted/'auto';auto.mkdir()
        with zipfile.ZipFile(z) as original:
            for n in PAYLOAD_NAMES:(auto/n).write_bytes(original.read(n))
        extracted=env['discover'](mounted,root/'auto_result');check(all((extracted/n).read_bytes()==(auto/n).read_bytes() for n in PAYLOAD_NAMES))
        (auto/'extra').write_bytes(b'bad');runtime_reject(lambda:env['discover'](mounted,root/'extra_output'));(auto/'extra').unlink()
        (auto/'tokens_fit_sample.npz').write_bytes(b'corrupt');runtime_reject(lambda:env['discover'](mounted,root/'corrupt_output'))
        # Process-control mocks: never launch a command or signal a real PID.
        original_subprocess,original_os,original_signal=env['subprocess'],env['os'],env['signal'];signals=[];launches=[]
        class Process:
            pid=123456
            def __init__(self,exit_code=0,timeouts=0):self.exit_code=exit_code;self.timeouts=timeouts;self.live=True
            def wait(self,timeout):
                if self.timeouts:self.timeouts-=1;raise original_subprocess.TimeoutExpired('fabricated',timeout)
                self.live=False;return self.exit_code
            def poll(self):return None if self.live else self.exit_code
        process=Process()
        def fake_popen(command,**kwargs):launches.append((command,kwargs));return process
        env['subprocess']=SimpleNamespace(Popen=fake_popen,DEVNULL=original_subprocess.DEVNULL,TimeoutExpired=original_subprocess.TimeoutExpired)
        env['os']=SimpleNamespace(killpg=lambda pid,sig:signals.append((pid,sig)))
        env['signal']=SimpleNamespace(SIGTERM=15,SIGKILL=9)
        try:
            env['child'](['fabricated'],1);check(len(launches)==1 and launches[0][1]['start_new_session'] is True and not signals)
            process=Process(exit_code=1);runtime_reject(lambda:env['child'](['fabricated'],1));check(len(launches)==2)
            process=Process(timeouts=2)
            try:env['child'](['fabricated'],1)
            except original_subprocess.TimeoutExpired:check(True)
            else:need(False)
            check(signals==[(123456,env['signal'].SIGTERM),(123456,env['signal'].SIGKILL)] and len(launches)==3)
        finally:env['subprocess'],env['os'],env['signal']=original_subprocess,original_os,original_signal
        # Staging entire fabricated payload under a TEMPORARY fixture plan pin.
        # The production immutable plan constant is restored in finally.
        for n,b in sources.items():(root/n).write_bytes(b)
        fixture_plan=json_bytes({'model':{'id':MODEL,'revision':REVISION}});(root/SOURCE_NAMES[-1]).write_bytes(fixture_plan)
        sources[SOURCE_NAMES[-1]]=fixture_plan
        (root/'public.json').write_bytes(pr)
        with zipfile.ZipFile(z) as original:
            for n in PAYLOAD_NAMES:(p/n).write_bytes(original.read(n))
        meta={'version':1,'kind':'colbert_fit_only_cost_probe',**{k:False for k in ('labels_used','dev_used','test_used','audit_used')},
            'counts':{'catalog':50000,'fit_population':16000,'catalog_sample':2048,'fit_sample':32,'views':5},
            'packing':{'query_maxlen':128,'document_maxlen':180,'native_head':True,'query_mask_attention':False},
            'model':{'id':MODEL,'revision':REVISION,'weights_file':'model.safetensors','weights_size':WEIGHTS_SIZE,'weights_sha256':WEIGHTS_SHA},
            'order':{'name':'order.npz','size':2261042,'sha256':'ea184bafcecd6e712cf7df1adeafdd455c72724793ffe703d5157e069f2061a4'},
            'files':{n:{'name':n,**file_record(p/n)} for n in PAYLOAD_NAMES[1:]}}
        for key,name in (('core',SOURCE_NAMES[0]),('source',SOURCE_NAMES[1]),('plan',SOURCE_NAMES[3])):meta[key]={'name':name,'size':len(sources[name]),'sha256':digest(sources[name])}
        (p/PAYLOAD_NAMES[0]).write_bytes(json_bytes(meta));expected=digest(json_bytes(meta))
        new_records=payload_records(p,expected);validate_prepared_metadata(json_bytes(meta),new_records,sources);check(True)
        for key,bad in (('labels_used',True),('core',{**meta['core'],'sha256':'0'*64}),('counts',{}),('files',{}),('order',{**meta['order'],'size':0})):
            rejects(lambda:validate_prepared_metadata(json_bytes({**meta,key:bad}),new_records,sources))
        args=argparse.Namespace(core=str(root/SOURCE_NAMES[0]),preparer=str(root/SOURCE_NAMES[1]),probe=str(root/SOURCE_NAMES[2]),
            plan=str(root/SOURCE_NAMES[3]),expected_core_sha=digest(sources[SOURCE_NAMES[0]]),expected_preparer_sha=digest(sources[SOURCE_NAMES[1]]),
            expected_probe_sha=digest(sources[SOURCE_NAMES[2]]),expected_plan_sha=digest(fixture_plan),public_metadata=str(root/'public.json'),
            expected_public_metadata_sha=digest(pr),prepared_dir=str(p),expected_prepared_sha=expected,output_dir=str(root/'stage'))
        global PLAN_SHA
        saved_plan=PLAN_SHA
        try:
            PLAN_SHA=digest(fixture_plan)
            proof=stage(args);check(proof['private_required'] and not proof['network_executed'] and not proof['job_launched'])
            check({q.name for q in (root/'stage').iterdir()}=={'dataset','kernel','staging_receipt.json'})
            check(json.loads((root/'stage/kernel/kernel-metadata.json').read_bytes())==kernel_metadata())
            check(json.loads((root/'stage/dataset/dataset-metadata.json').read_bytes())==dataset_metadata())
            rejects(lambda:stage(args))
            for key in ('expected_core_sha','expected_preparer_sha','expected_probe_sha','expected_public_metadata_sha','expected_prepared_sha'):
                wrong=argparse.Namespace(**vars(args));setattr(wrong,key,'0'*64);wrong.output_dir=str(root/('wrong_'+key))
                rejects(lambda:stage(wrong));check(not Path(wrong.output_dir).exists())
            wrong=argparse.Namespace(**vars(args));wrong.expected_plan_sha='0'*64;rejects(lambda:stage(wrong))
        finally:PLAN_SHA=saved_plan
        check(PLAN_SHA=='fa7dac8fd8c1d271f99206d7774ad9722a4247cbe073ddaaab2664ba10af733a')
        rejects(lambda:parser().parse_args(['stage','--unexpected','fabricated']))
    return {'self_test_passed':True,'checks':checks,'network_executed':False,'wrapper_executed':False,'actual_payload_read':False}


def parser():
    p=Parser(description=__doc__);sub=p.add_subparsers(dest='command',required=True,parser_class=Parser)
    sub.add_parser('self-test');s=sub.add_parser('stage')
    for name in ('core','preparer','probe','plan'):
        s.add_argument('--'+name,required=True);s.add_argument('--expected-'+name+'-sha',required=True)
    for name in ('public-metadata','prepared-dir','expected-public-metadata-sha','expected-prepared-sha','output-dir'):s.add_argument('--'+name,required=True)
    return p


if __name__=='__main__':
    try:
        args=parser().parse_args();result=self_test() if args.command=='self-test' else stage(args)
        print(json.dumps({'self_test_passed':result['self_test_passed'],'checks':result['checks']} if args.command=='self-test' else
            {'staged':1,'files':3,'payload_bytes':sum(v['size'] for v in result['payload'].values()),'wrapper_sha256':result['wrapper_sha256']},sort_keys=True))
    except BaseException as error:
        if isinstance(error,SystemExit) and error.code in (0,None):raise
        code=getattr(error,'code',1)
        if type(code) is not int or not 0<code<256:code=1
        print(json.dumps({'error_code':code,'error_type':type(error).__name__,'frames':[{'file':Path(f.filename).name,'line':f.lineno,'function':f.name} for f in traceback.extract_tb(error.__traceback__)]},sort_keys=True))
        raise SystemExit(code) from None
