"""Build one private, offline-child Kaggle stage. No API calls or private-array decoding."""
from pathlib import Path
import argparse,base64,hashlib,json,os,sys,tempfile,zipfile,zlib
ROOT=Path(__file__).resolve().parent
PLAN_SHA="74e928b00961adc4d9716665dc4bee8c02031d6ee6c533d562ddbd1443451d2f"
META_SHA="15c4b6f0af8bbe00e95c8ef5c63526c0897c4924d91aa3c870af0c93bf093846"
SOURCE_NAMES=("prepare_ce_five_view_v1.py","gpu_ce_five_view_v1.py","GPU_CE_FIVE_VIEW_V1_PLAN.json")
ASSETS=("config.json","tokenizer.json","tokenizer_config.json","special_tokens_map.json","vocab.txt","model_metadata.json")
DATA=("documents.npz","fit.npz","dev.npz","ce_five_view_prepared.json")
DATASET="pure30101/data304-five-view-l12-inputs-20261123"
KERNEL="pure30101/data304-five-view-l12-20261123"
def sha(p):
 h=hashlib.sha256()
 with Path(p).open("rb") as f:
  for b in iter(lambda:f.read(4<<20),b""):h.update(b)
 return h.hexdigest()
def record(p):return {"size":Path(p).stat().st_size,"sha256":sha(p)}
def read(p):return json.loads(Path(p).read_bytes())
def write(p,o):
 with Path(p).open("x",encoding="utf8",newline="\n") as f:json.dump(o,f,sort_keys=True,indent=2,allow_nan=False);f.write("\n");f.flush();os.fsync(f.fileno())
def build_wrapper(sources,files,archive,prepared_sha,metadata):
 payload=base64.b64encode(zlib.compress(json.dumps({n:base64.b64encode(b).decode() for n,b in sources.items()},sort_keys=True).encode(),9)).decode()
 context={"sources":{n:hashlib.sha256(b).hexdigest() for n,b in sources.items()},"files":files,"archive":archive,"prepared_sha":prepared_sha,"metadata":metadata,"plan_sha":PLAN_SHA}
 template=r'''"""Private PM-sealed5-view training run; text/tokens/IDs never logged."""
from pathlib import Path
import base64,hashlib,json,os,subprocess,sys,time,traceback,zipfile,zlib
START=time.monotonic(); LIMIT=32400
C=__CONTEXT__
def fail(kind,value,tb):
 print(json.dumps({"bootstrap_error_type":kind.__name__,"elapsed":time.monotonic()-START}),flush=True)
sys.excepthook=fail
os.environ.update(TOKENIZERS_PARALLELISM="false",HF_HUB_DISABLE_TELEMETRY="1",CUBLAS_WORKSPACE_CONFIG=":4096:8",PYTHONDONTWRITEBYTECODE="1")
def sha(p):
 h=hashlib.sha256()
 with Path(p).open("rb") as f:
  for b in iter(lambda:f.read(4<<20),b""):h.update(b)
 return h.hexdigest()
def need(v):
 if not v:raise RuntimeError("sealed bootstrap validation failed")
# Install pinned public libraries before importing Torch/Transformers; output kept
# in /tmp to avoid leaking environment paths or shipping a large install log.
work=Path("/tmp/data304_five_view_l12_v1");work.mkdir(exist_ok=False)
runtime=work/"runtime";runtime.mkdir()
for n,encoded in json.loads(zlib.decompress(base64.b64decode("__PAYLOAD__"))).items():
 need(n in C["sources"] and Path(n).name==n)
 p=runtime/n;p.write_bytes(base64.b64decode(encoded));need(sha(p)==C["sources"][n])
with (work/"install.log").open("wb") as log:
 subprocess.run([sys.executable,"-m","pip","install","--disable-pip-version-check","--no-input","--no-cache-dir","transformers==4.57.3","huggingface-hub==0.36.2","tokenizers==0.22.2","safetensors==0.8.0"],stdout=log,stderr=subprocess.STDOUT,check=True,timeout=240)
found=list(Path("/kaggle/input").rglob("ce_five_view_payload.zip"));need(len(found)<=1)
if found:
 archive=found[0];need(not archive.is_symlink() and archive.stat().st_size==C["archive"]["size"] and sha(archive)==C["archive"]["sha256"])
 with zipfile.ZipFile(archive) as z:
  names=z.namelist();need(len(names)==len(set(names))==len(C["files"]) and set(names)==set(C["files"]))
  for info in z.infolist():
   need(not info.is_dir() and info.filename in C["files"] and info.file_size==C["files"][info.filename]["size"])
   need((info.external_attr>>16)&0o170000 !=0o120000)
   dest=work/info.filename;need(dest.resolve().is_relative_to(work.resolve()));dest.parent.mkdir(exist_ok=True)
   with z.open(info) as src,dest.open("xb") as out:
    while True:
     b=src.read(4<<20)
     if not b:break
     out.write(b)
   need(dest.stat().st_size==info.file_size and sha(dest)==C["files"][info.filename]["sha256"])
else:
 # Kaggle may autoextract ZIP inputs. Accept exactly one complete verified root.
 candidates=[]
 for manifest in Path("/kaggle/input").rglob("ce_five_view_prepared.json"):
  if manifest.parent.name!="prepared":continue
  base=manifest.parent.parent
  if all((base/n).is_file() and not (base/n).is_symlink() and (base/n).stat().st_size==rec["size"] and sha(base/n)==rec["sha256"] for n,rec in C["files"].items()):candidates.append(base)
 need(len(candidates)==1)
 for name,rec in C["files"].items():
  src=candidates[0]/name;dest=work/name;need(dest.resolve().is_relative_to(work.resolve()));dest.parent.mkdir(exist_ok=True)
  with src.open("rb") as f,dest.open("xb") as out:
   while True:
    b=f.read(4<<20)
    if not b:break
    out.write(b)
  need(dest.stat().st_size==rec["size"] and sha(dest)==rec["sha256"])
need(sha(work/"prepared/ce_five_view_prepared.json")==C["prepared_sha"])
meta=C["metadata"];need(json.loads((work/"model/model_metadata.json").read_bytes())==meta)
# Fetch only generic public MS MARCO weights at the exact pinned revision.
import requests
model=meta["model"];url="https://huggingface.co/"+model["id"]+"/resolve/"+model["revision"]+"/model.safetensors"
weights=work/"model/model.safetensors";expected=meta["files"]["model.safetensors"]
with requests.get(url,stream=True,timeout=(20,120)) as response:
 response.raise_for_status()
 with weights.open("xb") as out:
  total=0
  for b in response.iter_content(4<<20):
   if b:total+=len(b);need(total<=expected["size"]);out.write(b)
need(weights.stat().st_size==expected["size"] and sha(weights)==expected["sha256"])
setup=time.monotonic()-START;need(setup<=570)
# Offline child. Nothing except numeric receipts/accepted state can be exported.
os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",OMP_NUM_THREADS="2",MKL_NUM_THREADS="2")
import torch
need(torch.cuda.is_available() and torch.cuda.device_count()==2)
need(all("T4" in torch.cuda.get_device_name(i) for i in range(2)))
result=Path("/kaggle/working/ce_five_view_run");need(not result.exists())
with (Path("/kaggle/working")/"bootstrap.json").open("x",encoding="utf8") as f:json.dump({"setup_seconds":setup,"gpu_count":2,"plan_sha256":C["plan_sha"],"prepared_sha256":C["prepared_sha"],"sources":C["sources"],"paid":False},f,sort_keys=True)
cmd=[sys.executable,"-m","torch.distributed.run","--standalone","--nproc_per_node=2",str(runtime/"gpu_ce_five_view_v1.py"),"train","--input-dir",str(work/"prepared"),"--prepared-sha",C["prepared_sha"],"--model-dir",str(work/"model"),"--run-dir",str(result)]
remaining=min(31800,LIMIT-(time.monotonic()-START)-30);need(remaining>=31800)
subprocess.run(cmd,cwd=runtime,check=True,timeout=remaining)
need(time.monotonic()-START<LIMIT-30)
'''
 raw=template.replace("__CONTEXT__",repr(context)).replace("__PAYLOAD__",payload)
 marker=raw.index("# Offline child.")
 setup_code=raw[:marker]
 header=raw[:raw.index("# Install pinned")]
 training=raw[marker:]
 training=training.replace('subprocess.run(cmd,cwd=runtime,check=True,timeout=remaining)','os.chdir(runtime);os.execvpe(sys.executable,cmd,os.environ)')
 training=training.replace('remaining=min(31800,LIMIT-(time.monotonic()-START)-30);need(remaining>=31800)','remaining=31800')
 train_code=header+'work=Path("/tmp/data304_five_view_l12_v1");runtime=work/"runtime"\nsetup=float(os.environ["DATA304_SETUP_SECONDS"])\n'+training
 supervisor=r'''"""Bounded private setup and process-group-supervised two-GPU training."""
from pathlib import Path
import base64,json,os,signal,subprocess,sys,time
START=time.monotonic();TOTAL=32400
logroot=Path("/tmp/data304_five_view_supervisor_v1");logroot.mkdir(exist_ok=False)
def run_phase(phase,encoded,seconds):
 script=logroot/(phase+".py");script.write_bytes(base64.b64decode(encoded))
 with (logroot/(phase+".log")).open("xb") as log:
  child=subprocess.Popen([sys.executable,str(script)],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  try:
   result=child.wait(timeout=seconds)
  except subprocess.TimeoutExpired:
   try:os.killpg(child.pid,signal.SIGTERM)
   except ProcessLookupError:pass
   try:child.wait(timeout=3)
   except subprocess.TimeoutExpired:pass
   try:os.killpg(child.pid,signal.SIGKILL)
   except ProcessLookupError:pass
   child.wait(timeout=3)
   raise RuntimeError("phase timeout")
  finally:
   try:os.killpg(child.pid,signal.SIGKILL)
   except ProcessLookupError:pass
  if result!=0:raise RuntimeError("phase failed")
phase="setup"
try:
 run_phase(phase,"__SETUP__",570)
 elapsed=time.monotonic()-START
 if elapsed>570:raise RuntimeError("setup deadline")
 os.environ["DATA304_SETUP_SECONDS"]=str(elapsed)
 phase="training"
 seconds=min(31800,TOTAL-(time.monotonic()-START)-30)
 if seconds<31800:raise RuntimeError("insufficient child envelope")
 run_phase(phase,"__TRAIN__",seconds)
 if time.monotonic()-START>=TOTAL-30:raise RuntimeError("outer deadline")
 print(json.dumps({"bootstrap_complete":True,"elapsed_seconds":time.monotonic()-START}),flush=True)
except Exception as error:
 receipt={"bootstrap_complete":False,"phase":phase,"error_type":type(error).__name__,"elapsed_seconds":time.monotonic()-START}
 path=Path("/kaggle/working/bootstrap_failure.json")
 with path.open("x",encoding="utf8") as f:json.dump(receipt,f,sort_keys=True)
 print(json.dumps(receipt),flush=True)
 sys.exit(1)
'''
 return supervisor.replace("__SETUP__",base64.b64encode(setup_code.encode()).decode()).replace("__TRAIN__",base64.b64encode(train_code.encode()).decode()).encode()

def stage(args):
 decl=ROOT/"PM_CE_FIVE_VIEW_EXECUTION_DECLARATION.json";assert sha(decl)==args.declaration_sha
 d=read(decl);assert d["signed_by"]=="PM" and d["prepare_and_stage_authorized"] is True and d["paid"] is False
 assert sha(ROOT/"GPU_CE_FIVE_VIEW_V1_PLAN.json")==PLAN_SHA==d["plan_sha256"]
 for n,pin in d["reviews"].items():assert sha(ROOT/n)==pin
 sources={n:(ROOT/n).read_bytes() for n in SOURCE_NAMES};assert {n:hashlib.sha256(b).hexdigest() for n,b in sources.items()}==d["source_sha256"]
 data=Path(args.prepared_dir);assert sha(data/"ce_five_view_prepared.json")==args.prepared_sha
 manifest=read(data/"ce_five_view_prepared.json");assert manifest["plan_sha256"]==PLAN_SHA and set(manifest["files"])==set(DATA)-{"ce_five_view_prepared.json"}
 public=ROOT/"output/kaggle_20261123/ce_five_view_public_metadata";assert sha(public/"model_metadata.json")==META_SHA
 metadata=read(public/"model_metadata.json");assert manifest["model_metadata"]==metadata
 for n in ASSETS[:-1]:assert record(public/n)==metadata["files"][n]
 for n in DATA[:-1]:assert record(data/n)==manifest["files"][n]
 new=Path(args.output);new.mkdir(exist_ok=False);dataset=new/"dataset";dataset.mkdir();kernel=new/"kernel";kernel.mkdir()
 files={**{"prepared/"+n:record(data/n) for n in DATA},**{"model/"+n:record(public/n) for n in ASSETS}}
 archive=dataset/"ce_five_view_payload.zip"
 with zipfile.ZipFile(archive,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
  for name,rec in files.items():
   src=(data/name.split("/")[1]) if name.startswith("prepared/") else public/name.split("/")[1]
   assert record(src)==rec;z.write(src,name);assert record(src)==rec
 wrapper=build_wrapper(sources,files,record(archive),args.prepared_sha,metadata);compile(wrapper,"notebook.py","exec");(kernel/"notebook.py").write_bytes(wrapper)
 write(dataset/"dataset-metadata.json",{"title":"DATA304 private five-view L12 inputs 20261123","id":DATASET,"licenses":[{"name":"other"}]})
 write(kernel/"kernel-metadata.json",{"id":KERNEL,"title":"DATA304 five-view L12 20261123","code_file":"notebook.py","language":"python","kernel_type":"script","is_private":True,"enable_gpu":True,"enable_internet":True,"dataset_sources":[DATASET],"competition_sources":[],"kernel_sources":[],"model_sources":[]})
 write(new/"staging_receipt.json",{"version":1,"source_sha256":d["source_sha256"],"plan_sha256":PLAN_SHA,"prepared_sha256":args.prepared_sha,"declaration_sha256":args.declaration_sha,"wrapper_sha256":hashlib.sha256(wrapper).hexdigest(),"archive":record(archive),"files":files,"model_metadata_sha256":META_SHA,"dataset":DATASET,"kernel":KERNEL,"private":True,"paid":False,"network_executed":False,"job_launched":False,"api_calls":0,"packager_sha256":sha(__file__)})
 print(json.dumps({"stage_complete":True,"wrapper_sha256":hashlib.sha256(wrapper).hexdigest(),"archive_bytes":archive.stat().st_size,"api_calls":0}))
def self_test():
 import ast
 sources={n:b"# synthetic source\n" for n in SOURCE_NAMES};files={"prepared/synthetic.npz":{"sha256":"a"*64,"size":7}}
 b=build_wrapper(sources,files,{"sha256":"b"*64,"size":50},"c"*64,{"model":{"id":"synthetic","revision":"d"*40},"files":{}})
 ast.parse(b);assert b"__PAYLOAD__" not in b and b"__CONTEXT__" not in b
 assert b"start_new_session=True" in b and b"31800" in b and b"570" in b
 helpers=[base64.b64decode(n.value) for n in ast.walk(ast.parse(b)) if isinstance(n,ast.Constant) and isinstance(n.value,str) and len(n.value)>1000]
 for helper in helpers:ast.parse(helper)
 assert len(helpers)==2 and b"--nproc_per_node=2" in helpers[1]
 assert b"weights_only" not in b # The offline trainer owns strict model loading.
 print(json.dumps({"self_test_passed":True,"private_data_used":False,"network_used":False,"wrapper_parses":True}))
def main():
 p=argparse.ArgumentParser();sub=p.add_subparsers(dest="command",required=True);sub.add_parser("self-test")
 t=sub.add_parser("stage");t.add_argument("--prepared-dir",required=True);t.add_argument("--prepared-sha",required=True);t.add_argument("--declaration-sha",required=True);t.add_argument("--output",required=True)
 a=p.parse_args()
 if a.command=="self-test":self_test()
 else:stage(a)
if __name__=="__main__":
 sys.excepthook=lambda kind,value,tb:print(json.dumps({"error_type":kind.__name__}))
 main()
