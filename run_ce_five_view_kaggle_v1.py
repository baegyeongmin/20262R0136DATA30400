"""PM exact-stage private Kaggle deployment. No model/data-quality processing."""
from pathlib import Path
import argparse,hashlib,importlib.util,json,os,sys,time,traceback
import collect_kaggle_e5_result as c
from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetRequest
from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest
ROOT=Path(__file__).resolve().parent;OUT=ROOT/"output/kaggle_20261123"
STAGE=OUT/"ce_five_view_stage_v1";PLAN_SHA="74e928b00961adc4d9716665dc4bee8c02031d6ee6c533d562ddbd1443451d2f"
DATASET="pure30101/data304-five-view-l12-inputs-20261123";KERNEL="pure30101/data304-five-view-l12-20261123"
def read(p):return json.loads(Path(p).read_bytes())
def write(p,o):
 with Path(p).open("x",encoding="utf8",newline="\n") as f:json.dump(o,f,sort_keys=True,indent=2,allow_nan=False);f.write("\n");f.flush();os.fsync(f.fileno())
 return c.sha(p)
def validate(stage,declaration,expected):
 assert c.sha(declaration)==expected;d=read(declaration)
 assert d["signed_by"]=="PM" and d["prepare_and_stage_authorized"] is True and d["remote_execution_authorized"] is True and d["paid"] is False
 assert d["plan_sha256"]==PLAN_SHA==c.sha(ROOT/"GPU_CE_FIVE_VIEW_V1_PLAN.json")
 for n,pin in d["reviews"].items():assert c.sha(ROOT/n)==pin
 assert c.sha(__file__)==d["controller_sha256"]
 package=ROOT/"prepare_ce_five_view_kaggle_v1.py";assert c.sha(package)==d["packager_sha256"]
 spec=importlib.util.spec_from_file_location("sealed_five_view_package",package);pkg=importlib.util.module_from_spec(spec);spec.loader.exec_module(pkg)
 proof=read(stage/"staging_receipt.json");meta=read(stage/"kernel/kernel-metadata.json")
 assert proof["packager_sha256"]==d["packager_sha256"] and proof["declaration_sha256"]==expected and proof["plan_sha256"]==PLAN_SHA
 assert {p.name for p in stage.iterdir()}=={"dataset","kernel","staging_receipt.json"}
 assert {p.name for p in (stage/"dataset").iterdir()}=={"dataset-metadata.json","ce_five_view_payload.zip"}
 assert {p.name for p in (stage/"kernel").iterdir()}=={"kernel-metadata.json","notebook.py"}
 assert meta["id"]==KERNEL and meta["is_private"] is True and meta["enable_gpu"] is True and meta["enable_internet"] is True
 assert meta["dataset_sources"]==[DATASET] and all(meta[k]==[] for k in ("competition_sources","kernel_sources","model_sources"))
 assert read(stage/"dataset/dataset-metadata.json")["id"]==DATASET
 assert c.file_record(stage/"dataset/ce_five_view_payload.zip")==proof["archive"]
 sources={n:(ROOT/n).read_bytes() for n in pkg.SOURCE_NAMES}
 assert {n:c.sha_bytes(b) for n,b in sources.items()}==proof["source_sha256"]==d["source_sha256"]
 public=ROOT/"output/kaggle_20261123/ce_five_view_public_metadata/model_metadata.json"
 assert c.sha(public)==proof["model_metadata_sha256"]==pkg.META_SHA
 wrapper=stage/"kernel/notebook.py";assert c.sha(wrapper)==proof["wrapper_sha256"]
 names=[*("prepared/"+n for n in pkg.DATA),*("model/"+n for n in pkg.ASSETS)]
 assert set(proof["files"])==set(names)
 ordered_files={n:{k:proof["files"][n][k] for k in ("size","sha256")} for n in names}
 archive={k:proof["archive"][k] for k in ("size","sha256")}
 assert wrapper.read_bytes()==pkg.build_wrapper(sources,ordered_files,archive,proof["prepared_sha256"],read(public))
 acceptance=read(OUT/"ce_five_view_prepared_acceptance.json")
 assert c.sha(OUT/"ce_five_view_prepared_acceptance.json")==d["prepared_acceptance_sha256"]
 assert acceptance["loader_passed"] is True and acceptance["prepared_sha256"]==proof["prepared_sha256"] and acceptance["plan_sha256"]==PLAN_SHA
 return d,proof,meta

def main():
 p=argparse.ArgumentParser();p.add_argument("phase",choices=("dataset","draft","run"));p.add_argument("--declaration-sha",required=True);a=p.parse_args()
 declaration=ROOT/"PM_CE_FIVE_VIEW_EXECUTION_DECLARATION.json";d,proof,meta=validate(STAGE,declaration,a.declaration_sha)
 assert d["controller_sha256"]==c.sha(__file__)
 sdk=c.OfficialSDK()
 def dataset():
  req=ApiGetDatasetRequest();req.owner_slug,req.dataset_slug=DATASET.split("/")
  with c.silent(),sdk.api.build_kaggle_client() as k:item=k.datasets.dataset_api_client.get_dataset(req)
  assert item.is_private is True and item.current_version_number==1
  return {"id":item.id,"private":True,"version":item.current_version_number,"status":sdk.api.dataset_status(DATASET)}
 def remote(version=None):
  req=ApiGetKernelRequest();req.user_name,req.kernel_slug=KERNEL.split("/")
  if version is not None:req.version_label="v"+str(version)
  with c.silent(),sdk.api.build_kaggle_client() as k:return k.kernels.kernels_api_client.get_kernel(req)
 def server(item):
  m=item.metadata;assert m.is_private is True and m.enable_gpu is True and m.machine_shape=="NvidiaTeslaT4"
  assert m.dataset_data_sources==[DATASET] and c.sha_bytes(item.blob.source.encode())==proof["wrapper_sha256"]
  assert all(not getattr(m,n) for n in ("kernel_data_sources","competition_data_sources","model_data_sources"))
 base={"phase":a.phase,"signed_by":"PM","created_unix":time.time(),"controller_sha256":c.sha(__file__),"declaration_sha256":a.declaration_sha,"stage_sha256":c.sha(STAGE/"staging_receipt.json"),"prepared_sha256":proof["prepared_sha256"],"source_sha256":proof["source_sha256"],"wrapper_sha256":proof["wrapper_sha256"],"paid":False,"audit_used":False,"public_submission":False}
 if a.phase=="dataset":
  write(OUT/"ce_five_view_dataset_attempt.json",base)
  with c.silent():res=sdk.api.dataset_create_new(str(STAGE/"dataset"),public=False,quiet=True,convert_to_csv=False,dir_mode="skip")
  assert not res.error and not res.invalid_tags
  info=dataset();pin=write(OUT/"ce_five_view_dataset_receipt.json",{**base,"dataset":info,"private_verified":True})
  print(json.dumps({"dataset_created":True,"private":True,"status":info["status"],"receipt_sha256":pin}));return
 info=dataset();assert info["status"]=="ready"
 if a.phase=="run":
  draft=read(OUT/"ce_five_view_draft_receipt.json");latest=remote();server(latest)
  assert latest.metadata.current_version_number==draft["kernel_version"]==1
  with c.silent():q=sdk.api.quota_view().gpu_quota
  available=(q.total_time_allowed-q.time_used-q.time_reserved).total_seconds()/3600
  assert q.is_pay_to_scale_enabled is False and q.time_reserved.total_seconds()==0 and available>=9.15
  base.update(available_unreserved_hours_before=available,reserved_hours_before=0)
 write(OUT/("ce_five_view_"+a.phase+"_attempt.json"),base)
 with c.silent():res=sdk.api.kernels_push(str(STAGE/"kernel"),timeout="32400",acc="NvidiaTeslaT4",no_run=a.phase=="draft")
 assert not res.error and res.version_number>0
 assert not any(getattr(res,n) for n in ("invalid_tags","invalid_dataset_sources","invalid_competition_sources","invalid_kernel_sources","invalid_model_sources"))
 saved=remote(res.version_number);server(saved)
 result={**base,"kernel":KERNEL,"kernel_version":res.version_number,"kernel_id":res.kernel_id,"dataset":info,"no_run":a.phase=="draft","server_source_and_private_inputs_verified":True,"gpu_jobs_launched":int(a.phase=="run"),"server_timeout_requested_seconds":32400,"status":sdk.status(KERNEL+"/"+str(res.version_number))}
 pin=write(OUT/("ce_five_view_"+a.phase+"_receipt.json"),result)
 print(json.dumps({"phase":a.phase,"kernel_version":res.version_number,"status":result["status"],"gpu_jobs_launched":result["gpu_jobs_launched"],"receipt_sha256":pin}))
if __name__=="__main__":
 sys.excepthook=lambda kind,value,tb:print(json.dumps({"error_type":kind.__name__,"http_status":getattr(getattr(value,"response",None),"status_code",None),"frames":[{"file":Path(f.filename).name,"line":f.lineno,"function":f.name} for f in traceback.extract_tb(tb)]}))
 main()
