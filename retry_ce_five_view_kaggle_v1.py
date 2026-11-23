"""One user-requested requeue after official cancellation of the exact old session."""
from pathlib import Path
import argparse,importlib.util,json,os,sys,time,traceback
import collect_kaggle_e5_result as c
from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest
from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetRequest
ROOT=Path(__file__).resolve().parent;OUT=ROOT/"output/kaggle_20261123"
KERNEL="pure30101/data304-five-view-l12-20261123"
def read(p):return json.loads(Path(p).read_bytes())
def write(p,v):
 with p.open("x",encoding="utf8",newline="\n") as f:json.dump(v,f,sort_keys=True,indent=2,allow_nan=False);f.write("\n");f.flush();os.fsync(f.fileno())
def main():
 p=argparse.ArgumentParser();p.add_argument("--declaration-sha",required=True);a=p.parse_args()
 decl=ROOT/"PM_CE_FIVE_VIEW_USER_RETRY_DECLARATION.json";assert c.sha(decl)==a.declaration_sha;d=read(decl)
 assert d["signed_by"]=="PM" and d["user_explicit_cancel_and_one_reapply"] is True and d["paid"] is False and d["operator_sha256"]==c.sha(__file__)
 assert c.sha(OUT/"ce_five_view_cancel_receipt.json")==d["cancel_receipt_sha256"]=="b9476bf72d09db191622b95f9b34588232e1c01498f9c1b795ab4c5b24180fc2"
 cancel=read(OUT/"ce_five_view_cancel_receipt.json");assert cancel["target"]==KERNEL+"/2" and cancel["kernel_session_id"]==372961371 and cancel["cancel_api_succeeded"] is True and cancel["final_status"]=="CANCEL_ACKNOWLEDGED"
 old=OUT/"ce_five_view_run_receipt.json";assert c.sha(old)==d["old_binding_sha256"]=="c5832c79c1271fd45cf7190f4fac2a29fa2fc4db9c1e7068392d10540fbb40ee";base=read(old)
 source=ROOT/"run_ce_five_view_kaggle_v1.py";assert c.sha(source)=="4385db0f054af612e3a52dc69065b9329d99df9cceb028ddd6e5d1aa33f3bcbc"
 spec=importlib.util.spec_from_file_location("frozen_original_stage_gate",source);gate=importlib.util.module_from_spec(spec);spec.loader.exec_module(gate)
 _,proof,meta=gate.validate(gate.STAGE,ROOT/"PM_CE_FIVE_VIEW_EXECUTION_DECLARATION.json","5c5130c5531894550abed8df226b5b61920c70e606a1a45471c3403ccbdfae6e")
 assert proof["wrapper_sha256"]==base["wrapper_sha256"]=="579c6a37bece0863288ded6f80902f7dc68898f99336ace2c6549d5c82c1be36"
 sdk=c.OfficialSDK();assert sdk.status(KERNEL+"/2")=="CANCEL_ACKNOWLEDGED"
 def remote(version=None):
  req=ApiGetKernelRequest();req.user_name,req.kernel_slug=KERNEL.split("/")
  if version is not None:req.version_label="v"+str(version)
  with c.silent(),sdk.api.build_kaggle_client() as k:return k.kernels.kernels_api_client.get_kernel(req)
 def server(item):
  m=item.metadata;assert m.is_private is True and m.enable_gpu is True and m.machine_shape=="NvidiaTeslaT4"
  assert m.dataset_data_sources==[gate.DATASET] and c.sha_bytes(item.blob.source.encode())==proof["wrapper_sha256"]
  assert all(not getattr(m,n) for n in ("kernel_data_sources","competition_data_sources","model_data_sources"))
 latest=remote();server(latest);assert latest.metadata.current_version_number==2
 req=ApiGetDatasetRequest();req.owner_slug,req.dataset_slug=gate.DATASET.split("/")
 with c.silent(),sdk.api.build_kaggle_client() as k:dataset=k.datasets.dataset_api_client.get_dataset(req)
 assert dataset.id==13599738 and dataset.is_private is True and dataset.current_version_number==1 and sdk.api.dataset_status(gate.DATASET)=="ready"
 with c.silent():q=sdk.api.quota_view().gpu_quota
 available=(q.total_time_allowed-q.time_used-q.time_reserved).total_seconds()/3600
 assert q.is_pay_to_scale_enabled is False and q.time_reserved.total_seconds()==0 and available>=9.15
 request={**base,"created_unix":time.time(),"phase":"user_retry_run","retry_declaration_sha256":a.declaration_sha,"retry_operator_sha256":c.sha(__file__),"replaces_cancelled_binding_sha256":c.sha(old),"cancel_receipt_sha256":d["cancel_receipt_sha256"],"user_requested_retry":True,"available_unreserved_hours_before":available,"reserved_hours_before":0,"new_dataset_uploads":0,"old_actual_session_cancel_acknowledged":True}
 write(OUT/"ce_five_view_retry_run_attempt.json",request)
 with c.silent():res=sdk.api.kernels_push(str(gate.STAGE/"kernel"),timeout="32400",acc="NvidiaTeslaT4",no_run=False)
 assert not res.error and res.version_number>2 and not any(getattr(res,n) for n in ("invalid_tags","invalid_dataset_sources","invalid_competition_sources","invalid_kernel_sources","invalid_model_sources"))
 saved=remote(res.version_number);server(saved)
 result={**request,"kernel_version":res.version_number,"kernel_id":res.kernel_id,"status":sdk.status(KERNEL+"/"+str(res.version_number)),"no_run":False,"gpu_jobs_launched":1,"server_source_and_private_inputs_verified":True}
 target=OUT/"ce_five_view_retry_run_receipt.json";write(target,result)
 print(json.dumps({"old_status":"CANCEL_ACKNOWLEDGED","new_version":res.version_number,"status":result["status"],"receipt_sha256":c.sha(target),"new_gpu_jobs_requested":1,"new_dataset_uploads":0}))
if __name__=="__main__":
 sys.excepthook=lambda kind,value,tb:print(json.dumps({"error_type":kind.__name__,"http_status":getattr(getattr(value,"response",None),"status_code",None),"frames":[{"file":Path(f.filename).name,"line":f.lineno,"function":f.name} for f in traceback.extract_tb(tb)]}))
 main()
