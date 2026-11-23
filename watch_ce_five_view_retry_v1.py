"""Read-only, bounded numeric observer for one pinned five-view Kaggle run."""
from pathlib import Path
import argparse,hashlib,json,math,os,sys,time,traceback,subprocess
import collect_kaggle_e5_result as c
ROOT=Path(__file__).resolve().parent;PLAN_SHA="74e928b00961adc4d9716665dc4bee8c02031d6ee6c533d562ddbd1443451d2f"
PREFIX="ce_five_view_run/";KERNEL="pure30101/data304-five-view-l12-20261123"
def read(p):return json.loads(Path(p).read_bytes())
def write(p,o,replace=False):
 if not replace:assert not p.exists()
 tmp=p.with_name(p.name+".tmp")
 with tmp.open("w",encoding="utf8",newline="\n") as f:json.dump(o,f,sort_keys=True,indent=2,allow_nan=False);f.write("\n");f.flush();os.fsync(f.fileno())
 os.replace(tmp,p)
class ExactSDK(c.OfficialSDK):
 def list_outputs(self,reference):
  assert reference==KERNEL+"/3"
  from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
  entries,seen,token={},set(),None
  while True:
   req=ApiListKernelSessionOutputRequest();req.user_name,req.kernel_slug=KERNEL.split("/");req.version_label="v3";req.page_size=20
   if token:req.page_token=token
   with c.silent(),self.api.build_kaggle_client() as client:response=client.kernels.kernels_api_client.list_kernel_session_output(req)
   for item in response.files or []:
    name=c.remote_safe(item.file_name);assert name not in entries;entries[name]=item
   token=response.next_page_token
   if not token:break
   assert token not in seen and len(seen)<100;seen.add(token)
  return entries
 def download(self,item,destination):
  import requests
  with c.silent(),requests.get(item.url,stream=True,timeout=(10,45)) as response:
   response.raise_for_status();declared=response.headers.get("Content-Length")
   if declared is not None:assert 0<=int(declared)<=1000000
   size=0
   with Path(destination).open("wb") as out:
    for block in response.iter_content(16384):
     size+=len(block);assert size<=1000000;out.write(block)
def initialize(args):
 out=Path(args.output);binding=Path(args.binding);assert c.sha(binding)==args.binding_sha
 if out.exists():
  assert getattr(args,"resume",False)
  start=read(out/"observer_start.json")
  assert start["binding_sha256"]==args.binding_sha and start["observer_sha256"]==c.sha(__file__)
 else:
  out.mkdir(exist_ok=False);now=time.time()
  start={"binding_sha256":args.binding_sha,"observer_sha256":c.sha(__file__),"kernel":KERNEL+"/3","started_unix":now,"deadline_unix":now+33600,"deadline_seconds":33600,"paid":False,"network_read_only":True,"model_downloads":0}
  write(out/"observer_start.json",start)
 assert start["deadline_unix"]==start["started_unix"]+33600 and time.time()>=start["started_unix"]
 previous=out/"watch_checkpoint.json"
 if previous.exists():assert time.time()>=read(previous)["last_observed_unix"]
 return start
def identity(v,b):
 assert v["version"]==1 and v["kind"]=="ce_five_view_run_v1" and v["plan_sha256"]==PLAN_SHA
 assert v["trainer_sha256"]==b["source_sha256"]["gpu_ce_five_view_v1.py"] and v["preparer_sha256"]==b["source_sha256"]["prepare_ce_five_view_v1.py"] and v["prepared_sha256"]==b["prepared_sha256"]
 assert v["audit_used"] is False and v["test_used"] is False and v["selection_biased_dev"] is True and v["teacher_used"] is False and v["five_view_joint_crossattention"] is True

def verify_complete(v,b):
 identity(v,b);assert v["complete"] is True and type(v["accepted"]) is bool and v["original_dev_passes"]==1
 assert v["parent_dev_recall_at_10"]==.7465 and v["conditional_test_consumer_implemented"] is False and v["csv_created"] is False and v["public_submission"] is False
 train=v["training"];assert train["attempted"]==900 and 0<train["applied"]<=900 and train["applied"]+train["skipped"]==900 and 0<=train["consecutive_skips"]<8
 history=v["internal_history"];assert [h["epoch"] for h in history]==[0,1,2]
 def metric(m,n):
  assert m["queries"]==n
  for hits,recall in (("hits_at_1","recall_at_1"),("hits_at_10","recall_at_10"),("candidate_hits_at_50","candidate_recall_at_50")):
   assert type(m[hits]) is int and 0<=m[hits]<=n and m[recall]==m[hits]/n
  assert m["hits_at_1"]<=m["hits_at_10"]<=m["candidate_hits_at_50"]
 for h in history:metric(h,1600)
 assert v["selected_epoch"]==max(range(3),key=lambda i:history[i]["hits_at_10"])
 metric(v["original_dev"],2000);assert v["accepted"] is (v["original_dev"]["hits_at_10"]>1493)
 q=v["resource_profile"];assert q["feasible"] is True and q["weights_rng_optimizer_scaler_reset"] is True and q["quality_evaluated"] is False
 assert q["isolated_discarded_attempts"]==6 and q["isolated_applied"]>0 and q["isolated_applied"]+q["isolated_skipped"]==6
 assert len(q["cold_step_seconds"])==len(q["steady_step_seconds"])==3
 times=q["cold_step_seconds"]+q["steady_step_seconds"];assert len(times)==6 and all(type(t) in (int,float) and math.isfinite(t) and t>0 for t in times)
 assert q["maximum_steady_train_seconds"]==max(times[3:]) and math.isfinite(q["minimum_two_gpu_pairs_per_second"]) and q["minimum_two_gpu_pairs_per_second"]>0
 assert q["training_attempts_budgeted"]==900 and q["inference_pairs_budgeted"]==6664500 and q["factor"]==1.5 and q["reserve_seconds"]==900 and q["child_seconds"]==31800
 inf=q["inference"];ranks=inf["ranks"];assert len(ranks)==2 and sorted(r["rank"] for r in ranks)==[0,1]
 assert inf["fit_train_only"] is True and inf["quality_evaluated"] is False and inf["packing_transfers_serialization_included"] is True
 for rank in ranks:
  assert len(rank["cycles"])==3
  for cycle in rank["cycles"]:assert cycle["pairs"]==4000 and math.isfinite(cycle["seconds"]) and cycle["seconds"]>0 and c.valid_sha(cycle["scores_sha256"]) and 0<cycle["serialized_bytes"]<=1000000
 rates=[sum(r["cycles"][i]["pairs"] for r in ranks)/max(r["cycles"][i]["seconds"] for r in ranks) for i in range(3)]
 assert rates==inf["aggregate_pairs_per_second"] and min(rates)==inf["minimum_pairs_per_second"]==q["minimum_two_gpu_pairs_per_second"]
 estimate=q["elapsed_seconds"]+1.5*(900*max(times[3:])+6664500/q["minimum_two_gpu_pairs_per_second"])+900
 assert abs(estimate-q["projected_total_seconds"])<1e-6 and estimate<=31800 and 0<v["elapsed_seconds"]<31800
 assert c.valid_sha(v["selected_state_sha256"])
 names={"dev_top10.npy","selected_encoder.pt"} if v["accepted"] else set();assert set(v["exports"])==names
 for rec in v["exports"].values():assert set(rec)=={"size","sha256"} and type(rec["size"]) is int and rec["size"]>0 and c.valid_sha(rec["sha256"])

def observe(args,backend=None):
 binding=Path(args.binding);assert c.sha(binding)==args.binding_sha;b=read(binding)
 assert b["kernel"]==KERNEL and b["kernel_version"]==3 and b["no_run"] is False and b["gpu_jobs_launched"]==1 and b["server_source_and_private_inputs_verified"] is True and b["paid"] is False
 ref=KERNEL+"/3";out=Path(args.output);start_record=initialize(args);backend=backend or ExactSDK()
 start=time.monotonic()-(time.time()-start_record["started_unix"]);deadline=time.monotonic()+max(0,start_record["deadline_unix"]-time.time());poll=0
 if time.time()>=start_record["deadline_unix"]:
  write(out/"observer_deadline.json",{"poll":poll,"elapsed_seconds":time.time()-start_record["started_unix"],"deadline_seconds":33600},replace=True);return
 while True:
  poll+=1
  try:
   status=backend.status(ref);entries={} if status in ("CANCEL_REQUESTED","CANCEL_ACKNOWLEDGED") else backend.list_outputs(ref)
   checkpoint={"poll":poll,"status":status,"elapsed_seconds":time.monotonic()-start,"binding_sha256":args.binding_sha,"last_observed_unix":time.time()}
   for name in ("bootstrap.json","bootstrap_failure.json",PREFIX+"progress.json"):
    if name in entries:
     temp=out/(Path(name).name+".download");backend.download(entries[name],temp)
     assert temp.stat().st_size<=1000000;value=read(temp)
     if name=="bootstrap.json":
      assert value["gpu_count"]==2 and value["paid"] is False and value["plan_sha256"]==PLAN_SHA and value["prepared_sha256"]==b["prepared_sha256"] and value["sources"]==b["source_sha256"] and 0<=value["setup_seconds"]<=570
     if name.endswith("progress.json"):identity(value,b);checkpoint.update(phase=value.get("phase"),stage=value["stage"],training=value.get("training"),resource_feasible=value.get("resource",{}).get("feasible"))
     write(out/Path(name).name,value,replace=True);temp.unlink()
   write(out/"watch_checkpoint.json",checkpoint,replace=True)
   if status in ("COMPLETE","ERROR","CANCELLED","CANCELED","CANCEL_REQUESTED","CANCEL_ACKNOWLEDGED"):
    result={"kernel":ref,"binding_sha256":args.binding_sha,"observer_sha256":c.sha(__file__),"status":status,"accepted":None,"quality_complete":False,"model_blob_verified":False,"network_read_only":True,"gpu_jobs_launched":0,"public_submission":False}
    if status in ("CANCEL_REQUESTED","CANCEL_ACKNOWLEDGED"):
     result["classification"]="cancellation_requested" if status=="CANCEL_REQUESTED" else "cancellation_acknowledged"
     assert c.sha(binding)==args.binding_sha
     write(out/"collection_receipt.json",result);print(json.dumps({k:result[k] for k in ("status","classification","quality_complete","accepted")}),flush=True);return result
    name=PREFIX+"completion.json"
    if name in entries:
     temp=out/"completion.download";backend.download(entries[name],temp);assert temp.stat().st_size<=1000000;v=read(temp)
     if v.get("complete") is True:
      assert status=="COMPLETE";verify_complete(v,b);result.update(quality_complete=True,accepted=v["accepted"],original_dev=v["original_dev"],selected_epoch=v["selected_epoch"],classification="completed_accepted" if v["accepted"] else "completed_negative")
      if v["accepted"]:
       import numpy as np
       rec=v["exports"]["dev_top10.npy"];assert PREFIX+"dev_top10.npy" in entries
       target=out/"dev_top10.npy";backend.download(entries[PREFIX+"dev_top10.npy"],target);assert c.file_record(target)==rec
       a=np.load(target,allow_pickle=False);assert a.dtype==np.int32 and a.shape==(2000,10) and ((a>=0)&(a<50000)).all() and (np.diff(np.sort(a,axis=1),axis=1)>0).all()
       assert PREFIX+"selected_encoder.pt" in entries
       result["selected_model_declared"]=v["exports"]["selected_encoder.pt"]
     else:
      assert v.get("complete") is False and v.get("accepted") is None
      if v.get("kind")=="ce_five_view_run_v1":identity(v,b)
      result.update(classification="terminal_error_diagnostics",error_code=v.get("error_code"),stage=v.get("stage"))
     write(out/"completion.json",v);temp.unlink();result["completion_sha256"]=c.sha(out/"completion.json")
    else:result["classification"]="terminal_missing_completion"
    assert c.sha(binding)==args.binding_sha
    write(out/"collection_receipt.json",result);print(json.dumps({k:result[k] for k in ("status","classification","quality_complete","accepted")}),flush=True);return result
  except AssertionError:
   result={"kernel":ref,"binding_sha256":args.binding_sha,"classification":"validation_failed","quality_complete":False,"accepted":None,"poll":poll,"network_read_only":True,"gpu_jobs_launched":0,"model_blob_verified":False,"public_submission":False}
   write(out/"validation_failure_receipt.json",result);print(json.dumps(result),flush=True);return result
  except Exception as error:
   import requests
   status_code=getattr(getattr(error,"response",None),"status_code",None)
   transient=isinstance(error,requests.RequestException) and (status_code is None or status_code in (408,429) or status_code>=500)
   if not transient:
    result={"kernel":ref,"binding_sha256":args.binding_sha,"classification":"validation_or_nontransient_failure","quality_complete":False,"accepted":None,"poll":poll,"error_type":type(error).__name__,"network_read_only":True,"gpu_jobs_launched":0,"model_blob_verified":False,"public_submission":False}
    write(out/"validation_failure_receipt.json",result);print(json.dumps(result),flush=True);return result
   write(out/"last_transport_or_validation_error.json",{"poll":poll,"error_type":type(error).__name__,"elapsed_seconds":time.monotonic()-start},replace=True)
  if time.monotonic()>=deadline:
   write(out/"observer_deadline.json",{"poll":poll,"elapsed_seconds":time.monotonic()-start,"deadline_seconds":33600});return
  time.sleep(min(45,max(0,deadline-time.monotonic())))

def main():
 p=argparse.ArgumentParser();p.add_argument("--binding",required=True);p.add_argument("--binding-sha",required=True);p.add_argument("--output",required=True);p.add_argument("--resume",action="store_true");p.add_argument("--worker",action="store_true");args=p.parse_args()
 if args.worker:return observe(args)
 start=initialize(args);remaining=max(0,start["deadline_unix"]-time.time());out=Path(args.output)
 if remaining<=0:
  write(out/"observer_deadline.json",{"deadline_seconds":33600,"deadline_reused":True},replace=True);return
 command=[sys.executable,"-B",str(Path(__file__).resolve()),"--binding",args.binding,"--binding-sha",args.binding_sha,"--output",args.output,"--resume","--worker"]
 with (out/"observer_worker.stdout").open("ab") as stdout,(out/"observer_worker.stderr").open("ab") as stderr:
  child=subprocess.Popen(command,stdout=stdout,stderr=stderr)
  write(out/"observer_processes.json",{"supervisor_pid":os.getpid(),"worker_pid":child.pid,"deadline_unix":start["deadline_unix"]},replace=True)
  try:child.wait(timeout=remaining)
  except subprocess.TimeoutExpired:
   child.terminate()
   try:child.wait(timeout=3)
   except subprocess.TimeoutExpired:child.kill();child.wait(timeout=3)
   write(out/"observer_deadline.json",{"deadline_seconds":33600,"deadline_reused":True,"hard_supervisor_timeout":True},replace=True)
if __name__=="__main__":
 sys.excepthook=lambda kind,value,tb:print(json.dumps({"error_type":kind.__name__}))
 main()
