"""One fixed original-runtime compatibility execution of protected CE / top10.
SOURCE ONLY for owner. Root operates provided inputs and ONE synthetic suite.
run: b426 parent/input flags, --gpus 1 --max-seconds 13800 plus
 --predeclaration J --predeclaration-sha H --setup-receipt J --setup-receipt-sha H.
check-plan --plan J --plan-sha H is stdlib/source/JSON only.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, math, os, sys, tempfile, time
from pathlib import Path
PROCESS_START=time.monotonic()
os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false",CUBLAS_WORKSPACE_CONFIG=":4096:8")
sys.dont_write_bytecode=True
if __name__=="__main__" and sys.argv[1:]==["self-test"]: os.environ["CUDA_VISIBLE_DEVICES"]=""
ROOT=Path(__file__).resolve().parent
PAIR=("gpu_protected_warm_objective_pair_v1.py","b426980e1ccbb0533996c343cc217e9f74cf1d3828a08a97160a9fd3d6c0aabb")
CORE=("gpu_large_warm_lora_v1.py","1203c0440bc9c8c36861c37ee96e906817aff4a903ed13851d41e1601d179d6c")
PREPARER=("prepare_multiview_evidence_v1.py","757b2763128090fa555e18f353e0c91d15658d09e618c254a3a2a69a54cebeef")
COMPANION=("prepare_ce_five_view_v1.py","8b226962371053274759aebbe26fdf88ac1797f6827e2ac3794b9d04f15459c9")
LOSS=("smooth_set_topk_loss_v1.py","5ae02b68076ec6f07aa7209a80ad9bff17f1302b9438bda8026398b480ebdbbe")
PREDECLARATION_SHA="8bcf8143d9a73bc0506697ef0cc8af0d478c52517eb553b3b32731e6179e0a93"
PARENT_PREDECLARATION_SHA="78c93a0dbd44db4b7d0136906642a3be9dc3097d036429c92b217d72148d6075"
ANCESTOR_SOURCE_SHA="b31e376cef746c31359d89952212d7d06071977e41c559a3865f883ee6a9b2a9"
REQUIRED_RUNTIME={"torch":"2.11.0+cu130","cuda":"13.0","transformers":"4.57.3"}
AUTHORITY_SHA="c504aa4c76fad8d63fba1185a0d692efa8b8d54f0c5e1117ba61391ad3a6ec2f"
PREPARED_SHA="b5e8a5b91bac66f56b0a6870d85c9ef5076caaa81c6dbd972b545fa7e9295be9"
PROTECTED_ADAPTER_SHA="f7771b448d120a1135db03d0e88b8bf8d4d121b3f78cb9f9d5bbbe2755d5a5a4"
PROTECTED_COMPLETION_SHA="7f549c85f595dd21856ec2752d42a25f075f7329c21582b4d1fc923d1f5fe76e"
PROTECTED_DEV_SCORES_SHA="2cd32aea3bf203ff256ce02039bff8b64a7294c88d6cfa17cdfea76a13e52dcf"
MINED_FIT_SHA="28b00878bd8fd20da77a3999891551b23af56d39fd4ca217ba5c249f8f0ad945"
MINING_PROOF_SHA="89f048e9482736688af9cb7840a69b736ee6eac31247f8d208cc4e91737067a3"
NATIVE_DEV_POOL_SHA="cbb1c1ac845b2765af83cdd0ba612bba9f38cf0bffdd09e83217ea7fa1a19632"
CHILD_MAX_CAP,OUTER_CAP,GPU_COUNT=13800,14400,1
CONFIG={"kind":"protected_ce_top10_colab_compat_v1","version":1,"seed":42,"batch":32,"micro":4,"eval_batch":4,
 "updates_per_arm":250,"warmup":25,"lr":0.0001,"weight_decay":0.01,"clip":1.0,"temperature":0.03,
 "arms":["ce","smooth"],"ce":{"k":1,"tau":1.0,"margin":0.0},"smooth":{"k":10,"tau":0.1,"margin":0.0},
 "divide_returned_loss_by_tau":True,"element_log_weights":"cosine_divided_by_0.03_k_tau","literal_single_target":True,
 "catalog":50000,"required_unique_anchor_rows":50000,"alias_collapse":False,"sampled_loss":False,
 "retain_and_draw_seven_ignored_negatives":True,"query_order":"default_rng42_permutation16000_first8000",
 "optimizer":"fresh_AdamW_foreach_false","schedule":"cosine250_warm25","betas":[0.9,0.999],"eps":1e-8,
 "lora_rank":8,"lora_alpha":16,"lora_dropout":0.0,"trainable_parameters":786432,"trainable_tensors":96,
 "backbone_dropout":"inherited_train_mode","precision":"fp16_encoder_fp32_pool_score_loss","anchors":"original_f32_no_renormalization",
 "packing":"1203_pack505","same_batch_amp_retry_max":7,"replay_tolerance":1e-5,
 "parent_score_replay_rows":2000,"parent_score_tolerance":0.0001,"parent_parity_before_retained_fit":True,
 "both_terminals_before_candidate_dev_scores":True,"dev_gold_read":False,"dev_metrics_computed":False,
 "internal_holdout_claim":False,"validation_selection_biased":True,"parent_saw_all_fit":True,
 "gpu_count":1,"required_gpu":"Tesla_T4","child_seconds":13800,"outer_seconds":14400,
 "setup_seconds_max":570,"shutdown_seconds":30,"factor":1.5,"reserve_seconds":900,"profile_updates_each":3,
 "predeclaration_sha256":"8bcf8143d9a73bc0506697ef0cc8af0d478c52517eb553b3b32731e6179e0a93",
 "parent_predeclaration_sha256":"78c93a0dbd44db4b7d0136906642a3be9dc3097d036429c92b217d72148d6075",
 "ancestor_source_sha256":"b31e376cef746c31359d89952212d7d06071977e41c559a3865f883ee6a9b2a9",
 "required_runtime":{"torch":"2.11.0+cu130","cuda":"13.0","transformers":"4.57.3"},
 "loss_source_sha256":"5ae02b68076ec6f07aa7209a80ad9bff17f1302b9438bda8026398b480ebdbbe",
 "core_sha256":"1203c0440bc9c8c36861c37ee96e906817aff4a903ed13851d41e1601d179d6c",
 "pair_helpers_sha256":"b426980e1ccbb0533996c343cc217e9f74cf1d3828a08a97160a9fd3d6c0aabb",
 "protected_adapter_sha256":"f7771b448d120a1135db03d0e88b8bf8d4d121b3f78cb9f9d5bbbe2755d5a5a4",
 "recipe":"original_public_full12_replace_only_large","slot_index":10,"large_weight":2.0,"rrf_offset":30,"sum_dtype":"float32",
 "lambda_tree_used":False,"candidate_order":["original_parent","ce","smooth"],"strict_promotion_over":1502,
 "test_used":False,"audit_used":False,"paid":False,"automatic_test":False,"automatic_public_submission":False}

class Error(Exception):
 def __init__(self,code=7): self.code=code
def need(v,code=7):
 if not v: raise Error(code)
def canonical(x): return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def signature(x): return hashlib.sha256(canonical(x)).hexdigest()
def valid_sha(x): return type(x) is str and len(x)==64 and all(c in "0123456789abcdef" for c in x)
def sha(path):
 p=Path(path); need(p.is_file() and not any(q.is_symlink() for q in (p,*p.parents)),3); h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(8<<20),b""): h.update(b)
 return h.hexdigest()
def record(p): return {"sha256":sha(p),"size":Path(p).stat().st_size}
def verify(p,pin):
 need(valid_sha(pin)); r=record(p); need(r["sha256"]==pin); return r
def read(p):
 need(Path(p).stat().st_size<=8<<20,3); return json.loads(Path(p).read_text(encoding="utf-8-sig"))
def subset(a,b):
 need(type(a) is type(b))
 if type(b) is dict:
  for k,v in b.items(): need(k in a); subset(a[k],v)
 elif type(b) is list:
  need(len(a)==len(b))
  for x,y in zip(a,b): subset(x,y)
 else: need(a==b)
def write(p,value):
 with Path(p).open("xb") as f: f.write(canonical(value)+b"\n"); f.flush(); os.fsync(f.fileno())
 return record(p)
def emit(**v):
 need(all(type(x) in (int,float) and math.isfinite(x) for x in v.values()),6); print(json.dumps(v,sort_keys=True),flush=True)
def module(pair):
 path=ROOT/pair[0]; verify(path,pair[1]); spec=importlib.util.spec_from_file_location("_ce_top10_"+pair[1][:8],path)
 m=importlib.util.module_from_spec(spec); sys.modules[spec.name]=m; spec.loader.exec_module(m); verify(path,pair[1]); return m
class Clock:
 def __init__(self,setup_seconds=0.):
  need(type(setup_seconds) in (int,float) and math.isfinite(setup_seconds) and 0<=setup_seconds<=570,4); self.setup=setup_seconds
 def elapsed(self): return time.monotonic()-PROCESS_START
 def remaining(self): return min(13800-self.elapsed(),14400-self.setup-self.elapsed()-30)
 def check(self): need(self.remaining()>0,4)

def check_plan(p):
 subset(p,{"kind":"protected_ce_top10_colab_compat_plan_v1","version":1,"signed_by":"PM","source_sha256":sha(__file__),
  "protocol":CONFIG,"predeclaration_sha256":PREDECLARATION_SHA,"delegated_by_sha256":AUTHORITY_SHA,
  "parent_predeclaration_sha256":PARENT_PREDECLARATION_SHA,"ancestor_source_sha256":ANCESTOR_SOURCE_SHA,
  "loss_sha256":LOSS[1],"pair_helpers_sha256":PAIR[1],"core_sha256":CORE[1],"preparer_sha256":PREPARER[1],
  "prepared_sha256":PREPARED_SHA,"protected_adapter_sha256":PROTECTED_ADAPTER_SHA,"protected_completion_sha256":PROTECTED_COMPLETION_SHA,
  "protected_dev_scores_sha256":PROTECTED_DEV_SCORES_SHA,"mined_fit_sha256":MINED_FIT_SHA,"mining_proof_sha256":MINING_PROOF_SHA,
  "native_dev_pool_sha256":NATIVE_DEV_POOL_SHA,"resource":{"provider":"Ubuntu_Colab_free","gpu_count":1,"child_seconds":13800,"outer_seconds":14400,"paid":False},
  "new_mining":False,"test_used":False,"audit_used":False,"internal_holdout_claim":False})

def check_runtime(torch_version,cuda_version,transformers_version):
 actual={"torch":torch_version,"cuda":cuda_version,"transformers":transformers_version}
 need(all(type(v) is str for v in actual.values()) and actual==REQUIRED_RUNTIME,7)
 return actual

def objective(c,loss,q,anchors,gold,arm):
 need(arm in ("ce","smooth") and anchors.dtype==c.torch.float32 and not anchors.requires_grad)
 parameters=CONFIG[arm]
 with c.torch.autocast(q.device.type,enabled=False):
  logits=q.float()@anchors.detach().float().T/.03
  targets=c.torch.as_tensor(gold,device=q.device,dtype=c.torch.long)
  return loss.smooth_set_topk_loss(logits,targets,**parameters)/parameters["tau"]

def gradcache(c,loss,model,batches,anchors,gold,scaler,arm,clock,precision="fp16"):
 """1203 two-pass RNG replay with the ONE declared full-catalog objective replaced."""
 torch=c.torch; need(model.training and batches and not anchors.requires_grad); cached=[]; states=[]; device=batches[0]["ids"].device
 with torch.no_grad():
  for b in batches:
   clock.check(); states.append(c.capture_rng())
   with c.autocast(device,precision): cached.append(c.encode_pool(model,b).detach().float())
 final=c.capture_rng(); latent=torch.cat(cached).requires_grad_(True)
 value=objective(c,loss,latent,anchors,gold,arm); need(bool(torch.isfinite(value)),6)
 gradients=torch.autograd.grad(value,latent)[0].split([len(x) for x in cached]); maximum=0.
 need(all(bool(torch.isfinite(g).all()) for g in gradients),6)
 try:
  for b,state,old,g in zip(batches,states,cached,gradients):
   clock.check(); c.restore_rng(state)
   with c.autocast(device,precision): current=c.encode_pool(model,b)
   delta=float((current.detach().float()-old).abs().max()); maximum=max(maximum,delta); need(math.isfinite(delta) and delta<=1e-5,8)
   scaler.scale((current.float()*g).sum()).backward()
 finally: c.restore_rng(final)
 return {"loss":float(value.detach()),"replay_max_abs":maximum}

def step(c,h,loss,model,packed,fit,anchors,sampler,state,arm,device,clock,precision="fp16"):
 rows,drawn=sampler.next(); before=c.capture_rng(); opt,schedule,scaler=state; skipped=0
 while True:
  clock.check(); c.restore_rng(before); model.train(); opt.zero_grad(set_to_none=True)
  values=gradcache(c,loss,model,c.batches_for(packed,rows,device,4),anchors,fit["gold"][rows],scaler,arm,clock,precision)
  applied,norm=c.optimizer_update(model,opt,schedule,scaler)
  if applied: break
  skipped+=1; need(skipped<=7,8)
 return rows,drawn,values,skipped,norm

def encode(c,model,packed,rows,device,clock,production=True):
 model.eval(); result=[]
 with c.torch.inference_mode():
  for batch in c.batches_for(packed,rows,device,4):
   clock.check()
   with c.autocast(device,"fp16" if production else "fp32"): q=c.encode_pool(model,batch).float()
   need(bool(c.torch.isfinite(q).all()) and bool(c.torch.allclose(q.norm(dim=1),c.torch.ones(len(q),device=device),atol=.001)),6)
   result.append(q)
 return c.torch.cat(result)

def profile_pair(c,h,loss,model,packed,fit,negative,anchors,device,clock,out,production=True):
 start=c.adapter_state(model); origin=c.capture_rng(); frozen=c.frozen_hash(model); timing={}; traces={}; rates=[]
 def timed(fn):
  clock.check()
  if production: c.torch.cuda.synchronize()
  t=time.monotonic(); value=fn()
  if production: c.torch.cuda.synchronize()
  return value,time.monotonic()-t
 for arm in ("ce","smooth"):
  c.load_adapter(model,start); c.restore_rng(origin); sampler=h.Sampler(c,fit,negative); state=h.optimizer(c,model,device)
  timing[arm]=[]; digest=hashlib.sha256()
  initial_scaler=state[2].state_dict().copy()
  for _ in range(3):
   (rows,drawn,_,_,_),seconds=timed(lambda:step(c,h,loss,model,packed,fit,anchors,sampler,state,arm,device,clock,"fp16" if production else "fp32"))
   timing[arm].append(float(seconds)); digest.update(rows.astype("<i8").tobytes()); digest.update(drawn.astype("<i8").tobytes())
   def inference():
    q=encode(c,model,packed,rows,device,clock,production); return q.float()@anchors.float().T
   _,seconds=timed(inference); rates.append(float(seconds/len(rows)))
  traces[arm]=digest.hexdigest()
  # Exercise full optimizer/scheduler/scaler checkpoint restore, then discard it.
  target=Path(out)/(arm+"_profile_checkpoint.pt")
  def checkpoint():
   c.save_checkpoint(target,model,*state,{"discarded":True,"cursor":sampler.cursor},"profile_only")
   c.load_checkpoint(target,model,*state,"profile_only"); record(target)
  _,seconds=timed(checkpoint)
  timing[arm+"_checkpoint_seconds"]=float(seconds)
  c.load_adapter(model,start); c.restore_rng(origin); fresh=h.optimizer(c,model,device); fresh_sampler=h.Sampler(c,fit,negative)
  need(not fresh[0].state and fresh[1].last_epoch==0 and fresh[2].state_dict()==initial_scaler and fresh_sampler.cursor==0)
  need(h.same_adapter(c,c.adapter_state(model),start) and h.same_rng(c,c.capture_rng(),origin) and c.frozen_hash(model)==frozen)
 need(traces["ce"]==traces["smooth"])
 return {"ce_seconds":timing["ce"],"smooth_seconds":timing["smooth"],"dev_seconds_per_row":rates,
  "checkpoint_seconds":max(timing["ce_checkpoint_seconds"],timing["smooth_checkpoint_seconds"]),"profile_trace_sha256":traces["ce"],
  "discarded_updates_each":3,"exact_adapter_optimizer_scheduler_scaler_cursor_rng_reset":True,
  "frozen_parameter_sha256":frozen,"dev_gold_read":False,"candidate_dev_scores_created":False}

def forecast(profile,setup_seconds,startup_seconds):
 def cost(key):
  v=profile[key]; need(len(v)==3 and all(type(x) is float and math.isfinite(x) and x>0 for x in v),6)
  return v[0]+249*max(v[-2:])
 rates=profile["dev_seconds_per_row"]
 need(len(rates)==6 and all(type(v) is float and math.isfinite(v) and v>0 for v in rates),6)
 need(all(type(v) in (int,float) and math.isfinite(v) and v>=0 for v in (setup_seconds,startup_seconds)))
 need(type(profile["checkpoint_seconds"]) is float and math.isfinite(profile["checkpoint_seconds"]) and profile["checkpoint_seconds"]>0)
 raw=cost("ce_seconds")+cost("smooth_seconds")+3*2000*max(rates)+6*profile["checkpoint_seconds"]+setup_seconds+3*startup_seconds
 return 1.5*raw+900

def train(c,h,loss,model,packed,fit,negative,anchors,arm,device,clock):
 sampler=h.Sampler(c,fit,negative); state=h.optimizer(c,model,device); trace=hashlib.sha256(); skips=0
 for i in range(250):
  rows,drawn,values,n,norm=step(c,h,loss,model,packed,fit,anchors,sampler,state,arm,device,clock)
  trace.update(rows.astype("<i8").tobytes()); trace.update(drawn.astype("<i8").tobytes()); skips+=n
  if (i+1)%50==0: emit(stage=3,arm=int(arm=="smooth"),applied=i+1,attempted=i+1+skips,skipped=skips,loss=values["loss"],replay_max_abs=values["replay_max_abs"],elapsed=clock.elapsed())
 need(state[1].last_epoch==250 and sampler.cursor==8000)
 return {"applied":250,"attempted":250+skips,"skipped":skips,"cursor":sampler.cursor,"batch_sequence_sha256":trace.hexdigest(),
  "bank_positions":50000,"last_fit_loss":values["loss"],"objective":CONFIG[arm],"divide_returned_loss_by_tau":True}

def scoring_config(own,args,arm,adapter,c):
 return {"kind":"protected_ce_top10_colab_compat_scoring_v1","version":1,"source_sha256":own,"core_sha256":CORE[1],"pair_helpers_sha256":PAIR[1],
  "preparer_sha256":PREPARER[1],"loss_source_sha256":LOSS[1],"model":c.MODEL,"revision":c.REVISION,"warm_sha256":c.WARM_SHA,
  "anchors_sha256":c.ANCHORS_SHA,"parent_adapter_sha256":PROTECTED_ADAPTER_SHA,"adapter_sha256":adapter,"arm":arm,
  "continuation_updates":250,"objective":CONFIG[arm],"divide_returned_loss_by_tau":True,"catalog":50000,"literal_single_target":True,
  "plan_sha256":args.plan_sha,"predeclaration_sha256":PREDECLARATION_SHA,"query_packing":"1203_pack_505","precision":CONFIG["precision"],
  "parent_predeclaration_sha256":PARENT_PREDECLARATION_SHA,"ancestor_source_sha256":ANCESTOR_SOURCE_SHA,"required_runtime":REQUIRED_RUNTIME,
  "micro":4,"eval_batch":4,"gpu_count":1,"similarity":"cosine","anchor_dtype":"float32_no_renormalization"}

def run(args):
 own=sha(__file__); verify(args.plan,args.plan_sha); check_plan(read(args.plan))
 need(args.gpus==1 and type(args.gpus) is int and args.max_seconds==13800,2)
 verify(args.predeclaration,args.predeclaration_sha); need(args.predeclaration_sha==PREDECLARATION_SHA)
 subset(read(args.predeclaration),{"kind":"protected_ce_top10_colab_compat_predeclaration_v1","signed_by":"PM","delegated_by_sha256":AUTHORITY_SHA,
  "parent_predeclaration_sha256":PARENT_PREDECLARATION_SHA})
 setup_record=verify(args.setup_receipt,args.setup_receipt_sha); setup=read(args.setup_receipt)
 subset(setup,{"kind":"protected_ce_top10_colab_setup_v1","version":1,"predeclaration_sha256":PREDECLARATION_SHA,"source_sha256":own})
 clock=Clock(setup["elapsed_seconds"]); clock.check()
 for pair in (PAIR,CORE,PREPARER,COMPANION,LOSS): verify(ROOT/pair[0],pair[1])
 h=module(PAIR); c=h.load_core(); loss=module(LOSS); np=c.np; torch=c.torch; device=torch.device("cuda:0")
 import transformers
 runtime=check_runtime(str(torch.__version__),str(torch.version.cuda),str(transformers.__version__))
 need(args.prepared_sha==PREPARED_SHA and args.preparer_sha==PREPARER[1] and Path(args.preparer).resolve()==(ROOT/PREPARER[0]).resolve())
 pins={"protected_adapter":PROTECTED_ADAPTER_SHA,"protected_completion":PROTECTED_COMPLETION_SHA,"protected_dev_scores":PROTECTED_DEV_SCORES_SHA,
  "mined_fit":MINED_FIT_SHA,"mining_proof":MINING_PROOF_SHA,"plan":args.plan_sha}
 records={k:verify(getattr(args,k),pin) for k,pin in pins.items()}
 for k in pins: need(getattr(args,k+"_sha")==pins[k])
 records.update(source=record(__file__),setup_receipt=setup_record,predeclaration=record(args.predeclaration))
 parent=h.check_parent(c,read(args.protected_completion),read(args.mining_proof),records)
 parent_proofs=c.check_parent_proofs(args); need(parent_proofs==c.PARENT_PROOFS)
 records["parent_proofs"]={k:record(getattr(args,k)) for k in c.PARENT_PROOFS}
 prep=c.import_preparer(args.preparer,args.preparer_sha); data=prep.load_prepared(args.input_dir,args.prepared_sha,sections=("fit",))
 fit=data["fit"]; manifest=data["manifest"]; need(fit["gold"].shape==(16000,))
 records["prepared_manifest"]=verify(Path(args.input_dir)/prep.MANIFEST,PREPARED_SHA)
 records["warm_state"]=verify(args.warm_state,c.WARM_SHA); records["anchors"]=verify(args.anchors,c.ANCHORS_SHA)
 need(args.warm_sha==c.WARM_SHA and args.anchors_sha==c.ANCHORS_SHA and records["warm_state"]["size"]==c.WARM_SIZE and records["anchors"]["size"]==c.ANCHORS_SIZE)
 for key in ("warm_state","anchors","protected_adapter","protected_completion","protected_dev_scores","mined_fit","mining_proof","prepared_manifest"):
  need(setup["asset_records"][key]==records[key])
 raw=np.load(args.anchors,mmap_mode="r",allow_pickle=False); need(raw.shape==(50000,1024) and raw.dtype==np.float32)
 for i in range(0,50000,1024): need(np.isfinite(raw[i:i+1024]).all() and np.allclose(np.linalg.norm(raw[i:i+1024],axis=1),1,atol=.001),6)
 groups=c.anchor_groups(raw); need(len(np.unique(groups))==50000,6) # Literal targets; never collapse aliases.
 with np.load(args.mined_fit,allow_pickle=False) as z: need(set(z.files)=={"negatives"}); negative=z["negatives"].copy()
 need(negative.shape==(16000,32) and negative.dtype==np.int32 and ((negative>=0)&(negative<50000)).all()
  and all(len(set(r.tolist()))==32 for r in negative) and not (negative==fit["gold"][:,None]).any(),6)
 need(torch.cuda.is_available() and torch.cuda.device_count()==1 and "T4" in torch.cuda.get_device_name(0),5)
 torch.set_num_threads(4); torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
 torch.use_deterministic_algorithms(True); c.seed_all()
 model,prefix=c.load_warm(args,device); c.inject_lora(model)
 start=torch.load(args.protected_adapter,map_location="cpu",weights_only=True)
 need(type(start) is dict and len(start)==96 and all(torch.isfinite(v).all() for v in start.values()))
 c.load_adapter(model,start); need(h.same_adapter(c,c.adapter_state(model),start))
 need(len(c.parameters(model))==96 and sum(p.numel() for p in c.parameters(model))==786432)
 anchors=torch.as_tensor(np.asarray(raw),device=device).clone().detach(); del raw
 packed=c.pack_505(fit["input_ids"],fit["attention_mask"],prefix); origin=c.capture_rng()
 records["public_assets"]={n:verify(Path(args.public_dir)/n,digest) for n,digest in c.SMALL.items()}
 out=Path(args.run_dir); need(not out.exists(),4); out.mkdir(parents=True)
 identity={"version":1,"source_sha256":own,"core_sha256":CORE[1],"pair_helpers_sha256":PAIR[1],"preparer_sha256":PREPARER[1],
  "loss_source_sha256":LOSS[1],"plan_sha256":args.plan_sha,"predeclaration_sha256":PREDECLARATION_SHA,"protocol":CONFIG,
  "inputs":records,"parent_identity":parent,"prepared_manifest_sha256":args.prepared_sha,"prepared_files":manifest["files"],"prefix_ids":prefix,
  "runtime":runtime,"parent_predeclaration_sha256":PARENT_PREDECLARATION_SHA,"ancestor_source_sha256":ANCESTOR_SOURCE_SHA,
  "group_sha256":hashlib.sha256(groups.astype("<i4").tobytes()).hexdigest(),"unique_anchor_rows":50000,"anchors_frozen":True,
  "protected_terminal500_start":True,"internal_holdout_claim":False,"gpus":1,"external_setup_seconds":setup["elapsed_seconds"]}
 identity_sha=signature(identity); write(out/"identity.json",identity)
 startup_seconds=clock.elapsed()
 profile=profile_pair(c,h,loss,model,packed,fit,negative,anchors,device,clock,out)
 estimate=forecast(profile,setup["elapsed_seconds"],startup_seconds); clock.check(); admitted=estimate<=clock.remaining()
 profile_record=write(out/"profile.json",{"identity_sha256":identity_sha,"profile":profile,"estimated_seconds":estimate,"remaining_seconds":clock.remaining(),
  "external_setup_seconds":setup["elapsed_seconds"],"startup_seconds":startup_seconds,"admitted":admitted,"retained_updates":0,
  "dev_gold_read":False,"candidate_dev_scores_created":False})
 emit(stage=1,admitted=int(admitted),estimated_seconds=estimate,remaining_seconds=clock.remaining()); need(admitted,4)
 # Cold parent replay BEFORE either retained objective update, DEV gold never decoded.
 devfile=Path(args.input_dir)/"dev.npz"; r=manifest["files"]["dev.npz"]; prep.verify(devfile,r["sha256"],r["size"])
 with np.load(devfile,allow_pickle=False) as z: content=z["input_ids"].copy(); attention=z["attention_mask"].copy()
 need(content.shape==attention.shape==(2000,5,192) and content.dtype==np.int32 and attention.dtype==np.uint8)
 devpacked=c.pack_505(content,attention,prefix); need(args.dev_pool_sha==NATIVE_DEV_POOL_SHA); verify(args.dev_pool,NATIVE_DEV_POOL_SHA)
 with np.load(args.dev_pool,allow_pickle=False) as z: pool=z["pool"].copy(); qids=z["query_ids"].astype(str)
 need(pool.shape==(2000,600) and pool.dtype==np.int32 and ((pool>=-1)&(pool<50000)).all() and ((pool>=0).sum(1)>=10).all())
 need(all(len(set(row[row>=0].tolist()))==int((row>=0).sum()) for row in pool))
 need(qids.shape==(2000,) and len(set(qids.tolist()))==2000 and c.signature(qids.tolist())==manifest["legacy_alignment"]["dev_order_sha256"])
 c.load_adapter(model,start); q=encode(c,model,devpacked,np.arange(2000),device,clock); parent_scores=h.score_pool(c,q,anchors,pool,clock)
 with np.load(args.protected_dev_scores,allow_pickle=False) as z:
  need(set(z.files)=={"pool","scores","query_embeddings","checkpoint_sha256","model_sha256","scoring_config_json"})
  need(np.array_equal(z["pool"],pool) and str(z["checkpoint_sha256"])==PROTECTED_ADAPTER_SHA)
  old_cfg={**parent,"adapter_sha256":PROTECTED_ADAPTER_SHA,"model_sha256":c.signature({"warm":c.WARM_SHA,"adapter":PROTECTED_ADAPTER_SHA,"config":c.CONFIG}),
   "applied_updates":500,"terminal_only":True,"selection_biased_dev":True,"parent_dev_selected":True,"anonymous_rows":True}
  need(str(z["scoring_config_json"])==json.dumps(old_cfg,sort_keys=True) and str(z["model_sha256"])==old_cfg["model_sha256"])
  maximum=h.dev_parity(c,parent_scores,z["scores"],pool)
 parity=write(out/"parent_dev_parity.json",{"identity_sha256":identity_sha,"rows":2000,"max_abs_score":maximum,"tolerance":.0001,
  "all_rows_verified":True,"before_retained_fit":True,"retained_updates":0,"protected_dev_scores":records["protected_dev_scores"],"dev_gold_read":False})
 emit(stage=2,parent_parity_passed=1,rows=2000,max_abs_score=maximum)
 stats={}; adapters={}; terminals={}
 for arm in ("ce","smooth"):
  c.load_adapter(model,start); c.restore_rng(origin); need(h.same_adapter(c,c.adapter_state(model),start))
  stats[arm]=train(c,h,loss,model,packed,fit,negative,anchors,arm,device,clock); adapters[arm]=c.adapter_state(model)
  need(c.frozen_hash(model)==profile["frozen_parameter_sha256"])
  c.atomic_torch(out/(arm+"_adapter_terminal.pt"),adapters[arm]); terminals[arm]=record(out/(arm+"_adapter_terminal.pt"))
 need(stats["ce"]["batch_sequence_sha256"]==stats["smooth"]["batch_sequence_sha256"])
 frozen=write(out/"models_frozen.json",{"kind":"protected_ce_top10_colab_compat_models_frozen_v1","identity_sha256":identity_sha,"source_sha256":own,"models":terminals,
  "stats":stats,"parent_dev_parity":parity,"candidate_dev_scores_created":False,"dev_gold_read":False,"protected_adapter":records["protected_adapter"]})
 for arm in ("ce","smooth"):
  clock.check(); c.load_adapter(model,adapters[arm]); q=encode(c,model,devpacked,np.arange(2000),device,clock)
  scores=h.score_pool(c,q,anchors,pool,clock); cfg=scoring_config(own,args,arm,terminals[arm]["sha256"],c); model_sha=signature(cfg)
  file=out/(arm+"_dev_scores.npz")
  c.atomic_npz(file,pool=pool,scores=scores.astype(np.float32),query_ids=qids,checkpoint_sha256=np.array(terminals[arm]["sha256"]),
   model_sha256=np.array(model_sha),scoring_config_json=np.array(canonical(cfg).decode()),data_hashes_json=np.array(canonical(prep.DATA_SHA).decode()))
  write(out/(arm+"_dev_receipt.json"),{"kind":"protected_ce_top10_colab_compat_dev_export_v1","version":1,"arm":arm,"source_sha256":own,"identity_sha256":identity_sha,
   "file":record(file),"checkpoint_sha256":terminals[arm]["sha256"],"model_sha256":model_sha,"scoring_config_sha256":model_sha,"models_frozen":frozen,
   "parent_dev_parity":parity,"rows":2000,"pool_width":600,"dev_gold_read":False,"metrics_computed":False,"selection_biased_dev":True,
   "internal_holdout_claim":False,"test_used":False,"complete":True})
 for key in pins: need(record(getattr(args,key))==records[key])
 for key in ("warm_state","anchors"): need(record(getattr(args,key))==records[key])
 for key,r in records["parent_proofs"].items(): need(record(getattr(args,key))==r)
 for n,r in records["public_assets"].items(): need(record(Path(args.public_dir)/n)==r)
 need(record(args.setup_receipt)==setup_record and sha(__file__)==own); verify(args.predeclaration,PREDECLARATION_SHA)
 for pair in (PAIR,CORE,PREPARER,COMPANION,LOSS): verify(ROOT/pair[0],pair[1])
 prep.verify(Path(args.input_dir)/prep.MANIFEST,PREPARED_SHA)
 for n,r in manifest["files"].items(): prep.verify(Path(args.input_dir)/n,r["sha256"],r["size"])
 clock.check()
 write(out/"completion.json",{"kind":"protected_ce_top10_colab_compat_complete_v1","version":1,"complete":True,"source_sha256":own,"plan_sha256":args.plan_sha,
  "predeclaration_sha256":PREDECLARATION_SHA,"identity":identity,"stats":stats,"models_frozen":frozen,"parent_dev_parity":parity,"profile":profile_record,
  "matched_query_draw_trace":True,"both_terminals_before_candidate_dev_scores":True,"parent_parity_before_retained_fit":True,"equal_compute_claim":False,
  "recipe_export":{k:CONFIG[k] for k in ("recipe","slot_index","large_weight","rrf_offset","sum_dtype","lambda_tree_used","candidate_order","strict_promotion_over")},
  "dev_gold_read":False,"dev_metrics_computed":False,"dev_checkpoint_selection":False,"internal_holdout_claim":False,"validation_selection_biased":True,
  "fixed_fusion_computed":False,"test_used":False,"audit_used":False,"automatic_test":False,"automatic_public_submission":False,
  "files":{p.name:record(p) for p in out.iterdir() if p.is_file()},"elapsed_seconds":clock.elapsed(),"external_setup_seconds":setup["elapsed_seconds"]})
 emit(stage=4,complete=1,rows=2000,elapsed=clock.elapsed())

def self_test():
 h=module(PAIR); c=h.load_core(); loss=module(LOSS); torch=c.torch; np=c.np; torch.set_num_threads(1); c.seed_all(); checks=0
 def ok(v):
  nonlocal checks
  need(v,99); checks+=1
 def bad(fn):
  nonlocal checks
  try: fn()
  except Exception: checks+=1; return
  need(False,99)
 ok(check_runtime("2.11.0+cu130","13.0","4.57.3")==REQUIRED_RUNTIME)
 bad(lambda:check_runtime("2.14.1+cu130","13.0","4.57.3"))
 bad(lambda:check_runtime("2.11.0+cu130","12.8","4.57.3"))
 bad(lambda:check_runtime("2.11.0+cu130","13.0","4.58.0"))
 ok(CONFIG["eval_batch"]==4 and CONFIG["micro"]==4 and CONFIG["batch"]==32 and CONFIG["required_runtime"]==REQUIRED_RUNTIME)
 class Tiny(torch.nn.Module):
  def __init__(self):
   super().__init__(); self.embedding=torch.nn.Embedding(32,8); self.embedding.requires_grad_(False)
   self.layer=c.LoRALinear(torch.nn.Linear(8,8)); self.layer.base.requires_grad_(False); self.drop=torch.nn.Dropout(.2)
  def forward(self,input_ids,attention_mask):
   from types import SimpleNamespace
   return SimpleNamespace(last_hidden_state=self.layer(self.drop(self.embedding(input_ids))))
 net=Tiny().train(); anchors=torch.nn.functional.normalize(torch.randn(17,8),dim=-1).detach()
 packed={"ids":np.tile(np.arange(1,7,dtype=np.int32),(128,1)),"mask":np.ones((128,6),np.uint8)}
 seen=[]
 class RecordingTiny(Tiny):
  def forward(self,input_ids,attention_mask):
   seen.append(len(input_ids)); return super().forward(input_ids,attention_mask)
 before_batch_test=c.capture_rng(); recorded=RecordingTiny()
 encoded=encode(c,recorded,packed,np.arange(9),torch.device("cpu"),Clock(),production=False)
 c.restore_rng(before_batch_test)
 ok(tuple(encoded.shape)==(9,8) and seen==[4,4,1])
 rows=np.arange(4); gold=rows; batches=c.batches_for(packed,rows,torch.device("cpu"),2)
 for arm in ("ce","smooth"):
  net.zero_grad(set_to_none=True); origin=c.capture_rng(); frozen=c.frozen_hash(net)
  q=torch.cat([c.encode_pool(net,b) for b in batches]); value=objective(c,loss,q,anchors,gold,arm); value.backward()
  reference={n:p.grad.clone() for n,p in net.named_parameters() if p.requires_grad}; after=c.capture_rng()
  net.zero_grad(set_to_none=True); c.restore_rng(origin)
  actual=gradcache(c,loss,net,batches,anchors,gold,torch.amp.GradScaler("cuda",enabled=False),arm,Clock(),"fp32")
  ok(max(float((p.grad-reference[n]).abs().max()) for n,p in net.named_parameters() if p.requires_grad)<3e-6)
  ok(abs(actual["loss"]-float(value.detach()))<1e-6 and actual["replay_max_abs"]==0)
  ok(h.same_rng(c,c.capture_rng(),after) and c.frozen_hash(net)==frozen and anchors.grad is None)
  ok(all(p.grad is None for p in net.parameters() if not p.requires_grad))
 q=torch.nn.functional.normalize(torch.randn(4,8),dim=-1).requires_grad_(); expected=torch.nn.functional.cross_entropy(q@anchors.T/.03,torch.as_tensor(gold))
 ok(torch.allclose(objective(c,loss,q,anchors,gold,"ce"),expected,atol=2e-6))
 for arm in ("ce","smooth"):
  parameters=CONFIG[arm]; ok(parameters["k"]*parameters["tau"]==1.)
  v=loss.smooth_set_topk_loss(q@anchors.T/.03,torch.as_tensor(gold),**parameters)
  ok(torch.allclose(objective(c,loss,q,anchors,gold,arm),v/parameters["tau"]))
 rng=c.capture_rng(); fit={"gold":np.arange(128,dtype=np.int32)}; negatives=np.tile(np.arange(128,160,dtype=np.int32),(128,1)); traces=[]
 for _ in range(2):
  c.restore_rng(rng); sampler=h.Sampler(c,fit,negatives); digest=hashlib.sha256()
  for _ in range(3):
   r,d=sampler.next(); digest.update(r.astype("<i8").tobytes()); digest.update(d.astype("<i8").tobytes())
  traces.append(digest.hexdigest())
 ok(traces[0]==traces[1])
 profile={"ce_seconds":[100.,2.,3.],"smooth_seconds":[200.,4.,5.],"dev_seconds_per_row":[1.]*6,"checkpoint_seconds":2.}
 ok(forecast(profile,10.,20.)==1.5*(100+249*3+200+249*5+6000+12+10+60)+900)
 bad(lambda:forecast({**profile,"ce_seconds":[float("nan"),2.,3.]},10.,20.)); bad(lambda:Clock(571.))
 a=np.array([[.1,.2,-np.inf]],np.float32); pool=np.array([[0,1,-1]],np.int32)
 ok(h.dev_parity(c,a,a.copy(),pool)==0); wrong=a.copy(); wrong[0,0]+=.001; bad(lambda:h.dev_parity(c,wrong,a,pool))
 emit(self_test=1,checks=checks,actual_data=0,assets=0,gpu=0,api_calls=0,network=0)

def main(argv=None):
 class Parser(argparse.ArgumentParser):
  def error(self,message): raise Error(2)
 try:
  p=Parser(); sub=p.add_subparsers(dest="command",required=True); sub.add_parser("self-test")
  cp=sub.add_parser("check-plan"); cp.add_argument("--plan",required=True); cp.add_argument("--plan-sha",required=True)
  r=sub.add_parser("run")
  for key in ("input-dir","prepared-sha","preparer","preparer-sha","warm-state","warm-sha","anchors","anchors-sha","public-dir","dev-pool","dev-pool-sha",
   "parent-manifest","parent-selection","anchor-derivation","protected-adapter","protected-adapter-sha","protected-completion","protected-completion-sha",
   "protected-dev-scores","protected-dev-scores-sha","mined-fit","mined-fit-sha","plan","plan-sha","run-dir","predeclaration","predeclaration-sha","setup-receipt","setup-receipt-sha"):
   r.add_argument("--"+key,required=True)
  r.add_argument("--mining-proof","--mined-proof",dest="mining_proof",required=True); r.add_argument("--mining-proof-sha","--mined-proof-sha",dest="mining_proof_sha",required=True)
  r.add_argument("--max-seconds",type=float,default=13800.); r.add_argument("--gpus",type=int,choices=(1,),default=1)
  a=p.parse_args(argv)
  if a.command=="check-plan": verify(a.plan,a.plan_sha); check_plan(read(a.plan)); emit(plan_valid=1)
  elif a.command=="self-test": self_test()
  else: run(a)
  return 0
 except Exception as e:
  code=5 if type(e).__name__=="OutOfMemoryError" else getattr(e,"code",8); code=code if type(code) is int and 1<=code<=99 else 8
  emit(error_code=code); return code
if __name__=="__main__": raise SystemExit(main())
