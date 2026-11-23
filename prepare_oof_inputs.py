"""Private, UNSIGNED OOF input draft. Metadata/hashes only; never fits or scores.

NPZ access is restricted to four named scalar strings. Corrupt/forbidden numeric
members are never opened. No calibrator,producer,model,API or network import.
"""
from __future__ import annotations
import argparse, hashlib, io, json, math, os, re, sys, tempfile, zipfile
from pathlib import Path
import numpy as np
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
CODE_SHA="62a002f6279d7645f869ceacdd9c1468000d872d43325d2455ed219ba11a30a8"
PLAN_SHA="b15d1158482773fcf0a34f594f60b44723a2457afec2c792d0ab3008958267ff"
ORIGIN_SHA="d5faef1b220d18a9113dd5a16913eaea9e88589a06dd0a5f3187307bce959695"
ORIGIN_FP="81e41f892b6a9d40e3ca0a57e5976ea49aaa01677c97d8a33f7d91384d4b25d4"
BIAS="global_dev_selected_components;original_dev_repurposed_for_meta_training;NOT_UNBIASED"
BASE_COLLECTION_SHA="521af1d9de9c50a6282c61d1e08e6f3bc2697101d1bc44425caaf1327d97b315"
CONT_PACK_SHA="4936b0766bc57327fffa1ee1ddd44798702f8d08a275dd7a4c4df30943afeb5c"
CONT_RECEIPT_SHA="6891f27bf3008e882cf904ad14d78209917df28fc17774f2063bdcd95abd55a3"
LARGE_SOURCE_SHA="6fa8aa5879a98213f6003f10149034a880fdfde305ba5e9351399f86d930d50f"
LARGE_PLAN_SHA="e6a23ba449b1430f090e0f34489853e83726777b34e0da6a28f52219b661474d"
LARGE_STOP_MANIFEST_SHA="5ea46df370a78a27661a5802c11365728395c12bd135b99a64ccaa6464975b4f"
SCALARS=("scoring_config_json","data_hashes_json","model_sha256","checkpoint_sha256")
NPZ_KEYS=set(SCALARS)|{"pool","scores","query_ids"}
REFS={"main":"pure30101/data304-private-e5-dual-20261123/3","query_full":"pure30101/data304-query-full-20261123/2",
    "e5_large":"pure30101/data304-large-query-20261123/2","continue":"pure30101/data304-dual-continue-20261123/3",
    "base_ce":"pure30101/data304-bge-rerank-20261123/2","large_ce":"pure30101/data304-bge-large12-rerank-20261123/2"}
KINDS={"main":"e5_dual_gradcache","query_full":"e5_query_full_gradcache","e5_large":"e5_large_query_full_gradcache",
    "continue":"e5_dual_continue_gradcache"}
LAYOUT={
 "main":("collected/e5_dual","gpu_e5_dual.py","GPU_E5_DUAL_PLAN.json","collection_receipt.json"),
 "query_full":("query_completed/e5_query_full","gpu_e5_query_full.py","GPU_E5_QUERY_FULL_PLAN.json","collection_receipt.json"),
 "e5_large":("collected/e5_large_query","gpu_e5_large_query.py","GPU_E5_LARGE_QUERY_PLAN.json","collection_receipt.json"),
 "continue":("collected/e5_dual_continue","gpu_e5_dual_continue.py","GPU_E5_DUAL_CONTINUE_PLAN.json","collection_with_consumer_files_receipt.json"),
 "base_ce":("collected/bge_rerank_v2","gpu_ce_bge_rank.py","GPU_CE_BGE_PLAN.json","collection_receipt.json")}


class Error(Exception):
    def __init__(self,code=7): self.code=code
def need(value,code=7):
    if not value: raise Error(code)
def emit(**value): print(json.dumps(value,sort_keys=True,allow_nan=False),flush=True)
def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(4<<20),b""): h.update(chunk)
    return h.hexdigest()
def signature(value): return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()
def read(path): return json.loads(Path(path).read_bytes())
def valid_sha(value): return type(value) is str and re.fullmatch("[a-f0-9]{64}",value) is not None
def ref(value):
    if value.get("kernel") is None:return None
    if len(value["kernel"].split("/"))==3:return value["kernel"]
    need(type(value.get("kernel_version")) is int and value["kernel_version"]>0)
    return value["kernel"]+"/"+str(value["kernel_version"])
def write(path,value):
    path=Path(path);need(not path.exists(),4);path.parent.mkdir(parents=True,exist_ok=True)
    raw=value if type(value) is bytes else (json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
    with path.open("xb") as f:f.write(raw);f.flush();os.fsync(f.fileno())

class Ledger:
    def __init__(self):self.records={}
    def record(self,path):
        path=Path(path);need(path.is_file() and not path.is_symlink(),3);path=path.resolve()
        before=path.stat();digest=sha(path);after=path.stat()
        need((before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns))
        rec={"path":str(path),"size":after.st_size,"sha256":digest}
        need(str(path) not in self.records or self.records[str(path)]==rec);self.records[str(path)]=rec
        return dict(rec)
    def expected(self,path,value):
        rec=self.record(path);need(rec["sha256"]==value["sha256"] and rec["size"]==value["size"]);return rec
    def unchanged(self):
        for old in list(self.records.values()):need(self.record(old["path"])==old)

def scalar_metadata(path,loader=np.load):
    """The ONLY NPZ dereferences anywhere in production are these four scalars."""
    value={}
    with loader(path,allow_pickle=False) as z:
        need(set(z.files)==NPZ_KEYS)
        for name in SCALARS:
            scalar=z[name];need(scalar.shape==() and scalar.dtype.kind in "US")
            text=scalar.item();text=text.decode("utf-8") if type(text) is bytes else text
            need(type(text) is str);value[name]=text
    cfg=json.loads(value["scoring_config_json"]);hashes=json.loads(value["data_hashes_json"])
    need(type(cfg) is dict and type(hashes) is dict and valid_sha(value["model_sha256"])
        and value["model_sha256"]==value["checkpoint_sha256"])
    need(value["scoring_config_json"]==json.dumps(cfg,sort_keys=True))
    return {"config":cfg,"data_hashes":hashes,"checkpoint":value["checkpoint_sha256"],
        "config_bytes":value["scoring_config_json"].encode()}

def candidate(name,disposition,files,origin,checkpoint=None,model=None,quality=1):
    value={"version":1,"kind":"candidate_calibration_source_v1","signed_by":"UNSIGNED_DRAFT",
        "status":"candidate/root_review_pending","root_review_pending":True,"selection_bias":BIAS,
        "producer":name,"disposition":disposition,"files":files,"origin_prepared_sha256":ORIGIN_SHA,
        "data_hashes":origin["split_proof"]["data_hashes"],"producer_protocol_verified":False,"source_closure_verified":False,
        "audit_used":False,"test_labels_used":False,"features_use_labels":False,
        "source_code_sha256":files["source_code"]["sha256"],"plan_sha256":files["source_plan"]["sha256"],
        "kernel":REFS[name],"completed":disposition!="prequality_resource_rejected",
        "before_quality":disposition=="prequality_resource_rejected","quality_evaluations":quality,
        "root_must_verify_no_audit_or_test_labels":True}
    if checkpoint is not None:value["checkpoint_sha256"]=checkpoint
    if model is not None:value["model"]=model
    return value

def source_closure(project,mapping,files,ledger,prefix):
    for i,(name,digest) in enumerate(sorted(mapping.items())):
        path=Path(name);need(path.name==name and path.suffix in (".py",".json") and valid_sha(digest))
        rec=ledger.record(project/path);need(rec["sha256"]==digest)
        files[prefix+str(i).zfill(3)]=rec

def binding_closure(project,binding,files,ledger):
    b=read(binding)
    if type(b.get("wrapper_path")) is str:
        p=(project/b["wrapper_path"]).resolve();need(p.is_relative_to(project))
        rec=ledger.record(p);need(rec["sha256"]==b["wrapper_sha256"]);files["wrapper_source"]=rec
        if (p.parent/"kernel-metadata.json").is_file():files["kernel_metadata"]=ledger.record(p.parent/"kernel-metadata.json")
    return b

def completed_producer(project,output,name,origin,ledger):
    receipts=project/"output/kaggle_20261123";relative,code,plan,receipt_name=LAYOUT[name];root=receipts/relative
    completion=root/("completion.json" if name=="base_ce" else receipt_name)
    binding=receipts/({"continue":"dual_continue_launch_binding.json","base_ce":"bge_launch_binding.json"}.get(name,"")) if name in ("continue","base_ce") else completion
    files={k:ledger.record(p) for k,p in {"binding":binding,"source_code":project/code,"source_plan":project/plan,
        "selection":root/"selection.json","identity":root/"identity.json","completion":completion,
        "collection_receipt":root/receipt_name}.items()}
    coll=read(root/receipt_name);selected=read(root/"selection.json");identity=read(root/"identity.json")
    need(ref(read(binding))==REFS[name] and coll["kernel"]==REFS[name] and coll["remote_status"]=="COMPLETE"
        and selected["identity"]==identity and selected["audit_used"] is False
        and identity["code_sha256"]==files["source_code"]["sha256"] and identity["plan_sha256"]==files["source_plan"]["sha256"])
    # Verify every collected JSON proof,never raw best arrays,weights,negative
    # arrays,warm-fit data or original corpus. Score files handled separately.
    for i,(filename,item) in enumerate(sorted(coll["files"].items())):
        if filename.endswith(".json"):
            path=root/filename;need(path.resolve().is_relative_to(root.resolve()))
            files["collection_json_"+str(i).zfill(3)]=ledger.expected(path,item)
    binding_closure(project,binding,files,ledger)
    if name=="continue":
        parent=read(root/"parent_receipt.json")
        if type(parent.get("source_hashes")) is dict:source_closure(project,parent["source_hashes"],files,ledger,"parent_source_")
        files["parent_main_collection"]=ledger.record(receipts/"collected/e5_dual/collection_receipt.json")
        files["core_source"]=ledger.record(project/"gpu_e5_dual.py")
        files["parity_policy"]=ledger.record(project/"GPU_E5_DUAL_PARITY_AMENDMENT.json")
    elif name in KINDS:
        files["parity_policy"]=ledger.record(project/"GPU_E5_DUAL_PARITY_AMENDMENT.json")
    # Dense histories can include a baseline entry without an epoch key. Count
    # recorded quality entries; do not invent epochs or recompute any metric.
    cfg=None;disposition="accepted";quality=len(selected["history"]);need(quality>0)
    if name=="base_ce":
        need(files["collection_receipt"]["sha256"]==BASE_COLLECTION_SHA and coll["accepted"] is False and selected["accepted"] is False)
        c=read(completion);need(c["identity"]==identity and c["selection_sha256"]==files["selection"]["sha256"] and c["accepted"] is False)
        need(selected["attempted"]==250 and selected["applied"]+selected["skipped"]==250 and len(selected["history"])==8)
        files["independent_completed_review"]=ledger.record(project/"PM_BGE_BASE_COMPLETED_REVIEW.txt")
        for key,filename in (("delivery_recipe","recipe.json"),("delivery_receipt","pm_receipt.json"),("delivery_attempt","attempt.json")):
            path=project/"gpu_runs/bge_delivery_kaggle_v2"/filename
            if path.is_file():files[key]=ledger.record(path)
        disposition="completed_negative"
    else:
        need(coll["accepted"] is True and selected["accepted"] is True)
        meta=[]
        for split in ("dev","test"):
            path=root/(split+"_pool_scores.npz");files[split]=ledger.expected(path,coll["files"][path.name]);meta.append(scalar_metadata(path))
        need(meta[0]==meta[1] and meta[0]["data_hashes"]==origin["split_proof"]["data_hashes"])
        cfg=meta[0]["config"]
        need(cfg["kind"]==KINDS[name] and cfg["code_sha256"]==files["source_code"]["sha256"]
            and cfg["plan_sha256"]==files["source_plan"]["sha256"] and cfg["similarity"]=="cosine"
            and cfg["selected_checkpoint_sha256"]==meta[0]["checkpoint"]==selected["checkpoint_sha256"]
            and cfg["selection_receipt_sha256"]==files["selection"]["sha256"] and cfg["selected_epoch"]==selected["selected_epoch"])
        snapshot=output/(name+".cfg");write(snapshot,meta[0]["config_bytes"]);files["scoring_config_snapshot"]=ledger.record(snapshot)
    verification=candidate(name,disposition,files,origin,selected["checkpoint_sha256"],cfg["model"] if cfg else None,quality)
    path=output/"verification_candidates"/(name+".json");write(path,verification)
    return {"disposition":disposition,"verification":ledger.record(path),"files":files,"scoring_config":cfg}

def continuation_candidate(project,output,origin,ledger):
    root=project/"output/kaggle_20261123/meta_constituents";run=project/"gpu_runs/continue_e5_kaggle_v1"
    receipt=ledger.record(root/"cont_fused_dev_receipt.json");need(receipt["sha256"]==CONT_RECEIPT_SHA)
    proof=read(receipt["path"]);pack=ledger.record(root/"cont_fused_dev.npz") # OPAQUE ONLY;no scalar/array read
    need(pack["sha256"]==CONT_PACK_SHA and pack["size"]==6984391 and {k:pack[k] for k in ("size","sha256")}==proof["pack"])
    files={"dev":pack,"pack_receipt":receipt,**{k:ledger.record(run/n) for k,n in
        (("recipe","recipe.json"),("pm_receipt","pm_receipt.json"),("dev_receipt","dev_receipt.json"))}}
    for k in ("recipe","pm_receipt","dev_receipt"):need(files[k]["sha256"]==proof[k+"_sha256"])
    source_closure(project,proof["source_hashes"],files,ledger,"closure_")
    recipe=read(files["recipe"]["path"]);pm=read(files["pm_receipt"]["path"]);dev=read(files["dev_receipt"]["path"])
    body=dict(recipe);fingerprint=body.pop("fingerprint")
    need(signature(body)==fingerprint==pm["recipe_fingerprint"]==dev["recipe_fingerprint"]==proof["recipe_fingerprint"]
        and recipe["dev_recall_at_10"]==pm["dev_recall_at_10"]==proof["dev_recall_at_10"] and proof["new_grid_executed"] is False)
    v={"version":1,"kind":"candidate_oof_incumbent_v1","signed_by":"UNSIGNED_DRAFT","status":"candidate/root_review_pending",
        "root_review_pending":True,"producer":"continue_fusion","selection_bias":BIAS,"producer_protocol_verified":False,
        "origin_prepared_sha256":ORIGIN_SHA,"data_hashes":origin["split_proof"]["data_hashes"],"files":files,
        "audit_used":False,"test_tuning":False,"dev_r10":recipe["dev_recall_at_10"],"numeric_recall_recomputed":False}
    path=output/"verification_candidates/continue_incumbent.json";write(path,v)
    return {"verification":ledger.record(path),"files":files}

def large_candidate(project,output,origin,ledger):
    base=project/"output/kaggle_20261123";binding=base/"bge_large12_launch_binding.json"
    files={"binding":ledger.record(binding),"source_code":ledger.record(project/"gpu_ce_bge_large_12h.py"),
        "source_plan":ledger.record(project/"GPU_CE_BGE_LARGE_12H_PLAN.json")}
    need(files["source_code"]["sha256"]==LARGE_SOURCE_SHA and files["source_plan"]["sha256"]==LARGE_PLAN_SHA
        and ref(read(binding))==REFS["large_ce"])
    root=base/"bge_large12_v2_prequality_stop";review=project/"PM_LARGE12_BUDGET_STOP_REVIEW.txt"
    needed=[root/"bge_large_bootstrap_receipt.json",root/"bge_large_bootstrap_error.json",root/"collection_manifest.json",review,
        *[root/"bge_large_run"/n for n in ("identity.json","benchmark.json","budget_estimate.json","reset_receipt.json","progress.json","runtime_budget.json")]]
    if not all(p.is_file() for p in needed):return None,{"files":files,"outcome":"reported_prequality_budget_stop_proof_pending","root_review_pending":True}
    need(re.search(r"VERDICT:\s*CONCLUSIVE designed pre-quality resource rejection",review.read_text(encoding="utf-8")) is not None)
    manifest_record=ledger.record(root/"collection_manifest.json");need(manifest_record["sha256"]==LARGE_STOP_MANIFEST_SHA)
    collected=read(manifest_record["path"]);counts=collected["listing_counts"]
    need(collected["kernel"]==REFS["large_ce"] and collected["remote_status"]=="ERROR" and collected["read_only"] is True
        and counts["wanted_present"]==8 and counts["wanted_absent"]==0 and counts["forbidden_present"]==0
        and counts["dev_test_score_cache_files"]==0 and counts["pt_files"]==0)
    files["independent_collection_manifest"]=manifest_record
    for i,(relative,item) in enumerate(sorted(collected["files"].items())):
        path=(root/relative).resolve();need(path.is_relative_to(root.resolve()) and path.suffix==".json")
        files["collected_diagnostic_"+str(i).zfill(2)]=ledger.expected(path,item)
    for i,p in enumerate(needed):files["prequality_proof_"+str(i).zfill(2)]=ledger.record(p)
    identity=read(root/"bge_large_run/identity.json");profile=read(root/"bge_large_run/benchmark.json")
    budget=read(root/"bge_large_run/budget_estimate.json");reset=read(root/"bge_large_run/reset_receipt.json")
    error=read(root/"bge_large_bootstrap_error.json");boot=read(root/"bge_large_bootstrap_receipt.json")
    need(identity["code_sha256"]==LARGE_SOURCE_SHA and identity["plan_sha256"]==LARGE_PLAN_SHA
        and identity["base_prepared_sha256"]==ORIGIN_SHA and identity["max_seconds"]==42600
        and budget["accepted"] is False and budget["estimated_seconds"]>budget["remaining_seconds"]
        and budget["inference_pairs"]==2385800 and budget["reserve_seconds"]==3600
        and profile["quality_metrics_computed"] is False and profile["full_checkpoint_restore_passed"] is True
        and profile["post_adam_inference"] is True and profile["inference_microbatch"]==32
        and reset["benchmark_discarded"] is True and reset["resume_restored"] is False
        and error["stage"]==5 and error["exception_type"]=="FileNotFoundError"
        and boot["child_seconds"]==42600 and boot["outer_seconds"]==43200)
    need(not any((root/"bge_large_run"/n).exists() for n in ("selection.json","completion.json","dev_scores.npz","test_scores.npz","dev_export.json","test_export.json")))
    binding_closure(project,binding,files,ledger)
    formal={"version":1,"kind":"candidate_prequality_rejection_v1","signed_by":"UNSIGNED_DRAFT","root_review_pending":True,
        "producer":"large_ce","before_quality":True,"quality_evaluations":0,"reason_kind":"budget",
        "origin_prepared_sha256":ORIGIN_SHA,"source_code_sha256":LARGE_SOURCE_SHA,"plan_sha256":LARGE_PLAN_SHA,
        "files":dict(files),"no_exports_observed_locally":True,"remote_no_exports_requires_root_review":True}
    path=output/"formal_rejection_candidate.json";write(path,formal);files["formal_rejection"]=ledger.record(path)
    v=candidate("large_ce","prequality_resource_rejected",files,origin,quality=0)
    v.update(launch_binding_sha256=files["binding"]["sha256"],scientific_protocol_unchanged=False,
        scientific_source_parent_sha256="1bf6deb0d066aff577608e83c6fdbab6da1bd823e3d940be74be6cc223b17a6e",
        scientific_plan_parent_sha256="8e4fb9157e1dfa483a6156e8504a3223520ddec70e882363dc9d35672f3a012a",
        operational_limits={"model_cap_seconds":43200,"child_max_seconds":42600,"outer_max_seconds":43200})
    path=output/"verification_candidates/large_ce.json";write(path,v)
    return {"disposition":"prequality_resource_rejected","verification":ledger.record(path),"files":files,"scoring_config":None},None

def prepare(project,output):
    project=Path(project).resolve();output=Path(output).resolve();need(not output.exists(),4)
    need(output.is_relative_to(project/"output/kaggle_20261123/oof_preparation"),2)
    ledger=Ledger();code=ledger.record(project/"gpu_oof_calibration_v2.py");plan=ledger.record(project/"GPU_OOF_CALIBRATION_V2_PLAN.json")
    need(code["sha256"]==CODE_SHA and plan["sha256"]==PLAN_SHA)
    origin_record=ledger.record(project/"output/kaggle_20261123/bge_prepared_v2/prepared.json");need(origin_record["sha256"]==ORIGIN_SHA)
    origin=read(origin_record["path"]);body=dict(origin);fp=body.pop("fingerprint");need(fp==ORIGIN_FP==signature(body))
    output.mkdir(parents=True);write(output/"preparation_attempt.json",{"kind":"oof_metadata_draft_attempt_v1","root_review_pending":True,
        "pm_config_approved":False,"selection_bias":BIAS,"preparer_sha256":sha(Path(__file__)),"features_or_fits_executed":False})
    producers={n:completed_producer(project,output,n,origin,ledger) for n in LAYOUT}
    incumbent=continuation_candidate(project,output,origin,ledger)
    large,pending=large_candidate(project,output,origin,ledger)
    if large is not None:producers["large_ce"]=large
    if pending is not None:write(output/"pending_large_ce.json",{"kind":"pending_large_ce_metadata_v1","root_review_pending":True,**pending})
    approval={"version":1,"kind":"pm_oof_calibration_approval_v1","pm_config_approved":False,"code_sha256":CODE_SHA,"plan_sha256":PLAN_SHA,
        "origin_manifest":origin_record,"producers":producers,"continuation_incumbent":incumbent}
    write(output/"approval_candidate.json",approval)
    ledger.unchanged()
    write(output/"draft_manifest.json",{"version":1,"kind":"oof_inputs_draft_v1","status":"candidate/root_review_pending",
        "pm_config_approved":False,"selection_bias":BIAS,"calibrator_source":code,"calibrator_plan":plan,
        "preparer_sha256":sha(Path(__file__)),"producer_candidates":len(producers),"large_pending":pending is not None,
        "input_and_candidate_file_records":list(ledger.records.values()),"npz_scalar_keys_read":list(SCALARS),
        "numeric_arrays_read":False,"features_executed":False,"oof_or_fits_executed":False,"prediction_or_csv_executed":False,
        "root_actions_required":["verify every producer protocol/source closure/pool/order and exact configs","resolve Large proof/no-export evidence",
            "write NEW signed PM verifier and formal-rejection documents","rebuild FileRecords and approve only after review","authorize ONE fixed MetaV2 run separately"]})
    emit(draft_written=1,producer_candidates=len(producers),large_pending=int(pending is not None),configs_extracted=4,actual_fits=0)

def self_test():
    from unittest.mock import patch
    import ast
    checks=0
    def check(v):
        nonlocal checks
        need(v);checks+=1
    def fails(call):
        nonlocal checks
        try:call()
        except Error:checks+=1
        else:need(False)
    checkpoint="1"*64;cfg={"kind":"synthetic","model":"private synthetic metadata","nested":{"all_fields_retained":[1,2]},"extra":True}
    strings={"scoring_config_json":json.dumps(cfg,sort_keys=True),"data_hashes_json":json.dumps({"synthetic.json":"2"*64},sort_keys=True),
        "model_sha256":checkpoint,"checkpoint_sha256":checkpoint}
    def fixture(path,changes=None):
        values={k:np.array(v) for k,v in strings.items()};values.update(changes or {})
        with zipfile.ZipFile(path,"w") as z:
            for k,v in values.items():
                stream=io.BytesIO();np.save(stream,v,allow_pickle=False);z.writestr(k+".npy",stream.getvalue())
            # These deliberately INVALID NPY members make forbidden reads fail.
            # Successful metadata extraction therefore proves they stayed unopened.
            for k in ("pool","scores","query_ids"):z.writestr(k+".npy",b"FORBIDDEN_MEMBER_MUST_NOT_BE_DECODED")
    with tempfile.TemporaryDirectory(prefix="oof_metadata_only_synthetic_") as tmp:
        root=Path(tmp);path=root/"opaque_scores.npz";fixture(path)
        metadata=scalar_metadata(path)
        check(metadata["config"]==cfg and metadata["checkpoint"]==checkpoint)
        snapshot=root/"test.cfg";write(snapshot,metadata["config_bytes"])
        check(snapshot.read_bytes()==strings["scoring_config_json"].encode() and read(snapshot)==cfg)
        accessed=[]
        class Fake:
            files=list(NPZ_KEYS)
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def __getitem__(self,key):
                need(key in SCALARS);accessed.append(key);return np.array(strings[key])
        check(scalar_metadata(path,lambda *a,**kw:Fake())==metadata and accessed==list(SCALARS))
        for changes in ({"model_sha256":np.array("3"*64)}, {"scoring_config_json":np.array([strings["scoring_config_json"]])},
                        {"scoring_config_json":np.array(json.dumps(cfg,separators=(",",":")))},
                        {"checkpoint_sha256":np.array("not a hash")}):
            bad=root/"bad.npz";fixture(bad,changes);fails(lambda:scalar_metadata(bad))
        ledger=Ledger();record=ledger.record(path)
        check(set(record)=={"path","size","sha256"} and Path(record["path"]).is_absolute() and valid_sha(record["sha256"]))
        fails(lambda:ledger.expected(path,{"size":record["size"],"sha256":"0"*64}));ledger.unchanged();checks+=1
        origin={"split_proof":{"data_hashes":{"synthetic.json":"2"*64}}}
        files={"source_code":{"sha256":"3"*64},"source_plan":{"sha256":"4"*64}}
        v=candidate("main","accepted",files,origin,checkpoint,"synthetic")
        check(v["signed_by"]!="PM" and v["root_review_pending"] is True and v["producer_protocol_verified"] is False
            and v["source_closure_verified"] is False and v["kind"]!="pm_verified_calibration_source_v1")
        v=candidate("base_ce","completed_negative",files,origin,checkpoint,quality=2)
        check(v["completed"] is True and v["before_quality"] is False and v["quality_evaluations"]==2)
        v=candidate("large_ce","prequality_resource_rejected",files,origin,quality=0)
        check(v["completed"] is False and v["before_quality"] is True and v["quality_evaluations"]==0)
        check(ref({"kernel":"owner/slug/3"})=="owner/slug/3")
        check(ref({"kernel":"owner/slug","kernel_version":3})=="owner/slug/3")
        fails(lambda:ref({"kernel":"owner/slug","kernel_version":True}))
        # No calibrator/model/API imports and only scalar-key NPZ access.
        tree=ast.parse(Path(__file__).read_bytes());imports=[]
        for n in ast.walk(tree):
            if isinstance(n,ast.Import):imports.extend(a.name for a in n.names)
            if isinstance(n,ast.ImportFrom):imports.append(n.module or "")
        check(not any(x.startswith(("gpu_","torch","scipy","sklearn","kaggle","requests")) for x in imports))
        scalar_fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="scalar_metadata")
        reads=[n for n in ast.walk(scalar_fn) if isinstance(n,ast.Subscript) and isinstance(n.value,ast.Name) and n.value.id=="z"]
        check(len(reads)==1 and isinstance(reads[0].slice,ast.Name) and reads[0].slice.id=="name")
        for args in ([],["prepare","--bad"]):
            with patch(__name__+".prepare") as run,patch("sys.stdout",io.StringIO()):check(main(args)==2 and not run.called)
        fails(lambda:prepare(root,root/"outside"))
    emit(self_test_passed=1,checks=checks,provided_arrays_read=0,actual_fits=0,network_executed=0)

def main(argv=None):
    class Parser(argparse.ArgumentParser):
        def error(self,message):raise Error(2)
    try:
        p=Parser();sub=p.add_subparsers(dest="command",required=True,parser_class=Parser);sub.add_parser("self-test")
        a=sub.add_parser("prepare");a.add_argument("--project-dir",type=Path,default=ROOT)
        a.add_argument("--output-dir",type=Path,default=ROOT/"output/kaggle_20261123/oof_preparation")
        args=p.parse_args(argv)
        if args.command=="self-test":self_test()
        else:prepare(args.project_dir,args.output_dir)
        return 0
    except Exception as e:code=getattr(e,"code",1);emit(error_code=code);return code

if __name__=="__main__":sys.exit(main())
