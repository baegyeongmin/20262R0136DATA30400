"""Pack/restore PRIVATE cached-fusion replay assets; NOT full model recomputation.

    python prepare_nov20_replay.py pack-retrieval --data-dir D --asset-dir ASSETS
    # ONLY after the final pipeline has published its completed final receipt:
    python prepare_nov20_replay.py pack-scores --data-dir D --asset-dir ASSETS \
        --retrieval-manifest ASSETS/retrieval_assets.manifest.json
    python prepare_nov20_replay.py restore \
        --retrieval-manifest ASSETS/retrieval_assets.manifest.json \
        --score-manifest ASSETS/final_scores_models.manifest.json --artifact-root NEW_EXTERNAL
    python prepare_nov20_replay.py self-test

pack-retrieval verifies original word/category/pool loaders before packing complete
manifest-listed words3/category trees and ONLY the three parent600 pool files.
pack-scores verifies completed final/pipeline/mirror receipts; selected CE/LTR-or-NN/
frozen E5 score metadata; original model hashes; safe exact ranker archive member.
No raw JSON datasets/review text, credentials, .git, global old cache, fit features,
network, publishing, jobs, model updates or live source edits. Per-asset compressed
size must be STRICTLY below2,000,000,000 bytes. No files are silently pruned to fit.
Archives use deterministic gzip/tar headers, streaming SHA/size receipts, immutable
independent sidecars, original code/data/order/model identities and local git HEAD.
Hashes provide integrity, not publisher authentication: use trusted release hashes
when available. Artifact URLs are NOT published yet; Root publishes/authenticates
separately, possibly through a private GitHub release. No placeholder URL is real.

restore verifies BOTH complete archives and manifest signatures before writing a
NEW external tree, validates every member against the file allowlist/SHA/size, and
atomically publishes retrieval/ and scores/ together. No extraction into existing
inputs. Joblib/model files are private artifacts; do not load untrusted packages.
Stdout numeric JSON only. Exit2 config,3 missing/schema,4 overwrite,7 integrity,
9 asset-size limit,1 unexpected. Synthetic tests use only fabricated files.
"""
from __future__ import annotations
import argparse
import contextlib
import gzip
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile

sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
LIMIT=2_000_000_000
UNPACK_LIMIT=8*1024**3
DATA=("catalog.json","train_gold.json","test_queries.json")
ASSETS={"retrieval":"retrieval_assets","scores":"final_scores_models"}
WORDS={"best.pt","products.npy","dev_vectors.npy","dev_retrieval.npz","selection.json","alignment.npz",
       "environment.json","history.json","fit_manifest.json","test_vectors.npy","test_retrieval.npz","prediction_manifest.json",
       "cache/index.joblib","cache/initial.npy","cache/training_pool.npy","cache/verified_archive_fit.npz"}
CATEGORY={"manifest.json","environment.json","alignment.npz","classes.json","metrics.json","query_dev.npy","query_test.npy","products.npy"}
CATEGORY|={f"models/{v}_{s}" for v in ("query","product") for s in ("vectorizer.joblib","support.npz","dual.npy")}
POOL={"pool.json","pool_dev.npz","pool_test.npz"}
SCORES={f"{v}/{s}_scores.npz" for v in ("ce","e5","selected") for s in ("dev","test")}
SCORES|={"selected/selection.json","selected/prediction_receipt.json","fusion/recipe.json","fusion/dev_receipt.json",
         "fusion/prediction_receipt.json","final/receipt.json","models/ranker.txt","models/nn_best.pt","models/ce_epoch1_best.pt",
         "evidence/pipeline_state.json","evidence/pipeline_transfer.json","evidence/ce_mirror_manifest.json",
         "evidence/ce_mirror_state.json","evidence/ranker_manifest.json"}


class Failure(Exception):
    def __init__(self,code=7): self.code=int(code)


def need(value,code=7):
    if not value: raise Failure(code)


def emit(**v):
    need(all(type(x) in (int,float) for x in v.values()))
    print(json.dumps(v,sort_keys=True,allow_nan=False),flush=True)


def read(path):
    need(Path(path).is_file(),3)
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def signature(v): return hashlib.sha256(json.dumps(v,sort_keys=True).encode()).hexdigest()
def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(4<<20),b""): h.update(b)
    return h.hexdigest()


def clean(path):
    value=Path(os.path.abspath(Path(path).expanduser()))
    need(not any(p.is_symlink() or getattr(p,"is_junction",lambda:False)() for p in (value,*value.parents)))
    return value.resolve()


def relative(name):
    need(isinstance(name,str) and name and "\\" not in name and ":" not in name and "\x00" not in name)
    p=PurePosixPath(name)
    need(not p.is_absolute() and p.as_posix()==name and all(v not in (".","..","") and not v.startswith(".") for v in p.parts))
    need(not any(v.lower() in {"catalog.json","train_gold.json","test_queries.json","credentials","secrets"} for v in p.parts))
    return p


def allowed(kind,name):
    p=relative(name); first,*rest=p.parts; suffix="/".join(rest)
    if kind=="retrieval":
        need((first=="words3" and suffix in WORDS) or (first=="category" and suffix in CATEGORY)
             or (first=="parent600" and suffix in POOL))
    else: need(kind=="scores" and name in SCORES)


def file_record(path):
    path=clean(path); need(path.is_file() and stat.S_ISREG(path.stat().st_mode),3)
    a=path.stat(); digest=sha(path); b=path.stat()
    need((a.st_size,a.st_mtime_ns,a.st_ino)==(b.st_size,b.st_mtime_ns,b.st_ino))
    return {"sha256":digest,"size":b.st_size}


def verify_file(path,expected):
    need(isinstance(expected,dict) and type(expected.get("size")) is int and expected["size"]>=0
         and isinstance(expected.get("sha256"),str) and re.fullmatch(r"[a-f0-9]{64}",expected["sha256"]))
    need(file_record(path)=={k:expected[k] for k in ("sha256","size")})


def immutable_json(path,value):
    if path.exists(): need(read(path)==value,4); return
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+".tmp")
    tmp.write_text(json.dumps(value,sort_keys=True,indent=2,allow_nan=False),encoding="utf-8")
    os.replace(tmp,path)


def code_commit(override=None):
    if override is None:
        p=subprocess.run(["git","rev-parse","HEAD"],cwd=ROOT,capture_output=True,text=True,timeout=15)
        need(p.returncode==0,3); override=p.stdout.strip()
    need(re.fullmatch(r"[a-f0-9]{40}|[a-f0-9]{64}",override),2)
    return override


def tools():
    return {n:sha(ROOT/n) for n in ("prepare_nov20_replay.py","replay_nov20_fusion.py")}


def check_sources(maps):
    result={}
    for values in maps:
        for name,digest in values.items():
            need(Path(name).name==name and (name not in result or result[name]==digest))
            need(sha(ROOT/name)==digest); result[name]=digest
    return result


@contextlib.contextmanager
def category_paths():
    """Resolve native Windows manifest separators in this PRIVATE process only.

    Original manifest bytes/model identities and all frozen numerical code stay
    unchanged. Restore the original module binding even if a verifier fails.
    """
    import gpu_category as category
    previous=category.Path
    class Native(type(Path())):
        def __truediv__(self,child): return super().__truediv__(str(child).replace("\\","/"))
    category.Path=Native
    try: yield
    finally: category.Path=previous


def tree(root,permitted):
    root=clean(root); need(root.is_dir(),3); files={}
    for directory,dirs,names in os.walk(root,followlinks=False):
        for name in dirs:
            path=Path(directory)/name; need(not path.is_symlink() and not name.startswith("."))
            clean(path)
            need(path.relative_to(root).as_posix() in {"cache","output","models"})
        for name in names:
            path=Path(directory)/name; rel=path.relative_to(root).as_posix()
            need(rel in permitted and not path.is_symlink()); files[rel]=path
    return files


def verify_retrieval(words,category,pool,data):
    """Original read-only loaders + exact grf metadata/order checks; no fitting."""
    import argparse
    import numpy as np
    import gpu_words as gw
    import gpu_category as gc
    import gpu_postrank as gp
    import gpu_retrieval_fusion as grf
    ns=argparse.Namespace(run_dir=words,data_dir=data)
    wm,ws=gw.load_run(ns)
    with category_paths(): cr=gc.load_category_run(category,data_dir=data)
    need(ws["epochs"]==ws["best_epoch"]==3 and ws["dimension"]==512
         and ws["fit_only"] is True and ws["audit_evaluated"] is False
         and cr["manifest"]["audit_used"] is False and cr["manifest"]["all_products_predicted"] is True)
    prediction=read(words/"prediction_manifest.json")
    need(prediction["model_sha256"]==ws["model_sha256"] and prediction["source_hashes"]==ws["source_hashes"]
         and prediction["test_vectors_sha256"]==sha(words/"test_vectors.npy")
         and prediction["test_retrieval_sha256"]==sha(words/"test_retrieval.npz"))
    with np.load(words/"alignment.npz",allow_pickle=False) as a:
        need(a["catalog_item_ids"].tolist()==cr["alignment"]["catalog_item_ids"].tolist()
             and a["dev_query_ids"].tolist()==cr["alignment"]["dev_query_ids"].tolist())
    meta=None
    for split in ("dev","test"):
        current,arrays=gp.load_pool(argparse.Namespace(run_dir=pool,data_dir=data),split)
        need(meta is None or meta==current); meta=current
        ids=cr["alignment"][split+"_query_ids"].tolist()
        need(ids==arrays["query_ids"].tolist() and grf.signature(ids)==meta["order_sha256"][split])
        candidates=arrays["pool"]
        need(meta["base"]==400 and meta["budget"]==600 and meta["gold_injected"] is False and meta["audit_used"] is False
             and candidates.shape==(len(ids),600) and np.issubdtype(candidates.dtype,np.integer)
             and candidates.min()>=-1 and candidates.max()<50000 and ((candidates>=0).sum(1)>=10).all()
             and all(len(np.unique(row[row>=0]))==int((row>=0).sum()) for row in candidates))
        need(meta["word_retrieval_sha256"][split]==sha(words/f"{split}_retrieval.npz"))
    for filename,count in (("products.npy",50000),("dev_vectors.npy",len(cr["alignment"]["dev_query_ids"])),
                           ("test_vectors.npy",len(cr["alignment"]["test_query_ids"]))):
        value=np.load(words/filename,mmap_mode="r",allow_pickle=False)
        need(value.shape==(count,512) and value.dtype==np.float32); value._mmap.close()
    need(meta["word_model_sha256"]==ws["model_sha256"] and meta["split_hash"]==ws["split_hash"]
         and meta["source_hashes"]==ws["source_hashes"]==cr["manifest"]["source_hashes"]
         and ws["catalog_order_sha256"]==meta["order_sha256"]["catalog"]
         and prediction["test_order_sha256"]==meta["order_sha256"]["test"]
         and meta["category"]["manifest_sha256"]==sha(category/"manifest.json"))
    provenance=grf.provenance(argparse.Namespace(data_dir=data,category_run=category),meta,ws,wm)
    source=check_sources([wm["code_hashes"],cr["manifest"]["code_hashes"],meta["code_hashes"],grf.code_hashes()])
    for key in ("products","query_dev","query_test"): cr[key]._mmap.close()
    return {"data_hashes":ws["source_hashes"],"fusion":provenance,"pool_fingerprint":meta["fingerprint"],
            "order_sha256":meta["order_sha256"],"original_source_hashes":source}


def write_asset(directory,kind,files,context,commit,limit=LIMIT):
    directory=clean(directory); directory.mkdir(parents=True,exist_ok=True)
    name=ASSETS[kind]; archive=directory/(name+".tar.gz"); manifest=directory/(name+".manifest.json")
    need(files,3)
    records={}
    for rel,path in sorted(files.items()): allowed(kind,rel); records[rel]=file_record(path)
    need(sum(r["size"] for r in records.values())<=UNPACK_LIMIT,9)
    if manifest.exists():
        old=validate_asset(manifest)
        need(old["files"]==records and old["context"]==context and old["code_commit"]==commit,4)
        return old
    temporary=archive.with_name(archive.name+".tmp")
    clean(temporary)
    try:
        with temporary.open("wb") as raw,gzip.GzipFile(filename="",mode="wb",fileobj=raw,mtime=0,compresslevel=6) as gz:
            with tarfile.open(fileobj=gz,mode="w|",format=tarfile.PAX_FORMAT) as out:
                for rel,path in sorted(files.items()):
                    info=tarfile.TarInfo(rel); info.size=records[rel]["size"]; info.mode=0o600; info.mtime=0
                    with clean(path).open("rb") as f: out.addfile(info,f)
                    verify_file(path,records[rel])
        entry=file_record(temporary); need(entry["size"]<limit,9)
        if archive.exists(): verify_file(archive,entry); temporary.unlink()
        else: os.replace(temporary,archive)
        value={"version":1,"kind":kind,"files":records,"archive":{"name":archive.name,**entry},
               "context":context,"code_commit":commit,"cached_fusion_replay":True,"publication":"not_published"}
        value["fingerprint"]=signature(value); immutable_json(manifest,value)
        return value
    finally:
        if temporary.exists(): temporary.unlink()


def validate_asset(path):
    path=clean(path); value=read(path); unsigned=dict(value); fp=unsigned.pop("fingerprint",None)
    need(signature(unsigned)==fp and value["version"]==1 and value["kind"] in ASSETS
         and value["cached_fusion_replay"] is True)
    need(value["archive"]["name"]==ASSETS[value["kind"]]+".tar.gz" and value["archive"]["size"]<LIMIT)
    need(re.fullmatch(r"[a-f0-9]{40}|[a-f0-9]{64}",value["code_commit"]))
    for name in value["files"]: allowed(value["kind"],name)
    need(sum(r["size"] for r in value["files"].values())<=UNPACK_LIMIT,9)
    verify_file(path.parent/value["archive"]["name"],value["archive"])
    return value


def pack_retrieval(args):
    words,category,pool=(clean(getattr(args,n)) for n in ("words_run","category_run","pool_run"))
    # Reject unexpected or linked files BEFORE invoking the old loaders.
    wf,cf=tree(words,WORDS),tree(category,CATEGORY)
    context=verify_retrieval(words,category,pool,args.data_dir); context["tool_source_hashes"]=tools()
    need(set(wf)=={str(k).replace("\\","/") for k in read(words/"fit_manifest.json")["artifacts"]}
         | {"fit_manifest.json","prediction_manifest.json","test_vectors.npy","test_retrieval.npz"})
    need(set(cf)=={str(k).replace("\\","/") for k in read(category/"manifest.json")["artifacts"]}|{"manifest.json"})
    files={**{"words3/"+n:p for n,p in wf.items()},**{"category/"+n:p for n,p in cf.items()},
           **{"parent600/"+n:clean(pool/n) for n in POOL}}
    need(not any(args.asset_dir==p or p in args.asset_dir.parents or args.asset_dir in p.parents for p in (words,category,pool)),2)
    value=write_asset(args.asset_dir,"retrieval",files,context,code_commit(args.code_commit))
    emit(retrieval_packed=1,files=len(files),bytes=value["archive"]["size"])


def snapshot(path,directory,name):
    source=clean(path); need(source.stat().st_size<32<<20)
    raw=source.read_bytes(); value=json.loads(raw.decode("utf-8-sig"))
    target=directory/name; target.parent.mkdir(parents=True,exist_ok=True); target.write_bytes(raw)
    return value,target


def exact_ranker(archive,manifest,target,expected):
    record=read(manifest)["files"]["archives/ranker.tar.gz"]; verify_file(archive,record)
    member_name="runs/ltr_rebuild_v1/ranker.txt"; found=0
    with tarfile.open(clean(archive),"r:gz") as bundle:
        for member in bundle:
            relative(member.name); need(member.isfile() or member.isdir())
            if member.name!=member_name: continue
            need(member.isfile() and member.size<64<<20 and found==0); found+=1
            source=bundle.extractfile(member); need(source is not None)
            with source,target.open("xb") as out: shutil.copyfileobj(source,out,4<<20)
    need(found==1 and sha(target)==expected)
    return {"archive":{k:record[k] for k in ("sha256","size")},"member":member_name}


def pack_scores(args):
    import numpy as np
    import gpu_multi_fusion as mf
    import gpu_e5_probe as e5
    ret=validate_asset(args.retrieval_manifest); need(ret["kind"]=="retrieval")
    need(ret["context"]["tool_source_hashes"]==tools())
    for n,v in ret["context"]["data_hashes"].items(): need(sha(args.data_dir/n)==v)
    with tempfile.TemporaryDirectory(prefix="nov20_score_evidence_") as temporary:
        tmp=Path(temporary); files={}
        def snap(path,name):
            value,p=snapshot(path,tmp,name); files["evidence/"+name]=p; return value
        state=snap(args.pipeline_dir/"state.json","pipeline_state.json")
        transfer=snap(args.pipeline_dir/"transfer_manifest.json","pipeline_transfer.json")
        need(state["fingerprint"]==signature(state["config"])
             and {"colab_final_pipeline.py","colab_final_pipeline_remote.py"}<=set(state["config"]["sources"]))
        need(transfer["helper_sha256"]==sha(ROOT/"colab_final_pipeline_remote.py")
             and transfer["probe_id"]==transfer["flags"]["probe_id"]
             and {"gpu_ltr_rebuild.py","gpu_neural_rerank.py","common.py"}<=set(transfer["source_hashes"]))
        check_sources([transfer["source_hashes"]])
        final=read(args.final_dir/"receipt.json")
        selected=final["selected_nn"]; need(type(selected) is int and selected in (0,1))
        need(state["selection"]["selected_nn"]==selected and state.get("csv_published")==1)
        chosen="nn" if selected else "ltr"
        run=clean(Path(state["config"]["paths"]["nn_fusion_run" if selected else "baseline_run"]))
        need(run==clean(Path(final["selected_run"])))
        recipe=read(run/"recipe.json"); mf.validate_recipe(recipe)
        need(recipe["fingerprint"]==final["selected_recipe_fingerprint"]
             ==state["selection"]["nn_recipe" if selected else "baseline_recipe"]
             and sha(run/"recipe.json")==final["selected_recipe_sha256"]
             and recipe["provenance"]==final["provenance"]
             and recipe["provenance"]["fusion"]==ret["context"]["fusion"])
        need(final["data_hashes"]==ret["context"]["data_hashes"] and final["audit_used"] is False
             and final["test_tuning"] is False and final["rows"]==19858 and final["items_per_row"]==10)
        need(set(final["csv_files"])=={"predictions.csv","2025320605_final.csv"})
        for name,digest in final["csv_files"].items(): need(digest==final["csv_sha256"]==sha(args.final_dir/name))
        need(sha(run/"predictions.csv")==final["csv_sha256"])
        prediction=read(run/"prediction_receipt.json"); dev=read(run/"dev_receipt.json")
        need(sha(run/"prediction_receipt.json")==final["source_prediction_receipt_sha256"]
             and prediction["csv_sha256"]==final["csv_sha256"] and prediction["provenance"]==recipe["provenance"]
             and prediction["recipe_fingerprint"]==dev["recipe_fingerprint"]==recipe["fingerprint"]
             and prediction["gold_used"] is False)
        need(final["pipeline_code_sha256"]==sha(ROOT/"colab_final_pipeline.py"))
        for name,digest in state["config"]["sources"].items(): need(sha(ROOT/name)==digest)
        need(transfer["flags"][chosen+"_prediction_complete"]==1)
        def pipeline_file(name):
            key=chosen+"/"+name; path=clean(args.pipeline_dir/"cpu"/key)
            expected=transfer["files"][key]; saved=state["files"][key]
            need(saved["sha256"]==expected["sha256"] and saved["size"]==expected["size"])
            verify_file(path,expected); return path
        for name in ("selection.json","prediction_receipt.json","dev_scores.npz","test_scores.npz"):
            files["selected/"+name]=pipeline_file(name)
        cm=snap(args.ce_dir/"checkpoint_manifest.remote.json","ce_mirror_manifest.json")
        cs=snap(args.ce_dir/"mirror_state.json","ce_mirror_state.json")
        for split in ("dev","test"):
            name=split+"_scores.npz"; expected=cm["files"][name]; saved=cs["files"][name]
            need(saved["remote_verified"]==1 and saved["sha256"]==expected["sha256"] and saved["size"]==expected["size"])
            path=clean(args.ce_dir/name); verify_file(path,expected); files["ce/"+name]=path
            files["e5/"+name]=clean(args.e5_dev if split=="dev" else args.e5_test)
            hashes={}
            for component,label in (("ce","ce"),("e5","e5"),("selected","ltr")):
                p=files[component+"/"+name]
                with np.load(p,allow_pickle=False) as z: ids=z["query_ids"].tolist()
                need(signature(ids)==ret["context"]["order_sha256"][split])
                _,_,meta=mf.glf.load_extra(p,ids,final["data_hashes"])
                need(meta==recipe["provenance"]["extras"][label]); hashes[label]=sha(p)
            need(hashes==(dev if split=="dev" else prediction)["extra_files_sha256"])
        extras=recipe["provenance"]["extras"]
        need(final["model_sha256"]=={n:m["checkpoint_sha256"] for n,m in extras.items() if m})
        selected_receipt=read(files["selected/selection.json"])
        need(selected_receipt["best_sha256" if selected else "model_sha256"]==extras["ltr"]["checkpoint_sha256"])
        cfg=json.loads(extras["ltr"]["scoring_config_json"])
        ranker_sha=cfg["lgbm_sha256"] if selected else extras["ltr"]["checkpoint_sha256"]
        ranker=tmp/"ranker.txt"; ranker_record=exact_ranker(args.ranker_archive,args.ranker_manifest,ranker,ranker_sha)
        files["models/ranker.txt"]=ranker
        _,p=snapshot(args.ranker_manifest,tmp,"ranker_manifest.json"); files["evidence/ranker_manifest.json"]=p
        if args.include_nn_best:
            need(selected==1,2); p=pipeline_file("best.pt")
            need(sha(p)==extras["ltr"]["checkpoint_sha256"]); files["models/nn_best.pt"]=p
        if args.ce_checkpoint is not None:
            p=clean(args.ce_checkpoint); need(sha(p)==extras["ce"]["checkpoint_sha256"])
            files["models/ce_epoch1_best.pt"]=p
        for name in ("recipe.json","dev_receipt.json","prediction_receipt.json"): files["fusion/"+name]=clean(run/name)
        files["final/receipt.json"]=clean(args.final_dir/"receipt.json")
        e5cfg=json.loads(extras["e5"]["scoring_config_json"])
        need(e5cfg["model"]==e5.MODEL and e5cfg["revision"]==e5.REVISION
             and extras["e5"]["checkpoint_sha256"]==e5.WEIGHTS_SHA and e5cfg["code_hashes"]==e5.code_hashes())
        sources=check_sources([ret["context"]["original_source_hashes"],recipe["provenance"]["code_hashes"],
                               recipe["provenance"]["fusion"]["code_hashes"],e5cfg["code_hashes"]])
        context={"data_hashes":final["data_hashes"],"retrieval_manifest_fingerprint":ret["fingerprint"],
            "fusion":ret["context"]["fusion"],"selected_nn":selected,"recipe_fingerprint":recipe["fingerprint"],
            "final_csv_sha256":final["csv_sha256"],"model_sha256":final["model_sha256"],
            "ranker_source":ranker_record,"original_source_hashes":sources,"tool_source_hashes":tools(),
            "cached_scores_only":True,"omitted":"LTR fit/dev/test feature maps and model forward recomputation"}
        need(not any(args.asset_dir==p or p in args.asset_dir.parents or args.asset_dir in p.parents
                     for p in (args.pipeline_dir,args.final_dir,args.ce_dir,run)),2)
        value=write_asset(args.asset_dir,"scores",files,context,code_commit(args.code_commit))
        emit(scores_packed=1,files=len(files),bytes=value["archive"]["size"],selected_nn=selected)


def extract_verified(manifest_path,value,target):
    seen=set()
    with tarfile.open(manifest_path.parent/value["archive"]["name"],"r:gz") as bundle:
        for member in bundle:
            allowed(value["kind"],member.name)
            need(member.isfile() and member.name not in seen and member.name in value["files"])
            expected=value["files"][member.name]; need(member.size==expected["size"])
            seen.add(member.name); dest=target.joinpath(*relative(member.name).parts)
            need(dest.resolve().is_relative_to(target.resolve()))
            dest.parent.mkdir(parents=True,exist_ok=True)
            source=bundle.extractfile(member); need(source is not None)
            with source,dest.open("xb") as out: shutil.copyfileobj(source,out,4<<20)
            verify_file(dest,expected)
    need(seen==set(value["files"]))


def pair(retrieval,scores):
    need(retrieval["kind"]=="retrieval" and scores["kind"]=="scores")
    need(scores["context"]["retrieval_manifest_fingerprint"]==retrieval["fingerprint"]
         and scores["context"]["data_hashes"]==retrieval["context"]["data_hashes"]
         and scores["context"]["fusion"]==retrieval["context"]["fusion"]
         and scores["context"]["tool_source_hashes"]==retrieval["context"]["tool_source_hashes"])


def restore(args):
    ret=validate_asset(args.retrieval_manifest); scores=validate_asset(args.score_manifest); pair(ret,scores)
    target=clean(args.artifact_root); need(not target.exists(),4)
    need(target!=ROOT and ROOT not in target.parents and target not in ROOT.parents,2)
    target.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="nov20_restore_",dir=target.parent) as temporary:
        stage=Path(temporary)/"restored"; stage.mkdir()
        for name,path,value in (("retrieval",args.retrieval_manifest,ret),("scores",args.score_manifest,scores)):
            dest=stage/name; dest.mkdir(); extract_verified(path,value,dest)
            immutable_json(dest/"asset_manifest.json",value)
        immutable_json(stage/"restore_receipt.json",{"version":1,"retrieval_manifest":ret["fingerprint"],
            "score_manifest":scores["fingerprint"],"retrieval_tar_sha256":ret["archive"]["sha256"],
            "score_tar_sha256":scores["archive"]["sha256"],"cached_scores_only":True})
        os.replace(stage,target)
    emit(restored=1,files=len(ret["files"])+len(scores["files"]))


def verify_restored(root):
    root=clean(root); value=read(root/"asset_manifest.json"); unsigned=dict(value); fp=unsigned.pop("fingerprint",None)
    need(signature(unsigned)==fp and value["version"]==1 and value["kind"] in ASSETS)
    actual={p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    need(actual==set(value["files"])|{"asset_manifest.json"})
    for name,expected in value["files"].items(): allowed(value["kind"],name); verify_file(root/name,expected)
    need(not any(p.is_symlink() for p in root.rglob("*")))
    return value


def parser_for():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    sub=p.add_subparsers(dest="command",required=True)
    for name,fn in (("pack-retrieval",pack_retrieval),("pack-scores",pack_scores)):
        x=sub.add_parser(name); x.add_argument("--data-dir",type=Path,required=True)
        x.add_argument("--asset-dir",type=Path,required=True); x.add_argument("--code-commit")
        x.set_defaults(func=fn)
        if name=="pack-retrieval":
            x.add_argument("--words-run",type=Path,default=ROOT/"gpu_runs/words_nov20_v1")
            x.add_argument("--category-run",type=Path,default=ROOT/"gpu_runs/category_nov19_v1")
            x.add_argument("--pool-run",type=Path,default=ROOT/"gpu_runs/postrank_nov20_v1")
        else:
            x.add_argument("--retrieval-manifest",type=Path,required=True)
            x.add_argument("--pipeline-dir",type=Path,default=ROOT/"output/final_pipeline_v1")
            x.add_argument("--final-dir",type=Path,default=ROOT/"output/nov20_final")
            x.add_argument("--ce-dir",type=Path,default=ROOT/"output/swc200_score_backup")
            x.add_argument("--e5-dev",type=Path,default=ROOT/"output/gpu_colab/e5_dev_pool_scores.npz")
            x.add_argument("--e5-test",type=Path,default=ROOT/"output/gpu_colab/e5_test_pool_scores.npz")
            x.add_argument("--ranker-archive",type=Path,default=ROOT/"output/ltr_recovery_scp/ranker.tar.gz")
            x.add_argument("--ranker-manifest",type=Path,default=ROOT/"output/ltr_recovery_scp/ranker_manifest.json")
            x.add_argument("--include-nn-best",action="store_true"); x.add_argument("--ce-checkpoint",type=Path)
    x=sub.add_parser("restore"); x.add_argument("--retrieval-manifest",type=Path,required=True)
    x.add_argument("--score-manifest",type=Path,required=True); x.add_argument("--artifact-root",type=Path,required=True)
    x.set_defaults(func=restore)
    x=sub.add_parser("self-test"); x.set_defaults(func=lambda a:self_test())
    return p


def main(argv=None):
    try:
        args=parser_for().parse_args(argv)
        for name,v in vars(args).items():
            if isinstance(v,Path): setattr(args,name,clean(v))
        args.func(args); return 0
    except Failure as e: code=e.code
    except KeyboardInterrupt: emit(interrupted=1); return 130
    except Exception as e: code=getattr(e,"code",1)
    emit(error_code=code); return code


def self_test():
    return synthetic_tests()


def synthetic_tests():
    from unittest.mock import patch
    checks=0
    def fails(call,code=7):
        try: call()
        except Failure as e: need(e.code==code)
        else: raise Failure(code)
    with tempfile.TemporaryDirectory(prefix="nov20_pack_synthetic_") as temporary:
        root=Path(temporary); source=root/"input.json"; source.write_bytes(b'{"synthetic":1}')
        context={"data_hashes":{},"fusion":{},"tool_source_hashes":{},"original_source_hashes":{}}
        files={"words3/selection.json":source}; assets=root/"assets"
        ret=write_asset(assets,"retrieval",files,context,"1"*40)
        need(validate_asset(assets/"retrieval_assets.manifest.json")==ret); checks+=1
        timestamp=(assets/"retrieval_assets.tar.gz").stat().st_mtime_ns
        need(write_asset(assets,"retrieval",files,context,"1"*40)==ret
             and (assets/"retrieval_assets.tar.gz").stat().st_mtime_ns==timestamp); checks+=1
        original=source.read_bytes(); source.write_bytes(b"changed")
        fails(lambda:write_asset(assets,"retrieval",files,context,"1"*40),4)
        source.write_bytes(original); checks+=1
        sc={**context,"retrieval_manifest_fingerprint":ret["fingerprint"]}
        score=write_asset(assets,"scores",{"models/ranker.txt":source},sc,"1"*40)
        restored=root/"external_restored"
        ns=argparse.Namespace(retrieval_manifest=assets/"retrieval_assets.manifest.json",
                              score_manifest=assets/"final_scores_models.manifest.json",artifact_root=restored)
        with contextlib.redirect_stdout(io.StringIO()): restore(ns)
        need(verify_restored(restored/"retrieval")==ret and verify_restored(restored/"scores")==score); checks+=1
        fails(lambda:restore(ns),4)
        (restored/"retrieval/words3/selection.json").write_bytes(b"tampered")
        fails(lambda:verify_restored(restored/"retrieval")); checks+=1
        tarpath=assets/"retrieval_assets.tar.gz"; raw=tarpath.read_bytes(); tarpath.write_bytes(raw+b"bad")
        fails(lambda:validate_asset(assets/"retrieval_assets.manifest.json"))
        tarpath.write_bytes(raw); checks+=1
        fails(lambda:write_asset(root/"oversize","retrieval",files,context,"1"*40,limit=1),9)
        need(not (root/"oversize/retrieval_assets.tar.gz").exists()); checks+=1
        for name in ("../escape","/absolute","C:/drive","words3/../escape","words3\\selection.json",
                     "words3/.git/config","words3/cache/catalog.json"):
            fails(lambda n=name:allowed("retrieval",n))
        checks+=1
        # Malicious tar members are refused even with a newly signed tar digest.
        for index,name in enumerate(("../escape","words3/selection.json","words3/selection.json")):
            badroot=root/f"bad{index}"; badroot.mkdir(); archive=badroot/"retrieval_assets.tar.gz"
            with tarfile.open(archive,"w:gz") as bundle:
                info=tarfile.TarInfo(name)
                if index==1: info.type=tarfile.SYMTYPE; info.linkname="/outside"; bundle.addfile(info)
                else:
                    info.size=len(original); bundle.addfile(info,io.BytesIO(original))
                    if index==2: bundle.addfile(info,io.BytesIO(original))
            value={**ret,"archive":{"name":archive.name,**file_record(archive)}}
            target=badroot/"out"; target.mkdir()
            fails(lambda:extract_verified(badroot/"manifest.json",value,target))
            need(not (root/"escape").exists())
        checks+=1
        # Only one exact known ranker member may be materialized.
        ranker=root/"ranker.tar.gz"; ranker_manifest=root/"ranker_manifest.json"
        with tarfile.open(ranker,"w:gz") as bundle:
            for name,content in (("runs/ltr_rebuild_v1/ranker.txt",b"synthetic tree"),("runs/ltr_rebuild_v1/unused.npy",b"numeric")):
                info=tarfile.TarInfo(name); info.size=len(content); bundle.addfile(info,io.BytesIO(content))
        ranker_manifest.write_text(json.dumps({"files":{"archives/ranker.tar.gz":file_record(ranker)}}))
        output=root/"one_ranker.txt"; exact_ranker(ranker,ranker_manifest,output,hashlib.sha256(b"synthetic tree").hexdigest())
        need(output.read_bytes()==b"synthetic tree" and not (root/"unused.npy").exists()); checks+=1
        bad={**score,"context":{**score["context"],"retrieval_manifest_fingerprint":"wrong"}}
        fails(lambda:pair(ret,bad)); checks+=1
        unexpected=root/"unexpected"; unexpected.mkdir(); (unexpected/"credentials.json").write_text("{}")
        fails(lambda:tree(unexpected,WORDS)); checks+=1
        # Actual pack-retrieval planner, with ONLY the old-loader preflight mocked.
        w,c,p=(root/n for n in ("words","category","pool"))
        for d in (w,c,p): d.mkdir()
        for name in ("selection.json","prediction_manifest.json","test_vectors.npy","test_retrieval.npz"):
            (w/name).write_bytes(b"synthetic")
        (w/"fit_manifest.json").write_text(json.dumps({"artifacts":{"selection.json":sha(w/"selection.json")}}))
        (c/"manifest.json").write_text(json.dumps({"artifacts":{}}))
        for name in POOL: (p/name).write_bytes(b"synthetic pool")
        opts=argparse.Namespace(words_run=w,category_run=c,pool_run=p,data_dir=root/"unused",asset_dir=root/"planner",code_commit="2"*40)
        with patch(__name__+".verify_retrieval",return_value=context) as called,contextlib.redirect_stdout(io.StringIO()):
            pack_retrieval(opts)
            need(called.call_count==1)
        need(len(validate_asset(opts.asset_dir/"retrieval_assets.manifest.json")["files"])==9); checks+=1
    emit(self_test_passed=1,checks=checks)
    return 0


def synthetic_score_test(root):
    """Tiny complete receipt-chain fixture. Called by replay self-test only."""
    import numpy as np
    import gpu_multi_fusion as mf
    import gpu_e5_probe as e5
    root.mkdir(); data=root/"data"; data.mkdir()
    for name in DATA: (data/name).write_bytes(b"synthetic data bytes")
    hashes={n:sha(data/n) for n in DATA}; ids=["synthetic_a","synthetic_b"]
    pool=np.arange(24,dtype=np.int32).reshape(2,12); values=np.zeros(pool.shape,np.float32)
    ranker_raw=b"synthetic ranker model"; ranker_sha=hashlib.sha256(ranker_raw).hexdigest()
    pipeline=root/"pipeline"; chosen=pipeline/"cpu/ltr"; chosen.mkdir(parents=True)
    ce=root/"ce"; e5root=root/"e5"; ce.mkdir(); e5root.mkdir()
    configs={"ltr":{"fingerprint":"ltr","code_hashes":{},"candidates":400,"features":312},"ce":{"synthetic":1},
             "e5":{"model":e5.MODEL,"revision":e5.REVISION,"code_hashes":e5.code_hashes()}}
    checkpoints={"ltr":ranker_sha,"ce":"c"*64,"e5":e5.WEIGHTS_SHA}; extras={}
    for label,directory in (("ltr",chosen),("ce",ce),("e5",e5root)):
        for split in ("dev","test"):
            path=directory/f"{split}_scores.npz"
            np.savez(path,pool=pool,scores=values,query_ids=np.array(ids),checkpoint_sha256=np.array(checkpoints[label]),
                data_hashes_json=np.array(json.dumps(hashes)),scoring_config_json=np.array(json.dumps(configs[label],sort_keys=True)))
            _,_,extras[label]=mf.glf.load_extra(path,ids,hashes)
    mirror={"files":{f"{s}_scores.npz":file_record(ce/f"{s}_scores.npz") for s in ("dev","test")}}
    immutable_json(ce/"checkpoint_manifest.remote.json",mirror)
    immutable_json(ce/"mirror_state.json",{"files":{n:{**r,"remote_verified":1} for n,r in mirror["files"].items()}})
    fusion=root/"fusion"; fusion.mkdir(); finalroot=root/"final"; finalroot.mkdir()
    fusion_csv=fusion/"predictions.csv"; fusion_csv.write_bytes(b"synthetic completed pipeline CSV")
    for name in ("predictions.csv","2025320605_final.csv"): shutil.copyfile(fusion_csv,finalroot/name)
    base={"source_hashes":hashes,"code_hashes":{},"synthetic":1}
    provenance={"fusion":base,"code_hashes":mf.code_hashes(),"extras":extras}
    recipe={"version":1,"offset":30,"terms":["sparse","word","category","ce","ltr","e5"],
            "weights":{"sparse":1.,"word":.5,"category":.25,"ce":.5,"ltr":.5,"e5":.25},
            "grid":{n:list(v) for n,v in mf.GRID.items()},"provenance":provenance,"dev_recall_at_10":.5,
            "selection_biased_dev":True,"audit_used":False}
    recipe["fingerprint"]=signature(recipe); mf.validate_recipe(recipe); immutable_json(fusion/"recipe.json",recipe)
    for split,name in (("dev","dev_receipt.json"),("test","prediction_receipt.json")):
        receipt={"recipe_fingerprint":recipe["fingerprint"],"provenance":provenance,"csv_sha256":sha(fusion_csv),
                 "gold_used":False,"extra_files_sha256":{n:sha(p/f"{split}_scores.npz") for n,p in (("ce",ce),("e5",e5root),("ltr",chosen))}}
        immutable_json(fusion/name,receipt)
    immutable_json(chosen/"selection.json",{"model_sha256":ranker_sha,"dev_scores_sha256":sha(chosen/"dev_scores.npz")})
    immutable_json(chosen/"prediction_receipt.json",{"model_sha256":ranker_sha,"synthetic":1})
    sources={n:sha(ROOT/n) for n in ("colab_final_pipeline.py","colab_final_pipeline_remote.py")}
    config={"sources":sources,"paths":{"baseline_run":str(fusion),"nn_fusion_run":str(root/"unused_nn")}}
    files={"ltr/"+n:file_record(chosen/n) for n in ("selection.json","prediction_receipt.json","dev_scores.npz","test_scores.npz")}
    immutable_json(pipeline/"state.json",{"config":config,"fingerprint":signature(config),"csv_published":1,
        "selection":{"selected_nn":0,"baseline_recipe":recipe["fingerprint"]},"files":files})
    immutable_json(pipeline/"transfer_manifest.json",{"probe_id":1,"flags":{"probe_id":1,"ltr_prediction_complete":1},
        "helper_sha256":sources["colab_final_pipeline_remote.py"],"files":files,
        "source_hashes":{n:sha(ROOT/n) for n in ("gpu_ltr_rebuild.py","gpu_neural_rerank.py","common.py")}})
    final={"selected_nn":0,"selected_run":str(fusion),"selected_recipe_fingerprint":recipe["fingerprint"],
        "selected_recipe_sha256":sha(fusion/"recipe.json"),"source_prediction_receipt_sha256":sha(fusion/"prediction_receipt.json"),
        "pipeline_code_sha256":sources["colab_final_pipeline.py"],"csv_sha256":sha(fusion_csv),
        "csv_files":{n:sha(fusion_csv) for n in ("predictions.csv","2025320605_final.csv")},"data_hashes":hashes,
        "audit_used":False,"test_tuning":False,"rows":19858,"items_per_row":10,"provenance":provenance,"model_sha256":checkpoints}
    immutable_json(finalroot/"receipt.json",final)
    ranker_archive=root/"ranker.tar.gz"
    with tarfile.open(ranker_archive,"w:gz") as bundle:
        info=tarfile.TarInfo("runs/ltr_rebuild_v1/ranker.txt"); info.size=len(ranker_raw); bundle.addfile(info,io.BytesIO(ranker_raw))
    ranker_manifest=root/"ranker_manifest.json"
    immutable_json(ranker_manifest,{"files":{"archives/ranker.tar.gz":file_record(ranker_archive)}})
    dummy=root/"static.json"; dummy.write_text("{}")
    assets=root/"assets"; ret=write_asset(assets,"retrieval",{"words3/selection.json":dummy},
        {"tool_source_hashes":tools(),"data_hashes":hashes,"fusion":base,"order_sha256":{s:signature(ids) for s in ("dev","test")},
         "original_source_hashes":{}},"3"*40)
    args=argparse.Namespace(retrieval_manifest=assets/"retrieval_assets.manifest.json",data_dir=data,pipeline_dir=pipeline,
        final_dir=finalroot,ce_dir=ce,e5_dev=e5root/"dev_scores.npz",e5_test=e5root/"test_scores.npz",asset_dir=assets,
        ranker_archive=ranker_archive,ranker_manifest=ranker_manifest,include_nn_best=False,ce_checkpoint=None,code_commit="3"*40)
    with contextlib.redirect_stdout(io.StringIO()): pack_scores(args)
    result=validate_asset(assets/"final_scores_models.manifest.json")
    need(result["context"]["selected_nn"]==0 and "models/ranker.txt" in result["files"]
         and not any("features_" in n for n in result["files"]))
    # Frozen original file hashes must match the copied score files; changed
    # scoring config is rejected before publication, even with a valid NPZ.
    np.savez(args.e5_test,pool=pool,scores=values,query_ids=np.array(ids),checkpoint_sha256=np.array("wrong"),
        data_hashes_json=np.array(json.dumps(hashes)),scoring_config_json=np.array(json.dumps(configs["e5"])))
    args.asset_dir=root/"bad_scores"
    try:
        with contextlib.redirect_stdout(io.StringIO()): pack_scores(args)
    except Failure as e: need(e.code==7)
    else: raise Failure(7)
    need(not (args.asset_dir/"final_scores_models.manifest.json").exists())


if __name__=="__main__": sys.exit(main())
