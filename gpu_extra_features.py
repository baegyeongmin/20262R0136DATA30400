"""Restore raw title-token/phrase evidence without retraining ANY word encoder.

    python gpu_extra_features.py self-test
    python gpu_extra_features.py --data-dir D --ltr-run LTR --words-run WORDS3 --run-dir X prepare
    python gpu_extra_features.py --data-dir D --ltr-run LTR --words-run WORDS3 --run-dir X prepare --resume
    python gpu_extra_features.py --data-dir D --ltr-run LTR --words-run WORDS3 --run-dir X test

Optional --e5-run E5 on ALL stages adds verified gpu_e5_probe.load_encoded vectors
(products/fit/dev required at prepare, test later), 3 E5 cosine/full-pool-relative
features and the exact 44 next_category_features.fill hierarchy/ridge features.
Core = next_word_features.packed_titles/fill's 23 + phrase_features.index and its
30 unchanged per-review phrase/BM25/character formulas = 53 REAL raw columns.
With E5: 100 extra columns. No zero-filled substitutes for unavailable models.

Only completed base LTR prepare/source/data/candidate/alignment/model receipts
are consumed. Base ranker training may follow independently. Test requires the
base's completed, verified test features/output receipts. No base file changes.
Same four fold.json maps and word.pt fixed-3 OOF weights; their training indices,
keys, epoch, hashes and evidence encodings are checked. Full frozen WORDS3 (best
epoch3) is used on dev/test only. No word retraining or checkpoint selection.
Only fit category labels supervise optional E5 ridge; same held-out query/product
exclusion, fixed alpha1, temperature.1, no outer-fold label selection or audit.
Primal centered ridge uses category.fit_ridge on 768-D frozen vectors.

Word fill is the original callable. To bound memory, document/query/review
encodings are verified reused LTR evidence; title encodings and q/d linear-head
residuals are cached from the SAME actual word model. Per chunk a compact token
remap contains all query tokens and the ORIGINAL packed top20 candidate-title
tokens. The old fill sees identical weights/gates/heads/encodings and computes
its exact 23 formulas, without materializing two full vocabulary projection
tables in RAM. Cached residuals are numeric model outputs, never fake weights.
Full-400 query-relative formulas are computed before slicing columns/output.

Each family/chunk is mmap-backed, flushed then hash-receipted. Rerun --resume
reuses only verified chunks. CPU4, --chunk-size 8, --memory-gb 9 default (RSS
guard, not OS hard cap). Projected-head caches add roughly 2*V*512*4 bytes per
distinct word model on disk, plus title vectors. Extra features use ~3.2GiB core
or ~6.1GiB with E5 over fit/dev/test, excluding caches. Runtime/RAM unmeasured;
MaxSim/phrase processing and validation can take substantial CPU/I/O time.

Outputs extra_{fit,dev,test}.npy [N,400,width], alignment.npz, run.json,
feature_manifest.json (fit/dev), test_manifest.json, private caches/model receipts.
load_run verifies files/hashes; ExtraFeatureView lazily concatenates base312 and
extra columns for row indexing, never copies a full feature file. This is for
the independent gpu_neural_extra wrapper, not fit in-sample meta evidence.
No jobs on import, network, external data or old cache writes. Numeric logs only.
Self-test fabricates examples and uses real old APIs; no provided data is opened.
Errors:1 unexpected,2 config,3 missing,4 overwrite,6 nonfinite,7 provenance,9 RAM.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import importlib.util
import json
import mmap
import os
from pathlib import Path
import sys
import tempfile
import types
import warnings

sys.dont_write_bytecode=True
warnings.filterwarnings("ignore")
import joblib
import numpy as np
import torch
from torch import nn
from scipy import sparse
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent
VERSION=1
K=400
CORE=53


class ExtraError(Exception):
    def __init__(self,code): self.code=code


def require(value,code=3):
    if not value: raise ExtraError(code)


def emit(**values):
    require(all(isinstance(v,(int,float)) and np.isfinite(v) for v in values.values()),6)
    print(json.dumps(values,sort_keys=True),flush=True)


def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(4*1024*1024),b""): h.update(block)
    return h.hexdigest()


def sig(value): return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()
def read(path):
    require(Path(path).is_file())
    return json.loads(Path(path).read_text(encoding="utf-8"))


def array_hash(value):
    h=hashlib.sha256(); h.update(str(value.dtype).encode()); h.update(str(value.shape).encode())
    h.update(memoryview(np.ascontiguousarray(value)).cast("B")); return h.hexdigest()


def atomic_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_name(path.name+".tmp")
    tmp.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False),encoding="utf-8"); os.replace(tmp,path)


def save_npz(path,**value):
    tmp=path.with_name(path.name+".tmp")
    with tmp.open("wb") as f: np.savez(f,**value)
    os.replace(tmp,path)


def save_array(path,value):
    tmp=path.with_name(path.name+".tmp")
    with tmp.open("wb") as f: np.save(f,value,allow_pickle=False)
    os.replace(tmp,path)


def receipt(path,key,files):
    atomic_json(path,{"key":key,"files":{p.name:digest(p) for p in files}})


def ready(path,key,names=None):
    if not path.exists(): return False
    value=read(path); require(value["key"]==key,7)
    artifacts=value.get("files",value.get("artifacts"))
    require(isinstance(artifacts,dict),7)
    for name,sha in artifacts.items():
        if names is not None and name not in names: continue
        target=(path.parent/name).resolve()
        require(target.is_relative_to(path.parent.resolve()) and target.is_file() and digest(target)==sha,7)
    if names is not None: require(set(names)<=artifacts.keys(),7)
    return True


def close(value):
    if isinstance(value,np.memmap): value._mmap.close()


def discard(value):
    if isinstance(value,np.memmap) and hasattr(mmap,"MADV_DONTNEED"):
        with contextlib.suppress(OSError,ValueError,AttributeError): value._mmap.madvise(mmap.MADV_DONTNEED)


def release():
    gc.collect()
    if sys.platform.startswith("linux"):
        with contextlib.suppress(Exception):
            import ctypes
            ctypes.CDLL(None).malloc_trim(0)


def memory_guard(limit):
    try:
        import psutil
        rss=psutil.Process().memory_info().rss
    except ImportError: rss=0
    require(rss<=limit*1024**3,9); return rss


def private(name,file):
    spec=importlib.util.spec_from_file_location(name,ROOT/file)
    module=importlib.util.module_from_spec(spec); sys.modules[name]=module; spec.loader.exec_module(module); return module


ltr=private("_extra_private_ltr","gpu_ltr_rebuild.py")
gn=private("_extra_private_neural_verify","gpu_neural_rerank.py")


def code_hashes(e5=False):
    files=(Path(__file__).name,"gpu_ltr_rebuild.py","gpu_neural_rerank.py","next_word_features.py",
           "phrase_features.py","next_category_features.py","next_category.py","category.py")
    return {n:digest(ROOT/n) for n in files+( ("gpu_e5_probe.py",) if e5 else ())}


def modules(root,data_dir):
    mods=ltr.load_modules(root,data_dir)
    order=("category","next_category","next_word_features","phrase_features","next_category_features")
    existing={name:sys.modules.get(name) for name in tuple(vars(mods))+order}
    try:
        for name,module in vars(mods).items():
            if isinstance(module,types.ModuleType): sys.modules[name]=module
        for name in order:
            module=types.ModuleType(name); module.__file__=str(ROOT/(name+".py")); sys.modules[name]=module
            exec(compile((ROOT/(name+".py")).read_text(encoding="utf-8"),module.__file__,"exec"),module.__dict__)
            module.ROOT,module.CACHE,module.OUT=root,root/"cache",root/"output"
            setattr(mods,name,module)
    finally:
        for name,value in existing.items():
            if value is None: sys.modules.pop(name,None)
            else: sys.modules[name]=value
    return mods


def base_run(args):
    run=read(args.ltr_run/"run.json"); fp=run.pop("fingerprint")
    require(sig(run)==fp and run["width"]==312 and run["candidates"]==K and run["word_epochs"]==3,7)
    run["fingerprint"]=fp
    for name,sha in run["code"].items(): require(digest(ROOT/name)==sha,7)
    for name,sha in run["data"].items(): require(digest(args.data_dir/name)==sha,7)
    prepared=read(args.ltr_run/"prepare.json")
    require(prepared["fingerprint"]==fp and prepared["fit_in_sample_features"] is False and prepared["audit_scored"] is False,7)
    for name in ("candidates_fit.npy","candidates_dev.npy","alignment.npz"):
        require(digest(args.ltr_run/name)==prepared["artifacts"][name],7)
    for name in ("features_fit.npy","features_dev.npy"): require((args.ltr_run/name).is_file(),3)
    with np.load(args.ltr_run/"alignment.npz",allow_pickle=False) as z: alignment={n:z[n] for n in z.files}
    require(len(alignment["fit_indices"])==16000 and len(alignment["dev_indices"])==2000
            and len(alignment["catalog_item_ids"])==50000 and alignment["classes"].dtype.kind=="U",7)
    folds=[]; seen=[]; fit_set=set(alignment["fit_indices"].tolist())
    for i in range(4):
        proof=read(args.ltr_run/"contexts"/f"fold_{i}"/"fold.json")
        tr,val=np.array(proof["training"],np.int64),np.array(proof["validation"],np.int64)
        require(set(tr)|set(val)==fit_set and not set(tr)&set(val) and proof["checkpoint_selection"] is False,7)
        require(proof["global_dev_excluded"] and proof["global_audit_excluded"],7)
        directory=args.ltr_run/"contexts"/f"fold_{i}"
        require(ready(directory/"word.json",proof["key"],{"word.pt"})
                and ready(directory/"evidence.json",proof["key"],{"word_docs.npy","word_q.npy","word_reviews.npy"}),7)
        folds.append((tr,val,proof["key"])); seen.extend(val.tolist())
    require(len(seen)==len(set(seen))==16000 and set(seen)==fit_set,7)
    return run,prepared,alignment,folds


def e5_input(args,split,alignment,run,api=None):
    if api is None: api=private("_extra_e5_api","gpu_e5_probe.py").load_encoded
    value=api(args.e5_run,split,data_dir=args.data_dir)
    expected=alignment["catalog_item_ids"] if split=="products" else alignment[split+"_query_ids"]
    require(value["order_ids"]==[str(v) for v in expected]
            and value["meta"]["source_hashes"]==run["data"] and value["meta"]["split_hash"]==run["fingerprint_split"],7)
    require(value["vectors"].shape==(len(expected),768) and value["vectors"].dtype==np.float32,7)
    return value


class ArrayOut:
    def __init__(self,value): self.value=value
    def __setitem__(self,key,value): self.value[key]=value
    def __getitem__(self,key): return self.value[key]
    def flush(self): pass


class CachedHead(nn.Module):
    def __init__(self,value): super().__init__(); self.value=torch.from_numpy(np.asarray(value).copy())
    def forward(self,value):
        require(value.shape==self.value.shape,7); return self.value


def compact_word_fill(nf,model,q,review_counts,d,title,packed,weights,idf,candidates,docs_v,title_v,q_v,review_v,residuals=None):
    """Invoke unchanged fill23 with equivalent compact token indices/encodings."""
    used=np.unique(candidates)
    title_tokens=packed[used].ravel(); vocab=model.words.weight.shape[0]
    chosen=np.unique(np.r_[q.indices,title_tokens[title_tokens<vocab]]).astype(np.int64)
    require(len(chosen)>0,3)
    mapping=np.full(vocab+1,len(chosen),np.int32); mapping[chosen]=np.arange(len(chosen))
    require((mapping[q.indices]<len(chosen)).all() and (mapping[review_counts.indices]<len(chosen)).all(),7)
    cq=sparse.csr_matrix((q.data.copy(),mapping[q.indices],q.indptr.copy()),shape=(q.shape[0],len(chosen)))
    cr=sparse.csr_matrix((review_counts.data.copy(),mapping[review_counts.indices],review_counts.indptr.copy()),
                        shape=(review_counts.shape[0],len(chosen)))
    proxy=nn.Module()
    proxy.words=nn.Embedding.from_pretrained(model.words.weight.detach()[chosen].clone(),freeze=True)
    proxy.qgate=nn.Embedding.from_pretrained(model.qgate.weight.detach()[chosen].clone(),freeze=True)
    proxy.dgate=nn.Embedding.from_pretrained(model.dgate.weight.detach()[chosen].clone(),freeze=True)
    proxy.qhead=model.qhead if residuals is None else CachedHead(residuals[0][chosen])
    proxy.dhead=model.dhead if residuals is None else CachedHead(residuals[1][chosen])
    cached=(docs_v,title_v,q_v,review_v.reshape(-1,review_v.shape[-1])); calls=[]; original=nf.encode
    def encoded(*a,**kw):
        index=len(calls); require(index<4,7); calls.append(index); return cached[index]
    out=np.empty((len(candidates),candidates.shape[1],23),np.float32)
    try:
        nf.encode=encoded
        with ltr.quiet():
            nf.fill(ArrayOut(out),np.arange(len(candidates)),proxy,cq,cr,d,title,mapping[packed],weights,
                    idf[chosen],candidates)
    finally: nf.encode=original
    require(len(calls)==4 and np.isfinite(out).all(),6)
    return out


def phrase_fill(mods,state,rows,candidates):
    """Exact 30 formulas from phrase_features.main, full candidate rows retained."""
    texts=[rv["text"] for r in rows for rv in r["reviews"]]; whole=[mods.common.query_text(r) for r in rows]
    r=state["vec"].transform(texts); q=state["vec"].transform(whole)
    rn=mods.reviewaware.transform(r,state["idf"]); qn=mods.reviewaware.transform(q,state["idf"])
    rb=r.copy(); rb.data=1+np.log(rb.data); qb=q.copy(); qb.data=1+np.log(qb.data)
    cr=state["char_tfidf"].transform(state["char"].transform(texts)).astype(np.float32)
    cq=state["char_tfidf"].transform(state["char"].transform(whole)).astype(np.float32)
    scorer=mods.rerank.SparsePairScorer(len(state["idf"]))
    chars=mods.rerank.SparsePairScorer(state["char_docs"].shape[1])
    out=np.empty((len(rows),candidates.shape[1],30),np.float32)
    for j,ids in enumerate(candidates):
        fs=[]
        for doc,qr,qq,fn in ((state["phrase"],rn,qn,scorer),(state["bm25"],rb,qb,scorer),(state["char_docs"],cr,cq,chars)):
            ss=fn(qr[j*5:j*5+5],doc[ids]); v=fn(qq[j],doc[ids]).ravel(); ordered=np.sort(ss,axis=0)
            fs += [v,v/max(v.max(),1e-8),ss.mean(0),ss.max(0),ss.min(0),ss.std(0),ordered[-2],
                   (ss>=.5*np.maximum(ss.max(1,keepdims=True),1e-8)).mean(0),(ss>0).mean(0),
                   ss.max(0)/np.maximum(ss.mean(0),1e-8)]
        out[j]=np.stack(fs,axis=1)
    require(np.isfinite(out).all(),6); return out


def ridge_features(mods,query_scores,document_scores,candidates,classes):
    used,inverse=np.unique(candidates,return_inverse=True)
    local=inverse.reshape(candidates.shape)
    out=np.empty((*candidates.shape,44),np.float32)
    with ltr.quiet():
        mods.next_category_features.fill(ArrayOut(out),np.arange(len(candidates)),query_scores,
            document_scores[used],local,mods.next_category_features.hierarchy(classes),.1,.1)
    require(np.isfinite(out).all(),6); return out


def e5_cos(q,d,pool):
    out=np.empty((*pool.shape,3),np.float32)
    for i,ids in enumerate(pool):
        values=d[ids]@q[i]
        out[i,:,0]=values
        out[i,:,1]=(values.astype(np.float64)-values.mean(dtype=np.float64))/max(values.std(dtype=np.float64),1e-6)
        out[i,:,2]=(rankdata(values,method="average")-1)/max(1,len(values)-1)
    return out


def cache_model_outputs(args,mods,model,model_sha,title,vocab):
    directory=args.run_dir/"cache"/model_sha[:20]; directory.mkdir(parents=True,exist_ok=True)
    key=sig({"model":model_sha,"title":args._title_hash,"vocab":vocab,"code":args._code})
    paths=[directory/(name+".npy") for name in ("title_vectors","query_residual","doc_residual")]
    if not ready(directory/"outputs.json",key):
        if not (directory/"title_vectors.json").exists():
            save_array(paths[0],mods.learned_words.encode(model,title,"doc")); receipt(directory/"title_vectors.json",key,[paths[0]])
        else: require(ready(directory/"title_vectors.json",key),7)
        model.eval()
        for head,path in ((model.qhead,paths[1]),(model.dhead,paths[2])):
            mm=ltr.map_output(path,(vocab,model.words.weight.shape[1]))
            for start in range(0,vocab,1024):
                end=min(vocab,start+1024); stamp=directory/(path.stem+f"_{start:07d}.json")
                if stamp.exists():
                    r=read(stamp); require(r["key"]==key and r["hash"]==array_hash(mm[start:end]),7); continue
                with torch.inference_mode(): mm[start:end]=head(model.words.weight[start:end]).numpy()
                mm.flush(); atomic_json(stamp,{"key":key,"hash":array_hash(mm[start:end])}); discard(mm)
            close(mm)
        receipt(directory/"outputs.json",key,paths)
    return [np.load(p,mmap_mode="r",allow_pickle=False) for p in paths]


def family_chunk(out,positions,lo,hi,path,key,compute):
    if path.exists():
        value=read(path); require(value["key"]==key and value["hash"]==array_hash(out[positions,:,lo:hi]),7); return
    values=compute(); require(values.shape==(len(positions),K,hi-lo) and np.isfinite(values).all(),6)
    out[positions,:,lo:hi]=values; out.flush()
    atomic_json(path,{"key":key,"hash":array_hash(out[positions,:,lo:hi])})
    discard(out)


def frozen_e5(args,alignment,run,splits):
    identity=None; values={}
    for split in splits:
        value=e5_input(args,split,alignment,run)
        if identity is None: identity=value["meta"]
        require(value["meta"]==identity,7)
        values[split]=value
    return values,identity


def initialize(args,testing=False):
    if not testing:
        if (args.run_dir/"run.json").exists(): require(args.resume or args.command=="test",4)
        else:
            empty=not args.run_dir.exists() or not any(args.run_dir.iterdir())
            private_empty_dirs=args.resume and args.run_dir.exists() and all(p.is_dir() and p.name in ("cache","output")
                and not any(p.iterdir()) for p in args.run_dir.iterdir())
            require(empty or private_empty_dirs,4); args.run_dir.mkdir(parents=True,exist_ok=True)
    run,prepared,alignment,folds=base_run(args)
    mods=modules(args.run_dir,args.data_dir)
    words_path=args.words_run or Path(run["words_run"])
    _,words=mods.wrapper.load_run(argparse.Namespace(run_dir=words_path,data_dir=args.data_dir))
    require(words["model_sha256"]==run["words_model"] and words["epochs"]==words["best_epoch"]==3,7)
    e5,identity=({},None)
    run["fingerprint_split"]=read(args.words_run/"selection.json" if args.words_run else words_path/"selection.json")["split_hash"]
    if args.e5_run is not None: e5,identity=frozen_e5(args,alignment,run,("products","fit","dev"))
    config={"version":VERSION,"base_fingerprint":run["fingerprint"],"base_prepare_sha256":digest(args.ltr_run/"prepare.json"),
        "base_alignment_sha256":digest(args.ltr_run/"alignment.npz"),"base_artifacts":prepared["artifacts"],
        "source_hashes":run["data"],"code_hashes":code_hashes(args.e5_run is not None),
        "word_model_sha256":words["model_sha256"],"folds":[{"training":tr.tolist(),"validation":v.tolist(),"key":key,
            "model_sha256":digest(args.ltr_run/"contexts"/f"fold_{i}"/"word.pt")} for i,(tr,v,key) in enumerate(folds)],
        "e5_identity":identity,"e5_train_vector_hashes":{name:v["vector_sha256"] for name,v in e5.items()},
        "families":{"word":23,"phrase":30,**({"e5_cosine_relative":3,"e5_ridge_hierarchy":44} if identity else {})},
        "width":100 if identity else CORE,"chunk_size":args.chunk_size,"word_training":False,"audit_used":False,
        "counts":{"fit":len(alignment["fit_indices"]),"dev":len(alignment["dev_indices"]),"test":19858}}
    config["fingerprint"]=sig(config)
    path=args.run_dir/"run.json"
    if path.exists(): require(read(path)==config,7)
    else: atomic_json(path,config)
    if not (args.run_dir/"environment.json").exists():
        atomic_json(args.run_dir/"environment.json",{"torch":torch.__version__,"numpy":np.__version__,
                    "threads":4,"device":"cpu","memory_gb":args.memory_gb,"seed":42,
                    "memory_limit_kind":"RSS guard, not OS cap"})
    args._code=config["code_hashes"]
    args._run_fingerprint=config["fingerprint"]
    return mods,run,prepared,alignment,folds,words_path,config,e5


def word_context(args,mods,state,catalog,rows,context,model_path,model_sha,context_key,candidates,positions,out):
    directory=args.run_dir/"chunks"/context; directory.mkdir(parents=True,exist_ok=True)
    todo=[]
    for start in range(0,len(rows),args.chunk_size):
        end=min(len(rows),start+args.chunk_size)
        key=sig({"context":context_key,"family":"word23","start":start,"end":end,"pool":array_hash(candidates[start:end])})
        stamp=directory/f"word_{start:07d}.json"
        if stamp.exists():
            value=read(stamp); require(value["key"]==key and value["hash"]==array_hash(out[positions[start:end],:,:23]),7)
        else: todo.append((start,end,key,stamp))
    if not todo: return
    source=args.ltr_run/"contexts"/context
    require(ready(source/"evidence.json",context_key,{"word_docs.npy","word_q.npy","word_reviews.npy"}),7)
    model=ltr.load_word(mods,model_path); vocab=model.words.weight.shape[0]
    require(vocab==len(state["vectorizer"].vocabulary_),7)
    model_size=model.words.weight.numel()*4
    require(model_size*3+3*1024**3<=args.memory_gb*1024**3,9)
    vec,idf=state["vectorizer"],state["idf"]
    title=mods.reviewaware.transform(vec.transform([r["title"]+" "+r["store"] for r in catalog]),idf)
    args._title_hash=array_hash(title.data)+array_hash(title.indices)+array_hash(title.indptr)
    ids,weights=mods.next_word_features.packed_titles(title)
    tv,qr,dr=cache_model_outputs(args,mods,model,model_sha,title,vocab)
    docs=np.load(source/"word_docs.npy",mmap_mode="r"); qv=np.load(source/"word_q.npy",mmap_mode="r")
    rv=np.load(source/"word_reviews.npy",mmap_mode="r")
    require(len(qv)==len(rows) and rv.shape==(len(rows),5,model.words.weight.shape[1]),7)
    for start,end,key,stamp in todo:
        batch=rows[start:end]
        q=mods.reviewaware.transform(vec.transform([mods.common.query_text(r) for r in batch]),idf)
        rc=vec.transform([v["text"] for r in batch for v in r["reviews"]])
        family_chunk(out,positions[start:end],0,23,stamp,key,lambda:compact_word_fill(mods.next_word_features,model,q,rc,
            state["docs"],title,ids,weights,idf,candidates[start:end],docs,tv,qv[start:end],rv[start:end],(qr,dr)))
        emit(context_rows=end,context_total=len(rows),family=1,rss_bytes=memory_guard(args.memory_gb))
        for v in (docs,tv,qv,rv,qr,dr): discard(v)
    for v in (docs,tv,qv,rv,qr,dr): close(v)
    del model,title; release()


def context_features(args,mods,state,phrase,catalog,train,rows,context,model_path,model_sha,key,candidates,positions,out,
                     e5_data,alignment,training,query_e5):
    word_context(args,mods,state,catalog,rows,context,model_path,model_sha,key,candidates,positions,out)
    directory=args.run_dir/"chunks"/context
    for start in range(0,len(rows),args.chunk_size):
        end=min(len(rows),start+args.chunk_size)
        ck=sig({"context":key,"family":"phrase30","start":start,"end":end,"pool":array_hash(candidates[start:end])})
        family_chunk(out,positions[start:end],23,53,directory/f"phrase_{start:07d}.json",ck,
                     lambda:phrase_fill(mods,phrase,rows[start:end],candidates[start:end]))
    if not e5_data: return
    fit=alignment["fit_indices"]; lookup={int(v):i for i,v in enumerate(fit)}
    encoded={str(v):i for i,v in enumerate(alignment["classes"])}
    y=np.array([encoded[str(train[int(i)]["category_path"])] for i in training],np.int32)
    local=np.array([lookup[int(i)] for i in training]); gold=alignment["fit_labels"][local]
    model_context="full" if context in ("dev","test") else context
    directory=args.run_dir/"ridge"/model_context; directory.mkdir(parents=True,exist_ok=True)
    model_path=directory/"ridge.npz"; model_key=sig({"extra_run":args._run_fingerprint,"training":training.tolist(),"alpha":1.,
        "temperature":.1,"e5":{n:e5_data[n]["vector_sha256"] for n in ("products","fit")}})
    if not ready(directory/"model.json",model_key):
        qw,qb=mods.category.fit_ridge(e5_data["fit"]["vectors"][local],y,len(encoded),1.)
        dw,db=mods.category.fit_ridge(e5_data["products"]["vectors"][gold],y,len(encoded),1.)
        save_npz(model_path,qw=qw,qb=qb,dw=dw,db=db,training_indices=training)
        receipt(directory/"model.json",model_key,[model_path])
    with np.load(model_path,allow_pickle=False) as z: qw,qb,dw,db=z["qw"],z["qb"],z["dw"],z["db"]
    ds_path=directory/"doc_scores.npy"
    if not ready(directory/"scores.json",model_key):
        ds=ltr.map_output(ds_path,(len(e5_data["products"]["vectors"]),len(encoded)))
        for start in range(0,len(ds),512): ds[start:start+512]=e5_data["products"]["vectors"][start:start+512]@dw+db
        ds.flush(); close(ds); receipt(directory/"scores.json",model_key,[ds_path])
    ds=np.load(ds_path,mmap_mode="r")
    qs=query_e5@qw+qb
    directory=args.run_dir/"chunks"/context
    for start in range(0,len(rows),args.chunk_size):
        end=min(len(rows),start+args.chunk_size); cp=candidates[start:end]
        ck=sig({"context":key,"family":"e5_47","ridge":model_key,"start":start,"end":end,"pool":array_hash(cp)})
        family_chunk(out,positions[start:end],53,100,directory/f"e5_{start:07d}.json",ck,
            lambda:np.concatenate((e5_cos(query_e5[start:end],e5_data["products"]["vectors"],cp),
                ridge_features(mods,qs[start:end],ds,cp,alignment["classes"])),axis=2))
        discard(ds)
    close(ds); release()


def run_stage(args):
    if args.command=="test": require((args.run_dir/"feature_manifest.json").is_file(),3)
    mods,run,prepared,al,folds,words_path,config,e5=initialize(args)
    complete=args.run_dir/("feature_manifest.json" if args.command=="prepare" else "test_manifest.json")
    require(not complete.exists(),4)
    common=mods.common; common.seed_all(); torch.set_num_threads(4)
    catalog,train,test=common.load_data()
    require([str(r["item_id"]) for r in catalog]==al["catalog_item_ids"].tolist(),7)
    require(all([str(train[int(i)]["query_id"]) for i in al[split+"_indices"]]==al[split+"_query_ids"].tolist()
                for split in ("fit","dev")),7)
    require(all(not {train[int(i)]["item_id"] for i in tr}&{train[int(i)]["item_id"] for i in val}
                for tr,val,_ in folds),7)
    # Read only the rare view out of the base's hashed index; release unused
    # lexical/char structures before loading any word model.
    source=args.ltr_run/"cache"/"indexes.json"
    require(ready(source,run["fingerprint"],{"indexes.joblib"}),7)
    state=joblib.load(args.ltr_run/"cache"/"indexes.joblib")["rare"]
    phrase_stamp=args.run_dir/"cache"/"phrase.json"
    if not ready(phrase_stamp,config["fingerprint"]):
        with contextlib.suppress(FileNotFoundError): (args.run_dir/"cache"/"next_phrase_index.joblib").unlink()
        with ltr.quiet(): phrase=mods.phrase_features.index(catalog,train,test)
        receipt(phrase_stamp,config["fingerprint"],[args.run_dir/"cache"/"next_phrase_index.joblib"])
    else: phrase=joblib.load(args.run_dir/"cache"/"next_phrase_index.joblib")
    width=config["width"]; contexts=[]; outputs={}
    fitpos={int(v):i for i,v in enumerate(al["fit_indices"])}
    if args.command=="prepare":
        for split,count in (("fit",len(al["fit_indices"])),("dev",len(al["dev_indices"]))):
            outputs[split]=ltr.map_output(args.run_dir/f"extra_{split}.npy",(count,K,width))
        for i,(tr,val,key) in enumerate(folds):
            directory=args.ltr_run/"contexts"/f"fold_{i}"
            checkpoint=torch.load(directory/"word.pt",map_location="cpu",weights_only=False)
            require(checkpoint["epoch"]==3 and checkpoint["key"]==key
                    and np.array_equal(checkpoint["training_indices"],tr),7); del checkpoint; release()
            contexts.append(("fit",f"fold_{i}",val,tr,key,directory/"word.pt"))
        contexts.append(("dev","dev",al["dev_indices"],al["fit_indices"],
            sig({"run":run["fingerprint"],"split":"dev","word_model":run["words_model"]}),words_path/"best.pt"))
    else:
        selected=read(args.ltr_run/"selection.json")
        vx,cand,ids=gn.verified_test(argparse.Namespace(ltr_run=args.ltr_run),{"run":run,"source":{"lgbm_sha256":selected["model_sha256"]}})
        close(vx); close(cand)
        require(ids.tolist()==[str(r["query_id"]) for r in test],7)
        al["test_query_ids"]=ids
        if args.e5_run is not None:
            value=e5_input(args,"test",al,run); require(value["meta"]==config["e5_identity"],7); e5["test"]=value
        outputs["test"]=ltr.map_output(args.run_dir/"extra_test.npy",(len(test),K,width))
        contexts.append(("test","test",np.arange(len(test)),al["fit_indices"],
            sig({"run":run["fingerprint"],"split":"test","word_model":run["words_model"]}),words_path/"best.pt"))
    with threadpool_limits(limits=4):
        for split,name,indices,training,key,model in contexts:
            rows=[train[int(i)] for i in indices] if split!="test" else test
            positions=np.array([fitpos[int(i)] for i in indices]) if split=="fit" else np.arange(len(rows))
            all_candidates=np.load(args.ltr_run/f"candidates_{split}.npy",mmap_mode="r")
            candidates=np.asarray(all_candidates[positions]); close(all_candidates)
            query_e5=None
            if e5:
                source_split="fit" if split=="fit" else split
                qpos=positions if split=="fit" else np.arange(len(rows))
                query_e5=e5[source_split]["vectors"][qpos]
            context_features(args,mods,state,phrase,catalog,train,rows,name,model,digest(model),key,candidates,positions,
                             outputs[split],e5,al,training,query_e5)
            emit(context_complete=1,rows=len(rows),width=width,rss_bytes=memory_guard(args.memory_gb))
    artifacts={}
    for split,out in outputs.items():
        out.flush(); close(out); artifacts[f"extra_{split}.npy"]=digest(args.run_dir/f"extra_{split}.npy")
    ids={"fit":al["fit_query_ids"],"dev":al["dev_query_ids"]} if args.command=="prepare" else {"test":al["test_query_ids"]}
    alignment_path=args.run_dir/("alignment.npz" if args.command=="prepare" else "test_alignment.npz")
    save_npz(alignment_path,**{name+"_query_ids":value for name,value in ids.items()})
    artifacts[alignment_path.name]=digest(alignment_path)
    require(code_hashes(args.e5_run is not None)==config["code_hashes"],7)
    meta={"run_fingerprint":config["fingerprint"],"base_fingerprint":run["fingerprint"],"families":config["families"],
          "width":width,"artifacts":artifacts,"query_hashes":{k:array_hash(v) for k,v in ids.items()},
          "candidate_hashes":{s:digest(args.ltr_run/f"candidates_{s}.npy") for s in outputs},"audit_used":False,
          "e5_test_vector_sha256":e5.get("test",{}).get("vector_sha256"),
          "ridge_model_hashes":{str(p.relative_to(args.run_dir)):digest(p) for p in sorted((args.run_dir/"ridge").glob("*/ridge.npz"))}}
    meta["fingerprint"]=sig(meta); atomic_json(complete,meta)
    emit(features_complete=1,width=width,splits=len(outputs))
    for value in e5.values(): close(value["vectors"])


def load_run(run_dir,ltr_run,data_dir,need_test=False):
    root=Path(run_dir).resolve(); config=read(root/"run.json")
    fp=config.pop("fingerprint"); require(sig(config)==fp,7); config["fingerprint"]=fp
    require(config["code_hashes"]==code_hashes(config["e5_identity"] is not None),7)
    for name,sha in config["source_hashes"].items(): require(digest(Path(data_dir)/name)==sha,7)
    require(config["base_prepare_sha256"]==digest(Path(ltr_run)/"prepare.json")
            and config["base_alignment_sha256"]==digest(Path(ltr_run)/"alignment.npz"),7)
    result={"config":config}
    for kind in ("feature_manifest",)+( ("test_manifest",) if need_test else ()):
        meta=read(root/(kind+".json")); fingerprint=meta.pop("fingerprint")
        require(sig(meta)==fingerprint and meta["run_fingerprint"]==fp,7); meta["fingerprint"]=fingerprint
        for name,sha in meta["artifacts"].items(): require(digest(root/name)==sha,7)
        for split,sha in meta["candidate_hashes"].items(): require(digest(Path(ltr_run)/f"candidates_{split}.npy")==sha,7)
        for name,sha in meta.get("ridge_model_hashes",{}).items(): require(digest(root/name)==sha,7)
        for split in meta["candidate_hashes"]:
            values=np.load(root/f"extra_{split}.npy",mmap_mode="r",allow_pickle=False)
            require(values.shape==(config["counts"][split],K,config["width"]) and values.dtype==np.float32,7)
            close(values)
        alignment_name="alignment.npz" if kind=="feature_manifest" else "test_alignment.npz"
        with np.load(root/alignment_name,allow_pickle=False) as aligned:
            for split,expected in meta["query_hashes"].items(): require(array_hash(aligned[split+"_query_ids"])==expected,7)
        result[kind]=meta
    result["identity"]={"fingerprint":result["feature_manifest"]["fingerprint"],"run_fingerprint":fp,
        "width":config["width"],"families":config["families"],"fit_dev_artifacts":result["feature_manifest"]["artifacts"],
        "base_fingerprint":config["base_fingerprint"],"e5_identity":config["e5_identity"],"code_hashes":config["code_hashes"],
        "full_word_model_sha256":config["word_model_sha256"],
        "fold_model_hashes":[v["model_sha256"] for v in config["folds"]],
        "fold_map_hashes":[sig({"training":v["training"],"validation":v["validation"]}) for v in config["folds"]],
        "ridge_model_hashes":result["feature_manifest"].get("ridge_model_hashes",{})}
    return result


class ExtraFeatureView:
    """Row-indexed, bounded lazy concat; accepts existing arrays or mmap paths."""
    def __init__(self,base,extra):
        self.base=np.load(base,mmap_mode="r",allow_pickle=False) if isinstance(base,(str,Path)) else base
        self.extra=np.load(extra,mmap_mode="r",allow_pickle=False) if isinstance(extra,(str,Path)) else extra
        require(self.base.shape[:2]==self.extra.shape[:2] and self.base.ndim==self.extra.ndim==3,7)
        require(self.base.dtype==self.extra.dtype==np.float32,7)
        self.shape=(*self.base.shape[:2],self.base.shape[2]+self.extra.shape[2]); self.dtype=np.dtype(np.float32); self.closed=False
    def __len__(self): return self.shape[0]
    def __getitem__(self,key):
        require(not isinstance(key,tuple),2)
        return np.concatenate((np.asarray(self.base[key]),np.asarray(self.extra[key])),axis=-1)
    def discard_pages(self): discard(self.base); discard(self.extra)
    def close(self):
        if not self.closed: close(self.base); close(self.extra); self.closed=True


def self_test(args):
    checks=0
    with tempfile.TemporaryDirectory(prefix="extra_synthetic_") as temporary:
        root=Path(temporary); mods=modules(root,root/"unused")
        mods.common.seed_all()
        catalog=[{"item_id":i,"title":("red feline " if i%2==0 else "blue canine ")+f"sku{i:03d}",
                  "store":"demo","features":"small","description":"soft useful"} for i in range(500)]
        rows=[{"query_id":i,"reviews":[{"text":catalog[i]["title"]} for _ in range(5)]} for i in range(2)]
        vec,idf,d=mods.expand.build_sparse([mods.common.product_text(r) for r in catalog],
            [r["title"]+" "+r["store"] for r in catalog],[mods.common.query_text(r) for r in rows])
        q=mods.reviewaware.transform(vec.transform([mods.common.query_text(r) for r in rows]),idf)
        rc=vec.transform([v["text"] for r in rows for v in r["reviews"]])
        title=mods.reviewaware.transform(vec.transform([r["title"]+" "+r["store"] for r in catalog]),idf)
        ids,weights=mods.next_word_features.packed_titles(title)
        initial=np.random.default_rng(42).normal(size=(len(idf),8)).astype(np.float32)
        model=mods.next_words.Encoder(initial)
        with torch.no_grad():
            model.qhead.weight.normal_(0,.01); model.dhead.weight.normal_(0,.01)
            model.qgate.weight.uniform_(-.3,.3); model.dgate.weight.uniform_(-.3,.3)
        candidates=np.tile(np.arange(K),(2,1)).astype(np.int32)
        dense=np.empty((2,K,23),np.float32)
        with ltr.quiet(): mods.next_word_features.fill(ArrayOut(dense),np.arange(2),model,q,rc,d,title,ids,weights,idf,candidates)
        dv=mods.learned_words.encode(model,d,"doc"); tv=mods.learned_words.encode(model,title,"doc")
        qv=mods.learned_words.encode(model,q,"query")
        rv=mods.learned_words.encode(model,mods.reviewaware.transform(rc,idf),"query").reshape(2,5,8)
        compact=compact_word_fill(mods.next_word_features,model,q,rc,d,title,ids,weights,idf,candidates,dv,tv,qv,rv)
        require(np.allclose(dense,compact,atol=2e-5),7); checks+=1
        with torch.inference_mode(): residuals=(model.qhead(model.words.weight).numpy(),model.dhead(model.words.weight).numpy())
        cached=compact_word_fill(mods.next_word_features,model,q,rc,d,title,ids,weights,idf,candidates,dv,tv,qv,rv,residuals)
        require(np.allclose(cached,dense,atol=2e-5),7); checks+=1
        with ltr.quiet(): phrase=mods.phrase_features.index(catalog,rows,[])
        pf=phrase_fill(mods,phrase,rows,candidates)
        require(pf.shape==(2,K,30) and np.array_equal(pf,np.concatenate([phrase_fill(mods,phrase,rows[i:i+1],candidates[i:i+1])
                                                                      for i in range(2)])),7); checks+=1
        scores=np.random.default_rng(42).normal(size=(500,3)).astype(np.float32)
        labels=np.array(["A > X","B > Y","A > Z"])
        rf=ridge_features(mods,scores[:2],scores,candidates,labels)
        direct=np.empty_like(rf)
        with ltr.quiet(): mods.next_category_features.fill(ArrayOut(direct),np.arange(2),scores[:2],scores,candidates,
                                 mods.next_category_features.hierarchy(labels),.1,.1)
        require(rf.shape==(2,K,44) and np.isfinite(rf).all() and np.allclose(rf,direct,atol=2e-5),7); checks+=1
        # Fixed primal ridge uses ONLY the supplied inner training rows, never
        # held-out labels; cosine relatives are computed over all 400 products.
        xv=np.random.default_rng(42).normal(size=(8,8)).astype(np.float32)
        truth=np.array([0,1,0,1,0,1,0,1]); inner=np.arange(4); changed=truth.copy(); changed[4:]=1-changed[4:]
        a,b=mods.category.fit_ridge(xv[inner],truth[inner],2,1.)
        aa,bb=mods.category.fit_ridge(xv[inner],changed[inner],2,1.)
        require(np.array_equal(a,aa) and np.array_equal(b,bb),7)
        cs=e5_cos(np.ones((1,8),np.float32),np.ones((500,8),np.float32),candidates[:1])
        require(np.all(cs[:,:,1]==0.) and np.all(cs[:,:,2]==.5),7)
        checks+=1
        base=np.random.default_rng(42).normal(size=(2,K,6)).astype(np.float32)
        extra=np.concatenate((compact,pf),axis=2); provider=ExtraFeatureView(base,extra)
        require(provider.shape==(2,K,59) and np.array_equal(provider[[1,0]],np.concatenate((base,extra),2)[[1,0]]),7)
        checks+=1
        path=root/"extra.npy"; mm=ltr.map_output(path,(2,K,CORE))
        family_chunk(mm,np.arange(2),0,23,root/"word.json","key",lambda:compact)
        family_chunk(mm,np.arange(2),23,53,root/"phrase.json","key",lambda:pf)
        family_chunk(mm,np.arange(2),0,23,root/"word.json","key",lambda:(_ for _ in ()).throw(RuntimeError()))
        require(np.array_equal(mm[:],extra),7); close(mm); checks+=1
        alignment={"catalog_item_ids":np.array(["0","1"]),"fit_query_ids":np.array(["q0","q1"])}
        fixture={"vectors":np.eye(2,768,dtype=np.float32),"order_ids":["q0","q1"],"meta":{"source_hashes":{},"split_hash":"s"},
                 "vector_sha256":"synthetic"}
        e5_input(argparse.Namespace(e5_run=root,data_dir=root),"fit",alignment,{"data":{},"fingerprint_split":"s"},lambda *a,**k:fixture)
        try: e5_input(argparse.Namespace(e5_run=root,data_dir=root),"fit",alignment,{"data":{},"fingerprint_split":"s"},
                      lambda *a,**k:{**fixture,"order_ids":["q1","q0"]})
        except ExtraError as e: require(e.code==7)
        else: raise ExtraError(7)
        folds=ltr.product_folds([{"item_id":i//2} for i in range(16)],np.arange(16))
        require(all(not set(tr)&set(val) for tr,val in folds),7); checks+=1
        # Tiny end-to-end stage wiring: completed OOF model/evidence receipts,
        # no word training and no real data. Only the heavyweight input verifier
        # is replaced with this fabricated already-verified fixture.
        base_root,stage_root,words_root=root/"base",root/"extra",root/"words"
        for p in (base_root,stage_root,words_root): p.mkdir()
        (base_root/"cache").mkdir()
        train=[{"item_id":i,"query_id":i,"category_path":"A" if i%2==0 else "B",
                "reviews":[{"text":catalog[i]["title"]} for _ in range(5)]} for i in range(8)]
        test=[{"query_id":100+i,"reviews":[{"text":catalog[i]["title"]} for _ in range(5)]} for i in range(2)]
        fit,dev=np.arange(4),np.arange(4,6)
        al={"fit_indices":fit,"dev_indices":dev,"fit_labels":fit.astype(np.int32),"dev_labels":dev.astype(np.int32),
            "fit_query_ids":np.asarray([str(i) for i in fit]),"dev_query_ids":np.asarray([str(i) for i in dev]),
            "catalog_item_ids":np.asarray([str(i) for i in range(500)]),"classes":np.asarray(["A","B"])}
        save_npz(base_root/"alignment.npz",**al)
        for split,n in (("fit",4),("dev",2)): save_array(base_root/f"candidates_{split}.npy",np.tile(np.arange(K),(n,1)).astype(np.int32))
        atomic_json(base_root/"prepare.json",{"fixture":True})
        state={"vectorizer":vec,"idf":idf,"docs":d,"fingerprint":"synthetic"}
        joblib.dump({"rare":state},base_root/"cache"/"indexes.joblib")
        receipt(base_root/"cache"/"indexes.json","synthetic",[base_root/"cache"/"indexes.joblib"])
        q_all=mods.reviewaware.transform(vec.transform([mods.common.query_text(r) for r in train]),idf)
        r_all=vec.transform([v["text"] for r in train for v in r["reviews"]])
        docs_v=mods.learned_words.encode(model,d,"doc")
        query_v=mods.learned_words.encode(model,q_all,"query")
        review_v=mods.learned_words.encode(model,mods.reviewaware.transform(r_all,idf),"query").reshape(8,5,8)
        ge_state={"state_dict":model.state_dict(),"dimension":8,"vocabulary":len(idf),"epoch":3}
        ltr.save_torch(words_root/"best.pt",ge_state); full_sha=digest(words_root/"best.pt")
        tiny_folds=[]; fold_records=[]
        for i,val in enumerate(np.array_split(fit,4)):
            tr=np.setdiff1d(fit,val); key=f"fold-{i}"; tiny_folds.append((tr,val,key))
            directory=base_root/"contexts"/f"fold_{i}"; directory.mkdir(parents=True)
            ltr.save_torch(directory/"word.pt",{**ge_state,"training_indices":tr,"key":key})
            for name,value in (("word_docs",docs_v),("word_q",query_v[val]),("word_reviews",review_v[val])):
                save_array(directory/(name+".npy"),value)
            receipt(directory/"evidence.json",key,[directory/(n+".npy") for n in ("word_docs","word_q","word_reviews")])
            fold_records.append({"training":tr.tolist(),"validation":val.tolist(),"key":key,"model_sha256":digest(directory/"word.pt")})
        directory=base_root/"contexts"/"dev"; directory.mkdir()
        dev_key=sig({"run":"synthetic","split":"dev","word_model":full_sha})
        for name,value in (("word_docs",docs_v),("word_q",query_v[dev]),("word_reviews",review_v[dev])):
            save_array(directory/(name+".npy"),value)
        receipt(directory/"evidence.json",dev_key,[directory/(n+".npy") for n in ("word_docs","word_q","word_reviews")])
        stage_mods=modules(stage_root,root/"unused")
        stage_mods.common.load_data=lambda:(catalog,train,test)
        cfg={"version":VERSION,"base_fingerprint":"synthetic","base_prepare_sha256":digest(base_root/"prepare.json"),
            "base_alignment_sha256":digest(base_root/"alignment.npz"),"base_artifacts":{},"source_hashes":{},
            "code_hashes":code_hashes(False),"word_model_sha256":full_sha,"folds":fold_records,"e5_identity":None,
            "families":{"word":23,"phrase":30},"width":CORE,"counts":{"fit":4,"dev":2,"test":2}}
        cfg["fingerprint"]=sig(cfg); atomic_json(stage_root/"run.json",cfg)
        opts=argparse.Namespace(command="prepare",run_dir=stage_root,ltr_run=base_root,words_run=words_root,
                               data_dir=root/"unused",e5_run=None,chunk_size=2,memory_gb=9.,_code=cfg["code_hashes"],
                               _run_fingerprint=cfg["fingerprint"])
        global initialize
        original_initialize=initialize
        initialize=lambda *a,**k:(stage_mods,{"fingerprint":"synthetic","words_model":full_sha},None,al,tiny_folds,words_root,cfg,{})
        try: run_stage(opts)
        finally: initialize=original_initialize
        loaded=load_run(stage_root,base_root,opts.data_dir)
        require(loaded["identity"]["width"]==CORE and len(loaded["identity"]["fold_model_hashes"])==4,7)
        for split,n in (("fit",4),("dev",2)):
            value=np.load(stage_root/f"extra_{split}.npy",mmap_mode="r")
            require(value.shape==(n,K,CORE) and np.isfinite(value).all(),7); close(value)
        checks+=1
        with (stage_root/"extra_dev.npy").open("ab") as f: f.write(b"synthetic_tamper")
        try: load_run(stage_root,base_root,opts.data_dir)
        except ExtraError as e: require(e.code==7)
        else: raise ExtraError(7)
        checks+=1
    emit(self_test_passed=1,checks=checks)


def parser_for():
    p=ltr.NumericParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    def paths(x,suppress=False):
        default=lambda v:argparse.SUPPRESS if suppress else v
        x.add_argument("--data-dir",type=Path,default=default(Path(os.environ.get("PROJECT_DATA",ROOT.parent/"project_release"/"project_release"))))
        x.add_argument("--ltr-run",type=Path,default=default(None)); x.add_argument("--words-run",type=Path,default=default(None))
        x.add_argument("--e5-run",type=Path,default=default(None)); x.add_argument("--run-dir",type=Path,default=default(ROOT/"gpu_runs"/"extra_features"))
        x.add_argument("--chunk-size",type=int,default=default(8)); x.add_argument("--memory-gb",type=float,default=default(9.))
    paths(p); sub=p.add_subparsers(dest="command",required=True,parser_class=ltr.NumericParser)
    for name,func in (("prepare",run_stage),("test",run_stage),("self-test",self_test)):
        x=sub.add_parser(name); paths(x,True); x.add_argument("--resume",action="store_true"); x.set_defaults(func=func)
    return p


def main(argv=None):
    try:
        args=parser_for().parse_args(argv)
        for name in ("run_dir","ltr_run","words_run","e5_run","data_dir"):
            value=getattr(args,name)
            if value is not None: setattr(args,name,value.expanduser().resolve())
        require(1<=args.chunk_size<=32 and 1<=args.memory_gb<=9,2)
        if args.command!="self-test":
            require(args.ltr_run is not None,2)
            blocked=[v for v in (args.data_dir,args.ltr_run,args.words_run,args.e5_run) if v is not None]
            blocked += [ROOT/n for n in ("cache","output","models",".git")]
            require(not any(args.run_dir==v or v in args.run_dir.parents or args.run_dir in v.parents for v in blocked),2)
        with threadpool_limits(limits=4): args.func(args)
        return 0
    except (ExtraError,ltr.RebuildError,gn.NeuralError) as e: emit(error_code=e.code); return e.code
    except KeyboardInterrupt: emit(interrupted=1); return 130
    except Exception: emit(error_code=1); return 1


if __name__=="__main__": sys.exit(main())
