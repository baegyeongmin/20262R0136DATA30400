"""Offline conditional L12 grouped reranker; CPU prepare and two-T4 train are separate.

python -B gpu_ce_l12_rank.py self-test
python -B gpu_ce_l12_rank.py prepare --request REQUEST.json --request-sha SHA --output NEW
 torchrun --standalone --nproc_per_node=2 gpu_ce_l12_rank.py train \
   --input-dir PREPARED --prepared-sha SHA --model-dir OFFLINE_SNAPSHOT --run-dir NEW

prepare requires a PM-sealed numeric S/W/C rank pack and preselected incumbent;
missing input is an error, never reconstructed from E5 or held-out labels.
No downloads, installs, network, CSV or submission command. Text/tokens/IDs stay
private; stdout/errors are numeric only. See PM_CE_L12_DELIVERY.txt for schemas.
"""
from __future__ import annotations
import argparse, ast, contextlib, copy, hashlib, importlib.util, io, json, math, os
from pathlib import Path
import random, shutil, stat, sys, tempfile, time, traceback
os.environ["HF_HUB_OFFLINE"]="1"
os.environ["TRANSFORMERS_OFFLINE"]="1"
os.environ["HF_HUB_DISABLE_TELEMETRY"]="1"
os.environ["TOKENIZERS_PARALLELISM"]="false"
sys.dont_write_bytecode=True
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parent
PLAN_SHA = "ea7d75749ea2b7913e47607f969481bba36556ac30cf0fa6fb0315de18cf4b56"
MODEL="cross-encoder/ms-marco-MiniLM-L12-v2"
REVISION="7b0235231ca2674cb8ca8f022859a6eba2b1c968"
WEIGHTS_SHA="1ed84b90cdf3518f76ec9bb93a16f97887eea7c4e7ee5dfb03cc297e394fbbc3"
WEIGHTS_SIZE=133469020
PARALLEL_SHA="42d07afcf103f9f20870e36ffbe4cfb573bf369a523feb3f08da79c261cf4d3d"
SELECTOR_SOURCE_SHA="175aa1eee0ebdef1f58a1aeca94b7df884f2352b39b93570f47ed186cf793624"
INPUT_MANIFEST_SHA="56d7ba8bad7f88a61b785dc4349f5d6cd487d26a7147c750f47eba698ace3d65"
INPUT_FINGERPRINT="5045d483c646806337cfd67950e60d446738384043b62db94448cc3e6233d271"
UTILITY_SOURCE_SHA="50e02e4ddd87d0ddb13fb020966258cebd7b33d03811f882847850fc455ef30b"
COUNTS={"products":50000,"fit":16000,"dev":2000,"test":19858}
PACKING={"max_length":512,"query_length":351,"doc_length":160,"reviews":5,"per_review_budget":69,
    "query_truncation":"head-tail","product_truncation":"head","prefixes":False}
TOKENIZER_FILES=("tokenizer.json","tokenizer_config.json","special_tokens_map.json","vocab.txt")
PINS={"transformers":"4.57.3","huggingface-hub":"0.36.2","tokenizers":"0.22.2","safetensors":"0.8.0"}
SPECIAL={"cls":101,"sep":102,"pad":0,"unk":100,"mask":103}
SELECTOR={"kind":"frozen_swc_first100_v1","weights":{"sparse":1.,"word":1.,"category":.25},
    "offset":30,"parent_width":600,"k":100,"fit_top32":32,"ties":"stable_parent_position",
    "source_sha256":SELECTOR_SOURCE_SHA}
STAGE=0


class Error(Exception):
    def __init__(self, code=7): self.code=code

class BudgetStop(Exception): pass

def require(value,code=7):
    if not value: raise Error(code)

def emit(**values):
    require(all(type(v) in (int,float) and math.isfinite(v) for v in values.values()),6)
    print(json.dumps(values,sort_keys=True),flush=True)

def read(path):
    with Path(path).open(encoding="utf-8-sig") as f: return json.load(f)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(4<<20),b""): h.update(b)
    return h.hexdigest()

def signature(x): return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()

def record(path): return {"size":Path(path).stat().st_size,"sha256":sha(path)}

def verify(path,expected): require(record(path)=={n:expected[n] for n in ("size","sha256")})

def atomic_json(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+".tmp"); tmp.write_text(json.dumps(value,sort_keys=True,indent=2,allow_nan=False),encoding="utf-8"); os.replace(tmp,path)

def atomic_npz(path,**values):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+".tmp")
    with tmp.open("wb") as f: np.savez(f,**values)
    os.replace(tmp,path)

def cpu_tree(x):
    if torch.is_tensor(x): return x.detach().cpu()
    if isinstance(x,dict): return {k:cpu_tree(v) for k,v in x.items()}
    if isinstance(x,list): return [cpu_tree(v) for v in x]
    if isinstance(x,tuple): return tuple(cpu_tree(v) for v in x)
    return x

def atomic_torch(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+".tmp")
    torch.save(cpu_tree(value),tmp);os.replace(tmp,path)

def seed_all(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def rng_state():
    return {"python":random.getstate(),"numpy":np.random.get_state(),"cpu":torch.get_rng_state().clone(),
        "cuda":[torch.cuda.get_rng_state().clone()] if torch.cuda.is_available() else [],
        "device":torch.cuda.current_device() if torch.cuda.is_available() else None}

def restore_rng(state):
    random.setstate(state["python"]); np.random.set_state(state["numpy"]); torch.set_rng_state(state["cpu"])
    if state["cuda"]:
        require(len(state["cuda"])==1 and state["device"]==torch.cuda.current_device());torch.cuda.set_rng_state(state["cuda"][0])

def parameter_hash(model):
    h=hashlib.sha256()
    for name,value in sorted(base_model(model).state_dict().items()):
        a=value.detach().cpu().contiguous().numpy();h.update(name.encode());h.update(str(a.dtype).encode());h.update(a.tobytes())
    return h.hexdigest()

def base_model(model): return model.module if hasattr(model,"module") else model

def valid_sha(value): return type(value) is str and len(value)==64 and all(c in "0123456789abcdef" for c in value)

def bound_json(path,digest):
    require(valid_sha(digest) and sha(path)==digest)
    value=read(path);require(sha(path)==digest);return value

def array_sha(value):
    value=np.ascontiguousarray(value);h=hashlib.sha256()
    h.update(str(value.dtype).encode());h.update(str(value.shape).encode());h.update(value.tobytes());return h.hexdigest()

def safe_child(root,name):
    require(type(name) is str and name and "\\" not in name and not Path(name).is_absolute())
    path=(Path(root)/name).resolve();require(path.is_relative_to(Path(root).resolve()));return path

def verify_plan(): require(sha(ROOT/"GPU_CE_L12_PLAN.json")==PLAN_SHA)

def empty_output(path,inputs=()):
    path=Path(path).resolve()
    for source in inputs:
        source=Path(source).resolve()
        require(path!=source and not path.is_relative_to(source) and not source.is_relative_to(path),2)
    path.mkdir(parents=True,exist_ok=True);require(not any(path.iterdir()),4);return path

def check_config(config):
    require(config.get("model_type")=="bert" and config.get("hidden_size")==384
        and config.get("num_hidden_layers")==12 and config.get("num_attention_heads")==12
        and config.get("intermediate_size")==1536 and config.get("vocab_size")==30522
        and config.get("max_position_embeddings",0)>=512 and config.get("type_vocab_size",0)>=2)
    require(config.get("num_labels",len(config.get("id2label",{})))==1)

def validate_asset_metadata(snapshot,metadata,weights=False):
    require(metadata.get("version")==1 and metadata.get("model")==MODEL and metadata.get("revision")==REVISION)
    names={"config.json","model.safetensors",*TOKENIZER_FILES}
    require(set(metadata["files"])==names)
    require(metadata["files"]["model.safetensors"]=={"sha256":WEIGHTS_SHA,"size":WEIGHTS_SIZE})
    for name in names-{"model.safetensors"}: verify(Path(snapshot)/name,metadata["files"][name])
    check_config(read(Path(snapshot)/"config.json"))
    if weights: verify(Path(snapshot)/"model.safetensors",metadata["files"]["model.safetensors"])

def tokenizer_proof(snapshot,metadata,metadata_sha,tokenizer):
    validate_asset_metadata(snapshot,metadata)
    require(tokenizer.vocab_size==len(tokenizer)==30522)
    special={k:getattr(tokenizer,k+"_token_id") for k in SPECIAL}
    require(special==SPECIAL)
    return {"version":1,"kind":"fresh_l12_packing_v1","model":MODEL,"revision":REVISION,
        "model_metadata_sha256":metadata_sha,"assets":{n:metadata["files"][n] for n in ("config.json",*TOKENIZER_FILES)},
        "packing":PACKING,"special_ids":special,"reuse_l6_arrays":False,"reuse_e5_arrays":False,
        "code_sha256":sha(Path(__file__)),"plan_sha256":PLAN_SHA,"pins":PINS}

def validate_tokenizer_proof(proof,metadata):
    require(proof["version"]==1 and proof["kind"]=="fresh_l12_packing_v1" and proof["model"]==MODEL
        and proof["revision"]==REVISION and proof["packing"]==PACKING and proof["special_ids"]==SPECIAL
        and proof["reuse_l6_arrays"] is False and proof["reuse_e5_arrays"] is False
        and proof["code_sha256"]==sha(Path(__file__)) and proof["plan_sha256"]==PLAN_SHA
        and proof["assets"]=={n:metadata["files"][n] for n in ("config.json",*TOKENIZER_FILES)} and proof["pins"]==PINS)

def shortened(values,budget):
    if len(values)<=budget: return list(values)
    front=(budget+1)//2;return [*values[:front],*values[-(budget-front):]]

def pack_queries(records,tokenizer):
    ids=np.zeros((len(records),351),np.int32);lengths=np.empty(len(records),np.int32);boundaries=np.empty((len(records),5),np.int32)
    for i,row in enumerate(records):
        require(len(row["reviews"])==5)
        reviews=tokenizer([r["text"] for r in row["reviews"]],add_special_tokens=False,truncation=False,verbose=False)["input_ids"]
        packed=[SPECIAL["cls"]]
        for j,review in enumerate(reviews):
            packed.extend(shortened(review,69));packed.append(SPECIAL["sep"]);boundaries[i,j]=len(packed)-1
        require(len(packed)<=351 and all(type(v) is int and 0<=v<30522 for v in packed))
        ids[i,:len(packed)]=packed;lengths[i]=len(packed)
    return {"q_ids":ids,"q_len":lengths,"q_boundaries":boundaries}

def product_text(row): return " ".join(str(row.get(k,"")) for k in ("title","store","features","description"))

def pack_documents(catalog,tokenizer):
    ids=np.zeros((len(catalog),160),np.int32);lengths=np.empty(len(catalog),np.int32)
    for start in range(0,len(catalog),256):
        rows=tokenizer([product_text(x) for x in catalog[start:start+256]],add_special_tokens=False,
            truncation=True,max_length=160,verbose=False)["input_ids"]
        for i,values in enumerate(rows,start):
            require(0<=len(values)<=160 and all(type(v) is int and 0<=v<30522 for v in values))
            ids[i,:len(values)]=values;lengths[i]=len(values)
    return {"ids":ids,"len":lengths}

def validate_tokens(value,documents=False):
    key,length,width=("ids","len",160) if documents else ("q_ids","q_len",351)
    ids=value[key];n=value[length]
    require(ids.dtype==np.int32 and n.dtype==np.int32 and ids.ndim==2 and ids.shape[1]==width
        and n.shape==(len(ids),) and bool(((n>=(0 if documents else 6))&(n<=width)).all()) and ids.min()>=0 and ids.max()<30522)
    require(bool(np.all(np.where(np.arange(width)[None,:]>=n[:,None],ids,0)==0)))
    if not documents:
        require(bool((ids[:,0]==SPECIAL["cls"]).all()))
        boundaries=value["q_boundaries"];require(boundaries.shape==(len(ids),5) and boundaries.dtype==np.int32)
        lengths=np.diff(np.concatenate((np.zeros((len(ids),1),np.int32),boundaries),axis=1),axis=1)
        require(bool(((lengths>=1)&(lengths<=70)).all()) and np.array_equal(boundaries[:,-1]+1,n)
            and bool((np.take_along_axis(ids,boundaries,1)==SPECIAL["sep"]).all()))

def pair_inputs(queries,docs,qi,di,device,pad_to512=False):
    qi=np.asarray(qi,dtype=np.int64);di=np.asarray(di,dtype=np.int64)
    require(qi.shape==di.shape and qi.ndim==1 and len(qi)>0)
    ql,dl=queries["q_len"][qi],docs["len"][di];width=int((ql+dl).max())+1;require(width<=512)
    if pad_to512: width=512
    ids=np.zeros((len(qi),width),np.int64);types=np.zeros_like(ids);mask=np.zeros_like(ids)
    for p,(q,d,n,m) in enumerate(zip(qi,di,ql,dl)):
        ids[p,:n]=queries["q_ids"][q,:n];ids[p,n:n+m]=docs["ids"][d,:m];ids[p,n+m]=SPECIAL["sep"]
        types[p,n:n+m+1]=1;mask[p,:n+m+1]=1
    return {"input_ids":torch.as_tensor(ids,device=device),"token_type_ids":torch.as_tensor(types,device=device),
        "attention_mask":torch.as_tensor(mask,device=device)}

def content_groups(docs):
    groups=np.empty(len(docs["ids"]),np.int32);seen={}
    for i,(row,size) in enumerate(zip(docs["ids"],docs["len"])):
        value=hashlib.sha256(row[:size].tobytes()).digest()
        if value not in seen: seen[value]=len(seen)
        groups[i]=seen[value]
    return groups

def validate_pool(pool,count,width,catalog=50000,padding=False):
    require(pool.shape==(count,width) and np.issubdtype(pool.dtype,np.integer)
        and pool.min()>=(-1 if padding else 0) and pool.max()<catalog)
    require(all(len(np.unique(row[row>=0]))==int((row>=0).sum()) for row in pool))

def swc_first100(pool,ranks):
    require(set(ranks)=={"sparse_rank","word_rank","category_rank"})
    valid=pool>=0;score=np.zeros(pool.shape,np.float64)
    for name,key in (("sparse","sparse_rank"),("word","word_rank"),("category","category_rank")):
        rank=ranks[key];require(rank.shape==pool.shape and np.issubdtype(rank.dtype,np.integer)
            and rank.min()>=-1 and rank.max()<(800 if key=="sparse_rank" else 600) and bool((rank[~valid]==-1).all()))
        score+=SELECTOR["weights"][name]*np.where(rank>=0,1./(31+np.maximum(rank,0)),0.)
    score[~valid]=-np.inf
    selected=np.take_along_axis(pool,np.argsort(-score,axis=1,kind="stable")[:,:100],1)
    require(bool((selected>=0).all()));return selected.astype(np.int32)

def sample_negatives(top32,gold,groups,seed=42):
    require(top32.shape==(len(gold),32) and gold.ndim==1)
    out=np.empty((len(gold),7),np.int32);rng=np.random.default_rng(seed)
    for i,(row,label) in enumerate(zip(top32,gold)):
        eligible=row[(row!=label)&(groups[row]!=groups[label])]
        require(len(np.unique(eligible))==len(eligible) and len(eligible)>=7)
        out[i]=rng.choice(eligible,7,replace=False)
    return out

def source_rrf(scores):
    require(scores.ndim==2 and scores.shape[1]==100 and np.isfinite(scores).all(),6)
    order=np.argsort(-scores,axis=1,kind="stable");rank=np.empty_like(order)
    np.put_along_axis(rank,order,np.broadcast_to(np.arange(100),order.shape),1)
    return (1./(31+rank)).astype(np.float32)

def fused_scores(parent,incumbent,shortlist,scores):
    require(parent.shape==incumbent.shape and len(parent)==len(shortlist)==len(scores)
        and np.isfinite(incumbent[parent>=0]).all() and np.isneginf(incumbent[parent<0]).all())
    terms=source_rrf(scores);result=incumbent.copy()
    for i,row in enumerate(parent):
        columns={int(v):j for j,v in enumerate(row) if v>=0}
        require(len(columns)==int((row>=0).sum()) and all(int(v) in columns for v in shortlist[i]))
        require(len(np.unique(shortlist[i]))==100)
        for product,term in zip(shortlist[i],terms[i]): result[i,columns[int(product)]]+=term
    return result

def recall(pool,scores,gold,k=10):
    require(pool.shape==scores.shape and len(pool)==len(gold))
    top=np.take_along_axis(pool,np.argsort(-scores,axis=1,kind="stable")[:,:k],1)
    return float(np.any(top==gold[:,None],axis=1).mean())

def grouped_loss(logits):
    require(logits.numel()%8==0 and bool(torch.isfinite(logits).all()),6)
    logits=logits.float().reshape(-1,8)
    return F.cross_entropy(logits,torch.zeros(len(logits),dtype=torch.long,device=logits.device))

def choose_epoch(history,baseline):
    require(len(history)==2 and [x["epoch"] for x in history]==[0,1]
        and all(type(x["fused_r10"]) in (float,int) and 0<=x["fused_r10"]<=1 for x in history))
    best=max(history,key=lambda x:x["fused_r10"])
    return best["epoch"],best["fused_r10"]>baseline

def load_split_proof(root):
    root=Path(root);manifest=bound_json(root/"input_manifest.json",INPUT_MANIFEST_SHA)
    require(signature(manifest)==INPUT_FINGERPRINT and manifest["audit_included"] is False)
    for name in ("order.npz","labels.npz"): verify(root/name,manifest["files"][name])
    with np.load(root/"order.npz",allow_pickle=False) as z:
        require(set(z.files)=={s+"_ids" for s in COUNTS});order={s:z[s+"_ids"] for s in COUNTS}
    with np.load(root/"labels.npz",allow_pickle=False) as z:
        require(set(z.files)=={"fit_labels","dev_labels"});gold={s:z[s+"_labels"] for s in ("fit","dev")}
    for split,count in COUNTS.items(): require(order[split].shape==(count,) and len(np.unique(order[split]))==count)
    for split in gold:
        require(gold[split].shape==(COUNTS[split],) and np.issubdtype(gold[split].dtype,np.integer)
            and gold[split].min()>=0 and gold[split].max()<COUNTS["products"])
    require(np.intersect1d(gold["fit"],gold["dev"]).size==0 and np.intersect1d(order["fit"],order["dev"]).size==0)
    proof={"input_manifest_sha256":INPUT_MANIFEST_SHA,"input_fingerprint":INPUT_FINGERPRINT,
        "split_hash":manifest["e5_meta"]["split_hash"],"seed":42,
        "order_sha256":{s:signature(v.astype(str).tolist()) for s,v in order.items()},
        "labels_sha256":{s:array_sha(v) for s,v in gold.items()},"data_hashes":manifest["data_hashes"]}
    return order,gold,proof

def load_rank_pack(path,digest,order,split_proof):
    path=Path(path);manifest=bound_json(path,digest)
    require(manifest["version"]==1 and manifest["kind"]=="frozen_swc_rank_pack_v1"
        and manifest["selector"]==SELECTOR and manifest["candidate_selector_sha256"]==signature(SELECTOR)
        and manifest["gold_used_for_generation"] is False and manifest["heldout_labels_used"] is False
        and manifest["audit_used"] is False and manifest["split_proof"]==split_proof
        and set(manifest["files"])=={"fit.npz","dev.npz","test.npz"}
        and set(manifest["parent_models"])=={"sparse","word","category"}
        and bool(manifest["source_hashes"]) and all(valid_sha(v) for v in manifest["source_hashes"].values()))
    for item in manifest["parent_models"].values():
        require(set(item)=={"identity_sha256","files"} and valid_sha(item["identity_sha256"]) and item["files"])
        for proof in item["files"]: verify(proof["path"],proof)
    values={}
    for split in ("fit","dev","test"):
        file=path.parent/(split+".npz");verify(file,manifest["files"][file.name])
        with np.load(file,allow_pickle=False) as z:
            expected={"pool","query_ids","sparse_rank","word_rank","category_rank","first100"}
            if split=="fit": expected.add("top32")
            require(set(z.files)==expected);value={n:z[n] for n in z.files}
        require(np.array_equal(value["query_ids"].astype(str),order[split].astype(str)))
        validate_pool(value["pool"],COUNTS[split],600,padding=True)
        validate_pool(value["first100"],COUNTS[split],100)
        for i,parent in enumerate(value["pool"]):
            valid=parent>=0;n=int(valid.sum())
            for key in ("word_rank","category_rank"):
                require(np.array_equal(np.sort(value[key][i,valid]),np.arange(n)))
            sparse=value["sparse_rank"][i,valid];sparse=sparse[sparse>=0]
            require(len(np.unique(sparse))==len(sparse))
        computed=swc_first100(value["pool"],{n:value[n] for n in ("sparse_rank","word_rank","category_rank")})
        require(np.array_equal(computed,value["first100"]))
        if split=="fit":
            validate_pool(value["top32"],COUNTS[split],32);require(np.array_equal(value["top32"],computed[:,:32]))
        values[split]=value
    return values,manifest

class Silent:
    def write(self,text): return len(text)
    def flush(self): pass

def source_closure(directory,entry):
    directory=Path(directory);pending=[entry];found={}
    while pending:
        name=pending.pop()
        if name in found: continue
        require(Path(name).name==name and name.endswith(".py"));path=directory/name
        text=path.read_text(encoding="utf-8-sig");found[name]=sha(path)
        for node in ast.walk(ast.parse(text)):
            imports=[a.name for a in node.names] if isinstance(node,ast.Import) else ([node.module] if isinstance(node,ast.ImportFrom) and node.module else [])
            for imported in imports:
                candidate=imported.split(".")[0]+".py"
                if (directory/candidate).is_file(): pending.append(candidate)
    return found

def frozen_parallel(spec):
    directory=Path(spec["source_dir"]).resolve();expected=spec["source_hashes"]
    closure=source_closure(directory,"gpu_parallel_dense_fusion.py")
    require(closure["gpu_parallel_dense_fusion.py"]==PARALLEL_SHA
        and all(expected.get(k)==v for k,v in closure.items()))
    for name,digest in expected.items(): require(sha(safe_child(directory,name))==digest)
    previous=list(sys.path);sys.path.insert(0,str(directory))
    try:
        loader=importlib.util.spec_from_file_location("_l12_frozen_parallel",directory/"gpu_parallel_dense_fusion.py")
        module=importlib.util.module_from_spec(loader)
        with contextlib.redirect_stdout(Silent()),contextlib.redirect_stderr(Silent()): loader.loader.exec_module(module)
    finally: sys.path[:]=previous
    for name in closure:
        loaded=sys.modules.get(Path(name).stem)
        if loaded is not None and getattr(loaded,"__file__",None) is not None:
            require(Path(loaded.__file__).resolve()==(directory/name).resolve())
    require(all(expected.get(k)==v for k,v in module.code_hashes().items()))
    return module

def freeze_incumbent(spec,data_dir,rank_pack,rank_manifest,order,gold):
    recipe=bound_json(spec["recipe"]["path"],spec["recipe"]["sha256"])
    receipt=bound_json(spec["dev_receipt"]["path"],spec["dev_receipt"]["sha256"])
    module=frozen_parallel(spec);module.validate_recipe(recipe)
    require(receipt==module.receipt_for(recipe))
    if recipe["accepted"] is not True:
        require(recipe["weights"]["dual"]==recipe["weights"]["query_full"]==0 and recipe["dev_recall_at_10"]==.711)
    outputs={};proofs={}
    for split in ("dev","test"):
        raw=dict(spec["arguments"][split]);raw["data_dir"]=str(data_dir);raw["chunk"]=64
        for name in ("dual_scores","dual_selection","dual_parity","query_full_scores","query_full_selection","query_full_parity"):
            raw.setdefault(name,None)
        args=argparse.Namespace(**{k:(Path(v) if isinstance(v,str) else v) for k,v in raw.items()})
        with contextlib.redirect_stdout(Silent()),contextlib.redirect_stderr(Silent()):
            pool,ids,terms,provenance,input_receipt=module.inputs(args,split)
            rp,rids,ranks,parent_identity,pool_meta=module.eight.seven.mf.grf.inputs(args,split)
        require(rank_manifest["parent_models"]["word"]["identity_sha256"]==parent_identity["word_model_sha256"]
            and rank_manifest["parent_models"]["category"]["identity_sha256"]==parent_identity["category_manifest_sha256"]
            and rank_manifest["parent_models"]["sparse"]["identity_sha256"]==pool_meta["sparse_fingerprint"]
            and all(spec["source_hashes"].get(k)==v for k,v in rank_manifest["source_hashes"].items()))
        require(provenance==recipe["provenance"] and np.array_equal(pool,rank_pack[split]["pool"])
            and list(map(str,ids))==order[split].astype(str).tolist() and np.array_equal(rp,pool))
        for name,rank in zip(("sparse_rank","word_rank","category_rank"),ranks):
            require(np.array_equal(rank,rank_pack[split][name]))
        require(np.array_equal(swc_first100(pool,dict(zip(("sparse_rank","word_rank","category_rank"),ranks))),rank_pack[split]["first100"]))
        if split=="dev": require(input_receipt==recipe["dev_inputs"])
        require(set(terms).issubset(recipe["weights"]))
        scores=sum(recipe["weights"][name]*value for name,value in terms.items() if recipe["weights"][name])
        require(isinstance(scores,np.ndarray));scores=np.where(pool>=0,scores,-np.inf).astype(np.float32)
        if split=="dev": require(abs(recall(pool,scores,gold["dev"])-recipe["dev_recall_at_10"])<1e-12)
        outputs[split]={"pool":pool,"scores":scores,"query_ids":order[split]};proofs[split]=input_receipt
    require(bound_json(spec["recipe"]["path"],spec["recipe"]["sha256"])==recipe
        and bound_json(spec["dev_receipt"]["path"],spec["dev_receipt"]["sha256"])==receipt)
    identity={"version":1,"policy":"frozen_parallel_dense_selection_v1","engine_sha256":PARALLEL_SHA,
        "recipe_sha256":spec["recipe"]["sha256"],"dev_receipt_sha256":spec["dev_receipt"]["sha256"],
        "recipe_fingerprint":recipe["fingerprint"],"fixed_weights":recipe["weights"],"term_order":list(terms),
        "dev_r10":recipe["dev_recall_at_10"],"source_hashes":spec["source_hashes"],"input_receipts":proofs,
        "parallel_plan_sha256":recipe["plan_sha256"],"parallel_grid_amendment_sha256":recipe["grid_amendment_sha256"],
        "audit_used":False,"test_tuning":False,"new_weight":1.}
    return outputs,identity

def prepare(args):
    """CPU-only processing. This function is never called by import or self-test."""
    verify_plan();dependency_pins();request=bound_json(args.request,args.request_sha)
    require(set(request)=={"version","data_dir","split_dir","rank_pack","l12_assets","incumbent"}
        and request["version"]==1)
    data=Path(request["data_dir"]);split_dir=Path(request["split_dir"])
    rank_spec=request["rank_pack"];asset=request["l12_assets"];snapshot=Path(asset["directory"])
    root=empty_output(args.output,(data,split_dir,Path(rank_spec["manifest"]),snapshot,args.request))
    order,gold,split_proof=load_split_proof(split_dir)
    require(set(split_proof["data_hashes"])=={"catalog.json","train_gold.json","test_queries.json"})
    for name,digest in split_proof["data_hashes"].items(): require(sha(data/name)==digest)
    ranks,rank_manifest=load_rank_pack(rank_spec["manifest"],rank_spec["sha256"],order,split_proof)
    metadata=bound_json(asset["metadata"],asset["sha256"]);validate_asset_metadata(snapshot,metadata)
    from transformers import AutoTokenizer
    from transformers.utils import logging
    logging.set_verbosity_error()
    with contextlib.redirect_stdout(Silent()),contextlib.redirect_stderr(Silent()):
        tokenizer=AutoTokenizer.from_pretrained(snapshot,local_files_only=True)
    compatibility=tokenizer_proof(snapshot,metadata,asset["sha256"],tokenizer)
    incumbent,incumbent_identity=freeze_incumbent(request["incumbent"],data,ranks,rank_manifest,order,gold)
    catalog=read(data/"catalog.json");train=read(data/"train_gold.json");test=read(data/"test_queries.json")
    require(len(catalog)==COUNTS["products"] and len(train)==COUNTS["fit"]+2*COUNTS["dev"] and len(test)==COUNTS["test"])
    require([str(x["item_id"]) for x in catalog]==order["products"].astype(str).tolist()
        and [str(x["query_id"]) for x in test]==order["test"].astype(str).tolist())
    wanted=set(order["fit"].astype(str))|set(order["dev"].astype(str));selected={}
    # Only query ID is inspected for excluded records; their labels/reviews are not used.
    for row in train:
        key=str(row["query_id"])
        if key in wanted:
            require(key not in selected);selected[key]=row
    require(set(selected)==wanted);del train
    docs=pack_documents(catalog,tokenizer);validate_tokens(docs,True);groups=content_groups(docs)
    atomic_npz(root/"documents.npz",**docs)
    for split in ("fit","dev","test"):
        records=test if split=="test" else [selected[str(key)] for key in order[split]]
        if split!="test": require(all(str(row["item_id"])==str(order["products"][label]) for row,label in zip(records,gold[split])))
        packed=pack_queries(records,tokenizer);validate_tokens(packed)
        packed.update(query_ids=order[split],candidates=ranks[split]["first100"])
        if split!="test": packed["labels"]=gold[split].astype(np.int32)
        if split=="fit":
            packed["top32"]=ranks[split]["top32"]
            packed["negatives"]=sample_negatives(packed["top32"],packed["labels"],groups)
        atomic_npz(root/(split+".npz"),**packed)
        emit(prepared_split=("fit","dev","test").index(split),count=len(records))
    for split in ("dev","test"): atomic_npz(root/("incumbent_"+split+".npz"),**incumbent[split])
    atomic_npz(root/"order.npz",**{s+"_ids":value for s,value in order.items()})
    atomic_json(root/"compatibility.json",compatibility);atomic_json(root/"incumbent.json",incumbent_identity)
    # Preserve exact PM metadata bytes as a hash-verifiable asset proof, not a new fetch.
    require(sha(asset["metadata"])==asset["sha256"])
    (root/"model_metadata.json").write_bytes(Path(asset["metadata"]).read_bytes())
    files={p.name:record(p) for p in root.iterdir() if p.is_file()}
    body={"version":1,"kind":"ce_l12_prepared_v1","code_sha256":sha(Path(__file__)),"plan_sha256":PLAN_SHA,
        "request_sha256":args.request_sha,"rank_pack_manifest_sha256":rank_spec["sha256"],"split_proof":split_proof,
        "selector_sha256":signature(SELECTOR),"packing":PACKING,"counts":COUNTS,
        "model_metadata_sha256":asset["sha256"],"tokenizer_proof_sha256":files["compatibility.json"]["sha256"],
        "incumbent_sha256":files["incumbent.json"]["sha256"],"files":files,
        "rank_pack_source_hashes":rank_manifest["source_hashes"],"parent_models":rank_manifest["parent_models"],
        "fresh_l12_arrays":True,"audit_used":False,"test_labels":False,"heldout_labels_used_for_negatives":False,"pins":PINS}
    # Parent files and the request are rechecked after all private CPU processing.
    bound_json(args.request,args.request_sha);bound_json(rank_spec["manifest"],rank_spec["sha256"])
    for item in rank_manifest["parent_models"].values():
        for proof in item["files"]: verify(proof["path"],proof)
    for name,digest in split_proof["data_hashes"].items(): require(sha(data/name)==digest)
    for name,digest in request["incumbent"]["source_hashes"].items(): require(sha(safe_child(request["incumbent"]["source_dir"],name))==digest)
    atomic_json(root/"prepared.json",{**body,"fingerprint":signature(body)})
    emit(preparation_complete=1,fit_count=COUNTS["fit"],dev_count=COUNTS["dev"],test_count=COUNTS["test"])

PREPARED_FILES={"documents.npz","fit.npz","dev.npz","test.npz","order.npz","incumbent_dev.npz",
    "incumbent_test.npz","compatibility.json","incumbent.json","model_metadata.json"}

def load_prepared(root,digest):
    root=Path(root);manifest=bound_json(root/"prepared.json",digest);body=dict(manifest);fingerprint=body.pop("fingerprint")
    require(signature(body)==fingerprint and body["version"]==1 and body["kind"]=="ce_l12_prepared_v1"
        and body["code_sha256"]==sha(Path(__file__)) and body["plan_sha256"]==PLAN_SHA
        and body["packing"]==PACKING and body["counts"]==COUNTS and body["selector_sha256"]==signature(SELECTOR)
        and body["fresh_l12_arrays"] is True and body["audit_used"] is False and body["test_labels"] is False
        and body["heldout_labels_used_for_negatives"] is False and set(body["files"])==PREPARED_FILES and body["pins"]==PINS)
    for name,item in body["files"].items(): verify(safe_child(root,name),item)
    metadata=read(root/"model_metadata.json");compatibility=read(root/"compatibility.json")
    require(sha(root/"model_metadata.json")==body["model_metadata_sha256"]==compatibility["model_metadata_sha256"]
        and sha(root/"compatibility.json")==body["tokenizer_proof_sha256"])
    validate_tokenizer_proof(compatibility,metadata)
    require(metadata["model"]==MODEL and metadata["revision"]==REVISION
        and metadata["files"]["model.safetensors"]=={"sha256":WEIGHTS_SHA,"size":WEIGHTS_SIZE})
    with np.load(root/"order.npz",allow_pickle=False) as z: order={s:z[s+"_ids"] for s in COUNTS}
    proof=body["split_proof"]
    require(proof["input_manifest_sha256"]==INPUT_MANIFEST_SHA and proof["input_fingerprint"]==INPUT_FINGERPRINT
        and proof["seed"]==42 and valid_sha(proof["split_hash"]))
    for split,n in COUNTS.items():
        require(order[split].shape==(n,) and len(np.unique(order[split]))==n
            and signature(order[split].astype(str).tolist())==proof["order_sha256"][split])
    with np.load(root/"documents.npz",allow_pickle=False) as z:
        require(set(z.files)=={"ids","len"});docs={k:z[k] for k in z.files}
    validate_tokens(docs,True);require(len(docs["ids"])==COUNTS["products"]);groups=content_groups(docs)
    values={};incumbents={}
    for split in ("fit","dev","test"):
        with np.load(root/(split+".npz"),allow_pickle=False) as z:
            keys={"q_ids","q_len","q_boundaries","query_ids","candidates"}
            if split!="test": keys.add("labels")
            if split=="fit": keys|={"top32","negatives"}
            require(set(z.files)==keys);value={k:z[k] for k in z.files}
        validate_tokens(value);require(len(value["q_ids"])==COUNTS[split] and np.array_equal(value["query_ids"],order[split]))
        validate_pool(value["candidates"],COUNTS[split],100)
        if split!="test":
            require(value["labels"].shape==(COUNTS[split],) and value["labels"].min()>=0
                and value["labels"].max()<COUNTS["products"] and array_sha(value["labels"])==proof["labels_sha256"][split])
        if split=="fit":
            validate_pool(value["top32"],COUNTS[split],32);validate_pool(value["negatives"],COUNTS[split],7)
            require(np.array_equal(value["top32"],value["candidates"][:,:32])
                and np.array_equal(value["negatives"],sample_negatives(value["top32"],value["labels"],groups)))
        if split!="fit":
            with np.load(root/("incumbent_"+split+".npz"),allow_pickle=False) as z:
                require(set(z.files)=={"pool","scores","query_ids"});inc={k:z[k] for k in z.files}
            validate_pool(inc["pool"],COUNTS[split],600,padding=True)
            require(inc["scores"].shape==inc["pool"].shape and inc["scores"].dtype==np.float32
                and np.isfinite(inc["scores"][inc["pool"]>=0]).all() and np.isneginf(inc["scores"][inc["pool"]<0]).all()
                and np.array_equal(inc["query_ids"],order[split]))
            require(all(set(row).issubset(set(parent)) for row,parent in zip(value["candidates"],inc["pool"])))
            incumbents[split]=inc
        values[split]=value
    require(np.intersect1d(values["fit"]["labels"],values["dev"]["labels"]).size==0)
    incumbent=read(root/"incumbent.json")
    require(sha(root/"incumbent.json")==body["incumbent_sha256"] and incumbent["engine_sha256"]==PARALLEL_SHA
        and incumbent["new_weight"]==1 and incumbent["audit_used"] is False and incumbent["test_tuning"] is False
        and abs(recall(incumbents["dev"]["pool"],incumbents["dev"]["scores"],values["dev"]["labels"])-incumbent["dev_r10"])<1e-12)
    return {"root":root,"manifest":manifest,"metadata":metadata,"compatibility":compatibility,"order":order,
        "docs":docs,"splits":values,"incumbents":incumbents,"incumbent":incumbent,"prepared_sha256":digest}

def optimizer_for(model,device):
    optimizer=torch.optim.AdamW(model.parameters(),lr=2e-5,weight_decay=.01)
    def rate(step): return (step+1)/25 if step<25 else max(0.,(250-step)/225)
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,rate)
    return optimizer,scheduler,torch.amp.GradScaler("cuda",enabled=device.type=="cuda")

def optimizer_update(model,optimizer,scaler,scheduler):
    scaler.unscale_(optimizer);norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
    old=scaler.get_scale();scaler.step(optimizer);scaler.update()
    applied=int(scaler.get_scale()>=old);finite=bool(torch.isfinite(norm))
    if applied:
        require(finite,6);scheduler.step()
    return {"applied":applied,"gradient_norm":float(norm) if finite else -1.,"gradient_nonfinite":int(not finite)}

def logits_for(model,inputs): return model(**inputs).logits.float().squeeze(-1)

def train_update(model,optimizer,scheduler,scaler,fit,docs,indices,device,rank=0,world=2,pad_to512=False):
    require(len(indices)==64 and world in (1,2) and 0<=rank<world)
    model.train();optimizer.zero_grad(set_to_none=True);accumulation=64//world;loss_sum=0.
    for micro in range(accumulation):
        q=int(indices[micro*world+rank]);di=np.r_[fit["labels"][q],fit["negatives"][q]]
        inputs=pair_inputs(fit,docs,np.repeat(q,8),di,device,pad_to512=pad_to512)
        context=model.no_sync() if hasattr(model,"no_sync") and micro+1<accumulation else contextlib.nullcontext()
        with context:
            with torch.autocast("cuda",dtype=torch.float16) if device.type=="cuda" else contextlib.nullcontext():
                loss=grouped_loss(logits_for(model,inputs))
            loss_sum+=float(loss.detach());scaler.scale(loss/accumulation).backward()
    update=optimizer_update(model,optimizer,scaler,scheduler)
    if distributed():
        status=torch.tensor([update["applied"],-update["applied"],scaler.get_scale(),-scaler.get_scale()],device=device,dtype=torch.float64)
        torch.distributed.all_reduce(status,op=torch.distributed.ReduceOp.MAX)
        require(status[0]==-status[1] and status[2]==-status[3],8)
    return {"loss":loss_sum/accumulation,**update}

def advance_attempt(state,applied):
    require(type(applied) is int and applied in (0,1) and state["cursor"]==state["attempted"]<250
        and state["applied"]+state["skipped"]==state["attempted"])
    state["cursor"]+=1;state["attempted"]+=1;state["applied"]+=applied;state["skipped"]+=1-applied
    state["consecutive_skips"]=0 if applied else state["consecutive_skips"]+1

def validate_training_state(state,scheduler):
    require(type(state["cursor"]) is int and state["cursor"]==state["attempted"]
        and 0<=state["cursor"]<=250 and 0<=state["applied"]<=state["attempted"]
        and state["skipped"]==state["attempted"]-state["applied"]
        and 0<=state["consecutive_skips"]<8 and scheduler.last_epoch==state["applied"])
    phase=state["phase"];require(phase in ("eval0","train","eval1","export","done"))
    expected={"eval0":0,"train":1,"eval1":1,"export":2,"done":2}[phase]
    require(len(state["history"])==expected and [x["epoch"] for x in state["history"]]==list(range(expected)))
    if phase=="eval0": require(state["cursor"]==0 and state["best"] is None)
    if phase in ("eval1","export","done"): require(state["cursor"]==250)
    if state["history"]: require(state["best"]==max(state["history"],key=lambda x:x["fused_r10"]))

def budget_estimate(training_seconds,inference_rates,remaining,attempts=250,inference_pairs=2385800,reserve=900.):
    require(len(training_seconds)==3 and len(inference_rates)==3 and all(math.isfinite(v) and v>0 for v in [*training_seconds,*inference_rates])
        and type(attempts) is int and 0<=attempts<=250 and type(inference_pairs) is int and inference_pairs>=0
        and math.isfinite(remaining) and math.isfinite(reserve) and reserve>=0)
    cold=float(training_seconds[0]) if attempts else 0.;steady=float(max(training_seconds[1:]));rate=float(min(inference_rates))
    estimate=cold+max(0,attempts-1)*steady+inference_pairs/rate+reserve
    return {"cold_step_seconds":cold,"steady_step_seconds":steady,"attempts_budgeted":attempts,
        "inference_pairs_budgeted":inference_pairs,"minimum_inference_pairs_per_second":rate,
        "reserve_seconds":reserve,"estimated_seconds":estimate,"remaining_seconds":remaining,"accepted":estimate<=remaining}

class Clock:
    def __init__(self,seconds=14400.,prior=0.): self.started=time.monotonic();self.seconds=seconds;self.prior=prior
    def elapsed(self): return self.prior+time.monotonic()-self.started

def distributed(): return torch.distributed.is_available() and torch.distributed.is_initialized()
def world_rank(): return torch.distributed.get_rank() if distributed() else 0
def world_size(): return torch.distributed.get_world_size() if distributed() else 1

def broadcast(value):
    if not distributed(): return value
    values=[value];torch.distributed.broadcast_object_list(values,src=0);return values[0]

def maximum(value,device):
    if not distributed(): return float(value)
    tensor=torch.tensor(float(value),device=device,dtype=torch.float64)
    torch.distributed.all_reduce(tensor,op=torch.distributed.ReduceOp.MAX);return float(tensor)

def budget_check(clock,device):
    if maximum(clock.elapsed(),device)>=clock.seconds: raise BudgetStop()

def save_clock(root,clock,identity):
    if world_rank()==0: atomic_json(root/"runtime_budget.json",{"identity_fingerprint":signature(identity),"elapsed":clock.elapsed()})

def save_state(root,model,optimizer,scheduler,scaler,state,identity,clock):
    local=rng_state();rngs=[None]*world_size()
    if distributed(): torch.distributed.all_gather_object(rngs,local)
    else: rngs=[local]
    if world_rank()==0:
        state["elapsed"]=clock.elapsed()
        atomic_torch(root/"last.pt",{"identity":identity,"model":base_model(model).state_dict(),
            "optimizer":optimizer.state_dict(),"scheduler":scheduler.state_dict(),"scaler":scaler.state_dict(),
            "rng_states":rngs,"state":state})
        save_clock(root,clock,identity)
        atomic_json(root/"progress.json",{k:state[k] for k in ("cursor","phase","elapsed","attempted","applied","skipped","consecutive_skips") if k in state})
    return broadcast(state)

def restore_state(path,model,optimizer,scheduler,scaler,identity,rank):
    value=torch.load(path,map_location="cpu",weights_only=False);require(value["identity"]==identity)
    base_model(model).load_state_dict(value["model"],strict=True);optimizer.load_state_dict(value["optimizer"])
    scheduler.load_state_dict(value["scheduler"]);scaler.load_state_dict(value["scaler"])
    require(len(value["rng_states"])==world_size());restore_rng(value["rng_states"][rank]);return value["state"]

def score_pairs(model,queries,docs,candidates,device,clock=None,root=None,key=None,pad_to512=False):
    """Independent local-module inference,64 pairs/GPU; one final score reduction."""
    require(candidates.ndim==2 and len(candidates)==len(queries["q_ids"]))
    n,k=candidates.shape;total=n*k;rank=world_rank();world=world_size();positions=np.arange(rank,total,world,dtype=np.int64)
    require(total%world==0);score=np.zeros(total,np.float32);base_model(model).eval()
    # Complete split caches are immutable and bind the exact checkpoint identity.
    if root is not None:
        path=root/"scores.npz";receipt=root/"scores.json"
        ready=broadcast(receipt.is_file() if rank==0 else None)
        if ready:
            if rank==0:
                proof=read(receipt);require(proof["key"]==key);verify(path,proof["file"])
                with np.load(path,allow_pickle=False) as z:
                    require(np.array_equal(z["pool"],candidates));cached=z["scores"]
                require(cached.shape==candidates.shape and np.isfinite(cached).all(),6)
            return cached if rank==0 else None
    with torch.inference_mode():
        for batch,start in enumerate(range(0,len(positions),64)):
            if clock is not None and batch%64==0: budget_check(clock,device)
            part=positions[start:start+64];qi=part//k;di=candidates[qi,part%k]
            inputs=pair_inputs(queries,docs,qi,di,device,pad_to512=pad_to512)
            with torch.autocast("cuda",dtype=torch.float16) if device.type=="cuda" else contextlib.nullcontext():
                values=logits_for(base_model(model),inputs).detach().cpu().numpy()
            require(np.isfinite(values).all(),6);score[part]=values
    if distributed():
        tensor=torch.as_tensor(score,device=device);torch.distributed.all_reduce(tensor);score=tensor.cpu().numpy()
    result=score.reshape(n,k)
    if root is not None and rank==0:
        root.mkdir(parents=True,exist_ok=True);atomic_npz(path,pool=candidates,scores=result)
        atomic_json(receipt,{"key":key,"file":record(path)})
    return result if rank==0 else None

def phase_metrics(bundle,scores):
    dev=bundle["splits"]["dev"];inc=bundle["incumbents"]["dev"]
    fused=fused_scores(inc["pool"],inc["scores"],dev["candidates"],scores)
    return {"fused_r10":recall(inc["pool"],fused,dev["labels"]),
        "ce_r10":recall(dev["candidates"],scores,dev["labels"]),
        "ce_r1":recall(dev["candidates"],scores,dev["labels"],1),
        "coverage":float(np.any(dev["candidates"]==dev["labels"][:,None],axis=1).mean())}

def validate_selection(root,selection,identity,bundle):
    require(read(root/"selection.json")==selection and selection["identity"]==identity
        and selection["audit_used"] is False and selection["test_tuning"] is False
        and selection["selection_biased_dev"] is True and selection["new_rrf_weight"]==1.
        and type(selection["attempted"]) is int and selection["attempted"]==250
        and type(selection["applied"]) is int and type(selection["skipped"]) is int
        and 0<=selection["applied"]<=250 and selection["skipped"]==250-selection["applied"]
        and selection["updates"]==selection["applied"] and selection["schedule_max_updates"]==250
        and selection["incumbent_sha256"]==bundle["manifest"]["incumbent_sha256"]
        and selection["baseline_r10"]==bundle["incumbent"]["dev_r10"])
    epoch,accepted=choose_epoch(selection["history"],selection["baseline_r10"])
    require(selection["selected_epoch"]==epoch and selection["accepted"] is accepted
        and selection["best"]==selection["history"][epoch]
        and selection["checkpoint_sha256"]==sha(root/"best_model.pt")
        and identity["code_sha256"]==sha(Path(__file__)) and identity["plan_sha256"]==PLAN_SHA
        and identity["prepared_sha256"]==bundle["prepared_sha256"]
        and identity["tokenizer_proof_sha256"]==bundle["manifest"]["tokenizer_proof_sha256"]
        and identity["incumbent_sha256"]==bundle["manifest"]["incumbent_sha256"]
        and identity["new_rrf_weight"]==1. and identity["effective_queries"]==64
        and identity["query_batch_attempts"]==identity["schedule_max_updates"]==250)

def export_scores(root,split,bundle,scores,selection,identity):
    validate_selection(root,selection,identity,bundle);require(selection["accepted"] is True)
    data=bundle["splits"][split];require(scores.shape==(COUNTS[split],100) and np.isfinite(scores).all(),6)
    cfg={"kind":"ce_l12_fixed_rrf_addition","version":1,"model":MODEL,"revision":REVISION,
        "base_weights_sha256":WEIGHTS_SHA,"code_sha256":identity["code_sha256"],"plan_sha256":PLAN_SHA,
        "prepared_sha256":bundle["prepared_sha256"],"prepared_fingerprint":bundle["manifest"]["fingerprint"],
        "tokenizer_proof_sha256":bundle["manifest"]["tokenizer_proof_sha256"],"packing":PACKING,
        "incumbent_sha256":bundle["manifest"]["incumbent_sha256"],"incumbent_recipe_sha256":bundle["incumbent"]["recipe_sha256"],
        "incumbent_dev_receipt_sha256":bundle["incumbent"]["dev_receipt_sha256"],"incumbent_engine_sha256":PARALLEL_SHA,
        "incumbent_fixed_weights":bundle["incumbent"]["fixed_weights"],"incumbent_input_receipts":bundle["incumbent"]["input_receipts"],
        "selector_sha256":signature(SELECTOR),"rank_pack_manifest_sha256":bundle["manifest"]["rank_pack_manifest_sha256"],
        "split_proof":bundle["manifest"]["split_proof"],"selected_epoch":selection["selected_epoch"],
        "selected_checkpoint_sha256":selection["checkpoint_sha256"],"selection_receipt_sha256":sha(root/"selection.json"),
        "new_rrf_weight":1.,"rank_offset":30,"topk":100,"similarity":"pretrained_relevance_logit"}
    cfg.update(attempted=selection["attempted"],applied=selection["applied"],skipped=selection["skipped"],schedule_max_updates=250)
    common={"query_ids":bundle["order"][split],"model_sha256":np.array(selection["checkpoint_sha256"]),
        "checkpoint_sha256":np.array(selection["checkpoint_sha256"]),
        "data_hashes_json":np.array(json.dumps(bundle["manifest"]["split_proof"]["data_hashes"],sort_keys=True))}
    atomic_npz(root/(split+"_scores.npz"),pool=data["candidates"],scores=scores,
        scoring_config_json=np.array(json.dumps(cfg,sort_keys=True)),**common)
    inc=bundle["incumbents"][split];fused=fused_scores(inc["pool"],inc["scores"],data["candidates"],scores)
    atomic_npz(root/("fused_"+split+"_scores.npz"),pool=inc["pool"],scores=fused,
        scoring_config_json=np.array(json.dumps({**cfg,"kind":"ce_l12_fixed_rrf_fused"},sort_keys=True)),**common)
    atomic_json(root/(split+"_export.json"),{"source":record(root/(split+"_scores.npz")),
        "fused":record(root/("fused_"+split+"_scores.npz")),"scoring_config":cfg,"test_labels_used":False})

def dependency_pins():
    import importlib.metadata
    for name,version in PINS.items():
        try: installed=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: raise Error(4)
        require(installed==version,4)
    return dict(PINS)

def model_for(snapshot,bundle,device):
    validate_asset_metadata(snapshot,bundle["metadata"],weights=True)
    from transformers import AutoModelForSequenceClassification
    from transformers.utils import logging
    logging.set_verbosity_error()
    model,info=AutoModelForSequenceClassification.from_pretrained(snapshot,local_files_only=True,
        attn_implementation="eager",output_loading_info=True)
    require(not info["missing_keys"] and not info["mismatched_keys"] and not info["unexpected_keys"] and model.config.num_labels==1)
    for p in model.parameters(): p.requires_grad_(True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False,"preserve_rng_state":True})
    return model.to(device)

def ddp_model(snapshot,bundle,device):
    model=model_for(snapshot,bundle,device)
    return torch.nn.parallel.DistributedDataParallel(model,device_ids=[device.index],broadcast_buffers=False)

def compare_pristine(model,device):
    digest=parameter_hash(model);values=[None]*world_size()
    if distributed(): torch.distributed.all_gather_object(values,digest)
    else: values=[digest]
    require(len(set(values))==1);return digest

def benchmark(root,model,bundle,device,identity,clock):
    path=root/"benchmark.json";ready=broadcast(path.is_file() if world_rank()==0 else None)
    if ready:
        result=broadcast(read(path) if world_rank()==0 else None)
        require(result["identity_fingerprint"]==signature(identity) and result["attempted"]==3
            and result["applied"]+result["skipped"]==3 and result["applied"]>0)
        return result
    optimizer,scheduler,scaler=optimizer_for(model,device);durations=[];order=np.random.default_rng(42).permutation(COUNTS["fit"]);applied=0
    for update in range(3):
        budget_check(clock,device);torch.cuda.synchronize(device);started=time.monotonic()
        values=train_update(model,optimizer,scheduler,scaler,bundle["splits"]["fit"],bundle["docs"],order[update*64:(update+1)*64],device,world_rank(),2,pad_to512=True)
        applied+=values["applied"]
        torch.cuda.synchronize(device);durations.append(maximum(time.monotonic()-started,device));save_clock(root,clock,identity)
    require(applied>0,8)  # A profile with no applied Adam step has not exercised optimizer allocation.
    rates=[];fit=bundle["splits"]["fit"];q={k:fit[k][:32] for k in ("q_ids","q_len","q_boundaries")}
    # 2048 real fit pairs/cycle, no dev labels or model-quality metric in the benchmark.
    candidates=fit["candidates"][:32,:64]
    for cycle in range(3):
        budget_check(clock,device);torch.cuda.synchronize(device);started=time.monotonic()
        values=score_pairs(model,q,bundle["docs"],candidates,device,clock,pad_to512=True)
        if world_rank()==0: atomic_npz(root/("benchmark_inference_"+str(cycle)+".npz"),scores=values)
        torch.cuda.synchronize(device);duration=maximum(time.monotonic()-started,device)
        rates.append(int(candidates.size)/duration);save_clock(root,clock,identity)
    result={"version":1,"identity_fingerprint":signature(identity),"attempted":3,"applied":applied,"skipped":3-applied,"training_seconds":durations,
        "inference_pairs_per_second":rates,"profile_fit_pairs_per_cycle":int(candidates.size),
        "eval_pairs_per_gpu_batch":64,"benchmark_pad_to512":True,"quality_metrics_computed":False}
    if world_rank()==0: atomic_json(path,result)
    del optimizer,scheduler,scaler
    return result

def remaining_inference_pairs(state):
    require(state["phase"] in ("eval0","train","eval1","export","done"))
    dev_epochs={"eval0":2,"train":1,"eval1":1,"export":0,"done":0}[state["phase"]]
    return dev_epochs*COUNTS["dev"]*100+(0 if state["phase"]=="done" else COUNTS["test"]*100)

def train(args):
    global STAGE
    verify_plan();require(0<args.max_seconds<=14400. and os.environ.get("WORLD_SIZE")=="2",2)
    clock=Clock(args.max_seconds);STAGE=1;pins=dependency_pins()
    require(torch.cuda.is_available() and torch.cuda.device_count()==2,5)
    rank=int(os.environ.get("RANK","-1"));local=int(os.environ.get("LOCAL_RANK","-1"))
    require(rank==local and rank in (0,1) and all("T4" in torch.cuda.get_device_name(i) for i in range(2)),5)
    os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8";torch.cuda.set_device(local)
    device=torch.device("cuda",local);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(4);torch.distributed.init_process_group("nccl")
    root=Path(args.run_dir).resolve()
    require(root!=Path(args.input_dir).resolve() and not root.is_relative_to(Path(args.input_dir).resolve())
        and root!=Path(args.model_dir).resolve() and not root.is_relative_to(Path(args.model_dir).resolve()),2)
    bundle=load_prepared(args.input_dir,args.prepared_sha)
    identity={"version":1,"code_sha256":sha(Path(__file__)),"plan_sha256":PLAN_SHA,"model":MODEL,"revision":REVISION,
        "base_weights_sha256":WEIGHTS_SHA,"prepared_sha256":args.prepared_sha,
        "prepared_fingerprint":bundle["manifest"]["fingerprint"],"tokenizer_proof_sha256":bundle["manifest"]["tokenizer_proof_sha256"],
        "incumbent_sha256":bundle["manifest"]["incumbent_sha256"],"world_size":2,"effective_queries":64,"query_batch_attempts":250,"schedule_max_updates":250,
        "pairs_per_gpu_microbatch":8,"accumulation":32,"eval_pairs_per_gpu_batch":64,"new_rrf_weight":1.,
        "torch":torch.__version__,"cuda":torch.version.cuda,"pins":pins,"max_seconds":args.max_seconds}
    if rank==0:
        root.mkdir(parents=True,exist_ok=True)
        if (root/"identity.json").exists(): require(read(root/"identity.json")==identity)
        else: require(not any(root.iterdir()));atomic_json(root/"identity.json",identity)
        prior=read(root/"runtime_budget.json")["elapsed"] if (root/"runtime_budget.json").exists() else 0.
        if (root/"runtime_budget.json").exists(): require(read(root/"runtime_budget.json")["identity_fingerprint"]==signature(identity))
    else: prior=None
    clock.prior=broadcast(prior);save_clock(root,clock,identity)
    state={"cursor":0,"phase":"eval0","history":[],"best":None,"elapsed":0.,"attempted":0,"applied":0,"skipped":0,"consecutive_skips":0}
    model=optimizer=scheduler=scaler=None
    try:
        STAGE=2;budget_check(clock,device);seed_all(42+rank)
        model=ddp_model(args.model_dir,bundle,device);pristine=compare_pristine(model,device)
        profile=benchmark(root,model,bundle,device,identity,clock)
        # Always discard benchmark weights and optimization state before evaluation/training.
        del model;torch.cuda.empty_cache();seed_all(42+rank);model=ddp_model(args.model_dir,bundle,device)
        require(compare_pristine(model,device)==pristine)
        optimizer,scheduler,scaler=optimizer_for(model,device);require(not optimizer.state);seed_all(42+rank)
        resume=broadcast((root/"last.pt").is_file() if rank==0 else None)
        if resume:
            state=restore_state(root/"last.pt",model,optimizer,scheduler,scaler,identity,rank)
            require(0<=state["cursor"]<=250 and clock.elapsed()>=state["elapsed"])
        validate_training_state(state,scheduler)
        estimate=budget_estimate(profile["training_seconds"],profile["inference_pairs_per_second"],
            args.max_seconds-maximum(clock.elapsed(),device),attempts=250-state["cursor"],inference_pairs=remaining_inference_pairs(state))
        if rank==0: atomic_json(root/"budget_estimate.json",estimate)
        if not estimate["accepted"]:
            if rank==0: emit(budget_rejected=1,estimated_seconds=estimate["estimated_seconds"],remaining_seconds=estimate["remaining_seconds"])
            return
        if rank==0: atomic_json(root/"reset_receipt.json",{"pristine_parameter_sha256":pristine,"benchmark_discarded":True,
            "fresh_optimizer_before_resume":True,"resume_restored":resume,"applied_at_resume":state["applied"],
            "rng_seed_base":42,"identity_fingerprint":signature(identity)})
        STAGE=3;order=np.random.default_rng(42).permutation(COUNTS["fit"])
        while state["phase"]!="done":
            budget_check(clock,device)
            if state["phase"] in ("eval0","eval1"):
                epoch=0 if state["phase"]=="eval0" else 1
                digest=compare_pristine(model,device)
                key={"identity_fingerprint":signature(identity),"epoch":epoch,"parameter_sha256":digest}
                scores=score_pairs(model,bundle["splits"]["dev"],bundle["docs"],bundle["splits"]["dev"]["candidates"],
                    device,clock,root/"eval"/str(epoch),key)
                if rank==0:
                    metrics={"epoch":epoch,**phase_metrics(bundle,scores)};state["history"].append(metrics)
                    if state["best"] is None or metrics["fused_r10"]>state["best"]["fused_r10"]:
                        atomic_torch(root/"best_model.pt",base_model(model).state_dict());atomic_npz(root/"best_dev.npz",scores=scores)
                        state["best"]=metrics;state["checkpoint_sha256"]=sha(root/"best_model.pt");state["best_dev_sha256"]=sha(root/"best_dev.npz")
                    state["phase"]="train" if epoch==0 else "export";emit(**metrics)
                state=broadcast(state);state=save_state(root,model,optimizer,scheduler,scaler,state,identity,clock)
            elif state["phase"]=="train":
                while state["cursor"]<250:
                    budget_check(clock,device);before=rng_state()
                    try:
                        values=train_update(model,optimizer,scheduler,scaler,bundle["splits"]["fit"],bundle["docs"],
                            order[state["cursor"]*64:(state["cursor"]+1)*64],device,rank,2)
                    except BudgetStop:
                        restore_rng(before);optimizer.zero_grad(set_to_none=True);raise
                    advance_attempt(state,values["applied"])
                    save_clock(root,clock,identity)
                    if rank==0: emit(attempted=state["attempted"],applied=state["applied"],skipped=state["skipped"],
                        loss=values["loss"],gradient_norm=values["gradient_norm"],gradient_nonfinite=values["gradient_nonfinite"])
                    require(state["consecutive_skips"]<8,8)
                    if state["cursor"]%25==0: state=save_state(root,model,optimizer,scheduler,scaler,state,identity,clock)
                state["phase"]="eval1";state=save_state(root,model,optimizer,scheduler,scaler,state,identity,clock)
            elif state["phase"]=="export":
                require(state["cursor"]==250)
                if rank==0:
                    epoch,accepted=choose_epoch(state["history"],bundle["incumbent"]["dev_r10"])
                    selection={"selected_epoch":epoch,"accepted":accepted,"baseline_r10":bundle["incumbent"]["dev_r10"],
                        "history":state["history"],"best":state["history"][epoch],"checkpoint_sha256":state["checkpoint_sha256"],
                        "updates":state["applied"],"attempted":state["attempted"],"applied":state["applied"],"skipped":state["skipped"],
                        "schedule_max_updates":250,"new_rrf_weight":1.,"audit_used":False,"test_tuning":False,"selection_biased_dev":True,
                        "identity":identity,"incumbent_sha256":bundle["manifest"]["incumbent_sha256"]}
                    atomic_json(root/"selection.json",selection);validate_selection(root,selection,identity,bundle)
                else: selection=None
                selection=broadcast(selection)
                if selection["accepted"]:
                    require(sha(root/"best_model.pt")==selection["checkpoint_sha256"])
                    base_model(model).load_state_dict(torch.load(root/"best_model.pt",map_location="cpu",weights_only=True),strict=True)
                    if rank==0:
                        require(sha(root/"best_dev.npz")==state["best_dev_sha256"])
                        with np.load(root/"best_dev.npz",allow_pickle=False) as z: scores=z["scores"]
                        export_scores(root,"dev",bundle,scores,selection,identity)
                    scores=score_pairs(model,bundle["splits"]["test"],bundle["docs"],bundle["splits"]["test"]["candidates"],device,clock,
                        root/"test",{"identity_fingerprint":signature(identity),"checkpoint_sha256":selection["checkpoint_sha256"]})
                    if rank==0: export_scores(root,"test",bundle,scores,selection,identity)
                state["phase"]="done";state=save_state(root,model,optimizer,scheduler,scaler,state,identity,clock)
                if rank==0:
                    atomic_json(root/"completion.json",{"identity":identity,"selection_sha256":sha(root/"selection.json"),
                        "accepted":selection["accepted"],"elapsed":clock.elapsed()})
                    emit(experiment_complete=1,accepted=int(selection["accepted"]),selected_epoch=selection["selected_epoch"])
    except BudgetStop:
        if model is not None and optimizer is not None:
            state=save_state(root,model,optimizer,scheduler,scaler,state,identity,clock)
        if rank==0:
            atomic_json(root/"budget_stop.json",{"elapsed":clock.elapsed(),"cursor":state["cursor"],"phase":state["phase"]})
            emit(budget_exhausted=1,stage=STAGE)
    finally:
        save_clock(root,clock,identity)
        if distributed(): torch.distributed.destroy_process_group()

def self_test():
    """Fabricated CPU fixtures only; never reads course data, weights or rank packs."""
    from unittest.mock import patch
    torch.set_num_threads(4);verify_plan();checks=0
    def rejects(call,code=None):
        nonlocal checks
        try: call()
        except Error as e:
            require(code is None or e.code==code);checks+=1
        else: require(False)
    class Tokenizer:
        vocab_size=30522
        cls_token_id,sep_token_id,pad_token_id,unk_token_id,mask_token_id=101,102,0,100,103
        def __len__(self): return self.vocab_size
        def __call__(self,texts,**kwargs):
            values=[[int(x)+200 for x in text.split() if x.isdigit()] for text in texts]
            if kwargs.get("truncation"): values=[x[:kwargs["max_length"]] for x in values]
            return {"input_ids":values}
    tok=Tokenizer();cpu=torch.device("cpu")
    long={"reviews":[{"text":" ".join(map(str,range(100)))} for _ in range(5)]}
    packed=pack_queries([long],tok);validate_tokens(packed)
    require(packed["q_len"][0]==351 and np.array_equal(packed["q_ids"][0,1:36],np.arange(200,235))
        and np.array_equal(packed["q_ids"][0,36:70],np.arange(266,300)));checks+=1
    docs=pack_documents([{"title":" ".join(map(str,range(180)))}],tok);validate_tokens(docs,True)
    inputs=pair_inputs(packed,docs,[0],[0],cpu)
    require(inputs["input_ids"].shape==(1,512) and int(inputs["token_type_ids"].sum())==161
        and inputs["input_ids"][0,-1]==102 and int(inputs["attention_mask"].sum())==512);checks+=1
    empty=pack_documents([{"title":""}],tok);validate_tokens(empty,True);checks+=1
    wrong={**packed,"q_boundaries":packed["q_boundaries"].copy()};wrong["q_boundaries"][0,-1]-=1
    rejects(lambda:validate_tokens(wrong))
    pool=np.tile(np.arange(600,dtype=np.int32),(2,1));ranks={n:pool.copy() for n in ("sparse_rank","word_rank","category_rank")}
    require(np.array_equal(swc_first100(pool,ranks),pool[:,:100]));checks+=1
    for sparse_max in (627,799):
        union={n:v.copy() for n,v in ranks.items()};union["sparse_rank"][:,0]=sparse_max
        require(swc_first100(pool,union).shape==(2,100));checks+=1
    union["sparse_rank"][:,0]=800;rejects(lambda:swc_first100(pool,union))
    tie={n:np.zeros_like(pool) for n in ranks};require(np.array_equal(swc_first100(pool,tie),pool[:,:100]));checks+=1
    rejects(lambda:validate_pool(np.zeros((2,100),np.int32),2,100))
    rejects(lambda:validate_pool(np.full((2,100),np.nan,np.float32),2,100))
    groups=np.arange(640,dtype=np.int32);groups[1]=groups[0]
    negatives=sample_negatives(pool[:,:32],np.array([0,1]),groups)
    require(not np.isin(negatives,[0,1]).any() and np.array_equal(negatives,sample_negatives(pool[:,:32],np.array([0,1]),groups)));checks+=1
    rejects(lambda:sample_negatives(pool[:1,:32],np.array([0]),np.zeros(640,np.int32)))
    estimate=budget_estimate([4.,2.,2.5],[300.,250.,280.],20000.)
    require(estimate["estimated_seconds"]==4+249*2.5+2385800/250+900
        and not budget_estimate([4.,2.,2.5],[300.,250.,280.],estimate["estimated_seconds"]-1)["accepted"]);checks+=1
    require(budget_estimate([999.,2.,3.],[250.]*3,900.,0,0)["estimated_seconds"]==900);checks+=1
    rejects(lambda:budget_estimate([1.,2.],[250.]*3,14400.))
    rejects(lambda:grouped_loss(torch.full((8,),float("inf"))))
    require(choose_epoch([{"epoch":0,"fused_r10":.75},{"epoch":1,"fused_r10":.75}],.5)==(0,True)
        and choose_epoch([{"epoch":0,"fused_r10":.5},{"epoch":1,"fused_r10":.5}],.5)==(0,False));checks+=1
    with tempfile.TemporaryDirectory(prefix="l12_source_closure_") as tmp:
        directory=Path(tmp);(directory/"a.py").write_text("import b\n");(directory/"b.py").write_text("x=1\n")
        closure=source_closure(directory,"a.py");require(set(closure)=={"a.py","b.py"});checks+=1
    class Tiny(nn.Module):
        def __init__(self,dropout=0.):
            super().__init__();self.embedding=nn.Embedding(30522,8);self.dropout=nn.Dropout(dropout);self.head=nn.Linear(8,1)
        def forward(self,input_ids,attention_mask,token_type_ids):
            values=self.dropout(self.embedding(input_ids));mask=attention_mask.unsqueeze(-1)
            pooled=(values*mask).sum(1)/mask.sum(1);return type("Out",(),{"logits":self.head(pooled)})()
    # Simulated AMP recovery: a skipped update neither moves weights nor advances LR.
    class OverflowScaler:
        def __init__(self): self.current=8.;self.skip=True
        def get_scale(self): return self.current
        def unscale_(self,optimizer): pass
        def step(self,optimizer):
            if not self.skip: optimizer.step()
        def update(self):
            if self.skip: self.current/=2
    probe=Tiny();op,sch,_=optimizer_for(probe,cpu);overflow=OverflowScaler();before=parameter_hash(probe);step=sch.last_epoch
    for p in probe.parameters(): p.grad=torch.full_like(p,float("inf"))
    skipped=optimizer_update(probe,op,overflow,sch)
    require(skipped["applied"]==0 and skipped["gradient_nonfinite"]==1 and skipped["gradient_norm"]==-1
        and parameter_hash(probe)==before and sch.last_epoch==step);checks+=1
    overflow.skip=False
    for p in probe.parameters(): p.grad=torch.ones_like(p)
    applied=optimizer_update(probe,op,overflow,sch)
    require(applied["applied"]==1 and sch.last_epoch==step+1 and parameter_hash(probe)!=before);checks+=1
    counters={"cursor":0,"attempted":0,"applied":0,"skipped":0,"consecutive_skips":0}
    advance_attempt(counters,0);advance_attempt(counters,1)
    require(counters=={"cursor":2,"attempted":2,"applied":1,"skipped":1,"consecutive_skips":0});checks+=1
    counters.update(phase="train",history=[{"epoch":0,"fused_r10":.5}],best={"epoch":0,"fused_r10":.5})
    validate_training_state(counters,sch);checks+=1
    rejects(lambda:validate_training_state({**counters,"applied":2},sch))
    with tempfile.TemporaryDirectory(prefix="l12_full_prepare_") as tmp,patch.dict(COUNTS,{"products":640,"fit":64,"dev":4,"test":6}):
        base=Path(tmp);data=base/"data";data.mkdir();rank_dir=base/"rank";rank_dir.mkdir();assets=base/"assets";assets.mkdir()
        catalog=[{"item_id":str(i),"title":str(i+1)} for i in range(640)]
        train_records=[{"query_id":"fit"+str(i),"item_id":str(i),"reviews":[{"text":str(i+1)} for _ in range(5)]} for i in range(64)]
        train_records+=[{"query_id":"dev"+str(i),"item_id":str(64+i),"reviews":[{"text":str(i+1)} for _ in range(5)]} for i in range(4)]
        # Excluded records intentionally have unusable labels/reviews; prepare must not touch them.
        train_records+=[{"query_id":"excluded"+str(i),"item_id":None,"reviews":None} for i in range(4)]
        test_records=[{"query_id":"test"+str(i),"reviews":[{"text":str(i+1)} for _ in range(5)]} for i in range(6)]
        for name,value in (("catalog.json",catalog),("train_gold.json",train_records),("test_queries.json",test_records)): atomic_json(data/name,value)
        order={"products":np.array([str(i) for i in range(640)]),"fit":np.array(["fit"+str(i) for i in range(64)]),
            "dev":np.array(["dev"+str(i) for i in range(4)]),"test":np.array(["test"+str(i) for i in range(6)])}
        gold={"fit":np.arange(64,dtype=np.int32),"dev":np.arange(64,68,dtype=np.int32)}
        split_proof={"input_manifest_sha256":INPUT_MANIFEST_SHA,"input_fingerprint":INPUT_FINGERPRINT,
            "split_hash":signature("synthetic split"),"seed":42,"order_sha256":{s:signature(v.tolist()) for s,v in order.items()},
            "labels_sha256":{s:array_sha(v) for s,v in gold.items()},"data_hashes":{n:sha(data/n) for n in ("catalog.json","train_gold.json","test_queries.json")}}
        # Exercise the real split-proof loader on a fully fabricated numeric directory.
        split_fixture=base/"synthetic_split";split_fixture.mkdir()
        atomic_npz(split_fixture/"order.npz",**{s+"_ids":v for s,v in order.items()})
        atomic_npz(split_fixture/"labels.npz",**{s+"_labels":v for s,v in gold.items()})
        input_fixture={"audit_included":False,"e5_meta":{"split_hash":split_proof["split_hash"]},
            "data_hashes":split_proof["data_hashes"],"files":{n:record(split_fixture/n) for n in ("order.npz","labels.npz")}}
        atomic_json(split_fixture/"input_manifest.json",input_fixture)
        with patch(__name__+".INPUT_MANIFEST_SHA",sha(split_fixture/"input_manifest.json")),patch(__name__+".INPUT_FINGERPRINT",signature(input_fixture)):
            split_order,split_gold,checked=load_split_proof(split_fixture)
            require(all(np.array_equal(split_order[s],order[s]) for s in order) and checked["seed"]==42
                and np.array_equal(split_gold["fit"],gold["fit"]));checks+=1
        parent=np.roll(np.arange(600,dtype=np.int32),-64);rank_values={};rank_files={}
        for split in ("fit","dev","test"):
            p=np.tile(parent,(COUNTS[split],1));r=np.tile(np.arange(600,dtype=np.int32),(COUNTS[split],1))
            value={"pool":p,"query_ids":order[split],"first100":p[:,:100],**{n:r for n in ranks}}
            if split=="fit": value["top32"]=p[:,:32]
            atomic_npz(rank_dir/(split+".npz"),**value);rank_files[split+".npz"]=record(rank_dir/(split+".npz"));rank_values[split]=value
        parent_file=base/"parent.bin";parent_file.write_bytes(b"fabricated immutable parent")
        parent_proof={"identity_sha256":sha(parent_file),"files":[{"path":str(parent_file),**record(parent_file)}]}
        rank_manifest={"version":1,"kind":"frozen_swc_rank_pack_v1","selector":SELECTOR,"candidate_selector_sha256":signature(SELECTOR),
            "gold_used_for_generation":False,"heldout_labels_used":False,"audit_used":False,"split_proof":split_proof,"files":rank_files,
            "parent_models":{n:parent_proof for n in ("sparse","word","category")},"source_hashes":{"gpu_postrank_subset.py":SELECTOR_SOURCE_SHA}}
        atomic_json(rank_dir/"rank_pack.json",rank_manifest)
        load_rank_pack(rank_dir/"rank_pack.json",sha(rank_dir/"rank_pack.json"),order,split_proof);checks+=1
        invalid_top=rank_values["fit"]["top32"].copy();invalid_top[:,0]=599
        atomic_npz(rank_dir/"fit.npz",**{**rank_values["fit"],"top32":invalid_top})
        invalid_manifest=copy.deepcopy(rank_manifest);invalid_manifest["files"]["fit.npz"]=record(rank_dir/"fit.npz")
        atomic_json(rank_dir/"bad_prefix.json",invalid_manifest)
        rejects(lambda:load_rank_pack(rank_dir/"bad_prefix.json",sha(rank_dir/"bad_prefix.json"),order,split_proof))
        atomic_npz(rank_dir/"fit.npz",**rank_values["fit"])
        require(record(rank_dir/"fit.npz")==rank_files["fit.npz"])
        altered=copy.deepcopy(rank_manifest);altered["heldout_labels_used"]=True;atomic_json(rank_dir/"bad.json",altered)
        rejects(lambda:load_rank_pack(rank_dir/"bad.json",sha(rank_dir/"bad.json"),order,split_proof))
        config={"model_type":"bert","hidden_size":384,"num_hidden_layers":12,"num_attention_heads":12,"intermediate_size":1536,
            "vocab_size":30522,"max_position_embeddings":512,"type_vocab_size":2,"num_labels":1}
        atomic_json(assets/"config.json",config)
        for name in TOKENIZER_FILES: (assets/name).write_bytes(b"fabricated asset, never a real tokenizer or vocabulary")
        metadata={"version":1,"model":MODEL,"revision":REVISION,"files":{n:record(assets/n) for n in ("config.json",*TOKENIZER_FILES)}}
        metadata["files"]["model.safetensors"]={"size":WEIGHTS_SIZE,"sha256":WEIGHTS_SHA};atomic_json(base/"model_metadata.json",metadata)
        proof=tokenizer_proof(assets,metadata,sha(base/"model_metadata.json"),tok);validate_tokenizer_proof(proof,metadata);checks+=1
        wrong=copy.deepcopy(proof);wrong["reuse_e5_arrays"]=True;rejects(lambda:validate_tokenizer_proof(wrong,metadata))
        bad_tok=Tokenizer();bad_tok.cls_token_id=0;rejects(lambda:tokenizer_proof(assets,metadata,sha(base/"model_metadata.json"),bad_tok))
        (assets/"tokenizer_config.json").write_bytes(b"changed incidental L12 asset")
        rejects(lambda:validate_asset_metadata(assets,metadata))
        (assets/"tokenizer_config.json").write_bytes(b"fabricated asset, never a real tokenizer or vocabulary")
        incumbent={}
        for split in ("dev","test"):
            scores=np.zeros(rank_values[split]["pool"].shape,np.float32);scores[:,200:210]=.01
            if split=="dev": scores[0,0]=1.;scores[1,1]=1.
            incumbent[split]={"pool":rank_values[split]["pool"],"scores":scores,"query_ids":order[split]}
        inc_identity={"version":1,"policy":"frozen_parallel_dense_selection_v1","engine_sha256":PARALLEL_SHA,
            "recipe_sha256":signature("synthetic recipe"),"dev_receipt_sha256":signature("synthetic receipt"),"dev_r10":.5,
            "audit_used":False,"test_tuning":False,"new_weight":1.,"fixed_weights":{"sparse":1.,"dual":1.,"query_full":1.},"input_receipts":{}}
        request={"version":1,"data_dir":str(data),"split_dir":str(base/"split-proof-not-real"),
            "rank_pack":{"manifest":str(rank_dir/"rank_pack.json"),"sha256":sha(rank_dir/"rank_pack.json")},
            "l12_assets":{"directory":str(assets),"metadata":str(base/"model_metadata.json"),"sha256":sha(base/"model_metadata.json")},
            "incumbent":{"source_dir":str(ROOT),"source_hashes":{"gpu_postrank_subset.py":SELECTOR_SOURCE_SHA}}}
        atomic_json(base/"request.json",request);prepared=base/"prepared";args=argparse.Namespace(request=base/"request.json",request_sha=sha(base/"request.json"),output=prepared)
        with patch(__name__+".load_split_proof",return_value=(order,gold,split_proof)),patch(__name__+".freeze_incumbent",return_value=(incumbent,inc_identity)),\
             patch("transformers.AutoTokenizer.from_pretrained",return_value=tok),contextlib.redirect_stdout(Silent()): prepare(args)
        bundle=load_prepared(prepared,sha(prepared/"prepared.json"));fit=bundle["splits"]["fit"];real_docs=bundle["docs"]
        require(bool(np.isin(fit["negatives"],gold["dev"]).any()) and "labels" not in bundle["splits"]["test"]);checks+=1
        seed_all(42);reference=Tiny();a=copy.deepcopy(reference);b=copy.deepcopy(reference);indices=np.arange(64)
        qi=np.repeat(indices,8);di=np.c_[fit["labels"],fit["negatives"]].ravel()
        grouped_loss(logits_for(reference,pair_inputs(fit,real_docs,qi,di,cpu))).backward()
        disabled=torch.amp.GradScaler("cuda",enabled=False);gradients=[]
        def capture(model,*rest):
            gradients.append([p.grad.clone() for p in model.parameters()]);return {"applied":1,"gradient_norm":0.,"gradient_nonfinite":0}
        with patch(__name__+".optimizer_update",side_effect=capture):
            for rank,model in enumerate((a,b)):
                opt,sched,_=optimizer_for(model,cpu);train_update(model,opt,sched,disabled,fit,real_docs,indices,cpu,rank,2)
        difference=max(float((p.grad-(g0+g1)/2).abs().max()) for p,g0,g1 in zip(reference.parameters(),*gradients))
        require(difference<1e-5);checks+=1
        # The real HF loading seam preserves a tiny randomly initialized classifier head.
        from transformers import BertConfig,BertForSequenceClassification
        bert=BertForSequenceClassification(BertConfig(vocab_size=30522,hidden_size=16,num_hidden_layers=1,
            num_attention_heads=2,intermediate_size=32,max_position_embeddings=512,num_labels=1))
        head=bert.classifier.weight.detach().clone();info={"missing_keys":[],"mismatched_keys":[],"unexpected_keys":[]}
        with patch(__name__+".validate_asset_metadata"),patch("transformers.AutoModelForSequenceClassification.from_pretrained",return_value=(bert,info)) as loader:
            actual=model_for(assets,bundle,cpu)
            require(loader.call_args.kwargs["local_files_only"] is True and torch.equal(actual.classifier.weight,head)
                and all(p.requires_grad for p in actual.parameters()))
        grouped_loss(logits_for(actual,pair_inputs(fit,real_docs,np.repeat([0,1],8),np.c_[fit["labels"][:2],fit["negatives"][:2]].ravel(),cpu))).backward()
        require(all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in actual.parameters()));checks+=1
        with patch(__name__+".validate_asset_metadata"),patch("transformers.AutoModelForSequenceClassification.from_pretrained",return_value=(bert,{**info,"missing_keys":["classifier.weight"]})):
            rejects(lambda:model_for(assets,bundle,cpu))
        # Exact dropout/optimizer/scheduler/RNG resume with the real update/checkpoint helpers.
        seed_all(43);one=Tiny(.2);two=copy.deepcopy(one);o1,s1,c1=optimizer_for(one,cpu);o2,s2,c2=optimizer_for(two,cpu);origin=rng_state()
        train_update(one,o1,s1,c1,fit,real_docs,indices,cpu,0,1);train_update(one,o1,s1,c1,fit,real_docs,indices,cpu,0,1);expected=parameter_hash(one)
        restore_rng(origin);train_update(two,o2,s2,c2,fit,real_docs,indices,cpu,0,1)
        run=base/"run";run.mkdir();identity={"code_sha256":sha(Path(__file__)),"plan_sha256":PLAN_SHA,"prepared_sha256":bundle["prepared_sha256"],
            "tokenizer_proof_sha256":bundle["manifest"]["tokenizer_proof_sha256"],"incumbent_sha256":bundle["manifest"]["incumbent_sha256"],
            "new_rrf_weight":1.,"effective_queries":64,"query_batch_attempts":250,"schedule_max_updates":250}
        saved=save_state(run,two,o2,s2,c2,{"cursor":1,"phase":"train","elapsed":0.},identity,Clock())
        resumed=Tiny(.2);o3,s3,c3=optimizer_for(resumed,cpu);restore_state(run/"last.pt",resumed,o3,s3,c3,identity,0)
        train_update(resumed,o3,s3,c3,fit,real_docs,indices,cpu,0,1)
        require(parameter_hash(resumed)==expected and saved["cursor"]==1 and s1.state_dict()==s3.state_dict());checks+=1
        rejects(lambda:restore_state(run/"last.pt",resumed,o3,s3,c3,{**identity,"plan_sha256":"0"*64},0))
        # Inference uses local modules and stamped cache; altered keys cannot silently reuse scores.
        score_model=Tiny();q=bundle["splits"]["dev"];cached=base/"score-cache"
        direct=score_pairs(score_model,q,real_docs,q["candidates"],cpu,root=cached,key={"k":1})
        again=score_pairs(score_model,q,real_docs,q["candidates"],cpu,root=cached,key={"k":1});require(np.array_equal(direct,again));checks+=1
        rejects(lambda:score_pairs(score_model,q,real_docs,q["candidates"],cpu,root=cached,key={"k":2}))
        test_scores=np.zeros((4,100),np.float32);test_scores[3,3]=-10
        epoch0=phase_metrics(bundle,test_scores);epoch1=phase_metrics(bundle,np.zeros((4,100),np.float32))
        require(epoch0["fused_r10"]==.75 and epoch1["fused_r10"]==1. and epoch1["coverage"]==1.);checks+=1
        atomic_torch(run/"best_model.pt",score_model.state_dict())
        selection={"selected_epoch":1,"accepted":True,"baseline_r10":.5,"history":[{"epoch":0,**epoch0},{"epoch":1,**epoch1}],
            "best":{"epoch":1,**epoch1},"checkpoint_sha256":sha(run/"best_model.pt"),"updates":249,
            "attempted":250,"applied":249,"skipped":1,"schedule_max_updates":250,"new_rrf_weight":1.,
            "audit_used":False,"test_tuning":False,"selection_biased_dev":True,"identity":identity,"incumbent_sha256":bundle["manifest"]["incumbent_sha256"]}
        atomic_json(run/"selection.json",selection)
        for split in ("dev","test"): export_scores(run,split,bundle,np.zeros((COUNTS[split],100),np.float32),selection,identity)
        with np.load(run/"dev_scores.npz",allow_pickle=False) as d,np.load(run/"test_scores.npz",allow_pickle=False) as t:
            require(str(d["scoring_config_json"])==str(t["scoring_config_json"])
                and json.loads(str(d["scoring_config_json"]))["new_rrf_weight"]==1.
                and str(d["model_sha256"])==str(t["checkpoint_sha256"]));checks+=1
        wrong=copy.deepcopy(selection);wrong["new_rrf_weight"]=.5;atomic_json(run/"selection.json",wrong)
        rejects(lambda:export_scores(run,"test",bundle,np.zeros((6,100),np.float32),wrong,identity))
        atomic_json(run/"selection.json",selection)
        (run/"best_model.pt").write_bytes(b"tampered checkpoint");rejects(lambda:validate_selection(run,selection,identity,bundle))
        # Prepared array tampering is rejected by the sealed manifest before any model call.
        with (prepared/"fit.npz").open("r+b") as f: f.seek(-1,2);f.write(b"x")
        rejects(lambda:load_prepared(prepared,bundle["prepared_sha256"]))
    # CLI dispatch is tested with execution functions stubbed, including refusal of implicit runs.
    for argv in ([],["train"],["prepare"],["unknown"],
                 ["train","--input-dir","synthetic","--prepared-sha","0"*64,"--model-dir","synthetic","--run-dir","synthetic-output","--max-seconds","14401"]):
        captured=io.StringIO()
        with patch(__name__+".train") as run,patch(__name__+".prepare") as prep,contextlib.redirect_stdout(captured):
            require(main(argv)==2 and not run.called and not prep.called)
        require(all(type(v) in (int,float) for v in json.loads(captured.getvalue()).values()));checks+=1
    with tempfile.TemporaryDirectory(prefix="l12_invalid_cli_") as tmp:
        output=Path(tmp)/"must-not-be-created"
        with contextlib.redirect_stdout(io.StringIO()):
            require(main(["train","--input-dir","synthetic","--prepared-sha","0"*64,"--model-dir","synthetic",\
                "--run-dir",str(output),"--max-seconds","14401"])==2)
        require(not output.exists());checks+=1
    with patch(__name__+".prepare") as prep:
        require(main(["prepare","--request","synthetic","--request-sha","0"*64,"--output","synthetic-output"])==0 and prep.call_count==1);checks+=1
    emit(self_test_passed=1,checks=checks,max_gradient_difference=difference)

def main(argv=None):
    global STAGE
    STAGE=0
    class NumericParser(argparse.ArgumentParser):
        def error(self,message): raise Error(2)
    try:
        parser=NumericParser();commands=parser.add_subparsers(dest="command",required=True,parser_class=NumericParser)
        p=commands.add_parser("self-test")
        p=commands.add_parser("prepare");p.add_argument("--request",type=Path,required=True);p.add_argument("--request-sha",required=True)
        p.add_argument("--output",type=Path,required=True)
        p=commands.add_parser("train");p.add_argument("--input-dir",type=Path,required=True);p.add_argument("--prepared-sha",required=True)
        p.add_argument("--model-dir",type=Path,default=os.environ.get("CE_L12_MODEL_DIR"));p.add_argument("--run-dir",type=Path,required=True)
        p.add_argument("--max-seconds",type=float,default=14400.)
        args=parser.parse_args(argv)
        if args.command=="self-test": os.environ["CUDA_VISIBLE_DEVICES"]="";self_test()
        elif args.command=="prepare":
            STAGE=1
            with contextlib.redirect_stderr(Silent()): prepare(args)
        else:
            require(args.model_dir is not None and 0<args.max_seconds<=14400.,2)
            with contextlib.redirect_stderr(Silent()): train(args)
        return 0
    except KeyboardInterrupt: emit(interrupted=1,stage=STAGE);return 130
    except Exception as error:
        code=getattr(error,"code",1)
        if "args" in locals() and args.command=="train" and STAGE>0:
            try:
                own=read(args.run_dir/"identity.json")
                require(own["code_sha256"]==sha(Path(__file__)) and own["plan_sha256"]==PLAN_SHA)
                atomic_json(args.run_dir/("error_rank"+os.environ.get("RANK","0")+".json"),{"error_code":code,"stage":STAGE,
                    "frames":[{"source":Path(frame.filename).name,"line":frame.lineno} for frame in traceback.extract_tb(error.__traceback__)]})
            except Exception: pass
        emit(error_code=code,stage=STAGE);return code

if __name__=="__main__": sys.exit(main())

