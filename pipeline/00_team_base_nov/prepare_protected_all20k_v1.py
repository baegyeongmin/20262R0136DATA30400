"""New final-training supplement: former DEV2000 + AUDIT2000, NO TEST.
Only Root/deputy executes actual private preparation. No text/IDs/tokens logged.
prepare --data-dir D --order-npz P --order-sha H --prepared-dir B5
 --prepared-sha H --tokenizer-dir PUBLIC --declaration J --declaration-sha H
 --output NEW. Runtime load_supplement(D,raw_manifest_sha) uses numerics only.
"""
from __future__ import annotations
import argparse, ast, hashlib, importlib.util, json, math, os, sys, tempfile
from pathlib import Path
sys.dont_write_bytecode=True
os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
ROOT=Path(__file__).resolve().parent
PREDECLARATION_SHA="9795c8f52d70bdb815538a6cbe564d179d52ec7bb7886e6789a4186e7657b069"
DELEGATION_SHA="b202f0be14b07726ef1c384cb027d089c677456817ec854f702e385b2a4569a4"
PREPARER=("prepare_multiview_evidence_v1.py","757b2763128090fa555e18f353e0c91d15658d09e618c254a3a2a69a54cebeef")
COMPANION=("prepare_ce_five_view_v1.py","8b226962371053274759aebbe26fdf88ac1797f6827e2ac3794b9d04f15459c9")
CORE=("gpu_large_warm_lora_v1.py","1203c0440bc9c8c36861c37ee96e906817aff4a903ed13851d41e1601d179d6c")
PREPARED_SHA="b5e8a5b91bac66f56b0a6870d85c9ef5076caaa81c6dbd972b545fa7e9295be9"
ORDER_SHA="ea184bafcecd6e712cf7df1adeafdd455c72724793ffe703d5157e069f2061a4"
DATA_HASHES={"catalog.json":"8862de3da0ad211eae04beff4dfeecabbc4ba68a346e014b63670bb9362f440d",
    "train_gold.json":"8802f520f524f430ab796fc15ab14bb6acc6f6d0c414573faf5258798df4c80c"}
MANIFEST="protected_all20k_supplement.json"
MAX_BYTES=64<<20
CONFIG={"kind":"protected_all20k_supplement_v1","version":1,"rows":4000,"dev_rows":2000,"audit_rows":2000,
    "total_training_rows":20000,"base_fit_rows":16000,"row_order":"sealed_fit_then_dev_then_audit",
    "query_packing":"original_1203_505","content_views":5,"content_length":192,"native_length":512,
    "dev_labels_used_for_training":True,"audit_labels_used_for_training":True,"test_labels_used":False,
    "test_data_read":False,"heldout_validation":False,"external_training_data":False,"max_bytes":MAX_BYTES}

class Error(Exception):
    def __init__(self,code=7): self.code=code
def need(v,code=7):
    if not v: raise Error(code)
def canonical(v): return json.dumps(v,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def signature(v): return hashlib.sha256(canonical(v)).hexdigest()
def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(8<<20),b""): h.update(b)
    return h.hexdigest()
def record(p):
    p=Path(p); need(p.is_file() and not any(x.is_symlink() for x in (p,*p.parents)),3)
    return {"sha256":sha(p),"size":p.stat().st_size}
def valid_sha(v): return type(v) is str and len(v)==64 and all(c in "0123456789abcdef" for c in v)
def verify(p,h):
    need(valid_sha(h),2); r=record(p); need(r["sha256"]==h); return r
def read(p): return json.loads(Path(p).read_text(encoding="utf-8-sig"),parse_constant=lambda _:need(False,6))
def emit(**v):
    need(all(type(x) in (int,float) and math.isfinite(x) for x in v.values()),6)
    print(json.dumps(v,sort_keys=True,allow_nan=False),flush=True)
def load_module(pair,alias):
    p=ROOT/pair[0]; verify(p,pair[1]); spec=importlib.util.spec_from_file_location(alias,p)
    m=importlib.util.module_from_spec(spec); sys.modules[alias]=m; spec.loader.exec_module(m); verify(p,pair[1]); return m
def pack_505(content,attention,prefix):
    # Exact pure approved function, without importing Torch/model code.
    import numpy as np
    path=ROOT/CORE[0]; verify(path,CORE[1])
    node=next(n for n in ast.parse(path.read_text(encoding="utf-8-sig")).body if isinstance(n,ast.FunctionDef) and n.name=="pack_505")
    scope={"np":np,"need":need}; exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),"exec"),scope)
    return scope["pack_505"](content,attention,prefix)
def original_indices(path):
    """Private local scan, one decoded provided row at a time; no content output."""
    text=Path(path).read_text(encoding="utf-8-sig"); decoder=json.JSONDecoder(); i=0; positions={}
    def whitespace(pos):
        while pos<len(text) and text[pos].isspace(): pos+=1
        return pos
    i=whitespace(i); need(i<len(text) and text[i]=="["); i+=1; first=True
    while True:
        i=whitespace(i); need(i<len(text))
        if text[i]=="]": i+=1; break
        if not first: need(text[i]==","); i=whitespace(i+1)
        row,end=decoder.raw_decode(text,i); need(type(row) is dict and "query_id" in row)
        key=str(row["query_id"]); need(key not in positions); positions[key]=len(positions)
        del row; i=end; first=False
    need(not text[i:].strip() and len(positions)==20000); return positions
def derive_audit_order(index,sealed,expected=2000):
    """EA184 contains no audit_ids: preserve original provided JSON row order."""
    fit=[str(x) for x in sealed["fit_ids"]]; dev=[str(x) for x in sealed["dev_ids"]]
    excluded=set(fit)|set(dev)
    need(len(excluded)==len(fit)+len(dev) and excluded<=set(index))
    audit=[key for key in index if key not in excluded]
    need(len(audit)==expected and len(set(audit))==expected and set(audit)|excluded==set(index))
    return audit
def validate(a,rows=4000):
    import numpy as np
    need(set(a)=={"ids","mask","gold","source_rows","former_split"})
    need(a["ids"].dtype==np.int32 and a["mask"].dtype==np.uint8 and a["ids"].shape==a["mask"].shape==(rows,512))
    need(((a["mask"]==0)|(a["mask"]==1)).all() and (a["mask"][:,1:]<=a["mask"][:,:-1]).all())
    need(((a["ids"]>=0)&(a["ids"]<30522)).all() and (a["ids"][a["mask"]==0]==0).all())
    n=a["mask"].sum(1); need(((n>=5)&(n<=509)).all())
    need((a["ids"][:,:3]==np.array([101,23032,1024],np.int32)).all() and (a["ids"][np.arange(rows),n.astype(int)-1]==102).all())
    need(a["gold"].dtype==np.int32 and a["gold"].shape==(rows,) and ((a["gold"]>=0)&(a["gold"]<50000)).all())
    need(a["source_rows"].dtype==np.int32 and np.array_equal(a["source_rows"],np.arange(16000,16000+rows,dtype=np.int32)))
    need(a["former_split"].dtype==np.uint8 and np.array_equal(a["former_split"],np.r_[np.zeros(rows//2,np.uint8),np.ones(rows-rows//2,np.uint8)]))
def load_supplement(directory,expected_sha):
    import numpy as np
    root=Path(directory); verify(root/MANIFEST,expected_sha); m=read(root/MANIFEST)
    need(m["version"]==1 and m["kind"]==CONFIG["kind"] and m["source_sha256"]==sha(__file__)
        and m["predeclaration_sha256"]==PREDECLARATION_SHA and m["delegated_by_sha256"]==DELEGATION_SHA
        and m["protocol"]==CONFIG and m["dev_native_bit_equal"] is True and m["dev_gold_bit_equal"] is True)
    need(m["data_hashes"]==DATA_HASHES and m["order_sha256"]==ORDER_SHA and m["prepared_sha256"]==PREPARED_SHA)
    need(m["source_rows_semantics"]=="canonical_fit_then_dev_then_audit_positions_NOT_original_json_indices"
        and m["audit_order_derivation"]=="provided_train_json_order_minus_sealed_fit_dev"
        and m["original_rows_exhaustive_permutation"] is True and m["provided_query_id_union_exhaustive"] is True
        and valid_sha(m["original_training_row_indices_sha256"]) and valid_sha(m["original_supplement_row_indices_sha256"]))
    need(set(m["files"])=={"supplement.npz"}); r=m["files"]["supplement.npz"]
    need(type(r["size"]) is int and 0<r["size"]<=MAX_BYTES and record(root/"supplement.npz")==r)
    with np.load(root/"supplement.npz",allow_pickle=False) as z: arrays={k:z[k].copy() for k in z.files}
    validate(arrays); return {"manifest":m,"supplement":arrays}
def prepare(args):
    import numpy as np
    need(args.declaration_sha==PREDECLARATION_SHA and args.order_sha==ORDER_SHA and args.prepared_sha==PREPARED_SHA)
    decl=read(args.declaration); verify(args.declaration,PREDECLARATION_SHA)
    need(decl["kind"]=="protected_all20k_final_predeclaration_v1" and decl["signed_by"]=="PM" and decl["delegated_by_sha256"]==DELEGATION_SHA)
    need(decl["data"]["dev_labels_used_for_training"] is True and decl["data"]["audit_labels_used_for_training"] is True
        and decl["data"]["heldout_validation"] is False and decl["data"]["test_labels_used"] is False)
    out=Path(args.output); need(not out.exists() and not any(x.is_symlink() for x in (out,*out.parents)),4)
    p=load_module(PREPARER,"_all20k_packing_preparer"); b=p.base_module()
    records={name:verify(Path(args.data_dir)/name,h) for name,h in DATA_HASHES.items()}
    records["order"]=verify(args.order_npz,ORDER_SHA)
    with np.load(args.order_npz,allow_pickle=False) as z:
        order={s:z[k].astype(str) for s,k in (("catalog","products_ids"),("fit","fit_ids"),("dev","dev_ids"))}
    index=original_indices(Path(args.data_dir)/"train_gold.json")
    order["audit"]=np.asarray(derive_audit_order(index,{"fit_ids":order["fit"],"dev_ids":order["dev"]}),dtype=str)
    for s,n in (("catalog",50000),("fit",16000),("dev",2000),("audit",2000)):
        need(order[s].shape==(n,) and len(set(order[s].tolist()))==n)
    all_ids=np.concatenate([order[s] for s in ("fit","dev","audit")]); need(len(set(all_ids.tolist()))==20000)
    need(set(index)==set(all_ids.tolist()))
    actual_original=np.asarray([index[key] for key in all_ids],dtype="<i4")
    need(np.array_equal(np.sort(actual_original),np.arange(20000,dtype=np.int32)))
    catalog=read(Path(args.data_dir)/"catalog.json"); need(len(catalog)==50000 and [str(r["item_id"]) for r in catalog]==order["catalog"].tolist())
    products={key:i for i,key in enumerate(order["catalog"])}; del catalog
    wanted=set(order["dev"].tolist())|set(order["audit"].tolist())
    selected=b.selected_train(Path(args.data_dir)/"train_gold.json",wanted)
    # Explicit NEW all20k authorization includes former audit labels/reviews.
    qids=np.concatenate([order["dev"],order["audit"]]); rows=[selected[key] for key in qids]
    need(all(type(r["reviews"]) is list and len(r["reviews"])==5 and all(type(v["text"]) is str for v in r["reviews"]) for r in rows))
    reviews=[[v["text"] for v in r["reviews"]] for r in rows]
    gold=np.asarray([products[str(r["item_id"])] for r in rows],np.int32); del rows,selected
    tokenizer=p.load_tokenizer(args.tokenizer_dir); prefix=tokenizer("query: ",add_special_tokens=False)["input_ids"]
    need(prefix==[23032,1024]); packed_content=p.tokenize_queries(reviews,tokenizer); del reviews
    packed=pack_505(packed_content["input_ids"],packed_content["attention_mask"],prefix)
    a={**packed,"gold":gold,"source_rows":np.arange(16000,20000,dtype=np.int32),
        "former_split":np.r_[np.zeros(2000,np.uint8),np.ones(2000,np.uint8)]}; validate(a)
    parent=Path(args.prepared_dir); records["prepared"]=verify(parent/p.MANIFEST,PREPARED_SHA); pm=read(parent/p.MANIFEST)
    records["dev"]=verify(parent/"dev.npz",pm["files"]["dev.npz"]["sha256"]); need(records["dev"]==pm["files"]["dev.npz"])
    with np.load(parent/"dev.npz",allow_pickle=False) as z:
        reference=pack_505(z["input_ids"],z["attention_mask"],prefix); dev_gold=z["gold"]
        need(np.array_equal(gold[:2000],dev_gold))
    need(np.array_equal(a["ids"][:2000],reference["ids"]) and np.array_equal(a["mask"][:2000],reference["mask"]))
    out.mkdir(parents=True)
    with (out/"supplement.npz").open("xb") as f: np.savez(f,**a); f.flush(); os.fsync(f.fileno())
    files={"supplement.npz":record(out/"supplement.npz")}; need(files["supplement.npz"]["size"]<=MAX_BYTES)
    m={"kind":CONFIG["kind"],"version":1,"source_sha256":sha(__file__),"protocol":CONFIG,
        "predeclaration_sha256":PREDECLARATION_SHA,"delegated_by_sha256":DELEGATION_SHA,
        "data_hashes":DATA_HASHES,"order_sha256":ORDER_SHA,"prepared_sha256":PREPARED_SHA,"inputs":records,
        "files":files,"tokenizer":p.tokenizer_proof(),"prefix_ids":prefix,"dev_native_bit_equal":True,"dev_gold_bit_equal":True,
        "fit_order_sha256":b.fingerprint(order["fit"].tolist()),"dev_order_sha256":b.fingerprint(order["dev"].tolist()),
        "audit_order_sha256":b.fingerprint(order["audit"].tolist()),"training_order_sha256":b.fingerprint(all_ids.tolist()),
        "supplement_order_sha256":b.fingerprint(qids.tolist()),"total_rows":20000,"supplement_rows":4000,
        "source_rows_semantics":"canonical_fit_then_dev_then_audit_positions_NOT_original_json_indices",
        "audit_order_derivation":"provided_train_json_order_minus_sealed_fit_dev",
        "original_row_indices_encoding":"int32_little_endian_C_bytes_sha256",
        "original_training_row_indices_sha256":hashlib.sha256(actual_original.tobytes()).hexdigest(),
        "original_supplement_row_indices_sha256":hashlib.sha256(actual_original[16000:].tobytes()).hexdigest(),
        "original_rows_exhaustive_permutation":True,"provided_query_id_union_exhaustive":True,
        "dev_labels_used_for_training":True,"audit_labels_used_for_training":True,"heldout_validation":False,
        "test_labels_used":False,"test_data_read":False,"quality_computed":False}
    for name,h in DATA_HASHES.items(): need(record(Path(args.data_dir)/name)==records[name])
    need(record(args.order_npz)==records["order"] and record(parent/p.MANIFEST)==records["prepared"])
    for pair in (PREPARER,COMPANION,CORE): verify(ROOT/pair[0],pair[1])
    with (out/MANIFEST).open("xb") as f: f.write(canonical(m)+b"\n"); f.flush(); os.fsync(f.fileno())
    need(sum(record(out/n)["size"] for n in (MANIFEST,"supplement.npz"))<=MAX_BYTES)
    load_supplement(out,sha(out/MANIFEST)); emit(complete=1,rows=4000,dev_rows=2000,audit_rows=2000,total_training_rows=20000)
def self_test():
    import numpy as np
    checks=0
    def ok(v):
        nonlocal checks
        need(v,99); checks+=1
    def fail(fn):
        try: fn()
        except Error: ok(True)
        else: ok(False)
    content=np.tile(np.arange(1,193,dtype=np.int32),(4,5,1)); mask=np.ones(content.shape,np.uint8)
    packed=pack_505(content,mask,[23032,1024]); a={**packed,"gold":np.arange(4,dtype=np.int32),
        "source_rows":np.arange(16000,16004,dtype=np.int32),"former_split":np.array([0,0,1,1],np.uint8)}
    validate(a,4); ok((a["mask"].sum(1)==509).all())
    ok(a["ids"][0,3:104].tolist()==list(range(1,52))+list(range(143,193)))
    for k,v in (("gold",a["gold"].astype(np.int64)),("source_rows",a["source_rows"][::-1]),("former_split",np.zeros(4,np.uint8))):
        fail(lambda k=k,v=v:validate({**a,k:v},4))
    bad=a["ids"].copy(); bad[0,-1]=1; fail(lambda:validate({**a,"ids":bad},4))
    ok(CONFIG["audit_labels_used_for_training"] and not CONFIG["heldout_validation"] and not CONFIG["test_labels_used"])
    # Actual sealed key layout has TEST but NO audit_ids; never read TEST values.
    class Sealed(dict):
        def __getitem__(self,key):
            need(key!="test_ids",99); return super().__getitem__(key)
    sealed=Sealed(products_ids=np.arange(6),fit_ids=np.array(["f0","f1","f2"]),dev_ids=np.array(["d0"]),test_ids=None)
    original={k:i for i,k in enumerate(("f1","a1","d0","f0","a0","f2"))}
    ok(derive_audit_order(original,sealed,expected=2)==["a1","a0"])
    emit(self_test=1,checks=checks,actual_data=0,model_assets=0,network=0,gpu=0)
def main(argv=None):
    class Parser(argparse.ArgumentParser):
        def error(self,message): raise Error(2)
    try:
        p=Parser(description=__doc__); sub=p.add_subparsers(dest="command",required=True); sub.add_parser("self-test"); r=sub.add_parser("prepare")
        for k in ("data-dir","order-npz","order-sha","prepared-dir","prepared-sha","tokenizer-dir","declaration","declaration-sha","output"):
            r.add_argument("--"+k,required=True)
        a=p.parse_args(argv); self_test() if a.command=="self-test" else prepare(a); return 0
    except Exception as ex:
        code=getattr(ex,"code",8); code=code if type(code) is int and 1<=code<=99 else 8; emit(error=code); return code
if __name__=="__main__": raise SystemExit(main())
