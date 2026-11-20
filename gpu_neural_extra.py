"""Frozen gpu_neural_rerank engine with verified lazy extra raw feature columns.

    python gpu_neural_extra.py self-test
    python gpu_neural_extra.py --data-dir D --ltr-run LTR --extra-run X --run-dir NN train
    python gpu_neural_extra.py --data-dir D --ltr-run LTR --extra-run X --run-dir NN train --resume
    python gpu_neural_extra.py --data-dir D --ltr-run LTR --extra-run X --run-dir NN predict

Requires a completed original LTR ranker and gpu_extra_features prepare output.
Predict requires completed original LTR test output AND gpu_extra_features test.
No source, base features, pool, word model, E5 vectors or LGBM weight is changed.
The exact frozen NN train/predict/Trainer/EMA/RNG/normalization/loss/checkpoint/
resume/scoring/export engine is reused in a private module. Width is inferred
from verified extra families (365 core, 412 with optional E5). Inputs/verified_test
hooks call the original base312 verifiers first, then verify extra hashes/order
and return row-indexed ExtraFeatureView. Fit mean/std remain fit-covered-only.

The frozen LGBM ALWAYS sees just the original first312 columns; only the NN sees
the lazy extra columns. Scoring configs/checkpoints add extra run/fit/dev hashes,
family/model/fold identity and wrapper source hashes, consistently dev/test. The
combined selected LGBM+NN export remains compatible with gpu_late_fusion
--ltr-scores, with real CE retained separately. No in-sample fit evidence or
missing-family zeros are invented. Max12 epochs/AdamW .001 WD.03/EMA .995/cosine/
hard32+full400 loss/early-stop6+4 are unchanged. Default CPU4, query32/eval64.

Default --memory-gb3 is an RSS guard, not OS cap. Provider concatenation is only
for requested query chunks; mapped base/extra pages are advised away on Linux.
Additional file hashing is I/O-heavy; runtime/quality/RAM remain unmeasured.
No actual job starts on import/self-test. Numeric stdout only; errors inherited
from frozen NN or extra provider. Self-test uses tiny synthetic400 pools and the
REAL frozen engine for update/resume/LGBM slicing/export/source identities.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile

sys.dont_write_bytecode=True
import numpy as np
import torch
import gpu_extra_features as extra

ROOT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("_neural_extra_private_engine",ROOT/"gpu_neural_rerank.py")
gn=importlib.util.module_from_spec(spec); sys.modules[spec.name]=gn; spec.loader.exec_module(gn)
ORIGINAL_INPUTS,ORIGINAL_TEST=gn.inputs,gn.verified_test
ORIGINAL_CODES,ORIGINAL_CONFIG=gn.code_hashes,gn.scoring_config
ORIGINAL_CHUNKS,ORIGINAL_DISCARD,ORIGINAL_CLOSE=gn.score_chunks,gn.discard_pages,gn.close_maps
BASE_WIDTH=312


def code_hashes():
    return {**ORIGINAL_CODES(),Path(__file__).name:extra.digest(Path(__file__)),
            "gpu_extra_features.py":extra.digest(ROOT/"gpu_extra_features.py")}


def add_identity(source,identity):
    value={k:v for k,v in source.items() if k!="fingerprint"}
    value["extra_features"]=identity; value["nn_code_hashes"]=code_hashes()
    value["fingerprint"]=gn.signature(value); return value


def validate_extra(args,bundle,need_test=False):
    run=extra.load_run(args.extra_run,args.ltr_run,args.data_dir,need_test=need_test)
    extra.require(run["config"]["base_fingerprint"]==bundle["run"]["fingerprint"]
                  and run["config"]["base_artifacts"]==bundle["source"]["artifacts"],7)
    with np.load(args.extra_run/"alignment.npz",allow_pickle=False) as a:
        for split in ("fit","dev"):
            extra.require(a[split+"_query_ids"].tolist()==bundle["alignment"][split+"_query_ids"].tolist(),7)
    return run


def augmented_inputs(args):
    width=gn.WIDTH
    try:
        gn.WIDTH=BASE_WIDTH; bundle=ORIGINAL_INPUTS(args)
    finally: gn.WIDTH=width
    run=validate_extra(args,bundle)
    bundle["source"]=add_identity(bundle["source"],run["identity"])
    for split in ("fit","dev"):
        provider=extra.ExtraFeatureView(bundle["arrays"][split],args.extra_run/f"extra_{split}.npy")
        extra.require(provider.shape[2]==BASE_WIDTH+run["config"]["width"],7)
        bundle["arrays"][split]=provider
    gn.WIDTH=BASE_WIDTH+run["config"]["width"]
    return bundle


def augmented_test(args,bundle):
    width=gn.WIDTH
    try:
        gn.WIDTH=BASE_WIDTH; base,pool,ids=ORIGINAL_TEST(args,bundle)
    finally: gn.WIDTH=width
    run=validate_extra(args,bundle,need_test=True)
    extra.require(run["identity"]==bundle["source"]["extra_features"],7)
    with np.load(args.extra_run/"test_alignment.npz",allow_pickle=False) as a:
        extra.require(a["test_query_ids"].tolist()==ids.tolist(),7)
    return extra.ExtraFeatureView(base,args.extra_run/"extra_test.npy"),pool,ids


class BaseOnlyBooster:
    def __init__(self,booster,width=BASE_WIDTH): self.booster,self.width=booster,width
    def predict(self,values,**kwargs):
        extra.require(values.ndim==2 and values.shape[1]>=self.width,7)
        return self.booster.predict(np.ascontiguousarray(values[:,:self.width]),**kwargs)


def score_chunks(args,model,booster,x,pool,ids,best,source,sha,normsha):
    base_width=x.base.shape[-1] if isinstance(x,extra.ExtraFeatureView) else BASE_WIDTH
    return ORIGINAL_CHUNKS(args,model,BaseOnlyBooster(booster,base_width),x,pool,ids,best,source,sha,normsha)


def scoring_config(source,best,normsha):
    value=ORIGINAL_CONFIG(source,best,normsha)
    return {**value,"extra_features":source["extra_features"],"extra_provider":"lazy_verified_base_plus_raw",
            "lgbm_input_width":BASE_WIDTH,"nn_input_width":best["config"]["width"],
            "extra_wrapper_code_hashes":code_hashes()}


def discard_pages(*values):
    for value in values:
        if isinstance(value,extra.ExtraFeatureView): value.discard_pages()
        else: ORIGINAL_DISCARD(value)


def close_maps(values):
    for value in values:
        if isinstance(value,extra.ExtraFeatureView): value.close()
        else: ORIGINAL_CLOSE((value,))


@contextlib.contextmanager
def bindings():
    old=(gn.inputs,gn.verified_test,gn.code_hashes,gn.scoring_config,gn.score_chunks,gn.discard_pages,gn.close_maps,gn.WIDTH)
    gn.inputs,gn.verified_test,gn.code_hashes=augmented_inputs,augmented_test,code_hashes
    gn.scoring_config,gn.score_chunks,gn.discard_pages,gn.close_maps=scoring_config,score_chunks,discard_pages,close_maps
    try: yield
    finally:
        (gn.inputs,gn.verified_test,gn.code_hashes,gn.scoring_config,gn.score_chunks,
         gn.discard_pages,gn.close_maps,gn.WIDTH)=old


def run(args):
    with bindings():
        if args.command=="train": gn.train(args)
        else: gn.predict(args)
    if args.command=="predict":
        path=args.run_dir/"prediction_receipt.json"; value=extra.read(path)
        extra.atomic_json(path,{**value,"extra_test_manifest_sha256":extra.digest(args.extra_run/"test_manifest.json"),
                               "extra_wrapper_code_hashes":code_hashes()})


def self_test(args):
    checks=0; gn.seed_all(); rng=np.random.default_rng(42)
    base=rng.normal(size=(16,400,6)).astype(np.float32)
    added=rng.normal(size=(16,400,2)).astype(np.float32)
    pool=np.tile(np.arange(400),(16,1)).astype(np.int32); labels=np.arange(16,dtype=np.int32)
    for i in range(16): added[i,i,0]=8
    labels[-1]=999
    provider=extra.ExtraFeatureView(base,added)
    extra.require(provider.shape==(16,400,8) and np.array_equal(provider[[2,0]],np.concatenate((base,added),2)[[2,0]]),7)
    checks+=1
    xfit=extra.ExtraFeatureView(base[:12],added[:12]); xdev=extra.ExtraFeatureView(base[12:],added[12:])
    covered,_=gn.fit_rows(pool[:12],labels[:12])
    mean,std,sample=gn.normalization(xfit,covered,np.arange(12))
    opts=argparse.Namespace(batch_size=4,eval_batch_size=2,save_every=1,memory_gb=3.)
    config=gn.train_config(opts,8)
    original_source={"ltr_fingerprint":"ltr","prepared_sha256":"prepare","lgbm_sha256":"lgbm",
                     "nn_code_hashes":code_hashes(),"data_hashes":{}}
    source=add_identity(original_source,{"fingerprint":"extra","width":2,"families":{"synthetic":2}})
    extra.require(source["fingerprint"]!=add_identity(original_source,{"fingerprint":"other","width":2})["fingerprint"],7)
    checks+=1
    with tempfile.TemporaryDirectory(prefix="neural_extra_synthetic_") as temporary,bindings():
        root=Path(temporary)
        gn.seed_all(); full=gn.Trainer(root/"full",source,config,mean,std)
        before=full.raw.network[0].weight.detach().clone()
        full.run(xfit,pool[:12],labels[:12],xdev,pool[12:],labels[12:],base[12:,:,0],max_epochs=2)
        extra.require(not torch.equal(before,full.raw.network[0].weight),7); checks+=1
        gn.seed_all(); partial=gn.Trainer(root/"partial",source,config,mean,std)
        try: partial.run(xfit,pool[:12],labels[:12],xdev,pool[12:],labels[12:],base[12:,:,0],max_epochs=2,stop_after=1)
        except gn.Interrupted: pass
        else: raise extra.ExtraError(7)
        checkpoint=gn.resumed_checkpoint(root/"partial",source,config)
        resumed=gn.Trainer(root/"partial",source,config,mean,std,checkpoint)
        resumed.run(xfit,pool[:12],labels[:12],xdev,pool[12:],labels[12:],base[12:,:,0],max_epochs=2)
        extra.require(all(torch.equal(a,b) for a,b in zip(full.raw.state_dict().values(),resumed.raw.state_dict().values()))
                      and full.state["history"]==resumed.state["history"],7); checks+=1
        best=gn.load_checkpoint(root/"partial"/"best.pt",source,config)
        model=gn.Ranker(8); model.load_state_dict(best["chosen_state_dict"])
        widths=[]
        class Booster:
            def predict(self,values,**kwargs): widths.append(values.shape[1]); return values[:,0]
        opts.run_dir=root/"export"; opts.run_dir.mkdir()
        ids=np.array(["q12","q13","q14","q15"]); sha=extra.digest(root/"partial"/"best.pt")
        scores,frozen=gn.score_chunks(opts,model,Booster(),xdev,pool[12:],ids,best,source,sha,"norm")
        extra.require(widths and set(widths)=={6} and scores.shape==(4,400)
                      and frozen["extra_features"]==source["extra_features"] and frozen["nn_input_width"]==8,7)
        checks+=1
        gn.export(opts.run_dir/"dev_scores.npz",pool[12:],scores,ids,sha,source,frozen)
        with np.load(opts.run_dir/"dev_scores.npz",allow_pickle=False) as z:
            extra.require(z["query_ids"].tolist()==ids.tolist() and str(z["checkpoint_sha256"])==sha
                          and json.loads(str(z["scoring_config_json"]))==frozen,7)
        checks+=1
        # Actual frozen train() entry point through the dynamic input wrapper:
        # 312+53=365 columns, real legacy normalization/NN/EMA/checkpoint/export.
        # Only the completed-base/extra verifier is replaced by a tiny fixture.
        base_fit=np.zeros((12,400,BASE_WIDTH),np.float32); base_fit[:,:,:6]=base[:12]
        base_dev=np.zeros((4,400,BASE_WIDTH),np.float32); base_dev[:,:,:6]=base[12:]
        added_fit=np.zeros((12,400,53),np.float32); added_fit[:,:,:2]=added[:12]
        added_dev=np.zeros((4,400,53),np.float32); added_dev[:,:,:2]=added[12:]
        fixtures=root/"fixtures"; fixtures.mkdir()
        extra.save_array(fixtures/"extra_fit.npy",added_fit); extra.save_array(fixtures/"extra_dev.npy",added_dev)
        identity={"fingerprint":"extra53","width":53,"families":{"word":23,"phrase":30}}
        fixture_source={**original_source,"fingerprint":"completed_base_source","artifacts":{}}
        bundle={"source":fixture_source,"run":{"fingerprint":"ltr"},"base":base[12:,:,0],
                "alignment":{"fit_labels":labels[:12],"dev_labels":labels[12:],"fit_indices":np.arange(12),
                             "dev_query_ids":ids},
                "arrays":{"fit":base_fit,"dev":base_dev,"fit_candidates":pool[:12],"dev_candidates":pool[12:]}}
        global ORIGINAL_INPUTS,validate_extra
        input_fn,validate_fn=ORIGINAL_INPUTS,validate_extra
        ORIGINAL_INPUTS=lambda a: {**bundle,"source":dict(bundle["source"]),"arrays":dict(bundle["arrays"])}
        validate_extra=lambda *a,**k:{"identity":identity,"config":{"width":53}}
        full_args=argparse.Namespace(command="train",run_dir=root/"whole_train",extra_run=fixtures,
            ltr_run=root/"base_ltr",data_dir=root/"unused",batch_size=32,eval_batch_size=64,
            save_every=50,memory_gb=3.,resume=False)
        try: gn.train(full_args)
        finally: ORIGINAL_INPUTS,validate_extra=input_fn,validate_fn
        selected=extra.read(full_args.run_dir/"selection.json")
        ck=torch.load(full_args.run_dir/"best.pt",map_location="cpu",weights_only=False)
        extra.require(selected["config"]["width"]==365 and ck["mean"].shape==(365,)
                      and selected["scoring_config"]["extra_features"]==identity
                      and selected["scoring_config"]["lgbm_input_width"]==312,7)
        checks+=1
    gn.emit(self_test_passed=1,checks=checks)


def parser_for():
    p=gn.NumericParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    def paths(x,suppress=False):
        default=lambda v:argparse.SUPPRESS if suppress else v
        x.add_argument("--data-dir",type=Path,default=default(Path(__import__('os').environ.get("PROJECT_DATA",
            ROOT.parent/"project_release"/"project_release"))))
        x.add_argument("--ltr-run",type=Path,default=default(None)); x.add_argument("--extra-run",type=Path,default=default(None))
        x.add_argument("--run-dir",type=Path,default=default(ROOT/"gpu_runs"/"neural_extra_seed42"))
        x.add_argument("--memory-gb",type=float,default=default(3.))
    paths(p); sub=p.add_subparsers(dest="command",required=True,parser_class=gn.NumericParser)
    for name,func in (("train",run),("predict",run),("self-test",self_test)):
        x=sub.add_parser(name); paths(x,True); x.set_defaults(func=func)
        if name!="self-test": x.add_argument("--eval-batch-size",type=int,choices=(32,64),default=64)
        if name=="train":
            x.add_argument("--batch-size",type=int,choices=(32,64),default=32)
            x.add_argument("--save-every",type=int,default=50); x.add_argument("--resume",action="store_true")
    return p


def main(argv=None):
    try:
        args=parser_for().parse_args(argv)
        for name in ("run_dir","data_dir","ltr_run","extra_run"):
            value=getattr(args,name)
            if value is not None: setattr(args,name,value.expanduser().resolve())
        extra.require(1<=args.memory_gb<=9,2)
        if args.command!="self-test":
            extra.require(args.ltr_run is not None and args.extra_run is not None,2)
            blocked=[args.ltr_run,args.extra_run,args.data_dir]+[ROOT/n for n in ("cache","output","models",".git")]
            extra.require(not any(args.run_dir==v or v in args.run_dir.parents or args.run_dir in v.parents for v in blocked),2)
            if hasattr(args,"save_every"): extra.require(args.save_every>0,2)
        args.func(args); return 0
    except (extra.ExtraError,gn.NeuralError) as e: gn.emit(error_code=e.code); return e.code
    except KeyboardInterrupt: gn.emit(interrupted=1); return 130
    except Exception: gn.emit(error_code=1); return 1


if __name__=="__main__": sys.exit(main())
