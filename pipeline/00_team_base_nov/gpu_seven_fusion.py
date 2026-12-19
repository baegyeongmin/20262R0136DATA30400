"""Four-trial tree addition to the FROZEN NN six-source recipe (source-only).

    python gpu_seven_fusion.py self-test
    python gpu_seven_fusion.py --data-dir D --pool-run P --words-run W --category-run C \
        --ce-scores CE_DEV --ltr-scores NN_DEV --e5-scores E5_DEV \
        --base-fusion-run BASE_NN_SIX --tree-scores TREE_DEV --run-dir NEW dev
    # Root may explicitly deploy ONLY an accepted recipe, using matching test NPZs:
    python gpu_seven_fusion.py --data-dir D --pool-run P --words-run W --category-run C \
        --ce-scores CE_TEST --ltr-scores NN_TEST --e5-scores E5_TEST \
        --base-fusion-run BASE_NN_SIX --tree-scores TREE_TEST --run-dir NEW test

NO108-grid retuning. ALL six original weights/terms stay fixed. Only independent
tree weight{0,.25,.5,1} is tested, in that order; ties retain the first trial. The
zero-weight metric MUST reproduce the base recipe's recorded dev metric (the
reported reference is .7065). Accept only a strict improvement, otherwise record
rejected and refuse test. Each of the TWO predeclared tree candidates uses its
OWN new run: original LTR (output/gpu_colab/ltr_rebuild_dev_scores.npz) or the
predeclared gpu_ltr_hardmix.py hardmix_v1 export once available. Candidate kind
is verified from metadata, original base-tree SHA/fingerprint or hardmix wrapper
SHA. No other candidate/model/hyperparameter search or automatic deployment.

--ltr-scores ALWAYS means the unchanged NN-six input, not the seventh tree.
The frozen driver stores it at <pipeline-run>/cpu/nn/{dev,test}_scores.npz;
pass the actual path explicitly. --tree-scores is independent and required.
mf.build_terms's verified FIVE-tuple is reused; six-source provenance must equal
the original base on BOTH splits. Split-specific hashes/order/pool receipts are
compared with base dev only on dev, never mistaken for test identities. The tree
uses frozen glf.load_extra/source_rrf/align; missing items contribute0, pads never
return, stable ties preserve pool order. It does not inject any gold product.

recipe.json freezes base recipe fingerprint+rawSHA+dev receiptSHA, exact base
weights, tree checkpoint/config/data/code identities and this wrapper SHA. Test
requires all seven identities unchanged, uses no dev/test labels, and writes
predictions.csv plus exact2025320605_final.csv with matching SHA and receipt,
only in its unique run. Active pipeline/old outputs are never written. Dev uses
gold ONLY for the four evaluations after inputs freeze; no audit, refit, network
or jobs on import/self-test. CPU4/chunk64; real runtime/RAM unmeasured. Stdout
numeric final summaries only, trials in JSON. Error2 CLI,3 missing,4 overwrite or
rejected test,6 nonfinite,7 provenance/baseline mismatch,1 unexpected.
"""
from __future__ import annotations
import argparse
import contextlib
import csv
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

sys.dont_write_bytecode=True
import numpy as np
import gpu_multi_fusion as mf
from gpu_experiment import atomic_json, digest, emit, read_json, require, signature

ROOT=Path(__file__).resolve().parent
GRID=(0.,.25,.5,1.)
TERMS=("sparse","word","category","ce","ltr","e5")
VERSION=1
OFFICIAL="2025320605_final.csv"


def code_hashes():
    return {**mf.code_hashes(),Path(__file__).name:digest(Path(__file__))}


def source_hashes(values):
    require(isinstance(values,dict),7)
    for name,sha in values.items():
        require(Path(name).name==name and digest(ROOT/name)==sha,7)
    return values


def load_base(args):
    path=args.base_fusion_run/"recipe.json"; base=read_json(path); mf.validate_recipe(base)
    require(tuple(base["terms"])==TERMS and set(base["weights"])==set(TERMS)
            and all(base["provenance"]["extras"][n] is not None for n in mf.EXTRAS),7)
    cfg=json.loads(base["provenance"]["extras"]["ltr"]["scoring_config_json"])
    require(cfg["model"]=="next_neural.Ranker64_32" and cfg["feature_width"]==312 and cfg["candidates"]==400,7)
    source_hashes(cfg["code_hashes"])
    dev=read_json(args.base_fusion_run/"dev_receipt.json")
    require(dev["recipe_fingerprint"]==base["fingerprint"] and dev["selection_biased_dev"] is True
            and all(dev["best"][n]==v for n,v in base["weights"].items())
            and dev["best"]["dev_recall_at_10"]==base["dev_recall_at_10"],7)
    identity={"recipe_fingerprint":base["fingerprint"],"recipe_sha256":digest(path),
              "dev_receipt_sha256":digest(args.base_fusion_run/"dev_receipt.json"),
              "weights":base["weights"],"terms":base["terms"],"dev_recall_at_10":base["dev_recall_at_10"],
              "provenance":base["provenance"]}
    return base,dev,cfg,identity


def tree_identity(meta,nn_config):
    cfg=json.loads(meta["scoring_config_json"])
    require(cfg["features"]==312 and cfg["candidates"]==400 and cfg["fingerprint"]==nn_config["ltr_fingerprint"],7)
    sources=dict(source_hashes(cfg["code_hashes"]))
    if cfg.get("variant") is None:
        require(meta["checkpoint_sha256"]==nn_config["lgbm_sha256"],7)
        kind="original_ltr"
    else:
        require(cfg["variant"]=="hardmix_v1" and cfg["base_run_fingerprint"]==nn_config["ltr_fingerprint"]
                and cfg["hardmix_wrapper_sha256"]==digest(ROOT/"gpu_ltr_hardmix.py"),7)
        sources["gpu_ltr_hardmix.py"]=cfg["hardmix_wrapper_sha256"]; kind="hardmix_v1"
    return {"candidate":kind,"metadata":meta,"original_source_hashes":sources}


def inputs(args,split):
    base,dev,nn_config,identity=load_base(args)
    pool,ids,terms,provenance,receipt=mf.build_terms(args,split)  # EXACT FIVE-tuple
    require(provenance==base["provenance"] and tuple(terms)==tuple(base["terms"]),7)
    if split=="dev":
        require(all(receipt[n]==dev[n] for n in ("extra_files_sha256","query_order_sha256","pool_sha256")),7)
    before=digest(args.tree_scores) if args.tree_scores is not None and args.tree_scores.is_file() else None
    source_pool,scores,meta=mf.glf.load_extra(args.tree_scores,ids,provenance["fusion"]["source_hashes"])
    require(before==digest(args.tree_scores) and source_pool.shape[1]==400,7)
    tree=tree_identity(meta,nn_config)
    require(meta["checkpoint_sha256"]!=provenance["extras"]["ltr"]["checkpoint_sha256"],7)
    terms={**terms,"tree":mf.glf.align(pool,source_pool,mf.glf.source_rrf(source_pool,scores))}
    return pool,ids,terms,{"base":identity,"tree":tree,"code_hashes":code_hashes()},\
        {"base":receipt,"tree_file_sha256":before}


def search(pool,terms,labels,base_weights):
    trials=[]; best=None
    for weight in GRID:
        top=mf.glf.fuse(pool,terms,{**base_weights,"tree":weight})
        trial={"tree_weight":weight,"dev_recall_at_10":mf.glf.recall(top,labels)}
        trials.append(trial)
        if best is None or trial["dev_recall_at_10"]>best["dev_recall_at_10"]: best=trial
    return trials,best


def validate_seal(recipe,current_base=None):
    value=dict(recipe); fingerprint=value.pop("fingerprint",None)
    require(fingerprint is not None and signature(value)==fingerprint and value["version"]==VERSION
            and value["grid"]==list(GRID) and value["offset"]==30 and value["audit_used"] is False
            and value["selection_biased_dev"] is True and value["code_hashes"]==code_hashes(),7)
    base=value["provenance"]["base"]
    require(value["weights"]=={**base["weights"],"tree":value["tree_weight"]} and value["tree_weight"] in GRID
            and value["base_weights_frozen"] is True and value["provenance"]["code_hashes"]==code_hashes(),7)
    require(value["accepted"]==(value["dev_recall_at_10"]>base["dev_recall_at_10"])
            and value["rejected"] is (not value["accepted"]),7)
    if current_base is not None: require(base==current_base,7)
    return fingerprint


def dev(args):
    require(not args.run_dir.exists() or not any(args.run_dir.iterdir()),4)
    pool,ids,terms,provenance,receipt=inputs(args,"dev")
    common,catalog,train,_,splits=mf.ge.common_data(args,test=False)
    rows=[train[int(i)] for i in splits[1]]
    require([str(r["query_id"]) for r in rows]==list(ids),7)
    labels=common.gold_indices(catalog,rows)
    trials,best=search(pool,terms,labels,provenance["base"]["weights"])
    reference=provenance["base"]["dev_recall_at_10"]
    require(abs(trials[0]["dev_recall_at_10"]-reference)<1e-12,7)
    accepted=best["dev_recall_at_10"]>reference
    recipe={"version":VERSION,"offset":30,"grid":list(GRID),"base_weights_frozen":True,
        "weights":{**provenance["base"]["weights"],"tree":best["tree_weight"]},"tree_weight":best["tree_weight"],
        "dev_recall_at_10":best["dev_recall_at_10"],"accepted":accepted,"rejected":not accepted,
        "provenance":provenance,"code_hashes":code_hashes(),"selection_biased_dev":True,"audit_used":False}
    recipe["fingerprint"]=signature(recipe); validate_seal(recipe)
    atomic_json(args.run_dir/"recipe.json",recipe)
    atomic_json(args.run_dir/"dev_receipt.json",{"recipe_fingerprint":recipe["fingerprint"],"trials":trials,
        "best":best,"accepted":accepted,"rejected":not accepted,"base_dev_recall_at_10":reference,
        "selection_biased_dev":True,"queries":len(ids),"inputs":receipt})
    emit(recipe_frozen=1,trials=4,accepted=int(accepted),rejected=int(not accepted),tree_weight=best["tree_weight"],
         base_dev_recall_at_10=reference,best_dev_recall_at_10=best["dev_recall_at_10"])


def validate_csv(path,catalog,rows):
    valid={str(r["item_id"]) for r in catalog}
    with path.open(encoding="utf-8",newline="") as f:
        reader=csv.reader(f); require(next(reader)==["query_id"]+[f"item_id_{i}" for i in range(1,11)],7)
        count=0
        for count,row in enumerate(reader,1):
            require(count<=len(rows) and len(row)==11 and row[0]==str(rows[count-1]["query_id"])
                    and len(set(row[1:]))==10 and all(v in valid for v in row[1:]),7)
        require(count==len(rows),7)


def test(args):
    require(not any((args.run_dir/n).exists() for n in ("predictions.csv",OFFICIAL,"prediction_receipt.json")),4)
    recipe=read_json(args.run_dir/"recipe.json")
    _,_,_,base_identity=load_base(args); fingerprint=validate_seal(recipe,base_identity)
    require(recipe["accepted"],4)  # no test work is needed for a rejected addition
    pool,ids,terms,provenance,receipt=inputs(args,"test")
    require(provenance==recipe["provenance"],7)
    top=mf.glf.fuse(pool,terms,recipe["weights"])
    common,catalog,_,rows,_=mf.ge.common_data(args,test=True)
    require([str(r["query_id"]) for r in rows]==list(ids),7)
    target=args.run_dir/"predictions.csv"
    with contextlib.redirect_stdout(io.StringIO()): common.submit(catalog,rows,top,target)
    validate_csv(target,catalog,rows)
    official=args.run_dir/OFFICIAL; tmp=official.with_name(official.name+".tmp")
    with target.open("rb") as src,tmp.open("wb") as dst: shutil.copyfileobj(src,dst,4<<20)
    require(digest(tmp)==digest(target),7); os.replace(tmp,official)
    atomic_json(args.run_dir/"prediction_receipt.json",{"recipe_fingerprint":fingerprint,"weights":recipe["weights"],
        "base_weights_frozen":True,"base_recipe_fingerprint":base_identity["recipe_fingerprint"],
        "base_recipe_sha256":base_identity["recipe_sha256"],"tree":provenance["tree"],"provenance":provenance,
        "csv_sha256":digest(target),"csv_files":{n:digest(args.run_dir/n) for n in ("predictions.csv",OFFICIAL)},
        "rows":len(rows),"inputs":receipt,"gold_used":False,"test_tuning":False,"audit_used":False,"kaggle_claim":False})
    emit(prediction_complete=1,rows=len(rows))


def parser_for():
    p=mf.ge.NumericParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    def paths(x,suppress=False):
        default=lambda v:argparse.SUPPRESS if suppress else v
        x.add_argument("--data-dir",type=Path,default=default(Path(os.environ.get("PROJECT_DATA",ROOT.parent/"project_release/project_release"))))
        x.add_argument("--run-dir",type=Path,default=default(None))
        x.add_argument("--base-fusion-run",type=Path,default=default(ROOT/"gpu_runs/multi_ce200_nn_e5_pipeline_v1"))
        for name in ("pool-run","words-run","category-run","ce-scores","ltr-scores","e5-scores","tree-scores"):
            x.add_argument("--"+name,type=Path,default=default(None))
        x.add_argument("--chunk",type=int,default=default(64))
    paths(p); sub=p.add_subparsers(dest="command",required=True,parser_class=mf.ge.NumericParser)
    for name,fn in (("dev",dev),("test",test),("self-test",self_test)):
        x=sub.add_parser(name); paths(x,True); x.set_defaults(func=fn)
    return p


def main(argv=None):
    try:
        args=parser_for().parse_args(argv)
        for name,v in vars(args).items():
            if isinstance(v,Path): setattr(args,name,v.expanduser().resolve())
        require(args.chunk>0,2)
        if args.command!="self-test":
            require(all(getattr(args,n) is not None for n in ("run_dir","pool_run","words_run","category_run","ce_scores","ltr_scores","e5_scores","tree_scores")),2)
            mf.glf.check_paths(args)
            require(args.run_dir!=args.base_fusion_run and args.base_fusion_run not in args.run_dir.parents
                    and args.run_dir not in args.base_fusion_run.parents,2)
            require(not args.e5_scores.is_relative_to(args.run_dir) and not args.tree_scores.is_relative_to(args.run_dir),2)
        mf.ge.libs()
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=4): args.func(args)
        return 0
    except mf.ge.ExperimentError as e: emit(error_code=e.code); return e.code
    except KeyboardInterrupt: emit(interrupted=1); return 130
    except Exception: emit(error_code=1); return 1


def self_test(args):
    return synthetic_tests()


def synthetic_tests():
    import copy
    from unittest.mock import patch
    checks=0
    def fails(call,code=7):
        try: call()
        except mf.ge.ExperimentError as e: require(e.code==code)
        else: raise mf.ge.ExperimentError(code)
    with tempfile.TemporaryDirectory(prefix="seven_fusion_synthetic_") as temporary:
        root=Path(temporary); base_dir=root/"base"; base_dir.mkdir()
        pool=np.arange(24,dtype=np.int32).reshape(2,12); ranks=np.tile(np.arange(12),(2,1))
        six={n:mf.glf.rank_term(ranks) for n in TERMS}; labels=np.array([11,23])
        data={"catalog.json":"c","train_gold.json":"g","test_queries.json":"t"}
        ids={"dev":["synthetic_a","synthetic_b"],"test":["synthetic_c","synthetic_d"]}
        weights={"sparse":1.,"word":.5,"category":.25,"ce":.5,"ltr":.5,"e5":.25}
        nn_cfg={"model":"next_neural.Ranker64_32","feature_width":312,"candidates":400,
                "ltr_fingerprint":"base-ltr","lgbm_sha256":"original-tree","code_hashes":{}}
        tree_cfg={"fingerprint":"base-ltr","features":312,"candidates":400,"code_hashes":{}}
        extras={n:{"checkpoint_sha256":n+"-model","scoring_config_json":json.dumps(nn_cfg if n=="ltr" else {}),
                   "data_hashes":data} for n in mf.EXTRAS}
        provenance={"fusion":{"source_hashes":data},"code_hashes":mf.code_hashes(),"extras":extras}
        reference=mf.glf.recall(mf.glf.fuse(pool,six,weights),labels)
        base={"version":1,"offset":30,"terms":list(TERMS),"weights":weights,"grid":{n:list(v) for n,v in mf.GRID.items()},
              "provenance":provenance,"dev_recall_at_10":reference,"selection_biased_dev":True,"audit_used":False}
        base["fingerprint"]=signature(base); mf.validate_recipe(base)
        atomic_json(base_dir/"recipe.json",base)
        base_receipt={"recipe_fingerprint":base["fingerprint"],"selection_biased_dev":True,
            "best":{**weights,"dev_recall_at_10":reference},"extra_files_sha256":{n:n+"-dev" for n in mf.EXTRAS},
            "query_order_sha256":signature(ids["dev"]),"pool_sha256":signature(pool.tolist())}
        atomic_json(base_dir/"dev_receipt.json",base_receipt)
        opts=argparse.Namespace(base_fusion_run=base_dir,run_dir=root/"accepted",data_dir=root/"unused",
                               tree_scores=root/"tree.npz",ce_scores=None,ltr_scores=None,e5_scores=None)
        def write_tree(split,checkpoint="original-tree",config=tree_cfg,missing=False,query_ids=None):
            source=np.full((2,400),-1,np.int32); scores=np.full((2,400),np.nan,np.float32)
            if missing:
                source[:]=np.arange(1000,1400); scores[:]=0
            else: source[:,0]=labels; scores[:,0]=1
            np.savez(opts.tree_scores,pool=source,scores=scores,query_ids=np.array(query_ids or ids[split]),
                checkpoint_sha256=np.array(checkpoint),data_hashes_json=np.array(json.dumps(data)),
                scoring_config_json=np.array(json.dumps(config)))
        def fake_terms(a,split):
            receipt={**base_receipt,"extra_files_sha256":{n:n+"-"+split for n in mf.EXTRAS},
                     "query_order_sha256":signature(ids[split])}
            return pool,ids[split],dict(six),provenance,{n:receipt[n] for n in ("extra_files_sha256","query_order_sha256","pool_sha256")}
        catalog=[{"item_id":str(i)} for i in range(24)]
        class Common:
            def gold_indices(self,catalog,rows):
                require([r["query_id"] for r in rows]==ids["dev"],7); return labels
            def submit(self,catalog,rows,top,path):
                with path.open("w",encoding="utf-8",newline="") as f:
                    writer=csv.writer(f); writer.writerow(["query_id"]+[f"item_id_{i}" for i in range(1,11)])
                    for row,items in zip(rows,top): writer.writerow([row["query_id"]]+[str(catalog[int(i)]["item_id"]) for i in items])
        def fake_data(a,test=False):
            a.run_dir.mkdir(exist_ok=True)
            return Common(),catalog,[{"query_id":v} for v in ids["dev"]],[{"query_id":v} for v in ids["test"]],(np.array([],int),np.arange(2),np.array([],int))
        with patch.object(mf,"build_terms",side_effect=fake_terms),patch.object(mf.ge,"common_data",side_effect=fake_data):
            write_tree("dev"); _,_,terms,identity,_=inputs(opts,"dev")
            trials,best=search(pool,terms,labels,weights)
            require(len(trials)==4 and [t["tree_weight"] for t in trials]==list(GRID)
                    and trials[0]["dev_recall_at_10"]==reference
                    and np.array_equal(mf.glf.fuse(pool,terms,{**weights,"tree":0}),mf.glf.fuse(pool,six,weights)),7)
            checks+=1
            require(best["dev_recall_at_10"]>reference and best["tree_weight"]==.25,7); checks+=1
            small=np.array([[5,6,7,8,-1]],np.int32); source=np.array([[8,-1,6,5]],np.int32)
            aligned=mf.glf.align(small,source,mf.glf.source_rrf(source,np.array([[.1,np.nan,.5,.7]],np.float32)))
            require(np.allclose(aligned,[[1/31,1/32,0,1/33,0]])
                    and (mf.glf.fuse(small,{"tree":aligned},{"tree":1},4)>=0).all(),7); checks+=1
            missing_path=opts.tree_scores; opts.tree_scores=None
            fails(lambda:inputs(opts,"dev"),3); opts.tree_scores=missing_path; checks+=1
            write_tree("dev",query_ids=list(reversed(ids["dev"])))
            fails(lambda:inputs(opts,"dev")); write_tree("dev"); checks+=1
            with contextlib.redirect_stdout(io.StringIO()) as log: dev(opts)
            sealed=read_json(opts.run_dir/"recipe.json")
            require(sealed["accepted"] and len(read_json(opts.run_dir/"dev_receipt.json")["trials"])==4
                    and len(log.getvalue().strip().splitlines())==1 and all(sealed["weights"][n]==v for n,v in weights.items()),7)
            checks+=1
            bad=copy.deepcopy(sealed); bad["weights"]["word"]=1.; bad.pop("fingerprint"); bad["fingerprint"]=signature(bad)
            fails(lambda:validate_seal(bad)); checks+=1
            # Even a newly signed base recipe/receipt cannot replace the frozen base.
            changed=copy.deepcopy(base); changed["weights"]["word"]=1.; changed.pop("fingerprint"); changed["fingerprint"]=signature(changed)
            changed_dev=copy.deepcopy(base_receipt); changed_dev["recipe_fingerprint"]=changed["fingerprint"]; changed_dev["best"]["word"]=1.
            atomic_json(base_dir/"recipe.json",changed); atomic_json(base_dir/"dev_receipt.json",changed_dev)
            fails(lambda:test(opts)); atomic_json(base_dir/"recipe.json",base); atomic_json(base_dir/"dev_receipt.json",base_receipt); checks+=1
            write_tree("test",checkpoint="different-model"); fails(lambda:test(opts))
            require(not (opts.run_dir/"predictions.csv").exists(),7); checks+=1
            write_tree("test")
            with contextlib.redirect_stdout(io.StringIO()) as log: test(opts)
            proof=read_json(opts.run_dir/"prediction_receipt.json")
            require(proof["gold_used"] is False and proof["provenance"]==sealed["provenance"]
                    and proof["csv_files"][OFFICIAL]==digest(opts.run_dir/"predictions.csv")
                    and len(log.getvalue().strip().splitlines())==1,7)
            fails(lambda:test(opts),4); checks+=1
            # Rejected candidates perform no test scoring and never create a CSV.
            opts.run_dir=root/"rejected"; write_tree("dev",missing=True)
            with contextlib.redirect_stdout(io.StringIO()): dev(opts)
            rejected=read_json(opts.run_dir/"recipe.json")
            require(rejected["rejected"] and not rejected["accepted"] and rejected["tree_weight"]==0,7)
            fails(lambda:test(opts),4); checks+=1
        hardmix={**tree_cfg,"variant":"hardmix_v1","base_run_fingerprint":"base-ltr",
                 "hardmix_wrapper_sha256":digest(ROOT/"gpu_ltr_hardmix.py")}
        meta={"checkpoint_sha256":"hardmix-model","scoring_config_json":json.dumps(hardmix),"data_hashes":data}
        require(tree_identity(meta,nn_cfg)["candidate"]=="hardmix_v1",7)
        bad={**hardmix,"variant":"unplanned_model"}; meta["scoring_config_json"]=json.dumps(bad)
        fails(lambda:tree_identity(meta,nn_cfg)); checks+=1
    emit(self_test_passed=1,checks=checks)
    return 0


if __name__=="__main__": sys.exit(main())
