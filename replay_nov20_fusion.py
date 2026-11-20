"""Verified CACHED-SCORE Nov20 fusion replay, NOT full model inference.

    python replay_nov20_fusion.py --data-dir D --retrieval-root RESTORED/retrieval \
        --score-root RESTORED/scores --out-dir NEW_OUTPUT
    python replay_nov20_fusion.py self-test

Use prepare_nov20_replay.py restore first. Both original independent manifests,
every restored artifact SHA/size, source/data/model/order/provenance identities,
and the frozen final recipe are required. This calls unchanged gpu_multi_fusion
test only: NO dev grid, training, refit, feature rebuild, model forward, downloads
or network. CE/LTR-or-NN/E5 scores are cached. Sparse ranks, stored word-vector
cosines and stored category-distribution coherence still use the original math.
Large LTR fit feature maps and original model caches are not needed. Optional
weights in the score package are archival evidence and are NOT loaded here.

Output must be NEW and separate from all input trees. Atomically publishes
predictions.csv, exact2025320605_final.csv and replay_receipt.json only after the
generated CSV equals the original final-receipt SHA. Identical data/code/config
is mandatory; no final-refit lineage substitution. Logs numeric only, no IDs or
reviews. Artifact URLs are not yet published; private release hosting is Root's
separate responsibility. run_nov20.sh scratch remains the full-model pipeline.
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
import prepare_nov20_replay as pack


def validate_spec(ret,scores,recipe,final):
    pack.pair(ret,scores)
    context=scores["context"]
    pack.need(context["cached_scores_only"] is True and final["rows"]==19858
              and final["items_per_row"]==10 and final["audit_used"] is False and final["test_tuning"] is False)
    pack.need(recipe["fingerprint"]==context["recipe_fingerprint"]==final["selected_recipe_fingerprint"]
              and recipe["provenance"]==final["provenance"]
              and recipe["provenance"]["fusion"]==ret["context"]["fusion"]
              and final["csv_sha256"]==context["final_csv_sha256"]
              and final["selected_nn"]==context["selected_nn"]
              and final["data_hashes"]==context["data_hashes"])
    pack.need(set(final["csv_files"])=={"predictions.csv","2025320605_final.csv"}
              and all(v==final["csv_sha256"] for v in final["csv_files"].values()))
    pack.need(final["model_sha256"]==context["model_sha256"]
              =={n:v["checkpoint_sha256"] for n,v in recipe["provenance"]["extras"].items() if v})


def verify_inputs(args):
    import numpy as np
    import gpu_multi_fusion as mf
    ret=pack.verify_restored(args.retrieval_root); scores=pack.verify_restored(args.score_root)
    pack.pair(ret,scores)
    pack.need(ret["context"]["tool_source_hashes"]==scores["context"]["tool_source_hashes"]==pack.tools())
    pack.check_sources([ret["context"]["original_source_hashes"],scores["context"]["original_source_hashes"]])
    for name,digest in ret["context"]["data_hashes"].items(): pack.need(pack.sha(args.data_dir/name)==digest)
    r=args.retrieval_root; s=args.score_root
    current=pack.verify_retrieval(r/"words3",r/"category",r/"parent600",args.data_dir)
    pack.need(all(current[n]==ret["context"][n] for n in current))
    recipe=pack.read(s/"fusion/recipe.json"); mf.validate_recipe(recipe)
    pack.need(recipe["provenance"]["code_hashes"]==mf.code_hashes())
    final=pack.read(s/"final/receipt.json"); validate_spec(ret,scores,recipe,final)
    pack.need(pack.sha(s/"fusion/recipe.json")==final["selected_recipe_sha256"])
    for split in ("dev","test"):
        with np.load(r/"parent600"/f"pool_{split}.npz",allow_pickle=False) as z: ids=z["query_ids"].tolist()
        receipt=pack.read(s/"fusion"/("dev_receipt.json" if split=="dev" else "prediction_receipt.json"))
        pack.need(receipt["recipe_fingerprint"]==recipe["fingerprint"])
        for component,label in (("ce","ce"),("e5","e5"),("selected","ltr")):
            path=s/component/f"{split}_scores.npz"
            _,_,meta=mf.glf.load_extra(path,ids,final["data_hashes"])
            pack.need(meta==recipe["provenance"]["extras"][label]
                      and pack.sha(path)==receipt["extra_files_sha256"][label])
    cfg=json.loads(recipe["provenance"]["extras"]["ltr"]["scoring_config_json"])
    ranker_sha=cfg["lgbm_sha256"] if final["selected_nn"] else final["model_sha256"]["ltr"]
    pack.need(pack.sha(s/"models/ranker.txt")==ranker_sha)
    for name,key in (("nn_best.pt","ltr"),("ce_epoch1_best.pt","ce")):
        if (s/"models"/name).exists(): pack.need(pack.sha(s/"models"/name)==final["model_sha256"][key])
    return ret,scores,recipe,final


def validate_csv(path,catalog,queries,rows):
    pack.need(len(queries)==rows and len({str(r["query_id"]) for r in queries})==rows)
    valid={str(r["item_id"]) for r in catalog}
    with path.open(encoding="utf-8",newline="") as f:
        reader=csv.reader(f); pack.need(next(reader)==["query_id"]+[f"item_id_{i}" for i in range(1,11)])
        count=0
        for count,row in enumerate(reader,1):
            pack.need(count<=rows and len(row)==11 and row[0]==str(queries[count-1]["query_id"])
                      and len(set(row[1:]))==10 and all(v in valid for v in row[1:]))
        pack.need(count==rows)


def replay(args):
    import gpu_multi_fusion as mf
    mf.ge.libs()
    target=pack.clean(args.out_dir); pack.need(not target.exists(),4)
    for source in (args.data_dir,args.retrieval_root,args.score_root):
        pack.need(target!=source and source not in target.parents and target not in source.parents,2)
    ret,scores,recipe,final=verify_inputs(args)
    target.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="nov20_fusion_replay_",dir=target.parent) as temporary:
        stage=Path(temporary)/"output"; stage.mkdir(); run=stage/"fusion"; run.mkdir()
        shutil.copyfile(args.score_root/"fusion/recipe.json",run/"recipe.json")
        ns=argparse.Namespace(data_dir=args.data_dir,run_dir=run,pool_run=args.retrieval_root/"parent600",
            words_run=args.retrieval_root/"words3",category_run=args.retrieval_root/"category",chunk=64,
            ce_scores=args.score_root/"ce/test_scores.npz",ltr_scores=args.score_root/"selected/test_scores.npz",
            e5_scores=args.score_root/"e5/test_scores.npz")
        # Only manifest path separators are adapted, in this new process. The
        # frozen source bytes, score metadata, ranking and numerical math stay exact.
        with pack.category_paths(),contextlib.redirect_stdout(io.StringIO()): mf.test(ns)
        prediction=pack.read(run/"prediction_receipt.json")
        pack.need(prediction["provenance"]==recipe["provenance"] and prediction["gold_used"] is False
                  and prediction["csv_sha256"]==pack.sha(run/"predictions.csv")==final["csv_sha256"])
        with contextlib.redirect_stdout(io.StringIO()): _,catalog,_,queries,_=mf.ge.common_data(ns,test=True)
        validate_csv(run/"predictions.csv",catalog,queries,final["rows"])
        names=("predictions.csv","2025320605_final.csv")
        for name in names:
            shutil.copyfile(run/"predictions.csv",stage/name)
            pack.need(pack.sha(stage/name)==final["csv_sha256"])
        receipt={"version":1,"cached_scores_only":True,"model_forward_recomputed":False,
            "retrieval_manifest":ret["fingerprint"],"score_manifest":scores["fingerprint"],
            "selected_recipe_fingerprint":recipe["fingerprint"],"original_final_receipt_sha256":pack.sha(args.score_root/"final/receipt.json"),
            "csv_files":{n:pack.sha(stage/n) for n in names},"matches_original_final_sha256":True,"rows":len(queries),
            "data_hashes":final["data_hashes"],"model_sha256":final["model_sha256"],"provenance":recipe["provenance"],
            "source_hashes":pack.tools(),"audit_used":False,"test_tuning":False,"kaggle_claim":False}
        pack.immutable_json(stage/"replay_receipt.json",receipt)
        os.replace(stage,target)
    pack.emit(cached_fusion_replayed=1,rows=final["rows"],csv_sha_matched=1)


def parser_for():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command",nargs="?",choices=("replay","self-test"),default="replay")
    for name in ("data-dir","retrieval-root","score-root","out-dir"): p.add_argument("--"+name,type=Path)
    return p


def main(argv=None):
    try:
        args=parser_for().parse_args(argv)
        if args.command=="self-test": return self_test()
        for name in ("data_dir","retrieval_root","score_root","out_dir"):
            pack.need(getattr(args,name) is not None,2); setattr(args,name,pack.clean(getattr(args,name)))
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=4): replay(args)
        return 0
    except pack.Failure as e: code=e.code
    except KeyboardInterrupt: pack.emit(interrupted=1); return 130
    except Exception as e: code=getattr(e,"code",1)
    pack.emit(error_code=code); return code


def self_test():
    return synthetic_tests()


def synthetic_tests():
    import copy
    import numpy as np
    import gpu_multi_fusion as mf
    from unittest.mock import patch
    mf.ge.libs(); checks=0
    def fails(call,code=7):
        try: call()
        except pack.Failure as e: pack.need(e.code==code)
        else: raise pack.Failure(code)
    with tempfile.TemporaryDirectory(prefix="nov20_replay_synthetic_") as temporary:
        root=Path(temporary); r=root/"retrieval"; s=root/"scores"; r.mkdir(); s.mkdir()
        hashes={n:pack.signature(n) for n in pack.DATA}
        pool=np.arange(24,dtype=np.int32).reshape(2,12); ids=["synthetic_a","synthetic_b"]
        ranks=np.tile(np.arange(12),(2,1)); base={"source_hashes":hashes,"synthetic_frozen_pool":1}
        base_terms={n:mf.glf.rank_term(ranks) for n in ("sparse","word","category")}
        for component in ("ce","selected","e5"):
            (s/component).mkdir()
            np.savez(s/component/"test_scores.npz",pool=pool[:,::-1],scores=np.tile(np.arange(12),(2,1)).astype(np.float32),
                query_ids=np.array(ids),checkpoint_sha256=np.array(component+"-sha"),
                data_hashes_json=np.array(json.dumps(hashes)),scoring_config_json=np.array('{"synthetic":1}'))
        opts=argparse.Namespace(data_dir=root/"unused_data",retrieval_root=r,score_root=s,out_dir=root/"output")
        ns=argparse.Namespace(ce_scores=s/"ce/test_scores.npz",ltr_scores=s/"selected/test_scores.npz",e5_scores=s/"e5/test_scores.npz")
        def fake_base(a,split): return pool,ids,dict(base_terms),base
        with patch.object(mf,"base_inputs",side_effect=fake_base):
            _,_,terms,provenance,_=mf.build_terms(ns,"test")
        weights={"sparse":1.,"word":.5,"category":.25,"ce":.5,"ltr":.5,"e5":.25}
        recipe={"version":1,"offset":30,"terms":list(terms),"weights":weights,"grid":{n:list(v) for n,v in mf.GRID.items()},
                "provenance":provenance,"dev_recall_at_10":.5,"selection_biased_dev":True,"audit_used":False}
        recipe["fingerprint"]=mf.signature(recipe); mf.validate_recipe(recipe)
        (s/"fusion").mkdir(); pack.immutable_json(s/"fusion/recipe.json",recipe)
        catalog=[{"item_id":str(i)} for i in range(24)]; queries=[{"query_id":v} for v in ids]
        class Common:
            def submit(self,catalog,rows,top,path):
                with path.open("w",encoding="utf-8",newline="") as f:
                    w=csv.writer(f); w.writerow(["query_id"]+[f"item_id_{i}" for i in range(1,11)])
                    for q,items in zip(rows,top): w.writerow([q["query_id"]]+[catalog[int(i)]["item_id"] for i in items])
        def fake_data(a,test=True):
            pack.need(test is True)
            return Common(),catalog,[],queries,(np.array([],int),)*3
        expected=root/"expected.csv"; Common().submit(catalog,queries,mf.glf.fuse(pool,terms,weights),expected)
        final={"rows":2,"items_per_row":10,"selected_nn":0,"selected_recipe_fingerprint":recipe["fingerprint"],
               "data_hashes":hashes,"provenance":provenance,"csv_sha256":pack.sha(expected),
               "csv_files":{n:pack.sha(expected) for n in ("predictions.csv","2025320605_final.csv")},
               "model_sha256":{n:v["checkpoint_sha256"] for n,v in provenance["extras"].items()},
               "audit_used":False,"test_tuning":False}
        (s/"final").mkdir(); pack.immutable_json(s/"final/receipt.json",final)
        ret={"kind":"retrieval","fingerprint":"retrieval","context":{"fusion":base,"data_hashes":hashes,"tool_source_hashes":{}}}
        scores={"kind":"scores","fingerprint":"scores","context":{"fusion":base,"data_hashes":hashes,"tool_source_hashes":{},
            "retrieval_manifest_fingerprint":"retrieval","recipe_fingerprint":recipe["fingerprint"],"cached_scores_only":True,
            "final_csv_sha256":final["csv_sha256"],"model_sha256":final["model_sha256"],"selected_nn":0}}
        # Real production schema refuses anything but19858; only the synthetic
        # integration verifier below supplies the tiny2-row reference.
        production_final={**final,"rows":19858}
        validate_spec(ret,scores,recipe,production_final); checks+=1
        for key,value in (("selected_recipe_fingerprint","wrong"),("csv_sha256","0"*64),("data_hashes",{})):
            bad=copy.deepcopy(production_final); bad[key]=value
            fails(lambda b=bad:validate_spec(ret,scores,recipe,b))
        bad=copy.deepcopy(recipe); bad["provenance"]["extras"]["e5"]["checkpoint_sha256"]="wrong"
        fails(lambda:validate_spec(ret,scores,bad,production_final)); checks+=1
        def fake_verify(a): return ret,scores,recipe,final
        with patch(__name__+".verify_inputs",side_effect=fake_verify),patch.object(mf,"base_inputs",side_effect=fake_base), \
             patch.object(mf.ge,"common_data",side_effect=fake_data),contextlib.redirect_stdout(io.StringIO()) as log:
            replay(opts)
        receipt=pack.read(opts.out_dir/"replay_receipt.json")
        pack.need(len(log.getvalue().strip().splitlines())==1 and receipt["cached_scores_only"] is True
                  and receipt["model_forward_recomputed"] is False and receipt["csv_files"]==final["csv_files"]
                  and pack.sha(opts.out_dir/"2025320605_final.csv")==final["csv_sha256"]); checks+=1
        with patch(__name__+".verify_inputs",side_effect=fake_verify): fails(lambda:replay(opts),4)
        checks+=1
        bad=copy.deepcopy(final); bad["csv_sha256"]="0"*64; opts.out_dir=root/"mismatch_output"
        with patch(__name__+".verify_inputs",return_value=(ret,scores,recipe,bad)),patch.object(mf,"base_inputs",side_effect=fake_base), \
             patch.object(mf.ge,"common_data",side_effect=fake_data):
            fails(lambda:replay(opts))
        pack.need(not opts.out_dir.exists()); checks+=1
        import gpu_category as category
        original=category.Path
        with pack.category_paths(): pack.need((category.Path(root)/r"models\query_dual.npy").as_posix().endswith("models/query_dual.npy"))
        pack.need(category.Path is original); checks+=1
        validate_csv(expected,catalog,queries,2)
        bad_csv=root/"bad.csv"; bad_csv.write_text(expected.read_text().replace("synthetic_a","wrong",1))
        fails(lambda:validate_csv(bad_csv,catalog,queries,2)); checks+=1
        pack.synthetic_score_test(root/"completed_pipeline_fixture"); checks+=1
    pack.emit(self_test_passed=1,checks=checks)
    return 0


if __name__=="__main__": sys.exit(main())
