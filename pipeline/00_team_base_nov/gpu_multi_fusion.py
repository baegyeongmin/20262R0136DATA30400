"""Independent six-component frozen rank fusion; no score or final-refit claim.

    python gpu_multi_fusion.py self-test
    python gpu_multi_fusion.py --data-dir D --pool-run P --words-run W --category-run C --run-dir F \
        --ce-scores CE_DEV.npz --ltr-scores LTR_OR_NN_DEV.npz --e5-scores E5_DEV.npz dev
    python gpu_multi_fusion.py --data-dir D --pool-run P --words-run W --category-run C --run-dir F \
        --ce-scores CE_TEST.npz --ltr-scores LTR_OR_NN_TEST.npz --e5-scores E5_TEST.npz test

Uses frozen gpu_late_fusion (glf) ranking/alignment/extra loaders and frozen
gpu_retrieval_fusion (grf) verified inputs. E5 is an independent standard pool
score NPZ, NOT an alias of LTR. Present components: sparse1, word{.5,1},
category{.25,.5}, CE{.5,1,1.5}, LTR/NN{0,.5,1}, E5{0,.25,.5}: 108 trials.
Every absent component has weight0 only. Sparse/pool is always required. Words
and category are optional; the partial-input path uses the SAME frozen loaders,
order/model/hash checks and grf rank/cosine/category math individually.

Terms are 1/(31+rank); extras rank in their own lists and map onto the target
pool by catalog position. Missing products contribute0, pads cannot be selected,
ties preserve pool order. Dev selects Recall@10, ties keep the first trial.
recipe.json freezes exact component presence, weights, source/code/model/config
identities. Test requires identical split-independent provenance; no final-refit
lineage exception, test labels, tuning or audit evaluation. Split file hashes
and query/pool hashes are receipts, not split-independent scoring identities.
Only final numeric summaries reach stdout; all trials go to dev_receipt.json.

CPU4, --chunk64 bounds word-cosine blocks. Real runtime/RAM unmeasured. Source
and input runs are read-only, output isolated, no overwrite or network calls.
Errors:1 unexpected,2 CLI,3 missing/schema,4 overwrite,6 nonfinite,7 provenance.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import itertools
import json
import os
from pathlib import Path
import sys
import tempfile

sys.dont_write_bytecode = True
import numpy as np
import gpu_late_fusion as glf
import gpu_retrieval_fusion as grf
import gpu_experiment as ge
from gpu_experiment import atomic_json, digest, emit, read_json, require, signature

ROOT = Path(__file__).resolve().parent
VERSION = 1
EXTRAS = ("ce", "ltr", "e5")
GRID = {"word": (.5, 1.), "category": (.25, .5), "ce": (.5, 1., 1.5),
        "ltr": (0., .5, 1.), "e5": (0., .25, .5)}


def code_hashes():
    names = (Path(__file__).name, "gpu_late_fusion.py", "gpu_retrieval_fusion.py")
    return {n: digest(ROOT / n) for n in names}


def partial_inputs(args, split):
    """Frozen grf.inputs checks/math for whichever optional base runs exist."""
    import gpu_words as gw
    import gpu_category as gc
    meta, stored = grf.gp.load_pool(argparse.Namespace(run_dir=args.pool_run, data_dir=args.data_dir), split)
    pool, ids = stored["pool"], stored["query_ids"].tolist()
    terms = {"sparse": glf.rank_term(stored["sparse_rank"])}
    provenance = {"pool_fingerprint": meta["fingerprint"], "pool_code_hashes": meta["code_hashes"],
                  "word_model_sha256": None, "word_products_sha256": None,
                  "category_manifest_sha256": None, "source_hashes": grf.gx.data_hashes(args),
                  "code_hashes": grf.code_hashes()}
    require(provenance["source_hashes"] == meta["source_hashes"], 7)
    if args.words_run is not None:
        manifest, selected = gw.load_run(argparse.Namespace(run_dir=args.words_run, data_dir=args.data_dir))
        require(selected["model_sha256"] == meta["word_model_sha256"]
                and selected["split_hash"] == meta["split_hash"]
                and selected["source_hashes"] == meta["source_hashes"], 7)
        products = np.load(args.words_run / "products.npy", mmap_mode="r", allow_pickle=False)
        require(products.shape[0] == 50000, 7)
        if split == "dev":
            with np.load(args.words_run / "alignment.npz", allow_pickle=False) as z:
                require(z["dev_query_ids"].tolist() == ids, 7)
            vector_path = args.words_run / "dev_vectors.npy"
        else:
            proof = read_json(args.words_run / "prediction_manifest.json")
            vector_path = args.words_run / "test_vectors.npy"
            require(proof["model_sha256"] == selected["model_sha256"]
                    and proof["test_vectors_sha256"] == digest(vector_path)
                    and proof["test_order_sha256"] == gw.signature(ids), 7)
        vectors = np.load(vector_path, allow_pickle=False)
        require(vectors.shape == (len(ids), products.shape[1]), 7)
        terms["word"] = glf.rank_term(grf.within_rank(grf.pool_cosine(vectors, products, pool, args.chunk), pool))
        provenance.update(word_model_sha256=selected["model_sha256"],
                          word_products_sha256=manifest["artifacts"]["products.npy"])
        products._mmap.close()
    if args.category_run is not None:
        category = gc.load_category_run(args.category_run, data_dir=args.data_dir)
        require(category["alignment"][split + "_query_ids"].tolist() == ids, 7)
        sha = digest(args.category_run / "manifest.json")
        if meta["category"] is not None:
            require(meta["category"]["manifest_sha256"] == sha, 7)
        scores = gc.score_pairs(category["query_" + split], category["products"], np.where(pool >= 0, pool, 0))
        terms["category"] = glf.rank_term(grf.within_rank(scores, pool))
        provenance["category_manifest_sha256"] = sha
    return pool, ids, terms, provenance


def base_inputs(args, split):
    if args.words_run is None or args.category_run is None:
        return partial_inputs(args, split)
    pool, ids, ranks, provenance, _ = grf.inputs(args, split)
    terms = dict(zip(("sparse", "word", "category"), map(glf.rank_term, ranks)))
    return pool, ids, terms, provenance


def build_terms(args, split):
    with contextlib.redirect_stdout(io.StringIO()):
        pool, ids, terms, base = base_inputs(args, split)
    extras, files = {}, {}
    for name in EXTRAS:
        path = getattr(args, name + "_scores")
        if path is None:
            extras[name] = None
            continue
        before = digest(path)
        source_pool, scores, meta = glf.load_extra(path, ids, base["source_hashes"])
        require(before == digest(path), 7)
        terms[name] = glf.align(pool, source_pool, glf.source_rrf(source_pool, scores))
        extras[name], files[name] = meta, before
    require(pool.ndim == 2 and len(ids) == len(pool) and len(set(ids)) == len(ids)
            and np.issubdtype(pool.dtype, np.integer) and pool.min() >= -1 and pool.max() < glf.CATALOG
            and ((pool >= 0).sum(1) >= 10).all()
            and all(len(np.unique(r[r >= 0])) == int((r >= 0).sum()) for r in pool), 7)
    require("sparse" in terms and all(v.shape == pool.shape and np.isfinite(v).all() for v in terms.values()), 6)
    provenance = {"fusion": base, "code_hashes": code_hashes(), "extras": extras}
    receipt = {"extra_files_sha256": files, "query_order_sha256": signature(list(ids)),
               "pool_sha256": signature(pool.tolist())}
    return pool, ids, terms, provenance, receipt


def options_for(terms):
    require("sparse" in terms and set(terms) <= {"sparse", *GRID}, 7)
    return {name: GRID[name] if name in terms else (0.,) for name in GRID}


def grid_search(pool, terms, labels):
    require(labels.shape == (len(pool),), 7)
    options = options_for(terms)
    trials, best = [], None
    for values in itertools.product(*options.values()):
        weights = {"sparse": 1., **dict(zip(options, values))}
        trial = {**weights, "dev_recall_at_10": glf.recall(glf.fuse(pool, terms, weights), labels)}
        trials.append(trial)
        if best is None or trial["dev_recall_at_10"] > best["dev_recall_at_10"]:
            best = trial
    return trials, best


def validate_recipe(recipe):
    value = dict(recipe)
    fingerprint = value.pop("fingerprint", None)
    require(fingerprint is not None and signature(value) == fingerprint
            and value["version"] == VERSION and value["offset"] == glf.OFFSET
            and value["grid"] == {n: list(v) for n, v in GRID.items()}
            and value["audit_used"] is False and value["selection_biased_dev"] is True, 7)
    terms = value["terms"]
    options = options_for(dict.fromkeys(terms))
    weights = value["weights"]
    require(len(set(terms)) == len(terms) and set(weights) == {"sparse", *GRID}
            and weights["sparse"] == 1. and all(weights[n] in options[n] for n in GRID), 7)
    require(set(terms) & set(EXTRAS) == {n for n, v in value["provenance"]["extras"].items() if v is not None}, 7)
    return fingerprint


def dev(args):
    path = args.run_dir / "recipe.json"
    require(not path.exists() and not (args.run_dir / "predictions.csv").exists(), 4)
    pool, ids, terms, provenance, inputs_receipt = build_terms(args, "dev")
    common, catalog, train, _, splits = ge.common_data(args, test=False)
    rows = [train[int(i)] for i in splits[1]]
    require([str(r["query_id"]) for r in rows] == list(ids), 7)
    labels = common.gold_indices(catalog, rows)  # dev evaluation only
    trials, best = grid_search(pool, terms, labels)
    weights = {n: best[n] for n in ("sparse", *GRID)}
    recipe = {"version": VERSION, "offset": glf.OFFSET, "terms": list(terms), "weights": weights,
              "grid": {n: list(v) for n, v in GRID.items()}, "provenance": provenance,
              "dev_recall_at_10": best["dev_recall_at_10"], "selection_biased_dev": True, "audit_used": False}
    recipe["fingerprint"] = signature(recipe)
    validate_recipe(recipe)
    atomic_json(path, recipe)
    coverage = float(np.any(pool == labels[:, None], axis=1).mean())
    atomic_json(args.run_dir / "dev_receipt.json", {"recipe_fingerprint": recipe["fingerprint"],
                "trials": trials, "best": best, "queries": len(ids), "dev_pool_coverage": coverage,
                "selection_biased_dev": True, **inputs_receipt})
    emit(recipe_frozen=1, trials=len(trials), best_dev_recall_at_10=best["dev_recall_at_10"],
         dev_pool_coverage=coverage, **{f"w_{n}": v for n, v in weights.items()})


def test(args):
    target = args.run_dir / "predictions.csv"
    require(not target.exists(), 4)
    recipe = read_json(args.run_dir / "recipe.json")
    fingerprint = validate_recipe(recipe)
    for name in EXTRAS:
        require((getattr(args, name + "_scores") is None) == (recipe["provenance"]["extras"][name] is None), 7)
    pool, ids, terms, provenance, inputs_receipt = build_terms(args, "test")
    require(provenance == recipe["provenance"] and list(terms) == recipe["terms"], 7)
    top = glf.fuse(pool, terms, recipe["weights"])
    common, catalog, _, rows, _ = ge.common_data(args, test=True)
    require([str(r["query_id"]) for r in rows] == list(ids), 7)
    with contextlib.redirect_stdout(io.StringIO()):
        common.submit(catalog, rows, top, target)
    atomic_json(args.run_dir / "prediction_receipt.json", {"recipe_fingerprint": fingerprint,
                "weights": recipe["weights"], "terms": list(terms), "provenance": provenance,
                "csv_sha256": digest(target), "rows": len(ids), "gold_used": False,
                "test_tuning": False, "audit_used": False, **inputs_receipt})
    emit(prediction_complete=1, rows=len(ids))


def self_test(args):
    checks = 0
    def fails(call, code=7):
        try: call()
        except ge.ExperimentError as e: require(e.code == code)
        else: raise ge.ExperimentError(code)
    source = np.array([[8, -1, 6, 5]])
    scores = np.array([[.1, np.nan, .5, .7]], np.float32)
    target = np.array([[5, 6, 7, 8, -1]])
    require(np.allclose(glf.align(target, source, glf.source_rrf(source, scores)),
                        [[1/31, 1/32, 0, 1/33, 0]])); checks += 1
    require(glf.fuse(target, {"sparse": np.zeros(target.shape)}, {"sparse": 1}, 4).tolist() == [[5,6,7,8]])
    fails(lambda: glf.fuse(target, {"sparse": np.zeros(target.shape)}, {"sparse": 1}, 5), 3); checks += 1
    pool = np.arange(24, dtype=np.int32).reshape(2,12)
    ranks = np.tile(np.arange(12), (2,1))
    terms = {n: glf.rank_term(ranks) for n in ("sparse", *GRID)}
    trials, best = grid_search(pool, terms, np.array([0,12]))
    require(len(trials) == 108 and best is trials[0]); checks += 1
    for missing in GRID:
        limited = {n: v for n,v in terms.items() if n != missing}
        ts, _ = grid_search(pool, limited, np.array([0,12]))
        require(all(t[missing] == 0 for t in ts) and len(ts) == 108//len(GRID[missing]))
    ts, _ = grid_search(pool, {"sparse": terms["sparse"]}, np.array([0,12]))
    require(len(ts) == 1 and all(ts[0][n] == 0 for n in GRID)); checks += 1
    with tempfile.TemporaryDirectory(prefix="multi_fusion_synthetic_") as temporary:
        root = Path(temporary); data = {"catalog.json":"c", "train_gold.json":"t", "test_queries.json":"q"}
        # Exercise partial verified-input wiring with fabricated artifacts only;
        # retain the real frozen cosine, within-pool rank and category pair math.
        import gpu_words as gw
        import gpu_category as gc
        from unittest.mock import patch
        words_path, cat_path = root/"words", root/"category"
        words_path.mkdir(); cat_path.mkdir()
        (cat_path/"manifest.json").write_text("{}", encoding="utf-8")
        product_vectors=np.tile(np.array([[1.,0.],[0.,1.]],np.float32),(25000,1))
        query_vectors=np.eye(2,dtype=np.float32)
        np.save(words_path/"products.npy",product_vectors)
        np.save(words_path/"dev_vectors.npy",query_vectors)
        np.savez(words_path/"alignment.npz",dev_query_ids=np.array(["a","b"]))
        base_meta={"fingerprint":"base", "code_hashes":{}, "word_model_sha256":"word-sha",
                   "split_hash":"split", "source_hashes":data, "category":None}
        base_pool={"pool":pool,"query_ids":np.array(["a","b"]),"sparse_rank":ranks}
        selection={"model_sha256":"word-sha","split_hash":"split","source_hashes":data}
        manifest={"artifacts":{"products.npy":digest(words_path/"products.npy")}}
        category={"alignment":{"dev_query_ids":np.array(["a","b"])},
                  "query_dev":query_vectors,"products":product_vectors}
        partial=argparse.Namespace(pool_run=root/"pool",data_dir=root/"unused",words_run=None,category_run=None,chunk=1)
        with patch.object(grf.gp,"load_pool",return_value=(base_meta,base_pool)), \
             patch.object(grf.gx,"data_hashes",return_value=data), \
             patch.object(gw,"load_run",return_value=(manifest,selection)), \
             patch.object(gc,"load_category_run",return_value=category):
            _, ids, got, prov=partial_inputs(partial,"dev")
            require(set(got)=={"sparse"} and ids==["a","b"] and prov["word_model_sha256"] is None); checks+=1
            partial.words_run=words_path
            _, _, got, prov=partial_inputs(partial,"dev")
            require(set(got)=={"sparse","word"} and prov["word_model_sha256"]=="word-sha"
                    and np.array_equal(got["word"],glf.rank_term(grf.within_rank(
                        grf.pool_cosine(query_vectors,product_vectors,pool,1),pool)))); checks+=1
            partial.words_run=None; partial.category_run=cat_path
            _, _, got, prov=partial_inputs(partial,"dev")
            require(set(got)=={"sparse","category"} and prov["category_manifest_sha256"]==digest(cat_path/"manifest.json")
                    and np.isfinite(got["category"]).all()); checks+=1
        def write(split, name, *, ids=None, checkpoint=None, config=None):
            ids = ids or (["a","b"] if split == "dev" else ["c","d"])
            path = root/f"{name}_{split}.npz"
            np.savez(path, pool=pool[:,::-1], scores=np.tile(np.arange(12), (2,1)).astype(np.float32),
                query_ids=np.array(ids), checkpoint_sha256=np.array(checkpoint or name+"-sha"),
                data_hashes_json=np.array(json.dumps(data)), scoring_config_json=np.array(config or name+"-config"))
            return path
        opts = argparse.Namespace(run_dir=root/"out", words_run=root/"words", category_run=root/"cat")
        original_base, original_data = base_inputs, ge.common_data
        class Common:
            def gold_indices(self, catalog, rows):
                require([r["query_id"] for r in rows] == ["a","b"], 7)
                return np.array([0,12])
            def submit(self, catalog, rows, top, path):
                require(top.shape == (2,10) and (top >= 0).all())
                path.write_text("query_id,"+",".join(f"item_id_{i}" for i in range(1,11))+"\n"+
                    "\n".join(r["query_id"]+","+",".join(map(str,t)) for r,t in zip(rows,top))+"\n", encoding="utf-8")
        def fake_base(a, split):
            ids = ["a","b"] if split == "dev" else ["c","d"]
            return pool, ids, {n: terms[n] for n in ("sparse","word","category")}, {"source_hashes":data,"frozen":"base"}
        def fake_data(a, test=False):
            devrows=[{"query_id":"a"},{"query_id":"b"}]
            testrows=[{"query_id":"c"},{"query_id":"d"}]
            return Common(), [], devrows, testrows, (np.array([],int), np.arange(2), np.array([],int))
        global_bindings = globals()
        global_bindings["base_inputs"], ge.common_data = fake_base, fake_data
        try:
            for name in EXTRAS: setattr(opts,name+"_scores",write("dev",name))
            _, _, got, prov, _ = build_terms(opts,"dev")
            require(set(got) == {"sparse", *GRID} and len(prov["extras"]) == 3
                    and prov["extras"]["e5"]["checkpoint_sha256"] == "e5-sha"); checks += 1
            write("dev","e5",ids=["b","a"])
            fails(lambda: build_terms(opts,"dev")); write("dev","e5"); checks += 1
            with contextlib.redirect_stdout(io.StringIO()) as output: dev(opts)
            require(len(output.getvalue().strip().splitlines()) == 1
                    and len(read_json(opts.run_dir/"dev_receipt.json")["trials"]) == 108); checks += 1
            for name in EXTRAS: setattr(opts,name+"_scores",write("test",name))
            _, _, _, testprov, _ = build_terms(opts,"test")
            require(testprov == prov); checks += 1
            write("test","e5",checkpoint="wrong")
            fails(lambda: test(opts)); write("test","e5")
            write("test","ce",config="wrong")
            fails(lambda: test(opts)); write("test","ce"); checks += 1
            opts.e5_scores = None; fails(lambda: test(opts)); opts.e5_scores = root/"e5_test.npz"
            with contextlib.redirect_stdout(io.StringIO()) as output: test(opts)
            receipt = read_json(opts.run_dir/"prediction_receipt.json")
            require(receipt["gold_used"] is False and receipt["provenance"] == prov
                    and len(output.getvalue().strip().splitlines()) == 1); checks += 1
            recipe = read_json(opts.run_dir/"recipe.json"); recipe["weights"]["e5"] = 99
            fails(lambda: validate_recipe(recipe)); checks += 1
        finally:
            global_bindings["base_inputs"], ge.common_data = original_base, original_data
    emit(self_test_passed=1, checks=checks)


def parser_for():
    p = ge.NumericParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    def paths(x, suppress=False):
        default = lambda v: argparse.SUPPRESS if suppress else v
        x.add_argument("--data-dir",type=Path,default=default(Path(os.environ.get("PROJECT_DATA",ROOT.parent/"project_release"/"project_release"))))
        x.add_argument("--run-dir",type=Path,default=default(ROOT/"gpu_runs"/"multi_fusion"))
        for name in ("pool-run","words-run","category-run","ce-scores","ltr-scores","e5-scores"):
            x.add_argument("--"+name,type=Path,default=default(None))
        x.add_argument("--chunk",type=int,default=default(64))
    paths(p); commands=p.add_subparsers(dest="command",required=True,parser_class=ge.NumericParser)
    for name, fn in (("dev",dev),("test",test),("self-test",self_test)):
        x=commands.add_parser(name); paths(x,True); x.set_defaults(func=fn)
    return p


def main(argv=None):
    try:
        args=parser_for().parse_args(argv)
        names=("data_dir","run_dir","pool_run","words_run","category_run","ce_scores","ltr_scores","e5_scores")
        for name in names:
            value=getattr(args,name)
            setattr(args,name,None if value is None else value.expanduser().resolve())
        require(args.chunk > 0,2)
        if args.command != "self-test":
            require(args.pool_run is not None,2)
            glf.check_paths(args)
            require(args.e5_scores is None or not args.e5_scores.is_relative_to(args.run_dir),2)
        ge.libs()
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=4): args.func(args)
        return 0
    except ge.ExperimentError as e: emit(error_code=e.code); return e.code
    except KeyboardInterrupt: emit(interrupted=1); return 130
    except Exception: emit(error_code=1); return 1


if __name__ == "__main__": sys.exit(main())
