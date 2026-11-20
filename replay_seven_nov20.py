"""Replay the selected Nov20 SEVEN-source fusion from verified CACHED scores.

    python replay_seven_nov20.py --data-dir DATA --artifact-root ASSETS --out-dir NEW
    python replay_seven_nov20.py self-test

ASSETS contains parent600/, words3/, category/, swc200/, e5/, ltr312/,
nn312/, fusion_nn/, fusion_seven/. Each score directory contains dev_scores.npz
and test_scores.npz. fusion_nn holds the unchanged base recipe/dev receipt;
fusion_seven holds the accepted original-tree recipe/dev/prediction receipts.
ltr312 needs ranker.txt + selection.json; nn312 needs best.pt,
normalization.npz + selection.json. No LTR training features, model forwards,
training, dev search, audit scoring, downloads or network. Frozen loaders still
verify the complete words/category runs and parent pools; stored word-vector
cosines/category coherence are recomputed with their original bounded math.

The original seven-source prediction receipt must exist. Its CSV hash is the
reference, not a new selectable target. Copies of both recipes remain byte exact.
Only after provenance, ordered 19858-row CSV contract and original CSV SHA match
are predictions.csv, 2025320605_final.csv and replay_receipt.json published in
a NEW output directory. All stdout is numeric JSON. No actual data is used by
self-test. Errors 2 arguments, 3 missing, 4 overwrite, 7 identity/contract.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

sys.dont_write_bytecode = True
import prepare_nov20_replay as pack
import gpu_seven_fusion as seven

OFFICIAL = seven.OFFICIAL
ROWS = 19858
ROOT = Path(__file__).resolve().parent
LAYOUT = ("parent600", "words3", "category", "swc200", "e5", "ltr312",
          "nn312", "fusion_nn", "fusion_seven")


def namespace(args, run=None, base=None, split="dev"):
    root = args.artifact_root
    return argparse.Namespace(data_dir=args.data_dir, run_dir=run or root/"fusion_seven",
        base_fusion_run=base or root/"fusion_nn", pool_run=root/"parent600",
        words_run=root/"words3", category_run=root/"category", chunk=args.chunk,
        ce_scores=root/"swc200"/f"{split}_scores.npz",
        ltr_scores=root/"nn312"/f"{split}_scores.npz",
        e5_scores=root/"e5"/f"{split}_scores.npz",
        tree_scores=root/"ltr312"/f"{split}_scores.npz")


def validate_selection(recipe, dev, prediction, base_identity, rows=ROWS):
    seven.validate_seal(recipe, base_identity)
    pack.need(recipe["accepted"] is True and recipe["rejected"] is False
        and recipe["provenance"]["tree"]["candidate"] == "original_ltr")
    pack.need(dev["recipe_fingerprint"] == recipe["fingerprint"]
        and dev["accepted"] is True and dev["rejected"] is False
        and dev["selection_biased_dev"] is True and dev["queries"] == 2000
        and dev["base_dev_recall_at_10"] == base_identity["dev_recall_at_10"]
        and dev["best"] == {"tree_weight": recipe["tree_weight"],
                              "dev_recall_at_10": recipe["dev_recall_at_10"]})
    trials = dev["trials"]
    pack.need(len(trials) == 4 and [t["tree_weight"] for t in trials] == list(seven.GRID)
        and trials[0]["dev_recall_at_10"] == base_identity["dev_recall_at_10"]
        and all(0 <= t["dev_recall_at_10"] <= 1 for t in trials))
    # Verify the recorded four-trial selection; never recompute a dev grid.
    best = max(trials, key=lambda t: t["dev_recall_at_10"])
    pack.need(best == dev["best"])
    pack.need(prediction["recipe_fingerprint"] == recipe["fingerprint"]
        and prediction["provenance"] == recipe["provenance"]
        and prediction["tree"] == recipe["provenance"]["tree"]
        and prediction["weights"] == recipe["weights"]
        and prediction["base_weights_frozen"] is True
        and prediction["base_recipe_fingerprint"] == base_identity["recipe_fingerprint"]
        and prediction["base_recipe_sha256"] == base_identity["recipe_sha256"]
        and prediction["rows"] == rows and prediction["gold_used"] is False
        and prediction["test_tuning"] is False and prediction["audit_used"] is False
        and prediction["kaggle_claim"] is False)
    sha = prediction["csv_sha256"]
    pack.need(isinstance(sha, str) and len(sha) == 64 and all(c in "0123456789abcdef" for c in sha)
        and prediction["csv_files"] == {"predictions.csv": sha, OFFICIAL: sha})


def verify_models(root, recipe, nn_config):
    """Hash archival model bytes; never deserialize a checkpoint or load features."""
    tree = recipe["provenance"]["tree"]["metadata"]
    nn_meta = recipe["provenance"]["base"]["provenance"]["extras"]["ltr"]
    ltr, nn = pack.read(root/"ltr312/selection.json"), pack.read(root/"nn312/selection.json")
    pack.need(pack.sha(root/"ltr312/ranker.txt") == ltr["model_sha256"]
        == tree["checkpoint_sha256"] == nn_config["lgbm_sha256"]
        and ltr["fingerprint"] == nn_config["ltr_fingerprint"]
        and ltr["fit_only"] is True and ltr["audit_used"] is False
        and ltr["oof_fit_features"] is True and ltr["candidate_count"] == 400
        and ltr["feature_width"] == 312 and ltr["selection_biased_dev"] is True
        and ltr["dev_scores_sha256"] == pack.sha(root/"ltr312/dev_scores.npz"))
    pack.need(pack.sha(root/"nn312/best.pt") == nn["best_sha256"] == nn_meta["checkpoint_sha256"]
        and nn["scoring_config"] == nn_config
        and nn["source_fingerprint"] == nn_config["nn_source_fingerprint"]
        and pack.sha(root/"nn312/normalization.npz") == nn["normalization_sha256"]
        == nn_config["normalization_sha256"]
        and nn["dev_scores_sha256"] == pack.sha(root/"nn312/dev_scores.npz")
        and nn["fit_only"] is True and nn["audit_scored"] is False
        and nn["selection_biased_dev"] is True)
    return {"tree": ltr["model_sha256"], "nn": nn["best_sha256"],
        "ce": recipe["provenance"]["base"]["provenance"]["extras"]["ce"]["checkpoint_sha256"],
        "e5": recipe["provenance"]["base"]["provenance"]["extras"]["e5"]["checkpoint_sha256"]}


def verify_inputs(args):
    ns = namespace(args)
    base, _, config, identity = seven.load_base(ns)
    recipe = pack.read(ns.run_dir/"recipe.json")
    dev = pack.read(ns.run_dir/"dev_receipt.json")
    prediction = pack.read(ns.run_dir/"prediction_receipt.json")
    validate_selection(recipe, dev, prediction, identity)
    retrieval = pack.verify_retrieval(ns.words_run, ns.category_run, ns.pool_run, args.data_dir)
    pack.need(retrieval["fusion"] == base["provenance"]["fusion"])
    models = verify_models(args.artifact_root, recipe, config)
    pool, ids, terms, provenance, receipt = seven.inputs(ns, "dev")
    pack.need(pool.shape == (2000, 600) and len(ids) == 2000
        and provenance == recipe["provenance"] and receipt == dev["inputs"])
    del pool, ids, terms
    return recipe, prediction, retrieval, models


def validate_output(run, recipe, original, ns, rows=ROWS):
    current = pack.read(run/"prediction_receipt.json")
    pack.need(current == original and current["provenance"] == recipe["provenance"]
        and pack.sha(run/"predictions.csv") == pack.sha(run/OFFICIAL) == original["csv_sha256"])
    _, catalog, _, queries, _ = seven.mf.ge.common_data(ns, test=True)
    pack.need(len(queries) == rows and len({str(q["query_id"]) for q in queries}) == rows)
    seven.validate_csv(run/"predictions.csv", catalog, queries)
    return len(queries)


def replay(args):
    target = pack.clean(args.out_dir)
    pack.need(not target.exists(), 4)
    for source in (args.data_dir, args.artifact_root):
        pack.need(target != source and source not in target.parents and target not in source.parents, 2)
    with pack.category_paths(), contextlib.redirect_stdout(io.StringIO()):
        recipe, original, retrieval, models = verify_inputs(args)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="seven_cached_replay_", dir=target.parent) as temporary:
        stage = Path(temporary)/"output"; stage.mkdir()
        run, base = stage/"fusion_seven", stage/"fusion_nn"
        run.mkdir(); base.mkdir()
        copied = {}
        for name, folder in (("fusion_nn", base), ("fusion_seven", run)):
            for filename in ("recipe.json", "dev_receipt.json"):
                source = args.artifact_root/name/filename
                shutil.copyfile(source, folder/filename)
                pack.need(pack.sha(folder/filename) == pack.sha(source))
                copied[name+"/"+filename] = pack.sha(source)
        ns = namespace(args, run, base, "test")
        with pack.category_paths(), contextlib.redirect_stdout(io.StringIO()):
            seven.test(ns)  # Unchanged frozen test engine: no dev selection/labels.
            count = validate_output(run, recipe, original, ns)
        for name in ("predictions.csv", OFFICIAL):
            shutil.copyfile(run/name, stage/name)
            pack.need(pack.sha(stage/name) == original["csv_sha256"])
        receipt = {"version": 1, "cached_scores_only": True, "model_forward_recomputed": False,
            "training_features_required": False, "rows": count, "items_per_row": 10,
            "csv_files": original["csv_files"], "matches_original_prediction_sha256": True,
            "recipe_fingerprint": recipe["fingerprint"], "frozen_recipe_copies_sha256": copied,
            "original_prediction_receipt_sha256": pack.sha(args.artifact_root/"fusion_seven/prediction_receipt.json"),
            "data_hashes": retrieval["data_hashes"], "model_sha256": models,
            "provenance": recipe["provenance"], "selection_biased_dev": True,
            "dev_recall_at_10": recipe["dev_recall_at_10"], "audit_used": False,
            "test_tuning": False, "kaggle_claim": False,
            "source_hashes": {**seven.code_hashes(), **pack.tools(), Path(__file__).name: pack.sha(Path(__file__))}}
        pack.immutable_json(stage/"replay_receipt.json", receipt)
        pack.need(not target.exists(), 4)
        os.rename(stage, target)
    pack.emit(cached_seven_replayed=1, rows=count, csv_sha_matched=1)


def parser_for():
    p = seven.mf.ge.NumericParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", nargs="?", choices=("replay", "self-test"), default="replay")
    for name in ("data-dir", "artifact-root", "out-dir"):
        p.add_argument("--"+name, type=Path)
    p.add_argument("--chunk", type=int, default=32)
    return p


def main(argv=None):
    try:
        args = parser_for().parse_args(argv)
        if args.command == "self-test": return self_test()
        pack.need(args.chunk > 0, 2)
        for name in ("data_dir", "artifact_root", "out_dir"):
            pack.need(getattr(args, name) is not None, 2)
            setattr(args, name, pack.clean(getattr(args, name)))
        for name in LAYOUT: pack.need(pack.clean(args.artifact_root/name).is_dir(), 3)
        seven.mf.ge.libs()
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=4): replay(args)
        return 0
    except KeyboardInterrupt: pack.emit(interrupted=1); return 130
    except Exception as e:
        code = getattr(e, "code", 1); pack.emit(error_code=code); return code


def self_test():
    """Fabricated files only; real frozen seven engine/loaders/ranking/CSV writer."""
    import numpy as np
    from unittest.mock import patch
    seven.mf.ge.libs()
    checks = 0
    def fails(fn, code=7):
        try: fn()
        except Exception as e: pack.need(getattr(e, "code", None) == code)
        else: raise pack.Failure(code)
    with tempfile.TemporaryDirectory(prefix="seven_replay_synthetic_") as temporary:
        root = Path(temporary); assets = root/"assets"; assets.mkdir()
        for name in LAYOUT: (assets/name).mkdir()
        ids = {"dev": ["synthetic_a", "synthetic_b"], "test": ["synthetic_c", "synthetic_d"]}
        data = {n: seven.signature(n) for n in pack.DATA}
        pool = np.arange(24, dtype=np.int32).reshape(2, 12)
        source = np.full((2, 400), -1, np.int32); source[:, :12] = pool[:, ::-1]
        scores = np.full((2, 400), np.nan, np.float32); scores[:, :12] = np.arange(12)
        ranks = np.tile(np.arange(12), (2, 1))
        base_terms = {n: seven.mf.glf.rank_term(ranks) for n in ("sparse", "word", "category")}
        base_prov = {"source_hashes": data, "synthetic": True}
        for rel, content in (("ltr312/ranker.txt", b"synthetic-tree"), ("nn312/best.pt", b"synthetic-nn"),
                             ("nn312/normalization.npz", b"synthetic-normalization")):
            (assets/rel).write_bytes(content)
        tree_sha, nn_sha = pack.sha(assets/"ltr312/ranker.txt"), pack.sha(assets/"nn312/best.pt")
        cfg = {"model": "next_neural.Ranker64_32", "feature_width": 312, "candidates": 400,
            "ltr_fingerprint": "synthetic-ltr", "lgbm_sha256": tree_sha, "code_hashes": {},
            "nn_source_fingerprint": "synthetic-nn", "normalization_sha256": pack.sha(assets/"nn312/normalization.npz")}
        tree_cfg = {"fingerprint": "synthetic-ltr", "features": 312, "candidates": 400, "code_hashes": {}}
        for name, config, sha in (("nn312", cfg, nn_sha), ("ltr312", tree_cfg, tree_sha),
                                  ("swc200", {}, "synthetic-ce"), ("e5", {}, "synthetic-e5")):
            for split in ids:
                np.savez(assets/name/f"{split}_scores.npz", pool=source, scores=scores,
                    query_ids=np.asarray(ids[split]), checkpoint_sha256=np.array(sha),
                    scoring_config_json=np.array(json.dumps(config)), data_hashes_json=np.array(json.dumps(data)))
        opts = argparse.Namespace(data_dir=root/"unused_data", artifact_root=assets, out_dir=root/"output", chunk=2)
        def fake_base(a, split): return pool, ids[split], dict(base_terms), base_prov
        with patch.object(seven.mf, "base_inputs", side_effect=fake_base):
            _, _, terms, provenance, base_receipt = seven.mf.build_terms(namespace(opts), "dev")
        weights = {"sparse": 1., "word": .5, "category": .25, "ce": .5, "ltr": .5, "e5": .25}
        base = {"version": 1, "offset": 30, "terms": list(seven.TERMS), "weights": weights,
            "grid": {n: list(v) for n, v in seven.mf.GRID.items()}, "provenance": provenance,
            "dev_recall_at_10": .5, "selection_biased_dev": True, "audit_used": False}
        base["fingerprint"] = seven.signature(base)
        pack.immutable_json(assets/"fusion_nn/recipe.json", base)
        pack.immutable_json(assets/"fusion_nn/dev_receipt.json", {**base_receipt,
            "recipe_fingerprint": base["fingerprint"], "selection_biased_dev": True,
            "best": {**weights, "dev_recall_at_10": .5}})
        with patch.object(seven.mf, "base_inputs", side_effect=fake_base):
            _, _, all_terms, seven_prov, dev_input = seven.inputs(namespace(opts), "dev")
        recipe = {"version": 1, "offset": 30, "grid": list(seven.GRID), "base_weights_frozen": True,
            "weights": {**weights, "tree": .25}, "tree_weight": .25, "dev_recall_at_10": .75,
            "accepted": True, "rejected": False, "provenance": seven_prov,
            "code_hashes": seven.code_hashes(), "selection_biased_dev": True, "audit_used": False}
        recipe["fingerprint"] = seven.signature(recipe)
        dev = {"recipe_fingerprint": recipe["fingerprint"], "trials": [
            {"tree_weight": w, "dev_recall_at_10": .5 if w == 0 else .75} for w in seven.GRID],
            "best": {"tree_weight": .25, "dev_recall_at_10": .75}, "accepted": True, "rejected": False,
            "base_dev_recall_at_10": .5, "selection_biased_dev": True, "queries": 2000, "inputs": dev_input}
        pack.immutable_json(assets/"fusion_seven/recipe.json", recipe)
        pack.immutable_json(assets/"fusion_seven/dev_receipt.json", dev)
        ltr = {"model_sha256": tree_sha, "fingerprint": "synthetic-ltr", "fit_only": True,
            "audit_used": False, "oof_fit_features": True, "candidate_count": 400, "feature_width": 312,
            "selection_biased_dev": True, "dev_scores_sha256": pack.sha(assets/"ltr312/dev_scores.npz")}
        nn = {"best_sha256": nn_sha, "scoring_config": cfg, "source_fingerprint": "synthetic-nn",
            "normalization_sha256": cfg["normalization_sha256"], "fit_only": True, "audit_scored": False,
            "selection_biased_dev": True, "dev_scores_sha256": pack.sha(assets/"nn312/dev_scores.npz")}
        pack.immutable_json(assets/"ltr312/selection.json", ltr)
        pack.immutable_json(assets/"nn312/selection.json", nn)
        verify_models(assets, recipe, cfg); checks += 1
        catalog = [{"item_id": str(i)} for i in range(24)]
        queries = [{"query_id": v} for v in ids["test"]]
        class Common:
            def submit(self, catalog, rows, top, path):
                import csv
                with path.open("w", encoding="utf-8", newline="") as f:
                    w = csv.writer(f); w.writerow(["query_id"]+[f"item_id_{i}" for i in range(1, 11)])
                    for q, items in zip(rows, top): w.writerow([q["query_id"]]+[catalog[int(i)]["item_id"] for i in items])
        def fake_data(a, test=True):
            pack.need(test is True)
            return Common(), catalog, [], queries, (np.array([], int),)*3
        reference = root/"reference"; reference.mkdir()
        shutil.copyfile(assets/"fusion_seven/recipe.json", reference/"recipe.json")
        with patch.object(seven.mf, "base_inputs", side_effect=fake_base), \
             patch.object(seven.mf.ge, "common_data", side_effect=fake_data), contextlib.redirect_stdout(io.StringIO()):
            seven.test(namespace(opts, reference, split="test"))
        original = pack.read(reference/"prediction_receipt.json")
        shutil.copyfile(reference/"prediction_receipt.json", assets/"fusion_seven/prediction_receipt.json")
        identity = recipe["provenance"]["base"]
        validate_selection(recipe, dev, {**original, "rows": ROWS}, identity); checks += 1
        # Exercise production verification orchestration against fabricated
        # receipts/models; only retrieval IO and its large dev result are replaced.
        pack.immutable_json(assets/"fusion_seven/prediction_receipt.json", original)
        production_original = {**original, "rows": ROWS}
        (assets/"fusion_seven/prediction_receipt.json").write_text(json.dumps(production_original))
        with patch.object(pack, "verify_retrieval", return_value={"fusion": base_prov, "data_hashes": data}), \
             patch.object(seven, "inputs", return_value=(np.empty((2000, 600), np.int32),
                 list(range(2000)), {}, seven_prov, dev_input)):
            verified = verify_inputs(opts)
        pack.need(verified[0] == recipe and verified[1] == production_original); checks += 1
        (assets/"fusion_seven/prediction_receipt.json").write_text(json.dumps(original))
        for edit in (lambda r: r["weights"].update(tree=.5),
                     lambda r: r["provenance"]["tree"].update(candidate="hardmix_v1"),
                     lambda r: r.update(accepted=False)):
            bad = copy.deepcopy(recipe); edit(bad)
            fails(lambda: validate_selection(bad, dev, {**original, "rows": ROWS}, identity)); checks += 1
        fails(lambda: validate_selection(recipe, dev, original, identity)); checks += 1
        bad = copy.deepcopy(original); bad["csv_files"][OFFICIAL] = "0"*64
        fails(lambda: validate_selection(recipe, dev, bad, identity, 2)); checks += 1
        retrieval = {"data_hashes": data}; models = verify_models(assets, recipe, cfg)
        # Only dataset-sized validation is mocked down to two fabricated queries.
        real_validate = validate_output
        def tiny_output(run, r, p, ns): return real_validate(run, r, p, ns, rows=2)
        with patch(__name__+".verify_inputs", return_value=(recipe, original, retrieval, models)), \
             patch(__name__+".validate_output", side_effect=tiny_output), \
             patch.object(seven.mf, "base_inputs", side_effect=fake_base), \
             patch.object(seven.mf.ge, "common_data", side_effect=fake_data), contextlib.redirect_stdout(io.StringIO()) as log:
            replay(opts)
        result = pack.read(opts.out_dir/"replay_receipt.json")
        pack.need(pack.sha(opts.out_dir/OFFICIAL) == original["csv_sha256"]
            and result["cached_scores_only"] is True and result["model_forward_recomputed"] is False
            and len(log.getvalue().strip().splitlines()) == 1); checks += 1
        fails(lambda: replay(opts), 4); checks += 1
        # Real frozen score loaders reject wrong order and metadata without any model inference.
        path = assets/"ltr312/test_scores.npz"
        with np.load(path, allow_pickle=False) as z: arrays = {k: z[k] for k in z.files}
        bad_arrays = {**arrays, "query_ids": np.asarray(ids["test"][::-1])}
        np.savez(path, **bad_arrays)
        with patch.object(seven.mf, "base_inputs", side_effect=fake_base):
            fails(lambda: seven.inputs(namespace(opts, split="test"), "test"))
        np.savez(path, **{**arrays, "checkpoint_sha256": np.array("wrong-model")})
        with patch.object(seven.mf, "base_inputs", side_effect=fake_base):
            fails(lambda: seven.inputs(namespace(opts, split="test"), "test"))
        np.savez(path, **arrays); checks += 1
        (assets/"nn312/best.pt").write_bytes(b"tampered")
        fails(lambda: verify_models(assets, recipe, cfg)); checks += 1
        opts.out_dir = root/"bad_output"; bad = copy.deepcopy(original); bad["csv_sha256"] = "0"*64
        with patch(__name__+".verify_inputs", return_value=(recipe, bad, retrieval, models)), \
             patch(__name__+".validate_output", side_effect=tiny_output), \
             patch.object(seven.mf, "base_inputs", side_effect=fake_base), \
             patch.object(seven.mf.ge, "common_data", side_effect=fake_data):
            fails(lambda: replay(opts))
        pack.need(not opts.out_dir.exists()); checks += 1
        with patch.object(seven.mf.ge, "common_data", side_effect=fake_data):
            fails(lambda: real_validate(reference, recipe, original, namespace(opts)))
        checks += 1
        import csv
        bad_csv = root/"invalid.csv"
        with (reference/"predictions.csv").open(newline="", encoding="utf-8") as f:
            csv_rows = list(csv.reader(f))
        csv_rows[1][-1] = csv_rows[1][1]
        with bad_csv.open("w", newline="", encoding="utf-8") as f: csv.writer(f).writerows(csv_rows)
        fails(lambda: seven.validate_csv(bad_csv, catalog, queries)); checks += 1
    pack.emit(self_test_passed=1, checks=checks)
    return 0


if __name__ == "__main__": sys.exit(main())
