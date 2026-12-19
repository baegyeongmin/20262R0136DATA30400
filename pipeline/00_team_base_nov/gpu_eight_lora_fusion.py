"""Four-trial LoRA addition to the unchanged selected SEVEN-source recipe.

    python gpu_eight_lora_fusion.py self-test
    python gpu_eight_lora_fusion.py --data-dir D --pool-run P --words-run W \
      --category-run C --ce-scores CE_DEV --ltr-scores NN_DEV --e5-scores E5_DEV \
      --tree-scores TREE_DEV --base-fusion-run NN_SIX --seven-fusion-run SEVEN \
      --addition-scores LORA_DEV --selection-receipt PROBE_JSON --run-dir NEW dev
    # SAME command/paths with matching TEST score NPZs and terminal subcommand test.

Original E5 remains present. --ltr-scores is the NN export; --tree-scores is the
independent original tree. All seven weights stay fixed. Only LoRA{0,.25,.5,1}
is evaluated, and ALL four trials must equal Root's pinned predeclared receipt
(.7075,.707,.711,.709, selected .5). No 108-grid search, inference, model loading,
training, feature maps, audit or network. Dev is selection-biased, not Kaggle.
Frozen seven.inputs and glf load_extra/source_rrf/align/fuse math are reused.
The addition must be e5_query_lora_fixed_documents with the exact adapter/config
identity in the probe, pinned public base weights, identical product space and
parent600 pool. Original-seven provenance and all eight dev/test identities must
match. Split-specific input hashes go in receipts, not scoring provenance.

Outputs in a NEW run only: recipe/dev_receipt; test requires acceptance and
writes predictions.csv + 2025320605_final.csv (identical SHA), 19858 release-order
queries, ten unique valid products, official header, complete hash receipt.
No final CSV overwrite; numeric stdout only; CPU4/chunk64. Real runtime/RAM
unmeasured. Self-test uses fabricated files/arrays only. Errors:2 CLI,3 missing,
4 overwrite/rejected,6 nonfinite,7 stale provenance/trial/contract mismatch.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

sys.dont_write_bytecode = True
import numpy as np
import gpu_seven_fusion as seven
import gpu_e5_probe as e5
from gpu_experiment import atomic_json, digest, emit, read_json, require, signature

ROOT = Path(__file__).resolve().parent
VERSION = 1
GRID = (0., .25, .5, 1.)
NDEV, NTEST, WIDTH, CATALOG = 2000, 19858, 600, 50000
EXPECTED = ((0., .7075), (.25, .707), (.5, .711), (1., .709))
SELECTION_SHA = "636fb492b39079b628e163cd7239f4962a996c10742b91901998ee8e070275d3"
PROBE_SHA = "4251a0fac09e3a257b68deead789341fa84a145a406ab3f0a35313023bc3a28a"
OFFICIAL = seven.OFFICIAL


def code_hashes():
    return {**seven.code_hashes(), Path(__file__).name: digest(Path(__file__)),
        "gpu_e5_query_lora.py": digest(ROOT/"gpu_e5_query_lora.py"),
        "gpu_e5_probe.py": digest(ROOT/"gpu_e5_probe.py"),
        "GPU_E5_QUERY_LORA_PLAN.json": digest(ROOT/"GPU_E5_QUERY_LORA_PLAN.json"),
        "probe_lora_addition.py": digest(ROOT/"probe_lora_addition.py")}


def sha_value(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def load_base(args):
    _, _, _, six_identity = seven.load_base(args)
    path = args.seven_fusion_run/"recipe.json"; base = read_json(path)
    seven.validate_seal(base, six_identity)
    require(base["accepted"] is True and base["rejected"] is False
        and base["provenance"]["tree"]["candidate"] == "original_ltr"
        and set(base["weights"]) == {*seven.TERMS, "tree"}, 7)
    dev = read_json(args.seven_fusion_run/"dev_receipt.json")
    require(dev["recipe_fingerprint"] == base["fingerprint"] and dev["accepted"] is True
        and dev["rejected"] is False and dev["selection_biased_dev"] is True
        and dev["queries"] == NDEV and dev["best"] == {
            "tree_weight": base["tree_weight"], "dev_recall_at_10": base["dev_recall_at_10"]}
        and [t["tree_weight"] for t in dev["trials"]] == list(seven.GRID)
        and max(dev["trials"], key=lambda t: t["dev_recall_at_10"]) == dev["best"]
        and dev["trials"][0]["dev_recall_at_10"] == dev["base_dev_recall_at_10"]
        == six_identity["dev_recall_at_10"], 7)
    identity = {"recipe_fingerprint": base["fingerprint"], "recipe_sha256": digest(path),
        "dev_receipt_sha256": digest(args.seven_fusion_run/"dev_receipt.json"),
        "weights": base["weights"], "dev_recall_at_10": base["dev_recall_at_10"],
        "provenance": base["provenance"]}
    return base, dev, identity


def load_probe(args, base):
    require(args.selection_receipt.is_file(), 3)
    before = digest(args.selection_receipt); require(before == SELECTION_SHA, 7)
    probe = read_json(args.selection_receipt)
    require(before == digest(args.selection_receipt)
        and probe["source_sha256"] == PROBE_SHA == digest(ROOT/"probe_lora_addition.py")
        and probe["base_recipe_sha256"] == digest(args.seven_fusion_run/"recipe.json")
        and probe["base_fingerprint"] == base["fingerprint"]
        and probe["base_weights_frozen"] == base["weights"]
        and probe["trials"] == [{"weight": w, "dev_recall_at_10": v} for w, v in EXPECTED]
        and probe["best"] == max(probe["trials"], key=lambda t: t["dev_recall_at_10"])
        and probe["trials"][0]["dev_recall_at_10"] == base["dev_recall_at_10"]
        and probe["accepted"] is True and probe["best"]["dev_recall_at_10"] > base["dev_recall_at_10"]
        and probe["audit_used"] is False and probe["test_tuning"] is False
        and probe["selection_biased_dev"] is True, 7)
    return probe


def addition_identity(meta, base):
    # Constants only from the unchanged engine; no model/checkpoint is loaded.
    import gpu_e5_query_lora as lora
    cfg = json.loads(meta["scoring_config_json"])
    original = base["provenance"]["base"]["provenance"]
    old_e5 = original["extras"]["e5"]
    old_cfg = json.loads(old_e5["scoring_config_json"])
    require(cfg["kind"] == "e5_query_lora_fixed_documents" and cfg["version"] == lora.VERSION
        and cfg["code_sha256"] == digest(ROOT/"gpu_e5_query_lora.py")
        and cfg["plan_sha256"] == digest(lora.PLAN_FILE) and cfg["config"] == lora.CONFIG
        and cfg["weights_sha256"] == old_e5["checkpoint_sha256"] == e5.WEIGHTS_SHA
        == old_cfg["weights_sha256"]
        and cfg["e5_fingerprint"] == old_cfg["prepared_fingerprint"]
        and cfg["pool_fingerprint"] == old_cfg["pool_fingerprint"] == original["fusion"]["pool_fingerprint"]
        and cfg["selected_step"] in lora.CONFIG["eval_steps"] and cfg["selected_step"] > 0
        and all(sha_value(cfg[n]) for n in ("seal_fingerprint", "products_vector_sha256"))
        and sha_value(meta["checkpoint_sha256"]) and meta["checkpoint_sha256"] != e5.WEIGHTS_SHA
        and meta["data_hashes"] == original["fusion"]["source_hashes"], 7)
    seven.source_hashes(old_cfg["code_hashes"])
    return {"metadata": meta, "source_hashes": {
        "gpu_e5_query_lora.py": cfg["code_sha256"], "GPU_E5_QUERY_LORA_PLAN.json": cfg["plan_sha256"]}}


def inputs(args, split):
    base, dev_receipt, identity = load_base(args)
    probe = load_probe(args, base)
    pool, ids, terms, provenance, receipt = seven.inputs(args, split)
    require(provenance == base["provenance"] and tuple(terms) == (*seven.TERMS, "tree")
        and pool.shape == (NDEV if split == "dev" else NTEST, WIDTH), 7)
    if split == "dev": require(receipt == dev_receipt["inputs"] == probe["inputs"], 7)
    require(args.addition_scores is not None and args.addition_scores.is_file(), 3)
    before = digest(args.addition_scores)
    source, scores, meta = seven.mf.glf.load_extra(args.addition_scores, ids,
        provenance["base"]["provenance"]["fusion"]["source_hashes"])
    require(before == digest(args.addition_scores) and np.array_equal(source, pool)
        and meta == probe["addition_metadata"], 7)
    if split == "dev": require(before == probe["addition_file_sha256"], 7)
    addition = addition_identity(meta, base)
    term = seven.mf.glf.align(pool, source, seven.mf.glf.source_rrf(source, scores))
    terms = {**terms, "lora": term}
    provenance = {"seven": identity, "addition": addition,
        "selection_receipt_sha256": digest(args.selection_receipt),
        "probe_source_sha256": PROBE_SHA, "code_hashes": code_hashes()}
    return pool, ids, terms, provenance, {"seven": receipt, "addition_file_sha256": before}, probe


def search(pool, terms, labels, fixed):
    trials = [{"weight": w, "dev_recall_at_10": seven.mf.glf.recall(
        seven.mf.glf.fuse(pool, terms, {**fixed, "lora": w}), labels)} for w in GRID]
    return trials, max(trials, key=lambda t: t["dev_recall_at_10"])


def validate_recipe(recipe, identity=None):
    body = dict(recipe); fingerprint = body.pop("fingerprint", None)
    require(fingerprint is not None and signature(body) == fingerprint
        and body["version"] == VERSION and body["offset"] == 30 and body["grid"] == list(GRID)
        and body["code_hashes"] == code_hashes() and body["provenance"]["code_hashes"] == code_hashes()
        and body["audit_used"] is False and body["test_tuning"] is False
        and body["selection_biased_dev"] is True and body["base_weights_frozen"] is True
        and body["accepted"] is True and body["rejected"] is False
        and body["lora_weight"] in GRID and body["weights"] == {
            **body["provenance"]["seven"]["weights"], "lora": body["lora_weight"]}
        and body["provenance"]["selection_receipt_sha256"] == SELECTION_SHA
        and body["provenance"]["probe_source_sha256"] == PROBE_SHA
        and body["dev_recall_at_10"] > body["provenance"]["seven"]["dev_recall_at_10"], 7)
    expected_best = max(EXPECTED, key=lambda t: t[1])
    require((body["lora_weight"], body["dev_recall_at_10"]) == expected_best, 7)
    if identity is not None: require(body["provenance"]["seven"] == identity, 7)
    return fingerprint


def dev(args):
    require(not args.run_dir.exists() or not any(args.run_dir.iterdir()), 4)
    pool, ids, terms, provenance, receipt, probe = inputs(args, "dev")
    common, catalog, train, _, splits = seven.mf.ge.common_data(args, test=False)
    rows = [train[int(i)] for i in splits[1]]
    require(len(rows) == NDEV and [str(r["query_id"]) for r in rows] == list(ids), 7)
    labels = common.gold_indices(catalog, rows)
    trials, best = search(pool, terms, labels, provenance["seven"]["weights"])
    require(trials == probe["trials"] and best == probe["best"], 7)
    require(trials[0]["dev_recall_at_10"] == provenance["seven"]["dev_recall_at_10"]
        and best["dev_recall_at_10"] > trials[0]["dev_recall_at_10"], 7)
    recipe = {"version": VERSION, "offset": 30, "grid": list(GRID), "base_weights_frozen": True,
        "weights": {**provenance["seven"]["weights"], "lora": best["weight"]},
        "lora_weight": best["weight"], "dev_recall_at_10": best["dev_recall_at_10"],
        "accepted": True, "rejected": False, "provenance": provenance, "code_hashes": code_hashes(),
        "selection_biased_dev": True, "audit_used": False, "test_tuning": False}
    recipe["fingerprint"] = signature(recipe); validate_recipe(recipe)
    atomic_json(args.run_dir/"recipe.json", recipe)
    atomic_json(args.run_dir/"dev_receipt.json", {"recipe_fingerprint": recipe["fingerprint"],
        "trials": trials, "best": best, "queries": len(ids), "inputs": receipt,
        "selection_receipt_sha256": digest(args.selection_receipt), "matches_predeclared_probe": True,
        "selection_biased_dev": True, "audit_used": False, "accepted": True})
    emit(recipe_frozen=1, trials=4, accepted=1, lora_weight=best["weight"],
        base_dev_recall_at_10=trials[0]["dev_recall_at_10"], best_dev_recall_at_10=best["dev_recall_at_10"])


def test(args):
    names = ("predictions.csv", OFFICIAL, "prediction_receipt.json")
    require(not any((args.run_dir/n).exists() for n in names), 4)
    recipe = read_json(args.run_dir/"recipe.json")
    _, _, identity = load_base(args); fingerprint = validate_recipe(recipe, identity)
    dev_receipt = read_json(args.run_dir/"dev_receipt.json")
    require(dev_receipt["recipe_fingerprint"] == fingerprint
        and dev_receipt["selection_receipt_sha256"] == SELECTION_SHA
        and dev_receipt["trials"] == [{"weight": w, "dev_recall_at_10": v} for w, v in EXPECTED]
        and dev_receipt["best"] == {"weight": recipe["lora_weight"], "dev_recall_at_10": recipe["dev_recall_at_10"]}, 7)
    pool, ids, terms, provenance, receipt, _ = inputs(args, "test")
    require(provenance == recipe["provenance"], 7)
    top = seven.mf.glf.fuse(pool, terms, recipe["weights"])
    common, catalog, _, rows, _ = seven.mf.ge.common_data(args, test=True)
    require(len(rows) == NTEST and len(catalog) == CATALOG and len(set(ids)) == NTEST
        and [str(r["query_id"]) for r in rows] == list(ids), 7)
    with tempfile.TemporaryDirectory(prefix=".eight_export_", dir=args.run_dir) as temporary:
        directory = Path(temporary); target = directory/"predictions.csv"
        with contextlib.redirect_stdout(io.StringIO()): common.submit(catalog, rows, top, target)
        seven.validate_csv(target, catalog, rows)
        shutil.copyfile(target, directory/OFFICIAL)
        require(digest(target) == digest(directory/OFFICIAL), 7)
        proof = {"recipe_fingerprint": fingerprint, "weights": recipe["weights"], "base_weights_frozen": True,
            "seven_recipe_fingerprint": identity["recipe_fingerprint"], "seven_recipe_sha256": identity["recipe_sha256"],
            "selection_receipt_sha256": SELECTION_SHA, "provenance": provenance,
            "model_sha256": {**{n: v["checkpoint_sha256"] for n, v in
                provenance["seven"]["provenance"]["base"]["provenance"]["extras"].items()},
                "tree": provenance["seven"]["provenance"]["tree"]["metadata"]["checkpoint_sha256"],
                "lora": provenance["addition"]["metadata"]["checkpoint_sha256"]},
            "data_hashes": provenance["addition"]["metadata"]["data_hashes"], "csv_sha256": digest(target),
            "csv_files": {n: digest(directory/n) for n in ("predictions.csv", OFFICIAL)},
            "rows": len(rows), "items_per_row": 10, "inputs": receipt, "gold_used": False,
            "test_tuning": False, "audit_used": False, "kaggle_claim": False}
        atomic_json(directory/"prediction_receipt.json", proof)
        for name in names:
            require(not (args.run_dir/name).exists(), 4)
            os.rename(directory/name, args.run_dir/name)
    emit(prediction_complete=1, rows=len(rows))


def parser_for():
    p = seven.mf.ge.NumericParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    def paths(x, suppress=False):
        default = lambda v: argparse.SUPPRESS if suppress else v
        x.add_argument("--data-dir", type=Path, default=default(Path(os.environ.get("PROJECT_DATA", ROOT.parent/"project_release/project_release"))))
        x.add_argument("--base-fusion-run", type=Path, default=default(ROOT/"gpu_runs/multi_ce200_nn_e5_pipeline_v1"))
        x.add_argument("--seven-fusion-run", type=Path, default=default(ROOT/"gpu_runs/seven_nn_original_tree_v1"))
        x.add_argument("--selection-receipt", type=Path, default=default(ROOT/"output/experiments/e5_lora_addition_dev.json"))
        for name in ("run-dir", "pool-run", "words-run", "category-run", "ce-scores", "ltr-scores", "e5-scores", "tree-scores", "addition-scores"):
            x.add_argument("--"+name, type=Path, default=default(None))
        x.add_argument("--chunk", type=int, default=default(64))
    paths(p); sub = p.add_subparsers(dest="command", required=True, parser_class=seven.mf.ge.NumericParser)
    for name, fn in (("dev", dev), ("test", test), ("self-test", self_test)):
        x = sub.add_parser(name); paths(x, True); x.set_defaults(func=fn)
    return p


def main(argv=None):
    try:
        args = parser_for().parse_args(argv)
        from prepare_nov20_replay import clean
        for name, value in vars(args).items():
            if isinstance(value, Path): setattr(args, name, clean(value))
        require(args.chunk > 0, 2)
        if args.command != "self-test":
            require(all(getattr(args, n) is not None for n in ("run_dir", "pool_run", "words_run", "category_run",
                "ce_scores", "ltr_scores", "e5_scores", "tree_scores", "addition_scores")), 2)
            seven.mf.glf.check_paths(args)
            for source in (args.base_fusion_run, args.seven_fusion_run):
                require(args.run_dir != source and source not in args.run_dir.parents and args.run_dir not in source.parents, 2)
            for source in (args.e5_scores, args.tree_scores, args.addition_scores, args.selection_receipt):
                require(not source.is_relative_to(args.run_dir), 2)
        seven.mf.ge.libs()
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=4): args.func(args)
        return 0
    except KeyboardInterrupt: emit(interrupted=1); return 130
    except Exception as e:
        code = getattr(e, "code", 1); emit(error_code=code); return code


def self_test(args):
    import copy
    import csv
    from unittest.mock import patch
    import gpu_e5_query_lora as lora
    checks = 0
    def fails(fn, code=7):
        try: fn()
        except Exception as e: require(getattr(e, "code", None) == code, 7)
        else: require(False, 7)
    with tempfile.TemporaryDirectory(prefix="eight_lora_synthetic_") as temporary:
        root = Path(temporary); six = root/"six"; base_dir = root/"seven"; six.mkdir(); base_dir.mkdir()
        pool = np.arange(24, dtype=np.int32).reshape(2, 12); ids = {"dev": ["synthetic_a", "synthetic_b"], "test": ["synthetic_c", "synthetic_d"]}
        ranks = np.tile(np.arange(12), (2, 1)); terms = {n: seven.mf.glf.rank_term(ranks) for n in (*seven.TERMS, "tree")}
        labels = np.array([0, 23]); data = {n: signature(n) for n in e5.DATA}
        fp = signature("pool"); efp = signature("e5")
        nn_cfg = {"model": "next_neural.Ranker64_32", "feature_width": 312, "candidates": 400, "code_hashes": {}}
        e5_cfg = {"prepared_fingerprint": efp, "weights_sha256": e5.WEIGHTS_SHA, "pool_fingerprint": fp, "code_hashes": e5.code_hashes()}
        extras = {n: {"checkpoint_sha256": e5.WEIGHTS_SHA if n == "e5" else signature(n),
            "data_hashes": data, "scoring_config_json": json.dumps(nn_cfg if n == "ltr" else e5_cfg if n == "e5" else {})} for n in seven.mf.EXTRAS}
        prov6 = {"fusion": {"source_hashes": data, "pool_fingerprint": fp}, "code_hashes": seven.mf.code_hashes(), "extras": extras}
        weights6 = {"sparse": 1., "word": .5, "category": .25, "ce": .5, "ltr": .5, "e5": .25}
        recipe6 = {"version": 1, "offset": 30, "terms": list(seven.TERMS), "weights": weights6,
            "grid": {n: list(v) for n, v in seven.mf.GRID.items()}, "provenance": prov6,
            "dev_recall_at_10": 0., "selection_biased_dev": True, "audit_used": False}
        recipe6["fingerprint"] = signature(recipe6); atomic_json(six/"recipe.json", recipe6)
        atomic_json(six/"dev_receipt.json", {"recipe_fingerprint": recipe6["fingerprint"], "selection_biased_dev": True,
            "best": {**weights6, "dev_recall_at_10": 0.}})
        opts = argparse.Namespace(data_dir=root/"unused", run_dir=root/"eight", seven_fusion_run=base_dir,
            base_fusion_run=six, selection_receipt=root/"probe.json", addition_scores=root/"addition.npz", chunk=2)
        _, _, _, identity6 = seven.load_base(opts)
        tree_meta = {"checkpoint_sha256": signature("tree"), "data_hashes": data, "scoring_config_json": "{}"}
        prov7 = {"base": identity6, "tree": {"candidate": "original_ltr", "metadata": tree_meta, "original_source_hashes": {}}, "code_hashes": seven.code_hashes()}
        base = {"version": 1, "offset": 30, "grid": list(seven.GRID), "base_weights_frozen": True,
            "weights": {**weights6, "tree": .25}, "tree_weight": .25, "dev_recall_at_10": .5,
            "accepted": True, "rejected": False, "provenance": prov7, "code_hashes": seven.code_hashes(),
            "selection_biased_dev": True, "audit_used": False}
        base["fingerprint"] = signature(base); atomic_json(base_dir/"recipe.json", base)
        input_receipt = {"base": {"extra_files_sha256": {}, "query_order_sha256": signature(ids["dev"]), "pool_sha256": signature(pool.tolist())}, "tree_file_sha256": signature("tree-file")}
        atomic_json(base_dir/"dev_receipt.json", {"recipe_fingerprint": base["fingerprint"], "accepted": True, "rejected": False,
            "selection_biased_dev": True, "queries": 2, "best": {"tree_weight": .25, "dev_recall_at_10": .5},
            "trials": [{"tree_weight": w, "dev_recall_at_10": 0. if w == 0 else .5} for w in seven.GRID],
            "base_dev_recall_at_10": 0., "inputs": input_receipt})
        cfg = {"kind": "e5_query_lora_fixed_documents", "version": lora.VERSION, "config": lora.CONFIG,
            "code_sha256": digest(ROOT/"gpu_e5_query_lora.py"), "plan_sha256": digest(lora.PLAN_FILE),
            "weights_sha256": e5.WEIGHTS_SHA, "e5_fingerprint": efp, "pool_fingerprint": fp,
            "seal_fingerprint": signature("seal"), "products_vector_sha256": signature("products"), "selected_step": 500}
        def write_addition(split, checkpoint=signature("adapter"), config=None, query_ids=None):
            scores = np.zeros(pool.shape, np.float32); scores[0, 0] = 1; scores[1, -1] = 1
            np.savez(opts.addition_scores, pool=pool, scores=scores, query_ids=np.asarray(query_ids or ids[split]),
                checkpoint_sha256=np.array(checkpoint), data_hashes_json=np.array(json.dumps(data)),
                scoring_config_json=np.array(json.dumps(cfg if config is None else config)))
        write_addition("dev")
        _, _, meta = seven.mf.glf.load_extra(opts.addition_scores, ids["dev"], data)
        added = seven.mf.glf.align(pool, pool, seven.mf.glf.source_rrf(pool, np.array([[1]+[0]*11, [0]*11+[1]], np.float32)))
        trials, best = search(pool, {**terms, "lora": added}, labels, base["weights"])
        expected = tuple((t["weight"], t["dev_recall_at_10"]) for t in trials)
        require(trials[0]["dev_recall_at_10"] == .5 and best["dev_recall_at_10"] == 1., 7)
        probe = {"base_recipe_sha256": digest(base_dir/"recipe.json"), "base_fingerprint": base["fingerprint"],
            "base_weights_frozen": base["weights"], "addition_metadata": meta, "addition_file_sha256": digest(opts.addition_scores),
            "trials": trials, "best": best, "accepted": True, "audit_used": False, "test_tuning": False,
            "selection_biased_dev": True, "inputs": input_receipt, "source_sha256": PROBE_SHA}
        atomic_json(opts.selection_receipt, probe)
        def fake_inputs(a, split): return pool, ids[split], dict(terms), prov7, input_receipt
        catalog = [{"item_id": str(i)} for i in range(24)]
        class Common:
            def gold_indices(self, catalog, rows):
                require([r["query_id"] for r in rows] == ids["dev"], 7); return labels
            def submit(self, catalog, rows, top, path):
                with path.open("w", encoding="utf-8", newline="") as f:
                    w = csv.writer(f); w.writerow(["query_id"]+[f"item_id_{i}" for i in range(1, 11)])
                    for q, items in zip(rows, top): w.writerow([q["query_id"]]+[catalog[int(i)]["item_id"] for i in items])
        def fake_data(a, test=False):
            a.run_dir.mkdir(exist_ok=True)
            return Common(), catalog, [{"query_id": v} for v in ids["dev"]], [{"query_id": v} for v in ids["test"]], (np.array([], int), np.arange(2), np.array([], int))
        with patch.multiple(__name__, NDEV=2, NTEST=2, WIDTH=12, CATALOG=24, EXPECTED=expected, SELECTION_SHA=digest(opts.selection_receipt)), \
             patch.object(seven, "inputs", side_effect=fake_inputs), patch.object(seven.mf.ge, "common_data", side_effect=fake_data):
            _, _, current_terms, _, _, _ = inputs(opts, "dev")
            require(len(trials) == 4 and np.array_equal(seven.mf.glf.fuse(pool, current_terms, {**base["weights"], "lora": 0.}), seven.mf.glf.fuse(pool, terms, base["weights"]))); checks += 1
            with contextlib.redirect_stdout(io.StringIO()) as log: dev(opts)
            sealed = read_json(opts.run_dir/"recipe.json")
            require(all(sealed["weights"][n] == v for n, v in base["weights"].items())
                and len(log.getvalue().strip().splitlines()) == 1); checks += 1
            fails(lambda: dev(opts), 4); checks += 1
            bad = copy.deepcopy(sealed); bad["weights"]["e5"] = 0.; bad.pop("fingerprint"); bad["fingerprint"] = signature(bad)
            fails(lambda: validate_recipe(bad)); checks += 1
            write_addition("test", checkpoint=signature("wrong")); fails(lambda: test(opts)); checks += 1
            write_addition("test", config={**cfg, "kind": "wrong"}); fails(lambda: test(opts)); checks += 1
            write_addition("test", query_ids=ids["test"][::-1]); fails(lambda: test(opts)); checks += 1
            write_addition("test")
            with contextlib.redirect_stdout(io.StringIO()): test(opts)
            proof = read_json(opts.run_dir/"prediction_receipt.json")
            require(proof["provenance"] == sealed["provenance"] and proof["gold_used"] is False
                and proof["csv_files"][OFFICIAL] == digest(opts.run_dir/"predictions.csv")); checks += 1
            fails(lambda: test(opts), 4); checks += 1
            saved = opts.selection_receipt.read_bytes(); opts.selection_receipt.write_bytes(saved+b" ")
            fails(lambda: inputs(opts, "dev")); opts.selection_receipt.write_bytes(saved); checks += 1
            changed = copy.deepcopy(base); changed["weights"]["word"] = 1.; changed.pop("fingerprint"); changed["fingerprint"] = signature(changed)
            atomic_json(base_dir/"recipe.json", changed); fails(lambda: load_base(opts)); atomic_json(base_dir/"recipe.json", base); checks += 1
            # Even a correctly re-hashed synthetic receipt cannot authorize extra trials.
            bad_probe = copy.deepcopy(probe); bad_probe["trials"].append({"weight": 2., "dev_recall_at_10": 1.})
            atomic_json(opts.selection_receipt, bad_probe)
            with patch(__name__+".SELECTION_SHA", digest(opts.selection_receipt)): fails(lambda: load_probe(opts, base))
            atomic_json(opts.selection_receipt, probe); checks += 1
        addition_identity(meta, base); checks += 1
        wrong = copy.deepcopy(meta); wrong["checkpoint_sha256"] = e5.WEIGHTS_SHA
        fails(lambda: addition_identity(wrong, base)); checks += 1
        for name in ("code_sha256", "plan_sha256", "products_vector_sha256"):
            wrong_cfg = {**cfg, name: "wrong"}; wrong = {**meta, "scoring_config_json": json.dumps(wrong_cfg)}
            fails(lambda: addition_identity(wrong, base))
        checks += 1
        target = np.array([[5, 6, 7, 8, -1]], np.int32); source = np.array([[8, -1, 6, 5]], np.int32)
        aligned = seven.mf.glf.align(target, source, seven.mf.glf.source_rrf(source, np.array([[.1, np.nan, .5, .7]], np.float32)))
        require(np.allclose(aligned, [[1/31, 1/32, 0, 1/33, 0]])); checks += 1
    emit(self_test_passed=1, checks=checks)
    return 0


if __name__ == "__main__": sys.exit(main())
