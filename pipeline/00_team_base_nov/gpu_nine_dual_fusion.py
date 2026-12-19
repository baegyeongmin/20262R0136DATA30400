"""Four predeclared dual-E5 weights added to the frozen accepted eight sources.

CPU-only dev/test/self-test. --addition-scores remains the old LoRA export;
--dual-scores is the NEW shared-encoder export. --eight-fusion-run contains the
accepted recipe/dev receipt. No downloads, inference, training or audit.

Explicit ENGINE ADAPTER CONTRACT (synthetically verified against export_scores):
standard load_extra NPZ schema; scoring_config_json must be split-independent
and contain kind=e5_dual_gradcache, version=1, model, revision,
base_weights_sha256, selected_checkpoint_sha256, selected_epoch (1..3),
code_sha256, plan_sha256, input_fingerprint, pool_fingerprint,
catalog_order_sha256, similarity=cosine, amendment_fingerprint (SHA256),
selection_receipt_sha256, epoch0_parity_sha256, parity_amendment_sha256.
--dual-selection points to selection.json; --dual-parity points to verified
epoch0_comparison.json v2. History starts at its ACTUAL fresh-product baseline.
The engine and plan hashes must match local source.
Optional NPZ model_sha256 must equal checkpoint_sha256. Dev/test metadata must
match byte-for-byte. No loose fallback or guessed metadata translations.

Output recipe records all four trials, unchanged eight weights, exact input
receipts and source identities; rejected additions cannot export test. Only a
strict dev gain over .711 is accepted. Earlier grid weights win all ties.
New run only; official CSV is 19858 rows with ten distinct valid products.
Numeric stdout; unexpected exception messages/data never reach logs.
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
import gpu_eight_lora_fusion as eight
from gpu_experiment import atomic_json, digest, emit, read_json, require, signature

ROOT = Path(__file__).resolve().parent
glf = eight.seven.mf.glf
VERSION = 1
GRID = (0., .25, .5, 1.)
BASELINE = .711
INPUT_FINGERPRINT = "5045d483c646806337cfd67950e60d446738384043b62db94448cc3e6233d271"
INPUT_MANIFEST_SHA = "56d7ba8bad7f88a61b785dc4349f5d6cd487d26a7147c750f47eba698ace3d65"
METRIC_NAMES = ("full_r1", "full_r10", "full_r200", "pool_r10")
PORTABILITY_POLICY = {"min_mean_cosine": .9999, "max_abs_diff": .005, "max_pool_recall_gap": .002}
MINIMUM_ROW_COSINE = .99999
NDEV, NTEST, WIDTH, CATALOG = 2000, 19858, 600, 50000
OFFICIAL = eight.OFFICIAL
TERMS = (*eight.seven.TERMS, "tree", "lora")


def code_hashes():
    return {**eight.code_hashes(), Path(__file__).name: digest(Path(__file__))}


def engine_hashes():
    names = ("gpu_e5_dual.py", "GPU_E5_DUAL_PLAN.json", "GPU_E5_DUAL_PARITY_AMENDMENT.json")
    require(all((ROOT / n).is_file() for n in names), 3)
    return {n: digest(ROOT / n) for n in names}


def load_eight(args):
    _, _, seven_identity = eight.load_base(args)
    path = args.eight_fusion_run / "recipe.json"
    base = read_json(path)
    eight.validate_recipe(base, seven_identity)
    require(base["dev_recall_at_10"] == BASELINE
        and set(base["weights"]) == set(TERMS), 7)
    dev = read_json(args.eight_fusion_run / "dev_receipt.json")
    expected = [{"weight": w, "dev_recall_at_10": v} for w, v in eight.EXPECTED]
    require(dev["recipe_fingerprint"] == base["fingerprint"]
        and dev["queries"] == NDEV and dev["accepted"] is True
        and dev["audit_used"] is False and dev["selection_biased_dev"] is True
        and dev["matches_predeclared_probe"] is True
        and dev["selection_receipt_sha256"] == eight.SELECTION_SHA
        and dev["trials"] == expected and dev["best"] == max(expected, key=lambda t: t["dev_recall_at_10"])
        and dev["best"] == {"weight": base["lora_weight"], "dev_recall_at_10": BASELINE}, 7)
    identity = {"recipe_fingerprint": base["fingerprint"], "recipe_sha256": digest(path),
        "dev_receipt_sha256": digest(args.eight_fusion_run / "dev_receipt.json"),
        "weights": base["weights"], "dev_recall_at_10": BASELINE, "provenance": base["provenance"]}
    return base, dev, identity


def dual_identity(meta, fusion, catalog_order):
    """Fail closed until the engine emits the documented adapter contract."""
    cfg = json.loads(meta["scoring_config_json"])
    sources = engine_hashes()
    require(cfg["kind"] == "e5_dual_gradcache" and cfg["version"] == 1
        and cfg["model"] == eight.e5.MODEL and cfg["revision"] == eight.e5.REVISION
        and cfg["base_weights_sha256"] == eight.e5.WEIGHTS_SHA
        and cfg["code_sha256"] == sources["gpu_e5_dual.py"]
        and cfg["plan_sha256"] == sources["GPU_E5_DUAL_PLAN.json"]
        and type(cfg["selected_epoch"]) is int and 1 <= cfg["selected_epoch"] <= 3
        and eight.sha_value(meta["checkpoint_sha256"])
        and cfg["selected_checkpoint_sha256"] == meta["checkpoint_sha256"] != eight.e5.WEIGHTS_SHA
        and cfg["input_fingerprint"] == INPUT_FINGERPRINT
        and cfg["pool_fingerprint"] == fusion["pool_fingerprint"]
        and cfg["catalog_order_sha256"] == catalog_order
        and cfg["similarity"] == "cosine" and eight.sha_value(cfg["amendment_fingerprint"])
        and eight.sha_value(cfg["selection_receipt_sha256"])
        and eight.sha_value(cfg["epoch0_parity_sha256"])
        and cfg["parity_amendment_sha256"] == sources["GPU_E5_DUAL_PARITY_AMENDMENT.json"]
        and meta["data_hashes"] == fusion["source_hashes"], 7)
    return {"metadata": meta, "source_hashes": sources}


def finite_number(value, lower, upper):
    return type(value) in (int, float) and np.isfinite(value) and lower <= value <= upper


def valid_metrics(value):
    return isinstance(value, dict) and set(value) == set(METRIC_NAMES) and all(
        finite_number(value[n], 0., 1.) for n in METRIC_NAMES)


def parity_identity(path, meta, identity):
    require(path is not None and Path(path).is_file(), 3)
    before = digest(path); parity = read_json(path)
    cfg = json.loads(meta["scoring_config_json"]); sources = engine_hashes()
    require(before == digest(path) == cfg["epoch0_parity_sha256"]
        and type(parity["version"]) is int and parity["version"] == 2
        and parity["accepted"] is True
        and type(parity["products_checked"]) is int and parity["products_checked"] == 50000
        and type(parity["dev_checked"]) is int and parity["dev_checked"] == 2000
        and parity["identity_fingerprint"] == signature(identity)
        and parity["parity_amendment_sha256"] == cfg["parity_amendment_sha256"]
        == sources["GPU_E5_DUAL_PARITY_AMENDMENT.json"]
        and parity["portability_policy"] == PORTABILITY_POLICY
        and all(finite_number(v, 0., 1.) for v in parity["portability_policy"].values())
        and finite_number(parity["minimum_row_cosine"], 0., 1.)
        and parity["minimum_row_cosine"] == MINIMUM_ROW_COSINE, 7)
    for name in ("frozen_metrics", "fresh_query_frozen_product_metrics", "fresh_product_metrics"):
        require(valid_metrics(parity[name]), 7)
    for name in ("query_parity", "product_parity"):
        values = parity[name]
        require(isinstance(values, dict) and set(values) == {"mean_cosine", "min_cosine", "max_abs_diff"}
            and finite_number(values["mean_cosine"], PORTABILITY_POLICY["min_mean_cosine"], 1.)
            and values["mean_cosine"] > PORTABILITY_POLICY["min_mean_cosine"]
            and finite_number(values["min_cosine"], MINIMUM_ROW_COSINE, values["mean_cosine"])
            and finite_number(values["max_abs_diff"], 0., PORTABILITY_POLICY["max_abs_diff"])
            and values["max_abs_diff"] < PORTABILITY_POLICY["max_abs_diff"], 7)
    # .002 is exactly four hits on dev2000. Compare integers so representational
    # subtraction error at the unchanged four-query boundary cannot reject it.
    groups = ("frozen_metrics", "fresh_query_frozen_product_metrics", "fresh_product_metrics")
    hits = {n: int(round(parity[n]["pool_r10"] * 2000)) for n in groups}
    require(all(abs(parity[n]["pool_r10"] - hits[n] / 2000) <= 1e-12 for n in groups)
        and all(abs(hits[n] - hits["frozen_metrics"]) <= 4 for n in groups[1:]), 7)
    return parity, {"epoch0_parity_sha256": before,
        "parity_amendment_sha256": cfg["parity_amendment_sha256"],
        "identity_fingerprint": signature(identity), "fresh_product_metrics": parity["fresh_product_metrics"]}


def selection_identity(path, meta, parity_path):
    require(path is not None and Path(path).is_file(), 3)
    before = digest(path); selection = read_json(path)
    cfg = json.loads(meta["scoring_config_json"])
    require(before == digest(path) == cfg["selection_receipt_sha256"]
        and selection["accepted"] is True and selection["audit_used"] is False
        and selection["selection_biased_dev"] is True
        and selection["fixed_schedule_updates"] == 750, 7)
    identity = selection["identity"]
    require(identity["code_sha256"] == cfg["code_sha256"]
        and identity["plan_sha256"] == cfg["plan_sha256"]
        and identity["input_fingerprint"] == cfg["input_fingerprint"] == INPUT_FINGERPRINT
        and identity["input_manifest_sha256"] == INPUT_MANIFEST_SHA
        and identity["base_weights_sha256"] == cfg["base_weights_sha256"]
        and identity["amendment_fingerprint"] == cfg["amendment_fingerprint"], 7)
    parity, parity_proof = parity_identity(parity_path, meta, identity)
    require(selection["epoch0_parity_sha256"] == cfg["epoch0_parity_sha256"]
        == parity_proof["epoch0_parity_sha256"]
        and selection["parity_amendment_sha256"] == cfg["parity_amendment_sha256"]
        == parity_proof["parity_amendment_sha256"], 7)
    history = selection["history"]
    require(isinstance(history, list) and len(history) in (3, 4)
        and all(valid_metrics(h) for h in history)
        and history[0] == parity["fresh_product_metrics"]
        and (len(history) == 4) == (history[2]["pool_r10"] > history[1]["pool_r10"]), 7)
    chosen = max(range(len(history)), key=lambda i: history[i]["pool_r10"])
    require(type(selection["selected_epoch"]) is int and chosen == selection["selected_epoch"]
        == cfg["selected_epoch"] and chosen > 0
        and history[chosen]["pool_r10"] > history[0]["pool_r10"]
        and selection["checkpoint_sha256"] == meta["checkpoint_sha256"]
        == cfg["selected_checkpoint_sha256"]
        and selection["best"] == {"epoch": chosen, **history[chosen],
            "checkpoint_sha256": meta["checkpoint_sha256"]}, 7)
    return {"selection_receipt_sha256": before, "selected_epoch": chosen,
        "checkpoint_sha256": meta["checkpoint_sha256"], "identity_fingerprint": signature(identity),
        "epoch0_parity": parity_proof}


def inputs(args, split):
    base, old_dev, identity = load_eight(args)
    pool, ids, terms, provenance, receipt, _ = eight.inputs(args, split)
    require(provenance == base["provenance"] and tuple(terms) == TERMS
        and pool.shape == (NDEV if split == "dev" else NTEST, WIDTH), 7)
    if split == "dev": require(receipt == old_dev["inputs"], 7)
    fusion = base["provenance"]["seven"]["provenance"]["base"]["provenance"]["fusion"]
    pool_meta = read_json(args.pool_run / "pool.json")
    body = dict(pool_meta); fingerprint = body.pop("fingerprint")
    require(signature(body) == fingerprint == fusion["pool_fingerprint"], 7)
    require(args.dual_scores is not None and args.dual_scores.is_file(), 3)
    before = digest(args.dual_scores)
    source, scores, meta = glf.load_extra(args.dual_scores, ids, fusion["source_hashes"])
    require(before == digest(args.dual_scores) and np.array_equal(source, pool), 7)
    with np.load(args.dual_scores, allow_pickle=False) as z:
        if "model_sha256" in z.files:
            require(str(z["model_sha256"]) == meta["checkpoint_sha256"], 7)
    addition = dual_identity(meta, fusion, pool_meta["order_sha256"]["catalog"])
    addition["selection"] = selection_identity(args.dual_selection, meta, args.dual_parity)
    term = glf.align(pool, source, glf.source_rrf(source, scores))
    provenance = {"eight": identity, "dual": addition, "code_hashes": code_hashes()}
    return pool, ids, {**terms, "dual": term}, provenance, {
        "eight": receipt, "dual_file_sha256": before, "query_order_sha256": signature(list(ids)),
        "pool_sha256": signature(pool.tolist())}


def search(pool, terms, labels, fixed):
    require(set(fixed) == set(TERMS) and set(terms) == {*TERMS, "dual"}, 7)
    trials = [{"weight": w, "dev_recall_at_10": glf.recall(
        glf.fuse(pool, terms, {**fixed, "dual": w}), labels)} for w in GRID]
    return trials, max(trials, key=lambda t: t["dev_recall_at_10"])


def validate_recipe(recipe, current=None):
    body = dict(recipe); fingerprint = body.pop("fingerprint", None)
    require(fingerprint is not None and signature(body) == fingerprint
        and body["version"] == VERSION and body["offset"] == glf.OFFSET == 30
        and body["grid"] == list(GRID) and body["code_hashes"] == code_hashes()
        and body["provenance"]["code_hashes"] == code_hashes()
        and body["audit_used"] is False and body["test_tuning"] is False
        and body["selection_biased_dev"] is True and body["base_weights_frozen"] is True, 7)
    base = body["provenance"]["eight"]
    trials = body["trials"]
    require(set(base["weights"]) == set(TERMS) and base["dev_recall_at_10"] == BASELINE
        and [t["weight"] for t in trials] == list(GRID)
        and all(set(t) == {"weight", "dev_recall_at_10"}
            and type(t["dev_recall_at_10"]) in (int, float)
            and 0 <= t["dev_recall_at_10"] <= 1 for t in trials)
        and trials[0]["dev_recall_at_10"] == BASELINE, 7)
    best = max(trials, key=lambda t: t["dev_recall_at_10"])
    require(body["best"] == best and body["dual_weight"] == best["weight"]
        and body["dev_recall_at_10"] == best["dev_recall_at_10"]
        and body["weights"] == {**base["weights"], "dual": best["weight"]}
        and body["accepted"] is (best["dev_recall_at_10"] > BASELINE)
        and body["rejected"] is (not body["accepted"])
        and body["provenance"]["dual"]["source_hashes"] == engine_hashes(), 7)
    if current is not None: require(base == current, 7)
    return fingerprint


def receipt_for(recipe):
    return {"recipe_fingerprint": recipe["fingerprint"], "trials": recipe["trials"],
        "best": recipe["best"], "queries": NDEV, "inputs": recipe["dev_inputs"],
        "accepted": recipe["accepted"], "rejected": recipe["rejected"],
        "base_dev_recall_at_10": BASELINE, "selection_biased_dev": True,
        "audit_used": False, "test_tuning": False}


def dev(args):
    require(not args.run_dir.exists() or not any(args.run_dir.iterdir()), 4)
    pool, ids, terms, provenance, receipt = inputs(args, "dev")
    common, catalog, train, _, splits = eight.seven.mf.ge.common_data(args, test=False)
    rows = [train[int(i)] for i in splits[1]]
    require(len(rows) == NDEV and [str(r["query_id"]) for r in rows] == list(ids), 7)
    labels = common.gold_indices(catalog, rows)
    trials, best = search(pool, terms, labels, provenance["eight"]["weights"])
    require(trials[0]["dev_recall_at_10"] == BASELINE, 7)
    accepted = best["dev_recall_at_10"] > BASELINE
    recipe = {"version": VERSION, "offset": 30, "grid": list(GRID),
        "base_weights_frozen": True, "weights": {**provenance["eight"]["weights"], "dual": best["weight"]},
        "dual_weight": best["weight"], "dev_recall_at_10": best["dev_recall_at_10"],
        "accepted": accepted, "rejected": not accepted, "trials": trials, "best": best,
        "provenance": provenance, "code_hashes": code_hashes(), "dev_inputs": receipt,
        "selection_biased_dev": True, "audit_used": False, "test_tuning": False}
    recipe["fingerprint"] = signature(recipe); validate_recipe(recipe)
    atomic_json(args.run_dir / "recipe.json", recipe)
    atomic_json(args.run_dir / "dev_receipt.json", receipt_for(recipe))
    emit(recipe_frozen=1, trials=4, accepted=int(accepted), rejected=int(not accepted),
        dual_weight=best["weight"], base_dev_recall_at_10=BASELINE,
        best_dev_recall_at_10=best["dev_recall_at_10"])


def test(args):
    names = ("predictions.csv", OFFICIAL, "prediction_receipt.json")
    require(not any((args.run_dir / n).exists() for n in names), 4)
    recipe = read_json(args.run_dir / "recipe.json")
    _, _, identity = load_eight(args); fingerprint = validate_recipe(recipe, identity)
    require(recipe["accepted"] is True, 4)
    require(read_json(args.run_dir / "dev_receipt.json") == receipt_for(recipe), 7)
    pool, ids, terms, provenance, receipt = inputs(args, "test")
    require(provenance == recipe["provenance"], 7)
    top = glf.fuse(pool, terms, recipe["weights"])
    common, catalog, _, rows, _ = eight.seven.mf.ge.common_data(args, test=True)
    require(len(rows) == NTEST and len(catalog) == CATALOG and len(set(ids)) == NTEST
        and [str(r["query_id"]) for r in rows] == list(ids)
        and top.shape == (NTEST, 10), 7)
    with tempfile.TemporaryDirectory(prefix=".nine_export_", dir=args.run_dir) as temporary:
        directory = Path(temporary); target = directory / "predictions.csv"
        with contextlib.redirect_stdout(io.StringIO()): common.submit(catalog, rows, top, target)
        eight.seven.validate_csv(target, catalog, rows)
        shutil.copyfile(target, directory / OFFICIAL)
        require(digest(target) == digest(directory / OFFICIAL), 7)
        proof = {"recipe_fingerprint": fingerprint, "weights": recipe["weights"],
            "base_weights_frozen": True, "eight_recipe_fingerprint": identity["recipe_fingerprint"],
            "eight_recipe_sha256": identity["recipe_sha256"], "provenance": provenance,
            "dual_checkpoint_sha256": provenance["dual"]["metadata"]["checkpoint_sha256"],
            "data_hashes": provenance["dual"]["metadata"]["data_hashes"],
            "csv_sha256": digest(target), "csv_files": {n: digest(directory / n) for n in names[:2]},
            "rows": NTEST, "items_per_row": 10, "inputs": receipt, "gold_used": False,
            "test_tuning": False, "audit_used": False, "kaggle_claim": False}
        atomic_json(directory / "prediction_receipt.json", proof)
        for name in names:
            require(not (args.run_dir / name).exists(), 4)
            os.rename(directory / name, args.run_dir / name)
    emit(prediction_complete=1, rows=NTEST)


def parser_for():
    p = eight.parser_for()
    p.description = __doc__
    default_eight = ROOT / "gpu_runs/eight_lora_resume2_v1"
    p.add_argument("--dual-scores", type=Path, default=None)
    p.add_argument("--dual-selection", type=Path, default=None)
    p.add_argument("--dual-parity", type=Path, default=None)
    p.add_argument("--eight-fusion-run", type=Path, default=default_eight)
    sub = next(action for action in p._actions if isinstance(action, argparse._SubParsersAction))
    for name, fn in (("dev", dev), ("test", test), ("self-test", self_test)):
        child = sub.choices[name]
        child.add_argument("--dual-scores", type=Path, default=argparse.SUPPRESS)
        child.add_argument("--dual-selection", type=Path, default=argparse.SUPPRESS)
        child.add_argument("--dual-parity", type=Path, default=argparse.SUPPRESS)
        child.add_argument("--eight-fusion-run", type=Path, default=argparse.SUPPRESS)
        child.set_defaults(func=fn)
    return p


def main(argv=None):
    try:
        args = parser_for().parse_args(argv)
        from prepare_nov20_replay import clean
        for name, value in vars(args).items():
            if isinstance(value, Path): setattr(args, name, clean(value))
        require(args.chunk > 0, 2)
        if args.command != "self-test":
            required = ("run_dir", "pool_run", "words_run", "category_run", "ce_scores", "ltr_scores",
                "e5_scores", "tree_scores", "addition_scores", "dual_scores", "dual_selection", "dual_parity", "eight_fusion_run")
            require(all(getattr(args, n) is not None for n in required), 2)
            glf.check_paths(args)
            for source in (args.base_fusion_run, args.seven_fusion_run, args.eight_fusion_run):
                require(args.run_dir != source and source not in args.run_dir.parents
                    and args.run_dir not in source.parents, 2)
            for source in (args.e5_scores, args.tree_scores, args.addition_scores,
                    args.dual_scores, args.dual_selection, args.dual_parity, args.selection_receipt):
                require(not source.is_relative_to(args.run_dir), 2)
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=4): args.func(args)
        return 0
    except KeyboardInterrupt: emit(interrupted=1); return 130
    except Exception as error:
        code = getattr(error, "code", 1); emit(error_code=code); return code


def self_test(args):
    import copy
    import csv
    from unittest.mock import patch
    checks = 0
    def fails(fn, code=7):
        try: fn()
        except Exception as error: require(getattr(error, "code", None) == code, 7)
        else: require(False, 7)
    pool = np.arange(24, dtype=np.int32).reshape(2, 12)
    ranks = np.tile(np.arange(12), (2, 1))
    base_terms = {n: glf.rank_term(ranks) for n in TERMS}
    fixed = {n: .1 for n in TERMS}; fixed["sparse"] = 1.
    scores = np.zeros(pool.shape, np.float32); scores[1, -1] = 1.
    terms = {**base_terms, "dual": glf.source_rrf(pool, scores)}
    labels = np.array([0, 23])
    trials, best = search(pool, terms, labels, fixed)
    require(np.array_equal(glf.fuse(pool, terms, {**fixed, "dual": 0.}),
        glf.fuse(pool, base_terms, fixed)) and trials[0]["dev_recall_at_10"] == .5, 7); checks += 1
    tied_terms = {**base_terms, "dual": base_terms["sparse"]}
    tied, tied_best = search(pool, tied_terms, labels, fixed)
    require(len(tied) == 4 and tied_best["weight"] == 0., 7); checks += 1
    hashes = {n: signature(n) for n in ("gpu_e5_dual.py", "GPU_E5_DUAL_PLAN.json", "GPU_E5_DUAL_PARITY_AMENDMENT.json")}
    data = {n: signature(n) for n in eight.e5.DATA}
    fusion = {"pool_fingerprint": signature("pool"), "source_hashes": data}
    catalog_hash = signature("catalog")
    cfg = {"kind": "e5_dual_gradcache", "version": 1, "model": eight.e5.MODEL,
        "revision": eight.e5.REVISION, "base_weights_sha256": eight.e5.WEIGHTS_SHA,
        "selected_checkpoint_sha256": signature("selected"), "selected_epoch": 1,
        "code_sha256": hashes["gpu_e5_dual.py"], "plan_sha256": hashes["GPU_E5_DUAL_PLAN.json"],
        "input_fingerprint": INPUT_FINGERPRINT, "pool_fingerprint": fusion["pool_fingerprint"],
        "catalog_order_sha256": catalog_hash, "similarity": "cosine",
        "amendment_fingerprint": signature("amendment"), "selection_receipt_sha256": signature("selection"),
        "epoch0_parity_sha256": signature("parity"),
        "parity_amendment_sha256": hashes["GPU_E5_DUAL_PARITY_AMENDMENT.json"]}
    meta = {"checkpoint_sha256": cfg["selected_checkpoint_sha256"],
        "scoring_config_json": json.dumps(cfg), "data_hashes": data}
    synthetic_epoch_zero = {"full_r1": .2285, "full_r10": .5, "full_r200": .909, "pool_r10": .511}
    def selection_for(config):
        history = [dict(synthetic_epoch_zero), {**synthetic_epoch_zero, "pool_r10": .6}, {**synthetic_epoch_zero, "pool_r10": .59}]
        return {"accepted": True, "audit_used": False, "selection_biased_dev": True,
            "fixed_schedule_updates": 750, "history": history, "selected_epoch": 1,
            "epoch0_parity_sha256": config["epoch0_parity_sha256"],
            "parity_amendment_sha256": config["parity_amendment_sha256"],
            "checkpoint_sha256": config["selected_checkpoint_sha256"],
            "best": {"epoch": 1, **history[1], "checkpoint_sha256": config["selected_checkpoint_sha256"]},
            "identity": {"code_sha256": config["code_sha256"], "plan_sha256": config["plan_sha256"],
                "input_fingerprint": config["input_fingerprint"], "input_manifest_sha256": INPUT_MANIFEST_SHA,
                "base_weights_sha256": config["base_weights_sha256"],
                "amendment_fingerprint": config["amendment_fingerprint"]}}
    def parity_for(identity, config):
        return {"version": 2, "accepted": True, "products_checked": 50000, "dev_checked": 2000,
            "identity_fingerprint": signature(identity),
            "parity_amendment_sha256": config["parity_amendment_sha256"],
            "portability_policy": dict(PORTABILITY_POLICY), "minimum_row_cosine": MINIMUM_ROW_COSINE,
            "frozen_metrics": {"full_r1": .229, "full_r10": .4995, "full_r200": .909, "pool_r10": .5105},
            "fresh_query_frozen_product_metrics": dict(synthetic_epoch_zero),
            "fresh_product_metrics": dict(synthetic_epoch_zero),
            "query_parity": {"mean_cosine": .9999996, "min_cosine": .9999986, "max_abs_diff": .00025},
            "product_parity": {"mean_cosine": .9999995, "min_cosine": .999998, "max_abs_diff": .0003}}
    with patch(__name__ + ".engine_hashes", return_value=hashes):
        addition = dual_identity(meta, fusion, catalog_hash); checks += 1
        for key in ("kind", "code_sha256", "plan_sha256", "pool_fingerprint", "catalog_order_sha256",
                "selected_checkpoint_sha256", "base_weights_sha256", "input_fingerprint",
                "similarity", "amendment_fingerprint", "selection_receipt_sha256",
                "epoch0_parity_sha256", "parity_amendment_sha256"):
            bad_cfg = {**cfg, key: "invalid"}
            fails(lambda: dual_identity({**meta, "scoring_config_json": json.dumps(bad_cfg)}, fusion, catalog_hash)); checks += 1
        fails(lambda: dual_identity({**meta, "data_hashes": {}}, fusion, catalog_hash)); checks += 1
        fails(lambda: dual_identity({**meta, "checkpoint_sha256": signature("changed")}, fusion, catalog_hash)); checks += 1
        fails(lambda: dual_identity({**meta, "scoring_config_json": json.dumps(
            {**cfg, "input_fingerprint": signature("different-valid-SHA256-input")})}, fusion, catalog_hash)); checks += 1
        for epoch in (0, 4, True):
            fails(lambda: dual_identity({**meta, "scoring_config_json": json.dumps({**cfg, "selected_epoch": epoch})}, fusion, catalog_hash)); checks += 1
        with tempfile.TemporaryDirectory(prefix="nine_dual_synthetic_") as temporary:
            root = Path(temporary)
            opts = argparse.Namespace(run_dir=root / "new")
            ids = {"dev": ["synthetic_d0", "synthetic_d1"], "test": ["synthetic_t0", "synthetic_t1"]}
            identity = {"recipe_fingerprint": signature("eight"), "recipe_sha256": signature("eight-file"),
                "dev_receipt_sha256": signature("eight-dev"), "weights": fixed,
                "dev_recall_at_10": .5, "provenance": {}}
            prov = {"eight": identity, "dual": addition, "code_hashes": code_hashes()}
            receipt = {"eight": {}, "dual_file_sha256": signature("dev"),
                "query_order_sha256": signature(ids["dev"]), "pool_sha256": signature(pool.tolist())}
            def fake_inputs(a, split): return pool, ids[split], terms, copy.deepcopy(prov), receipt
            catalog = [{"item_id": str(i)} for i in range(24)]
            class Common:
                def gold_indices(self, catalog, rows): return labels
                def submit(self, catalog, rows, top, path):
                    with path.open("w", encoding="utf-8", newline="") as stream:
                        writer = csv.writer(stream); writer.writerow(["query_id"] + [f"item_id_{i}" for i in range(1, 11)])
                        for row, items in zip(rows, top): writer.writerow([row["query_id"]] + [catalog[int(i)]["item_id"] for i in items])
            def fake_data(a, test=False):
                return Common(), catalog, [{"query_id": q} for q in ids["dev"]], [{"query_id": q} for q in ids["test"]], ([], np.arange(2), [])
            with patch.multiple(__name__, BASELINE=.5, NDEV=2, NTEST=2, WIDTH=12, CATALOG=24), \
                 patch(__name__ + ".inputs", side_effect=fake_inputs), \
                 patch(__name__ + ".load_eight", return_value=({}, {}, identity)), \
                 patch.object(eight.seven.mf.ge, "common_data", side_effect=fake_data):
                with contextlib.redirect_stdout(io.StringIO()): dev(opts)
                sealed = read_json(opts.run_dir / "recipe.json")
                require(sealed["weights"] == {**fixed, "dual": best["weight"]}
                    and sealed["accepted"] is True, 7); checks += 1
                fails(lambda: dev(opts), 4); checks += 1
                bad = copy.deepcopy(sealed); bad["weights"]["sparse"] = 2.; bad.pop("fingerprint"); bad["fingerprint"] = signature(bad)
                fails(lambda: validate_recipe(bad)); checks += 1
                for field in ("metadata", "source_hashes"):
                    changed = copy.deepcopy(prov); changed["dual"][field] = {}
                    with patch(__name__ + ".inputs", return_value=(pool, ids["test"], terms, changed, receipt)):
                        fails(lambda: test(opts)); checks += 1
                saved = (opts.run_dir / "dev_receipt.json").read_bytes()
                changed_receipt = json.loads(saved); changed_receipt["best"]["weight"] = 9.
                atomic_json(opts.run_dir / "dev_receipt.json", changed_receipt)
                fails(lambda: test(opts)); checks += 1
                (opts.run_dir / "dev_receipt.json").write_bytes(saved)
                with contextlib.redirect_stdout(io.StringIO()): test(opts)
                proof = read_json(opts.run_dir / "prediction_receipt.json")
                require(proof["gold_used"] is False and proof["provenance"] == sealed["provenance"]
                    and proof["csv_files"][OFFICIAL] == digest(opts.run_dir / "predictions.csv"), 7); checks += 1
                fails(lambda: test(opts), 4); checks += 1
                # Rejected and tied additions retain a sealed record but cannot export.
                opts.run_dir = root / "rejected"
                with patch(__name__ + ".inputs", return_value=(pool, ids["dev"], tied_terms, prov, receipt)):
                    with contextlib.redirect_stdout(io.StringIO()): dev(opts)
                rejected = read_json(opts.run_dir / "recipe.json")
                require(rejected["rejected"] is True and rejected["dual_weight"] == 0., 7)
                fails(lambda: test(opts), 4); checks += 1
            # Exercise the real standard-NPZ loader, equality gates and alignment.
            pool_dir = root / "pool"; pool_dir.mkdir()
            pool_body = {"order_sha256": {"catalog": catalog_hash}, "synthetic": True}
            pool_fp = signature(pool_body)
            atomic_json(pool_dir / "pool.json", {**pool_body, "fingerprint": pool_fp})
            direct_fusion = {**fusion, "pool_fingerprint": pool_fp}
            direct_cfg = {**cfg, "pool_fingerprint": pool_fp}
            base = {"provenance": {"seven": {"provenance": {"base": {
                "provenance": {"fusion": direct_fusion}}}}}}
            opt = argparse.Namespace(pool_run=pool_dir, dual_scores=root / "dual.npz", dual_selection=root / "selection.json",
                dual_parity=root / "epoch0_comparison.json")
            synthetic_selection = selection_for(direct_cfg)
            atomic_json(opt.dual_selection, synthetic_selection)
            direct_cfg["selection_receipt_sha256"] = digest(opt.dual_selection)
            synthetic_parity = parity_for(synthetic_selection["identity"], direct_cfg)
            atomic_json(opt.dual_parity, synthetic_parity)
            direct_cfg["epoch0_parity_sha256"] = digest(opt.dual_parity)
            synthetic_selection["epoch0_parity_sha256"] = direct_cfg["epoch0_parity_sha256"]
            atomic_json(opt.dual_selection, synthetic_selection)
            direct_cfg["selection_receipt_sha256"] = digest(opt.dual_selection)
            def write_dual(query_ids=None, candidates=None, config=None, hashes_value=None, model=None):
                np.savez(opt.dual_scores, pool=pool if candidates is None else candidates, scores=scores,
                    query_ids=np.array(ids["dev"] if query_ids is None else query_ids),
                    checkpoint_sha256=np.array(meta["checkpoint_sha256"]),
                    model_sha256=np.array(meta["checkpoint_sha256"] if model is None else model),
                    data_hashes_json=np.array(json.dumps(data if hashes_value is None else hashes_value)),
                    scoring_config_json=np.array(json.dumps(direct_cfg if config is None else config)))
            with patch.multiple(__name__, NDEV=2, WIDTH=12), \
                 patch(__name__ + ".load_eight", return_value=(base, {"inputs": receipt}, identity)), \
                 patch.object(eight, "inputs", return_value=(pool, ids["dev"], base_terms, base["provenance"], receipt, {})):
                write_dual()
                _, _, actual_terms, _, _, = inputs(opt, "dev")
                require(np.array_equal(actual_terms["dual"], glf.source_rrf(pool, scores)), 7); checks += 1
                write_dual(query_ids=ids["dev"][::-1]); fails(lambda: inputs(opt, "dev")); checks += 1
                write_dual(candidates=pool[:, ::-1]); fails(lambda: inputs(opt, "dev")); checks += 1
                write_dual(hashes_value={}); fails(lambda: inputs(opt, "dev")); checks += 1
                write_dual(model=signature("mutated")); fails(lambda: inputs(opt, "dev")); checks += 1
                write_dual(config={**direct_cfg, "catalog_order_sha256": signature("mutated")})
                fails(lambda: inputs(opt, "dev")); checks += 1
            def verify_mutated_selection(changed, changed_config=None):
                atomic_json(opt.dual_selection, changed)
                updated = {**direct_cfg, **(changed_config or {}), "selection_receipt_sha256": digest(opt.dual_selection)}
                return selection_identity(opt.dual_selection, {**meta, "scoring_config_json": json.dumps(updated)}, opt.dual_parity)
            checked = verify_mutated_selection(synthetic_selection)
            require(checked["epoch0_parity"]["fresh_product_metrics"]["pool_r10"] == .511, 7); checks += 1
            for key, value in (("accepted", False), ("audit_used", True), ("selection_biased_dev", False),
                    ("fixed_schedule_updates", 751), ("checkpoint_sha256", signature("wrong")),
                    ("epoch0_parity_sha256", signature("wrong-valid-parity-SHA")),
                    ("parity_amendment_sha256", signature("wrong-valid-amendment-SHA"))):
                fails(lambda: verify_mutated_selection({**synthetic_selection, key: value})); checks += 1
            for key in ("code_sha256", "plan_sha256", "input_fingerprint", "input_manifest_sha256",
                    "base_weights_sha256", "amendment_fingerprint"):
                changed = copy.deepcopy(synthetic_selection); changed["identity"][key] = signature("wrong")
                fails(lambda: verify_mutated_selection(changed)); checks += 1
            changed = copy.deepcopy(synthetic_selection); changed["history"][0]["full_r1"] = .2
            fails(lambda: verify_mutated_selection(changed)); checks += 1
            changed = copy.deepcopy(synthetic_selection); changed["history"].append(dict(changed["history"][2]))
            fails(lambda: verify_mutated_selection(changed)); checks += 1
            changed = copy.deepcopy(synthetic_selection); changed["history"] = changed["history"][:2]
            fails(lambda: verify_mutated_selection(changed)); checks += 1
            # Epoch 2 ties epoch 1: selecting the later checkpoint is forbidden.
            changed = copy.deepcopy(synthetic_selection); changed["history"][2] = dict(changed["history"][1])
            changed["selected_epoch"] = changed["best"]["epoch"] = 2
            fails(lambda: verify_mutated_selection(changed, {"selected_epoch": 2})); checks += 1
            # Non-improving epoch 2 needs no epoch 3; improving epoch 2 does.
            changed = copy.deepcopy(synthetic_selection); changed["history"][2]["pool_r10"] = .7
            changed["selected_epoch"] = 2; changed["best"] = {"epoch": 2, **changed["history"][2], "checkpoint_sha256": meta["checkpoint_sha256"]}
            fails(lambda: verify_mutated_selection(changed, {"selected_epoch": 2})); checks += 1
            changed["history"].append({**synthetic_epoch_zero, "pool_r10": .65})
            verify_mutated_selection(changed, {"selected_epoch": 2}); checks += 1
            atomic_json(opt.dual_selection, synthetic_selection)
            fails(lambda: selection_identity(opt.dual_selection,
                {**meta, "scoring_config_json": json.dumps({**direct_cfg, "selection_receipt_sha256": signature("wrong")})}, opt.dual_parity)); checks += 1
            def verify_mutated_parity(changed, extra_config=None):
                atomic_json(opt.dual_parity, changed)
                changed_selection = copy.deepcopy(synthetic_selection)
                changed_selection["epoch0_parity_sha256"] = digest(opt.dual_parity)
                atomic_json(opt.dual_selection, changed_selection)
                updated = {**direct_cfg, "epoch0_parity_sha256": digest(opt.dual_parity),
                    "selection_receipt_sha256": digest(opt.dual_selection), **(extra_config or {})}
                return selection_identity(opt.dual_selection, {**meta, "scoring_config_json": json.dumps(updated)}, opt.dual_parity)
            for key, value in (("accepted", False), ("version", 1), ("products_checked", 49999),
                    ("dev_checked", True), ("identity_fingerprint", signature("wrong")),
                    ("parity_amendment_sha256", signature("wrong")), ("minimum_row_cosine", .9999)):
                changed = copy.deepcopy(synthetic_parity); changed[key] = value
                fails(lambda: verify_mutated_parity(changed)); checks += 1
            changed = copy.deepcopy(synthetic_parity); changed["portability_policy"]["max_abs_diff"] = .01
            fails(lambda: verify_mutated_parity(changed)); checks += 1
            for metric_group in ("frozen_metrics", "fresh_query_frozen_product_metrics", "fresh_product_metrics"):
                for value in (float("nan"), float("inf"), -.1, 1.1, True):
                    changed = copy.deepcopy(synthetic_parity); changed[metric_group]["full_r1"] = value
                    fails(lambda: verify_mutated_parity(changed)); checks += 1
            for metric_group in ("fresh_query_frozen_product_metrics", "fresh_product_metrics"):
                changed = copy.deepcopy(synthetic_parity); changed[metric_group]["pool_r10"] = .52
                fails(lambda: verify_mutated_parity(changed)); checks += 1
            changed = copy.deepcopy(synthetic_parity); changed["fresh_product_metrics"]["pool_r10"] = .5115
            fails(lambda: verify_mutated_parity(changed)); checks += 1
            for group in ("query_parity", "product_parity"):
                for key, value in (("mean_cosine", .9998), ("mean_cosine", .9999), ("min_cosine", .99998),
                        ("max_abs_diff", .0051), ("max_abs_diff", .005), ("max_abs_diff", float("nan")),
                        ("mean_cosine", float("inf")), ("min_cosine", True)):
                    changed = copy.deepcopy(synthetic_parity); changed[group][key] = value
                    fails(lambda: verify_mutated_parity(changed)); checks += 1
            fails(lambda: verify_mutated_parity(synthetic_parity,
                {"epoch0_parity_sha256": signature("wrong")})); checks += 1
            fails(lambda: verify_mutated_parity(synthetic_parity,
                {"parity_amendment_sha256": signature("wrong")})); checks += 1
            def verify_pool_boundary(changed):
                atomic_json(opt.dual_parity, changed)
                updated = {**direct_cfg, "epoch0_parity_sha256": digest(opt.dual_parity)}
                return parity_identity(opt.dual_parity, {**meta, "scoring_config_json": json.dumps(updated)},
                    synthetic_selection["identity"])
            for group in ("fresh_query_frozen_product_metrics", "fresh_product_metrics"):
                changed = copy.deepcopy(synthetic_parity); changed[group]["pool_r10"] = .5125
                verify_pool_boundary(changed); checks += 1  # 1025 minus 1021 = 4
                changed[group]["pool_r10"] = .513
                fails(lambda: verify_pool_boundary(changed)); checks += 1  # 5 hits
                changed[group]["pool_r10"] = .51251
                fails(lambda: verify_pool_boundary(changed)); checks += 1  # not an integer dev hit count
    # Real engine exporter interoperability, entirely fabricated and CPU-only.
    # No model load, tokenizer, released dataset or engine training function runs.
    import inspect
    import gpu_e5_dual as engine
    # During the PM-approved parallel implementation, synthetic policy tests
    # remain usable before the independently owned engine exports this contract.
    engine_ready = all(n in inspect.getsource(engine.export_scores)
        for n in ("epoch0_parity_sha256", "parity_amendment_sha256"))
    if engine_ready:
        with tempfile.TemporaryDirectory(prefix="nine_actual_export_synthetic_") as temporary:
            root = Path(temporary)
            (root / "best_encoder.pt").write_bytes(b"synthetic-checkpoint-not-a-model")
            selected = {"selected_epoch": 1, "checkpoint_sha256": digest(root / "best_encoder.pt")}
            rng = np.random.default_rng(42)
            docs = rng.normal(size=(24, 3)).astype(np.float32)
            docs /= np.linalg.norm(docs, axis=1, keepdims=True)
            queries = np.array([[1., 0., 0.], [0., 1., 0.]], np.float32)
            padded = pool.copy(); padded[:, -1] = -1
            products = np.array([f"synthetic_product_{i}" for i in range(24)])
            orders = {"products": products, "dev": np.array(["synthetic_dev_0", "synthetic_dev_1"]),
                "test": np.array(["synthetic_test_0", "synthetic_test_1"])}
            manifest = {"pool_fingerprint": signature("synthetic-pool"), "data_hashes": data,
                "files": {name: {"size": 1, "sha256": signature(name)} for name in
                    ("tokens_dev.npz", "tokens_test.npz", "pool_dev.npz", "pool_test.npz")}}
            bundle = {"manifest": manifest, "pools": {"dev": padded, "test": padded}, "order": orders}
            current_sources = engine_hashes()
            identity = {"code_sha256": current_sources["gpu_e5_dual.py"], "plan_sha256": current_sources["GPU_E5_DUAL_PLAN.json"],
                "base_weights_sha256": engine.WEIGHTS_SHA, "input_manifest_sha256": INPUT_MANIFEST_SHA,
                "input_fingerprint": signature(manifest), "amendment_fingerprint": signature("synthetic-amendment"),
                "parity_amendment_sha256": current_sources["GPU_E5_DUAL_PARITY_AMENDMENT.json"]}
            require(engine.PLAN_SHA == current_sources["GPU_E5_DUAL_PLAN.json"]
                and engine.signature(products.tolist()) == signature(products.tolist()), 7); checks += 1
            metadata = []
            synthetic_cfg = {**cfg, **identity, "selected_checkpoint_sha256": selected["checkpoint_sha256"]}
            full_selection = selection_for(synthetic_cfg); full_selection["identity"] = identity
            atomic_json(root / "epoch0_comparison.json", parity_for(identity, synthetic_cfg))
            full_selection["epoch0_parity_sha256"] = digest(root / "epoch0_comparison.json")
            full_selection["parity_amendment_sha256"] = identity["parity_amendment_sha256"]
            atomic_json(root / "selection.json", full_selection)
            with patch(__name__ + ".INPUT_FINGERPRINT", identity["input_fingerprint"]):
                for split in ("dev", "test"):
                    engine.export_scores(root, split, bundle, queries, docs, full_selection, identity)
                    source, score, meta = glf.load_extra(root / f"{split}_pool_scores.npz", orders[split].tolist(), data)
                    require(np.array_equal(source, padded) and np.isneginf(score[:, -1]).all()
                        and np.allclose(score[:, :-1], np.einsum("bd,bkd->bk", queries, docs[padded[:, :-1]])), 7)
                    dual_identity(meta, {"pool_fingerprint": manifest["pool_fingerprint"], "source_hashes": data},
                        signature(products.tolist()))
                    selection_identity(root / "selection.json", meta, root / "epoch0_comparison.json")
                    with np.load(root / f"{split}_pool_scores.npz", allow_pickle=False) as z:
                        require(str(z["model_sha256"]) == str(z["checkpoint_sha256"]) == selected["checkpoint_sha256"], 7)
                    metadata.append(meta); checks += 1
            require(metadata[0] == metadata[1], 7); checks += 1
            fails(lambda: engine.export_scores(root, "dev", bundle, queries, docs,
                {**selected, "checkpoint_sha256": signature("mutated")}, identity)); checks += 1
    parsed = parser_for().parse_args(["--dual-scores", "synthetic", "dev", "--eight-fusion-run", "synthetic-eight"])
    require(parsed.dual_scores == Path("synthetic") and parsed.eight_fusion_run == Path("synthetic-eight")
        and parsed.func == dev, 7); checks += 1
    emit(self_test_passed=1, checks=checks, engine_adapter_tested=int(engine_ready))


if __name__ == "__main__": sys.exit(main())
