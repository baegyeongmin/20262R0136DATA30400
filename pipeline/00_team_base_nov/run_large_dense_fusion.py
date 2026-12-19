"""PM CPU controller for the frozen E5-LARGE consumer under PM_LARGE_FUSION_USE_POLICY.json.

    python -B run_large_dense_fusion.py run --large-dir L [--dual-dir D] [--query-full-dir Q] \
        [--run-dir gpu_runs/large_e5_kaggle_v1]
    python -B run_large_dense_fusion.py self-test

ALWAYS consumes --incumbent-run gpu_runs/parallel_e5_kaggle_v1 (policy). A missing prior
recipe or prior pm_receipt ABORTS; there is no eight fallback by omission. The cohort dirs
must be exactly the prior pm_receipt cohort, and each must re-verify to the identical
report. Cohort flags are passed only for the prior eligible sources and only when the
prior recipe was accepted (rejected -> incumbent eight through the same --incumbent-run).
The Large dir must be a completed selection whose manifest, parity, best_dev, anchor
derivation and dev/test exports verify before the ONE 4-trial dev run. Test runs only
after strict incumbent gain, then a 19858x10 CSV validation. No polling, network, model,
job or submission. Numeric stdout only. Stages: 1 binding, 2 incumbent, 3 Large,
4 fixed8 preflight, 5 dev, 6 test, 7 CSV.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import io
import json
import os
from pathlib import Path
import sys
import tempfile

sys.dont_write_bytecode = True
import numpy as np
import gpu_large_dense_fusion as large
import run_parallel_dense_fusion as cohort_runner
from gpu_experiment import atomic_json, digest, emit, read_json, require, signature

prior = cohort_runner.prior
ROOT = Path(__file__).resolve().parent
CONSUMER_SHA = "97696c6152e06e43d96b8f6a7b1da624b83d270ddba16f4461a55bff5f4beab1"
POLICY_FILE = "PM_LARGE_FUSION_USE_POLICY.json"
POLICY_SHA = "c5caffbddede2a8252bc597a64771c0c8c2fac92e163e69baf64707d0a822ce2"
COHORT_RUNNER_SHA = "1118bf4e317681d0d296184a8620618e53831704df24e470107b812d81f0b1fd"
DEFAULT_RUN = "gpu_runs/large_e5_kaggle_v1"
ACCEPTED_FILES = ("selection.json", "epoch0_comparison.json", "best_dev.npy", "anchors/derivation.json",
    "dev_pool_scores.npz", "test_pool_scores.npz")
# collect_kaggle_e5_result.py downloads ONLY this metadata for a rejected Large run (no best_dev.npy, no exports).
REJECTED_FILES = ("selection.json", "epoch0_comparison.json", "identity.json", "environment.json", "anchors/derivation.json")
STAGE = 0


def binding():
    require((ROOT / POLICY_FILE).is_file(), 3)
    policy = read_json(ROOT / POLICY_FILE)
    require(digest(ROOT / POLICY_FILE) == POLICY_SHA and digest(ROOT / "gpu_large_dense_fusion.py") == CONSUMER_SHA
        and digest(ROOT / "run_parallel_dense_fusion.py") == COHORT_RUNNER_SHA
        and policy["consumer_sha256"] == CONSUMER_SHA and policy["plan_sha256"] == large.PLAN_SHA
        and policy["required_incumbent_run"] == "gpu_runs/parallel_e5_kaggle_v1", 7)
    return policy, {"consumer_sha256": CONSUMER_SHA, "use_policy_sha256": POLICY_SHA,
        "cohort_runner_sha256": COHORT_RUNNER_SHA, **large.plan_binding()}


def incumbent(policy, supplied):
    """Bind the exact prior cohort run; never fall back by omission."""
    run = ROOT / policy["required_incumbent_run"]
    recipe_path, receipt_path = run / "recipe.json", run / "pm_receipt.json"
    require(recipe_path.is_file() and receipt_path.is_file() and (run / "dev_receipt.json").is_file(), 3)
    recipe, pm = read_json(recipe_path), read_json(receipt_path)
    large.cohort.validate_recipe(recipe)  # frozen cohort seal: fingerprint, code/plan/amendment hashes, trials
    require(read_json(run / "dev_receipt.json") == large.cohort.receipt_for(recipe), 7)
    require(pm["new_grid_executed"] is True and pm["recipe_sha256"] == digest(recipe_path)
        and pm["recipe_fingerprint"] == recipe["fingerprint"] and pm["fusion_accepted"] is recipe["accepted"]
        and pm["eligible_sources"] == recipe["sources"] and pm["test_exported"] is recipe["accepted"], 7)
    require(set(supplied) == set(pm["cohort"]), 2)  # exactly the prior cohort inputs
    observed = {str(recipe_path): digest(recipe_path), str(receipt_path): digest(receipt_path)}
    for name, directory in supplied.items():
        report, files = cohort_runner.completed_source(name, directory)
        require(report == pm["cohort"][name], 7); observed.update(files)
    if policy["query_full_already_eligible"]:
        require("query_full" in pm["eligible_sources"]
            and digest(supplied["query_full"] / "selection.json") == policy["query_selection_sha256"], 7)
    flags = {n: supplied[n] for n in pm["eligible_sources"]} if recipe["accepted"] else {}
    return run, recipe, {"incumbent_run": policy["required_incumbent_run"], "recipe_sha256": digest(recipe_path),
        "recipe_fingerprint": recipe["fingerprint"], "pm_receipt_sha256": digest(receipt_path),
        "cohort_accepted": recipe["accepted"], "cohort_flags": list(flags),
        "incumbent_dev_recall_at_10": recipe["dev_recall_at_10"] if recipe["accepted"] else large.EIGHT_BASELINE}, flags, observed


def npz_meta(path):
    """Read only the small string members; score arrays are not loaded."""
    with np.load(path, allow_pickle=False) as z:
        return {"checkpoint_sha256": str(z["checkpoint_sha256"]), "scoring_config_json": str(z["scoring_config_json"]),
            "data_hashes": json.loads(str(z["data_hashes_json"]))}


def large_completed(directory):
    directory = Path(directory)
    selection_path, manifest_path = directory / "selection.json", directory / "checkpoint_manifest.json"
    require(selection_path.is_file() and manifest_path.is_file(), 3)
    selection_before, manifest_before = digest(selection_path), digest(manifest_path)
    selection, manifest = read_json(selection_path), read_json(manifest_path)
    history = selection["history"]
    require(type(selection.get("accepted")) is bool and selection["audit_used"] is False
        and selection["selection_biased_dev"] is True and selection["fixed_schedule_updates"] == 750
        and type(manifest["epoch"]) is int and manifest["epoch"] in (2, 3)
        and isinstance(history, list) and len(history) == manifest["epoch"] + 1
        and all(large.nine.valid_metrics(h) for h in history)
        and (len(history) == 4) == (history[2]["pool_r10"] > history[1]["pool_r10"]), 7)
    chosen = max(range(len(history)), key=lambda i: history[i]["pool_r10"])
    require(selection["selected_epoch"] == chosen and selection["accepted"] is (history[chosen]["pool_r10"] > history[0]["pool_r10"])
        and selection["best"]["epoch"] == chosen and selection["best"]["checkpoint_sha256"] == selection["checkpoint_sha256"], 7)
    required = ACCEPTED_FILES if selection["accepted"] else REJECTED_FILES
    records, verified = manifest["files"], {}
    for filename in required:
        require(filename in records, 3)
        cohort_runner.verify_file(directory / filename, records[filename]); verified[filename] = records[filename]["sha256"]
    identity = selection["identity"]; sources = large.engine_pins()
    require("best_encoder.pt" in records and records["best_encoder.pt"]["sha256"] == selection["checkpoint_sha256"]
        and verified["epoch0_comparison.json"] == selection["epoch0_parity_sha256"]
        and "best_dev.npy" in records  # manifest digest link; the file itself is verified only when accepted
        and records["best_dev.npy"]["sha256"] == selection["best"]["dev_vectors_sha256"]
        and verified["anchors/derivation.json"] == identity["anchor_receipt_sha256"]
        and identity["code_sha256"] == sources[large.ENGINE] and identity["plan_sha256"] == sources[large.ENGINE_PLAN]
        and identity["model"] == large.LARGE_MODEL and identity["base_weights_sha256"] == large.LARGE_WEIGHTS_SHA
        and all(identity[k] == v for k, v in large.PINNED.items()), 7)
    if selection["accepted"]:  # the frozen consumer's own checks, on the real export metadata
        meta = npz_meta(directory / "dev_pool_scores.npz")
        require(npz_meta(directory / "test_pool_scores.npz") == meta, 7)
        proof = large.large_selection(selection_path, meta, directory / "epoch0_comparison.json")
    else:  # completed negative result: parity must still verify (never an incomplete run)
        cfg = {k: identity[k] for k in ("frozen_products_sha256", "derived_products_sha256", "anchor_receipt_sha256",
            "epoch0_reference_sha256", "tokenizer_compatibility_sha256", "original_dataset_plan_sha256", "embedding_dimension")}
        cfg.update(epoch0_parity_sha256=selection["epoch0_parity_sha256"], parity_amendment_sha256=selection["parity_amendment_sha256"])
        parity, _ = large.large_parity(directory / "epoch0_comparison.json", {"scoring_config_json": json.dumps(cfg)}, identity)
        require(history[0] == parity["fresh_query_frozen_product_metrics"], 7); proof = None
        rejected_metadata(directory, identity, records)
    require(selection_before == digest(selection_path) and manifest_before == digest(manifest_path), 7)
    report = {"accepted": selection["accepted"], "selected_epoch": chosen, "selected_pool_r10": history[chosen]["pool_r10"],
        "epoch0_pool_r10": history[0]["pool_r10"], "checkpoint_sha256": selection["checkpoint_sha256"],
        "files_sha256": verified, "checkpoint_manifest_sha256": manifest_before, "consumer_selection_proof": proof}
    return report, {**{str(directory / n): verified[n] for n in required}, str(manifest_path): manifest_before}


def rejected_metadata(directory, identity, records):
    """Completed-negative Large: identity, environment and anchor derivation metadata (no arrays downloaded)."""
    environment = read_json(directory / "environment.json")
    receipt = read_json(directory / "anchors/derivation.json"); key = receipt["key"]
    require(read_json(directory / "identity.json") == identity
        and environment["offline"] is True and environment["audit_included"] is False
        and environment["embedding_dimension"] == large.DIM and environment["product_encoding_during_training"] == 0
        and environment["products_frozen_after_pristine_derivation"] is True
        and environment["input_arrays_copied_to_run"] is False
        and receipt["sealed"] is True and receipt["products_trainable"] is False and receipt["derived_by_pristine_encoder"] is True
        and type(key["dimension"]) is int and key["dimension"] == large.DIM
        and key["product_rows"] == large.KEY_ROWS["products"] and key["dev_rows"] == large.KEY_ROWS["dev"]
        and key["pristine_parameter_hash"] == identity["pristine_parameter_hash"]
        and signature(key["preparation_identity"]) == identity["preparation_identity_fingerprint"]
        and identity["frozen_products_sha256"] == identity["derived_products_sha256"] != large.PROVIDED_BASE_PRODUCTS_SHA
        and set(receipt["files"]) == {"products.npy", "dev_reference.npy"}
        and receipt["files"]["products.npy"]["sha256"] == identity["derived_products_sha256"]
        and receipt["files"]["dev_reference.npy"]["sha256"] == identity["epoch0_reference_sha256"]
        and all(records.get("anchors/" + n) == receipt["files"][n] for n in receipt["files"])
        and receipt["files"]["products.npy"]["size"] == large.npy_size(large.VECTOR_SHAPES["products"])
        and receipt["files"]["dev_reference.npy"]["size"] == large.npy_size(large.VECTOR_SHAPES["dev"]), 7)


def large_argv(split, run_dir, data_dir, flags, incumbent_run, large_dir):
    out = cohort_runner.source_argv(split, run_dir, data_dir, flags)
    require(out[-1] == split, 7)
    return out[:-1] + ["--incumbent-run", str(incumbent_run),
        "--large-scores", str(large_dir / f"{split}_pool_scores.npz"),
        "--large-selection", str(large_dir / "selection.json"), "--large-parity", str(large_dir / "epoch0_comparison.json"), split]


def execute_large(argv):
    with contextlib.redirect_stdout(io.StringIO()): code = large.main(argv)
    require(code == 0, code)


def validate_fusion(recipe, held, baseline, prior_recipe_sha):
    large.validate_recipe(recipe)
    incumbent_held = recipe["provenance"]["incumbent"]
    require(len(recipe["trials"]) == 4 and recipe["grid"] == [0., 1., 2., 4.] and recipe["plan_sha256"] == large.PLAN_SHA
        and incumbent_held["mode"] == ("cohort" if held["cohort_accepted"] else "eight")
        and incumbent_held["cohort_recipe"]["recipe_sha256"] == prior_recipe_sha
        and incumbent_held["eight"]["recipe_fingerprint"] == baseline["eight_recipe_fingerprint"]
        and incumbent_held["eight"]["recipe_sha256"] == baseline["eight_recipe_sha256"]
        and recipe["incumbent_dev_recall_at_10"] == held["incumbent_dev_recall_at_10"]
        and recipe["accepted"] is (recipe["dev_recall_at_10"] > recipe["incumbent_dev_recall_at_10"]), 7)


def validate_export(args, recipe):
    proof = read_json(args.run_dir / "prediction_receipt.json")
    csv_sha = digest(args.run_dir / large.OFFICIAL)
    require(proof["recipe_fingerprint"] == recipe["fingerprint"] and proof["weights"] == recipe["weights"]
        and proof["provenance"] == recipe["provenance"] and proof["plan_sha256"] == large.PLAN_SHA
        and proof["gold_used"] is False and proof["audit_used"] is False and proof["test_tuning"] is False
        and proof["public_tuning"] is False and proof["kaggle_claim"] is False
        and proof["rows"] == 19858 and proof["items_per_row"] == 10
        and csv_sha == digest(args.run_dir / "predictions.csv") == proof["csv_sha256"]
        and proof["csv_files"] == {"predictions.csv": csv_sha, large.OFFICIAL: csv_sha}, 7)
    ns = large.parser_for().parse_args(prior.baseline_argv("test", args.run_dir, args.data_dir) + ["test"])
    with contextlib.redirect_stdout(io.StringIO()):
        common, catalog, _, rows, _ = large.eight.seven.mf.ge.common_data(ns, test=True)
        require(len(rows) == 19858 and len(catalog) == 50000, 7)
        large.eight.seven.validate_csv(args.run_dir / large.OFFICIAL, catalog, rows)
    del common, catalog, rows; gc.collect()
    return {"csv_sha256": csv_sha, "rows": 19858, "items_per_row": 10,
        "prediction_receipt_sha256": digest(args.run_dir / "prediction_receipt.json")}


def run(args):
    global STAGE
    require(not args.run_dir.exists() and args.run_dir.is_relative_to(ROOT / "gpu_runs"), 4)
    require(args.large_dir is not None, 2)
    supplied = {n: getattr(args, n + "_dir") for n in large.cohort.SOURCES if getattr(args, n + "_dir") is not None}
    for source in (args.data_dir, args.large_dir, *supplied.values()):
        require(args.run_dir != source and source not in args.run_dir.parents and args.run_dir not in source.parents, 2)
    STAGE = 1; policy, bound = binding()
    STAGE = 2; incumbent_run, prior_recipe, held, flags, observed = incumbent(policy, supplied)
    STAGE = 3; large_report, files = large_completed(args.large_dir); observed.update(files)
    STAGE = 4; baseline = prior.preflight(args.data_dir)
    eight_identity = prior_recipe["provenance"]["eight"]  # validated incumbent binds the same fixed-eight recipe
    require(eight_identity["recipe_fingerprint"] == baseline["eight_recipe_fingerprint"]
        and eight_identity["recipe_sha256"] == baseline["eight_recipe_sha256"], 7)
    proof = {"version": 1, **bound, "baseline_preflight": baseline, "incumbent": held, "large": large_report,
        "audit_used": False, "test_tuning": False, "public_tuning": False, "network_used": False, "submitted": False,
        "kaggle_measured": False, "new_grid_executed": False, "test_exported": False, "fusion_accepted": False}
    if not large_report["accepted"]:  # Large ineligible: completed selection without own-epoch0 gain
        args.run_dir.mkdir(parents=True)
        require(all(digest(Path(p)) == v for p, v in observed.items()), 7)
        prior.publish_receipt(args.run_dir / "pm_receipt.json", proof)
        emit(large_eligible=0, new_grid_executed=0, test_exported=0, incumbent_dev_recall_at_10=held["incumbent_dev_recall_at_10"])
        return
    STAGE = 5
    execute_large(large_argv("dev", args.run_dir, args.data_dir, flags, incumbent_run, args.large_dir))  # once; no retries
    recipe = read_json(args.run_dir / "recipe.json")
    validate_fusion(recipe, held, baseline, held["recipe_sha256"])
    proof.update(new_grid_executed=True, fusion_accepted=recipe["accepted"], trials=len(recipe["trials"]),
        dev_recall_at_10=recipe["dev_recall_at_10"], weights=recipe["weights"], large_weight=recipe["best"]["large"],
        recipe_fingerprint=recipe["fingerprint"], recipe_sha256=digest(args.run_dir / "recipe.json"))
    if recipe["accepted"]:
        STAGE = 6; execute_large(large_argv("test", args.run_dir, args.data_dir, flags, incumbent_run, args.large_dir))
        STAGE = 7; proof.update(validate_export(args, recipe)); proof["test_exported"] = True
    require(all(digest(Path(p)) == v for p, v in observed.items()), 7)
    proof["source_files_unchanged"] = True
    prior.publish_receipt(args.run_dir / "pm_receipt.json", proof)
    emit(large_eligible=1, new_grid_executed=1, trials=len(recipe["trials"]), fusion_accepted=int(recipe["accepted"]),
        test_exported=int(proof["test_exported"]), incumbent_dev_recall_at_10=held["incumbent_dev_recall_at_10"],
        dev_recall_at_10=recipe["dev_recall_at_10"])


def self_test():
    from unittest.mock import patch
    checks = 0
    def fails(fn, code):
        try: fn()
        except Exception as error: require(getattr(error, "code", None) == code, 7)
        else: require(False, 7)
    policy, bound = binding()
    require(bound["consumer_sha256"] == CONSUMER_SHA and policy["query_full_already_eligible"] is True, 7); checks += 1
    with patch(__name__ + ".POLICY_SHA", signature("stale")): fails(binding, 7)
    checks += 1
    with tempfile.TemporaryDirectory(prefix="large_pm_synthetic_") as temporary:
        root = Path(temporary)
        # ---- Large completed-source: fabricated metadata/bytes; frozen consumer checks mocked here
        # (the consumer's own 242-check suite covers them with the real engine writers).
        ldir = root / "large"; (ldir / "anchors").mkdir(parents=True)
        sources = large.engine_pins()
        history = [{"full_r1": .3, "full_r10": .6, "full_r200": .95, "pool_r10": r} for r in (.601, .65, .64)]
        preparation = {"version": 1, "code_sha256": sources[large.ENGINE], "plan_sha256": sources[large.ENGINE_PLAN],
            "model": large.LARGE_MODEL, "base_weights_sha256": large.LARGE_WEIGHTS_SHA, **large.PINNED}
        anchor_files = {"products.npy": {"size": large.npy_size(large.VECTOR_SHAPES["products"]), "sha256": signature("derived")},
            "dev_reference.npy": {"size": large.npy_size(large.VECTOR_SHAPES["dev"]), "sha256": signature("reference")}}
        identity = {**preparation, "preparation_identity_fingerprint": signature(preparation),
            "pristine_parameter_hash": signature("pristine"), "frozen_products_sha256": signature("derived"),
            "derived_products_sha256": signature("derived"), "epoch0_reference_sha256": signature("reference")}
        atomic_json(ldir / "anchors/derivation.json", {"key": {"version": 1, "preparation_identity": preparation,
            "pristine_parameter_hash": identity["pristine_parameter_hash"], "dimension": large.DIM, "product_rows": 50000,
            "dev_rows": 2000}, "sealed": True, "products_trainable": False, "derived_by_pristine_encoder": True, "files": anchor_files})
        identity["anchor_receipt_sha256"] = digest(ldir / "anchors/derivation.json")
        atomic_json(ldir / "identity.json", identity)
        atomic_json(ldir / "environment.json", {"offline": True, "audit_included": False, "embedding_dimension": large.DIM,
            "product_encoding_during_training": 0, "products_frozen_after_pristine_derivation": True, "input_arrays_copied_to_run": False})
        for name in ("epoch0_comparison.json", "best_dev.npy", "dev_pool_scores.npz", "test_pool_scores.npz"):
            (ldir / name).write_bytes(f"synthetic-{name}".encode())
        best_dev_record = {"size": (ldir / "best_dev.npy").stat().st_size, "sha256": digest(ldir / "best_dev.npy")}
        selection = {"accepted": True, "audit_used": False, "selection_biased_dev": True, "fixed_schedule_updates": 750,
            "history": history, "selected_epoch": 1, "checkpoint_sha256": signature("ckpt"), "identity": identity,
            "epoch0_parity_sha256": digest(ldir / "epoch0_comparison.json"), "parity_amendment_sha256": signature("pa")}
        selection["best"] = {"epoch": 1, **history[1], "checkpoint_sha256": selection["checkpoint_sha256"],
            "dev_vectors_sha256": digest(ldir / "best_dev.npy")}
        def reseal(epoch=2):
            atomic_json(ldir / "selection.json", selection)
            files = {n: {"size": (ldir / n).stat().st_size, "sha256": digest(ldir / n)}
                for n in {*ACCEPTED_FILES, *REJECTED_FILES} if (ldir / n).is_file()}
            # The remote manifest lists every run file, including ones the collector did not download.
            files.update({"best_encoder.pt": {"size": 1, "sha256": selection["checkpoint_sha256"]}, "best_dev.npy": best_dev_record,
                **{"anchors/" + n: v for n, v in anchor_files.items()}})
            atomic_json(ldir / "checkpoint_manifest.json", {"epoch": epoch, "step": 750, "files": files})
        reseal()
        meta = {"checkpoint_sha256": selection["checkpoint_sha256"], "scoring_config_json": "{}", "data_hashes": {}}
        with patch(__name__ + ".npz_meta", return_value=meta), \
             patch.object(large, "large_selection", return_value={"synthetic": True}) as consumer_check, \
             patch.object(large, "large_parity", return_value=({"fresh_query_frozen_product_metrics": history[0]}, "x")):
            report, observed = large_completed(ldir)
            require(report["accepted"] and consumer_check.call_count == 1 and len(observed) == 7, 7); checks += 1
            saved = (ldir / "test_pool_scores.npz").read_bytes()
            (ldir / "test_pool_scores.npz").unlink(); fails(lambda: large_completed(ldir), 3); checks += 1
            (ldir / "test_pool_scores.npz").write_bytes(saved + b"x"); fails(lambda: large_completed(ldir), 7); checks += 1
            (ldir / "test_pool_scores.npz").write_bytes(saved)
            for key, value in (("model", large.eight.e5.MODEL), ("base_weights_sha256", large.eight.e5.WEIGHTS_SHA),
                    ("embedding_dimension", 768), ("code_sha256", signature("other"))):
                original = identity[key]; identity[key] = value; reseal(); fails(lambda: large_completed(ldir), 7); checks += 1
                identity[key] = original
            selection["best"]["dev_vectors_sha256"] = signature("other"); reseal(); fails(lambda: large_completed(ldir), 7); checks += 1
            selection["best"]["dev_vectors_sha256"] = digest(ldir / "best_dev.npy")
            reseal(epoch=3); fails(lambda: large_completed(ldir), 7); checks += 1  # manifest epoch != history
            reseal()
            # Completed NEGATIVE Large result: no exports needed; parity still verified.
            selection["history"] = [history[0], {**history[0], "pool_r10": .6}, {**history[0], "pool_r10": .59}]
            selection["accepted"] = False; selection["selected_epoch"] = 0
            selection["best"] = {"epoch": 0, **history[0], "checkpoint_sha256": selection["checkpoint_sha256"],
                "dev_vectors_sha256": digest(ldir / "best_dev.npy")}
            reseal()
            # Realistic metadata-only collection: collector f98 does NOT download best_dev.npy or exports.
            for n in ("dev_pool_scores.npz", "test_pool_scores.npz", "best_dev.npy"): (ldir / n).unlink()
            negative, negative_files = large_completed(ldir)
            require(negative["accepted"] is False and consumer_check.call_count == 1
                and set(negative["files_sha256"]) == set(REJECTED_FILES) and str(ldir / "best_dev.npy") not in negative_files, 7); checks += 1
            def tamper(path, mutate):
                saved_bytes = path.read_bytes(); body = json.loads(saved_bytes); mutate(body); atomic_json(path, body); reseal()
                fails(lambda: large_completed(ldir), 7); path.write_bytes(saved_bytes); reseal()
            for path, mutate in ((ldir / "environment.json", lambda e: e.__setitem__("embedding_dimension", 768)),
                    (ldir / "environment.json", lambda e: e.__setitem__("offline", False)),
                    (ldir / "identity.json", lambda i: i.__setitem__("pristine_parameter_hash", signature("x")))):
                tamper(path, mutate); checks += 1
            derivation = ldir / "anchors/derivation.json"; saved_derivation = derivation.read_bytes()
            for mutate in (lambda r: r["key"].__setitem__("dimension", 768), lambda r: r.__setitem__("sealed", False),
                    lambda r: r["files"]["products.npy"].__setitem__("size", large.npy_size((50000, 768)))):
                body = json.loads(saved_derivation); mutate(body); atomic_json(derivation, body)
                identity["anchor_receipt_sha256"] = digest(derivation); atomic_json(ldir / "identity.json", identity); reseal()
                fails(lambda: large_completed(ldir), 7); checks += 1  # re-signed consistently, still rejected
                derivation.write_bytes(saved_derivation); identity["anchor_receipt_sha256"] = digest(derivation)
                atomic_json(ldir / "identity.json", identity); reseal()
            selection["best"]["dev_vectors_sha256"] = signature("hidden-mismatch"); reseal()
            fails(lambda: large_completed(ldir), 7); checks += 1  # best_dev link checked without the file
            selection["best"]["dev_vectors_sha256"] = best_dev_record["sha256"]; reseal()
            selection["accepted"] = True; reseal(); fails(lambda: large_completed(ldir), 7); checks += 1  # claims gain it lacks
            selection["accepted"] = False; reseal()
        # ---- run(): policy, prior binding, cohort flags, Large gating, single dev, conditional test
        prior_dir = root / "gpu_runs/parallel_e5_kaggle_v1"; prior_dir.mkdir(parents=True)
        qdir, ddir = root / "query_full", root / "dual"
        qdir.mkdir(); (qdir / "selection.json").write_bytes(b"synthetic-query-selection")
        local_policy = {**policy, "query_selection_sha256": digest(qdir / "selection.json")}
        modes = {"cohort": True, "large": True, "fusion": True}
        cohort_report = {"dual": {"accepted": False, "r": 1}, "query_full": {"accepted": True, "r": 2}}
        cohort = large.cohort
        identity8 = {"recipe_fingerprint": signature("e8"), "recipe_sha256": signature("e8f"), "dev_receipt_sha256": signature("e8d"),
            "weights": {n: .1 for n in cohort.TERMS} | {"sparse": 1.}, "dev_recall_at_10": .5, "provenance": {}}
        pool = np.arange(24, dtype=np.int32).reshape(2, 12)
        base_terms = {n: cohort.glf.rank_term(np.tile(np.arange(12), (2, 1))) for n in cohort.TERMS}
        lift = np.zeros(pool.shape, np.float32); lift[1, -1] = 1.
        class Common:
            def gold_indices(self, catalog, rows): return np.array([0, 23])
        sealed_prior = {}
        for label, term in (("accepted", cohort.glf.source_rrf(pool, lift)), ("rejected", base_terms["sparse"])):
            prov = {"eight": identity8, "sources": {"query_full": {"kind": cohort.SPECS["query_full"]["kind"],
                "metadata": {"checkpoint_sha256": signature("q")}, "source_hashes": cohort.source_hashes(cohort.SPECS["query_full"])}},
                **cohort.plan_binding(), "code_hashes": cohort.code_hashes()}
            out = root / ("sealed_" + label)
            with patch.multiple(cohort, BASELINE=.5, NDEV=2, NTEST=2, WIDTH=12, CATALOG=24), \
                 patch.object(cohort, "inputs", return_value=(pool, ["d0", "d1"], {**base_terms, "query_full": term}, prov, {"c": 1})), \
                 patch.object(cohort.nine, "load_eight", return_value=({}, {}, identity8)), \
                 patch.object(cohort.eight.seven.mf.ge, "common_data", return_value=(Common(), [], [{"query_id": "d0"}, {"query_id": "d1"}], [], ([], np.arange(2), []))):
                with contextlib.redirect_stdout(io.StringIO()): cohort.dev(argparse.Namespace(run_dir=out))
            sealed_prior[label] = {n: (out / n).read_bytes() for n in ("recipe.json", "dev_receipt.json")}
        def write_prior(recipe_mutation=None, receipt_mutation=None, **changes):
            for n, b in sealed_prior["accepted" if modes["cohort"] else "rejected"].items(): (prior_dir / n).write_bytes(b)
            for n, mutate in (("recipe.json", recipe_mutation), ("dev_receipt.json", receipt_mutation)):
                if mutate: body = read_json(prior_dir / n); mutate(body); atomic_json(prior_dir / n, body)
            recipe = read_json(prior_dir / "recipe.json")
            pm = {"new_grid_executed": True, "recipe_sha256": digest(prior_dir / "recipe.json"), "recipe_fingerprint": recipe["fingerprint"],
                "fusion_accepted": recipe["accepted"], "eligible_sources": ["query_full"], "test_exported": recipe["accepted"],
                "cohort": cohort_report, **changes}
            (prior_dir / "pm_receipt.json").unlink(missing_ok=True); atomic_json(prior_dir / "pm_receipt.json", pm)
        calls = []; baseline = {"preflight_passed": 1, "eight_recipe_fingerprint": signature("e8"), "eight_recipe_sha256": signature("e8f")}
        def fake_execute(argv):
            ns = large.parser_for().parse_args(argv); calls.append((argv[-1], ns))
            require(ns.incumbent_run == prior_dir and ns.large_selection == ldir / "selection.json", 7)
            if argv[-1] == "dev":
                accepted = modes["fusion"]; base = read_json(prior_dir / "recipe.json")["dev_recall_at_10"] if modes["cohort"] else .711
                trials = [{"large": w, "dev_recall_at_10": base} for w in (0., 1., 2., 4.)]
                if accepted: trials[2]["dev_recall_at_10"] = base + .01
                best = max(trials, key=lambda t: t["dev_recall_at_10"])
                atomic_json(ns.run_dir / "recipe.json", {"fingerprint": signature("large"), "trials": trials, "best": best,
                    "grid": [0., 1., 2., 4.], "plan_sha256": large.PLAN_SHA, "accepted": accepted,
                    "dev_recall_at_10": best["dev_recall_at_10"], "incumbent_dev_recall_at_10": base, "weights": {"large": best["large"]},
                    "provenance": {"incumbent": {"mode": "cohort" if modes["cohort"] else "eight",
                        "cohort_recipe": {"recipe_sha256": digest(prior_dir / "recipe.json")},
                        "eight": {"recipe_fingerprint": baseline["eight_recipe_fingerprint"], "recipe_sha256": baseline["eight_recipe_sha256"]}}}})
        def fake_large_completed(path):
            return {"accepted": modes["large"]}, {}
        def make_args(name, **extra):
            return argparse.Namespace(data_dir=root / "data", large_dir=ldir, dual_dir=ddir, query_full_dir=qdir,
                run_dir=root / "gpu_runs" / name, **extra)
        with patch(__name__ + ".ROOT", root), patch(__name__ + ".binding", return_value=(local_policy, bound)), \
             patch.multiple(cohort, BASELINE=.5, NDEV=2), \
             patch.object(cohort_runner, "completed_source", side_effect=lambda n, d: (cohort_report[n], {})), \
             patch(__name__ + ".large_completed", side_effect=fake_large_completed), \
             patch.object(prior, "preflight", return_value=baseline), \
             patch(__name__ + ".execute_large", side_effect=lambda argv: (Path(argv[argv.index("--run-dir") + 1]).mkdir(parents=True, exist_ok=True), fake_execute(argv))), \
             patch.object(large, "validate_recipe"), \
             patch(__name__ + ".validate_export", return_value={"rows": 19858, "items_per_row": 10}) as export:
            fails(lambda: run(make_args("no_prior")), 3); checks += 1  # missing prior recipe: abort, never fallback
            write_prior()
            args = make_args("accepted")
            with contextlib.redirect_stdout(io.StringIO()): run(args)
            receipt = read_json(args.run_dir / "pm_receipt.json")
            require([c[0] for c in calls] == ["dev", "test"] and export.call_count == 1 and receipt["test_exported"] is True
                and calls[0][1].query_full_scores == qdir / "dev_pool_scores.npz" and calls[0][1].dual_scores is None
                and receipt["incumbent"]["cohort_flags"] == ["query_full"] and receipt["incumbent"]["incumbent_dev_recall_at_10"] == 1., 7); checks += 1
            fails(lambda: run(args), 4); checks += 1
            calls.clear(); modes["fusion"] = False; args = make_args("fusion_rejected")
            with contextlib.redirect_stdout(io.StringIO()): run(args)
            require([c[0] for c in calls] == ["dev"] and export.call_count == 1, 7); checks += 1
            calls.clear(); modes.update(cohort=False, fusion=True); write_prior(); args = make_args("prior_rejected")
            with contextlib.redirect_stdout(io.StringIO()): run(args)
            require(calls[0][1].query_full_scores is None and calls[0][1].incumbent_run == prior_dir
                and read_json(args.run_dir / "pm_receipt.json")["incumbent"]["incumbent_dev_recall_at_10"] == .711, 7); checks += 1
            calls.clear(); modes.update(cohort=True, large=False); write_prior(); args = make_args("large_rejected")
            with contextlib.redirect_stdout(io.StringIO()): run(args)
            require(not calls and read_json(args.run_dir / "pm_receipt.json")["new_grid_executed"] is False, 7); checks += 1
            modes["large"] = True
            missing_cohort = make_args("cohort_missing"); missing_cohort.dual_dir = None
            fails(lambda: run(missing_cohort), 2); checks += 1  # supplied cohort != prior cohort
            for change in ({"recipe_sha256": signature("x")}, {"fusion_accepted": False}, {"eligible_sources": ["dual"]},
                    {"new_grid_executed": False}, {"cohort": {**cohort_report, "query_full": {"accepted": True, "r": 9}}}):
                write_prior(**change); fails(lambda: run(make_args("prior_mutated")), 7); checks += 1
            # Tampered prior seal or dev_receipt: frozen cohort validator rejects, in EVERY Large branch.
            for kwargs in ({"recipe_mutation": lambda r: r.__setitem__("fingerprint", signature("x"))},
                    {"recipe_mutation": lambda r: r["weights"].__setitem__("query_full", 4.)},
                    {"receipt_mutation": lambda r: r.__setitem__("queries", 3)}):
                for large_mode in (True, False):
                    modes["large"] = large_mode; write_prior(**kwargs)
                    fails(lambda: run(make_args("prior_tampered")), 7); checks += 1
            modes["large"] = False; write_prior()  # Large-rejected path: no later fusion check could catch it
            with patch.object(prior, "preflight", return_value={**baseline, "eight_recipe_fingerprint": signature("other")}):
                fails(lambda: run(make_args("eight_mismatch")), 7); checks += 1
            modes["large"] = True
            with patch(__name__ + ".binding", return_value=({**local_policy, "query_selection_sha256": signature("x")}, bound)):
                fails(lambda: run(make_args("query_selection_mismatch")), 7); checks += 1
            no_large = make_args("no_large"); no_large.large_dir = None
            fails(lambda: run(no_large), 2); checks += 1
            fails(lambda: run(argparse.Namespace(data_dir=root / "data", large_dir=ldir, dual_dir=ddir, query_full_dir=qdir,
                run_dir=root / "outside")), 4); checks += 1
        # Real large_completed on the metadata-only rejected collection, through run(): receipt only, no grid/test.
        modes.update(cohort=True); write_prior()
        with patch(__name__ + ".ROOT", root), patch(__name__ + ".binding", return_value=(local_policy, bound)), \
             patch.multiple(cohort, BASELINE=.5, NDEV=2), \
             patch.object(cohort_runner, "completed_source", side_effect=lambda n, d: (cohort_report[n], {})), \
             patch.object(large, "large_parity", return_value=({"fresh_query_frozen_product_metrics": selection["history"][0]}, "x")), \
             patch.object(prior, "preflight", return_value=baseline), \
             patch(__name__ + ".execute_large", side_effect=lambda argv: calls.append(argv)) as never:
            calls.clear(); args = make_args("large_rejected_metadata_only")
            with contextlib.redirect_stdout(io.StringIO()): run(args)
            receipt = read_json(args.run_dir / "pm_receipt.json")
            require(not calls and not never.called and receipt["new_grid_executed"] is False and receipt["test_exported"] is False
                and receipt["large"]["accepted"] is False and "best_dev.npy" not in receipt["large"]["files_sha256"]
                and receipt["incumbent"]["recipe_sha256"] == digest(prior_dir / "recipe.json")
                and sorted(p.name for p in args.run_dir.iterdir()) == ["pm_receipt.json"], 7); checks += 1
        # The real argv the frozen consumer parser receives (no execution).
        argv = large_argv("dev", root / "gpu_runs/x", root / "data", {"query_full": qdir}, prior_dir, ldir)
        ns = large.parser_for().parse_args(argv)
        require(ns.command == "dev" and ns.incumbent_run == prior_dir and ns.large_parity == ldir / "epoch0_comparison.json"
            and ns.query_full_selection == qdir / "selection.json" and ns.dual_scores is None, 7); checks += 1
    emit(self_test_passed=1, checks=checks, real_grid_executed=0, real_test_executed=0)


def main(argv=None):
    parser = large.eight.seven.mf.ge.NumericParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True, parser_class=large.eight.seven.mf.ge.NumericParser)
    default_data = Path(os.environ.get("PROJECT_DATA", ROOT.parent / "project_release/project_release"))
    p = sub.add_parser("run"); p.add_argument("--data-dir", type=Path, default=default_data)
    p.add_argument("--large-dir", type=Path); p.add_argument("--dual-dir", type=Path); p.add_argument("--query-full-dir", type=Path)
    p.add_argument("--run-dir", type=Path, default=ROOT / DEFAULT_RUN)
    sub.add_parser("self-test")
    try:
        args = parser.parse_args(argv)
        for name, value in vars(args).items():
            if isinstance(value, Path): setattr(args, name, value.expanduser().resolve())
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=4):
            if args.command == "self-test": self_test()
            else: run(args)
        return 0
    except KeyboardInterrupt: emit(interrupted=1); return 130
    except Exception as error:
        code = getattr(error, "code", 1); emit(error_code=code, stage=STAGE); return code


if __name__ == "__main__": sys.exit(main())
