"""PM CPU controller for the frozen continuation consumer gpu_dual_continue_fusion.py (plan 6025d27a).

    python -B run_dual_continue_fusion.py run [--run-dir gpu_runs/continue_e5_kaggle_v1]
    python -B run_dual_continue_fusion.py self-test

Fixed default inputs (each overridable only by an explicit flag):
  cohort  gpu_runs/parallel_e5_kaggle_v1          Large decision  gpu_runs/large_e5_kaggle_v1
  parent  output/kaggle_20261123/collected/e5_dual  query  output/kaggle_20261123/query_completed/e5_query_full
  Large   output/kaggle_20261123/collected/e5_large_query
  CONT    output/kaggle_20261123/collected/e5_dual_continue
The completed Large PM decision is mandatory in every branch, and its incumbent must re-derive from the cohort.
The continuation collection is re-validated LOCALLY with the frozen collector's own launch-binding,
producer_complete and export checks plus every file hash; the accepted flag alone is never trusted.
Negative (completed, no own-epoch0 gain): PM ineligibility receipt only; consumer, grid and test are NOT called.
Accepted: the Main parent best_encoder.pt and best_products.npy must be present and match the parent manifest
(the initial f98 collection did not fetch them; missing -> error 3, never bypassed). Then ONE frozen-consumer
4-trial dev, and test + 19858x10 CSV only after a strict incumbent gain. No network, wait, model, job or submission;
the CSV is for manual PM review. Stages: 1 binding, 2 Large decision, 3 continuation, 4 parent files, 5 dev,
6 test, 7 CSV. Numeric stdout only.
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
import gpu_dual_continue_fusion as consumer
import collect_kaggle_dual_continue_result as collector
import run_large_dense_fusion as large_runner
from gpu_experiment import atomic_json, digest, emit, read_json, require, signature

prior = large_runner.prior
ROOT = Path(__file__).resolve().parent
PINS = {"gpu_dual_continue_fusion.py": "b6088c3e8d408d9df607cff2c42fc390c6623a85e86e8cebd120a164feaf6e45",
    "GPU_DUAL_CONTINUE_FUSION_PLAN.json": "6025d27a912dd4c848b002a4950cdb708f948a2d07b1c8cf176f9395fa3e1780",
    "collect_kaggle_dual_continue_result.py": "74f92815104f48088387fae48bac0f99b704aaf627c851b974a9d91136f4c698",
    "run_large_dense_fusion.py": "fe32c6ba0155711d9a805accc9e6a67855134882da2a5f53274ed55c73bcdd23",
    "output/kaggle_20261123/dual_continue_launch_binding.json": "1b11c430961f3761a4f856731583e5451e6ebbcd04ccae00c270b3d0d3250ae5"}
BINDING = "output/kaggle_20261123/dual_continue_launch_binding.json"
DEFAULTS = {"incumbent_run": "gpu_runs/parallel_e5_kaggle_v1", "large_fusion_run": "gpu_runs/large_e5_kaggle_v1",
    "parent_run": "output/kaggle_20261123/collected/e5_dual", "query_full_dir": "output/kaggle_20261123/query_completed/e5_query_full",
    "large_dir": "output/kaggle_20261123/collected/e5_large_query",
    "continue_run": "output/kaggle_20261123/collected/e5_dual_continue", "run_dir": "gpu_runs/continue_e5_kaggle_v1"}
PARENT_EXTRA = ("best_encoder.pt", "best_products.npy")  # not fetched by the initial f98 main collection
STAGE = 0


def binding():
    require(all((ROOT / n).is_file() and digest(ROOT / n) == v for n, v in PINS.items()), 7)
    return {"pins": dict(PINS), **consumer.binding()}


def large_decision(args):
    """Mandatory completed Large PM decision, re-bound to the cohort incumbent (metadata and hashes only)."""
    r = consumer.runner(); policy, bound = r.binding()
    path = args.large_fusion_run / "pm_receipt.json"; require(path.is_file(), 3)
    before = digest(path); pm = read_json(path)
    require(type(pm["fusion_accepted"]) is bool and type(pm["new_grid_executed"]) is bool
        and pm["test_exported"] is pm["fusion_accepted"] and (pm["new_grid_executed"] or pm["fusion_accepted"] is False)
        and all(pm[k] is False for k in ("audit_used", "test_tuning", "public_tuning", "network_used", "submitted", "kaggle_measured"))
        and all(pm[k] == v for k, v in bound.items()), 7)
    prior_run, prior_recipe, held, _, observed = r.incumbent(policy, {"dual": args.parent_run, "query_full": args.query_full_dir})
    require(args.incumbent_run == prior_run and pm["incumbent"] == held, 7)
    observed[str(path)] = before
    return {"large_pm_sha256": before, "large_accepted": pm["fusion_accepted"], "large_grid_executed": pm["new_grid_executed"],
        "cohort_recipe_sha256": held["recipe_sha256"], "cohort_accepted": held["cohort_accepted"],
        "incumbent_dev_recall_at_10": pm.get("dev_recall_at_10") if pm["fusion_accepted"] else held["incumbent_dev_recall_at_10"]}, observed


def continuation_collected(directory, parent_run):
    """Trusted local re-validation of the frozen collector's output; never the accepted flag alone."""
    launch, launch_sha = collector.launch_receipt(ROOT / BINDING)
    require(launch_sha == PINS[BINDING], 7)
    selection_path, manifest_path = directory / "selection.json", directory / "checkpoint_manifest.json"
    require(selection_path.is_file() and manifest_path.is_file(), 3)
    selection, manifest = read_json(selection_path), read_json(manifest_path)
    require(type(selection.get("accepted")) is bool, 7)
    extra = collector.pins()
    name = "collection_with_consumer_files_receipt.json" if selection["accepted"] else "collection_receipt.json"
    require((directory / name).is_file(), 3)  # accepted needs the consumer-files collection
    proof = read_json(directory / name)
    required = [*collector.BOOTSTRAP, *collector.METADATA] + ([*collector.ACCEPTED, *extra] if selection["accepted"] else [])
    require(proof["kernel"] == f"{collector.KERNEL}/{launch['kernel_version']}" and proof["launch_receipt_sha256"] == launch_sha
        and proof["source_sha256"] == PINS["collect_kaggle_dual_continue_result.py"] and proof["remote_status"] == "COMPLETE"
        and proof["accepted"] is selection["accepted"] and proof["continuation_grid_eligible"] is selection["accepted"]
        and set(proof["files"]) == set(required) and proof["checkpoint_manifest_sha256"] == digest(manifest_path)
        and proof["consumer_files_collected"] == (sorted(extra) if selection["accepted"] else [])
        and proof["weights_downloaded"] is selection["accepted"], 7)
    files = manifest["files"]
    for item in required:
        record = proof["files"][item]
        large_runner.cohort_runner.verify_file(directory / item, record)
        if item != "checkpoint_manifest.json": require(files[item] == record, 7)
    docs = {n: read_json(directory / n) for n in collector.METADATA}
    local_plan = json.loads((ROOT / collector.PLAN[0]).read_text(encoding="utf-8"))
    chosen = collector.producer_complete(selection, manifest, docs, launch, local_plan)
    sources = {n: directory / n for n in required}
    export = collector.export_proof(sources, selection, launch) if selection["accepted"] else None
    require(export == proof["selected_scoring_config_fingerprint"], 7)
    parent = selection["identity"]["parent"]  # EXACT original Main lineage
    require(parent["selection_sha256"] == digest(parent_run / "selection.json") == launch["parent_selection_sha256"]
        and parent["manifest_sha256"] == digest(parent_run / "checkpoint_manifest.json") == launch["parent_manifest_sha256"], 7)
    observed = {str(directory / n): proof["files"][n]["sha256"] for n in required}
    observed[str(directory / name)] = digest(directory / name)
    return {"accepted": selection["accepted"], "selected_epoch": chosen, "checkpoint_sha256": selection["checkpoint_sha256"],
        "collection_receipt_sha256": digest(directory / name), "launch_binding_sha256": launch_sha,
        "kernel": proof["kernel"], "parent": parent, "scoring_config_fingerprint": export}, observed


def parent_files(parent_run):
    """The consumer byte-checks these; report exactly which are absent instead of bypassing."""
    files = read_json(parent_run / "checkpoint_manifest.json")["files"]
    missing = [n for n in PARENT_EXTRA if not (parent_run / n).is_file()]
    if missing:
        emit(parent_files_missing=len(missing), missing_best_encoder=int("best_encoder.pt" in missing),
            missing_best_products=int("best_products.npy" in missing))
        require(False, 3)
    observed = {}
    for name in PARENT_EXTRA:
        large_runner.cohort_runner.verify_file(parent_run / name, files[name]); observed[str(parent_run / name)] = files[name]["sha256"]
    return observed


def consumer_argv(split, args):
    out = prior.baseline_argv(split, args.run_dir, args.data_dir)
    for flag in ("incumbent_run", "large_fusion_run", "large_dir", "parent_run", "query_full_dir", "continue_run"):
        out += ["--" + flag.replace("_", "-"), str(getattr(args, flag))]
    return out + [split]


def execute_consumer(argv):
    with contextlib.redirect_stdout(io.StringIO()): code = consumer.main(argv)
    require(code == 0, code)


def validate_fusion(recipe, decided):
    consumer.validate_recipe(recipe)
    held = recipe["provenance"]["incumbent"]
    require(len(recipe["trials"]) == 4 and recipe["grid"] == [0., 1., 2., 4.] and recipe["plan_sha256"] == consumer.PLAN_SHA
        and held["decision"]["large_pm_sha256"] == decided["large_pm_sha256"]
        and held["decision"]["large_accepted"] is decided["large_accepted"]
        and held["decision"]["cohort_recipe_sha256"] == decided["cohort_recipe_sha256"]
        and (held["mode"] == "large") is decided["large_accepted"]
        and recipe["accepted"] is (recipe["dev_recall_at_10"] > recipe["incumbent_dev_recall_at_10"]), 7)


def validate_export(args, recipe):
    proof = read_json(args.run_dir / "prediction_receipt.json")
    csv_sha = digest(args.run_dir / consumer.OFFICIAL)
    require(proof["recipe_fingerprint"] == recipe["fingerprint"] and proof["weights"] == recipe["weights"]
        and proof["provenance"] == recipe["provenance"] and proof["plan_sha256"] == consumer.PLAN_SHA
        and all(proof[k] is False for k in ("gold_used", "audit_used", "test_tuning", "public_tuning", "kaggle_claim"))
        and proof["rows"] == 19858 and proof["items_per_row"] == 10
        and csv_sha == digest(args.run_dir / "predictions.csv") == proof["csv_sha256"]
        and proof["csv_files"] == {"predictions.csv": csv_sha, consumer.OFFICIAL: csv_sha}, 7)
    ns = consumer.parser_for().parse_args(prior.baseline_argv("test", args.run_dir, args.data_dir) + ["test"])
    with contextlib.redirect_stdout(io.StringIO()):
        common, catalog, _, rows, _ = consumer.eight.seven.mf.ge.common_data(ns, test=True)
        require(len(rows) == 19858 and len(catalog) == 50000, 7)
        consumer.eight.seven.validate_csv(args.run_dir / consumer.OFFICIAL, catalog, rows)
    del common, catalog, rows; gc.collect()
    return {"csv_sha256": csv_sha, "rows": 19858, "items_per_row": 10,
        "prediction_receipt_sha256": digest(args.run_dir / "prediction_receipt.json")}


def run(args):
    global STAGE
    require(not args.run_dir.exists() and args.run_dir.is_relative_to(ROOT / "gpu_runs"), 4)
    inputs = [getattr(args, n) for n in DEFAULTS if n != "run_dir"] + [args.data_dir]
    for source in inputs:
        require(args.run_dir != source and source not in args.run_dir.parents and args.run_dir not in source.parents, 2)
    STAGE = 1; bound = binding()
    STAGE = 2; decided, observed = large_decision(args)
    STAGE = 3; cont, files = continuation_collected(args.continue_run, args.parent_run); observed.update(files)
    proof = {"version": 1, **bound, "decision": decided, "continuation": cont, "audit_used": False, "test_tuning": False,
        "public_tuning": False, "network_used": False, "submitted": False, "kaggle_measured": False,
        "consumer_called": False, "new_grid_executed": False, "test_exported": False, "fusion_accepted": False}
    if not cont["accepted"]:  # completed negative continuation: receipt only
        args.run_dir.mkdir(parents=True)
        require(all(digest(Path(p)) == v for p, v in observed.items()), 7)
        prior.publish_receipt(args.run_dir / "pm_receipt.json", {**proof, "continuation_eligible": False})
        emit(continuation_eligible=0, consumer_called=0, new_grid_executed=0, test_exported=0)
        return
    STAGE = 4; observed.update(parent_files(args.parent_run))
    STAGE = 5; execute_consumer(consumer_argv("dev", args))  # exactly once; no retries
    recipe = read_json(args.run_dir / "recipe.json"); validate_fusion(recipe, decided)
    proof.update(continuation_eligible=True, consumer_called=True, new_grid_executed=True, fusion_accepted=recipe["accepted"],
        trials=4, dev_recall_at_10=recipe["dev_recall_at_10"], incumbent_dev_recall_at_10=recipe["incumbent_dev_recall_at_10"],
        weights=recipe["weights"], continuation_weight=recipe["best"]["continuation"],
        recipe_fingerprint=recipe["fingerprint"], recipe_sha256=digest(args.run_dir / "recipe.json"))
    if recipe["accepted"]:
        STAGE = 6; execute_consumer(consumer_argv("test", args))
        STAGE = 7; proof.update(validate_export(args, recipe)); proof["test_exported"] = True
    require(all(digest(Path(p)) == v for p, v in observed.items()), 7)
    proof["source_files_unchanged"] = True
    prior.publish_receipt(args.run_dir / "pm_receipt.json", proof)
    emit(continuation_eligible=1, consumer_called=1, new_grid_executed=1, fusion_accepted=int(recipe["accepted"]),
        test_exported=int(proof["test_exported"]), dev_recall_at_10=recipe["dev_recall_at_10"])


def self_test():
    from unittest.mock import patch
    checks = 0
    def fails(fn, code):
        try: fn()
        except Exception as error: require(getattr(error, "code", None) == code, 7)
        else: require(False, 7)
    bound = binding(); require(bound["plan_sha256"] == consumer.PLAN_SHA, 7); checks += 1
    with patch.dict(PINS, {BINDING: signature("stale")}): fails(binding, 7)
    checks += 1
    with tempfile.TemporaryDirectory(prefix="continue_pm_synthetic_") as temporary:
        root = Path(temporary); (root / "output/kaggle_20261123").mkdir(parents=True)
        for name in (*collector.CHILD[:1], collector.PLAN[0], collector.CORE[0], "collect_kaggle_e5_result.py", collector.CONSUMER):
            (root / name).write_bytes((ROOT / name).read_bytes())  # real pinned bytes for collector.pins()
        # ---- fabricated Main parent (metadata only) and a REAL collector collection of a fabricated continuation
        parent_run = root / "output/kaggle_20261123/collected/e5_dual"; parent_run.mkdir(parents=True)
        (parent_run / "selection.json").write_bytes(b'{"synthetic_parent_selection": true}')
        parent_files_bytes = {"best_encoder.pt": b"synthetic-main-weights", "best_products.npy": b"synthetic-main-products"}
        atomic_json(parent_run / "checkpoint_manifest.json", {"epoch": 2, "step": 750, "files": {n: {"size": len(b),
            "sha256": collector.base.sha_bytes(b)} for n, b in parent_files_bytes.items()}})
        parent_sel, parent_man = digest(parent_run / "selection.json"), digest(parent_run / "checkpoint_manifest.json")
        wrapper = root / "staged/kaggle_dual_continue.py"; wrapper.parent.mkdir()
        wrapper.write_text(f"PARENT_CODE_SHA = {collector.CORE[1]!r}\nPARENT_SELECTION_SHA = {parent_sel!r}\n"
            f"PARENT_MANIFEST_SHA = {parent_man!r}\n# synthetic, not executed\n", encoding="utf-8")
        launch = {"version": 1, "kind": "e5_dual_continue", "signed_by": "PM", "kernel": collector.KERNEL, "kernel_version": 3,
            "child_source_sha256": collector.CHILD[1], "plan_sha256": collector.PLAN[1], "core_sha256": collector.CORE[1],
            "wrapper_path": "staged/kaggle_dual_continue.py", "wrapper_sha256": digest(wrapper), "parent_kernel": collector.PARENT_KERNEL,
            "parent_version": 3, "parent_selection_sha256": parent_sel, "parent_manifest_sha256": parent_man, "created_unix": 1795371000.}
        (root / BINDING).write_bytes(collector.encoded(launch))
        parent = {"source_sha256": collector.CORE[1], "plan_sha256": collector.PARENT_PLAN_SHA, "selection_sha256": parent_sel,
            "manifest_sha256": parent_man, "checkpoint_sha256": signature("pc"), "products_sha256": signature("pp"),
            "dev_sha256": signature("pd"), "identity_sha256": signature("pi"), "parity_sha256": signature("pq"),
            "selected_epoch": 1, "input_fingerprint": collector.INPUT_FINGERPRINT}
        identity = {"version": 1, "kind": "e5_dual_continue_gradcache", "code_sha256": collector.CHILD[1],
            "plan_sha256": collector.PLAN[1], "core_sha256": collector.CORE[1], "parent": parent,
            "public_config_sha256": signature("config"), "input_fingerprint": collector.INPUT_FINGERPRINT,
            "input_manifest_sha256": collector.INPUT_MANIFEST_SHA, "training": collector.TRAINING, "pins": {}}
        local_plan = json.loads((ROOT / collector.PLAN[0]).read_text(encoding="utf-8"))
        metric = lambda r: {"full_r1": .3, "full_r10": .6, "full_r200": .95, "pool_r10": r}
        def continuation_blobs(accepted):
            import numpy as np
            history = [metric(.6), metric(.65), metric(.64)] if accepted else [metric(.6), metric(.6), metric(.59)]
            chosen = max(range(3), key=lambda i: history[i]["pool_r10"])
            weights = f"synthetic-continuation-weights-{chosen}".encode(); checkpoint = collector.base.sha_bytes(weights)
            payloads = {"identity.json": collector.encoded(identity), "plan.json": collector.encoded(local_plan),
                "parent_receipt.json": collector.encoded(parent), "environment.json": collector.encoded({"gpus": ["Tesla T4", "Tesla T4"]}),
                "progress.json": collector.encoded({"epoch": 2, "cursor": 16000, "attempted": 500, "applied": 499, "skipped": 1,
                    "phase": "done", "elapsed": 1.}),
                "budget_estimate.json": collector.encoded({"accepted": True}), "best_encoder.pt": weights,
                "best_products.npy": b"synthetic-products", "best_dev.npy": b"synthetic-dev", "warm_fit.npy": b"synthetic-fit",
                "negative_pool.npz": b"synthetic-negatives", "last.pt": b"synthetic-last-never-collected"}
            payloads["warmstart_comparison.json"] = collector.encoded({"version": 1, "accepted": True, "parent": parent,
                "identity_fingerprint": signature(identity), "saved_parent_metrics": metric(.6),
                "fresh_query_parent_product_metrics": metric(.6), "fresh_metrics": history[0]})
            payloads["negative_pool.json"] = collector.encoded({"identity": signature(identity), "products_sha256": parent["products_sha256"],
                "file": {"size": len(payloads["negative_pool.npz"]), "sha256": collector.base.sha_bytes(payloads["negative_pool.npz"])},
                "fit": {"size": len(payloads["warm_fit.npy"]), "sha256": collector.base.sha_bytes(payloads["warm_fit.npy"])}})
            payloads["benchmark.json"] = collector.encoded({"identity": signature(identity), "discarded": True, "seconds": [1., 1., 1.],
                "pristine_parameter_hash": signature("p"), "restored_parameter_hash": signature("p")})
            selection = {"selected_epoch": chosen, "checkpoint_sha256": checkpoint, "accepted": accepted, "history": history,
                "best": {"epoch": chosen, **history[chosen], "checkpoint_sha256": checkpoint}, "identity": identity,
                "selection_biased_dev": True, "audit_used": False, "fixed_schedule_updates": 500,
                "warmstart_parity_sha256": collector.base.sha_bytes(payloads["warmstart_comparison.json"])}
            payloads["selection.json"] = collector.encoded(selection)
            if accepted:
                cfg = {"kind": "e5_dual_continue_gradcache", "code_sha256": collector.CHILD[1], "plan_sha256": collector.PLAN[1],
                    "core_sha256": collector.CORE[1], "parent": parent, "selected_epoch": chosen, "selected_checkpoint_sha256": checkpoint,
                    "selection_receipt_sha256": collector.base.sha_bytes(payloads["selection.json"]),
                    "warmstart_parity_sha256": selection["warmstart_parity_sha256"],
                    "training_config_sha256": signature(collector.TRAINING), "input_fingerprint": collector.INPUT_FINGERPRINT}
                for split in ("dev", "test"):
                    buffer = io.BytesIO()
                    np.savez(buffer, scoring_config_json=np.array(json.dumps(cfg, sort_keys=True)), checkpoint_sha256=np.array(checkpoint),
                        model_sha256=np.array(checkpoint), data_hashes_json=np.array("{}"))
                    payloads[f"{split}_pool_scores.npz"] = buffer.getvalue()
                    payloads[f"{split}_export.json"] = collector.encoded({"file": {"size": len(buffer.getvalue()),
                        "sha256": collector.base.sha_bytes(buffer.getvalue())}, "checkpoint_sha256": checkpoint,
                        "scoring_config": cfg, "test_labels_used": False})
            manifest = {"files": {n: {"size": len(b), "sha256": collector.base.sha_bytes(b)} for n, b in payloads.items()},
                "step": 499, "epoch": 2}
            payloads["checkpoint_manifest.json"] = collector.encoded(manifest)
            return {collector.PREFIX + "/" + n: b for n, b in payloads.items()}
        class Fake:
            def __init__(self, blobs): self.blobs = blobs
            def status(self, reference): return "COMPLETE"
            def list_outputs(self, reference): return {n: n for n in self.blobs}
            def download(self, item, destination): destination.write_bytes(self.blobs[item])
        pins_here = {**PINS, BINDING: digest(root / BINDING)}
        with patch(__name__ + ".ROOT", root), patch.object(collector, "ROOT", root), patch.object(collector.base, "ROOT", root), \
             patch.dict(PINS, pins_here):
            cont_ok = root / "output/kaggle_20261123/collected/cont_accepted"; cont_neg = root / "output/kaggle_20261123/collected/cont_rejected"
            collector.collect(root / BINDING, cont_ok, consumer_files=True, backend=Fake(continuation_blobs(True)))
            collector.collect(root / BINDING, cont_neg, consumer_files=True, backend=Fake(continuation_blobs(False)))  # opportunistic flag
            report, observed = continuation_collected(cont_ok, parent_run)
            require(report["accepted"] is True and report["kernel"] == collector.KERNEL + "/3"
                and report["parent"]["selection_sha256"] == parent_sel and report["scoring_config_fingerprint"] is not None, 7); checks += 1
            negative, _ = continuation_collected(cont_neg, parent_run)
            require(negative["accepted"] is False and negative["scoring_config_fingerprint"] is None, 7); checks += 1
            # Accepted flag alone is insufficient: every trusted check still runs.
            def mutated(folder, name, change, code=7):
                saved = (folder / name).read_bytes(); body = json.loads(saved); change(body)
                (folder / name).write_bytes(collector.encoded(body))
                try: fails(lambda: continuation_collected(folder, parent_run), code)
                finally: (folder / name).write_bytes(saved)
            # Flipped flag: no consumer-files collection exists for it (3); edited history: hash/receipt mismatch (7).
            for change, code in ((lambda s: s.__setitem__("accepted", True), 3), (lambda s: s["history"][1].__setitem__("pool_r10", .7), 7)):
                mutated(cont_neg, "selection.json", change, code); checks += 1
            for change in (lambda p: p.__setitem__("launch_receipt_sha256", signature("x")), lambda p: p.__setitem__("kernel", collector.KERNEL + "/2"),
                    lambda p: p.__setitem__("accepted", True), lambda p: p.__setitem__("continuation_grid_eligible", True),
                    lambda p: p.__setitem__("source_sha256", signature("x"))):
                mutated(cont_neg, "collection_receipt.json", change); checks += 1
            (cont_ok / "collection_with_consumer_files_receipt.json").rename(cont_ok / "hidden.json")
            fails(lambda: continuation_collected(cont_ok, parent_run), 3); checks += 1  # accepted needs the consumer-files collection
            (cont_ok / "hidden.json").rename(cont_ok / "collection_with_consumer_files_receipt.json")
            saved = (cont_ok / "best_dev.npy").read_bytes(); (cont_ok / "best_dev.npy").write_bytes(b"tampered")
            fails(lambda: continuation_collected(cont_ok, parent_run), 7); checks += 1
            (cont_ok / "best_dev.npy").write_bytes(saved)
            other_parent = root / "other_parent"; other_parent.mkdir()
            for n in ("selection.json", "checkpoint_manifest.json"): (other_parent / n).write_bytes(b"{}")
            fails(lambda: continuation_collected(cont_ok, other_parent), 7); checks += 1  # exact Main lineage
            for keep in ("selection.json", "checkpoint_manifest.json"):  # each half of the lineage alone
                for n in ("selection.json", "checkpoint_manifest.json"):
                    (other_parent / n).write_bytes((parent_run / n).read_bytes() if n == keep else b'{"other": true}')
                fails(lambda: continuation_collected(cont_ok, other_parent), 7); checks += 1
            # Forged collection: manifest AND collection receipt consistently re-signed around an incomplete run.
            # Only the trusted producer_complete contract can reject it.
            saved_files = {n: (cont_neg / n).read_bytes() for n in ("progress.json", "checkpoint_manifest.json", "collection_receipt.json")}
            progress = json.loads(saved_files["progress.json"]); progress.update(attempted=499, applied=498, skipped=1)
            (cont_neg / "progress.json").write_bytes(collector.encoded(progress))
            manifest = json.loads(saved_files["checkpoint_manifest.json"]); manifest["step"] = 498
            manifest["files"]["progress.json"] = collector.base.file_record(cont_neg / "progress.json")
            (cont_neg / "checkpoint_manifest.json").write_bytes(collector.encoded(manifest))
            forged = json.loads(saved_files["collection_receipt.json"])
            forged["files"].update({n: collector.base.file_record(cont_neg / n) for n in ("progress.json", "checkpoint_manifest.json")})
            forged["checkpoint_manifest_sha256"] = digest(cont_neg / "checkpoint_manifest.json")
            (cont_neg / "collection_receipt.json").write_bytes(collector.encoded(forged))
            fails(lambda: continuation_collected(cont_neg, parent_run), 4); checks += 1
            for n, b in saved_files.items(): (cont_neg / n).write_bytes(b)
            continuation_collected(cont_neg, parent_run); checks += 1  # restored bytes valid again
            with patch.dict(PINS, {BINDING: signature("other-binding")}):
                fails(lambda: continuation_collected(cont_ok, parent_run), 7); checks += 1
            # ---- parent extra files: exact 2 missing are reported, never bypassed
            fails(lambda: parent_files(parent_run), 3); checks += 1
            for n, b in parent_files_bytes.items(): (parent_run / n).write_bytes(b)
            require(len(parent_files(parent_run)) == 2, 7); checks += 1
            (parent_run / "best_products.npy").write_bytes(b"tampered"); fails(lambda: parent_files(parent_run), 7); checks += 1
            (parent_run / "best_products.npy").unlink(); fails(lambda: parent_files(parent_run), 3); checks += 1
            # ---- run(): negative branch writes the ineligibility receipt without consumer/grid/test
            decided = {"large_pm_sha256": signature("lpm"), "large_accepted": False, "large_grid_executed": False,
                "cohort_recipe_sha256": signature("cr"), "cohort_accepted": True, "incumbent_dev_recall_at_10": .72}
            calls = []
            def make_args(name, cont, **extra):
                values = {n: root / v for n, v in DEFAULTS.items()}
                values.update(parent_run=parent_run, continue_run=cont, run_dir=root / "gpu_runs" / name, data_dir=root / "data")
                values.update(extra)
                return argparse.Namespace(**values)
            def fake_execute(argv):
                ns = consumer.parser_for().parse_args(argv); calls.append((argv[-1], ns)); ns.run_dir.mkdir(parents=True, exist_ok=True)
                require(ns.continue_run == cont_ok and ns.parent_run == parent_run and ns.dual_scores is None and ns.large_scores is None, 7)
                if argv[-1] == "dev":
                    trials = [{"continuation": w, "dev_recall_at_10": .72} for w in (0., 1., 2., 4.)]
                    if modes["fusion"]: trials[1]["dev_recall_at_10"] = .73
                    best = max(trials, key=lambda t: t["dev_recall_at_10"])
                    atomic_json(ns.run_dir / "recipe.json", {"fingerprint": signature("cf"), "trials": trials, "best": best,
                        "grid": [0., 1., 2., 4.], "plan_sha256": consumer.PLAN_SHA, "accepted": modes["fusion"],
                        "dev_recall_at_10": best["dev_recall_at_10"], "incumbent_dev_recall_at_10": .72, "weights": {"continuation": best["continuation"]},
                        "provenance": {"incumbent": {"mode": "cohort", "decision": decided}}})
            modes = {"fusion": True}
            with patch(__name__ + ".binding", return_value=bound), patch(__name__ + ".large_decision", return_value=(decided, {})), \
                 patch(__name__ + ".execute_consumer", side_effect=fake_execute), \
                 patch.object(consumer, "validate_recipe"), \
                 patch(__name__ + ".validate_export", return_value={"rows": 19858, "items_per_row": 10}) as export:
                args = make_args("negative", cont_neg)
                with contextlib.redirect_stdout(io.StringIO()): run(args)
                receipt = read_json(args.run_dir / "pm_receipt.json")
                require(not calls and not export.called and receipt["continuation_eligible"] is False and receipt["consumer_called"] is False
                    and receipt["new_grid_executed"] is False and receipt["test_exported"] is False
                    and sorted(p.name for p in args.run_dir.iterdir()) == ["pm_receipt.json"], 7); checks += 1
                # Accepted continuation, parent weights/products missing: error 3 before the consumer.
                for n in PARENT_EXTRA: (parent_run / n).unlink(missing_ok=True)
                fails(lambda: run(make_args("missing_parent", cont_ok)), 3)
                require(not calls and not (root / "gpu_runs/missing_parent").exists(), 7); checks += 1
                for n, b in parent_files_bytes.items(): (parent_run / n).write_bytes(b)
                args = make_args("accepted", cont_ok)
                with contextlib.redirect_stdout(io.StringIO()): run(args)
                receipt = read_json(args.run_dir / "pm_receipt.json")
                require([c[0] for c in calls] == ["dev", "test"] and export.call_count == 1 and receipt["test_exported"] is True
                    and receipt["consumer_called"] is True and receipt["fusion_accepted"] is True, 7); checks += 1
                fails(lambda: run(args), 4); checks += 1
                calls.clear(); modes["fusion"] = False; args = make_args("fusion_rejected", cont_ok)
                with contextlib.redirect_stdout(io.StringIO()): run(args)
                require([c[0] for c in calls] == ["dev"] and export.call_count == 1
                    and read_json(args.run_dir / "pm_receipt.json")["test_exported"] is False, 7); checks += 1
                decided_mismatch = {**decided, "large_accepted": True}
                with patch(__name__ + ".large_decision", return_value=(decided_mismatch, {})):
                    fails(lambda: run(make_args("mode_mismatch", cont_ok)), 7); checks += 1  # incumbent mode must follow the Large decision
                fails(lambda: run(make_args("outside", cont_ok, run_dir=root / "outside")), 4); checks += 1
            # ---- Large decision is mandatory (no pm_receipt -> error 3)
            fails(lambda: large_decision(make_args("x", cont_ok)), 3); checks += 1
        argv = consumer_argv("dev", argparse.Namespace(**{n: ROOT / v for n, v in DEFAULTS.items()}, data_dir=ROOT / "data"))
        ns = consumer.parser_for().parse_args(argv)
        require(ns.command == "dev" and ns.continue_run == ROOT / DEFAULTS["continue_run"]
            and ns.query_full_dir == ROOT / DEFAULTS["query_full_dir"] and ns.dual_scores is None, 7); checks += 1
    emit(self_test_passed=1, checks=checks, real_grid_executed=0, real_test_executed=0, network_executed=0)


def main(argv=None):
    parser = consumer.eight.seven.mf.ge.NumericParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True, parser_class=consumer.eight.seven.mf.ge.NumericParser)
    p = sub.add_parser("run")
    p.add_argument("--data-dir", type=Path, default=Path(os.environ.get("PROJECT_DATA", ROOT.parent / "project_release/project_release")))
    for name, value in DEFAULTS.items(): p.add_argument("--" + name.replace("_", "-"), type=Path, default=ROOT / value)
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
