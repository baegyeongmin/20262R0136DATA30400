"""PM CPU controller for a completed, explicitly supplied dense-model cohort.

    python -B run_parallel_dense_fusion.py preflight [--receipt NEW_JSON]
    python -B run_parallel_dense_fusion.py run --dual-dir D --query-full-dir Q --run-dir gpu_runs/NEW
    python -B run_parallel_dense_fusion.py self-test

At least one completed source directory is required by run. Each needs a final
selection.json + checkpoint_manifest.json + epoch0_comparison.json. Accepted
sources additionally need dev_pool_scores.npz and test_pool_scores.npz, all
matching final manifest SHA/size. Missing/incomplete accepted sources are ERRORS,
never omitted. Rejected completed sources are omitted as entire flag triples.
The PM chooses the cohort; this controller never polls or downloads artifacts.

Reuses unchanged run_kaggle_dual_fusion.preflight/baseline_argv. Runs the frozen
parallel module's single predeclared grid once (4 or 16 trials), with test only
after strict >.711 acceptance. No model/GPU/jobs/network/submission/commit/cache.
Only numerical stdout; private receipts contain numerical results and hashes.
Stages:1 source binding,2 completed cohort,3 fixed8 preflight,4 dev,5 test,6 CSV.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import gc
import io
import json
import os
from pathlib import Path
import sys
import tempfile

sys.dont_write_bytecode = True
import gpu_parallel_dense_fusion as parallel
import run_kaggle_dual_fusion as prior
from gpu_experiment import atomic_json, digest, emit, read_json, require, signature

ROOT = Path(__file__).resolve().parent
PARALLEL_SHA = "42d07afcf103f9f20870e36ffbe4cfb573bf369a523feb3f08da79c261cf4d3d"
STAGE = 0
SOURCE_CODE = 0
PAYLOADS = ("selection.json", "epoch0_comparison.json", "dev_pool_scores.npz", "test_pool_scores.npz")


def module_binding():
    require(digest(ROOT / "gpu_parallel_dense_fusion.py") == PARALLEL_SHA, 7)
    return {"parallel_module_sha256": PARALLEL_SHA, **parallel.plan_binding()}


def verify_file(path, expected):
    require(path.is_file(), 3)
    require(type(expected["size"]) is int and expected["size"] >= 0
        and parallel.eight.sha_value(expected["sha256"])
        and path.stat().st_size == expected["size"] and digest(path) == expected["sha256"], 7)


def completed_source(name, directory):
    """Hash/read metadata only; score arrays and checkpoint bytes are not loaded."""
    directory = Path(directory)
    selection_path, manifest_path = directory / "selection.json", directory / "checkpoint_manifest.json"
    require(selection_path.is_file() and manifest_path.is_file(), 3)
    selection_before, manifest_before = digest(selection_path), digest(manifest_path)
    selection, manifest = read_json(selection_path), read_json(manifest_path)
    require(type(selection.get("accepted")) is bool and selection["audit_used"] is False
        and selection["selection_biased_dev"] is True
        and type(selection["fixed_schedule_updates"]) is int and selection["fixed_schedule_updates"] == 750
        and type(manifest["epoch"]) is int and manifest["epoch"] in (2, 3)
        and type(manifest["step"]) is int and manifest["step"] >= 0, 7)
    history = selection["history"]
    require(isinstance(history, list) and len(history) == manifest["epoch"] + 1
        and all(parallel.nine.valid_metrics(h) for h in history)
        and (len(history) == 4) == (history[2]["pool_r10"] > history[1]["pool_r10"]), 7)
    chosen = max(range(len(history)), key=lambda i: history[i]["pool_r10"])
    require(type(selection["selected_epoch"]) is int and selection["selected_epoch"] == chosen
        and selection["accepted"] is (history[chosen]["pool_r10"] > history[0]["pool_r10"])
        and selection["best"]["epoch"] == chosen
        and all(selection["best"][n] == history[chosen][n] for n in parallel.nine.METRIC_NAMES)
        and selection["best"]["checkpoint_sha256"] == selection["checkpoint_sha256"]
        and parallel.eight.sha_value(selection["checkpoint_sha256"]), 7)
    records = manifest["files"]
    required = PAYLOADS if selection["accepted"] else PAYLOADS[:2]
    if name == "query_full" and selection["accepted"]:
        require(parallel.eight.sha_value(selection["best"]["dev_vectors_sha256"]), 7)
        required += ("best_dev.npy",)
    verified = {}
    for filename in required:
        require(filename in records, 3)
        verify_file(directory / filename, records[filename]); verified[filename] = records[filename]["sha256"]
    require("best_encoder.pt" in records, 3)
    require(records["best_encoder.pt"]["sha256"] == selection["checkpoint_sha256"]
        and verified["epoch0_comparison.json"] == selection["epoch0_parity_sha256"]
        and selection_before == digest(selection_path) and manifest_before == digest(manifest_path), 7)
    if name == "query_full" and selection["accepted"]:
        require(verified["best_dev.npy"] == selection["best"]["dev_vectors_sha256"], 7)
    spec = parallel.SPECS[name]
    hashes = parallel.source_hashes(spec)
    identity = selection["identity"]
    require(identity["code_sha256"] == hashes[spec["engine"]]
        and identity["plan_sha256"] == hashes[spec["plan"]]
        and identity["input_fingerprint"] == spec["input_fingerprint"]
        and identity["input_manifest_sha256"] == spec["input_manifest_sha256"]
        and identity["base_weights_sha256"] == parallel.eight.e5.WEIGHTS_SHA
        and all(identity[n] == v for n, v in spec["pinned"].items())
        and selection["parity_amendment_sha256"] == hashes[spec["parity_amendment"]], 7)
    # Verify parity even for a rejected engine; it must be a completed result,
    # not an incomplete run accidentally represented as a negative candidate.
    cfg = {"epoch0_parity_sha256": selection["epoch0_parity_sha256"],
        "parity_amendment_sha256": selection["parity_amendment_sha256"]}
    parity, _ = parallel.parity_identity(name, directory / "epoch0_comparison.json",
        {"scoring_config_json": json.dumps(cfg)}, identity)
    require(history[0] == parity[spec["epoch0"]], 7)
    return {"accepted": selection["accepted"], "selected_epoch": chosen,
        "selected_pool_r10": history[chosen]["pool_r10"], "epoch0_pool_r10": history[0]["pool_r10"],
        "omission_reason": None if selection["accepted"] else "completed_selection_no_epoch_gain",
        "checkpoint_sha256": selection["checkpoint_sha256"], "files_sha256": verified,
        "checkpoint_manifest_sha256": manifest_before, "source_hashes": hashes}, {
            **{str(directory / n): verified[n] for n in required}, str(manifest_path): manifest_before}


def source_argv(split, run_dir, data_dir, eligible):
    out = prior.baseline_argv(split, run_dir, data_dir)
    for name in parallel.SOURCES:
        if name not in eligible: continue
        prefix = "--" + name.replace("_", "-")
        directory = eligible[name]
        out += [prefix + "-scores", str(directory / f"{split}_pool_scores.npz"),
            prefix + "-selection", str(directory / "selection.json"),
            prefix + "-parity", str(directory / "epoch0_comparison.json")]
    return out + [split]


def execute_parallel(argv):
    with contextlib.redirect_stdout(io.StringIO()): code = parallel.main(argv)
    require(code == 0, code)


def baseline_weights(args):
    ns = parallel.parser_for().parse_args(prior.baseline_argv("dev", args.run_dir, args.data_dir) + ["dev"])
    return read_json(ns.eight_fusion_run / "recipe.json")["weights"]


def validate_fusion(recipe, eligible, baseline, fixed, binding):
    parallel.validate_recipe(recipe)
    require(recipe["sources"] == list(eligible)
        and len(recipe["trials"]) == (16 if len(eligible) == 2 else 4)
        and recipe["grid"] == [0., 1., 2., 4.]
        and {n: recipe[n] for n in ("plan_sha256", "grid_amendment_sha256")}
        == {n: binding[n] for n in ("plan_sha256", "grid_amendment_sha256")}
        and recipe["provenance"]["eight"]["recipe_fingerprint"] == baseline["eight_recipe_fingerprint"]
        and recipe["provenance"]["eight"]["recipe_sha256"] == baseline["eight_recipe_sha256"]
        and recipe["provenance"]["eight"]["weights"] == fixed
        and {n: recipe["weights"][n] for n in parallel.TERMS} == fixed
        and recipe["accepted"] is (recipe["dev_recall_at_10"] > .711), 7)


def validate_export(args, recipe):
    proof = read_json(args.run_dir / "prediction_receipt.json")
    csv_sha = digest(args.run_dir / parallel.OFFICIAL)
    require(proof["recipe_fingerprint"] == recipe["fingerprint"] and proof["weights"] == recipe["weights"]
        and proof["provenance"] == recipe["provenance"]
        and proof["gold_used"] is False and proof["audit_used"] is False
        and proof["test_tuning"] is False and proof["public_tuning"] is False and proof["kaggle_claim"] is False
        and proof["rows"] == 19858 and proof["items_per_row"] == 10
        and proof["plan_sha256"] == recipe["plan_sha256"]
        and proof["grid_amendment_sha256"] == recipe["grid_amendment_sha256"]
        and csv_sha == digest(args.run_dir / "predictions.csv") == proof["csv_sha256"]
        and proof["csv_files"] == {"predictions.csv": csv_sha, parallel.OFFICIAL: csv_sha}, 7)
    ns = parallel.parser_for().parse_args(prior.baseline_argv("test", args.run_dir, args.data_dir) + ["test"])
    with contextlib.redirect_stdout(io.StringIO()):
        common, catalog, _, rows, _ = parallel.eight.seven.mf.ge.common_data(ns, test=True)
        require(len(rows) == 19858 and len(catalog) == 50000, 7)
        parallel.eight.seven.validate_csv(args.run_dir / parallel.OFFICIAL, catalog, rows)
    del common, catalog, rows
    gc.collect()
    return {"csv_sha256": csv_sha, "rows": 19858, "items_per_row": 10,
        "prediction_receipt_sha256": digest(args.run_dir / "prediction_receipt.json")}


def run(args):
    global STAGE, SOURCE_CODE
    require(not args.run_dir.exists() and args.run_dir.is_relative_to(ROOT / "gpu_runs"), 4)
    supplied = {n: getattr(args, n + "_dir") for n in parallel.SOURCES if getattr(args, n + "_dir") is not None}
    require(supplied, 2)
    for source in (args.data_dir, *supplied.values()):
        require(args.run_dir != source and source not in args.run_dir.parents and args.run_dir not in source.parents, 2)
    STAGE = 1; binding = module_binding()
    STAGE = 2; reports, eligible, observed = {}, {}, {}
    for name, directory in supplied.items():
        SOURCE_CODE = parallel.SOURCES.index(name) + 1
        reports[name], files = completed_source(name, directory); observed.update(files)
        if reports[name]["accepted"]: eligible[name] = directory
    SOURCE_CODE = 0; STAGE = 3
    baseline = prior.preflight(args.data_dir)
    proof = {"version": 1, "baseline_preflight": baseline, **binding, "cohort": reports,
        "eligible_sources": list(eligible), "audit_used": False, "test_tuning": False,
        "public_tuning": False, "network_used": False, "submitted": False, "kaggle_measured": False,
        "new_grid_executed": False, "test_exported": False, "fusion_accepted": False}
    if not eligible:
        args.run_dir.mkdir(parents=True)
        require(all(digest(Path(p)) == value for p, value in observed.items()), 7)
        prior.publish_receipt(args.run_dir / "pm_receipt.json", proof)
        emit(eligible_sources=0, new_grid_executed=0, test_exported=0, frozen_eight_dev_recall_at_10=.711)
        return
    fixed = baseline_weights(args)
    STAGE = 4
    execute_parallel(source_argv("dev", args.run_dir, args.data_dir, eligible))  # exactly once; no retries
    recipe = read_json(args.run_dir / "recipe.json")
    validate_fusion(recipe, eligible, baseline, fixed, binding)
    proof.update(new_grid_executed=True, fusion_accepted=recipe["accepted"], trials=len(recipe["trials"]),
        dev_recall_at_10=recipe["dev_recall_at_10"], weights=recipe["weights"],
        recipe_fingerprint=recipe["fingerprint"], recipe_sha256=digest(args.run_dir / "recipe.json"))
    if recipe["accepted"]:
        STAGE = 5
        execute_parallel(source_argv("test", args.run_dir, args.data_dir, eligible))
        STAGE = 6
        proof.update(validate_export(args, recipe)); proof["test_exported"] = True
    require(all(digest(Path(p)) == value for p, value in observed.items()), 7)
    proof["source_files_unchanged"] = True
    prior.publish_receipt(args.run_dir / "pm_receipt.json", proof)
    emit(eligible_sources=len(eligible), new_grid_executed=1, trials=len(recipe["trials"]),
        fusion_accepted=int(recipe["accepted"]), test_exported=int(proof["test_exported"]),
        dev_recall_at_10=recipe["dev_recall_at_10"])


def self_test():
    from unittest.mock import patch
    checks = 0
    binding = module_binding(); require(binding["parallel_module_sha256"] == PARALLEL_SHA, 7); checks += 1
    def fails(fn, code):
        try: fn()
        except Exception as error: require(getattr(error, "code", None) == code, 7)
        else: require(False, 7)
    # Test real completed-source validation with fabricated metadata and bytes.
    with tempfile.TemporaryDirectory(prefix="parallel_pm_synthetic_") as temporary:
        root = Path(temporary); directory = root / "dual"; directory.mkdir()
        history = [{"full_r1": .2, "full_r10": .5, "full_r200": .9, "pool_r10": r} for r in (.511, .6, .59)]
        spec = parallel.SPECS["dual"]; hashes = {n: signature(n) for n in (spec["engine"], spec["plan"], spec["parity_amendment"])}
        identity = {"code_sha256": hashes[spec["engine"]], "plan_sha256": hashes[spec["plan"]],
            "input_fingerprint": spec["input_fingerprint"], "input_manifest_sha256": spec["input_manifest_sha256"],
            "base_weights_sha256": parallel.eight.e5.WEIGHTS_SHA}
        selection = {"accepted": True, "audit_used": False, "selection_biased_dev": True,
            "fixed_schedule_updates": 750, "history": history, "selected_epoch": 1,
            "checkpoint_sha256": signature("checkpoint"), "identity": identity,
            "parity_amendment_sha256": hashes[spec["parity_amendment"]]}
        selection["best"] = {"epoch": 1, **history[1], "checkpoint_sha256": selection["checkpoint_sha256"]}
        (directory / "epoch0_comparison.json").write_bytes(b"synthetic-parity")
        selection["epoch0_parity_sha256"] = digest(directory / "epoch0_comparison.json")
        atomic_json(directory / "selection.json", selection)
        for n in PAYLOADS[2:]: (directory / n).write_bytes(b"synthetic-score-not-a-dataset")
        files = {n: {"size": (directory / n).stat().st_size, "sha256": digest(directory / n)} for n in PAYLOADS}
        files["best_encoder.pt"] = {"size": 1, "sha256": selection["checkpoint_sha256"]}
        atomic_json(directory / "checkpoint_manifest.json", {"epoch": 2, "step": 500, "files": files})
        with patch.object(parallel, "source_hashes", return_value=hashes), patch.object(parallel,
                "parity_identity", return_value=({spec["epoch0"]: history[0]}, {})):
            report, observed = completed_source("dual", directory)
            require(report["accepted"] and len(observed) == 5, 7); checks += 1
            saved = (directory / "test_pool_scores.npz").read_bytes(); (directory / "test_pool_scores.npz").unlink()
            fails(lambda: completed_source("dual", directory), 3); checks += 1
            (directory / "test_pool_scores.npz").write_bytes(saved + b"mutated")
            fails(lambda: completed_source("dual", directory), 7); checks += 1
            (directory / "test_pool_scores.npz").write_bytes(saved)
            # Actual query-full selections also bind the small selected dev-vector file.
            vector = b"synthetic-vector-file"; (directory / "best_dev.npy").write_bytes(vector)
            selection["best"]["dev_vectors_sha256"] = digest(directory / "best_dev.npy")
            def reseal_fixture():
                atomic_json(directory / "selection.json", selection)
                for filename in ("selection.json", "best_dev.npy"):
                    path = directory / filename
                    files[filename] = {"size": path.stat().st_size, "sha256": digest(path)}
                atomic_json(directory / "checkpoint_manifest.json", {"epoch": 2, "step": 500, "files": files})
            reseal_fixture()
            with patch.dict(parallel.SPECS, {"query_full": spec}):
                _, checked = completed_source("query_full", directory)
                require(str(directory / "best_dev.npy") in checked, 7); checks += 1
                (directory / "best_dev.npy").unlink()
                fails(lambda: completed_source("query_full", directory), 3); checks += 1
                (directory / "best_dev.npy").write_bytes(vector)
                selection["best"]["dev_vectors_sha256"] = signature("different-valid-vector-SHA")
                reseal_fixture()
                fails(lambda: completed_source("query_full", directory), 7); checks += 1
        baseline = {"preflight_passed": 1, "eight_recipe_fingerprint": signature("eight"), "eight_recipe_sha256": signature("eight-file")}
        fixed = {n: .1 for n in parallel.TERMS}
        args = argparse.Namespace(data_dir=root / "unused-data", dual_dir=directory, query_full_dir=None, run_dir=root / "gpu_runs/rejected-engine")
        modes = {"engine": False, "fusion": False}; calls = []
        def fake_completed(name, path):
            return {"accepted": modes["engine"], "omission_reason": None if modes["engine"] else "completed_selection_no_epoch_gain"}, {}
        def fake_execute(argv):
            ns = parallel.parser_for().parse_args(argv); found = parallel.present(ns); calls.append((argv[-1], found))
            require(found == tuple(n for n in parallel.SOURCES if getattr(args, n + "_dir") is not None), 7)
            if argv[-1] == "dev":
                args.run_dir.mkdir(parents=True)
                accepted = modes["fusion"]; best = {"dual": 1. if accepted else 0., "query_full": 0.,
                    "dev_recall_at_10": .72 if accepted else .711}
                recipe = {**binding, "sources": list(found), "grid": list(parallel.GRID),
                    "trials": [{"dual": d, "query_full": q, "dev_recall_at_10": .711} for d, q in parallel.combos(found)],
                    "weights": {**fixed, "dual": best["dual"], "query_full": 0.}, "accepted": accepted,
                    "dev_recall_at_10": best["dev_recall_at_10"], "fingerprint": signature("fabricated-recipe"),
                    "provenance": {"eight": {"recipe_fingerprint": baseline["eight_recipe_fingerprint"],
                        "recipe_sha256": baseline["eight_recipe_sha256"], "weights": fixed}}}
                atomic_json(args.run_dir / "recipe.json", recipe)
        with patch(__name__ + ".ROOT", root), patch(__name__ + ".module_binding", return_value=binding), \
                patch(__name__ + ".completed_source", side_effect=fake_completed), \
                patch.object(prior, "preflight", return_value=baseline), \
                patch(__name__ + ".baseline_weights", return_value=fixed), \
                patch(__name__ + ".execute_parallel", side_effect=fake_execute), \
                patch.object(parallel, "validate_recipe"), \
                patch(__name__ + ".validate_export", return_value={"rows": 19858, "items_per_row": 10}) as export:
            with contextlib.redirect_stdout(io.StringIO()): run(args)
            require(not calls and not export.called and read_json(args.run_dir / "pm_receipt.json")["new_grid_executed"] is False, 7); checks += 1
            modes["engine"] = True; args.run_dir = root / "gpu_runs/rejected-fusion"
            with contextlib.redirect_stdout(io.StringIO()): run(args)
            require(calls == [("dev", ("dual",))] and not export.called, 7); checks += 1
            modes["fusion"] = True; calls.clear(); args.query_full_dir = root / "query-full"
            args.run_dir = root / "gpu_runs/accepted-fusion"
            with contextlib.redirect_stdout(io.StringIO()): run(args)
            require(calls == [("dev", ("dual", "query_full")), ("test", ("dual", "query_full"))]
                and export.call_count == 1 and read_json(args.run_dir / "pm_receipt.json")["test_exported"] is True, 7); checks += 1
            fails(lambda: run(args), 4); checks += 1
            modes["fusion"] = False; calls.clear(); export.reset_mock(); args.dual_dir = None
            args.run_dir = root / "gpu_runs/query-only-rejected-fusion"
            with contextlib.redirect_stdout(io.StringIO()): run(args)
            require(calls == [("dev", ("query_full",))] and not export.called
                and read_json(args.run_dir / "pm_receipt.json")["trials"] == 4, 7); checks += 1
            args.run_dir = root / "outside-gpu-runs"
            fails(lambda: run(args), 4); checks += 1
    emit(self_test_passed=1, checks=checks, real_grid_executed=0, real_test_executed=0)


def main(argv=None):
    parser = parallel.eight.seven.mf.ge.NumericParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True, parser_class=parallel.eight.seven.mf.ge.NumericParser)
    default_data = Path(os.environ.get("PROJECT_DATA", ROOT.parent / "project_release/project_release"))
    p = sub.add_parser("preflight"); p.add_argument("--data-dir", type=Path, default=default_data); p.add_argument("--receipt", type=Path)
    p = sub.add_parser("run"); p.add_argument("--data-dir", type=Path, default=default_data)
    p.add_argument("--dual-dir", type=Path); p.add_argument("--query-full-dir", type=Path)
    p.add_argument("--run-dir", type=Path, required=True)
    sub.add_parser("self-test")
    try:
        args = parser.parse_args(argv)
        for name, value in vars(args).items():
            if isinstance(value, Path): setattr(args, name, value.expanduser().resolve())
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=4):
            if args.command == "preflight":
                module_binding(); result = prior.preflight(args.data_dir, args.receipt)
                emit(preflight_passed=1, hits_at_10=result["hits_at_10"],
                    frozen_eight_dev_recall_at_10=result["frozen_eight_dev_recall_at_10"], new_grid_executed=0)
            elif args.command == "self-test": self_test()
            else: run(args)
        return 0
    except KeyboardInterrupt: emit(interrupted=1); return 130
    except Exception as error:
        code = getattr(error, "code", 1); emit(error_code=code, stage=STAGE, source_code=SOURCE_CODE); return code


if __name__ == "__main__": sys.exit(main())
