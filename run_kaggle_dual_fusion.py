"""PM-only CPU runner; never submit to Kaggle or launch a model/job.

    python run_kaggle_dual_fusion.py preflight
    python run_kaggle_dual_fusion.py preflight --receipt NEW_JSON
    python run_kaggle_dual_fusion.py run --dual-dir DOWNLOADED --run-dir NEW

preflight verifies the retained original dev/test files against accepted eight
receipts, calls unchanged eight.inputs(dev), and computes ONLY frozen eight
Recall@10=.711. No new-source score, grid, model, download, test labels or term
cache. Required baseline paths mirror finalize_resume2.score() and the retained
DEV counterparts documented by prepare_eight_replay.py.

run explicitly authorizes nine.dev's four predeclared trials. A rejected engine
or fusion stops before test; an accepted fusion runs nine.test and validates
CSV/checksum/receipt. Source inputs remain unchanged. No network/submission.
Only numeric aggregate stdout. Optional preflight receipt and pm_receipt.json
contain numerical results, file hashes and missing-file path metadata, no rows.
Error stages:1 inventory,2 score hashes,3 frozen dev,4 dual inputs,5 fusion dev,
6 fusion test,7 final CSV. Error codes follow the frozen modules.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import io
import os
from pathlib import Path
import sys
import tempfile

sys.dont_write_bytecode = True
import gpu_nine_dual_fusion as nine
from gpu_experiment import atomic_json, digest, emit, read_json, require

ROOT = Path(__file__).resolve().parent
STAGE = 0


def baseline_argv(split, run_dir, data_dir):
    """Explicit paths; --addition-scores always denotes the OLD query LoRA."""
    args = {"data-dir": data_dir, "run-dir": run_dir,
        "pool-run": ROOT / "gpu_runs/postrank_nov20_v1",
        "words-run": ROOT / "gpu_runs/words_nov20_v1",
        "category-run": ROOT / "gpu_runs/category_nov19_v1",
        "base-fusion-run": ROOT / "gpu_runs/multi_ce200_nn_e5_pipeline_v1",
        "seven-fusion-run": ROOT / "gpu_runs/seven_nn_original_tree_v1",
        "eight-fusion-run": ROOT / "gpu_runs/eight_lora_resume2_v1",
        "selection-receipt": ROOT / "output/experiments/e5_lora_addition_dev.json",
        "ce-scores": ROOT / f"output/swc200_resume2_backup/{split}_scores.npz",
        "ltr-scores": ROOT / f"output/finalize_resume2/cpu/nn/{split}_scores.npz",
        "tree-scores": ROOT / f"output/finalize_resume2/cpu/ltr/{split}_scores.npz",
        "e5-scores": ROOT / f"output/gpu_colab/e5_{split}_pool_scores.npz",
        "addition-scores": ROOT / f"output/e5_query_lora_resume2_backup/{split}_e5_lora_pool_scores.npz"}
    return [part for name, value in args.items() for part in ("--" + name, str(value))]


def namespace(split, run_dir, data_dir):
    return nine.parser_for().parse_args(baseline_argv(split, run_dir, data_dir) + [split])


def inventory(data_dir):
    ns = namespace("dev", ROOT / "gpu_runs/unused_pm_preflight", data_dir)
    files = [data_dir / n for n in ("catalog.json", "train_gold.json", "test_queries.json")]
    files += [ROOT / n for n in ("gpu_e5_dual.py", "GPU_E5_DUAL_PLAN.json", "GPU_E5_DUAL_PARITY_AMENDMENT.json",
        "gpu_nine_dual_fusion.py", "run_kaggle_dual_fusion.py")]
    files += [ns.selection_receipt]
    for directory in (ns.base_fusion_run, ns.seven_fusion_run, ns.eight_fusion_run):
        files += [directory / n for n in ("recipe.json", "dev_receipt.json")]
    files += [ns.eight_fusion_run / "prediction_receipt.json", ns.pool_run / "pool.json",
        ns.words_run / "fit_manifest.json", ns.words_run / "selection.json",
        ns.words_run / "best.pt", ns.words_run / "products.npy", ns.words_run / "alignment.npz",
        ns.words_run / "dev_vectors.npy", ns.words_run / "test_vectors.npy",
        ns.words_run / "prediction_manifest.json", ns.category_run / "manifest.json",
        ns.category_run / "alignment.npz", ns.category_run / "classes.json"]
    files += [ns.category_run / (n + ".npy") for n in ("products", "query_dev", "query_test")]
    for split in ("dev", "test"):
        current = namespace(split, ns.run_dir, data_dir)
        files += [current.pool_run / f"pool_{split}.npz"]
        files += [getattr(current, n) for n in ("ce_scores", "ltr_scores", "tree_scores", "e5_scores", "addition_scores")]
    return files


def preflight(data_dir, receipt_path=None):
    global STAGE
    STAGE = 1
    files = inventory(data_dir)
    missing = [str(p) for p in files if not p.is_file()]
    if missing:
        result = {"preflight_passed": 0, "error_code": 3, "stage": STAGE,
            "required_files": len(files), "missing_count": len(missing), "missing_files": missing}
        if receipt_path is not None: publish_receipt(receipt_path, result)
        emit(preflight_passed=0, missing_count=len(missing), error_code=3, stage=STAGE)
        require(False, 3)
    STAGE = 2
    score_hashes = {}
    for split in ("dev", "test"):
        ns = namespace(split, ROOT / "gpu_runs/unused_pm_preflight", data_dir)
        old = read_json(ns.eight_fusion_run / ("dev_receipt.json" if split == "dev" else "prediction_receipt.json"))
        receipt = old["inputs"]
        expected = {**receipt["seven"]["base"]["extra_files_sha256"],
            "tree": receipt["seven"]["tree_file_sha256"], "lora": receipt["addition_file_sha256"]}
        names = {"ce": "ce_scores", "ltr": "ltr_scores", "e5": "e5_scores",
            "tree": "tree_scores", "lora": "addition_scores"}
        require(set(expected) == set(names), 7)
        for name, attribute in names.items():
            value = digest(getattr(ns, attribute)); require(value == expected[name], 7)
            score_hashes[split + "_" + name] = value
        pool_meta = read_json(ns.pool_run / "pool.json")
        require(digest(ns.pool_run / f"pool_{split}.npz") == pool_meta["artifacts"][f"pool_{split}.npz"], 7)
    STAGE = 3
    with tempfile.TemporaryDirectory(prefix="pm_frozen_eight_preflight_") as temporary:
        ns = namespace("dev", Path(temporary), data_dir)
        with contextlib.redirect_stdout(io.StringIO()):
            base, old_dev, identity = nine.load_eight(ns)
            pool, ids, terms, provenance, inputs, _ = nine.eight.inputs(ns, "dev")
            require(provenance == base["provenance"] and inputs == old_dev["inputs"]
                and pool.shape == (2000, 600) and len(ids) == 2000
                and tuple(terms) == nine.TERMS, 7)
            common, catalog, train, _, splits = nine.eight.seven.mf.ge.common_data(ns, test=False)
            rows = [train[int(i)] for i in splits[1]]
            require([str(row["query_id"]) for row in rows] == list(ids), 7)
            labels = common.gold_indices(catalog, rows)
            top = nine.glf.fuse(pool, terms, base["weights"])
            recall = nine.glf.recall(top, labels)
            require(recall == base["dev_recall_at_10"] == .711, 7)
            hits = int((top == labels[:, None]).any(1).sum())
        del pool, ids, terms, catalog, train, rows, labels, top, common
    gc.collect()
    result = {"preflight_passed": 1, "required_files": len(files), "missing_count": 0,
        "queries": 2000, "catalog": 50000, "pool_width": 600, "hits_at_10": hits,
        "frozen_eight_dev_recall_at_10": recall, "new_grid_executed": False,
        "model_inference": False, "audit_used": False, "score_file_sha256": score_hashes,
        "eight_recipe_fingerprint": identity["recipe_fingerprint"],
        "eight_recipe_sha256": identity["recipe_sha256"],
        "source_sha256": {n: digest(ROOT / n) for n in
            ("gpu_e5_dual.py", "GPU_E5_DUAL_PLAN.json", "GPU_E5_DUAL_PARITY_AMENDMENT.json", "gpu_nine_dual_fusion.py", Path(__file__).name)}}
    if receipt_path is not None: publish_receipt(receipt_path, result)
    return result


def publish_receipt(path, value):
    path = Path(path)
    require(not path.exists(), 4)
    atomic_json(path, value)


def execute_nine(argv):
    with contextlib.redirect_stdout(io.StringIO()): code = nine.main(argv)
    require(code == 0, code)


def run(args):
    global STAGE
    require(not args.run_dir.exists(), 4)
    for source in (args.dual_dir, args.data_dir, ROOT / "output", ROOT / "cache"):
        require(args.run_dir != source and source not in args.run_dir.parents
            and args.run_dir not in source.parents, 2)
    baseline = preflight(args.data_dir)
    STAGE = 4
    selection_path = args.dual_dir / "selection.json"
    require(selection_path.is_file(), 3)
    selected = read_json(selection_path)
    require(type(selected.get("accepted")) is bool, 7)
    proof = {"baseline_preflight": baseline, "engine_accepted": selected["accepted"],
        "selection_sha256": digest(selection_path), "audit_used": False,
        "network_used": False, "submitted": False, "kaggle_measured": False}
    if not selected["accepted"]:
        args.run_dir.mkdir(parents=True)
        proof.update(fusion_accepted=False, new_grid_executed=False, test_exported=False)
        publish_receipt(args.run_dir / "pm_receipt.json", proof)
        emit(engine_accepted=0, fusion_accepted=0, test_exported=0)
        return
    sources = {n: args.dual_dir / n for n in ("selection.json", "epoch0_comparison.json", "dev_pool_scores.npz", "test_pool_scores.npz")}
    require(all(p.is_file() for p in sources.values()), 3)
    before = {n: digest(path) for n, path in sources.items()}
    def argv(split):
        return baseline_argv(split, args.run_dir, args.data_dir) + ["--dual-selection", str(selection_path),
            "--dual-parity", str(args.dual_dir / "epoch0_comparison.json"),
            "--dual-scores", str(args.dual_dir / f"{split}_pool_scores.npz"), split]
    STAGE = 5
    execute_nine(argv("dev"))
    recipe = read_json(args.run_dir / "recipe.json")
    nine.validate_recipe(recipe)
    require(recipe["accepted"] is (recipe["dev_recall_at_10"] > .711), 7)
    proof.update({"new_grid_executed": True, "fusion_accepted": recipe["accepted"],
        "selected_dual_weight": recipe["dual_weight"], "dev_recall_at_10": recipe["dev_recall_at_10"],
        "recipe_fingerprint": recipe["fingerprint"], "recipe_sha256": digest(args.run_dir / "recipe.json"),
        "test_exported": False})
    if recipe["accepted"]:
        STAGE = 6
        execute_nine(argv("test"))
        STAGE = 7
        exported = read_json(args.run_dir / "prediction_receipt.json")
        require(exported["recipe_fingerprint"] == recipe["fingerprint"]
            and exported["gold_used"] is False and exported["audit_used"] is False
            and exported["rows"] == 19858 and exported["items_per_row"] == 10, 7)
        csv_sha = digest(args.run_dir / nine.OFFICIAL)
        require(csv_sha == digest(args.run_dir / "predictions.csv") == exported["csv_sha256"], 7)
        ns = namespace("test", args.run_dir, args.data_dir)
        with contextlib.redirect_stdout(io.StringIO()):
            common, catalog, _, rows, _ = nine.eight.seven.mf.ge.common_data(ns, test=True)
            nine.eight.seven.validate_csv(args.run_dir / nine.OFFICIAL, catalog, rows)
        del common, catalog, rows
        gc.collect()
        proof.update(test_exported=True, csv_sha256=csv_sha, rows=19858, items_per_row=10,
            prediction_receipt_sha256=digest(args.run_dir / "prediction_receipt.json"))
    require(before == {n: digest(path) for n, path in sources.items()}, 7)
    proof["dual_files_sha256"] = before
    publish_receipt(args.run_dir / "pm_receipt.json", proof)
    emit(engine_accepted=1, fusion_accepted=int(recipe["accepted"]),
        test_exported=int(proof["test_exported"]), dev_recall_at_10=recipe["dev_recall_at_10"],
        selected_dual_weight=recipe["dual_weight"])


def main(argv=None):
    parser = nine.eight.seven.mf.ge.NumericParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True, parser_class=nine.eight.seven.mf.ge.NumericParser)
    default_data = Path(os.environ.get("PROJECT_DATA", ROOT.parent / "project_release/project_release"))
    for command in ("preflight", "run"):
        child = sub.add_parser(command)
        child.add_argument("--data-dir", type=Path, default=default_data)
        if command == "preflight": child.add_argument("--receipt", type=Path)
        else:
            child.add_argument("--dual-dir", type=Path, required=True)
            child.add_argument("--run-dir", type=Path, required=True)
    try:
        args = parser.parse_args(argv)
        for name, value in vars(args).items():
            if isinstance(value, Path): setattr(args, name, value.expanduser().resolve())
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=4):
            if args.command == "preflight":
                result = preflight(args.data_dir, args.receipt)
                emit(preflight_passed=1, queries=result["queries"], hits_at_10=result["hits_at_10"],
                    frozen_eight_dev_recall_at_10=result["frozen_eight_dev_recall_at_10"],
                    required_files=result["required_files"], new_grid_executed=0)
            else: run(args)
        return 0
    except KeyboardInterrupt: emit(interrupted=1); return 130
    except Exception as error:
        code = getattr(error, "code", 1); emit(error_code=code, stage=STAGE); return code


if __name__ == "__main__": sys.exit(main())
