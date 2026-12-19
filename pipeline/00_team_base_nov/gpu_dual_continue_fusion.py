"""Four-trial continuation addition to a mandatory completed Large/cohort decision.

CLI inherits the frozen Large consumer's eight-source flags and subcommands.
Add --large-fusion-run LARGE_PM_RUN --large-dir LARGE_RESULTS --parent-run MAIN_V3
    --query-full-dir QUERY_RESULTS --continue-run CONTINUATION_RESULTS.
--incumbent-run must identify the existing PM-required first cohort. Source triples
are derived from the verified directories, never manually omitted to choose weights.
No network, training, GPU, submission, audit or public-result selection. Numeric logs.
"""
from __future__ import annotations
import argparse, contextlib, copy, importlib, io, json, os, shutil, sys, tempfile
from pathlib import Path
import numpy as np
import gpu_large_dense_fusion as large
from gpu_experiment import atomic_json, digest, emit, read_json, require, signature

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
PLAN_FILE = "GPU_DUAL_CONTINUE_FUSION_PLAN.json"
PLAN_SHA = "6025d27a912dd4c848b002a4950cdb708f948a2d07b1c8cf176f9395fa3e1780"
GRID = (0., 1., 2., 4.)
KIND = "e5_dual_continue_gradcache"
ENGINE, ENGINE_PLAN = "gpu_e5_dual_continue.py", "GPU_E5_DUAL_CONTINUE_PLAN.json"
NDEV, NTEST, CATALOG, WIDTH, NFIT, DIM = 2000, 19858, 50000, 600, 16000, 768
eight, nine, glf, cohort = large.eight, large.nine, large.glf, large.cohort
OFFICIAL = large.OFFICIAL
TRAINING = {"epochs": 2, "attempts": 500, "batch": 64, "microbatch": 16, "gpus": 2,
    "precision": "fp16", "encode_order": "all query microbatches then positive+negative document microbatches",
    "lr": 1e-5, "weight_decay": .01, "warmup": 25, "temperature": .03, "reverse_weight": .25,
    "clip_norm": 1., "replay_tolerance": 1e-5}
PINS = {"transformers": "4.57.3", "huggingface-hub": "0.36.2", "tokenizers": "0.22.2", "safetensors": "0.8.0"}
REQUIRED = ("identity.json", "plan.json", "parent_receipt.json", "benchmark.json", "budget_estimate.json",
    "environment.json", "progress.json", "selection.json", "warmstart_comparison.json", "warm_fit.npy",
    "negative_pool.npz", "negative_pool.json", "best_encoder.pt", "best_products.npy", "best_dev.npy",
    "dev_pool_scores.npz", "test_pool_scores.npz", "dev_export.json", "test_export.json")

def binding():
    require((ROOT / PLAN_FILE).is_file(), 3)
    plan = read_json(ROOT / PLAN_FILE)
    require(digest(ROOT / PLAN_FILE) == PLAN_SHA and plan["grid"] == list(GRID), 7)
    deps = plan["frozen_dependencies"]
    require(all(eight.sha_value(v) and (ROOT / n).is_file() and digest(ROOT / n) == v for n, v in deps.items()), 7)
    return {"plan_sha256": PLAN_SHA, "frozen_dependencies": dict(deps)}

def code_hashes():
    return {**large.code_hashes(), Path(__file__).name: digest(Path(__file__)), PLAN_FILE: digest(ROOT / PLAN_FILE),
        **binding()["frozen_dependencies"]}

def producer():
    binding()  # check bytes before importing the producer; import does not execute its run.
    return importlib.import_module("gpu_e5_dual_continue")

def runner():
    binding()
    return importlib.import_module("run_large_dense_fusion")

def checked(path, record):
    require(path.is_file() and not path.is_symlink(), 3)
    require(type(record["size"]) is int and record["size"] >= 0 and eight.sha_value(record["sha256"])
        and path.stat().st_size == record["size"] and digest(path) == record["sha256"], 7)

def header(path, shape):
    actual, dtype, offset = large.npy_meta(path)
    require(actual == shape and dtype == np.dtype("float32")
        and path.stat().st_size == offset + int(np.prod(shape)) * 4, 7)

def parent_record(folder, report):
    """Bind the original main component, including selected product bytes (not last)."""
    path = folder / "checkpoint_manifest.json"; before = digest(path); manifest = read_json(path)
    for name in ("selection.json", "identity.json", "epoch0_comparison.json", "best_encoder.pt", "best_products.npy", "best_dev.npy"):
        require(name in manifest["files"], 3); checked(folder / name, manifest["files"][name])
    sel, identity = read_json(folder / "selection.json"), read_json(folder / "identity.json")
    require(sel["identity"] == identity and report["accepted"] is True
        and report["checkpoint_sha256"] == sel["checkpoint_sha256"] == manifest["files"]["best_encoder.pt"]["sha256"]
        and report["selected_epoch"] == sel["selected_epoch"]
        and report["checkpoint_manifest_sha256"] == before
        and report["files_sha256"]["selection.json"] == digest(folder / "selection.json")
        and identity["code_sha256"] == binding()["frozen_dependencies"]["gpu_e5_dual.py"]
        and identity["plan_sha256"] == cohort.ORIGINAL_DATASET_PLAN_SHA
        and identity["input_fingerprint"] == nine.INPUT_FINGERPRINT
        and identity["input_manifest_sha256"] == nine.INPUT_MANIFEST_SHA, 7)
    header(folder / "best_products.npy", (CATALOG, DIM)); header(folder / "best_dev.npy", (NDEV, DIM))
    require(digest(path) == before, 7)
    return {"source_sha256": identity["code_sha256"], "plan_sha256": identity["plan_sha256"],
        "selection_sha256": digest(folder / "selection.json"), "checkpoint_sha256": sel["checkpoint_sha256"],
        "products_sha256": manifest["files"]["best_products.npy"]["sha256"], "dev_sha256": manifest["files"]["best_dev.npy"]["sha256"],
        "manifest_sha256": before, "identity_sha256": digest(folder / "identity.json"),
        "parity_sha256": digest(folder / "epoch0_comparison.json"), "selected_epoch": sel["selected_epoch"],
        "input_fingerprint": identity["input_fingerprint"]}

def export_metadata(path):
    with np.load(path, allow_pickle=False) as z:
        require(set(z.files) == {"pool", "scores", "query_ids", "model_sha256", "checkpoint_sha256", "data_hashes_json", "scoring_config_json"}, 7)
        require(str(z["model_sha256"]) == str(z["checkpoint_sha256"]), 7)
        return {"checkpoint_sha256": str(z["checkpoint_sha256"]), "scoring_config_json": str(z["scoring_config_json"]),
            "data_hashes": json.loads(str(z["data_hashes_json"]))}

def continuation(folder, expected_parent, fusion, catalog_order):
    """Real continuation-writer contract; byte proofs plus metadata/header checks."""
    p = producer(); path = folder / "checkpoint_manifest.json"
    require(path.is_file(), 3); before = digest(path); manifest = read_json(path); records = manifest["files"]
    for name in REQUIRED:
        require(name in records, 3); checked(folder / name, records[name])
    identity, selection = read_json(folder / "identity.json"), read_json(folder / "selection.json")
    deps = binding()["frozen_dependencies"]
    require(type(identity["version"]) is int and identity["version"] == 1 and identity["kind"] == KIND and identity["code_sha256"] == deps[ENGINE]
        and identity["plan_sha256"] == deps[ENGINE_PLAN] and identity["core_sha256"] == deps["gpu_e5_dual.py"]
        and identity["parent"] == expected_parent == read_json(folder / "parent_receipt.json")
        and identity["input_fingerprint"] == nine.INPUT_FINGERPRINT
        and identity["input_manifest_sha256"] == nine.INPUT_MANIFEST_SHA
        and identity["training"] == TRAINING and identity["pins"] == PINS
        and eight.sha_value(identity["public_config_sha256"])
        and read_json(folder / "plan.json") == p.PLAN, 7)
    history = selection["history"]
    require(isinstance(history, list) and len(history) == 3 and all(nine.valid_metrics(h) for h in history), 7)
    chosen = max(range(3), key=lambda i: history[i]["pool_r10"])
    require(type(selection["selected_epoch"]) is int and selection["selected_epoch"] == chosen and chosen in (1, 2)
        and selection["accepted"] is True and history[chosen]["pool_r10"] > history[0]["pool_r10"]
        and selection["identity"] == identity and selection["audit_used"] is False and selection["selection_biased_dev"] is True
        and type(selection["fixed_schedule_updates"]) is int and selection["fixed_schedule_updates"] == 500
        and selection["best"] == {"epoch": chosen, **history[chosen], "checkpoint_sha256": selection["checkpoint_sha256"]}
        and selection["checkpoint_sha256"] == records["best_encoder.pt"]["sha256"], 7)
    progress = read_json(folder / "progress.json")
    require(progress["phase"] == "done" and progress["epoch"] == manifest["epoch"] == 2
        and progress["cursor"] == NFIT and progress["attempted"] == 500
        and type(progress["applied"]) is int and type(progress["skipped"]) is int
        and progress["applied"] >= 0 and progress["skipped"] >= 0
        and progress["applied"] + progress["skipped"] == 500 and manifest["step"] == progress["applied"], 7)
    warm = read_json(folder / "warmstart_comparison.json")
    require(warm["version"] == 1 and warm["accepted"] is True and warm["parent"] == expected_parent
        and warm["identity_fingerprint"] == signature(identity) and warm["fresh_metrics"] == history[0]
        and warm["portability_policy"] == p.cp.PORTABILITY_POLICY and warm["minimum_row_cosine"] == p.cp.MINIMUM_ROW_COSINE
        and selection["warmstart_parity_sha256"] == records["warmstart_comparison.json"]["sha256"], 7)
    p.cp.portability_gate(warm["query_parity"], warm["product_parity"], warm["saved_parent_metrics"],
        warm["fresh_query_parent_product_metrics"], warm["fresh_metrics"])
    mining, bench, budget = (read_json(folder / n) for n in ("negative_pool.json", "benchmark.json", "budget_estimate.json"))
    require(mining["identity"] == signature(identity) and mining["file"] == records["negative_pool.npz"]
        and mining["fit"] == records["warm_fit.npy"] and mining["products_sha256"] == expected_parent["products_sha256"]
        and bench["identity"] == signature(identity) and bench["discarded"] is True
        and eight.sha_value(bench["pristine_parameter_hash"])
        and bench["pristine_parameter_hash"] == bench["restored_parameter_hash"]
        and len(bench["seconds"]) == 3 and all(nine.finite_number(x, 0., 10800.) and x > 0 for x in bench["seconds"])
        and budget["accepted"] is True, 7)
    header(folder / "best_products.npy", (CATALOG, DIM)); header(folder / "best_dev.npy", (NDEV, DIM)); header(folder / "warm_fit.npy", (NFIT, DIM))
    with np.load(folder / "negative_pool.npz", allow_pickle=False) as z:
        require(set(z.files) == {"negatives"}, 7); negatives = z["negatives"]
        require(negatives.shape == (NFIT, 16) and np.issubdtype(negatives.dtype, np.integer)
            and negatives.min() >= 0 and negatives.max() < CATALOG, 7)
    meta = export_metadata(folder / "dev_pool_scores.npz")
    require(meta == export_metadata(folder / "test_pool_scores.npz"), 7)
    checkpoint = selection["checkpoint_sha256"]
    cfg = {"kind": KIND, "version": 1, "model": p.cp.MODEL, "revision": p.cp.REVISION,
        "code_sha256": deps[ENGINE], "plan_sha256": deps[ENGINE_PLAN], "core_sha256": deps["gpu_e5_dual.py"],
        "base_weights_sha256": p.cp.WEIGHTS_SHA, "public_config_sha256": identity["public_config_sha256"],
        "selected_epoch": chosen, "selected_checkpoint_sha256": checkpoint, "input_fingerprint": nine.INPUT_FINGERPRINT,
        "pool_fingerprint": fusion["pool_fingerprint"], "catalog_order_sha256": catalog_order, "similarity": "cosine",
        "parent": expected_parent, "selection_receipt_sha256": records["selection.json"]["sha256"],
        "warmstart_parity_sha256": selection["warmstart_parity_sha256"], "training_config_sha256": signature(TRAINING)}
    parsed = json.loads(meta["scoring_config_json"])
    require(type(parsed["version"]) is int and type(parsed["selected_epoch"]) is int
        and parsed == cfg and meta["checkpoint_sha256"] == checkpoint
        and meta["data_hashes"] == fusion["source_hashes"], 7)
    for split in ("dev", "test"):
        export = read_json(folder / f"{split}_export.json")
        require(export["file"] == records[f"{split}_pool_scores.npz"] and export["scoring_config"] == cfg
            and export["checkpoint_sha256"] == checkpoint and export["test_labels_used"] is False
            and set(export["tokens_file"]) == set(export["pool_file"]) == {"size", "sha256"}, 7)
    require(digest(path) == before, 7)
    stable = {n: records[n] for n in REQUIRED if not n.endswith("_pool_scores.npz") and n not in ("dev_export.json", "test_export.json")}
    return {"metadata": meta, "parent": expected_parent, "selected_epoch": chosen,
        "checkpoint_manifest_sha256": before, "verified_files": stable, "source_hashes": deps}, records

def publication(run, recipe, pm):
    """Verify completed accepted publication bytes without reading CSV rows."""
    require(pm["test_exported"] is True and pm["rows"] == NTEST and pm["items_per_row"] == 10, 7)
    path = run / "prediction_receipt.json"; require(path.is_file(), 3); proof = read_json(path)
    require(pm["prediction_receipt_sha256"] == digest(path) and proof["recipe_fingerprint"] == recipe["fingerprint"]
        and proof["provenance"] == recipe["provenance"] and proof["weights"] == recipe["weights"]
        and proof["gold_used"] is False and proof["audit_used"] is False and proof["public_tuning"] is False
        and proof["test_tuning"] is False and proof["kaggle_claim"] is False
        and proof["rows"] == NTEST and proof["items_per_row"] == 10, 7)
    require(digest(run / "predictions.csv") == digest(run / OFFICIAL) == pm["csv_sha256"] == proof["csv_sha256"], 7)

def decision(args):
    """Mandatory completed Large decision; no omission or public-score fallback."""
    r = runner(); policy, bound = r.binding()
    path = args.large_fusion_run / "pm_receipt.json"; require(path.is_file(), 3)
    before = digest(path); pm = read_json(path)
    require(type(pm["fusion_accepted"]) is bool and type(pm["new_grid_executed"]) is bool
        and pm["test_exported"] is pm["fusion_accepted"]
        and all(pm[k] is False for k in ("audit_used", "test_tuning", "public_tuning", "network_used", "submitted", "kaggle_measured"))
        and all(pm[k] == v for k, v in bound.items()), 7)
    supplied = {"dual": args.parent_run}
    if args.query_full_dir is not None: supplied["query_full"] = args.query_full_dir
    prior_run, prior_recipe, held, flags, observed = r.incumbent(policy, supplied)
    require(args.incumbent_run == prior_run and pm["incumbent"] == held, 7)
    prior_pm = read_json(prior_run / "pm_receipt.json")
    require(pm["baseline_preflight"] == prior_pm["baseline_preflight"] and "dual" in prior_pm["cohort"], 7)
    parent = parent_record(args.parent_run, prior_pm["cohort"]["dual"])
    report, files = r.large_completed(args.large_dir); observed.update(files)
    require(report == pm["large"], 7)
    large_recipe = None
    if pm["new_grid_executed"]:
        require(report["accepted"] is True and pm["trials"] == 4, 7)
        large_recipe = read_json(args.large_fusion_run / "recipe.json")
        r.validate_fusion(large_recipe, held, pm["baseline_preflight"], held["recipe_sha256"])
        require(read_json(args.large_fusion_run / "dev_receipt.json") == large.receipt_for(large_recipe)
            and pm["recipe_sha256"] == digest(args.large_fusion_run / "recipe.json")
            and pm["recipe_fingerprint"] == large_recipe["fingerprint"]
            and pm["fusion_accepted"] is large_recipe["accepted"] and pm["weights"] == large_recipe["weights"]
            and pm["large_weight"] == large_recipe["best"]["large"]
            and pm["dev_recall_at_10"] == large_recipe["dev_recall_at_10"], 7)
        if pm["fusion_accepted"]: publication(args.large_fusion_run, large_recipe, pm)
    else:
        require(report["accepted"] is False and pm["fusion_accepted"] is False
            and not (args.large_fusion_run / "recipe.json").exists(), 7)
    if prior_recipe["accepted"]: publication(prior_run, prior_recipe, prior_pm)
    require(digest(path) == before and all(digest(Path(p)) == v for p, v in observed.items()), 7)
    record = {"large_pm_sha256": before, "cohort_pm_sha256": digest(prior_run / "pm_receipt.json"),
        "cohort_recipe_sha256": digest(prior_run / "recipe.json"), "large_accepted": pm["fusion_accepted"],
        "large_recipe_sha256": digest(args.large_fusion_run / "recipe.json") if large_recipe else None,
        "parent": parent}
    return record, prior_recipe, large_recipe, flags

def inputs(args, split):
    bound = binding(); chosen, prior_recipe, large_recipe, flags = decision(args)
    ns = copy.copy(args)
    for name in cohort.SOURCES:
        folder = flags.get(name)
        for key, suffix in (("scores", f"{split}_pool_scores.npz"), ("selection", "selection.json"), ("parity", "epoch0_comparison.json")):
            setattr(ns, f"{name}_{key}", folder / suffix if folder else None)
    ns.large_scores = args.large_dir / f"{split}_pool_scores.npz"
    ns.large_selection = args.large_dir / "selection.json"; ns.large_parity = args.large_dir / "epoch0_comparison.json"
    if chosen["large_accepted"]:
        pool, ids, terms, source_prov, receipt = large.inputs(ns, split)
        require(source_prov == large_recipe["provenance"], 7)
        if split == "dev": require(receipt == large_recipe["dev_inputs"], 7)
        fixed, baseline, mode = large_recipe["weights"], large_recipe["dev_recall_at_10"], "large"
    else:
        pool, ids, terms, receipt, source_prov, _ = large.incumbent(ns, split)
        fixed, baseline, mode = source_prov["weights"], source_prov["dev_recall_at_10"], source_prov["mode"]
    require(set(terms) == set(fixed) and pool.shape == (NDEV if split == "dev" else NTEST, WIDTH), 7)
    base, _, _ = nine.load_eight(args)
    fusion = base["provenance"]["seven"]["provenance"]["base"]["provenance"]["fusion"]
    pool_meta = read_json(args.pool_run / "pool.json"); body = dict(pool_meta); fp = body.pop("fingerprint")
    require(signature(body) == fp == fusion["pool_fingerprint"], 7)
    addition, records = continuation(args.continue_run, chosen["parent"], fusion, pool_meta["order_sha256"]["catalog"])
    path = args.continue_run / f"{split}_pool_scores.npz"
    source, scores, meta = glf.load_extra(path, ids, fusion["source_hashes"])
    require(meta == addition["metadata"] and np.array_equal(source, pool) and digest(path) == records[path.name]["sha256"], 7)
    terms = dict(terms); terms["continuation"] = glf.align(pool, source, glf.source_rrf(source, scores))
    held = {"mode": mode, "decision": chosen, "weights": dict(fixed), "dev_recall_at_10": baseline, "provenance": source_prov}
    provenance = {"incumbent": held, "continuation": addition, **bound, "code_hashes": code_hashes()}
    return pool, ids, terms, provenance, {"incumbent": receipt, "continuation_file_sha256": records[path.name]["sha256"],
        "query_order_sha256": signature(list(ids)), "pool_sha256": signature(pool.tolist())}

def search(pool, terms, labels, fixed):
    require("continuation" not in fixed and set(terms) == {*fixed, "continuation"}, 7)
    trials = [{"continuation": w, "dev_recall_at_10": glf.recall(glf.fuse(pool, terms, {**fixed, "continuation": w}), labels)} for w in GRID]
    return trials, max(trials, key=lambda x: x["dev_recall_at_10"])

def validate_recipe(recipe):
    body = dict(recipe); fp = body.pop("fingerprint", None); held = body["provenance"]["incumbent"]
    require(fp == signature(body) and body["version"] == 1 and body["offset"] == 30 and body["grid"] == list(GRID)
        and body["plan_sha256"] == body["provenance"]["plan_sha256"] == PLAN_SHA
        and body["provenance"]["frozen_dependencies"] == binding()["frozen_dependencies"]
        and body["code_hashes"] == body["provenance"]["code_hashes"] == code_hashes()
        and held["mode"] in ("large", "cohort", "eight") and held["decision"]["large_accepted"] is (held["mode"] == "large")
        and body["incumbent_weights_frozen"] is True and body["selection_biased_dev"] is True
        and all(body[k] is False for k in ("audit_used", "test_tuning", "public_tuning")), 7)
    trials = body["trials"]; baseline = held["dev_recall_at_10"]
    require(len(trials) == 4 and [x["continuation"] for x in trials] == list(GRID)
        and all(nine.finite_number(x["dev_recall_at_10"], 0., 1.) for x in trials)
        and trials[0]["dev_recall_at_10"] == baseline == body["incumbent_dev_recall_at_10"], 7)
    best = max(trials, key=lambda x: x["dev_recall_at_10"])
    require(body["best"] == best and body["weights"] == {**held["weights"], "continuation": best["continuation"]}
        and body["dev_recall_at_10"] == best["dev_recall_at_10"]
        and body["accepted"] is (best["dev_recall_at_10"] > baseline) and body["rejected"] is (not body["accepted"]), 7)
    return fp

def receipt_for(recipe):
    return {"recipe_fingerprint": recipe["fingerprint"], "plan_sha256": PLAN_SHA, "trials": recipe["trials"],
        "best": recipe["best"], "accepted": recipe["accepted"], "inputs": recipe["dev_inputs"],
        "incumbent_weights_frozen": True, "selection_biased_dev": True, "audit_used": False, "public_tuning": False, "test_tuning": False}

def dev(args):
    require(not args.run_dir.exists() or not any(args.run_dir.iterdir()), 4)
    pool, ids, terms, prov, receipt = inputs(args, "dev")
    common, catalog, train, _, splits = eight.seven.mf.ge.common_data(args, test=False)
    rows = [train[int(i)] for i in splits[1]]
    require(len(rows) == NDEV and [str(x["query_id"]) for x in rows] == list(ids), 7)
    held = prov["incumbent"]; trials, best = search(pool, terms, common.gold_indices(catalog, rows), held["weights"])
    require(trials[0]["dev_recall_at_10"] == held["dev_recall_at_10"], 7)
    accepted = best["dev_recall_at_10"] > held["dev_recall_at_10"]
    recipe = {"version": 1, "offset": 30, "grid": list(GRID), "plan_sha256": PLAN_SHA,
        "incumbent_weights_frozen": True, "incumbent_dev_recall_at_10": held["dev_recall_at_10"],
        "weights": {**held["weights"], "continuation": best["continuation"]}, "dev_recall_at_10": best["dev_recall_at_10"],
        "trials": trials, "best": best, "accepted": accepted, "rejected": not accepted,
        "provenance": prov, "code_hashes": code_hashes(), "dev_inputs": receipt,
        "selection_biased_dev": True, "audit_used": False, "test_tuning": False, "public_tuning": False}
    recipe["fingerprint"] = signature(recipe); validate_recipe(recipe)
    atomic_json(args.run_dir / "recipe.json", recipe); atomic_json(args.run_dir / "dev_receipt.json", receipt_for(recipe))
    emit(recipe_frozen=1, trials=4, accepted=int(accepted), continuation_weight=best["continuation"], best_dev_recall_at_10=best["dev_recall_at_10"])

def test(args):
    names = ("predictions.csv", OFFICIAL, "prediction_receipt.json")
    require(not any((args.run_dir / n).exists() for n in names), 4)
    recipe = read_json(args.run_dir / "recipe.json"); fp = validate_recipe(recipe)
    require(recipe["accepted"] is True, 4); require(read_json(args.run_dir / "dev_receipt.json") == receipt_for(recipe), 7)
    pool, ids, terms, prov, receipt = inputs(args, "test"); require(prov == recipe["provenance"], 7)
    top = glf.fuse(pool, terms, recipe["weights"])
    common, catalog, _, rows, _ = eight.seven.mf.ge.common_data(args, test=True)
    require(len(rows) == NTEST and len(catalog) == CATALOG and [str(r["query_id"]) for r in rows] == list(ids)
        and len(set(ids)) == NTEST and top.shape == (NTEST, 10), 7)
    with tempfile.TemporaryDirectory(prefix=".continue_fusion_", dir=args.run_dir) as tmp:
        root = Path(tmp); target = root / "predictions.csv"
        with contextlib.redirect_stdout(io.StringIO()): common.submit(catalog, rows, top, target)
        eight.seven.validate_csv(target, catalog, rows); shutil.copyfile(target, root / OFFICIAL)
        require(digest(target) == digest(root / OFFICIAL), 7)
        atomic_json(root / "prediction_receipt.json", {"recipe_fingerprint": fp, "plan_sha256": PLAN_SHA,
            "weights": recipe["weights"], "incumbent_weights_frozen": True, "provenance": prov, "inputs": receipt,
            "csv_sha256": digest(target), "csv_files": {n: digest(root / n) for n in names[:2]},
            "rows": NTEST, "items_per_row": 10, "gold_used": False, "audit_used": False, "test_tuning": False,
            "public_tuning": False, "kaggle_claim": False})
        for name in names: require(not (args.run_dir / name).exists(), 4); os.rename(root / name, args.run_dir / name)
    emit(prediction_complete=1, rows=NTEST)

def parser_for():
    p = large.parser_for(); p.description = __doc__
    flags = ("--large-fusion-run", "--large-dir", "--parent-run", "--query-full-dir", "--continue-run")
    for flag in flags: p.add_argument(flag, type=Path, default=None)
    sub = next(a for a in p._actions if isinstance(a, argparse._SubParsersAction))
    for name, fn in (("dev", dev), ("test", test), ("self-test", self_test)):
        child = sub.choices[name]
        for flag in flags: child.add_argument(flag, type=Path, default=argparse.SUPPRESS)
        child.set_defaults(func=fn)
    return p

def main(argv=None):
    try:
        args = parser_for().parse_args(argv)
        from prepare_nov20_replay import clean
        for name, value in vars(args).items():
            if isinstance(value, Path): setattr(args, name, clean(value))
        if args.command != "self-test":
            required = ("run_dir", "pool_run", "words_run", "category_run", "ce_scores", "ltr_scores", "e5_scores", "tree_scores",
                "addition_scores", "eight_fusion_run", "incumbent_run", "large_fusion_run", "large_dir", "parent_run", "continue_run")
            require(all(getattr(args, n) is not None for n in required) and args.chunk > 0, 2)
            glf.check_paths(args)
            for name, path in vars(args).items():
                if isinstance(path, Path) and name != "run_dir":
                    require(path != args.run_dir and args.run_dir not in path.parents and path not in args.run_dir.parents, 2)
            # Triples are derived from the mandatory decision; caller cannot override them.
            require(all(getattr(args, f"{n}_{k}") is None for n in cohort.SOURCES for k in ("scores", "selection", "parity"))
                and all(getattr(args, n) is None for n in ("large_scores", "large_selection", "large_parity")), 2)
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=4): args.func(args)
        return 0
    except KeyboardInterrupt: emit(interrupted=1); return 130
    except Exception as error:
        code = getattr(error, "code", 1); emit(error_code=code); return code

def self_test(args):
    import csv
    from unittest.mock import patch
    checks = 0; this = sys.modules[__name__]; binding(); p = producer(); cp = p.cp
    def fails(fn):
        try:
            with contextlib.redirect_stdout(io.StringIO()): fn()
        except Exception as error:
            require(type(error).__name__ in ("ExperimentError", "Error"), 7); return
        require(False, 7)
    with patch.object(this, "PLAN_SHA", signature("stale")): fails(binding)
    checks += 1
    with patch.object(this, "GRID", (0., .25, .5, 1.)): fails(binding)
    checks += 1
    rng = np.random.default_rng(42)
    with tempfile.TemporaryDirectory(prefix="continue_fusion_synthetic_") as temp:
        root = Path(temp); parent = root / "parent"; parent.mkdir(); child = root / "child"; child.mkdir(); data = root / "data"; data.mkdir()
        docs = rng.normal(size=(24, DIM)).astype(np.float32); docs /= np.linalg.norm(docs, axis=1, keepdims=True)
        devq = docs[[10, 0]].copy(); pool = np.tile(np.arange(12, dtype=np.int32), (2, 1)); pool[:, -1] = -1
        ids = {"products": np.array(["synthetic_p"+str(i) for i in range(24)]),
            "dev": np.array(["synthetic_d0", "synthetic_d1"]), "test": np.array(["synthetic_t0", "synthetic_t1"])}
        pool_body = {"order_sha256": {"catalog": signature(ids["products"].tolist())}}
        pool_fp = signature(pool_body); atomic_json(root / "pool.json", {**pool_body, "fingerprint": pool_fp})
        files = {n: {"size": 1, "sha256": signature(n)} for n in ("tokens_dev.npz", "tokens_test.npz", "pool_dev.npz", "pool_test.npz")}
        manifest = {"pool_fingerprint": pool_fp, "data_hashes": {"synthetic": signature("provided")}, "files": files}
        atomic_json(data / "input_manifest.json", manifest)
        fake_fp, fake_input_sha = signature(manifest), digest(data / "input_manifest.json")
        bundle = {"root": data, "manifest": manifest, "order": ids, "pools": {s: pool for s in ("dev", "test")}}
        good = {"mean_cosine": 1., "min_cosine": 1., "max_abs_diff": 0.}
        zero = {"full_r1": .2, "full_r10": .4, "full_r200": .8, "pool_r10": .5}
        oldhist = [zero, {**zero, "pool_r10": .6}, {**zero, "pool_r10": .59}]
        # Produce a completed original-parent fixture with the unchanged core writers.
        (parent / "best_encoder.pt").write_bytes(b"synthetic original weights; never loaded as a model")
        amendment = {"synthetic": 1}; atomic_json(parent / "amendment.json", amendment)
        oldid = {"code_sha256": p.CORE_SHA, "plan_sha256": cp.PLAN_SHA, "base_weights_sha256": cp.WEIGHTS_SHA,
            "input_fingerprint": fake_fp, "input_manifest_sha256": fake_input_sha,
            "amendment_fingerprint": signature(amendment), "parity_amendment_sha256": cp.PARITY_AMENDMENT_SHA}
        atomic_json(parent / "identity.json", oldid)
        cp.parity_receipt(parent, oldid, zero, zero, zero, good, good)
        parity = read_json(parent / "epoch0_comparison.json"); parity.update(products_checked=24, dev_checked=2)
        atomic_json(parent / "epoch0_comparison.json", parity)
        oldsel = {"selected_epoch": 1, "checkpoint_sha256": digest(parent / "best_encoder.pt"), "accepted": True,
            "best": {"epoch": 1, **oldhist[1], "checkpoint_sha256": digest(parent / "best_encoder.pt")},
            "history": oldhist, "identity": oldid, "selection_biased_dev": True, "audit_used": False,
            "fixed_schedule_updates": 750, "epoch0_parity_sha256": digest(parent / "epoch0_comparison.json"),
            "parity_amendment_sha256": cp.PARITY_AMENDMENT_SHA}
        atomic_json(parent / "selection.json", oldsel)
        cp.save_npy(parent / "best_products.npy", docs); cp.save_npy(parent / "best_dev.npy", devq)
        for s in ("dev", "test"): cp.export_scores(parent, s, bundle, devq, docs, oldsel, oldid)
        for name in ("environment.json", "benchmark.json", "budget_estimate.json"): atomic_json(parent / name, {"synthetic": 1})
        oldprogress = {"epoch": 2, "attempted": 500, "applied": 499, "skipped": 1, "phase": "done"}
        atomic_json(parent / "progress.json", oldprogress); cp.write_manifest(parent, oldprogress)
        expected, a, b = p.validate_parent(parent, bundle); del a, b
        parent_report = {"accepted": True, "checkpoint_sha256": oldsel["checkpoint_sha256"], "selected_epoch": 1,
            "checkpoint_manifest_sha256": digest(parent / "checkpoint_manifest.json"),
            "files_sha256": {"selection.json": digest(parent / "selection.json")}}
        with patch.multiple(this, NDEV=2, NTEST=2, CATALOG=24, NFIT=4, WIDTH=12), \
             patch.multiple(nine, INPUT_FINGERPRINT=fake_fp, INPUT_MANIFEST_SHA=fake_input_sha):
            require(parent_record(parent, parent_report) == expected, 7); checks += 1
            fails(lambda: parent_record(parent, {**parent_report, "checkpoint_sha256": signature("wrong")})); checks += 1
            ident = {"version": 1, "kind": KIND, "code_sha256": digest(ROOT / ENGINE), "plan_sha256": p.PLAN_SHA,
                "core_sha256": p.CORE_SHA, "parent": expected, "input_fingerprint": fake_fp,
                "input_manifest_sha256": fake_input_sha, "training": TRAINING, "pins": PINS,
                "public_config_sha256": signature("synthetic-public-config"), "torch": "synthetic", "numpy": np.__version__}
            atomic_json(child / "identity.json", ident); atomic_json(child / "plan.json", p.PLAN); atomic_json(child / "parent_receipt.json", expected)
            warm_sha = p.warmstart_receipt(child, ident, zero, zero, zero, good, good)
            (child / "best_encoder.pt").write_bytes(b"synthetic continuation weights; never loaded")
            cp.save_npy(child / "best_products.npy", docs); cp.save_npy(child / "best_dev.npy", devq); cp.save_npy(child / "warm_fit.npy", docs[:4])
            cp.atomic_npz(child / "negative_pool.npz", negatives=np.tile(np.arange(8, 24), (4, 1)))
            atomic_json(child / "negative_pool.json", {"identity": signature(ident), "file": cp.record(child / "negative_pool.npz"),
                "fit": cp.record(child / "warm_fit.npy"), "products_sha256": expected["products_sha256"]})
            atomic_json(child / "benchmark.json", {"identity": signature(ident), "seconds": [1., 2., 3.],
                "pristine_parameter_hash": signature("parameters"), "restored_parameter_hash": signature("parameters"), "discarded": True})
            atomic_json(child / "budget_estimate.json", cp.budget_estimate([1., 2., 3.], 8000., updates=500, reserve=3600.))
            atomic_json(child / "environment.json", {"synthetic": 1})
            history = [zero, {**zero, "pool_r10": .7}, {**zero, "pool_r10": .7}]
            state = {"phase": "done", "epoch": 2, "cursor": 4, "attempted": 500, "applied": 499, "skipped": 1,
                "history": history, "best": {"epoch": 1, **history[1], "checkpoint_sha256": digest(child / "best_encoder.pt")}, "warmstart_parity_sha256": warm_sha}
            selected = p.selection_for(state, ident); atomic_json(child / "selection.json", selected)
            atomic_json(child / "progress.json", {k: state[k] for k in ("phase", "epoch", "cursor", "attempted", "applied", "skipped")})
            for s in ("dev", "test"): p.export_scores(child, s, bundle, devq, docs, selected, ident)
            p.write_manifest(child, state)
            fusion = {"pool_fingerprint": pool_fp, "source_hashes": manifest["data_hashes"]}
            actual, records = continuation(child, expected, fusion, pool_body["order_sha256"]["catalog"])
            require(actual["selected_epoch"] == 1 and actual["parent"] == expected, 7); checks += 1
            require(export_metadata(child / "dev_pool_scores.npz") == export_metadata(child / "test_pool_scores.npz"), 7); checks += 1
            fails(lambda: continuation(child, {**expected, "checkpoint_sha256": signature("other")}, fusion, pool_body["order_sha256"]["catalog"])); checks += 1
            # Required completed proofs cannot be omitted or replaced, even with resigned manifests.
            for filename in ("test_pool_scores.npz", "negative_pool.json", "best_products.npy"):
                path = child / filename; original = path.read_bytes(); path.unlink()
                fails(lambda: continuation(child, expected, fusion, pool_body["order_sha256"]["catalog"])); path.write_bytes(original); checks += 1
            saved_progress = read_json(child / "progress.json")
            atomic_json(child / "progress.json", {**saved_progress, "phase": "evaluate"}); p.write_manifest(child, state)
            fails(lambda: continuation(child, expected, fusion, pool_body["order_sha256"]["catalog"])); checks += 1
            atomic_json(child / "progress.json", saved_progress); p.write_manifest(child, state)
            for filename, field, value in (("negative_pool.json", "products_sha256", signature("wrong")),
                    ("selection.json", "fixed_schedule_updates", 750), ("selection.json", "selected_epoch", 2),
                    ("warmstart_comparison.json", "accepted", False)):
                path = child / filename; original = path.read_bytes(); obj = read_json(path); obj[field] = value; atomic_json(path, obj); p.write_manifest(child, state)
                fails(lambda: continuation(child, expected, fusion, pool_body["order_sha256"]["catalog"])); path.write_bytes(original); p.write_manifest(child, state); checks += 1
            saved = {n: (child / n).read_bytes() for n in ("dev_pool_scores.npz", "test_pool_scores.npz", "dev_export.json", "test_export.json")}
            for field, value in (("kind", "e5_dual_gradcache"), ("code_sha256", signature("wrong")),
                    ("plan_sha256", signature("wrong")), ("core_sha256", signature("wrong")), ("version", True),
                    ("selected_epoch", 2), ("parent", {**expected, "products_sha256": signature("wrong")})):
                for split in ("dev", "test"):
                    path = child / f"{split}_pool_scores.npz"
                    with np.load(path, allow_pickle=False) as z: arrays = {k: z[k] for k in z.files}
                    cfg = json.loads(str(arrays["scoring_config_json"])); cfg[field] = value
                    arrays["scoring_config_json"] = np.array(json.dumps(cfg, sort_keys=True)); cp.atomic_npz(path, **arrays)
                    ex = read_json(child / f"{split}_export.json"); ex.update(file=cp.record(path), scoring_config=cfg); atomic_json(child / f"{split}_export.json", ex)
                p.write_manifest(child, state); fails(lambda: continuation(child, expected, fusion, pool_body["order_sha256"]["catalog"])); checks += 1
                for n, raw in saved.items(): (child / n).write_bytes(raw)
                p.write_manifest(child, state)
            # New inputs on real producer exports; only frozen incumbent providers mocked.
            fixed = {n: (1. if n == "sparse" else 0.) for n in large.TERMS}
            terms = {n: glf.rank_term(np.tile(np.arange(12), (2, 1))) for n in fixed}
            source_prov = {"mode": "eight", "weights": fixed, "dev_recall_at_10": .5}
            base = {"provenance": {"seven": {"provenance": {"base": {"provenance": {"fusion": fusion}}}}}}
            chosen = {"large_accepted": False, "parent": expected}
            ns = argparse.Namespace(pool_run=root, continue_run=child, large_dir=root / "large", parent_run=parent,
                incumbent_run=root / "cohort", run_dir=root / "fused")
            def base_input(args, split):
                return pool, ids[split], terms, {"split": split}, source_prov, base
            with patch.object(this, "decision", return_value=(chosen, {}, None, {})), \
                 patch.object(large, "incumbent", side_effect=base_input), patch.object(nine, "load_eight", return_value=(base, {}, {})):
                a = inputs(ns, "dev"); b = inputs(ns, "test")
                require(a[3] == b[3] and a[4] != b[4] and np.all(a[2]["continuation"][pool < 0] == 0), 7); checks += 1
                labels = np.array([10, 0]); trials, best = search(pool, a[2], labels, fixed)
                require([t["continuation"] for t in trials] == list(GRID) and trials[0]["dev_recall_at_10"] == .5
                    and best["continuation"] == 1. and best["dev_recall_at_10"] == 1., 7); checks += 1
                tied = {**terms, "continuation": np.zeros_like(pool, dtype=np.float32)}
                require(search(pool, tied, labels, fixed)[1]["continuation"] == 0., 7); checks += 1
                class Common:
                    def gold_indices(self, catalog, rows): return labels
                    def submit(self, catalog, rows, top, path):
                        with path.open("w", newline="", encoding="utf-8") as f:
                            writer = csv.writer(f); writer.writerow(["query_id"]+[f"item_id_{i}" for i in range(1, 11)])
                            for row, items in zip(rows, top): writer.writerow([row["query_id"]]+[catalog[int(i)]["item_id"] for i in items])
                def common(args, test=False):
                    return Common(), [{"item_id": str(i)} for i in range(24)], [{"query_id": v} for v in ids["dev"]], [{"query_id": v} for v in ids["test"]], (np.array([], int), np.arange(2), np.array([], int))
                with patch.object(eight.seven.mf.ge, "common_data", side_effect=common), contextlib.redirect_stdout(io.StringIO()):
                    dev(ns); recipe = read_json(ns.run_dir / "recipe.json"); test(ns)
                require(recipe["accepted"] is True and recipe["weights"] == {**fixed, "continuation": 1.}
                    and digest(ns.run_dir / "predictions.csv") == digest(ns.run_dir / OFFICIAL), 7); checks += 1
                published = {"test_exported": True, "rows": 2, "items_per_row": 10,
                    "prediction_receipt_sha256": digest(ns.run_dir / "prediction_receipt.json"), "csv_sha256": digest(ns.run_dir / OFFICIAL)}
                publication(ns.run_dir, recipe, published); checks += 1
                fails(lambda: publication(ns.run_dir, recipe, {**published, "csv_sha256": signature("wrong")})); checks += 1
                fails(lambda: test(ns)); checks += 1
                for mutate in (lambda x: x["weights"].__setitem__("sparse", 2.), lambda x: x.__setitem__("grid", [0., .25, .5, 1.]),
                        lambda x: x["trials"].reverse(), lambda x: x.__setitem__("accepted", False)):
                    bad = copy.deepcopy(recipe); bad.pop("fingerprint"); mutate(bad); bad["fingerprint"] = signature(bad)
                    fails(lambda: validate_recipe(bad)); checks += 1
            # Accepted Large keeps its complete sealed weights, including a zero term;
            # fallback cohort keeps its original terms. Neither branch reruns old grids.
            lr = {"weights": {**fixed, "large": 0.}, "dev_recall_at_10": .5,
                "provenance": {"frozen_large_fixture": True}, "dev_inputs": {"split": "dev"}}
            with patch.object(this, "decision", return_value=({**chosen, "large_accepted": True}, {}, lr, {})), \
                 patch.object(large, "inputs", return_value=(pool, ids["dev"], {**terms, "large": np.zeros_like(pool)}, lr["provenance"], lr["dev_inputs"])), \
                 patch.object(nine, "load_eight", return_value=(base, {}, {})):
                value = inputs(ns, "dev")
                require(value[3]["incumbent"]["mode"] == "large" and value[3]["incumbent"]["weights"] == lr["weights"], 7); checks += 1
            ch = {"mode": "cohort", "weights": {**fixed, "dual": 0., "query_full": 2.}, "dev_recall_at_10": .5}
            with patch.object(this, "decision", return_value=(chosen, {}, None, {})), \
                 patch.object(large, "incumbent", return_value=(pool, ids["dev"], {**terms, "dual": np.zeros_like(pool), "query_full": np.zeros_like(pool)}, {}, ch, base)), \
                 patch.object(nine, "load_eight", return_value=(base, {}, {})):
                value = inputs(ns, "dev")
                require(value[3]["incumbent"]["mode"] == "cohort" and value[3]["incumbent"]["weights"] == ch["weights"], 7); checks += 1
            # Mandatory Large decision policy, separately from mocked old-engine validation.
            pmrun = root / "large_pm"; pmrun.mkdir(); priorrun = root / "prior_pm"; priorrun.mkdir()
            prior_recipe = {"accepted": True, "fingerprint": signature("prior")}; atomic_json(priorrun / "recipe.json", prior_recipe)
            baseline = {"eight_recipe_fingerprint": signature("eight")}
            prior_pm = {"cohort": {"dual": parent_report}, "baseline_preflight": baseline}; atomic_json(priorrun / "pm_receipt.json", prior_pm)
            held = {"recipe_sha256": digest(priorrun / "recipe.json")}
            ns.large_fusion_run = pmrun; ns.incumbent_run = priorrun; ns.query_full_dir = None
            bound = {"consumer_sha256": digest(ROOT / "gpu_large_dense_fusion.py")}
            report = {"accepted": False}
            fake = argparse.Namespace(binding=lambda: ({}, bound), incumbent=lambda policy, supplied: (priorrun, prior_recipe, held, {}, {}),
                large_completed=lambda folder: (dict(report), {}), validate_fusion=lambda *x: None)
            with patch.object(this, "runner", return_value=fake), patch.object(this, "parent_record", return_value=expected), \
                 patch.object(this, "publication"), patch.object(large, "receipt_for", return_value={"sealed": True}):
                fails(lambda: decision(ns)); checks += 1
                for eligible, accepted in ((False, False), (True, False), (True, True)):
                    report["accepted"] = eligible
                    pm = {"version": 1, **bound, "fusion_accepted": accepted, "new_grid_executed": eligible, "test_exported": accepted,
                        "incumbent": held, "baseline_preflight": baseline, "large": dict(report),
                        **{k: False for k in ("audit_used", "test_tuning", "public_tuning", "network_used", "submitted", "kaggle_measured")}}
                    if eligible:
                        lr = {"accepted": accepted, "fingerprint": signature("large"), "weights": {"sparse": 1., "large": float(accepted)},
                            "best": {"large": float(accepted)}, "dev_recall_at_10": .6 if accepted else .5}
                        atomic_json(pmrun / "recipe.json", lr); atomic_json(pmrun / "dev_receipt.json", {"sealed": True})
                        pm.update(trials=4, recipe_sha256=digest(pmrun / "recipe.json"), recipe_fingerprint=lr["fingerprint"],
                            weights=lr["weights"], large_weight=lr["best"]["large"], dev_recall_at_10=lr["dev_recall_at_10"])
                    atomic_json(pmrun / "pm_receipt.json", pm)
                    require(decision(ns)[0]["large_accepted"] is accepted, 7); checks += 1
                    bad = {**pm, "test_exported": not accepted}; atomic_json(pmrun / "pm_receipt.json", bad)
                    fails(lambda: decision(ns)); checks += 1
    emit(self_test_passed=1, checks=checks, real_grid_executed=0, real_test_executed=0, model_loaded=0, network_used=0)

if __name__ == "__main__": sys.exit(main())
