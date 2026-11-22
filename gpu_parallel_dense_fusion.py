"""Predeclared dual + query-full E5 additions to the frozen accepted eight sources.

    python -B gpu_parallel_dense_fusion.py self-test
    python -B gpu_parallel_dense_fusion.py <all gpu_nine_dual_fusion.py eight-source paths> \
      [--dual-scores D --dual-selection S --dual-parity P] \
      [--query-full-scores Q --query-full-selection S --query-full-parity P] --run-dir NEW dev
    # SAME command/paths with TEST score NPZs and terminal subcommand test.

Plan GPU_PARALLEL_DENSE_PLAN.json plus GPU_PARALLEL_GRID_AMENDMENT.json (both SHAs pinned
below; the amendment supersedes ONLY the added-weight grid). All eight weights stay fixed.
Each optional source is supplied as a scores/selection/parity triple. Dual weight is
the OUTER and query-full the INNER loop over {0,1,2,4}: 16 trials if both are
eligible, 4 if one is. The earliest trial wins ties; (0,0) must reproduce .711
exactly. Acceptance needs strictly more than .711. Rejected recipes cannot export
test. No audit, no test tuning, no public-score tuning. This is dev, not Kaggle.

Per-kind contract: the standard glf.load_extra NPZ plus model_sha256 == checkpoint.
The scoring_config has the gpu_nine_dual_fusion.py dual keys, with kind
e5_dual_gradcache or e5_query_full_gradcache, and per-kind engine/plan/parity-amendment
SHAs. Selection history[0] must be that kind's ACTUAL fresh epoch0 (dual: all-fresh
products; query-full: fresh query + frozen products). The candidate gate requires
selected > epoch0, an integer pool gap <= 4/2000 and the retained portability policy.
query_full contract read from gpu_e5_query_full.py: product_identity_only, exact frozen-product SHA,
product parity {1,1,0}. Errors: 2 CLI, 3 missing/unknown interface, 4 overwrite/rejected,
7 provenance/contract mismatch. Numeric stdout only.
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
import numpy as np
import gpu_nine_dual_fusion as nine
from gpu_experiment import atomic_json, digest, emit, read_json, require, signature

ROOT = Path(__file__).resolve().parent
eight, glf = nine.eight, nine.glf
VERSION = 1
GRID = (0., 1., 2., 4.)  # GPU_PARALLEL_GRID_AMENDMENT.json added_weight_grid
BASELINE = nine.BASELINE
TERMS = nine.TERMS
NDEV, NTEST, WIDTH, CATALOG = nine.NDEV, nine.NTEST, nine.WIDTH, nine.CATALOG
OFFICIAL = nine.OFFICIAL
PORTABILITY_POLICY, MINIMUM_ROW_COSINE = nine.PORTABILITY_POLICY, nine.MINIMUM_ROW_COSINE
METRIC_GROUPS = ("frozen_metrics", "fresh_query_frozen_product_metrics", "fresh_product_metrics")
PLAN_FILE = "GPU_PARALLEL_DENSE_PLAN.json"
PLAN_SHA = "689df4e6c0ff719edc1f9c0f90ac73e4c1f75861c71b11517c4c1bd2f303d150"
AMENDMENT_FILE = "GPU_PARALLEL_GRID_AMENDMENT.json"
AMENDMENT_SHA = "cc04c68d8d76bd760a0436793c35b75fade4a0aa3d1753546a6ac284891b7976"
SOURCES = ("dual", "query_full")  # order = loop order (dual outer)
# frozen_products.npy SHA in the PM-verified input_manifest.json (56d7ba8b...).
FROZEN_PRODUCTS_SHA = "0d57d7d3eaf85cec9e7fa8b51ff3a48940dabb1c4744778dbd7ccc4224f2c8ee"
ORIGINAL_DATASET_PLAN_SHA = "b718d280b6992862aa095cd0514d0ae8edfdcfda38f5ecd3f7168ef161f06079"
IDENTITY_PRODUCT_PARITY = {"mean_cosine": 1., "min_cosine": 1., "max_abs_diff": 0.}
SPECS = {
    "dual": {"kind": "e5_dual_gradcache", "engine": "gpu_e5_dual.py", "plan": "GPU_E5_DUAL_PLAN.json",
        "parity_amendment": "GPU_E5_DUAL_PARITY_AMENDMENT.json", "updates": 750, "epochs": 3,
        "epoch0": "fresh_product_metrics", "input_fingerprint": nine.INPUT_FINGERPRINT,
        "input_manifest_sha256": nine.INPUT_MANIFEST_SHA, "product_identity_only": False, "pinned": {}, "best_extra": ()},
    # Interface read from gpu_e5_query_full.py export_scores/validate_selection/parity_receipt.
    "query_full": {"kind": "e5_query_full_gradcache", "engine": "gpu_e5_query_full.py",
        "plan": "GPU_E5_QUERY_FULL_PLAN.json", "parity_amendment": "GPU_E5_DUAL_PARITY_AMENDMENT.json",
        "updates": 750, "epochs": 3, "epoch0": "fresh_query_frozen_product_metrics",
        "input_fingerprint": nine.INPUT_FINGERPRINT, "input_manifest_sha256": nine.INPUT_MANIFEST_SHA,
        "product_identity_only": True, "best_extra": ("dev_vectors_sha256",),
        "pinned": {"input_manifest_sha256": nine.INPUT_MANIFEST_SHA,
            "frozen_products_sha256": FROZEN_PRODUCTS_SHA, "original_dataset_plan_sha256": ORIGINAL_DATASET_PLAN_SHA}},
}


def code_hashes():
    return {**nine.code_hashes(), Path(__file__).name: digest(Path(__file__)), PLAN_FILE: digest(ROOT / PLAN_FILE),
        AMENDMENT_FILE: digest(ROOT / AMENDMENT_FILE)}


def plan_binding():
    require((ROOT / PLAN_FILE).is_file() and (ROOT / AMENDMENT_FILE).is_file(), 3)
    amendment = read_json(ROOT / AMENDMENT_FILE)
    require(digest(ROOT / PLAN_FILE) == PLAN_SHA and digest(ROOT / AMENDMENT_FILE) == AMENDMENT_SHA
        and amendment["original_parallel_plan_sha256"] == PLAN_SHA
        and amendment["added_weight_grid"] == list(GRID), 7)
    return {"plan_sha256": PLAN_SHA, "grid_amendment_sha256": AMENDMENT_SHA}


def combos(present):
    grid = lambda n: GRID if n in present else (0.,)
    return [(d, q) for d in grid("dual") for q in grid("query_full")]


def source_hashes(spec):
    # Only the dual epoch rule (epoch3 iff epoch2 strictly beats epoch1) is implemented.
    require(all(v is not None for v in spec.values()) and spec["epochs"] == 3, 3)
    names = (spec["engine"], spec["plan"], spec["parity_amendment"])
    require(all((ROOT / n).is_file() for n in names), 3)
    hashes = {n: digest(ROOT / n) for n in names}
    # The engine must pin exactly this plan and parity amendment (read as text; no import).
    text = (ROOT / spec["engine"]).read_text(encoding="utf-8").splitlines()
    require(f'PLAN_SHA = "{hashes[spec["plan"]]}"' in text
        and f'PARITY_AMENDMENT_SHA = "{hashes[spec["parity_amendment"]]}"' in text, 7)
    return hashes


def source_identity(name, meta, fusion, catalog_order):
    spec = SPECS[name]; sources = source_hashes(spec)
    cfg = json.loads(meta["scoring_config_json"])
    require(cfg["kind"] == spec["kind"] and type(cfg["version"]) is int and cfg["version"] == 1
        and cfg["model"] == eight.e5.MODEL and cfg["revision"] == eight.e5.REVISION
        and cfg["base_weights_sha256"] == eight.e5.WEIGHTS_SHA
        and cfg["code_sha256"] == sources[spec["engine"]]
        and cfg["plan_sha256"] == sources[spec["plan"]]
        and type(cfg["selected_epoch"]) is int and 1 <= cfg["selected_epoch"] <= spec["epochs"]
        and eight.sha_value(meta["checkpoint_sha256"])
        and cfg["selected_checkpoint_sha256"] == meta["checkpoint_sha256"] != eight.e5.WEIGHTS_SHA
        and cfg["input_fingerprint"] == spec["input_fingerprint"]
        and cfg["pool_fingerprint"] == fusion["pool_fingerprint"]
        and cfg["catalog_order_sha256"] == catalog_order and cfg["similarity"] == "cosine"
        and all(eight.sha_value(cfg[k]) for k in
            ("amendment_fingerprint", "selection_receipt_sha256", "epoch0_parity_sha256"))
        and cfg["parity_amendment_sha256"] == sources[spec["parity_amendment"]]
        and all(cfg[k] == v for k, v in spec["pinned"].items())
        and meta["data_hashes"] == fusion["source_hashes"], 7)
    return {"kind": spec["kind"], "metadata": meta, "source_hashes": sources}


def parity_identity(name, path, meta, identity):
    spec = SPECS[name]; sources = source_hashes(spec)
    require(path is not None and Path(path).is_file(), 3)
    before = digest(path); parity = read_json(path)
    cfg = json.loads(meta["scoring_config_json"]); fn = nine.finite_number
    require(before == digest(path) == cfg["epoch0_parity_sha256"]
        and type(parity["version"]) is int and parity["version"] == 2 and parity["accepted"] is True
        and type(parity["products_checked"]) is int and parity["products_checked"] == CATALOG
        and type(parity["dev_checked"]) is int and parity["dev_checked"] == 2000
        and parity["identity_fingerprint"] == signature(identity)
        and parity["parity_amendment_sha256"] == cfg["parity_amendment_sha256"]
        == sources[spec["parity_amendment"]]
        and parity["portability_policy"] == PORTABILITY_POLICY
        and fn(parity["minimum_row_cosine"], 0., 1.) and parity["minimum_row_cosine"] == MINIMUM_ROW_COSINE
        and all(nine.valid_metrics(parity[g]) for g in METRIC_GROUPS)
        and parity.get("product_identity_only", False) is spec["product_identity_only"], 7)
    if spec["product_identity_only"]:  # frozen products: exact file identity, never re-encoded
        require(parity["product_parity"] == IDENTITY_PRODUCT_PARITY
            and parity["fresh_query_frozen_product_metrics"] == parity["fresh_product_metrics"]
            and all(parity[k] == spec["pinned"][k] for k in ("frozen_products_sha256", "original_dataset_plan_sha256")), 7)
    for group in ("query_parity", "product_parity"):
        v = parity[group]
        require(isinstance(v, dict) and set(v) == {"mean_cosine", "min_cosine", "max_abs_diff"}
            and fn(v["mean_cosine"], PORTABILITY_POLICY["min_mean_cosine"], 1.)
            and v["mean_cosine"] > PORTABILITY_POLICY["min_mean_cosine"]
            and fn(v["min_cosine"], MINIMUM_ROW_COSINE, v["mean_cosine"])
            and fn(v["max_abs_diff"], 0., PORTABILITY_POLICY["max_abs_diff"])
            and v["max_abs_diff"] < PORTABILITY_POLICY["max_abs_diff"], 7)
    # .002 == four dev hits; integer comparison as in gpu_nine_dual_fusion.py.
    hits = {g: int(round(parity[g]["pool_r10"] * 2000)) for g in METRIC_GROUPS}
    require(all(abs(parity[g]["pool_r10"] - hits[g] / 2000) <= 1e-12 for g in METRIC_GROUPS)
        and all(abs(hits[g] - hits["frozen_metrics"]) <= 4 for g in METRIC_GROUPS[1:]), 7)
    return parity, {"epoch0_parity_sha256": before, "parity_amendment_sha256": cfg["parity_amendment_sha256"],
        "identity_fingerprint": signature(identity), "epoch0_metrics": parity[spec["epoch0"]]}


def selection_identity(name, path, meta, parity_path):
    spec = SPECS[name]
    require(path is not None and Path(path).is_file(), 3)
    before = digest(path); selection = read_json(path)
    cfg = json.loads(meta["scoring_config_json"])
    require(before == digest(path) == cfg["selection_receipt_sha256"]
        and selection["accepted"] is True and selection["audit_used"] is False
        and selection["selection_biased_dev"] is True
        and type(selection["fixed_schedule_updates"]) is int
        and selection["fixed_schedule_updates"] == spec["updates"], 7)
    identity = selection["identity"]
    require(identity["code_sha256"] == cfg["code_sha256"] and identity["plan_sha256"] == cfg["plan_sha256"]
        and identity["input_fingerprint"] == cfg["input_fingerprint"] == spec["input_fingerprint"]
        and identity["input_manifest_sha256"] == spec["input_manifest_sha256"]
        and identity["base_weights_sha256"] == cfg["base_weights_sha256"]
        and identity["amendment_fingerprint"] == cfg["amendment_fingerprint"]
        and all(identity[k] == v for k, v in spec["pinned"].items()), 7)
    parity, proof = parity_identity(name, parity_path, meta, identity)
    require(selection["epoch0_parity_sha256"] == cfg["epoch0_parity_sha256"] == proof["epoch0_parity_sha256"]
        and selection["parity_amendment_sha256"] == cfg["parity_amendment_sha256"]
        == proof["parity_amendment_sha256"], 7)
    history = selection["history"]
    require(isinstance(history, list) and len(history) in (3, 4)
        and all(nine.valid_metrics(h) for h in history)
        and history[0] == parity[spec["epoch0"]]  # actual fresh epoch0 of THIS kind
        and (len(history) == 4) == (history[2]["pool_r10"] > history[1]["pool_r10"]), 7)
    chosen = max(range(len(history)), key=lambda i: history[i]["pool_r10"])
    require(type(selection["selected_epoch"]) is int and chosen == selection["selected_epoch"]
        == cfg["selected_epoch"] and chosen > 0 and history[chosen]["pool_r10"] > history[0]["pool_r10"]
        and selection["checkpoint_sha256"] == meta["checkpoint_sha256"] == cfg["selected_checkpoint_sha256"]
        and isinstance(selection["best"], dict) and set(selection["best"]) == {"epoch", *history[chosen],
            "checkpoint_sha256", *spec["best_extra"]}
        and selection["best"] == {"epoch": chosen, **history[chosen], "checkpoint_sha256": meta["checkpoint_sha256"],
            **{k: selection["best"][k] for k in spec["best_extra"]}}
        and all(eight.sha_value(selection["best"][k]) for k in spec["best_extra"]), 7)
    out = {"selection_receipt_sha256": before, "selected_epoch": chosen,
        "checkpoint_sha256": meta["checkpoint_sha256"], "identity_fingerprint": signature(identity),
        "epoch0_parity": proof}
    if spec["best_extra"]: out.update(best_dev_proof(Path(path).parent, selection["best"], meta["checkpoint_sha256"]))
    return out


def best_dev_proof(folder, best, checkpoint):
    """query_full: selected dev vectors = sibling best_dev.npy, by file digest only (arrays never loaded)."""
    vectors, manifest = folder / "best_dev.npy", folder / "checkpoint_manifest.json"
    require(vectors.is_file() and manifest.is_file(), 3)
    before = digest(manifest); files = read_json(manifest)["files"]
    require(before == digest(manifest) and isinstance(files, dict)
        and files.get("best_dev.npy") == {"size": vectors.stat().st_size, "sha256": digest(vectors)}
        and files["best_dev.npy"]["sha256"] == best["dev_vectors_sha256"]
        and isinstance(files.get("best_encoder.pt"), dict) and files["best_encoder.pt"].get("sha256") == checkpoint, 7)
    # Only the stable selected-vectors record is split-independent; the whole manifest changes after test export.
    return {"dev_vectors_sha256": best["dev_vectors_sha256"], "best_dev_record": dict(files["best_dev.npy"])}


def present(args):
    out = []
    for name in SOURCES:
        paths = [getattr(args, f"{name}_{k}", None) for k in ("scores", "selection", "parity")]
        require(all(p is None for p in paths) or all(p is not None for p in paths), 2)
        if paths[0] is not None: out.append(name)
    require(out, 2)
    return tuple(out)


def inputs(args, split):
    binding = plan_binding()
    base, old_dev, identity = nine.load_eight(args)
    pool, ids, terms, provenance, receipt, _ = eight.inputs(args, split)
    require(provenance == base["provenance"] and tuple(terms) == TERMS
        and pool.shape == (NDEV if split == "dev" else NTEST, WIDTH), 7)
    if split == "dev": require(receipt == old_dev["inputs"], 7)
    fusion = base["provenance"]["seven"]["provenance"]["base"]["provenance"]["fusion"]
    pool_meta = read_json(args.pool_run / "pool.json")
    body = dict(pool_meta); fingerprint = body.pop("fingerprint")
    require(signature(body) == fingerprint == fusion["pool_fingerprint"], 7)
    terms, added, files, manifests = dict(terms), {}, {}, {}
    for name in present(args):
        path = getattr(args, f"{name}_scores"); require(path.is_file(), 3)
        before = digest(path)
        source, scores, meta = glf.load_extra(path, ids, fusion["source_hashes"])
        require(before == digest(path) and np.array_equal(source, pool), 7)
        with np.load(path, allow_pickle=False) as z:
            require("model_sha256" in z.files and str(z["model_sha256"]) == meta["checkpoint_sha256"], 7)
        added[name] = source_identity(name, meta, fusion, pool_meta["order_sha256"]["catalog"])
        added[name]["selection"] = selection_identity(name, getattr(args, f"{name}_selection"),
            meta, getattr(args, f"{name}_parity"))
        files[name] = before
        if SPECS[name]["best_extra"]:  # split-specific evidence only
            manifests[name] = digest(Path(getattr(args, f"{name}_selection")).parent / "checkpoint_manifest.json")
        terms[name] = glf.align(pool, source, glf.source_rrf(source, scores))
    checkpoints = [a["metadata"]["checkpoint_sha256"] for a in added.values()]
    require(len(set(checkpoints)) == len(checkpoints), 7)
    provenance = {"eight": identity, "sources": added, **binding, "code_hashes": code_hashes()}
    return pool, ids, terms, provenance, {"eight": receipt, "files_sha256": files, "checkpoint_manifests_sha256": manifests,
        "query_order_sha256": signature(list(ids)), "pool_sha256": signature(pool.tolist())}


def search(pool, terms, labels, fixed):
    found = tuple(n for n in SOURCES if n in terms)
    require(found and set(fixed) == set(TERMS) and set(terms) == {*TERMS, *found}, 7)
    trials = [{"dual": d, "query_full": q, "dev_recall_at_10": glf.recall(glf.fuse(
        pool, terms, {**fixed, "dual": d, "query_full": q}), labels)} for d, q in combos(found)]
    return found, trials, max(trials, key=lambda t: t["dev_recall_at_10"])  # max keeps earliest


def validate_recipe(recipe, current=None):
    body = dict(recipe); fingerprint = body.pop("fingerprint", None)
    require(fingerprint is not None and signature(body) == fingerprint and body["version"] == VERSION
        and body["offset"] == glf.OFFSET == 30 and body["grid"] == list(GRID)
        and {k: body[k] for k in ("plan_sha256", "grid_amendment_sha256")} == plan_binding()
        == {k: body["provenance"][k] for k in ("plan_sha256", "grid_amendment_sha256")}
        and body["code_hashes"] == code_hashes() == body["provenance"]["code_hashes"]
        and body["audit_used"] is False and body["test_tuning"] is False and body["public_tuning"] is False
        and body["selection_biased_dev"] is True and body["base_weights_frozen"] is True, 7)
    base, found, trials = body["provenance"]["eight"], tuple(body["sources"]), body["trials"]
    require(found and found == tuple(n for n in SOURCES if n in found) == tuple(body["provenance"]["sources"])
        and set(base["weights"]) == set(TERMS) and base["dev_recall_at_10"] == BASELINE
        and [(t["dual"], t["query_full"]) for t in trials] == combos(found)
        and all(set(t) == {"dual", "query_full", "dev_recall_at_10"}
            and nine.finite_number(t["dev_recall_at_10"], 0., 1.) for t in trials)
        and trials[0]["dev_recall_at_10"] == BASELINE, 7)
    best = max(trials, key=lambda t: t["dev_recall_at_10"])
    accepted = best["dev_recall_at_10"] > BASELINE
    require(body["best"] == best and body["dev_recall_at_10"] == best["dev_recall_at_10"]
        and body["weights"] == {**base["weights"], "dual": best["dual"], "query_full": best["query_full"]}
        and body["accepted"] is accepted and body["rejected"] is (not accepted)
        and all(body["provenance"]["sources"][n]["source_hashes"] == source_hashes(SPECS[n]) for n in found), 7)
    if current is not None: require(base == current, 7)
    return fingerprint


def receipt_for(recipe):
    return {"recipe_fingerprint": recipe["fingerprint"], "sources": recipe["sources"], "trials": recipe["trials"],
        "best": recipe["best"], "queries": NDEV, "inputs": recipe["dev_inputs"], "accepted": recipe["accepted"],
        "rejected": recipe["rejected"], "base_dev_recall_at_10": BASELINE, **plan_binding(),
        "selection_biased_dev": True, "audit_used": False, "test_tuning": False, "public_tuning": False}


def dev(args):
    require(not args.run_dir.exists() or not any(args.run_dir.iterdir()), 4)
    pool, ids, terms, provenance, receipt = inputs(args, "dev")
    common, catalog, train, _, splits = eight.seven.mf.ge.common_data(args, test=False)
    rows = [train[int(i)] for i in splits[1]]
    require(len(rows) == NDEV and [str(r["query_id"]) for r in rows] == list(ids), 7)
    labels = common.gold_indices(catalog, rows)
    found, trials, best = search(pool, terms, labels, provenance["eight"]["weights"])
    require(trials[0]["dev_recall_at_10"] == BASELINE, 7)
    accepted = best["dev_recall_at_10"] > BASELINE
    recipe = {"version": VERSION, "offset": 30, "grid": list(GRID), "sources": list(found),
        **plan_binding(), "base_weights_frozen": True,
        "weights": {**provenance["eight"]["weights"], "dual": best["dual"], "query_full": best["query_full"]},
        "dev_recall_at_10": best["dev_recall_at_10"], "accepted": accepted, "rejected": not accepted,
        "trials": trials, "best": best, "provenance": provenance, "code_hashes": code_hashes(),
        "dev_inputs": receipt, "selection_biased_dev": True, "audit_used": False,
        "test_tuning": False, "public_tuning": False}
    recipe["fingerprint"] = signature(recipe); validate_recipe(recipe)
    atomic_json(args.run_dir / "recipe.json", recipe)
    atomic_json(args.run_dir / "dev_receipt.json", receipt_for(recipe))
    emit(recipe_frozen=1, trials=len(trials), accepted=int(accepted), rejected=int(not accepted),
        dual_weight=best["dual"], query_full_weight=best["query_full"],
        base_dev_recall_at_10=BASELINE, best_dev_recall_at_10=best["dev_recall_at_10"])


def test(args):
    names = ("predictions.csv", OFFICIAL, "prediction_receipt.json")
    require(not any((args.run_dir / n).exists() for n in names), 4)
    recipe = read_json(args.run_dir / "recipe.json")
    _, _, identity = nine.load_eight(args); fingerprint = validate_recipe(recipe, identity)
    require(recipe["accepted"] is True, 4)
    require(read_json(args.run_dir / "dev_receipt.json") == receipt_for(recipe), 7)
    pool, ids, terms, provenance, receipt = inputs(args, "test")
    require(provenance == recipe["provenance"], 7)
    top = glf.fuse(pool, terms, recipe["weights"])
    common, catalog, _, rows, _ = eight.seven.mf.ge.common_data(args, test=True)
    require(len(rows) == NTEST and len(catalog) == CATALOG and len(set(ids)) == NTEST
        and [str(r["query_id"]) for r in rows] == list(ids) and top.shape == (NTEST, 10), 7)
    with tempfile.TemporaryDirectory(prefix=".parallel_export_", dir=args.run_dir) as temporary:
        directory = Path(temporary); target = directory / "predictions.csv"
        with contextlib.redirect_stdout(io.StringIO()): common.submit(catalog, rows, top, target)
        eight.seven.validate_csv(target, catalog, rows)
        shutil.copyfile(target, directory / OFFICIAL)
        require(digest(target) == digest(directory / OFFICIAL), 7)
        proof = {"recipe_fingerprint": fingerprint, "weights": recipe["weights"], "base_weights_frozen": True,
            **plan_binding(), "eight_recipe_fingerprint": identity["recipe_fingerprint"],
            "eight_recipe_sha256": identity["recipe_sha256"], "provenance": provenance,
            "checkpoint_sha256": {n: v["metadata"]["checkpoint_sha256"] for n, v in provenance["sources"].items()},
            "csv_sha256": digest(target), "csv_files": {n: digest(directory / n) for n in names[:2]},
            "rows": NTEST, "items_per_row": 10, "inputs": receipt, "gold_used": False,
            "test_tuning": False, "audit_used": False, "public_tuning": False, "kaggle_claim": False}
        atomic_json(directory / "prediction_receipt.json", proof)
        for name in names:
            require(not (args.run_dir / name).exists(), 4)
            os.rename(directory / name, args.run_dir / name)
    emit(prediction_complete=1, rows=NTEST)


def parser_for():
    p = nine.parser_for(); p.description = __doc__
    flags = ("--query-full-scores", "--query-full-selection", "--query-full-parity")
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
        require(args.chunk > 0, 2)
        if args.command != "self-test":
            required = ("run_dir", "pool_run", "words_run", "category_run", "ce_scores", "ltr_scores",
                "e5_scores", "tree_scores", "addition_scores", "eight_fusion_run")
            require(all(getattr(args, n) is not None for n in required), 2)
            found = present(args)
            glf.check_paths(args)
            for source in (args.base_fusion_run, args.seven_fusion_run, args.eight_fusion_run):
                require(args.run_dir != source and source not in args.run_dir.parents
                    and args.run_dir not in source.parents, 2)
            extra = [getattr(args, f"{n}_{k}") for n in found for k in ("scores", "selection", "parity")]
            for source in (args.e5_scores, args.tree_scores, args.addition_scores, args.selection_receipt, *extra):
                require(not source.is_relative_to(args.run_dir), 2)
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=4): args.func(args)
        return 0
    except KeyboardInterrupt: emit(interrupted=1); return 130
    except Exception as error:
        code = getattr(error, "code", 1); emit(error_code=code); return code


# ------------------------------------------------------------------ self-test
def self_test(args):
    import csv
    import importlib
    from unittest.mock import patch
    checks = 0
    def fails(fn, code=7):
        try: fn()
        except Exception as error: require(getattr(error, "code", None) == code, 7)
        else: require(False, 7)
    # ---- real files, read-only: plan pin, live dual hashes agree with nine, fail-closed spec gaps
    require(plan_binding() == {"plan_sha256": PLAN_SHA, "grid_amendment_sha256": AMENDMENT_SHA}
        and GRID == (0., 1., 2., 4.) and source_hashes(SPECS["dual"]) == nine.engine_hashes()
        and source_hashes(SPECS["query_full"])["GPU_E5_QUERY_FULL_PLAN.json"] != source_hashes(SPECS["dual"])["GPU_E5_DUAL_PLAN.json"], 7); checks += 1
    with patch(__name__ + ".GRID", nine.GRID): fails(plan_binding)  # previous grid no longer binds
    checks += 1
    for constant in ("AMENDMENT_SHA", "PLAN_SHA"):  # stale/other amendment or plan SHA rejects
        with patch(__name__ + "." + constant, signature("stale")): fails(plan_binding)
        checks += 1
    for change, code in (({"plan": None}, 3), ({"epochs": 4}, 3), ({"engine": "missing_engine.py"}, 3),
            ({"plan": "GPU_E5_DUAL_PLAN.json"}, 7), ({"parity_amendment": "GPU_E5_QUERY_FULL_PLAN.json"}, 7)):
        with patch.dict(SPECS["query_full"], change): fails(lambda: source_hashes(SPECS["query_full"]), code)
        checks += 1
    # Producer best-record shape: keys of each engine's state["best"]={...} == this kind's spec.
    import re
    for name in SOURCES:
        source = (ROOT / SPECS[name]["engine"]).read_text(encoding="utf-8")
        lines = [l for l in source.splitlines() if 'state["best"]={' in l]
        text = source.split('state["best"]={', 1)[1].split("}", 1)[0]
        keys = set(re.findall(r'"([a-z0-9_]+)":', text)) - {"epoch"}
        require(len(lines) == 1 and "**metrics" in text and keys == {"checkpoint_sha256", *SPECS[name]["best_extra"]}, 7); checks += 1
    # ---- grid order and tie rule
    require(combos(SOURCES) == [(d, q) for d in GRID for q in GRID] and len(combos(SOURCES)) == 16
        and combos(("dual",)) == [(w, 0.) for w in GRID] and combos(("query_full",)) == [(0., w) for w in GRID], 7); checks += 1
    pool = np.arange(24, dtype=np.int32).reshape(2, 12)
    base_terms = {n: glf.rank_term(np.tile(np.arange(12), (2, 1))) for n in TERMS}
    fixed = {n: .1 for n in TERMS}; fixed["sparse"] = 1.
    scores = np.zeros(pool.shape, np.float32); scores[1, -1] = 1.
    helpful = glf.source_rrf(pool, scores)  # lifts item 23 into row-1 top10 once total added weight > .287
    labels = np.array([0, 23])
    terms = {**base_terms, "dual": helpful, "query_full": helpful}
    found, trials, best = search(pool, terms, labels, fixed)
    require(found == SOURCES and len(trials) == 16 and trials[0]["dev_recall_at_10"] == .5
        and np.array_equal(glf.fuse(pool, terms, {**fixed, "dual": 0., "query_full": 0.}), glf.fuse(pool, base_terms, fixed)), 7); checks += 1
    winners = [t for t in trials if t["dev_recall_at_10"] == 1.]
    require(best == {"dual": 0., "query_full": 1., "dev_recall_at_10": 1.} and winners[0] is best and len(winners) > 1, 7); checks += 1
    _, single, single_best = search(pool, {**base_terms, "dual": helpful}, labels, fixed)
    require(len(single) == 4 and all(t["query_full"] == 0. for t in single) and single_best["dual"] == 1., 7); checks += 1
    tied_terms = {**base_terms, "dual": base_terms["sparse"], "query_full": base_terms["sparse"]}
    _, tied, tied_best = search(pool, tied_terms, labels, fixed)
    require(len(tied) == 16 and tied_best is tied[0] and (tied_best["dual"], tied_best["query_full"]) == (0., 0.), 7); checks += 1
    fails(lambda: search(pool, base_terms, labels, fixed)); checks += 1  # no added source
    fails(lambda: search(pool, terms, labels, {**fixed, "extra": 1.})); checks += 1
    # ---- fabricated per-kind provenance (real live engine/plan hashes, fabricated receipts)
    data = {n: signature(n) for n in eight.e5.DATA}
    catalog_hash = signature("catalog")
    with tempfile.TemporaryDirectory(prefix="parallel_dense_synthetic_") as temporary:
        root = Path(temporary)
        pool_dir = root / "pool"; pool_dir.mkdir()
        pool_body = {"order_sha256": {"catalog": catalog_hash}, "synthetic": True}
        atomic_json(pool_dir / "pool.json", {**pool_body, "fingerprint": signature(pool_body)})
        fusion = {"pool_fingerprint": signature(pool_body), "source_hashes": data}
        def manifest_fixture(fab):  # checkpoint_manifest.json in the engine's write_manifest shape
            folder = fab["selection"].parent; vectors = folder / "best_dev.npy"
            atomic_json(folder / "checkpoint_manifest.json", {"step": 750, "epoch": 2, "files": {
                "best_dev.npy": {"size": vectors.stat().st_size, "sha256": digest(vectors)},
                "best_encoder.pt": {"size": 1, "sha256": fab["sel"]["checkpoint_sha256"]}}})
        def fabricate(name, checkpoint):
            spec = SPECS[name]; hashes = source_hashes(spec); folder = root / name; folder.mkdir()
            identity = {"version": 1, "code_sha256": hashes[spec["engine"]], "plan_sha256": hashes[spec["plan"]],
                "input_fingerprint": spec["input_fingerprint"], "input_manifest_sha256": spec["input_manifest_sha256"],
                "base_weights_sha256": eight.e5.WEIGHTS_SHA, "amendment_fingerprint": signature(name + "-amendment"),
                "parity_amendment_sha256": hashes[spec["parity_amendment"]], **spec["pinned"]}
            metric = {"full_r1": .2285, "full_r10": .5, "full_r200": .909}
            mixed = {**metric, "pool_r10": .511}
            parity = {"version": 2, "accepted": True, "products_checked": 50000, "dev_checked": 2000,
                "identity_fingerprint": signature(identity), "parity_amendment_sha256": hashes[spec["parity_amendment"]],
                "portability_policy": dict(PORTABILITY_POLICY), "minimum_row_cosine": MINIMUM_ROW_COSINE,
                "frozen_metrics": {"full_r1": .229, "full_r10": .4995, "full_r200": .909, "pool_r10": .5105},
                "fresh_query_frozen_product_metrics": mixed,
                "fresh_product_metrics": dict(mixed) if spec["product_identity_only"] else {**metric, "pool_r10": .5115},
                "query_parity": {"mean_cosine": .9999996, "min_cosine": .9999986, "max_abs_diff": .00025},
                "product_parity": dict(IDENTITY_PRODUCT_PARITY) if spec["product_identity_only"]
                    else {"mean_cosine": .9999995, "min_cosine": .999998, "max_abs_diff": .0003}}
            if spec["product_identity_only"]:
                parity.update(product_identity_only=True, frozen_products_sha256=FROZEN_PRODUCTS_SHA,
                    original_dataset_plan_sha256=ORIGINAL_DATASET_PLAN_SHA)
            zero = parity[spec["epoch0"]]
            history = [dict(zero), {**zero, "pool_r10": .6}, {**zero, "pool_r10": .59}]
            selection = {"accepted": True, "audit_used": False, "selection_biased_dev": True,
                "fixed_schedule_updates": spec["updates"], "history": history, "selected_epoch": 1,
                "parity_amendment_sha256": parity["parity_amendment_sha256"], "checkpoint_sha256": checkpoint,
                "best": {"epoch": 1, **history[1], "checkpoint_sha256": checkpoint}, "identity": identity}
            cfg = {"kind": spec["kind"], "version": 1, "model": eight.e5.MODEL, "revision": eight.e5.REVISION,
                "base_weights_sha256": eight.e5.WEIGHTS_SHA, "selected_checkpoint_sha256": checkpoint,
                "selected_epoch": 1, "code_sha256": identity["code_sha256"], "plan_sha256": identity["plan_sha256"],
                "input_fingerprint": spec["input_fingerprint"], "pool_fingerprint": fusion["pool_fingerprint"],
                "catalog_order_sha256": catalog_hash, "similarity": "cosine",
                "amendment_fingerprint": identity["amendment_fingerprint"],
                "parity_amendment_sha256": parity["parity_amendment_sha256"], **spec["pinned"]}
            fab = {"name": name, "par": parity, "sel": selection, "cfg": cfg,
                "parity": folder / "epoch0_comparison.json", "selection": folder / "selection.json"}
            if spec["best_extra"]:  # fabricated zeros, NOT real vectors
                np.save(folder / "best_dev.npy", np.zeros((2, 3), np.float32), allow_pickle=False)
                selection["best"]["dev_vectors_sha256"] = digest(folder / "best_dev.npy"); manifest_fixture(fab)
            fab["meta"] = seal(fab)
            return fab
        def seal(fab, sel=None, par=None, cfg=None, sync=True):
            atomic_json(fab["parity"], fab["par"] if par is None else par)
            body = copy.deepcopy(fab["sel"] if sel is None else sel)
            if sync: body["epoch0_parity_sha256"] = digest(fab["parity"])
            atomic_json(fab["selection"], body)
            config = {**fab["cfg"], "epoch0_parity_sha256": digest(fab["parity"]),
                "selection_receipt_sha256": digest(fab["selection"]), **(cfg or {})}
            return {"checkpoint_sha256": fab["cfg"]["selected_checkpoint_sha256"],
                "scoring_config_json": json.dumps(config, sort_keys=True), "data_hashes": data}
        def verify(fab, kind=None, meta=None, **changes):
            meta = seal(fab, **changes) if meta is None else meta
            source_identity(kind or fab["name"], meta, fusion, catalog_hash)
            return selection_identity(kind or fab["name"], fab["selection"], meta, fab["parity"])
        fabs = {"dual": fabricate("dual", signature("dual-ckpt")), "query_full": fabricate("query_full", signature("qf-ckpt"))}
        for name, fab in fabs.items():
            spec = SPECS[name]; other = "query_full" if name == "dual" else "dual"
            proof = verify(fab)
            require(proof["epoch0_parity"]["epoch0_metrics"] == fab["par"][spec["epoch0"]], 7); checks += 1
            fails(lambda: verify(fab, kind=other)); checks += 1  # per-kind source/plan SHA and kind
            # Per-kind exact best record: dual = base keys; query_full = base + dev_vectors_sha256.
            good_best = fab["sel"]["best"]
            bad_bests = [{**good_best, "unexpected": 1}, {**good_best, "dev_vectors_sha256": signature("x")}] if not spec["best_extra"]                 else [{k: v for k, v in good_best.items() if k != "dev_vectors_sha256"}, {**good_best, "dev_vectors_sha256": "not-hex"},
                    {**good_best, "dev_vectors_sha256": good_best["dev_vectors_sha256"].upper()}, {**good_best, "unexpected": 1}]
            for bad in bad_bests:
                fails(lambda: verify(fab, sel={**fab["sel"], "best": bad})); checks += 1
            if spec["best_extra"]:
                folder = fab["selection"].parent; vectors, manifest = folder / "best_dev.npy", folder / "checkpoint_manifest.json"
                require(proof["dev_vectors_sha256"] == good_best["dev_vectors_sha256"] == digest(vectors)
                    and proof["best_dev_record"] == {"size": vectors.stat().st_size, "sha256": digest(vectors)}
                    and "checkpoint_manifest_sha256" not in json.dumps(proof), 7); checks += 1
                original, saved_manifest = vectors.read_bytes(), manifest.read_bytes()
                # Legitimate dev->test: manifest gains unrelated test entries; provenance must not change.
                grown = json.loads(saved_manifest); grown["files"].update({n: {"size": 7, "sha256": signature(n)}
                    for n in ("test_pool_scores.npz", "test_export.json")}); grown["step"] = 751
                atomic_json(manifest, grown)
                require(verify(fab) == proof and digest(manifest) != digest(fab["selection"].parent / "selection.json"), 7); checks += 1
                manifest.write_bytes(saved_manifest)
                def restore():
                    if vectors.is_dir(): vectors.rmdir()
                    vectors.write_bytes(original); manifest.write_bytes(saved_manifest)
                tampered = original[:-1] + bytes([original[-1] ^ 1])
                vectors.write_bytes(tampered); fails(lambda: verify(fab)); checks += 1  # tampered vectors
                manifest_fixture(fab); fails(lambda: verify(fab)); checks += 1  # manifest re-signed, selection not
                resigned = {**good_best, "dev_vectors_sha256": digest(vectors)}
                manifest.write_bytes(saved_manifest)
                fails(lambda: verify(fab, sel={**fab["sel"], "best": resigned})); checks += 1  # selection re-signed, manifest not
                restore(); vectors.unlink(); fails(lambda: verify(fab), 3); checks += 1  # missing vectors
                restore(); manifest.unlink(); fails(lambda: verify(fab), 3); checks += 1  # missing manifest
                restore(); vectors.unlink(); vectors.mkdir(); fails(lambda: verify(fab), 3); checks += 1  # path not a file
                for change in ({"best_dev.npy": {"size": len(original) + 1, "sha256": digest(vectors.parent / "selection.json")}},
                        {"best_dev.npy": {"size": len(original) + 1, "sha256": good_best["dev_vectors_sha256"]}},
                        {"best_encoder.pt": {"size": 1, "sha256": signature("other-checkpoint")}}, {"best_dev.npy": None}):
                    restore(); body = json.loads(saved_manifest); body["files"].update(change)
                    if change.get("best_dev.npy", 0) is None: body["files"].pop("best_dev.npy")
                    atomic_json(manifest, body); fails(lambda: verify(fab)); checks += 1
                restore(); verify(fab); checks += 1
            mutations = [(k, "invalid") for k in ("kind", "code_sha256", "plan_sha256", "pool_fingerprint",
                "catalog_order_sha256", "selected_checkpoint_sha256", "base_weights_sha256", "input_fingerprint",
                "similarity", "amendment_fingerprint", "selection_receipt_sha256", "epoch0_parity_sha256",
                "parity_amendment_sha256", *spec["pinned"])] + [("selected_epoch", e) for e in (0, 4, True)] + [
                ("version", 2), ("version", True), ("input_fingerprint", signature("other-input")),
                ("code_sha256", source_hashes(SPECS[other])[SPECS[other]["engine"]]),
                ("plan_sha256", source_hashes(SPECS[other])[SPECS[other]["plan"]])]
            for key, value in mutations:
                fails(lambda: verify(fab, cfg={key: value})); checks += 1
            for meta in ({**fab["meta"], "data_hashes": {}}, {**fab["meta"], "checkpoint_sha256": signature("changed")}):
                fails(lambda: verify(fab, meta=meta)); checks += 1
            sel = fab["sel"]; extra = {k: sel["best"][k] for k in spec["best_extra"]}
            for key, value in (("accepted", False), ("audit_used", True), ("selection_biased_dev", False),
                    ("fixed_schedule_updates", 751), ("fixed_schedule_updates", True),
                    ("checkpoint_sha256", signature("wrong")), ("parity_amendment_sha256", signature("wrong"))):
                fails(lambda: verify(fab, sel={**sel, key: value})); checks += 1
            fails(lambda: verify(fab, sel={**sel, "epoch0_parity_sha256": signature("wrong")}, sync=False)); checks += 1
            for key in sel["identity"]:
                changed = copy.deepcopy(sel); changed["identity"][key] = signature("wrong")
                fails(lambda: verify(fab, sel=changed)); checks += 1
            # history[0] must be this kind's ACTUAL fresh epoch0, never the frozen/historical reference.
            for group in ("frozen_metrics", *(() if spec["product_identity_only"] else ("fresh_query_frozen_product_metrics",))):
                changed = copy.deepcopy(sel); changed["history"][0] = dict(fab["par"][group])
                fails(lambda: verify(fab, sel=changed)); checks += 1
            changed = copy.deepcopy(sel); changed["history"].append(dict(changed["history"][2]))
            fails(lambda: verify(fab, sel=changed)); checks += 1
            changed = copy.deepcopy(sel); changed["history"] = changed["history"][:2]
            fails(lambda: verify(fab, sel=changed)); checks += 1
            changed = copy.deepcopy(sel); changed["history"][2] = dict(changed["history"][1])
            changed["selected_epoch"] = changed["best"]["epoch"] = 2  # later tied epoch forbidden
            fails(lambda: verify(fab, sel=changed, cfg={"selected_epoch": 2})); checks += 1
            changed = copy.deepcopy(sel); changed["history"][2]["pool_r10"] = .7; changed["selected_epoch"] = 2
            changed["best"] = {"epoch": 2, **changed["history"][2], "checkpoint_sha256": sel["checkpoint_sha256"], **extra}
            fails(lambda: verify(fab, sel=changed, cfg={"selected_epoch": 2})); checks += 1  # epoch3 required
            changed["history"].append({**changed["history"][0], "pool_r10": .65})
            verify(fab, sel=changed, cfg={"selected_epoch": 2}); checks += 1
            # Candidate gate: no epoch strictly beats epoch0 -> ineligible.
            changed = copy.deepcopy(sel); zero = changed["history"][0]["pool_r10"]
            changed["history"][1]["pool_r10"] = zero; changed["history"][2]["pool_r10"] = zero - .01
            changed["best"] = {"epoch": 1, **changed["history"][1], "checkpoint_sha256": sel["checkpoint_sha256"], **extra}
            fails(lambda: verify(fab, sel=changed)); checks += 1
            changed["selected_epoch"] = 0  # consistently claims epoch0: the gate itself must reject
            changed["best"] = {"epoch": 0, **changed["history"][0], "checkpoint_sha256": sel["checkpoint_sha256"], **extra}
            fails(lambda: selection_identity(name, fab["selection"], seal(fab, sel=changed, cfg={"selected_epoch": 0}), fab["parity"])); checks += 1
            par = fab["par"]
            parity_mutations = [("accepted", False), ("version", 1), ("version", True), ("products_checked", 49999),
                ("dev_checked", True), ("identity_fingerprint", signature("wrong")),
                ("parity_amendment_sha256", signature("wrong")), ("minimum_row_cosine", .9999),
                ("product_identity_only", not spec["product_identity_only"])]
            if spec["product_identity_only"]:
                parity_mutations += [("frozen_products_sha256", signature("wrong")),
                    ("original_dataset_plan_sha256", signature("wrong")),
                    ("product_parity", {"mean_cosine": .9999995, "min_cosine": .999998, "max_abs_diff": .0003}),
                    ("fresh_product_metrics", {**par["fresh_product_metrics"], "pool_r10": .5115})]
            for key, value in parity_mutations:
                fails(lambda: verify(fab, par={**par, key: value})); checks += 1
            if spec["product_identity_only"]:
                fails(lambda: verify(fab, par={k: v for k, v in par.items() if k != "product_identity_only"})); checks += 1
            changed = copy.deepcopy(par); changed["portability_policy"]["max_abs_diff"] = .01
            fails(lambda: verify(fab, par=changed)); checks += 1
            for group in METRIC_GROUPS:
                for value in (float("nan"), float("inf"), -.1, 1.1, True):
                    changed = copy.deepcopy(par); changed[group]["full_r1"] = value
                    fails(lambda: verify(fab, par=changed)); checks += 1
            for group in ("query_parity", "product_parity"):
                for key, value in (("mean_cosine", .9998), ("mean_cosine", .9999), ("min_cosine", .99998),
                        ("max_abs_diff", .0051), ("max_abs_diff", .005), ("max_abs_diff", float("nan")),
                        ("mean_cosine", float("inf")), ("min_cosine", True)):
                    changed = copy.deepcopy(par); changed[group][key] = value
                    fails(lambda: verify(fab, par=changed)); checks += 1
            def boundary(changed):
                return parity_identity(name, fab["parity"], seal(fab, par=changed), fab["sel"]["identity"])
            # query-full fresh groups are one measurement; dual groups are independent.
            together = (METRIC_GROUPS[1:],) if spec["product_identity_only"] else tuple((g,) for g in METRIC_GROUPS[1:])
            for groups in together:
                changed = copy.deepcopy(par)
                def move(value):
                    for g in groups: changed[g]["pool_r10"] = value
                move(.5125); boundary(changed); checks += 1  # 1025 - 1021 = 4 hits: allowed
                move(.5085); boundary(changed); checks += 1  # 1017: -4 hits allowed
                for value in (.513, .508, .51251):  # +5, -5, non-integer hit count
                    move(value); fails(lambda: boundary(changed)); checks += 1
            seal(fab)
        # Generic dual path is equivalent to the CURRENT gpu_nine_dual_fusion.py checks.
        dual = fabs["dual"]
        def both(**changes):
            meta = seal(dual, **changes); outcome = []
            for fn in (lambda: verify(dual, meta=meta), lambda: (nine.dual_identity(meta, fusion, catalog_hash),
                    nine.selection_identity(dual["selection"], meta, dual["parity"]))):
                try: fn(); outcome.append(True)
                except Exception as error: require(getattr(error, "code", None) == 7, 7); outcome.append(False)
            return outcome
        require(both() == [True, True], 7); checks += 1
        for changes in ({"cfg": {"kind": "invalid"}}, {"cfg": {"selected_epoch": 4}},
                {"sel": {**dual["sel"], "fixed_schedule_updates": 751}}, {"par": {**dual["par"], "version": 1}},
                {"par": {**dual["par"], "fresh_product_metrics": {**dual["par"]["fresh_product_metrics"], "pool_r10": .513}}}):
            require(both(**changes) == [False, False], 7); checks += 1
        seal(dual)
        # ---- real glf.load_extra path for both sources, order/pool/model gates
        ids, test_ids = ["synthetic_d0", "synthetic_d1"], ["synthetic_t0", "synthetic_t1"]
        identity = {"recipe_fingerprint": signature("eight"), "recipe_sha256": signature("eight-file"),
            "dev_receipt_sha256": signature("eight-dev"), "weights": fixed, "dev_recall_at_10": .5, "provenance": {}}
        base = {"provenance": {"seven": {"provenance": {"base": {"provenance": {"fusion": fusion}}}}}}
        receipt = {"synthetic": True}
        def write(name, query_ids=None, candidates=None, model="same", drop_model=False):
            fab = fabs[name]; path = root / f"{name}.npz"; ckpt = fab["meta"]["checkpoint_sha256"]
            arrays = dict(pool=pool if candidates is None else candidates, scores=scores,
                query_ids=np.array(ids if query_ids is None else query_ids), checkpoint_sha256=np.array(ckpt),
                model_sha256=np.array(ckpt if model == "same" else model),
                data_hashes_json=np.array(json.dumps(data)), scoring_config_json=np.array(fab["meta"]["scoring_config_json"]))
            if drop_model: arrays.pop("model_sha256")
            np.savez(path, **arrays); return path
        opt = argparse.Namespace(pool_run=pool_dir, **{f"{n}_{k}": None for n in SOURCES for k in ("scores", "selection", "parity")})
        def attach(name):
            setattr(opt, f"{name}_scores", write(name)); setattr(opt, f"{name}_selection", fabs[name]["selection"])
            setattr(opt, f"{name}_parity", fabs[name]["parity"])
        with patch.multiple(__name__, NDEV=2, WIDTH=12), \
             patch.object(nine, "load_eight", return_value=(base, {"inputs": receipt}, identity)), \
             patch.object(eight, "inputs", return_value=(pool, ids, base_terms, base["provenance"], receipt, {})):
            fails(lambda: inputs(opt, "dev"), 2); checks += 1  # no source
            attach("dual"); opt.query_full_scores = write("query_full")
            fails(lambda: inputs(opt, "dev"), 2); checks += 1  # half-specified source
            attach("query_full")
            _, _, actual, prov_actual, _ = inputs(opt, "dev")
            require(set(actual) == {*TERMS, *SOURCES} and tuple(prov_actual["sources"]) == SOURCES
                and all(np.array_equal(actual[n], helpful) for n in SOURCES), 7); checks += 1
            for name in SOURCES:
                for change in ({"query_ids": ids[::-1]}, {"candidates": pool[:, ::-1]},
                        {"model": signature("mutated")}, {"drop_model": True}):
                    setattr(opt, f"{name}_scores", write(name, **change)); fails(lambda: inputs(opt, "dev")); checks += 1
                setattr(opt, f"{name}_scores", write(name))
            # Swapped kinds: each file is checked against its own kind.
            opt.dual_scores, opt.query_full_scores = write("query_full"), write("dual")
            fails(lambda: inputs(opt, "dev")); checks += 1
            qf = fabs["query_full"]; same = fabs["dual"]["meta"]["checkpoint_sha256"]
            qf["cfg"]["selected_checkpoint_sha256"] = qf["sel"]["checkpoint_sha256"] = qf["sel"]["best"]["checkpoint_sha256"] = same
            manifest_fixture(qf); qf["meta"] = seal(qf); attach("dual"); attach("query_full")
            fails(lambda: inputs(opt, "dev")); checks += 1  # identical checkpoint for both kinds
        # ---- real engine exporters on fabricated arrays (CPU; no model, tokenizer or dataset)
        rng = np.random.default_rng(42)
        docs = rng.normal(size=(24, 3)).astype(np.float32); docs /= np.linalg.norm(docs, axis=1, keepdims=True)
        docs.flags.writeable = False  # frozen product vectors are read-only constants
        queries = np.array([[1., 0., 0.], [0., 1., 0.]], np.float32)
        padded = pool.copy(); padded[:, -1] = -1
        products = np.array([f"synthetic_product_{i}" for i in range(24)])
        for name in SOURCES:
            spec = SPECS[name]; engine = importlib.import_module(spec["engine"][:-3]); hashes = source_hashes(spec)
            folder = root / f"engine_{name}"; folder.mkdir()
            (folder / "best_encoder.pt").write_bytes(f"synthetic-{name}-checkpoint-not-a-model".encode())
            checkpoint = digest(folder / "best_encoder.pt")
            catalog_order = engine.signature(products.tolist())
            require(catalog_order == signature(products.tolist()), 7)
            files = {n: {"size": 1, "sha256": signature(n)} for n in ("tokens_dev.npz", "tokens_test.npz", "pool_dev.npz", "pool_test.npz")}
            files["frozen_products.npy"] = {"size": 1, "sha256": FROZEN_PRODUCTS_SHA}
            manifest = {"pool_fingerprint": fusion["pool_fingerprint"], "data_hashes": data, "files": files}
            ident = {"version": 1, "code_sha256": hashes[spec["engine"]], "plan_sha256": hashes[spec["plan"]],
                "input_fingerprint": spec["input_fingerprint"], "input_manifest_sha256": spec["input_manifest_sha256"],
                "base_weights_sha256": engine.WEIGHTS_SHA, "amendment_fingerprint": signature(name + "-engine"),
                "parity_amendment_sha256": hashes[spec["parity_amendment"]], **spec["pinned"]}
            frozen = {"full_r1": .229, "full_r10": .4995, "full_r200": .909, "pool_r10": .5105}
            mixed = {"full_r1": .2285, "full_r10": .5, "full_r200": .909, "pool_r10": .511}
            fresh = mixed if spec["product_identity_only"] else {**mixed, "pool_r10": .5115}
            qpar = {"mean_cosine": .9999996, "min_cosine": .9999986, "max_abs_diff": .00025}
            ppar = dict(IDENTITY_PRODUCT_PARITY) if spec["product_identity_only"] else {"mean_cosine": .9999995, "min_cosine": .999998, "max_abs_diff": .0003}
            parity_sha = engine.parity_receipt(folder, ident, frozen, mixed, fresh, qpar, ppar)
            zero = {"dual": fresh, "query_full": mixed}[name]
            best_extra = {}
            if spec["best_extra"]:  # actual engine best-record shape: digest of best_dev.npy
                engine.save_npy(folder / "best_dev.npy", queries)
                best_extra = {"dev_vectors_sha256": engine.sha(folder / "best_dev.npy")}
            history = [dict(zero), {**zero, "pool_r10": .6}, {**zero, "pool_r10": .59}]
            selection = {"selected_epoch": 1, "checkpoint_sha256": checkpoint, "accepted": True,
                "best": {"epoch": 1, **history[1], "checkpoint_sha256": checkpoint, **best_extra}, "history": history,
                "identity": ident, "selection_biased_dev": True, "audit_used": False, "fixed_schedule_updates": 750,
                "epoch0_parity_sha256": parity_sha, "parity_amendment_sha256": engine.PARITY_AMENDMENT_SHA}
            engine.atomic_json(folder / "selection.json", selection)
            bundle = {"manifest": manifest, "pools": {"dev": padded, "test": padded}, "frozen": {"products": docs},
                "order": {"products": products, "dev": np.array(ids), "test": np.array(test_ids)}}
            exported, proofs = [], []
            for split, order in (("dev", ids), ("test", test_ids)):
                engine.export_scores(folder, split, bundle, queries, docs, selection, ident)
                engine.write_manifest(folder, {"applied": 750, "epoch": 2})  # actual manifest writer
                source, score, meta = glf.load_extra(folder / f"{split}_pool_scores.npz", order, data)
                require(np.array_equal(source, padded) and np.isneginf(score[:, -1]).all(), 7)
                source_identity(name, meta, fusion, catalog_order)
                engine_proof = selection_identity(name, folder / "selection.json", meta, folder / "epoch0_comparison.json")
                require(engine_proof.get("dev_vectors_sha256") == best_extra.get("dev_vectors_sha256"), 7); proofs.append(engine_proof)
                fails(lambda: source_identity("query_full" if name == "dual" else "dual", meta, fusion, catalog_order))
                with np.load(folder / f"{split}_pool_scores.npz", allow_pickle=False) as z:
                    require(str(z["model_sha256"]) == str(z["checkpoint_sha256"]) == checkpoint, 7)
                exported.append(meta); checks += 1
            require(exported[0] == exported[1] and proofs[0] == proofs[1], 7); checks += 1  # dev/test config + provenance identical
            if spec["best_extra"]:  # the engine manifest really changed between dev and test exports
                require("test_pool_scores.npz" in read_json(folder / "checkpoint_manifest.json")["files"], 7); checks += 1
            fails(lambda: engine.export_scores(folder, "dev", bundle, queries, docs,
                {**selection, "checkpoint_sha256": signature("mutated")}, ident)); checks += 1
        # ---- dev/test sealing with fabricated inputs
        prov = {"eight": identity, "sources": {n: {"kind": SPECS[n]["kind"], "metadata": {"checkpoint_sha256": signature(n)},
            "source_hashes": source_hashes(SPECS[n])} for n in SOURCES}, **plan_binding(), "code_hashes": code_hashes()}
        catalog = [{"item_id": str(i)} for i in range(24)]
        class Common:
            def gold_indices(self, catalog, rows): return labels
            def submit(self, catalog, rows, top, path):
                with path.open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.writer(stream); writer.writerow(["query_id"] + [f"item_id_{i}" for i in range(1, 11)])
                    for row, items in zip(rows, top): writer.writerow([row["query_id"]] + [catalog[int(i)]["item_id"] for i in items])
        def fake_data(a, test=False):
            return Common(), catalog, [{"query_id": q} for q in ids], [{"query_id": q} for q in test_ids], ([], np.arange(2), [])
        def run_inputs(use_terms, use_prov):
            return lambda a, split: (pool, ids if split == "dev" else test_ids, dict(use_terms), copy.deepcopy(use_prov), receipt)
        run = argparse.Namespace(run_dir=root / "run16")
        with patch.multiple(__name__, BASELINE=.5, NDEV=2, NTEST=2, WIDTH=12, CATALOG=24), \
             patch(__name__ + ".inputs", side_effect=run_inputs(terms, prov)), \
             patch.object(nine, "load_eight", return_value=({}, {}, identity)), \
             patch.object(eight.seven.mf.ge, "common_data", side_effect=fake_data):
            with contextlib.redirect_stdout(io.StringIO()): dev(run)
            sealed = read_json(run.run_dir / "recipe.json")
            require(len(sealed["trials"]) == 16 and sealed["accepted"] is True and sealed["sources"] == list(SOURCES)
                and [(t["dual"], t["query_full"]) for t in sealed["trials"]] == combos(SOURCES)
                and sealed["weights"] == {**fixed, "dual": 0., "query_full": 1.}
                and sealed["grid"] == [0., 1., 2., 4.] and sealed["grid_amendment_sha256"] == AMENDMENT_SHA
                and {k: sealed["weights"][k] for k in TERMS} == fixed and sealed["trials"][0]["dev_recall_at_10"] == .5, 7); checks += 1
            fails(lambda: dev(run), 4); checks += 1
            def reseal(mutate):
                bad = copy.deepcopy(sealed); mutate(bad); bad.pop("fingerprint"); bad["fingerprint"] = signature(bad); return bad
            for mutate in (lambda r: r["weights"].__setitem__("sparse", 2.),
                    lambda r: r["provenance"]["eight"]["weights"].__setitem__("sparse", 2.),
                    lambda r: r.__setitem__("trials", r["trials"][::-1]),
                    lambda r: r.__setitem__("trials", r["trials"][:4]),
                    lambda r: r.__setitem__("sources", ["query_full", "dual"]),
                    lambda r: r.__setitem__("plan_sha256", signature("other-plan")),
                    lambda r: r.__setitem__("grid", [0., .5, 1.]),
                    lambda r: r.__setitem__("grid", list(nine.GRID)),
                    lambda r: r.__setitem__("grid_amendment_sha256", signature("other-amendment")),
                    lambda r: r["provenance"].__setitem__("grid_amendment_sha256", signature("other-amendment")),
                    lambda r: [t.update(dual=t["dual"] / 4, query_full=t["query_full"] / 4) for t in r["trials"]],
                    lambda r: r.__setitem__("public_tuning", True),
                    lambda r: r.__setitem__("accepted", False),
                    lambda r: r["best"].__setitem__("dual", 2.),
                    lambda r: r["provenance"]["sources"]["query_full"].__setitem__("source_hashes", {})):
                fails(lambda: validate_recipe(reseal(mutate))); checks += 1
            fails(lambda: validate_recipe({**sealed, "offset": 31})); checks += 1  # stale fingerprint
            fails(lambda: validate_recipe(sealed, {**identity, "dev_recall_at_10": .4})); checks += 1  # eight identity changed
            saved = (run.run_dir / "dev_receipt.json").read_bytes()
            changed = json.loads(saved); changed["best"]["query_full"] = 4.
            atomic_json(run.run_dir / "dev_receipt.json", changed); fails(lambda: test(run)); checks += 1
            (run.run_dir / "dev_receipt.json").write_bytes(saved)
            changed_prov = copy.deepcopy(prov); changed_prov["sources"]["dual"]["metadata"] = {}
            with patch(__name__ + ".inputs", side_effect=run_inputs(terms, changed_prov)):
                fails(lambda: test(run)); checks += 1
            with contextlib.redirect_stdout(io.StringIO()): test(run)
            proof = read_json(run.run_dir / "prediction_receipt.json")
            require(proof["grid_amendment_sha256"] == AMENDMENT_SHA == proof["provenance"]["grid_amendment_sha256"]
                and read_json(run.run_dir / "dev_receipt.json")["grid_amendment_sha256"] == AMENDMENT_SHA, 7); checks += 1
            require(proof["gold_used"] is False and proof["public_tuning"] is False and proof["provenance"] == sealed["provenance"]
                and proof["csv_files"][OFFICIAL] == digest(run.run_dir / "predictions.csv"), 7); checks += 1
            fails(lambda: test(run), 4); checks += 1
            run.run_dir = root / "tied"  # tied grid: sealed, rejected, no export
            with patch(__name__ + ".inputs", side_effect=run_inputs(tied_terms, prov)):
                with contextlib.redirect_stdout(io.StringIO()): dev(run)
                rejected = read_json(run.run_dir / "recipe.json")
                require(rejected["rejected"] is True and rejected["best"] == rejected["trials"][0], 7); checks += 1
                fails(lambda: test(run), 4); checks += 1
            run.run_dir = root / "single"  # one eligible source: exactly four trials
            single_prov = {**prov, "sources": {"query_full": prov["sources"]["query_full"]}}
            with patch(__name__ + ".inputs", side_effect=run_inputs({**base_terms, "query_full": helpful}, single_prov)):
                with contextlib.redirect_stdout(io.StringIO()): dev(run)
                one = read_json(run.run_dir / "recipe.json")
                require(len(one["trials"]) == 4 and one["sources"] == ["query_full"] and one["weights"]["dual"] == 0.
                    and one["weights"]["query_full"] == 1.
                    and [t["query_full"] for t in one["trials"]] == [0., 1., 2., 4.], 7); checks += 1
        # ---- invalid CSVs rejected by the reused official validator
        rows = [{"query_id": q} for q in test_ids]
        header = ["query_id"] + [f"item_id_{i}" for i in range(1, 11)]
        good = [["synthetic_t0", *map(str, range(10))], ["synthetic_t1", *map(str, range(10, 20))]]
        def csv_check(lines):
            path = root / "candidate.csv"
            with path.open("w", encoding="utf-8", newline="") as stream: csv.writer(stream).writerows(lines)
            eight.seven.validate_csv(path, catalog, rows)
        csv_check([header, *good]); checks += 1
        for lines in ([header[:-1], *good], [header, good[0]], [header, *good, good[1]], [header, good[1], good[0]],
                [header, good[0], ["synthetic_t1", *map(str, range(10, 19)), "10"]],
                [header, good[0], ["synthetic_t1", *map(str, range(10, 19)), "99"]],
                [header, good[0], good[1][:-1]], [["query_id", "item_id_1"], *good]):
            fails(lambda: csv_check(lines)); checks += 1
    parsed = parser_for().parse_args(["--query-full-scores", "q", "dev", "--dual-scores", "d"])
    require(parsed.query_full_scores == Path("q") and parsed.dual_scores == Path("d") and parsed.func == dev, 7); checks += 1
    emit(self_test_passed=1, checks=checks, engines_interoperable=2)


if __name__ == "__main__": sys.exit(main())
