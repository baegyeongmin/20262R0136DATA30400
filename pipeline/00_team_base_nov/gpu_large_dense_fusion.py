"""Predeclared E5-LARGE addition to the fixed incumbent (GPU_LARGE_FUSION_PLAN.json).

    python -B gpu_large_dense_fusion.py self-test
    python -B gpu_large_dense_fusion.py <eight-source paths> [--incumbent-run COHORT_RUN \
      --dual-*/--query-full-* exactly as the cohort recipe used] \
      --large-scores L/dev_pool_scores.npz --large-selection L/selection.json \
      --large-parity L/epoch0_comparison.json --run-dir NEW dev
    # SAME command with TEST NPZs and terminal subcommand test (only if accepted).

Incumbent (never re-tuned): an ACCEPTED frozen dual+query cohort recipe (validated by the
frozen gpu_parallel_dense_fusion.py) or, if that recipe is rejected or absent, the frozen
eight-source .711 recipe. Large weight grid {0,1,2,4}; weight 0 must reproduce the
incumbent dev Recall@10 exactly; earliest tie; strict gain only. Large eligibility: its own
completed selection strictly beats its actual fresh epoch0. Siblings of selection.json:
best_dev.npy, checkpoint_manifest.json, anchors/derivation.json. Base 768-D substitution is
rejected (kind, model, weights, dimension, derived-vs-provided product SHA, npy metadata).
Hashes and npy headers only; arrays are never decoded. Errors: 2 CLI, 3 missing,
4 overwrite/rejected, 7 provenance/contract mismatch. Numeric stdout only.
"""
from __future__ import annotations

import argparse
import ast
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
import gpu_parallel_dense_fusion as cohort
from gpu_experiment import atomic_json, digest, emit, read_json, require, signature

ROOT = Path(__file__).resolve().parent
nine, eight, glf = cohort.nine, cohort.eight, cohort.glf
VERSION = 1
PLAN_FILE = "GPU_LARGE_FUSION_PLAN.json"
PLAN_SHA = "837afd3792433b780e69a060b912b0c233e636e5d55b419428010ea467589c01"
GRID = (0., 1., 2., 4.)
EIGHT_BASELINE = nine.BASELINE
TERMS = nine.TERMS
NDEV, NTEST, WIDTH, CATALOG = nine.NDEV, nine.NTEST, nine.WIDTH, nine.CATALOG
OFFICIAL = nine.OFFICIAL
ENGINE, ENGINE_PLAN = "gpu_e5_large_query.py", "GPU_E5_LARGE_QUERY_PLAN.json"
KIND = "e5_large_query_full_gradcache"
LARGE_MODEL = "intfloat/e5-large-v2"
LARGE_REVISION = "f169b11e22de13617baa190a028a32f3493550b6"
LARGE_WEIGHTS_SHA = "d741c1a688a6169af0ecb5a047c44645cd992c31e1bf431269f98bba9ae2911a"
DIM = 1024
TOKENIZER_PROOF_SHA = "c4c56ad33331763e129c4c02b65f9efbf98a5a435f07f57a31341c1e5f297fd4"
PROVIDED_BASE_PRODUCTS_SHA = cohort.FROZEN_PRODUCTS_SHA
PROVIDED_BASE_FIT_SHA = "c7f45fa1a4ecde7110860fd1dc07a8d6a648062e5c2b83277df03f456e91540e"
KEY_ROWS = {"products": 50000, "dev": 2000}
VECTOR_SHAPES = {"products": (50000, DIM), "dev": (2000, DIM)}  # patched only by the self-test
SPEC = {"kind": KIND, "engine": ENGINE, "plan": ENGINE_PLAN, "parity_amendment": "GPU_E5_DUAL_PARITY_AMENDMENT.json",
    "updates": 750, "epochs": 3, "epoch0": "fresh_query_frozen_product_metrics",
    "input_fingerprint": nine.INPUT_FINGERPRINT, "input_manifest_sha256": nine.INPUT_MANIFEST_SHA}
PINNED = {"input_manifest_sha256": nine.INPUT_MANIFEST_SHA,
    "original_dataset_plan_sha256": cohort.ORIGINAL_DATASET_PLAN_SHA, "embedding_dimension": DIM,
    "tokenizer_compatibility_sha256": TOKENIZER_PROOF_SHA,
    "provided_base_products_sha256": PROVIDED_BASE_PRODUCTS_SHA, "provided_base_fit_sha256": PROVIDED_BASE_FIT_SHA}
LARGE_SHA_FIELDS = ("derived_products_sha256", "anchor_receipt_sha256", "epoch0_reference_sha256",
    "model_config_sha256", "pristine_parameter_hash", "amendment_fingerprint")


def plan_binding():
    require((ROOT / PLAN_FILE).is_file(), 3)
    plan = read_json(ROOT / PLAN_FILE)
    deps = plan["frozen_dependencies"]
    require(digest(ROOT / PLAN_FILE) == PLAN_SHA and plan["large_grid"]["added_rrf_weights"] == list(GRID)
        and all((ROOT / n).is_file() and digest(ROOT / n) == v for n, v in deps.items())
        and deps["GPU_PARALLEL_DENSE_PLAN.json"] == cohort.PLAN_SHA
        and deps["GPU_PARALLEL_GRID_AMENDMENT.json"] == cohort.AMENDMENT_SHA, 7)
    return {"plan_sha256": PLAN_SHA, "frozen_dependencies": dict(deps)}


def code_hashes():
    return {**cohort.code_hashes(), Path(__file__).name: digest(Path(__file__)), PLAN_FILE: digest(ROOT / PLAN_FILE)}


def engine_pins():
    """Engine/plan SHAs plus the engine's own pinned Large constants (source text; no import)."""
    hashes = cohort.source_hashes(SPEC)
    lines = (ROOT / ENGINE).read_text(encoding="utf-8").splitlines()
    for line in (f'MODEL = "{LARGE_MODEL}"', f'REVISION = "{LARGE_REVISION}"', f'WEIGHTS_SHA = "{LARGE_WEIGHTS_SHA}"',
            f"DIM = {DIM}", f'TOKENIZER_PROOF_SHA = "{TOKENIZER_PROOF_SHA}"'):
        require(line in lines, 7)
    tokenizer_literal(lines)
    return hashes


def tokenizer_literal(lines):
    """The engine's embedded tokenizer-compatibility proof bytes must hash to the pinned SHA."""
    import hashlib
    proof = [l for l in lines if l.startswith("TOKENIZER_PROOF_BYTES = ")]
    require(len(proof) == 1, 7)
    require(hashlib.sha256(ast.literal_eval(proof[0].split(" = ", 1)[1])).hexdigest() == TOKENIZER_PROOF_SHA, 7)


def npy_meta(path):
    """(shape, dtype, size) from the npy header only; array data is never read."""
    with open(path, "rb") as stream:
        version = np.lib.format.read_magic(stream)
        require(version in ((1, 0), (2, 0)), 7)
        reader = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, fortran, dtype = reader(stream)
        offset = stream.tell()
    require(not fortran, 7)
    return tuple(shape), np.dtype(dtype), offset


def npy_size(shape):
    buffer = io.BytesIO()
    np.lib.format.write_array_header_1_0(buffer, {"descr": "<f4", "fortran_order": False, "shape": tuple(shape)})
    return len(buffer.getvalue()) + int(np.prod(shape)) * 4


def large_source_identity(meta, fusion, catalog_order):
    sources = engine_pins(); cfg = json.loads(meta["scoring_config_json"])
    require(cfg["kind"] == KIND and type(cfg["version"]) is int and cfg["version"] == 1
        and cfg["model"] == LARGE_MODEL and cfg["revision"] == LARGE_REVISION
        and cfg["base_weights_sha256"] == LARGE_WEIGHTS_SHA != eight.e5.WEIGHTS_SHA
        and cfg["code_sha256"] == sources[ENGINE] and cfg["plan_sha256"] == sources[ENGINE_PLAN]
        and type(cfg["selected_epoch"]) is int and 1 <= cfg["selected_epoch"] <= 3
        and eight.sha_value(meta["checkpoint_sha256"])
        and cfg["selected_checkpoint_sha256"] == meta["checkpoint_sha256"]
        and meta["checkpoint_sha256"] not in (LARGE_WEIGHTS_SHA, eight.e5.WEIGHTS_SHA)
        and cfg["input_fingerprint"] == SPEC["input_fingerprint"]
        and cfg["pool_fingerprint"] == fusion["pool_fingerprint"]
        and cfg["catalog_order_sha256"] == catalog_order and cfg["similarity"] == "cosine"
        and all(eight.sha_value(cfg[k]) for k in ("selection_receipt_sha256", "epoch0_parity_sha256", *LARGE_SHA_FIELDS))
        and cfg["parity_amendment_sha256"] == sources[SPEC["parity_amendment"]]
        and type(cfg["embedding_dimension"]) is int and all(cfg[k] == v for k, v in PINNED.items())
        # Derived 1024-D LARGE products, never the provided BASE 768-D products.
        and cfg["frozen_products_sha256"] == cfg["derived_products_sha256"] != PROVIDED_BASE_PRODUCTS_SHA
        and meta["data_hashes"] == fusion["source_hashes"], 7)
    return {"kind": KIND, "metadata": meta, "source_hashes": sources}


def anchor_proof(folder, cfg, identity):
    path = folder / "anchors" / "derivation.json"
    require(path.is_file(), 3)
    before = digest(path); receipt = read_json(path); key = receipt["key"]
    files = receipt["files"]
    require(before == digest(path) == cfg["anchor_receipt_sha256"] == identity["anchor_receipt_sha256"]
        and receipt["sealed"] is True and receipt["products_trainable"] is False
        and receipt["derived_by_pristine_encoder"] is True
        and type(key["dimension"]) is int and key["dimension"] == DIM
        and key["product_rows"] == KEY_ROWS["products"] and key["dev_rows"] == KEY_ROWS["dev"]
        and key["pristine_parameter_hash"] == cfg["pristine_parameter_hash"] == identity["pristine_parameter_hash"]
        and key["catalog_order_sha256"] == cfg["catalog_order_sha256"]
        and signature(key["preparation_identity"]) == identity["preparation_identity_fingerprint"]
        and all(identity[k] == v for k, v in key["preparation_identity"].items())
        and set(files) == {"products.npy", "dev_reference.npy"}
        and files["products.npy"]["sha256"] == cfg["derived_products_sha256"]
        and files["dev_reference.npy"]["sha256"] == cfg["epoch0_reference_sha256"]
        and files["products.npy"]["size"] == npy_size(VECTOR_SHAPES["products"])
        and files["dev_reference.npy"]["size"] == npy_size(VECTOR_SHAPES["dev"]), 7)
    return {"anchor_receipt_sha256": before, "files": copy.deepcopy(files)}


def large_parity(path, meta, identity):
    sources = engine_pins(); require(path is not None and Path(path).is_file(), 3)
    before = digest(path); parity = read_json(path); cfg = json.loads(meta["scoring_config_json"])
    fn, groups = nine.finite_number, cohort.METRIC_GROUPS
    require(before == digest(path) == cfg["epoch0_parity_sha256"]
        and type(parity["version"]) is int and parity["version"] == 2 and parity["accepted"] is True
        and parity["product_identity_only"] is True and parity["products_derived_once"] is True
        and parity["products_checked"] == KEY_ROWS["products"] == parity["products_encoded"]
        and type(parity["products_encoded_during_training"]) is int and parity["products_encoded_during_training"] == 0
        and parity["dev_checked"] == KEY_ROWS["dev"] and type(parity["embedding_dimension"]) is int
        and parity["identity_fingerprint"] == signature(identity)
        and parity["parity_amendment_sha256"] == cfg["parity_amendment_sha256"] == sources[SPEC["parity_amendment"]]
        and parity["portability_policy"] == cohort.PORTABILITY_POLICY
        and parity["minimum_row_cosine"] == cohort.MINIMUM_ROW_COSINE
        and parity["product_parity"] == cohort.IDENTITY_PRODUCT_PARITY
        and all(nine.valid_metrics(parity[g]) for g in groups)
        and parity["fresh_query_frozen_product_metrics"] == parity["fresh_product_metrics"]
        and all(parity[k] == cfg[k] for k in ("frozen_products_sha256", "derived_products_sha256", "anchor_receipt_sha256",
            "epoch0_reference_sha256", "tokenizer_compatibility_sha256", "original_dataset_plan_sha256", "embedding_dimension")), 7)
    q = parity["query_parity"]; policy = cohort.PORTABILITY_POLICY
    require(isinstance(q, dict) and set(q) == {"mean_cosine", "min_cosine", "max_abs_diff"}
        and fn(q["mean_cosine"], policy["min_mean_cosine"], 1.) and q["mean_cosine"] > policy["min_mean_cosine"]
        and fn(q["min_cosine"], cohort.MINIMUM_ROW_COSINE, q["mean_cosine"])
        and fn(q["max_abs_diff"], 0., policy["max_abs_diff"]) and q["max_abs_diff"] < policy["max_abs_diff"], 7)
    # Frozen metrics = pristine LARGE reference, not BASE; integer dev2000 hits as in the cohort consumer.
    hits = {g: int(round(parity[g]["pool_r10"] * 2000)) for g in groups}
    require(all(abs(parity[g]["pool_r10"] - hits[g] / 2000) <= 1e-12 for g in groups)
        and all(abs(hits[g] - hits["frozen_metrics"]) <= 4 for g in groups[1:]), 7)
    return parity, before


def large_selection(path, meta, parity_path):
    require(path is not None and Path(path).is_file(), 3)
    before = digest(path); selection = read_json(path); cfg = json.loads(meta["scoring_config_json"])
    identity = selection["identity"]
    require(before == digest(path) == cfg["selection_receipt_sha256"]
        and selection["accepted"] is True and selection["audit_used"] is False
        and selection["selection_biased_dev"] is True and type(selection["fixed_schedule_updates"]) is int
        and selection["fixed_schedule_updates"] == SPEC["updates"] and isinstance(identity, dict)
        and all(identity[k] == cfg[k] for k in ("code_sha256", "plan_sha256", "input_fingerprint", "base_weights_sha256",
            "amendment_fingerprint", "frozen_products_sha256", "derived_products_sha256", "anchor_receipt_sha256",
            "epoch0_reference_sha256", "model_config_sha256", "pristine_parameter_hash", "model", "revision", *PINNED))
        and identity["preparation_identity_fingerprint"] == signature({k: v for k, v in identity.items() if k not in (
            "preparation_identity_fingerprint", "pristine_parameter_hash", "frozen_products_sha256",
            "derived_products_sha256", "epoch0_reference_sha256", "anchor_receipt_sha256")}), 7)
    parity, parity_sha = large_parity(parity_path, meta, identity)
    require(selection["epoch0_parity_sha256"] == cfg["epoch0_parity_sha256"] == parity_sha
        and selection["parity_amendment_sha256"] == cfg["parity_amendment_sha256"], 7)
    history = selection["history"]
    require(isinstance(history, list) and len(history) in (3, 4) and all(nine.valid_metrics(h) for h in history)
        and history[0] == parity["fresh_query_frozen_product_metrics"]  # ACTUAL fresh LARGE epoch0
        and (len(history) == 4) == (history[2]["pool_r10"] > history[1]["pool_r10"]), 7)
    chosen = max(range(len(history)), key=lambda i: history[i]["pool_r10"])
    best = selection["best"]
    require(type(selection["selected_epoch"]) is int and chosen == selection["selected_epoch"] == cfg["selected_epoch"]
        and chosen > 0 and history[chosen]["pool_r10"] > history[0]["pool_r10"]
        and selection["checkpoint_sha256"] == meta["checkpoint_sha256"] == cfg["selected_checkpoint_sha256"]
        and isinstance(best, dict) and set(best) == {"epoch", *history[chosen], "checkpoint_sha256", "dev_vectors_sha256"}
        and best == {"epoch": chosen, **history[chosen], "checkpoint_sha256": meta["checkpoint_sha256"],
            "dev_vectors_sha256": best["dev_vectors_sha256"]} and eight.sha_value(best["dev_vectors_sha256"]), 7)
    folder = Path(path).parent
    vectors = cohort.best_dev_proof(folder, best, meta["checkpoint_sha256"])  # digest + stable manifest record
    shape, dtype, _ = npy_meta(folder / "best_dev.npy")
    require(shape == VECTOR_SHAPES["dev"] and dtype == np.dtype("<f4"), 7)  # LARGE 1024-D best_dev metadata
    anchors = anchor_proof(folder, cfg, identity)
    files = read_json(folder / "checkpoint_manifest.json")["files"]
    require(files.get("anchors/derivation.json", {}).get("sha256") == anchors["anchor_receipt_sha256"]
        and all(files.get(f"anchors/{n}") == anchors["files"][n] for n in anchors["files"]), 7)
    return {"selection_receipt_sha256": before, "selected_epoch": chosen, "checkpoint_sha256": meta["checkpoint_sha256"],
        "identity_fingerprint": signature(identity), "epoch0_parity_sha256": parity_sha,
        "epoch0_metrics": history[0], "best_dev": vectors, "anchors": anchors}


def large_paths(args):
    paths = [getattr(args, f"large_{k}", None) for k in ("scores", "selection", "parity")]
    require(all(p is not None for p in paths), 2)
    return paths


def eight_inputs(args, split):
    """The frozen eight-source inputs exactly as gpu_parallel_dense_fusion.inputs derives them."""
    base, old_dev, identity = nine.load_eight(args)
    pool, ids, terms, provenance, receipt, _ = eight.inputs(args, split)
    require(provenance == base["provenance"] and tuple(terms) == TERMS
        and pool.shape == (NDEV if split == "dev" else NTEST, WIDTH), 7)
    if split == "dev": require(receipt == old_dev["inputs"], 7)
    return base, identity, pool, ids, dict(terms), {"eight": receipt}


def incumbent(args, split):
    """Deterministic policy: accepted cohort recipe, else the frozen eight .711. No weights are chosen here."""
    cohort_args = any(getattr(args, f"{n}_{k}", None) is not None for n in cohort.SOURCES for k in ("scores", "selection", "parity"))
    if args.incumbent_run is None:
        require(not cohort_args, 2)
        base, identity, pool, ids, terms, receipt = eight_inputs(args, split)
        return pool, ids, terms, receipt, {"mode": "eight", "cohort_recipe": None, "eight": identity,
            "weights": dict(identity["weights"]), "dev_recall_at_10": EIGHT_BASELINE}, base
    path = args.incumbent_run / "recipe.json"; require(path.is_file(), 3)
    recipe = read_json(path)
    _, _, identity = nine.load_eight(args)
    fingerprint = cohort.validate_recipe(recipe, identity)
    require(read_json(args.incumbent_run / "dev_receipt.json") == cohort.receipt_for(recipe), 7)
    record = {"recipe_fingerprint": fingerprint, "recipe_sha256": digest(path),
        "dev_receipt_sha256": digest(args.incumbent_run / "dev_receipt.json"), "accepted": recipe["accepted"],
        "weights": recipe["weights"], "dev_recall_at_10": recipe["dev_recall_at_10"]}
    if recipe["accepted"] is not True:  # rejected cohort -> frozen eight
        require(not cohort_args, 2)
        base, identity, pool, ids, terms, receipt = eight_inputs(args, split)
        return pool, ids, terms, receipt, {"mode": "eight", "cohort_recipe": record, "eight": identity,
            "weights": dict(identity["weights"]), "dev_recall_at_10": EIGHT_BASELINE}, base
    pool, ids, terms, provenance, receipt = cohort.inputs(args, split)
    require(provenance == recipe["provenance"], 7)
    if split == "dev": require(receipt == recipe["dev_inputs"], 7)
    base, _, _ = nine.load_eight(args)
    return pool, ids, terms, {"cohort": receipt}, {"mode": "cohort", "cohort_recipe": record, "eight": identity,
        "cohort_provenance": provenance, "weights": dict(recipe["weights"]),
        "dev_recall_at_10": recipe["dev_recall_at_10"]}, base


def inputs(args, split):
    binding = plan_binding()
    pool, ids, terms, receipt, held, base = incumbent(args, split)
    fusion = base["provenance"]["seven"]["provenance"]["base"]["provenance"]["fusion"]
    pool_meta = read_json(args.pool_run / "pool.json")
    body = dict(pool_meta); fingerprint = body.pop("fingerprint")
    require(signature(body) == fingerprint == fusion["pool_fingerprint"], 7)
    scores_path, selection_path, parity_path = large_paths(args); require(scores_path.is_file(), 3)
    before = digest(scores_path)
    source, scores, meta = glf.load_extra(scores_path, ids, fusion["source_hashes"])
    require(before == digest(scores_path) and np.array_equal(source, pool), 7)
    with np.load(scores_path, allow_pickle=False) as z:
        require("model_sha256" in z.files and str(z["model_sha256"]) == meta["checkpoint_sha256"], 7)
    large = large_source_identity(meta, fusion, pool_meta["order_sha256"]["catalog"])
    large["selection"] = large_selection(selection_path, meta, parity_path)
    previous = [v["metadata"]["checkpoint_sha256"] for v in held.get("cohort_provenance", {}).get("sources", {}).values()]
    require(meta["checkpoint_sha256"] not in previous, 7)
    terms["large"] = glf.align(pool, source, glf.source_rrf(source, scores))
    provenance = {"incumbent": held, "large": large, **binding, "code_hashes": code_hashes()}
    return pool, ids, terms, provenance, {"incumbent": receipt, "large_file_sha256": before,
        "large_checkpoint_manifest_sha256": digest(Path(selection_path).parent / "checkpoint_manifest.json"),
        "query_order_sha256": signature(list(ids)), "pool_sha256": signature(pool.tolist())}


def search(pool, terms, labels, fixed):
    require("large" in terms and "large" not in fixed and set(fixed) >= set(TERMS)
        and set(terms) - {"large"} <= set(fixed), 7)
    trials = [{"large": w, "dev_recall_at_10": glf.recall(glf.fuse(pool, terms, {**fixed, "large": w}), labels)} for w in GRID]
    return trials, max(trials, key=lambda t: t["dev_recall_at_10"])  # max keeps the earliest


def validate_recipe(recipe, current=None):
    body = dict(recipe); fingerprint = body.pop("fingerprint", None)
    binding = plan_binding()
    require(fingerprint is not None and signature(body) == fingerprint and body["version"] == VERSION
        and body["offset"] == glf.OFFSET == 30 and body["grid"] == list(GRID)
        and {k: body[k] for k in binding} == binding == {k: body["provenance"][k] for k in binding}
        and body["code_hashes"] == code_hashes() == body["provenance"]["code_hashes"]
        and body["audit_used"] is False and body["test_tuning"] is False and body["public_tuning"] is False
        and body["selection_biased_dev"] is True and body["incumbent_weights_frozen"] is True, 7)
    held, trials = body["provenance"]["incumbent"], body["trials"]
    baseline = held["dev_recall_at_10"]
    require(held["mode"] in ("eight", "cohort") and set(held["weights"]) >= set(TERMS)
        and {k: held["weights"][k] for k in TERMS} == held["eight"]["weights"]
        and held["eight"]["dev_recall_at_10"] == EIGHT_BASELINE
        and (held["mode"] == "eight") == (baseline == EIGHT_BASELINE and held["weights"] == held["eight"]["weights"]
            and (held["cohort_recipe"] is None or held["cohort_recipe"]["accepted"] is False))
        and (held["mode"] == "eight" or (held["cohort_recipe"]["accepted"] is True and baseline > EIGHT_BASELINE
            and held["cohort_recipe"]["weights"] == held["weights"]))
        and [t["large"] for t in trials] == list(GRID)
        and all(set(t) == {"large", "dev_recall_at_10"} and nine.finite_number(t["dev_recall_at_10"], 0., 1.) for t in trials)
        and trials[0]["dev_recall_at_10"] == baseline == body["incumbent_dev_recall_at_10"], 7)
    best = max(trials, key=lambda t: t["dev_recall_at_10"]); accepted = best["dev_recall_at_10"] > baseline
    require(body["best"] == best and body["dev_recall_at_10"] == best["dev_recall_at_10"]
        and body["weights"] == {**held["weights"], "large": best["large"]}
        and body["accepted"] is accepted and body["rejected"] is (not accepted)
        and body["provenance"]["large"]["source_hashes"] == engine_pins(), 7)
    if current is not None: require(held == current, 7)
    return fingerprint


def receipt_for(recipe):
    return {"recipe_fingerprint": recipe["fingerprint"], "trials": recipe["trials"], "best": recipe["best"],
        "queries": NDEV, "inputs": recipe["dev_inputs"], "accepted": recipe["accepted"], "rejected": recipe["rejected"],
        "incumbent_mode": recipe["provenance"]["incumbent"]["mode"],
        "incumbent_dev_recall_at_10": recipe["incumbent_dev_recall_at_10"], **plan_binding(),
        "selection_biased_dev": True, "audit_used": False, "test_tuning": False, "public_tuning": False}


def dev(args):
    require(not args.run_dir.exists() or not any(args.run_dir.iterdir()), 4)
    pool, ids, terms, provenance, receipt = inputs(args, "dev")
    common, catalog, train, _, splits = eight.seven.mf.ge.common_data(args, test=False)
    rows = [train[int(i)] for i in splits[1]]
    require(len(rows) == NDEV and [str(r["query_id"]) for r in rows] == list(ids), 7)
    labels = common.gold_indices(catalog, rows)
    held = provenance["incumbent"]
    trials, best = search(pool, terms, labels, held["weights"])
    require(trials[0]["dev_recall_at_10"] == held["dev_recall_at_10"], 7)  # exact incumbent reproduction
    accepted = best["dev_recall_at_10"] > held["dev_recall_at_10"]
    recipe = {"version": VERSION, "offset": 30, "grid": list(GRID), **plan_binding(), "incumbent_weights_frozen": True,
        "incumbent_dev_recall_at_10": held["dev_recall_at_10"], "weights": {**held["weights"], "large": best["large"]},
        "dev_recall_at_10": best["dev_recall_at_10"], "accepted": accepted, "rejected": not accepted,
        "trials": trials, "best": best, "provenance": provenance, "code_hashes": code_hashes(), "dev_inputs": receipt,
        "selection_biased_dev": True, "audit_used": False, "test_tuning": False, "public_tuning": False}
    recipe["fingerprint"] = signature(recipe); validate_recipe(recipe)
    atomic_json(args.run_dir / "recipe.json", recipe)
    atomic_json(args.run_dir / "dev_receipt.json", receipt_for(recipe))
    emit(recipe_frozen=1, trials=len(trials), accepted=int(accepted), rejected=int(not accepted),
        incumbent_cohort=int(held["mode"] == "cohort"), large_weight=best["large"],
        incumbent_dev_recall_at_10=held["dev_recall_at_10"], best_dev_recall_at_10=best["dev_recall_at_10"])


def test(args):
    names = ("predictions.csv", OFFICIAL, "prediction_receipt.json")
    require(not any((args.run_dir / n).exists() for n in names), 4)
    recipe = read_json(args.run_dir / "recipe.json")
    fingerprint = validate_recipe(recipe)
    require(recipe["accepted"] is True, 4)
    require(read_json(args.run_dir / "dev_receipt.json") == receipt_for(recipe), 7)
    pool, ids, terms, provenance, receipt = inputs(args, "test")
    require(provenance == recipe["provenance"], 7)
    validate_recipe(recipe, provenance["incumbent"])
    top = glf.fuse(pool, terms, recipe["weights"])
    common, catalog, _, rows, _ = eight.seven.mf.ge.common_data(args, test=True)
    require(len(rows) == NTEST and len(catalog) == CATALOG and len(set(ids)) == NTEST
        and [str(r["query_id"]) for r in rows] == list(ids) and top.shape == (NTEST, 10), 7)
    with tempfile.TemporaryDirectory(prefix=".large_export_", dir=args.run_dir) as temporary:
        directory = Path(temporary); target = directory / "predictions.csv"
        with contextlib.redirect_stdout(io.StringIO()): common.submit(catalog, rows, top, target)
        eight.seven.validate_csv(target, catalog, rows)
        shutil.copyfile(target, directory / OFFICIAL)
        require(digest(target) == digest(directory / OFFICIAL), 7)
        held = provenance["incumbent"]
        proof = {"recipe_fingerprint": fingerprint, "weights": recipe["weights"], "incumbent_weights_frozen": True,
            **plan_binding(), "incumbent_mode": held["mode"], "cohort_recipe": held["cohort_recipe"],
            "eight_recipe_fingerprint": held["eight"]["recipe_fingerprint"], "eight_recipe_sha256": held["eight"]["recipe_sha256"],
            "large_checkpoint_sha256": provenance["large"]["metadata"]["checkpoint_sha256"], "provenance": provenance,
            "csv_sha256": digest(target), "csv_files": {n: digest(directory / n) for n in names[:2]},
            "rows": NTEST, "items_per_row": 10, "inputs": receipt, "gold_used": False,
            "test_tuning": False, "audit_used": False, "public_tuning": False, "kaggle_claim": False}
        atomic_json(directory / "prediction_receipt.json", proof)
        for name in names:
            require(not (args.run_dir / name).exists(), 4)
            os.rename(directory / name, args.run_dir / name)
    emit(prediction_complete=1, rows=NTEST)


def parser_for():
    p = cohort.parser_for(); p.description = __doc__
    flags = ("--incumbent-run", "--large-scores", "--large-selection", "--large-parity")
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
            extra = large_paths(args)
            glf.check_paths(args)
            for source in (args.base_fusion_run, args.seven_fusion_run, args.eight_fusion_run, args.incumbent_run):
                require(source is None or (args.run_dir != source and source not in args.run_dir.parents
                    and args.run_dir not in source.parents), 2)
            extra += [getattr(args, f"{n}_{k}") for n in cohort.SOURCES for k in ("scores", "selection", "parity")]
            for source in (args.e5_scores, args.tree_scores, args.addition_scores, args.selection_receipt, *extra):
                require(source is None or not source.is_relative_to(args.run_dir), 2)
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=4): args.func(args)
        return 0
    except KeyboardInterrupt: emit(interrupted=1); return 130
    except Exception as error:
        code = getattr(error, "code", 1); emit(error_code=code); return code


def self_test(args):
    import csv
    import importlib
    from unittest.mock import patch
    checks = 0
    def fails(fn, code=7):
        try: fn()
        except Exception as error: require(getattr(error, "code", None) == code, 7)
        else: require(False, 7)
    # ---- real files, read-only: plan, frozen dependencies, engine pins, tokenizer proof literal
    binding = plan_binding(); sources = engine_pins()
    require(binding["frozen_dependencies"]["gpu_parallel_dense_fusion.py"] == digest(ROOT / "gpu_parallel_dense_fusion.py")
        and sources[ENGINE] == binding["frozen_dependencies"][ENGINE], 7); checks += 1
    for constant, value in (("PLAN_SHA", signature("stale")), ("GRID", cohort.nine.GRID)):
        with patch(__name__ + "." + constant, value): fails(plan_binding)
        checks += 1
    with patch.dict(SPEC, {"plan": "GPU_E5_QUERY_FULL_PLAN.json"}): fails(engine_pins)  # query-full plan is not Large
    checks += 1
    with patch(__name__ + ".LARGE_WEIGHTS_SHA", eight.e5.WEIGHTS_SHA): fails(engine_pins)  # base weights are not Large
    checks += 1
    require(npy_size((2000, 1024)) != npy_size((2000, 768)) and npy_size((2, 3)) == 128 + 24, 7); checks += 1
    engine_lines = (ROOT / ENGINE).read_text(encoding="utf-8").splitlines()
    tokenizer_literal(engine_lines)
    for changed_lines in ([l.replace('"vocab_size": 30522', '"vocab_size": 30523') if l.startswith("TOKENIZER_PROOF_BYTES") else l for l in engine_lines],
            [l for l in engine_lines if not l.startswith("TOKENIZER_PROOF_BYTES")], engine_lines + [l for l in engine_lines if l.startswith("TOKENIZER_PROOF_BYTES")]):
        fails(lambda: tokenizer_literal(changed_lines)); checks += 1
    # ---- grid: 4 trials, exact incumbent reproduction, earliest tie, strict gain
    pool = np.arange(24, dtype=np.int32).reshape(2, 12)
    base_terms = {n: glf.rank_term(np.tile(np.arange(12), (2, 1))) for n in TERMS}
    fixed = {n: .1 for n in TERMS}; fixed["sparse"] = 1.
    scores = np.zeros(pool.shape, np.float32); scores[1, -1] = 1.
    helpful = glf.source_rrf(pool, scores); labels = np.array([0, 23])
    trials, best = search(pool, {**base_terms, "large": helpful}, labels, fixed)
    require([t["large"] for t in trials] == [0., 1., 2., 4.] and trials[0]["dev_recall_at_10"] == .5
        and np.array_equal(glf.fuse(pool, {**base_terms, "large": helpful}, {**fixed, "large": 0.}), glf.fuse(pool, base_terms, fixed))
        and best == trials[1] == {"large": 1., "dev_recall_at_10": 1.}
        and [t["dev_recall_at_10"] for t in trials].count(1.) == 3, 7); checks += 1
    tied, tied_best = search(pool, {**base_terms, "large": base_terms["sparse"]}, labels, fixed)
    require(tied_best is tied[0], 7); checks += 1
    fails(lambda: search(pool, base_terms, labels, fixed)); checks += 1
    fails(lambda: search(pool, {**base_terms, "large": helpful}, labels, {**fixed, "large": 1.})); checks += 1
    with tempfile.TemporaryDirectory(prefix="large_fusion_synthetic_") as temporary:
        root = Path(temporary)
        data = {n: signature(n) for n in eight.e5.DATA}
        ids, test_ids = ["synthetic_d0", "synthetic_d1"], ["synthetic_t0", "synthetic_t1"]
        products = np.array([f"synthetic_product_{i}" for i in range(24)])
        catalog_hash = signature(products.tolist())
        pool_dir = root / "pool"; pool_dir.mkdir()
        pool_body = {"order_sha256": {"catalog": catalog_hash}, "synthetic": True}
        atomic_json(pool_dir / "pool.json", {**pool_body, "fingerprint": signature(pool_body)})
        fusion = {"pool_fingerprint": signature(pool_body), "source_hashes": data}
        # ---- REAL Large engine writers on fabricated tiny arrays (CPU; no model/tokenizer/data)
        engine = importlib.import_module(ENGINE[:-3])
        shapes = {"products": (24, DIM), "dev": (2, DIM)}
        def unit(rows, dim, seed):
            v = np.random.default_rng(seed).normal(size=(rows, dim)).astype(np.float32)
            return v / np.linalg.norm(v, axis=1, keepdims=True)
        def build(folder, dim=DIM, seed=0):
            folder.mkdir(parents=True); (folder / "anchors").mkdir()
            engine.save_npy(folder / "anchors" / "products.npy", unit(24, dim, seed))
            engine.save_npy(folder / "anchors" / "dev_reference.npy", unit(2, dim, seed + 1))
            pins = {"code_sha256": sources[ENGINE], "plan_sha256": sources[ENGINE_PLAN], "model": LARGE_MODEL,
                "revision": LARGE_REVISION, "base_weights_sha256": LARGE_WEIGHTS_SHA}
            preparation = {"version": 1, **pins, "input_fingerprint": SPEC["input_fingerprint"],
                "input_manifest_sha256": nine.INPUT_MANIFEST_SHA, "model_config_sha256": signature("synthetic-config"),
                "amendment_fingerprint": signature("synthetic-large-amendment"), "parity_amendment_sha256": engine.PARITY_AMENDMENT_SHA,
                "original_dataset_plan_sha256": cohort.ORIGINAL_DATASET_PLAN_SHA, "tokenizer_compatibility_sha256": TOKENIZER_PROOF_SHA,
                "provided_base_products_sha256": PROVIDED_BASE_PRODUCTS_SHA, "provided_base_fit_sha256": PROVIDED_BASE_FIT_SHA,
                "embedding_dimension": DIM, "gpus": 2, "microbatch": 8, "eval_batch": 64}
            pristine = signature("synthetic-pristine")
            key = {"version": 1, "preparation_identity": preparation, "pristine_parameter_hash": pristine, "dimension": DIM,
                "eval_batch": 64, "precision": "fp16", "product_rows": 50000, "dev_rows": 2000, "catalog_order_sha256": catalog_hash}
            engine.atomic_json(folder / "anchors" / "derivation.json", {"key": key, "sealed": True, "products_trainable": False,
                "derived_by_pristine_encoder": True, "files": {n: engine.record(folder / "anchors" / n) for n in ("products.npy", "dev_reference.npy")}})
            anchors = {"products": np.load(folder / "anchors" / "products.npy", allow_pickle=False)}
            anchors["products"].setflags(write=False)  # read-only like the engine's memmap; no open map on Windows
            product_sha = engine.sha(folder / "anchors" / "products.npy")
            identity = {**preparation, "preparation_identity_fingerprint": signature(preparation), "pristine_parameter_hash": pristine,
                "frozen_products_sha256": product_sha, "derived_products_sha256": product_sha,
                "epoch0_reference_sha256": engine.sha(folder / "anchors" / "dev_reference.npy"),
                "anchor_receipt_sha256": engine.sha(folder / "anchors" / "derivation.json")}
            frozen = {"full_r1": .3, "full_r10": .6, "full_r200": .95, "pool_r10": .6}
            mixed = {**frozen, "pool_r10": .601}  # 1202 vs 1200 hits: within the 4-hit gate
            parity_sha = engine.parity_receipt(folder, identity, frozen, mixed, mixed,
                {"mean_cosine": .9999996, "min_cosine": .9999986, "max_abs_diff": .00025}, dict(cohort.IDENTITY_PRODUCT_PARITY))
            (folder / "best_encoder.pt").write_bytes(f"synthetic-large-{seed}-checkpoint-not-a-model".encode())
            checkpoint = engine.sha(folder / "best_encoder.pt")
            dev_vectors = unit(2, dim, seed + 2); engine.save_npy(folder / "best_dev.npy", dev_vectors)
            history = [dict(mixed), {**mixed, "pool_r10": .65}, {**mixed, "pool_r10": .64}]
            best = {"epoch": 1, **history[1], "checkpoint_sha256": checkpoint, "dev_vectors_sha256": engine.sha(folder / "best_dev.npy")}
            selection = {"selected_epoch": 1, "checkpoint_sha256": checkpoint, "accepted": True, "best": best, "history": history,
                "identity": identity, "selection_biased_dev": True, "audit_used": False, "fixed_schedule_updates": 750,
                "epoch0_parity_sha256": parity_sha, "parity_amendment_sha256": engine.PARITY_AMENDMENT_SHA}
            engine.atomic_json(folder / "selection.json", selection)
            padded = pool.copy(); padded[:, -1] = -1
            manifest = {"pool_fingerprint": fusion["pool_fingerprint"], "data_hashes": data,
                "files": {n: {"size": 1, "sha256": signature(n)} for n in ("tokens_dev.npz", "tokens_test.npz", "pool_dev.npz", "pool_test.npz")}}
            bundle = {"manifest": manifest, "pools": {"dev": pool, "test": pool}, "anchors": anchors,
                "order": {"products": products, "dev": np.array(ids), "test": np.array(test_ids)}}
            for split in ("dev", "test"):
                engine.export_scores(folder, split, bundle, dev_vectors if split == "dev" else unit(2, dim, seed + 3),
                    anchors["products"], selection, identity)
                engine.write_manifest(folder, {"applied": 750, "epoch": 2})
            return {"folder": folder, "selection": folder / "selection.json", "parity": folder / "epoch0_comparison.json",
                "sel": selection, "par": read_json(folder / "epoch0_comparison.json"), "bundle": bundle, "identity": identity}
        def meta_of(folder, split="dev"):
            _, _, meta = glf.load_extra(folder / f"{split}_pool_scores.npz", ids if split == "dev" else test_ids, data)
            return meta
        with patch.dict(VECTOR_SHAPES, shapes):
            fab = build(root / "large")
            folder = fab["folder"]
            meta_dev, meta_test = meta_of(folder, "dev"), meta_of(folder, "test")
            require(meta_dev == meta_test, 7); checks += 1  # byte-identical dev/test config
            large_source_identity(meta_dev, fusion, catalog_hash)
            proof_dev = large_selection(fab["selection"], meta_dev, fab["parity"])
            proof_test = large_selection(fab["selection"], meta_test, fab["parity"])
            require(proof_dev == proof_test and proof_dev["best_dev"]["dev_vectors_sha256"] == digest(folder / "best_dev.npy")
                and "test_pool_scores.npz" in read_json(folder / "checkpoint_manifest.json")["files"]
                and proof_dev["epoch0_metrics"] == fab["sel"]["history"][0], 7); checks += 1
            cfg0 = json.loads(meta_dev["scoring_config_json"])
            def seal(sel=None, par=None, cfg=None, sync=True):
                atomic_json(fab["parity"], fab["par"] if par is None else par)
                body = copy.deepcopy(fab["sel"] if sel is None else sel)
                if sync: body["epoch0_parity_sha256"] = digest(fab["parity"])
                atomic_json(fab["selection"], body)
                config = {**cfg0, "epoch0_parity_sha256": digest(fab["parity"]), "selection_receipt_sha256": digest(fab["selection"]), **(cfg or {})}
                return {**meta_dev, "scoring_config_json": json.dumps(config, sort_keys=True)}
            def verify(meta=None, **changes):
                meta = seal(**changes) if meta is None else meta
                large_source_identity(meta, fusion, catalog_hash)
                return large_selection(fab["selection"], meta, fab["parity"])
            require(verify() == proof_dev, 7); checks += 1
            # cfg mutations, including every BASE-768 substitution route
            for key, value in [(k, "invalid") for k in ("kind", "model", "revision", "code_sha256", "plan_sha256",
                    "base_weights_sha256", "pool_fingerprint", "catalog_order_sha256", "selected_checkpoint_sha256",
                    "input_fingerprint", "similarity", "selection_receipt_sha256", "epoch0_parity_sha256",
                    "parity_amendment_sha256", "frozen_products_sha256", "derived_products_sha256", *LARGE_SHA_FIELDS, *PINNED)] + [
                    ("kind", "e5_query_full_gradcache"), ("model", eight.e5.MODEL), ("revision", eight.e5.REVISION),
                    ("base_weights_sha256", eight.e5.WEIGHTS_SHA), ("embedding_dimension", 768), ("embedding_dimension", 1024.),
                    ("derived_products_sha256", PROVIDED_BASE_PRODUCTS_SHA), ("frozen_products_sha256", PROVIDED_BASE_PRODUCTS_SHA),
                    ("code_sha256", digest(ROOT / "gpu_e5_query_full.py")), ("plan_sha256", digest(ROOT / "GPU_E5_QUERY_FULL_PLAN.json")),
                    ("selected_epoch", 0), ("selected_epoch", 4), ("selected_epoch", True), ("version", 2), ("version", True)]:
                fails(lambda: verify(cfg={key: value})); checks += 1
            both = {"frozen_products_sha256": PROVIDED_BASE_PRODUCTS_SHA, "derived_products_sha256": PROVIDED_BASE_PRODUCTS_SHA}
            fails(lambda: verify(cfg=both)); checks += 1  # consistent base-product substitution
            # The same BASE substitutions must fail in the source check ALONE (not only via later cross-checks).
            for change in (both, {"model": eight.e5.MODEL}, {"revision": eight.e5.REVISION}, {"embedding_dimension": 768},
                    {"base_weights_sha256": eight.e5.WEIGHTS_SHA}, {"kind": "e5_query_full_gradcache"},
                    {"tokenizer_compatibility_sha256": signature("x")}, {"provided_base_products_sha256": signature("x")}):
                fails(lambda: large_source_identity(seal(cfg=change), fusion, catalog_hash)); checks += 1
            for meta in ({**meta_dev, "data_hashes": {}}, {**meta_dev, "checkpoint_sha256": signature("other")},
                    {**meta_dev, "checkpoint_sha256": LARGE_WEIGHTS_SHA}):
                fails(lambda: verify(meta=meta)); checks += 1
            # selection mutations
            sel = fab["sel"]
            for key, value in (("accepted", False), ("audit_used", True), ("selection_biased_dev", False),
                    ("fixed_schedule_updates", 751), ("checkpoint_sha256", signature("wrong")),
                    ("parity_amendment_sha256", signature("wrong"))):
                fails(lambda: verify(sel={**sel, key: value})); checks += 1
            fails(lambda: verify(sel={**sel, "epoch0_parity_sha256": signature("wrong")}, sync=False)); checks += 1
            for key in sel["identity"]:
                changed = copy.deepcopy(sel); changed["identity"][key] = signature("wrong") if key != "embedding_dimension" else 768
                fails(lambda: verify(sel=changed)); checks += 1
            def best_for(changed, epoch):
                changed["selected_epoch"] = epoch
                changed["best"] = {"epoch": epoch, **changed["history"][epoch], "checkpoint_sha256": sel["checkpoint_sha256"],
                    "dev_vectors_sha256": sel["best"]["dev_vectors_sha256"]}
                return changed
            changed = copy.deepcopy(sel); changed["history"][0] = dict(fab["par"]["frozen_metrics"])
            fails(lambda: verify(sel=changed)); checks += 1  # pristine reference is not the actual fresh epoch0
            changed = copy.deepcopy(sel); changed["history"].append(dict(changed["history"][2]))
            fails(lambda: verify(sel=changed)); checks += 1
            changed = copy.deepcopy(sel); changed["history"] = changed["history"][:2]
            fails(lambda: verify(sel=changed)); checks += 1
            changed = copy.deepcopy(sel); changed["history"][2] = dict(changed["history"][1])
            fails(lambda: verify(sel=best_for(changed, 2), cfg={"selected_epoch": 2})); checks += 1  # later tie
            changed = copy.deepcopy(sel); changed["history"][2]["pool_r10"] = .7
            fails(lambda: verify(sel=best_for(changed, 2), cfg={"selected_epoch": 2})); checks += 1  # epoch3 required
            changed["history"].append({**changed["history"][0], "pool_r10": .66})
            verify(sel=changed, cfg={"selected_epoch": 2}); checks += 1
            changed = copy.deepcopy(sel); zero = changed["history"][0]["pool_r10"]
            changed["history"][1]["pool_r10"] = zero; changed["history"][2]["pool_r10"] = zero - .01
            fails(lambda: large_selection(fab["selection"], seal(sel=best_for(changed, 0), cfg={"selected_epoch": 0}), fab["parity"])); checks += 1
            fails(lambda: verify(sel=best_for(changed, 1))); checks += 1  # candidate gate: no strict own-epoch0 gain
            good = sel["best"]
            for bad in ({k: v for k, v in good.items() if k != "dev_vectors_sha256"}, {**good, "dev_vectors_sha256": "x"},
                    {**good, "dev_vectors_sha256": good["dev_vectors_sha256"].upper()}, {**good, "extra": 1},
                    {**good, "dev_vectors_sha256": signature("other")}):
                fails(lambda: verify(sel={**sel, "best": bad})); checks += 1
            # parity mutations
            par = fab["par"]
            for key, value in (("accepted", False), ("version", 1), ("version", True), ("product_identity_only", False),
                    ("products_derived_once", False), ("products_encoded_during_training", 1), ("products_checked", 49999),
                    ("products_encoded", 49999), ("dev_checked", 1999), ("embedding_dimension", 768),
                    ("identity_fingerprint", signature("x")), ("parity_amendment_sha256", signature("x")),
                    ("minimum_row_cosine", .9999), ("derived_products_sha256", PROVIDED_BASE_PRODUCTS_SHA),
                    ("frozen_products_sha256", PROVIDED_BASE_PRODUCTS_SHA), ("anchor_receipt_sha256", signature("x")),
                    ("epoch0_reference_sha256", signature("x")), ("tokenizer_compatibility_sha256", signature("x")),
                    ("original_dataset_plan_sha256", signature("x")),
                    ("product_parity", {"mean_cosine": .9999995, "min_cosine": .999998, "max_abs_diff": .0003}),
                    ("fresh_product_metrics", {**par["fresh_product_metrics"], "pool_r10": .6005})):
                fails(lambda: verify(par={**par, key: value})); checks += 1
            changed = copy.deepcopy(par); changed["portability_policy"]["max_abs_diff"] = .01
            fails(lambda: verify(par=changed)); checks += 1
            for group in ("query_parity",):
                for key, value in (("mean_cosine", .9999), ("min_cosine", .99998), ("max_abs_diff", .005), ("max_abs_diff", float("nan"))):
                    changed = copy.deepcopy(par); changed[group][key] = value
                    fails(lambda: verify(par=changed)); checks += 1
            def gap(value):
                changed = copy.deepcopy(par)
                for g in cohort.METRIC_GROUPS[1:]: changed[g]["pool_r10"] = value
                return large_parity(fab["parity"], seal(par=changed), sel["identity"])
            gap(.602); checks += 1  # 1204 - 1200 = 4 hits
            gap(.598); checks += 1  # -4 hits
            for value in (.6025, .5975, .60201):
                fails(lambda: gap(value)); checks += 1
            seal()
            # sibling files: best_dev / manifest / anchors (digests + npy headers only)
            vectors, manifest = folder / "best_dev.npy", folder / "checkpoint_manifest.json"
            derivation = folder / "anchors" / "derivation.json"
            saved = {p: p.read_bytes() for p in (vectors, manifest, derivation)}
            def restore():
                for p, b in saved.items():
                    if p.is_dir(): p.rmdir()
                    p.write_bytes(b)
            # dev->test manifest growth keeps split-independent provenance identical
            grown = json.loads(saved[manifest]); grown["files"]["unrelated_test_entry.json"] = {"size": 3, "sha256": signature("t")}
            atomic_json(manifest, grown); require(verify() == proof_dev, 7); checks += 1; restore()
            original = saved[vectors]
            vectors.write_bytes(original[:-1] + bytes([original[-1] ^ 1])); fails(lambda: verify()); checks += 1
            restore(); vectors.unlink(); fails(lambda: verify(), 3); checks += 1
            restore(); manifest.unlink(); fails(lambda: verify(), 3); checks += 1
            restore(); derivation.unlink(); fails(lambda: verify(), 3); checks += 1
            restore(); vectors.unlink(); vectors.mkdir(); fails(lambda: verify(), 3); checks += 1
            restore()
            # re-signed BASE-768 best_dev: digest/manifest/selection all consistent, header shape rejects
            engine.save_npy(vectors, unit(2, 768, 9))
            body = json.loads(saved[manifest]); body["files"]["best_dev.npy"] = engine.record(vectors); atomic_json(manifest, body)
            fails(lambda: verify(sel={**sel, "best": {**good, "dev_vectors_sha256": digest(vectors)}})); checks += 1
            restore()
            for change in ({"anchors/derivation.json": {"size": 1, "sha256": signature("x")}},
                    {"anchors/products.npy": {"size": 1, "sha256": signature("x")}}, {"best_encoder.pt": {"size": 1, "sha256": signature("x")}},
                    {"anchors/products.npy": None}, {"anchors/dev_reference.npy": None}):
                body = json.loads(saved[manifest]); body["files"].update(change)
                body["files"] = {k: v for k, v in body["files"].items() if v is not None}; atomic_json(manifest, body)
                fails(lambda: verify()); checks += 1; restore()
            receipt = json.loads(saved[derivation])
            for mutate in (lambda r: r["key"].__setitem__("dimension", 768), lambda r: r.__setitem__("sealed", False),
                    lambda r: r.__setitem__("products_trainable", True), lambda r: r["key"].__setitem__("product_rows", 49999),
                    lambda r: r["key"].__setitem__("pristine_parameter_hash", signature("x")),
                    lambda r: r["key"]["preparation_identity"].__setitem__("model", eight.e5.MODEL),
                    lambda r: r["files"]["products.npy"].__setitem__("size", npy_size((24, 768)))):
                changed = copy.deepcopy(receipt); mutate(changed); atomic_json(derivation, changed)
                fails(lambda: verify(cfg={"anchor_receipt_sha256": digest(derivation)})); checks += 1  # even re-signed in cfg
                resigned_cfg = {**cfg0, "anchor_receipt_sha256": digest(derivation)}
                resigned_identity = {**sel["identity"], "anchor_receipt_sha256": digest(derivation)}
                fails(lambda: anchor_proof(folder, resigned_cfg, resigned_identity)); checks += 1  # anchor check ALONE
                restore()
            anchor_proof(folder, cfg0, sel["identity"]); checks += 1
            # A complete BASE-768 fixture written by the real engine is impossible: engine rejects 768-D anchors.
            fails(lambda: build(root / "large768", dim=768, seed=5), 7); checks += 1
            # ---- full inputs(): eight and cohort incumbents, real load_extra, swaps
            scores_dev = folder / "dev_pool_scores.npz"
            identity8 = {"recipe_fingerprint": signature("eight"), "recipe_sha256": signature("eight-file"),
                "dev_receipt_sha256": signature("eight-dev"), "weights": fixed, "dev_recall_at_10": .5, "provenance": {}}  # synthetic eight baseline
            base = {"provenance": {"seven": {"provenance": {"base": {"provenance": {"fusion": fusion}}}}}}
            opt = argparse.Namespace(pool_run=pool_dir, incumbent_run=None, large_scores=scores_dev,
                large_selection=fab["selection"], large_parity=fab["parity"],
                **{f"{n}_{k}": None for n in cohort.SOURCES for k in ("scores", "selection", "parity")})
            with patch.multiple(__name__, NDEV=2, WIDTH=12), \
                 patch.object(nine, "load_eight", return_value=(base, {"inputs": {"r": 1}}, identity8)), \
                 patch.object(eight, "inputs", return_value=(pool, ids, base_terms, base["provenance"], {"r": 1}, {})):
                _, _, actual, prov, rec = inputs(opt, "dev")
                require(set(actual) == {*TERMS, "large"} and prov["incumbent"]["mode"] == "eight"
                    and prov["incumbent"]["weights"] == fixed and prov["incumbent"]["dev_recall_at_10"] == EIGHT_BASELINE
                    and prov["large"]["selection"] == proof_dev and prov["plan_sha256"] == PLAN_SHA
                    and rec["large_checkpoint_manifest_sha256"] == digest(manifest), 7); checks += 1
                opt.dual_scores = scores_dev; fails(lambda: inputs(opt, "dev"), 2); checks += 1  # cohort args without cohort run
                opt.dual_scores = None
                for name, path in (("large_selection", None), ("large_parity", None)):
                    setattr(opt, name, path); fails(lambda: inputs(opt, "dev"), 2); checks += 1
                    opt.large_selection, opt.large_parity = fab["selection"], fab["parity"]
                cohort_q = build(root / "qf_as_large", seed=11)  # second valid Large run: different checkpoint
                opt.large_scores = root / "qf_as_large" / "dev_pool_scores.npz"
                fails(lambda: inputs(opt, "dev")); checks += 1  # scores from one run, selection from another
                opt.large_scores = scores_dev
                fake = root / "swapped.npz"
                with np.load(scores_dev, allow_pickle=False) as z: arrays = {k: z[k] for k in z.files}
                for change in ({"query_ids": np.array(ids[::-1])}, {"pool": pool[:, ::-1]}, {"model_sha256": np.array(signature("x"))}):
                    np.savez(fake, **{**arrays, **change}); opt.large_scores = fake; fails(lambda: inputs(opt, "dev")); checks += 1
                cfg_qf = {**cfg0, "kind": "e5_query_full_gradcache"}
                np.savez(fake, **{**arrays, "scoring_config_json": np.array(json.dumps(cfg_qf, sort_keys=True))})
                fails(lambda: inputs(opt, "dev")); checks += 1  # base query-full export labelled as the Large input
                opt.large_scores = scores_dev
            # cohort incumbent: a REAL sealed cohort recipe from the frozen consumer (fabricated inputs)
            cohort_prov = {"eight": identity8, "sources": {n: {"kind": cohort.SPECS[n]["kind"],
                "metadata": {"checkpoint_sha256": signature(n)}, "source_hashes": cohort.source_hashes(cohort.SPECS[n])}
                for n in cohort.SOURCES}, **cohort.plan_binding(), "code_hashes": cohort.code_hashes()}
            cohort_terms = {**base_terms, "dual": glf.source_rrf(pool, np.zeros(pool.shape, np.float32)), "query_full": helpful}
            catalog = [{"item_id": str(i)} for i in range(24)]
            class Common:
                def gold_indices(self, catalog, rows): return labels
                def submit(self, catalog, rows, top, path):
                    with path.open("w", encoding="utf-8", newline="") as stream:
                        writer = csv.writer(stream); writer.writerow(["query_id"] + [f"item_id_{i}" for i in range(1, 11)])
                        for row, items in zip(rows, top): writer.writerow([row["query_id"]] + [catalog[int(i)]["item_id"] for i in items])
            def fake_data(a, test=False):
                return Common(), catalog, [{"query_id": q} for q in ids], [{"query_id": q} for q in test_ids], ([], np.arange(2), [])
            cohort_inputs = lambda a, split: (pool, ids if split == "dev" else test_ids, dict(cohort_terms), copy.deepcopy(cohort_prov), {"c": 1})
            with patch.multiple(cohort, BASELINE=.5, NDEV=2, NTEST=2, WIDTH=12, CATALOG=24), \
                 patch.object(cohort, "inputs", side_effect=cohort_inputs), \
                 patch.object(nine, "load_eight", return_value=({}, {}, identity8)), \
                 patch.object(eight.seven.mf.ge, "common_data", side_effect=fake_data):
                accepted_run = argparse.Namespace(run_dir=root / "cohort_accepted")
                with contextlib.redirect_stdout(io.StringIO()): cohort.dev(accepted_run)
                rejected_run = argparse.Namespace(run_dir=root / "cohort_rejected")
                tied = {**base_terms, "dual": base_terms["sparse"], "query_full": base_terms["sparse"]}
                with patch.object(cohort, "inputs", side_effect=lambda a, s: (pool, ids, dict(tied), copy.deepcopy(cohort_prov), {"c": 1})):
                    with contextlib.redirect_stdout(io.StringIO()): cohort.dev(rejected_run)
            cohort_recipe = read_json(root / "cohort_accepted" / "recipe.json")
            require(cohort_recipe["accepted"] is True and read_json(root / "cohort_rejected" / "recipe.json")["rejected"] is True, 7); checks += 1
            def held_for(run_dir, with_sources):
                a = argparse.Namespace(**{**vars(opt), "incumbent_run": run_dir})
                if with_sources:
                    for n in cohort.SOURCES:
                        for k in ("scores", "selection", "parity"): setattr(a, f"{n}_{k}", root / f"{n}_{k}")
                return a
            with patch.multiple(cohort, BASELINE=.5, NDEV=2), patch.multiple(__name__, NDEV=2, WIDTH=12, EIGHT_BASELINE=.5), \
                 patch.object(cohort, "inputs", side_effect=cohort_inputs), \
                 patch.object(nine, "load_eight", return_value=(base, {"inputs": {"r": 1}}, identity8)), \
                 patch.object(eight, "inputs", return_value=(pool, ids, base_terms, base["provenance"], {"r": 1}, {})):
                _, _, t, prov_c, _ = inputs(held_for(root / "cohort_accepted", True), "dev")
                held = prov_c["incumbent"]
                require(held["mode"] == "cohort" and held["weights"] == cohort_recipe["weights"]
                    and held["dev_recall_at_10"] == cohort_recipe["dev_recall_at_10"] == 1.
                    and held["cohort_recipe"]["recipe_sha256"] == digest(root / "cohort_accepted" / "recipe.json")
                    and held["cohort_provenance"] == cohort_recipe["provenance"] and set(t) == {*TERMS, *cohort.SOURCES, "large"}, 7); checks += 1
                fails(lambda: inputs(held_for(root / "cohort_rejected", True), "dev"), 2); checks += 1  # rejected: no cohort args
                _, _, t8, prov_r, _ = inputs(held_for(root / "cohort_rejected", False), "dev")
                require(prov_r["incumbent"]["mode"] == "eight" and prov_r["incumbent"]["cohort_recipe"]["accepted"] is False
                    and set(t8) == {*TERMS, "large"}, 7); checks += 1
                # tampered cohort recipe / receipt / provenance reject
                for target, mutate in (("recipe.json", lambda r: r["weights"].__setitem__("dual", 4.)),
                        ("dev_receipt.json", lambda r: r.__setitem__("queries", 3))):
                    path = root / "cohort_accepted" / target; saved_bytes = path.read_bytes()
                    body = json.loads(saved_bytes); mutate(body); atomic_json(path, body)
                    fails(lambda: inputs(held_for(root / "cohort_accepted", True), "dev")); checks += 1
                    path.write_bytes(saved_bytes)
                with patch.object(cohort, "inputs", side_effect=lambda a, s: (pool, ids, dict(cohort_terms),
                        {**copy.deepcopy(cohort_prov), "code_hashes": {}}, {"c": 1})):
                    fails(lambda: inputs(held_for(root / "cohort_accepted", True), "dev")); checks += 1
                same = copy.deepcopy(cohort_prov); same["sources"]["dual"]["metadata"]["checkpoint_sha256"] = meta_dev["checkpoint_sha256"]
                accepted_with_same = copy.deepcopy(cohort_recipe)
                # Large checkpoint equal to a cohort checkpoint is rejected (checked on provenance, not recipe).
                with patch.object(cohort, "inputs", side_effect=lambda a, s: (pool, ids, dict(cohort_terms), same, {"c": 1})), \
                     patch.object(cohort, "validate_recipe", return_value=cohort_recipe["fingerprint"]), \
                     patch.object(cohort, "receipt_for", return_value=read_json(root / "cohort_accepted" / "dev_receipt.json")):
                    rp = root / "cohort_same"; rp.mkdir()
                    atomic_json(rp / "recipe.json", {**accepted_with_same, "provenance": same})
                    shutil.copyfile(root / "cohort_accepted" / "dev_receipt.json", rp / "dev_receipt.json")
                    fails(lambda: inputs(held_for(rp, True), "dev")); checks += 1
            # ---- dev/test sealing for both incumbent modes
            def run_dev_test(name, held_value, use_terms, expect):
                prov_x = {"incumbent": held_value, "large": {"source_hashes": engine_pins(), "metadata": {"checkpoint_sha256": signature("L")}},
                    **plan_binding(), "code_hashes": code_hashes()}
                run = argparse.Namespace(run_dir=root / name)
                fake_inputs = lambda a, split: (pool, ids if split == "dev" else test_ids, dict(use_terms), copy.deepcopy(prov_x), {"x": split})
                with patch.multiple(__name__, NDEV=2, NTEST=2, WIDTH=12, CATALOG=24, EIGHT_BASELINE=.5), \
                     patch(__name__ + ".inputs", side_effect=fake_inputs), \
                     patch.object(eight.seven.mf.ge, "common_data", side_effect=fake_data):
                    with contextlib.redirect_stdout(io.StringIO()): dev(run)
                    sealed = read_json(run.run_dir / "recipe.json")
                    require([t["large"] for t in sealed["trials"]] == list(GRID) and sealed["accepted"] is expect
                        and {k: sealed["weights"][k] for k in held_value["weights"]} == held_value["weights"]
                        and sealed["trials"][0]["dev_recall_at_10"] == held_value["dev_recall_at_10"], 7)
                    if expect:
                        with contextlib.redirect_stdout(io.StringIO()): test(run)
                        proof = read_json(run.run_dir / "prediction_receipt.json")
                        require(proof["plan_sha256"] == PLAN_SHA and proof["incumbent_mode"] == held_value["mode"]
                            and proof["cohort_recipe"] == held_value["cohort_recipe"]
                            and proof["csv_files"][OFFICIAL] == digest(run.run_dir / "predictions.csv"), 7)
                        fails(lambda: test(run), 4)
                    else: fails(lambda: test(run), 4)
                    fails(lambda: dev(run), 4)
                    def reseal(mutate):
                        bad = copy.deepcopy(sealed); mutate(bad); bad.pop("fingerprint"); bad["fingerprint"] = signature(bad); return bad
                    for mutate in (lambda r: r["weights"].__setitem__("sparse", 2.),
                            lambda r: r["provenance"]["incumbent"]["weights"].__setitem__("sparse", 2.),
                            lambda r: r["provenance"]["incumbent"].__setitem__("dev_recall_at_10", .4),
                            lambda r: r.__setitem__("incumbent_dev_recall_at_10", .4),
                            lambda r: r.__setitem__("trials", r["trials"][::-1]), lambda r: r.__setitem__("grid", [0., .25, .5, 1.]),
                            lambda r: r.__setitem__("plan_sha256", signature("x")), lambda r: r.__setitem__("public_tuning", True),
                            lambda r: r.__setitem__("accepted", not r["accepted"]), lambda r: r["best"].__setitem__("large", 4.),
                            lambda r: r["provenance"]["incumbent"].__setitem__("mode", "cohort" if r["provenance"]["incumbent"]["mode"] == "eight" else "eight"),
                            lambda r: r["provenance"]["large"].__setitem__("source_hashes", {})):
                        fails(lambda: validate_recipe(reseal(mutate))); checks_box[0] += 1
                    if held_value["mode"] == "cohort":
                        for mutate in (lambda r: r["provenance"]["incumbent"]["cohort_recipe"].__setitem__("accepted", False),
                                lambda r: r["provenance"]["incumbent"]["cohort_recipe"]["weights"].__setitem__("dual", 4.)):
                            fails(lambda: validate_recipe(reseal(mutate))); checks_box[0] += 1
                        for value in (.5, .4):  # accepted cohort must strictly beat the eight baseline
                            def lower(r, value=value):
                                h = r["provenance"]["incumbent"]; h["dev_recall_at_10"] = h["cohort_recipe"]["dev_recall_at_10"] = value
                                r["incumbent_dev_recall_at_10"] = r["trials"][0]["dev_recall_at_10"] = value
                                r["best"] = max(r["trials"], key=lambda t: t["dev_recall_at_10"])
                                r["dev_recall_at_10"] = r["best"]["dev_recall_at_10"]; r["accepted"] = r["best"]["dev_recall_at_10"] > value
                                r["rejected"] = not r["accepted"]; r["weights"]["large"] = r["best"]["large"]
                            fails(lambda: validate_recipe(reseal(lower))); checks_box[0] += 1
                return sealed
            checks_box = [0]
            held8 = {"mode": "eight", "cohort_recipe": None, "eight": {**identity8, "dev_recall_at_10": .5}, "weights": dict(fixed), "dev_recall_at_10": .5}
            run_dev_test("large_eight", held8, {**base_terms, "large": helpful}, True); checks += 1
            run_dev_test("large_eight_tied", held8, {**base_terms, "large": base_terms["sparse"]}, False); checks += 1
            held_c = {"mode": "cohort", "cohort_recipe": {"recipe_fingerprint": signature("c"), "recipe_sha256": signature("cf"),
                "dev_receipt_sha256": signature("cd"), "accepted": True, "weights": cohort_recipe["weights"], "dev_recall_at_10": 1.},
                "eight": {**identity8, "dev_recall_at_10": .5}, "cohort_provenance": {"c": 1},
                "weights": dict(cohort_recipe["weights"]), "dev_recall_at_10": 1.}
            run_dev_test("large_cohort_tied", held_c, {**cohort_terms, "large": helpful}, False); checks += 1  # already 1.0: no strict gain
            checks += checks_box[0]
        # ---- invalid CSVs rejected by the reused official validator
        rows = [{"query_id": q} for q in test_ids]
        header = ["query_id"] + [f"item_id_{i}" for i in range(1, 11)]
        good_rows = [["synthetic_t0", *map(str, range(10))], ["synthetic_t1", *map(str, range(10, 20))]]
        def csv_check(lines):
            path = root / "candidate.csv"
            with path.open("w", encoding="utf-8", newline="") as stream: csv.writer(stream).writerows(lines)
            eight.seven.validate_csv(path, catalog, rows)
        csv_check([header, *good_rows]); checks += 1
        for lines in ([header[:-1], *good_rows], [header, good_rows[0]], [header, good_rows[1], good_rows[0]],
                [header, good_rows[0], ["synthetic_t1", *map(str, range(10, 19)), "10"]],
                [header, good_rows[0], ["synthetic_t1", *map(str, range(10, 19)), "99"]]):
            fails(lambda: csv_check(lines)); checks += 1
    parsed = parser_for().parse_args(["--large-scores", "l", "dev", "--incumbent-run", "c"])
    require(parsed.large_scores == Path("l") and parsed.incumbent_run == Path("c") and parsed.func == dev, 7); checks += 1
    emit(self_test_passed=1, checks=checks, large_engine_interoperable=1)


if __name__ == "__main__": sys.exit(main())
