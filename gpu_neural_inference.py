"""Optional ORIGINAL-NN model inference without the FIT/DEV training arrays.

    python gpu_neural_inference.py self-test
    python gpu_neural_inference.py --data-dir D --ltr-run LTR --run-dir NN_COPY predict

Use a separate deployment COPY of the completed original NN run. Never switch
an active training/prediction job to this wrapper. It invokes unchanged
gpu_neural_rerank.predict, replacing ONLY its inputs binding inside this private
process, restored in finally. No inference runs on import. The original engine,
forward math, scoring config, test chunks, CSV and prediction receipt stay exact.

Required LTR metadata: run.json,prepare.json,selection.json,ranker.txt,
alignment.npz,dev_scores.npz, four contexts/fold_i/fold.json records. NN_COPY:
run.json,selection.json,best.pt,normalization.npz,dev_scores.npz. Requires ALL
original LTR TEST artifacts used by gn.verified_test: full features_test.npy,
candidates_test.npy, test_scores.npy/test_scores.npz, predictions.csv,
prediction_receipt.json and every contexts/test/chunk_*.json proof. Building
those test features remains a SEPARATE original-LTR stage. Actual release-order
catalog/test IDs are checked against the provided data, only inside Python.

The four features/candidates FIT/DEV arrays are NOT read, even if present. Their
expected hashes remain unchanged in the reconstructed source, which must equal
the source embedded in the hash-verified original best.pt (frozen
load_checkpoint). All tiny fold/OOF metadata, model, norm and both dev score
files are independently verified. No dummy arrays/base scores are substituted;
predict does not consume training values. No normalization is refitted.

inference_attestation.json separately records wrapper/source/input/output hashes,
checks performed and skipped. It explicitly does NOT attest training-array
bytes or recompute dev predictions. Existing output CSV/attestation is refused.
Only predict/self-test; CPU4, bounded original mmap/chunk inference. No training,
downloads, network, audit scoring or model/source edits. This is MODEL FORWARD
on complete verified TEST FEATURES, unlike replay_eight_nov20 cached-score
fusion. Real runtime/RAM unmeasured; --memory-gb is the original RSS guard.
Numeric stdout only. Errors:2 CLI,3 missing,4 overwrite,6 numeric,7 identity,9 RSS.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import gc
import io
import json
import math
from pathlib import Path
import sys
import tempfile

sys.dont_write_bytecode = True
import numpy as np
import torch
import gpu_neural_rerank as gn

ROOT = Path(__file__).resolve().parent
FIT, DEV, CATALOG, TEST = 16000, 2000, 50000, 19858
SKIPPED = ("features_fit.npy", "features_dev.npy", "candidates_fit.npy", "candidates_dev.npy")
ALIGNMENT = ("fit_indices", "dev_indices", "fit_labels", "dev_labels",
             "fit_query_ids", "dev_query_ids", "catalog_item_ids")


def validate_alignment(alignment):
    a = alignment
    gn.require(len(a["fit_indices"]) == len(a["fit_labels"]) == FIT
        and len(a["dev_indices"]) == len(a["dev_labels"]) == DEV
        and len(a["catalog_item_ids"]) == len(np.unique(a["catalog_item_ids"])) == CATALOG, 7)
    for split, count in (("fit", FIT), ("dev", DEV)):
        indices, labels, ids = (a[split+n] for n in ("_indices", "_labels", "_query_ids"))
        gn.require(np.issubdtype(indices.dtype, np.integer) and np.issubdtype(labels.dtype, np.integer)
            and indices.shape == labels.shape == ids.shape == (count,)
            and len(np.unique(indices)) == len(np.unique(ids)) == count
            and indices.min() >= 0 and indices.max() < FIT+DEV+2000
            and labels.min() >= 0 and labels.max() < CATALOG, 7)
    gn.require(not np.intersect1d(a["fit_indices"], a["dev_indices"]).size, 7)


def metadata(args):
    root = args.ltr_run
    run = gn.read(root/"run.json"); fp = run.pop("fingerprint")
    gn.require(gn.signature(run) == fp and run["version"] == 1 and run["seed"] == gn.SEED
        and run["width"] == gn.WIDTH and run["candidates"] == gn.K
        and run["folds"] == 4 and run["word_epochs"] == 3, 7)
    run["fingerprint"] = fp
    gn.require(set(run["data"]) == {"catalog.json", "train_gold.json", "test_queries.json"}
        and {"gpu_ltr_rebuild.py", "common.py", "next_words.py", "crossfit_rank.py"} <= set(run["code"]), 7)
    for name, sha in run["code"].items(): gn.verified_file(gn.ROOT, name, sha)
    for name, sha in run["data"].items(): gn.verified_file(args.data_dir, name, sha)
    prepared, selected = gn.read(root/"prepare.json"), gn.read(root/"selection.json")
    gn.require(prepared["fingerprint"] == selected["fingerprint"] == fp
        and prepared["features"] == gn.WIDTH and prepared["fit_in_sample_features"] is False
        and prepared["audit_scored"] is False and selected["oof_fit_features"] is True
        and selected["fit_only"] is True and selected["audit_used"] is False
        and selected["feature_width"] == gn.WIDTH and selected["candidate_count"] == gn.K
        and set(SKIPPED)|{"alignment.npz"} <= prepared["artifacts"].keys(), 7)
    # Preserve every original expected hash verbatim; do not touch training arrays.
    for name, sha in prepared["artifacts"].items():
        gn.require(Path(name).name == name, 7)
        if name not in SKIPPED: gn.verified_file(root, name, sha)
    gn.verified_file(root, "ranker.txt", selected["model_sha256"])
    gn.verified_file(root, "dev_scores.npz", selected["dev_scores_sha256"])
    with np.load(root/"alignment.npz", allow_pickle=False) as z:
        alignment = {name: z[name] for name in ALIGNMENT}
    validate_alignment(alignment)
    seen = []; fit_set = set(alignment["fit_indices"].tolist()); folds = {}
    for i in range(4):
        path = root/"contexts"/f"fold_{i}"/"fold.json"; proof = gn.read(path)
        training, validation = set(proof["training"]), set(proof["validation"])
        gn.require(training|validation == fit_set and not training&validation and training and validation
            and proof["global_dev_excluded"] and proof["global_audit_excluded"]
            and proof["checkpoint_selection"] is False, 7)
        seen.extend(proof["validation"]); folds[path.relative_to(root).as_posix()] = gn.digest(path)
    gn.require(len(seen) == len(set(seen)) == FIT and set(seen) == fit_set, 7)
    source = {"ltr_fingerprint": fp, "ltr_run_sha256": gn.digest(root/"run.json"),
        "prepared_sha256": gn.digest(root/"prepare.json"), "selection_sha256": gn.digest(root/"selection.json"),
        "lgbm_sha256": selected["model_sha256"], "alignment_sha256": gn.digest(root/"alignment.npz"),
        "artifacts": prepared["artifacts"], "data_hashes": run["data"], "ltr_code_hashes": run["code"],
        "nn_code_hashes": gn.code_hashes()}
    source["fingerprint"] = gn.signature(source)
    return {"source": source, "run": run, "alignment": alignment, "arrays": {}}, selected, folds


def score_file(path, ids, source, checkpoint, config, expected_pool=None):
    with np.load(path, allow_pickle=False) as z:
        gn.require({"pool", "scores", "query_ids", "checkpoint_sha256", "model_sha256",
            "data_hashes_json", "scoring_config_json"} <= set(z.files), 7)
        pool, scores = z["pool"], z["scores"]
        gn.require(z["query_ids"].tolist() == ids.tolist()
            and str(z["checkpoint_sha256"]) == str(z["model_sha256"]) == checkpoint
            and json.loads(str(z["data_hashes_json"])) == source["data_hashes"]
            and json.loads(str(z["scoring_config_json"])) == config, 7)
    gn.validate_candidates(pool, len(ids))
    gn.require(scores.shape == pool.shape and np.isfinite(scores).all(), 6)
    if expected_pool is not None: gn.require(np.array_equal(pool, expected_pool), 7)
    return pool


def verify_nn(args, bundle, ltr_selected):
    root, source = args.run_dir, bundle["source"]
    selected = gn.read(root/"selection.json"); config = selected["config"]
    gn.require(selected["source_fingerprint"] == source["fingerprint"]
        and selected["fit_only"] is True and selected["audit_scored"] is False
        and selected["selection_biased_dev"] is True
        and config["width"] == gn.WIDTH and config["pool"] == gn.K, 7)
    for name, key in (("best.pt", "best_sha256"), ("normalization.npz", "normalization_sha256"),
                      ("dev_scores.npz", "dev_scores_sha256")):
        gn.verified_file(root, name, selected[key])
    gn.require(gn.read(root/"run.json") == {"source": source, "config": config}, 7)
    best = gn.load_checkpoint(root/"best.pt", source, config)
    choice = best["state"]["best"]
    gn.require(selected["best"] == choice and choice["nn_variant"] in ("raw", "ema")
        and choice["offset"] == 30 and choice["lgbm_weight"] in (0., 1.)
        and choice["nn_weight"] in (.25, .5, 1.) and 1 <= choice["epoch"] <= 12, 7)
    chosen = best["chosen_state_dict"]; variant = best[choice["nn_variant"]]
    gn.require(set(chosen) == set(variant) and all(torch.equal(chosen[n], variant[n]) for n in chosen), 7)
    model = gn.Ranker(gn.WIDTH); expected = model.state_dict()
    gn.require(set(chosen) == set(expected) and all(chosen[n].shape == expected[n].shape
        and chosen[n].dtype == expected[n].dtype and torch.isfinite(chosen[n]).all().item() for n in chosen), 7)
    model.load_state_dict(chosen, strict=True)
    with np.load(root/"normalization.npz", allow_pickle=False) as z:
        mean, std = z["mean"], z["std"]
        sample = z["fit_sample_original_indices"]
        gn.require(np.array_equal(mean, best["mean"]) and np.array_equal(std, best["std"])
            and mean.shape == std.shape == (gn.WIDTH,) and mean.dtype == std.dtype == np.float32
            and np.isfinite(mean).all()
            and np.isfinite(std).all() and (std >= .03).all()
            and sample.ndim == 1 and np.issubdtype(sample.dtype, np.integer)
            and 0 < len(sample) <= 128 and len(np.unique(sample)) == len(sample)
            and set(sample.tolist()) <= set(bundle["alignment"]["fit_indices"].tolist()), 7)
    frozen = gn.scoring_config(source, best, selected["normalization_sha256"])
    gn.require(frozen == selected["scoring_config"], 7)
    if args.eval_batch_size is None: args.eval_batch_size = config["eval_batch_size"]
    gn.require(args.eval_batch_size == config["eval_batch_size"], 7)
    expected_ltr = {"fingerprint": source["ltr_fingerprint"], "code_hashes": source["ltr_code_hashes"],
                    "candidates": gn.K, "features": gn.WIDTH}
    ids = bundle["alignment"]["dev_query_ids"]
    pool = score_file(args.ltr_run/"dev_scores.npz", ids, source, source["lgbm_sha256"], expected_ltr)
    score_file(root/"dev_scores.npz", ids, source, selected["best_sha256"], frozen, pool)
    return {"best_sha256": selected["best_sha256"], "normalization_sha256": selected["normalization_sha256"],
        "nn_dev_scores_sha256": selected["dev_scores_sha256"], "ltr_dev_scores_sha256": ltr_selected["dev_scores_sha256"],
        "nn_run_sha256": gn.digest(root/"run.json"), "nn_selection_sha256": gn.digest(root/"selection.json"),
        "scoring_config": frozen}


def release_order(args, bundle):
    orders = {}
    for name, key, count in (("catalog.json", "item_id", CATALOG), ("test_queries.json", "query_id", TEST)):
        values = gn.read(args.data_dir/name)
        ids = [str(row[key]) for row in values]; del values; gc.collect()
        gn.require(len(ids) == len(set(ids)) == count, 7); orders[name] = ids
        gn.memory_guard(args)
    gn.require(orders["catalog.json"] == bundle["alignment"]["catalog_item_ids"].tolist(), 7)
    # Frozen verified_test checks this SAME immutable CSV again, then its test
    # arrays/chunks/candidate order. This establishes actual release-order linkage
    # without changing/wrapping gn.verified_test or fabricating test arrays.
    proof = gn.read(args.ltr_run/"prediction_receipt.json")
    gn.verified_file(args.ltr_run, "predictions.csv", proof["csv_sha256"])
    with (args.ltr_run/"predictions.csv").open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        gn.require(next(reader) == ["query_id"]+[f"item_id_{i}" for i in range(1, 11)], 7)
        ids = []
        for row in reader:
            gn.require(len(row) == 11, 7); ids.append(row[0])
    gn.require(ids == orders["test_queries.json"], 7)
    return {"catalog_order_sha256": gn.array_hash(bundle["alignment"]["catalog_item_ids"]),
            "test_order_sha256": gn.array_hash(np.asarray(ids, dtype=str))}


def deployment_inputs(args, evidence):
    bundle, selected, folds = metadata(args)
    evidence.update(verify_nn(args, bundle, selected))
    evidence.update(release_order(args, bundle))
    evidence.update(source=bundle["source"], fold_metadata_sha256=folds)
    return bundle


@contextlib.contextmanager
def scoped_inputs(provider):
    original = gn.inputs
    gn.inputs = provider
    try: yield
    finally: gn.inputs = original


def predict(args):
    gn.require(not (args.run_dir/"predictions.csv").exists()
        and not (args.run_dir/"inference_attestation.json").exists(), 4)
    evidence = {}
    with scoped_inputs(lambda current: deployment_inputs(current, evidence)):
        gn.predict(args)  # Only gn.inputs is replaced; all test/forward code stays exact.
    proof = gn.read(args.run_dir/"prediction_receipt.json")
    gn.require(proof["source_fingerprint"] == evidence["source"]["fingerprint"]
        and proof["scoring_config"] == evidence["scoring_config"]
        and proof["query_order_sha256"] == evidence["test_order_sha256"]
        and proof["best_sha256"] == evidence["best_sha256"]
        and proof["csv_sha256"] == gn.digest(args.run_dir/"predictions.csv")
        and proof["scores_sha256"] == gn.digest(args.run_dir/"test_scores.npz"), 7)
    attestation = {"version": 1, "model_forward_on_test_features": True, "cached_score_replay": False,
        "wrapper_sha256": gn.digest(Path(__file__)), "frozen_nn_code_hashes": gn.code_hashes(),
        "verified": ["LTR metadata/source/data hashes", "alignment and fold exclusion metadata",
            "checkpoint SHA and embedded complete source/config", "chosen state exactly raw/EMA selection",
            "norm SHA and checkpoint values", "LTR and NN dev export hashes/metadata/order/pools",
            "actual catalog/test release order", "ORIGINAL gn.verified_test full test/chunk/candidate proofs",
            "ORIGINAL gn.predict NN+LGBM forward and output receipts"],
        "skipped": {n: {"expected_sha256": evidence["source"]["artifacts"][n],
            "bytes_verified": False, "required_for_inference": False} for n in SKIPPED},
        "training_array_bytes_verified": False, "normalization_refitted": False,
        "dev_forward_recomputed": False, "training_provenance_attested_by_pinned_checkpoint": True,
        "evidence": evidence, "prediction_receipt_sha256": gn.digest(args.run_dir/"prediction_receipt.json"),
        "test_scores_sha256": proof["scores_sha256"], "csv_sha256": proof["csv_sha256"],
        "audit_scored": False, "gold_injected": False, "data_hashes": evidence["source"]["data_hashes"]}
    gn.atomic_json(args.run_dir/"inference_attestation.json", attestation)
    gn.emit(inference_attested=1, training_arrays_verified=0, queries=TEST)


def parser_for():
    p = gn.NumericParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    def flags(x, suppress=False):
        d = lambda v: argparse.SUPPRESS if suppress else v
        for name in ("data-dir", "ltr-run", "run-dir"): x.add_argument("--"+name, type=Path, default=d(None))
        x.add_argument("--memory-gb", type=float, default=d(3.))
        x.add_argument("--eval-batch-size", type=int, choices=(32, 64), default=d(None))
    flags(p); sub = p.add_subparsers(dest="command", required=True, parser_class=gn.NumericParser)
    for name, fn in (("predict", predict), ("self-test", self_test)):
        x = sub.add_parser(name); flags(x, True); x.set_defaults(func=fn)
    return p


def main(argv=None):
    try:
        args = parser_for().parse_args(argv)
        gn.require(math.isfinite(args.memory_gb) and 1 <= args.memory_gb <= 9, 2)
        if args.command != "self-test":
            from prepare_nov20_replay import clean
            for name in ("data_dir", "ltr_run", "run_dir"):
                gn.require(getattr(args, name) is not None, 2); setattr(args, name, clean(getattr(args, name)))
            for source in (args.data_dir, args.ltr_run):
                gn.require(args.run_dir != source and source not in args.run_dir.parents
                    and args.run_dir not in source.parents, 2)
            gn.require(args.run_dir.is_dir(), 3)
        with gn.threadpool_limits(limits=4): args.func(args)
        return 0
    except KeyboardInterrupt: gn.emit(interrupted=1); return 130
    except Exception as e:
        code = getattr(e, "code", 1); gn.emit(error_code=code); return code


def self_test(args):
    from unittest.mock import patch
    import copy
    checks = 0
    def fails(fn, code=7):
        try: fn()
        except Exception as e: gn.require(getattr(e, "code", None) == code, 7)
        else: gn.require(False, 7)
    with tempfile.TemporaryDirectory(prefix="neural_inference_synthetic_") as temporary:
        root = Path(temporary); ltr = root/"ltr"; nn = root/"nn"; data = root/"data"
        for folder in (ltr, nn, data): folder.mkdir()
        width, nfit, ndev, ncat, ntest = 6, 8, 2, 500, 3
        catalog = [{"item_id": str(i)} for i in range(ncat)]
        queries = [{"query_id": f"synthetic_test_{i}"} for i in range(ntest)]
        for name, value in (("catalog.json", catalog), ("train_gold.json", [{"synthetic": 1}]), ("test_queries.json", queries)):
            gn.atomic_json(data/name, value)
        source_names = ("gpu_ltr_rebuild.py", "common.py", "next_words.py", "crossfit_rank.py")
        run = {"version": 1, "seed": 42, "width": width, "candidates": 400, "folds": 4, "word_epochs": 3,
            "code": {n: gn.digest(ROOT/n) for n in source_names},
            "data": {n: gn.digest(data/n) for n in ("catalog.json", "train_gold.json", "test_queries.json")},
            "words_model": "synthetic-words", "chunk_size": 2}
        run["fingerprint"] = gn.signature(run); gn.atomic_json(ltr/"run.json", run)
        alignment = {"fit_indices": np.arange(nfit), "dev_indices": np.arange(nfit, nfit+ndev),
            "fit_labels": np.arange(nfit), "dev_labels": np.arange(ndev),
            "fit_query_ids": np.asarray([f"synthetic_fit_{i}" for i in range(nfit)]),
            "dev_query_ids": np.asarray([f"synthetic_dev_{i}" for i in range(ndev)]),
            "catalog_item_ids": np.asarray([str(i) for i in range(ncat)])}
        gn.atomic_npz(ltr/"alignment.npz", **alignment)
        artifacts = {n: gn.signature("missing-"+n) for n in SKIPPED}; artifacts["alignment.npz"] = gn.digest(ltr/"alignment.npz")
        prepared = {"fingerprint": run["fingerprint"], "features": width, "fit_in_sample_features": False,
            "audit_scored": False, "artifacts": artifacts}; gn.atomic_json(ltr/"prepare.json", prepared)
        (ltr/"ranker.txt").write_bytes(b"synthetic-booster-no-training")
        pool = np.tile(np.arange(400, dtype=np.int32), (ndev, 1)); dev_scores = np.tile(np.arange(400), (ndev, 1)).astype(np.float32)
        cfg_ltr = {"fingerprint": run["fingerprint"], "code_hashes": run["code"], "candidates": 400, "features": width}
        gn.atomic_npz(ltr/"dev_scores.npz", pool=pool, scores=dev_scores, query_ids=alignment["dev_query_ids"],
            checkpoint_sha256=np.array(gn.digest(ltr/"ranker.txt")), model_sha256=np.array(gn.digest(ltr/"ranker.txt")),
            data_hashes_json=np.array(json.dumps(run["data"])), scoring_config_json=np.array(json.dumps(cfg_ltr)))
        ltr_selection = {"fingerprint": run["fingerprint"], "oof_fit_features": True, "fit_only": True,
            "audit_used": False, "feature_width": width, "candidate_count": 400,
            "model_sha256": gn.digest(ltr/"ranker.txt"), "dev_scores_sha256": gn.digest(ltr/"dev_scores.npz")}
        gn.atomic_json(ltr/"selection.json", ltr_selection)
        for fold in range(4):
            val = list(range(fold*2, fold*2+2)); tr = [i for i in range(nfit) if i not in val]
            gn.atomic_json(ltr/"contexts"/f"fold_{fold}"/"fold.json", {"training": tr, "validation": val,
                "global_dev_excluded": True, "global_audit_excluded": True, "checkpoint_selection": False})
        opts = argparse.Namespace(data_dir=data, ltr_run=ltr, run_dir=nn, memory_gb=3., eval_batch_size=None)
        original_inputs = gn.inputs
        with patch.multiple(__name__, FIT=nfit, DEV=ndev, CATALOG=ncat, TEST=ntest), patch.object(gn, "WIDTH", width):
            bundle, selected, _ = metadata(opts)
            gn.require(all(not (ltr/n).exists() for n in SKIPPED) and bundle["arrays"] == {} and "base" not in bundle); checks += 1
            config = gn.train_config(argparse.Namespace(batch_size=32, eval_batch_size=64, save_every=50, memory_gb=3.), width)
            gn.seed_all(); model = gn.Ranker(width); state = copy.deepcopy(model.state_dict())
            choice = {"epoch": 1, "nn_variant": "ema", "lgbm_weight": 1., "nn_weight": .5, "offset": 30, "dev_recall_at_10": .5}
            checkpoint = {"version": 1, "source": bundle["source"], "config": config, "state": {"best": choice},
                "mean": np.zeros(width, np.float32), "std": np.ones(width, np.float32),
                "raw": copy.deepcopy(state), "ema": copy.deepcopy(state), "chosen_state_dict": copy.deepcopy(state)}
            gn.atomic_torch(nn/"best.pt", checkpoint)
            gn.atomic_npz(nn/"normalization.npz", mean=checkpoint["mean"], std=checkpoint["std"], fit_sample_original_indices=np.arange(nfit))
            frozen = gn.scoring_config(bundle["source"], checkpoint, gn.digest(nn/"normalization.npz"))
            gn.export(nn/"dev_scores.npz", pool, dev_scores, alignment["dev_query_ids"], gn.digest(nn/"best.pt"), bundle["source"], frozen)
            gn.atomic_json(nn/"run.json", {"source": bundle["source"], "config": config})
            nn_selection = {"source_fingerprint": bundle["source"]["fingerprint"], "config": config,
                "best_sha256": gn.digest(nn/"best.pt"), "normalization_sha256": gn.digest(nn/"normalization.npz"),
                "dev_scores_sha256": gn.digest(nn/"dev_scores.npz"), "fit_only": True, "audit_scored": False,
                "selection_biased_dev": True, "best": choice, "scoring_config": frozen}
            gn.atomic_json(nn/"selection.json", nn_selection)
            verify_nn(opts, bundle, selected); checks += 1
            ids = np.asarray([r["query_id"] for r in queries])
            dummy_top = np.tile(np.arange(10), (ntest, 1)); gn.write_csv(ltr/"predictions.csv", ids, alignment["catalog_item_ids"], dummy_top)
            gn.atomic_json(ltr/"prediction_receipt.json", {"csv_sha256": gn.digest(ltr/"predictions.csv")})
            release_order(opts, bundle); checks += 1
            before = (nn/"normalization.npz").read_bytes(); (nn/"normalization.npz").write_bytes(before+b"tamper")
            fails(lambda: verify_nn(opts, bundle, selected)); (nn/"normalization.npz").write_bytes(before); checks += 1
            old = (nn/"best.pt").read_bytes(); (nn/"best.pt").write_bytes(old+b"tamper")
            fails(lambda: verify_nn(opts, bundle, selected)); (nn/"best.pt").write_bytes(old); checks += 1
            bad = copy.deepcopy(bundle); bad["source"]["artifacts"][SKIPPED[0]] = "changed"
            bad["source"]["fingerprint"] = gn.signature({k: v for k, v in bad["source"].items() if k != "fingerprint"})
            fails(lambda: gn.load_checkpoint(nn/"best.pt", bad["source"], config)); checks += 1
            saved_queries = (data/"test_queries.json").read_bytes(); gn.atomic_json(data/"test_queries.json", queries[::-1])
            fails(lambda: release_order(opts, bundle)); (data/"test_queries.json").write_bytes(saved_queries); checks += 1
            saved_prepare = (ltr/"prepare.json").read_bytes()
            altered = copy.deepcopy(prepared); altered["artifacts"][SKIPPED[0]] = gn.signature("changed-expectation")
            gn.atomic_json(ltr/"prepare.json", altered)
            altered_bundle, altered_selected, _ = metadata(opts)
            fails(lambda: verify_nn(opts, altered_bundle, altered_selected))
            (ltr/"prepare.json").write_bytes(saved_prepare); checks += 1
            saved_scores = (nn/"dev_scores.npz").read_bytes(); (nn/"dev_scores.npz").write_bytes(saved_scores+b"tamper")
            fails(lambda: verify_nn(opts, bundle, selected)); (nn/"dev_scores.npz").write_bytes(saved_scores); checks += 1
            # A rehashed synthetic checkpoint still cannot select inconsistent weights.
            inconsistent = copy.deepcopy(checkpoint)
            name = next(iter(inconsistent["chosen_state_dict"]))
            inconsistent["chosen_state_dict"][name] = inconsistent["chosen_state_dict"][name]+1
            gn.atomic_torch(nn/"best.pt", inconsistent)
            gn.atomic_json(nn/"selection.json", {**nn_selection, "best_sha256": gn.digest(nn/"best.pt")})
            fails(lambda: verify_nn(opts, bundle, selected))
            (nn/"best.pt").write_bytes(old); gn.atomic_json(nn/"selection.json", nn_selection); checks += 1
            # Actual frozen NN/LGBM scoring path on tiny400 pools, no training.
            rng = np.random.default_rng(42); x = rng.normal(size=(ntest, 400, width)).astype(np.float32)
            test_pool = np.tile(np.arange(400, dtype=np.int32), (ntest, 1))
            class Booster:
                def __init__(self, **kwargs): pass
                def predict(self, values, **kwargs): return values[:, 0]
            expected = gn.combine(x[:, :, 0], gn.network_scores(model, x, checkpoint["mean"], checkpoint["std"], 64), choice)
            with patch.object(gn, "verified_test", return_value=(x, test_pool, ids)), \
                 patch.object(gn.lgb, "Booster", Booster), contextlib.redirect_stdout(io.StringIO()): predict(opts)
            with np.load(nn/"test_scores.npz", allow_pickle=False) as z:
                gn.require(np.array_equal(z["scores"], expected) and json.loads(str(z["scoring_config_json"])) == frozen)
            attestation = gn.read(nn/"inference_attestation.json")
            gn.require(attestation["training_array_bytes_verified"] is False
                and attestation["model_forward_on_test_features"] is True and gn.inputs is original_inputs); checks += 1
            fails(lambda: predict(opts), 4); checks += 1
            with scoped_inputs(lambda _: (_ for _ in ()).throw(gn.NeuralError(7))):
                fails(lambda: gn.inputs(opts))
            gn.require(gn.inputs is original_inputs); checks += 1
    gn.emit(self_test_passed=1, checks=checks)


if __name__ == "__main__": sys.exit(main())
