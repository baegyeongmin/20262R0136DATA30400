"""Fixed all20k final-refit TEST publisher, no held-out DEV selection or API.

run: historical56b parent CLI (root/dev-result/test-dir/decision/ltr-result and
their hashes), plus --published-csv --published-receipt/sha --train-dir
--train-completion-sha --reference-receipt-sha --new-export --new-test-receipt-sha
--release/sha --authorization/sha --predeclaration/sha --output-dir NEW.

Private15e/56b/7629 capture reproduces1493 then protecteda376/1500 CSV/top10
BEFORE new TEST NPZ decode. Original public TREE, only Large slot10/weight2/RRF30
changes. Fresh b202/9795 fixed-final-refit authority; no F1492 override, no fake
held-out gain, no Lambda recipe. Training used former DEV and AUDIT labels.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, os, sys, tempfile
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
PARENT = ("publish_catalog_large_b_test_v1.py", "15e1699eb9137d27ebef62f1625d8c9659c010289d375c7272dc586aeb5cd61f")
TEST = ("gpu_protected_all20k_test_v1.py", "18690c3ca825e25061816124efa7f15346c9fe8b324576bf3f9670274aa63367")
DELEGATION_SHA = "b202f0be14b07726ef1c384cb027d089c677456817ec854f702e385b2a4569a4"
PREDECLARATION_SHA = "9795c8f52d70bdb815538a6cbe564d179d52ec7bb7886e6789a4186e7657b069"
ELIGIBILITY = "fixed_final_refit_no_heldout_selection"
CSV_OFFICIAL, CSV_ALIAS, TOP_FILE = "2025320605_final.csv", "predictions.csv", "protected_all20k_test_top10.npz"


def load(pair, alias):
    path = ROOT / pair[0]
    if type(pair[1]) is not str or hashlib.sha256(path.read_bytes()).hexdigest() != pair[1]: raise SystemExit('{"error":7}')
    spec = importlib.util.spec_from_file_location(alias, path); m = importlib.util.module_from_spec(spec)
    sys.modules[alias] = m; spec.loader.exec_module(m)
    if hashlib.sha256(path.read_bytes()).hexdigest() != pair[1]: raise SystemExit('{"error":7}')
    return m


b = load(PARENT, "_all20k_frozen_public_parent")
need, Error, record, sha, read, subset, canonical = b.need, b.Error, b.record, b.sha, b.read, b.subset, b.canonical


def check_authority(d, expected):
    subset(d, {"version": 1, "kind": "protected_all20k_test_release_v1", "signed_by": "PM",
        "created_by": "/root/night_package_finalizer", "delegated_by_sha256": DELEGATION_SHA,
        "predeclaration_sha256": PREDECLARATION_SHA, "eligibility": ELIGIBILITY,
        "train_rows": 20000, "updates": 625, "former_dev_labels_used_in_training": True,
        "former_audit_labels_used_in_training": True, "heldout_dev_available": False, "selected_by_dev": False,
        "slot": "large", "index": 10, "weight": 2.0, "offset": 30, "tree": "original_public_tree", "configurations": 1,
        "allow_test_inference": True, "allow_one_public_submission": True, "test_labels_used": False, "training": False,
        **expected})


def check_export(z, receipt, state, rt):
    need(set(z) == b.EXPORT_KEYS, 3)
    pool, scores, ids = z["pool"], z["scores"], z["query_ids"]
    need(pool.dtype == np.int32 and np.array_equal(pool, state["native_pool"]))
    valid = rt.fr.validate_pool(pool, 600, at_least=10)
    need(scores.dtype == np.float32 and scores.shape == pool.shape and np.isfinite(scores[valid]).all(), 6)
    need(np.isneginf(scores[~valid]).all(), 6)
    need(ids.shape == state["ids"].shape and ids.dtype.kind in "USiu" and np.array_equal(ids.astype(str), state["ids"]))
    for k in ("model_sha256", "checkpoint_sha256"): need(z[k].shape == () and str(z[k]) == receipt[k])
    raw = str(z["scoring_config_json"]).encode(); cfg = json.loads(raw)
    need(canonical(cfg) == raw and hashlib.sha256(raw).hexdigest() == receipt["model_sha256"])
    subset(cfg, {"kind": "protected_all20k_scoring_v1", "source_sha256": receipt["identity"]["train_source_sha256"],
        "heldout_validation": False, "dev_labels_used_for_training": True, "audit_labels_used_for_training": True})
    need(not ({"split", "query_ids", "test_pool", "dev_pool"} & set(cfg)))
    expected_data = {k: rt.fr.DATA_HASHES[k] for k in ("catalog.json", "train_gold.json")}
    need(json.loads(str(z["data_hashes_json"])) == expected_data)
    return pool, scores


def check_receipt(r, parity, release, release_sha, completion, rr, records, engine):
    subset(r, {"version": 1, "kind": "protected_all20k_test_receipt_v1", "complete": True,
        "source_sha256": TEST[1], "split": "test", "protocol": engine.CONFIG, "file": records["test_scores"],
        "engineering_parity": records["engineering_parity"], "model_sha256": rr["model_sha256"],
        "checkpoint_sha256": completion["terminal_adapter"]["sha256"], "scoring_config_byte_identical_to_reference": True,
        "rows": 19858, "pool_width": 600, "eligibility": ELIGIBILITY, "heldout_dev_available": False,
        "quality_metrics_computed": False, "training": False, "test_labels_used": False, "csv_created": False, "public_submission": False})
    identity = r["identity"]; need(hashlib.sha256(canonical(identity)).hexdigest() == r["identity_sha256"])
    subset(identity, {"source_sha256": TEST[1], "train_source_sha256": engine.TRAIN[1], "protocol": engine.CONFIG,
        "eligibility": ELIGIBILITY, "heldout_dev_available": False, "former_dev_labels_used_in_training": True,
        "model_sha256": rr["model_sha256"], "checkpoint_sha256": completion["terminal_adapter"]["sha256"]})
    for key, record_key in (("completion", "completion"), ("model_frozen", "model_frozen"), ("terminal", "terminal"),
        ("reference_receipt", "reference_receipt"), ("reference_scores", "reference_scores"), ("decision", "release"),
        ("authorization", "authorization"), ("predeclaration", "predeclaration")):
        need(identity["inputs"][key] == records[record_key])
    for key, value in identity["inputs"].items(): need(r["inputs"][key] == value)
    need(identity["inputs"]["input_manifest"]["sha256"] == "56d7ba8bad7f88a61b785dc4349f5d6cd487d26a7147c750f47eba698ace3d65")
    for key in ("warm_state", "anchors"): need(identity["inputs"][key] == completion["identity"]["inputs"][key])
    for key in ("tokens_test.npz", "pool_test.npz", "order.npz"):
        need(r["inputs"][key] == identity["test_records_metadata_only"][key])
    subset(parity, {"identity_sha256": r["identity_sha256"], "reference_scores": rr["file"],
        "heldout_dev_available": False, "quality_metrics_computed": False})
    engine.check_parity(parity)


def publish(rt, state, load_new, out, metadata, records, rehash):
    out = Path(out); need(not out.exists(), 4); out.mkdir(parents=True)
    b.write_new(out / "attempt.json", {"source_sha256": sha(__file__), "release_sha256": metadata["release_sha256"],
        "parent_csv_byte_parity": True, "new_score_decoded": False, "complete": False})
    pool, scores = load_new()
    term = state["math_fn"]["align"](state["pool"], pool, state["math_fn"]["source_rrf"](pool, scores))
    top = rt.top_k(state["math_fn"], state["pool"], rt.split_sum(state["prefix"], term, state["cont_term"]))
    rehash(); state["rehash_parent"]()
    with tempfile.TemporaryDirectory(prefix=".all20k_publish_", dir=out.parent) as td:
        tmp = Path(td); first, alias = tmp / CSV_OFFICIAL, tmp / CSV_ALIAS
        rt.write_csv(first, state["products"], state["ids"], top); rt.copy_fsync(first, alias)
        need(rt.validate_csv(first, state["products"], state["ids"], top) == rt.fr.ROWS)
        need(rt.validate_csv(alias, state["products"], state["ids"], top) == rt.fr.ROWS and sha(first) == sha(alias))
        with (tmp / TOP_FILE).open("xb") as f:
            np.savez_compressed(f, protected_public_parent=state["parent_top10"], final_all20k=top); f.flush(); os.fsync(f.fileno())
        files = {n: record(tmp / n) for n in (CSV_OFFICIAL, CSV_ALIAS, TOP_FILE)}
        receipt = {"version": 1, "kind": "protected_all20k_prediction_v1", "source_sha256": sha(__file__), **metadata,
            "eligibility": ELIGIBILITY, "train_rows": 20000, "updates": 625, "former_dev_labels_used_in_training": True,
            "former_audit_labels_used_in_training": True, "heldout_dev_available": False, "selected_by_dev": False,
            "base_public_score": .77016, "historical_parent_dev_hits": 1500, "no_new_heldout_quality_claim": True,
            "rows": rt.fr.ROWS, "items_per_row": 10, "slot": "large", "slot_index": 10, "slot_weight": 2.0, "offset": 30,
            "term_order": list(rt.ORDER), "weights": rt.WEIGHTS, "sum_dtype": "float32", "full_recompute": True,
            "source_native_ranks_before_alignment": True, "tree_source": "original_tree", "lambda_tree_used": False,
            "all_other_terms_frozen": True, "parent_csv_sha256": b.PUBLISHED_CSV_SHA, "parent_csv_byte_parity": True,
            "csv_sha256": files[CSV_OFFICIAL]["sha256"], "files": files, "diff_summary": rt.diff_summary(state["parent_top10"], top),
            "inputs": records, "training": False, "test_labels_used": False, "public_submission": False, "kaggle_claim": False, "complete": True}
        b.write_new(tmp / "prediction_receipt.json", receipt)
        rehash(); state["rehash_parent"]()
        for name in (CSV_OFFICIAL, CSV_ALIAS, TOP_FILE, "prediction_receipt.json"): os.replace(tmp / name, out / name)
    return {"published": 1, "rows": rt.fr.ROWS, "items_per_row": 10, "csv_sha256": files[CSV_OFFICIAL]["sha256"],
        "receipt_sha256": sha(out / "prediction_receipt.json"), "no_heldout_quality_claim": 1}


def run(a):
    engine = load(TEST, "_all20k_test_receipt_contract"); need(engine.TRAIN[1] is not None)
    root, out = Path(a.root).resolve(), Path(a.output_dir).absolute()
    need(not out.exists() and out.resolve().is_relative_to(root / "output") and out.resolve() != root / "output", 4)
    need(not any(p.is_symlink() for p in (out, *out.parents)), 4)
    paths, records = {}, {}
    def add(k, path, digest, cap=None):
        paths[k] = Path(path).resolve(); records[k] = record(path, digest, cap); return paths[k]
    add("publisher", __file__, sha(__file__)); add("test_source", ROOT / TEST[0], TEST[1]); add("train_source", ROOT / engine.TRAIN[0], engine.TRAIN[1])
    add("parent_source", ROOT / PARENT[0], PARENT[1])
    add("authorization", a.authorization, DELEGATION_SHA, 8 << 20); add("predeclaration", a.predeclaration, PREDECLARATION_SHA, 8 << 20)
    need(a.authorization_sha == DELEGATION_SHA and a.predeclaration_sha == PREDECLARATION_SHA)
    release = read(add("release", a.release, a.release_sha, 8 << 20))
    comp = read(add("completion", Path(a.train_dir) / "completion.json", a.train_completion_sha, 8 << 20))
    frozen = read(add("model_frozen", Path(a.train_dir) / "model_frozen.json", comp["model_frozen"]["sha256"], 8 << 20))
    rr = read(add("reference_receipt", Path(a.train_dir) / "reference_receipt.json", a.reference_receipt_sha, 8 << 20))
    records["terminal"] = comp["files"]["terminal_adapter.pt"]  # byte attestation; no local weight copy required
    records["reference_scores"] = rr["file"]
    engine.check_training(comp, frozen, rr, records, engine.training_contract())
    check_authority(release, {"publisher_source_sha256": records["publisher"]["sha256"], "test_source_sha256": TEST[1],
        "source_sha256": TEST[1], "train_source_sha256": engine.TRAIN[1], "completion_sha256": a.train_completion_sha,
        "terminal_sha256": records["terminal"]["sha256"], "reference_receipt_sha256": a.reference_receipt_sha,
        "reference_scores_sha256": rr["file"]["sha256"], "base_csv_sha256": b.PUBLISHED_CSV_SHA,
        "base_prediction_receipt_sha256": a.published_receipt_sha})
    add("published_csv", a.published_csv, b.PUBLISHED_CSV_SHA)
    published_receipt = read(add("published_receipt", a.published_receipt, a.published_receipt_sha, 8 << 20))
    rt = b.load_runtime()
    state = b.capture_published(rt, a, paths["published_csv"], published_receipt)
    ex = Path(a.new_export)
    r = read(add("test_receipt", ex / "test_receipt.json", a.new_test_receipt_sha, 8 << 20))
    path = add("test_scores", ex / "test_pool_scores.npz", r["file"]["sha256"], 128 << 20); need(records["test_scores"] == r["file"])
    parity = read(add("engineering_parity", ex / "engineering_parity.json", r["engineering_parity"]["sha256"], 1 << 20))
    check_receipt(r, parity, release, a.release_sha, comp, rr, records, engine)
    for p in paths.values(): need(not(out.resolve().is_relative_to(p) or p.is_relative_to(out.resolve())), 4)
    def load_new():
        with np.load(path, allow_pickle=False) as z: return check_export({k: z[k] for k in z.files}, r, state, rt)
    def rehash():
        for k, path in paths.items(): need(record(path) == records[k])
    metadata = {"release_sha256": a.release_sha, "delegated_by_sha256": DELEGATION_SHA, "predeclaration_sha256": PREDECLARATION_SHA,
        "train_source_sha256": engine.TRAIN[1], "test_source_sha256": TEST[1], "completion_sha256": a.train_completion_sha,
        "model_sha256": r["model_sha256"], "checkpoint_sha256": r["checkpoint_sha256"], "test_receipt_sha256": a.new_test_receipt_sha}
    return publish(rt, state, load_new, out, metadata, {**state["parent_records"], **records}, rehash)


def self_test():
    count = b.self_test()["checks"]  # existing44 tiny parent/callback/CSV proofs, no actual inputs
    def ok(v):
        nonlocal count
        need(v); count += 1
    def fail(fn):
        nonlocal count
        try: fn()
        except Exception as e: need(type(getattr(e, "code", None)) is int)
        else: need(False)
        count += 1
    d = {"version": 1, "kind": "protected_all20k_test_release_v1", "signed_by": "PM", "created_by": "/root/night_package_finalizer",
        "delegated_by_sha256": DELEGATION_SHA, "predeclaration_sha256": PREDECLARATION_SHA, "eligibility": ELIGIBILITY,
        "train_rows": 20000, "updates": 625, "former_dev_labels_used_in_training": True, "former_audit_labels_used_in_training": True,
        "heldout_dev_available": False, "selected_by_dev": False, "slot": "large", "index": 10, "weight": 2.0, "offset": 30,
        "tree": "original_public_tree", "configurations": 1, "allow_test_inference": True, "allow_one_public_submission": True,
        "test_labels_used": False, "training": False}
    check_authority(d, {}); ok(True)
    for k, v in (("heldout_dev_available", True), ("selected_by_dev", True), ("former_audit_labels_used_in_training", False),
        ("weight", 2), ("tree", "lambda"), ("configurations", 2), ("train_rows", 16000), ("updates", 500)):
        fail(lambda k=k, v=v: check_authority({**d, k: v}, {}))
    engine = load(TEST, "_all20k_fake_test_contract")
    rec = lambda h: {"sha256": h, "size": 123}
    records = {k: rec(hashlib.sha256(k.encode()).hexdigest()) for k in ("completion", "model_frozen", "terminal", "reference_receipt",
        "reference_scores", "release", "authorization", "predeclaration", "test_scores", "engineering_parity")}
    inp = {k: records[v] for k, v in (("completion", "completion"), ("model_frozen", "model_frozen"), ("terminal", "terminal"),
        ("reference_receipt", "reference_receipt"), ("reference_scores", "reference_scores"), ("decision", "release"),
        ("authorization", "authorization"), ("predeclaration", "predeclaration"))}
    inp.update(input_manifest=rec("56d7ba8bad7f88a61b785dc4349f5d6cd487d26a7147c750f47eba698ace3d65"),
        warm_state=rec("a" * 64), anchors=rec("b" * 64))
    tests = {n: rec(hashlib.sha256(n.encode()).hexdigest()) for n in ("tokens_test.npz", "pool_test.npz", "order.npz")}
    identity = {"source_sha256": TEST[1], "train_source_sha256": engine.TRAIN[1], "protocol": engine.CONFIG, "inputs": inp,
        "eligibility": ELIGIBILITY, "heldout_dev_available": False, "former_dev_labels_used_in_training": True,
        "model_sha256": "c" * 64, "checkpoint_sha256": records["terminal"]["sha256"], "test_records_metadata_only": tests}
    rr = {"model_sha256": "c" * 64, "file": records["reference_scores"]}
    completion = {"terminal_adapter": records["terminal"], "identity": {"inputs": {k: inp[k] for k in ("warm_state", "anchors")}}}
    r = {"version": 1, "kind": "protected_all20k_test_receipt_v1", "complete": True, "source_sha256": TEST[1],
        "split": "test", "protocol": engine.CONFIG, "file": records["test_scores"], "engineering_parity": records["engineering_parity"],
        "model_sha256": rr["model_sha256"], "checkpoint_sha256": records["terminal"]["sha256"],
        "scoring_config_byte_identical_to_reference": True, "rows": 19858, "pool_width": 600,
        "eligibility": ELIGIBILITY, "heldout_dev_available": False, "quality_metrics_computed": False, "training": False,
        "test_labels_used": False, "csv_created": False, "public_submission": False,
        "identity": identity, "identity_sha256": hashlib.sha256(canonical(identity)).hexdigest(), "inputs": {**inp, **tests}}
    parity = {"identity_sha256": r["identity_sha256"], "reference_scores": rr["file"], "heldout_dev_available": False,
        "quality_metrics_computed": False, "rows": 2000, "tolerance": .0001, "all_rows_verified": True, "test_opened": False, "max_abs_score": 0.0}
    check_receipt(r, parity, d, records["release"]["sha256"], completion, rr, records, engine); ok(True)
    for patch in ({"heldout_dev_available": True}, {"quality_metrics_computed": True}, {"identity_sha256": "0" * 64}):
        fail(lambda patch=patch: check_receipt({**r, **patch}, parity, d, records["release"]["sha256"], completion, rr, records, engine))
    for patch in ({"max_abs_score": float("nan")}, {"max_abs_score": .001}, {"test_opened": True}):
        fail(lambda patch=patch: check_receipt(r, {**parity, **patch}, d, records["release"]["sha256"], completion, rr, records, engine))
    rt = b.load_runtime(); fr = rt.fr; saved = {k: getattr(fr, k) for k in ("ROWS", "CATALOG", "WIDTH", "DEPTH")}
    try:
        fr.ROWS, fr.CATALOG, fr.WIDTH, fr.DEPTH = 2, 700, 600, 10
        pool = np.tile(np.arange(600, dtype=np.int32), (2, 1)); pool[:, -1] = -1
        scores = np.zeros(pool.shape, np.float32); scores[:, -1] = -np.inf; ids = np.array(["fake0", "fake1"])
        cfg = {"kind": "protected_all20k_scoring_v1", "source_sha256": "a" * 64, "heldout_validation": False,
            "dev_labels_used_for_training": True, "audit_labels_used_for_training": True}
        receipt = {"model_sha256": hashlib.sha256(canonical(cfg)).hexdigest(), "checkpoint_sha256": "b" * 64,
            "identity": {"train_source_sha256": "a" * 64}}
        data = {k: fr.DATA_HASHES[k] for k in ("catalog.json", "train_gold.json")}
        arrays = {"pool": pool, "scores": scores, "query_ids": ids, "model_sha256": np.array(receipt["model_sha256"]),
            "checkpoint_sha256": np.array(receipt["checkpoint_sha256"]), "scoring_config_json": np.array(canonical(cfg).decode()),
            "data_hashes_json": np.array(canonical(data).decode())}
        state = {"native_pool": pool, "ids": ids}; check_export(arrays, receipt, state, rt); ok(True)
        fail(lambda: check_export({**arrays, "query_ids": ids[::-1]}, receipt, state, rt))
        fail(lambda: check_export({**arrays, "data_hashes_json": np.array(canonical(fr.DATA_HASHES).decode())}, receipt, state, rt))
        bad = scores.copy(); bad[:, -1] = 0; fail(lambda: check_export({**arrays, "scores": bad}, receipt, state, rt))
        math_fn = fr.pure_math(ROOT / fr.REL["math"], fr.PINS["math"][0]); fr.WIDTH = 12
        tiny_pool, tiny_scores = pool[:, :12].copy(), scores[:, :12].copy()
        term = math_fn["source_rrf"](tiny_pool, tiny_scores); zero = np.zeros_like(term)
        top = rt.top_k(math_fn, tiny_pool, rt.split_sum(zero, term, zero)); products = np.array([str(i) for i in range(700)])
        events = []; state = {"pool": tiny_pool, "prefix": zero, "cont_term": zero, "products": products, "ids": ids,
            "math_fn": math_fn, "parent_top10": top, "rehash_parent": lambda: events.append("parent")}
        with tempfile.TemporaryDirectory(prefix="all20k_publish_fake_") as td:
            out = Path(td) / "new"
            result = publish(rt, state, lambda: (tiny_pool, tiny_scores), out, {"release_sha256": "c" * 64}, {}, lambda: events.append("rehash"))
            r = read(out / "prediction_receipt.json")
            ok(result["published"] == 1 and r["heldout_dev_available"] is False and r["former_audit_labels_used_in_training"] is True)
            ok("candidate_dev_hits" not in r and not r["selected_by_dev"] and r["tree_source"] == "original_tree")
            ok(sha(out / CSV_OFFICIAL) == sha(out / CSV_ALIAS) and events == ["rehash", "parent", "rehash", "parent"])
            fail(lambda: publish(rt, state, lambda: (tiny_pool, tiny_scores), out, {"release_sha256": "c" * 64}, {}, lambda: None))
            failed = Path(td) / "failed"
            fail(lambda: publish(rt, state, lambda: (tiny_pool, tiny_scores), failed, {"release_sha256": "c" * 64}, {}, lambda: need(False)))
            ok(not (failed / "prediction_receipt.json").exists() and not (failed / CSV_OFFICIAL).exists())
    finally:
        for k, v in saved.items(): setattr(fr, k, v)
    return {"self_test": 1, "checks": count, "private_data_read": 0, "model_loads": 0, "network_calls": 0}


def main(argv=None):
    class Parser(argparse.ArgumentParser):
        def error(self, message): raise Error(2)
    try:
        p = Parser(description=__doc__); sub = p.add_subparsers(dest="command", required=True); sub.add_parser("self-test"); r = sub.add_parser("run")
        for k in ("root", "dev-result", "dev-result-sha", "test-dir", "test-receipt-sha", "test-child-sha", "decision", "decision-sha",
            "published-csv", "published-receipt", "published-receipt-sha", "train-dir", "train-completion-sha", "reference-receipt-sha",
            "new-export", "new-test-receipt-sha", "release", "release-sha", "authorization", "authorization-sha", "predeclaration", "predeclaration-sha", "output-dir"):
            r.add_argument("--" + k, required=True)
        r.add_argument("--ltr-result"); r.add_argument("--ltr-result-sha")
        a = p.parse_args(argv); result = self_test() if a.command == "self-test" else run(a)
        print(json.dumps(result, sort_keys=True, allow_nan=False)); return 0
    except BaseException as e:
        code = getattr(e, "code", 7); code = code if type(code) is int and 0 < code <= 99 else 7
        print(json.dumps({"error": code})); return code


if __name__ == "__main__": raise SystemExit(main())
