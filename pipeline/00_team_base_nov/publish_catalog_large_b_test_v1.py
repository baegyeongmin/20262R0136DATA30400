"""User-override cached TEST publisher; no model, training, network or submission.

run: original replace_incumbent_large_test_runtime_v2.py arguments, PLUS
 --published-csv C --published-receipt J --published-receipt-sha H
 --new-export D --new-test-source PY --new-test-source-sha H --new-test-receipt-sha H
 --override J --override-sha H --authorization J --authorization-sha H
 --declaration J --declaration-sha H --candidate-dev-result J --candidate-dev-result-sha H
 --large-completion J --large-completion-sha H --models-frozen J --models-frozen-sha H
 --dev-export-receipt J --dev-export-receipt-sha H --output-dir NEW

The unchanged private runtime56b run() verifies its historical1493->terminal500
lineage. Only its private publish callback is scoped/replaced/restored: NO old
file is edited and NO new candidate is passed through its strict DEV gain gate.
This callback reproduces the ORIGINAL published .77016/DEV1500 CSV byte-for-byte
BEFORE opening the new export. Then only Large(slot10,w2) changes. Original tree,
all other terms, native ranks, FP32 accumulation order and stable ties stay fixed.
The new DEV1490 rejection is explicit, not relabelled as a gain. Root must provide
one raw-hash-bound PM user override; submission is a separate authorized action.
Errors: 2 CLI; 3 schema; 4 existing/path; 6 numeric; 7 integrity/replay/authority.
"""
from __future__ import annotations
import argparse
import ast
import contextlib
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
RUNTIME = ("replace_incumbent_large_test_runtime_v2.py", "56b186649fc979f087c579fe95b79583cbdc0371207a2786ba7a126fd9a1ab54")
REPLAY = ("replay_incumbent_test_v1.py", "7629c54a668252736c43cdc79c08a492be54ed08fc1a07e521bb7dc75761aa44")
PUBLISHED_CSV_SHA = "a3762973aa9cc4d62150c9f1f429e1d553c3bfa0db388d327d064a57a8508e91"
AUTHORIZATION_SHA = "14d048cb9163c191882cdab2d190515f043e612773cd2b5e44dd9ce3264fa0c0"
LARGE_CORE_SHA = "b1873c163f53d454c0d08d47d3019669116652e8de43e3a4e6f8030fc81994df"
DEV_EXPORT_SHA = "358099e97cf2a5506a59512335ae09c35d0296ce012239f4486855322a3c2f0a"
DEV_CONSUMER_SHA = "d89879687a97b87ffa78988363f8462f43c937aeda2666e7a7ebefc4d4f79079"
TEST_EXPORT = ("gpu_catalog_large_b_test_export_v1.py", "9112ceed2945cf7ed7d1e84d8174c626bc1b3bc293f9763c11a2ce8b66529712")
EXPORT_KEYS = {"pool", "scores", "query_ids", "checkpoint_sha256", "model_sha256", "scoring_config_json", "data_hashes_json"}
CSV_OFFICIAL, CSV_ALIAS, TOP_FILE = "2025320605_final.csv", "predictions.csv", "catalog_large_b_test_top10.npz"
TEST_RECEIPT, TEST_SCORES = "test_receipt.json", "test_pool_scores.npz"
MAX_SCORES_BYTES = 128 << 20


class Error(Exception):
    def __init__(self, code=7): self.code = code


def need(value, code=7):
    if not value: raise Error(code)


def canonical(value): return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
def valid_sha(value): return type(value) is str and len(value) == 64 and all(c in "0123456789abcdef" for c in value)
def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""): h.update(block)
    return h.hexdigest()


def record(path, expected=None, cap=None):
    p = Path(path)
    need(p.is_file() and not any(x.is_symlink() for x in (p, *p.parents)), 3)
    size = p.stat().st_size
    need(size > 0 and (cap is None or size <= cap), 3)
    digest = sha(p); need(expected is None or valid_sha(expected) and digest == expected)
    return {"size": size, "sha256": digest}


def read(path):
    record(path, cap=8 << 20)
    return json.loads(Path(path).read_text(encoding="utf-8-sig"), parse_constant=lambda _: need(False, 6))


def subset(obj, expected):
    need(type(obj) is dict, 3)
    for k, v in expected.items():
        need(k in obj and type(obj[k]) is type(v) and canonical(obj[k]) == canonical(v))


def load_runtime():
    p = ROOT / RUNTIME[0]; record(p, RUNTIME[1]); record(ROOT / REPLAY[0], REPLAY[1])
    spec = importlib.util.spec_from_file_location("_catalog_b_publisher_private56b", p)
    need(spec is not None and spec.loader is not None)
    m = importlib.util.module_from_spec(spec); sys.modules[spec.name] = m; spec.loader.exec_module(m)
    record(p, RUNTIME[1]); need(m.REPLAY == REPLAY)
    need(m.ORDER.index("large") == 10 and m.WEIGHTS["large"] == 2.0 and m.WEIGHTS["tree"] == 1.0)
    return m


@contextlib.contextmanager
def private_callback(runtime, callback):
    """Only this newly imported private module object changes; restore on ALL exits."""
    original = runtime.publish
    runtime.publish = callback
    try: yield
    finally: runtime.publish = original


def capture_published(rt, args, published_csv, published_receipt, expected_csv_sha=PUBLISHED_CSV_SHA):
    def capture(math_fn, state, old_load_export, ignored_output, meta, records, rehash):
        # Original1493 replay is independent of the currently published1500 CSV.
        original_sum = rt.split_sum(state["prefix"], state["old_large_term"], state["cont_term"])
        original_top = rt.top_k(math_fn, state["pool"], original_sum, k=rt.fr.DEPTH)
        need(rt.fr.compare_preserved_csv(state["csv_path"], state["products"], state["ids"], original_top) == rt.fr.ROWS)
        need(rt.csv_bytes_sha(state["products"], state["ids"], original_top[:, :10]) == sha(state["csv_path"]))
        native, scores = old_load_export()  # unchanged old500 export checker, NEVER the new B
        terminal500 = math_fn["align"](state["pool"], native, math_fn["source_rrf"](native, scores))
        del scores
        full = rt.split_sum(state["prefix"], terminal500, state["cont_term"])
        top50 = rt.top_k(math_fn, state["pool"], full, k=rt.fr.DEPTH); top10 = top50[:, :10].copy()
        subset(published_receipt, {"version": 1, "kind": "large_test_replacement_prediction_v1", "source_sha256": RUNTIME[1],
            "csv_sha256": expected_csv_sha, "complete": True, "dev_new_hits": 1500, "slot": "large", "slot_weight": 2.0,
            "term_order": list(rt.ORDER), "sum_dtype": "float32", "full_recompute": True,
            "parent_top10_matches_preserved_csv": True, "parent_csv_byte_parity": True})
        need(published_receipt["inputs"] == records)
        need(published_receipt["model_sha256"] == meta["lineage"]["model_sha256"])
        need(published_receipt["test_receipt_sha256"] == meta["test_receipt_sha256"])
        need(sha(published_csv) == expected_csv_sha)
        need(rt.fr.compare_preserved_csv(published_csv, state["products"], state["ids"], top50) == rt.fr.ROWS)
        need(rt.csv_bytes_sha(state["products"], state["ids"], top10) == expected_csv_sha)
        rehash()
        return {**state, "old_large_term": terminal500, "native_pool": native, "parent_top10": top10,
                "math_fn": math_fn, "rehash_parent": rehash, "parent_records": records, "parent_meta": meta,
                "csv_path": Path(published_csv)}
    with private_callback(rt, capture): return rt.run(args)


def check_override(d, expected):
    subset(d, {"version": 1, "kind": "catalog_large_b_test_user_override_v1", "signed_by": "PM", "user_override": True,
        "base_public_score": .77016, "base_dev_hits": 1500, "candidate_dev_hits": 1490, "candidate_dev_accepted": False,
        "replaced_slot": "large", "slot_index": 10, "weight": 2.0, "offset": 30, "all_other_terms_frozen": True,
        "tree_source": "original_tree", "configurations": 1, "test_labels_used": False, "audit_used": False, "training": False,
        **expected})
    for name in ("authorization_sha256", "publisher_source_sha256", "test_source_sha256", "declaration_sha256",
                 "base_csv_sha256", "base_prediction_receipt_sha256", "candidate_dev_result_sha256", "large_completion_sha256",
                 "models_frozen_sha256", "b_terminal_sha256", "b_anchors_sha256", "dev_export_receipt_sha256", "dev_scoring_config_sha256"):
        need(valid_sha(d.get(name)))


def check_provenance(d, completion, frozen, dev_receipt, candidate_dev, frozen_record):
    subset(completion, {"version": 1, "kind": "catalog_identity_large_paired_complete_v1", "complete": True,
        "promote_internal_only": True, "dev_used": False, "test_used": False, "audit_used": False})
    subset(completion["identity"], {"source_sha256": LARGE_CORE_SHA})
    a, b = completion["metrics"]["a"]["hits10"], completion["metrics"]["b"]["hits10"]
    need(type(a) is int and type(b) is int and 0 <= a <= b <= 1600 and b - a >= 32)
    files = completion["files"]
    need(files["models_frozen.json"] == frozen_record)
    subset(frozen, {"validation_used": False}); need(frozen["identity"] == completion["identity"])
    need(frozen["models"] == {k: files[k] for k in ("a_terminal.pt", "b_terminal.pt")})
    need(files["b_terminal.pt"]["sha256"] == d["b_terminal_sha256"] and files["b_anchors.npy"]["sha256"] == d["b_anchors_sha256"])
    subset(dev_receipt, {"version": 1, "kind": "catalog_large_b_dev_export_receipt_v1", "source_sha256": DEV_EXPORT_SHA,
        "split": "dev", "complete": True, "checkpoint_sha256": d["b_terminal_sha256"], "model_sha256": d["dev_scoring_config_sha256"],
        "scoring_config_sha256": d["dev_scoring_config_sha256"], "completion_sha256": d["large_completion_sha256"],
        "rows": 2000, "pool_width": 600, "training": False, "dev_gold_read": False, "quality_seen": False, "test_used": False})
    need(dev_receipt["inputs"]["b_terminal"] == files["b_terminal.pt"] and dev_receipt["inputs"]["b_anchors"] == files["b_anchors.npy"])
    # A rejected candidate remains rejected. This is NOT the old strict-gain gate.
    subset(candidate_dev, {"version": 1, "kind": "large_b_replacement_dev_v1", "complete": True,
        "strict_gain": False, "test_used": False, "csv_created": False, "weight_grid": False, "candidate_combinations": False})
    subset(candidate_dev["identity"], {"source_sha256": DEV_CONSUMER_SHA,
        "large_completion_sha256": d["large_completion_sha256"], "export_receipt_sha256": d["dev_export_receipt_sha256"]})
    subset(candidate_dev["diagnostics"], {"new_hits": 1490, "strict_gain": False})


def test_config(path):
    """Read only literals/subscripts, never import the CUDA producer or execute it."""
    ns = {}
    def value(n):
        if isinstance(n, ast.Constant): return n.value
        if isinstance(n, ast.Name): return ns[n.id]
        if isinstance(n, (ast.Tuple, ast.List)):
            vs = [value(x) for x in n.elts]; return tuple(vs) if isinstance(n, ast.Tuple) else vs
        if isinstance(n, ast.Dict): return {value(k): value(v) for k, v in zip(n.keys, n.values)}
        if isinstance(n, ast.Subscript): return value(n.value)[value(n.slice)]
        raise Error(3)
    for n in ast.parse(Path(path).read_text(encoding="utf-8-sig")).body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            name = n.targets[0].id
            if name in ("DEV_EXPORTER", "CORE", "PREPARER", "MODEL_PROOF_SHA", "PREPARED_SHA", "CONFIG"): ns[name] = value(n.value)
    cfg = ns["CONFIG"]
    subset(cfg, {"kind": "catalog_large_b_test_export_v1", "core_sha256": LARGE_CORE_SHA, "dev_export_source_sha256": DEV_EXPORT_SHA,
        "gpu_count": 2, "base_dev": 1500, "candidate_dev": 1490, "index": 10, "weight": 2.0,
        "no_lambda": True, "training": False, "test_labels_used": False})
    return cfg


def check_test_receipt(r, d, override_sha, source_sha, npz_record, parity, config, dev_receipt):
    subset(r, {"version": 1, "kind": "catalog_large_b_test_export_receipt_v1", "source_sha256": source_sha,
        "split": "test", "complete": True, "rows": 19858, "pool_width": 600,
        "checkpoint_sha256": d["b_terminal_sha256"], "model_sha256": d["dev_scoring_config_sha256"],
        "scoring_config_sha256": d["dev_scoring_config_sha256"], "override_sha256": override_sha,
        "completion_sha256": d["large_completion_sha256"], "dev_export_receipt_sha256": d["dev_export_receipt_sha256"],
        "scoring_config_byte_identical_to_dev": True,
        "file": npz_record, "training": False, "test_labels_used": False, "csv_created": False, "public_submission": False})
    identity = r["identity"]; need(hashlib.sha256(canonical(identity)).hexdigest() == r["identity_sha256"])
    subset(identity, {"source_sha256": source_sha, "protocol": config, "model_sha256": d["dev_scoring_config_sha256"],
        "checkpoint_sha256": d["b_terminal_sha256"], "user_override": True, "original_dev_rejected": True,
        "base_dev_hits": 1500, "candidate_dev_hits": 1490, "internal_net_hits10": 60, "gpu_count": 2})
    need(identity["sources"] == {"gpu_catalog_large_b_dev_export_v1.py": DEV_EXPORT_SHA,
        "gpu_catalog_identity_large_pilot_v1.py": LARGE_CORE_SHA,
        "catalog_identity_prepare_v1.py": "beb0bde4b37774197ff272a9ed11a343bccb34187a93e742b16d50f8f3b7cd2c"})
    expected = {"training_completion": d["large_completion_sha256"], "b_terminal": d["b_terminal_sha256"],
        "b_anchors": d["b_anchors_sha256"], "dev_receipt": d["dev_export_receipt_sha256"],
        "dev_scores": dev_receipt["file"]["sha256"], "replay_proof": dev_receipt["replay_proof_sha256"],
        "decision": override_sha, "authorization": d["authorization_sha256"],
        "input_manifest": "56d7ba8bad7f88a61b785dc4349f5d6cd487d26a7147c750f47eba698ace3d65"}
    for k, h in expected.items():
        rec = identity["inputs"][k]
        need(type(rec) is dict and set(rec) == {"sha256", "size"} and rec["sha256"] == h and type(rec["size"]) is int and rec["size"] > 0)
    subset(parity, {"identity_sha256": r["identity_sha256"], "rows": 2000, "tolerance": 1e-4,
        "all_rows_verified": True, "test_opened": False, "embedding_reference_available": False,
        "dev_scores": identity["inputs"]["dev_scores"]})
    err = parity["max_abs_score"]; need(type(err) is float and math.isfinite(err) and 0 <= err <= 1e-4, 6)


def check_export(z, d, state, rt):
    need(set(z) == EXPORT_KEYS, 3)
    p, s, ids = z["pool"], z["scores"], z["query_ids"]
    need(p.dtype == np.int32 and np.array_equal(p, state["native_pool"]))
    mask = rt.fr.validate_pool(p, 600, at_least=10)
    need(s.dtype == np.float32 and s.shape == p.shape and np.isfinite(s[mask]).all(), 6)
    need(np.isneginf(s[~mask]).all(), 6)
    need(ids.shape == state["ids"].shape and ids.dtype.kind in "USiu" and np.array_equal(ids.astype(str), state["ids"]))
    for key, value in (("checkpoint_sha256", d["b_terminal_sha256"]), ("model_sha256", d["dev_scoring_config_sha256"])):
        need(z[key].shape == () and str(z[key]) == value)
    raw = str(z["scoring_config_json"]).encode(); cfg = json.loads(raw)
    need(canonical(cfg) == raw and hashlib.sha256(raw).hexdigest() == d["dev_scoring_config_sha256"])
    subset(cfg, {"kind": "catalog_large_b_scoring_v1", "source_sha256": DEV_EXPORT_SHA, "core_sha256": LARGE_CORE_SHA,
        "arm": "b", "b_terminal_sha256": d["b_terminal_sha256"], "b_anchors_sha256": d["b_anchors_sha256"]})
    need(not ({"split", "query_ids", "test_pool", "dev_pool"} & cfg.keys()))
    need(json.loads(str(z["data_hashes_json"])) == rt.fr.DATA_HASHES)
    return p, s


def publish(rt, state, load_new, output_dir, metadata, records, rehash):
    out = Path(output_dir); need(not out.exists(), 4); out.mkdir(parents=True)
    # capture_published() has already finished BOTH exact parent replays.
    attempt = {"version": 1, "kind": "catalog_large_b_test_publish_attempt_v1", "complete": False,
               "source_sha256": sha(__file__), "parent_csv_byte_parity": True, "override_sha256": metadata["override_sha256"]}
    write_new(out / "attempt.json", attempt)
    pool, scores = load_new()
    new_term = state["math_fn"]["align"](state["pool"], pool, state["math_fn"]["source_rrf"](pool, scores))
    full = rt.split_sum(state["prefix"], new_term, state["cont_term"])  # full ordered FP32 sum, NEVER subtract
    top = rt.top_k(state["math_fn"], state["pool"], full)
    rehash(); state["rehash_parent"]()
    with tempfile.TemporaryDirectory(prefix=".catalog_b_publish_", dir=out.parent) as td:
        tmp = Path(td); c1, c2 = tmp / CSV_OFFICIAL, tmp / CSV_ALIAS
        rt.write_csv(c1, state["products"], state["ids"], top); rt.copy_fsync(c1, c2)
        need(rt.validate_csv(c1, state["products"], state["ids"], top) == rt.fr.ROWS)
        need(rt.validate_csv(c2, state["products"], state["ids"], top) == rt.fr.ROWS)
        need(sha(c1) == sha(c2))
        with (tmp / TOP_FILE).open("xb") as f:
            np.savez_compressed(f, published_parent=state["parent_top10"], large_b=top); f.flush(); os.fsync(f.fileno())
        files = {name: record(tmp / name) for name in (CSV_OFFICIAL, CSV_ALIAS, TOP_FILE)}
        receipt = {"version": 1, "kind": "catalog_large_b_user_override_prediction_v1", "source_sha256": sha(__file__),
            **metadata, "user_override": True, "dev_rejected": True, "dev_strict_gain_gate_satisfied": False,
            "base_public_score": .77016, "base_dev_hits": 1500, "candidate_dev_hits": 1490,
            "rows": rt.fr.ROWS, "items_per_row": 10, "slot": "large", "slot_index": 10, "slot_weight": 2.0,
            "offset": 30, "term_order": list(rt.ORDER), "weights": rt.WEIGHTS,
            "sum_dtype": "float32", "full_recompute": True, "source_native_ranks_before_alignment": True,
            "parent_csv_sha256": PUBLISHED_CSV_SHA, "parent_csv_byte_parity": True, "all_other_terms_frozen": True,
            "tree_source": "original_tree", "csv_sha256": files[CSV_OFFICIAL]["sha256"], "files": files,
            "diff_summary": rt.diff_summary(state["parent_top10"], top), "inputs": records,
            "training": False, "audit_used": False, "test_labels_used": False, "public_submission": False,
            "kaggle_claim": False, "complete": True}
        write_new(tmp / "prediction_receipt.json", receipt)
        rehash(); state["rehash_parent"]()
        for name in (CSV_OFFICIAL, CSV_ALIAS, TOP_FILE, "prediction_receipt.json"): os.replace(tmp / name, out / name)
    return {"published": 1, "rows": rt.fr.ROWS, "items_per_row": 10, "parent_csv_byte_parity": 1,
            "csv_sha256": files[CSV_OFFICIAL]["sha256"], "receipt_sha256": sha(out / "prediction_receipt.json"), "user_override": 1}


def write_new(path, value):
    with Path(path).open("xb") as f: f.write(canonical(value) + b"\n"); f.flush(); os.fsync(f.fileno())


def run(a):
    rt = load_runtime(); root = Path(a.root).resolve(); out = Path(a.output_dir).absolute()
    need(a.authorization_sha == AUTHORIZATION_SHA)
    need(a.new_test_source_sha == TEST_EXPORT[1] and Path(a.new_test_source).name == TEST_EXPORT[0])
    need(not out.exists() and out.resolve().is_relative_to(root / "output") and out.resolve() != root / "output", 4)
    need(not any(p.is_symlink() for p in (out, *out.parents)), 4)
    paths, records = {}, {}
    def add(name, path, digest, cap=None):
        paths[name] = Path(path).resolve(); records[name] = record(path, digest, cap); return paths[name]
    add("publisher", __file__, sha(__file__)); add("runtime", ROOT / RUNTIME[0], RUNTIME[1]); add("replay", ROOT / REPLAY[0], REPLAY[1])
    add("published_csv", a.published_csv, PUBLISHED_CSV_SHA)
    for name in ("published_receipt", "override", "authorization", "declaration", "candidate_dev_result", "large_completion", "models_frozen", "dev_export_receipt"):
        add(name, getattr(a, name), getattr(a, name + "_sha"), 8 << 20)
    add("new_test_source", a.new_test_source, a.new_test_source_sha, 2 << 20)
    for p in paths.values(): need(not(out.resolve().is_relative_to(p) or p.is_relative_to(out.resolve())), 4)
    # This is the ONLY call that decodes parent inputs; callback always restores.
    state = capture_published(rt, a, paths["published_csv"], read(paths["published_receipt"]))
    d = read(paths["override"])
    check_override(d, {"publisher_source_sha256": records["publisher"]["sha256"], "test_source_sha256": a.new_test_source_sha,
        "authorization_sha256": a.authorization_sha, "declaration_sha256": a.declaration_sha, "base_csv_sha256": PUBLISHED_CSV_SHA,
        "base_prediction_receipt_sha256": a.published_receipt_sha, "candidate_dev_result_sha256": a.candidate_dev_result_sha,
        "large_completion_sha256": a.large_completion_sha, "models_frozen_sha256": a.models_frozen_sha,
        "dev_export_receipt_sha256": a.dev_export_receipt_sha})
    dev_receipt = read(paths["dev_export_receipt"])
    check_provenance(d, read(paths["large_completion"]), read(paths["models_frozen"]), dev_receipt,
                     read(paths["candidate_dev_result"]), records["models_frozen"])
    exp = Path(a.new_export).resolve(); need(not(out.resolve().is_relative_to(exp) or exp.is_relative_to(out.resolve())), 4)
    receipt_path = add("new_test_receipt", exp / TEST_RECEIPT, a.new_test_receipt_sha, 8 << 20)
    new_receipt = read(receipt_path)
    npz_path = add("new_test_scores", exp / TEST_SCORES, new_receipt["file"]["sha256"], MAX_SCORES_BYTES)
    need(records["new_test_scores"] == new_receipt["file"])
    parity_path = add("new_test_dev_parity", exp / "dev_parity.json", new_receipt["dev_parity_sha256"], 1 << 20)
    check_test_receipt(new_receipt, d, a.override_sha, a.new_test_source_sha, records["new_test_scores"],
                       read(parity_path), test_config(paths["new_test_source"]), dev_receipt)
    def load_new():
        with np.load(npz_path, allow_pickle=False) as z: arrays = {k: z[k] for k in z.files}
        return check_export(arrays, d, state, rt)
    def rehash():
        for k, p in paths.items(): need(record(p) == records[k])
    metadata = {"override_sha256": a.override_sha, "authorization_sha256": a.authorization_sha, "declaration_sha256": a.declaration_sha,
        "published_prediction_receipt_sha256": a.published_receipt_sha, "new_test_source_sha256": a.new_test_source_sha,
        "new_test_receipt_sha256": a.new_test_receipt_sha, "model_sha256": d["dev_scoring_config_sha256"],
        "checkpoint_sha256": d["b_terminal_sha256"], "large_completion_sha256": a.large_completion_sha,
        "catalog_order_sha256": rt.fr.CANONICAL_CATALOG_SHA, "query_order_sha256": rt.fingerprint(state["ids"].tolist())}
    return publish(rt, state, load_new, out, metadata, {**state["parent_records"], **records}, rehash)


def self_test():
    """Small fabricated NumPy/JSON/CSV only. No Torch, models, data, archives/API."""
    rt = load_runtime(); checks = 0
    def ok(v):
        nonlocal checks
        need(v); checks += 1
    def fail(f):
        try: f()
        except Exception: ok(True)
        else: need(False)
    old = object(); fake = SimpleNamespace(publish=old)
    with private_callback(fake, 1): ok(fake.publish == 1)
    ok(fake.publish is old)
    try:
        with private_callback(fake, 2): raise RuntimeError()
    except RuntimeError: pass
    ok(fake.publish is old)
    d = {"version": 1, "kind": "catalog_large_b_test_user_override_v1", "signed_by": "PM", "user_override": True,
         "base_public_score": .77016, "base_dev_hits": 1500, "candidate_dev_hits": 1490, "candidate_dev_accepted": False,
         "replaced_slot": "large", "slot_index": 10, "weight": 2.0, "offset": 30, "all_other_terms_frozen": True,
         "tree_source": "original_tree", "configurations": 1, "test_labels_used": False, "audit_used": False, "training": False}
    for k in ("authorization_sha256", "publisher_source_sha256", "test_source_sha256", "declaration_sha256", "base_csv_sha256",
              "base_prediction_receipt_sha256", "candidate_dev_result_sha256", "large_completion_sha256", "models_frozen_sha256",
              "b_terminal_sha256", "b_anchors_sha256", "dev_export_receipt_sha256", "dev_scoring_config_sha256"): d[k] = "a" * 64
    check_override(d, {}); ok(True)
    for k, v in (("user_override", False), ("weight", 1.0), ("tree_source", "lambda"), ("candidate_dev_accepted", True), ("weight", 2)):
        fail(lambda k=k, v=v: check_override({**d, k: v}, {}))
    pool = np.tile(np.arange(12, dtype=np.int32), (2, 1)); products = np.array([str(i) for i in range(20)]); ids = np.array(["q0", "q1"])
    math_fn = rt.fr.pure_math(ROOT / rt.fr.REL["math"], rt.fr.PINS["math"][0])
    fr = rt.fr; saved = {k: getattr(fr, k) for k in ("ROWS", "CATALOG", "WIDTH", "DEPTH")}
    try:
        fr.ROWS, fr.CATALOG, fr.WIDTH, fr.DEPTH = 2, 20, 12, 10
        scores = np.tile(np.arange(12, dtype=np.float32), (2, 1)); term = math_fn["source_rrf"](pool, scores)
        prefix = np.zeros_like(term); cont = np.zeros_like(term)
        full = rt.split_sum(prefix, term, cont); ok(full.dtype == np.float32)
        literal = prefix + np.float32(2) * term; literal = literal + np.float32(2) * cont
        ok(np.array_equal(full, literal))
        top = rt.top_k(math_fn, pool, full); ok(top.shape == (2, 10))
        events = []
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); csv = root / "published.csv"; rt.write_csv(csv, products, ids, top)
            ok(rt.validate_csv(csv, products, ids, top) == 2)
            ok(rt.csv_bytes_sha(products, ids, top) == sha(csv))
            fail(lambda: rt.validate_csv(csv, products, ids[::-1], top))
            # Real capture path with the unchanged runtime math and producer-shaped
            # old receipt, but a fabricated private runtime.run dispatcher.
            original_csv = root / "original.csv"; rt.write_csv(original_csv, products, ids, top)
            original_state = {"pool": pool, "prefix": prefix, "old_large_term": term, "cont_term": cont,
                              "products": products, "ids": ids, "csv_path": original_csv}
            old_meta = {"lineage": {"model_sha256": "a" * 64}, "test_receipt_sha256": "b" * 64}
            old_rec = {"fixture": {"sha256": "c" * 64, "size": 1}}
            pr = {"version": 1, "kind": "large_test_replacement_prediction_v1", "source_sha256": RUNTIME[1],
                  "csv_sha256": sha(csv), "complete": True, "dev_new_hits": 1500, "slot": "large", "slot_weight": 2.0,
                  "term_order": list(rt.ORDER), "sum_dtype": "float32", "full_recompute": True,
                  "parent_top10_matches_preserved_csv": True, "parent_csv_byte_parity": True,
                  "inputs": old_rec, "model_sha256": "a" * 64, "test_receipt_sha256": "b" * 64}
            fake_rt = SimpleNamespace(**{k: getattr(rt, k) for k in ("split_sum", "top_k", "fr", "csv_bytes_sha", "ORDER")}, publish=old)
            def dispatch(_):
                return fake_rt.publish(math_fn, original_state, lambda: (pool, scores), "ignored", old_meta, old_rec, lambda: events.append("old_rehash"))
            fake_rt.run = dispatch
            cap = capture_published(fake_rt, None, csv, pr, sha(csv))
            ok(np.array_equal(cap["parent_top10"], top) and fake_rt.publish is old)
            fail(lambda: capture_published(fake_rt, None, csv, {**pr, "dev_new_hits": 1502}, sha(csv)))
            ok(fake_rt.publish is old)
            bad_csv = root / "bad_parent.csv"; rt.write_csv(bad_csv, products, ids, top[:, ::-1])
            fail(lambda: capture_published(fake_rt, None, bad_csv, {**pr, "csv_sha256": sha(bad_csv)}, sha(bad_csv)))
            ok(fake_rt.publish is old)
            events.clear()
            state = {"pool": pool, "prefix": prefix, "old_large_term": term, "cont_term": cont, "native_pool": pool,
                     "math_fn": math_fn, "products": products, "ids": ids, "parent_top10": top, "rehash_parent": lambda: events.append("rehash_parent")}
            meta = {"override_sha256": "a" * 64}
            out = root / "new"; pub = publish(rt, state, lambda: (pool, scores), out, meta, {}, lambda: events.append("rehash"))
            ok(pub["published"] == 1 and sha(out / CSV_OFFICIAL) == sha(csv))
            ok(sha(out / CSV_ALIAS) == sha(out / CSV_OFFICIAL))
            rec = read(out / "prediction_receipt.json"); ok(rec["user_override"] and rec["dev_rejected"] and not rec["dev_strict_gain_gate_satisfied"])
            ok(events == ["rehash", "rehash_parent", "rehash", "rehash_parent"])
            fail(lambda: publish(rt, state, lambda: (pool, scores), out, meta, {}, lambda: None))
            bad = root / "bad"
            fail(lambda: publish(rt, state, lambda: (pool, scores), bad, meta, {}, lambda: need(False)))
            ok(not(bad / "prediction_receipt.json").exists() and not(bad / CSV_OFFICIAL).exists())
            # Exact producer nested result shape, no invented top-level new_hits.
            ident = {"source_sha256": LARGE_CORE_SHA}
            files = {k: {"size": 1, "sha256": d["b_terminal_sha256"]} for k in ("a_terminal.pt", "b_terminal.pt", "b_anchors.npy")}
            fz = {"identity": ident, "validation_used": False, "models": {k: files[k] for k in ("a_terminal.pt", "b_terminal.pt")}}
            fzrec = {"size": 2, "sha256": d["models_frozen_sha256"]}; files["models_frozen.json"] = fzrec
            comp = {"version": 1, "kind": "catalog_identity_large_paired_complete_v1", "complete": True, "promote_internal_only": True,
                    "dev_used": False, "test_used": False, "audit_used": False, "identity": ident, "files": files,
                    "metrics": {"a": {"hits10": 978}, "b": {"hits10": 1038}}}
            dr = {"version": 1, "kind": "catalog_large_b_dev_export_receipt_v1", "source_sha256": DEV_EXPORT_SHA,
                  "split": "dev", "complete": True, "checkpoint_sha256": d["b_terminal_sha256"], "model_sha256": d["dev_scoring_config_sha256"],
                  "scoring_config_sha256": d["dev_scoring_config_sha256"], "completion_sha256": d["large_completion_sha256"],
                  "rows": 2000, "pool_width": 600, "training": False, "dev_gold_read": False, "quality_seen": False, "test_used": False,
                  "inputs": {"b_terminal": files["b_terminal.pt"], "b_anchors": files["b_anchors.npy"]},
                  "file": {"sha256": "c" * 64, "size": 3}, "replay_proof_sha256": "d" * 64}
            cr = {"version": 1, "kind": "large_b_replacement_dev_v1", "complete": True, "strict_gain": False,
                  "test_used": False, "csv_created": False, "weight_grid": False, "candidate_combinations": False,
                  "identity": {"source_sha256": DEV_CONSUMER_SHA, "large_completion_sha256": d["large_completion_sha256"], "export_receipt_sha256": d["dev_export_receipt_sha256"]},
                  "diagnostics": {"new_hits": 1490, "strict_gain": False}}
            check_provenance(d, comp, fz, dr, cr, fzrec); ok(True)
            fail(lambda: check_provenance(d, comp, fz, dr, {**cr, "strict_gain": True}, fzrec))
            fail(lambda: check_provenance(d, comp, fz, dr, cr, {"size": 9, "sha256": d["models_frozen_sha256"]}))
            # Producer-shaped TEST identity/receipt/parity, not the initial proposal.
            cfg = test_config(ROOT / "gpu_catalog_large_b_test_export_v1.py")
            ok(cfg["no_lambda"] is True and cfg["child_seconds"] == 6600)
            inp = {k: {"size": 1, "sha256": h} for k, h in {
                "training_completion": d["large_completion_sha256"], "b_terminal": d["b_terminal_sha256"], "b_anchors": d["b_anchors_sha256"],
                "dev_receipt": d["dev_export_receipt_sha256"], "dev_scores": dr["file"]["sha256"], "replay_proof": dr["replay_proof_sha256"],
                "decision": "e" * 64, "authorization": d["authorization_sha256"],
                "input_manifest": "56d7ba8bad7f88a61b785dc4349f5d6cd487d26a7147c750f47eba698ace3d65"}.items()}
            ident2 = {"source_sha256": "f" * 64, "protocol": cfg, "model_sha256": d["dev_scoring_config_sha256"],
                "checkpoint_sha256": d["b_terminal_sha256"], "user_override": True, "original_dev_rejected": True,
                "base_dev_hits": 1500, "candidate_dev_hits": 1490, "internal_net_hits10": 60, "gpu_count": 2, "inputs": inp,
                "sources": {"gpu_catalog_large_b_dev_export_v1.py": DEV_EXPORT_SHA, "gpu_catalog_identity_large_pilot_v1.py": LARGE_CORE_SHA,
                            "catalog_identity_prepare_v1.py": "beb0bde4b37774197ff272a9ed11a343bccb34187a93e742b16d50f8f3b7cd2c"}}
            idsig = hashlib.sha256(canonical(ident2)).hexdigest(); nr = {"size": 9, "sha256": "9" * 64}
            tr = {"version": 1, "kind": "catalog_large_b_test_export_receipt_v1", "source_sha256": "f" * 64, "split": "test", "complete": True,
                  "rows": 19858, "pool_width": 600, "checkpoint_sha256": d["b_terminal_sha256"], "model_sha256": d["dev_scoring_config_sha256"],
                  "scoring_config_sha256": d["dev_scoring_config_sha256"], "override_sha256": "e" * 64,
                  "completion_sha256": d["large_completion_sha256"], "dev_export_receipt_sha256": d["dev_export_receipt_sha256"],
                  "scoring_config_byte_identical_to_dev": True, "file": nr, "training": False, "test_labels_used": False,
                  "csv_created": False, "public_submission": False, "identity": ident2, "identity_sha256": idsig}
            pp = {"identity_sha256": idsig, "rows": 2000, "tolerance": 1e-4, "all_rows_verified": True, "test_opened": False,
                  "embedding_reference_available": False, "dev_scores": inp["dev_scores"], "max_abs_score": 0.0}
            check_test_receipt(tr, d, "e" * 64, "f" * 64, nr, pp, cfg, dr); ok(True)
            for patch in ({"max_abs_score": float("nan")}, {"max_abs_score": .001}, {"test_opened": True}, {"rows": 1999}):
                fail(lambda patch=patch: check_test_receipt(tr, d, "e" * 64, "f" * 64, nr, {**pp, **patch}, cfg, dr))
            fail(lambda: check_test_receipt({**tr, "identity_sha256": "0" * 64}, d, "e" * 64, "f" * 64, nr, pp, cfg, dr))
            fail(lambda: check_test_receipt(tr, d, "0" * 64, "f" * 64, nr, pp, cfg, dr))
            # Full600 native-pool/query/config/finite alignment guards on tiny rows.
            fr.CATALOG = 700
            native = np.tile(np.arange(600, dtype=np.int32), (2, 1)); native[:, -1] = -1
            vals = np.zeros(native.shape, np.float32); vals[:, -1] = -np.inf
            scfg = {"kind": "catalog_large_b_scoring_v1", "source_sha256": DEV_EXPORT_SHA, "core_sha256": LARGE_CORE_SHA,
                    "arm": "b", "b_terminal_sha256": d["b_terminal_sha256"], "b_anchors_sha256": d["b_anchors_sha256"]}
            dd = {**d, "dev_scoring_config_sha256": hashlib.sha256(canonical(scfg)).hexdigest()}
            zz = {"pool": native, "scores": vals, "query_ids": ids, "checkpoint_sha256": np.array(dd["b_terminal_sha256"]),
                  "model_sha256": np.array(dd["dev_scoring_config_sha256"]), "scoring_config_json": np.array(canonical(scfg).decode()),
                  "data_hashes_json": np.array(canonical(fr.DATA_HASHES).decode())}
            st = {"native_pool": native, "ids": ids}
            check_export(zz, dd, st, rt); ok(True)
            fail(lambda: check_export({**zz, "query_ids": ids[::-1]}, dd, st, rt))
            fail(lambda: check_export({**zz, "pool": native[:, ::-1]}, dd, st, rt))
            bad_values = vals.copy(); bad_values[0, 0] = np.nan
            fail(lambda: check_export({**zz, "scores": bad_values}, dd, st, rt))
            bad_values = vals.copy(); bad_values[:, -1] = 0
            fail(lambda: check_export({**zz, "scores": bad_values}, dd, st, rt))
            fail(lambda: check_export({**zz, "checkpoint_sha256": np.array("0" * 64)}, dd, st, rt))
    finally:
        for k, v in saved.items(): setattr(fr, k, v)
    return {"self_test": 1, "checks": checks, "private_data_read": 0, "network_calls": 0}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__); sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("self-test"); r = sub.add_parser("run")
    for name in ("root", "dev-result", "dev-result-sha", "test-dir", "test-receipt-sha", "test-child-sha", "decision", "decision-sha", "output-dir",
        "published-csv", "published-receipt", "published-receipt-sha", "new-export", "new-test-source", "new-test-source-sha", "new-test-receipt-sha",
        "override", "override-sha", "authorization", "authorization-sha", "declaration", "declaration-sha", "candidate-dev-result", "candidate-dev-result-sha",
        "large-completion", "large-completion-sha", "models-frozen", "models-frozen-sha", "dev-export-receipt", "dev-export-receipt-sha"):
        r.add_argument("--" + name, required=True)
    r.add_argument("--ltr-result"); r.add_argument("--ltr-result-sha")
    a = p.parse_args(argv)
    try:
        result = self_test() if a.command == "self-test" else run(a)
        print(json.dumps(result, sort_keys=True, allow_nan=False)); return 0
    except BaseException as e:
        code = getattr(e, "code", 7); code = code if type(code) is int and 0 < code < 256 else 7
        print(json.dumps({"error_code": code}, sort_keys=True)); return code


if __name__ == "__main__": raise SystemExit(main())
