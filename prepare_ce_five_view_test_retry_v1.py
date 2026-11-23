"""Conditional TEST native-content preparation for user retry v3; no worker actual execution.

CPU activation requires the pinned observer's accepted COMPLETE receipt.
GPU loader is portable and never consults original paths or observer services.
No TEST gold, train/audit JSON, model state bytes, network, CSV or GPU.
"""
from __future__ import annotations
import argparse
import ast
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import numpy as np

sys.dont_write_bytecode = True
PLAN_SHA = "74e928b00961adc4d9716665dc4bee8c02031d6ee6c533d562ddbd1443451d2f"
BASE_SHA = "8b226962371053274759aebbe26fdf88ac1797f6827e2ac3794b9d04f15459c9"
TRAINER_SHA = "ad029ea0fca29ceefb0213ce4479323d23f2a0c7efd4cf4f20c1283ee18aa35d"
ORIGINAL_SHA = "6e0f157460be947daba49a702fa39957f6e44a05505ac0fb0c1fcb17fb7c755a"
BINDING_SHA = "5b9100c35a1c11820157f8689efa8a4809ec4bbf9a21569ba42e2ac428fa4647"
OLD_BINDING_SHA = "c5832c79c1271fd45cf7190f4fac2a29fa2fc4db9c1e7068392d10540fbb40ee"
CANCEL_SHA = "b9476bf72d09db191622b95f9b34588232e1c01498f9c1b795ab4c5b24180fc2"
OBSERVER_SHA = "6c352046012483733a560b05f5a20911bb3c7d413bd37bd28815b384b3c17304"
PARENT_SHA = "7629c54a668252736c43cdc79c08a492be54ed08fc1a07e521bb7dc75761aa44"
ORDER_SHA = "ea184bafcecd6e712cf7df1adeafdd455c72724793ffe703d5157e069f2061a4"
ORDER_SIZE = 2261042
TEST_DATA_SHA = "3f175c4a9517df20b15547b04f5ac556ccee56c51862d0ebc0705477429d87a8"
CATALOG, TEST, FIT, PROFILE = 50000, 19858, 16000, 32
MANIFEST = "ce_five_view_test_prepared.json"
FILES = ("documents.npz", "original_prepared.json", "profile.npz", "test.npz")
PRODUCER = {"binding_sha256": BINDING_SHA, "kernel": "pure30101/data304-five-view-l12-20261123/3",
 "trainer_sha256": TRAINER_SHA, "preparer_sha256": BASE_SHA, "prepared_sha256": ORIGINAL_SHA,
 "observer_sha256": OBSERVER_SHA, "cancelled_parent_binding_sha256": OLD_BINDING_SHA, "cancel_receipt_sha256": CANCEL_SHA}
REL = {"original": "output/kaggle_20261123/ce_five_view_prepared_v1/ce_five_view_prepared.json",
 "binding": "output/kaggle_20261123/ce_five_view_retry_run_receipt.json",
 "order": "output/kaggle_20261123/split_proof/order.npz",
 "metadata": "output/kaggle_20261123/ce_five_view_public_metadata/model_metadata.json",
 "observer": "watch_ce_five_view_retry_v1.py", "base": "prepare_ce_five_view_v1.py",
 "plan": "GPU_CE_FIVE_VIEW_V1_PLAN.json"}


class Error(Exception):
    def __init__(self, code=7): self.code = code


def need(v, code=7):
    if not v: raise Error(code)


def valid_sha(v): return type(v) is str and len(v) == 64 and all(c in "0123456789abcdef" for c in v)
def canonical(v): return json.dumps(v, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
def fingerprint(v): return hashlib.sha256(canonical(v)).hexdigest()
def read(path): return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""): h.update(b)
    return h.hexdigest()


def record(path):
    p = Path(path); need(p.is_file() and not any(x.is_symlink() for x in (p, *p.parents)), 2)
    return {"name": p.name, "size": p.stat().st_size, "sha256": sha(p)}


def verify(path, expected, size=None):
    r = record(path); need(r["sha256"] == expected and (size is None or r["size"] == size)); return r


def data_record(path): return {k: record(path)[k] for k in ("size", "sha256")}


def evidence(r):
    need(type(r) is dict and set(r) == {"name", "size", "sha256"})
    need(type(r["name"]) is str and r["name"] not in ("", ".", "..") and "/" not in r["name"] and "\\" not in r["name"])
    need(type(r["size"]) is int and r["size"] > 0 and valid_sha(r["sha256"]))


def base_module():
    path = Path(__file__).with_name("prepare_ce_five_view_v1.py"); verify(path, BASE_SHA)
    name = "_frozen_five_view_test_base_" + BASE_SHA
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path); need(spec is not None and spec.loader is not None)
        module = importlib.util.module_from_spec(spec); sys.modules[name] = module; spec.loader.exec_module(module)
    module = sys.modules[name]; need(sha(module.__file__) == BASE_SHA); return module


def observer_validator(path):
    need(__debug__, 2)  # Frozen verifier uses assertions; never compile them out.
    verify(path, OBSERVER_SHA)
    body = [n for n in ast.parse(Path(path).read_text(encoding="utf-8-sig")).body
            if isinstance(n, ast.FunctionDef) and n.name in ("identity", "verify_complete")]
    need([n.name for n in body] == ["identity", "verify_complete"])
    namespace = {"PLAN_SHA": PLAN_SHA, "math": math, "c": SimpleNamespace(valid_sha=valid_sha)}
    exec(compile(ast.Module(body=body, type_ignores=[]), "frozen_observer_validation", "exec"), namespace)
    return namespace["verify_complete"]


def accepted_gate(collection_dir, expected_collection_sha, binding_path, observer_path):
    directory = Path(collection_dir); collection = directory / "collection_receipt.json"; completion = directory / "completion.json"
    rec = verify(collection, expected_collection_sha); verify(binding_path, BINDING_SHA)
    c, b = read(collection), read(binding_path)
    need(c["kernel"] == PRODUCER["kernel"] and c["binding_sha256"] == BINDING_SHA and c["observer_sha256"] == OBSERVER_SHA)
    need(c["status"] == "COMPLETE" and c["classification"] == "completed_accepted" and c["quality_complete"] is True and c["accepted"] is True)
    need(c["network_read_only"] is True and c["gpu_jobs_launched"] == 0 and c["public_submission"] is False and c["model_blob_verified"] is False)
    need(b["kernel"] + "/" + str(b["kernel_version"]) == PRODUCER["kernel"] and b["kernel_version"] == 3)
    need(b["no_run"] is False and b["gpu_jobs_launched"] == 1 and b["server_source_and_private_inputs_verified"] is True and b["paid"] is False)
    need(b["replaces_cancelled_binding_sha256"] == OLD_BINDING_SHA and b["cancel_receipt_sha256"] == CANCEL_SHA)
    need(b["user_requested_retry"] is True and b["old_actual_session_cancel_acknowledged"] is True and b["new_dataset_uploads"] == 0)
    need(b["prepared_sha256"] == ORIGINAL_SHA and b["source_sha256"] == {
        "prepare_ce_five_view_v1.py": BASE_SHA, "gpu_ce_five_view_v1.py": TRAINER_SHA, "GPU_CE_FIVE_VIEW_V1_PLAN.json": PLAN_SHA})
    complete_rec = verify(completion, c["completion_sha256"]); need(complete_rec["size"] <= 1000000)
    v = read(completion); observer_validator(observer_path)(v, b)
    need(v["accepted"] is True and v["original_dev"]["hits_at_10"] > 1493)
    need(c["original_dev"] == v["original_dev"] and c["selected_epoch"] == v["selected_epoch"])
    need(c["selected_model_declared"] == v["exports"]["selected_encoder.pt"])
    return v, {"collection": rec, "completion": complete_rec, "binding": record(binding_path), "observer": record(observer_path)}


def parent_gate(rank_dir, expected_receipt_sha, alignment):
    directory = Path(rank_dir); path = directory / "replay_receipt.json"; rec = verify(path, expected_receipt_sha); r = read(path)
    need(r["version"] == 1 and r["kind"] == "frozen_incumbent_test_top50_v1" and r["source_sha256"] == PARENT_SHA)
    need(r["plan_sha256"] == PLAN_SHA and r["order_sha256"] == ORDER_SHA and r["split"] == "test" and r["rows"] == TEST and r["depth"] == 50)
    need(r["recipe_sha256"] == "724eadcb46fa99fa2767a29fff5fa5199ac8c4cddd01001bccada7ad974b6009"
         and r["recipe_fingerprint"] == "daf319ab8f2453492bd58903674fc997c5943972c675dfeba466a441ef41491c")
    need(r["complete"] is True and r["parent_top10_matches_preserved_csv"] is True and r["parity_queries"] == TEST and r["parity_items"] == 10 * TEST)
    need(r["preserved_csv_sha256"] == "6c08e34e757dfdc954b796cb77a8f6ec8e30331a1cb3d11ed53781990457076d")
    need(all(r[k] is False for k in ("audit_used", "new_features", "new_training", "weight_grid", "model_forward", "csv_created", "public_submission")))
    need(r["parent_tie_policy"] == "stable_parent_position" and r["query_order_sha256"] == alignment["test_order_sha256"]
         and r["catalog_order_sha256"] == alignment["catalog_order_sha256"])
    need(set(r["files"]) == {"incumbent_top50.npy"}); top_path = directory / "incumbent_top50.npy"
    top_rec = r["files"]["incumbent_top50.npy"]; verify(top_path, top_rec["sha256"], top_rec["size"])
    top = np.load(top_path, allow_pickle=False); validate_indices(top, (TEST, 50))
    return top, {"parent_receipt": rec, "parent_top50": record(top_path)}


def validate_indices(a, shape):
    need(isinstance(a, np.ndarray) and a.dtype == np.int32 and a.shape == shape and ((a >= 0) & (a < CATALOG)).all())
    if len(shape) == 2: need(all(len(set(row.tolist())) == shape[1] for row in a))


def check_original(original, base):
    need(original["version"] == 1 and original["kind"] == "ce_five_view_prepared_v1" and original["source_sha256"] == BASE_SHA)
    need(original["plan_sha256"] == PLAN_SHA and original["order_sha256"] == ORDER_SHA)
    need(original["counts"]["catalog"] == CATALOG and original["counts"]["fit"] == FIT)
    need(original["audit_used"] is False and original["test_used"] is False and original["quality_evaluated"] is False)
    base.model_metadata(original["model_metadata"])
    need(original["tokenizer_proof"]["special_ids"] == base.SPECIAL and original["tokenizer_proof"]["vocab_size"] == 30522)


def validate_arrays(documents, test, profile, base):
    need(set(documents) == {"input_ids", "attention_mask"})
    need(set(test) == {"input_ids", "attention_mask", "view_valid", "incumbent_top50"})
    need(set(profile) == {"input_ids", "attention_mask", "view_valid", "clean_top50", "train_indices"})
    base.validate_content(documents, CATALOG, 124, 30522, False)
    base.validate_content(test, TEST, 128, 30522, True)
    base.validate_content(profile, PROFILE, 128, 30522, True)
    validate_indices(test["incumbent_top50"], (TEST, 50)); validate_indices(profile["clean_top50"], (PROFILE, 50))
    need(profile["train_indices"].dtype == np.int32 and np.array_equal(profile["train_indices"], np.arange(PROFILE)))


def load_prepared(input_dir, expected_manifest_sha, expected_plan_sha):
    directory = Path(input_dir); verify(directory / MANIFEST, expected_manifest_sha)
    need(expected_plan_sha == PLAN_SHA); base = base_module()
    plan = base.check_plan(Path(__file__).with_name("GPU_CE_FIVE_VIEW_V1_PLAN.json"), PLAN_SHA)
    m = read(directory / MANIFEST)
    need(m["version"] == 1 and m["kind"] == "ce_five_view_test_prepared_v1" and m["source_sha256"] == sha(__file__))
    need(m["science_plan_sha256"] == PLAN_SHA and m["producer"] == PRODUCER and m["packing"] == plan["packing"])
    need(m["audit_used"] is False and m["test_labels"] is False and m["no_quality_evaluation"] is True)
    need(m["selected_model_bytes_verified_by_cpu"] is False)
    need(m["order_sha256"] == ORDER_SHA and all(valid_sha(m[k]) for k in
         ("accepted_completion_sha256", "selected_state_content_sha256", "parent_replay_receipt_sha256", "collection_sha256")))
    need(set(m["alignment"]) == {"catalog_order_sha256", "test_order_sha256"} and all(valid_sha(v) for v in m["alignment"].values()))
    need(m["alignment"]["catalog_order_sha256"] == base.ALIGNMENT["catalog_order_sha256"])
    need(set(m["files"]) == set(FILES))
    for name, r in m["files"].items():
        need(set(r) == {"size", "sha256"} and type(r["size"]) is int and r["size"] > 0 and valid_sha(r["sha256"]))
        verify(directory / name, r["sha256"], r["size"])
    need(m["files"]["original_prepared.json"]["sha256"] == ORIGINAL_SHA)
    original = read(directory / "original_prepared.json"); check_original(original, base)
    need(m["files"]["documents.npz"] == original["files"]["documents.npz"])
    need(m["model_metadata"] == original["model_metadata"] and m["tokenizer_proof"] == original["tokenizer_proof"])
    need(m["packing"] == original["packing"] and m["profile_source"]["original_fit"] == original["files"]["fit.npz"])
    need(m["profile_source"]["queries"] == PROFILE and valid_sha(m["profile_source"]["train_prefix_indices_sha256"]))
    export_rec = m["selected_state_export"]
    need(set(export_rec) == {"size", "sha256"} and type(export_rec["size"]) is int and export_rec["size"] > 0 and valid_sha(export_rec["sha256"]))
    need(set(m["inputs"]) == set(m["source_paths"]) and all(type(x) is str and x for x in m["source_paths"].values()))
    for r in m["inputs"].values(): evidence(r)
    for key, expected in (("binding", BINDING_SHA), ("observer", OBSERVER_SHA), ("base", BASE_SHA), ("original", ORIGINAL_SHA),
                          ("order", ORDER_SHA), ("metadata", base.MODEL_METADATA_SHA), ("test_json", TEST_DATA_SHA), ("plan", PLAN_SHA)):
        need(m["inputs"][key]["sha256"] == expected)
    need(m["inputs"]["completion"]["sha256"] == m["accepted_completion_sha256"] and m["inputs"]["collection"]["sha256"] == m["collection_sha256"])
    need(m["inputs"]["parent_receipt"]["sha256"] == m["parent_replay_receipt_sha256"])
    result = {"manifest": m}
    for name in ("documents", "test", "profile"):
        with np.load(directory / (name + ".npz"), allow_pickle=False) as z: result[name] = {k: z[k] for k in z.files}
    validate_arrays(result["documents"], result["test"], result["profile"], base)
    return result


def link_or_copy(src, dest):
    try: os.link(src, dest); return True
    except OSError: shutil.copyfile(src, dest); return False


def prepare(args):
    root = Path(args.root).resolve(); output = Path(args.output).absolute(); base = base_module()
    need(not output.exists() and not any(p.is_symlink() for p in (output, *output.parents)), 4)
    output = output.resolve(); need(output.is_relative_to(root / "output") and output != root / "output", 4)
    paths = {k: root / v for k, v in REL.items()}
    paths["test_json"] = Path(args.data_dir).resolve() / "test_queries.json"
    original_dir = paths["original"].parent
    paths.update(documents=original_dir / "documents.npz", original_fit=original_dir / "fit.npz")
    paths.update(collection=Path(args.collection_dir).resolve() / "collection_receipt.json", completion=Path(args.collection_dir).resolve() / "completion.json")
    paths.update(parent_receipt=Path(args.parent_rank_dir).resolve() / "replay_receipt.json", parent_top50=Path(args.parent_rank_dir).resolve() / "incumbent_top50.npy")
    for name in base.SMALL_ASSETS: paths["asset_" + name] = paths["metadata"].parent / name
    need(not any(output.is_relative_to(p) or p.is_relative_to(output) for p in paths.values()), 4)
    # Accepted observer verification precedes all TEST/token/candidate decoding.
    complete, _ = accepted_gate(args.collection_dir, args.collection_sha, paths["binding"], paths["observer"])
    verify(paths["original"], ORIGINAL_SHA); original = read(paths["original"]); check_original(original, base)
    plan = base.check_plan(paths["plan"], PLAN_SHA)
    verify(paths["order"], ORDER_SHA, ORDER_SIZE); verify(paths["test_json"], TEST_DATA_SHA)
    verify(paths["metadata"], base.MODEL_METADATA_SHA); metadata = read(paths["metadata"])
    need(metadata == original["model_metadata"])
    for key, name in (("documents", "documents.npz"), ("original_fit", "fit.npz")):
        r = original["files"][name]; verify(paths[key], r["sha256"], r["size"])
    records = {k: record(p) for k, p in paths.items()}
    with np.load(paths["order"], allow_pickle=False) as z: catalog, ids = z["products_ids"].copy(), z["test_ids"].copy()
    need(catalog.shape == (CATALOG,) and ids.shape == (TEST,) and catalog.dtype.kind in "USiu" and ids.dtype.kind in "USiu")
    catalog, ids = catalog.astype(str), ids.astype(str)
    need(len(set(catalog.tolist())) == CATALOG and len(set(ids.tolist())) == TEST)
    alignment = {"catalog_order_sha256": fingerprint(catalog.tolist()), "test_order_sha256": fingerprint(ids.tolist())}
    need(alignment["catalog_order_sha256"] == base.ALIGNMENT["catalog_order_sha256"])
    top, _ = parent_gate(args.parent_rank_dir, args.parent_receipt_sha, alignment)
    rows = read(paths["test_json"]); need(type(rows) is list and len(rows) == TEST)
    need([str(row["query_id"]) for row in rows] == ids.tolist())
    need(all(len(row["reviews"]) == 5 and all(type(v["text"]) is str for v in row["reviews"]) for row in rows))
    text = [[v["text"] for v in row["reviews"]] for row in rows]; del rows, ids, catalog
    tokenizer, proof = base.load_tokenizer(paths["metadata"].parent, metadata); need(proof == original["tokenizer_proof"])
    test = base.tokenize_texts(text, tokenizer, 128, reviews=True); test["incumbent_top50"] = top; del text
    with np.load(paths["original_fit"], allow_pickle=False) as z:
        train = z["train_indices"]; need(train.dtype == np.int32 and train.ndim == 1 and len(train) >= PROFILE and len(set(train.tolist())) == len(train))
        need(((train >= 0) & (train < FIT)).all()); prefix = train[:PROFILE]
        profile = {k: z[k][prefix].copy() for k in ("input_ids", "attention_mask", "view_valid", "clean_top50")}
    profile["train_indices"] = np.arange(PROFILE, dtype=np.int32)
    with np.load(paths["documents"], allow_pickle=False) as z: documents = {k: z[k] for k in z.files}
    validate_arrays(documents, test, profile, base); del documents
    m = {"version": 1, "kind": "ce_five_view_test_prepared_v1", "science_plan_sha256": PLAN_SHA, "source_sha256": sha(__file__),
         "producer": dict(PRODUCER), "accepted_completion_sha256": records["completion"]["sha256"], "collection_sha256": args.collection_sha,
         "selected_state_export": complete["exports"]["selected_encoder.pt"], "selected_state_content_sha256": complete["selected_state_sha256"],
         "parent_replay_receipt_sha256": args.parent_receipt_sha, "order_sha256": ORDER_SHA, "alignment": alignment,
         "model_metadata": metadata, "packing": plan["packing"], "tokenizer_proof": proof, "inputs": records,
         "source_paths": {k: str(p) for k, p in paths.items()}, "audit_used": False, "test_labels": False, "no_quality_evaluation": True,
         "profile_source": {"original_fit": original["files"]["fit.npz"], "queries": PROFILE,
                            "train_prefix_indices_sha256": base.array_sha(prefix)}, "selected_model_bytes_verified_by_cpu": False}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".ce_five_view_test_", dir=output.parent) as td:
        tmp = Path(td)
        link_or_copy(paths["documents"], tmp / "documents.npz"); shutil.copyfile(paths["original"], tmp / "original_prepared.json")
        for name, a in (("test", test), ("profile", profile)):
            with (tmp / (name + ".npz")).open("xb") as f: np.savez(f, **a); f.flush(); os.fsync(f.fileno())
        m["files"] = {name: data_record(tmp / name) for name in FILES}
        (tmp / MANIFEST).write_bytes(canonical(m) + b"\n")
        load_prepared(tmp, sha(tmp / MANIFEST), PLAN_SHA)
        need(all(record(paths[k]) == rec for k, rec in records.items()))
        output.mkdir()
        for name in (*FILES, MANIFEST): os.link(tmp / name, output / name)
    return {"prepared": True, "test_queries": TEST, "profile_queries": PROFILE, "manifest_sha256": sha(output / MANIFEST),
            "selected_model_bytes_verified": False, "audit_used": False, "test_labels": False}


def self_test():
    import copy
    checks = 0
    def check(v):
        nonlocal checks
        need(v); checks += 1
    def reject(fn):
        try: fn()
        except Exception as e:
            if isinstance(e, (Error, AssertionError, KeyError, ValueError, OSError)) or (type(e).__name__ == "Error" and getattr(e, "code", None) == 7): check(True)
            else: raise
        else: raise AssertionError("expected synthetic rejection")
    names = ("CATALOG", "TEST", "FIT", "ORIGINAL_SHA", "BINDING_SHA", "ORDER_SHA", "ORDER_SIZE", "TEST_DATA_SHA", "PRODUCER", "__file__")
    saved = {k: globals()[k] for k in names}; base_name = "_frozen_five_view_test_base_" + BASE_SHA
    previous_module = sys.modules.get(base_name)
    try:
        globals().update(CATALOG=700, TEST=3, FIT=40)
        with tempfile.TemporaryDirectory(prefix="ce_test_prepare_synthetic_") as td:
            root = Path(td) / "project"; root.mkdir(); data = root / "provided_synthetic"; data.mkdir()
            for rel in REL.values(): (root / rel).parent.mkdir(parents=True, exist_ok=True)
            source = Path(saved["__file__"]); new_source = root / source.name; new_source.write_bytes(source.read_bytes())
            for name in ("prepare_ce_five_view_v1.py", "GPU_CE_FIVE_VIEW_V1_PLAN.json", "watch_ce_five_view_retry_v1.py"):
                (root / name).write_bytes(source.with_name(name).read_bytes())
            globals()["__file__"] = str(new_source); sys.modules.pop(base_name, None); base = base_module()
            plan = base.check_plan(root / REL["plan"], PLAN_SHA)
            public = (root / REL["metadata"]).parent
            metadata = {"version": 1, "model": {"id": base.MODEL, "revision": base.REVISION}, "files": {}}
            for name in base.SMALL_ASSETS:
                path = public / name; path.write_bytes(("fake_public_" + name).encode()); metadata["files"][name] = data_record(path)
            metadata["files"]["model.safetensors"] = {"size": base.WEIGHTS_SIZE, "sha256": base.WEIGHTS_SHA}
            (root / REL["metadata"]).write_bytes(canonical(metadata))
            def configure_fake_base(module):
                module.MODEL_METADATA_FP = fingerprint(metadata); module.MODEL_METADATA_SHA = sha(root / REL["metadata"]) if root.exists() else metadata_raw_sha
                return module
            configure_fake_base(base); metadata_raw_sha = base.MODEL_METADATA_SHA
            tproof = {"fresh_L12": True, "special_ids": dict(base.SPECIAL), "vocab_size": 30522,
                      "assets": {n: metadata["files"][n] for n in base.SMALL_ASSETS}, "model_metadata_sha256": fingerprint(metadata)}
            docs = {"input_ids": np.zeros((CATALOG, 124), np.int32), "attention_mask": np.zeros((CATALOG, 124), np.uint8)}
            docs["input_ids"][:, 0] = np.arange(CATALOG) + 200; docs["attention_mask"][:, 0] = 1
            original_dir = (root / REL["original"]).parent
            with (original_dir / "documents.npz").open("xb") as f: np.savez(f, **docs)
            fit_ids = np.zeros((FIT, 5, 128), np.int32); fit_ids[:, :, 0] = (np.arange(FIT) + 300)[:, None]
            fit_mask = np.zeros(fit_ids.shape, np.uint8); fit_mask[:, :, 0] = 1
            train_indices = np.arange(2, FIT, dtype=np.int32)
            clean = np.broadcast_to(np.arange(50, dtype=np.int32), (FIT, 50)).copy()
            with (original_dir / "fit.npz").open("xb") as f:
                np.savez(f, input_ids=fit_ids, attention_mask=fit_mask, view_valid=np.ones((FIT, 5), np.uint8),
                         clean_top50=clean, train_indices=train_indices,
                         gold_catalog_index=np.array([{"FORBIDDEN": "gold"}], dtype=object),
                         internal_validation=np.array([{"FORBIDDEN": "flags"}], dtype=object))
            (original_dir / "dev.npz").write_bytes(b"FORBIDDEN DEV - do not decode")
            original = {"version": 1, "kind": "ce_five_view_prepared_v1", "source_sha256": BASE_SHA,
                        "plan_sha256": PLAN_SHA, "order_sha256": "pending", "counts": {"catalog": CATALOG, "fit": FIT},
                        "audit_used": False, "test_used": False, "quality_evaluated": False, "model_metadata": metadata,
                        "tokenizer_proof": tproof, "packing": plan["packing"],
                        "files": {name: data_record(original_dir / name) for name in ("documents.npz", "fit.npz", "dev.npz")}}
            catalog = np.array(["synthetic_p" + str(i) for i in range(CATALOG)]); ids = np.array(["synthetic_t" + str(i) for i in range(TEST)])
            with (root / REL["order"]).open("xb") as f:
                np.savez(f, products_ids=catalog, test_ids=ids, fit_ids=np.array([{"FORBIDDEN": True}], dtype=object),
                         dev_ids=np.array([{"FORBIDDEN": True}], dtype=object), audit_ids=np.array([{"FORBIDDEN": True}], dtype=object))
            globals()["ORDER_SHA"] = sha(root / REL["order"]); globals()["ORDER_SIZE"] = (root / REL["order"]).stat().st_size
            original["order_sha256"] = ORDER_SHA; (root / REL["original"]).write_bytes(canonical(original))
            globals()["ORIGINAL_SHA"] = sha(root / REL["original"])
            alignment = {"catalog_order_sha256": fingerprint(catalog.tolist()), "test_order_sha256": fingerprint(ids.tolist())}
            base.ALIGNMENT = {"catalog_order_sha256": alignment["catalog_order_sha256"]}
            rows = [{"query_id": q, "reviews": [{"text": "review " + str(i)}] * 5} for i, q in enumerate(ids)]
            rows[0]["reviews"] = [{"text": "review 0"}, {"text": ""}, {"text": "review 2"}, {"text": "review 3"}, {"text": "review 4"}]
            test_json = data / "test_queries.json"; test_json.write_bytes(canonical(rows)); globals()["TEST_DATA_SHA"] = sha(test_json)
            binding = {"kernel": "pure30101/data304-five-view-l12-20261123", "kernel_version": 3, "no_run": False,
                       "replaces_cancelled_binding_sha256": OLD_BINDING_SHA, "cancel_receipt_sha256": CANCEL_SHA,
                       "user_requested_retry": True, "old_actual_session_cancel_acknowledged": True, "new_dataset_uploads": 0,
                       "gpu_jobs_launched": 1, "server_source_and_private_inputs_verified": True, "paid": False,
                       "prepared_sha256": ORIGINAL_SHA, "source_sha256": {"prepare_ce_five_view_v1.py": BASE_SHA,
                           "gpu_ce_five_view_v1.py": TRAINER_SHA, "GPU_CE_FIVE_VIEW_V1_PLAN.json": PLAN_SHA}}
            (root / REL["binding"]).write_bytes(canonical(binding)); globals()["BINDING_SHA"] = sha(root / REL["binding"])
            globals()["PRODUCER"] = {**saved["PRODUCER"], "binding_sha256": BINDING_SHA, "prepared_sha256": ORIGINAL_SHA}
            def metric(n, hits):
                return {"queries": n, "hits_at_1": 100, "hits_at_10": hits, "candidate_hits_at_50": n,
                        "recall_at_1": 100 / n, "recall_at_10": hits / n, "candidate_recall_at_50": 1.}
            complete = {"version": 1, "kind": "ce_five_view_run_v1", "plan_sha256": PLAN_SHA, "trainer_sha256": TRAINER_SHA,
                        "preparer_sha256": BASE_SHA, "prepared_sha256": ORIGINAL_SHA, "audit_used": False, "test_used": False,
                        "selection_biased_dev": True, "teacher_used": False, "five_view_joint_crossattention": True,
                        "complete": True, "accepted": True, "original_dev_passes": 1, "parent_dev_recall_at_10": .7465,
                        "conditional_test_consumer_implemented": False, "csv_created": False, "public_submission": False,
                        "training": {"attempted": 900, "applied": 899, "skipped": 1, "consecutive_skips": 0},
                        "internal_history": [{"epoch": i, **metric(1600, h)} for i, h in enumerate((800, 1000, 1000))],
                        "selected_epoch": 1, "original_dev": metric(2000, 1494), "elapsed_seconds": 20000.,
                        "selected_state_sha256": "4" * 64,
                        "exports": {name: {"size": 100, "sha256": "5" * 64} for name in ("dev_top10.npy", "selected_encoder.pt")}}
            complete["resource_profile"] = {"feasible": True, "weights_rng_optimizer_scaler_reset": True, "quality_evaluated": False,
                "isolated_discarded_attempts": 6, "isolated_applied": 5, "isolated_skipped": 1,
                "cold_step_seconds": [2., .6, .5], "steady_step_seconds": [.1, .2, .15], "maximum_steady_train_seconds": .2,
                "minimum_two_gpu_pairs_per_second": 1000., "training_attempts_budgeted": 900, "inference_pairs_budgeted": 6664500,
                "factor": 1.5, "reserve_seconds": 900, "child_seconds": 31800, "elapsed_seconds": 100.,
                "projected_total_seconds": 100 + 1.5 * (900 * .2 + 6664500 / 1000) + 900,
                "inference": {"ranks": [{"rank": rank, "cycles": [{"pairs": 4000, "seconds": 8., "scores_sha256": "6" * 64,
                    "serialized_bytes": 3328} for _ in range(3)]} for rank in range(2)], "aggregate_pairs_per_second": [1000.] * 3,
                    "minimum_pairs_per_second": 1000., "fit_train_only": True, "quality_evaluated": False,
                    "packing_transfers_serialization_included": True}}
            collection_dir = root / "accepted_synthetic"; collection_dir.mkdir()
            complete_path = collection_dir / "completion.json"; complete_path.write_bytes(canonical(complete))
            collection = {"kernel": PRODUCER["kernel"], "binding_sha256": BINDING_SHA, "observer_sha256": OBSERVER_SHA,
                          "status": "COMPLETE", "classification": "completed_accepted", "quality_complete": True, "accepted": True,
                          "network_read_only": True, "gpu_jobs_launched": 0, "public_submission": False, "model_blob_verified": False,
                          "completion_sha256": sha(complete_path), "original_dev": complete["original_dev"], "selected_epoch": 1,
                          "selected_model_declared": complete["exports"]["selected_encoder.pt"]}
            collection_path = collection_dir / "collection_receipt.json"; collection_path.write_bytes(canonical(collection))
            rank_dir = root / "parent_synthetic"; rank_dir.mkdir(); top = np.broadcast_to(np.arange(50, dtype=np.int32), (TEST, 50)).copy()
            np.save(rank_dir / "incumbent_top50.npy", top, allow_pickle=False)
            parent = {"version": 1, "kind": "frozen_incumbent_test_top50_v1", "source_sha256": PARENT_SHA,
                      "plan_sha256": PLAN_SHA, "order_sha256": ORDER_SHA, "split": "test", "rows": TEST, "depth": 50,
                      "recipe_sha256": "724eadcb46fa99fa2767a29fff5fa5199ac8c4cddd01001bccada7ad974b6009",
                      "recipe_fingerprint": "daf319ab8f2453492bd58903674fc997c5943972c675dfeba466a441ef41491c",
                      "complete": True, "parent_top10_matches_preserved_csv": True, "parity_queries": TEST, "parity_items": TEST * 10,
                      "preserved_csv_sha256": "6c08e34e757dfdc954b796cb77a8f6ec8e30331a1cb3d11ed53781990457076d",
                      **{k: False for k in ("audit_used", "new_features", "new_training", "weight_grid", "model_forward", "csv_created", "public_submission")},
                      "parent_tie_policy": "stable_parent_position", "query_order_sha256": alignment["test_order_sha256"],
                      "catalog_order_sha256": alignment["catalog_order_sha256"], "files": {"incumbent_top50.npy": data_record(rank_dir / "incumbent_top50.npy")}}
            parent_path = rank_dir / "replay_receipt.json"; parent_path.write_bytes(canonical(parent))
            class FakeTokenizer:
                vocab_size = 30522
                def __call__(self, texts, **kwargs):
                    return {"input_ids": [([] if not t else [200 + int(t.split()[1])]) for t in texts]}
            base.load_tokenizer = lambda directory, m: (FakeTokenizer(), copy.deepcopy(tproof))
            args = SimpleNamespace(root=str(root), data_dir=str(data), parent_rank_dir=str(rank_dir), parent_receipt_sha=sha(parent_path),
                                   collection_dir=str(collection_dir), collection_sha=sha(collection_path), output=str(root / "output/test_prepared"))
            check(accepted_gate(collection_dir, args.collection_sha, root / REL["binding"], root / REL["observer"])[0]["accepted"])
            # Reject the cancelled v2 collection even if its fake raw receipt
            # is consistently re-pinned. No TEST/order arrays may be touched.
            original_collection_bytes = collection_path.read_bytes()
            obsolete = copy.deepcopy(collection)
            obsolete.update(kernel="pure30101/data304-five-view-l12-20261123/2", binding_sha256=OLD_BINDING_SHA,
                            observer_sha256="efe7262fcc7e0e82498e4753a965f34980daa04355fc34f238c89d896890063f")
            collection_path.write_bytes(canonical(obsolete)); args.collection_sha = sha(collection_path)
            reject(lambda: prepare(args)); check(not Path(args.output).exists())
            collection_path.write_bytes(original_collection_bytes); args.collection_sha = sha(collection_path)
            # Independently reject version2 after re-pinning a fabricated raw
            # binding, so the version gate is tested beyond the raw hash gate.
            original_binding_bytes = (root / REL["binding"]).read_bytes()
            old_binding_pin, old_producer = BINDING_SHA, PRODUCER.copy()
            obsolete_binding = copy.deepcopy(binding); obsolete_binding["kernel_version"] = 2
            (root / REL["binding"]).write_bytes(canonical(obsolete_binding))
            globals()["BINDING_SHA"] = sha(root / REL["binding"])
            globals()["PRODUCER"] = {**PRODUCER, "binding_sha256": BINDING_SHA}
            obsolete = copy.deepcopy(collection); obsolete["binding_sha256"] = BINDING_SHA
            collection_path.write_bytes(canonical(obsolete)); args.collection_sha = sha(collection_path)
            reject(lambda: prepare(args)); check(not Path(args.output).exists())
            (root / REL["binding"]).write_bytes(original_binding_bytes)
            globals()["BINDING_SHA"], globals()["PRODUCER"] = old_binding_pin, old_producer
            collection_path.write_bytes(original_collection_bytes); args.collection_sha = sha(collection_path)
            # Gate failures must precede all TEST/NPZ decoding.
            original_load = np.load; opened = []
            def spy(path, **kwargs): opened.append(Path(path).name); return original_load(path, **kwargs)
            for key, value in (("accepted", False), ("quality_complete", False), ("status", "ERROR"), ("classification", "completed_negative")):
                bad = copy.deepcopy(collection); bad[key] = value; collection_path.write_bytes(canonical(bad)); args.collection_sha = sha(collection_path)
                np.load = spy
                try: reject(lambda: prepare(args))
                finally: np.load = original_load
                check(not opened and not Path(args.output).exists())
            collection_path.write_bytes(canonical(collection)); args.collection_sha = sha(collection_path)
            for change in (lambda v: v["training"].update(attempted=899), lambda v: v.update(selected_epoch=2),
                           lambda v: v.update(original_dev=metric(2000, 1493)), lambda v: v["resource_profile"].update(projected_total_seconds=1.)):
                bad = copy.deepcopy(complete); change(bad); complete_path.write_bytes(canonical(bad))
                bc = copy.deepcopy(collection); bc["completion_sha256"] = sha(complete_path); collection_path.write_bytes(canonical(bc)); args.collection_sha = sha(collection_path)
                reject(lambda: prepare(args)); check(not Path(args.output).exists())
            complete_path.write_bytes(canonical(complete)); collection_path.write_bytes(canonical(collection)); args.collection_sha = sha(collection_path)
            bad = copy.deepcopy(parent); bad["parent_top10_matches_preserved_csv"] = False; parent_path.write_bytes(canonical(bad)); args.parent_receipt_sha = sha(parent_path)
            reject(lambda: prepare(args)); check(not Path(args.output).exists()); parent_path.write_bytes(canonical(parent)); args.parent_receipt_sha = sha(parent_path)
            opened.clear(); np.load = spy
            try: result = prepare(args)
            finally: np.load = original_load
            check(result["prepared"] and not result["selected_model_bytes_verified"])
            out = Path(args.output); mh = result["manifest_sha256"]
            check(set(p.name for p in out.iterdir()) == {*FILES, MANIFEST})
            check(sha(out / "documents.npz") == sha(original_dir / "documents.npz") and sha(out / "original_prepared.json") == ORIGINAL_SHA)
            check(os.path.samefile(out / "documents.npz", original_dir / "documents.npz"))
            loaded = load_prepared(out, mh, PLAN_SHA)
            check(loaded["profile"]["input_ids"][0, 0, 0] == fit_ids[train_indices[0], 0, 0])
            check(loaded["profile"]["train_indices"].tolist() == list(range(PROFILE)))
            check(loaded["test"]["view_valid"][0].tolist() == [1, 0, 1, 1, 1])
            check(set(loaded["profile"]) == {"input_ids", "attention_mask", "view_valid", "clean_top50", "train_indices"})
            check("dev.npz" not in opened and "selected_encoder.pt" not in opened)
            reject(lambda: prepare(args)); reject(lambda: load_prepared(out, "0" * 64, PLAN_SHA)); reject(lambda: load_prepared(out, mh, "0" * 64))
            original_manifest = read(out / MANIFEST)
            def rehash(m): (out / MANIFEST).write_bytes(canonical(m)); return sha(out / MANIFEST)
            for key, value in (("audit_used", True), ("test_labels", True), ("no_quality_evaluation", False),
                               ("source_sha256", "0" * 64), ("selected_model_bytes_verified_by_cpu", True)):
                bad = copy.deepcopy(original_manifest); bad[key] = value; reject(lambda bad=bad: load_prepared(out, rehash(bad), PLAN_SHA))
            bad = copy.deepcopy(original_manifest); bad["producer"]["binding_sha256"] = "0" * 64
            reject(lambda: load_prepared(out, rehash(bad), PLAN_SHA))
            def bad_payload(section, key, value):
                a = {k: v.copy() for k, v in loaded[section].items()}; a[key] = value
                with (out / (section + ".npz")).open("wb") as f: np.savez(f, **a)
                m = copy.deepcopy(original_manifest); m["files"][section + ".npz"] = data_record(out / (section + ".npz")); return rehash(m)
            a = loaded["test"]["attention_mask"].copy(); a[0, 0, 3] = 1
            reject(lambda: load_prepared(out, bad_payload("test", "attention_mask", a), PLAN_SHA))
            a = loaded["test"]["incumbent_top50"].copy(); a[0, 1] = a[0, 0]
            reject(lambda: load_prepared(out, bad_payload("test", "incumbent_top50", a), PLAN_SHA))
            reject(lambda: load_prepared(out, bad_payload("test", "gold_catalog_index", np.zeros(TEST, np.int32)), PLAN_SHA))
            with (out / "test.npz").open("wb") as f: np.savez(f, **loaded["test"])
            reject(lambda: load_prepared(out, bad_payload("profile", "train_indices", np.arange(PROFILE, dtype=np.int32)[::-1]), PLAN_SHA))
            with (out / "profile.npz").open("wb") as f: np.savez(f, **loaded["profile"])
            mh = rehash(original_manifest)
            with (out / "original_prepared.json").open("ab") as f: f.write(b"corrupt")
            reject(lambda: load_prepared(out, mh, PLAN_SHA))
            (out / "original_prepared.json").write_bytes((root / REL["original"]).read_bytes())
            # Relocation deletes ALL evidence paths; loader accesses only new
            # payload plus adjacent frozen source and plan.
            moved = Path(td) / "relocated"; shutil.copytree(out, moved)
            runtime = Path(td) / "runtime"; runtime.mkdir()
            for name in (source.name, "prepare_ce_five_view_v1.py", "GPU_CE_FIVE_VIEW_V1_PLAN.json"):
                (runtime / name).write_bytes((root / name).read_bytes())
            globals()["__file__"] = str(runtime / source.name)
            shutil.rmtree(root); sys.modules.pop(base_name, None); base = base_module()
            base.MODEL_METADATA_FP = fingerprint(metadata); base.MODEL_METADATA_SHA = metadata_raw_sha
            base.ALIGNMENT = {"catalog_order_sha256": alignment["catalog_order_sha256"]}
            check(set(load_prepared(moved, sha(moved / MANIFEST), PLAN_SHA)) == {"manifest", "documents", "test", "profile"})
            (runtime / source.name).write_bytes((runtime / source.name).read_bytes() + b"\n#changed\n")
            reject(lambda: load_prepared(moved, sha(moved / MANIFEST), PLAN_SHA))
    finally:
        globals().update(saved); sys.modules.pop(base_name, None)
        if previous_module is not None: sys.modules[base_name] = previous_module
    return {"self_test_passed": True, "checks": checks, "actual_data_used": False, "network_used": False, "gpu_used": False}


class Parser(argparse.ArgumentParser):
    def error(self, message): raise Error(2)


def main(argv=None):
    try:
        p = Parser(description=__doc__); sub = p.add_subparsers(dest="command", required=True, parser_class=Parser)
        s = sub.add_parser("prepare")
        for flag in ("root", "data-dir", "parent-rank-dir", "parent-receipt-sha", "collection-dir", "collection-sha", "output"):
            s.add_argument("--" + flag, required=True)
        sub.add_parser("self-test"); args = p.parse_args(argv)
        result = self_test() if args.command == "self-test" else prepare(args)
        print(json.dumps(result, sort_keys=True, allow_nan=False)); return 0
    except Exception as e:
        code = e.code if isinstance(e, Error) else 7
        print(json.dumps({"error_code": code, "error_type": type(e).__name__})); return code


if __name__ == "__main__": raise SystemExit(main())
