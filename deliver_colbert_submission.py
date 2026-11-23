"""Local-only accepted ColBERT collection -> isolated candidate submission.

No SDK/auth/network/model/GPU, inference, labels, raw text, report or submission.
Only an approved accepted COMPLETE collection may open sealed catalog/TEST IDs.
The CSV is a candidate, never a current-best/official-score declaration.
"""
from __future__ import annotations
import argparse
import ast
import contextlib
import csv
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import sys
import tempfile
import zipfile
import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
COLLECTOR_NAME = "collect_colbert_hard_v3.py"
COLLECTOR_SHA = "cea07615ed5c2008b987007d79c67c00929022a029329a83b7b55f1de7f6df28"
TRAINER_SHA = "4b143e0dfbca32195f6d533db44e4f57b24a4816a7ad9883916e680748595524"
PLAN_SHA = "a14083ef677bcd5e0e6a4cac8643313337ebebcefaabd6a08bee20ef0709d089"
PREPARED_SHA = "58ddb220d881f4612ca77a632c33808661246a1edb08ae1f49eec9a8b9064014"
ORDER_SHA = "ea184bafcecd6e712cf7df1adeafdd455c72724793ffe703d5157e069f2061a4"
ORDER_SIZE = 2261042
KERNEL = "pure30101/data304-colbert-hard2-20261123"
CATALOG, TEST, WIDTH = 50000, 19858, 10
OFFICIAL = "2025320605_final.csv"
HEADER = ["query_id"] + ["item_id_" + str(i) for i in range(1, 11)]
MAX_JSON, MAX_ARRAY = 1 << 20, 2 << 20


class Error(Exception):
    def __init__(self, code=7): self.code = code


def need(value, code=7):
    if not value: raise Error(code)


def valid_sha(value): return type(value) is str and len(value) == 64 and all(c in "0123456789abcdef" for c in value)
def digest(raw): return hashlib.sha256(raw).hexdigest()
def encoded(value): return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
def bytes_record(raw): return {"size": len(raw), "sha256": digest(raw)}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""): h.update(block)
    return h.hexdigest()


def regular(path):
    p = Path(path); need(p.is_file() and not any(x.is_symlink() for x in (p, *p.parents)), 2); return p


def read_limited(path, maximum, expected=None):
    p = regular(path); need(p.stat().st_size <= maximum)
    raw = p.read_bytes()
    if expected is not None: need(valid_sha(expected) and digest(raw) == expected)
    return raw


def record(path):
    p = regular(path); return {"size": p.stat().st_size, "sha256": sha(p)}


def safe_member(root, name):
    need(type(name) is str and name and "\\" not in name and ":" not in name and "\x00" not in name, 2)
    need(not PurePosixPath(name).is_absolute() and all(x not in ("", ".", "..") for x in name.split("/")), 2)
    p = Path(root) / name; need(p.resolve().is_relative_to(Path(root).resolve()), 2); return p


def directory(path):
    p = Path(path).absolute(); need(p.is_dir() and not any(x.is_symlink() for x in (p, *p.parents)), 2)
    return p.resolve()


def fresh_output(path, protected):
    p = Path(path).absolute(); need(not p.exists() and not any(x.is_symlink() for x in (p, *p.parents)), 4)
    p = p.resolve(); out = (ROOT / "output").resolve()
    need(p != out and p.is_relative_to(out), 2)
    need(not any(p.is_relative_to(x.resolve()) or x.resolve().is_relative_to(p) for x in protected), 2)
    return p


def load_collector():
    p = Path(__file__).with_name(COLLECTOR_NAME)
    need(digest(read_limited(p, 2 << 20)) == COLLECTOR_SHA)
    spec = importlib.util.spec_from_file_location("colbert_submission_pinned_collector", p)
    need(spec is not None and spec.loader is not None)
    module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module
    spec.loader.exec_module(module); need(sha(p) == COLLECTOR_SHA)
    return module


def accepted_collection(collection_dir, expected, binding_path, binding_sha, collector):
    """Pure local consumption of pinned collector evidence, no SDK construction."""
    root = directory(collection_dir); path = root / "collection_receipt.json"
    raw = read_limited(path, MAX_JSON, expected); receipt = collector.read_json(raw)
    need(receipt.get("classification") == "accepted" and receipt.get("accepted") is True and receipt.get("remote_status") == "COMPLETE", 5)
    binding = collector.binding_read(binding_path, binding_sha)
    need(binding["kernel"] == KERNEL and binding["source_sha256"][collector.HARD_SOURCE] == TRAINER_SHA)
    need(binding["source_sha256"]["GPU_COLBERT_HARD_V2_PLAN.json"] == PLAN_SHA and binding["prepared_sha256"] == PREPARED_SHA)
    identity = {"version": 1, "kind": "exact_colbert_hard_collection", "binding_sha256": binding_sha,
                "kernel": collector.reference(binding), "collector_sha256": COLLECTOR_SHA}
    need(all(receipt.get(k) == v for k, v in identity.items()))
    need(receipt.get("sdk_version") == "2.2.5")
    need(all(receipt.get(k) is False for k in ("raw_logs_downloaded", "large_exports_downloaded", "csv_created", "public_submission")))
    expected_files = collector.REQUIRED | {collector.PREFIX + "dev_top200.npy", collector.PREFIX + "test_top10.npy"}
    need(type(receipt.get("files")) is dict and set(receipt["files"]) == expected_files)
    binding_raw = read_limited(binding_path, MAX_JSON, binding_sha)
    snapshots = {path: bytes_record(raw), regular(binding_path): bytes_record(binding_raw)}
    identity_path = root / "collection_identity.json"
    identity_raw = read_limited(identity_path, MAX_JSON)
    need(identity_raw == collector.encoded(identity)); snapshots[identity_path] = bytes_record(identity_raw)
    objects, arrays = {}, {}
    for name, expected_record in receipt["files"].items():
        collector.export_record(expected_record)
        p = safe_member(root, name); limit = MAX_ARRAY if name.endswith(".npy") else MAX_JSON
        content = read_limited(p, limit, expected_record["sha256"])
        need(len(content) == expected_record["size"]); snapshots[p] = bytes_record(content)
        if name.endswith(".json"): objects[name] = collector.read_json(content)
        else: arrays[name] = content
    # Entries come from the pinned collected proof, NOT a fresh remote listing.
    # The selected model remains RECORD ONLY and is never opened here.
    need(type(receipt.get("exports")) is dict)
    entries = {name: None for name in receipt["files"]}
    entries.update({collector.PREFIX + name: None for name in receipt["exports"]})
    result = collector.validate_complete(objects, binding, entries)
    need(result["accepted"] is True and result["dev_recall_at_10"] > .7465, 5)
    need(all(receipt.get(k) == result[k] for k in ("accepted", "selected_checkpoint", "dev_recall_at_10", "exports")))
    complete = objects[collector.PREFIX + "completion.json"]
    need(complete["test_encoded_passes"] == 1 and complete["test_opened"] is True)
    for basename, rows, width, key in (("dev_top200.npy", 2000, 200, "dev_indices_validation"),
                                        ("test_top10.npy", TEST, WIDTH, "test_indices_validation")):
        name = collector.PREFIX + basename; content = arrays[name]
        need(receipt["files"][name] == receipt["exports"][basename])
        check = collector.validate_indices(content, rows, width); need(receipt.get(key) == check)
    checkpoint = root / "watch_checkpoint.json"
    if checkpoint.exists():
        checkpoint_raw = read_limited(checkpoint, MAX_JSON); value = collector.read_json(checkpoint_raw)
        need(all(value.get(k) == v for k, v in identity.items()) and value.get("poll_seconds") == 30)
        need(type(value.get("polls")) is int and value["polls"] >= 0)
        need(math.isclose(value["deadline_unix"] - value["started_unix"], 30600, rel_tol=0, abs_tol=1e-6))
        snapshots[checkpoint] = bytes_record(checkpoint_raw)
    predictions = np.load(io.BytesIO(arrays[collector.PREFIX + "test_top10.npy"]), allow_pickle=False)
    need(predictions.dtype == np.int32 and predictions.shape == (TEST, WIDTH))
    return receipt, binding, predictions, snapshots


def load_order(path):
    p = regular(path); need(p.stat().st_size == ORDER_SIZE and sha(p) == ORDER_SHA)
    with np.load(p, allow_pickle=False) as z:
        # No FIT/DEV/audit/labels or raw source JSON is opened or decoded.
        products, queries = z["products_ids"].copy(), z["test_ids"].copy()
    need(products.shape == (CATALOG,) and queries.shape == (TEST,))
    need(products.dtype.kind in "USiu" and queries.dtype.kind in "USiu")
    products, queries = products.astype(str), queries.astype(str)
    need(len(set(products.tolist())) == CATALOG and len(set(queries.tolist())) == TEST)
    need(bool((products != "").all() and (queries != "").all()))
    need(p.stat().st_size == ORDER_SIZE and sha(p) == ORDER_SHA)
    return products, queries


def validate_predictions(predictions, products, queries):
    need(isinstance(predictions, np.ndarray) and predictions.dtype == np.int32 and predictions.shape == (len(queries), 10))
    need(bool(((predictions >= 0) & (predictions < len(products))).all()))
    need(bool((np.diff(np.sort(predictions, axis=1), axis=1) > 0).all()))
    need(len(set(map(str, products))) == len(products) and len(set(map(str, queries))) == len(queries))


def csv_write(path, predictions, products, queries):
    validate_predictions(predictions, products, queries)
    with Path(path).open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f); writer.writerow(HEADER)
        for query, row in zip(queries, predictions): writer.writerow([str(query)] + [str(products[int(index)]) for index in row])
        f.flush(); os.fsync(f.fileno())
    return csv_check(path, predictions, products, queries)


def csv_check(path, predictions, products, queries):
    validate_predictions(predictions, products, queries); members = set(map(str, products))
    with regular(path).open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f); need(next(reader) == HEADER)
        count = 0
        for count, row in enumerate(reader, 1):
            need(count <= len(queries) and len(row) == 11 and row[0] == str(queries[count - 1]))
            need(len(set(row[1:])) == 10 and set(row[1:]).issubset(members))
            need(row[1:] == [str(products[int(i)]) for i in predictions[count - 1]])
    need(count == len(queries))
    return {"rows": count, "columns": 11, "predictions_per_query": 10, "distinct_per_row": True,
            "catalog_membership_valid": True, "query_order_matches_sealed_test": True, "indices_mapping_exact": True,
            "encoding": "utf-8", "header": HEADER.copy()}


def check_unchanged(snapshots):
    need(all(record(path) == rec for path, rec in snapshots.items()))


def deliver(args):
    collection = directory(args.collection_dir)
    output = fresh_output(args.output_dir, [collection, Path(args.binding), Path(args.order_npz), Path(__file__)])
    helper_record = record(__file__)
    collector = load_collector()
    receipt, binding, predictions, snapshots = accepted_collection(collection, args.collection_sha, args.binding, args.binding_sha, collector)
    products, queries = load_order(args.order_npz); snapshots[Path(args.order_npz)] = {"size": ORDER_SIZE, "sha256": ORDER_SHA}
    collector_path = Path(collector.__file__); snapshots[collector_path] = {"size": collector_path.stat().st_size, "sha256": COLLECTOR_SHA}
    snapshots[Path(__file__)] = helper_record
    validate_predictions(predictions, products, queries)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".colbert_candidate_", dir=output.parent) as temporary:
        stage = Path(temporary); candidate = stage / OFFICIAL
        validation = csv_write(candidate, predictions, products, queries)
        evidence = {str(path.relative_to(collection)): rec for path, rec in snapshots.items() if path.is_relative_to(collection)}
        lineage = {"version": 1, "kind": "accepted_colbert_local_candidate", "candidate_only": True,
                   "current_best": False, "official_score": None, "public_submission": False,
                   "helper_sha256": sha(__file__), "collector_sha256": COLLECTOR_SHA,
                   "collection_receipt_sha256": args.collection_sha, "binding_sha256": args.binding_sha,
                   "kernel": receipt["kernel"], "source_sha256": binding["source_sha256"],
                   "prepared_sha256": binding["prepared_sha256"], "order": record(args.order_npz),
                   "selected_checkpoint": receipt["selected_checkpoint"], "dev_recall_at_10": receipt["dev_recall_at_10"],
                   "selection_biased_dev": True, "test_encoded_passes": 1,
                   "prediction_indices": receipt["exports"]["test_top10.npy"],
                   "selected_model_record": receipt["exports"]["selected_encoder.pt"],
                   "selected_model_blob_locally_verified": False, "selected_model_downloaded_by_helper": False,
                   "proof_files": evidence, "candidate": {"name": OFFICIAL, **record(candidate)}, "validation": validation,
                   "audit_used": False, "raw_text_used": False, "provided_labels_used": False, "network_used": False}
        (stage / "candidate_receipt.json").write_bytes(encoded(lineage))
        check_unchanged(snapshots); need(not output.exists(), 4); output.mkdir()
        for name in (OFFICIAL, "candidate_receipt.json"):
            # Same-volume exclusive hardlink publish cannot overwrite a race.
            os.link(stage / name, output / name)
        csv_check(output / OFFICIAL, predictions, products, queries); check_unchanged(snapshots)
        need(record(output / OFFICIAL) == {k: lineage["candidate"][k] for k in ("size", "sha256")})
    return {"candidate_ready": True, "candidate_only": True, "current_best": False, "official_score": None,
            "rows": TEST, "csv_path": str(output / OFFICIAL), "csv_sha256": sha(output / OFFICIAL),
            "receipt_sha256": sha(output / "candidate_receipt.json"), "public_submission": False}


def self_test():
    """Synthetic fixture prefix from the exact pinned collector; no API/data."""
    import copy
    from types import SimpleNamespace
    from unittest.mock import patch
    checks = 0
    def check(v):
        nonlocal checks
        need(v); checks += 1
    def reject(fn):
        try: fn()
        except Exception: check(True)
        else: raise AssertionError("expected synthetic rejection")
    collector = load_collector()
    # Reuse only the bounded fabricated fixture constructor prefix of reviewed
    # collector.self_test, stopping BEFORE FakeSDK/watch/temporary filesystem.
    # This avoids maintaining a second independent copy of protocol fixtures.
    tree = ast.parse(Path(collector.__file__).read_bytes())
    test_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "self_test")
    cut = next(i for i, n in enumerate(test_fn.body) if isinstance(n, ast.ClassDef) and n.name == "FakeSDK")
    prefix = copy.deepcopy(test_fn); prefix.name = "synthetic_fixture"
    prefix.body = prefix.body[:cut] + [ast.Return(value=ast.Tuple(elts=[ast.Name(id=k, ctx=ast.Load()) for k in ("accepted", "binding", "dev", "test")], ctx=ast.Load()))]
    module = ast.fix_missing_locations(ast.Module(body=[prefix], type_ignores=[])); namespace = dict(collector.__dict__)
    exec(compile(module, "pinned_collector_synthetic_fixture_prefix", "exec"), namespace)
    objects, binding, dev_raw, test_raw = namespace["synthetic_fixture"]()
    binding["source_sha256"][collector.HARD_SOURCE] = TRAINER_SHA
    for name in collector.JSON_NAMES[:8]: objects[collector.PREFIX + name]["trainer_sha256"] = TRAINER_SHA
    objects[collector.BOOT_NAMES[0]]["source_sha256"] = binding["source_sha256"]
    class FakeSDK:
        def __init__(self, values, status="COMPLETE"):
            self.status_value = status; self.values = {n: collector.encoded(v) for n, v in values.items()}
            self.entries = {n: n for n in self.values}
            exports = values[collector.PREFIX + "completion.json"]["exports"]
            for name in exports: self.entries[collector.PREFIX + name] = collector.PREFIX + name
            self.values[collector.PREFIX + "dev_top200.npy"] = dev_raw
            self.values[collector.PREFIX + "test_top10.npy"] = test_raw
        def status(self, b): return self.status_value
        def list_outputs(self, b): return self.entries
        def download_bytes(self, item, limit):
            need(not item.endswith("selected_encoder.pt")); raw = self.values[item]; need(len(raw) <= limit); return raw
    global ROOT, ORDER_SHA, ORDER_SIZE
    saved = ROOT, ORDER_SHA, ORDER_SIZE
    try:
        with tempfile.TemporaryDirectory(prefix="colbert_submission_synthetic_") as td:
            ROOT = Path(td); base = ROOT / "output"; base.mkdir()
            bp = base / "binding.json"; bp.write_bytes(encoded(binding)); bpin = sha(bp)
            collection = base / "collection"
            result = collector.collect_bound(binding, bpin, collection, FakeSDK(objects)); check(result["accepted"] is True)
            cp = sha(collection / "collection_receipt.json")
            products = np.asarray(["synthetic_product_" + str(i) for i in range(CATALOG)])
            queries = np.asarray(["synthetic_query_" + str(i) for i in range(TEST)])
            order = base / "order.npz"
            with order.open("xb") as f: np.savez_compressed(f, products_ids=products, test_ids=queries)
            with zipfile.ZipFile(order, "a") as z:
                for name in ("fit_ids.npy", "dev_ids.npy", "audit_ids.npy", "labels.npy"):
                    z.writestr(name, b"FORBIDDEN invalid synthetic NPY member")
            ORDER_SHA, ORDER_SIZE = sha(order), order.stat().st_size
            args = SimpleNamespace(collection_dir=str(collection), collection_sha=cp, binding=str(bp), binding_sha=bpin,
                                   order_npz=str(order), output_dir=str(base / "candidate"))
            original_load = np.load; requested = []
            class OrderProxy:
                def __init__(self, z): self.z = z
                def __enter__(self): return self
                def __exit__(self, *a): self.z.close()
                def __getitem__(self, key): requested.append(key); return self.z[key]
            def tracked(path, *a, **kw):
                value = original_load(path, *a, **kw)
                return OrderProxy(value) if isinstance(path, Path) and path == order else value
            with patch.object(np, "load", side_effect=tracked): delivered = deliver(args)
            check(delivered["candidate_ready"] is True and delivered["rows"] == TEST and delivered["current_best"] is False)
            check(requested == ["products_ids", "test_ids"])
            line = json.loads((Path(args.output_dir) / "candidate_receipt.json").read_bytes())
            check(line["selected_model_blob_locally_verified"] is False and not line["public_submission"])
            check(sha(Path(args.output_dir) / OFFICIAL) == delivered["csv_sha256"])
            reject(lambda: deliver(args))
            check(sha(Path(args.output_dir) / OFFICIAL) == delivered["csv_sha256"])
            for key in ("collection_sha", "binding_sha"):
                bad = SimpleNamespace(**vars(args)); setattr(bad, key, "0" * 64); bad.output_dir = str(base / ("bad_" + key))
                reject(lambda bad=bad: deliver(bad)); check(not Path(bad.output_dir).exists())
            wrong_order = base / "wrong_order.npz"; wrong_order.write_bytes(b"not sealed")
            bad = SimpleNamespace(**vars(args)); bad.order_npz = str(wrong_order); bad.output_dir = str(base / "bad_order")
            reject(lambda: deliver(bad)); check(not Path(bad.output_dir).exists())
            for name in ("../escape", "/absolute", "nested/../escape", "a\\b"):
                reject(lambda name=name: safe_member(collection, name))
            raw = read_limited(collection / "collection_receipt.json", MAX_JSON); original = json.loads(raw)
            for label in ("completed_negative", "terminal_error_diagnostics"):
                altered = {**original, "classification": label, "accepted": False if label == "completed_negative" else None}
                (collection / "collection_receipt.json").write_bytes(encoded(altered))
                bad = SimpleNamespace(**vars(args)); bad.collection_sha = sha(collection / "collection_receipt.json"); bad.output_dir = str(base / label)
                with patch.object(np, "load", side_effect=AssertionError("must not decode order/prediction")):
                    reject(lambda bad=bad: deliver(bad))
                check(not Path(bad.output_dir).exists())
            (collection / "collection_receipt.json").write_bytes(raw)
            # Every downloaded proof and prediction byte is rehashed before
            # conversion, even when its JSON/NPY can otherwise still be parsed.
            for name in (collector.PREFIX + "resource.json", collector.PREFIX + "test_top10.npy"):
                target = collection / name; content = target.read_bytes(); target.write_bytes(content + b" ")
                bad = SimpleNamespace(**vars(args)); bad.output_dir = str(base / ("tamper_" + target.stem))
                reject(lambda bad=bad: deliver(bad)); check(not Path(bad.output_dir).exists()); target.write_bytes(content)
            for key, value in (("selected_checkpoint", "hard2"), ("collector_sha256", "0" * 64)):
                altered = {**original, key: value}; (collection / "collection_receipt.json").write_bytes(encoded(altered))
                bad = SimpleNamespace(**vars(args)); bad.collection_sha = sha(collection / "collection_receipt.json"); bad.output_dir = str(base / key)
                reject(lambda bad=bad: deliver(bad))
            (collection / "collection_receipt.json").write_bytes(raw)
            modified = copy.deepcopy(original); rec = modified["files"].pop(collector.PREFIX + "test_top10.npy")
            modified["files"][collector.PREFIX + "nested/test_top10.npy"] = rec
            (collection / "collection_receipt.json").write_bytes(encoded(modified))
            bad = SimpleNamespace(**vars(args)); bad.collection_sha = sha(collection / "collection_receipt.json"); bad.output_dir = str(base / "nested")
            reject(lambda: deliver(bad)); (collection / "collection_receipt.json").write_bytes(raw)
            predictions = np.load(io.BytesIO(test_raw), allow_pickle=False)
            for mutate in (lambda a: a.__setitem__((0, 0), -1), lambda a: a.__setitem__((0, 0), CATALOG),
                           lambda a: a.__setitem__((0, 1), a[0, 0])):
                wrong = predictions.copy(); mutate(wrong); reject(lambda wrong=wrong: validate_predictions(wrong, products, queries))
            reject(lambda: validate_predictions(predictions.astype(np.int64), products, queries))
            # CSV re-read checks exact query order and exact index-to-ID mapping.
            tiny_p = np.asarray(["synthetic_" + str(i) for i in range(20)]); tiny_q = np.asarray(["q0", "q1"])
            tiny_idx = np.tile(np.arange(10, dtype=np.int32), (2, 1)); tiny_csv = base / "tiny.csv"
            csv_write(tiny_csv, tiny_idx, tiny_p, tiny_q); check(True)
            reject(lambda: csv_check(tiny_csv, tiny_idx, tiny_p, tiny_q[::-1]))
            reject(lambda: csv_write(tiny_csv, tiny_idx, tiny_p, tiny_q))
            # Independently valid order bytes still require unique identities.
            before_order = ORDER_SHA, ORDER_SIZE
            for label, pp, qq in (("products", np.concatenate((products[:-1], products[:1])), queries),
                                   ("queries", products, np.concatenate((queries[:-1], queries[:1])))):
                duplicate_order = base / ("duplicate_" + label + ".npz")
                with duplicate_order.open("xb") as f: np.savez_compressed(f, products_ids=pp, test_ids=qq)
                ORDER_SHA, ORDER_SIZE = sha(duplicate_order), duplicate_order.stat().st_size
                reject(lambda duplicate_order=duplicate_order: load_order(duplicate_order))
            ORDER_SHA, ORDER_SIZE = before_order
            bad = SimpleNamespace(**vars(args)); bad.output_dir = str(collection / "candidate")
            reject(lambda: deliver(bad)); check(not Path(bad.output_dir).exists())
            bad = SimpleNamespace(**vars(args)); bad.output_dir = str(ROOT / "outside_output")
            reject(lambda: deliver(bad)); check(not Path(bad.output_dir).exists())
    finally: ROOT, ORDER_SHA, ORDER_SIZE = saved
    return {"self_test_passed": True, "checks": checks, "provided_data_used": False, "network_used": False, "gpu_used": False,
            "actual_csv_created": False, "synthetic_csv_only": True}


class Parser(argparse.ArgumentParser):
    def error(self, message): raise Error(2)


def main(argv=None):
    try:
        p = Parser(description=__doc__); sub = p.add_subparsers(dest="command", required=True, parser_class=Parser)
        sub.add_parser("self-test"); d = sub.add_parser("deliver")
        for flag in ("collection-dir", "collection-sha", "binding", "binding-sha", "order-npz", "output-dir"):
            d.add_argument("--" + flag, required=True)
        args = p.parse_args(argv)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            result = self_test() if args.command == "self-test" else deliver(args)
        print(json.dumps(result, sort_keys=True, allow_nan=False)); return 0
    except SystemExit as e:
        if e.code == 0: return 0
        print(json.dumps({"error_code": 2, "error_type": "SystemExit"})); return 2
    except BaseException as e:
        code = getattr(e, "code", 7); code = code if type(code) is int and 0 < code < 256 else 7
        print(json.dumps({"error_code": code, "error_type": type(e).__name__})); return code


if __name__ == "__main__": sys.exit(main())
