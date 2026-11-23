"""Private native ColBERT preparation; source-only until PM execution declaration.

Never prints raw text, IDs, labels or token arrays. No downloads/models/GPU.
Portable load_prepared hashes all payloads but decodes only requested sections.
The self-test uses fabricated records/tokenizers only, with no private assets.
"""
from __future__ import annotations
import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import zipfile
import numpy as np

sys.dont_write_bytecode = True
PLAN_SHA = "8c1b224995ba09f50452fe7b5084081fdeafe7b8d4b673c6f9ee00d914a716b5"
CORE_SHA = "d994f1b2f70fffbd777bb3e2c87b1f3c04a3957670faa312ced26a1955a88003"
ORDER_SHA = "ea184bafcecd6e712cf7df1adeafdd455c72724793ffe703d5157e069f2061a4"
ORDER_SIZE = 2261042
MODEL = "colbert-ir/colbertv2.0"
REVISION = "c1e84128e85ef755c096a95bdb06b47793b13acf"
COUNTS = {"catalog": 50000, "fit": 16000, "dev": 2000, "test": 19858, "views": 5}
FILES = {s: "tokens_" + s + ".npz" for s in ("catalog", "fit", "dev", "test")}
MANIFEST = "colbert_train_prepared.json"
FIELDS = ("title", "store", "features", "description")
PACKING = {"query_length": 128, "document_length": 180, "views": 5, "dimension": 128,
           "native_mask_attention": False, "all_128_query_slots_scored": True,
           "document_punctuation_mask": True, "view_aggregation": "mean_nonempty",
           "token_aggregation": "mean_fixed128_maxsim"}
PINS = {"transformers": "4.57.3", "huggingface-hub": "0.36.2", "tokenizers": "0.22.2", "safetensors": "0.8.0"}
ASSETS = {
    "config.json": {"size": 743, "sha256": "cbdcc01dc7772fd0e5e1d85d5de695faf8c4935ae3c7ea3fdb6c24397b284f3c"},
    "artifact.metadata": {"size": 1633, "sha256": "0ddc5a54234cff6d13bc9411250a5479d9d96f3ffbace76d8a1884144377e434"},
    "tokenizer.json": {"size": 466081, "sha256": "5fd1c882abbd30517dced455a2c9768945ec726b96727927e4959348d9de550b"},
    "tokenizer_config.json": {"size": 405, "sha256": "a16a31c8d474339d7a46afe7eb8583b24f8b74806af6e25294506523f9d0acfb"},
    "special_tokens_map.json": {"size": 112, "sha256": "303df45a03609e4ead04bc3dc1536d0ab19b5358db685b6f3da123d05ec200e3"},
    "vocab.txt": {"size": 231508, "sha256": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3"}}
PUNCTUATION = list(range(999, 1014)) + list(range(1024, 1037)) + list(range(1063, 1067))


class Error(Exception):
    def __init__(self, code=7): self.code = code


def need(value, code=7):
    if not value: raise Error(code)


def valid_sha(value):
    return type(value) is str and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""): h.update(block)
    return h.hexdigest()


def canonical(value): return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
def fingerprint(value): return hashlib.sha256(canonical(value)).hexdigest()


def array_sha(array):
    a = np.ascontiguousarray(array)
    return hashlib.sha256(canonical({"shape": list(a.shape), "dtype": a.dtype.str}) + b"\n" + a.tobytes()).hexdigest()


def record(path):
    p = Path(path); need(p.is_file() and not p.is_symlink())
    return {"name": p.name, "size": p.stat().st_size, "sha256": sha(p)}


def check_evidence(rec):
    need(type(rec) is dict and set(rec) == {"name", "size", "sha256"})
    need(type(rec["name"]) is str and rec["name"] not in ("", ".", "..")
         and "/" not in rec["name"] and "\\" not in rec["name"])
    need(type(rec["size"]) is int and rec["size"] > 0 and valid_sha(rec["sha256"]))


def check_record(path, rec):
    check_evidence(rec); need(record(path) == rec)


def read_json(path):
    with Path(path).open("r", encoding="utf-8-sig") as f: return json.load(f)


def write_json(path, value):
    with Path(path).open("xb") as f: f.write(canonical(value) + b"\n"); f.flush(); os.fsync(f.fileno())


def check_plan(path, expected):
    need(expected == PLAN_SHA and sha(path) == expected)
    p = read_json(path)
    need(p["version"] == 1 and p["experiment"] == "independent_colbert_one_epoch_v1")
    need(p["core_sha256"] == CORE_SHA and p["packing"] == PACKING)
    need(p["model"] == {"id": MODEL, "revision": REVISION})
    need(all(p["input"][s] == COUNTS[s] for s in FILES))
    need(p["input"]["order_sha256"] == ORDER_SHA and p["input"]["audit_used"] is False)
    need(p["split"]["seed"] == 42 and p["split"]["internal_validation_fraction_groups"] == 0.1)
    return p


def import_core(path, expected):
    p = Path(path).resolve(); need(expected == CORE_SHA and record(p)["sha256"] == expected)
    spec = importlib.util.spec_from_file_location("colbert_train_prepare_core", p)
    need(spec is not None and spec.loader is not None)
    module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module
    spec.loader.exec_module(module); need(sha(p) == expected)
    need(all(callable(getattr(module, k, None)) for k in
             ("load_tokenizer", "tokenizer_provenance", "tokenize_queries", "tokenize_documents")))
    return module


def read_order(path):
    need(record(path)["size"] == ORDER_SIZE and sha(path) == ORDER_SHA)
    # Audit IDs/labels, if present, are never decoded.
    with np.load(path, allow_pickle=False) as z:
        order = {s: z[("products" if s == "catalog" else s) + "_ids"].copy() for s in FILES}
    for s, a in order.items():
        need(a.shape == (COUNTS[s],) and a.dtype.kind in "USiu")
        order[s] = a.astype(str); need(len(set(order[s].tolist())) == COUNTS[s])
    need(not (set(order["fit"]) & set(order["dev"])))
    return order


def internal_split(gold):
    need(isinstance(gold, np.ndarray) and gold.dtype == np.int32 and gold.ndim == 1 and len(gold) > 0)
    groups = np.unique(gold); need(len(groups) >= 2 and bool(((groups >= 0) & (groups < COUNTS["catalog"])).all()))
    chosen = np.random.default_rng(42).choice(groups, math.ceil(0.1 * len(groups)), replace=False)
    result = np.isin(gold, chosen).astype(np.uint8)
    need(bool((result == 0).any() and (result == 1).any()))
    return result


def split_proof(gold, validation):
    need(np.array_equal(validation, internal_split(gold)))
    train, val = np.unique(gold[validation == 0]), np.unique(gold[validation == 1])
    need(not bool(np.isin(train, val).any()))
    return {"seed": 42, "fraction": 0.1, "train_queries": int((validation == 0).sum()),
            "validation_queries": int((validation == 1).sum()), "train_products": len(train),
            "validation_products": len(val), "total_products": len(train) + len(val),
            "product_disjoint": True, "validation_products_sha256": array_sha(val.astype(np.int32)),
            "gold_catalog_index_sha256": array_sha(gold), "internal_validation_sha256": array_sha(validation)}


def select_inputs(catalog, train, test, order):
    need(type(catalog) is type(train) is type(test) is list)
    need(len(catalog) == COUNTS["catalog"] and len(train) == COUNTS["fit"] + 2 * COUNTS["dev"] and len(test) == COUNTS["test"])
    need(all(str(row["item_id"]) == str(order["catalog"][n]) for n, row in enumerate(catalog)))
    products = {str(k): n for n, k in enumerate(order["catalog"])}
    wanted = set(order["fit"]) | set(order["dev"]); selected, seen = {}, set()
    for row in train:
        key = str(row["query_id"]); need(key not in seen); seen.add(key)
        if key in wanted: selected[key] = row
        # Excluded audit rows: inspect query identity only, never labels/reviews.
    need(set(selected) == wanted)
    need([str(row["query_id"]) for row in test] == order["test"].tolist())
    docs = [" ".join(str(row.get(k, "")) for k in FIELDS) for row in catalog]
    queries, labels = {}, {}
    for section in ("fit", "dev"):
        rows = [selected[str(key)] for key in order[section]]
        need(all(str(row["item_id"]) in products for row in rows))
        labels[section] = np.asarray([products[str(row["item_id"])] for row in rows], np.int32)
        queries[section] = [{"reviews": row["reviews"]} for row in rows]
    queries["test"] = [{"reviews": row["reviews"]} for row in test]
    need(not bool(np.isin(np.unique(labels["fit"]), np.unique(labels["dev"])).any()))
    return docs, queries, labels


def validate_tokens(a, section, count=None):
    count = COUNTS[section] if count is None else count
    need(type(a) is dict and section in FILES)
    keys = {"input_ids", "attention_mask", "document_mask"} if section == "catalog" else {"input_ids", "attention_mask", "view_valid"}
    if section in ("fit", "dev"): keys.add("gold_catalog_index")
    if section == "fit": keys.add("internal_validation")
    need(set(a) == keys)
    shape = (count, 180) if section == "catalog" else (count, 5, 128)
    ids, attention = a["input_ids"], a["attention_mask"]
    need(isinstance(ids, np.ndarray) and ids.dtype == np.int32 and ids.shape == shape)
    need(bool(((ids >= 0) & (ids < 30522)).all()))
    def binary(v, dims):
        need(isinstance(v, np.ndarray) and v.dtype == np.uint8 and v.shape == dims)
        need(bool(((v == 0) | (v == 1)).all()))
    binary(attention, shape)
    need(bool((ids[..., 0] == 101).all() and (ids[..., 1] == (2 if section == "catalog" else 1)).all()))
    need(bool((attention[..., :2] == 1).all()))
    flat_ids = ids.reshape(-1, shape[-1]); flat_attention = attention.reshape(-1, shape[-1])
    lengths = flat_attention.sum(1).astype(np.int64)
    need(bool((lengths >= 3).all() and (flat_attention[:, 1:] <= flat_attention[:, :-1]).all()))
    need(bool((flat_ids[np.arange(len(flat_ids)), lengths - 1] == 102).all()))
    if section == "catalog":
        binary(a["document_mask"], shape)
        need(bool((ids[attention == 0] == 0).all()))
        expected = ((ids != 0) & ~np.isin(ids, PUNCTUATION)).astype(np.uint8)
        need(np.array_equal(a["document_mask"], expected) and bool((a["document_mask"].sum(1) > 0).all()))
    else:
        binary(a["view_valid"], (count, 5)); need(bool((a["view_valid"].sum(1) > 0).all()))
        # Attended literal MASK tokens are valid. Only zero-attention positions
        # must be augmentation MASKs; never infer attention from token IDs.
        need(bool((ids != 0).all() and (ids[attention == 0] == 103).all()))
    if section in ("fit", "dev"):
        gold = a["gold_catalog_index"]
        need(isinstance(gold, np.ndarray) and gold.dtype == np.int32 and gold.shape == (count,))
        need(bool(((gold >= 0) & (gold < COUNTS["catalog"])).all()))
    if section == "fit":
        binary(a["internal_validation"], (count,))
        need(np.array_equal(a["internal_validation"], internal_split(a["gold_catalog_index"])))


def check_tokenizer(proof):
    need(type(proof) is dict and proof.get("model") == MODEL and proof.get("revision") == REVISION)
    need(proof.get("assets") == ASSETS and proof.get("pins") == PINS)
    need(proof.get("special_ids") == {"pad": 0, "unk": 100, "cls": 101, "sep": 102, "mask": 103, "query": 1, "document": 2})
    need(proof.get("punctuation_ids") == PUNCTUATION)
    p = proof.get("policy", {})
    need(p.get("query_length") == 128 and p.get("document_length") == 180 and p.get("views") == 5 and p.get("dimension") == 128)
    need(p.get("attend_to_mask_tokens") is False and p.get("query_mask_augmentation") is True)
    need(p.get("query_scoring_slots") == 128 and p.get("view_aggregation") == "mean_nonempty")
    need(p.get("token_aggregation") == "mean_fixed128_maxsim" and p.get("document_punctuation_mask") is True and p.get("old_score_inputs") is False)


def pack(core, tokenizer, docs, queries, labels):
    arrays = {"catalog": core.tokenize_documents(tokenizer, docs, max_length=180)}
    for section in ("fit", "dev", "test"):
        arrays[section] = core.tokenize_queries(tokenizer, queries[section], max_length=128)
        if section in labels: arrays[section]["gold_catalog_index"] = labels[section].copy()
        if section == "fit": arrays[section]["internal_validation"] = internal_split(labels[section])
    for section, a in arrays.items(): validate_tokens(a, section)
    return arrays


def save_arrays(root, arrays):
    for section, name in FILES.items():
        with (root / name).open("xb") as f:
            np.savez_compressed(f, **arrays[section]); f.flush(); os.fsync(f.fileno())


def prepare(args):
    need(not Path(args.output).exists(), 4)
    plan = check_plan(args.plan_json, args.plan_sha)
    source, core_record, order_record = record(__file__), record(args.core), record(args.order_npz)
    need(core_record["sha256"] == args.expected_core_sha == CORE_SHA)
    inputs = {name: record(Path(args.data_dir) / name) for name in ("catalog.json", "train_gold.json", "test_queries.json")}
    order = read_order(args.order_npz)
    docs, queries, labels = select_inputs(*(read_json(Path(args.data_dir) / name) for name in inputs), order)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        core = import_core(args.core, args.expected_core_sha)
        tokenizer_proof = core.tokenizer_provenance(args.tokenizer_dir); check_tokenizer(tokenizer_proof)
        tokenizer = core.load_tokenizer(args.tokenizer_dir)
        arrays = pack(core, tokenizer, docs, queries, labels)
        need(core.tokenizer_provenance(args.tokenizer_dir) == tokenizer_proof)
    del docs, queries, labels, tokenizer
    alignment = {s + "_order_sha256": fingerprint(order[s].tolist()) for s in FILES}
    del order
    for name, rec in inputs.items(): check_record(Path(args.data_dir) / name, rec)
    check_record(args.order_npz, order_record); check_record(args.core, core_record)
    need(sha(args.plan_json) == args.plan_sha and record(__file__) == source)
    root = Path(args.output); root.mkdir(parents=True, exist_ok=False); save_arrays(root, arrays)
    m = {"version": 1, "kind": "colbert_one_epoch_prepared_v1", "audit_used": False,
         "old_score_inputs": False, "test_labels": False, "quality_evaluated": False,
         "counts": COUNTS.copy(), "packing": PACKING.copy(), "model": plan["model"],
         "source": source, "core": core_record, "plan": record(args.plan_json), "order": order_record,
         "inputs": inputs, "tokenizer": tokenizer_proof, "alignment": alignment,
         "split": split_proof(arrays["fit"]["gold_catalog_index"], arrays["fit"]["internal_validation"]),
         "original_split": {"fit_dev_product_disjoint": True,
                            "fit_gold_sha256": array_sha(arrays["fit"]["gold_catalog_index"]),
                            "dev_gold_sha256": array_sha(arrays["dev"]["gold_catalog_index"])},
         "files": {name: record(root / name) for name in FILES.values()}}
    m["fingerprint"] = fingerprint(m); write_json(root / MANIFEST, m)
    del arrays
    loaded = load_prepared(root, sha(root / MANIFEST), args.expected_core_sha, args.plan_sha, sections=tuple(FILES))
    need(not bool(np.isin(np.unique(loaded["fit"]["gold_catalog_index"]), np.unique(loaded["dev"]["gold_catalog_index"])).any()))
    return {"prepared": 1, "documents": COUNTS["catalog"], "fit_queries": COUNTS["fit"], "dev_queries": COUNTS["dev"],
            "test_queries": COUNTS["test"], "internal_train_queries": m["split"]["train_queries"],
            "internal_validation_queries": m["split"]["validation_queries"], "audit_used": 0, "quality_evaluated": 0}


def load_prepared(input_dir, expected_manifest_sha, expected_core_sha, expected_plan_sha, sections=("catalog", "fit")):
    """Portable nested loader. Original provenance paths are never dereferenced.

    All four byte hashes are checked. Only explicitly requested NPZ files are
    decoded. Default loading therefore never opens DEV or TEST token/label arrays.
    """
    root = Path(input_dir); need(root.is_dir() and not root.is_symlink())
    need(type(sections) in (tuple, list) and len(sections) > 0 and len(set(sections)) == len(sections))
    need(all(type(s) is str and s in FILES for s in sections))
    need(valid_sha(expected_manifest_sha) and sha(root / MANIFEST) == expected_manifest_sha)
    m = read_json(root / MANIFEST); body = {k: v for k, v in m.items() if k != "fingerprint"}
    need(m["fingerprint"] == fingerprint(body))
    need(m["version"] == 1 and m["kind"] == "colbert_one_epoch_prepared_v1")
    need(all(m[k] is False for k in ("audit_used", "old_score_inputs", "test_labels", "quality_evaluated")))
    need(m["counts"] == COUNTS and m["packing"] == PACKING and m["model"] == {"id": MODEL, "revision": REVISION})
    need(expected_core_sha == CORE_SHA and expected_plan_sha == PLAN_SHA)
    need(m["source"]["sha256"] == sha(__file__) and m["core"]["sha256"] == expected_core_sha and m["plan"]["sha256"] == expected_plan_sha)
    need(m["order"]["sha256"] == ORDER_SHA and m["order"]["size"] == ORDER_SIZE)
    need(set(m["inputs"]) == {"catalog.json", "train_gold.json", "test_queries.json"})
    for rec in [m[k] for k in ("source", "core", "plan", "order")] + list(m["inputs"].values()): check_evidence(rec)
    need(all(m["inputs"][name]["name"] == name for name in m["inputs"]))
    check_tokenizer(m["tokenizer"])
    need(set(m["alignment"]) == {s + "_order_sha256" for s in FILES} and all(valid_sha(v) for v in m["alignment"].values()))
    need(set(m["files"]) == set(FILES.values()))
    need({p.name for p in root.iterdir()} == {MANIFEST, *FILES.values()})
    for name in FILES.values(): check_record(root / name, m["files"][name])
    original = m["original_split"]
    need(set(original) == {"fit_dev_product_disjoint", "fit_gold_sha256", "dev_gold_sha256"}
         and original["fit_dev_product_disjoint"] is True)
    need(valid_sha(original["fit_gold_sha256"]) and valid_sha(original["dev_gold_sha256"]))
    sp = m["split"]
    need(set(sp) == {"seed", "fraction", "train_queries", "validation_queries", "train_products", "validation_products", "total_products", "product_disjoint",
                     "validation_products_sha256", "gold_catalog_index_sha256", "internal_validation_sha256"})
    need(sp["seed"] == 42 and sp["fraction"] == 0.1 and sp["product_disjoint"] is True)
    need(all(type(sp[k]) is int and sp[k] > 0 for k in ("train_queries", "validation_queries", "train_products", "validation_products", "total_products")))
    need(sp["train_queries"] + sp["validation_queries"] == COUNTS["fit"])
    need(sp["train_products"] + sp["validation_products"] == sp["total_products"] <= COUNTS["fit"])
    need(sp["validation_products"] == math.ceil(sp["total_products"] * 0.1))
    need(all(valid_sha(sp[k]) for k in ("validation_products_sha256", "gold_catalog_index_sha256", "internal_validation_sha256")))
    result = {"manifest": m}
    for section in sections:
        with np.load(root / FILES[section], allow_pickle=False) as z:
            need(len(z.files) == len(set(z.files)))
            a = {key: z[key].copy() for key in z.files}
        validate_tokens(a, section)
        if section == "fit":
            need(split_proof(a["gold_catalog_index"], a["internal_validation"]) == sp)
            need(array_sha(a["gold_catalog_index"]) == original["fit_gold_sha256"])
        if section == "dev": need(array_sha(a["gold_catalog_index"]) == original["dev_gold_sha256"])
        result[section] = a
    if "fit" in result and "dev" in result:
        need(not bool(np.isin(np.unique(result["fit"]["gold_catalog_index"]), np.unique(result["dev"]["gold_catalog_index"])).any()))
    return result


def self_test():
    """Synthetic records only; no core import, actual data/assets, network or GPU."""
    from unittest.mock import patch
    checks = 0
    def check(value):
        nonlocal checks
        need(value); checks += 1
    def rejects(fn):
        try: fn()
        except Exception: check(True)
        else: need(False)
    def fake_docs(n):
        ids = np.zeros((n, 180), np.int32); ids[:, :5] = [101, 2, 200, 999, 102]
        attention = (ids != 0).astype(np.uint8); mask = attention.copy(); mask[:, 3] = 0
        return dict(input_ids=ids, attention_mask=attention, document_mask=mask)
    def fake_queries(n):
        ids = np.full((n, 5, 128), 103, np.int32); ids[:, :, :4] = [101, 1, 200, 102]
        attention = np.zeros_like(ids, np.uint8); attention[:, :, :4] = 1
        valid = np.ones((n, 5), np.uint8); valid[:, -1] = 0
        return dict(input_ids=ids, attention_mask=attention, view_valid=valid)
    for section in FILES:
        a = fake_docs(12) if section == "catalog" else fake_queries(12)
        if section in ("fit", "dev"): a["gold_catalog_index"] = np.arange(12, dtype=np.int32)
        if section == "fit": a["internal_validation"] = internal_split(a["gold_catalog_index"])
        validate_tokens(a, section, 12); check(True)
        for key in a:
            bad = {k: v.copy() for k, v in a.items()}; bad[key] = bad[key].astype(np.float32)
            rejects(lambda bad=bad, section=section: validate_tokens(bad, section, 12))
            bad = dict(a); del bad[key]
            rejects(lambda bad=bad, section=section: validate_tokens(bad, section, 12))
            bad = {k: v.copy() for k, v in a.items()}; bad[key] = bad[key][:-1]
            rejects(lambda bad=bad, section=section: validate_tokens(bad, section, 12))
        bad = {k: v.copy() for k, v in a.items()}; bad["attention_mask"].fill(1)
        rejects(lambda bad=bad, section=section: validate_tokens(bad, section, 12))
        bad = {k: v.copy() for k, v in a.items()}; bad["attention_mask"].flat[0] = 2
        rejects(lambda bad=bad, section=section: validate_tokens(bad, section, 12))
        bad = {k: v.copy() for k, v in a.items()}; bad["input_ids"][..., 0] = 102
        rejects(lambda bad=bad, section=section: validate_tokens(bad, section, 12))
        bad = {k: v.copy() for k, v in a.items()}; bad["input_ids"].flat[-1] = 30522
        rejects(lambda bad=bad, section=section: validate_tokens(bad, section, 12))
        if section != "catalog":
            literal = {k: v.copy() for k, v in a.items()}; literal["input_ids"][:, :, 2] = 103
            validate_tokens(literal, section, 12); check(True)
            bad = {k: v.copy() for k, v in a.items()}; bad["view_valid"].fill(0)
            rejects(lambda bad=bad, section=section: validate_tokens(bad, section, 12))
            bad = {k: v.copy() for k, v in a.items()}; bad["input_ids"][0, 0, -1] = 200
            rejects(lambda bad=bad, section=section: validate_tokens(bad, section, 12))
        if section == "catalog":
            bad = {k: v.copy() for k, v in a.items()}; bad["document_mask"][:, 3] = 1
            rejects(lambda: validate_tokens(bad, "catalog", 12))
        if section == "fit":
            bad = {k: v.copy() for k, v in a.items()}; bad["internal_validation"] = 1 - bad["internal_validation"]
            rejects(lambda: validate_tokens(bad, "fit", 12))
        if section == "dev":
            bad = {k: v.copy() for k, v in a.items()}; bad["gold_catalog_index"][0] = COUNTS["catalog"]
            rejects(lambda: validate_tokens(bad, "dev", 12))
    gold = np.asarray([4, 4, 8, 8, 9, 10, 20, 20, 30, 30, 31, 35], np.int32)
    split = internal_split(gold); proof = split_proof(gold, split)
    expected_groups = np.random.default_rng(42).choice(np.unique(gold), math.ceil(0.1 * len(np.unique(gold))), replace=False)
    check(np.array_equal(split, np.isin(gold, expected_groups).astype(np.uint8)))
    check(proof["product_disjoint"] and proof["validation_products"] == 1)
    check(np.array_equal(internal_split(gold[::-1]), split[::-1]))
    rejects(lambda: internal_split(np.ones(12, np.int32)))
    saved = {k: globals()[k] for k in ("COUNTS", "PLAN_SHA", "CORE_SHA", "ORDER_SHA", "ORDER_SIZE", "import_core")}
    try:
        globals()["COUNTS"] = {"catalog": 30, "fit": 12, "dev": 4, "test": 6, "views": 5}
        class Guard(dict):
            def __getitem__(self, key):
                need(key == "query_id"); return super().__getitem__(key)
        reviews = [{"text": "fabricated synthetic review"} for _ in range(5)]
        catalog = [{"item_id": str(i), "title": "synthetic"} for i in range(30)]
        train = [{"query_id": str(i), "item_id": str(i // 2), "reviews": reviews} for i in range(12)]
        train += [{"query_id": str(i), "item_id": str(i), "reviews": reviews} for i in range(12, 16)]
        train += [Guard(query_id=str(i)) for i in range(16, 20)]
        # TEST has its own ID namespace; overlap with FIT IDs is permitted.
        test = [{"query_id": str(i), "reviews": reviews} for i in range(6)]
        order = {"catalog": np.asarray([str(i) for i in range(30)]), "fit": np.asarray([str(i) for i in range(12)]),
                 "dev": np.asarray([str(i) for i in range(12, 16)]), "test": np.asarray([str(i) for i in range(6)])}
        check(bool(set(order["fit"]) & set(order["test"])))
        docs, queries, labels = select_inputs(catalog, train, test, order)
        check(len(docs) == 30 and len(queries["fit"]) == 12)
        rejects(lambda: select_inputs(catalog[::-1], train, test, order))
        rejects(lambda: select_inputs(catalog, train[:-1] + [train[0]], test, order))
        rejects(lambda: select_inputs(catalog, train, test[::-1], order))
        bad_train = [dict(x) for x in train]; bad_train[12]["item_id"] = "0"
        rejects(lambda: select_inputs(catalog, bad_train, test, order))
        policy = {"query_length": 128, "document_length": 180, "views": 5, "dimension": 128, "attend_to_mask_tokens": False,
                  "query_mask_augmentation": True, "query_scoring_slots": 128, "view_aggregation": "mean_nonempty",
                  "token_aggregation": "mean_fixed128_maxsim", "document_punctuation_mask": True, "old_score_inputs": False}
        tokenizer_proof = {"model": MODEL, "revision": REVISION, "assets": ASSETS.copy(), "pins": PINS.copy(), "policy": policy,
                           "special_ids": {"pad": 0, "unk": 100, "cls": 101, "sep": 102, "mask": 103, "query": 1, "document": 2},
                           "punctuation_ids": PUNCTUATION.copy()}
        class FakeCore:
            tokenize_documents = staticmethod(lambda t, x, max_length: fake_docs(len(x)))
            tokenize_queries = staticmethod(lambda t, x, max_length: fake_queries(len(x)))
            load_tokenizer = staticmethod(lambda p: None)
            tokenizer_provenance = staticmethod(lambda p: tokenizer_proof)
        arrays = pack(FakeCore, None, docs, queries, labels)
        check(arrays["fit"]["attention_mask"].sum() == 12 * 5 * 4)
        with tempfile.TemporaryDirectory(prefix="colbert_train_prepare_synthetic_") as td:
            base = Path(td); raw = base / "original"; raw.mkdir()
            for name, value in (("catalog.json", catalog), ("train_gold.json", [dict(x) for x in train]), ("test_queries.json", test)):
                write_json(raw / name, value)
            with (raw / "order.npz").open("xb") as f:
                np.savez(f, **{("products" if s == "catalog" else s) + "_ids": a for s, a in order.items()})
            with zipfile.ZipFile(raw / "order.npz", "a") as z:
                z.writestr("audit_ids.npy", b"invalid forbidden audit member")
                z.writestr("audit_labels.npy", b"invalid forbidden audit member")
            globals().update(ORDER_SHA=sha(raw / "order.npz"), ORDER_SIZE=(raw / "order.npz").stat().st_size)
            (raw / "core.py").write_bytes(b"# synthetic core never imported\n"); globals()["CORE_SHA"] = sha(raw / "core.py")
            p = {"version": 1, "experiment": "independent_colbert_one_epoch_v1", "core_sha256": CORE_SHA, "packing": PACKING,
                 "model": {"id": MODEL, "revision": REVISION}, "input": {**{s: COUNTS[s] for s in FILES}, "order_sha256": ORDER_SHA, "audit_used": False},
                 "split": {"seed": 42, "internal_validation_fraction_groups": 0.1}}
            write_json(raw / "plan.json", p); globals()["PLAN_SHA"] = sha(raw / "plan.json")
            globals()["import_core"] = lambda p, s: FakeCore
            args = argparse.Namespace(output=base / "prepared", data_dir=raw, order_npz=raw / "order.npz", core=raw / "core.py",
                                      expected_core_sha=CORE_SHA, plan_json=raw / "plan.json", plan_sha=PLAN_SHA, tokenizer_dir=raw / "no_assets")
            result = prepare(args); check(result["prepared"] == 1 and result["audit_used"] == 0)
            rejects(lambda: prepare(args))
            digest = sha(args.output / MANIFEST)
            original_load = np.load; opened = []
            def tracked(path, **kwargs):
                opened.append(Path(path).name); return original_load(path, **kwargs)
            with patch.object(np, "load", side_effect=tracked):
                loaded = load_prepared(args.output, digest, CORE_SHA, PLAN_SHA)
            check(opened == [FILES["catalog"], FILES["fit"]] and set(loaded) == {"manifest", "catalog", "fit"})
            opened.clear()
            with patch.object(np, "load", side_effect=tracked):
                dev_only = load_prepared(args.output, digest, CORE_SHA, PLAN_SHA, sections=("dev",))
            check(opened == [FILES["dev"]] and set(dev_only) == {"manifest", "dev"})
            check(np.array_equal(loaded["fit"]["attention_mask"], arrays["fit"]["attention_mask"]))
            check(bool((loaded["catalog"]["attention_mask"][:, 3] == 1).all() and (loaded["catalog"]["document_mask"][:, 3] == 0).all()))
            moved = base / "relocated"; args.output.rename(moved); raw.rename(base / "unavailable")
            loaded = load_prepared(moved, digest, CORE_SHA, PLAN_SHA); check(loaded["catalog"]["input_ids"].shape == (30, 180))
            for bad in ("0" * 64, "bad"):
                rejects(lambda bad=bad: load_prepared(moved, bad, CORE_SHA, PLAN_SHA))
            rejects(lambda: load_prepared(moved, digest, "0" * 64, PLAN_SHA))
            rejects(lambda: load_prepared(moved, digest, CORE_SHA, "0" * 64))
            rejects(lambda: load_prepared(moved, digest, CORE_SHA, PLAN_SHA, ("fit", "fit")))
            rejects(lambda: load_prepared(moved, digest, CORE_SHA, PLAN_SHA, ("audit",)))
            manifest_path = moved / MANIFEST; original = read_json(manifest_path)
            def reseal(m):
                m["fingerprint"] = fingerprint({k: v for k, v in m.items() if k != "fingerprint"})
                manifest_path.write_bytes(canonical(m)); return sha(manifest_path)
            for key in ("audit_used", "old_score_inputs", "test_labels", "quality_evaluated"):
                m = json.loads(json.dumps(original)); m[key] = True; changed = reseal(m)
                rejects(lambda changed=changed: load_prepared(moved, changed, CORE_SHA, PLAN_SHA))
            for key, value in (("kind", "wrong"), ("counts", {**COUNTS, "fit": 13}),
                               ("order", {**original["order"], "sha256": "0" * 64}),
                               ("packing", {**PACKING, "native_mask_attention": True})):
                m = json.loads(json.dumps(original)); m[key] = value; changed = reseal(m)
                rejects(lambda changed=changed: load_prepared(moved, changed, CORE_SHA, PLAN_SHA))
            for key, value in (("seed", 43), ("product_disjoint", False), ("validation_queries", 0)):
                m = json.loads(json.dumps(original)); m["split"][key] = value; changed = reseal(m)
                rejects(lambda changed=changed: load_prepared(moved, changed, CORE_SHA, PLAN_SHA))
            m = json.loads(json.dumps(original)); m["tokenizer"]["policy"]["attend_to_mask_tokens"] = True; changed = reseal(m)
            rejects(lambda: load_prepared(moved, changed, CORE_SHA, PLAN_SHA))
            manifest_path.write_bytes(canonical(original))
            # Re-sealing native attention and file hashes is insufficient:
            # semantic validation still rejects attended augmentation padding.
            wrong = {k: v.copy() for k, v in arrays["fit"].items()}; wrong["attention_mask"].fill(1)
            with (moved / FILES["fit"]).open("wb") as f: np.savez_compressed(f, **wrong)
            m = json.loads(json.dumps(original)); m["files"][FILES["fit"]] = record(moved / FILES["fit"]); changed = reseal(m)
            rejects(lambda: load_prepared(moved, changed, CORE_SHA, PLAN_SHA))
            with (moved / FILES["fit"]).open("wb") as f: np.savez_compressed(f, **arrays["fit"])
            m = json.loads(json.dumps(original)); m["files"][FILES["fit"]] = record(moved / FILES["fit"]); reseal(m)
            # A changed unopened DEV file is rejected by its byte hash, without
            # decoding that DEV file. This proves hashing != opening arrays.
            with (moved / FILES["dev"]).open("ab") as f: f.write(b"changed")
            with patch.object(np, "load", side_effect=tracked):
                opened.clear(); rejects(lambda: load_prepared(moved, sha(manifest_path), CORE_SHA, PLAN_SHA))
            check(not opened)
    finally:
        globals().update(saved)
    check(fingerprint({"a": 1, "b": 2}) == fingerprint({"b": 2, "a": 1}))
    return {"self_test_passed": 1, "checks": checks, "actual_data_used": 0, "network_used": 0, "gpu_used": 0}


class Parser(argparse.ArgumentParser):
    def error(self, message): raise Error(2)


def main(argv=None):
    try:
        p = Parser(description=__doc__); sub = p.add_subparsers(dest="command", required=True, parser_class=Parser)
        sub.add_parser("self-test"); q = sub.add_parser("prepare")
        for name in ("data-dir", "order-npz", "tokenizer-dir", "core", "expected-core-sha", "plan-json", "plan-sha", "output"):
            q.add_argument("--" + name, required=True)
        args = p.parse_args(argv)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            result = self_test() if args.command == "self-test" else prepare(args)
        print(json.dumps(result, sort_keys=True, allow_nan=False)); return 0
    except SystemExit as e:
        if e.code == 0: return 0
        print(json.dumps({"error_code": 2, "error_type": "SystemExit"})); return 2
    except BaseException as e:
        code = getattr(e, "code", 7); code = code if type(code) is int and 0 < code < 256 else 7
        print(json.dumps({"error_code": code, "error_type": type(e).__name__})); return code


if __name__ == "__main__": sys.exit(main())
