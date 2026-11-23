"""Private CPU preparation for the declared FIT-only ColBERT COST probe.

Root only, after declaration/review:
  python -B prepare_colbert_probe.py prepare --data-dir RELEASE --order-npz ORDER \
    --tokenizer-dir PUBLIC_ASSETS --core gpu_colbert_core.py --expected-core-sha SHA \
    --plan-json GPU_COLBERT_PROBE_PLAN.json --plan-sha SHA --output NEW_DIRECTORY
  python -B prepare_colbert_probe.py self-test

No models, labels, DEV/TEST/audit, network or GPU. Never prints text/IDs/tokens.
load_prepared is the portable GPU-side loader: it opens only the three prepared files.
"""
from __future__ import annotations
import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import zipfile
import numpy as np

sys.dont_write_bytecode = True
ORDER_SHA = "ea184bafcecd6e712cf7df1adeafdd455c72724793ffe703d5157e069f2061a4"
ORDER_SIZE = 2261042
PLAN_SHA = "fa7dac8fd8c1d271f99206d7774ad9722a4247cbe073ddaaab2664ba10af733a"
MODEL = "colbert-ir/colbertv2.0"
REVISION = "c1e84128e85ef755c096a95bdb06b47793b13acf"
WEIGHTS_SHA = "3f58890b1dfdfec066ef12ba431fa9d56992da9e30a53489242c4156e37e9017"
FIELDS = ("title", "store", "features", "description")
CATALOG, FIT, DOC_SAMPLE, FIT_SAMPLE = 50000, 16000, 2048, 32
DOC_FILE, FIT_FILE, MANIFEST = "tokens_catalog_sample.npz", "tokens_fit_sample.npz", "probe_prepared.json"
FLAGS = {"labels_used": False, "dev_used": False, "test_used": False, "audit_used": False}
ARRAY_KEYS = {"product_ids", "product_attention_mask", "product_mask", "fit_ids", "fit_attention_mask", "fit_view_valid"}


class Error(Exception):
    """Deliberately carries no private text/path/exception representation."""
    def __init__(self, code=7): self.code = code


def need(ok, code=7):
    if not ok: raise Error(code)


def valid_sha(s): return type(s) is str and len(s) == 64 and all(c in "0123456789abcdef" for c in s)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""): h.update(b)
    return h.hexdigest()


def canonical(value): return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
def fingerprint(value): return hashlib.sha256(canonical(value)).hexdigest()


def record(path):
    p = Path(path); need(p.is_file() and not p.is_symlink())
    return {"name": p.name, "size": p.stat().st_size, "sha256": sha(p)}


def check_record(path, rec):
    check_evidence_record(rec)
    need(Path(path).name == rec["name"])
    need(record(path) == rec)


def check_evidence_record(rec):
    need(type(rec) is dict and set(rec) == {"name", "size", "sha256"})
    need(type(rec["name"]) is str and bool(rec["name"]) and "/" not in rec["name"] and "\\" not in rec["name"])
    need(type(rec["size"]) is int and rec["size"] >= 0 and valid_sha(rec["sha256"]))


def read_json(path):
    with Path(path).open("r", encoding="utf-8-sig") as f: return json.load(f)


def write_json(path, value):
    with Path(path).open("xb") as f: f.write(canonical(value) + b"\n"); f.flush(); os.fsync(f.fileno())


def check_plan(path, expected):
    need(expected == PLAN_SHA and sha(path) == expected, 7)
    p = read_json(path); i, e, m = p["input"], p["encoding"], p["model"]
    need(m["id"] == MODEL and m["revision"] == REVISION and m["weights_sha256"] == WEIGHTS_SHA)
    need(m["weights_size"] == 438349816 and m["weights_file"] == "model.safetensors")
    need((i["catalog_size"], i["fit_population"], i["catalog_profile_sample"], i["fit_profile_queries"], i["sample_seed"]) == (CATALOG, FIT, DOC_SAMPLE, FIT_SAMPLE, 42))
    need(i["order_npz_sha256"] == ORDER_SHA and i["order_npz_size"] == ORDER_SIZE)
    need(all(i[k] is False for k in FLAGS) and i["reviews_per_query"] == 5)
    need((e["query_maxlen"], e["document_maxlen"]) == (128, 180))
    return p


def import_core(path, expected):
    p = Path(path).resolve(); need(valid_sha(expected) and record(p)["sha256"] == expected)
    spec = importlib.util.spec_from_file_location("colbert_prepare_core", p)
    module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module
    spec.loader.exec_module(module); need(sha(p) == expected)
    need(all(callable(getattr(module, k, None)) for k in ("load_tokenizer", "tokenizer_provenance", "tokenize_queries", "tokenize_documents")))
    return module


def read_order(path):
    need(record(path)["size"] == ORDER_SIZE and sha(path) == ORDER_SHA)
    # Deliberately never indexes dev/test/audit/labels members, even if present.
    with np.load(path, allow_pickle=False) as z:
        products, fit = z["products_ids"].copy(), z["fit_ids"].copy()
    need(products.shape == (CATALOG,) and fit.shape == (FIT,))
    need(products.dtype.kind in "USiu" and fit.dtype.kind in "USiu")
    products, fit = products.astype(str), fit.astype(str)
    need(len(set(products.tolist())) == CATALOG and len(set(fit.tolist())) == FIT)
    return products, fit


def sample_positions(population, sample):
    # Each call resets independently; preserve choice order (no sort/shuffle).
    return np.random.default_rng(42).choice(population, sample, replace=False)


def select_inputs(catalog, train, products, fit, doc_count=None, fit_count=None):
    doc_count = DOC_SAMPLE if doc_count is None else doc_count
    fit_count = FIT_SAMPLE if fit_count is None else fit_count
    need(type(catalog) is list and type(train) is list and len(catalog) == len(products))
    need(all(str(row["item_id"]) == str(products[n]) for n, row in enumerate(catalog)))
    dp, qp = sample_positions(len(products), doc_count), sample_positions(len(fit), fit_count)
    wanted = [str(fit[n]) for n in qp]; wanted_set = set(wanted)
    selected, seen = {}, set()
    for row in train:
        key = str(row["query_id"]); need(key not in seen); seen.add(key)
        if key in wanted_set:
            reviews = row["reviews"]  # No label/item_id access, including selected FIT records.
            need(type(reviews) is list and len(reviews) == 5)
            selected[key] = {"reviews": reviews}
    need(set(selected) == wanted_set and set(map(str, fit)).issubset(seen))
    documents = [" ".join(str(catalog[n].get(k, "")) for k in FIELDS) for n in dp]
    return documents, [selected[k] for k in wanted], dp, qp


def validate_arrays(a, docs=None, queries=None):
    docs = DOC_SAMPLE if docs is None else docs
    queries = FIT_SAMPLE if queries is None else queries
    need(type(a) is dict and set(a) == ARRAY_KEYS)
    for key, shape in (("product_ids", (docs, 180)), ("fit_ids", (queries, 5, 128))):
        v = a[key]; need(isinstance(v, np.ndarray) and v.dtype == np.int32 and v.shape == shape)
        need(bool(((v >= 0) & (v < 30522)).all()))
    for key, shape in (("product_attention_mask", (docs, 180)), ("product_mask", (docs, 180)),
                       ("fit_attention_mask", (queries, 5, 128)), ("fit_view_valid", (queries, 5))):
        v = a[key]; need(isinstance(v, np.ndarray) and v.dtype == np.uint8 and v.shape == shape)
        need(bool(((v == 0) | (v == 1)).all()))
    d, q, da, qa, dm, valid = (a[k] for k in ("product_ids", "fit_ids", "product_attention_mask", "fit_attention_mask", "product_mask", "fit_view_valid"))
    need(bool((d[:, 0] == 101).all() and (d[:, 1] == 2).all() and (q[:, :, 0] == 101).all() and (q[:, :, 1] == 1).all()))
    need(bool((da[:, :2] == 1).all() and (qa[:, :, :2] == 1).all()))
    need(bool((valid.sum(1) > 0).all() and (dm.sum(1) > 0).all()))
    need(bool((dm <= da).all()))
    # Native MASK augmentation does NOT attend padding, but remains in query scoring.
    need(bool((q[qa == 0] == 103).all() and (q != 0).all()))
    need(bool((d[da == 0] == 0).all()))
    punctuation = np.r_[np.arange(999, 1014), np.arange(1024, 1037), np.arange(1063, 1067)]
    need(bool((dm == ((d != 0) & ~np.isin(d, punctuation)).astype(np.uint8)).all()))
    need(bool((da.sum(1) >= 3).all() and (qa.sum(2) >= 3).all()))
    for ids, attention in ((d, da), (q.reshape(-1, 128), qa.reshape(-1, 128))):
        lengths = attention.sum(1).astype(np.int64)
        need(bool((attention[:, 1:] <= attention[:, :-1]).all()))
        need(bool((ids[np.arange(len(ids)), lengths - 1] == 102).all()))


def pack(core, tokenizer, docs, queries):
    d = core.tokenize_documents(tokenizer, docs, max_length=180)
    q = core.tokenize_queries(tokenizer, queries, max_length=128)
    need(set(d) == {"input_ids", "attention_mask", "document_mask"} and set(q) == {"input_ids", "attention_mask", "view_valid"})
    a = {"product_ids": d["input_ids"], "product_attention_mask": d["attention_mask"], "product_mask": d["document_mask"],
         "fit_ids": q["input_ids"], "fit_attention_mask": q["attention_mask"], "fit_view_valid": q["view_valid"]}
    validate_arrays(a, len(docs), len(queries)); return a


def check_tokenizer_proof(proof):
    need(type(proof) is dict and proof.get("model") == MODEL and proof.get("revision") == REVISION)
    names = {"config.json", "artifact.metadata", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt"}
    need(type(proof.get("assets")) is dict and set(proof["assets"]) == names)
    for r in proof["assets"].values():
        need(set(r) == {"size", "sha256"} and type(r["size"]) is int and r["size"] > 0 and valid_sha(r["sha256"]))
    need(proof.get("special_ids") == {"pad": 0, "unk": 100, "cls": 101, "sep": 102, "mask": 103, "query": 1, "document": 2})
    need(proof.get("punctuation_ids") == list(range(999, 1014)) + list(range(1024, 1037)) + list(range(1063, 1067)))
    need(proof.get("policy", {}).get("attend_to_mask_tokens") is False)


def save_arrays(root, a):
    with (root / DOC_FILE).open("xb") as f:
        np.savez_compressed(f, input_ids=a["product_ids"], attention_mask=a["product_attention_mask"], document_mask=a["product_mask"])
    with (root / FIT_FILE).open("xb") as f:
        np.savez_compressed(f, input_ids=a["fit_ids"], attention_mask=a["fit_attention_mask"], view_valid=a["fit_view_valid"])


def prepare(args):
    need(not Path(args.output).exists(), 4)
    plan = check_plan(args.plan_json, args.plan_sha)
    source = record(__file__); core_record = record(args.core)
    need(core_record["sha256"] == args.expected_core_sha)
    inputs = {n: record(Path(args.data_dir) / n) for n in ("catalog.json", "train_gold.json")}
    order = record(args.order_npz); products, fit = read_order(args.order_npz)
    catalog = read_json(Path(args.data_dir) / "catalog.json")
    train = read_json(Path(args.data_dir) / "train_gold.json")
    docs, queries, dp, qp = select_inputs(catalog, train, products, fit)
    del catalog, train, products, fit
    # Core owns exact asset verification and native packing. All optional library chatter is muted.
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        core = import_core(args.core, args.expected_core_sha)
        tokenizer_proof = core.tokenizer_provenance(args.tokenizer_dir)
        check_tokenizer_proof(tokenizer_proof)
        tokenizer = core.load_tokenizer(args.tokenizer_dir)
        arrays = pack(core, tokenizer, docs, queries)
        need(core.tokenizer_provenance(args.tokenizer_dir) == tokenizer_proof)
    del docs, queries, tokenizer
    for n, r in inputs.items(): check_record(Path(args.data_dir) / n, r)
    check_record(args.order_npz, order); check_record(args.core, core_record)
    need(sha(args.plan_json) == args.plan_sha and record(__file__) == source)
    root = Path(args.output); root.mkdir(parents=True, exist_ok=False)
    save_arrays(root, arrays)
    m = {"version": 1, "kind": "colbert_fit_only_cost_probe", **FLAGS,
         "counts": {"catalog": CATALOG, "fit_population": FIT, "catalog_sample": DOC_SAMPLE, "fit_sample": FIT_SAMPLE, "views": 5},
         "packing": {"query_maxlen": 128, "document_maxlen": 180, "native_head": True, "query_mask_attention": False},
         "source": source, "core": core_record, "plan": record(args.plan_json),
         "model": {k: plan["model"][k] for k in ("id", "revision", "weights_file", "weights_size", "weights_sha256")},
         "tokenizer": tokenizer_proof, "inputs": inputs, "order": order,
         "sampling": {"seed": 42, "independent_rng_reset": True, "choice_order_preserved": True,
                      "catalog_positions_sha256": hashlib.sha256(np.asarray(dp, dtype="<i8").tobytes()).hexdigest(),
                      "fit_positions_sha256": hashlib.sha256(np.asarray(qp, dtype="<i8").tobytes()).hexdigest()},
         "files": {n: record(root / n) for n in (DOC_FILE, FIT_FILE)}}
    m["fingerprint"] = fingerprint(m); write_json(root / MANIFEST, m)
    load_prepared(root, sha(root / MANIFEST), args.expected_core_sha, args.plan_sha)
    return {"prepared": 1, "documents": DOC_SAMPLE, "queries": FIT_SAMPLE, "views": 5, "labels_used": 0, "dev_used": 0, "test_used": 0, "audit_used": 0}


def load_prepared(input_dir, expected_manifest_sha, expected_core_sha=None, expected_plan_sha=None):
    """ABI: {manifest, catalog, fit}; evidence paths NEVER dereferenced.

    catalog: input_ids/attention_mask/document_mask [2048,180].
    fit: input_ids/attention_mask [32,5,128], view_valid [32,5].
    Native attention and document scoring mask are DISTINCT, preserved byte-for-byte.
    """
    root = Path(input_dir); path = root / MANIFEST
    need(valid_sha(expected_manifest_sha) and sha(path) == expected_manifest_sha)
    m = read_json(path); body = {k: v for k, v in m.items() if k != "fingerprint"}
    need(m["fingerprint"] == fingerprint(body) and m["version"] == 1 and m["kind"] == "colbert_fit_only_cost_probe")
    need(all(m[k] is False for k in FLAGS))
    need(m["counts"] == {"catalog": CATALOG, "fit_population": FIT, "catalog_sample": DOC_SAMPLE, "fit_sample": FIT_SAMPLE, "views": 5})
    need(m["packing"] == {"query_maxlen": 128, "document_maxlen": 180, "native_head": True, "query_mask_attention": False})
    need(m["source"]["sha256"] == sha(__file__) and m["plan"]["sha256"] == PLAN_SHA)
    need(valid_sha(m["core"]["sha256"]) and m["order"]["sha256"] == ORDER_SHA and m["order"]["size"] == ORDER_SIZE)
    need(m["model"] == {"id": MODEL, "revision": REVISION, "weights_file": "model.safetensors", "weights_size": 438349816, "weights_sha256": WEIGHTS_SHA})
    check_tokenizer_proof(m["tokenizer"])
    if expected_core_sha is not None: need(valid_sha(expected_core_sha) and m["core"]["sha256"] == expected_core_sha)
    if expected_plan_sha is not None: need(expected_plan_sha == PLAN_SHA and m["plan"]["sha256"] == expected_plan_sha)
    need(set(m["inputs"]) == {"catalog.json", "train_gold.json"} and set(m["files"]) == {DOC_FILE, FIT_FILE})
    for rec in [m[k] for k in ("source", "core", "plan", "order")] + list(m["inputs"].values()):
        check_evidence_record(rec)  # Metadata only; original source paths are deliberately unavailable on GPU.
    need(m["sampling"] == {"seed": 42, "independent_rng_reset": True, "choice_order_preserved": True,
        "catalog_positions_sha256": hashlib.sha256(sample_positions(CATALOG, DOC_SAMPLE).astype("<i8").tobytes()).hexdigest(),
        "fit_positions_sha256": hashlib.sha256(sample_positions(FIT, FIT_SAMPLE).astype("<i8").tobytes()).hexdigest()})
    result = {}
    for name, mapping in ((DOC_FILE, {"input_ids": "product_ids", "attention_mask": "product_attention_mask", "document_mask": "product_mask"}),
                          (FIT_FILE, {"input_ids": "fit_ids", "attention_mask": "fit_attention_mask", "view_valid": "fit_view_valid"})):
        p = root / name; check_record(p, m["files"][name])
        with zipfile.ZipFile(p) as z:
            need(set(z.namelist()) == {k + ".npy" for k in mapping} and len(z.namelist()) == len(mapping))
            need(all(v.file_size <= 16 << 20 for v in z.infolist()))
        with np.load(p, allow_pickle=False) as z:
            for src, dst in mapping.items(): result[dst] = z[src].copy()
        check_record(p, m["files"][name])
    validate_arrays(result)
    need(sha(path) == expected_manifest_sha)
    return {"manifest": m,
            "catalog": {"input_ids": result["product_ids"], "attention_mask": result["product_attention_mask"], "document_mask": result["product_mask"]},
            "fit": {"input_ids": result["fit_ids"], "attention_mask": result["fit_attention_mask"], "view_valid": result["fit_view_valid"]}}


def self_test():
    passed = 0
    def check(ok):
        nonlocal passed
        assert ok; passed += 1
    def rejects(fn):
        try: fn()
        except (Error, KeyError, ValueError): check(True)
        else: check(False)
    class Guard(dict):
        def __getitem__(self, k):
            if k not in {"query_id", "reviews"}: raise AssertionError("forbidden field")
            if k == "reviews" and not self.allowed: raise AssertionError("excluded reviews")
            return super().__getitem__(k)
    products = np.array([str(n) for n in range(20)])
    fit = np.array([str(n) for n in range(12)])
    wanted = set(fit[sample_positions(12, 4)])
    train = []
    for n in range(16):
        r = Guard(query_id=str(n), reviews=[{"text": "synthetic"}] * 5); r.allowed = str(n) in wanted; train.append(r)
    catalog = [{"item_id": str(n), "title": "a", "store": None, "features": ["b"], "description": "c"} for n in range(20)]
    docs, queries, dp, qp = select_inputs(catalog, train, products, fit, 8, 4)
    check(docs == ["a None ['b'] c"] * 8); check(len(queries) == 4)
    check(np.array_equal(dp, np.random.default_rng(42).choice(20, 8, replace=False)))
    check(np.array_equal(qp, np.random.default_rng(42).choice(12, 4, replace=False)))
    check(not np.array_equal(dp, np.sort(dp)))
    rejects(lambda: select_inputs(catalog[::-1], train, products, fit, 8, 4))
    rejects(lambda: select_inputs(catalog, train + [train[0]], products, fit, 8, 4))
    rejects(lambda: select_inputs(catalog, train[:1], products, fit, 8, 4))
    class FakeCore:
        @staticmethod
        def tokenize_documents(t, records, max_length):
            assert all(type(x) is str for x in records) and max_length == 180
            ids = np.zeros((len(records), 180), np.int32); ids[:, :5] = [101, 2, 200, 999, 102]
            attn = (ids != 0).astype(np.uint8); mask = attn.copy(); mask[:, 3] = 0
            return dict(input_ids=ids, attention_mask=attn, document_mask=mask)
        @staticmethod
        def tokenize_queries(t, records, max_length):
            assert max_length == 128 and all(set(r) == {"reviews"} for r in records)
            ids = np.full((len(records), 5, 128), 103, np.int32); ids[:, :, :4] = [101, 1, 200, 102]
            attn = np.zeros_like(ids, np.uint8); attn[:, :, :4] = 1
            valid = np.ones((len(records), 5), np.uint8); valid[:, -1] = 0
            return dict(input_ids=ids, attention_mask=attn, view_valid=valid)
    a = pack(FakeCore, None, docs, queries); check(a["fit_attention_mask"].sum() == 4 * 5 * 4)
    check(bool((a["fit_ids"][a["fit_attention_mask"] == 0] == 103).all()))
    check(bool((a["product_attention_mask"][:, 3] == 1).all() and (a["product_mask"][:, 3] == 0).all()))
    for key in ARRAY_KEYS:
        b = dict(a); del b[key]; rejects(lambda b=b: validate_arrays(b, 8, 4))
    for key in ARRAY_KEYS:
        b = {k: v.copy() for k, v in a.items()}; b[key] = b[key].astype(np.float32)
        rejects(lambda b=b: validate_arrays(b, 8, 4))
    for key in ("fit_attention_mask", "product_mask", "fit_view_valid"):
        b = {k: v.copy() for k, v in a.items()}; b[key].fill(0)
        rejects(lambda b=b: validate_arrays(b, 8, 4))
    b = {k: v.copy() for k, v in a.items()}; b["fit_attention_mask"].fill(1)
    rejects(lambda: validate_arrays(b, 8, 4))
    # Literal MASK content is attended; native augmentation is not. Never derive attention from IDs.
    b = {k: v.copy() for k, v in a.items()}; b["fit_ids"][:, :, 2] = 103
    validate_arrays(b, 8, 4); check(True)
    with tempfile.TemporaryDirectory(prefix="colbert_prepare_synthetic_") as td:
        root = Path(td); save_arrays(root, a)
        with np.load(root / FIT_FILE, allow_pickle=False) as z:
            check(set(z.files) == {"input_ids", "attention_mask", "view_valid"})
            check(np.array_equal(z["attention_mask"], a["fit_attention_mask"]))
        rec = record(root / FIT_FILE); check_record(root / FIT_FILE, rec); check(True)
        rejects(lambda: check_record(root / FIT_FILE, {**rec, "sha256": "0" * 64}))
        rejects(lambda: import_core(root / FIT_FILE, "0" * 64))
        need(not (root / "test_queries.json").exists()); check(True)
    # Complete mocked prepare -> relocated, source-unavailable GPU load.
    # Only synthetic fixture constants are substituted, then restored even on failure.
    names = ("CATALOG", "FIT", "DOC_SAMPLE", "FIT_SAMPLE", "ORDER_SHA", "ORDER_SIZE", "PLAN_SHA", "import_core")
    saved = {n: globals()[n] for n in names}
    try:
        globals().update(CATALOG=20, FIT=12, DOC_SAMPLE=8, FIT_SAMPLE=4)
        with tempfile.TemporaryDirectory(prefix="colbert_relocation_synthetic_") as td:
            base = Path(td); raw = base / "original"; raw.mkdir()
            write_json(raw / "catalog.json", catalog)
            write_json(raw / "train_gold.json", [dict(r) for r in train])
            # Malformed held-out members prove that preparation accesses only the two permitted order arrays.
            with (raw / "order.npz").open("xb") as f:
                np.savez(f, products_ids=products, fit_ids=fit)
            with zipfile.ZipFile(raw / "order.npz", "a") as z:
                for member in ("dev_ids.npy", "test_ids.npy", "audit_ids.npy", "labels.npy"):
                    z.writestr(member, b"not an NPY array")
            globals().update(ORDER_SHA=sha(raw / "order.npz"), ORDER_SIZE=(raw / "order.npz").stat().st_size)
            model = {"id": MODEL, "revision": REVISION, "weights_sha256": WEIGHTS_SHA, "weights_size": 438349816, "weights_file": "model.safetensors"}
            plan = {"model": model, "input": {"catalog_size": 20, "fit_population": 12, "catalog_profile_sample": 8,
                "fit_profile_queries": 4, "sample_seed": 42, "order_npz_sha256": ORDER_SHA, "order_npz_size": ORDER_SIZE,
                **FLAGS, "reviews_per_query": 5}, "encoding": {"query_maxlen": 128, "document_maxlen": 180}}
            write_json(raw / "plan.json", plan); globals()["PLAN_SHA"] = sha(raw / "plan.json")
            (raw / "gpu_colbert_core.py").write_bytes(b"# synthetic core, never imported\n")
            proof = {"model": MODEL, "revision": REVISION,
                "assets": {n: {"size": 1, "sha256": "1" * 64} for n in ("config.json", "artifact.metadata", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt")},
                "special_ids": {"pad": 0, "unk": 100, "cls": 101, "sep": 102, "mask": 103, "query": 1, "document": 2},
                "punctuation_ids": list(range(999, 1014)) + list(range(1024, 1037)) + list(range(1063, 1067)),
                "policy": {"attend_to_mask_tokens": False}}
            FakeCore.load_tokenizer = staticmethod(lambda p: None)
            FakeCore.tokenizer_provenance = staticmethod(lambda p: proof)
            globals()["import_core"] = lambda p, expected: FakeCore
            args = argparse.Namespace(output=base / "prepared", data_dir=raw, order_npz=raw / "order.npz", core=raw / "gpu_colbert_core.py",
                expected_core_sha=sha(raw / "gpu_colbert_core.py"), plan_json=raw / "plan.json", plan_sha=PLAN_SHA, tokenizer_dir=raw / "absent_assets")
            result = prepare(args); check(result["prepared"] == 1)
            rejects(lambda: prepare(args))
            manifest_sha = sha(args.output / MANIFEST)
            loaded = load_prepared(args.output, manifest_sha, args.expected_core_sha, PLAN_SHA)
            check(set(loaded) == {"manifest", "catalog", "fit"})
            check(np.array_equal(loaded["fit"]["attention_mask"], a["fit_attention_mask"]))
            relocated = base / "elsewhere"; relocated.mkdir(); args.output.rename(relocated / "payload")
            raw.rename(base / "unavailable_original")
            loaded = load_prepared(relocated / "payload", manifest_sha, args.expected_core_sha, PLAN_SHA)
            check(loaded["catalog"]["input_ids"].shape == (8, 180))
            check(loaded["fit"]["view_valid"][:, -1].sum() == 0)
            rejects(lambda: load_prepared(relocated / "payload", "0" * 64))
            rejects(lambda: load_prepared(relocated / "payload", manifest_sha, "0" * 64, PLAN_SHA))
            rejects(lambda: load_prepared(relocated / "payload", manifest_sha, args.expected_core_sha, "0" * 64))
            path = relocated / "payload" / MANIFEST
            original = read_json(path)
            for key in ("labels_used", "dev_used", "test_used", "audit_used"):
                m = json.loads(json.dumps(original)); m[key] = True
                m["fingerprint"] = fingerprint({k: v for k, v in m.items() if k != "fingerprint"})
                path.write_bytes(canonical(m)); rejects(lambda: load_prepared(path.parent, sha(path)))
            path.write_bytes(canonical(original))
            m = read_json(path); m["dev_used"] = True
            m["fingerprint"] = fingerprint({k: v for k, v in m.items() if k != "fingerprint"})
            path.write_bytes(canonical(m)); rejects(lambda: load_prepared(path.parent, sha(path)))
            m["dev_used"] = False; m["fingerprint"] = fingerprint({k: v for k, v in m.items() if k != "fingerprint"})
            path.write_bytes(canonical(m))
            # Even a re-sealed NPZ with altered native attention must fail semantic validation.
            wrong = {k: v.copy() for k, v in a.items()}; wrong["fit_attention_mask"].fill(1)
            with (path.parent / FIT_FILE).open("wb") as f:
                np.savez_compressed(f, input_ids=wrong["fit_ids"], attention_mask=wrong["fit_attention_mask"], view_valid=wrong["fit_view_valid"])
            m["files"][FIT_FILE] = record(path.parent / FIT_FILE)
            m["fingerprint"] = fingerprint({k: v for k, v in m.items() if k != "fingerprint"})
            path.write_bytes(canonical(m)); rejects(lambda: load_prepared(path.parent, sha(path)))
            with (path.parent / FIT_FILE).open("ab") as f: f.write(b"tamper")
            rejects(lambda: load_prepared(path.parent, sha(path)))
    finally:
        globals().update(saved)
    check(fingerprint({"b": 1, "a": 2}) == fingerprint({"a": 2, "b": 1}))
    return {"tests_passed": passed, "labels_used": 0, "dev_used": 0, "test_used": 0, "audit_used": 0}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__); sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("self-test"); q = sub.add_parser("prepare")
    for name in ("data-dir", "order-npz", "tokenizer-dir", "expected-core-sha", "plan-json", "plan-sha", "output"):
        q.add_argument("--" + name, required=True)
    q.add_argument("--core", default=str(Path(__file__).with_name("gpu_colbert_core.py")))
    args = p.parse_args(argv)
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            result = self_test() if args.command == "self-test" else prepare(args)
        print(json.dumps(result, sort_keys=True, allow_nan=False)); return 0
    except Exception as e:
        code = int(e.code if isinstance(e, Error) else 7)
        print(json.dumps({"error": code}, sort_keys=True)); return code


if __name__ == "__main__": raise SystemExit(main())
