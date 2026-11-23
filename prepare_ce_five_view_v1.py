"""Private five-view L12 preparation; synthetic-only until PM activation.

No model weights, Torch, network, audit fields, TEST inputs, CSV or metrics.
Portable loader hashes all three NPZs and decodes requested sections only.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import numpy as np

sys.dont_write_bytecode = True
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
PLAN_NAME = "GPU_CE_FIVE_VIEW_V1_PLAN.json"
PLAN_SHA = "74e928b00961adc4d9716665dc4bee8c02031d6ee6c533d562ddbd1443451d2f"
MANIFEST = "ce_five_view_prepared.json"
MODEL = "cross-encoder/ms-marco-MiniLM-L12-v2"
REVISION = "7b0235231ca2674cb8ca8f022859a6eba2b1c968"
WEIGHTS_SHA = "1ed84b90cdf3518f76ec9bb93a16f97887eea7c4e7ee5dfb03cc297e394fbbc3"
WEIGHTS_SIZE = 133469020
MODEL_METADATA_SHA = "15c4b6f0af8bbe00e95c8ef5c63526c0897c4924d91aa3c870af0c93bf093846"
MODEL_METADATA_FP = "11eb8c529b3fdca59154a79b8c26005da1dbc4d3fa5d929c0487a18651708fac"
ALIGNMENT = {"catalog_order_sha256": "459ccd01263a4c495b765bd0968e172255e3b6e4e811a242f79f838544c32758",
 "fit_order_sha256": "991195a8ba3f2cf4a2e91c0a9d6303963b38d3ae4f53c8294b716d1acc16b67f",
 "dev_order_sha256": "8218bc08e7467b9c218d78193b017ee02d2d38290c92d542d43fe5edc2db6b0a"}
LEGACY_ALIGNMENT = {"catalog_order_sha256": "702a818e1857e6fa46390b8917458036ac90336f44814eccb23edd3a31f053e4",
 "fit_order_sha256": "ad5898a68163fad55747d7c23ddd87de61478270d182c35fc58a8dee874a9189",
 "dev_order_sha256": "3547803978fc48748779dcfdd15e8b571be9aafb78514822caa9ac3a03fcf2a6"}
COUNTS = {"catalog": 50000, "fit": 16000, "dev": 2000, "internal_train": 14400, "internal_validation": 1600}
FILES = {s: s + ".npz" for s in ("documents", "fit", "dev")}
SPECIAL = {"pad": 0, "cls": 101, "sep": 102, "unk": 100, "mask": 103}
FIELDS = ("title", "store", "features", "description")
NEGATIVE_POLICY = "own gold+encodedidenticalDoc only; NO heldoutgoldsets"
SMALL_ASSETS = ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt")
REL = {
 "order": "output/kaggle_20261123/split_proof/order.npz",
 "seal": "gpu_runs/e5_seal_v1/seal.json",
 "fit_vectors": "gpu_runs/e5_seal_v1/vectors_fit.npy",
 "catalog_vectors": "gpu_runs/e5_seal_v1/vectors_products.npy",
 "sparse_manifest": "output/kaggle_20261123/swc_rank_pack/rank_pack.json",
 "sparse_pack": "output/kaggle_20261123/swc_rank_pack/fit.npz",
 "parent_pack": "output/kaggle_20261123/meta_constituents/cont_fused_dev.npz",
 "parent_receipt": "output/kaggle_20261123/meta_constituents/cont_fused_dev_receipt.json"}
PINS = {
 "order": ("ea184bafcecd6e712cf7df1adeafdd455c72724793ffe703d5157e069f2061a4", 2261042),
 "seal": ("4ca3222f5b33709a94d4a3517afe98f3db8971018ff34eb45a9f0cc713f7f033", None),
 "fit_vectors": ("c7f45fa1a4ecde7110860fd1dc07a8d6a648062e5c2b83277df03f456e91540e", 49152128),
 "catalog_vectors": ("0d57d7d3eaf85cec9e7fa8b51ff3a48940dabb1c4744778dbd7ccc4224f2c8ee", 153600128),
 "sparse_manifest": ("f1a1e2526e803c19a233c7ab3b8ba9141249668e9bfa3db3060325757a9f967f", None),
 "sparse_pack": ("7e151d4af84514eb8c29c95d7d0df56ebb128de703a1319e9d22c34909861801", 162497764),
 "parent_pack": ("4936b0766bc57327fffa1ee1ddd44798702f8d08a275dd7a4c4df30943afeb5c", 6984391),
 "parent_receipt": ("6891f27bf3008e882cf904ad14d78209917df28fc17774f2063bdcd95abd55a3", None)}
DATA_SHA = {"catalog.json": "8862de3da0ad211eae04beff4dfeecabbc4ba68a346e014b63670bb9362f440d",
 "train_gold.json": "8802f520f524f430ab796fc15ab14bb6acc6f6d0c414573faf5258798df4c80c"}


class Error(Exception):
    def __init__(self, code=7): self.code = code


def need(v, code=7):
    if not v: raise Error(code)


def valid_sha(v): return type(v) is str and len(v) == 64 and all(c in "0123456789abcdef" for c in v)
def canonical(v): return json.dumps(v, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
def fingerprint(v): return hashlib.sha256(canonical(v)).hexdigest()
def legacy_signature(v): return hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()
def read(path): return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""): h.update(b)
    return h.hexdigest()


def regular(path):
    p = Path(path); need(p.is_file() and not any(x.is_symlink() for x in (p, *p.parents)), 2); return p


def record(path):
    p = regular(path); return {"name": p.name, "size": p.stat().st_size, "sha256": sha(p)}


def evidence(v, name=None):
    need(type(v) is dict and set(v) == {"name", "size", "sha256"})
    need(type(v["name"]) is str and v["name"] not in ("", ".", "..") and "/" not in v["name"] and "\\" not in v["name"])
    need(type(v["size"]) is int and v["size"] > 0 and valid_sha(v["sha256"]))
    if name is not None: need(v["name"] == name)


def verified(path, expected, size=None):
    r = record(path); need(r["sha256"] == expected and (size is None or r["size"] == size)); return r


def array_sha(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(canonical({"shape": list(a.shape), "dtype": a.dtype.str}) + b"\n" + a.tobytes()).hexdigest()


def check_plan(path, expected):
    need(expected == PLAN_SHA); verified(path, PLAN_SHA); p = read(path)
    need(p["version"] == 1 and p["experiment"] == "independent_five_view_l12_crossattention_v1")
    need(p["model"] == {"id": MODEL, "revision": REVISION, "weights_sha256": WEIGHTS_SHA,
                        "weights_size": WEIGHTS_SIZE, "pretrained_relevance_head": True})
    need(p["training"]["epochs"] == 2 and p["training"]["negatives"] == 7 and p["training"]["queries"] == COUNTS["internal_train"])
    need(p["packing"]["views"] == 5 and p["packing"]["review_tokens"] == 128 and p["packing"]["document_tokens"] == 124)
    need(p["data"]["order_sha256"] == PINS["order"][0] and p["data"]["audit_used"] is False)
    return p


def internal_split(gold):
    need(isinstance(gold, np.ndarray) and gold.dtype == np.int32 and gold.shape == (COUNTS["fit"],))
    groups = np.unique(gold); need(len(groups) >= 2)
    chosen = np.random.default_rng(42).choice(groups, math.ceil(.1 * len(groups)), replace=False)
    flags = np.isin(gold, chosen).astype(np.uint8)
    need(int(flags.sum()) == COUNTS["internal_validation"] and int((flags == 0).sum()) == COUNTS["internal_train"])
    return flags


def split_proof(gold, flags):
    need(np.array_equal(flags, internal_split(gold)))
    train, val = np.unique(gold[flags == 0]), np.unique(gold[flags == 1])
    need(not np.isin(train, val).any())
    return {"seed": 42, "fraction": .1, "train_queries": int((flags == 0).sum()), "validation_queries": int(flags.sum()),
            "train_products": len(train), "validation_products": len(val), "total_products": len(train) + len(val),
            "product_disjoint": True, "validation_products_sha256": array_sha(val),
            "gold_catalog_index_sha256": array_sha(gold), "internal_validation_sha256": array_sha(flags)}


def selected_train(path, wanted):
    """Decode selected FIT/DEV objects only; audit objects inspected for query_id only.

    Scan JSON object boundaries without decoding excluded labels/reviews. The JSON
    byte hash is independently pinned; no audit field is used or emitted.
    """
    text = Path(path).read_text(encoding="utf-8-sig"); n = len(text); i = 0; rows = {}; seen = set(); count = 0
    while i < n and text[i].isspace(): i += 1
    need(i < n and text[i] == "["); i += 1; first = True
    key_pattern = re.compile(r'"query_id"\s*:\s*("(?:[^"\\]|\\.)*"|-?\d+)')
    while True:
        while i < n and text[i].isspace(): i += 1
        need(i < n)
        if text[i] == "]": i += 1; break
        if not first: need(text[i] == ","); i += 1
        while i < n and text[i].isspace(): i += 1
        need(i < n and text[i] == "{"); start = i; depth = 0; quoted = False; escape = False
        while i < n:
            c = text[i]
            if quoted:
                if escape: escape = False
                elif c == "\\": escape = True
                elif c == '"': quoted = False
            elif c == '"': quoted = True
            elif c in "[{": depth += 1
            elif c in "]}":
                depth -= 1
                if depth == 0: i += 1; break
            i += 1
        need(depth == 0 and not quoted)
        raw = text[start:i]; found = key_pattern.search(raw); need(found is not None)
        key = str(json.loads(found.group(1))); need(key not in seen); seen.add(key); count += 1
        if key in wanted:
            row = json.loads(raw); need(str(row["query_id"]) == key); rows[key] = row
        first = False
    need(not text[i:].strip() and count == COUNTS["fit"] + 2 * COUNTS["dev"] and set(rows) == wanted)
    return rows


def read_order(path):
    with np.load(path, allow_pickle=False) as z:
        result = {s: z[("products" if s == "catalog" else s) + "_ids"].copy() for s in ("catalog", "fit", "dev")}
    for s, a in result.items():
        need(a.shape == (COUNTS[s],) and a.dtype.kind in "USiu")
        result[s] = a.astype(str); need(len(set(result[s].tolist())) == COUNTS[s])
    need(not set(result["fit"]) & set(result["dev"]))
    return result


def select_texts(catalog, rows, order):
    need(type(catalog) is list and len(catalog) == COUNTS["catalog"])
    need([str(x["item_id"]) for x in catalog] == order["catalog"].tolist())
    products = {k: i for i, k in enumerate(order["catalog"])}
    docs = [" ".join(str(row.get(k, "")) for k in FIELDS) for row in catalog]
    queries, gold = {}, {}
    for split in ("fit", "dev"):
        values = [rows[k] for k in order[split]]
        need(all(len(x["reviews"]) == 5 and all(type(v["text"]) is str for v in x["reviews"]) for x in values))
        queries[split] = [[v["text"] for v in x["reviews"]] for x in values]
        gold[split] = np.asarray([products[str(x["item_id"])] for x in values], np.int32)
    need(not np.isin(np.unique(gold["fit"]), np.unique(gold["dev"])).any())
    return docs, queries, gold


def tokenize_texts(texts, tokenizer, length, reviews=False, batch=256):
    flat = [x for row in texts for x in row] if reviews else texts
    ids = np.zeros((len(flat), length), np.int32); attention = np.zeros(ids.shape, np.uint8)
    for start in range(0, len(flat), batch):
        encoded = tokenizer(flat[start:start + batch], add_special_tokens=False, truncation=False, padding=False,
                            return_attention_mask=False)["input_ids"]
        need(len(encoded) == min(batch, len(flat) - start))
        for j, tokens in enumerate(encoded):
            need(type(tokens) is list and all(type(x) is int and 0 < x < tokenizer.vocab_size for x in tokens))
            if reviews and len(tokens) > length: tokens = tokens[:64] + tokens[-64:]
            else: tokens = tokens[:length]
            ids[start + j, :len(tokens)] = tokens; attention[start + j, :len(tokens)] = 1
    if reviews:
        ids = ids.reshape(len(texts), 5, length); attention = attention.reshape(ids.shape)
        valid = (attention.sum(-1) > 0).astype(np.uint8); need((valid.sum(1) >= 1).all())
        return {"input_ids": ids, "attention_mask": attention, "view_valid": valid}
    return {"input_ids": ids, "attention_mask": attention}


def document_groups(documents):
    # Exact encoded content+mask equivalence; no metadata/gold-based grouping.
    a, mask = documents["input_ids"], documents["attention_mask"]
    groups = np.empty(len(a), np.int32); lookup = {}
    for i, (row, m) in enumerate(zip(a, mask)):
        key = row.tobytes() + m.tobytes()
        if key not in lookup: lookup[key] = len(lookup)
        groups[i] = lookup[key]
    return groups


def validate_indices(a, shape):
    need(isinstance(a, np.ndarray) and a.dtype == np.int32 and a.shape == shape)
    need(bool(((a >= 0) & (a < COUNTS["catalog"])).all()))
    if a.ndim > 1: need(all(len(set(row.tolist())) == len(row) for row in a.reshape(-1, shape[-1])))


def dense_top64(queries, documents, chunk=32):
    need(queries.dtype == documents.dtype == np.float32 and queries.shape == (COUNTS["fit"], 768)
         and documents.shape == (COUNTS["catalog"], 768))
    for a in (queries, documents):
        for start in range(0, len(a), 4096):
            part = np.asarray(a[start:start + 4096]); need(np.isfinite(part).all() and np.allclose(np.linalg.norm(part, axis=1), 1, atol=1e-3))
    result = np.empty((len(queries), 64), np.int32)
    # Full stable sort resolves boundary ties by ascending catalog index. BLAS
    # performs float32 matrix multiplication; batches cap temporary RAM.
    for start in range(0, len(queries), chunk):
        scores = np.asarray(queries[start:start + chunk]) @ documents.T
        need(scores.dtype == np.float32 and np.isfinite(scores).all())
        result[start:start + len(scores)] = np.argsort(-scores, axis=1, kind="stable")[:, :64]
    return result


def clean_top50(dense, sparse):
    validate_indices(dense, (COUNTS["fit"], 64)); validate_indices(sparse, (COUNTS["fit"], 400))
    result = np.empty((len(dense), 50), np.int32)
    for i, (d, s) in enumerate(zip(dense, sparse)):
        merged = {}
        for source in (d, s):
            for rank, index in enumerate(source.tolist()): merged[index] = merged.get(index, 0.) + 1. / (31. + rank)
        result[i] = sorted(merged, key=lambda x: (-merged[x], x))[:50]
    return result


def sample_negatives(top50, gold, flags, groups):
    train = np.flatnonzero(flags == 0).astype(np.int32)
    need(train.shape == (COUNTS["internal_train"],))
    result = np.empty((2, len(train), 7), np.int32); rng = np.random.default_rng(42)
    for epoch in range(2):
        for i, query in enumerate(train):
            row = top50[query, :32]; allowed = row[groups[row] != groups[gold[query]]]
            need(len(allowed) >= 7); result[epoch, i] = rng.choice(allowed, 7, replace=False)
    return train, result


def parent_top50(pool, scores):
    need(pool.shape == scores.shape == (COUNTS["dev"], 600) and pool.dtype.kind in "iu" and scores.dtype == np.float32)
    valid = pool >= 0; need(((pool >= -1) & (pool < COUNTS["catalog"])).all() and (valid.sum(1) >= 50).all())
    need(np.isfinite(scores[valid]).all() and np.isneginf(scores[~valid]).all())
    need(all(len(set(row[row >= 0].tolist())) == int(mask.sum()) for row, mask in zip(pool, valid)))
    return np.take_along_axis(pool, np.argsort(-scores, axis=1, kind="stable")[:, :50], 1).astype(np.int32)


def validate_content(value, count, width, vocab, reviews):
    shape = (count, 5, width) if reviews else (count, width)
    ids, m = value["input_ids"], value["attention_mask"]
    need(ids.dtype == np.int32 and ids.shape == shape and m.dtype == np.uint8 and m.shape == shape)
    need(((ids >= 0) & (ids < vocab)).all() and ((m == 0) | (m == 1)).all())
    need((ids[m == 0] == 0).all() and (ids[m == 1] != 0).all() and not (np.diff(m.astype(np.int8), axis=-1) > 0).any())
    if reviews:
        valid = value["view_valid"]
        need(valid.dtype == np.uint8 and valid.shape == (count, 5) and np.array_equal(valid, (m.sum(-1) > 0).astype(np.uint8)))
        need((valid.sum(1) >= 1).all())


def validate_arrays(section, a, vocab):
    keys = {"input_ids", "attention_mask"}
    if section != "documents": keys |= {"view_valid", "gold_catalog_index"}
    if section == "fit": keys |= {"clean_top50", "internal_validation", "train_indices", "train_negatives"}
    if section == "dev": keys.add("incumbent_top50")
    need(type(a) is dict and set(a) == keys)
    count = COUNTS["catalog"] if section == "documents" else COUNTS[section]
    validate_content(a, count, 124 if section == "documents" else 128, vocab, section != "documents")
    if section != "documents": validate_indices(a["gold_catalog_index"], (count,))
    if section == "dev": validate_indices(a["incumbent_top50"], (count, 50))
    if section == "fit":
        gold, flags = a["gold_catalog_index"], a["internal_validation"]
        need(flags.dtype == np.uint8 and np.array_equal(flags, internal_split(gold)))
        validate_indices(a["clean_top50"], (count, 50))
        need(a["train_indices"].dtype == np.int32 and np.array_equal(a["train_indices"], np.flatnonzero(flags == 0)))
        validate_indices(a["train_negatives"], (2, COUNTS["internal_train"], 7))
        for epoch in range(2):
            for i, q in enumerate(a["train_indices"]):
                row = a["train_negatives"][epoch, i]
                need((row != gold[q]).all() and np.isin(row, a["clean_top50"][q, :32]).all())


def validate_joint(result):
    if "fit" in result:
        a = result["fit"]; need(split_proof(a["gold_catalog_index"], a["internal_validation"]) == result["manifest"]["internal_split"])
    if "fit" in result and "dev" in result:
        need(not np.isin(np.unique(result["fit"]["gold_catalog_index"]), np.unique(result["dev"]["gold_catalog_index"])).any())
    if "documents" in result and "fit" in result:
        a = result["fit"]; groups = document_groups(result["documents"])
        train, negative = sample_negatives(a["clean_top50"], a["gold_catalog_index"], a["internal_validation"], groups)
        need(np.array_equal(train, a["train_indices"]) and np.array_equal(negative, a["train_negatives"]))


def model_metadata(body):
    # Root supplies the official six-file receipt; weights are evidence only.
    need(type(body) is dict and set(body) == {"version", "model", "files"} and body.get("version") == 1)
    need(fingerprint(body) == MODEL_METADATA_FP)
    need(body.get("model") == {"id": MODEL, "revision": REVISION})
    files = body["files"]; need(set(files) == {*SMALL_ASSETS, "model.safetensors"})
    for name, r in files.items():
        need(set(r) == {"size", "sha256"} and type(r["size"]) is int and r["size"] > 0 and valid_sha(r["sha256"]))
    need(files["model.safetensors"] == {"size": WEIGHTS_SIZE, "sha256": WEIGHTS_SHA})
    return files


def load_tokenizer(directory, metadata):
    files = model_metadata(metadata)
    for name in SMALL_ASSETS:
        verified(Path(directory) / name, files[name]["sha256"], files[name]["size"])
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(directory, local_files_only=True, use_fast=True)
    need(tok.is_fast and tok.vocab_size == 30522 and {k: getattr(tok, k + "_token_id") for k in SPECIAL} == SPECIAL)
    need(tok.num_special_tokens_to_add(pair=True) == 3)
    return tok, {"fresh_L12": True, "special_ids": SPECIAL.copy(), "vocab_size": tok.vocab_size,
                 "assets": {n: files[n] for n in SMALL_ASSETS}, "model_metadata_sha256": fingerprint(metadata)}


def load_prepared(input_dir, expected_manifest_sha, expected_plan_sha, sections=("documents", "fit")):
    root = Path(input_dir); need(root.is_dir() and not root.is_symlink(), 2)
    need(type(sections) in (tuple, list) and len(sections) == len(set(sections)) and set(sections) <= set(FILES))
    need(valid_sha(expected_manifest_sha)); verified(root / MANIFEST, expected_manifest_sha)
    m = read(root / MANIFEST); plan = check_plan(Path(__file__).with_name(PLAN_NAME), expected_plan_sha)
    need(m["version"] == 1 and m["kind"] == "ce_five_view_prepared_v1" and m["counts"] == COUNTS)
    need(m["plan_sha256"] == expected_plan_sha and m["source_sha256"] == sha(__file__))
    need(m["packing"] == plan["packing"] and m["negative_policy"] == NEGATIVE_POLICY)
    need(m["order_sha256"] == PINS["order"][0] and m["audit_used"] is False and m["test_used"] is False and m["quality_evaluated"] is False)
    need(m["audit_fields_decoded"] is False and m["heldout_gold_negative_filtering"] is False and m["gold_injected_in_clean_pool"] is False)
    files = model_metadata(m["model_metadata"])
    t = m["tokenizer_proof"]
    need(t == {"fresh_L12": True, "special_ids": SPECIAL, "vocab_size": 30522,
               "assets": {n: files[n] for n in SMALL_ASSETS}, "model_metadata_sha256": fingerprint(m["model_metadata"])})
    need(m["alignment"] == ALIGNMENT)
    need(set(m["inputs"]) == {*REL, *DATA_SHA, "plan", "model_metadata", *SMALL_ASSETS})
    for name, r in m["inputs"].items(): evidence(r)
    for k, (h, size) in PINS.items():
        r = m["inputs"][k]; need(r["name"] == Path(REL[k]).name and r["sha256"] == h and (size is None or r["size"] == size))
    for k, h in DATA_SHA.items(): need(m["inputs"][k]["name"] == k and m["inputs"][k]["sha256"] == h)
    need(m["inputs"]["plan"]["sha256"] == PLAN_SHA and m["inputs"]["model_metadata"]["sha256"] == m["model_metadata_raw_sha256"] == MODEL_METADATA_SHA)
    need(set(m["source_paths"]) == set(m["inputs"]) and all(type(v) is str and v for v in m["source_paths"].values()))
    for n in SMALL_ASSETS: need({k: m["inputs"][n][k] for k in ("size", "sha256")} == files[n])
    need(set(m["files"]) == set(FILES.values()))
    for name, r in m["files"].items():
        need(set(r) == {"size", "sha256"} and type(r["size"]) is int and r["size"] > 0 and valid_sha(r["sha256"]))
        verified(root / name, r["sha256"], r["size"])
    result = {"manifest": m}
    for section in sections:
        with np.load(root / FILES[section], allow_pickle=False) as z: a = {k: z[k] for k in z.files}
        validate_arrays(section, a, t["vocab_size"]); result[section] = a
    validate_joint(result)
    return result


def prepare(args):
    root = Path(args.root).resolve(); data = Path(args.data_dir).resolve(); output = Path(args.output).absolute()
    need(root.is_dir() and data.is_dir() and not output.exists(), 4)
    need(not any(x.is_symlink() for x in (output, *output.parents)), 4)
    output = output.resolve(); need(output.is_relative_to(root / "output") and output != root / "output", 4)
    paths = {k: root / rel for k, rel in REL.items()}; paths.update({k: data / k for k in DATA_SHA})
    paths.update(plan=root / PLAN_NAME, model_metadata=Path(args.model_metadata).resolve())
    paths.update({n: Path(args.tokenizer_dir).resolve() / n for n in SMALL_ASSETS})
    need(not any(output.is_relative_to(p) or p.is_relative_to(output) for p in paths.values()), 4)
    plan = check_plan(paths["plan"], PLAN_SHA)
    records = {k: verified(paths[k], h, size) for k, (h, size) in PINS.items()}
    records.update({k: verified(paths[k], h) for k, h in DATA_SHA.items()})
    records["plan"] = record(paths["plan"])
    need(args.model_metadata_sha == MODEL_METADATA_SHA)
    records["model_metadata"] = verified(paths["model_metadata"], MODEL_METADATA_SHA)
    metadata = read(paths["model_metadata"]); tokenizer, tokenproof = load_tokenizer(args.tokenizer_dir, metadata)
    records.update({n: record(paths[n]) for n in SMALL_ASSETS})
    order = read_order(paths["order"]); align = {s + "_order_sha256": fingerprint(a.tolist()) for s, a in order.items()}
    # Both identities are derived from exactly the same sealed string lists.
    # Frozen legacy producers used json.dumps default spaces. This new manifest
    # follows the compact canonical52 fingerprint. Never compare across schemes.
    legacy_align = {s + "_order_sha256": legacy_signature(a.tolist()) for s, a in order.items()}
    need(align == ALIGNMENT)
    need(legacy_align == LEGACY_ALIGNMENT)
    seal = read(paths["seal"]); sm = read(paths["sparse_manifest"]); pp = read(paths["parent_receipt"])
    meta = seal["e5_meta"]
    need(meta["policy"]["fine_tuned_here"] is False and meta["model"] == "intfloat/e5-base-v2"
         and meta["revision"] == "f52bf8ec8c7124536f0efb74aca902b2995e5bcd"
         and meta["weights_sha256"] == "d0d559c47d5f71b1d280b13b62a2657f3e3bc70c0786f9ab91a36545e6a8f693")
    for s in order:
        key = "catalog" if s == "catalog" else s
        need(meta["order_sha256"][key] == legacy_align[s + "_order_sha256"])
    need(sm["kind"] == "frozen_swc_rank_pack_v1" and all(sm[k] is False for k in ("gold_used_for_generation", "heldout_labels_used", "audit_used")))
    need(sm["generation_receipt"]["fit_model"] == "selected_parent_checkpoints_no_refit_no_gold_injection")
    need(sm["files"]["fit.npz"] == {k: records["sparse_pack"][k] for k in ("size", "sha256")})
    need(sm["split_proof"]["order_sha256"]["products"] == legacy_align["catalog_order_sha256"]
         and sm["split_proof"]["order_sha256"]["fit"] == legacy_align["fit_order_sha256"])
    need(pp["query_order_sha256"] == legacy_align["dev_order_sha256"] and pp["score_dtype"] == "float32" and pp["pool_width"] == 600)
    need(pp["pack"] == {k: records["parent_pack"][k] for k in ("size", "sha256")})
    need(pp["frozen_component_replay"] is True and all(pp[k] is False for k in ("audit_used", "labels_in_pack", "new_grid_executed", "new_model_fit", "test_used")))
    selected = selected_train(paths["train_gold.json"], set(order["fit"]) | set(order["dev"]))
    docs, queries, gold = select_texts(read(paths["catalog.json"]), selected, order); del selected
    documents = tokenize_texts(docs, tokenizer, 124); del docs
    arrays = {s: tokenize_texts(queries[s], tokenizer, 128, reviews=True) for s in ("fit", "dev")}; del queries
    with np.load(paths["sparse_pack"], allow_pickle=False) as z:
        need(np.array_equal(z["query_ids"].astype(str), order["fit"]))
        sparse = z["pool"][:, :400].astype(np.int32, copy=True)
        ranks = z["sparse_rank"][:, :400]
        need(np.array_equal(ranks, np.broadcast_to(np.arange(400), ranks.shape)))
    qvec = np.load(paths["fit_vectors"], mmap_mode="r", allow_pickle=False)
    dvec = np.load(paths["catalog_vectors"], mmap_mode="r", allow_pickle=False)
    # Thread bound avoids host-wide oversubscription during CPU preparation.
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=4, user_api="blas"): dense = dense_top64(qvec, dvec)
    top = clean_top50(dense, sparse); del qvec, dvec, sparse, ranks, dense
    flags = internal_split(gold["fit"]); groups = document_groups(documents)
    train, negatives = sample_negatives(top, gold["fit"], flags, groups)
    arrays["fit"].update(gold_catalog_index=gold["fit"], clean_top50=top, internal_validation=flags,
                          train_indices=train, train_negatives=negatives)
    with np.load(paths["parent_pack"], allow_pickle=False) as z:
        need(set(z.files) == {"pool", "scores", "query_ids"} and np.array_equal(z["query_ids"].astype(str), order["dev"]))
        parent = parent_top50(z["pool"], z["scores"])
    arrays["dev"].update(gold_catalog_index=gold["dev"], incumbent_top50=parent); arrays["documents"] = documents
    for section, a in arrays.items(): validate_arrays(section, a, tokenizer.vocab_size)
    manifest = {"version": 1, "kind": "ce_five_view_prepared_v1", "counts": dict(COUNTS), "source_sha256": sha(__file__),
                "plan_sha256": PLAN_SHA, "order_sha256": PINS["order"][0], "packing": plan["packing"], "negative_policy": NEGATIVE_POLICY,
                "inputs": records, "source_paths": {k: str(p) for k, p in paths.items()}, "alignment": align, "internal_split": split_proof(gold["fit"], flags), "model_metadata": metadata,
                "model_metadata_raw_sha256": records["model_metadata"]["sha256"], "tokenizer_proof": tokenproof,
                "audit_used": False, "test_used": False, "quality_evaluated": False, "audit_fields_decoded": False,
                "heldout_gold_negative_filtering": False, "gold_injected_in_clean_pool": False,
                "retrieval": {"e5": "frozen_generic_fullcatalog_top64", "sparse_columns": 400, "offset": 30, "weights": [1., 1.],
                              "ties": "ascending_catalog_index", "parent_ties": "stable_parent_position"}}
    validate_joint({"manifest": manifest, **arrays})
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".ce_five_view_", dir=output.parent) as td:
        tmp = Path(td)
        for section, a in arrays.items():
            with (tmp / FILES[section]).open("xb") as f: np.savez(f, **a); f.flush(); os.fsync(f.fileno())
        manifest["files"] = {name: {k: record(tmp / name)[k] for k in ("size", "sha256")} for name in FILES.values()}
        (tmp / MANIFEST).write_bytes(canonical(manifest) + b"\n")
        # No original data paths are consulted by this portable acceptance check.
        load_prepared(tmp, sha(tmp / MANIFEST), PLAN_SHA, sections=("documents", "fit", "dev"))
        need(all(record(paths[k]) == rec for k, rec in records.items()))
        output.mkdir()
        for name in (*FILES.values(), MANIFEST): os.link(tmp / name, output / name)
    return {"prepared": True, "fit_queries": COUNTS["fit"], "dev_queries": COUNTS["dev"],
            "manifest_sha256": sha(output / MANIFEST), "audit_used": False, "test_used": False, "quality_evaluated": False}


def self_test():
    import copy
    import shutil
    from types import SimpleNamespace
    checks = 0
    def check(v):
        nonlocal checks
        need(v); checks += 1
    def reject(fn):
        try: fn()
        except (Error, ValueError, KeyError, OSError): check(True)
        else: raise AssertionError("expected synthetic rejection")
    names = ("COUNTS", "PLAN_SHA", "PINS", "DATA_SHA", "ALIGNMENT", "LEGACY_ALIGNMENT", "MODEL_METADATA_SHA", "MODEL_METADATA_FP", "__file__", "load_tokenizer")
    saved = {n: globals()[n] for n in names}
    class FakeTokenizer:
        vocab_size = 30522
        def __call__(self, texts, **kwargs):
            need(kwargs == dict(add_special_tokens=False, truncation=False, padding=False, return_attention_mask=False))
            result = []
            for text in texts:
                if text == "": result.append([])
                elif text.startswith("long"):
                    result.append(list(range(200, 400)))
                else: result.append([200 + int(text.split()[1]) % 1000])
            return {"input_ids": result}
    try:
        globals()["COUNTS"] = {"catalog": 700, "fit": 20, "dev": 2, "internal_train": 18, "internal_validation": 2}
        g = np.arange(20, dtype=np.int32); flags = internal_split(g)
        check(flags.sum() == 2 and not np.isin(g[flags == 0], g[flags == 1]).any())
        reject(lambda: internal_split(g.astype(np.int64)))
        reject(lambda: internal_split(np.zeros(20, np.int32)))
        query = tokenize_texts([["long", "", "q 2", "q 3", "q 4"]], FakeTokenizer(), 128, reviews=True)
        check(query["input_ids"][0, 0].tolist() == list(range(200, 264)) + list(range(336, 400)))
        check(query["view_valid"].tolist() == [[1, 0, 1, 1, 1]])
        reject(lambda: tokenize_texts([[""] * 5], FakeTokenizer(), 128, reviews=True))
        doc = tokenize_texts(["long"], FakeTokenizer(), 124)
        check(doc["input_ids"][0].tolist() == list(range(200, 324)))
        dense = np.broadcast_to(np.arange(64, dtype=np.int32), (20, 64)).copy()
        sparse = np.broadcast_to(np.arange(699, 299, -1, dtype=np.int32), (20, 400)).copy()
        top = clean_top50(dense, sparse)
        check(top[0, :4].tolist() == [0, 699, 1, 698])
        check(np.array_equal(top, clean_top50(dense, sparse)))
        bad = dense.copy(); bad[0, 1] = bad[0, 0]; reject(lambda: clean_top50(bad, sparse))
        qvec = np.zeros((20, 768), np.float32); qvec[:, 0] = 1
        dvec = np.zeros((700, 768), np.float32); dvec[:, 0] = 1
        check(np.array_equal(dense_top64(qvec, dvec, chunk=7), dense))
        bad = qvec.copy(); bad[0, 0] = np.nan; reject(lambda: dense_top64(bad, dvec))
        bad = qvec.copy(); bad[0, 0] = 2; reject(lambda: dense_top64(bad, dvec))
        groups = np.arange(700, dtype=np.int32); groups[699] = groups[0]
        train, neg = sample_negatives(top, g, flags, groups)
        check(train.dtype == np.int32 and neg.shape == (2, 18, 7) and not np.array_equal(neg[0], neg[1]))
        check(all((groups[row] != groups[g[q]]).all() for epoch in neg for q, row in zip(train, epoch)))
        # A held-out positive is eligible: there is no held-out-gold filter.
        held_gold = int(g[flags == 1][0]); top2 = top.copy()
        for q in train: top2[q, :32] = np.arange(32, dtype=np.int32)
        _, neg2 = sample_negatives(top2, g, flags, np.arange(700, dtype=np.int32))
        check(bool((neg2 == held_gold).any()))
        with tempfile.TemporaryDirectory(prefix="ce_five_view_synthetic_") as td:
            root = Path(td) / "project"; root.mkdir(); data = root / "provided_synthetic"; data.mkdir()
            tokdir = root / "public_synthetic"; tokdir.mkdir()
            # Copy source only, so own-SHA and relocation checks remain real.
            copied_source = root / "prepare_ce_five_view_v1.py"; copied_source.write_bytes(Path(saved["__file__"]).read_bytes())
            globals()["__file__"] = str(copied_source)
            for rel in REL.values(): (root / rel).parent.mkdir(parents=True, exist_ok=True)
            ids = {"catalog": np.array(["synthetic_p" + str(i) for i in range(700)]),
                   "fit": np.array(["synthetic_q" + str(i) for i in range(20)]),
                   "dev": np.array(["synthetic_v0", "synthetic_v1"])}
            globals()["ALIGNMENT"] = {s + "_order_sha256": fingerprint(v.tolist()) for s, v in ids.items()}
            globals()["LEGACY_ALIGNMENT"] = {s + "_order_sha256": legacy_signature(v.tolist()) for s, v in ids.items()}
            check(all(ALIGNMENT[k] != LEGACY_ALIGNMENT[k] for k in ALIGNMENT))
            check(legacy_signature(["synthetic_a", "synthetic_b"]) == hashlib.sha256(b'["synthetic_a", "synthetic_b"]').hexdigest())
            check(fingerprint(["synthetic_a", "synthetic_b"]) == hashlib.sha256(b'["synthetic_a","synthetic_b"]').hexdigest())
            with (root / REL["order"]).open("xb") as f:
                np.savez(f, products_ids=ids["catalog"], fit_ids=ids["fit"], dev_ids=ids["dev"],
                         audit_ids=np.array(["NEVER_DECODE"]), test_ids=np.array(["NEVER_DECODE"]))
            catalog = [{"item_id": p, "title": "doc " + str(i), "store": "", "features": "", "description": ""} for i, p in enumerate(ids["catalog"])]
            catalog[699]["title"] = catalog[0]["title"]
            rows = [{"query_id": q, "item_id": ids["catalog"][i], "reviews": [{"text": "q " + str(i)}] * 5} for i, q in enumerate(ids["fit"])]
            rows += [{"query_id": q, "item_id": ids["catalog"][100 + i], "reviews": [{"text": "q " + str(100 + i)}] * 5} for i, q in enumerate(ids["dev"])]
            rows += [{"query_id": "synthetic_a" + str(i), "audit_secret": "NEVER_DECODE", "item_id": "NEVER_DECODE", "reviews": "NEVER_DECODE"} for i in range(2)]
            for name, v in (("catalog.json", catalog), ("train_gold.json", rows)):
                (data / name).write_bytes(canonical(v))
            originals = json.loads
            def guard_audit(raw, *a, **kw):
                if isinstance(raw, str) and raw.lstrip().startswith("{") and '"audit_secret"' in raw: raise AssertionError("audit object decoded")
                return originals(raw, *a, **kw)
            json.loads = guard_audit
            try: selected = selected_train(data / "train_gold.json", set(ids["fit"]) | set(ids["dev"]))
            finally: json.loads = originals
            check(len(selected) == 22)
            reject(lambda: selected_train(data / "train_gold.json", {"missing_synthetic"}))
            docs_text, query_text, gold = select_texts(catalog, selected, ids)
            check(np.array_equal(gold["fit"], g) and gold["dev"].tolist() == [100, 101])
            reject(lambda: select_texts(catalog[::-1], selected, ids))
            np.save(root / REL["fit_vectors"], qvec, allow_pickle=False); np.save(root / REL["catalog_vectors"], dvec, allow_pickle=False)
            pool = np.empty((20, 600), np.int32); pool[:, :400] = sparse; pool[:, 400:] = np.arange(200)
            srank = np.full(pool.shape, -1, np.int32); srank[:, :400] = np.arange(400)
            with (root / REL["sparse_pack"]).open("xb") as f:
                np.savez(f, pool=pool, sparse_rank=srank, query_ids=ids["fit"],
                         word_rank=np.array(["FORBIDDEN_UNUSED"]), category_rank=np.array(["FORBIDDEN_UNUSED"]),
                         first100=np.array(["FORBIDDEN_UNUSED"]), top32=np.array(["FORBIDDEN_UNUSED"]))
            pp = np.broadcast_to(np.arange(599, -1, -1, dtype=np.int32), (2, 600)).copy(); ps = np.ones(pp.shape, np.float32)
            check(parent_top50(pp, ps)[0].tolist() == list(range(599, 549, -1)))
            with (root / REL["parent_pack"]).open("xb") as f: np.savez(f, pool=pp, scores=ps, query_ids=ids["dev"])
            metadata = {"version": 1, "model": {"id": MODEL, "revision": REVISION}, "files": {}}
            for name in SMALL_ASSETS:
                (tokdir / name).write_bytes(("synthetic public asset " + name).encode())
                metadata["files"][name] = {k: record(tokdir / name)[k] for k in ("size", "sha256")}
            metadata["files"]["model.safetensors"] = {"size": WEIGHTS_SIZE, "sha256": WEIGHTS_SHA}
            metadata_path = tokdir / "model_metadata.json"; metadata_path.write_bytes(canonical(metadata))
            globals()["MODEL_METADATA_FP"] = fingerprint(metadata); globals()["MODEL_METADATA_SHA"] = sha(metadata_path)
            def fake_loader(directory, body):
                ff = model_metadata(body)
                for name in SMALL_ASSETS: verified(Path(directory) / name, ff[name]["sha256"], ff[name]["size"])
                return FakeTokenizer(), {"fresh_L12": True, "special_ids": SPECIAL.copy(), "vocab_size": 30522,
                     "assets": {n: ff[n] for n in SMALL_ASSETS}, "model_metadata_sha256": fingerprint(body)}
            globals()["load_tokenizer"] = fake_loader
            seal = {"e5_meta": {"policy": {"fine_tuned_here": False}, "model": "intfloat/e5-base-v2",
                    "revision": "f52bf8ec8c7124536f0efb74aca902b2995e5bcd", "weights_sha256": "d0d559c47d5f71b1d280b13b62a2657f3e3bc70c0786f9ab91a36545e6a8f693",
                    "order_sha256": {s: LEGACY_ALIGNMENT[s + "_order_sha256"] for s in ids}}}
            (root / REL["seal"]).write_bytes(canonical(seal))
            sm = {"kind": "frozen_swc_rank_pack_v1", "gold_used_for_generation": False, "heldout_labels_used": False, "audit_used": False,
                  "generation_receipt": {"fit_model": "selected_parent_checkpoints_no_refit_no_gold_injection"},
                  "files": {"fit.npz": {k: record(root / REL["sparse_pack"])[k] for k in ("size", "sha256")}},
                  "split_proof": {"order_sha256": {"products": LEGACY_ALIGNMENT["catalog_order_sha256"], "fit": LEGACY_ALIGNMENT["fit_order_sha256"]}}}
            (root / REL["sparse_manifest"]).write_bytes(canonical(sm))
            proof = {"query_order_sha256": LEGACY_ALIGNMENT["dev_order_sha256"], "score_dtype": "float32", "pool_width": 600,
                     "pack": {k: record(root / REL["parent_pack"])[k] for k in ("size", "sha256")}, "frozen_component_replay": True,
                     **{k: False for k in ("audit_used", "labels_in_pack", "new_grid_executed", "new_model_fit", "test_used")}}
            (root / REL["parent_receipt"]).write_bytes(canonical(proof))
            globals()["PINS"] = {k: (sha(root / rel), (root / rel).stat().st_size) for k, rel in REL.items()}
            globals()["DATA_SHA"] = {n: sha(data / n) for n in DATA_SHA}
            plan = {"version": 1, "experiment": "independent_five_view_l12_crossattention_v1",
                    "model": {"id": MODEL, "revision": REVISION, "weights_sha256": WEIGHTS_SHA, "weights_size": WEIGHTS_SIZE, "pretrained_relevance_head": True},
                    "training": {"epochs": 2, "negatives": 7, "queries": 18},
                    "packing": {"views": 5, "review_tokens": 128, "document_tokens": 124},
                    "data": {"order_sha256": PINS["order"][0], "audit_used": False}}
            (root / PLAN_NAME).write_bytes(canonical(plan)); globals()["PLAN_SHA"] = sha(root / PLAN_NAME)
            args = SimpleNamespace(root=str(root), data_dir=str(data), tokenizer_dir=str(tokdir), model_metadata=str(metadata_path),
                                   model_metadata_sha=MODEL_METADATA_SHA, output=str(root / "output/prepared"))
            # Wrong-scheme proof metadata must fail BEFORE any output is created,
            # even when its opaque raw hash has been consistently re-pinned.
            for key, bad_json in (("seal", copy.deepcopy(seal)), ("sparse_manifest", copy.deepcopy(sm)), ("parent_receipt", copy.deepcopy(proof))):
                if key == "seal": bad_json["e5_meta"]["order_sha256"]["fit"] = ALIGNMENT["fit_order_sha256"]
                elif key == "sparse_manifest": bad_json["split_proof"]["order_sha256"]["fit"] = ALIGNMENT["fit_order_sha256"]
                else: bad_json["query_order_sha256"] = ALIGNMENT["dev_order_sha256"]
                path = root / REL[key]; original_bytes = path.read_bytes(); original_pin = PINS[key]
                path.write_bytes(canonical(bad_json)); PINS[key] = (sha(path), path.stat().st_size)
                reject(lambda: prepare(args)); check(not Path(args.output).exists())
                path.write_bytes(original_bytes); PINS[key] = original_pin
            result = prepare(args); check(result["prepared"] is True and not result["quality_evaluated"])
            out = Path(args.output); mh = result["manifest_sha256"]
            check(set(p.name for p in out.iterdir()) == {MANIFEST, *FILES.values()})
            # Default load may hash DEV bytes but must never decode DEV arrays.
            original_load = np.load; opened = []
            def spy(path, **kw): opened.append(Path(path).name); return original_load(path, **kw)
            np.load = spy
            try: loaded = load_prepared(out, mh, PLAN_SHA)
            finally: np.load = original_load
            check(opened == ["documents.npz", "fit.npz"] and set(loaded) == {"manifest", "documents", "fit"})
            check(loaded["fit"]["train_negatives"].shape == (2, 18, 7))
            opened.clear(); np.load = spy
            try: dev = load_prepared(out, mh, PLAN_SHA, sections=("dev",))
            finally: np.load = original_load
            check(opened == ["dev.npz"] and dev["dev"]["incumbent_top50"][0, 0] == 599)
            reject(lambda: prepare(args)); reject(lambda: load_prepared(out, "0" * 64, PLAN_SHA))
            reject(lambda: load_prepared(out, mh, "0" * 64)); reject(lambda: load_prepared(out, mh, PLAN_SHA, sections=("test",)))
            reject(lambda: load_prepared(out, mh, PLAN_SHA, sections=("fit", "fit")))
            original_manifest = read(out / MANIFEST)
            check(original_manifest["alignment"] == ALIGNMENT and original_manifest["alignment"] != LEGACY_ALIGNMENT)
            def mhash(body): (out / MANIFEST).write_bytes(canonical(body)); return sha(out / MANIFEST)
            mutations = [("audit_used", True), ("test_used", True), ("quality_evaluated", True), ("heldout_gold_negative_filtering", True),
                         ("gold_injected_in_clean_pool", True), ("source_sha256", "0" * 64), ("order_sha256", "0" * 64),
                         ("model_metadata_raw_sha256", "0" * 64), ("negative_policy", "exclude heldout gold")]
            for key, v in mutations:
                bad = copy.deepcopy(original_manifest); bad[key] = v; reject(lambda bad=bad: load_prepared(out, mhash(bad), PLAN_SHA))
            bad = copy.deepcopy(original_manifest); bad["alignment"]["fit_order_sha256"] = "0" * 64
            reject(lambda: load_prepared(out, mhash(bad), PLAN_SHA))
            bad = copy.deepcopy(original_manifest); bad["model_metadata"]["files"]["tokenizer.json"]["sha256"] = "0" * 64
            reject(lambda: load_prepared(out, mhash(bad), PLAN_SHA))
            mh = mhash(original_manifest)
            # Rehashed malformed payloads must fail semantics, not only byte hashes.
            fit_original = loaded["fit"]; docs_original = loaded["documents"]
            def mutate_array(section, key, value):
                aa = {k: v.copy() for k, v in (fit_original if section == "fit" else docs_original).items()}; aa[key] = value
                with (out / FILES[section]).open("wb") as f: np.savez(f, **aa)
                mm = copy.deepcopy(original_manifest); mm["files"][FILES[section]] = {k: record(out / FILES[section])[k] for k in ("size", "sha256")}
                return mhash(mm)
            arr = fit_original["input_ids"].astype(np.int64); reject(lambda: load_prepared(out, mutate_array("fit", "input_ids", arr), PLAN_SHA))
            arr = fit_original["attention_mask"].copy(); arr[0, 0, 2] = 1
            reject(lambda: load_prepared(out, mutate_array("fit", "attention_mask", arr), PLAN_SHA))
            arr = fit_original["view_valid"].copy(); arr[0, 0] = 0
            reject(lambda: load_prepared(out, mutate_array("fit", "view_valid", arr), PLAN_SHA))
            arr = fit_original["internal_validation"].copy(); arr[0] = 1 - arr[0]
            reject(lambda: load_prepared(out, mutate_array("fit", "internal_validation", arr), PLAN_SHA))
            arr = fit_original["gold_catalog_index"].copy(); arr[0] = 700
            reject(lambda: load_prepared(out, mutate_array("fit", "gold_catalog_index", arr), PLAN_SHA))
            arr = fit_original["clean_top50"].copy(); arr[0, 1] = arr[0, 0]
            reject(lambda: load_prepared(out, mutate_array("fit", "clean_top50", arr), PLAN_SHA))
            arr = fit_original["train_indices"][::-1].copy()
            reject(lambda: load_prepared(out, mutate_array("fit", "train_indices", arr), PLAN_SHA))
            arr = fit_original["train_negatives"].copy(); arr[0, 0, 0] = fit_original["gold_catalog_index"][fit_original["train_indices"][0]]
            reject(lambda: load_prepared(out, mutate_array("fit", "train_negatives", arr), PLAN_SHA))
            # Restore exact payload, then prove all3 hashes apply even dev-only/default.
            with (out / "fit.npz").open("wb") as f: np.savez(f, **fit_original)
            mh = mhash(original_manifest)
            with (out / "dev.npz").open("ab") as f: f.write(b"synthetic corruption")
            reject(lambda: load_prepared(out, mh, PLAN_SHA))
            with (out / "dev.npz").open("wb") as f: np.savez(f, **dev["dev"])
            check(sha(out / "dev.npz") == original_manifest["files"]["dev.npz"]["sha256"])
            # Move payload then remove all original inputs. Source/plan are portable.
            moved = Path(td) / "relocated"; shutil.copytree(out, moved)
            moved_source = Path(td) / "prepare_ce_five_view_v1.py"; moved_source.write_bytes(copied_source.read_bytes())
            shutil.copyfile(root / PLAN_NAME, Path(td) / PLAN_NAME); globals()["__file__"] = str(moved_source)
            shutil.rmtree(root)
            check(set(load_prepared(moved, sha(moved / MANIFEST), PLAN_SHA)) == {"manifest", "documents", "fit"})
            # Own source is pinned, not just an untrusted manifest field.
            moved_source.write_bytes(moved_source.read_bytes() + b"\n# synthetic changed source\n")
            reject(lambda: load_prepared(moved, sha(moved / MANIFEST), PLAN_SHA))
    finally:
        globals().update(saved)
    return {"self_test_passed": True, "checks": checks, "actual_data_used": False, "network_used": False, "gpu_used": False}


class Parser(argparse.ArgumentParser):
    def error(self, message): raise Error(2)


def main(argv=None):
    try:
        p = Parser(description=__doc__); sub = p.add_subparsers(dest="command", required=True, parser_class=Parser)
        s = sub.add_parser("prepare")
        for flag in ("root", "data-dir", "tokenizer-dir", "model-metadata", "model-metadata-sha", "output"):
            s.add_argument("--" + flag, required=True)
        sub.add_parser("self-test"); args = p.parse_args(argv)
        result = self_test() if args.command == "self-test" else prepare(args)
        print(json.dumps(result, sort_keys=True, allow_nan=False)); return 0
    except Exception as e:
        code = e.code if isinstance(e, Error) else 7
        print(json.dumps({"error_code": code, "error_type": type(e).__name__})); return code


if __name__ == "__main__": raise SystemExit(main())
