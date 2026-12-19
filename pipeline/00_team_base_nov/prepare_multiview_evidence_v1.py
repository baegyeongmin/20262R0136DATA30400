"""Private FIT/DEV multiview content preparation; source/synthetic only.

No model, GPU, network, TEST, audit fields, CSV, training or quality evaluation.
Runtime loader hashes three payloads and decodes requested sections only. Its
only project dependency is frozen8b source; no old plan/data path is opened.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import numpy as np

sys.dont_write_bytecode = True
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
BASE_SHA = "8b226962371053274759aebbe26fdf88ac1797f6827e2ac3794b9d04f15459c9"
PARENT_SHA = "6e0f157460be947daba49a702fa39957f6e44a05505ac0fb0c1fcb17fb7c755a"
PARENT_PLAN_SHA = "74e928b00961adc4d9716665dc4bee8c02031d6ee6c533d562ddbd1443451d2f"
ORDER_SHA = "ea184bafcecd6e712cf7df1adeafdd455c72724793ffe703d5157e069f2061a4"
ORDER_SIZE = 2261042
SPARSE_SHA = "7e151d4af84514eb8c29c95d7d0df56ebb128de703a1319e9d22c34909861801"
SPARSE_SIZE = 162497764
SPARSE_MANIFEST_SHA = "f1a1e2526e803c19a233c7ab3b8ba9141249668e9bfa3db3060325757a9f967f"
COUNTS = {"catalog": 50000, "fit": 16000, "dev": 2000, "internal_train": 14400, "internal_validation": 1600}
MANIFEST = "multiview_prepared.json"
FILES = {n: n + ".npz" for n in ("documents", "fit", "dev")}
SPECIAL = {"pad": 0, "cls": 101, "sep": 102, "unk": 100, "mask": 103}
PACKING = {"content_only": True, "native_specials_injected": False, "prefixes_injected": False,
 "views": 5, "query_length": 192, "query_truncation": "head96_tail96", "bundle_length": 256,
 "bundle_quotas": [52, 51, 51, 51, 51], "bundle_truncation": "ceil_head_floor_tail",
 "bundle_separators": False, "document_chunks": 3, "document_length": 252,
 "anchor_fields": ["title", "store"], "anchor_length": 48, "anchor_truncation": "head48",
 "body_fields": ["features", "description"], "body_length": 204,
 "body_starts": "0,floor(max(0,L-204)/2),max(0,L-204)", "duplicate_chunks": "zero_invalid_after_first",
 "all_empty_query_or_document": "reject"}
ASSETS = {
 "config.json": {"size": 650, "sha256": "01cc39aa39538a8179aa131c8a16adc03b506c92009f091502e4eb0c702f5f78"},
 "tokenizer.json": {"size": 711396, "sha256": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"},
 "tokenizer_config.json": {"size": 314, "sha256": "ae83fa6ca0333117ff12606020af925d648667ef70d92ff7f27d781ba0ca4544"},
 "special_tokens_map.json": {"size": 125, "sha256": "b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3"},
 "vocab.txt": {"size": 231508, "sha256": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3"}}
DATA_SHA = {"catalog.json": "8862de3da0ad211eae04beff4dfeecabbc4ba68a346e014b63670bb9362f440d",
 "train_gold.json": "8802f520f524f430ab796fc15ab14bb6acc6f6d0c414573faf5258798df4c80c"}
REL = {"order": "output/kaggle_20261123/split_proof/order.npz",
 "sparse": "output/kaggle_20261123/swc_rank_pack/fit.npz",
 "sparse_manifest": "output/kaggle_20261123/swc_rank_pack/rank_pack.json"}


class Error(Exception):
    def __init__(self, code=7): self.code = code


def need(v, code=7):
    if not v: raise Error(code)


def canonical(v): return json.dumps(v, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
def fingerprint(v): return hashlib.sha256(canonical(v)).hexdigest()
def valid_sha(v): return type(v) is str and len(v) == 64 and all(c in "0123456789abcdef" for c in v)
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


def evidence(r):
    need(type(r) is dict and set(r) == {"name", "size", "sha256"} and type(r["name"]) is str and r["name"] not in ("", ".", ".."))
    need("/" not in r["name"] and "\\" not in r["name"] and type(r["size"]) is int and r["size"] > 0 and valid_sha(r["sha256"]))


def base_module():
    path = Path(__file__).with_name("prepare_ce_five_view_v1.py"); verify(path, BASE_SHA)
    name = "_multiview_frozen_base_" + BASE_SHA
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path); need(spec is not None and spec.loader is not None)
        m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m)
    m = sys.modules[name]; need(sha(m.__file__) == BASE_SHA); return m


def tokenizer_proof():
    return {"model": "intfloat/e5-base-v2", "revision": "f52bf8ec8c7124536f0efb74aca902b2995e5bcd",
            "vocab_size": 30522, "special_ids": dict(SPECIAL), "assets": ASSETS, "fresh_content_tokenization": True,
            "model_weights_read": False}


def load_tokenizer(directory):
    for name, r in ASSETS.items(): verify(Path(directory) / name, r["sha256"], r["size"])
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(directory, local_files_only=True, use_fast=True)
    need(tok.is_fast and tok.vocab_size == 30522 and {k: getattr(tok, k + "_token_id") for k in SPECIAL} == SPECIAL)
    return tok


def encode_batch(texts, tokenizer):
    result = tokenizer(texts, add_special_tokens=False, truncation=False, padding=False, return_attention_mask=False)["input_ids"]
    need(len(result) == len(texts) and all(type(row) is list and all(type(t) is int and 0 < t < 30522 for t in row) for row in result))
    return result


def head_tail(tokens, length):
    if len(tokens) <= length: return tokens[:]
    head = (length + 1) // 2; tail = length // 2
    return tokens[:head] + tokens[-tail:] if tail else tokens[:head]


def tokenize_queries(views, tokenizer, batch=128):
    need(all(type(row) is list and len(row) == 5 and all(type(t) is str for t in row) for row in views))
    n = len(views); ids = np.zeros((n, 5, 192), np.int32); mask = np.zeros(ids.shape, np.uint8)
    bundles = np.zeros((n, 256), np.int32); bundle_mask = np.zeros(bundles.shape, np.uint8)
    for start in range(0, n, batch):
        subset = views[start:start + batch]; tokens = encode_batch([t for row in subset for t in row], tokenizer)
        for j in range(len(subset)):
            combined = []
            for v in range(5):
                raw = tokens[j * 5 + v]; packed = head_tail(raw, 192)
                ids[start + j, v, :len(packed)] = packed; mask[start + j, v, :len(packed)] = 1
                combined.extend(head_tail(raw, PACKING["bundle_quotas"][v]))
            bundles[start + j, :len(combined)] = combined; bundle_mask[start + j, :len(combined)] = 1
    valid = (mask.sum(-1) > 0).astype(np.uint8); need((valid.sum(1) > 0).all())
    return {"input_ids": ids, "attention_mask": mask, "view_valid": valid, "bundle_ids": bundles, "bundle_mask": bundle_mask}


def tokenize_documents(catalog, tokenizer, batch=128):
    n = len(catalog); ids = np.zeros((n, 3, 252), np.int32); mask = np.zeros(ids.shape, np.uint8); valid = np.zeros((n, 3), np.uint8)
    for start in range(0, n, batch):
        rows = catalog[start:start + batch]
        anchors = encode_batch([" ".join(str(row.get(k, "")) for k in ("title", "store")) for row in rows], tokenizer)
        # Body excludes title/store: never accidentally duplicate the anchor.
        bodies = encode_batch([" ".join(str(row.get(k, "")) for k in ("features", "description")) for row in rows], tokenizer)
        for j, (anchor, body) in enumerate(zip(anchors, bodies)):
            anchor = anchor[:48]; last = max(0, len(body) - 204); seen = set()
            for c, offset in enumerate((0, last // 2, last)):
                packed = anchor + body[offset:offset + 204]; identity = tuple(packed)
                if not packed or identity in seen: continue
                seen.add(identity); ids[start + j, c, :len(packed)] = packed
                mask[start + j, c, :len(packed)] = 1; valid[start + j, c] = 1
    need((valid.sum(1) > 0).all() and (valid[:, 0] == 1).all())
    return {"input_ids": ids, "attention_mask": mask, "view_valid": valid}


def validate_content(ids, mask, shape):
    need(ids.dtype == np.int32 and ids.shape == shape and mask.dtype == np.uint8 and mask.shape == shape)
    need(((ids >= 0) & (ids < 30522)).all() and ((mask == 0) | (mask == 1)).all())
    need((ids[mask == 0] == 0).all() and (ids[mask == 1] > 0).all() and not (np.diff(mask.astype(np.int8), axis=-1) > 0).any())


def validate_indices(a, shape):
    need(a.dtype == np.int32 and a.shape == shape and ((a >= 0) & (a < COUNTS["catalog"])).all())
    if a.ndim == 2: need(all(len(set(row.tolist())) == shape[1] for row in a))


def validate_arrays(section, a, manifest, base):
    if section == "documents":
        need(set(a) == {"input_ids", "attention_mask", "view_valid"})
        validate_content(a["input_ids"], a["attention_mask"], (COUNTS["catalog"], 3, 252))
        v = a["view_valid"]
        need(v.dtype == np.uint8 and v.shape == (COUNTS["catalog"], 3) and np.array_equal(v, (a["attention_mask"].sum(-1) > 0).astype(np.uint8)))
        need((v.sum(1) > 0).all() and (v[:, 0] == 1).all())
        for row, valid in zip(a["input_ids"], v):
            real = [x.tobytes() for x, good in zip(row, valid) if good]; need(len(set(real)) == len(real))
        return
    expected = {"input_ids", "attention_mask", "view_valid", "bundle_ids", "bundle_mask", "gold", "pool"}
    if section == "fit": expected |= {"internal_validation", "lexical400"}
    need(set(a) == expected); n = COUNTS[section]
    validate_content(a["input_ids"], a["attention_mask"], (n, 5, 192))
    validate_content(a["bundle_ids"], a["bundle_mask"], (n, 256))
    v = a["view_valid"]
    need(v.dtype == np.uint8 and v.shape == (n, 5) and np.array_equal(v, (a["attention_mask"].sum(-1) > 0).astype(np.uint8)))
    need((v.sum(1) > 0).all() and (a["bundle_mask"].sum(1) > 0).all())
    # Bundle quotas <=192 mean its exact head/tail can be recovered from the
    # saved192 content; no raw source text is needed for semantic validation.
    for i in range(n):
        tokens = []
        for view, quota in enumerate(PACKING["bundle_quotas"]):
            raw = a["input_ids"][i, view, :int(a["attention_mask"][i, view].sum())].tolist()
            tokens.extend(head_tail(raw, quota))
        need(a["bundle_ids"][i, :len(tokens)].tolist() == tokens and int(a["bundle_mask"][i].sum()) == len(tokens))
    validate_indices(a["gold"], (n,)); validate_indices(a["pool"], (n, 50))
    need(base.array_sha(a["gold"]) == manifest["gold_sha256"][section])
    if section == "fit":
        validate_indices(a["lexical400"], (n, 400))
        need(a["internal_validation"].dtype == np.uint8 and np.array_equal(a["internal_validation"], base.internal_split(a["gold"])))
        need(base.split_proof(a["gold"], a["internal_validation"]) == manifest["internal_split"])


def load_prepared(input_dir, expected_sha, sections=("documents", "fit", "dev")):
    root = Path(input_dir); verify(root / MANIFEST, expected_sha); base = base_module(); m = read(root / MANIFEST)
    need(type(sections) in (tuple, list) and len(set(sections)) == len(sections) and set(sections) <= set(FILES))
    need(m["version"] == 1 and m["kind"] == "multiview_evidence_prepared_v1" and m["source_sha256"] == sha(__file__))
    need(m["parent_source_sha256"] == BASE_SHA and m["parent_prepared_sha256"] == PARENT_SHA and m["parent_plan_sha256"] == PARENT_PLAN_SHA)
    need(m["counts"] == COUNTS and m["packing"] == PACKING and m["tokenizer"] == tokenizer_proof())
    need(m["order_sha256"] == ORDER_SHA and m["alignment"] == base.ALIGNMENT and m["legacy_alignment"] == base.LEGACY_ALIGNMENT)
    need(all(m[k] is False for k in ("audit_used", "test_used", "quality_evaluated", "gold_injected", "model_weights_read")))
    need(m["pool_policy"] == {"fit": "parent_clean50", "dev": "parent_incumbent50", "lexical400": "FIT_sparse_first400_only"})
    need(set(m["inputs"]) == {"base", "parent", "parent_documents", "parent_fit", "parent_dev", "order", "sparse", "sparse_manifest", *DATA_SHA, *ASSETS})
    need(set(m["source_paths"]) == set(m["inputs"]) and all(type(p) is str and p for p in m["source_paths"].values()))
    for r in m["inputs"].values(): evidence(r)
    for key, h in (("base", BASE_SHA), ("parent", PARENT_SHA), ("order", ORDER_SHA), ("sparse", SPARSE_SHA), ("sparse_manifest", SPARSE_MANIFEST_SHA)):
        need(m["inputs"][key]["sha256"] == h)
    for name, h in DATA_SHA.items(): need(m["inputs"][name]["sha256"] == h)
    for name, r in ASSETS.items(): need({k: m["inputs"][name][k] for k in ("size", "sha256")} == r)
    need(set(m["files"]) == set(FILES.values()) and set(m["gold_sha256"]) == {"fit", "dev"} and all(valid_sha(v) for v in m["gold_sha256"].values()))
    for name, r in m["files"].items():
        need(set(r) == {"size", "sha256"} and type(r["size"]) is int and r["size"] > 0 and valid_sha(r["sha256"]))
        verify(root / name, r["sha256"], r["size"])
    result = {"manifest": m}
    for section in sections:
        with np.load(root / FILES[section], allow_pickle=False) as z: a = {k: z[k] for k in z.files}
        validate_arrays(section, a, m, base); result[section] = a
    if "fit" in result and "dev" in result: need(not np.isin(np.unique(result["fit"]["gold"]), np.unique(result["dev"]["gold"])).any())
    return result


def prepare(args):
    root = Path(args.root).resolve(); data = Path(args.data_dir).resolve(); parent = Path(args.parent_prepared_dir).resolve()
    output = Path(args.output).absolute(); base = base_module()
    need(not output.exists() and not any(p.is_symlink() for p in (output, *output.parents)), 4)
    output = output.resolve(); need(output.is_relative_to(root / "output") and output != root / "output", 4)
    need(args.parent_prepared_sha == PARENT_SHA)
    paths = {k: root / rel for k, rel in REL.items()}
    paths.update(base=Path(base.__file__), parent=parent / base.MANIFEST)
    paths.update({"parent_" + k: parent / (k + ".npz") for k in ("documents", "fit", "dev")})
    paths.update({name: data / name for name in DATA_SHA}); paths.update({name: Path(args.tokenizer_dir).resolve() / name for name in ASSETS})
    need(not any(output.is_relative_to(p) or p.is_relative_to(output) for p in paths.values()), 4)
    verify(paths["parent"], PARENT_SHA)
    # The old plan is consulted ONLY by this CPU parent validation. New runtime
    # loader never calls oldload or reads an old plan/source-data path.
    old = base.load_prepared(parent, PARENT_SHA, PARENT_PLAN_SHA, sections=("fit", "dev"))
    records = {k: record(p) for k, p in paths.items()}
    for name in ("documents", "fit", "dev"):
        need({k: records["parent_" + name][k] for k in ("size", "sha256")} == old["manifest"]["files"][name + ".npz"])
    for name, h in DATA_SHA.items(): need(records[name]["sha256"] == h)
    verify(paths["order"], ORDER_SHA, ORDER_SIZE); verify(paths["sparse"], SPARSE_SHA, SPARSE_SIZE)
    verify(paths["sparse_manifest"], SPARSE_MANIFEST_SHA)
    order = base.read_order(paths["order"])
    alignment = {s + "_order_sha256": base.fingerprint(a.tolist()) for s, a in order.items()}
    legacy = {s + "_order_sha256": base.legacy_signature(a.tolist()) for s, a in order.items()}
    need(alignment == base.ALIGNMENT == old["manifest"]["alignment"] and legacy == base.LEGACY_ALIGNMENT)
    sm = read(paths["sparse_manifest"])
    need(sm["kind"] == "frozen_swc_rank_pack_v1" and all(sm[k] is False for k in ("audit_used", "gold_used_for_generation", "heldout_labels_used")))
    need(sm["files"]["fit.npz"] == {k: records["sparse"][k] for k in ("size", "sha256")})
    need(sm["split_proof"]["order_sha256"]["products"] == legacy["catalog_order_sha256"] and sm["split_proof"]["order_sha256"]["fit"] == legacy["fit_order_sha256"])
    selected = base.selected_train(paths["train_gold.json"], set(order["fit"]) | set(order["dev"]))
    catalog = read(paths["catalog.json"]); unused_docs, queries, labels = base.select_texts(catalog, selected, order); del unused_docs, selected
    for section in ("fit", "dev"): need(np.array_equal(labels[section], old[section]["gold_catalog_index"]))
    tokenizer = load_tokenizer(args.tokenizer_dir)
    documents = tokenize_documents(catalog, tokenizer); del catalog
    arrays = {s: tokenize_queries(queries[s], tokenizer) for s in ("fit", "dev")}; del queries
    arrays["documents"] = documents
    for section in ("fit", "dev"):
        arrays[section]["gold"] = old[section]["gold_catalog_index"].copy()
        arrays[section]["pool"] = old[section]["clean_top50" if section == "fit" else "incumbent_top50"].copy()
    arrays["fit"]["internal_validation"] = old["fit"]["internal_validation"].copy()
    with np.load(paths["sparse"], allow_pickle=False) as z:
        sparse_pool = z["pool"]
        need(sparse_pool.dtype == np.int32 and sparse_pool.shape == (COUNTS["fit"], 600) and np.array_equal(z["query_ids"].astype(str), order["fit"]))
        ranks = z["sparse_rank"][:, :400]
        need(np.array_equal(ranks, np.broadcast_to(np.arange(400), ranks.shape)))
        arrays["fit"]["lexical400"] = sparse_pool[:, :400].copy()
    m = {"version": 1, "kind": "multiview_evidence_prepared_v1", "source_sha256": sha(__file__), "parent_source_sha256": BASE_SHA,
         "parent_prepared_sha256": PARENT_SHA, "parent_plan_sha256": PARENT_PLAN_SHA, "order_sha256": ORDER_SHA,
         "counts": dict(COUNTS), "packing": PACKING, "tokenizer": tokenizer_proof(), "alignment": alignment, "legacy_alignment": legacy,
         "inputs": records, "source_paths": {k: str(p) for k, p in paths.items()},
         "gold_sha256": {s: base.array_sha(arrays[s]["gold"]) for s in ("fit", "dev")},
         "internal_split": base.split_proof(arrays["fit"]["gold"], arrays["fit"]["internal_validation"]),
         "pool_policy": {"fit": "parent_clean50", "dev": "parent_incumbent50", "lexical400": "FIT_sparse_first400_only"},
         **{k: False for k in ("audit_used", "test_used", "quality_evaluated", "gold_injected", "model_weights_read")}}
    for section, a in arrays.items(): validate_arrays(section, a, m, base)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".multiview_prepare_", dir=output.parent) as td:
        temporary = Path(td)
        for section, a in arrays.items():
            with (temporary / FILES[section]).open("xb") as f: np.savez(f, **a); f.flush(); os.fsync(f.fileno())
        m["files"] = {name: {k: record(temporary / name)[k] for k in ("size", "sha256")} for name in FILES.values()}
        (temporary / MANIFEST).write_bytes(canonical(m) + b"\n")
        load_prepared(temporary, sha(temporary / MANIFEST))
        need(all(record(paths[k]) == r for k, r in records.items()))
        output.mkdir()
        for name in (*FILES.values(), MANIFEST): os.link(temporary / name, output / name)
    return {"prepared": True, "catalog": COUNTS["catalog"], "fit": COUNTS["fit"], "dev": COUNTS["dev"],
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
        except Exception as e:
            if isinstance(e, (Error, AssertionError, ValueError, KeyError, OSError)) or type(e).__name__ == "Error": check(True)
            else: raise
        else: raise AssertionError("expected synthetic rejection")
    class FakeTokenizer:
        def __call__(self, texts, **kwargs):
            need(kwargs == dict(add_special_tokens=False, truncation=False, padding=False, return_attention_mask=False))
            return {"input_ids": [[int(v) for v in t.split()] for t in texts]}
    names = ("COUNTS", "PARENT_SHA", "ORDER_SHA", "ORDER_SIZE", "SPARSE_SHA", "SPARSE_SIZE", "SPARSE_MANIFEST_SHA", "DATA_SHA", "ASSETS", "__file__", "load_tokenizer")
    saved = {k: globals()[k] for k in names}; module_name = "_multiview_frozen_base_" + BASE_SHA
    previous_module = sys.modules.get(module_name)
    try:
        globals()["COUNTS"] = {"catalog": 700, "fit": 20, "dev": 2, "internal_train": 18, "internal_validation": 2}
        tokenizer = FakeTokenizer(); long_review = " ".join(str(i) for i in range(2000, 2600))
        q = tokenize_queries([[long_review] * 5, ["200", "", "201", "202", "203"]], tokenizer)
        check(q["input_ids"][0, 0].tolist() == list(range(2000, 2096)) + list(range(2504, 2600)))
        expected_bundle = []
        for quota in (52, 51, 51, 51, 51): expected_bundle += head_tail(list(range(2000, 2600)), quota)
        check(q["bundle_ids"][0].tolist() == expected_bundle and int(q["bundle_mask"][0].sum()) == 256)
        check(q["view_valid"][1].tolist() == [1, 0, 1, 1, 1] and q["bundle_ids"][1, :4].tolist() == [200, 201, 202, 203])
        reject(lambda: tokenize_queries([[""] * 5], tokenizer))
        reject(lambda: tokenize_queries([["200"] * 4], tokenizer))
        row = {"title": " ".join(str(i) for i in range(200, 280)), "store": "281",
               "features": " ".join(str(i) for i in range(300, 800)), "description": ""}
        doc = tokenize_documents([row], tokenizer)
        check(doc["view_valid"].tolist() == [[1, 1, 1]])
        for c, offset in enumerate((0, 148, 296)):
            check(doc["input_ids"][0, c].tolist() == list(range(200, 248)) + list(range(300 + offset, 504 + offset)))
        short = tokenize_documents([{"title": "200", "features": "400"}], tokenizer)
        check(short["view_valid"].tolist() == [[1, 0, 0]] and not short["input_ids"][0, 1:].any() and not short["attention_mask"][0, 1:].any())
        repeated = tokenize_documents([{"title": "200", "features": " ".join(["400"] * 500)}], tokenizer)
        check(repeated["view_valid"].tolist() == [[1, 0, 0]])
        reject(lambda: tokenize_documents([{}], tokenizer))
        check(head_tail([1, 2, 3, 4], 3) == [1, 2, 4])
        with tempfile.TemporaryDirectory(prefix="multiview_source_synthetic_") as td:
            root = Path(td) / "project"; root.mkdir(); data = root / "provided_synthetic"; data.mkdir(); assets = root / "public_synthetic"; assets.mkdir()
            source = Path(saved["__file__"]); (root / source.name).write_bytes(source.read_bytes())
            (root / "prepare_ce_five_view_v1.py").write_bytes(source.with_name("prepare_ce_five_view_v1.py").read_bytes())
            globals()["__file__"] = str(root / source.name); sys.modules.pop(module_name, None); base = base_module()
            for rel in REL.values(): (root / rel).parent.mkdir(parents=True, exist_ok=True)
            base.COUNTS = dict(COUNTS)
            ids = {"catalog": np.array(["synthetic_p" + str(i) for i in range(700)]),
                   "fit": np.array(["synthetic_q" + str(i) for i in range(20)]), "dev": np.array(["synthetic_v0", "synthetic_v1"])}
            base.ALIGNMENT = {s + "_order_sha256": base.fingerprint(a.tolist()) for s, a in ids.items()}
            base.LEGACY_ALIGNMENT = {s + "_order_sha256": base.legacy_signature(a.tolist()) for s, a in ids.items()}
            check(all(base.ALIGNMENT[k] != base.LEGACY_ALIGNMENT[k] for k in base.ALIGNMENT))
            with (root / REL["order"]).open("xb") as f:
                np.savez(f, products_ids=ids["catalog"], fit_ids=ids["fit"], dev_ids=ids["dev"],
                         audit_ids=np.array([{"FORBIDDEN": True}], dtype=object), test_ids=np.array([{"FORBIDDEN": True}], dtype=object))
            globals()["ORDER_SHA"] = sha(root / REL["order"]); globals()["ORDER_SIZE"] = (root / REL["order"]).stat().st_size
            base.ORDER_SHA, base.ORDER_SIZE = ORDER_SHA, ORDER_SIZE
            catalog = [{"item_id": p, "title": str(200 + i), "store": "", "features": "400", "description": ""} for i, p in enumerate(ids["catalog"])]
            catalog[0].update({k: v for k, v in row.items()})
            rows = [{"query_id": key, "item_id": ids["catalog"][i], "reviews": [{"text": long_review if i == 0 else str(1000 + i)}] * 5} for i, key in enumerate(ids["fit"])]
            rows += [{"query_id": key, "item_id": ids["catalog"][100 + i], "reviews": [{"text": str(1500 + i)}] * 5} for i, key in enumerate(ids["dev"])]
            rows += [{"query_id": "synthetic_a" + str(i), "audit_secret": True, "item_id": "FORBIDDEN", "reviews": "FORBIDDEN"} for i in range(2)]
            for name, body in (("catalog.json", catalog), ("train_gold.json", rows)): (data / name).write_bytes(canonical(body))
            globals()["DATA_SHA"] = {n: sha(data / n) for n in DATA_SHA}
            fake_assets = {}
            for name in ASSETS:
                (assets / name).write_bytes(("synthetic_" + name).encode()); fake_assets[name] = {k: record(assets / name)[k] for k in ("size", "sha256")}
            globals()["ASSETS"] = fake_assets
            def fake_tokenizer(directory):
                for name, r in ASSETS.items(): verify(Path(directory) / name, r["sha256"], r["size"])
                return tokenizer
            globals()["load_tokenizer"] = fake_tokenizer
            gold = np.arange(20, dtype=np.int32); flags = base.internal_split(gold)
            parent = root / "parent_synthetic"; parent.mkdir()
            for name in ("documents", "fit", "dev"): (parent / (name + ".npz")).write_bytes(("opaque validated parent " + name).encode())
            parent_manifest = {"alignment": base.ALIGNMENT, "files": {name + ".npz": {k: record(parent / (name + ".npz"))[k] for k in ("size", "sha256")} for name in ("documents", "fit", "dev")}}
            (parent / base.MANIFEST).write_bytes(canonical(parent_manifest)); globals()["PARENT_SHA"] = sha(parent / base.MANIFEST)
            clean50 = np.broadcast_to(np.arange(50, dtype=np.int32), (20, 50)).copy()
            parent50 = np.broadcast_to(np.arange(149, 99, -1, dtype=np.int32), (2, 50)).copy()
            old = {"manifest": parent_manifest, "fit": {"gold_catalog_index": gold, "internal_validation": flags, "clean_top50": clean50},
                   "dev": {"gold_catalog_index": np.array([100, 101], np.int32), "incumbent_top50": parent50}}
            parent_calls = []
            def fake_parent_load(path, expected, expected_plan, sections):
                need(Path(path) == parent and expected == PARENT_SHA and expected_plan == PARENT_PLAN_SHA and sections == ("fit", "dev"))
                parent_calls.append(True); return old
            base.load_prepared = fake_parent_load
            lexical = np.broadcast_to(np.arange(699, 299, -1, dtype=np.int32), (20, 400)).copy()
            sp = np.column_stack((lexical, np.broadcast_to(np.arange(200, dtype=np.int32), (20, 200))))
            ranks = np.full(sp.shape, -1, np.int32); ranks[:, :400] = np.arange(400)
            with (root / REL["sparse"]).open("xb") as f:
                np.savez(f, pool=sp, sparse_rank=ranks, query_ids=ids["fit"],
                         word_rank=np.array([{"FORBIDDEN": True}], dtype=object), category_rank=np.array([{"FORBIDDEN": True}], dtype=object),
                         first100=np.array([{"FORBIDDEN": True}], dtype=object), top32=np.array([{"FORBIDDEN": True}], dtype=object))
            globals()["SPARSE_SHA"] = sha(root / REL["sparse"]); globals()["SPARSE_SIZE"] = (root / REL["sparse"]).stat().st_size
            sm = {"kind": "frozen_swc_rank_pack_v1", "audit_used": False, "gold_used_for_generation": False, "heldout_labels_used": False,
                  "files": {"fit.npz": {k: record(root / REL["sparse"])[k] for k in ("size", "sha256")}},
                  "split_proof": {"order_sha256": {"products": base.LEGACY_ALIGNMENT["catalog_order_sha256"], "fit": base.LEGACY_ALIGNMENT["fit_order_sha256"]}}}
            (root / REL["sparse_manifest"]).write_bytes(canonical(sm)); globals()["SPARSE_MANIFEST_SHA"] = sha(root / REL["sparse_manifest"])
            args = SimpleNamespace(root=str(root), data_dir=str(data), tokenizer_dir=str(assets), parent_prepared_dir=str(parent),
                                   parent_prepared_sha=PARENT_SHA, output=str(root / "output/prepared"))
            original_json = json.loads
            def audit_guard(raw, *a, **kw):
                if isinstance(raw, str) and raw.lstrip().startswith("{") and '"audit_secret"' in raw: raise AssertionError("audit object decoded")
                return original_json(raw, *a, **kw)
            json.loads = audit_guard
            try: result = prepare(args)
            finally: json.loads = original_json
            check(result["prepared"] and len(parent_calls) == 1)
            out = Path(args.output); mh = result["manifest_sha256"]
            check(set(p.name for p in out.iterdir()) == {MANIFEST, *FILES.values()})
            original_load = np.load; opened = []
            def spy(path, **kw): opened.append(Path(path).name); return original_load(path, **kw)
            np.load = spy
            try: loaded = load_prepared(out, mh, sections=("documents", "fit"))
            finally: np.load = original_load
            check(opened == ["documents.npz", "fit.npz"] and set(loaded) == {"manifest", "documents", "fit"})
            dev = load_prepared(out, mh, sections=("dev",))["dev"]
            check(np.array_equal(loaded["fit"]["pool"], clean50) and np.array_equal(loaded["fit"]["lexical400"], lexical))
            check(np.array_equal(dev["pool"], parent50) and "lexical400" not in dev and "internal_validation" not in dev)
            check(np.array_equal(loaded["fit"]["gold"], gold) and np.array_equal(loaded["fit"]["internal_validation"], flags))
            reject(lambda: prepare(args)); reject(lambda: load_prepared(out, "0" * 64)); reject(lambda: load_prepared(out, mh, sections=("test",)))
            original_manifest = read(out / MANIFEST)
            def manifest_hash(body): (out / MANIFEST).write_bytes(canonical(body)); return sha(out / MANIFEST)
            for key, v in (("audit_used", True), ("test_used", True), ("quality_evaluated", True), ("gold_injected", True),
                           ("model_weights_read", True), ("source_sha256", "0" * 64), ("parent_source_sha256", "0" * 64), ("parent_prepared_sha256", "0" * 64)):
                bad = copy.deepcopy(original_manifest); bad[key] = v; reject(lambda bad=bad: load_prepared(out, manifest_hash(bad)))
            bad = copy.deepcopy(original_manifest); bad["alignment"] = bad["legacy_alignment"]
            reject(lambda: load_prepared(out, manifest_hash(bad)))
            bad = copy.deepcopy(original_manifest); bad["packing"]["body_fields"] = ["title", "store", "features", "description"]
            reject(lambda: load_prepared(out, manifest_hash(bad)))
            bad = copy.deepcopy(original_manifest); bad["tokenizer"]["assets"]["vocab.txt"]["sha256"] = "0" * 64
            reject(lambda: load_prepared(out, manifest_hash(bad)))
            def malformed(section, key, value):
                original = loaded[section] if section != "dev" else dev
                a = {k: v.copy() for k, v in original.items()}; a[key] = value
                with (out / FILES[section]).open("wb") as f: np.savez(f, **a)
                m = copy.deepcopy(original_manifest); m["files"][FILES[section]] = {k: record(out / FILES[section])[k] for k in ("size", "sha256")}
                return manifest_hash(m)
            a = loaded["fit"]["bundle_ids"].copy(); a[0, 0] += 1
            reject(lambda: load_prepared(out, malformed("fit", "bundle_ids", a)))
            a = loaded["fit"]["attention_mask"].copy(); a[1, 0, 2] = 1
            reject(lambda: load_prepared(out, malformed("fit", "attention_mask", a)))
            a = loaded["fit"]["input_ids"].astype(np.int64)
            reject(lambda: load_prepared(out, malformed("fit", "input_ids", a)))
            a = loaded["fit"]["lexical400"].copy(); a[0, 1] = a[0, 0]
            reject(lambda: load_prepared(out, malformed("fit", "lexical400", a)))
            a = loaded["fit"]["internal_validation"].copy(); a[0] = 1 - a[0]
            reject(lambda: load_prepared(out, malformed("fit", "internal_validation", a)))
            a = loaded["fit"]["gold"].copy(); a[0] = 700
            reject(lambda: load_prepared(out, malformed("fit", "gold", a)))
            with (out / "fit.npz").open("wb") as f: np.savez(f, **loaded["fit"])
            a = loaded["documents"]["view_valid"].copy(); a[1, 1] = 1
            reject(lambda: load_prepared(out, malformed("documents", "view_valid", a)))
            a = loaded["documents"]["input_ids"].copy(); a[0, 1] = a[0, 0]
            reject(lambda: load_prepared(out, malformed("documents", "input_ids", a)))
            with (out / "documents.npz").open("wb") as f: np.savez(f, **loaded["documents"])
            mh = manifest_hash(original_manifest)
            with (out / "dev.npz").open("ab") as f: f.write(b"corrupt")
            reject(lambda: load_prepared(out, mh, sections=("fit",)))
            with (out / "dev.npz").open("wb") as f: np.savez(f, **dev)
            # Relocate new payload+two sources ONLY; there is deliberately NO
            # old science plan, parent NPZ, source JSON, tokenizer or old paths.
            moved = Path(td) / "relocated"; shutil.copytree(out, moved); runtime = Path(td) / "runtime"; runtime.mkdir()
            for name in (source.name, "prepare_ce_five_view_v1.py"): (runtime / name).write_bytes((root / name).read_bytes())
            globals()["__file__"] = str(runtime / source.name); shutil.rmtree(root); sys.modules.pop(module_name, None); base = base_module()
            base.COUNTS = dict(COUNTS); base.ALIGNMENT = original_manifest["alignment"]; base.LEGACY_ALIGNMENT = original_manifest["legacy_alignment"]
            check(set(load_prepared(moved, sha(moved / MANIFEST))) == {"manifest", "documents", "fit", "dev"})
            check(not (runtime / "GPU_CE_FIVE_VIEW_V1_PLAN.json").exists())
            (runtime / source.name).write_bytes((runtime / source.name).read_bytes() + b"\n#changed\n")
            reject(lambda: load_prepared(moved, sha(moved / MANIFEST)))
    finally:
        globals().update(saved); sys.modules.pop(module_name, None)
        if previous_module is not None: sys.modules[module_name] = previous_module
    return {"self_test_passed": True, "checks": checks, "actual_data_used": False, "network_used": False, "gpu_used": False}


class Parser(argparse.ArgumentParser):
    def error(self, message): raise Error(2)


def main(argv=None):
    try:
        p = Parser(description=__doc__); sub = p.add_subparsers(dest="command", required=True, parser_class=Parser); s = sub.add_parser("prepare")
        for flag in ("root", "data-dir", "tokenizer-dir", "parent-prepared-dir", "parent-prepared-sha", "output"): s.add_argument("--" + flag, required=True)
        sub.add_parser("self-test"); args = p.parse_args(argv)
        result = self_test() if args.command == "self-test" else prepare(args); print(json.dumps(result, sort_keys=True)); return 0
    except Exception as e:
        code = e.code if isinstance(e, Error) else 7; print(json.dumps({"error_code": code, "error_type": type(e).__name__})); return code


if __name__ == "__main__": raise SystemExit(main())
