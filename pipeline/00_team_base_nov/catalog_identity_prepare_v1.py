"""Private catalog field-pair/FIT-only preparation. No model/DEV/TEST/network.

prepare --data-dir RELEASE --order-npz ORDER --order-sha SHA --tokenizer-dir LOCAL
 --parent-prepared-dir B5 --parent-prepared-sha SHA --output NEW
load_prepared(directory, expected_sha, sections=('catalog','fit')) is portable.
No original paths are exported. The sealed order NPZ is hashed WHOLE (including
opaque held-out ID-member bytes); ONLY products_ids/fit_ids are decoded. No
held-out query content/labels, DEV, TEST or audit input is opened.
"""
from __future__ import annotations
import argparse
from collections import Counter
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
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
MODEL = "intfloat/e5-base-v2"
REVISION = "f52bf8ec8c7124536f0efb74aca902b2995e5bcd"
CATALOG_SHA = "8862de3da0ad211eae04beff4dfeecabbc4ba68a346e014b63670bb9362f440d"
ORDER_SHA = "ea184bafcecd6e712cf7df1adeafdd455c72724793ffe703d5157e069f2061a4"
ORDER_SIZE = 2261042
PARENT_SHA = "b5e8a5b91bac66f56b0a6870d85c9ef5076caaa81c6dbd972b545fa7e9295be9"
PARENT_SIZE = 8115
PARENT_SOURCE_SHA = "757b2763128090fa555e18f353e0c91d15658d09e618c254a3a2a69a54cebeef"
FIT_SHA = "3746640329c4cac37caa479a2b87882443368e88f2b93e4959151a0d01177ea1"
FIT_SIZE = 126242292
COUNTS = {"catalog": 50000, "fit": 16000, "train": 14400, "validation": 1600}
ALIGNMENT = {"catalog_order_sha256": "459ccd01263a4c495b765bd0968e172255e3b6e4e811a242f79f838544c32758",
             "fit_order_sha256": "991195a8ba3f2cf4a2e91c0a9d6303963b38d3ae4f53c8294b716d1acc16b67f"}
ASSETS = {
    "config.json": ("01cc39aa39538a8179aa131c8a16adc03b506c92009f091502e4eb0c702f5f78", 650),
    "tokenizer.json": ("d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66", 711396),
    "tokenizer_config.json": ("ae83fa6ca0333117ff12606020af925d648667ef70d92ff7f27d781ba0ca4544", 314),
    "special_tokens_map.json": ("b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3", 125),
    "vocab.txt": ("07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3", 231508),
}
PACKING = {"a_length": 128, "b_length": 256, "d_length": 512, "query_length": 512,
    "native_special_count": 4, "a_fields": ["title", "store"], "b_fields": ["features", "description"],
    "body_policy": "remove_full_normalized_header_word_sequences_preserve_other_text",
    "a_truncation": "head_tail_ceil_floor", "b_truncation": "head_tail_ceil_floor",
    "d_content": "a_head_tail124_then_stripped_b_head_tail_remaining508", "query": "five101_head51_tail50_then_native_query",
    "word_policy": "ASCII_alnum_casefold_no_unicode_span_reindex",
    "ssl_min_a_words": 4, "ssl_min_b_words": 32,
    "ssl_alias_policy": "exclude_all_raw_normalized_body_and_native_a_b_duplicate_members",
    "product_alias_policy": "exact_native_d_ids", "no_dev": True, "no_test": True}
MANIFEST = "catalog_identity_prepared.json"
FILES = {"catalog": "catalog.npz", "fit": "fit.npz"}


class Error(Exception):
    def __init__(self, code=7): self.code = code


def need(v, code=7):
    if not v: raise Error(code)


def canonical(x): return json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
def fingerprint(x): return hashlib.sha256(canonical(x)).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""): h.update(block)
    return h.hexdigest()


def record(path): return {"sha256": sha(path), "size": Path(path).stat().st_size}


def valid_sha(value): return type(value) is str and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def verify(path, digest, size=None):
    p = Path(path); need(p.is_file() and not p.is_symlink() and valid_sha(digest))
    if size is not None: need(p.stat().st_size == size)
    result = record(p); need(result["sha256"] == digest); return result


def read(path):
    need(Path(path).stat().st_size <= 2 << 20, 3)
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def atomic_json(path, value):
    p = Path(path); tmp = p.with_name(p.name + ".partial"); need(not p.exists() and not tmp.exists(), 4)
    with tmp.open("xb") as f: f.write(canonical(value) + b"\n"); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, p)


def atomic_npz(path, **arrays):
    p = Path(path); tmp = p.with_name(p.name + ".partial"); need(not p.exists() and not tmp.exists(), 4)
    with tmp.open("xb") as f: np.savez(f, **arrays); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, p)


def emit(**values):
    need(all(type(v) in (int, float) and math.isfinite(v) for v in values.values()), 6)
    print(json.dumps(values, sort_keys=True, allow_nan=False), flush=True)


def text(value):
    if value is None: return ""
    if isinstance(value, str): return value
    if isinstance(value, list): return " ".join(text(v) for v in value)
    if isinstance(value, dict): return " ".join(text(v) for v in value.values())
    return str(value)


def words(value): return [m.group().lower() for m in re.finditer(r"[A-Za-z0-9]+", text(value))]


def strip_literal_headers(body, title, store):
    """Root probe's normalized word-sequence removal, preserving retained text.

    No model/entity inference; only complete title/store sequences are removed.
    Recompute spans after title removal so store matches the resulting body.
    """
    result = text(body)
    for phrase in (title, store):
        wanted = words(phrase)
        if not wanted: continue
        tokens = list(re.finditer(r"[A-Za-z0-9]+", result)); spans = []; i = 0
        while i <= len(tokens) - len(wanted):
            if [m.group().lower() for m in tokens[i:i + len(wanted)]] == wanted:
                spans.append((tokens[i].start(), tokens[i + len(wanted) - 1].end())); i += len(wanted)
            else: i += 1
        for start, end in reversed(spans): result = result[:start] + " " + result[end:]
    return " ".join(result.split())


def head_tail(ids, length):
    return ids if len(ids) <= length else ids[:(length + 1) // 2] + ids[-(length // 2):]


def native(ids, length, prefix):
    content = head_tail(ids, length - 4)
    row = np.zeros(length, np.int32); mask = np.zeros(length, np.uint8)
    values = [101, *prefix, *content, 102]; row[:len(values)] = values; mask[:len(values)] = 1
    return row, mask


def group_keys(keys):
    mapping = {}; out = np.empty(len(keys), np.int32)
    for i, key in enumerate(keys): out[i] = mapping.setdefault(key, len(mapping))
    return out


def duplicate_members(keys, eligible):
    counts = Counter(keys[i] for i in np.flatnonzero(eligible))
    return np.array([bool(eligible[i]) and counts[key] > 1 for i, key in enumerate(keys)], dtype=np.uint8)


def load_tokenizer(directory):
    for name, (digest, size) in ASSETS.items(): verify(Path(directory) / name, digest, size)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(directory, local_files_only=True, use_fast=True)
    need(tok.is_fast and tok.vocab_size == 30522 and tok.cls_token_id == 101 and tok.sep_token_id == 102 and tok.pad_token_id == 0)
    prefixes = {name: tok(name + ": ", add_special_tokens=False)["input_ids"] for name in ("passage", "query")}
    need(prefixes == {"passage": [6019, 1024], "query": [23032, 1024]})
    return tok, prefixes


def tokenize_fields(rows, tokenizer, prefixes):
    n = len(rows); output = {}
    for name, length in (("a", 128), ("b", 256), ("d", 512)):
        output[name + "_ids"] = np.zeros((n, length), np.int32)
        output[name + "_mask"] = np.zeros((n, length), np.uint8)
    eligible = np.zeros(n, np.uint8); raw_b = []; keys_a = []; keys_b = []; keys_d = []
    for start in range(0, n, 128):
        fields = []
        for row in rows[start:start + 128]:
            title, store = text(row.get("title")), text(row.get("store"))
            a = title + " " + store
            b = strip_literal_headers([row.get("features"), row.get("description")], title, store)
            fields.append((a, b, a + " " + b))
            eligible[start + len(fields) - 1] = int(len(words(a)) >= 4 and len(words(b)) >= 32)
            raw_b.append(" ".join(words(b)))
        encoded = tokenizer([v for row in fields for v in row], add_special_tokens=False,
            truncation=False, padding=False, return_attention_mask=False)["input_ids"]
        need(len(encoded) == 3 * len(fields))
        for j, row in enumerate(fields):
            for k, (name, length) in enumerate((("a", 128), ("b", 256), ("d", 512))):
                ids = encoded[j * 3 + k]
                need(type(ids) is list and all(type(i) is int and 0 < i < 30522 for i in ids))
                if name == "d":
                    anchor = head_tail(encoded[j * 3], 124)
                    ids = anchor + head_tail(encoded[j * 3 + 1], 508 - len(anchor))
                    need(len(ids) > 0)
                output[name + "_ids"][start + j], output[name + "_mask"][start + j] = native(ids, length, prefixes["passage"])
    for i in range(n):
        keys_a.append(output["a_ids"][i].tobytes()); keys_b.append(output["b_ids"][i].tobytes())
        keys_d.append(output["d_ids"][i].tobytes())
    raw_duplicate = duplicate_members(raw_b, eligible); a_duplicate = duplicate_members(keys_a, eligible); b_duplicate = duplicate_members(keys_b, eligible)
    output["ssl_eligible"] = (eligible.astype(bool) & ~raw_duplicate.astype(bool) & ~a_duplicate.astype(bool) & ~b_duplicate.astype(bool)).astype(np.uint8)
    output["product_alias"] = group_keys(keys_d)
    stats = {"word_eligible": int(eligible.sum()), "raw_body_duplicate_members": int(raw_duplicate.sum()),
        "native_a_duplicate_members": int(a_duplicate.sum()), "native_b_duplicate_members": int(b_duplicate.sum()),
        "ssl_eligible": int(output["ssl_eligible"].sum()), "product_alias_groups": int(output["product_alias"].max()) + 1}
    return output, stats


def pack_query(content, attention, prefix):
    need(content.dtype == np.int32 and attention.dtype == np.uint8 and content.shape == attention.shape
         and content.ndim == 3 and content.shape[1:] == (5, 192))
    need(bool(((attention == 0) | (attention == 1)).all()) and not bool((np.diff(attention.astype(np.int8), axis=-1) > 0).any()))
    need(not bool(content[attention == 0].any()) and bool(((content >= 0) & (content < 30522)).all()))
    ids = np.zeros((len(content), 512), np.int32); masks = np.zeros_like(ids, np.uint8)
    for row in range(len(content)):
        body = []
        for view in range(5): body.extend(head_tail(content[row, view, :int(attention[row, view].sum())].tolist(), 101))
        need(len(body) > 0); seq = [101, *prefix, *body, 102]; need(len(seq) <= 509)
        ids[row, :len(seq)] = seq; masks[row, :len(seq)] = 1
    return ids, masks


def split_flags(gold, counts=None):
    c = COUNTS if counts is None else counts
    unique = np.unique(gold); held = np.random.default_rng(42).choice(unique, math.ceil(.1 * len(unique)), replace=False)
    flags = np.isin(gold, held).astype(np.uint8)
    need(int(flags.sum()) == c["validation"] and int((flags == 0).sum()) == c["train"])
    need(not np.isin(gold[flags == 0], gold[flags == 1]).any())
    return flags


def validate_native(ids, mask, shape, prefix):
    need(ids.dtype == np.int32 and ids.shape == shape and mask.dtype == np.uint8 and mask.shape == shape)
    need(bool(((ids >= 0) & (ids < 30522)).all()) and bool(((mask == 0) | (mask == 1)).all()))
    lengths = mask.sum(1)
    need(np.array_equal(mask, (np.arange(shape[1])[None, :] < lengths[:, None]).astype(np.uint8)))
    need(bool((lengths >= 4).all()) and not bool(ids[mask == 0].any()))
    need(bool((ids[:, 0] == 101).all()) and bool((ids[:, 1:3] == prefix).all()))
    need(bool((ids[np.arange(shape[0]), lengths - 1] == 102).all()))


def validate(section, arrays, manifest, counts=None):
    c = COUNTS if counts is None else counts
    if section == "catalog":
        need(set(arrays) == {"a_ids", "a_mask", "b_ids", "b_mask", "d_ids", "d_mask", "ssl_eligible", "product_alias"})
        for name, length in (("a", 128), ("b", 256), ("d", 512)):
            validate_native(arrays[name + "_ids"], arrays[name + "_mask"], (c["catalog"], length), [6019, 1024])
        e, alias = arrays["ssl_eligible"], arrays["product_alias"]
        need(e.dtype == np.uint8 and e.shape == (c["catalog"],) and bool(((e == 0) | (e == 1)).all()))
        need(alias.dtype == np.int32 and alias.shape == e.shape and bool(((alias >= 0) & (alias < c["catalog"])).all()))
        need(int(e.sum()) == manifest["catalog_stats"]["ssl_eligible"])
        need(np.array_equal(alias, group_keys([row.tobytes() for row in arrays["d_ids"]])))
        for name in ("a", "b"):
            keys = [row.tobytes() for row in arrays[name + "_ids"]]
            need(not duplicate_members(keys, e).any())
    else:
        need(section == "fit" and set(arrays) == {"query_ids", "query_mask", "gold", "internal_validation", "pool"})
        validate_native(arrays["query_ids"], arrays["query_mask"], (c["fit"], 512), [23032, 1024])
        gold, flags, pools = arrays["gold"], arrays["internal_validation"], arrays["pool"]
        need(gold.dtype == np.int32 and gold.shape == (c["fit"],) and bool(((gold >= 0) & (gold < c["catalog"])).all()))
        need(flags.dtype == np.uint8 and np.array_equal(flags, split_flags(gold, c)))
        need(pools.dtype == np.int32 and pools.shape == (c["fit"], 50) and bool(((pools >= -1) & (pools < c["catalog"])).all()))


def load_prepared(directory, expected_sha, sections=("catalog", "fit")):
    root = Path(directory); verify(root / MANIFEST, expected_sha); m = read(root / MANIFEST)
    need(m["kind"] == "catalog_identity_prepared_v1" and m["version"] == 1 and m["source_sha256"] == sha(__file__))
    need(m["counts"] == COUNTS and m["packing"] == PACKING and m["alignment"] == ALIGNMENT)
    need(m["model"] == MODEL and m["revision"] == REVISION and m["parent_prepared_sha256"] == PARENT_SHA)
    need(m["tokenizer_assets"] == {k: {"sha256": v[0], "size": v[1]} for k, v in ASSETS.items()})
    need(m["prefixes"] == {"passage": [6019, 1024], "query": [23032, 1024]})
    need(all(m.get(k) is False for k in ("dev_accessed", "test_accessed", "audit_accessed", "model_weights_read", "quality_evaluated")))
    need(set(m["files"]) == set(FILES.values()) and type(sections) in (tuple, list) and len(set(sections)) == len(sections)
         and set(sections) <= set(FILES))
    result = {"manifest": m}
    for section in sections:
        rec = m["files"][FILES[section]]; verify(root / FILES[section], rec["sha256"], rec["size"])
        with np.load(root / FILES[section], allow_pickle=False) as z: arrays = {k: z[k] for k in z.files}
        validate(section, arrays, m); result[section] = arrays
    return result


def prepare(args):
    need(args.order_sha == ORDER_SHA and args.parent_prepared_sha == PARENT_SHA)
    root, parent = Path(args.data_dir), Path(args.parent_prepared_dir)
    paths = {"catalog": root / "catalog.json", "order": Path(args.order_npz), "parent": parent / "multiview_prepared.json", "fit": parent / "fit.npz"}
    records = {"catalog": verify(paths["catalog"], CATALOG_SHA), "order": verify(paths["order"], ORDER_SHA, ORDER_SIZE),
        "parent": verify(paths["parent"], PARENT_SHA, PARENT_SIZE), "fit": verify(paths["fit"], FIT_SHA, FIT_SIZE)}
    m = read(paths["parent"]); need(m["source_sha256"] == PARENT_SOURCE_SHA)
    need(all(m["alignment"][k] == v for k, v in ALIGNMENT.items()))
    need(m["files"]["fit.npz"] == {"sha256": FIT_SHA, "size": FIT_SIZE})
    with np.load(paths["order"], allow_pickle=False) as z: product_ids, fit_ids = z["products_ids"].astype(str), z["fit_ids"].astype(str)
    need(product_ids.shape == (COUNTS["catalog"],) and fit_ids.shape == (COUNTS["fit"],))
    need(fingerprint(product_ids.tolist()) == ALIGNMENT["catalog_order_sha256"] and fingerprint(fit_ids.tolist()) == ALIGNMENT["fit_order_sha256"])
    rows = json.loads(paths["catalog"].read_bytes()); need(type(rows) is list and len(rows) == COUNTS["catalog"])
    need([str(r["item_id"]) for r in rows] == product_ids.tolist())
    tokenizer, prefixes = load_tokenizer(args.tokenizer_dir)
    catalog, stats = tokenize_fields(rows, tokenizer, prefixes); del rows, product_ids, fit_ids
    # Read ONLY FIT content/labels/flags/clean pool, never parent DEV/audit/TEST.
    with np.load(paths["fit"], allow_pickle=False) as z:
        query, mask = pack_query(z["input_ids"], z["attention_mask"], prefixes["query"])
        fit = {"query_ids": query, "query_mask": mask, "gold": z["gold"].copy(),
               "internal_validation": z["internal_validation"].copy(), "pool": z["pool"].copy()}
    manifest = {"version": 1, "kind": "catalog_identity_prepared_v1", "source_sha256": sha(__file__),
        "counts": COUNTS, "packing": PACKING, "model": MODEL, "revision": REVISION, "alignment": ALIGNMENT,
        "parent_prepared_sha256": PARENT_SHA, "prefixes": prefixes, "catalog_stats": stats,
        "tokenizer_assets": {k: {"sha256": v[0], "size": v[1]} for k, v in ASSETS.items()},
        "inputs": records, "order_proof_scope": {"whole_npz_raw_hash_verified": True,
            "members_decoded": ["products_ids", "fit_ids"], "other_members_decoded": False},
        "dev_accessed": False, "test_accessed": False, "audit_accessed": False, "model_weights_read": False, "quality_evaluated": False}
    validate("catalog", catalog, manifest); validate("fit", fit, manifest)
    need(all(record(paths[k]) == rec for k, rec in records.items()))
    out = Path(args.output); need(not out.exists(), 4); out.mkdir(parents=True)
    atomic_npz(out / FILES["catalog"], **catalog); atomic_npz(out / FILES["fit"], **fit)
    manifest["files"] = {name: record(out / name) for name in FILES.values()}
    atomic_json(out / MANIFEST, manifest)
    return {"prepared": 1, "catalog": COUNTS["catalog"], "fit": COUNTS["fit"], "ssl_eligible": stats["ssl_eligible"]}


def self_test():
    from collections import defaultdict
    checks = 0
    def check(value):
        nonlocal checks
        need(value, 99); checks += 1
    def reject(fn):
        try: fn()
        except Error: check(True)
        else: check(False)
    check(strip_literal_headers("A - B, useful data A B! StoreZ extra", "a b", "storez") == ", useful data ! extra")
    check(strip_literal_headers("prefix abcdef suffix", "abc", "") == "prefix abcdef suffix")
    check(strip_literal_headers("İİİ Acme Widget Pro tail", "Acme Widget", "") == "İİİ Pro tail")
    check(words("İİİ Acme") == ["acme"])
    check(text(["a", ["b", None], {"c": "d"}]) == "a b  d")
    check(head_tail(list(range(10)), 5) == [0, 1, 2, 8, 9])
    x, m = native(list(range(200, 500)), 128, [6019, 1024])
    validate_native(x[None], m[None], (1, 128), [6019, 1024]); check(m.sum() == 128 and x[-1] == 102)
    q = np.tile(np.arange(1000, 1192, dtype=np.int32), (2, 5, 1)); qm = np.ones_like(q, np.uint8)
    qi, qa = pack_query(q, qm, [23032, 1024]); check(qa.sum() == 2 * 509 and qi[0, 54] == 1142)
    validate_native(qi, qa, (2, 512), [23032, 1024]); check(True)
    reject(lambda: pack_query(np.zeros_like(q), np.zeros_like(qm), [23032, 1024]))
    check(duplicate_members([b"a", b"a", b"b"], np.ones(3, np.uint8)).tolist() == [1, 1, 0])
    check(group_keys([b"a", b"b", b"a"]).tolist() == [0, 1, 0])
    class FakeTokenizer:
        def __init__(self): self.vocab = defaultdict(lambda: 200 + len(self.vocab))
        def __call__(self, texts, **kw):
            return {"input_ids": [[self.vocab[w] for w in words(t)] for t in texts]}
    body = " ".join("b" + str(i) for i in range(40))
    rows = [{"title": "item unique alpha one", "store": "s", "features": body, "description": "tail1"},
            {"title": "item unique beta two", "store": "s", "features": body, "description": "tail1"},
            {"title": "item unique gamma three", "store": "s", "features": body, "description": "tail3"}]
    arrays, stats = tokenize_fields(rows, FakeTokenizer(), {"passage": [6019, 1024]})
    check(stats["word_eligible"] == 3 and stats["raw_body_duplicate_members"] == 2 and stats["ssl_eligible"] == 1)
    check(arrays["ssl_eligible"].tolist() == [0, 0, 1])
    long_title = " ".join("title" + str(i) for i in range(300))
    long_body = " ".join("body" + str(i) for i in range(700))
    longer, _ = tokenize_fields([{"title": long_title, "features": long_body}], FakeTokenizer(), {"passage": [6019, 1024]})
    check(np.array_equal(longer["a_ids"][0, 3:127], longer["d_ids"][0, 3:127]))
    check(longer["d_mask"][0].sum() == 512)
    counts = {"catalog": 3, "fit": 20, "train": 18, "validation": 2}
    validate("catalog", arrays, {"catalog_stats": stats}, counts); check(True)
    bad = {k: v.copy() for k, v in arrays.items()}; bad["product_alias"][2] = bad["product_alias"][0]
    reject(lambda: validate("catalog", bad, {"catalog_stats": stats}, counts))
    gold = np.arange(20, dtype=np.int32); flags = split_flags(gold, {"train": 18, "validation": 2})
    check(flags.sum() == 2 and not np.isin(gold[flags == 0], gold[flags == 1]).any())
    with tempfile.TemporaryDirectory(prefix="catalog_prepare_fabricated_") as td:
        path = Path(td) / "record.json"; atomic_json(path, {"synthetic": 1})
        check(verify(path, sha(path))["size"] > 0); reject(lambda: atomic_json(path, {})); reject(lambda: verify(path, "0" * 64))
    emit(self_test=1, checks=checks, actual_data=0, model_assets=0, network=0)


def main(argv=None):
    class Parser(argparse.ArgumentParser):
        def error(self, message): raise Error(2)
    p = Parser(description=__doc__); sub = p.add_subparsers(dest="command", required=True); sub.add_parser("self-test")
    r = sub.add_parser("prepare")
    for key in ("data-dir", "order-npz", "order-sha", "tokenizer-dir", "parent-prepared-dir", "parent-prepared-sha", "output"):
        r.add_argument("--" + key, required=True)
    try:
        args = p.parse_args(argv)
        if args.command == "self-test": self_test()
        else: emit(**prepare(args))
        return 0
    except Exception as e:
        code = getattr(e, "code", 8); code = code if type(code) is int else 8
        emit(error=code); return code


if __name__ == "__main__": raise SystemExit(main())
