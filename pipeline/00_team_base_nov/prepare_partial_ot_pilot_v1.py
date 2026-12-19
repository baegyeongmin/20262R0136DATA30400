"""Root-only preparation of a portable FIT-TRAIN partial-OT pilot (no Torch).

prepare --views-dir V --prepared-dir B5 --policy-source D54.py --output-dir NEW
self-test uses fabricated arrays only. Original DEV/TEST files are never opened.
"""
from __future__ import annotations
import argparse
import ast
import errno
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import zipfile

os.environ.update(OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", NUMEXPR_NUM_THREADS="2")
sys.dont_write_bytecode = True
import numpy as np

POLICY_SHA = "d54d9ef8e194b0b0cd6d834e85c386a052f9edfb09a3105919d60121a59f214a"
VIEWS_KERNEL = "pure30101/data304-frozen-views-20261125/2"
VIEWS_MANIFEST_SHA = "3afb9910017536928440500d97f25a60082f75d408faa0e7f9a847a28d076a3a"
VIEWS_FILES = {
    "catalog_chunk_vectors.npy": ("8545d9355c86194bb9b9ff464ec59e2b8e0c90cca0369922dc704ed456a5e1e1", 230400128),
    "fit_review_vectors.npy": ("7e657cca64d79fc8a8ed7791c83ca3b0f4e7a3352fd292bdedfbe439de0941e3", 122880128),
}
PREPARED_SHA = "b5e8a5b91bac66f56b0a6870d85c9ef5076caaa81c6dbd972b545fa7e9295be9"
PREPARED_SIZE = 8115
PREPARED_FILES = {
    "documents.npz": ("c4321d93d8216f411dff28bd9bcda6e69508fbe0c767ac15f753011140fed558", 189150784),
    "fit.npz": ("3746640329c4cac37caa479a2b87882443368e88f2b93e4959151a0d01177ea1", 126242292),
}
PREPARER_SHA = "757b2763128090fa555e18f353e0c91d15658d09e618c254a3a2a69a54cebeef"
ENCODER_SHA = "91da5d2e9539317f521801865dc0cd795708729a98c3ad3b183eca9c234f5348"
MODEL_ID = "intfloat/e5-base-v2"
MODEL_REVISION = "f52bf8ec8c7124536f0efb74aca902b2995e5bcd"
MODEL_WEIGHTS_SHA = "d0d559c47d5f71b1d280b13b62a2657f3e3bc70c0786f9ab91a36545e6a8f693"
MODEL_CONFIG_SHA = "01cc39aa39538a8179aa131c8a16adc03b506c92009f091502e4eb0c702f5f78"
ALIGNMENT = {"catalog_order_sha256": "459ccd01263a4c495b765bd0968e172255e3b6e4e811a242f79f838544c32758",
    "fit_order_sha256": "991195a8ba3f2cf4a2e91c0a9d6303963b38d3ae4f53c8294b716d1acc16b67f",
    "dev_order_sha256": "8218bc08e7467b9c218d78193b017ee02d2d38290c92d542d43fe5edc2db6b0a"}
CATALOG, NFIT, DIM, TRAIN, HELD = 50000, 16000, 768, 2048, 512
MEMBERS = ("catalog_vectors.npy", "query_vectors.npy", "pilot.npz")
MANIFEST = "partial_ot_prepared.json"


class Error(Exception):
    def __init__(self, code=7): self.code = code


def need(v, code=7):
    if not v: raise Error(code)


def canonical(x): return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
def signature(x): return hashlib.sha256(canonical(x)).hexdigest()


def regular(p):
    p = Path(p)
    need(p.is_file() and not any(x.is_symlink() for x in (p, *p.parents)), 3)
    return p


def sha(p):
    h = hashlib.sha256()
    with regular(p).open("rb") as f:
        for b in iter(lambda: f.read(4 << 20), b""): h.update(b)
    return h.hexdigest()


def record(p): return {"sha256": sha(p), "size": Path(p).stat().st_size}


def verify(p, h, size=None):
    r = record(p)
    need(r["sha256"] == h and (size is None or r["size"] == size), 3)
    return r


def read(p):
    regular(p); need(Path(p).stat().st_size <= 2 << 20, 3)
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def subset(x, y):
    need(type(x) is dict)
    for k, v in y.items(): need(k in x and type(x[k]) is type(v) and canonical(x[k]) == canonical(v))


def emit(**x):
    need(all(type(v) in (int, float) and math.isfinite(v) for v in x.values()), 6)
    print(json.dumps(x, sort_keys=True, allow_nan=False), flush=True)


def array_sha(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(canonical({"shape": list(a.shape), "dtype": a.dtype.str}) + b"\n" + a.tobytes()).hexdigest()


def stream_header(f, size, shape, dtype):
    p = f.read(8)
    need(len(p) == 8 and p[:6] == b"\x93NUMPY" and p[6:8] in (b"\x01\x00", b"\x02\x00"), 3)
    width = 2 if p[6] == 1 else 4
    raw = f.read(width); need(len(raw) == width, 3)
    n = int.from_bytes(raw, "little"); need(0 < n <= 4096, 3)
    raw = f.read(n); need(len(raw) == n, 3)
    h = ast.literal_eval(raw.decode("latin1"))
    need(type(h) is dict and set(h) == {"shape", "descr", "fortran_order"}, 3)
    need(type(h["shape"]) is tuple and all(type(i) is int and i >= 0 for i in h["shape"]), 3)
    need(h["shape"] == tuple(shape) and h["fortran_order"] is False and type(h["descr"]) is str, 3)
    need(np.dtype(h["descr"]) == np.dtype(dtype) and not np.dtype(dtype).hasobject, 3)
    need(size == f.tell() + math.prod(shape) * np.dtype(dtype).itemsize, 3)


def numeric_npy(p, shape, dtype):
    with regular(p).open("rb") as f: stream_header(f, Path(p).stat().st_size, shape, dtype)
    return np.load(p, mmap_mode="r", allow_pickle=False)


def selected_npz(p, spec, exact=False):
    with zipfile.ZipFile(regular(p)) as z:
        infos = z.infolist(); need(len({i.filename for i in infos}) == len(infos), 3)
        entries = {i.filename: i for i in infos}
        if exact: need(set(entries) == {k + ".npy" for k in spec}, 3)
        for k, (shape, dtype) in spec.items():
            n = k + ".npy"
            need(n in entries and not entries[n].flag_bits & 1 and entries[n].file_size <= 64 << 20, 3)
            with z.open(n) as f: stream_header(f, entries[n].file_size, shape, dtype)
    with np.load(p, allow_pickle=False) as z: return {k: z[k].copy() for k in spec}


def masks(a, shape):
    need(a.dtype == np.uint8 and a.shape == shape and ((a == 0) | (a == 1)).all() and (a.sum(1) > 0).all(), 6)


def pools(a, catalog):
    need(a.dtype == np.int32 and a.ndim == 2 and ((a >= -1) & (a < catalog)).all(), 6)
    for row in a:
        v = row[row >= 0]
        need(len(v) > 0 and len(np.unique(v)) == len(v) and np.all(row[len(v):] == -1), 6)


def load_policy(p):
    """Execute ONLY three SHA-gated function definitions, never the Torch module."""
    verify(p, POLICY_SHA)
    tree = ast.parse(Path(p).read_text(encoding="utf-8"))
    names = {"internal_flags", "pilot_split", "clean_union"}
    chosen = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    need({n.name for n in chosen} == names, 3)
    ns = {"np": np, "math": math, "need": need}
    exec(compile(ast.Module(body=chosen, type_ignores=[]), "sealed_policy", "exec"), ns)
    return ns


def check_vectors(a, valid):
    for start in range(0, len(a), 256):
        b = np.asarray(a[start:start + 256], dtype=np.float32)
        v = valid[start:start + 256].astype(bool)
        need(np.isfinite(b).all() and (np.linalg.norm(b, axis=-1)[v] > 0).all(), 6)


def write_json(p, x):
    with Path(p).open("xb") as f:
        f.write(canonical(x) + b"\n"); f.flush(); os.fsync(f.fileno())


def prepare(args):
    out = Path(args.output_dir); need(not out.exists(), 4)
    source_sha = sha(__file__)
    policy = load_policy(args.policy_source)
    vd, pd = Path(args.views_dir), Path(args.prepared_dir)
    sources = {}
    def sealed(k, p, h, size=None):
        sources[k] = verify(p, h, size); return p
    vm = read(sealed("views_manifest", vd / "manifest.json", VIEWS_MANIFEST_SHA))
    pm = read(sealed("prepared_manifest", pd / "multiview_prepared.json", PREPARED_SHA, PREPARED_SIZE))
    sources["policy"] = record(args.policy_source)
    subset(vm, {"version": 1, "kind": "multiview_evidence_vectors_v1", "labels_used": False,
        "audit_used": False, "test_used": False, "training": False, "metrics": False})
    ident = vm["identity"]
    need(vm["identity_sha256"] == hashlib.sha256(json.dumps(ident, sort_keys=True, allow_nan=False).encode()).hexdigest())
    subset(ident, {"encoder_sha256": ENCODER_SHA, "preparer_sha256": PREPARER_SHA, "prepared_sha256": PREPARED_SHA})
    subset(ident["model"], {"id": MODEL_ID, "revision": MODEL_REVISION})
    subset(ident["model"]["pins"], {"model.safetensors": MODEL_WEIGHTS_SHA, "config.json": MODEL_CONFIG_SHA})
    subset(pm, {"version": 1, "kind": "multiview_evidence_prepared_v1", "source_sha256": PREPARER_SHA,
        "alignment": ALIGNMENT, "audit_used": False, "test_used": False, "quality_evaluated": False,
        "gold_injected": False, "model_weights_read": False})
    subset(pm["counts"], {"catalog": CATALOG, "fit": NFIT, "internal_train": 14400, "internal_validation": 1600})
    subset(pm["pool_policy"], {"fit": "parent_clean50", "lexical400": "FIT_sparse_first400_only"})
    for n, (h, size) in PREPARED_FILES.items():
        need(pm["files"][n] == {"sha256": h, "size": size}); sealed(n, pd / n, h, size)
    vectors = {}
    for section, n, shape in (("documents", "catalog_chunk_vectors.npy", (CATALOG, 3, DIM)),
                               ("fit", "fit_review_vectors.npy", (NFIT, 5, DIM))):
        h, size = VIEWS_FILES[n]
        subset(vm["arrays"][section], {"file": n, "shape": list(shape), "dtype": "float16", "sha256": h})
        vectors[section] = numeric_npy(sealed(n, vd / n, h, size), shape, "<f2")
    dv = selected_npz(pd / "documents.npz", {"view_valid": ((CATALOG, 3), "u1")})["view_valid"]
    fit = selected_npz(pd / "fit.npz", {"view_valid": ((NFIT, 5), "u1"), "gold": ((NFIT,), "<i4"),
        "pool": ((NFIT, 50), "<i4"), "lexical400": ((NFIT, 400), "<i4"), "internal_validation": ((NFIT,), "u1")})
    masks(dv, (CATALOG, 3)); masks(fit["view_valid"], (NFIT, 5))
    gold, flags = fit["gold"], fit["internal_validation"]
    need(((gold >= 0) & (gold < CATALOG)).all() and array_sha(gold) == pm["gold_sha256"]["fit"])
    need(np.array_equal(flags, policy["internal_flags"](gold)) and flags.sum() == 1600)
    pools(fit["pool"], CATALOG); pools(fit["lexical400"], CATALOG)
    tr, he = policy["pilot_split"](gold, flags)
    rows = np.r_[tr, he].astype(np.int32)
    pool, _ = policy["clean_union"](fit["pool"][rows], fit["lexical400"][rows], CATALOG)
    q = np.asarray(vectors["fit"][rows]); qv = fit["view_valid"][rows]
    check_vectors(vectors["documents"], dv); check_vectors(q, qv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".partial_ot_", dir=out.parent) as td:
        stage = Path(td) / "pack"; stage.mkdir()
        try: os.link(vd / "catalog_chunk_vectors.npy", stage / MEMBERS[0])
        except OSError as e:
            if e.errno != errno.EXDEV: raise
            shutil.copyfile(vd / "catalog_chunk_vectors.npy", stage / MEMBERS[0])
        need(record(stage / MEMBERS[0]) == sources["catalog_chunk_vectors.npy"])
        np.save(stage / MEMBERS[1], q, allow_pickle=False)
        np.savez(stage / MEMBERS[2], document_valid=dv, query_valid=qv, pool=pool, gold=gold[rows],
            split=np.r_[np.zeros(TRAIN, np.uint8), np.ones(HELD, np.uint8)], source_rows=rows)
        paths = {"views_manifest": vd / "manifest.json", "prepared_manifest": pd / "multiview_prepared.json",
            "policy": Path(args.policy_source), **{n: pd / n for n in PREPARED_FILES}, **{n: vd / n for n in VIEWS_FILES}}
        for k, p in paths.items(): need(record(p) == sources[k], 3)
        need(sha(__file__) == source_sha, 3)
        m = {"kind": "partial_ot_prepared_v1", "version": 1, "preparer_sha256": source_sha,
            "policy_sha256": POLICY_SHA, "sources": sources, "alignment": ALIGNMENT,
            "catalog": CATALOG, "queries": TRAIN + HELD, "train": TRAIN, "heldout": HELD, "dim": DIM,
            "pool_width": 450, "sampling": "D54_pilot_split_seed42_original_FIT_TRAIN_only",
            "union": "clean50_then_lexical400_stable_unique_no_gold", "original_dev_used": False,
            "test_used": False, "audit_used": False, "gold_injected": False,
            "missing_gold": "count_as_miss_never_filter", "files": {n: record(stage / n) for n in MEMBERS}}
        m["fingerprint"] = signature(m); write_json(stage / MANIFEST, m)
        need(not out.exists(), 4); os.rename(stage, out)
    emit(prepared=1, queries=TRAIN + HELD, catalog=CATALOG, train=TRAIN, heldout=HELD)


def load_prepared(root, expected_sha, preparer_sha, production=True):
    """Only portable members; source paths are never stored or dereferenced."""
    root = Path(root); verify(root / MANIFEST, expected_sha); m = read(root / MANIFEST)
    fp = m.pop("fingerprint"); need(fp == signature(m)); m["fingerprint"] = fp
    subset(m, {"kind": "partial_ot_prepared_v1", "version": 1, "preparer_sha256": preparer_sha,
        "policy_sha256": POLICY_SHA, "original_dev_used": False, "test_used": False, "audit_used": False,
        "gold_injected": False, "missing_gold": "count_as_miss_never_filter"})
    if production:
        subset(m, {"catalog": CATALOG, "queries": TRAIN + HELD, "train": TRAIN, "heldout": HELD,
            "dim": DIM, "pool_width": 450, "alignment": ALIGNMENT})
        need(m["sources"]["views_manifest"]["sha256"] == VIEWS_MANIFEST_SHA)
        need(m["sources"]["prepared_manifest"] == {"sha256": PREPARED_SHA, "size": PREPARED_SIZE})
        for n, (h, size) in {**VIEWS_FILES, **PREPARED_FILES}.items(): need(m["sources"][n] == {"sha256": h, "size": size})
    need(set(m["files"]) == set(MEMBERS) and {p.name for p in root.iterdir()} == {MANIFEST, *MEMBERS}, 3)
    for n, r in m["files"].items(): need(record(root / n) == r, 3)
    c, q, d, w = m["catalog"], m["queries"], m["dim"], m["pool_width"]
    a = selected_npz(root / MEMBERS[2], {"document_valid": ((c, 3), "u1"), "query_valid": ((q, 5), "u1"),
        "pool": ((q, w), "<i4"), "gold": ((q,), "<i4"), "split": ((q,), "u1"), "source_rows": ((q,), "<i4")}, exact=True)
    masks(a["document_valid"], (c, 3)); masks(a["query_valid"], (q, 5)); pools(a["pool"], c)
    need(((a["gold"] >= 0) & (a["gold"] < c)).all())
    need(np.array_equal(a["split"], np.r_[np.zeros(m["train"], np.uint8), np.ones(m["heldout"], np.uint8)]))
    need(len(np.unique(a["source_rows"])) == q and ((a["source_rows"] >= 0) & (a["source_rows"] < NFIT)).all())
    need(not np.isin(a["gold"][:m["train"]], a["gold"][m["train"]:]).any())
    a["catalog_vectors"] = numeric_npy(root / MEMBERS[0], (c, 3, d), "<f2")
    a["query_vectors"] = numeric_npy(root / MEMBERS[1], (q, 5, d), "<f2")
    return {"manifest": m, **a}


def self_test():
    count = 0
    def ok(v):
        nonlocal count
        need(v); count += 1
    def bad(fn):
        nonlocal count
        try: fn()
        except (Error, ValueError): count += 1; return
        raise Error(10)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "x.npz"
        np.savez(p, view_valid=np.ones((4, 3), np.uint8), forbidden=np.array([object()], object))
        ok(selected_npz(p, {"view_valid": ((4, 3), "u1")})["view_valid"].shape == (4, 3))
        bad(lambda: selected_npz(p, {"view_valid": ((3, 3), "u1")}))
        bad(lambda: selected_npz(p, {"view_valid": ((4, 3), "u1")}, exact=True))
        b = io.BytesIO(); np.save(b, np.zeros((2, 3), np.float16)); raw = b.getvalue()
        stream_header(io.BytesIO(raw), len(raw), (2, 3), "<f2"); ok(True)
        bad(lambda: stream_header(io.BytesIO(raw[:-1]), len(raw) - 1, (2, 3), "<f2"))
        bad(lambda: masks(np.zeros((2, 3), np.uint8), (2, 3)))
        bad(lambda: pools(np.array([[1, 1]], np.int32), 4))
        bad(lambda: pools(np.array([[-1, 2]], np.int32), 4))
        pol = load_policy(Path(__file__).with_name("gpu_foil_review_comparator_pilot_v1.py"))
        gold = np.repeat(np.arange(40, dtype=np.int32), 2); flags = pol["internal_flags"](gold)
        tr, he = pol["pilot_split"](gold, flags, train_n=12, holdout_n=8)
        ok(len(tr) == 12 and len(he) == 8 and not np.isin(gold[tr], gold[he]).any() and not flags[np.r_[tr, he]].any())
        ok(all(np.array_equal(x, y) for x, y in zip((tr, he), pol["pilot_split"](gold, flags, 12, 8))))
        u, _ = pol["clean_union"](np.array([[4, 2, 1]], np.int32), np.array([[2, 0, 3]], np.int32), 5, 6, 1)
        ok(u.tolist() == [[4, 2, 1, 0, 3, -1]])
        bad(lambda: verify(p, "0" * 64))
    emit(checks=count, self_test_passed=1, actual_data=0, network=0, gpu=0)


def main(argv=None):
    parser = argparse.ArgumentParser(); sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("self-test"); p = sub.add_parser("prepare")
    for n in ("views-dir", "prepared-dir", "policy-source", "output-dir"): p.add_argument("--" + n, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "self-test": self_test()
        else: prepare(args)
    except Exception as e:
        emit(error=e.code if isinstance(e, Error) else 6); return 1
    return 0


if __name__ == "__main__": raise SystemExit(main())
