"""Frozen cached incumbent DEV full-rank export. TEST is explicitly deferred.

No training/grid/features/models/labels/network/GPU/CSV. Raw provided values
never print. Source-only self-test uses fabricated temporary payloads only.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import numpy as np

sys.dont_write_bytecode = True
PLAN_SHA = "64189c2c7a55bbc3e8efe1de79d3ed26cf1d5ef4a880c84c843df0ba25df8a8f"
RECIPE_SHA = "724eadcb46fa99fa2767a29fff5fa5199ac8c4cddd01001bccada7ad974b6009"
RECIPE_FP = "daf319ab8f2453492bd58903674fc997c5943972c675dfeba466a441ef41491c"
DEV_PACK_SHA = "4936b0766bc57327fffa1ee1ddd44798702f8d08a275dd7a4c4df30943afeb5c"
DEV_PACK_SIZE = 6984391
DEV_RECEIPT_SHA = "6891f27bf3008e882cf904ad14d78209917df28fc17774f2063bdcd95abd55a3"
ORDER_SHA = "ea184bafcecd6e712cf7df1adeafdd455c72724793ffe703d5157e069f2061a4"
ORDER_SIZE = 2261042
MATH_SHA = "62393a8868efca056436eef1ceb29a2e7820b1ce7ce9fa4848850c386b99f113"
NDEV, CATALOG, DEPTH = 2000, 50000, 600
REL = {"plan": "COLBERT_FIXED_RRF_PLAN.json", "recipe": "gpu_runs/continue_e5_kaggle_v1/recipe.json",
       "pack": "output/kaggle_20261123/meta_constituents/cont_fused_dev.npz",
       "receipt": "output/kaggle_20261123/meta_constituents/cont_fused_dev_receipt.json",
       "order": "output/kaggle_20261123/split_proof/order.npz", "math": "gpu_late_fusion.py"}


class Error(Exception):
    def __init__(self, code=7): self.code = code


def need(value, code=7):
    if not value: raise Error(code)


def encoded(value): return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
def fingerprint(value): return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(4 << 20), b""): h.update(b)
    return h.hexdigest()


def regular(path):
    p = Path(path); need(p.is_file() and not any(x.is_symlink() for x in (p, *p.parents)), 2); return p


def verify(path, expected, size=None):
    p = regular(path); need(sha(p) == expected and (size is None or p.stat().st_size == size))
    return {"name": p.name, "size": p.stat().st_size, "sha256": expected}


def rank_cached(pool, scores):
    need(isinstance(pool, np.ndarray) and pool.dtype.kind in "iu" and pool.shape == (NDEV, DEPTH))
    need(isinstance(scores, np.ndarray) and scores.dtype == np.float32 and scores.shape == pool.shape)
    valid = pool >= 0; need(bool((pool >= -1).all() and (pool < CATALOG).all()))
    count = valid.sum(1); need(bool((count >= 10).all() and (count <= DEPTH).all()))
    need(bool(np.isfinite(scores[valid]).all() and np.isneginf(scores[~valid]).all()))
    need(all(len(set(row[row >= 0].tolist())) == int(n) for row, n in zip(pool, count)))
    # This is the frozen glf.fuse descending stable sort; unlike k=600 fuse,
    # retain allowed -1 padding instead of asserting all600 entries are valid.
    order = np.argsort(-np.where(valid, scores, -np.inf), axis=1, kind="stable")
    ranked = np.take_along_axis(pool, order, 1).astype(np.int32)
    need(bool(((ranked >= 0) == (np.arange(DEPTH)[None, :] < count[:, None])).all()))
    return ranked, count.astype(np.uint16)


def export(args):
    need(args.split == "dev", 4)  # TEST cache replay is a separately commissioned phase.
    root = Path(args.root).resolve(); need(root.is_dir() and not root.is_symlink(), 2)
    output = Path(args.output_dir).absolute()
    need(not output.exists() and not any(p.is_symlink() for p in (output, *output.parents)), 4)
    output = output.resolve(); need(output != root / "output" and output.is_relative_to(root / "output"), 2)
    paths = {k: root / v for k, v in REL.items()}
    need(not any(output.is_relative_to(p) or p.is_relative_to(output) for p in paths.values()), 2)
    expected = {"plan": PLAN_SHA, "recipe": RECIPE_SHA, "pack": DEV_PACK_SHA,
                "receipt": DEV_RECEIPT_SHA, "order": ORDER_SHA, "math": MATH_SHA}
    records = {REL[k]: verify(p, expected[k], DEV_PACK_SIZE if k == "pack" else ORDER_SIZE if k == "order" else None)
               for k, p in paths.items()}
    plan = json.loads(paths["plan"].read_bytes()); recipe = json.loads(paths["recipe"].read_bytes())
    proof = json.loads(paths["receipt"].read_bytes()); body = {k: v for k, v in recipe.items() if k != "fingerprint"}
    need(fingerprint(body) == recipe["fingerprint"] == RECIPE_FP and recipe["accepted"] is True)
    need(plan["incumbent"]["recipe_sha256"] == RECIPE_SHA and plan["incumbent"]["dev_cached_scores_sha256"] == DEV_PACK_SHA)
    need(recipe["offset"] == 30 and recipe["dev_recall_at_10"] == proof["dev_recall_at_10"] == .7465)
    need(proof["recipe_sha256"] == RECIPE_SHA and proof["recipe_fingerprint"] == RECIPE_FP)
    need(proof["pack"] == {k: records[REL["pack"]][k] for k in ("size", "sha256")})
    need(proof["pool_width"] == DEPTH and proof["score_dtype"] == "float32" and proof["queries"] == NDEV)
    need(all(proof[k] is False for k in ("audit_used", "labels_in_pack", "new_grid_executed", "new_model_fit", "test_used")))
    need(proof["frozen_component_replay"] is True)
    with np.load(paths["order"], allow_pickle=False) as z:
        products, ids = z["products_ids"].copy(), z["dev_ids"].copy()
    need(products.shape == (CATALOG,) and ids.shape == (NDEV,) and products.dtype.kind in "USiu" and ids.dtype.kind in "USiu")
    products, ids = products.astype(str), ids.astype(str)
    need(len(set(products.tolist())) == CATALOG and len(set(ids.tolist())) == NDEV)
    query_hash, catalog_hash = fingerprint(ids.tolist()), fingerprint(products.tolist())
    need(query_hash == proof["query_order_sha256"])
    with np.load(paths["pack"], allow_pickle=False) as z:
        need(set(z.files) == {"pool", "scores", "query_ids"})
        pool, scores, queries = z["pool"], z["scores"], z["query_ids"]
    need(queries.shape == (NDEV,) and queries.dtype.kind in "USiu" and np.array_equal(queries.astype(str), ids))
    ranked, count = rank_cached(pool, scores); del pool, scores, products, ids, queries
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".incumbent_dev_rank_", dir=output.parent) as temporary:
        tmp = Path(temporary)
        with (tmp / "rankpack.npz").open("xb") as f:
            np.savez_compressed(f, ranked_catalog_indices=ranked, valid_count=count); f.flush(); os.fsync(f.fileno())
        result = {"version": 1, "kind": "frozen_incumbent_fullrank_v1", "split": "dev", "rows": NDEV, "depth": DEPTH,
                  "recipe_sha256": RECIPE_SHA, "recipe_fingerprint": RECIPE_FP, "order_sha256": ORDER_SHA,
                  "query_order_sha256": query_hash, "catalog_order_sha256": catalog_hash,
                  "parent_tie_policy": "stable_parent_position", "rankpack": {"size": (tmp / "rankpack.npz").stat().st_size, "sha256": sha(tmp / "rankpack.npz")},
                  "inputs": records, "source_sha256": sha(__file__), "plan_sha256": PLAN_SHA, "math_source_sha256": MATH_SHA,
                  "audit_used": False, "new_features": False, "new_training": False, "weight_grid": False, "complete": True,
                  "cached_component_replay": True, "model_forward": False, "ancestor_model_bytes_verified": False,
                  "baseline_recall_checked": False, "parent_top10_matches_preserved_csv": False, "test_replay_implemented": False}
        (tmp / "replay_receipt.json").write_bytes(encoded(result))
        for k, p in paths.items(): need(verify(p, expected[k]) == records[REL[k]])
        need(not output.exists(), 4); output.mkdir()
        for name in ("rankpack.npz", "replay_receipt.json"): os.link(tmp / name, output / name)
    return {"exported": True, "split": "dev", "rows": NDEV, "depth": DEPTH,
            "rankpack_sha256": result["rankpack"]["sha256"], "receipt_sha256": sha(output / "replay_receipt.json")}


def self_test():
    import copy
    from types import SimpleNamespace
    checks = 0
    def check(v):
        nonlocal checks
        need(v); checks += 1
    def reject(fn):
        try: fn()
        except Exception: check(True)
        else: raise AssertionError("expected rejection")
    names = ("NDEV", "CATALOG", "PLAN_SHA", "RECIPE_SHA", "RECIPE_FP", "DEV_PACK_SHA", "DEV_PACK_SIZE", "DEV_RECEIPT_SHA", "ORDER_SHA", "ORDER_SIZE", "MATH_SHA")
    saved = {n: globals()[n] for n in names}
    try:
        globals().update(NDEV=3, CATALOG=700)
        pool = np.tile(np.arange(599, -1, -1, dtype=np.int32), (3, 1)); pool[0, -12:] = -1
        scores = np.ones(pool.shape, np.float32); scores[pool < 0] = -np.inf
        ranks, count = rank_cached(pool, scores)
        check(np.array_equal(ranks, pool) and count.dtype == np.uint16 and count.tolist() == [588, 600, 600])
        for key, value in (("pool", pool.astype(np.float32)), ("scores", scores.astype(np.float64))):
            reject(lambda key=key, value=value: rank_cached(value if key == "pool" else pool, value if key == "scores" else scores))
        bad = pool.copy(); bad[1, 1] = bad[1, 0]; reject(lambda: rank_cached(bad, scores))
        bad = pool.copy(); bad[1, 1] = 700; reject(lambda: rank_cached(bad, scores))
        bads = scores.copy(); bads[1, 1] = np.nan; reject(lambda: rank_cached(pool, bads))
        with tempfile.TemporaryDirectory(prefix="incumbent_dev_synthetic_") as td:
            root = Path(td); output = root / "output/export"
            for relative in REL.values(): (root / relative).parent.mkdir(parents=True, exist_ok=True)
            ids = np.array(["synthetic_q0", "synthetic_q1", "synthetic_q2"]); products = np.array(["synthetic_p" + str(i) for i in range(700)])
            with (root / REL["order"]).open("xb") as f: np.savez(f, products_ids=products, dev_ids=ids)
            with (root / REL["pack"]).open("xb") as f: np.savez_compressed(f, pool=pool, scores=scores, query_ids=ids)
            recipe = {"offset": 30, "dev_recall_at_10": .7465, "accepted": True}; recipe["fingerprint"] = fingerprint(recipe)
            (root / REL["recipe"]).write_bytes(encoded(recipe)); (root / REL["math"]).write_bytes(b"# synthetic hash evidence only\n")
            globals().update(RECIPE_SHA=sha(root / REL["recipe"]), RECIPE_FP=recipe["fingerprint"], DEV_PACK_SHA=sha(root / REL["pack"]),
                             DEV_PACK_SIZE=(root / REL["pack"]).stat().st_size, ORDER_SHA=sha(root / REL["order"]), ORDER_SIZE=(root / REL["order"]).stat().st_size,
                             MATH_SHA=sha(root / REL["math"]))
            proof = {"recipe_sha256": RECIPE_SHA, "recipe_fingerprint": RECIPE_FP, "pack": {"size": DEV_PACK_SIZE, "sha256": DEV_PACK_SHA},
                     "queries": 3, "pool_width": 600, "score_dtype": "float32", "dev_recall_at_10": .7465,
                     "query_order_sha256": fingerprint(ids.tolist()), "audit_used": False, "labels_in_pack": False,
                     "new_grid_executed": False, "new_model_fit": False, "test_used": False, "frozen_component_replay": True}
            (root / REL["receipt"]).write_bytes(encoded(proof)); globals()["DEV_RECEIPT_SHA"] = sha(root / REL["receipt"])
            (root / REL["plan"]).write_bytes(encoded({"incumbent": {"recipe_sha256": RECIPE_SHA, "dev_cached_scores_sha256": DEV_PACK_SHA}}))
            globals()["PLAN_SHA"] = sha(root / REL["plan"])
            args = SimpleNamespace(split="dev", root=str(root), output_dir=str(output)); result = export(args); check(result["exported"])
            with np.load(output / "rankpack.npz", allow_pickle=False) as z:
                check(set(z.files) == {"ranked_catalog_indices", "valid_count"} and z["ranked_catalog_indices"].dtype == np.int32)
                check(np.array_equal(z["ranked_catalog_indices"], ranks) and np.array_equal(z["valid_count"], count))
            receipt = json.loads((output / "replay_receipt.json").read_bytes())
            check(receipt["query_order_sha256"] == fingerprint(ids.tolist()) and receipt["parent_top10_matches_preserved_csv"] is False)
            check(receipt["new_features"] is False and receipt["baseline_recall_checked"] is False)
            reject(lambda: export(args))
            args.output_dir = str(root / "output/bad")
            args.split = "test"; reject(lambda: export(args)); check(not Path(args.output_dir).exists()); args.split = "dev"
            before = DEV_PACK_SHA; globals()["DEV_PACK_SHA"] = "0" * 64
            reject(lambda: export(args)); check(not Path(args.output_dir).exists()); globals()["DEV_PACK_SHA"] = before
    finally: globals().update(saved)
    return {"self_test_passed": True, "checks": checks, "actual_data_used": False, "network_used": False, "gpu_used": False}


class Parser(argparse.ArgumentParser):
    def error(self, message): raise Error(2)


def main(argv=None):
    try:
        p = Parser(description=__doc__); sub = p.add_subparsers(dest="command", required=True, parser_class=Parser)
        sub.add_parser("self-test"); q = sub.add_parser("export"); q.add_argument("--split", choices=("dev", "test"), required=True)
        q.add_argument("--root", required=True); q.add_argument("--output-dir", required=True); a = p.parse_args(argv)
        result = self_test() if a.command == "self-test" else export(a)
        print(json.dumps(result, sort_keys=True, allow_nan=False)); return 0
    except SystemExit as e:
        if e.code == 0: return 0
        print(json.dumps({"error_code": 2, "error_type": "SystemExit"})); return 2
    except BaseException as e:
        code = getattr(e, "code", 7); code = code if type(code) is int and 0 < code < 256 else 7
        print(json.dumps({"error_code": code, "error_type": type(e).__name__})); return code


if __name__ == "__main__": sys.exit(main())
