"""Frozen TEST cache replay, conditional on PM activation after strict DEV gain.

NumPy/stdlib only. No training, feature generation, model/assets, archive,
legacy module imports, network, CSV writing, submission or quality selection.
Actual export privately verifies every preserved parent CSV row before publishing.
"""
from __future__ import annotations
import argparse
import ast
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import numpy as np

sys.dont_write_bytecode = True
ROWS, CATALOG, WIDTH, DEPTH = 19858, 50000, 600, 50
PLAN_SHA = "74e928b00961adc4d9716665dc4bee8c02031d6ee6c533d562ddbd1443451d2f"
RECIPE_FP = "daf319ab8f2453492bd58903674fc997c5943972c675dfeba466a441ef41491c"
LEGACY_QUERY_SHA = "4928c4b1b8f612ed5adbe796791225faf82cbc9f4b5caa599c40274ae0bfe437"
LEGACY_CATALOG_SHA = "702a818e1857e6fa46390b8917458036ac90336f44814eccb23edd3a31f053e4"
LEGACY_POOL_SHA = "074d226a64094f788853b7f9f7bba9b69404264cd2012b09475ab9baf4ff92b1"
CANONICAL_CATALOG_SHA = "459ccd01263a4c495b765bd0968e172255e3b6e4e811a242f79f838544c32758"
ORDER = ("sparse", "word", "category", "ce", "ltr", "e5", "tree", "lora", "dual", "query_full", "large", "continuation")
WEIGHTS = dict(zip(ORDER, (1., 1., .5, 1.5, 1., .5, 1., .5, 2., 0., 2., 2.)))
REL = {
 "plan": "GPU_CE_FIVE_VIEW_V1_PLAN.json",
 "recipe": "gpu_runs/continue_e5_kaggle_v1/recipe.json",
 "prediction": "gpu_runs/continue_e5_kaggle_v1/prediction_receipt.json",
 "pm": "gpu_runs/continue_e5_kaggle_v1/pm_receipt.json",
 "order": "output/kaggle_20261123/split_proof/order.npz",
 "sparse_manifest": "output/kaggle_20261123/swc_rank_pack/rank_pack.json",
 "sparse_pack": "output/kaggle_20261123/swc_rank_pack/test.npz",
 "math": "gpu_late_fusion.py",
 "csv": "gpu_runs/continue_e5_kaggle_v1/2025320605_final.csv"}
PINS = {
 "plan": (PLAN_SHA, None),
 "recipe": ("724eadcb46fa99fa2767a29fff5fa5199ac8c4cddd01001bccada7ad974b6009", None),
 "prediction": ("12bcc5ab538003c57448d3ad25e67afb8c1c6b5f9c2e56e0c5e3a9279a4e6a7f", None),
 "pm": ("bbb51604af04631aebf08f15daf574eb4877e823d61dfc6644684edaf44068b6", None),
 "order": ("ea184bafcecd6e712cf7df1adeafdd455c72724793ffe703d5157e069f2061a4", 2261042),
 "sparse_manifest": ("f1a1e2526e803c19a233c7ab3b8ba9141249668e9bfa3db3060325757a9f967f", None),
 "sparse_pack": ("b4cb965ab662fcac0365ace2fa7d7933923419b8d23ddb0dbc477d37520933fc", 199137546),
 "math": ("62393a8868efca056436eef1ceb29a2e7820b1ce7ce9fa4848850c386b99f113", None),
 "csv": ("6c08e34e757dfdc954b796cb77a8f6ec8e30331a1cb3d11ed53781990457076d", 1568893)}
SCORE_REL = {
 "ce": "output/swc200_resume2_backup/test_scores.npz",
 "ltr": "output/finalize_resume2/cpu/nn/test_scores.npz",
 "e5": "output/gpu_colab/e5_test_pool_scores.npz",
 "tree": "output/finalize_resume2/cpu/ltr/test_scores.npz",
 "lora": "output/e5_query_lora_resume2_backup/test_e5_lora_pool_scores.npz",
 "dual": "output/kaggle_20261123/collected/e5_dual/test_pool_scores.npz",
 "query_full": "output/kaggle_20261123/query_completed/e5_query_full/test_pool_scores.npz",
 "large": "output/kaggle_20261123/collected/e5_large_query/test_pool_scores.npz",
 "continuation": "output/kaggle_20261123/collected/e5_dual_continue/test_pool_scores.npz"}
TEST_PINS = dict(zip(tuple(SCORE_REL), (
 "043d80f92573f5e72a332de5db88eb06317bb9312ed1dc92d75b9d4f69f028d0",
 "2a052d8f87c0c3bcab0fe553ca8ce791fc10e51a3ce108cec78abbdebb86ad1b",
 "ccd15f855d926eaf36d9e39d0bc1bb2a78d234340a8a6cffe9df619734cc70bc",
 "e6c103d2e4a682a57f7c138fd170d6d88ab94f5dd8f50384eb05f4354ddeba91",
 "3cd12a67aca3c08ccdf03fed15c5122012e288b034e9b116c499dd2911261ce8",
 "88fb0ad5ad9b029a4c1f2d39c46da25f74ba0c31d6d0c6104097bafa454214cc",
 "9ddc7f0eb625bbab3fd51388d8b93fd77ea24a4cd2c1bbb8285d3b62acc4792c",
 "bf05e266783b97cbb451017903fffededac8fa798d55321f60fb28cb24d68121",
 "2f5ccae538ee1ed2b6f19836f7b330f1b3dba9304c46f4f4acef6484da836583")))
DEV_PINS = dict(zip(tuple(SCORE_REL), (
 "a528aded051d5569c82f1a018d9b657e38f70ca878da927ce5fdaaf277349c80",
 "9e1dfef7bcacbb6aa7008042abbc3afc2bc7b8f5e7da473add59eb152a3f30d5",
 "f747788564cfee52b61091ef38725aceabf17d84b8b7715d9961352639198001",
 "53d8e6b9d439f595299f8c4ad81ed213830e36091c110152c9686f0fa57f2a9b",
 "4ab038104bbb2eac9924b73bbdf2dd70140a1752e1a75b513ab281ee946fb201",
 "806f5794d30b60372e87c32f783ead1b1fadeed3c5143b43dd7725fda0f778ac",
 "ccd46f931a076aa7fbe358a097c4164eb15ee53f04d930ffb15976e6b0e75e72",
 "c0d77eb086415304ac8616d06436cabe2377b206ecdc6701f85ec556ff160287",
 "64ac7700d21c6263e0e929357c528031fd56defb42fdea3a4baec59ac3d58535")))
SIZES = dict(zip(tuple(SCORE_REL), (48224252, 64108620, 95881204, 64110664, 95881636, 95882492, 95883664, 95886880, 95886444)))
SOURCE_WIDTHS = {n: (200 if n == "ce" else 400 if n in ("ltr", "tree") else 600) for n in SCORE_REL}
DATA_HASHES = {"catalog.json": "8862de3da0ad211eae04beff4dfeecabbc4ba68a346e014b63670bb9362f440d",
 "train_gold.json": "8802f520f524f430ab796fc15ab14bb6acc6f6d0c414573faf5258798df4c80c",
 "test_queries.json": "3f175c4a9517df20b15547b04f5ac556ccee56c51862d0ebc0705477429d87a8"}
OUTPUT = "incumbent_top50.npy"


class Error(Exception):
    def __init__(self, code=7): self.code = code


def need(v, code=7):
    if not v: raise Error(code)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""): h.update(b)
    return h.hexdigest()


def canonical(v): return json.dumps(v, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
def fingerprint(v): return hashlib.sha256(canonical(v)).hexdigest()
def legacy_signature(v): return hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()
def read(path): return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def legacy_pool_hash(pool):
    # Exact json.dumps(pool.tolist(),sort_keys=True) bytes, row-streamed to avoid
    # materializing twelve million Python integers and one giant JSON string.
    h = hashlib.sha256(); h.update(b"[")
    for i, row in enumerate(pool):
        if i: h.update(b", ")
        h.update(json.dumps(row.tolist(), sort_keys=True).encode())
    h.update(b"]"); return h.hexdigest()


def verify(path, expected, size=None):
    p = Path(path); need(p.is_file() and not any(q.is_symlink() for q in (p, *p.parents)), 2)
    need(sha(p) == expected and (size is None or p.stat().st_size == size))
    return {"name": p.name, "size": p.stat().st_size, "sha256": expected}


def pure_math(path, expected):
    verify(path, expected)
    tree = ast.parse(Path(path).read_text(encoding="utf-8-sig"))
    names = ("rank_term", "source_rrf", "align", "fuse")
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    need(tuple(n.name for n in functions) == names and len(functions) == 4)
    # Only the four hash-pinned function definitions are compiled, never module
    # imports, globals, model code, legacy .inputs/dev/test/grid or side effects.
    namespace = {"np": np, "OFFSET": 30, "CATALOG": CATALOG, "require": need}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path.name), "exec"), namespace)
    return {name: namespace[name] for name in names}


def source_metadata(recipe):
    p = recipe["provenance"]; cohort = p["incumbent"]["provenance"]["incumbent"]["cohort_provenance"]
    eight = cohort["eight"]; seven = eight["provenance"]["seven"]
    extras = seven["provenance"]["base"]["provenance"]["extras"]
    result = {n: extras[n] for n in ("ce", "ltr", "e5")}
    result.update(tree=seven["provenance"]["tree"]["metadata"], lora=eight["provenance"]["addition"]["metadata"],
                  dual=cohort["sources"]["dual"]["metadata"], query_full=cohort["sources"]["query_full"]["metadata"],
                  large=p["incumbent"]["provenance"]["large"]["metadata"], continuation=p["continuation"]["metadata"])
    need(set(result) == set(SCORE_REL))
    for value in result.values():
        need(set(value) == {"checkpoint_sha256", "scoring_config_json", "data_hashes"} and value["data_hashes"] == DATA_HASHES)
    return result


def input_hashes(receipt):
    cohort = receipt["incumbent"]["incumbent"]["cohort"]; eight = cohort["eight"]; seven = eight["seven"]
    result = dict(seven["base"]["extra_files_sha256"])
    result.update(tree=seven["tree_file_sha256"], lora=eight["addition_file_sha256"], **cohort["files_sha256"])
    result.update(large=receipt["incumbent"]["large_file_sha256"], continuation=receipt["continuation_file_sha256"])
    need(set(result) == set(SCORE_REL)); return result


def validate_recipe(recipe, prediction, pm):
    body = {k: v for k, v in recipe.items() if k != "fingerprint"}
    need(legacy_signature(body) == recipe["fingerprint"] == RECIPE_FP)
    need(recipe["version"] == 1 and recipe["offset"] == 30 and recipe["weights"] == WEIGHTS and recipe["accepted"] is True)
    need(recipe["dev_recall_at_10"] == .7465 and recipe["incumbent_weights_frozen"] is True and recipe["selection_biased_dev"] is True)
    need(all(recipe[k] is False for k in ("audit_used", "test_tuning", "public_tuning")))
    need(prediction["recipe_fingerprint"] == pm["recipe_fingerprint"] == RECIPE_FP and prediction["weights"] == pm["weights"] == WEIGHTS)
    need(prediction["provenance"] == recipe["provenance"] and prediction["csv_sha256"] == pm["csv_sha256"] == PINS["csv"][0])
    need(prediction["rows"] == pm["rows"] == ROWS and prediction["items_per_row"] == pm["items_per_row"] == 10)
    need(pm["recipe_sha256"] == PINS["recipe"][0] and pm["prediction_receipt_sha256"] == PINS["prediction"][0])
    need(all(prediction[k] is False for k in ("audit_used", "gold_used", "test_tuning", "public_tuning", "kaggle_claim")))
    need(input_hashes(recipe["dev_inputs"]) == DEV_PINS and input_hashes(prediction["inputs"]) == TEST_PINS)
    need(prediction["inputs"]["query_order_sha256"] == LEGACY_QUERY_SHA and prediction["inputs"]["pool_sha256"] == LEGACY_POOL_SHA)
    return source_metadata(recipe)


def validate_pool(pool, width, at_least=1):
    need(isinstance(pool, np.ndarray) and pool.ndim == 2 and pool.shape == (ROWS, width) and pool.dtype.kind in "iu")
    need(((pool >= -1) & (pool < CATALOG)).all())
    valid = pool >= 0; need((valid.sum(1) >= at_least).all())
    need(all(len(set(row[mask].tolist())) == int(mask.sum()) for row, mask in zip(pool, valid)))
    return valid


def read_source(path, name, ids, expected_metadata, target):
    with np.load(path, allow_pickle=False) as z:
        need({"pool", "scores", "query_ids", "checkpoint_sha256", "scoring_config_json", "data_hashes_json"} <= set(z.files))
        pool, scores, order = z["pool"], z["scores"].astype(np.float32), z["query_ids"]
        metadata = {"checkpoint_sha256": str(z["checkpoint_sha256"]), "scoring_config_json": str(z["scoring_config_json"]),
                    "data_hashes": json.loads(str(z["data_hashes_json"]))}
        if name in ("dual", "query_full", "large", "continuation"):
            need("model_sha256" in z.files and str(z["model_sha256"]) == metadata["checkpoint_sha256"])
    need(order.shape == (ROWS,) and order.dtype.kind in "USiu" and order.astype(str).tolist() == ids.tolist())
    valid = validate_pool(pool, SOURCE_WIDTHS[name]); need(scores.shape == pool.shape and np.isfinite(scores[valid]).all())
    need(metadata == expected_metadata and metadata["data_hashes"] == DATA_HASHES)
    if name in ("lora", "dual", "query_full", "large", "continuation"): need(np.array_equal(pool, target))
    return pool, scores


def compare_preserved_csv(path, products, ids, top):
    need(top.dtype == np.int32 and top.shape == (ROWS, DEPTH))
    header = ["query_id"] + ["item_id_" + str(i) for i in range(1, 11)]
    count = 0
    with Path(path).open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f); need(next(reader, None) == header)
        for i, row in enumerate(reader):
            need(i < ROWS and len(row) == 11 and row[0] == ids[i])
            need(row[1:] == products[top[i, :10]].tolist()); count += 1
    need(count == ROWS); return count


def export(args):
    need(getattr(args, "split", "test") == "test", 2)
    root = Path(args.root).resolve(); output = Path(args.output_dir).absolute()
    need(root.is_dir() and not output.exists() and not any(p.is_symlink() for p in (output, *output.parents)), 4)
    output = output.resolve(); need(output.is_relative_to(root / "output") and output != root / "output", 4)
    paths = {k: root / v for k, v in REL.items()}; scorepaths = {k: root / v for k, v in SCORE_REL.items()}
    need(not any(output.is_relative_to(p) or p.is_relative_to(output) for p in (*paths.values(), *scorepaths.values())), 4)
    records = {REL[k]: verify(path, *PINS[k]) for k, path in paths.items()}
    records.update({SCORE_REL[k]: verify(path, TEST_PINS[k], SIZES[k]) for k, path in scorepaths.items()})
    plan = read(paths["plan"])
    need(plan["experiment"] == "independent_five_view_l12_crossattention_v1" and plan["conditional_test"]["only_after_strict_dev_gain"] is True
         and plan["conditional_test"]["no_public_submission_by_child"] is True)
    recipe, prediction, pm = read(paths["recipe"]), read(paths["prediction"]), read(paths["pm"])
    metadata = validate_recipe(recipe, prediction, pm); math = pure_math(paths["math"], PINS["math"][0])
    with np.load(paths["order"], allow_pickle=False) as z:
        products, ids = z["products_ids"].copy(), z["test_ids"].copy()
    need(products.shape == (CATALOG,) and ids.shape == (ROWS,) and products.dtype.kind in "USiu" and ids.dtype.kind in "USiu")
    products, ids = products.astype(str), ids.astype(str)
    need(len(set(products.tolist())) == CATALOG and len(set(ids.tolist())) == ROWS)
    need(legacy_signature(products.tolist()) == LEGACY_CATALOG_SHA and legacy_signature(ids.tolist()) == LEGACY_QUERY_SHA)
    need(fingerprint(products.tolist()) == CANONICAL_CATALOG_SHA)
    sm = read(paths["sparse_manifest"])
    need(sm["kind"] == "frozen_swc_rank_pack_v1" and all(sm[k] is False for k in ("audit_used", "heldout_labels_used", "gold_used_for_generation")))
    need(sm["files"]["test.npz"] == {k: records[REL["sparse_pack"]][k] for k in ("size", "sha256")})
    need(sm["split_proof"]["order_sha256"]["products"] == LEGACY_CATALOG_SHA and sm["split_proof"]["order_sha256"]["test"] == LEGACY_QUERY_SHA)
    with np.load(paths["sparse_pack"], allow_pickle=False) as z:
        need(set(z.files) == {"pool", "query_ids", "sparse_rank", "word_rank", "category_rank", "first100"})
        pool = z["pool"]; valid = validate_pool(pool, WIDTH, at_least=DEPTH)
        need(z["query_ids"].astype(str).tolist() == ids.tolist() and legacy_pool_hash(pool) == LEGACY_POOL_SHA)
        running = 0
        for name in ORDER[:3]:
            rank = z[name + "_rank"]
            need(rank.dtype == np.int32 and rank.shape == pool.shape and ((rank >= -1) & (rank < (800 if name == "sparse" else WIDTH))).all())
            need((rank[~valid] == -1).all())
            for row, mask in zip(rank, valid):
                real = row[mask]; positive = real[real >= 0]
                need(len(set(positive.tolist())) == len(positive))
                if name != "sparse": need(np.array_equal(np.sort(real), np.arange(int(mask.sum()))))
            term = math["rank_term"](rank); running = running + WEIGHTS[name] * term
            need(running.dtype == np.float32 and np.isfinite(running).all()); del rank, term
    for name in ORDER[3:]:
        source, scores = read_source(scorepaths[name], name, ids, metadata[name], pool)
        # Mandatory zero-weight query_full is still read and validated. Its term
        # is calculated in its own pool but skipped by the original sum rule.
        rrf = math["source_rrf"](source, scores); del scores
        term = math["align"](pool, source, rrf); del source, rrf
        if WEIGHTS[name]: running = running + WEIGHTS[name] * term
        need(running.dtype == np.float32 and running.shape == pool.shape and np.isfinite(running).all()); del term
    # All twelve terms were accumulated in the original insertion order. The
    # exact pinned fuse helper masks pads and applies stable parent-column ties.
    top = math["fuse"](pool, {"frozen_sum": running}, {"frozen_sum": 1.}, k=DEPTH).astype(np.int32)
    need(top.shape == (ROWS, DEPTH) and all(len(set(row.tolist())) == DEPTH for row in top))
    matched = compare_preserved_csv(paths["csv"], products, ids, top)
    query_sha, catalog_sha = fingerprint(ids.tolist()), fingerprint(products.tolist())
    # Rehash every input after numeric replay/parity and before publishing.
    need(all(verify(root / relative, rec["sha256"], rec["size"]) == rec for relative, rec in records.items()))
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".incumbent_test_", dir=output.parent) as td:
        tmp = Path(td)
        with (tmp / OUTPUT).open("xb") as f: np.save(f, top, allow_pickle=False); f.flush(); os.fsync(f.fileno())
        outrec = {"size": (tmp / OUTPUT).stat().st_size, "sha256": sha(tmp / OUTPUT)}
        receipt = {"version": 1, "kind": "frozen_incumbent_test_top50_v1", "split": "test", "rows": ROWS, "depth": DEPTH,
                   "plan_sha256": PINS["plan"][0], "source_sha256": sha(__file__), "recipe_sha256": PINS["recipe"][0],
                   "recipe_fingerprint": RECIPE_FP, "order_sha256": PINS["order"][0], "math_source_sha256": PINS["math"][0],
                   "query_order_sha256": query_sha, "catalog_order_sha256": catalog_sha,
                   "legacy_query_order_sha256": LEGACY_QUERY_SHA, "legacy_pool_sha256": LEGACY_POOL_SHA,
                   "parent_tie_policy": "stable_parent_position", "term_order": list(ORDER), "weights": WEIGHTS, "offset": 30,
                   "source_native_ranks_before_alignment": True, "sum_dtype": "float32", "inputs": records,
                   "dev_score_anchors": DEV_PINS, "test_score_anchors": TEST_PINS, "files": {OUTPUT: outrec},
                   "parent_top10_matches_preserved_csv": True, "preserved_csv_sha256": PINS["csv"][0],
                   "parity_queries": matched, "parity_items": 10 * matched, "complete": True,
                   "audit_used": False, "new_features": False, "new_training": False, "weight_grid": False,
                   "model_forward": False, "ancestor_model_bytes_verified": False, "cached_component_replay": True,
                   "csv_created": False, "public_submission": False, "strict_dev_gate_verified_by_helper": False}
        (tmp / "replay_receipt.json").write_bytes(canonical(receipt) + b"\n")
        output.mkdir()
        for name in (OUTPUT, "replay_receipt.json"): os.link(tmp / name, output / name)
    return {"exported": True, "rows": ROWS, "depth": DEPTH, "parity_queries": matched, "parity_items": matched * 10,
            "output_sha256": outrec["sha256"], "receipt_sha256": sha(output / "replay_receipt.json"), "csv_created": False}


def self_test():
    import copy
    from types import SimpleNamespace
    checks = 0
    def check(v):
        nonlocal checks
        need(v); checks += 1
    def reject(fn):
        try: fn()
        except (Error, KeyError, ValueError, OSError): check(True)
        else: raise AssertionError("expected synthetic rejection")
    names = ("ROWS", "CATALOG", "RECIPE_FP", "LEGACY_QUERY_SHA", "LEGACY_CATALOG_SHA", "LEGACY_POOL_SHA",
             "CANONICAL_CATALOG_SHA", "PINS", "TEST_PINS", "DEV_PINS", "SIZES")
    saved = {k: globals()[k] for k in names}
    try:
        globals().update(ROWS=3, CATALOG=700)
        products = np.array(["synthetic_item_" + str(i) for i in range(CATALOG)])
        ids = np.array(["synthetic_query_" + str(i) for i in range(ROWS)])
        globals()["LEGACY_QUERY_SHA"] = legacy_signature(ids.tolist())
        globals()["LEGACY_CATALOG_SHA"] = legacy_signature(products.tolist())
        globals()["CANONICAL_CATALOG_SHA"] = fingerprint(products.tolist())
        check(LEGACY_CATALOG_SHA != CANONICAL_CATALOG_SHA and LEGACY_QUERY_SHA != fingerprint(ids.tolist()))
        pool = np.broadcast_to(np.arange(599, -1, -1, dtype=np.int32), (ROWS, WIDTH)).copy()
        # Padding stays in original parent columns and is never returned.
        pool[0, -12:] = -1
        globals()["LEGACY_POOL_SHA"] = legacy_pool_hash(pool)
        check(LEGACY_POOL_SHA == legacy_signature(pool.tolist()))
        for dtype in (np.int32, np.int64):
            check(legacy_pool_hash(np.array([[1, -1, 3], [5, 6, 7]], dtype)) == legacy_signature([[1, -1, 3], [5, 6, 7]]))
        rank = np.broadcast_to(np.arange(WIDTH, dtype=np.int32), pool.shape).copy(); rank[pool < 0] = -1
        bad = pool.copy(); bad[1, 1] = bad[1, 0]; reject(lambda: validate_pool(bad, WIDTH))
        bad = pool.copy(); bad[1, 1] = CATALOG; reject(lambda: validate_pool(bad, WIDTH))
        reject(lambda: validate_pool(pool.astype(np.float32), WIDTH))
        with tempfile.TemporaryDirectory(prefix="incumbent_test_replay_synthetic_") as td:
            root = Path(td); paths = {k: root / v for k, v in REL.items()}; scorepaths = {k: root / v for k, v in SCORE_REL.items()}
            for p in (*paths.values(), *scorepaths.values()): p.parent.mkdir(parents=True, exist_ok=True)
            # Copy SOURCE bytes only. The module's model imports and legacy
            # callbacks are never executed; pure_math compiles only four defs.
            math_bytes = Path(__file__).with_name("gpu_late_fusion.py").read_bytes()
            paths["math"].write_bytes(math_bytes)
            math = pure_math(paths["math"], saved["PINS"]["math"][0])
            check(set(math) == {"rank_term", "source_rrf", "align", "fuse"})
            reject(lambda: pure_math(paths["math"], "0" * 64))
            target = np.array([[5, 6, 7, 8, -1]], np.int32)
            sp = np.array([[8, 9, 6, 5]], np.int32); sc = np.array([[.1, .9, .5, .7]], np.float32)
            aligned = math["align"](target, sp, math["source_rrf"](sp, sc))
            check(np.allclose(aligned, [[1 / 32, 1 / 33, 0, 1 / 34, 0]]))
            check(math["rank_term"](np.array([[-1, 0, 799]], np.int32)).dtype == np.float32)
            check(math["fuse"](target, {"tie": np.zeros(target.shape, np.float32)}, {"tie": 1.}, k=4).tolist() == [[5, 6, 7, 8]])
            with paths["order"].open("xb") as f:
                np.savez(f, products_ids=products, test_ids=ids,
                         fit_ids=np.array([{"FORBIDDEN": "FIT"}], dtype=object),
                         dev_ids=np.array([{"FORBIDDEN": "DEV"}], dtype=object),
                         audit_ids=np.array([{"FORBIDDEN": "AUDIT"}], dtype=object))
            ranks = {n: rank.copy() for n in ("sparse", "word", "category")}
            with paths["sparse_pack"].open("xb") as f:
                np.savez(f, pool=pool, query_ids=ids, **{n + "_rank": r for n, r in ranks.items()},
                         first100=np.array([{"FORBIDDEN_UNUSED_ALIAS": True}], dtype=object))
            metadata = {}; source_arrays = {}; full_terms = {n: math["rank_term"](r) for n, r in ranks.items()}
            for j, name in enumerate(SCORE_REL):
                width = SOURCE_WIDTHS[name]; p = pool[:, :width].copy()
                if name == "e5":
                    # Include an outside-target item and permute source columns.
                    p[1, 0] = 650; p = p[:, ::-1].copy()
                score = np.broadcast_to(np.linspace(-1, 1, width, dtype=np.float32), p.shape).copy()
                score[p < 0] = np.nan  # Old loader intentionally ignores pad scores.
                meta = {"checkpoint_sha256": fingerprint("synthetic_" + name),
                        "scoring_config_json": json.dumps({"synthetic_component": name}, sort_keys=True), "data_hashes": dict(DATA_HASHES)}
                metadata[name] = meta; source_arrays[name] = (p, score)
                fields = {"pool": p, "scores": score, "query_ids": ids, "checkpoint_sha256": np.array(meta["checkpoint_sha256"]),
                          "scoring_config_json": np.array(meta["scoring_config_json"]), "data_hashes_json": np.array(json.dumps(DATA_HASHES, sort_keys=True))}
                if name in ("dual", "query_full", "large", "continuation"): fields["model_sha256"] = np.array(meta["checkpoint_sha256"])
                with scorepaths[name].open("xb") as f: np.savez(f, **fields)
                full_terms[name] = math["align"](pool, p, math["source_rrf"](p, score))
            # Dict insertion order must match old producer math, not JSON's
            # alphabetical weight order. Full all-term reference uses fuse itself.
            full_terms = {n: full_terms[n] for n in ORDER}
            reference = math["fuse"](pool, full_terms, WEIGHTS, k=DEPTH).astype(np.int32)
            check(reference.shape == (ROWS, DEPTH) and (reference >= 0).all())
            running = 0
            for n in ORDER:
                if WEIGHTS[n]: running = running + WEIGHTS[n] * full_terms[n]
            check(running.dtype == np.float32)
            check(np.array_equal(reference, math["fuse"](pool, {"sum": running}, {"sum": 1.}, k=DEPTH)))
            with paths["csv"].open("x", encoding="utf-8", newline="") as f:
                writer = csv.writer(f); writer.writerow(["query_id"] + ["item_id_" + str(i) for i in range(1, 11)])
                for query, row in zip(ids, reference): writer.writerow([query] + products[row[:10]].tolist())
            check(compare_preserved_csv(paths["csv"], products, ids, reference) == ROWS)
            bad = reference.copy(); bad[0, 0], bad[0, 1] = bad[0, 1], bad[0, 0]
            reject(lambda: compare_preserved_csv(paths["csv"], products, ids, bad))
            reject(lambda: compare_preserved_csv(paths["csv"], products, ids[::-1], reference))
            globals()["TEST_PINS"] = {n: sha(p) for n, p in scorepaths.items()}
            globals()["SIZES"] = {n: p.stat().st_size for n, p in scorepaths.items()}
            globals()["DEV_PINS"] = {n: fingerprint("synthetic_dev_" + n) for n in SCORE_REL}
            def input_tree(anchors):
                return {"continuation_file_sha256": anchors["continuation"], "query_order_sha256": LEGACY_QUERY_SHA, "pool_sha256": LEGACY_POOL_SHA,
                    "incumbent": {"large_file_sha256": anchors["large"], "incumbent": {"cohort": {
                        "files_sha256": {n: anchors[n] for n in ("dual", "query_full")},
                        "eight": {"addition_file_sha256": anchors["lora"], "seven": {"tree_file_sha256": anchors["tree"],
                            "base": {"extra_files_sha256": {n: anchors[n] for n in ("ce", "ltr", "e5")}}}}}}}}
            seven = {"provenance": {"base": {"provenance": {"extras": {n: metadata[n] for n in ("ce", "ltr", "e5")}}},
                                     "tree": {"metadata": metadata["tree"]}}}
            cohort = {"eight": {"provenance": {"seven": seven, "addition": {"metadata": metadata["lora"]}}},
                      "sources": {n: {"metadata": metadata[n]} for n in ("dual", "query_full")}}
            provenance = {"continuation": {"metadata": metadata["continuation"]},
                "incumbent": {"provenance": {"large": {"metadata": metadata["large"]}, "incumbent": {"cohort_provenance": cohort}}}}
            recipe = {"version": 1, "offset": 30, "weights": dict(WEIGHTS), "accepted": True, "dev_recall_at_10": .7465,
                      "incumbent_weights_frozen": True, "selection_biased_dev": True, "audit_used": False, "test_tuning": False,
                      "public_tuning": False, "provenance": provenance, "dev_inputs": input_tree(DEV_PINS)}
            globals()["RECIPE_FP"] = legacy_signature(recipe); recipe["fingerprint"] = RECIPE_FP
            check(RECIPE_FP != fingerprint({k: v for k, v in recipe.items() if k != "fingerprint"}))
            paths["recipe"].write_bytes(canonical(recipe))
            # Prediction and PM bind only their ancestor hashes, so no circular pins.
            prediction = {"recipe_fingerprint": RECIPE_FP, "weights": dict(WEIGHTS), "provenance": provenance,
                          "csv_sha256": sha(paths["csv"]), "rows": ROWS, "items_per_row": 10, "inputs": input_tree(TEST_PINS),
                          **{n: False for n in ("audit_used", "gold_used", "test_tuning", "public_tuning", "kaggle_claim")}}
            paths["prediction"].write_bytes(canonical(prediction))
            pm = {"recipe_fingerprint": RECIPE_FP, "weights": dict(WEIGHTS), "csv_sha256": sha(paths["csv"]),
                  "rows": ROWS, "items_per_row": 10, "recipe_sha256": sha(paths["recipe"]),
                  "prediction_receipt_sha256": sha(paths["prediction"])}
            paths["pm"].write_bytes(canonical(pm))
            sm = {"kind": "frozen_swc_rank_pack_v1", "audit_used": False, "heldout_labels_used": False, "gold_used_for_generation": False,
                  "files": {"test.npz": {"size": paths["sparse_pack"].stat().st_size, "sha256": sha(paths["sparse_pack"])}},
                  "split_proof": {"order_sha256": {"products": LEGACY_CATALOG_SHA, "test": LEGACY_QUERY_SHA}}}
            paths["sparse_manifest"].write_bytes(canonical(sm))
            plan = {"experiment": "independent_five_view_l12_crossattention_v1", "conditional_test": {
                "only_after_strict_dev_gain": True, "no_public_submission_by_child": True}}
            paths["plan"].write_bytes(canonical(plan))
            globals()["PINS"] = {k: (sha(p), p.stat().st_size) for k, p in paths.items()}
            check(source_metadata(recipe) == metadata and input_hashes(prediction["inputs"]) == TEST_PINS)
            check(validate_recipe(recipe, prediction, pm) == metadata)
            for key, value in (("offset", 60), ("audit_used", True), ("accepted", False)):
                bad = copy.deepcopy(recipe); bad[key] = value
                reject(lambda bad=bad: validate_recipe(bad, prediction, pm))
            # Source schema mutation checks, independent of opaque input hashing.
            badpath = root / "synthetic_bad_source.npz"
            def write_bad(**changes):
                p, sc = source_arrays["dual"]; meta = metadata["dual"]
                fields = dict(pool=p, scores=sc, query_ids=ids, checkpoint_sha256=np.array(meta["checkpoint_sha256"]),
                              scoring_config_json=np.array(meta["scoring_config_json"]), data_hashes_json=np.array(json.dumps(DATA_HASHES)),
                              model_sha256=np.array(meta["checkpoint_sha256"]))
                fields.update(changes)
                with badpath.open("wb") as f: np.savez(f, **fields)
            write_bad(); check(read_source(badpath, "dual", ids, metadata["dual"], pool)[0].shape == pool.shape)
            p = pool.copy(); p[1, 1] = p[1, 0]; write_bad(pool=p); reject(lambda: read_source(badpath, "dual", ids, metadata["dual"], pool))
            p = pool.copy(); p[1, 1] = 700; write_bad(pool=p); reject(lambda: read_source(badpath, "dual", ids, metadata["dual"], pool))
            write_bad(query_ids=ids[::-1]); reject(lambda: read_source(badpath, "dual", ids, metadata["dual"], pool))
            write_bad(model_sha256=np.array("0" * 64)); reject(lambda: read_source(badpath, "dual", ids, metadata["dual"], pool))
            write_bad(scoring_config_json=np.array("{}")); reject(lambda: read_source(badpath, "dual", ids, metadata["dual"], pool))
            sc = source_arrays["dual"][1].copy(); sc[1, 0] = np.nan; write_bad(scores=sc)
            reject(lambda: read_source(badpath, "dual", ids, metadata["dual"], pool))
            args = SimpleNamespace(root=str(root), output_dir=str(root / "output/export"), split="test")
            original_load = np.load; opened = []
            def spy(path, **kwargs): opened.append(Path(path).resolve()); return original_load(path, **kwargs)
            np.load = spy
            try: result = export(args)
            finally: np.load = original_load
            check(result["exported"] and result["parity_queries"] == ROWS and not result["csv_created"])
            out = Path(args.output_dir)
            check(set(p.name for p in out.iterdir()) == {OUTPUT, "replay_receipt.json"})
            with (out / OUTPUT).open("rb") as f: got = np.load(f, allow_pickle=False)
            check(got.dtype == np.int32 and np.array_equal(got, reference))
            receipt = read(out / "replay_receipt.json")
            check(receipt["parent_top10_matches_preserved_csv"] is True and receipt["parity_items"] == ROWS * 10)
            check(receipt["query_order_sha256"] == fingerprint(ids.tolist()) and receipt["legacy_query_order_sha256"] == LEGACY_QUERY_SHA)
            check(receipt["term_order"] == list(ORDER) and not receipt["ancestor_model_bytes_verified"] and not receipt["strict_dev_gate_verified_by_helper"])
            check(opened == [paths["order"].resolve(), paths["sparse_pack"].resolve(), *[scorepaths[n].resolve() for n in ORDER[3:]]])
            reject(lambda: export(args))
            args.output_dir = str(root / "output/rejected")
            # Mandatory zero-weight file cannot be omitted.
            zero = scorepaths["query_full"]; zb = zero.read_bytes(); zero.unlink(); reject(lambda: export(args)); zero.write_bytes(zb)
            check(not Path(args.output_dir).exists())
            before = TEST_PINS["ce"]; TEST_PINS["ce"] = "0" * 64; reject(lambda: export(args)); TEST_PINS["ce"] = before
            check(not Path(args.output_dir).exists())
            # Parity mismatch must fail even when a synthetic alternate CSV's
            # raw hash and its prediction/PM ancestors have been re-pinned.
            csv_bytes = paths["csv"].read_bytes(); rows = list(csv.reader(csv_bytes.decode().splitlines()))
            rows[1][1], rows[1][2] = rows[1][2], rows[1][1]
            with paths["csv"].open("w", newline="", encoding="utf-8") as f: csv.writer(f).writerows(rows)
            prediction["csv_sha256"] = sha(paths["csv"]); paths["prediction"].write_bytes(canonical(prediction))
            pm["csv_sha256"] = sha(paths["csv"]); pm["prediction_receipt_sha256"] = sha(paths["prediction"]); paths["pm"].write_bytes(canonical(pm))
            for key in ("csv", "prediction", "pm"): PINS[key] = (sha(paths[key]), paths[key].stat().st_size)
            reject(lambda: export(args)); check(not Path(args.output_dir).exists())
            args.split = "dev"; reject(lambda: export(args)); args.split = "test"
            args.output_dir = str(root / "outside_output"); reject(lambda: export(args))
    finally: globals().update(saved)
    return {"self_test_passed": True, "checks": checks, "actual_data_used": False, "network_used": False, "gpu_used": False}


class Parser(argparse.ArgumentParser):
    def error(self, message): raise Error(2)


def main(argv=None):
    try:
        p = Parser(description=__doc__); sub = p.add_subparsers(dest="command", required=True, parser_class=Parser)
        s = sub.add_parser("export"); s.add_argument("--split", choices=("test",), default="test")
        s.add_argument("--root", required=True); s.add_argument("--output-dir", required=True); sub.add_parser("self-test")
        args = p.parse_args(argv); result = self_test() if args.command == "self-test" else export(args)
        print(json.dumps(result, sort_keys=True, allow_nan=False)); return 0
    except Exception as e:
        code = e.code if isinstance(e, Error) else 7
        print(json.dumps({"error_code": code, "error_type": type(e).__name__})); return code


if __name__ == "__main__": raise SystemExit(main())
