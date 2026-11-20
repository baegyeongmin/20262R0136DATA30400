"""Numerical-only adapter on FROZEN E5 vectors: centered ridge query->product map; no score claimed.

    python gpu_e5_adapter.py self-test
    # 1) where the data and the E5 run live (root, once; no model weights are loaded):
    python gpu_e5_adapter.py --data-dir D --e5-run E [--pool-run P] --seal-dir S seal
    # 2) anywhere with the sealed copy (no datasets, no model weights):
    python gpu_e5_adapter.py --seal-dir S --run-dir A dev
    python gpu_e5_adapter.py --seal-dir S --run-dir A test

seal: every split comes ONLY through the frozen gpu_e5_probe.load_encoded(..., data_dir=D)
verifier (prepared/code/model files/receipt/vector hash/norms/order and dataset bytes).
Fit/dev gold labels are computed from the provided data via common.gold_indices in the
verified E5 query order (catalog order checked against the product order ids). With
--pool-run, the gpu_postrank 600 pools are verified by gpu_postrank.load_pool and must
follow the same query/catalog order. Vector files are copied byte-identically (sha equal
to the E5 receipt). S/seal.json records every file sha/size, the E5 identity (meta),
order ids, label counts, data hashes, pool fingerprint and the sealing code hashes.
Audit is never sealed. Test is included only if its E5 receipt exists.

dev / test (local): load_seal re-verifies the manifest signature, every file hash, order
hashes against the E5 meta, vector shapes/norms, labels and pools; it never bypasses the
frozen verifier (that ran at sealing). Products are unchanged. Fit ONLY on the 16,000 fit
pairs: centered ridge W (768x768, closed form) from query vectors to their gold product
vectors, alpha in {1, 10, 100}. Adapted query = L2(normalise((1-mix) q + mix L2(qW + b))),
mix in {0, .25, .5, 1}; mix 0 is the unadapted baseline (listed first). dev: full-catalog
exact top-200 (stable ties to the lower index) Recall@1/10/200 and, if sealed, Recall@10
inside the parent 600 pool; the best full-catalog dev Recall@10 is chosen (ties keep the
earlier entry) and frozen with the adapter weights; dev is selection-biased; no audit.
dev/test exports {split}_e5_adapter_scores.npz (pool, scores = cosine of adapted query
and product, pads -inf, query_ids, checkpoint_sha256 = adapter weights sha,
data_hashes_json, scoring_config_json identical for dev and test) for fusion tools that
use the gpu_late_fusion extra-score schema. Numeric stdout only. Errors: 1 unexpected,
2 CLI, 3 missing, 4 overwrite, 6 nonfinite, 7 hash/order/identity mismatch.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

import gpu_experiment as ge
import gpu_e5_probe as e5
from gpu_experiment import atomic_json, digest, emit, read_json, require, save_arrays, signature

VERSION = 1
ALPHAS = (1., 10., 100.)
MIXES = (0., .25, .5, 1.)
QUERY_SPLITS = ("fit", "dev", "test")
ROOT = Path(__file__).resolve().parent


def file_record(path):
    return {"sha256": digest(path), "size": Path(path).stat().st_size}


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


# ---------------------------------------------------------------- seal (root, verified)
def write_seal(seal_dir, encoded, labels, pools, data_hashes, pool_fingerprint):
    """encoded[split] = load_encoded() output plus 'path' (the verified source vector file)."""
    seal_dir.mkdir(parents=True, exist_ok=True)
    require(not (seal_dir / "seal.json").exists(), 4)
    metas = [v["meta"] for v in encoded.values()]
    require(all(m == metas[0] for m in metas), 7)  # one global E5 identity
    files = {}
    for split, value in encoded.items():
        target = seal_dir / f"vectors_{split}.npy"
        shutil.copyfile(value["path"], target)
        require(digest(target) == value["vector_sha256"], 7)  # byte-identical to the E5 receipt
        files[target.name] = file_record(target)
    save_arrays(seal_dir / "order.npz", **{f"{s}_ids": np.asarray(v["order_ids"]) for s, v in encoded.items()})
    save_arrays(seal_dir / "labels.npz", fit_labels=np.asarray(labels["fit"], np.int64),
                dev_labels=np.asarray(labels["dev"], np.int64))
    for split, pool in pools.items():
        save_arrays(seal_dir / f"pool_{split}.npz", pool=pool["pool"], query_ids=pool["query_ids"])
    files.update({p.name: file_record(p) for p in sorted(seal_dir.glob("*.npz"))})
    manifest = {"version": VERSION, "e5_meta": metas[0], "splits": {s: {"rows": len(v["order_ids"]),
                "vector_sha256": v["vector_sha256"]} for s, v in encoded.items()}, "files": files,
                "labels": {k: len(v) for k, v in labels.items()}, "data_hashes": data_hashes,
                "pools": sorted(pools), "pool_fingerprint": pool_fingerprint, "audit_sealed": False,
                "sealing_code": {n: digest(ROOT / n) for n in (Path(__file__).name, "gpu_e5_probe.py",
                                                                "gpu_experiment.py", "common.py")}}
    manifest["fingerprint"] = signature(manifest)
    atomic_json(seal_dir / "seal.json", manifest)
    return manifest


def seal(args):
    require(args.e5_run is not None, 3)
    encoded = {}
    for split in ("products", "fit", "dev", "test"):
        if split == "test" and not (args.e5_run / "vectors" / "test.json").exists():
            continue  # test sealed only when encoded
        value = e5.load_encoded(args.e5_run, split, data_dir=args.data_dir)  # frozen verifier, data bytes checked
        value["path"] = args.e5_run / "vectors" / f"{split}.npy"
        encoded[split] = value
    with tempfile.TemporaryDirectory(prefix="e5_seal_common_") as private:  # keep the seal listing minimal
        common, catalog, train, _, splits = ge.common_data(argparse.Namespace(data_dir=args.data_dir,
                                                                              run_dir=Path(private)))
        require([str(r["item_id"]) for r in catalog] == encoded["products"]["order_ids"], 7)
        labels = {}
        for split, indices in (("fit", splits[0]), ("dev", splits[1])):  # audit never touched
            rows = [train[int(i)] for i in indices]
            require([str(r["query_id"]) for r in rows] == encoded[split]["order_ids"], 7)
            labels[split] = common.gold_indices(catalog, rows)
    # The original E5 prepared dev labels (hash-verified by load_encoded) must agree exactly.
    with np.load(args.e5_run / "prepared" / "dev_labels.npz", allow_pickle=False) as z:
        require(np.array_equal(z["labels"], labels["dev"])
                and z["query_ids"].tolist() == encoded["dev"]["order_ids"], 7)
    pools, pool_fingerprint = {}, None
    if args.pool_run is not None:
        import gpu_postrank as gp
        for split in ("dev", "test"):
            if split not in encoded:
                continue
            meta, pool = gp.load_pool(argparse.Namespace(run_dir=args.pool_run, data_dir=args.data_dir), split)
            require(pool["query_ids"].tolist() == encoded[split]["order_ids"]
                    and meta["order_sha256"]["catalog"] == encoded["products"]["meta"]["order_sha256"]["catalog"], 7)
            pools[split], pool_fingerprint = pool, meta["fingerprint"]
    manifest = write_seal(args.seal_dir, encoded, labels, pools, encoded["products"]["meta"]["source_hashes"],
                          pool_fingerprint)
    emit(sealed=1, splits=len(encoded), pools=len(pools), fit_labels=len(labels["fit"]))
    del manifest


def load_seal(seal_dir):
    manifest = read_json(seal_dir / "seal.json")
    fingerprint = manifest.pop("fingerprint", None)
    require(signature(manifest) == fingerprint and manifest["version"] == VERSION, 7)
    manifest["fingerprint"] = fingerprint
    for name, record in manifest["files"].items():
        require((seal_dir / name).is_file() and file_record(seal_dir / name) == record, 7)
    meta = manifest["e5_meta"]
    with np.load(seal_dir / "order.npz", allow_pickle=False) as z:
        order = {k[:-4]: [str(v) for v in z[k].tolist()] for k in z.files}
    require(set(order) == set(manifest["splits"]) and {"products", "fit", "dev"} <= set(order), 7)
    vectors = {}
    for split, info in manifest["splits"].items():
        key = "catalog" if split == "products" else split
        require(signature(order[split]) == meta["order_sha256"][key] and len(order[split]) == info["rows"], 7)
        values = np.load(seal_dir / f"vectors_{split}.npy", mmap_mode="r", allow_pickle=False)
        require(values.dtype == np.float32 and values.shape[0] == info["rows"] == meta["counts"][split]
                and digest(seal_dir / f"vectors_{split}.npy") == info["vector_sha256"], 7)
        for start in range(0, len(values), 4096):
            part = np.asarray(values[start:start + 4096])
            require(np.isfinite(part).all() and np.allclose(np.linalg.norm(part, axis=1), 1, atol=1e-3), 6)
        vectors[split] = values
    with np.load(seal_dir / "labels.npz", allow_pickle=False) as z:
        labels = {"fit": z["fit_labels"], "dev": z["dev_labels"]}
    for split in ("fit", "dev"):
        require(len(labels[split]) == len(order[split]) == manifest["labels"][split]
                and labels[split].min() >= 0 and labels[split].max() < len(order["products"]), 7)
    pools = {}
    for split in manifest["pools"]:
        with np.load(seal_dir / f"pool_{split}.npz", allow_pickle=False) as z:
            pool = z["pool"]
            require(z["query_ids"].tolist() == order[split] and pool.max() < len(order["products"])
                    and pool.min() >= -1, 7)
        pools[split] = pool
    return manifest, vectors, order, labels, pools


# ---------------------------------------------------------------- adapter math (pure)
def fit_ridges(x, y, alphas):
    """Centered closed-form ridge for each alpha: W = (Xc'Xc + aI)^-1 Xc'Yc, b = ym - xm W."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    xm, ym = x.mean(0), y.mean(0)
    xc, yc = x - xm, y - ym
    gram, cross = xc.T @ xc, xc.T @ yc
    out = {}
    for alpha in alphas:
        w = np.linalg.solve(gram + alpha * np.eye(len(gram)), cross)
        out[alpha] = (w.astype(np.float32), (ym - xm @ w).astype(np.float32))
    return out


def adapt(q, w, b, mix):
    q = np.asarray(q, np.float32)
    if mix == 0:
        return unit(q)
    return unit((1 - mix) * q + mix * unit(q @ w + b)).astype(np.float32)


def full_topk(q, d, k=200, chunk=256):
    out = np.empty((len(q), k), np.int32)
    for start in range(0, len(q), chunk):
        scores = q[start:start + chunk] @ np.asarray(d).T
        out[start:start + chunk] = np.argsort(-scores, axis=1, kind="stable")[:, :k]  # ties: lower index
    return out


def pool_scores(pool, q, d, chunk=256):
    out = np.full(pool.shape, -np.inf, np.float32)
    for start in range(0, len(pool), chunk):
        part = pool[start:start + chunk]
        values = np.einsum("bd,bkd->bk", q[start:start + chunk], np.asarray(d)[np.where(part >= 0, part, 0)])
        out[start:start + chunk] = np.where(part >= 0, values, -np.inf)
    return out


def recall(ranked, labels, k):
    return float(np.mean(np.any(ranked[:, :k] == labels[:, None], axis=1)))


def grid(q_dev, d, labels, ridges, pool=None):
    trials, best = [], None
    configs = [(None, 0.)] + [(a, m) for a in ALPHAS for m in MIXES if m > 0]  # baseline first
    for alpha, mix in configs:
        w, b = ridges[alpha] if alpha is not None else (None, None)
        q = adapt(q_dev, w, b, mix)
        ranked = full_topk(q, d)
        trial = {"alpha": alpha, "mix": mix, **{f"recall_at_{k}": recall(ranked, labels, k) for k in (1, 10, 200)}}
        if pool is not None:
            order = np.argsort(-pool_scores(pool, q, d), axis=1, kind="stable")
            trial["pool_recall_at_10"] = recall(np.take_along_axis(pool, order, 1), labels, 10)
        trials.append(trial)
        if best is None or trial["recall_at_10"] > best["recall_at_10"]:
            best = trial
    return trials, best


# ---------------------------------------------------------------- dev / test
def scoring_config(manifest, recipe, weights_sha):
    # Identical for dev and test exports.
    return {"kind": "frozen_e5_ridge_adapter", "e5_fingerprint": manifest["e5_meta"]["fingerprint"],
            "e5_weights_sha256": manifest["e5_meta"]["weights_sha256"], "seal_fingerprint": manifest["fingerprint"],
            "pool_fingerprint": manifest["pool_fingerprint"], "alpha": recipe["alpha"], "mix": recipe["mix"],
            "adapter_sha256": weights_sha, "adapter_code_sha256": digest(Path(__file__)), "products_unchanged": True}


def export(path, pool, scores, ids, checkpoint, hashes, config):
    save_arrays(path, pool=pool, scores=scores, query_ids=np.asarray(ids), checkpoint_sha256=np.array(checkpoint),
                data_hashes_json=np.array(json.dumps(hashes, sort_keys=True)),
                scoring_config_json=np.array(json.dumps(config, sort_keys=True)))


def dev(args):
    require(not (args.run_dir / "recipe.json").exists(), 4)
    manifest, vectors, order, labels, pools = load_seal(args.seal_dir)
    d = np.asarray(vectors["products"])
    ridges = fit_ridges(vectors["fit"], d[labels["fit"]], ALPHAS)  # fit pairs only
    trials, best = grid(np.asarray(vectors["dev"]), d, labels["dev"], ridges, pools.get("dev"))
    for trial in trials:
        emit(**{k: (-1. if v is None else v) for k, v in trial.items()})
    args.run_dir.mkdir(parents=True, exist_ok=True)
    w, b = ridges[best["alpha"]] if best["alpha"] is not None else (np.eye(d.shape[1], dtype=np.float32),
                                                                    np.zeros(d.shape[1], np.float32))
    weights = args.run_dir / "adapter.npz"
    save_arrays(weights, w=w, b=b, alpha=np.array(-1. if best["alpha"] is None else best["alpha"]),
                mix=np.array(best["mix"]))
    recipe = {"version": VERSION, "alpha": best["alpha"], "mix": best["mix"], "adapter_sha256": digest(weights),
              "seal_fingerprint": manifest["fingerprint"], "grid": {"alphas": list(ALPHAS), "mixes": list(MIXES)},
              "selection": "full-catalog dev Recall@10; selection-biased", "audit_used": False,
              "fit_rows": len(labels["fit"]), "adapter_code_sha256": digest(Path(__file__))}
    recipe["fingerprint"] = signature(recipe)
    atomic_json(args.run_dir / "recipe.json", recipe)
    atomic_json(args.run_dir / "dev_receipt.json", {"recipe_fingerprint": recipe["fingerprint"], "trials": trials,
                                                     "best": best, "selection_biased": True})
    if "dev" in pools:
        q = adapt(vectors["dev"], w, b, best["mix"])
        export(args.run_dir / "dev_e5_adapter_scores.npz", pools["dev"], pool_scores(pools["dev"], q, d), order["dev"],
               recipe["adapter_sha256"], manifest["data_hashes"], scoring_config(manifest, recipe, recipe["adapter_sha256"]))
    emit(recipe_frozen=1, alpha=-1. if best["alpha"] is None else best["alpha"], mix=best["mix"],
         best_dev_recall_at_10=best["recall_at_10"])


def test(args):
    target = args.run_dir / "test_e5_adapter_scores.npz"
    require(not target.exists(), 4)
    recipe = read_json(args.run_dir / "recipe.json")
    fingerprint = recipe.pop("fingerprint", None)
    require(signature(recipe) == fingerprint and recipe["adapter_code_sha256"] == digest(Path(__file__)), 7)
    manifest, vectors, order, _, pools = load_seal(args.seal_dir)
    require(recipe["seal_fingerprint"] == manifest["fingerprint"] and "test" in vectors and "test" in pools, 7)
    require(digest(args.run_dir / "adapter.npz") == recipe["adapter_sha256"], 7)
    with np.load(args.run_dir / "adapter.npz", allow_pickle=False) as z:
        w, b = z["w"], z["b"]
    d = np.asarray(vectors["products"])
    q = adapt(vectors["test"], w, b, recipe["mix"])
    export(target, pools["test"], pool_scores(pools["test"], q, d), order["test"], recipe["adapter_sha256"],
           manifest["data_hashes"], scoring_config(manifest, recipe, recipe["adapter_sha256"]))
    emit(test_export_complete=1, queries=len(order["test"]))


# ---------------------------------------------------------------- self-test
def self_test(args):
    """Synthetic only: ridge, adaptation, top-k ties, grid, seal round trip, tamper, export."""
    rng = np.random.default_rng(0)
    checks = 0
    x = rng.normal(size=(400, 8))
    true_w = rng.normal(size=(8, 8))
    y = x @ true_w + 3.
    w, b = fit_ridges(x, y, (1e-8,))[1e-8]
    require(np.allclose(w, true_w, atol=1e-4) and np.allclose(b, 3., atol=1e-3))  # exact recovery, centered
    heavy = fit_ridges(x, y, (1e6,))[1e6][0]
    require(np.abs(heavy).max() < np.abs(w).max())  # shrinkage
    checks += 1
    q = unit(rng.normal(size=(5, 8))).astype(np.float32)
    require(np.allclose(adapt(q, None, None, 0.), q) and np.allclose(np.linalg.norm(adapt(q, w, b, .5), axis=1), 1))
    require(np.allclose(adapt(q, w, b, 1.), unit(q @ w + b), atol=1e-6))
    checks += 1
    d = np.zeros((50000, 3), np.float32)
    d[:, 0] = 1
    d[49999] = [0, 1, 0]
    d[7] = d[3] = [0, 0, 1]
    ranked = full_topk(np.array([[0, 1, 0], [0, 0, 1]], np.float32), d, k=2)
    require(ranked[0, 0] == 49999 and ranked[1].tolist() == [3, 7])
    checks += 1
    n_products, dim = 3000, 16
    products = unit(rng.normal(size=(n_products, dim))).astype(np.float32)
    rotation = np.linalg.qr(rng.normal(size=(dim, dim)))[0]
    make = lambda labels: unit(products[labels] @ rotation.T + .05 * rng.normal(size=(len(labels), dim))).astype(np.float32)
    fit_labels, dev_labels = rng.integers(0, n_products, 2000), rng.integers(0, n_products, 300)
    ridges = fit_ridges(make(fit_labels), products[fit_labels], ALPHAS)
    dev_q = make(dev_labels)
    pool = np.stack([np.r_[dev_labels[i], rng.choice(n_products, 59, replace=False)] for i in range(300)]).astype(np.int32)
    pool[:, -2:] = -1
    trials, best = grid(dev_q, products, dev_labels, ridges, pool)
    require(len(trials) == 1 + len(ALPHAS) * 3 and trials[0]["alpha"] is None and trials[0]["mix"] == 0)
    require(best["recall_at_10"] > trials[0]["recall_at_10"] and best["mix"] > 0)  # adapter undoes the rotation
    checks += 1
    with tempfile.TemporaryDirectory(prefix="e5_adapter_", ignore_cleanup_errors=True) as temporary:
        root = Path(temporary)
        sources = root / "src"
        sources.mkdir()
        meta = {"fingerprint": "E5FP", "weights_sha256": "W", "counts": {"products": n_products, "fit": 2000, "dev": 300},
                "order_sha256": {}, "source_hashes": {"catalog.json": "c"}}
        ids = {"products": [f"P{i}" for i in range(n_products)], "fit": [f"F{i}" for i in range(2000)],
               "dev": [f"D{i}" for i in range(300)]}
        arrays = {"products": products, "fit": make(fit_labels), "dev": dev_q}
        encoded = {}
        for split, values in arrays.items():
            np.save(sources / f"{split}.npy", values)
            meta["order_sha256"]["catalog" if split == "products" else split] = signature(ids[split])
        for split in arrays:
            encoded[split] = {"meta": meta, "order_ids": ids[split], "vector_sha256": digest(sources / f"{split}.npy"),
                              "path": sources / f"{split}.npy"}
        pools = {"dev": {"pool": pool, "query_ids": np.asarray(ids["dev"])}}
        manifest = write_seal(root / "seal", encoded, {"fit": fit_labels, "dev": dev_labels}, pools,
                              meta["source_hashes"], "POOLFP")
        loaded = load_seal(root / "seal")
        require(loaded[0]["fingerprint"] == manifest["fingerprint"] and np.array_equal(loaded[3]["fit"], fit_labels))
        # Exact sealed schema: file set, npz keys, manifest keys.
        require(sorted(p.name for p in (root / "seal").iterdir()) == sorted(
            ["seal.json", "order.npz", "labels.npz", "pool_dev.npz", "vectors_products.npy", "vectors_fit.npy",
             "vectors_dev.npy"]))
        for name, keys in (("order.npz", {"products_ids", "fit_ids", "dev_ids"}),
                           ("labels.npz", {"fit_labels", "dev_labels"}), ("pool_dev.npz", {"pool", "query_ids"})):
            with np.load(root / "seal" / name, allow_pickle=False) as z:
                require(set(z.files) == keys)
        require(set(manifest) == {"version", "e5_meta", "splits", "files", "labels", "data_hashes", "pools",
                                  "pool_fingerprint", "audit_sealed", "sealing_code", "fingerprint"}
                and set(manifest["files"]) == {p.name for p in (root / "seal").iterdir()} - {"seal.json"}
                and manifest["audit_sealed"] is False and manifest["labels"] == {"fit": 2000, "dev": 300})
        with np.load(root / "seal" / "labels.npz", allow_pickle=False) as z:
            require(z["fit_labels"].dtype == np.int64 and z["dev_labels"].dtype == np.int64)
        args_ns = argparse.Namespace(seal_dir=root / "seal", run_dir=root / "adapter")
        dev(args_ns)
        recipe = read_json(root / "adapter" / "recipe.json")
        require(recipe["mix"] == best["mix"] and recipe["alpha"] == best["alpha"])
        with np.load(root / "adapter" / "dev_e5_adapter_scores.npz", allow_pickle=False) as z:
            require({"pool", "scores", "query_ids", "checkpoint_sha256", "data_hashes_json",
                     "scoring_config_json"} == set(z.files) and np.isneginf(z["scores"][:, -1]).all()
                    and str(z["checkpoint_sha256"]) == recipe["adapter_sha256"])
            dev_config = str(z["scoring_config_json"])
        require(dev_config == json.dumps(scoring_config(manifest, recipe, recipe["adapter_sha256"]), sort_keys=True))
        checks += 1
        broken = dict(manifest)
        broken["labels"] = {"fit": 1999, "dev": 300}  # re-signed manifest with a wrong label count
        broken.pop("fingerprint")
        broken["fingerprint"] = signature(broken)
        atomic_json(root / "seal" / "seal.json", broken)
        try:
            load_seal(root / "seal")
        except ge.ExperimentError as error:
            require(error.code == 7)
        else:
            raise AssertionError("label mismatch accepted")
        atomic_json(root / "seal" / "seal.json", manifest)
        load_seal(root / "seal")
        with (root / "seal" / "vectors_dev.npy").open("r+b") as handle:  # tampered sealed vector bytes
            handle.seek(-4, 2)
            handle.write(bytes([0, 0, 0, 0]))
        try:
            load_seal(root / "seal")
        except ge.ExperimentError as error:
            require(error.code == 7)
        else:
            raise AssertionError("tampered seal accepted")
        checks += 1
    emit(self_test_passed=1, checks=checks)


# ---------------------------------------------------------------- CLI
def parser_for():
    parser = ge.NumericParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    def paths(p, suppress=False):
        default = lambda value: argparse.SUPPRESS if suppress else value
        p.add_argument("--data-dir", type=Path, default=default(Path(os.environ.get(
            "PROJECT_DATA", ROOT.parent / "project_release" / "project_release"))))
        p.add_argument("--e5-run", type=Path, default=default(None))
        p.add_argument("--pool-run", type=Path, default=default(None))
        p.add_argument("--seal-dir", type=Path, default=default(ROOT / "gpu_runs" / "e5_seal_v1"))
        p.add_argument("--run-dir", type=Path, default=default(ROOT / "gpu_runs" / "e5_adapter_v1"))

    paths(parser)
    commands = parser.add_subparsers(dest="command", required=True, parser_class=ge.NumericParser)
    for name, func in (("seal", seal), ("dev", dev), ("test", test), ("self-test", self_test)):
        p = commands.add_parser(name)
        paths(p, True)
        p.set_defaults(func=func)
    return parser


def main(argv=None):
    try:
        args = parser_for().parse_args(argv)
        for name in ("data_dir", "e5_run", "pool_run", "seal_dir", "run_dir"):
            value = getattr(args, name)
            setattr(args, name, None if value is None else value.expanduser().resolve())
        inside = lambda a, b: a == b or b in a.parents
        sources = [p for p in (args.data_dir, args.e5_run, args.pool_run) if p is not None]
        legacy = [ROOT / n for n in ("cache", "output", "models", ".git")]
        for out in (args.seal_dir, args.run_dir):
            require(not any(inside(out, p) or inside(p, out) for p in sources + legacy), 2)
        require(not inside(args.run_dir, args.seal_dir) and not inside(args.seal_dir, args.run_dir), 2)
        ge.libs()
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=4):
            args.func(args)
        return 0
    except ge.ExperimentError as error:
        emit(error_code=error.code)
        return error.code
    except KeyboardInterrupt:
        emit(interrupted=1)
        return 130
    except Exception:
        emit(error_code=1)  # never print tracebacks that could contain dataset text
        return 1


if __name__ == "__main__":
    sys.exit(main())
