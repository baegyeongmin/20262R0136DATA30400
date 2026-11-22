"""Numeric-only CPU FP32 parity diagnosis of frozen/fresh E5 epoch-0 vectors.

No model, tokenizer, training, network, policy change, threshold relaxation or
model selection. Reads only retained numeric seal arrays and downloaded fresh
dev shards. Verifies artifact hashes, order and shard provenance; never emits
vectors, IDs, token values or per-query results. Metrics use exact rank counts
with stable lower-catalog-index ties and stable pool-position ties. Margins are
gold score minus kth-highest NON-gold score; distributions, not rows, are saved.

    python analyze_e5_dual_parity.py
    python analyze_e5_dual_parity.py --fresh-dir DOWNLOADED/eval/0/dev --output NEW

Default output output/kaggle_20261123/parity_analysis.json; no overwrite.
Missing fresh inputs return numeric code3 immediately; no polling or extraction.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
import numpy as np

ROOT = Path(__file__).resolve().parent
REFERENCE = {"full_r1": .2295, "full_r10": .4995, "full_r200": .909, "pool_r10": .5105}


class Error(Exception):
    def __init__(self, code): self.code = code


def require(value, code=7):
    if not value: raise Error(code)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""): h.update(block)
    return h.hexdigest()


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def verify(path, record):
    require(path.is_file(), 3)
    require(path.stat().st_size == record["size"] and sha(path) == record["sha256"])


def distribution(values):
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    values = values[np.isfinite(values)]
    if not len(values): return {"count": 0}
    result = {"count": len(values), "mean": float(values.mean()), "std": float(values.std())}
    result.update({"p" + str(p): float(v) for p, v in zip((0, 1, 5, 50, 95, 99, 100),
        np.percentile(values, (0, 1, 5, 50, 95, 99, 100)))})
    return result


def load_inputs(seal_dir, fresh_dir):
    names = ("vectors_products.npy", "vectors_dev.npy", "labels.npz", "order.npz", "pool_dev.npz")
    require((seal_dir / "seal.json").is_file() and fresh_dir.is_dir(), 3)
    seal = read(seal_dir / "seal.json")
    for name in names: verify(seal_dir / name, seal["files"][name])
    products = np.load(seal_dir / "vectors_products.npy", mmap_mode="r", allow_pickle=False)
    frozen = np.load(seal_dir / "vectors_dev.npy", mmap_mode="r", allow_pickle=False)
    with np.load(seal_dir / "labels.npz", allow_pickle=False) as z: gold = z["dev_labels"]
    with np.load(seal_dir / "order.npz", allow_pickle=False) as z:
        ids, products_ids = z["dev_ids"], z["products_ids"]
    with np.load(seal_dir / "pool_dev.npz", allow_pickle=False) as z:
        pool = z["pool"]
        require(np.array_equal(z["query_ids"], ids))
    require(products.shape == (50000, 768) and frozen.shape == (2000, 768)
        and products.dtype == np.float32 and frozen.dtype == np.float32
        and len(products_ids) == 50000 and len(ids) == 2000 and gold.shape == (2000,)
        and pool.shape == (2000, 600) and pool.min() >= -1 and pool.max() < 50000
        and gold.min() >= 0 and gold.max() < 50000)
    require((fresh_dir / "manifest.json").is_file(), 3)
    manifest = read(fresh_dir / "manifest.json")
    require(manifest["epoch"] == 0 and manifest["split"] == "dev"
        and all(isinstance(manifest[n], str) and len(manifest[n]) == 64 for n in ("identity", "model")))
    stamp = signature(manifest); fresh = np.empty(frozen.shape, np.float32); hashes = {}
    for start in range(0, len(ids), 256):
        end = min(start + 256, len(ids)); path = fresh_dir / f"{start:06d}.npz"
        receipt = path.with_suffix(".json")
        require(path.is_file() and receipt.is_file(), 3)
        proof = read(receipt); require(proof["stamp"] == stamp); verify(path, proof["file"])
        with np.load(path, allow_pickle=False) as z:
            require(set(z.files) == {"vectors", "order_ids"}
                and np.array_equal(z["order_ids"], ids[start:end]))
            values = z["vectors"]
            require(values.shape == (end - start, 768) and values.dtype == np.float32
                and np.isfinite(values).all())
            fresh[start:end] = values
        hashes[path.name] = proof["file"]["sha256"]
    require(np.isfinite(products).all() and np.isfinite(frozen).all())
    return products, frozen, fresh, pool, gold, {"seal_sha256": sha(seal_dir / "seal.json"),
        "files": {n: seal["files"][n] for n in names}, "fresh_manifest_sha256": sha(fresh_dir / "manifest.json"),
        "fresh_stamp": stamp, "fresh_shards": hashes, "shards_verified": len(hashes),
        "query_order_verified": True, "catalog_order_sha256": signature(products_ids.tolist())}


def retrieval(queries, products, pool, gold, batch):
    n, catalog = len(queries), len(products)
    ranks = np.empty(n, np.int64); pool_ranks = np.empty(n, np.int64)
    margins = np.empty((n, 3), np.float32); pool_margin = np.full(n, np.nan, np.float32)
    first = np.empty(n, np.int64)
    catalog_positions = np.arange(catalog)[None, :]
    pool_positions = np.arange(pool.shape[1])[None, :]
    require(catalog >= 201 and pool.shape[1] >= 11)
    for start in range(0, n, batch):
        end = min(start + batch, n); g = gold[start:end]; p = pool[start:end]
        scores = np.asarray(queries[start:end], np.float32) @ products.T
        require(scores.dtype == np.float32 and np.isfinite(scores).all(), 6)
        row = np.arange(end - start); gs = scores[row, g].copy()
        first[start:end] = scores.argmax(1)
        ranks[start:end] = (scores > gs[:, None]).sum(1) + (
            (scores == gs[:, None]) & (catalog_positions < g[:, None])).sum(1)
        ps = np.take_along_axis(scores, np.where(p >= 0, p, 0), 1)
        ps = np.where(p >= 0, ps, -np.inf)
        contains = (p == g[:, None]).any(1); position = (p == g[:, None]).argmax(1)
        pr = (ps > gs[:, None]).sum(1) + ((ps == gs[:, None]) & (pool_positions < position[:, None])).sum(1)
        pool_ranks[start:end] = np.where(contains, pr, pool.shape[1])
        ps[row[contains], position[contains]] = -np.inf
        cutoff = np.partition(ps, ps.shape[1] - 10, axis=1)[:, -10]
        pool_margin[start:end] = np.where(contains, gs - cutoff, np.nan)
        scores[row, g] = -np.inf
        threshold = np.partition(scores, (catalog - 1, catalog - 10, catalog - 200), axis=1)
        margins[start:end] = gs[:, None] - threshold[:, [-1, -10, -200]]
    metrics = {"full_r1": float((ranks < 1).mean()), "full_r10": float((ranks < 10).mean()),
        "full_r200": float((ranks < 200).mean()), "pool_r10": float((pool_ranks < 10).mean())}
    return {"metrics": metrics, "rank": ranks, "pool_rank": pool_ranks,
        "margin": margins, "pool_margin": pool_margin, "first": first}


def flips(old_rank, new_rank, cutoff, old_margin, new_margin):
    old_hit, new_hit = old_rank < cutoff, new_rank < cutoff
    gain, loss = ~old_hit & new_hit, old_hit & ~new_hit
    changed = gain | loss
    return {"old_hits": int(old_hit.sum()), "new_hits": int(new_hit.sum()),
        "gains": int(gain.sum()), "losses": int(loss.sum()), "changed": int(changed.sum()),
        "old_margin_changed": distribution(old_margin[changed]),
        "new_margin_changed": distribution(new_margin[changed]),
        "old_abs_margin_changed": distribution(np.abs(old_margin[changed])),
        "new_abs_margin_changed": distribution(np.abs(new_margin[changed])),
        "old_margin_gains": distribution(old_margin[gain]), "new_margin_gains": distribution(new_margin[gain]),
        "old_margin_losses": distribution(old_margin[loss]), "new_margin_losses": distribution(new_margin[loss])}


def analyze(args):
    require(not args.output.exists(), 4)
    started = time.perf_counter()
    products, frozen, fresh, pool, gold, provenance = load_inputs(args.seal_dir, args.fresh_dir)
    old64, new64 = np.asarray(frozen, np.float64), fresh.astype(np.float64)
    old_norm, new_norm = np.linalg.norm(old64, axis=1), np.linalg.norm(new64, axis=1)
    cosines = np.sum(old64 * new64, axis=1) / (old_norm * new_norm)
    differences = np.abs(np.asarray(frozen) - fresh)
    parity = {"cosine": distribution(cosines), "max_abs_difference": float(differences.max()),
        "mean_abs_difference": float(differences.mean()), "per_query_max_abs_difference": distribution(differences.max(1)),
        "frozen_norm": distribution(old_norm), "fresh_norm": distribution(new_norm),
        "queries_identical_bytes": int(np.all(np.asarray(frozen) == fresh, axis=1).sum())}
    del old64, new64, differences
    old = retrieval(frozen, products, pool, gold, args.batch)
    new = retrieval(fresh, products, pool, gold, args.batch)
    boundaries = {"full_r" + str(k): flips(old["rank"], new["rank"], k, old["margin"][:, j], new["margin"][:, j])
        for j, k in enumerate((1, 10, 200))}
    boundaries["pool_r10"] = flips(old["pool_rank"], new["pool_rank"], 10, old["pool_margin"], new["pool_margin"])
    result = {"version": 1, "queries": 2000, "catalog": 50000, "dimension": 768, "pool_width": 600,
        "dtype": "float32", "cpu_only": True, "stable_ties": True, "reference": REFERENCE,
        "frozen_metrics": old["metrics"], "fresh_metrics": new["metrics"],
        "frozen_minus_reference": {n: old["metrics"][n] - REFERENCE[n] for n in REFERENCE},
        "fresh_minus_reference": {n: new["metrics"][n] - REFERENCE[n] for n in REFERENCE},
        "reference_exactly_reproduced_by_frozen": old["metrics"] == REFERENCE,
        "embedding_parity": parity, "boundary_flips": boundaries,
        "full_gold_rank_changed": int((old["rank"] != new["rank"]).sum()),
        "full_gold_abs_rank_difference": distribution(np.abs(old["rank"] - new["rank"])),
        "pool_gold_rank_changed": int((old["pool_rank"] != new["pool_rank"]).sum()),
        "top1_prediction_changed": int((old["first"] != new["first"]).sum()),
        "pool_gold_absent": int((~(pool == gold[:, None]).any(1)).sum()),
        "provenance": provenance, "source_sha256": sha(Path(__file__)),
        "elapsed_seconds": time.perf_counter() - started,
        "thresholds_changed": False, "model_selected": False, "audit_used": False}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_name(args.output.name + ".tmp")
    temp.write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(args.output)
    print(json.dumps({"analysis_complete": 1, "queries": 2000,
        "frozen_full_r10": old["metrics"]["full_r10"], "fresh_full_r10": new["metrics"]["full_r10"],
        "frozen_pool_r10": old["metrics"]["pool_r10"], "fresh_pool_r10": new["metrics"]["pool_r10"],
        "cosine_min": parity["cosine"]["p0"], "cosine_mean": parity["cosine"]["mean"],
        "max_abs_difference": parity["max_abs_difference"]}, sort_keys=True), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal-dir", type=Path, default=ROOT / "gpu_runs/e5_seal_v1")
    parser.add_argument("--fresh-dir", type=Path, default=ROOT / "output/kaggle_20261123/version2_failure/e5_dual/eval/0/dev")
    parser.add_argument("--output", type=Path, default=ROOT / "output/kaggle_20261123/parity_analysis.json")
    parser.add_argument("--batch", type=int, default=32)
    try:
        args = parser.parse_args(argv); require(args.batch > 0, 2)
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=4): analyze(args)
        return 0
    except KeyboardInterrupt: print('{"interrupted":1}'); return 130
    except Exception as error:
        code = getattr(error, "code", 1); print(json.dumps({"error_code": code})); return code


if __name__ == "__main__": sys.exit(main())
