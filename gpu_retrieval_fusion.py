"""Label-free rank fusion over the frozen gpu_postrank pools (CPU); no score claimed.

CLI (path flags may precede or follow the subcommand)::

    python gpu_retrieval_fusion.py self-test
    python gpu_retrieval_fusion.py --data-dir D --pool-run P --words-run W --category-run C --run-dir F dev
    python gpu_retrieval_fusion.py --data-dir D --pool-run P --words-run W --category-run C --run-dir F test

Inputs (all read-only, all verified):
  P  gpu_postrank pool via gpu_postrank.load_pool (pool code/data/artifact hashes; P
     must not have been edited after prepare-pool). Its sparse_rank is the rank in
     the rare+presence RRF list and contributes only where present (>= 0).
  W  gpu_words run via gpu_words.load_run (selected model, products.npy, dev
     vectors, alignment); its model digest must equal the pool's word model. Test
     query vectors are verified by prediction_manifest.json (model, vectors, order).
  C  gpu_category run via load_category_run (dev/test/catalog alignment).
For every pool item: word = cosine(word query vector, products.npy row), computed in
--chunk query blocks (bounded memory); category = gpu_category.score_pairs cosine.
Both are ranked WITHIN each query's full pool (stable: ties keep pool position).
Score = 1/(31+sparse_rank) [if present] + w_word/(31+word rank) + w_cat/(31+category
rank); pads are -inf and never returned; final ties keep pool position.

dev: grid sparse weight 1, w_word in {.25,.5,1,2}, w_cat in {0,.1,.25,.5}; reports
sparse-only and word-only checks (not selectable); best dev Recall@10 (ties keep
the earlier grid entry) is frozen in F/recipe.json with split-independent
provenance (pool fingerprint, word model/products digests, category manifest,
data and code hashes). Dev was used for selection: its numbers are
selection-biased (F/dev_receipt.json). test: loads the exact recipe, recomputes
and requires identical provenance, applies the frozen weights and writes
F/predictions.csv via common.submit (no overwrite). No gold, no test tuning, no audit.
CPU, 4 threads. Numeric stdout only. Errors: 1 unexpected, 2 CLI, 3 missing/invalid,
4 overwrite refused, 6 nonfinite, 7 provenance/order mismatch.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import os
from pathlib import Path
import sys

import numpy as np

import gpu_experiment as ge
import gpu_expand as gx
import gpu_postrank as gp
from gpu_experiment import atomic_json, digest, emit, read_json, require, signature

VERSION = 1
OFFSET = 30
WORD_WEIGHTS = (.25, .5, 1., 2.)
CATEGORY_WEIGHTS = (0., .1, .25, .5)
ROOT = Path(__file__).resolve().parent


def code_hashes():
    return {n: digest(ROOT / n) for n in (Path(__file__).name, "gpu_postrank.py", "gpu_words.py",
                                          "gpu_category.py", "gpu_expand.py", "gpu_experiment.py", "common.py")}


# ---------------------------------------------------------------- pure ranking
def pool_cosine(query_vectors, products, pool, chunk):
    """cos(query, product) for each real pool item, in bounded query chunks; pads = -inf."""
    q = query_vectors / np.maximum(np.linalg.norm(query_vectors, axis=1, keepdims=True), 1e-20)
    out = np.full(pool.shape, -np.inf, np.float32)
    for start in range(0, len(pool), chunk):
        part = pool[start:start + chunk]
        docs = np.asarray(products[np.where(part >= 0, part, 0)], np.float32)  # [chunk, width, dim]
        docs /= np.maximum(np.linalg.norm(docs, axis=2, keepdims=True), 1e-20)
        values = np.einsum("bd,bkd->bk", q[start:start + chunk].astype(np.float32), docs)
        out[start:start + chunk] = np.where(part >= 0, values, -np.inf)
    require(np.isfinite(out[pool >= 0]).all(), 6)
    return out


def within_rank(values, pool):
    """Rank (0 = best) among each query's real pool items; ties keep pool position; pads -1."""
    order = np.argsort(-np.where(pool >= 0, values, -np.inf), axis=1, kind="stable")
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.broadcast_to(np.arange(pool.shape[1]), pool.shape), 1)
    return np.where(pool >= 0, rank, -1)


def fuse(pool, sparse_rank, word_rank, category_rank, w_sparse, w_word, w_category, k=10):
    term = lambda rank, w: w * np.where(rank >= 0, 1. / (OFFSET + 1. + np.maximum(rank, 0)), 0.)
    score = term(sparse_rank, w_sparse) + term(word_rank, w_word) + term(category_rank, w_category)
    score = np.where(pool >= 0, score, -np.inf)
    top = np.take_along_axis(pool, np.argsort(-score, axis=1, kind="stable")[:, :k], 1)
    require((top >= 0).all(), 3)  # every row needs >= k real candidates
    return top


def recall(top, labels):
    return float(np.mean(np.any(top == labels[:, None], axis=1)))


def grid_search(pool, ranks, labels):
    """Grid (sparse weight 1) + non-selectable sparse-only / word-only checks."""
    sparse, word, category = ranks
    checks = {"sparse_only_recall_at_10": recall(fuse(pool, sparse, word, category, 1, 0, 0), labels),
              "word_only_recall_at_10": recall(fuse(pool, sparse, word, category, 0, 1, 0), labels)}
    grid, best = [], None
    for w_word in WORD_WEIGHTS:
        for w_category in CATEGORY_WEIGHTS:
            value = recall(fuse(pool, sparse, word, category, 1., w_word, w_category), labels)
            grid.append({"w_sparse": 1., "w_word": w_word, "w_category": w_category, "dev_recall_at_10": value})
            if best is None or value > best["dev_recall_at_10"]:  # ties keep the earlier entry
                best = grid[-1]
    return grid, best, checks


# ---------------------------------------------------------------- verified inputs
def inputs(args, split):
    """Verified pool + per-item ranks for one split, and split-independent provenance."""
    import gpu_words as gw
    import gpu_category as gc
    require(None not in (args.pool_run, args.words_run, args.category_run), 2)
    pool_meta, pool = gp.load_pool(argparse.Namespace(run_dir=args.pool_run, data_dir=args.data_dir), split)
    query_ids = pool["query_ids"].tolist()
    manifest, selected = gw.load_run(argparse.Namespace(run_dir=args.words_run, data_dir=args.data_dir))
    require(selected["model_sha256"] == pool_meta["word_model_sha256"]
            and selected["split_hash"] == pool_meta["split_hash"]
            and selected["source_hashes"] == pool_meta["source_hashes"], 7)
    products = np.load(args.words_run / "products.npy", mmap_mode="r", allow_pickle=False)
    require(products.shape[0] == 50000, 7)
    if split == "dev":
        with np.load(args.words_run / "alignment.npz", allow_pickle=False) as z:
            require(z["dev_query_ids"].tolist() == query_ids, 7)
        vectors_path = args.words_run / "dev_vectors.npy"
    else:
        prediction = read_json(args.words_run / "prediction_manifest.json")
        vectors_path = args.words_run / "test_vectors.npy"
        require(prediction["model_sha256"] == selected["model_sha256"]
                and prediction["test_vectors_sha256"] == digest(vectors_path)
                and prediction["test_order_sha256"] == gw.signature(query_ids), 7)
    vectors = np.load(vectors_path, allow_pickle=False)
    require(vectors.shape == (len(query_ids), products.shape[1]), 7)
    run = gc.load_category_run(args.category_run, data_dir=args.data_dir)
    alignment = run["alignment"]
    require((alignment["dev_query_ids"] if split == "dev" else alignment["test_query_ids"]).tolist() == query_ids, 7)
    if pool_meta["category"] is not None:
        require(pool_meta["category"]["manifest_sha256"] == digest(args.category_run / "manifest.json"), 7)
    p = pool["pool"]
    word_rank = within_rank(pool_cosine(vectors, products, p, args.chunk), p)
    coherence = gc.score_pairs(run["query_" + split], run["products"], np.where(p >= 0, p, 0))
    category_rank = within_rank(coherence, p)
    return p, query_ids, (pool["sparse_rank"], word_rank, category_rank), provenance(args, pool_meta, selected,
                                                                                       manifest), pool_meta


def provenance(args, pool_meta, selected, manifest):
    """Split-independent: identical for dev and test of the same inputs."""
    return {"pool_fingerprint": pool_meta["fingerprint"], "pool_code_hashes": pool_meta["code_hashes"],
            "word_model_sha256": selected["model_sha256"],
            "word_products_sha256": manifest["artifacts"]["products.npy"],
            "category_manifest_sha256": digest(args.category_run / "manifest.json"),
            "source_hashes": gx.data_hashes(args),  # takes the args namespace (uses args.data_dir)
            "code_hashes": code_hashes()}


def dev(args):
    recipe_path = args.run_dir / "recipe.json"
    require(not recipe_path.exists(), 4)
    pool, query_ids, ranks, provenance, pool_meta = inputs(args, "dev")
    common, catalog, train, _, splits = ge.common_data(args, test=False)
    rows = [train[int(i)] for i in splits[1]]
    require([str(r["query_id"]) for r in rows] == query_ids, 7)
    labels = common.gold_indices(catalog, rows)  # evaluation only, after ranking inputs are fixed
    grid, best, checks = grid_search(pool, ranks, labels)
    for entry in grid:
        emit(**entry)
    coverage = float(np.any(pool == labels[:, None], 1).mean())
    recipe = {"version": VERSION, "offset": OFFSET, "w_sparse": best["w_sparse"], "w_word": best["w_word"],
              "w_category": best["w_category"], "provenance": provenance, "selection": "dev Recall@10 grid",
              "audit_used": False}
    recipe["fingerprint"] = signature(recipe)
    atomic_json(recipe_path, recipe)
    atomic_json(args.run_dir / "dev_receipt.json", {"recipe_fingerprint": recipe["fingerprint"], "grid": grid,
        "best": best, "checks": checks, "dev_pool_coverage": coverage, "queries": len(labels),
        "selection_biased": True, "note": "dev selected these weights; not an unbiased estimate"})
    emit(recipe_frozen=1, w_word=best["w_word"], w_category=best["w_category"],
         best_dev_recall_at_10=best["dev_recall_at_10"], dev_pool_coverage=coverage, **checks)


def test(args):
    target = args.run_dir / "predictions.csv"
    require(not target.exists(), 4)
    recipe = read_json(args.run_dir / "recipe.json")
    fingerprint = recipe.pop("fingerprint")
    require(signature(recipe) == fingerprint and recipe["version"] == VERSION, 7)
    pool, query_ids, ranks, provenance, _ = inputs(args, "test")
    require(provenance == recipe["provenance"], 7)  # identical split-independent provenance
    top = fuse(pool, *ranks, recipe["w_sparse"], recipe["w_word"], recipe["w_category"])
    common, catalog, _, rows, _ = ge.common_data(args, test=True)
    require([str(r["query_id"]) for r in rows] == query_ids, 7)
    with contextlib.redirect_stdout(io.StringIO()):  # keep stdout numeric-only
        common.submit(catalog, rows, top, target)
    atomic_json(args.run_dir / "prediction_receipt.json", {"recipe_fingerprint": fingerprint,
        "csv_sha256": digest(target), "rows": len(rows), "provenance": provenance, "gold_used": False})
    emit(prediction_complete=1, rows=len(rows))


# ---------------------------------------------------------------- self-test
def self_test(args):
    """Synthetic only: ranking, pads, weights, bounded cosine. No data."""
    checks = 0
    pool = np.array([[5, 6, 7, 8, -1], [9, 8, 7, 6, 5]], np.int32)
    values = np.array([[.1, .9, .9, .2, 99.], [0., 0., 0., 0., 0.]], np.float32)
    require(within_rank(values, pool).tolist() == [[3, 0, 1, 2, -1], [0, 1, 2, 3, 4]])  # ties keep position
    checks += 1
    sparse = np.array([[0, 1, -1, 2, -1], [-1, -1, -1, 0, 1]])
    word = within_rank(values, pool)
    category = np.array([[3, 2, 1, 0, -1], [4, 3, 2, 1, 0]])
    require(fuse(pool, sparse, word, category, 1, 0, 0, 3).tolist() == [[5, 6, 8], [6, 5, 9]])
    require(fuse(pool, sparse, word, category, 0, 1, 0, 3).tolist() == [[6, 7, 8], [9, 8, 7]])
    require(fuse(pool, sparse, word, category, 0, 0, 1, 4).tolist() == [[8, 7, 6, 5], [5, 6, 7, 8]])
    try:
        fuse(pool, sparse, word, category, 1, 1, 1, 5)  # row 0 has only 4 real items
    except ge.ExperimentError as error:
        require(error.code == 3)
    else:
        raise ge.ExperimentError(3)
    checks += 1
    # Grid on a 12-wide pool (>= 10 real items per row; one pad).
    wide = np.arange(24, dtype=np.int32).reshape(2, 12)
    wide[0, -1] = -1
    sparse_w = np.where(wide >= 0, np.arange(12), -1)
    word_w = within_rank(np.tile(np.arange(12), (2, 1)).astype(np.float32), wide)  # last position best
    category_w = word_w
    grid, best, extra = grid_search(wide, (sparse_w, word_w, category_w), np.array([0, 23]))
    require(len(grid) == 16 and best is grid[int(np.argmax([g["dev_recall_at_10"] for g in grid]))])
    require(set(extra) == {"sparse_only_recall_at_10", "word_only_recall_at_10"}
            and extra["sparse_only_recall_at_10"] == .5 and extra["word_only_recall_at_10"] == .5)
    checks += 1
    # Real helper signatures on temporary files (the class of bug synthetic math tests miss).
    import tempfile
    with tempfile.TemporaryDirectory(prefix="fusion_prov_") as temporary:
        root = Path(temporary)
        (root / "data").mkdir()
        (root / "cat").mkdir()
        for name in ("catalog.json", "train_gold.json", "test_queries.json"):
            (root / "data" / name).write_text(name, encoding="utf-8")
        (root / "cat" / "manifest.json").write_text("{}", encoding="utf-8")
        ns = argparse.Namespace(data_dir=root / "data", category_run=root / "cat")
        prov = provenance(ns, {"fingerprint": "p", "code_hashes": {}}, {"model_sha256": "w"},
                          {"artifacts": {"products.npy": "d"}})
        require(set(prov["source_hashes"]) == {"catalog.json", "train_gold.json", "test_queries.json"}
                and prov == provenance(ns, {"fingerprint": "p", "code_hashes": {}}, {"model_sha256": "w"},
                                       {"artifacts": {"products.npy": "d"}}))
    checks += 1
    rng = np.random.default_rng(0)
    q, d = rng.normal(size=(7, 4)).astype(np.float32), rng.normal(size=(50000, 4)).astype(np.float32)
    big = rng.integers(0, 50000, (7, 6)).astype(np.int32)
    big[2, 4:] = -1
    got = pool_cosine(q, d, big, 3)  # chunk boundary inside the rows
    qn, dn = q / np.linalg.norm(q, axis=1, keepdims=True), d / np.linalg.norm(d, axis=1, keepdims=True)
    expect = np.array([[qn[i] @ dn[j] if j >= 0 else -np.inf for j in row] for i, row in enumerate(big)])
    require(np.allclose(got[big >= 0], expect[big >= 0], atol=1e-5) and np.isneginf(got[big < 0]).all())
    checks += 1
    emit(self_test_passed=1, checks=checks)


# ---------------------------------------------------------------- CLI
def check_paths(args):
    inside = lambda a, b: a == b or b in a.parents
    sources = [p for p in (args.data_dir, args.pool_run, args.words_run, args.category_run) if p is not None]
    blocked = sources + [ROOT / n for n in ("cache", "output", "models", ".git")]
    require(not any(inside(args.run_dir, p) for p in blocked) and not any(inside(p, args.run_dir) for p in sources), 2)


def parser_for():
    parser = ge.NumericParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    def paths(p, suppress=False):
        default = lambda value: argparse.SUPPRESS if suppress else value
        p.add_argument("--data-dir", type=Path, default=default(Path(os.environ.get(
            "PROJECT_DATA", ROOT.parent / "project_release" / "project_release"))))
        p.add_argument("--run-dir", type=Path, default=default(ROOT / "gpu_runs" / "fusion_v1"))
        for name in ("--pool-run", "--words-run", "--category-run"):
            p.add_argument(name, type=Path, default=default(None))
        p.add_argument("--chunk", type=int, default=default(64), help="queries per cosine block")

    paths(parser)
    commands = parser.add_subparsers(dest="command", required=True, parser_class=ge.NumericParser)
    for name, func, text in (("dev", dev, "dev grid; freeze recipe"), ("test", test, "frozen recipe; CSV"),
                             ("self-test", self_test, "synthetic checks; no data")):
        p = commands.add_parser(name, help=text)
        paths(p, True)
        p.set_defaults(func=func)
    return parser


def main(argv=None):
    try:
        args = parser_for().parse_args(argv)
        for name in ("data_dir", "run_dir", "pool_run", "words_run", "category_run"):
            value = getattr(args, name)
            setattr(args, name, None if value is None else value.expanduser().resolve())
        require(args.chunk > 0, 2)
        check_paths(args)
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
