"""Late rank fusion of the frozen 600-pool with optional CE / LTR score exports (CPU).

No score claimed. CLI (path flags may precede or follow the subcommand)::

    python gpu_late_fusion.py self-test
    python gpu_late_fusion.py --data-dir D --pool-run P --words-run W --category-run C --run-dir L \
        [--ce-scores CE_DEV.npz] [--ltr-scores LTR_DEV.npz] dev
    python gpu_late_fusion.py --data-dir D --pool-run P --words-run W --category-run C --run-dir L \
        [--ce-scores CE_TEST.npz] [--ltr-scores LTR_TEST.npz] test

Base: gpu_retrieval_fusion.inputs(args, split), unchanged (verified pool, word and
category runs; sparse rank where present, word/category ranks within the pool).
Each extra NPZ needs pool, scores, query_ids, checkpoint_sha256, data_hashes_json,
scoring_config_json. It must follow the pool's query order and data hashes, with
unique real candidates per row (-1 = pad) and finite scores on all real entries.
An extra source is converted to 1/(31 + rank in ITS OWN scored list), then mapped
by product id onto the 600 pool; a pool product the source never scored gets 0
(no rank is invented for it). Final score = sum of weight x 1/(31 + rank) terms;
pads are never returned; ties keep pool position.

dev grid: sparse 1, word {.5,1}, category {0,.25}, CE {0,.25,.5,1} if --ce-scores
else {0}, LTR {0,.5,1,2} if --ltr-scores else {0}. Entries with CE = LTR = 0 are the
base baselines; sparse/word/CE/LTR-only checks are reported. Best dev Recall@10
(ties keep the earlier entry) is frozen in L/recipe.json with split-independent
provenance (pool/word/category/data/code from gpu_retrieval_fusion, this file's
hash, and each extra's checkpoint_sha256, scoring_config_json and data hashes).
L/dev_receipt.json has every trial; dev numbers are selection-biased.
test requires the same extras (present/absent), identical provenance, checkpoint
digests and scoring configs, applies the frozen weights and writes L/predictions.csv
(common.submit; no overwrite) plus L/prediction_receipt.json. No gold, no test
tuning, no audit. CPU, 4 threads; per-split memory is a few [queries, 600] arrays.
Numeric stdout only. Errors: 1 unexpected, 2 CLI, 3 missing/schema, 4 overwrite,
6 nonfinite, 7 order/hash/provenance mismatch.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

import gpu_experiment as ge
import gpu_retrieval_fusion as grf
from gpu_experiment import atomic_json, digest, emit, read_json, require, signature

VERSION = 1
OFFSET = 30
CATALOG = 50000
REQUIRED = {"pool", "scores", "query_ids", "checkpoint_sha256", "data_hashes_json", "scoring_config_json"}
GRID = {"word": (.5, 1.), "category": (0., .25), "ce": (0., .25, .5, 1.), "ltr": (0., .5, 1., 2.)}
EXTRAS = ("ce", "ltr")
ROOT = Path(__file__).resolve().parent


# ---------------------------------------------------------------- pure helpers
def rank_term(rank):
    """1/(31+rank) where a rank exists (>= 0), else 0."""
    return np.where(rank >= 0, 1. / (OFFSET + 1. + np.maximum(rank, 0)), 0.).astype(np.float32)


def load_extra(path, query_ids, source_hashes):
    require(path is not None and Path(path).is_file(), 3)
    with np.load(path, allow_pickle=False) as z:
        require(REQUIRED <= set(z.files), 3)
        pool, scores, ids = z["pool"], z["scores"].astype(np.float32), z["query_ids"]
        meta = {"checkpoint_sha256": str(z["checkpoint_sha256"]),
                "scoring_config_json": str(z["scoring_config_json"]),
                "data_hashes": json.loads(str(z["data_hashes_json"]))}
    require(pool.ndim == 2 and pool.shape == scores.shape and np.issubdtype(pool.dtype, np.integer), 3)
    require(ids.tolist() == list(query_ids), 7)
    require(meta["data_hashes"] == source_hashes, 7)
    valid = pool >= 0
    require(valid.any(1).all() and pool.max() < CATALOG and pool.min() >= -1, 7)
    require(np.isfinite(scores[valid]).all(), 6)
    require(all(len(np.unique(row[row >= 0])) == int((row >= 0).sum()) for row in pool), 7)
    return pool, scores, meta


def source_rrf(pool, scores):
    """Rank within the source's own scored list (ties keep its position)."""
    valid = pool >= 0
    order = np.argsort(-np.where(valid, scores, -np.inf), axis=1, kind="stable")
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.broadcast_to(np.arange(pool.shape[1]), pool.shape), 1)
    return np.where(valid, 1. / (OFFSET + 1. + rank), 0.).astype(np.float32)


def align(target, source_pool, source_values):
    """Map per-product values onto the target pool by product id; absent or pad -> 0."""
    out = np.zeros(target.shape, np.float32)
    for i in range(len(target)):
        lookup = {int(d): float(v) for d, v in zip(source_pool[i], source_values[i]) if d >= 0}
        out[i] = [lookup.get(int(d), 0.) if d >= 0 else 0. for d in target[i]]
    return out


def fuse(pool, terms, weights, k=10):
    score = sum(weights[name] * terms[name] for name in terms if weights.get(name, 0.))
    score = np.where(pool >= 0, score if not np.isscalar(score) else np.zeros(pool.shape), -np.inf)
    top = np.take_along_axis(pool, np.argsort(-score, axis=1, kind="stable")[:, :k], 1)
    require((top >= 0).all(), 3)
    return top


def recall(top, labels):
    return float(np.mean(np.any(top == labels[:, None], axis=1)))


def grid_search(pool, terms, labels):
    present = {name: name in terms for name in EXTRAS}
    options = {name: (GRID[name] if present.get(name, True) else (0.,)) for name in GRID}
    trials, best = [], None
    for w_word in options["word"]:
        for w_category in options["category"]:
            for w_ce in options["ce"]:
                for w_ltr in options["ltr"]:
                    weights = {"sparse": 1., "word": w_word, "category": w_category, "ce": w_ce, "ltr": w_ltr}
                    trials.append({**weights, "dev_recall_at_10": recall(fuse(pool, terms, weights), labels)})
                    if best is None or trials[-1]["dev_recall_at_10"] > best["dev_recall_at_10"]:
                        best = trials[-1]
    base = [t for t in trials if t["ce"] == 0 and t["ltr"] == 0]
    checks = {"sparse_only_recall_at_10": recall(fuse(pool, terms, {"sparse": 1.}), labels),
              "word_only_recall_at_10": recall(fuse(pool, terms, {"word": 1.}), labels),
              "base_best_recall_at_10": max(t["dev_recall_at_10"] for t in base)}
    for name in EXTRAS:
        if present[name]:
            checks[f"{name}_only_recall_at_10"] = recall(fuse(pool, terms, {name: 1.}), labels)
    return trials, best, checks


# ---------------------------------------------------------------- verified inputs
def own_hash():
    return digest(ROOT / Path(__file__).name)


def build_terms(args, split):
    pool, query_ids, (sparse_rank, word_rank, category_rank), provenance, _ = grf.inputs(args, split)
    terms = {"sparse": rank_term(sparse_rank), "word": rank_term(word_rank), "category": rank_term(category_rank)}
    extras = {}
    for name in EXTRAS:
        path = getattr(args, f"{name}_scores")
        if path is None:
            extras[name] = None
            continue
        source_pool, scores, meta = load_extra(path, query_ids, provenance["source_hashes"])
        terms[name] = align(pool, source_pool, source_rrf(source_pool, scores))
        extras[name] = meta  # split-independent: no file digest or split-specific field
        emit(extra_loaded=EXTRAS.index(name), queries=len(source_pool), width=source_pool.shape[1],
             pool_items_scored=float((terms[name] > 0)[pool >= 0].mean()))
    full = {"fusion": provenance, "late_fusion_code_sha256": own_hash(), "extras": extras}
    return pool, query_ids, terms, full


def dev(args):
    recipe_path = args.run_dir / "recipe.json"
    require(not recipe_path.exists(), 4)
    pool, query_ids, terms, provenance = build_terms(args, "dev")
    common, catalog, train, _, splits = ge.common_data(args, test=False)
    rows = [train[int(i)] for i in splits[1]]
    require([str(r["query_id"]) for r in rows] == list(query_ids), 7)
    labels = common.gold_indices(catalog, rows)  # evaluation only
    trials, best, checks = grid_search(pool, terms, labels)
    for trial in trials:
        emit(**trial)
    weights = {k: best[k] for k in ("sparse", "word", "category", "ce", "ltr")}
    recipe = {"version": VERSION, "offset": OFFSET, "weights": weights, "dev_recall_at_10": best["dev_recall_at_10"],
              "grid": {k: list(v) for k, v in GRID.items()}, "provenance": provenance, "audit_used": False}
    recipe["fingerprint"] = signature(recipe)
    atomic_json(recipe_path, recipe)
    atomic_json(args.run_dir / "dev_receipt.json", {
        "recipe_fingerprint": recipe["fingerprint"], "trials": trials, "best": best, "checks": checks,
        "dev_pool_coverage": float(np.any(pool == labels[:, None], 1).mean()), "queries": len(labels),
        "selection_biased": True, "note": "dev selected these weights; not an unbiased estimate"})
    emit(recipe_frozen=1, **{f"w_{k}": v for k, v in weights.items()},
         best_dev_recall_at_10=best["dev_recall_at_10"], **checks)


def test(args):
    target = args.run_dir / "predictions.csv"
    require(not target.exists(), 4)
    recipe = read_json(args.run_dir / "recipe.json")
    fingerprint = recipe.pop("fingerprint")
    require(signature(recipe) == fingerprint and recipe["version"] == VERSION, 7)
    for name in EXTRAS:  # the same extras must be supplied (or absent) as at dev
        require((getattr(args, f"{name}_scores") is None) == (recipe["provenance"]["extras"][name] is None), 7)
    pool, query_ids, terms, provenance = build_terms(args, "test")
    require(provenance == recipe["provenance"], 7)
    top = fuse(pool, terms, recipe["weights"])
    common, catalog, _, rows, _ = ge.common_data(args, test=True)
    require([str(r["query_id"]) for r in rows] == list(query_ids), 7)
    with contextlib.redirect_stdout(io.StringIO()):
        common.submit(catalog, rows, top, target)
    atomic_json(args.run_dir / "prediction_receipt.json", {
        "recipe_fingerprint": fingerprint, "weights": recipe["weights"], "csv_sha256": digest(target),
        "rows": len(rows), "provenance": provenance,
        "extra_files_sha256": {n: digest(getattr(args, f"{n}_scores")) for n in EXTRAS
                               if getattr(args, f"{n}_scores") is not None},
        "gold_used": False, "test_tuning": False})
    emit(prediction_complete=1, rows=len(rows))


# ---------------------------------------------------------------- self-test
def self_test(args):
    """Synthetic only: alignment, validation, fusion, grid, provenance. No data."""
    checks = 0
    target = np.array([[5, 6, 7, 8, -1]], np.int32)
    source = np.array([[8, 9, 6, 5]], np.int32)  # permuted, 7 missing, 9 outside the target pool
    rrf = source_rrf(source, np.array([[.1, .9, .5, .7]], np.float32))  # ranks: 9,5,6,8
    aligned = align(target, source, rrf)
    require(np.allclose(aligned, [[1 / 32, 1 / 33, 0, 1 / 34, 0]]))
    padded = source_rrf(np.array([[3, -1, 4]]), np.array([[1., np.nan, 1.]], np.float32))
    require(np.allclose(padded, [[1 / 31, 0, 1 / 32]]))  # pad ignored, tie keeps position
    checks += 1
    with tempfile.TemporaryDirectory(prefix="late_fusion_") as temporary:
        root = Path(temporary)
        hashes = {"catalog.json": "c", "train_gold.json": "t", "test_queries.json": "q"}

        def write(name, pool=None, scores=None, ids=("a", "b"), data=hashes, config="cfg", drop=None):
            pool = np.array([[1, 2, -1], [3, 4, 5]], np.int32) if pool is None else pool
            scores = np.array([[.5, .2, -np.inf], [.1, .3, .2]], np.float32) if scores is None else scores
            fields = dict(pool=pool, scores=scores, query_ids=np.array(ids), checkpoint_sha256=np.array("sha"),
                          data_hashes_json=np.array(json.dumps(data)), scoring_config_json=np.array(config))
            fields.pop(drop, None)
            np.savez(root / name, **fields)
            return root / name

        _, _, meta_dev = load_extra(write("dev.npz"), ["a", "b"], hashes)
        _, _, meta_test = load_extra(write("test.npz", pool=np.array([[9, 8, 7], [6, 5, 4]], np.int32),
                                           scores=np.zeros((2, 3), np.float32)), ["a", "b"], hashes)
        require(meta_dev == meta_test)  # split-independent provenance is identical
        for bad, code in ((dict(ids=("b", "a")), 7), (dict(data={"catalog.json": "x"}), 7),
                          (dict(scores=np.array([[np.nan, .2, 0.], [.1, .3, .2]], np.float32)), 6),
                          (dict(pool=np.array([[1, 1, -1], [3, 4, 5]], np.int32)), 7),
                          (dict(drop="scoring_config_json"), 3)):
            try:
                load_extra(write("bad.npz", **bad), ["a", "b"], hashes)
            except ge.ExperimentError as error:
                require(error.code == code)
            else:
                raise ge.ExperimentError(code)
        _, _, other = load_extra(write("other.npz", config="different"), ["a", "b"], hashes)
        require(other != meta_dev)  # a changed scoring config cannot pass test provenance
        checks += 1
    pool = np.array([[10, 11, 12, -1], [20, 21, 22, 23]], np.int32)
    terms = {"sparse": rank_term(np.array([[0, -1, 1, -1], [2, 1, 0, -1]])),
             "word": np.zeros((2, 4), np.float32), "category": np.zeros((2, 4), np.float32),
             "ce": np.array([[0, 1 / 31, 0, 9.], [1 / 31, 0, 0, 0]], np.float32)}
    require(fuse(pool, terms, {"sparse": 1.}, 3).tolist() == [[10, 12, 11], [22, 21, 20]])
    require(fuse(pool, terms, {"ce": 1.}, 3).tolist() == [[11, 10, 12], [20, 21, 22]])  # pad never chosen
    require(fuse(pool, terms, {}, 3).tolist() == [[10, 11, 12], [20, 21, 22]])  # all-zero: pool order
    try:
        fuse(pool, terms, {"sparse": 1.}, 4)  # row 0 has only 3 real items
    except ge.ExperimentError as error:
        require(error.code == 3)
    else:
        raise ge.ExperimentError(3)
    checks += 1
    wide = np.arange(24, dtype=np.int32).reshape(2, 12)
    terms = {"sparse": rank_term(np.tile(np.arange(12), (2, 1))), "word": rank_term(np.tile(np.arange(12)[::-1], (2, 1))),
             "category": np.zeros((2, 12), np.float32), "ce": rank_term(np.tile(np.arange(12)[::-1], (2, 1)))}
    trials, best, extra = grid_search(wide, terms, np.array([11, 23]))
    require(len(trials) == 2 * 2 * 4 and all(t["ltr"] == 0 for t in trials))  # LTR absent -> weight 0 only
    require(any(t["ce"] == 0 for t in trials) and "ce_only_recall_at_10" in extra
            and "ltr_only_recall_at_10" not in extra and best in trials)
    checks += 1
    emit(self_test_passed=1, checks=checks)


# ---------------------------------------------------------------- CLI
def check_paths(args):
    inside = lambda a, b: a == b or b in a.parents
    sources = [p for p in (args.data_dir, args.pool_run, args.words_run, args.category_run) if p is not None]
    blocked = sources + [ROOT / n for n in ("cache", "output", "models", ".git")]
    require(not any(inside(args.run_dir, p) for p in blocked) and not any(inside(p, args.run_dir) for p in sources), 2)
    for name in EXTRAS:
        path = getattr(args, f"{name}_scores")
        require(path is None or not inside(path, args.run_dir), 2)


def parser_for():
    parser = ge.NumericParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    def paths(p, suppress=False):
        default = lambda value: argparse.SUPPRESS if suppress else value
        p.add_argument("--data-dir", type=Path, default=default(Path(os.environ.get(
            "PROJECT_DATA", ROOT.parent / "project_release" / "project_release"))))
        p.add_argument("--run-dir", type=Path, default=default(ROOT / "gpu_runs" / "late_fusion_v1"))
        for name in ("--pool-run", "--words-run", "--category-run", "--ce-scores", "--ltr-scores"):
            p.add_argument(name, type=Path, default=default(None))
        p.add_argument("--chunk", type=int, default=default(64), help="queries per word-cosine block")

    paths(parser)
    commands = parser.add_subparsers(dest="command", required=True, parser_class=ge.NumericParser)
    for name, func in (("dev", dev), ("test", test), ("self-test", self_test)):
        p = commands.add_parser(name)
        paths(p, True)
        p.set_defaults(func=func)
    return parser


def main(argv=None):
    try:
        args = parser_for().parse_args(argv)
        for name in ("data_dir", "run_dir", "pool_run", "words_run", "category_run", "ce_scores", "ltr_scores"):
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
