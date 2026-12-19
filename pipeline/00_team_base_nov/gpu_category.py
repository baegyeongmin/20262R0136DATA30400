"""Independent local sparse ridge category support; no retrieval score claimed.

    python gpu_category.py self-test
    python gpu_category.py --data-dir DATA --run-dir RUN fit
    python gpu_category.py --data-dir DATA --run-dir RUN fit --select-on-dev --alphas 1 10
    python gpu_category.py --run-dir RUN verify

Dependencies: numpy, scipy, scikit-learn, joblib, threadpoolctl (existing project
requirements). CPU only; no downloads, GPU work, extra data, or API inference.
RUN must be new/empty and outside old cache/output/models directories. Only fit
reads provided datasets. common.py supplies the data contract, seed42 split and
text functions, with its legacy directory creation redirected inside RUN.

Separate query-review and product-metadata TF-IDF/ridge classifiers train on the
16,000 fitting queries/products ONLY. Each vocabulary/IDF is fitted on its own
fit view. The class vocabulary comes from fit category_path values only. Dev
categories absent from fit count as classification misses and are reported.
Audit categories/reviews are never used, tokenized, predicted or evaluated.
All 50,000 catalog probabilities are predicted by the SAME metadata classifier;
gold catalog category values are never substituted at inference.

Default --alphas 1 10 uses alpha=1 unless --select-on-dev is explicit. With that
flag each view selects alpha by dev classification accuracy (ties keep first).
Fixed --temperature 0.1 softmax yields normalized, uncalibrated probabilities.
Category accuracy is NOT product-retrieval Recall@10. No audit score is produced.

This retains the sparse ridge objective in next_category.py, but stores dual
coefficients (16k x categories), never vocabulary x categories. The 16k x 16k
float32 Gram is built in --kernel-batch blocks; only one view is trained at once.
The Gram plus one Cholesky working copy cost about 1.91 GiB at 16k rows. Sparse
features, data, classes and solver workspace add memory. --memory-gb 12 checks a
conservative working-set estimate before allocation; it is not an OS RSS limit.
Two views and multiple alpha factorizations can take substantial CPU time.
No resume is implemented; an interrupted fit needs a NEW run directory.

RUN outputs:
  query_dev.npy, query_test.npy, products.npy: float32 [rows, fit_classes], L1 sum 1
  alignment.npz: dev_indices (common train positions), dev_query_ids,
                 test_query_ids, catalog_item_ids (identifiers stored as strings)
  classes.json, models/{query,product}_{vectorizer.joblib,support.npz,dual.npy}
  environment.json, metrics.json, manifest.json: inputs/code/artifact/order hashes

For gpu_expand.py's optional --category-run, import WITHOUT triggering fitting::

    import gpu_category as category
    run = category.load_category_run(category_run)
    # dev rows MUST follow run['alignment']['dev_indices']; test follows release order.
    coherence = category.score_pairs(run['query_dev'], run['products'], candidates)

score_pairs(q, p, candidates, *, query_indices=None, metric='cosine') returns
float32 with candidates' shape. For 2D candidates, one query per row; optional
query_indices select q rows. For 1D paired products, query_indices can specify
one q row per pair (otherwise q must have one row per pair). 'dot' also works.
It loops over query rows, avoiding an N x candidates x categories allocation.
load_category_run verifies code and ALL artifact hashes, shapes and order hashes;
optional data_dir also verifies all three dataset byte hashes. Never apply these
fit-trained category models to fit-pair reranker training without cross-fitting.

Logs contain numeric JSON values only. Error codes: 1 unexpected/dependency,
2 invalid configuration/path, 3 invalid/missing artifact, 4 overwrite refused,
6 nonfinite/invalid probabilities, 7 hash/alignment mismatch, 9 memory budget.
Self-test fabricates all examples locally, reads no project data, fits tiny ridge
models, checks coherence/alignment and verifies tamper detection.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys
import tempfile
import time
import types
import warnings

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import scipy
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve
from scipy.special import softmax
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from threadpoolctl import threadpool_limits

VERSION = 1
SEED = 42
ROOT = Path(__file__).resolve().parent
DATA_NAMES = ("catalog.json", "train_gold.json", "test_queries.json")


class CategoryError(Exception):
    def __init__(self, code):
        self.code = code


def require(condition, code=3):
    if not condition:
        raise CategoryError(code)


def emit(**values):
    require(all(isinstance(v, (int, float)) and math.isfinite(v) for v in values.values()), 6)
    print(json.dumps(values, sort_keys=True), flush=True)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def array_hash(value):
    value = np.ascontiguousarray(value)
    h = hashlib.sha256()
    h.update(str(value.dtype).encode())
    h.update(json.dumps(list(value.shape)).encode())
    h.update(memoryview(value).cast("B"))
    return h.hexdigest()


def code_hashes():
    return {Path(__file__).name: digest(Path(__file__)), "common.py": digest(ROOT / "common.py")}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    temporary = Path(path).with_name(Path(path).name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


def save_array(path, array):
    temporary = Path(path).with_name(Path(path).name + ".tmp")
    with temporary.open("wb") as handle:
        np.save(handle, array, allow_pickle=False)
    os.replace(temporary, path)


def save_alignment(path, **arrays):
    temporary = Path(path).with_name(Path(path).name + ".tmp")
    with temporary.open("wb") as handle:
        np.savez(handle, **arrays)
    os.replace(temporary, path)


def source_hashes(data_dir):
    return {name: digest(Path(data_dir) / name) for name in DATA_NAMES}


def category_key(value):
    return value if isinstance(value, str) else json.dumps(value, sort_keys=True, ensure_ascii=False)


def common_module(run_dir, data_dir):
    # Execute the existing, unmodified common source with isolated directory
    # creation. No import of older category/cache/model pipelines is performed.
    os.environ["PROJECT_DATA"] = str(data_dir)
    common = types.ModuleType("_gpu_category_common")
    common.__file__ = str(run_dir / "common.py")
    source = ROOT / "common.py"
    exec(compile(source.read_text(encoding="utf-8"), str(source), "exec"), common.__dict__)
    require(common.SEED == SEED)
    return common


def classification_metrics(scores, truth, temperature):
    known = truth >= 0
    probability = softmax(scores / temperature, axis=1).astype(np.float32)
    result = {"accuracy": float(np.mean(scores.argmax(1) == truth)),
              "queries": len(truth), "known_labels": int(known.sum()),
              "unseen_labels": int((~known).sum()), "known_fraction": float(known.mean())}
    if known.any():
        result["known_negative_log_likelihood"] = float(-np.log(np.maximum(
            probability[np.flatnonzero(known), truth[known]], 1e-30)).mean())
    return result


def kernel_scores(features, support, dual, block_size):
    require(features.shape[1] == support.shape[1] and support.shape[0] == dual.shape[0], 7)
    result = np.empty((features.shape[0], dual.shape[1]), dtype=np.float32)
    transpose = support.T.tocsc()
    for start in range(0, len(result), block_size):
        kernel = (features[start:start + block_size] @ transpose).toarray()
        result[start:start + len(kernel)] = kernel @ dual
    require(np.isfinite(result).all(), 6)
    return result


def fit_dual(features, labels, classes, dev_features, dev_truth, args, view):
    n = features.shape[0]
    # Account for two dense Grams plus sparse/kernel/data/output headroom.
    estimate = 2 * n * n * 4 + 4 * n * classes * 4 + 3 * 1024 ** 3
    require(estimate <= args.memory_gb * 1024 ** 3, 9)
    emit(view=view, fit_rows=n, features=features.shape[1], classes=classes,
         estimated_working_bytes=estimate)
    gram = np.empty((n, n), dtype=np.float32, order="F")
    transpose = features.T.tocsc()
    for start in range(0, n, args.kernel_batch):
        kernel = (features[start:start + args.kernel_batch] @ transpose).toarray()
        gram[start:start + len(kernel)] = kernel
        if (start // args.kernel_batch) % 16 == 0:
            emit(view=view, gram_rows=min(n, start + args.kernel_batch), fit_rows=n)
    require(np.isfinite(gram).all(), 6)
    targets = np.zeros((n, classes), dtype=np.float32, order="F")
    targets[np.arange(n), labels] = 1.
    trials, best_accuracy, selected, selected_alpha = [], -1., None, None
    alphas = args.alphas if args.select_on_dev else args.alphas[:1]
    for alpha in alphas:
        started = time.monotonic()
        working = gram.copy(order="F")
        working.flat[::n + 1] += alpha
        factor = cho_factor(working, lower=True, overwrite_a=True, check_finite=False)
        dual = cho_solve(factor, targets, overwrite_b=False, check_finite=False).astype(np.float32)
        del factor, working
        scores = kernel_scores(dev_features, features, dual, args.kernel_batch)
        metrics = classification_metrics(scores, dev_truth, args.temperature)
        trials.append({"alpha": alpha, **metrics})
        emit(view=view, alpha=alpha, dev_accuracy=metrics["accuracy"],
             unseen_dev_labels=metrics["unseen_labels"], elapsed_s=time.monotonic() - started)
        if metrics["accuracy"] > best_accuracy:
            selected, selected_alpha, best_accuracy = dual.copy(), alpha, metrics["accuracy"]
        del dual, scores
    del gram, targets
    gc.collect()
    return selected, {"alpha": selected_alpha, "trials": trials,
                      "dev_selected": int(args.select_on_dev), "accuracy": best_accuracy}


def distributions(rows, text_function, vectorizer, support, dual, args, path):
    temporary = path.with_name(path.name + ".tmp")
    output = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float32,
                                      shape=(len(rows), dual.shape[1]))
    for start in range(0, len(rows), args.kernel_batch):
        texts = [text_function(row) for row in rows[start:start + args.kernel_batch]]
        features = vectorizer.transform(texts).astype(np.float32)
        scores = kernel_scores(features, support, dual, args.kernel_batch)
        values = softmax(scores / args.temperature, axis=1).astype(np.float32)
        require(np.isfinite(values).all() and np.allclose(values.sum(1), 1., atol=2e-5), 6)
        output[start:start + len(values)] = values
    output.flush()
    del output
    os.replace(temporary, path)


def fit_pipeline(args, common, catalog, train, test, splits, hashes):
    fit, dev, audit = splits
    # Read category labels ONLY from fit and dev. Audit rows only supply product
    # identity to the common split-disjointness check performed by fit().
    fit_categories = [category_key(train[int(i)]["category_path"]) for i in fit]
    classes = sorted(set(fit_categories))
    mapping = {value: i for i, value in enumerate(classes)}
    encoded_fit = np.array([mapping[value] for value in fit_categories], dtype=np.int32)
    encoded_dev = np.array([mapping.get(category_key(train[int(i)]["category_path"]), -1)
                            for i in dev], dtype=np.int32)
    gold = common.gold_indices(catalog, train)
    alignment = {"dev_indices": np.asarray(dev, dtype=np.int64),
                 "dev_query_ids": np.asarray([str(train[int(i)]["query_id"]) for i in dev]),
                 "test_query_ids": np.asarray([str(row["query_id"]) for row in test]),
                 "catalog_item_ids": np.asarray([str(row["item_id"]) for row in catalog])}
    require(all(len(set(alignment[name].tolist())) == len(alignment[name])
                for name in ("dev_query_ids", "test_query_ids", "catalog_item_ids")), 7)
    save_alignment(args.run_dir / "alignment.npz", **alignment)
    write_json(args.run_dir / "classes.json", classes)
    models = args.run_dir / "models"
    models.mkdir()
    metrics = {"classes": len(classes), "fit_queries": len(fit), "dev_queries": len(dev),
               "audit_used": 0, "catalog_products": len(catalog), "test_queries": len(test)}
    for view_id, name in enumerate(("query", "product"), 1):
        if name == "query":
            fitting = [train[int(i)] for i in fit]
            development = [train[int(i)] for i in dev]
            text_function = common.query_text
        else:
            fitting = [catalog[int(i)] for i in gold[fit]]
            development = [catalog[int(i)] for i in gold[dev]]
            text_function = common.product_text
        vectorizer = TfidfVectorizer(
            lowercase=True, strip_accents="unicode", ngram_range=(1, 2),
            min_df=args.min_df, max_df=1., max_features=args.max_features,
            sublinear_tf=True, norm="l2", dtype=np.float32)
        support = vectorizer.fit_transform([text_function(row) for row in fitting]).tocsr()
        development_features = vectorizer.transform([text_function(row) for row in development]).tocsr()
        dual, result = fit_dual(support, encoded_fit, len(classes), development_features,
                                encoded_dev, args, view_id)
        metrics[name] = result
        joblib.dump(vectorizer, models / (name + "_vectorizer.joblib"), compress=0)
        sparse.save_npz(models / (name + "_support.npz"), support)
        save_array(models / (name + "_dual.npy"), dual)
        if name == "query":
            distributions(development, text_function, vectorizer, support, dual, args,
                          args.run_dir / "query_dev.npy")
            distributions(test, text_function, vectorizer, support, dual, args,
                          args.run_dir / "query_test.npy")
        else:
            # ALL catalog rows traverse the exact same inference function. There
            # is no read of catalog.category_path and no fit/dev gold replacement.
            distributions(catalog, text_function, vectorizer, support, dual, args,
                          args.run_dir / "products.npy")
        del vectorizer, support, development_features, dual, fitting, development
        gc.collect()
    require(source_hashes(args.data_dir) == hashes, 7)
    write_json(args.run_dir / "metrics.json", metrics)
    artifacts = {str(path.relative_to(args.run_dir)): digest(path)
                 for path in sorted(args.run_dir.rglob("*")) if path.is_file()}
    meta = {"version": VERSION, "seed": SEED, "source_hashes": hashes,
            "code_hashes": code_hashes(), "artifacts": artifacts,
            "alignment_hashes": {key: array_hash(value) for key, value in alignment.items()},
            "split_hash": signature([np.asarray(part).tolist() for part in splits]),
            "class_hash": signature(classes), "classes": len(classes),
            "catalog_count": len(catalog), "dev_count": len(dev), "test_count": len(test),
            "config": {key: getattr(args, key) for key in (
                "alphas", "select_on_dev", "temperature", "max_features", "min_df",
                "kernel_batch", "memory_gb", "threads")},
            "training": "fit-only dual sparse ridge; both vocabularies/IDF fit-only",
            "audit_used": False, "all_products_predicted": True,
            "probabilities_calibrated": False}
    meta["fingerprint"] = signature(meta)
    write_json(args.run_dir / "manifest.json", meta)
    emit(fit_complete=1, classes=len(classes), fit_queries=len(fit), dev_queries=len(dev),
         products=len(catalog), test_queries=len(test),
         query_dev_accuracy=metrics["query"]["accuracy"],
         product_dev_accuracy=metrics["product"]["accuracy"])


def fit(args):
    require(args.max_features > 0 and args.min_df > 0 and args.kernel_batch > 0
            and args.threads > 0 and args.temperature > 0 and args.memory_gb > 0
            and all(math.isfinite(a) and a > 0 for a in args.alphas), 2)
    require(not args.run_dir.exists() or not any(args.run_dir.iterdir()), 4)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    hashes = source_hashes(args.data_dir)
    write_json(args.run_dir / "environment.json", {
        "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
        "sklearn": sklearn.__version__, "joblib": joblib.__version__, "seed": SEED,
        "threads": args.threads, "device": "cpu", "code_hashes": code_hashes()})
    common = common_module(args.run_dir, args.data_dir)
    catalog, train, _ = common.load_data(include_test=False)
    splits = common.split_indices(train)
    fit_indices, dev, audit = splits
    require(len(fit_indices) == 16000 and len(dev) == len(audit) == 2000)
    product_sets = [{train[int(i)]["item_id"] for i in part} for part in splits]
    require(not (product_sets[0] & product_sets[1] or product_sets[0] & product_sets[2]
                 or product_sets[1] & product_sets[2]), 7)
    test = read_json(args.data_dir / "test_queries.json")
    require(len(test) == 19858 and all(len(row["reviews"]) == 5 for row in test))
    np.random.seed(SEED)
    with threadpool_limits(limits=args.threads):
        fit_pipeline(args, common, catalog, train, test, splits, hashes)


def load_category_run(run_dir, *, data_dir=None):
    """Verify an immutable run and return aligned probability memmaps (no model IO)."""
    root = Path(run_dir).expanduser().resolve()
    meta = read_json(root / "manifest.json")
    fingerprint = meta.pop("fingerprint")
    require(signature(meta) == fingerprint and meta["version"] == VERSION, 7)
    meta["fingerprint"] = fingerprint
    require(meta["code_hashes"] == code_hashes(), 7)
    if data_dir is not None:
        require(meta["source_hashes"] == source_hashes(Path(data_dir)), 7)
    for name, expected in meta["artifacts"].items():
        path = (root / name).resolve()
        require(path.is_relative_to(root) and digest(path) == expected, 7)
    with np.load(root / "alignment.npz", allow_pickle=False) as saved:
        alignment = {key: saved[key] for key in saved.files}
    require({key: array_hash(value) for key, value in alignment.items()} == meta["alignment_hashes"], 7)
    classes = read_json(root / "classes.json")
    require(signature(classes) == meta["class_hash"] and len(classes) == meta["classes"], 7)
    result = {"manifest": meta, "alignment": alignment, "classes": classes}
    for name, count in (("query_dev", meta["dev_count"]), ("query_test", meta["test_count"]),
                        ("products", meta["catalog_count"])):
        value = np.load(root / (name + ".npy"), mmap_mode="r", allow_pickle=False)
        require(value.shape == (count, meta["classes"]) and value.dtype == np.float32, 7)
        result[name] = value
    require(len(alignment["dev_indices"]) == len(alignment["dev_query_ids"]) == meta["dev_count"]
            and len(alignment["test_query_ids"]) == meta["test_count"]
            and len(alignment["catalog_item_ids"]) == meta["catalog_count"], 7)
    return result


def score_pairs(query_distributions, product_distributions, candidates, *, query_indices=None,
                metric="cosine"):
    """Category coherence for catalog POSITION indices; preserves candidate order."""
    q, p, candidates = query_distributions, product_distributions, np.asarray(candidates)
    require(metric in ("cosine", "dot") and candidates.ndim in (1, 2), 2)
    require(q.ndim == p.ndim == 2 and q.shape[1] == p.shape[1], 7)
    require(np.issubdtype(candidates.dtype, np.integer), 2)
    n = len(candidates)
    indices = np.arange(n) if query_indices is None else np.asarray(query_indices)
    require(indices.shape == (n,) and np.issubdtype(indices.dtype, np.integer), 7)
    if n:
        require(indices.min() >= 0 and indices.max() < len(q), 7)
    if candidates.size:
        require(candidates.min() >= 0 and candidates.max() < len(p), 7)
    result = np.empty(candidates.shape, dtype=np.float32)
    for row, qi in enumerate(indices):
        selected = np.atleast_1d(candidates[row])
        query = np.asarray(q[int(qi)], dtype=np.float32)
        documents = np.asarray(p[selected], dtype=np.float32)
        values = documents @ query
        if metric == "cosine":
            norms = np.linalg.norm(documents, axis=1) * np.linalg.norm(query)
            values = values / np.maximum(norms, 1e-20)
            values = np.clip(values, 0., 1.)
        result[row] = values[0] if candidates.ndim == 1 else values
    require(np.isfinite(result).all(), 6)
    return result


def verify(args):
    run = load_category_run(args.run_dir, data_dir=args.data_dir if args.check_data else None)
    for name in ("query_dev", "query_test", "products"):
        values = run[name]
        for start in range(0, len(values), 512):
            block = values[start:start + 512]
            require(np.isfinite(block).all() and (block >= 0).all()
                    and np.allclose(block.sum(1), 1., atol=2e-5), 6)
    emit(verified=1, products=len(run["products"]), dev_queries=len(run["query_dev"]),
         test_queries=len(run["query_test"]), classes=len(run["classes"]))


def self_test(args):
    checks = 0
    q = np.array([[.99, .01], [.01, .99]], dtype=np.float32)
    candidates = np.array([[1, 0], [1, 0]], dtype=np.int32)
    coherence = score_pairs(q, q, candidates)
    require(coherence[0, 1] > .99 and coherence[0, 0] < .03
            and coherence[1, 0] > .99 and coherence[1, 1] < .03)
    require(np.allclose(score_pairs(q, q, np.array([1, 0]), query_indices=np.array([1, 0])), 1.))
    require(np.allclose(score_pairs(q, q, candidates, metric="dot"), np.array([[.0198, .9802], [.9802, .0198]])))
    checks += 1
    with tempfile.TemporaryDirectory(prefix="category_synthetic_") as temporary:
        root = Path(temporary)
        data, run = root / "data", root / "run"
        data.mkdir()
        run.mkdir()
        catalog = [{"item_id": i, "title": "red feline" if i % 2 == 0 else "blue canine"}
                   for i in range(12)]
        train = [{"query_id": i, "item_id": i, "category_path": "feline" if i % 2 == 0 else "canine",
                  "reviews": [{"text": "red feline" if i % 2 == 0 else "blue canine"} for _ in range(5)]}
                 for i in range(8)]
        train[6]["category_path"] = "AUDIT_ONLY_MUST_NOT_ENTER_CLASS_VOCAB"
        test = [{"query_id": i + 100, "reviews": [{"text": "red feline" if i % 2 == 0 else "blue canine"}
                                                  for _ in range(5)]} for i in range(2)]
        for name, value in zip(DATA_NAMES, (catalog, train, test)):
            write_json(data / name, value)
        common = types.SimpleNamespace(
            query_text=lambda row: " ".join(r["text"] for r in row["reviews"]),
            product_text=lambda row: row["title"],
            gold_indices=lambda catalog, rows: np.array([r["item_id"] for r in rows], dtype=np.int32))
        config = argparse.Namespace(data_dir=data, run_dir=run, alphas=[1., 10.], select_on_dev=True,
                                    temperature=.1, max_features=100, min_df=1, kernel_batch=2,
                                    memory_gb=4., threads=1)
        splits = (np.arange(4), np.arange(4, 6), np.arange(6, 8))
        with threadpool_limits(limits=1):
            fit_pipeline(config, common, catalog, train, test, splits, source_hashes(data))
        loaded = load_category_run(run, data_dir=data)
        require(len(loaded["classes"]) == 2 and loaded["alignment"]["dev_indices"].tolist() == [4, 5])
        require(loaded["alignment"]["test_query_ids"].tolist() == ["100", "101"]
                and loaded["alignment"]["catalog_item_ids"].tolist() == [str(i) for i in range(12)])
        checks += 1
        scores = score_pairs(loaded["query_dev"], loaded["products"], np.array([[4, 5], [4, 5]]))
        require(scores[0, 0] > scores[0, 1] and scores[1, 1] > scores[1, 0])
        # Equal metadata is treated equally across fit/dev/audit/other products.
        require(np.allclose(loaded["products"][0], loaded["products"][4])
                and np.allclose(loaded["products"][4], loaded["products"][6])
                and np.allclose(loaded["products"][6], loaded["products"][10]))
        checks += 1
        dual = np.load(run / "models" / "query_dual.npy")
        require(dual.shape == (4, 2))
        support = sparse.load_npz(run / "models" / "query_support.npz")
        vectorizer = joblib.load(run / "models" / "query_vectorizer.joblib")
        x = vectorizer.transform([common.query_text(train[i]) for i in range(4)])
        dual_score = kernel_scores(x, support, dual, 2)
        # Match a direct primal solution on the tiny synthetic feature space.
        alpha = read_json(run / "metrics.json")["query"]["alpha"]
        y = np.eye(2, dtype=np.float32)[[1, 0, 1, 0]]
        dense = x.toarray()
        primal = np.linalg.solve(dense.T @ dense + alpha * np.eye(dense.shape[1]), dense.T @ y)
        require(np.allclose(dual_score, dense @ primal, atol=2e-5))
        checks += 1
        config.check_data = True
        verify(config)
        checks += 1
        # Windows refuses to remove temporary files still held by np.memmap.
        # Release this test's probability mappings before tampering/cleanup.
        for name in ("query_dev", "query_test", "products"):
            loaded[name]._mmap.close()
        del loaded
        target = run / "query_dev.npy"
        with target.open("ab") as handle:
            handle.write(b"synthetic_tamper")
        try:
            load_category_run(run)
        except CategoryError as error:
            require(error.code == 7)
        else:
            raise CategoryError(7)
        checks += 1
    emit(self_test_passed=1, checks=checks)


class NumericParser(argparse.ArgumentParser):
    def error(self, message):
        raise CategoryError(2)


def parser_for():
    parser = NumericParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    def paths(parser, suppress=False):
        parser.add_argument("--data-dir", type=Path, default=argparse.SUPPRESS if suppress else
                            Path(os.environ.get("PROJECT_DATA", ROOT.parent / "project_release" / "project_release")))
        parser.add_argument("--run-dir", type=Path, default=argparse.SUPPRESS if suppress else
                            ROOT / "gpu_runs" / "category_seed42")

    paths(parser)
    sub = parser.add_subparsers(dest="command", required=True, parser_class=NumericParser)
    training = sub.add_parser("fit", help="fit-only local ridge; save dev/test/catalog distributions")
    paths(training, True)
    training.add_argument("--alphas", type=float, nargs="+", default=[1., 10.])
    training.add_argument("--select-on-dev", action="store_true")
    training.add_argument("--temperature", type=float, default=.1)
    training.add_argument("--max-features", type=int, default=160000)
    training.add_argument("--min-df", type=int, default=2)
    training.add_argument("--kernel-batch", type=int, default=128)
    training.add_argument("--memory-gb", type=float, default=12.)
    training.add_argument("--threads", type=int, default=4)
    training.set_defaults(func=fit)
    validation = sub.add_parser("verify", help="verify all artifacts, alignment and normalization")
    paths(validation, True)
    validation.add_argument("--check-data", action="store_true")
    validation.set_defaults(func=verify)
    synthetic = sub.add_parser("self-test", help="synthetic-only CPU test; no dataset reads")
    paths(synthetic, True)
    synthetic.set_defaults(func=self_test)
    return parser


def main(argv=None):
    try:
        args = parser_for().parse_args(argv)
        args.data_dir = args.data_dir.expanduser().resolve()
        args.run_dir = args.run_dir.expanduser().resolve()
        blocked = [args.data_dir] + [ROOT / name for name in ("cache", "output", "models", ".git")]
        require(not any(args.run_dir == path or path in args.run_dir.parents for path in blocked), 2)
        args.func(args)
        return 0
    except CategoryError as error:
        emit(error_code=error.code)
        return error.code
    except KeyboardInterrupt:
        emit(interrupted=1)
        return 130
    except Exception:
        # Loader/vectorizer exceptions can contain private input. Never log them.
        emit(error_code=1)
        return 1


if __name__ == "__main__":
    sys.exit(main())
