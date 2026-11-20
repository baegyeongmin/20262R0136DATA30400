"""Independent OOF word/category + rich sparse LambdaRank rebuild (CPU only).

    python gpu_ltr_rebuild.py self-test
    python gpu_ltr_rebuild.py --data-dir D --words-run WORDS3 --run-dir NEW prepare
    python gpu_ltr_rebuild.py --data-dir D --words-run WORDS3 --run-dir NEW prepare --resume
    python gpu_ltr_rebuild.py --data-dir D --words-run WORDS3 --run-dir NEW train
    python gpu_ltr_rebuild.py --data-dir D --words-run WORDS3 --run-dir NEW predict

WORDS3 is a completed gpu_words.py THREE-epoch run, not the active six-epoch run.
No old source/cache is changed. All common/module ROOT/CACHE/OUT globals are
redirected before importing the reused legacy modules. No external data/models,
network, GPU jobs, CE dependency or fit-trained feature export is introduced.

prepare: seed42 common fit/dev/audit. Four PRODUCT folds of the original 16k fit.
Each OOF word model reuses next_words.Encoder/initial_vectors(dim512)/train_model
for exactly 3 epochs; callback NEVER selects on the outer fold/dev labels. Each
fold excludes its validation queries and positive products together from paired
SVD, word supervision, NB training and negative sampling. Global dev/audit labels
never supervise any of these models. Catalog metadata and provided train/test
reviews enter unsupervised vocabulary/domain-IDF as in gpu_expand.build_sparse.
Audit is never encoded as a query, evaluated or used for checkpoint selection.

Candidates: first 200 pure sparse rare/presence RRF, then 200 word results (OOF
for fit, frozen WORDS3 for dev/test), deduplicated and filled from deeper sparse
RRF then catalog order to exactly 400. No labels/gold enter candidate creation.
Missing-positive fit queries are reported and excluded from LambdaRank groups;
no candidate pool is modified to inject their gold item.

Features: legacy rerank.features enhanced sparse/per-review/title-char evidence;
improve.extra_features first 38 rare/title/numeric/consensus features (its old
category tail is discarded); crossfit_rank.CategoryPairScorer's exact 19 NB pair
features; word full/per-review cosine statistics and retrieval rank (8). Every
base feature also gets z-score and stable percentile-rank over the FULL 400-row
query pool before sampling. Base=104, final=312 features. NB alpha=.3, temp=2.
To bound dense NB memory, category inputs use the top --category-features 50000
catalog-DF terms from the same sparse view. Both query and metadata classifiers
predict every product consistently; no direct gold-category substitution.

train: LightGBM LambdaRank, 63 leaves, <=500 trees; dev FULL-400 Recall@10 custom
early stopping. Groups: 1 positive + 32 leading hard + 31 sampled tail negatives.
Only fit rows whose positive is already in their label-free OOF pool train the
ranker. Epoch/model selection is frozen before predict. No refit on dev/audit.

Resume: immutable run/source/data/full-word-model fingerprint; each word model,
NB model, evidence context and feature chunk has atomic hash receipts. Completed
folds/chunks are reused only after verification. Interrupted INNER word training
restarts that fold (legacy optimizer has no resumable API); final fold weights
are persisted. Chunk progress is atomic after mmap flush. train itself restarts
unless selection.json already exists (then overwrite is refused).

Memory: intended Colab CPU AFTER CE, process budget --memory-gb 9 by default,
4 threads. Preflight estimates describe TOTAL planned process working memory,
including reserved data/index/workspace headroom (not additional allocations on
top of RSS). Current RSS is independently checked. These are guards, not an OS cap.
It is NOT suitable for a host with only 3GiB free: word-table/SparseAdam/SVD
working memory exceeds that. Models are released between training/category/
feature phases; feature blocks are mmap-backed. Fit+dev+test feature files use
about 19GiB disk, plus word/SVD models/indexes; allow substantial extra disk and
CPU time (four 3-epoch SVD512 word models). No real training runs on import/test.

Outputs: features_{fit,dev,test}.npy; candidates_*.npy; alignment.npz; persistent
models/contexts/cache; prepare.json, train_history.json, ranker.txt, selection.json;
dev_scores.npz exports ordered full pools/query IDs/model+data+code identity for
future CE fusion. predict writes predictions.csv, test_scores.npy/npz and receipt.
All logs numeric JSON only. Error codes: 1 unexpected/dependency, 2 CLI/config,
3 missing/schema, 4 overwrite, 6 nonfinite, 7 provenance/OOF mismatch, 9 memory.
Synthetic self-test uses tiny fabricated text/models only, no project datasets.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
import types
import warnings

sys.dont_write_bytecode = True
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
warnings.filterwarnings("ignore")
import joblib
import numpy as np
from scipy import sparse
from sklearn.naive_bayes import ComplementNB
from threadpoolctl import threadpool_limits
import torch
import lightgbm as lgb

ROOT = Path(__file__).resolve().parent
SEED, VERSION, K, DIM, WORD_EPOCHS = 42, 1, 400, 512, 3
BASE, WIDTH = 104, 312
FILES = (Path(__file__).name, "common.py", "lexical.py", "reviewaware.py", "learned_words.py",
         "next_words.py", "rerank.py", "rare.py", "verify_submission.py", "improve.py",
         "crossfit_rank.py", "gpu_words.py", "gpu_expand.py", "gpu_experiment.py", "gpu_crossencoder.py")
STREAM = sys.stdout


class RebuildError(Exception):
    def __init__(self, code):
        self.code = code


def require(value, code=3):
    if not value:
        raise RebuildError(code)


def emit(**values):
    require(all(isinstance(v, (int, float)) and math.isfinite(v) for v in values.values()), 6)
    STREAM.write(json.dumps(values, sort_keys=True) + "\n")
    STREAM.flush()


class Sink:
    def write(self, text):
        return len(text)
    def flush(self):
        pass


def quiet():
    return contextlib.redirect_stdout(Sink())


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def sig(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def array_hash(value):
    h = hashlib.sha256()
    h.update(str(value.dtype).encode())
    h.update(str(value.shape).encode())
    h.update(memoryview(np.ascontiguousarray(value)).cast("B"))
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def save_array(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        np.save(f, value, allow_pickle=False)
    os.replace(tmp, path)


def save_npz(path, **values):
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        np.savez(f, **values)
    os.replace(tmp, path)


def save_torch(path, value):
    tmp = path.with_name(path.name + ".tmp")
    torch.save(value, tmp)
    os.replace(tmp, path)


def save_joblib(path, value):
    tmp = path.with_name(path.name + ".tmp")
    joblib.dump(value, tmp, compress=0)
    os.replace(tmp, path)


def code_hashes():
    return {name: digest(ROOT / name) for name in FILES}


def data_hashes(args):
    return {name: digest(args.data_dir / name) for name in ("catalog.json", "train_gold.json", "test_queries.json")}


def release():
    gc.collect()
    if sys.platform.startswith("linux"):
        with contextlib.suppress(Exception):
            import ctypes
            ctypes.CDLL(None).malloc_trim(0)


def memory_guard(args, estimated=None):
    """estimated is a TOTAL working-set estimate including baseline headroom.

    It is not an incremental allocation estimate to add to current RSS. The
    actual current RSS is checked independently against the same process budget.
    """
    if estimated is not None:
        require(estimated <= args.memory_gb * 1024 ** 3, 9)
    try:
        import psutil
        rss = psutil.Process().memory_info().rss
    except ImportError:
        rss = 0
    require(rss <= args.memory_gb * 1024 ** 3, 9)
    return rss


def load_modules(run_dir, data_dir):
    """All legacy common-dependent modules are imported with private globals."""
    os.environ["PROJECT_DATA"] = str(data_dir)
    order = ("common", "lexical", "reviewaware", "learned_words", "next_words", "rerank", "rare",
             "verify_submission", "improve", "crossfit_rank")
    previous = {n: sys.modules.get(n) for n in order}
    modules = {}
    try:
        for name in order:
            module = types.ModuleType(name)
            module.__file__ = str(run_dir / "common.py") if name == "common" else str(ROOT / (name + ".py"))
            sys.modules[name] = module
            source = ROOT / (name + ".py")
            exec(compile(source.read_text(encoding="utf-8"), str(source), "exec"), module.__dict__)
            if name != "common":
                module.ROOT, module.CACHE, module.OUT = run_dir, run_dir / "cache", run_dir / "output"
            if name in ("rerank", "improve", "crossfit_rank"):
                module.K = K
            modules[name] = module
        expand = importlib.import_module("gpu_expand")
        words_wrapper = importlib.import_module("gpu_words")
    finally:
        for name, value in previous.items():
            if value is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value
    return types.SimpleNamespace(**modules, expand=expand, wrapper=words_wrapper)


def receipt(path, key, artifacts):
    require(all(p.parent.resolve() == path.parent.resolve() for p in artifacts), 7)
    atomic_json(path, {"key": key, "artifacts": {p.name: digest(p) for p in artifacts}})


def ready(path, key):
    if not path.exists():
        return False
    value = read(path)
    require(value["key"] == key, 7)
    require(all((path.parent / name).resolve().is_relative_to(path.parent.resolve())
                and (path.parent / name).is_file() and digest(path.parent / name) == sha
                for name, sha in value["artifacts"].items()), 7)
    return True


def product_folds(train, fit, n_splits=4):
    products = np.array(sorted({train[int(i)]["item_id"] for i in fit}))
    np.random.default_rng(SEED).shuffle(products)
    folds = []
    for part in np.array_split(products, n_splits):
        held = set(part.tolist())
        val = np.array([i for i in fit if train[int(i)]["item_id"] in held], dtype=np.int64)
        tr = np.array([i for i in fit if train[int(i)]["item_id"] not in held], dtype=np.int64)
        require(len(tr) and len(val) and not set(tr.tolist()) & set(val.tolist()), 7)
        require(not {train[int(i)]["item_id"] for i in tr} & {train[int(i)]["item_id"] for i in val}, 7)
        folds.append((tr, val))
    require(np.array_equal(np.sort(np.concatenate([v for _, v in folds])), np.sort(fit)), 7)
    return folds


def candidate_union(rare, presence, word, size=K):
    """No label argument: sparse first 200, words 200, then deeper sparse/catalog."""
    require(rare.shape == presence.shape and len(rare) == len(word), 7)
    result = np.empty((len(rare), size), dtype=np.int32)
    for i in range(len(rare)):
        scores = {}
        for ranked in (rare[i], presence[i]):
            for rank, doc in enumerate(ranked):
                doc = int(doc)
                scores[doc] = scores.get(doc, 0.) + 1. / (31 + rank)
        ordered = sorted(scores, key=lambda d: (-scores[d], d))
        row = list(dict.fromkeys(ordered[:200] + word[i, :200].tolist() + ordered))
        seen = set(row)
        if len(row) < size:
            row.extend(d for d in range(size) if d not in seen)
        result[i] = row[:size]
    require(all(len(set(r.tolist())) == size for r in result), 7)
    return result


def relative_features(base):
    require(base.ndim == 3 and np.isfinite(base).all(), 6)
    mean, std = base.mean(1, keepdims=True), base.std(1, keepdims=True)
    z = (base - mean) / np.maximum(std, 1e-6)
    # Average ranks for exact ties: constant features stay constant. Full pool only.
    from scipy.stats import rankdata
    ranks = rankdata(base, axis=1, method="average").astype(np.float32)
    ranks = (ranks - 1) / max(1, base.shape[1] - 1)
    return np.concatenate((base, z, ranks), axis=2).astype(np.float32)


def word_features(q, reviews, documents, pool, word_ids):
    out = np.empty((len(pool), pool.shape[1], 8), dtype=np.float32)
    for i, ids in enumerate(pool):
        d = documents[ids]
        per = reviews[i] @ d.T
        rank = {int(item): 1. / (1 + r) for r, item in enumerate(word_ids[i])}
        out[i] = np.stack((d @ q[i], per.mean(0), per.max(0), per.min(0), per.std(0),
                          np.sort(per, axis=0)[-2],
                          (per >= .5 * np.maximum(per.max(1, keepdims=True), 1e-8)).mean(0),
                          np.array([rank.get(int(item), 0.) for item in ids])), axis=1)
    return out


def sparse_retrieve(mods, state, rows, tag, root):
    path, stamp = root / (tag + ".npz"), root / (tag + ".json")
    key = sig({"rows": [str(r["query_id"]) for r in rows], "state": state["fingerprint"]})
    if not ready(stamp, key):
        lists = [mods.expand.sparse_retrieve(state["vectorizer"], state["idf"], state["docs"].T.tocsr(),
                 [[v["text"] for v in row["reviews"]] for row in rows], variant, K, 0)
                 for variant in ("rare", "presence")]
        save_npz(path, rare=lists[0][0], presence=lists[1][0])
        receipt(stamp, key, [path])
    with np.load(path, allow_pickle=False) as value:
        return value["rare"], value["presence"]


def build_indexes(args, mods, catalog, train, test, root_key):
    cache = args.run_dir / "cache"
    path, stamp = cache / "indexes.joblib", cache / "indexes.json"
    if ready(stamp, root_key):
        return joblib.load(path)
    # Legacy cache writers are not atomic. Without our completed receipt none of
    # their leftover files may be trusted after interruption.
    for name in ("lexical.joblib", "char.joblib"):
        with contextlib.suppress(FileNotFoundError):
            (cache / name).unlink()
    with quiet():
        lexical = mods.lexical.build(catalog)
        rare_vec, rare_idf, rare_docs = mods.expand.build_sparse(
            [mods.common.product_text(r) for r in catalog],
            [str(r.get("title", "")) + " " + str(r.get("store", "")) for r in catalog],
            [mods.common.query_text(r) for r in train + test])
        vectorizer = lexical["vectorizer"]
        counts = vectorizer.transform([mods.common.product_text(r) for r in catalog])
        df = np.asarray((counts > 0).sum(0)).ravel()
        review_df = np.zeros(len(df), dtype=np.float64)
        for start in range(0, len(train) + len(test), 256):
            rows = (train + test)[start:start + 256]
            review_df += np.asarray((vectorizer.transform([mods.common.query_text(r) for r in rows]) > 0).sum(0)).ravel()
        idf = (1 - np.log(np.maximum((df + 1) / (len(catalog) + 1),
                                    (review_df + 1) / (len(train) + len(test) + 1)))).astype(np.float32)
        titles = vectorizer.transform([r["title"] + " " + r["store"] for r in catalog])
        reviewed = {"docs": mods.reviewaware.transform(counts + 2 * titles, idf), "idf": idf}
        save_joblib(cache / "reviewaware.joblib", reviewed)
        char = mods.rerank.build_char(catalog)
    rare = {"vectorizer": rare_vec, "idf": rare_idf, "docs": rare_docs, "fingerprint": root_key}
    # Cached inputs preserve improve.extra_features' exact operations while
    # avoiding re-tokenizing the entire 50k catalog for every feature chunk.
    rare_counts = rare_vec.transform([mods.common.product_text(r) for r in catalog])
    rare_titles = rare_vec.transform([r["title"] + " " + r["store"] for r in catalog])
    extra = {"counts": rare_counts, "titles": rare_titles,
             "title_tf": mods.reviewaware.transform(rare_titles, rare_idf),
             "bm": mods.lexical.bm25_matrix(rare_counts),
             "bt": mods.lexical.bm25_matrix(rare_titles, b=.3)}
    df = np.asarray((rare_docs > 0).sum(0)).ravel()
    order = np.lexsort((np.arange(len(df)), -df))[:args.category_features]
    state = {"lexical": lexical, "rare": rare, "reviewed": reviewed, "char": char,
             "extra": extra, "category_columns": np.sort(order)}
    save_joblib(path, state)
    receipt(stamp, root_key, [path, cache / "reviewaware.joblib"])
    release()
    return state


def stripped_nb(x, labels):
    model = ComplementNB(alpha=.3).fit(x, labels)
    # Prediction uses feature_log_prob_, not sufficient statistics. Reduce model
    # size without changing learned probabilities; no later partial_fit is used.
    model.feature_log_prob_ = model.feature_log_prob_.astype(np.float32)
    model.feature_count_ = np.empty((0, 0), dtype=np.float32)
    return model


def category_models(directory, key, q, d, labels, gold, indices, columns):
    directory.mkdir(parents=True, exist_ok=True)
    path, stamp = directory / "category.joblib", directory / "category.json"
    if not ready(stamp, key):
        qm = stripped_nb(q[indices][:, columns], labels[indices])
        dm = stripped_nb(d[gold[indices]][:, columns], labels[indices])
        save_joblib(path, (qm, dm))
        del qm, dm
        release()
        receipt(stamp, key, [path])
    return path


def word_model(args, mods, directory, key, q, reviews, d, titles, gold, indices, blocked, sparse_ids):
    directory.mkdir(parents=True, exist_ok=True)
    path, stamp, initial_path = directory / "word.pt", directory / "word.json", directory / "initial.npy"
    if ready(stamp, key):
        return path
    initial_stamp = directory / "initial.json"
    initial_ready = ready(initial_stamp, key)
    if initial_path.exists() and not initial_ready:
        initial_path.unlink()  # unverified private interrupted SVD artifact only
    estimate = 5 * d.shape[1] * DIM * 4 + 3 * 1024 ** 3
    memory_guard(args, estimate)
    mods.common.seed_all()
    # Fixed, label-free first 100 sparse negatives; exclude ALL held-out products.
    pool = np.full((q.shape[0], 100), -1, dtype=np.int32)
    eligible = []
    for i in indices:
        row = sparse_ids[int(i)][:100]
        row = row[(row != gold[i]) & ~np.isin(row, blocked)]
        eligible.append(np.unique(row, return_index=True)[1])
    width = min(len(x) for x in eligible)
    require(width >= 4)
    pool = pool[:, :width]
    for i in indices:
        row = sparse_ids[int(i)][:100]
        row = row[(row != gold[i]) & ~np.isin(row, blocked)]
        pool[i] = list(dict.fromkeys(row.tolist()))[:width]
    with quiet():
        initial = mods.next_words.initial_vectors(d, q, gold, indices, DIM, initial_path)
        if not initial_ready:
            receipt(initial_stamp, key, [initial_path])
        model = mods.next_words.Encoder(initial)
        del initial

        def callback(current, epoch, loss):
            if loss is not None:
                require(math.isfinite(float(loss)), 6)
            memory_guard(args)
            emit(word_fold_epoch=epoch, train_queries=len(indices), loss=float(loss) if loss is not None else 0.)
            if epoch == WORD_EPOCHS:
                save_torch(path, {"state_dict": current.state_dict(), "dimension": DIM, "vocabulary": d.shape[1],
                    "epoch": WORD_EPOCHS, "training_indices": indices, "key": key, "outer_selection": False})
            return False

        mods.next_words.train_model(model, q, reviews, d, titles, gold, indices, pool, args._idf, WORD_EPOCHS, callback)
    del model, pool
    release()
    receipt(stamp, key, [path, initial_path])
    return path


def load_word(mods, path):
    value = torch.load(path, map_location="cpu", weights_only=False)
    dim = value.get("dimension", DIM)
    vocab = value.get("vocabulary", value["state_dict"]["words.weight"].shape[0])
    model = mods.next_words.Encoder(np.zeros((vocab, dim), dtype=np.float32))
    model.load_state_dict(value["state_dict"], strict=True)
    del value
    return model


def evidence(args, mods, directory, key, word_path, category_path, rows, state, classes):
    stamp = directory / "evidence.json"
    outputs = [directory / name for name in ("word_docs.npy", "word_q.npy", "word_reviews.npy", "word_ids.npy",
                                            "category_docs.npy", "category_q.npy")]
    if ready(stamp, key):
        return
    vec, idf, d = state["rare"]["vectorizer"], state["rare"]["idf"], state["rare"]["docs"]
    model = load_word(mods, word_path)
    q = mods.reviewaware.transform(vec.transform([mods.common.query_text(r) for r in rows]), idf)
    review = mods.reviewaware.transform(vec.transform([v["text"] for r in rows for v in r["reviews"]]), idf)
    docs = mods.learned_words.encode(model, d, "doc")
    query = mods.learned_words.encode(model, q, "query")
    per = mods.learned_words.encode(model, review, "query").reshape(len(rows), 5, DIM)
    indices = mods.learned_words.retrieve(docs, query)
    for path, values in zip(outputs[:4], (docs, query, per, indices)):
        require(np.isfinite(values).all(), 6)
        save_array(path, values)
    del model, docs, query, per, review
    release()
    qm, dm = joblib.load(category_path)
    columns = state["category_columns"]
    qp = mods.crossfit_rank.probabilities(qm, q[:, columns], classes)
    dp = mods.crossfit_rank.probabilities(dm, d[:, columns], classes)
    save_array(outputs[4], dp)
    save_array(outputs[5], qp)
    del qm, dm, qp, dp, q
    release()
    receipt(stamp, key, outputs)


def close_map(value):
    if isinstance(value, np.memmap):
        value._mmap.close()


def legacy_chunk(mods, state, catalog, rows, tag, pool, sources):
    rank, improve = mods.rerank, mods.improve
    # A chunk without an outer receipt is redone, never loaded from an unchecked
    # legacy progress counter. All names are private to this exact chunk.
    for name in (f"features_rebuild_{tag}.npy", f"candidates_rebuild_{tag}.npy",
                 f"features_rebuild_{tag}_progress_v2.json", f"rebuild_extra_{tag}.npy",
                 f"rebuild_extra_{tag}_progress.json"):
        with contextlib.suppress(FileNotFoundError):
            (rank.CACHE / name).unlink()
    old = (rank.candidate_lists, rank.build, rank.build_char, rank.joblib, improve.transform, mods.lexical.bm25_matrix)
    rank.candidate_lists = lambda *a, **k: (pool, sources)
    rank.build = lambda catalog: dict(state["lexical"])
    rank.build_char = lambda catalog: state["char"]
    rank.joblib = types.SimpleNamespace(load=lambda path: state["reviewed"] if Path(path).name == "reviewaware.joblib"
                                       else joblib.load(path))
    cached = state["extra"]
    original_transform, original_bm = improve.transform, mods.lexical.bm25_matrix
    improve.transform = lambda counts, idf: cached["title_tf"] if counts is cached["titles"] else original_transform(counts, idf)
    mods.lexical.bm25_matrix = lambda counts, **kwargs: (cached["bm"] if counts is cached["counts"] else
        cached["bt"] if counts is cached["titles"] else original_bm(counts, **kwargs))

    class ExtraVectorizer:
        def __init__(self):
            self.calls = 0
        def transform(self, texts):
            self.calls += 1
            if self.calls == 1: return cached["titles"]
            if self.calls == 2: return cached["counts"]
            return state["rare"]["vectorizer"].transform(texts)
        def get_feature_names_out(self):
            return state["rare"]["vectorizer"].get_feature_names_out()

    extra_state = dict(state["rare"], vectorizer=ExtraVectorizer())
    previous_modules = {name: sys.modules.get(name) for name in ("common", "lexical", "reviewaware")}
    for name in previous_modules:
        sys.modules[name] = getattr(mods, name)
    # extra_features' five category columns are discarded; constant placeholders
    # avoid importing ANY fit-trained category evidence into this unsupervised block.
    save_array(improve.CACHE / f"v2_category_{tag}.npy", np.ones((len(rows), 1), dtype=np.float32))
    if not (improve.CACHE / "v2_category_products.npy").exists():
        save_array(improve.CACHE / "v2_category_products.npy", np.ones((len(catalog), 1), dtype=np.float32))
    try:
        with quiet():
            base, _ = rank.features(catalog, rows, tag, variant="enhanced", namespace="rebuild", candidates_override=pool)
            extra = improve.extra_features(catalog, rows, tag, extra_state, prefix="rebuild_extra", candidates_override=pool)
        a, b = np.array(base), np.array(extra[:, :, :38])
        close_map(base)
        close_map(extra)
        require(a.shape == (len(rows), K, 39) and b.shape == (len(rows), K, 38), 7)
        return np.concatenate((a, b), axis=2)
    finally:
        (rank.candidate_lists, rank.build, rank.build_char, rank.joblib, improve.transform,
         mods.lexical.bm25_matrix) = old
        for name, value in previous_modules.items():
            if value is None: sys.modules.pop(name, None)
            else: sys.modules[name] = value


def map_output(path, shape):
    if path.exists():
        value = np.load(path, mmap_mode="r+", allow_pickle=False)
        require(value.shape == shape and value.dtype == np.float32, 7)
        return value
    return np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=shape)


def feature_context(args, mods, directory, key, rows, positions, output, candidates_out, state, catalog):
    directory.mkdir(parents=True, exist_ok=True)
    rare, presence = sparse_retrieve(mods, state["rare"], rows, directory.name + "_sparse", directory)
    word_ids = np.load(directory / "word_ids.npy", mmap_mode="r")
    pool = candidate_union(rare, presence, word_ids)
    require(pool.max() < len(catalog), 7)
    candidates_out[positions] = pool
    candidates_out.flush()
    qp = np.load(directory / "category_q.npy", mmap_mode="r")
    dp = np.load(directory / "category_docs.npy", mmap_mode="r")
    scorer = mods.crossfit_rank.CategoryPairScorer(dp)
    docs = np.load(directory / "word_docs.npy", mmap_mode="r")
    q = np.load(directory / "word_q.npy", mmap_mode="r")
    per = np.load(directory / "word_reviews.npy", mmap_mode="r")
    for start in range(0, len(rows), args.chunk_size):
        end = min(len(rows), start + args.chunk_size)
        chunk_key = sig({"context": key, "start": start, "end": end, "pool": array_hash(pool[start:end])})
        stamp = directory / f"chunk_{start:07d}.json"
        selected = positions[start:end]
        if stamp.exists():
            saved = read(stamp)
            require(saved["key"] == chunk_key and saved["features"] == array_hash(output[selected]), 7)
            continue
        batch, cp = rows[start:end], pool[start:end]
        tag = directory.name + f"_{start:07d}"
        with quiet():
            lex = mods.lexical.retrieve(state["lexical"], batch, tag, k=200)
        reviewed = state["reviewed"]
        rq = mods.reviewaware.transform(state["lexical"]["vectorizer"].transform(
            [mods.common.query_text(r) for r in batch]), reviewed["idf"])
        review_ids, _ = mods.common.topk((rq @ reviewed["docs"].T).toarray(), 200)
        sources = {name: lex[name + "_idx"] for name in ("bm25", "field", "tfidf")}
        sources["reviewtf"] = review_ids
        raw = legacy_chunk(mods, state, catalog, batch, tag, cp, sources)
        category = scorer(qp[start:end], cp)
        word = word_features(q[start:end], per[start:end], docs, cp, word_ids[start:end])
        base = np.concatenate((raw, category, word), axis=2)
        require(base.shape == (end - start, K, BASE), 7)
        final = relative_features(base)
        output[selected] = final
        output.flush()
        atomic_json(stamp, {"key": chunk_key, "features": array_hash(output[selected])})
        emit(context_rows=end, context_total=len(rows), rss_bytes=memory_guard(args))
        # Only redundant files created by legacy helpers in THIS private cache.
        for name in (f"features_rebuild_{tag}.npy", f"candidates_rebuild_{tag}.npy",
                     f"features_rebuild_{tag}_progress_v2.json", f"rebuild_extra_{tag}.npy",
                     f"rebuild_extra_{tag}_progress.json", f"v2_category_{tag}.npy", f"lexical_{tag}.npz"):
            path = mods.common.CACHE / name
            require(path.resolve().is_relative_to(args.run_dir), 7)
            with contextlib.suppress(FileNotFoundError):
                path.unlink()
        del raw, category, word, base, final, lex
        release()
    del scorer
    for value in (word_ids, qp, dp, docs, q, per):
        close_map(value)
    release()


def word_source(args, mods):
    _, selected = mods.wrapper.load_run(argparse.Namespace(run_dir=args.words_run, data_dir=args.data_dir))
    require(selected["epochs"] == WORD_EPOCHS and selected["best_epoch"] == WORD_EPOCHS
            and selected["dimension"] == DIM, 7)
    return selected


def run_state(args, create=False):
    path = args.run_dir / "run.json"
    if create:
        if path.exists():
            require(args.resume, 4)
        else:
            require(not args.run_dir.exists() or not any(args.run_dir.iterdir()), 4)
            args.run_dir.mkdir(parents=True, exist_ok=True)
    require(args.run_dir.is_dir())
    mods = load_modules(args.run_dir, args.data_dir)
    selected = word_source(args, mods)
    config = {"version": VERSION, "seed": SEED, "data": data_hashes(args), "code": code_hashes(),
              "words_model": selected["model_sha256"], "words_run": str(args.words_run),
              "folds": 4, "word_epochs": WORD_EPOCHS, "dimension": DIM, "candidates": K,
              "category_features": args.category_features, "chunk_size": args.chunk_size, "width": WIDTH}
    config["fingerprint"] = sig(config)
    if path.exists():
        require(read(path) == config, 7)
    else:
        require(create)
        atomic_json(path, config)
        atomic_json(args.run_dir / "environment.json", {"torch": torch.__version__, "numpy": np.__version__,
                    "lightgbm": lgb.__version__, "device": "cpu", "threads": 4, "memory_gb": args.memory_gb,
                    "preflight_estimate_scope": "total working set including baseline headroom; separate current RSS checks"})
    return mods, config, selected


def checked_data(args, mods):
    catalog, train, test = mods.common.load_data()
    fit, dev, audit = mods.common.split_indices(train)
    require(len(fit) == 16000 and len(dev) == len(audit) == 2000)
    gold = mods.common.gold_indices(catalog, train)
    return catalog, train, test, fit, dev, audit, gold


def prepare(args):
    mods, config, full_words = run_state(args, create=True)
    require(not (args.run_dir / "prepare.json").exists(), 4)
    mods.common.seed_all()
    torch.set_num_threads(4)
    catalog, train, test, fit, dev, audit, gold = checked_data(args, mods)
    key = config["fingerprint"]
    with threadpool_limits(limits=4):
        state = build_indexes(args, mods, catalog, train, test, key)
        rare = state["rare"]
        # Ensure frozen full-model token columns/IDF match this fresh sparse index.
        source_index = joblib.load(args.words_run / "cache" / "index.joblib")
        require(source_index["vectorizer"].vocabulary_ == rare["vectorizer"].vocabulary_
                and np.array_equal(source_index["idf"], rare["idf"]), 7)
        del source_index
        q = mods.wrapper.scatter_rows(mods.reviewaware.transform(rare["vectorizer"].transform(
            [mods.common.query_text(train[int(i)]) for i in fit]), rare["idf"]), fit, len(train))
        review_rows = (fit[:, None] * 5 + np.arange(5)).ravel()
        reviews = mods.wrapper.scatter_rows(rare["vectorizer"].transform(
            [r["text"] for i in fit for r in train[int(i)]["reviews"]]), review_rows, len(train) * 5)
        titles = mods.reviewaware.transform(rare["vectorizer"].transform(
            [r["title"] + " " + r["store"] for r in catalog]), rare["idf"])
        args._idf = rare["idf"]
        labels = np.full(len(train), "", dtype=object)
        labels[fit] = [str(train[int(i)]["category_path"]) for i in fit]
        classes = np.asarray(np.unique(labels[fit]), dtype=str)
        fit_sparse = sparse_retrieve(mods, rare, [train[int(i)] for i in fit], "global_fit", args.run_dir / "cache")
        sparse_ids = {}
        for local, i in enumerate(fit):
            sparse_ids[int(i)] = candidate_union(fit_sparse[0][local:local+1], fit_sparse[1][local:local+1],
                                                 np.empty((1, 0), np.int32))[0]
        x = map_output(args.run_dir / "features_fit.npy", (len(fit), K, WIDTH))
        candidates = np.lib.format.open_memmap(args.run_dir / "candidates_fit.npy", mode="r+" if
            (args.run_dir / "candidates_fit.npy").exists() else "w+", dtype=np.int32, shape=(len(fit), K))
        position = {int(i): p for p, i in enumerate(fit)}
        folds = product_folds(train, fit)
        for fold, (inner, held) in enumerate(folds):
            directory = args.run_dir / "contexts" / f"fold_{fold}"
            directory.mkdir(parents=True, exist_ok=True)
            fold_key = sig({"run": key, "training": inner.tolist(), "validation": held.tolist(), "fixed_epoch": 3})
            atomic_json(directory / "fold.json", {"key": fold_key, "training": inner.tolist(), "validation": held.tolist(),
                        "global_dev_excluded": True, "global_audit_excluded": True, "checkpoint_selection": False})
            blocked = np.unique(gold[np.r_[held, dev, audit]])
            wp = word_model(args, mods, directory, fold_key, q, reviews, rare["docs"], titles, gold, inner, blocked, sparse_ids)
            cp = category_models(directory, fold_key, q, rare["docs"], labels, gold, inner, state["category_columns"])
            rows = [train[int(i)] for i in held]
            evidence(args, mods, directory, fold_key, wp, cp, rows, state, classes)
            feature_context(args, mods, directory, fold_key, rows, np.array([position[int(i)] for i in held]),
                            x, candidates, state, catalog)
            emit(fold_complete=fold + 1, folds=4)
        x.flush(); candidates.flush()
        close_map(x); close_map(candidates)
        # Full category models are trained ONLY on global fit; used only on dev/test.
        full_dir = args.run_dir / "models"
        full_dir.mkdir(exist_ok=True)
        category_models(full_dir, key, q, rare["docs"], labels, gold, fit, state["category_columns"])
        del q, reviews, titles, sparse_ids
        release()
        directory = args.run_dir / "contexts" / "dev"
        directory.mkdir(exist_ok=True)
        rows = [train[int(i)] for i in dev]
        dev_key = sig({"run": key, "split": "dev", "word_model": full_words["model_sha256"]})
        evidence(args, mods, directory, dev_key, args.words_run / "best.pt", full_dir / "category.joblib", rows, state, classes)
        x = map_output(args.run_dir / "features_dev.npy", (len(dev), K, WIDTH))
        c = np.lib.format.open_memmap(args.run_dir / "candidates_dev.npy", mode="r+" if
            (args.run_dir / "candidates_dev.npy").exists() else "w+", dtype=np.int32, shape=(len(dev), K))
        feature_context(args, mods, directory, dev_key, rows, np.arange(len(dev)), x, c, state, catalog)
        fit_candidates = np.load(args.run_dir / "candidates_fit.npy", mmap_mode="r")
        coverage = float(np.mean(np.any(fit_candidates == gold[fit, None], axis=1)))
        dev_coverage = float(np.mean(np.any(c == gold[dev, None], axis=1)))
        c.flush(); x.flush()
        close_map(c); close_map(x); close_map(fit_candidates)
    save_npz(args.run_dir / "alignment.npz", fit_indices=fit, dev_indices=dev, fit_labels=gold[fit], dev_labels=gold[dev],
             fit_query_ids=np.asarray([str(train[int(i)]["query_id"]) for i in fit]),
             dev_query_ids=np.asarray([str(train[int(i)]["query_id"]) for i in dev]), classes=classes,
             catalog_item_ids=np.asarray([str(r["item_id"]) for r in catalog]))
    require(data_hashes(args) == config["data"] and code_hashes() == config["code"], 7)
    artifacts = {name: digest(args.run_dir / name) for name in ("features_fit.npy", "features_dev.npy",
                 "candidates_fit.npy", "candidates_dev.npy", "alignment.npz")}
    atomic_json(args.run_dir / "prepare.json", {"fingerprint": key, "artifacts": artifacts,
                "fit_candidate_recall_at_400": coverage, "dev_candidate_recall_at_400": dev_coverage,
                "features": WIDTH, "fit_in_sample_features": False, "audit_scored": False})
    emit(prepared=1, features=WIDTH, fit_candidate_recall_at_400=coverage, dev_candidate_recall_at_400=dev_coverage)


def training_sample(x, candidates, labels, group_size=64):
    positive = candidates == labels[:, None]
    covered = np.flatnonzero(positive.any(1))
    require(len(covered) > 0)
    result = np.empty((len(covered) * group_size, x.shape[-1]), dtype=np.float32)
    target = np.zeros(len(covered) * group_size, dtype=np.int32)
    rng = np.random.default_rng(SEED)
    for j, row in enumerate(covered):
        pos = np.flatnonzero(positive[row])
        require(len(pos) == 1, 7)
        negative = np.flatnonzero(~positive[row])
        hard = negative[:32]
        tail = rng.choice(negative[32:], group_size - 1 - len(hard), replace=False)
        selected = np.r_[pos, hard, tail]
        result[j * group_size:(j + 1) * group_size] = x[row, selected]
        target[j * group_size] = 1
    return result, target, [group_size] * len(covered), covered


def recall_metric(labels, scores):
    truth, pred = np.asarray(labels).reshape(-1, K), np.asarray(scores).reshape(-1, K)
    order = np.argsort(-pred, axis=1, kind="stable")[:, :10]
    return "recall_at_10", float(np.mean(np.take_along_axis(truth, order, 1).any(1))), True


def train(args):
    require(not (args.run_dir / "selection.json").exists(), 4)
    _, config, _ = run_state(args)
    prepared = read(args.run_dir / "prepare.json")
    require(prepared["fingerprint"] == config["fingerprint"] and
            all(digest(args.run_dir / n) == sha for n, sha in prepared["artifacts"].items()), 7)
    with np.load(args.run_dir / "alignment.npz", allow_pickle=False) as a:
        fit_labels, dev_labels, dev_ids = a["fit_labels"], a["dev_labels"], a["dev_query_ids"]
    x = np.load(args.run_dir / "features_fit.npy", mmap_mode="r")
    c = np.load(args.run_dir / "candidates_fit.npy", mmap_mode="r")
    estimate = len(fit_labels) * 64 * WIDTH * 4 * 3 + len(dev_labels) * K * WIDTH * 4 * 2 + 1536 * 1024 ** 2
    memory_guard(args, estimate)
    tx, ty, groups, covered = training_sample(x, c, fit_labels)
    close_map(x); close_map(c)
    memory_guard(args)
    vx = np.load(args.run_dir / "features_dev.npy", mmap_mode="r")
    vc = np.load(args.run_dir / "candidates_dev.npy", mmap_mode="r")
    vy = (vc == dev_labels[:, None]).astype(np.int32).ravel()
    model = lgb.LGBMRanker(objective="lambdarank", metric="None", n_estimators=500, num_leaves=63,
        learning_rate=.035, min_child_samples=30, subsample=1., colsample_bytree=.9,
        reg_lambda=1., n_jobs=4, random_state=SEED, deterministic=True, force_col_wise=True, verbosity=-1)
    history = {}
    with threadpool_limits(limits=4), quiet():
        model.fit(tx, ty, group=groups, eval_set=[(vx.reshape(-1, WIDTH), vy)], eval_group=[[K] * len(vc)],
                  eval_metric=recall_metric, callbacks=[lgb.early_stopping(40, first_metric_only=True, verbose=False),
                                                      lgb.record_evaluation(history)])
    model_path = args.run_dir / "ranker.txt"
    tmp = model_path.with_name(model_path.name + ".tmp")
    model.booster_.save_model(str(tmp), num_iteration=model.best_iteration_)
    os.replace(tmp, model_path)
    # One selected-model pass on already materialized dev features; no new feature
    # or neural job. Export all 400 scores in explicit release-query order.
    dev_scores = np.empty(vc.shape, dtype=np.float32)
    for start in range(0, len(vc), args.chunk_size):
        end = min(len(vc), start + args.chunk_size)
        dev_scores[start:end] = model.booster_.predict(np.asarray(vx[start:end]).reshape(-1, WIDTH),
            num_iteration=model.best_iteration_, num_threads=4).reshape(end-start, K)
    require(np.isfinite(dev_scores).all(), 6)
    save_npz(args.run_dir / "dev_scores.npz", pool=np.asarray(vc), scores=dev_scores, query_ids=dev_ids,
        model_sha256=np.array(digest(model_path)), checkpoint_sha256=np.array(digest(model_path)),
        data_hashes_json=np.array(json.dumps(config["data"], sort_keys=True)),
        scoring_config_json=np.array(json.dumps({"fingerprint":config["fingerprint"], "code_hashes":config["code"],
                                                "candidates":K,"features":WIDTH}, sort_keys=True)))
    values = history["valid_0"]["recall_at_10"]
    best = float(values[model.best_iteration_ - 1])
    atomic_json(args.run_dir / "train_history.json", {"recall_at_10": values})
    atomic_json(args.run_dir / "selection.json", {"fingerprint": config["fingerprint"], "model_sha256": digest(model_path),
        "best_iteration": model.best_iteration_, "dev_recall_at_10": best, "train_queries": len(covered),
        "missing_positive_queries_excluded": len(fit_labels) - len(covered), "candidate_count": K,
        "feature_width": WIDTH, "fit_only": True, "audit_used": False, "oof_fit_features": True,
        "dev_scores_sha256": digest(args.run_dir / "dev_scores.npz"), "selection_biased_dev": True})
    emit(training_complete=1, best_iteration=model.best_iteration_, dev_recall_at_10=best,
         train_queries=len(covered), missing_positive_queries_excluded=len(fit_labels) - len(covered))
    close_map(vx); close_map(vc)


def predict(args):
    require(not (args.run_dir / "predictions.csv").exists(), 4)
    mods, config, full_words = run_state(args)
    selected = read(args.run_dir / "selection.json")
    require(selected["fingerprint"] == config["fingerprint"]
            and selected["model_sha256"] == digest(args.run_dir / "ranker.txt"), 7)
    full_dir = args.run_dir / "models"
    require(ready(full_dir / "category.json", config["fingerprint"]), 7)
    catalog, train, test, fit, dev, audit, gold = checked_data(args, mods)
    with np.load(args.run_dir / "alignment.npz", allow_pickle=False) as a:
        classes, catalog_ids = a["classes"], a["catalog_item_ids"]
    require(catalog_ids.tolist() == [str(r["item_id"]) for r in catalog], 7)
    with threadpool_limits(limits=4):
        state = build_indexes(args, mods, catalog, train, test, config["fingerprint"])
        directory = args.run_dir / "contexts" / "test"
        directory.mkdir(exist_ok=True)
        key = sig({"run": config["fingerprint"], "split": "test", "word_model": full_words["model_sha256"]})
        evidence(args, mods, directory, key, args.words_run / "best.pt", args.run_dir / "models" / "category.joblib",
                 test, state, classes)
        x = map_output(args.run_dir / "features_test.npy", (len(test), K, WIDTH))
        c = np.lib.format.open_memmap(args.run_dir / "candidates_test.npy", mode="r+" if
            (args.run_dir / "candidates_test.npy").exists() else "w+", dtype=np.int32, shape=(len(test), K))
        feature_context(args, mods, directory, key, test, np.arange(len(test)), x, c, state, catalog)
        del state
        release()
        model = lgb.Booster(model_file=str(args.run_dir / "ranker.txt"))
        scores = map_output(args.run_dir / "test_scores.npy", (len(test), K))
        top = np.empty((len(test), 10), dtype=np.int32)
        for start in range(0, len(test), args.chunk_size):
            end = min(len(test), start + args.chunk_size)
            values = model.predict(np.asarray(x[start:end]).reshape(-1, WIDTH), num_threads=4).reshape(end-start, K)
            require(np.isfinite(values).all(), 6)
            scores[start:end] = values
            top[start:end] = np.take_along_axis(c[start:end], np.argsort(-values, axis=1, kind="stable")[:, :10], 1)
        scores.flush(); x.flush(); c.flush()
        # Use existing complete CSV validation without its text/filename print.
        import gpu_experiment as ge
        ge.np = np
        ge.write_predictions(args.run_dir / "predictions.csv", catalog, test, top)
        save_npz(args.run_dir / "test_scores.npz", pool=np.asarray(c), scores=np.asarray(scores),
            query_ids=np.asarray([str(r["query_id"]) for r in test]), model_sha256=np.array(selected["model_sha256"]),
            checkpoint_sha256=np.array(selected["model_sha256"]),
            data_hashes_json=np.array(json.dumps(config["data"], sort_keys=True)),
            scoring_config_json=np.array(json.dumps({"fingerprint":config["fingerprint"], "code_hashes":config["code"],
                                                     "candidates":K,"features":WIDTH}, sort_keys=True)))
        close_map(scores); close_map(x); close_map(c)
    atomic_json(args.run_dir / "prediction_receipt.json", {"fingerprint": config["fingerprint"],
        "model_sha256": selected["model_sha256"], "csv_sha256": digest(args.run_dir / "predictions.csv"),
        "scores_sha256": digest(args.run_dir / "test_scores.npy"), "queries": len(test), "catalog": len(catalog),
        "source_hashes": config["data"], "code_hashes": config["code"], "gold_injected": False,
        "selection_biased_dev": True})
    emit(prediction_complete=1, queries=len(test), catalog=len(catalog))


def selftest(args):
    """Synthetic-only tests for split/pool/features/models/resume/LambdaRank."""
    checks = 0
    rows = [{"item_id": i // 2} for i in range(24)]
    folds = product_folds(rows, np.arange(24))
    require(all(not {rows[i]["item_id"] for i in tr} & {rows[i]["item_id"] for i in val} for tr, val in folds))
    checks += 1
    rare = np.tile(np.arange(400), (2, 1)).astype(np.int32)
    word = np.tile(np.arange(300, 500), (2, 1)).astype(np.int32)
    pool = candidate_union(rare, rare, word)
    require(np.array_equal(pool[0, :200], np.arange(200)) and 499 in pool[0]
            and 999 not in pool and pool.shape == (2, 400))
    checks += 1
    base = np.random.default_rng(SEED).normal(size=(2, K, BASE)).astype(np.float32)
    base[:, :, 0] = 7.
    full = relative_features(base)
    require(full.shape == (2, K, WIDTH) and np.all(full[:, :, BASE] == 0.)
            and np.allclose(full[:, :, BASE*2], .5))
    checks += 1
    with tempfile.TemporaryDirectory(prefix="ltr_synthetic_") as temporary:
        root = Path(temporary)
        mods = load_modules(root, root / "unused_data")
        # Tiny real reused word recipe; NEVER calls project data loaders.
        mods.common.seed_all()
        d = sparse.eye(256, dtype=np.float32, format="csr")
        q, reviews = d[:8], sparse.vstack([d[i] for i in range(8) for _ in range(5)], format="csr")
        initial = mods.next_words.initial_vectors(d, q, np.arange(8), np.arange(4), 8, root / "cache" / "tiny_init.npy")
        wm = mods.next_words.Encoder(initial)
        train_pool = np.full((8, 12), -1, np.int32); train_pool[:4] = np.arange(10, 22)
        seen = []
        with quiet():
            mods.next_words.train_model(wm, q, reviews, d, d, np.arange(8), np.arange(4), train_pool,
                                        np.ones(256, np.float32), 3, lambda m,e,l: seen.append(e) or False)
        require(seen == [0,1,2,3])
        checks += 1
        qm = stripped_nb(sparse.csr_matrix([[2.,0],[1.,0],[0,2.],[0,1.]]), np.array(["a","a","b","b"]))
        qp = mods.crossfit_rank.probabilities(qm, sparse.eye(2, format="csr"), np.array(["a","b"]))
        cat = mods.crossfit_rank.CategoryPairScorer(qp)(qp, np.array([[0,1],[0,1]]))
        require(cat.shape == (2,2,19) and cat[0,0,0] > cat[0,1,0])
        checks += 1
        path = root / "features.npy"
        mm = map_output(path, (2,K,WIDTH)); mm[:] = full; mm.flush()
        atomic_json(root / "chunk.json", {"key":"tiny", "features":array_hash(mm[:])})
        close_map(mm)
        mm = map_output(path, (2,K,WIDTH))
        require(read(root / "chunk.json")["features"] == array_hash(mm[:]))
        close_map(mm)
        receipt(root / "done.json", "tiny", [path])
        require(ready(root / "done.json", "tiny"))
        checks += 1
        # Mirror prepare's object-label -> Unicode conversion. Predict must load
        # every alignment array without enabling pickle.
        object_labels = np.asarray(["category_b", "category_a", "category_b"], dtype=object)
        string_classes = np.asarray(np.unique(object_labels), dtype=str)
        save_npz(root / "alignment_dtype.npz", classes=string_classes,
                 dev_query_ids=np.asarray(["q0", "q1"]), dev_indices=np.asarray([4, 5], dtype=np.int64))
        with np.load(root / "alignment_dtype.npz", allow_pickle=False) as alignment:
            require(alignment["classes"].dtype.kind == "U"
                    and alignment["classes"].tolist() == ["category_a", "category_b"]
                    and alignment["dev_query_ids"].tolist() == ["q0", "q1"]
                    and alignment["dev_indices"].tolist() == [4, 5])
        checks += 1
        # Exercise the real legacy 39+38 feature adapter and feature-chunk resume.
        catalog = [{"item_id":i, "title":("red feline " if i%2==0 else "blue canine ") + f"sku{i:03d}",
                    "store":"demo", "features":"small soft", "description":"compact useful"} for i in range(500)]
        examples = [{"item_id":i, "query_id":i, "reviews":[{"text":catalog[i]["title"]} for _ in range(5)]}
                    for i in range(8)]
        opts = argparse.Namespace(run_dir=root, category_features=100, chunk_size=1, memory_gb=9.)
        with threadpool_limits(limits=4):
            state = build_indexes(opts, mods, catalog, examples, [], "synthetic")
            context = root / "contexts" / "tiny"
            context.mkdir(parents=True)
            rng = np.random.default_rng(SEED)
            wd = rng.normal(size=(500,DIM)).astype(np.float32)
            wd /= np.linalg.norm(wd, axis=1, keepdims=True)
            wq = wd[:2].copy()
            wr = np.repeat(wq[:,None,:],5,axis=1)
            wi = np.argsort(-(wq @ wd.T),axis=1)[:,:200].astype(np.int32)
            cp = np.zeros((500,2),np.float32); cp[np.arange(500),np.arange(500)%2]=1.
            for name, value in (("word_docs",wd),("word_q",wq),("word_reviews",wr),("word_ids",wi),
                                ("category_docs",cp),("category_q",cp[:2])):
                save_array(context/(name+".npy"),value)
            ox = map_output(root / "feature_context.npy",(2,K,WIDTH))
            oc = np.lib.format.open_memmap(root / "context_candidates.npy",mode="w+",dtype=np.int32,shape=(2,K))
            feature_context(opts,mods,context,"tiny",examples[:2],np.arange(2),ox,oc,state,catalog)
            before_hash = array_hash(ox[:])
            feature_context(opts,mods,context,"tiny",examples[:2],np.arange(2),ox,oc,state,catalog)
            require(before_hash == array_hash(ox[:]) and np.isfinite(ox[:]).all())
            close_map(ox); close_map(oc)
            del state
        checks += 1
        # Full-400 evaluation includes an un-retrieved positive as a MISS.
        rng = np.random.default_rng(SEED)
        features = rng.normal(size=(24,K,6)).astype(np.float32)
        labels = np.arange(24, dtype=np.int32)
        candidates = np.tile(np.arange(K), (24,1)).astype(np.int32)
        features[:, :, 0] = 0
        for i in range(24): features[i,labels[i],0] = 5
        labels[-1] = 999
        tx, ty, groups, covered = training_sample(features[:16], candidates[:16], labels[:16])
        require(groups == [64]*16 and ty.reshape(-1,64)[:,0].sum() == 16)
        model = lgb.LGBMRanker(objective="lambdarank", metric="None", n_estimators=8,
                              num_leaves=7, min_child_samples=2, verbosity=-1, n_jobs=1, random_state=SEED)
        vy = (candidates[16:] == labels[16:,None]).astype(np.int32).ravel()
        with quiet():
            model.fit(tx, ty, group=groups, eval_set=[(features[16:].reshape(-1,6),vy)],
                      eval_group=[[K]*8], eval_metric=recall_metric)
        pred = model.predict(features[16:].reshape(-1,6)).reshape(-1,K)
        require(recall_metric(vy, pred.ravel())[1] == .875)
        model.booster_.save_model(str(root / "ranker.txt"))
        restored = lgb.Booster(model_file=str(root / "ranker.txt"))
        require(np.allclose(pred, restored.predict(features[16:].reshape(-1,6), num_threads=1).reshape(-1,K)))
        checks += 1
        # Real train() stage on tiny fabricated mmap features, including aligned
        # dev-score export/model hash. Patch ONLY the test's run-state resolver.
        staged = root / "staged"
        staged.mkdir()
        fx = np.zeros((16,K,WIDTH),np.float32); fx[:,:,:6] = features[:16]
        vx = np.zeros((8,K,WIDTH),np.float32); vx[:,:,:6] = features[16:]
        for name,value in (("features_fit.npy",fx),("features_dev.npy",vx),
                           ("candidates_fit.npy",candidates[:16]),("candidates_dev.npy",candidates[16:])):
            save_array(staged/name,value)
        save_npz(staged/"alignment.npz",fit_labels=labels[:16],dev_labels=labels[16:],
                 dev_query_ids=np.array([f"q{i}" for i in range(8)]))
        artifacts={name:digest(staged/name) for name in ("features_fit.npy","features_dev.npy",
            "candidates_fit.npy","candidates_dev.npy","alignment.npz")}
        atomic_json(staged/"prepare.json",{"fingerprint":"synthetic","artifacts":artifacts})
        global run_state
        original = run_state
        run_state = lambda *a,**k:(None,{"fingerprint":"synthetic","data":{},"code":{}},None)
        try:
            train(argparse.Namespace(run_dir=staged,chunk_size=2,memory_gb=9.))
        finally:
            run_state = original
        with np.load(staged/"dev_scores.npz",allow_pickle=False) as exported:
            require(exported["pool"].shape == exported["scores"].shape == (8,K)
                    and exported["query_ids"].tolist() == [f"q{i}" for i in range(8)]
                    and str(exported["model_sha256"]) == digest(staged/"ranker.txt"))
        checks += 1
    emit(self_test_passed=1, checks=checks)


class NumericParser(argparse.ArgumentParser):
    def error(self, message):
        raise RebuildError(2)


def parser_for():
    p = NumericParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    def paths(x, suppress=False):
        default = lambda v: argparse.SUPPRESS if suppress else v
        x.add_argument("--data-dir", type=Path, default=default(Path(os.environ.get("PROJECT_DATA",
            ROOT.parent / "project_release" / "project_release"))))
        x.add_argument("--words-run", type=Path, default=default(None))
        x.add_argument("--run-dir", type=Path, default=default(ROOT / "gpu_runs" / "ltr_rebuild_seed42"))
        x.add_argument("--memory-gb", type=float, default=default(9.))
        x.add_argument("--category-features", type=int, default=default(50000))
        x.add_argument("--chunk-size", type=int, default=default(32))
    paths(p)
    sub = p.add_subparsers(dest="command", required=True, parser_class=NumericParser)
    for name, func in (("prepare",prepare),("train",train),("predict",predict),("selftest",selftest),("self-test",selftest)):
        x = sub.add_parser(name)
        paths(x, True)
        x.set_defaults(func=func)
        if name == "prepare": x.add_argument("--resume", action="store_true")
    return p


def main(argv=None):
    try:
        args = parser_for().parse_args(argv)
        args.run_dir = args.run_dir.expanduser().resolve()
        args.data_dir = args.data_dir.expanduser().resolve()
        require(0 < args.memory_gb <= 12 and math.isfinite(args.memory_gb)
                and 0 < args.category_features <= 50000 and 0 < args.chunk_size <= 128, 2)
        if args.words_run is not None: args.words_run = args.words_run.expanduser().resolve()
        if args.command not in ("selftest", "self-test"):
            require(args.words_run is not None, 2)
            blocked = [args.data_dir, args.words_run] + [ROOT / n for n in ("cache","output","models",".git")]
            require(not any(args.run_dir == a or a in args.run_dir.parents for a in blocked)
                    and args.run_dir not in args.words_run.parents, 2)
        args.func(args)
        return 0
    except RebuildError as error:
        emit(error_code=error.code)
        return error.code
    except KeyboardInterrupt:
        emit(interrupted=1)
        return 130
    except Exception:
        emit(error_code=1)
        return 1


if __name__ == "__main__":
    sys.exit(main())
