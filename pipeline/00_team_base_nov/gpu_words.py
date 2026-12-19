"""Isolated CPU wrapper for the existing next_words.py recipe; no score claimed.

    python gpu_words.py self-test
    python gpu_words.py --data-dir DATA --run-dir NEW_RUN fit --epochs 3
    python gpu_words.py --data-dir DATA --run-dir NEW_RUN predict

Default pool archive: output/pretrained_ce_v1_backup/initial_replay.tar.gz,
member runs/pretrained_ce_v1/prepared/fit.npz. Reads this member and its sibling
prepared.json directly, never extracts the archive tree. Verifies prepared
fingerprint, dataset hashes, split hash, member hash, labels and query order
against common's seed42 split. Old archived source hashes are retained as
provenance, not required to match today's source (the pool is a fixed input).

Exactly reuses next_words.Encoder, initial_vectors(...,512,...), train_model,
reviewaware.transform, learned_words.encode/retrieve and gpu_expand.build_sparse.
No new architecture, external dataset, pretrained model or network request.
The old functions run with private common/cache/output globals inside NEW_RUN;
no old cache is read, written or reused. Old informational prints are suppressed;
this wrapper emits numeric JSON only, never review text, vocabulary or IDs.

Fresh singleton-preserving catalog unigrams and domain-IDF use all provided
train+test review text UNLABELLED, exactly as gpu_expand.build_sparse. Only fit
labels enter paired SVD or supervised optimization. Dev queries are used solely
for full-50k Recall@10 selection. Audit queries are not encoded/evaluated; audit
reviews enter only the unsupervised domain-IDF pass. Catalog metadata is public
within the provided data. Exclude dev/audit positive products from negatives.
The full train pool has valid rows ONLY at common fit indices; all others are -1.
Fit review-count rows similarly occupy positions i*5...i*5+4 only. The old
random-review augmentation, four hard negatives, symmetric loss and title loss
are unchanged. --pool-size 100 takes the FIRST 100 archived candidates BEFORE
excluding own gold/held-out products; ranks 101+ never refill the negative pool.
Rows are trimmed to the smallest available eligible width, never duplicate-padded.

Default 3 epochs, dropout .25, fixed seed42, CPU 4 threads. Epoch zero can win;
ties retain earlier weights. Selection is atomically frozen BEFORE predict can
encode test queries. No fit-query vectors/features are exported for a metaranker.
This model is fit-only, NOT cross-fitted: use only dev/test posthoc retrieval.

Outputs: best.pt; products.npy [50000,512]; dev_vectors.npy; dev_retrieval.npz;
selection.json; alignment.npz; fit_manifest.json; private cache/ (fresh index,
SVD initialization, verified fit pool). predict adds test_vectors.npy and
test_retrieval.npz plus prediction_manifest.json. Retrieval contains idx/score
[queries,200], query_ids, model_sha256, data_hashes_json and catalog_order_sha256.
idx are catalog POSITION indices; alignment.npz includes catalog_item_ids and
dev_indices/query IDs for explicit mapping. All input/code/model/artifact hashes
are verified before predict. No CSV is produced by this independent retriever.

Memory: singleton vocabulary x 512 floats plus two dense SparseAdam moment arrays
can be large. --memory-gb 12 preflights a conservative 5x word-table + 3GiB working
estimate, never allocates category x vocabulary weights; this is not an OS RSS
limit. 16GiB RAM is the intended budget. SVD/CPU training can take substantial
time. No resume: an interrupted fit needs a new run directory (best weights from
completed evaluations survive). Test prediction is a separate command.

No training job is started on import. self-test uses only tiny fabricated data,
dim=8, real reused SVD/encoder/trainer/retriever and a synthetic archive.
Errors: 1 unexpected/dependency, 2 CLI, 3 missing/schema, 4 overwrite refused,
6 nonfinite, 7 hash/alignment mismatch, 9 estimated memory budget exceeded.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import importlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import sys
import tarfile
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
import scipy
import sklearn
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
SEED = 42
VERSION = 1
DIMENSION = 512
DATA_NAMES = ("catalog.json", "train_gold.json", "test_queries.json")
SOURCES = (Path(__file__).name, "next_words.py", "learned_words.py", "reviewaware.py",
           "lexical.py", "common.py", "gpu_expand.py", "gpu_experiment.py", "gpu_crossencoder.py")
LOG_STREAM = sys.stdout


class WordsError(Exception):
    def __init__(self, code):
        self.code = code


def require(condition, code=3):
    if not condition:
        raise WordsError(code)


def emit(**values):
    require(all(isinstance(v, (int, float)) and math.isfinite(v) for v in values.values()), 6)
    LOG_STREAM.write(json.dumps(values, sort_keys=True) + "\n")
    LOG_STREAM.flush()


class NullWriter:
    def write(self, value):
        return len(value)

    def flush(self):
        pass


def quiet():
    return contextlib.redirect_stdout(NullWriter())


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def save_array(path, value):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        np.save(handle, value, allow_pickle=False)
    os.replace(temporary, path)


def save_arrays(path, **values):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        np.savez(handle, **values)
    os.replace(temporary, path)


def save_model(path, value):
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def code_hashes():
    return {name: digest(ROOT / name) for name in SOURCES}


def data_hashes(data_dir):
    return {name: digest(data_dir / name) for name in DATA_NAMES}


def recipe(run_dir, data_dir):
    """Load unmodified legacy functions against a private common module."""
    os.environ["PROJECT_DATA"] = str(data_dir)
    common = types.ModuleType("common")
    common.__file__ = str(run_dir / "common.py")
    exec(compile((ROOT / "common.py").read_text(encoding="utf-8"), str(ROOT / "common.py"), "exec"),
         common.__dict__)
    require(common.SEED == SEED)
    names = ("common", "lexical", "reviewaware", "learned_words", "next_words")
    previous = {name: sys.modules.get(name) for name in names}
    modules = {"common": common}
    try:
        sys.modules["common"] = common
        for name in names[1:]:
            spec = importlib.util.spec_from_file_location(name, ROOT / (name + ".py"))
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
            modules[name] = module
        # gpu_expand has no cache writes at import and build_sparse uses no global
        # cache paths. Its other command functions are never invoked here.
        expand = importlib.import_module("gpu_expand")
    finally:
        for name, value in previous.items():
            if value is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value
    return common, modules["next_words"], modules["learned_words"], modules["reviewaware"], expand


def scatter_rows(values, indices, total):
    require(len(indices) == values.shape[0] and len(np.unique(indices)) == len(indices), 7)
    coo = values.tocoo()
    return sparse.csr_matrix((coo.data, (np.asarray(indices)[coo.row], coo.col)),
                             shape=(total, values.shape[1]), dtype=np.float32)


def load_fit_pool(archive_path, member_name, run_dir, hashes, train, gold, splits, pool_size, catalog_size=50000):
    fit, dev, audit = splits
    base = PurePosixPath(member_name).parent.parent
    require(not PurePosixPath(member_name).is_absolute() and ".." not in PurePosixPath(member_name).parts, 2)
    copied = run_dir / "cache" / "verified_archive_fit.npz"
    with tarfile.open(archive_path, "r:*") as archive:
        prepared_member = archive.getmember(str(base / "prepared.json"))
        require(prepared_member.isfile() and prepared_member.size < 16 * 1024 * 1024)
        handle = archive.extractfile(prepared_member)
        require(handle is not None)
        with handle:
            prepared = json.load(handle)
        fp = prepared.pop("fingerprint")
        require(signature(prepared) == fp, 7)
        require(prepared["source_hashes"] == hashes
                and prepared["split_hash"] == signature([np.asarray(p).tolist() for p in splits]), 7)
        fit_member = archive.getmember(member_name)
        require(fit_member.isfile() and fit_member.size < 2 * 1024 ** 3)
        handle = archive.extractfile(fit_member)
        require(handle is not None)
        h = hashlib.sha256()
        with handle, copied.open("wb") as target:
            for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
                h.update(block)
                target.write(block)
    require(h.hexdigest() == prepared["artifacts"]["prepared/fit.npz"], 7)
    with np.load(copied, allow_pickle=False) as values:
        candidates, labels = values["candidates"], values["labels"]
        require(labels.shape == (len(fit),) and np.array_equal(labels, gold[fit]), 7)
        require(candidates.ndim == 2 and len(candidates) == len(fit)
                and np.issubdtype(candidates.dtype, np.integer), 7)
        local_ids = [str(train[int(i)]["query_id"]) for i in fit]
        if "query_ids" in values:
            require(values["query_ids"].astype(str).tolist() == local_ids, 7)
        else:
            require(prepared["order_sha256"]["fit"] == signature([train[int(i)]["query_id"] for i in fit]), 7)
        require(candidates.size > 0 and candidates.min() >= 0 and candidates.max() < catalog_size, 7)
        candidates = candidates.astype(np.int32)
    # Check catalog positions using the catalog count, recorded in the source
    # order, at the caller too. Remove held-out products from training negatives.
    forbidden = np.unique(gold[np.concatenate((dev, audit))])
    rows = []
    for row, positive in zip(candidates[:, :pool_size], gold[fit]):
        valid = row[(row != positive) & ~np.isin(row, forbidden)]
        valid = np.array(list(dict.fromkeys(valid.tolist())), dtype=np.int32)[:pool_size]
        rows.append(valid)
    width = min(len(row) for row in rows)
    require(width >= 4, 3)
    pool = np.full((len(train), width), -1, dtype=np.int32)
    pool[fit] = np.stack([row[:width] for row in rows])
    require((pool[dev] == -1).all() and (pool[audit] == -1).all(), 7)
    return pool, {"archive_sha256": digest(archive_path), "member": member_name,
                  "member_sha256": h.hexdigest(), "prepared_fingerprint": fp,
                  "source_code_hashes": prepared.get("code_hashes", {}), "pool_width": width}


def retrieval_scores(documents, queries, indices):
    output = np.empty(indices.shape, dtype=np.float32)
    for start in range(0, len(queries), 16):
        selected = indices[start:start + 16]
        output[start:start + len(selected)] = np.einsum("bd,bkd->bk", queries[start:start + len(selected)],
                                                       documents[selected])
    require(np.isfinite(output).all(), 6)
    return output


def save_retrieval(path, docs, queries, indices, query_ids, model_sha, hashes, catalog_order):
    require(indices.shape == (len(query_ids), 200) and len(docs) >= 200, 7)
    require(indices.min() >= 0 and indices.max() < len(docs), 7)
    require(all(len(np.unique(row)) == 200 for row in indices), 7)
    scores = retrieval_scores(docs, queries, indices)
    require(np.all(scores[:, :-1] >= scores[:, 1:] - 2e-5), 6)
    save_arrays(path, idx=indices.astype(np.int32), score=scores, query_ids=np.asarray(query_ids, dtype=str),
                model_sha256=np.array(model_sha), data_hashes_json=np.array(json.dumps(hashes, sort_keys=True)),
                catalog_order_sha256=np.array(catalog_order))


def fit(args):
    require(args.epochs >= 0 and args.pool_size >= 4 and args.memory_gb > 0, 2)
    require(not args.run_dir.exists() or not any(args.run_dir.iterdir()), 4)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    common, words, learned, view, expand = recipe(args.run_dir, args.data_dir)
    common.seed_all()
    torch.set_num_threads(4)
    hashes = data_hashes(args.data_dir)
    frozen_code = code_hashes()
    catalog, train, test = common.load_data()
    splits = common.split_indices(train)
    fit_indices, dev, audit = splits
    require(len(fit_indices) == 16000 and len(dev) == len(audit) == 2000)
    products = [{train[int(i)]["item_id"] for i in part} for part in splits]
    require(not (products[0] & products[1] or products[0] & products[2] or products[1] & products[2]), 7)
    gold = common.gold_indices(catalog, train)
    pool, pool_receipt = load_fit_pool(args.pool_archive, args.pool_member, args.run_dir,
                                     hashes, train, gold, splits, args.pool_size, len(catalog))
    require(pool[fit_indices].max() < len(catalog), 7)
    save_array(args.run_dir / "cache" / "training_pool.npy", pool)
    atomic_json(args.run_dir / "environment.json", {"torch": torch.__version__, "numpy": np.__version__,
        "scipy": scipy.__version__, "sklearn": sklearn.__version__, "threads": 4, "device": "cpu", "seed": SEED})
    emit(stage=1, fit_queries=len(fit_indices), dev_queries=len(dev), catalog=len(catalog), pool_width=pool.shape[1])
    with threadpool_limits(limits=4):
        vectorizer, idf, documents = expand.build_sparse(
            [common.product_text(row) for row in catalog],
            [str(row.get("title", "")) + " " + str(row.get("store", "")) for row in catalog],
            [common.query_text(row) for row in train + test])
        width = len(vectorizer.vocabulary_)
        estimated = 5 * width * DIMENSION * 4 + 3 * 1024 ** 3
        require(width > DIMENSION and estimated <= args.memory_gb * 1024 ** 3, 9)
        emit(stage=2, vocabulary=width, dimension=DIMENSION, estimated_working_bytes=estimated)
        joblib.dump({"vectorizer": vectorizer, "idf": idf, "documents": documents},
                    args.run_dir / "cache" / "index.joblib", compress=0)
        used = np.concatenate((fit_indices, dev))
        q = scatter_rows(view.transform(vectorizer.transform([common.query_text(train[int(i)]) for i in used]), idf),
                         used, len(train))
        review_rows = (fit_indices[:, None] * 5 + np.arange(5)).ravel()
        counts = vectorizer.transform([review["text"] for i in fit_indices for review in train[int(i)]["reviews"]])
        reviews = scatter_rows(counts, review_rows, len(train) * 5)
        titles = view.transform(vectorizer.transform([str(row.get("title", "")) + " "
                                                     + str(row.get("store", "")) for row in catalog]), idf)
        del counts
        with quiet():
            initial = words.initial_vectors(documents, q, gold, fit_indices, DIMENSION,
                                            args.run_dir / "cache" / "initial.npy")
        model = words.Encoder(initial)
        del initial
        best, best_epoch, history = -1., -1, []
        catalog_order = signature([row["item_id"] for row in catalog])
        dev_ids = [str(train[int(i)]["query_id"]) for i in dev]
        started = time.monotonic()

        def callback(current, epoch, loss):
            nonlocal best, best_epoch
            de = learned.encode(current, documents, "doc")
            qe = learned.encode(current, q[dev], "query")
            require(np.isfinite(de).all() and np.isfinite(qe).all(), 6)
            idx = learned.retrieve(de, qe)
            score = common.recall(idx, gold[dev], 10)
            record = {"epoch": epoch, "recall_at_10": score, "recall_at_200": common.recall(idx, gold[dev], 200),
                      "loss": float(loss) if loss is not None else 0., "loss_present": int(loss is not None)}
            history.append(record)
            if score > best:
                best, best_epoch = score, epoch
                save_model(args.run_dir / "best.pt", {"state_dict": current.state_dict(), "dimension": DIMENSION,
                    "vocabulary": width, "epoch": epoch, "seed": SEED, "fit_indices": fit_indices,
                    "code_hashes": frozen_code, "data_hashes": hashes})
                model_sha = digest(args.run_dir / "best.pt")
                save_array(args.run_dir / "products.npy", de)
                save_array(args.run_dir / "dev_vectors.npy", qe)
                save_retrieval(args.run_dir / "dev_retrieval.npz", de, qe, idx, dev_ids, model_sha, hashes, catalog_order)
            atomic_json(args.run_dir / "history.json", history)
            emit(**record, best_recall_at_10=best, elapsed_s=time.monotonic() - started)
            return False  # exactly the requested number of epochs; selection remains dev-only

        with quiet():
            words.train_model(model, q, reviews, documents, titles, gold, fit_indices, pool, idf, args.epochs, callback)
    require(data_hashes(args.data_dir) == hashes and code_hashes() == frozen_code, 7)
    save_arrays(args.run_dir / "alignment.npz", dev_indices=dev.astype(np.int64), dev_query_ids=np.asarray(dev_ids),
                catalog_item_ids=np.asarray([str(row["item_id"]) for row in catalog]))
    atomic_json(args.run_dir / "selection.json", {"version": VERSION, "seed": SEED, "dimension": DIMENSION,
        "epochs": args.epochs, "best_epoch": best_epoch, "dev_recall_at_10": best,
        "model_sha256": digest(args.run_dir / "best.pt"), "fit_queries": len(fit_indices), "fit_only": True,
        "audit_evaluated": False, "code_hashes": frozen_code, "source_hashes": hashes,
        "split_hash": signature([p.tolist() for p in splits]), "catalog_order_sha256": catalog_order,
        "dev_order_sha256": signature(dev_ids), "pool": pool_receipt})
    artifacts = {str(path.relative_to(args.run_dir)).replace("\\", "/"): digest(path)
                 for path in sorted(args.run_dir.rglob("*")) if path.is_file()}
    manifest = {"version": VERSION, "code_hashes": frozen_code, "source_hashes": hashes, "artifacts": artifacts}
    manifest["fingerprint"] = signature(manifest)
    atomic_json(args.run_dir / "fit_manifest.json", manifest)
    emit(fit_complete=1, best_epoch=best_epoch, dev_recall_at_10=best)


def load_run(args):
    manifest = read_json(args.run_dir / "fit_manifest.json")
    fingerprint = manifest.pop("fingerprint")
    require(signature(manifest) == fingerprint and manifest["version"] == VERSION, 7)
    require(manifest["code_hashes"] == code_hashes() and manifest["source_hashes"] == data_hashes(args.data_dir), 7)
    for name, sha in manifest["artifacts"].items():
        path = (args.run_dir / name).resolve()
        require(path.is_relative_to(args.run_dir) and digest(path) == sha, 7)
    selected = read_json(args.run_dir / "selection.json")
    require(digest(args.run_dir / "best.pt") == selected["model_sha256"], 7)
    return manifest, selected


def predict(args):
    require(not (args.run_dir / "prediction_manifest.json").exists(), 4)
    manifest, selected = load_run(args)
    common, words, learned, view, _ = recipe(args.run_dir, args.data_dir)
    common.seed_all()
    torch.set_num_threads(4)
    test = read_json(args.data_dir / "test_queries.json")
    require(len(test) == 19858 and all(len(row["reviews"]) == 5 for row in test))
    checkpoint = torch.load(args.run_dir / "best.pt", map_location="cpu", weights_only=False)
    require(checkpoint["code_hashes"] == manifest["code_hashes"]
            and checkpoint["data_hashes"] == manifest["source_hashes"], 7)
    model = words.Encoder(np.zeros((checkpoint["vocabulary"], checkpoint["dimension"]), dtype=np.float32))
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    del checkpoint
    index = joblib.load(args.run_dir / "cache" / "index.joblib")
    docs = np.load(args.run_dir / "products.npy", mmap_mode="r", allow_pickle=False)
    require(docs.shape == (50000, DIMENSION), 7)
    with threadpool_limits(limits=4):
        q = view.transform(index["vectorizer"].transform([common.query_text(row) for row in test]), index["idf"])
        qe = learned.encode(model, q, "query")
        require(np.isfinite(qe).all(), 6)
        idx = learned.retrieve(docs, qe)
        save_array(args.run_dir / "test_vectors.npy", qe)
        save_retrieval(args.run_dir / "test_retrieval.npz", docs, qe, idx,
                       [str(row["query_id"]) for row in test], selected["model_sha256"],
                       manifest["source_hashes"], selected["catalog_order_sha256"])
    atomic_json(args.run_dir / "prediction_manifest.json", {"version": VERSION,
        "model_sha256": selected["model_sha256"], "code_hashes": code_hashes(),
        "source_hashes": manifest["source_hashes"], "test_queries": len(test), "catalog_products": len(docs),
        "test_order_sha256": signature([str(row["query_id"]) for row in test]),
        "test_vectors_sha256": digest(args.run_dir / "test_vectors.npy"),
        "test_retrieval_sha256": digest(args.run_dir / "test_retrieval.npz")})
    emit(prediction_complete=1, test_queries=len(test), catalog_products=len(docs), top_k=200)


def self_test(args):
    checks = 0
    with tempfile.TemporaryDirectory(prefix="words_synthetic_") as temporary:
        root = Path(temporary)
        run = root / "run"
        run.mkdir()
        common, words, learned, view, expand = recipe(run, root / "unused_data")
        common.seed_all()
        catalog = [{"item_id": i, "title": ("red feline " if i % 2 == 0 else "blue canine ") + f"sku{i:03d}"}
                   for i in range(256)]
        train = [{"query_id": i, "item_id": i, "reviews": [{"text": catalog[i]["title"]} for _ in range(5)]}
                 for i in range(8)]
        splits = (np.array([2, 0, 3, 1]), np.array([4, 5]), np.array([6, 7]))
        fit_ids, dev, audit = splits
        gold = np.arange(8, dtype=np.int32)
        candidates = np.tile(np.arange(128), (4, 1)).astype(np.int32)
        member = "runs/pretrained_ce_v1/prepared/fit.npz"
        payload = io.BytesIO()
        np.savez(payload, candidates=candidates, labels=gold[fit_ids], query_ids=np.asarray([str(i) for i in fit_ids]))
        body = payload.getvalue()
        hashes = {name: "synthetic" for name in DATA_NAMES}
        prepared = {"source_hashes": hashes, "split_hash": signature([p.tolist() for p in splits]),
                    "artifacts": {"prepared/fit.npz": hashlib.sha256(body).hexdigest()}, "code_hashes": {}}
        prepared["fingerprint"] = signature(prepared)
        archive = root / "input.tar.gz"
        with tarfile.open(archive, "w:gz") as handle:
            for name, data in ((member, body), ("runs/pretrained_ce_v1/prepared.json", json.dumps(prepared).encode())):
                entry = tarfile.TarInfo(name)
                entry.size = len(data)
                handle.addfile(entry, io.BytesIO(data))
        pool, receipt = load_fit_pool(archive, member, run, hashes, train, gold, splits, 12, len(catalog))
        require((pool[dev] == -1).all() and (pool[audit] == -1).all()
                and not np.isin(pool[fit_ids], gold[np.r_[dev, audit]]).any())
        require(np.all(pool[fit_ids] != gold[fit_ids, None]) and receipt["pool_width"] == 7
                and pool[fit_ids].max() < 12)
        checks += 1
        try:
            load_fit_pool(archive, member, run, hashes, train, gold,
                          (fit_ids[::-1], dev, audit), 12)
        except WordsError as error:
            require(error.code == 7)
        else:
            raise WordsError(7)
        checks += 1
        vectorizer, idf, d = expand.build_sparse([row["title"] for row in catalog],
                                               [row["title"] for row in catalog],
                                               [common.query_text(row) for row in train])
        used = np.r_[fit_ids, dev]
        q = scatter_rows(view.transform(vectorizer.transform([common.query_text(train[i]) for i in used]), idf), used, 8)
        rr = (fit_ids[:, None] * 5 + np.arange(5)).ravel()
        reviews = scatter_rows(vectorizer.transform([r["text"] for i in fit_ids for r in train[i]["reviews"]]), rr, 40)
        require(q[audit].nnz == 0 and reviews[(np.r_[dev, audit][:, None] * 5 + np.arange(5)).ravel()].nnz == 0)
        checks += 1
        title = view.transform(vectorizer.transform([row["title"] for row in catalog]), idf)
        with threadpool_limits(limits=4), quiet():
            initial = words.initial_vectors(d, q, gold, fit_ids, 8, run / "cache" / "initial.npy")
            model = words.Encoder(initial)
            before = model.qhead.weight.detach().clone()
            seen = []

            def callback(current, epoch, loss):
                docs, query = learned.encode(current, d, "doc"), learned.encode(current, q[dev], "query")
                idx = learned.retrieve(docs, query)
                require(idx.shape == (2, 200) and np.isfinite(retrieval_scores(docs, query, idx)).all())
                seen.append(epoch)
                save_retrieval(run / "dev_retrieval.npz", docs, query, idx, ["4", "5"], "synthetic", hashes, "order")
                return False

            words.train_model(model, q, reviews, d, title, gold, fit_ids, pool, idf, 1, callback)
        require(seen == [0, 1] and not torch.equal(before, model.qhead.weight))
        checks += 1
        with np.load(run / "dev_retrieval.npz", allow_pickle=False) as saved:
            require(saved["query_ids"].tolist() == ["4", "5"] and saved["idx"].shape == saved["score"].shape == (2, 200))
        checks += 1
        save_model(run / "best.pt", {"state_dict": model.state_dict()})
        loaded = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
        restored = words.Encoder(np.zeros((len(initial), 8), dtype=np.float32))
        restored.load_state_dict(loaded["state_dict"])
        require(np.array_equal(learned.encode(model, q[dev], "query"), learned.encode(restored, q[dev], "query")))
        checks += 1
    emit(self_test_passed=1, checks=checks)


class NumericParser(argparse.ArgumentParser):
    def error(self, message):
        raise WordsError(2)


def parser_for():
    parser = NumericParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    def paths(p, suppress=False):
        default = lambda value: argparse.SUPPRESS if suppress else value
        p.add_argument("--data-dir", type=Path, default=default(Path(os.environ.get(
            "PROJECT_DATA", ROOT.parent / "project_release" / "project_release"))))
        p.add_argument("--run-dir", type=Path, default=default(ROOT / "gpu_runs" / "words_seed42"))

    paths(parser)
    sub = parser.add_subparsers(dest="command", required=True, parser_class=NumericParser)
    p = sub.add_parser("fit", help="isolated CPU old recipe; fit-only supervision and dev selection")
    paths(p, True)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--pool-size", type=int, default=100)
    p.add_argument("--memory-gb", type=float, default=12.)
    p.add_argument("--pool-archive", type=Path, default=ROOT / "output" / "pretrained_ce_v1_backup" / "initial_replay.tar.gz")
    p.add_argument("--pool-member", default="runs/pretrained_ce_v1/prepared/fit.npz")
    p.set_defaults(func=fit)
    p = sub.add_parser("predict", help="frozen selected model: test vectors and full-50k top200")
    paths(p, True)
    p.set_defaults(func=predict)
    p = sub.add_parser("self-test", help="synthetic archive, old SVD/trainer/encoder/retriever; no data reads")
    paths(p, True)
    p.set_defaults(func=self_test)
    return parser


def main(argv=None):
    try:
        args = parser_for().parse_args(argv)
        args.data_dir = args.data_dir.expanduser().resolve()
        args.run_dir = args.run_dir.expanduser().resolve()
        blocked = [args.data_dir] + [ROOT / name for name in ("cache", "output", "models", ".git")]
        require(not any(args.run_dir == path or path in args.run_dir.parents for path in blocked), 2)
        if hasattr(args, "pool_archive"):
            args.pool_archive = args.pool_archive.expanduser().resolve()
            require(not args.pool_archive.is_relative_to(args.run_dir), 2)
        args.func(args)
        return 0
    except WordsError as error:
        emit(error_code=error.code)
        return error.code
    except KeyboardInterrupt:
        emit(interrupted=1)
        return 130
    except Exception:
        emit(error_code=1)  # never print loader/vectorizer errors containing source text
        return 1


if __name__ == "__main__":
    sys.exit(main())
