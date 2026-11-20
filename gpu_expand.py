"""Expand the cross-encoder candidate pool with singleton-preserving sparse retrieval.

No score is claimed. CLI (path flags may precede or follow the subcommand)::

    python gpu_expand.py self-test
    python gpu_expand.py --data-dir D --sparse-run S prepare-sparse            # CPU, local
    python gpu_expand.py --data-dir D --retrieval-run R --ce-run X --sparse-run S --run-dir E rerank-dev
    python gpu_expand.py --data-dir D --retrieval-run R --ce-run X --sparse-run S --run-dir E rerank-test

prepare-sparse (no GPU, no model): catalog-fitted unigram CountVectorizer, min_df=1
(singleton terms kept), max_df=.7, English stop words, as in rare.py. Domain-aware
IDF = 1 - log(max(catalog DF ratio, review DF ratio)), with review DF counted over
the provided train+test reviews (unlabelled). Documents = log-tf x IDF of
(metadata + 2 x title/store), L2-normalised. Two query variants: "rare" (log-tf of
the concatenated reviews) and "presence" (each term counted at most once per
review, then summed over the five reviews, as in consensus.py). Dev and test
each retrieve the top --k (400) over all 50,000 products. Labels are never used
for retrieval; dev labels only compute the reported recall afterwards.

rerank-dev / rerank-test (GPU): read-only use of the finished cross-encoder run
X (verified by gpu_crossencoder.load_prepared/selected, including code hashes)
and its first-stage run R. The original X candidates (100) are kept first and in
their original order. Sparse candidates (RRF of both variants, offset 30, ties go
to the lower catalog index) that are not already present fill the pool up to
--total (400); a short row is padded with -1, and pads are never scored or
returned. The selected CE checkpoint scores every real pair with
gpu_crossencoder.score_candidates (<= --eval-batch-size pairs per forward call),
in resumable --score-chunk query chunks. Final ranking = w_ce/(31+CE rank) +
w_sparse/(31+sparse rank), grid w in {0, .25, .5, 1} (not both 0), ties keep
pool position. rerank-dev reports first-stage R@10, original-pool CE R@10,
original and expanded candidate recall, and every grid R@10, then freezes the
best dev R@10 recipe (ties keep the earlier grid entry) in E/recipe.json.
Dev has been used for selection, so its numbers are selection-biased. There is
no audit path. rerank-test does NOT need a CE predict/CSV: it
rebuilds the original 100 test candidates label-free with the same frozen
first-stage checkpoint and gpu_crossencoder.build_candidates / ce_query_tokens
used for dev, saves them to E/test_candidates.npz only (X is never written; reused
only when its key matches), expands, scores, applies the frozen dev recipe
unchanged and writes E/predictions.csv (no overwrite). Scores and candidate ids
are saved to E/dev_expanded.npz and E/test_expanded.npz for later blending.

Limits: scoring cost is about total/100 times the CE predict cost (most for
test). Chunks are reused only if the pool, checkpoint and precision match.
Editing this file, gpu_crossencoder.py, gpu_experiment.py or common.py after
prepare-sparse / rerank-dev invalidates S / E (code 7): use new directories.
Stdout is numeric JSON only. Error codes match gpu_experiment.py (1 unexpected,
2 CLI/config, 3 missing/mismatched input, 4 overwrite refused, 5 no CUDA,
6 nonfinite, 7 run/code mismatch).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

import gpu_experiment as ge
import gpu_crossencoder as ce
from gpu_experiment import atomic_json, digest, emit, read_json, require, save_arrays, signature

VERSION = 1
OFFSET = 30
VARIANTS = ("rare", "presence")
WEIGHTS = (0., .25, .5, 1.)
ROOT = Path(__file__).resolve().parent


def code_hashes():
    return {name: digest(ROOT / name) for name in
            (Path(__file__).name, "gpu_crossencoder.py", "gpu_experiment.py", "common.py")}


def data_hashes(args):
    return {**ge.source_hashes(args), "test_queries.json": digest(args.data_dir / "test_queries.json")}


# ---------------------------------------------------------------- sparse retrieval
def logtf_idf(counts, idf):
    from sklearn.preprocessing import normalize
    result = counts.astype(np.float32).tocsr(copy=True)
    result.data = 1 + np.log(result.data)
    result.data *= idf[result.indices]
    return normalize(result, norm="l2").tocsr()


def build_sparse(doc_texts, title_texts, review_texts):
    """rare.py index: singleton-preserving unigrams, domain-aware IDF, title x2."""
    from sklearn.feature_extraction.text import CountVectorizer
    vectorizer = CountVectorizer(lowercase=True, strip_accents="unicode", stop_words="english",
                                 token_pattern=r"(?u)\b[a-zA-Z0-9][a-zA-Z0-9]+\b", ngram_range=(1, 1),
                                 min_df=1, max_df=.7, dtype=np.float32)
    docs = vectorizer.fit_transform(doc_texts)
    doc_freq = np.asarray((docs > 0).sum(0)).ravel()
    review_freq = np.zeros(docs.shape[1], np.float64)
    for start in range(0, len(review_texts), 256):
        review_freq += np.asarray((vectorizer.transform(review_texts[start:start + 256]) > 0).sum(0)).ravel()
    freq = np.maximum((doc_freq + 1) / (len(doc_texts) + 1), (review_freq + 1) / (len(review_texts) + 1))
    idf = (1 - np.log(freq)).astype(np.float32)
    return vectorizer, idf, logtf_idf(docs + 2 * vectorizer.transform(title_texts), idf)


def sparse_queries(vectorizer, idf, review_lists, variant):
    from scipy import sparse
    if variant == "rare":
        return logtf_idf(vectorizer.transform([" ".join(r) for r in review_lists]), idf)
    require(all(len(r) == 5 for r in review_lists))
    raw = vectorizer.transform([text for reviews in review_lists for text in reviews])
    raw.data[:] = 1  # presence: at most one count per review
    n = len(review_lists)
    reducer = sparse.csr_matrix((np.ones(5 * n, np.float32), (np.repeat(np.arange(n), 5), np.arange(5 * n))),
                                shape=(n, 5 * n))
    return logtf_idf(reducer @ raw, idf)


def topk(scores, k):
    idx = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    values = np.take_along_axis(scores, idx, 1)
    order = np.argsort(-values, axis=1, kind="stable")
    return np.take_along_axis(idx, order, 1), np.take_along_axis(values, order, 1)


def sparse_retrieve(vectorizer, idf, doc_t, review_lists, variant, k, tag):
    n = len(review_lists)
    ids, values = np.empty((n, k), np.int32), np.empty((n, k), np.float32)
    for start in range(0, n, 64):
        q = sparse_queries(vectorizer, idf, review_lists[start:start + 64], variant)
        ids[start:start + q.shape[0]], values[start:start + q.shape[0]] = topk((q @ doc_t).toarray(), k)
        if (start // 64) % 64 == 0:
            emit(sparse_variant=VARIANTS.index(variant), split=tag, done=start + q.shape[0], total=n)
    require(np.isfinite(values).all(), 6)
    return ids, values


def prepare_sparse(args):
    require(10 <= args.k <= 50000, 2)
    sparse_dir = args.sparse_run / "sparse"
    manifest_path = args.sparse_run / "sparse.json"
    require(not manifest_path.exists(), 4)
    namespace = argparse.Namespace(data_dir=args.data_dir, run_dir=args.sparse_run)
    common, catalog, train, test, splits = ge.common_data(namespace, test=True)
    dev_rows = [train[int(i)] for i in splits[1]]
    vectorizer, idf, docs = build_sparse([common.product_text(r) for r in catalog],
                                         [str(r.get("title", "")) + " " + str(r.get("store", "")) for r in catalog],
                                         [common.query_text(r) for r in train + test])
    doc_t = docs.T.tocsr()
    sparse_dir.mkdir(parents=True, exist_ok=True)
    labels = common.gold_indices(catalog, dev_rows)  # metrics only, after retrieval
    metrics = {}
    for variant in VARIANTS:
        for tag, rows in ((1, dev_rows), (2, test)):
            ids, values = sparse_retrieve(vectorizer, idf, doc_t, [[r["text"] for r in row["reviews"]] for row in rows],
                                          variant, args.k, tag)
            save_arrays(sparse_dir / f"{variant}_{'dev' if tag == 1 else 'test'}.npz", idx=ids, score=values)
            if tag == 1:
                for k in (10, 100, args.k):
                    metrics[f"{variant}_dev_recall_at_{k}"] = ce.recall_at(ids, labels, k)
    meta = {"version": VERSION, "k": args.k, "variants": list(VARIANTS), "offset": OFFSET,
            "vocabulary": len(vectorizer.vocabulary_), "singleton_terms": int(np.sum(np.asarray((docs > 0).sum(0)) == 1)),
            "split_hash": signature([s.tolist() for s in splits]), "source_hashes": data_hashes(args),
            "code_hashes": code_hashes(), "dev_count": len(dev_rows), "test_count": len(test),
            "gold_used_in_retrieval": False, "idf_reviews": "provided train+test reviews, unlabelled",
            "metrics": metrics, "artifacts": {p.name: digest(p) for p in sorted(sparse_dir.glob("*.npz"))}}
    meta["fingerprint"] = signature(meta)
    atomic_json(manifest_path, meta)
    emit(sparse_prepared=1, k=args.k, vocabulary=meta["vocabulary"], **metrics)


def load_sparse(args, split_hash):
    meta = read_json(args.sparse_run / "sparse.json")
    fingerprint = meta.pop("fingerprint")
    require(signature(meta) == fingerprint and meta["version"] == VERSION)
    meta["fingerprint"] = fingerprint
    require(meta["code_hashes"] == code_hashes(), 7)
    require(meta["source_hashes"] == data_hashes(args) and meta["split_hash"] == split_hash)
    for name, expected in meta["artifacts"].items():
        require(digest(args.sparse_run / "sparse" / name) == expected)
    return meta


def sparse_lists(args, tag):
    lists = []
    for variant in VARIANTS:
        with np.load(args.sparse_run / "sparse" / f"{variant}_{tag}.npz", allow_pickle=False) as values:
            lists.append(values["idx"])
    return lists


# ---------------------------------------------------------------- expansion and fusion
def sparse_order(row_lists):
    score = {}
    for ranked in row_lists:
        for rank, doc in enumerate(ranked.tolist()):
            score[doc] = score.get(doc, 0.) + 1. / (OFFSET + rank + 1)
    return sorted(score, key=lambda d: (-score[d], d))


def expand(original, lists, total):
    """Keep the original candidates first; fill with unseen sparse RRF candidates. No labels."""
    n, base = original.shape
    require(total >= base, 2)
    pool = np.full((n, total), -1, np.int32)
    sparse_rank = np.full((n, total), -1, np.int32)
    for i in range(n):
        order = sparse_order([lst[i] for lst in lists])
        rank = {d: r for r, d in enumerate(order)}
        row = original[i].tolist()
        seen = set(row)
        for d in order:
            if len(row) == total:
                break
            if d not in seen:
                row.append(d)
                seen.add(d)
        pool[i, :len(row)] = row
        sparse_rank[i, :len(row)] = [rank.get(d, -1) for d in row]
    return pool, sparse_rank


def fuse_final(pool, scores, sparse_rank, w_ce, w_sparse, k=10):
    valid = pool >= 0
    masked = np.where(valid, scores, -np.inf)
    order = np.argsort(-masked, axis=1, kind="stable")
    ce_rank = np.empty_like(order)
    np.put_along_axis(ce_rank, order, np.arange(pool.shape[1])[None, :].repeat(len(pool), 0), 1)
    fused = w_ce / (OFFSET + ce_rank + 1.) + np.where(sparse_rank >= 0, w_sparse / (OFFSET + sparse_rank + 1.), 0.)
    fused[~valid] = -np.inf
    top = np.take_along_axis(pool, np.argsort(-fused, axis=1, kind="stable"), 1)[:, :k]
    require((top >= 0).all(), 3)
    return top


def array_sha(array):
    import hashlib
    return hashlib.sha256(np.ascontiguousarray(array).tobytes() + str(array.shape).encode()).hexdigest()


def score_expanded(model, queries, docs, pool, meta, device, args, directory, provenance):
    """Resumable CE scoring of all real pairs; pads get -inf and are never returned.

    Each --score-chunk block of queries is an atomic npz shard holding its scores,
    row range and the run key (pool/query/document/model/source/code hashes and
    precision). progress.json records contiguous completed rows. Any key mismatch
    refuses reuse (code 4), so a stale shard can never be mixed in.
    """
    directory.mkdir(parents=True, exist_ok=True)
    key = {"pool_sha256": array_sha(pool), "query_sha256": array_sha(queries["q_ids"]) + array_sha(queries["q_len"]),
           "documents_sha256": array_sha(docs["ids"]) + array_sha(docs["len"]), "precision": args.precision,
           "chunk": args.score_chunk, **provenance}
    stamp = signature(key)
    manifest = directory / "manifest.json"
    if manifest.exists():
        require(read_json(manifest) == {**key, "stamp": stamp}, 4)
    else:
        atomic_json(manifest, {**key, "stamp": stamp})
    out = np.empty(pool.shape, np.float32)
    completed = 0
    for start in range(0, len(pool), args.score_chunk):
        end = min(len(pool), start + args.score_chunk)
        path = directory / f"{start:07d}.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as shard:
                require(str(shard["stamp"]) == stamp and shard["rows"].tolist() == [start, end], 4)
                part = shard["scores"]
            require(part.shape == (end - start, pool.shape[1]), 4)
        else:
            q = {"q_ids": queries["q_ids"][start:end], "q_len": queries["q_len"][start:end]}
            part = ce.score_candidates(model, q, docs, np.where(pool[start:end] >= 0, pool[start:end], 0),
                                       meta, device, args)
            save_arrays(path, scores=part, rows=np.array([start, end]), stamp=np.array(stamp))
        out[start:end] = part
        completed = end
        atomic_json(directory / "progress.json", {"completed_rows": completed, "total_rows": len(pool), "stamp": stamp})
        emit(scored_queries=completed, total=len(pool))
    out[pool < 0] = -np.inf
    return out


# ---------------------------------------------------------------- remote commands
def ce_run(args):
    ce_args = argparse.Namespace(data_dir=args.data_dir, retrieval_run=args.retrieval_run, run_dir=args.ce_run)
    meta, first_stage = ce.load_prepared(ce_args)
    checkpoint, selection = ce.selected(ce_args, meta)
    return ce_args, meta, first_stage, checkpoint, selection


def keyed(path, key):
    """True if path exists with a matching key file; refuse (4) on a mismatched key."""
    key_path = path.with_name(path.name + ".json")
    if not path.exists():
        return False
    require(key_path.is_file() and read_json(key_path) == {**key, "sha256": digest(path)}, 4)
    return True


def test_candidates(args, meta, first_stage, device):
    """Original-pool test candidates, rebuilt exactly as CE prepare built dev; never reads labels."""
    rargs, rmeta, rcheckpoint, _ = first_stage
    path = args.run_dir / "test_candidates.npz"
    key = {"ce_fingerprint": meta["fingerprint"], "retrieval_checkpoint_sha256": meta["retrieval_checkpoint_sha256"],
           "source_hashes": data_hashes(args), "code_hashes": code_hashes(), "precision": args.precision}
    common, catalog, _, test, splits = ge.common_data(args, test=True)
    require(signature([s.tolist() for s in splits]) == meta["split_hash"], 7)
    if keyed(path, key):
        with np.load(path, allow_pickle=False) as values:
            return {k: values[k] for k in values.files}, catalog, test
    tokenizer = ge.tokenizer_for(rargs)
    first = rmeta["tokenization"]
    encoder = ge.encoder_for(rargs, device, rcheckpoint)
    demb = ge.encode(encoder, ge.arrays(rargs, "documents"), device, args.encode_batch_size, args.precision)
    qemb = ge.encode(encoder, ge.tokenize_rows(test, tokenizer, first["query_length"], first["truncation"], common),
                     device, args.encode_batch_size, args.precision)
    del encoder
    if device.type == "cuda":
        import torch
        torch.cuda.empty_cache()
    vectorizer, lexical = ce.lexical_index(common, catalog)
    out = ce.build_candidates(common, test, qemb, demb, vectorizer, lexical, meta["config"], device)
    out.update(ce.ce_query_tokens(test, tokenizer, meta["query_length"], meta["config"]["truncation"]))
    save_arrays(path, **out)
    atomic_json(path.with_name(path.name + ".json"), {**key, "sha256": digest(path)})
    emit(test_candidates_built=1, rows=len(test), candidates=meta["config"]["candidates"])
    return out, catalog, test


def provenance(args, meta, selection, sparse_meta):
    return {"checkpoint_sha256": selection["checkpoint_sha256"], "ce_fingerprint": meta["fingerprint"],
            "sparse_fingerprint": sparse_meta["fingerprint"], "source_hashes": data_hashes(args),
            "code_hashes": code_hashes()}


def rerank_dev(args):
    require(args.eval_batch_size > 0 and args.score_chunk > 0, 2)
    recipe_path = args.run_dir / "recipe.json"
    require(not recipe_path.exists(), 4)
    ce_args, meta, (rargs, *_), checkpoint, selection = ce_run(args)
    sparse_meta = load_sparse(args, meta["split_hash"])
    args.run_dir.mkdir(parents=True, exist_ok=True)
    base = meta["config"]["candidates"]
    require(base <= args.total <= base + sparse_meta["k"] * len(VARIANTS), 2)
    device = ge.device_for(args)
    ge.seed_all()
    dev, docs = ge.arrays(ce_args, "dev"), ge.arrays(ce_args, "documents")
    pool, sparse_rank = expand(dev["candidates"], sparse_lists(args, "dev"), args.total)
    require(np.array_equal(pool[:, :base], dev["candidates"]), 7)
    model = ce.load_model(rargs, device, checkpoint["model"])
    scores = score_expanded(model, dev, docs, pool, meta, device, args, args.run_dir / "scores_dev",
                            provenance(args, meta, selection, sparse_meta))
    labels = dev["labels"]
    # Candidate ids + scores kept for later blending (pads: id -1, score -inf).
    save_arrays(args.run_dir / "dev_expanded.npz", pool=pool, sparse_rank=sparse_rank, scores=scores,
                original_count=np.array(base))
    metrics = {f"original_candidate_recall_at_{base}": ce.recall_at(pool[:, :base], labels, base),
               f"expanded_candidate_recall_at_{args.total}": float(np.mean(np.any(pool == labels[:, None], 1))),
               "first_stage_recall_at_10": ce.recall_at(pool, labels, 10),
               "original_ce_recall_at_10": ce.recall_at(ce.rerank(pool[:, :base], scores[:, :base]), labels, 10)}
    grid, best = [], None
    for w_ce in WEIGHTS:
        for w_sparse in WEIGHTS:
            if w_ce == w_sparse == 0:
                continue
            value = ce.recall_at(fuse_final(pool, scores, sparse_rank, w_ce, w_sparse), labels, 10)
            grid.append({"w_ce": w_ce, "w_sparse": w_sparse, "dev_recall_at_10": value})
            emit(w_ce=w_ce, w_sparse=w_sparse, dev_recall_at_10=value)
            if best is None or value > best["dev_recall_at_10"]:
                best = grid[-1]
    recipe = {"version": VERSION, "total": args.total, "offset": OFFSET, "w_ce": best["w_ce"],
              "w_sparse": best["w_sparse"], "dev_recall_at_10": best["dev_recall_at_10"], "grid": grid,
              "metrics": metrics, "ce_fingerprint": meta["fingerprint"],
              "ce_checkpoint_sha256": selection["checkpoint_sha256"], "sparse_fingerprint": sparse_meta["fingerprint"],
              "dev_expanded_sha256": digest(args.run_dir / "dev_expanded.npz"), "code_hashes": code_hashes(),
              "precision": args.precision, "selection": "dev only; selection-biased", "audit_used": False}
    recipe["fingerprint"] = signature(recipe)
    atomic_json(recipe_path, recipe)
    emit(recipe_frozen=1, total=args.total, w_ce=best["w_ce"], w_sparse=best["w_sparse"],
         best_dev_recall_at_10=best["dev_recall_at_10"], **metrics)


def rerank_test(args):
    require(args.eval_batch_size > 0 and args.score_chunk > 0 and args.encode_batch_size > 0, 2)
    target = args.run_dir / "predictions.csv"
    require(not target.exists(), 4)
    recipe = read_json(args.run_dir / "recipe.json")
    fingerprint = recipe.pop("fingerprint")
    require(signature(recipe) == fingerprint, 7)
    require(recipe["code_hashes"] == code_hashes() and recipe["precision"] == args.precision, 7)
    ce_args, meta, first_stage, checkpoint, selection = ce_run(args)
    require(recipe["ce_fingerprint"] == meta["fingerprint"]
            and recipe["ce_checkpoint_sha256"] == selection["checkpoint_sha256"], 7)
    sparse_meta = load_sparse(args, meta["split_hash"])
    require(recipe["sparse_fingerprint"] == sparse_meta["fingerprint"], 7)
    device = ge.device_for(args)
    ge.seed_all()
    test_c, catalog, test = test_candidates(args, meta, first_stage, device)
    test_path = args.run_dir / "test_candidates.npz"
    pool, sparse_rank = expand(test_c["candidates"], sparse_lists(args, "test"), recipe["total"])
    require(np.array_equal(pool[:, :test_c["candidates"].shape[1]], test_c["candidates"]), 7)
    model = ce.load_model(first_stage[0], device, checkpoint["model"])
    scores = score_expanded(model, test_c, ge.arrays(ce_args, "documents"), pool, meta, device, args,
                            args.run_dir / "scores_test", provenance(args, meta, selection, sparse_meta))
    save_arrays(args.run_dir / "test_expanded.npz", pool=pool, sparse_rank=sparse_rank, scores=scores,
                original_count=np.array(test_c["candidates"].shape[1]))
    top = fuse_final(pool, scores, sparse_rank, recipe["w_ce"], recipe["w_sparse"])
    require(len(test) == len(top))
    ge.write_predictions(target, catalog, test, top)
    atomic_json(args.run_dir / "prediction_receipt.json", {
        "rows": len(test), "columns": 11, "distinct_products_per_row": 10, "recipe_fingerprint": fingerprint,
        "csv_sha256": digest(target), "test_candidates_sha256": digest(test_path),
        "test_expanded_sha256": digest(args.run_dir / "test_expanded.npz"),
        "ce_checkpoint_sha256": selection["checkpoint_sha256"], "sparse_fingerprint": sparse_meta["fingerprint"],
        "source_hashes": data_hashes(args), "code_hashes": code_hashes(), "gold_injected": False})
    emit(prediction_complete=1, rows=len(test), total=recipe["total"])


# ---------------------------------------------------------------- self-test
def self_test(args):
    """Synthetic only: no project data, no model download, CPU."""
    import torch
    ge.offline()
    ge.seed_all()
    cpu, checks = torch.device("cpu"), 0
    # Sparse index: singleton kept, presence caps repeats, review IDF demotes review-common words.
    doc_texts = ["widget zx81 red", "widget blue lamp", "lamp green shade", "chair oak wood"]
    titles = ["widget zx81", "widget lamp", "lamp shade", "chair"]
    reviews = [["zx81 zx81 zx81 lamp", "good", "solid", "sturdy", "plain"]]
    vec, idf, docs = build_sparse(doc_texts, titles, [" ".join(r) for r in reviews])
    require("zx81" in vec.vocabulary_)
    _, idf_light, _ = build_sparse(doc_texts, titles, ["chair"] * 20 + ["lamp"])
    _, idf_heavy, _ = build_sparse(doc_texts, titles, ["lamp"] * 20 + ["chair"])
    require(idf_heavy[vec.vocabulary_["lamp"]] < idf_light[vec.vocabulary_["lamp"]])
    rare_q = sparse_queries(vec, idf, reviews, "rare").toarray()[0]
    pres_q = sparse_queries(vec, idf, reviews, "presence").toarray()[0]
    z, lamp = vec.vocabulary_["zx81"], vec.vocabulary_["lamp"]
    require(rare_q[z] / rare_q[lamp] > pres_q[z] / pres_q[lamp] > 0)
    for variant in VARIANTS:
        ids, _ = sparse_retrieve(vec, idf, docs.T.tocsr(), reviews, variant, 3, 0)
        require(ids[0, 0] == 0)
    checks += 1
    # Expansion keeps the original pool as an exact prefix and never sees labels.
    original = np.array([[10, 11, 12]], np.int32)
    lists = [np.array([[12, 20, 21]]), np.array([[20, 22, 10]])]
    require(sparse_order([l[0] for l in lists]) == [20, 12, 22, 10, 21])
    pool, rank = expand(original, lists, 5)
    require(pool.tolist() == [[10, 11, 12, 20, 22]] and rank.tolist() == [[3, -1, 1, 0, 2]])
    pool, rank = expand(original, lists, 7)
    require(pool.tolist() == [[10, 11, 12, 20, 22, 21, -1]] and rank[0, -1] == -1)
    require(not np.any(pool == 99))  # an absent gold item stays absent
    checks += 1
    scores = np.array([[.1, .9, .5, .2, .3, 0., 5.]], np.float32)  # pad score must be ignored
    require(fuse_final(pool, scores, rank, 1., 0., 6).tolist() == [[11, 12, 22, 20, 10, 21]])
    require(fuse_final(pool, scores, rank, 0., 1., 6).tolist() == [[20, 12, 22, 10, 21, 11]])
    try:
        fuse_final(pool, scores, rank, 1., 1., 7)
    except ge.ExperimentError as error:
        require(error.code == 3)
    else:
        raise ge.ExperimentError(3)
    checks += 1
    # CE scoring of an expanded pool: <= limit pairs per forward, pads masked, chunks resume.
    from transformers import BertConfig, BertModel

    class Tiny:
        cls_token_id, sep_token_id, pad_token_id = 1, 2, 0

        def __call__(self, texts, **kwargs):
            return {"input_ids": [[int(t) + 10 for t in text.split()] for text in texts]}

    row = {"reviews": [{"text": " ".join(str(j * 100 + k) for k in range(40))} for j in range(5)]}
    queries = ce.ce_query_tokens([row, row], Tiny(), 56, "head-tail")
    eight = {"ids": (500 + np.arange(24, dtype=np.int32)).reshape(8, 3), "len": np.full(8, 3, np.int32)}
    model = ce.CrossEncoder(BertModel(BertConfig(vocab_size=600, hidden_size=16, num_hidden_layers=1,
                                                 num_attention_heads=2, intermediate_size=32,
                                                 max_position_embeddings=128, type_vocab_size=2)))
    meta = {"sep_id": 2, "pad_id": 0}
    ns = argparse.Namespace(eval_batch_size=4, precision="fp32", score_chunk=1)
    grid = np.array([[0, 1, 2, 3, 4, -1], [7, 6, 5, 4, 3, 2]], np.int32)
    sizes = []
    hook = model.register_forward_pre_hook(lambda module, inputs: sizes.append(len(inputs[0]["input_ids"])))
    with tempfile.TemporaryDirectory(prefix="expand_synthetic_") as temporary:
        directory = Path(temporary) / "scores"
        origin = {"checkpoint_sha256": "synthetic"}
        scored = score_expanded(model, queries, eight, grid, meta, cpu, ns, directory, origin)
        require(read_json(directory / "progress.json")["completed_rows"] == 2)
        require(sizes and max(sizes) <= 4 and sum(sizes) == 12)
        require(np.isneginf(scored[0, -1]) and np.isfinite(scored[1]).all())
        direct = ce.score_candidates(model, queries, eight, np.where(grid >= 0, grid, 0), meta, cpu, ns)
        require(np.allclose(scored[0, :5], direct[0, :5], atol=1e-5) and np.allclose(scored[1], direct[1], atol=1e-5))
        calls = len(sizes)
        (directory / "0000001.npz").unlink()  # simulate interruption after the first shard
        again = score_expanded(model, queries, eight, grid, meta, cpu, ns, directory, origin)
        require(len(sizes) == calls + 2 and np.array_equal(again, scored))  # only the missing row is rescored
        for bad in ({"checkpoint_sha256": "other"}, origin):  # changed model key; then a stale shard stamp
            if bad is origin:
                save_arrays(directory / "0000000.npz", scores=scored[:1], rows=np.array([0, 1]), stamp=np.array("x"))
            try:
                score_expanded(model, queries, eight, grid, meta, cpu, ns, directory, bad)
            except ge.ExperimentError as error:
                require(error.code == 4)
            else:
                raise ge.ExperimentError(4)
    hook.remove()
    checks += 1
    with tempfile.TemporaryDirectory(prefix="expand_keyed_") as temporary:
        path = Path(temporary) / "test_candidates.npz"
        require(not keyed(path, {"a": 1}))  # missing -> rebuild
        save_arrays(path, candidates=np.arange(4))
        atomic_json(path.with_name(path.name + ".json"), {"a": 1, "sha256": digest(path)})
        require(keyed(path, {"a": 1}))
        for key in ({"a": 2}, {"a": 1}):  # stale key; then modified file content
            if key == {"a": 1}:
                save_arrays(path, candidates=np.arange(5))
            try:
                keyed(path, key)
            except ge.ExperimentError as error:
                require(error.code == 4)
            else:
                raise ge.ExperimentError(4)
        checks += 1
    with tempfile.TemporaryDirectory(prefix="expand_paths_") as temporary:
        root = Path(temporary)
        base = argparse.Namespace(data_dir=root / "d", retrieval_run=root / "r", ce_run=root / "c",
                                  sparse_run=root / "s", run_dir=root / "e")
        check_paths(base)
        for name, bad in (("run_dir", root / "c" / "e"), ("sparse_run", root / "d" / "s"), ("run_dir", root / "r")):
            trial = argparse.Namespace(**{**vars(base), name: bad})
            try:
                check_paths(trial)
            except ge.ExperimentError as error:
                require(error.code == 2)
            else:
                raise ge.ExperimentError(2)
        checks += 1
    emit(self_test_passed=1, checks=checks)


# ---------------------------------------------------------------- CLI
def check_paths(args):
    inside = lambda a, b: a == b or b in a.parents
    blocked = [args.data_dir, args.retrieval_run, args.ce_run] + [ROOT / n for n in ("cache", "output", "models", ".git")]
    for out in (args.run_dir, args.sparse_run):
        require(not any(inside(out, p) for p in blocked), 2)
        require(not inside(args.retrieval_run, out) and not inside(args.ce_run, out), 2)


def parser_for():
    parser = ge.NumericParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    runs = ROOT / "gpu_runs"

    def paths(p, suppress=False):
        default = lambda value: argparse.SUPPRESS if suppress else value
        p.add_argument("--data-dir", type=Path, default=default(Path(os.environ.get(
            "PROJECT_DATA", ROOT.parent / "project_release" / "project_release"))))
        p.add_argument("--retrieval-run", type=Path, default=default(runs / "minilm_seed42"))
        p.add_argument("--ce-run", type=Path, default=default(runs / "crossencoder_seed42"))
        p.add_argument("--sparse-run", type=Path, default=default(runs / "sparse_seed42"))
        p.add_argument("--run-dir", type=Path, default=default(runs / "expand_seed42"))

    def remote(p, func):
        paths(p, True)
        p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
        p.add_argument("--precision", choices=("fp16", "bf16", "fp32"), default="fp16")
        p.add_argument("--eval-batch-size", type=int, default=200, help="pairs per CE forward call")
        p.add_argument("--score-chunk", type=int, default=512, help="queries per resumable score file")
        p.add_argument("--encode-batch-size", type=int, default=64, help="first-stage rows per batch (test rebuild)")
        p.set_defaults(func=func)
        return p

    paths(parser)
    commands = parser.add_subparsers(dest="command", required=True, parser_class=ge.NumericParser)
    p = commands.add_parser("prepare-sparse", help="CPU: full-catalog sparse top-k for dev and test")
    paths(p, True)
    p.add_argument("--k", type=int, default=400)
    p.set_defaults(func=prepare_sparse)
    remote(commands.add_parser("rerank-dev", help="expand, CE-score, dev grid, freeze recipe"), rerank_dev) \
        .add_argument("--total", type=int, default=400)
    remote(commands.add_parser("rerank-test", help="apply frozen recipe to test; write CSV"), rerank_test)
    p = commands.add_parser("self-test", help="synthetic CPU checks; reads no project data")
    paths(p, True)
    p.set_defaults(func=self_test)
    return parser


def main(argv=None):
    try:
        args = parser_for().parse_args(argv)
        for name in ("data_dir", "retrieval_run", "ce_run", "sparse_run", "run_dir"):
            setattr(args, name, getattr(args, name).expanduser().resolve())
        check_paths(args)
        ge.libs()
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
