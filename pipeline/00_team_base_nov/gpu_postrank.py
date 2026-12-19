"""Post-selection candidate rescoring with the fixed gpu_ce_pretrained model; no score claimed.

CLI (path flags may precede or follow the subcommand)::

    python gpu_postrank.py self-test
    python gpu_postrank.py --data-dir D --run-dir P --sparse-run S --words-run W [--category-run C] prepare-pool
    python gpu_postrank.py --data-dir D --run-dir P --ce-run V score-dev  [--checkpoint best|frozen]
    python gpu_postrank.py --data-dir D --run-dir P --ce-run V score-test [--checkpoint best|frozen]

prepare-pool (CPU, label-free): verifies S with gpu_expand.load_sparse, W with
gpu_words.load_run plus its dev/test retrieval receipts (model digest, query order,
catalog order, data hashes; W must already have run gpu_words predict), and C with
gpu_category.load_category_run (dev/test/catalog alignment). Per query:
  1. base  = first --base (400) of RRF(rare, presence) from S, all kept, in order;
  2. append unseen word-encoder top-200 products, in word rank order;
  3. with C: fill up to --budget (600) with unseen products from category-cosine
     top --category-top (200) over all 50,000 products (query vs product
     category distributions); without C the rest stays padding.
Rows are padded with -1 to --budget. Gold is never inserted. Dev labels are read
only to report coverage after each step. Saves P/pool_{dev,test}.npz with pool,
query_ids, sparse_rank, word_rank, category_rank (-1 = absent from that list) and
word_rrf = 1/(31 + word rank), or 0 if absent from the word list.

score-dev / score-test (GPU): V is a gpu_ce_pretrained run, read only through its
load_prepared (code/model/data/artifact hashes) and chosen_checkpoint (best.pt
after training, or the frozen pretrained weights). Its existing joint tokens and
product tokens are reused; query order must equal the pool's. Only real pairs are
scored (pads never reach the model), <= --eval-batch-size (64) pairs per forward,
in --score-chunk query shards with stamped keys and progress.json. A missing shard
is rescored; a stale/mismatched one is refused (4). Export P/{split}_scores.npz
(best) or P/{split}_scores_frozen.npz: pool, scores (pads -inf), query_ids,
checkpoint_sha256, data_hashes_json, scoring_config_json, word_rrf. The scoring
config contains no split-specific field, so dev and test configs are identical.
score-dev also reports pool coverage and CE-reranked dev Recall@10.

No training, no audit, no CSV. Cost: about (real pairs) = queries x up to 600; test
is ~19,858 x 600 pairs. Editing this file, gpu_ce_pretrained.py or their reused
modules after prepare-pool/scoring invalidates P (7): use a new P.
Numeric stdout only. Errors: 1 unexpected, 2 CLI, 3 missing/mismatch, 4 overwrite
or stale shard, 5 no CUDA, 6 nonfinite, 7 run/code/order mismatch.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

import gpu_experiment as ge
import gpu_crossencoder as ce
import gpu_expand as gx
import gpu_ce_pretrained as cp
from gpu_experiment import atomic_json, digest, emit, read_json, require, save_arrays, signature

VERSION = 1
OFFSET = 30
ROOT = Path(__file__).resolve().parent


def code_hashes():
    return {n: digest(ROOT / n) for n in (Path(__file__).name, "gpu_ce_pretrained.py", "gpu_expand.py",
                                          "gpu_crossencoder.py", "gpu_experiment.py", "gpu_words.py",
                                          "gpu_category.py", "common.py")}


# ---------------------------------------------------------------- pool construction (pure)
def category_top(query, products, k):
    """Cosine top-k over ALL products; ties go to the lower catalog index."""
    q = np.asarray(query, np.float32) / np.maximum(np.linalg.norm(query, axis=1, keepdims=True), 1e-20)
    d = np.asarray(products, np.float32) / np.maximum(np.linalg.norm(products, axis=1, keepdims=True), 1e-20)
    out = np.empty((len(q), k), np.int32)
    for start in range(0, len(q), 64):
        scores = q[start:start + 64] @ d.T
        # Stable full-row sort: equal scores keep ascending catalog index, including ties that
        # straddle the k-th boundary (argpartition would pick among those arbitrarily).
        out[start:start + len(scores)] = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    return out


def build_pool(rare, presence, word, category, base, budget):
    """Label-free pool: base sparse RRF kept, then unseen word, then unseen category; -1 pads."""
    n = len(rare)
    pool = np.full((n, budget), -1, np.int32)
    ranks = {name: np.full((n, budget), -1, np.int32) for name in ("sparse_rank", "word_rank", "category_rank")}
    word_rrf = np.zeros((n, budget), np.float32)
    steps = np.zeros((n, 3), np.int32)  # filled width after base / word / category
    for i in range(n):
        order = gx.sparse_order([rare[i], presence[i]])
        require(len(order) >= base, 3)
        row = order[:base]
        seen = set(row)
        steps[i, 0] = len(row)
        for j, source in enumerate((word[i], None if category is None else category[i]), 1):
            for d in ([] if source is None else source.tolist()):
                if len(row) == budget:
                    break
                if d not in seen:
                    row.append(d)
                    seen.add(d)
            steps[i, j] = len(row)
        pool[i, :len(row)] = row
        lookups = {"sparse_rank": {d: r for r, d in enumerate(order)},
                   "word_rank": {d: r for r, d in enumerate(word[i].tolist())},
                   "category_rank": {} if category is None else {d: r for r, d in enumerate(category[i].tolist())}}
        for name, lookup in lookups.items():
            ranks[name][i, :len(row)] = [lookup.get(d, -1) for d in row]
        lookup = lookups["word_rank"]
        word_rrf[i, :len(row)] = [1. / (OFFSET + 1 + lookup[d]) if d in lookup else 0. for d in row]
    return pool, ranks, word_rrf, steps


# ---------------------------------------------------------------- prepare-pool (CPU)
def prepare_pool(args):
    import gpu_words as gw
    import gpu_category as gc
    require(args.words_run is not None and args.sparse_run is not None, 2)
    require(10 <= args.base <= args.budget and args.category_top >= 1, 2)
    manifest_path = args.run_dir / "pool.json"
    require(not manifest_path.exists(), 4)
    common, catalog, train, test, splits = ge.common_data(argparse.Namespace(data_dir=args.data_dir,
                                                                             run_dir=args.run_dir), test=True)
    fit, dev, audit = splits
    split_hash = signature([s.tolist() for s in splits])
    hashes = gx.data_hashes(args)
    ids = {"dev": [str(train[int(i)]["query_id"]) for i in dev], "test": [str(r["query_id"]) for r in test]}
    catalog_ids = [str(r["item_id"]) for r in catalog]
    # Sparse lists
    sparse_meta = gx.load_sparse(argparse.Namespace(data_dir=args.data_dir, sparse_run=args.sparse_run), split_hash)
    require(sparse_meta["k"] >= args.base, 2)
    # Word encoder: verified run, selected model, both retrievals
    _, selected = gw.load_run(argparse.Namespace(run_dir=args.words_run, data_dir=args.data_dir))
    require(selected["catalog_order_sha256"] == gw.signature(catalog_ids) and selected["split_hash"] == split_hash, 7)
    prediction = read_json(args.words_run / "prediction_manifest.json")
    require(prediction["model_sha256"] == selected["model_sha256"]
            and prediction["test_retrieval_sha256"] == digest(args.words_run / "test_retrieval.npz"), 7)
    word = {}
    for tag in ("dev", "test"):
        with np.load(args.words_run / f"{tag}_retrieval.npz", allow_pickle=False) as z:
            require(str(z["model_sha256"]) == selected["model_sha256"] and z["query_ids"].tolist() == ids[tag]
                    and json.loads(str(z["data_hashes_json"])) == hashes
                    and str(z["catalog_order_sha256"]) == selected["catalog_order_sha256"], 7)
            word[tag] = z["idx"]
    # Category distributions (optional)
    category, category_info = {"dev": None, "test": None}, None
    if args.category_run is not None:
        run = gc.load_category_run(args.category_run, data_dir=args.data_dir)
        al = run["alignment"]
        require(al["dev_indices"].tolist() == dev.tolist() and al["dev_query_ids"].tolist() == ids["dev"]
                and al["test_query_ids"].tolist() == ids["test"] and al["catalog_item_ids"].tolist() == catalog_ids, 7)
        for tag, name in (("dev", "query_dev"), ("test", "query_test")):
            category[tag] = category_top(run[name], run["products"], args.category_top)
        category_info = {"manifest_sha256": digest(args.category_run / "manifest.json"),
                         "top": args.category_top}
    labels = common.gold_indices(catalog, [train[int(i)] for i in dev])  # coverage metrics only
    metrics, artifacts = {}, {}
    for tag in ("dev", "test"):
        lists = gx.sparse_lists(argparse.Namespace(sparse_run=args.sparse_run), tag)
        pool, ranks, word_rrf, steps = build_pool(lists[0], lists[1], word[tag], category[tag], args.base, args.budget)
        path = args.run_dir / f"pool_{tag}.npz"
        save_arrays(path, pool=pool, query_ids=np.asarray(ids[tag]), word_rrf=word_rrf, **ranks)
        artifacts[path.name] = digest(path)
        metrics[f"{tag}_mean_real_candidates"] = float((pool >= 0).sum(1).mean())
        if tag == "dev":
            hit = lambda width: float(np.mean([labels[i] in pool[i, :w] for i, w in enumerate(width)]))
            metrics.update(dev_coverage_base=hit(steps[:, 0]), dev_coverage_with_words=hit(steps[:, 1]),
                           dev_coverage_final=float(np.any(pool == labels[:, None], 1).mean()))
        emit(pool_built=1 if tag == "dev" else 2, queries=len(pool), budget=args.budget,
             **{k: v for k, v in metrics.items() if k.startswith(tag)})
    meta = {"version": VERSION, "base": args.base, "budget": args.budget, "offset": OFFSET,
            "sparse_fingerprint": sparse_meta["fingerprint"], "word_model_sha256": selected["model_sha256"],
            "word_retrieval_sha256": {t: digest(args.words_run / f"{t}_retrieval.npz") for t in ("dev", "test")},
            "category": category_info, "split_hash": split_hash, "source_hashes": hashes,
            "order_sha256": {"catalog": signature(catalog_ids), **{t: signature(v) for t, v in ids.items()}},
            "code_hashes": code_hashes(), "gold_injected": False, "audit_used": False,
            "metrics": metrics, "artifacts": artifacts}
    meta["fingerprint"] = signature(meta)
    atomic_json(manifest_path, meta)
    emit(pool_prepared=1, **metrics)


def load_pool(args, split):
    meta = read_json(args.run_dir / "pool.json")
    fingerprint = meta.pop("fingerprint")
    require(signature(meta) == fingerprint and meta["version"] == VERSION, 7)
    meta["fingerprint"] = fingerprint
    require(meta["code_hashes"] == code_hashes() and meta["source_hashes"] == gx.data_hashes(args), 7)
    path = args.run_dir / f"pool_{split}.npz"
    require(digest(path) == meta["artifacts"][path.name], 7)
    with np.load(path, allow_pickle=False) as z:
        return meta, {k: z[k] for k in z.files}


# ---------------------------------------------------------------- scoring (GPU)
def score_valid(model, queries, docs, pool, meta, device, args):
    """Score only real (query, product) pairs; pads stay -inf and never reach the model."""
    out = np.full(pool.shape, -np.inf, np.float32)
    qi, ci = np.nonzero(pool >= 0)
    values = np.empty(len(qi), np.float32)
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(qi), args.eval_batch_size):
            end = start + args.eval_batch_size
            inputs = ce.pair_inputs(queries, docs, qi[start:end], pool[qi[start:end], ci[start:end]], meta, device)
            with ge.amp_context(device, args.precision):
                v = model(inputs).float().cpu().numpy()
            require(np.isfinite(v).all(), 6)
            values[start:start + len(v)] = v
    out[qi, ci] = values
    return out


def score_resumable(model, queries, docs, pool, meta, device, args, directory, key):
    directory.mkdir(parents=True, exist_ok=True)
    stamp = signature(key)
    manifest = directory / "manifest.json"
    if manifest.exists():
        require(read_json(manifest) == {**key, "stamp": stamp}, 4)
    else:
        atomic_json(manifest, {**key, "stamp": stamp})
    out = np.empty(pool.shape, np.float32)
    for start in range(0, len(pool), args.score_chunk):
        end = min(len(pool), start + args.score_chunk)
        path = directory / f"{start:07d}.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as shard:
                require(str(shard["stamp"]) == stamp and shard["rows"].tolist() == [start, end]
                        and shard["scores"].shape == (end - start, pool.shape[1]), 4)
                part = shard["scores"]
        else:
            chunk = {"q_ids": queries["q_ids"][start:end], "q_len": queries["q_len"][start:end]}
            part = score_valid(model, chunk, docs, pool[start:end], meta, device, args)
            save_arrays(path, scores=part, rows=np.array([start, end]), stamp=np.array(stamp))
        out[start:end] = part
        atomic_json(directory / "progress.json", {"completed_rows": end, "total_rows": len(pool), "stamp": stamp})
        emit(scored_queries=end, total=len(pool))
    require(np.array_equal(np.isneginf(out), pool < 0), 6)
    return out


def scoring_config(pool_meta, ce_meta, args):
    # Deliberately split-independent: dev and test exports must carry identical configs.
    return {"max_length": ce_meta["config"]["max_length"], "doc_length": ce_meta["config"]["doc_length"],
            "query_length": ce_meta["query_length"], "precision": args.precision, "model": cp.MODEL,
            "revision": cp.REVISION, "model_sha256": ce_meta["model_files"]["model.safetensors"]["sha256"],
            "ce_prepared_fingerprint": ce_meta["fingerprint"], "pool_fingerprint": pool_meta["fingerprint"],
            "base": pool_meta["base"], "budget": pool_meta["budget"],
            "sparse_fingerprint": pool_meta["sparse_fingerprint"], "word_model_sha256": pool_meta["word_model_sha256"],
            "category": pool_meta["category"], "code_hashes": code_hashes()}


def export(path, pool, scores, query_ids, checkpoint_sha, hashes, config, word_rrf):
    save_arrays(path, pool=pool, scores=scores, query_ids=query_ids, checkpoint_sha256=np.array(checkpoint_sha),
                data_hashes_json=np.array(json.dumps(hashes, sort_keys=True)),
                scoring_config_json=np.array(json.dumps(config, sort_keys=True)), word_rrf=word_rrf)


def score(args, split):
    require(args.ce_run is not None and args.eval_batch_size > 0 and args.score_chunk > 0, 2)
    pool_meta, pool = load_pool(args, split)
    ce_args = argparse.Namespace(data_dir=args.data_dir, run_dir=args.ce_run, checkpoint=args.checkpoint)
    ce_meta = cp.load_prepared(ce_args)
    require(ce_meta["split_hash"] == pool_meta["split_hash"] and ce_meta["source_hashes"] == pool_meta["source_hashes"]
            and ce_meta["order_sha256"]["catalog"] == pool_meta["order_sha256"]["catalog"], 7)
    state, checkpoint_sha, _ = cp.chosen_checkpoint(ce_args, ce_meta)
    queries, docs = ge.arrays(ce_args, split), ge.arrays(ce_args, "documents")
    require(queries["query_ids"].tolist() == pool["query_ids"].tolist(), 7)
    require(int(pool["pool"].max()) < len(docs["len"]), 7)
    device = ge.device_for(args)
    ge.seed_all()
    model = cp.load_relevance(ce_args, device, state)
    config = scoring_config(pool_meta, ce_meta, args)
    suffix = "" if args.checkpoint == "best" else "_frozen"
    key = {"checkpoint_sha256": checkpoint_sha, "pool_sha256": pool_meta["artifacts"][f"pool_{split}.npz"],
           "query_tokens_sha256": gx.array_sha(queries["q_ids"]) + gx.array_sha(queries["q_len"]),
           "documents_sha256": gx.array_sha(docs["ids"]) + gx.array_sha(docs["len"]),
           "eval_batch_size": args.eval_batch_size, "chunk": args.score_chunk, "config": config}
    scores = score_resumable(model, queries, docs, pool["pool"], ce_meta, device, args,
                             args.run_dir / f"scores_{split}{suffix}", key)
    target = args.run_dir / f"{split}_scores{suffix}.npz"
    export(target, pool["pool"], scores, pool["query_ids"], checkpoint_sha, pool_meta["source_hashes"], config,
           pool["word_rrf"])
    result = {"queries": len(scores), "real_pairs": int((pool["pool"] >= 0).sum()), "frozen": int(suffix != "")}
    if split == "dev":
        labels = queries["labels"]
        ranked = ce.rerank(pool["pool"], scores)
        result.update(coverage=float(np.any(pool["pool"] == labels[:, None], 1).mean()),
                      reranked_recall_at_10=ce.recall_at(ranked, labels, 10),
                      reranked_recall_at_1=ce.recall_at(ranked, labels, 1))
    atomic_json(args.run_dir / f"{split}_scores{suffix}.json", {**result, "checkpoint_sha256": checkpoint_sha,
                                                               "export_sha256": digest(target)})
    emit(**result)


# ---------------------------------------------------------------- self-test
def self_test(args):
    """Synthetic only: tiny random model, no data, no download, CPU."""
    from transformers import BertConfig, BertForSequenceClassification
    ge.offline()
    ge.seed_all()
    cpu, checks = torch.device("cpu"), 0
    # Pool: base kept in RRF order, unseen word appended, category fills to budget, pads, no labels.
    rare, presence = np.array([[1, 2, 3, 4]]), np.array([[2, 1, 5, 6]])
    word, category = np.array([[9, 1, 8]]), np.array([[8, 7, 9, 11]])
    require(gx.sparse_order([rare[0], presence[0]]) == [1, 2, 3, 5, 4, 6])
    pool, ranks, rrf, steps = build_pool(rare, presence, word, category, 3, 7)
    require(pool.tolist() == [[1, 2, 3, 9, 8, 7, 11]] and steps.tolist() == [[3, 5, 7]])
    require(ranks["sparse_rank"].tolist() == [[0, 1, 2, -1, -1, -1, -1]]
            and ranks["word_rank"].tolist() == [[1, -1, -1, 0, 2, -1, -1]]
            and ranks["category_rank"].tolist() == [[-1, -1, -1, 2, 0, 1, 3]])
    require(np.isclose(rrf[0, 0], 1 / 32) and np.isclose(rrf[0, 3], 1 / 31)
            and rrf[0, 5] == 0 and rrf.max() <= 1 / 31 + 1e-7)
    pool2, ranks2, _, steps2 = build_pool(rare, presence, word, None, 3, 7)  # category unavailable
    require(pool2.tolist() == [[1, 2, 3, 9, 8, -1, -1]] and steps2.tolist() == [[3, 5, 5]]
            and ranks2["category_rank"].max() == -1 and not np.any(pool == 99))
    checks += 1
    q = np.array([[1., 0., 0.], [0., 0., 1.]], np.float32)
    d = np.zeros((50000, 3), np.float32)
    d[:, 1] = 1
    d[49999] = [2, 0, 0]
    d[7] = [0, 0, 1]
    d[3] = [0, 0, 1]
    top = category_top(q, d, 2)
    require(top[0, 0] == 49999 and top[1].tolist() == [3, 7])  # full catalog; cosine; tie -> lower index
    # Ties straddling the k-th boundary: one clear winner, then four equal products at
    # scattered indices; k=3 must keep exactly the two LOWEST tied indices.
    d2 = np.zeros((50000, 3), np.float32)
    d2[:, 2] = 1
    d2[49998] = [1, 1, 0]
    for j in (41000, 12, 30000, 5):
        d2[j] = [1, 0, 0]
    require(category_top(np.array([[1., 1., 0.]], np.float32), d2, 3)[0].tolist() == [49998, 5, 12])
    # Tie-heavy random catalog: equals an explicit (-score, index) lexicographic reference.
    rng = np.random.default_rng(0)
    qr, dr = rng.integers(0, 3, (5, 4)).astype(np.float32), rng.integers(0, 3, (50000, 4)).astype(np.float32)
    qr[0] = 0  # all-zero query: every score ties at 0
    norm = lambda x: x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-20)
    reference_scores = norm(qr) @ norm(dr).T
    reference = np.stack([np.lexsort((np.arange(50000), -row))[:50] for row in reference_scores])
    require(np.array_equal(category_top(qr, dr, 50), reference)
            and category_top(qr, dr, 50)[0].tolist() == list(range(50)))
    checks += 1

    class Tiny:
        cls_token_id, sep_token_id, pad_token_id = 1, 2, 0

        def __call__(self, texts, **kwargs):
            return {"input_ids": [[int(t) + 10 for t in text.split()] for text in texts]}

    row = {"reviews": [{"text": " ".join(str(j * 100 + k) for k in range(40))} for j in range(5)]}
    queries = ce.ce_query_tokens([row] * 3, Tiny(), 56, "head-tail")
    docs = {"ids": (500 + np.arange(30, dtype=np.int32)).reshape(10, 3), "len": np.full(10, 3, np.int32)}
    config = BertConfig(vocab_size=600, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                        intermediate_size=32, max_position_embeddings=128, type_vocab_size=2, num_labels=1)
    model = cp.Relevance(BertForSequenceClassification(config))
    meta = {"sep_id": 2, "pad_id": 0}
    grid = np.array([[0, 1, 2, -1, -1], [3, 4, 5, 6, 7], [8, 9, -1, -1, -1]], np.int32)
    opts = argparse.Namespace(eval_batch_size=4, precision="fp32", score_chunk=2)
    sizes = []
    hook = model.register_forward_pre_hook(lambda m, inputs: sizes.append(len(inputs[0]["input_ids"])))
    with tempfile.TemporaryDirectory(prefix="postrank_synthetic_") as temporary:
        root = Path(temporary)
        key = {"checkpoint_sha256": "synthetic"}
        scores = score_resumable(model, queries, docs, grid, meta, cpu, opts, root / "s", key)
        require(sum(sizes) == 10 and max(sizes) <= 4)  # only the 10 real pairs, never a pad
        require(np.array_equal(np.isneginf(scores), grid < 0))
        direct = ce.score_candidates(model, queries, docs, np.where(grid >= 0, grid, 0), meta, cpu, opts)
        require(np.allclose(scores[grid >= 0], direct[grid >= 0], atol=1e-5))
        require(read_json(root / "s" / "progress.json")["completed_rows"] == 3)
        calls = len(sizes)
        (root / "s" / "0000002.npz").unlink()  # interrupted before the last shard
        again = score_resumable(model, queries, docs, grid, meta, cpu, opts, root / "s", key)
        require(np.array_equal(again, scores) and sum(sizes[calls:]) == 2)
        try:
            score_resumable(model, queries, docs, grid, meta, cpu, opts, root / "s", {"checkpoint_sha256": "other"})
        except ge.ExperimentError as error:
            require(error.code == 4)
        else:
            raise ge.ExperimentError(4)
        checks += 1
        # Export schema; split-independent config gives identical dev/test configs.
        pool_meta = {"fingerprint": "p", "base": 3, "budget": 5, "sparse_fingerprint": "s",
                     "word_model_sha256": "w", "category": None}
        ce_meta = {"config": {"max_length": 512, "doc_length": 160}, "query_length": 351, "fingerprint": "c",
                   "model_files": {"model.safetensors": {"sha256": "m"}}}
        configs = []
        for split in ("dev", "test"):
            cfg = scoring_config(pool_meta, ce_meta, argparse.Namespace(precision="fp16"))
            export(root / f"{split}.npz", grid, scores, np.array(["a", "b", "c"]), "sha", {"catalog.json": "x"},
                   cfg, np.zeros(grid.shape, np.float32))
            with np.load(root / f"{split}.npz", allow_pickle=False) as z:
                require(set(z.files) == {"pool", "scores", "query_ids", "checkpoint_sha256", "data_hashes_json",
                                         "scoring_config_json", "word_rrf"})
                configs.append(str(z["scoring_config_json"]))
        require(configs[0] == configs[1])
        checks += 1
    hook.remove()
    with tempfile.TemporaryDirectory(prefix="postrank_paths_") as temporary:
        root = Path(temporary)
        base = {k: root / k for k in ("data_dir", "sparse_run", "words_run", "category_run", "ce_run")}
        check_paths(argparse.Namespace(**base, run_dir=root / "p"))
        for bad in (root / "words_run" / "p", root / "ce_run", root / "data_dir" / "x"):
            try:
                check_paths(argparse.Namespace(**base, run_dir=bad))
            except ge.ExperimentError as error:
                require(error.code == 2)
            else:
                raise ge.ExperimentError(2)
        checks += 1
    emit(self_test_passed=1, checks=checks)


# ---------------------------------------------------------------- CLI
def check_paths(args):
    inside = lambda a, b: a == b or b in a.parents
    inputs = [p for p in (args.data_dir, args.sparse_run, args.words_run, args.category_run, args.ce_run) if p is not None]
    blocked = inputs + [ROOT / n for n in ("cache", "output", "models", ".git")]
    require(not any(inside(args.run_dir, p) for p in blocked), 2)
    require(not any(inside(p, args.run_dir) for p in inputs), 2)


def parser_for():
    parser = ge.NumericParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    def paths(p, suppress=False):
        default = lambda value: argparse.SUPPRESS if suppress else value
        p.add_argument("--data-dir", type=Path, default=default(Path(os.environ.get(
            "PROJECT_DATA", ROOT.parent / "project_release" / "project_release"))))
        p.add_argument("--run-dir", type=Path, default=default(ROOT / "gpu_runs" / "postrank_v1"))
        for name in ("--sparse-run", "--words-run", "--category-run", "--ce-run"):
            p.add_argument(name, type=Path, default=default(None))

    paths(parser)
    commands = parser.add_subparsers(dest="command", required=True, parser_class=ge.NumericParser)
    p = commands.add_parser("prepare-pool", help="CPU: label-free sparse+word+category pools for dev/test")
    paths(p, True)
    p.add_argument("--base", type=int, default=400)
    p.add_argument("--budget", type=int, default=600)
    p.add_argument("--category-top", type=int, default=200)
    p.set_defaults(func=prepare_pool)
    for name, split in (("score-dev", "dev"), ("score-test", "test")):
        p = commands.add_parser(name, help=f"GPU: score real {split} pairs with the fixed CE model")
        paths(p, True)
        p.add_argument("--checkpoint", choices=("best", "frozen"), default="best")
        p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
        p.add_argument("--precision", choices=("fp16", "bf16", "fp32"), default="fp16")
        p.add_argument("--eval-batch-size", type=int, default=64, help="pairs per forward call")
        p.add_argument("--score-chunk", type=int, default=256, help="queries per resumable shard")
        p.set_defaults(func=lambda a, s=split: score(a, s))
    p = commands.add_parser("self-test", help="synthetic CPU checks; no data, no download")
    paths(p, True)
    p.set_defaults(func=self_test)
    return parser


def main(argv=None):
    try:
        args = parser_for().parse_args(argv)
        for name in ("data_dir", "run_dir", "sparse_run", "words_run", "category_run", "ce_run"):
            value = getattr(args, name)
            setattr(args, name, None if value is None else value.expanduser().resolve())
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
