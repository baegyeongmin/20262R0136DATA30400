"""Frozen E5 (no fine-tuning) retrieval probe in an isolated run; candidate-only, no score claimed.

    python gpu_e5_probe.py self-test
    python gpu_e5_probe.py --run-dir E download-model                          # network only
    python gpu_e5_probe.py --data-dir D --run-dir E prepare                    # CPU tokenization
    python gpu_e5_probe.py --data-dir D --run-dir E encode --split products    # then dev / fit / test
    python gpu_e5_probe.py --data-dir D --run-dir E evaluate --split dev [--pool-run P]
    python gpu_e5_probe.py --data-dir D --run-dir E evaluate --split test --pool-run P

Model: intfloat/e5-base-v2, revision f52bf8ec8c7124536f0efb74aca902b2995e5bcd,
model.safetensors 437,955,512 bytes, sha256 d0d559c4...a8f693 (both enforced), BERT config
(hidden 768, >= 512 positions) checked. Card:
https://huggingface.co/intfloat/e5-base-v2; fine-tuning data per arXiv 2212.03533v2 sec. 4.2
(NLI, MS MARCO, NQ), as verified by the root against the course rule (no Amazon-product
fine-tuned models). download-model is the ONLY network step: it first reuses a complete
pinned snapshot already in the DEFAULT Hugging Face cache (no request), otherwise downloads
into that same cache, verifies it, records the snapshot path and per-file sha256/size in
E/model/download.json, and prints download_complete before any data is read. Every later
stage re-verifies those files. Weights are loaded locally (AutoModel, pooler excluded) and never
updated; no labels touch encoding or weights.

Encoding follows the card: mean pooling over the attention mask, then L2 normalisation.
Products: [CLS] "passage: " + common.product_text (head+tail truncated) [SEP], <= 512.
Queries: [CLS] "query: " + the five reviews' ordinary tokens, each head+tail truncated
to an equal budget floor((512-2-len(prefix))/5) and concatenated in order, then ONE
final [SEP]; no extra separators. Splits: 50,000 products and the original seed-42
fit (16,000), dev (2,000) and test (19,858). Audit is never tokenized or encoded.
Datasets are processed programmatically only; logs are numeric.

prepare writes token arrays, dev labels (separate file, used only by evaluate) and
prepared.json (policy, model receipt, code/data/split/order hashes, artifact hashes).
encode --split X: CUDA by default, fp16, batch 64, resumable 256-row shards stamped with
prepared/model/policy/code keys; a stale shard is refused (4). Final vectors are float32,
unit-norm, written atomically with a receipt. evaluate --split dev: exact full-catalog
top-200 (stable ties to the lower catalog index), Recall@1/10/200 and dev_retrieval.npz.
With --pool-run (a verified gpu_postrank run): cosine scores for every real pool item
(pads -inf) exported as {split}_pool_scores.npz in the standard schema; checkpoint_sha256
= the public weights' sha256; scoring_config_json is split-independent. evaluate
--split test only exports (needs --pool-run; no labels exist).
Errors (numeric): 1 unexpected, 2 CLI, 3 missing/corrupt input, 4 overwrite or stale
shard, 5 no CUDA, 6 nonfinite/unnormalised, 7 hash/order/provenance mismatch.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

import gpu_experiment as ge
from gpu_experiment import atomic_json, digest, emit, require, save_arrays, signature

VERSION = 1
MODEL = "intfloat/e5-base-v2"
REVISION = "f52bf8ec8c7124536f0efb74aca902b2995e5bcd"
WEIGHTS_SHA = "d0d559c47d5f71b1d280b13b62a2657f3e3bc70c0786f9ab91a36545e6a8f693"
WEIGHTS_SIZE = 437955512
MODEL_URL = "https://huggingface.co/intfloat/e5-base-v2"
MODEL_FILES = ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
               "special_tokens_map.json", "vocab.txt")
MAX = 512
POLICY = {"max_length": MAX, "query_prefix": "query: ", "doc_prefix": "passage: ", "truncation": "head-tail",
          "query_reviews": 5, "query_budget": "equal floor((512-2-len(prefix))/5)", "separators": "CLS ... one final SEP",
          "pooling": "attention-mask mean", "normalisation": "L2", "fine_tuned_here": False}
SPLITS = ("products", "fit", "dev", "test")
DATA = ("catalog.json", "train_gold.json", "test_queries.json")
ROOT = Path(__file__).resolve().parent


def read_json(path):
    """Missing, truncated or corrupt metadata is a clean code 3, never an unhandled EOF."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        require(False, 3)


def code_hashes():
    return {n: digest(ROOT / n) for n in (Path(__file__).name, "gpu_experiment.py", "common.py")}


def data_hashes(args):
    return {n: digest(args.data_dir / n) for n in DATA}


def file_record(path):
    return {"sha256": digest(path), "size": path.stat().st_size}


# ---------------------------------------------------------------- model
def receipt_path(args):
    return args.run_dir / "model" / "download.json"


def model_dir(args):
    """The pinned snapshot inside the DEFAULT Hugging Face cache, as recorded by download-model."""
    return Path(read_json(receipt_path(args))["snapshot_path"])


def check_config(path):
    config = read_json(path / "config.json")
    require(config.get("model_type") == "bert" and config.get("max_position_embeddings", 0) >= MAX
            and config.get("hidden_size") == 768, 7)


def download_model(args):
    require(not receipt_path(args).exists(), 4)
    os.environ.pop("HF_HUB_OFFLINE", None)
    os.environ.pop("TRANSFORMERS_OFFLINE", None)
    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import disable_progress_bars
    disable_progress_bars()
    pinned = dict(repo_id=MODEL, revision=REVISION, allow_patterns=list(MODEL_FILES))
    try:  # reuse a complete prefetched snapshot in the default cache without any request
        snapshot = Path(snapshot_download(**pinned, local_files_only=True))
        require(all((snapshot / n).is_file() for n in ("config.json", "vocab.txt", "model.safetensors")), 3)
        reused = 1
    except Exception:
        snapshot = Path(snapshot_download(**pinned, max_workers=2))  # fills the same default cache
        reused = 0
    ge.offline()
    require(snapshot.name == REVISION, 7)  # snapshots/<commit sha>
    weights = snapshot / "model.safetensors"
    require(weights.is_file() and weights.stat().st_size == WEIGHTS_SIZE and digest(weights) == WEIGHTS_SHA, 7)
    check_config(snapshot)
    files = {n: file_record(snapshot / n) for n in MODEL_FILES if (snapshot / n).is_file()}
    require({"config.json", "vocab.txt", "model.safetensors"} <= set(files), 3)
    atomic_json(receipt_path(args), {"model": MODEL, "revision": REVISION, "url": MODEL_URL,
                "snapshot_path": str(snapshot.resolve()), "cache": "default Hugging Face hub cache",
                "card_finetuning": "arXiv 2212.03533v2 sec 4.2: NLI, MS MARCO, NQ", "files": files})
    emit(download_complete=1, files=len(files), weights_bytes=WEIGHTS_SIZE, reused_cache=reused)


def verify_model(args):
    receipt = read_json(receipt_path(args))
    require(receipt["model"] == MODEL and receipt["revision"] == REVISION
            and receipt["files"]["model.safetensors"] == {"sha256": WEIGHTS_SHA, "size": WEIGHTS_SIZE}, 7)
    snapshot = Path(receipt["snapshot_path"])
    require(snapshot.name == REVISION, 7)
    require(all(file_record(snapshot / n) == r for n, r in receipt["files"].items()), 7)
    check_config(snapshot)
    ge.offline()
    return receipt


def tokenizer_for(args):
    from transformers import AutoTokenizer
    from transformers.utils import logging
    logging.set_verbosity_error()
    tokenizer = AutoTokenizer.from_pretrained(model_dir(args), local_files_only=True)
    require(None not in (tokenizer.cls_token_id, tokenizer.sep_token_id, tokenizer.pad_token_id), 3)
    return tokenizer


def load_model(args, device):
    verify_model(args)
    from transformers import AutoModel
    from transformers.utils import logging
    logging.set_verbosity_error()
    model, info = AutoModel.from_pretrained(model_dir(args), local_files_only=True, add_pooling_layer=False,
                                            output_loading_info=True)
    require(not info["missing_keys"] and not info["mismatched_keys"]
            and all(k.startswith("pooler.") for k in info["unexpected_keys"]), 3)
    for parameter in model.parameters():
        parameter.requires_grad_(False)  # frozen: no fine-tuning
    return model.to(device).eval()


# ---------------------------------------------------------------- tokens (pure)
def ordinary(tokenizer, texts):
    return tokenizer(list(texts), add_special_tokens=False, truncation=False, verbose=False)["input_ids"]


def query_ids(tokenizer, reviews, prefix):
    require(len(reviews) == 5, 3)
    budget = (MAX - 2 - len(prefix)) // 5
    require(budget >= 1, 2)
    body = [t for review in ordinary(tokenizer, reviews) for t in ge.shorten(review, budget, "head-tail")]
    return [tokenizer.cls_token_id] + list(prefix) + body + [tokenizer.sep_token_id]


def doc_ids(tokenizer, tokens, prefix):
    body = ge.shorten(tokens, MAX - 2 - len(prefix), "head-tail")
    return [tokenizer.cls_token_id] + list(prefix) + body + [tokenizer.sep_token_id]


def pack(sequences, pad):
    ids = np.full((len(sequences), MAX), pad, np.int32)
    mask = np.zeros((len(sequences), MAX), np.uint8)
    for i, seq in enumerate(sequences):
        require(len(seq) <= MAX, 7)
        ids[i, :len(seq)] = seq
        mask[i, :len(seq)] = 1
    return {"ids": ids, "mask": mask}


# ---------------------------------------------------------------- prepare (CPU)
def prepare(args):
    manifest = args.run_dir / "prepared.json"
    require(not manifest.exists(), 4)
    receipt = verify_model(args)
    tokenizer = tokenizer_for(args)
    q_prefix, d_prefix = (ordinary(tokenizer, [POLICY[k]])[0] for k in ("query_prefix", "doc_prefix"))
    common, catalog, train, test, splits = ge.common_data(args, test=True)
    fit, dev, _ = splits  # audit never touched
    rows = {"fit": [train[int(i)] for i in fit], "dev": [train[int(i)] for i in dev], "test": test}
    cache = args.run_dir / "prepared"
    cache.mkdir(parents=True, exist_ok=True)
    sequences = []
    for start in range(0, len(catalog), 256):
        texts = [common.product_text(r) for r in catalog[start:start + 256]]
        sequences += [doc_ids(tokenizer, t, d_prefix) for t in ordinary(tokenizer, texts)]
    save_arrays(cache / "products.npz", **pack(sequences, tokenizer.pad_token_id),
                item_ids=np.array([str(r["item_id"]) for r in catalog]))
    emit(tokenized_split=0, rows=len(catalog))
    for code, (split, values) in enumerate(rows.items(), 1):
        packed = pack([query_ids(tokenizer, [v["text"] for v in r["reviews"]], q_prefix) for r in values],
                      tokenizer.pad_token_id)
        save_arrays(cache / f"{split}.npz", **packed, query_ids=np.array([str(r["query_id"]) for r in values]))
        emit(tokenized_split=code, rows=len(values))
    save_arrays(cache / "dev_labels.npz", labels=common.gold_indices(catalog, rows["dev"]),
                query_ids=np.array([str(r["query_id"]) for r in rows["dev"]]))
    meta = {"version": VERSION, "model": MODEL, "revision": REVISION, "model_files": receipt["files"],
            "policy": POLICY, "prefix_tokens": {"query": len(q_prefix), "doc": len(d_prefix)},
            "split_hash": signature([s.tolist() for s in splits]), "source_hashes": data_hashes(args),
            "code_hashes": code_hashes(), "counts": {"products": len(catalog), **{k: len(v) for k, v in rows.items()}},
            "order_sha256": {"catalog": signature([str(r["item_id"]) for r in catalog]),
                             **{k: signature([str(r["query_id"]) for r in v]) for k, v in rows.items()}},
            "audit_tokenized": False, "artifacts": {p.name: digest(p) for p in sorted(cache.glob("*.npz"))}}
    meta["fingerprint"] = signature(meta)
    atomic_json(manifest, meta)
    emit(prepared=1, products=len(catalog), fit=len(fit), dev=len(dev), test=len(test))


def load_prepared(args, check_data=True):
    meta = read_json(args.run_dir / "prepared.json")
    fingerprint = meta.pop("fingerprint", None)
    require(signature(meta) == fingerprint and meta["version"] == VERSION, 7)
    meta["fingerprint"] = fingerprint
    require(meta["code_hashes"] == code_hashes(), 7)
    if check_data:
        require(meta["source_hashes"] == data_hashes(args), 7)
    require(verify_model(args)["files"] == meta["model_files"], 7)
    for name, expected in meta["artifacts"].items():
        require(digest(args.run_dir / "prepared" / name) == expected, 7)
    return meta


# ---------------------------------------------------------------- encode (GPU)
def encode_split(model, tokens, device, args, directory, key):
    directory.mkdir(parents=True, exist_ok=True)
    stamp = signature(key)
    manifest = directory / "manifest.json"
    if manifest.exists():
        require(read_json(manifest) == {**key, "stamp": stamp}, 4)
    else:
        atomic_json(manifest, {**key, "stamp": stamp})
    n = len(tokens["ids"])
    out = None
    for start in range(0, n, args.chunk):
        end = min(n, start + args.chunk)
        path = directory / f"{start:07d}.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as shard:
                require(str(shard["stamp"]) == stamp and shard["rows"].tolist() == [start, end], 4)
                part = shard["vectors"]
        else:
            part = ge.encode(model, {"ids": tokens["ids"][start:end], "mask": tokens["mask"][start:end]},
                             device, args.batch_size, args.precision)
            save_arrays(path, vectors=part, rows=np.array([start, end]), stamp=np.array(stamp))
        require(part.shape[0] == end - start and np.isfinite(part).all()
                and np.allclose(np.linalg.norm(part, axis=1), 1, atol=1e-3), 6)
        out = np.empty((n, part.shape[1]), np.float32) if out is None else out
        out[start:end] = part
        atomic_json(directory / "progress.json", {"completed_rows": end, "total_rows": n, "stamp": stamp})
        emit(encoded_rows=end, total=n)
    return out


def vectors_path(args, split):
    return args.run_dir / "vectors" / f"{split}.npy"


def encode(args):
    require(args.batch_size > 0 and args.chunk > 0, 2)
    meta = load_prepared(args)
    receipt_path = vectors_path(args, args.split).with_suffix(".json")
    if receipt_path.exists():
        load_vectors(args, args.split, meta)
        emit(encode_complete=1, already_present=1)
        return
    device = ge.device_for(args)
    ge.seed_all()
    tokens = ge.arrays(args, args.split)
    model = load_model(args, device)
    key = {"prepared": meta["fingerprint"], "split": args.split, "weights_sha256": WEIGHTS_SHA,
           "precision": args.precision, "batch_size": args.batch_size, "chunk": args.chunk, "code": code_hashes()}
    vectors = encode_split(model, tokens, device, args, args.run_dir / "vectors" / args.split, key)
    path = vectors_path(args, args.split)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as handle:
        np.save(handle, vectors)
    os.replace(tmp, path)
    atomic_json(receipt_path, {"key": key, "sha256": digest(path), "rows": len(vectors), "dimension": vectors.shape[1]})
    emit(encode_complete=1, rows=len(vectors), dimension=vectors.shape[1])


def load_vectors(args, split, meta):
    receipt = read_json(vectors_path(args, split).with_suffix(".json"))
    require(receipt["key"]["prepared"] == meta["fingerprint"] and receipt["key"]["split"] == split
            and receipt["key"]["weights_sha256"] == WEIGHTS_SHA and receipt["key"]["code"] == code_hashes(), 7)
    path = vectors_path(args, split)
    require(path.is_file() and digest(path) == receipt["sha256"], 7)
    values = np.load(path, allow_pickle=False)
    require(values.shape == (meta["counts"][split], receipt["dimension"]) and values.dtype == np.float32, 7)
    require(np.isfinite(values).all() and np.allclose(np.linalg.norm(values, axis=1), 1, atol=1e-3), 6)
    return values


# ---------------------------------------------------------------- stable consumer API
IDENTITY = ("model", "revision", "model_files", "policy", "prefix_tokens", "split_hash", "source_hashes",
            "code_hashes", "counts", "order_sha256", "fingerprint")


def load_encoded(run_dir, split, *, data_dir=None):
    """Verified frozen E5 vectors for one split (products/fit/dev/test; never audit).

    Returns {"vectors": read-only float32 [N, 768] memmap with unit rows, "order_ids": item ids
    (products) or query ids in encoded order, "meta": global split-independent identity
    (model, revision, files, policy, prepared fingerprint, data/code/split/order hashes),
    "vector_sha256": the digest of this split file}. Verifies prepared.json, code, model
    files, prepared artifacts, the completion receipt of the split, vector hash, shape,
    norms and order. data_dir (optional) also re-hashes the three dataset files.
    """
    require(split in SPLITS, 2)
    args = argparse.Namespace(run_dir=Path(run_dir).expanduser().resolve(),
                              data_dir=None if data_dir is None else Path(data_dir).expanduser().resolve())
    meta = load_prepared(args, check_data=data_dir is not None)
    receipt = read_json(vectors_path(args, split).with_suffix(".json"))  # missing -> 3: split incomplete
    key = receipt["key"]
    require(key["prepared"] == meta["fingerprint"] and key["split"] == split
            and key["weights_sha256"] == WEIGHTS_SHA and key["code"] == code_hashes(), 7)
    path = vectors_path(args, split)
    require(path.is_file(), 3)
    require(digest(path) == receipt["sha256"], 7)
    vectors = np.load(path, mmap_mode="r", allow_pickle=False)
    require(vectors.shape == (meta["counts"][split], 768) == (receipt["rows"], receipt["dimension"])
            and vectors.dtype == np.float32, 7)
    for start in range(0, len(vectors), 4096):
        part = np.asarray(vectors[start:start + 4096])
        require(np.isfinite(part).all() and np.allclose(np.linalg.norm(part, axis=1), 1, atol=1e-3), 6)
    name = "item_ids" if split == "products" else "query_ids"
    with np.load(args.run_dir / "prepared" / f"{split}.npz", allow_pickle=False) as z:
        order = [str(v) for v in z[name].tolist()]
    require(len(order) == len(vectors)
            and signature(order) == meta["order_sha256"]["catalog" if split == "products" else split], 7)
    identity = {k: meta[k] for k in IDENTITY}
    identity["weights_sha256"] = WEIGHTS_SHA
    return {"vectors": vectors, "order_ids": order, "meta": identity, "vector_sha256": receipt["sha256"]}


# ---------------------------------------------------------------- evaluate / export
def full_topk(queries, documents, k, device, batch=64):
    import torch
    docs = torch.as_tensor(documents, device=device, dtype=torch.float32)
    ids, values = np.empty((len(queries), k), np.int32), np.empty((len(queries), k), np.float32)
    with torch.inference_mode():
        for start in range(0, len(queries), batch):
            scores = torch.as_tensor(queries[start:start + batch], device=device, dtype=torch.float32) @ docs.T
            v, i = torch.sort(scores, dim=1, descending=True, stable=True)  # ties: lower catalog index
            ids[start:start + len(v)], values[start:start + len(v)] = i[:, :k].cpu().numpy(), v[:, :k].cpu().numpy()
    return ids, values


def pool_scores(pool, queries, documents, chunk=256):
    out = np.full(pool.shape, -np.inf, np.float32)
    for start in range(0, len(pool), chunk):
        part = pool[start:start + chunk]
        values = np.einsum("bd,bkd->bk", queries[start:start + chunk], documents[np.where(part >= 0, part, 0)])
        out[start:start + chunk] = np.where(part >= 0, values, -np.inf)
    return out


def scoring_config(meta, pool_fingerprint):
    # Split-independent by construction: identical for dev and test exports.
    return {"model": MODEL, "revision": REVISION, "weights_sha256": WEIGHTS_SHA, "policy": POLICY,
            "prepared_fingerprint": meta["fingerprint"], "code_hashes": meta["code_hashes"],
            "pool_fingerprint": pool_fingerprint, "similarity": "cosine (dot of unit vectors)"}


def export(path, pool, scores, query_ids, meta, pool_fingerprint):
    save_arrays(path, pool=pool, scores=scores, query_ids=np.asarray(query_ids), checkpoint_sha256=np.array(WEIGHTS_SHA),
                data_hashes_json=np.array(json.dumps(meta["source_hashes"], sort_keys=True)),
                scoring_config_json=np.array(json.dumps(scoring_config(meta, pool_fingerprint), sort_keys=True)))


def evaluate(args):
    meta = load_prepared(args)
    require(args.split == "dev" or args.pool_run is not None, 2)
    queries, products = load_vectors(args, args.split, meta), load_vectors(args, "products", meta)
    query_ids = ge.arrays(args, args.split)["query_ids"].tolist()
    result = {"queries": len(query_ids)}
    if args.split == "dev":
        with np.load(args.run_dir / "prepared" / "dev_labels.npz", allow_pickle=False) as z:
            labels = z["labels"]
            require(z["query_ids"].tolist() == query_ids, 7)
        ids, values = full_topk(queries, products, 200, ge.device_for(args))
        for k in (1, 10, 200):
            result[f"recall_at_{k}"] = float(np.mean(np.any(ids[:, :k] == labels[:, None], 1)))
        save_arrays(args.run_dir / "dev_retrieval.npz", idx=ids, score=values, query_ids=np.asarray(query_ids),
                    checkpoint_sha256=np.array(WEIGHTS_SHA), data_hashes_json=np.array(json.dumps(meta["source_hashes"],
                    sort_keys=True)), scoring_config_json=np.array(json.dumps(scoring_config(meta, None), sort_keys=True)))
        atomic_json(args.run_dir / "dev_metrics.json", {**result, "catalog": len(products), "frozen_model": True,
                    "prepared_fingerprint": meta["fingerprint"], "weights_sha256": WEIGHTS_SHA})
    if args.pool_run is not None:
        import gpu_postrank as gp
        pool_meta, pool = gp.load_pool(argparse.Namespace(run_dir=args.pool_run, data_dir=args.data_dir), args.split)
        require(pool["query_ids"].tolist() == query_ids and pool_meta["source_hashes"] == meta["source_hashes"]
                and pool_meta["order_sha256"]["catalog"] == meta["order_sha256"]["catalog"], 7)
        scores = pool_scores(pool["pool"], queries, products)
        export(args.run_dir / f"{args.split}_pool_scores.npz", pool["pool"], scores, query_ids, meta,
               pool_meta["fingerprint"])
        result["pool_real_pairs"] = int((pool["pool"] >= 0).sum())
    emit(**result)


# ---------------------------------------------------------------- self-test
def self_test(args):
    """Synthetic only: tokens, pooling, resumable shards, top-k, export, tamper. No data/model."""
    import torch
    from transformers import BertConfig, BertModel
    ge.offline()
    ge.seed_all()
    checks = 0

    class Tiny:
        cls_token_id, sep_token_id, pad_token_id = 1, 2, 0

        def __call__(self, texts, **kwargs):
            return {"input_ids": [[int(t) + 10 for t in text.split()] for text in texts]}

    tok, prefix = Tiny(), [90, 91]
    reviews = [" ".join(str(j * 1000 + k) for k in range(400)) for j in range(5)]
    q = query_ids(tok, reviews, prefix)
    budget = (MAX - 4) // 5
    require(len(q) == 2 + 2 + 5 * budget <= MAX and q[0] == 1 and q[1:3] == prefix and q[-1] == 2)
    require(q.count(2) == 1 and q.count(1) == 1)  # one CLS, one final SEP, no inner separators
    body = q[3:-1]
    for j in range(5):  # every review present, equal budget, head+tail kept in order
        segment = body[j * budget:(j + 1) * budget]
        head = (budget + 1) // 2
        require(segment[:head] == [j * 1000 + k + 10 for k in range(head)]
                and segment[-1] == j * 1000 + 399 + 10)
    short = query_ids(tok, ["5 6", "7", "8 9 10", "11", "12"], prefix)
    require(short == [1, 90, 91, 15, 16, 17, 18, 19, 20, 21, 22, 2])  # short reviews: no padding inside
    d = doc_ids(tok, list(range(2000)), [80, 81, 82])
    require(len(d) == MAX and d[:4] == [1, 80, 81, 82] and d[-1] == 2 and d[-2] == 1999)
    packed = pack([q, short], 0)
    require(packed["mask"][1].sum() == len(short) and packed["ids"][1, len(short):].max() == 0)
    checks += 1
    config = BertConfig(vocab_size=3000, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                        intermediate_size=32, max_position_embeddings=MAX)
    model = BertModel(config, add_pooling_layer=False).eval()
    tokens = pack([[1, 5, 6, 7, 2], [1, 8, 2], [1, 9, 9, 9, 9, 9, 2], [1, 4, 2], [1, 3, 3, 2]], 0)
    cpu = torch.device("cpu")
    with torch.inference_mode():
        inputs = ge.batch_tokens(tokens, np.arange(5), cpu)
        ours = ge.embed(model, inputs)
        hidden = model(**inputs).last_hidden_state
        mask = inputs["attention_mask"]
        card = hidden.masked_fill(~mask[..., None].bool(), 0.).sum(1) / mask.sum(1)[..., None]  # official average_pool
        card = torch.nn.functional.normalize(card, p=2, dim=1)
        require(torch.allclose(ours, card, atol=1e-6))
        wide = {"input_ids": torch.nn.functional.pad(inputs["input_ids"], (0, 9)),
                "attention_mask": torch.nn.functional.pad(inputs["attention_mask"], (0, 9))}
        require(torch.allclose(ge.embed(model, wide), ours, atol=1e-5))  # padding-invariant
    checks += 1
    with tempfile.TemporaryDirectory(prefix="e5_probe_", ignore_cleanup_errors=True) as temporary:
        root = Path(temporary)
        opts = argparse.Namespace(batch_size=2, chunk=2, precision="fp32")
        key = {"prepared": "synthetic", "split": "dev"}
        first = encode_split(model, tokens, cpu, opts, root / "v", key)
        require(np.allclose(np.linalg.norm(first, axis=1), 1, atol=1e-5) and np.allclose(first, ours.numpy(), atol=1e-6))
        (root / "v" / "0000002.npz").unlink()  # interrupted shard is re-encoded, others reused
        require(np.array_equal(encode_split(model, tokens, cpu, opts, root / "v", key), first))
        for bad_key in ({"prepared": "other", "split": "dev"},):
            try:
                encode_split(model, tokens, cpu, opts, root / "v", bad_key)
            except ge.ExperimentError as error:
                require(error.code == 4)
            else:
                raise ge.ExperimentError(4)
        save_arrays(root / "v" / "0000000.npz", vectors=first[:2], rows=np.array([0, 2]), stamp=np.array("stale"))
        try:
            encode_split(model, tokens, cpu, opts, root / "v", key)
        except ge.ExperimentError as error:
            require(error.code == 4)
        else:
            raise ge.ExperimentError(4)
        snap = root / "snapshots" / REVISION
        snap.mkdir(parents=True)
        (snap / "config.json").write_text(json.dumps({"model_type": "bert", "hidden_size": 768,
                                                      "max_position_embeddings": 512}), encoding="utf-8")
        check_config(snap)
        (snap / "config.json").write_text(json.dumps({"model_type": "xlm-roberta", "hidden_size": 768,
                                                      "max_position_embeddings": 514}), encoding="utf-8")
        try:
            check_config(snap)
        except ge.ExperimentError as error:
            require(error.code == 7)
        else:
            raise ge.ExperimentError(7)
        (root / "broken.json").write_text("{", encoding="utf-8")  # truncated metadata
        try:
            read_json(root / "broken.json")
        except ge.ExperimentError as error:
            require(error.code == 3)
        else:
            raise ge.ExperimentError(3)
        checks += 1
        docs = np.zeros((50000, 3), np.float32)
        docs[:, 0] = 1
        docs[49999] = [0, 1, 0]
        docs[7] = docs[3] = [0, 0, 1]
        ids, _ = full_topk(np.array([[0, 1, 0], [0, 0, 1]], np.float32), docs, 2, cpu)
        require(ids[0, 0] == 49999 and ids[1].tolist() == [3, 7])  # full catalog; ties -> lower index
        checks += 1
        pool = np.array([[49999, 3, -1], [7, 0, 3]], np.int32)
        scores = pool_scores(pool, np.array([[0, 1, 0], [0, 0, 1]], np.float32), docs, chunk=1)
        require(np.isneginf(scores[0, 2]) and np.allclose(scores[[0, 1, 1], [0, 0, 2]], 1) and scores[1, 1] == 0)
        meta = {"fingerprint": "p", "code_hashes": {"x": "y"}, "source_hashes": {n: "h" for n in DATA}}
        export(root / "dev.npz", pool, scores, ["a", "b"], meta, "pool")
        export(root / "test.npz", pool, scores, ["c", "d"], meta, "pool")
        configs = []
        for name in ("dev.npz", "test.npz"):
            with np.load(root / name, allow_pickle=False) as z:
                require({"pool", "scores", "query_ids", "checkpoint_sha256", "data_hashes_json",
                         "scoring_config_json"} == set(z.files) and str(z["checkpoint_sha256"]) == WEIGHTS_SHA)
                configs.append(str(z["scoring_config_json"]))
        require(configs[0] == configs[1])
        checks += 1
        checks += api_self_test(root / "api")
    emit(self_test_passed=1, checks=checks)


def api_self_test(root):
    """load_encoded on a fabricated run; only the public-weights file check is stubbed."""
    global verify_model
    data, run = root / "data", root / "run"
    data.mkdir(parents=True)
    for name in DATA:
        (data / name).write_text(name, encoding="utf-8")
    (run / "prepared").mkdir(parents=True)
    (run / "vectors").mkdir()
    ids = {"products": [f"P{i}" for i in range(4)], "dev": ["Q1", "Q2", "Q3"]}
    save_arrays(run / "prepared" / "products.npz", ids=np.zeros((4, 3), np.int32), mask=np.ones((4, 3), np.uint8),
                item_ids=np.array(ids["products"]))
    save_arrays(run / "prepared" / "dev.npz", ids=np.zeros((3, 3), np.int32), mask=np.ones((3, 3), np.uint8),
                query_ids=np.array(ids["dev"]))
    receipt = {"files": {"model.safetensors": {"sha256": WEIGHTS_SHA, "size": WEIGHTS_SIZE}}}
    ns = argparse.Namespace(run_dir=run, data_dir=data)
    meta = {"version": VERSION, "model": MODEL, "revision": REVISION, "model_files": receipt["files"], "policy": POLICY,
            "prefix_tokens": {"query": 2, "doc": 2}, "split_hash": "s", "source_hashes": data_hashes(ns),
            "code_hashes": code_hashes(), "counts": {"products": 4, "dev": 3},
            "order_sha256": {"catalog": signature(ids["products"]), "dev": signature(ids["dev"])},
            "artifacts": {p.name: digest(p) for p in sorted((run / "prepared").glob("*.npz"))}}
    meta["fingerprint"] = signature(meta)
    atomic_json(run / "prepared.json", meta)
    rng = np.random.default_rng(0)
    for split, n in (("products", 4), ("dev", 3)):
        v = rng.normal(size=(n, 768)).astype(np.float32)
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        np.save(run / "vectors" / f"{split}.npy", v)
        atomic_json(run / "vectors" / f"{split}.json", {"key": {"prepared": meta["fingerprint"], "split": split,
                    "weights_sha256": WEIGHTS_SHA, "code": code_hashes()},
                    "sha256": digest(run / "vectors" / f"{split}.npy"), "rows": n, "dimension": 768})

    def expect(code, split, data_dir=None):
        try:
            load_encoded(run, split, data_dir=data_dir)
        except ge.ExperimentError as error:
            require(error.code == code)
        else:
            raise ge.ExperimentError(code)

    real, verify_model = verify_model, (lambda args: receipt)
    try:
        dev = load_encoded(run, "dev", data_dir=data)
        products = load_encoded(run, "products")
        require(dev["order_ids"] == ids["dev"] and products["order_ids"] == ids["products"]
                and dev["vectors"].shape == (3, 768) and dev["vectors"].dtype == np.float32)
        require(dev["meta"] == products["meta"] and "artifacts" not in dev["meta"])  # global identity
        try:
            dev["vectors"][0, 0] = 0.
        except ValueError:
            pass
        else:
            raise ge.ExperimentError(7)
        del dev, products
        expect(2, "audit")
        expect(3, "fit")  # not encoded: no completion receipt
        (data / "catalog.json").write_text("changed", encoding="utf-8")
        expect(7, "dev", data)  # dataset bytes changed
        load_encoded(run, "dev")  # the data check is optional
        with (run / "vectors" / "dev.npy").open("r+b") as handle:
            handle.seek(-4, 2)
            handle.write(bytes([0, 0, 128, 127]))
        expect(7, "dev")  # tampered vector bytes
    finally:
        verify_model = real
    return 1


# ---------------------------------------------------------------- CLI
def check_paths(args):
    inside = lambda a, b: a == b or b in a.parents
    sources = [p for p in (args.data_dir, args.pool_run) if p is not None]
    blocked = sources + [ROOT / n for n in ("cache", "output", "models", ".git")]
    require(not any(inside(args.run_dir, p) for p in blocked) and not any(inside(p, args.run_dir) for p in sources), 2)


def parser_for():
    parser = ge.NumericParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    def paths(p, suppress=False):
        default = lambda value: argparse.SUPPRESS if suppress else value
        p.add_argument("--data-dir", type=Path, default=default(Path(os.environ.get(
            "PROJECT_DATA", ROOT.parent / "project_release" / "project_release"))))
        p.add_argument("--run-dir", type=Path, default=default(ROOT / "gpu_runs" / "e5_probe_v1"))
        p.add_argument("--pool-run", type=Path, default=default(None))

    paths(parser)
    commands = parser.add_subparsers(dest="command", required=True, parser_class=ge.NumericParser)
    for name, func in (("download-model", download_model), ("prepare", prepare), ("self-test", self_test)):
        p = commands.add_parser(name)
        paths(p, True)
        p.set_defaults(func=func)
    p = commands.add_parser("encode")
    paths(p, True)
    p.add_argument("--split", choices=SPLITS, required=True)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--precision", choices=("fp16", "bf16", "fp32"), default="fp16")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--chunk", type=int, default=256)
    p.set_defaults(func=encode)
    p = commands.add_parser("evaluate")
    paths(p, True)
    p.add_argument("--split", choices=("dev", "test"), required=True)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.set_defaults(func=evaluate)
    return parser


def main(argv=None):
    try:
        args = parser_for().parse_args(argv)
        for name in ("data_dir", "run_dir", "pool_run"):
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
