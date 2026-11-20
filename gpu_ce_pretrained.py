"""Fine-tune a genuine pretrained MS MARCO cross-encoder over a sparse candidate pool.

No score is claimed. CLI (path flags may precede or follow the subcommand)::

    python gpu_ce_pretrained.py self-test
    python gpu_ce_pretrained.py --run-dir X download-model                              # network only
    python gpu_ce_pretrained.py --data-dir D --run-dir X [--reuse-sparse S] prepare      # CPU
    python gpu_ce_pretrained.py --data-dir D --run-dir X train [--resume]                # GPU
    python gpu_ce_pretrained.py --data-dir D --run-dir X evaluate                        # GPU, dev only
    python gpu_ce_pretrained.py --data-dir D --run-dir X predict                         # GPU, test CSV

Model: cross-encoder/ms-marco-MiniLM-L6-v2 at pinned revision
233902d25c440f23af6f7d6e94d2946bac0bee0a (https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2;
model card training data: sentence-transformers/msmarco). Loaded with
AutoModelForSequenceClassification and its PRETRAINED single-logit relevance head
(loading refuses any missing/unexpected weight). All weights are trainable.
download-model is the only network step; it prints download_complete before any
data is read and records per-file sha256/size. Every later stage re-verifies them.

prepare (CPU, no GPU or dense model): the gpu_expand.py sparse index
(singleton-preserving unigrams, review-aware IDF, title x2) and its "rare" and
"presence" queries retrieve the top --k (400) of all 50,000 products. Each
query's pool = RRF (offset 30) of both lists, first --candidates (400). Fit and
dev are always computed. With --reuse-sparse S (a gpu_expand prepare-sparse run),
S is verified by gpu_expand.load_sparse (fingerprint, code, data, split, artifact
hashes). Recomputed dev top-k scores must equal S's (tie-order-robust), and only
then are S's test lists reused; otherwise test is computed too. Gold is never
inserted into any pool. Fit gold is added only to training groups. Saves
pools, sparse lists, joint tokens (5 equal review budgets, query + doc 160 <= 512,
reusing gpu_crossencoder packing), and query/catalog order hashes. Split: common.py
seed 42, 16,000 fit / 2,000 dev. Audit is neither prepared nor scored.

train: epoch 0 scores the frozen pretrained model on dev and saves it as the first
best.pt. Each epoch then trains with listwise CE over 1 positive + 7 negatives
(sampled from the top --negative-pool non-gold, non-dev/audit-gold pool items),
AMP, gradient checkpointing and accumulation, followed by a full dev rerank of all
candidates (2,000 x 400 pairs: slow, chosen for correctness). best.pt = highest dev
Recall@10, ties keep the earlier (so a no-gain run keeps the frozen model). last.pt
(model/optimizer/scheduler/scaler/RNG/cursor) is saved before training, every
--save-every optimizer steps, at each epoch end (before its dev eval) and after each
eval; resume continues mid-epoch. best.pt is reconciled against last.pt on resume.
After every checkpoint write, checkpoint_manifest.json =
{"files": {"checkpoints/best.pt": {"sha256", "size"}, "checkpoints/last.pt": {...}}
(existing files only), "step": int, "epoch": int}.
evaluate/predict score with resumable hash-stamped shards (gpu_expand.score_expanded).
--checkpoint best (selected best.pt) or frozen (pretrained weights, usable before
train). Exports for category blending: {split}_scores.npz (best) or
{split}_scores_frozen.npz with pool, scores (all candidates), query_ids (release
order), checkpoint_sha256 (best.pt digest, or model.safetensors digest for frozen),
data_hashes_json and scoring_config_json (lengths, precision, model revision/digest,
code hashes). Exports contain no text or token arrays.

Error codes as gpu_experiment.py (1 unexpected, 2 CLI, 3 missing/mismatch input,
4 overwrite refused, 5 no CUDA, 6 nonfinite, 7 run/code mismatch). Numeric stdout only.
Editing this file or the four reused source files after prepare invalidates X (7).
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import torch
import torch.nn.functional as F

import gpu_experiment as ge
import gpu_crossencoder as ce
import gpu_expand as gx
from gpu_experiment import atomic_json, digest, emit, read_json, require, save_arrays, signature

MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
MODEL_URL = "https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2"
MODEL_FILES = ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
               "special_tokens_map.json", "vocab.txt")
VERSION = 1
SEED = ge.SEED
ROOT = Path(__file__).resolve().parent
TRAIN_KEYS = ("epochs", "batch_size", "grad_accum", "hard_negatives", "negative_pool", "lr", "weight_decay",
              "warmup_ratio", "precision", "gradient_checkpointing", "eval_batch_size", "train_limit", "save_every")


class Interrupted(Exception):
    """Self-test only: simulated disconnect after a saved checkpoint."""


def code_hashes():
    return {n: digest(ROOT / n) for n in (Path(__file__).name, "gpu_expand.py", "gpu_crossencoder.py",
                                          "gpu_experiment.py", "common.py")}


def environment(args):
    import transformers
    path = args.run_dir / "environment.json"
    value = read_json(path) if path.exists() else {"executions": []}
    value["executions"].append({"command": args.command, "time": time.time(), "torch": torch.__version__,
                                "transformers": transformers.__version__, "cuda": torch.version.cuda,
                                "gpu": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                                "precision": getattr(args, "precision", None), "code_hashes": code_hashes()})
    atomic_json(path, value)


# ---------------------------------------------------------------- model provenance
def model_dir(args):
    return args.run_dir / "model"


def file_record(path):
    return {"sha256": digest(path), "size": path.stat().st_size}


def download_model(args):
    destination = model_dir(args)
    receipt = destination / "download.json"
    require(not receipt.exists(), 4)
    os.environ.pop("HF_HUB_OFFLINE", None)
    os.environ.pop("TRANSFORMERS_OFFLINE", None)
    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import disable_progress_bars
    disable_progress_bars()
    snapshot_download(MODEL, revision=REVISION, local_dir=destination, allow_patterns=list(MODEL_FILES), max_workers=2)
    ge.offline()
    require(all((destination / n).is_file() for n in ("config.json", "model.safetensors", "vocab.txt")))
    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(destination, local_files_only=True)
    require(config.num_labels == 1 and config.max_position_embeddings >= 512)
    files = {n: file_record(destination / n) for n in MODEL_FILES if (destination / n).is_file()}
    atomic_json(receipt, {"model": MODEL, "revision": REVISION, "url": MODEL_URL,
                          "card_training_data": "sentence-transformers/msmarco", "files": files})
    emit(download_complete=1, files=len(files))  # before any project data is read


def verify_model(args):
    receipt_path = model_dir(args) / "download.json"
    require(receipt_path.is_file())
    receipt = read_json(receipt_path)
    require(receipt["model"] == MODEL and receipt["revision"] == REVISION)
    require(all(file_record(model_dir(args) / n) == r for n, r in receipt["files"].items()))
    ge.offline()
    return receipt


def tokenizer_for(args):
    from transformers import AutoTokenizer
    from transformers.utils import logging
    logging.set_verbosity_error()
    tokenizer = AutoTokenizer.from_pretrained(model_dir(args), local_files_only=True)
    require(None not in (tokenizer.cls_token_id, tokenizer.sep_token_id, tokenizer.pad_token_id))
    return tokenizer


class Relevance(torch.nn.Module):
    """Pretrained sequence-classification cross-encoder; returns its single relevance logit."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, inputs):
        return self.model(**inputs).logits.squeeze(-1).float()


def load_relevance(args, device, state=None, checkpointing=False):
    from transformers import AutoModelForSequenceClassification
    from transformers.utils import logging
    logging.set_verbosity_error()
    model, info = AutoModelForSequenceClassification.from_pretrained(
        model_dir(args), local_files_only=True, output_loading_info=True)
    # The pretrained relevance head must load; a missing classifier would be random.
    require(model.config.num_labels == 1 and not info["missing_keys"] and not info["mismatched_keys"], 3)
    if checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    wrapped = Relevance(model)
    if state is not None:
        wrapped.load_state_dict(state, strict=True)
    for parameter in wrapped.parameters():
        parameter.requires_grad_(True)
    return wrapped.to(device)


# ---------------------------------------------------------------- prepare (CPU)
def compare_sparse(reused_ids, reused_values, ids, values):
    """Sorted top-k scores must match (robust to tie order); returns exact-id match rate."""
    require(reused_ids.shape == ids.shape and np.allclose(reused_values, values, rtol=1e-5, atol=1e-6), 7)
    return float(np.mean(np.all(reused_ids == ids, axis=1)))


def prepare(args):
    count, qlen = args.candidates, args.max_length - args.doc_length - 1
    require(10 <= count <= 2 * args.k and 10 <= args.k <= 50000 and args.doc_length >= 8 and qlen >= 11
            and args.max_length <= 512, 2)
    manifest = args.run_dir / "prepared.json"
    require(not manifest.exists(), 4)
    receipt = verify_model(args)
    require(args.max_length <= read_json(model_dir(args) / "config.json")["max_position_embeddings"], 2)
    tokenizer = tokenizer_for(args)
    environment(args)
    common, catalog, train, test, splits = ge.common_data(args, test=True)
    fit, dev, audit = splits
    split_hash = signature([s.tolist() for s in splits])
    labels = common.gold_indices(catalog, train)
    rows = {"fit": [train[int(i)] for i in fit], "dev": [train[int(i)] for i in dev], "test": test}
    vectorizer, idf, docs = gx.build_sparse(
        [common.product_text(r) for r in catalog],
        [str(r.get("title", "")) + " " + str(r.get("store", "")) for r in catalog],
        [common.query_text(r) for r in train + test])
    doc_t = docs.T.tocsr()
    reviews = lambda split: [[r["text"] for r in row["reviews"]] for row in rows[split]]
    lists, reuse = {}, {"used": False}
    tags = ("fit", "dev") if args.reuse_sparse else ("fit", "dev", "test")
    for code, tag in enumerate(tags):
        lists[tag] = [gx.sparse_retrieve(vectorizer, idf, doc_t, reviews(tag), v, args.k, code) for v in gx.VARIANTS]
    if args.reuse_sparse:
        source = argparse.Namespace(data_dir=args.data_dir, sparse_run=args.reuse_sparse)
        sparse_meta = gx.load_sparse(source, split_hash)
        require(sparse_meta["k"] == args.k and sparse_meta["variants"] == list(gx.VARIANTS), 7)
        loaded = {}
        for tag in ("dev", "test"):
            loaded[tag] = []
            for v in gx.VARIANTS:
                with np.load(args.reuse_sparse / "sparse" / f"{v}_{tag}.npz", allow_pickle=False) as z:
                    loaded[tag].append((z["idx"], z["score"]))
        matches = [compare_sparse(*old, *new) for old, new in zip(loaded["dev"], lists["dev"])]
        lists["test"] = loaded["test"]
        reuse = {"used": True, "fingerprint": sparse_meta["fingerprint"],
                 "dev_score_match": True, "dev_exact_id_match_rate": matches}
    (args.run_dir / "sparse").mkdir(parents=True, exist_ok=True)
    cache = args.run_dir / "prepared"
    cache.mkdir(exist_ok=True)
    save_arrays(cache / "documents.npz", **ce.ce_doc_tokens(catalog, tokenizer, args.doc_length, common))
    metrics = {}
    for tag in ("fit", "dev", "test"):
        for v, (ids, values) in zip(gx.VARIANTS, lists[tag]):
            save_arrays(args.run_dir / "sparse" / f"{v}_{tag}.npz", idx=ids, score=values)
        pool, _ = gx.expand(np.zeros((len(rows[tag]), 0), np.int32), [ids for ids, _ in lists[tag]], count)
        require((pool >= 0).all(), 3)
        arrays = {"candidates": pool, "query_ids": np.array([str(r["query_id"]) for r in rows[tag]]),
                  **ce.ce_query_tokens(rows[tag], tokenizer, qlen, args.truncation)}
        if tag != "test":
            gold = labels[fit if tag == "fit" else dev]
            arrays["labels"] = gold
            metrics[f"{tag}_candidate_recall_at_{count}"] = ce.recall_at(pool, gold, count)
            metrics[f"{tag}_candidate_recall_at_100"] = ce.recall_at(pool, gold, 100)
            metrics[f"{tag}_sparse_rrf_recall_at_10"] = ce.recall_at(pool, gold, 10)
        save_arrays(cache / f"{tag}.npz", **arrays)
        emit(split_prepared=("fit", "dev", "test").index(tag), queries=len(rows[tag]),
             **{k: v for k, v in metrics.items() if k.startswith(tag)})
    save_arrays(cache / "forbidden.npz", products=np.unique(labels[np.concatenate((dev, audit))]))
    meta = {"version": VERSION, "seed": SEED, "model": MODEL, "revision": REVISION, "model_files": receipt["files"],
            "config": {"k": args.k, "candidates": count, "max_length": args.max_length,
                       "doc_length": args.doc_length, "truncation": args.truncation, "offset": gx.OFFSET,
                       "variants": list(gx.VARIANTS)},
            "query_length": qlen, "sep_id": int(tokenizer.sep_token_id), "pad_id": int(tokenizer.pad_token_id),
            "split_hash": split_hash, "counts": {"fit": len(fit), "dev": len(dev), "test": len(test)},
            "order_sha256": {"catalog": signature([r["item_id"] for r in catalog]),
                             **{t: signature([r["query_id"] for r in rows[t]]) for t in rows}},
            "source_hashes": gx.data_hashes(args), "code_hashes": code_hashes(), "sparse_reuse": reuse,
            "metrics": metrics, "gold_injected_in_pools": False, "fit_gold_in_training_groups_only": True,
            "audit_prepared": False,
            "artifacts": {str(p.relative_to(args.run_dir)).replace("\\", "/"): digest(p)
                          for d in ("prepared", "sparse") for p in sorted((args.run_dir / d).glob("*.npz"))}}
    meta["fingerprint"] = signature(meta)
    atomic_json(manifest, meta)
    emit(prepared=1, candidates=count, k=args.k, sparse_reused=int(reuse["used"]), **metrics)


def load_prepared(args):
    path = args.run_dir / "prepared.json"
    require(path.is_file())
    meta = read_json(path)
    fingerprint = meta.pop("fingerprint")
    require(signature(meta) == fingerprint and meta["version"] == VERSION)
    meta["fingerprint"] = fingerprint
    require(meta["code_hashes"] == code_hashes(), 7)
    require(verify_model(args)["files"] == meta["model_files"], 7)
    require(meta["source_hashes"] == gx.data_hashes(args))
    for name, expected in meta["artifacts"].items():
        require(digest(args.run_dir / name) == expected)
    return meta


# ---------------------------------------------------------------- training
def load_state(path, fingerprint):
    require(path.is_file(), 7)
    value = torch.load(path, map_location="cpu", weights_only=False)  # own run files only
    require(value["version"] == VERSION and value["fingerprint"] == fingerprint, 7)
    return value


def write_checkpoint_manifest(directory, state):
    files = {f"checkpoints/{n}": file_record(directory / n) for n in ("best.pt", "last.pt") if (directory / n).is_file()}
    atomic_json(directory.parent / "checkpoint_manifest.json",
                {"files": files, "step": int(state["step"]), "epoch": int(state["epoch"])})


def save_checkpoint(directory, name, payload, state):
    ge.save_checkpoint(directory / name, payload)
    write_checkpoint_manifest(directory, state)


def reconcile_best(state, best, fingerprint, config):
    """best.pt is written before last.pt; after a crash adopt its newer score/epoch."""
    if not best.is_file():
        require(state["best_recall"] < 0, 7)
        return
    saved = load_state(best, fingerprint)
    record = saved.get("record")
    require(saved["config"] == config and saved["dev_recall_at_10"] >= state["best_recall"]
            and record is not None and record["epoch"] == saved["epoch"]
            and record["dev_recall_at_10"] == saved["dev_recall_at_10"], 7)
    state["best_recall"], state["best_epoch"] = saved["dev_recall_at_10"], saved["epoch"]
    state["evaluated"] = max(state["evaluated"], saved["epoch"])
    # A crash between best.pt and last.pt loses the record from last.pt; restore it so the
    # evaluation is not skipped silently and the frozen (epoch 0) score stays reported.
    if all(h["epoch"] != record["epoch"] for h in state["history"]):
        state["history"] = sorted(state["history"] + [record], key=lambda h: h["epoch"])


def run_training(model, fit, dev, docs, forbidden, meta, args, state, directory, device, stop_after=None,
                 on_evaluation=None):
    """on_evaluation(record, scores, is_best) runs after each dev eval (best.pt already saved)."""
    config = {k: getattr(args, k) for k in TRAIN_KEYS}
    directory.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total = len(fit["labels"])
    n = min(args.train_limit, total) if args.train_limit else total
    batches = math.ceil(n / args.batch_size)
    total_steps = math.ceil(batches / args.grad_accum) * args.epochs
    warmup = int(total_steps * args.warmup_ratio)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: (s + 1) / max(1, warmup) if s < warmup
                                                  else max(0., (total_steps - s) / max(1, total_steps - warmup)))
    scaler = torch.amp.GradScaler("cuda", enabled=args.precision == "fp16")
    if state is not None:
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        ge.restore_rng(state["rng"])

    def snapshot():
        state.update(model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                     scaler=scaler.state_dict(), rng=ge.rng_state())
        save_checkpoint(directory, "last.pt", state, state)

    if state is None:
        state = {"version": VERSION, "fingerprint": meta["fingerprint"], "config": config, "epoch": 0, "cursor": 0,
                 "step": 0, "evaluated": -1, "best_recall": -1., "best_epoch": -1, "history": [],
                 "loss_sum": 0., "loss_count": 0}
        snapshot()  # resumable before any training or evaluation
    group = 1 + args.hard_negatives
    started = time.monotonic()
    while True:
        if state["evaluated"] < state["epoch"]:  # epoch 0 = frozen pretrained model
            dev_scores = ce.score_candidates(model, dev, docs, dev["candidates"], meta, device, args)
            ranked = ce.rerank(dev["candidates"], dev_scores)
            record = {"epoch": state["epoch"], "dev_recall_at_10": ce.recall_at(ranked, dev["labels"], 10),
                      "dev_recall_at_1": ce.recall_at(ranked, dev["labels"], 1)}
            state["history"].append(record)
            is_best = record["dev_recall_at_10"] > state["best_recall"]
            if is_best:
                state["best_recall"], state["best_epoch"] = record["dev_recall_at_10"], state["epoch"]
                save_checkpoint(directory, "best.pt", {"version": VERSION, "fingerprint": meta["fingerprint"],
                                "model": model.state_dict(), "epoch": state["epoch"], "config": config,
                                "dev_recall_at_10": state["best_recall"], "record": record}, state)
            if on_evaluation is not None:
                on_evaluation(record, dev_scores, is_best)
            state["evaluated"] = state["epoch"]
            snapshot()
            atomic_json(directory.parent / "history.json", state["history"])
            emit(**record, best_dev_recall_at_10=state["best_recall"], best_epoch=state["best_epoch"])
        if state["epoch"] >= args.epochs:
            return state
        epoch = state["epoch"]
        rng = np.random.default_rng(SEED + 1000 + epoch)
        order = rng.permutation(total)[:n]
        negatives = ce.sample_negatives(fit["candidates"][order], fit["labels"][order], forbidden,
                                        args.hard_negatives, args.negative_pool, rng, len(docs["len"]))
        model.train()
        optimizer.zero_grad(set_to_none=True)
        for b in range(state["cursor"], batches):
            rows = slice(b * args.batch_size, (b + 1) * args.batch_size)
            qi = order[rows]
            # Gold is injected ONLY here, as column 0 of the training group.
            di = np.concatenate((fit["labels"][qi][:, None], negatives[rows]), axis=1)
            with ge.amp_context(device, args.precision):
                scores = model(ce.pair_inputs(fit, docs, np.repeat(qi, group), di.ravel(), meta, device))
            loss = F.cross_entropy(scores.view(len(qi), group), torch.zeros(len(qi), dtype=torch.long, device=device))
            require(torch.isfinite(loss).item(), 6)
            size = min(args.grad_accum, batches - (b // args.grad_accum) * args.grad_accum)
            scaler.scale(loss / size).backward()
            state["loss_sum"] += float(loss.detach())
            state["loss_count"] += 1
            if (b + 1) % args.grad_accum == 0 or b + 1 == batches:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                stepped = scaler.get_scale() >= old_scale  # fp16 overflow skips do not advance LR
                if stepped:
                    scheduler.step()
                    state["step"] += 1
                optimizer.zero_grad(set_to_none=True)
                state["cursor"] = b + 1
                if stepped and state["step"] % args.save_every == 0:
                    snapshot()
                    if stop_after is not None and state["step"] >= stop_after:
                        raise Interrupted()
                if stepped and state["step"] % args.log_every == 0:
                    emit(epoch=epoch + 1, step=state["step"], loss=state["loss_sum"] / max(1, state["loss_count"]),
                         elapsed_s=time.monotonic() - started)
        state.update(epoch=epoch + 1, cursor=0, loss_sum=0., loss_count=0)
        snapshot()  # trained epoch is safe before its (long) dev evaluation


def train(args):
    require(args.epochs > 0 and args.batch_size > 0 and args.grad_accum > 0 and args.hard_negatives > 0
            and args.negative_pool >= args.hard_negatives and args.lr > 0 and args.weight_decay >= 0
            and 0 <= args.warmup_ratio < 1 and args.train_limit >= 0 and args.save_every > 0
            and args.log_every > 0 and args.eval_batch_size > 0, 2)
    meta = load_prepared(args)
    device = ge.device_for(args, training=True)
    environment(args)
    ge.seed_all()
    cache = args.run_dir / "prepared"
    fit, dev, docs = (ge.arrays(args, n) for n in ("fit", "dev", "documents"))
    forbidden = ge.arrays(args, "forbidden")["products"]
    directory = args.run_dir / "checkpoints"
    config = {k: getattr(args, k) for k in TRAIN_KEYS}
    state = None
    if args.resume:
        state = load_state(directory / "last.pt", meta["fingerprint"])
        require(state["config"] == config, 7)
        reconcile_best(state, directory / "best.pt", meta["fingerprint"], config)
    else:
        require(not (directory / "last.pt").exists() and not (directory / "best.pt").exists()
                and not (args.run_dir / "selection.json").exists(), 4)
    model = load_relevance(args, device, state["model"] if state else None, args.gradient_checkpointing)

    def export(record, scores, is_best):
        # Reuse the training eval's full dev matrix; no second 800k-pair pass for blending.
        if record["epoch"] == 0:
            export_scores(args.run_dir / "dev_scores_frozen.npz", dev["candidates"], scores, dev["query_ids"],
                          meta["model_files"]["model.safetensors"]["sha256"], meta, args)
        if is_best:
            export_scores(args.run_dir / "dev_scores.npz", dev["candidates"], scores, dev["query_ids"],
                          digest(directory / "best.pt"), meta, args)

    state = run_training(model, fit, dev, docs, forbidden, meta, args, state, directory, device,
                         on_evaluation=export)
    epochs = [h["epoch"] for h in state["history"]]
    require(epochs == list(range(args.epochs + 1)), 7)  # every epoch, incl. frozen 0, evaluated once
    frozen = state["history"][0]
    best = directory / "best.pt"
    # A crash between best.pt and its export can leave a stale/missing file: drop it so
    # blending never pairs scores with the wrong checkpoint (fallback: evaluate).
    exported = args.run_dir / "dev_scores.npz"
    if exported.exists():
        with np.load(exported, allow_pickle=False) as z:
            stale = str(z["checkpoint_sha256"]) != digest(best)
        if stale:
            exported.unlink()
    emit(dev_scores_exported=int(exported.exists()),
         dev_scores_frozen_exported=int((args.run_dir / "dev_scores_frozen.npz").exists()))
    atomic_json(args.run_dir / "selection.json", {
        "version": VERSION, "fingerprint": meta["fingerprint"], "checkpoint_sha256": digest(best),
        "best_epoch": state["best_epoch"], "dev_recall_at_10": state["best_recall"],
        "frozen_dev_recall_at_10": frozen["dev_recall_at_10"], "history": state["history"],
        "selection_metric": "dev_recall_at_10 (epoch 0 = frozen pretrained)", "config": config,
        "fit_only": True, "audit_used": False, "code_hashes": code_hashes()})
    del cache
    emit(training_complete=1, best_epoch=state["best_epoch"], dev_recall_at_10=state["best_recall"])


# ---------------------------------------------------------------- evaluate / predict
def selected(args, meta):
    selection = read_json(args.run_dir / "selection.json") if (args.run_dir / "selection.json").is_file() else None
    require(selection is not None, 7)
    best = args.run_dir / "checkpoints" / "best.pt"
    require(selection["fingerprint"] == meta["fingerprint"] and selection["checkpoint_sha256"] == digest(best), 7)
    return load_state(best, meta["fingerprint"]), selection


def chosen_checkpoint(args, meta):
    """(state or None, digest, best_epoch): best.pt digest, or the pretrained weights digest."""
    if args.checkpoint == "frozen":
        return None, meta["model_files"]["model.safetensors"]["sha256"], -1
    checkpoint, selection = selected(args, meta)
    return checkpoint["model"], selection["checkpoint_sha256"], selection["best_epoch"]


def suffix(args):
    return "" if args.checkpoint == "best" else "_frozen"


def export_scores(path, pool, scores, query_ids, checkpoint_sha, meta, args):
    require(pool.shape == scores.shape and len(query_ids) == len(pool), 7)
    require(np.isfinite(scores[pool >= 0]).all(), 6)
    config = {"max_length": meta["config"]["max_length"], "doc_length": meta["config"]["doc_length"],
              "query_length": meta["query_length"], "candidates": meta["config"]["candidates"],
              "precision": args.precision, "model": MODEL, "revision": REVISION,
              "model_sha256": meta["model_files"]["model.safetensors"]["sha256"], "code_hashes": code_hashes(),
              "prepared_fingerprint": meta["fingerprint"]}
    save_arrays(path, pool=pool, scores=scores, query_ids=query_ids, checkpoint_sha256=np.array(checkpoint_sha),
                data_hashes_json=np.array(json.dumps(meta["source_hashes"], sort_keys=True)),
                scoring_config_json=np.array(json.dumps(config, sort_keys=True)))


def score_split(args, meta, split, device):
    require(args.eval_batch_size > 0 and args.score_chunk > 0, 2)
    state, checkpoint_sha, best_epoch = chosen_checkpoint(args, meta)
    arrays, docs = ge.arrays(args, split), ge.arrays(args, "documents")
    model = load_relevance(args, device, state)
    provenance = {"checkpoint_sha256": checkpoint_sha, "prepared_fingerprint": meta["fingerprint"],
                  "source_hashes": meta["source_hashes"], "code_hashes": code_hashes(), "model_revision": REVISION}
    scores = gx.score_expanded(model, arrays, docs, arrays["candidates"], meta, device, args,
                               args.run_dir / f"scores_{split}{suffix(args)}", provenance)
    export_scores(args.run_dir / f"{split}_scores{suffix(args)}.npz", arrays["candidates"], scores,
                  arrays["query_ids"], checkpoint_sha, meta, args)
    return arrays, scores, checkpoint_sha, best_epoch


def evaluate(args):
    meta = load_prepared(args)
    device = ge.device_for(args)
    environment(args)
    ge.seed_all()
    dev, scores, checkpoint_sha, best_epoch = score_split(args, meta, "dev", device)
    ranked = ce.rerank(dev["candidates"], scores)
    count = meta["config"]["candidates"]
    result = {f"candidate_recall_at_{count}": ce.recall_at(dev["candidates"], dev["labels"], count),
              "sparse_rrf_recall_at_10": ce.recall_at(dev["candidates"], dev["labels"], 10),
              "reranked_recall_at_10": ce.recall_at(ranked, dev["labels"], 10),
              "reranked_recall_at_1": ce.recall_at(ranked, dev["labels"], 1),
              "best_epoch": best_epoch, "frozen": int(args.checkpoint == "frozen"), "queries": len(dev["labels"])}
    atomic_json(args.run_dir / f"dev_metrics{suffix(args)}.json", {
        **result, "checkpoint_sha256": checkpoint_sha,
        "dev_scores_sha256": digest(args.run_dir / f"dev_scores{suffix(args)}.npz")})
    emit(**result)


def predict(args):
    meta = load_prepared(args)
    target = args.run_dir / f"predictions{suffix(args)}.csv"
    require(not target.exists(), 4)
    device = ge.device_for(args)
    environment(args)
    ge.seed_all()
    arrays, scores, checkpoint_sha, _ = score_split(args, meta, "test", device)
    top = ce.rerank(arrays["candidates"], scores)[:, :10]
    _, catalog, _, test, _ = ge.common_data(args, test=True)
    require(arrays["query_ids"].tolist() == [str(r["query_id"]) for r in test]
            and signature([r["query_id"] for r in test]) == meta["order_sha256"]["test"]
            and signature([r["item_id"] for r in catalog]) == meta["order_sha256"]["catalog"], 7)
    ge.write_predictions(target, catalog, test, top)
    atomic_json(args.run_dir / f"prediction_receipt{suffix(args)}.json", {
        "rows": len(test), "columns": 11, "distinct_products_per_row": 10, "csv_sha256": digest(target),
        "test_scores_sha256": digest(args.run_dir / f"test_scores{suffix(args)}.npz"), "checkpoint_sha256": checkpoint_sha,
        "prepared_fingerprint": meta["fingerprint"], "model": MODEL, "revision": REVISION,
        "source_hashes": meta["source_hashes"], "code_hashes": code_hashes(), "gold_injected": False})
    emit(prediction_complete=1, rows=len(test), candidates=arrays["candidates"].shape[1])


# ---------------------------------------------------------------- self-test
def self_test(args):
    """Synthetic only: tiny random BERT, no download, no project data, CPU."""
    from transformers import BertConfig, BertForSequenceClassification
    ge.offline()
    cpu, checks = torch.device("cpu"), 0
    config = BertConfig(vocab_size=600, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                        intermediate_size=32, max_position_embeddings=128, type_vocab_size=2, num_labels=1)

    class Tiny:
        cls_token_id, sep_token_id, pad_token_id = 1, 2, 0

        def __call__(self, texts, **kwargs):
            return {"input_ids": [[int(t) + 10 for t in text.split()] for text in texts]}

    with tempfile.TemporaryDirectory(prefix="cepre_synthetic_") as temporary:
        root = Path(temporary)
        ns = argparse.Namespace(run_dir=root / "run")
        # Pretrained head is preserved exactly; provenance receipt detects tampering.
        torch.manual_seed(0)
        source = BertForSequenceClassification(config)
        source.save_pretrained(model_dir(ns))
        model = load_relevance(ns, cpu)
        require(torch.equal(model.model.classifier.weight, source.classifier.weight)
                and all(p.requires_grad for p in model.parameters()))
        files = {n: file_record(model_dir(ns) / n) for n in ("config.json", "model.safetensors")}
        atomic_json(model_dir(ns) / "download.json", {"model": MODEL, "revision": REVISION, "files": files})
        verify_model(ns)
        with (model_dir(ns) / "config.json").open("a", encoding="utf-8") as handle:
            handle.write(" ")
        try:
            verify_model(ns)
        except ge.ExperimentError as error:
            require(error.code == 3)
        else:
            raise ge.ExperimentError(3)
        checks += 1
        # Pools: label-free RRF of both variants; absent gold stays absent.
        lists = [np.array([[12, 20, 21]]), np.array([[20, 22, 10]])]
        pool, _ = gx.expand(np.zeros((1, 0), np.int32), lists, 5)
        require(pool.tolist() == [[20, 12, 22, 10, 21]] and not np.any(pool == 99))
        checks += 1
        # Reused sparse lists: equal sorted scores with tie-swapped ids pass; other scores fail.
        ids, values = np.array([[1, 2, 3]]), np.array([[.9, .5, .5]])
        require(compare_sparse(np.array([[1, 3, 2]]), values, ids, values) == 0.)
        try:
            compare_sparse(ids, values + .1, ids, values)
        except ge.ExperimentError as error:
            require(error.code == 7)
        else:
            raise ge.ExperimentError(7)
        checks += 1
        # Full synthetic training: frozen eval, gold-in-group, resume mid-epoch == uninterrupted run.
        row = {"reviews": [{"text": " ".join(str(j * 100 + k) for k in range(40))} for j in range(5)]}
        queries = ce.ce_query_tokens([row] * 6, Tiny(), 56, "head-tail")
        docs = {"ids": (500 + np.arange(72, dtype=np.int32)).reshape(24, 3), "len": np.full(24, 3, np.int32)}
        candidates = np.stack([np.roll(np.arange(24), -3 * i)[:10] for i in range(6)]).astype(np.int32)
        fit = {**queries, "candidates": candidates, "labels": np.array([23, 4, 8, 10, 13, 16])}  # 23 not in pool 0
        dev = {k: v[:3] for k, v in fit.items()}
        meta = {"sep_id": 2, "pad_id": 0, "fingerprint": "synthetic"}
        opts = argparse.Namespace(epochs=2, batch_size=2, grad_accum=1, hard_negatives=3, negative_pool=5,
                                  lr=1e-3, weight_decay=.01, warmup_ratio=.1, precision="fp32",
                                  gradient_checkpointing=True, eval_batch_size=7, train_limit=0, save_every=1,
                                  log_every=1000)

        def fresh():
            torch.manual_seed(1)
            m = BertForSequenceClassification(config)
            m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            return Relevance(m)

        ge.seed_all()
        reference = fresh()
        seen = []
        full = run_training(reference, fit, dev, docs, np.array([], np.int64), meta, opts, None,
                            root / "a" / "checkpoints", cpu, on_evaluation=lambda r, sc, b: seen.append((r, sc, b)))
        require([r["epoch"] for r, _, _ in seen] == [0, 1, 2] and seen[0][2] and all(sc.shape == (3, 10) for _, sc, _ in seen))
        require(all(ce.recall_at(ce.rerank(dev["candidates"], sc), dev["labels"], 10) == r["dev_recall_at_10"]
                    for r, sc, _ in seen))
        require([h["epoch"] for h in full["history"]] == [0, 1, 2] and full["step"] == 6)
        # Dev pools are never given gold: query 0 can never be a hit.
        require(all(h["dev_recall_at_10"] <= 2 / 3 + 1e-9 for h in full["history"]))
        ge.seed_all()
        try:
            run_training(fresh(), fit, dev, docs, np.array([], np.int64), meta, opts, None, root / "b" / "checkpoints",
                         cpu, stop_after=4)  # mid epoch 2
        except Interrupted:
            pass
        else:
            raise ge.ExperimentError(7)
        directory = root / "b" / "checkpoints"
        state = load_state(directory / "last.pt", "synthetic")
        require(state["epoch"] == 1 and state["cursor"] == 1 and state["step"] == 4)
        reconcile_best(state, directory / "best.pt", "synthetic", {k: getattr(opts, k) for k in TRAIN_KEYS})
        resumed_model = fresh()
        resumed_model.load_state_dict(state["model"])
        resumed = run_training(resumed_model, fit, dev, docs, np.array([], np.int64), meta, opts, state, directory, cpu)
        require(all(torch.equal(a, b) for a, b in zip(reference.state_dict().values(), resumed_model.state_dict().values())))
        require(resumed["history"] == full["history"] and resumed["best_epoch"] == full["best_epoch"])
        manifest = read_json(root / "b" / "checkpoint_manifest.json")
        require(set(manifest["files"]) == {"checkpoints/best.pt", "checkpoints/last.pt"}
                and manifest["step"] == 6 and manifest["epoch"] == 2
                and all(manifest["files"][f"checkpoints/{n}"] == file_record(directory / n) for n in ("best.pt", "last.pt")))
        checks += 1
        # Crash right after the frozen baseline's best.pt, before last.pt: last.pt is the initial
        # state (empty history). Resume must restore the epoch-0 record, not re-train or misreport.
        global save_checkpoint
        original = save_checkpoint

        def crashing(directory, name, payload, state):
            original(directory, name, payload, state)
            if name == "best.pt":
                raise Interrupted()

        save_checkpoint = crashing
        ge.seed_all()
        try:
            run_training(fresh(), fit, dev, docs, np.array([], np.int64), meta, opts, None,
                         root / "c" / "checkpoints", cpu)
        except Interrupted:
            pass
        else:
            raise ge.ExperimentError(7)
        finally:
            save_checkpoint = original
        directory = root / "c" / "checkpoints"
        state = load_state(directory / "last.pt", "synthetic")
        require(state["epoch"] == 0 and state["evaluated"] == -1 and state["history"] == [])
        reconcile_best(state, directory / "best.pt", "synthetic", {k: getattr(opts, k) for k in TRAIN_KEYS})
        require(state["evaluated"] == 0 and state["history"] == full["history"][:1] and state["best_epoch"] == 0)
        crashed_model = fresh()
        crashed_model.load_state_dict(state["model"])
        after = run_training(crashed_model, fit, dev, docs, np.array([], np.int64), meta, opts, state, directory, cpu)
        require(after["history"] == full["history"] and [h["epoch"] for h in after["history"]] == [0, 1, 2])
        require(all(torch.equal(a, b) for a, b in zip(reference.state_dict().values(),
                                                      crashed_model.state_dict().values())))
        checks += 1
        # Category-blend export: scalar provenance fields, no tokens, loads without pickle.
        export_meta = {"config": {"max_length": 512, "doc_length": 160, "candidates": 10}, "query_length": 351,
                       "model_files": {"model.safetensors": {"sha256": "m"}}, "fingerprint": "synthetic",
                       "source_hashes": {"catalog.json": "c", "train_gold.json": "t", "test_queries.json": "q"}}
        export_scores(root / "dev_scores.npz", candidates[:3], np.ones((3, 10), np.float32),
                      np.array(["Q0", "Q1", "Q2"]), "sha", export_meta, argparse.Namespace(precision="fp16"))
        with np.load(root / "dev_scores.npz", allow_pickle=False) as z:
            require(set(z.files) == {"pool", "scores", "query_ids", "checkpoint_sha256", "data_hashes_json",
                                     "scoring_config_json"} and z["query_ids"].tolist() == ["Q0", "Q1", "Q2"])
            require(str(z["checkpoint_sha256"]) == "sha" and json.loads(str(z["data_hashes_json"]))["catalog.json"] == "c")
            require(json.loads(str(z["scoring_config_json"]))["precision"] == "fp16" and z["pool"].shape == (3, 10))
        # Crash window: best.pt newer than last.pt is adopted; missing best only before any eval.
        stale = {"best_recall": -1., "best_epoch": -1, "evaluated": 0, "history": []}
        reconcile_best(stale, directory / "best.pt", "synthetic", {k: getattr(opts, k) for k in TRAIN_KEYS})
        require(stale["best_epoch"] == full["best_epoch"] and stale["evaluated"] >= full["best_epoch"])
        try:
            reconcile_best({"best_recall": .3, "best_epoch": 0, "evaluated": 0}, root / "missing.pt", "synthetic", {})
        except ge.ExperimentError as error:
            require(error.code == 7)
        else:
            raise ge.ExperimentError(7)
        checks += 1
        for bad in ((root / "data" / "x"), (root / "s" / "x")):
            try:
                check_paths(argparse.Namespace(data_dir=root / "data", run_dir=bad, reuse_sparse=root / "s"))
            except ge.ExperimentError as error:
                require(error.code == 2)
            else:
                raise ge.ExperimentError(2)
        check_paths(argparse.Namespace(data_dir=root / "data", run_dir=root / "x", reuse_sparse=root / "s"))
        checks += 1
    emit(self_test_passed=1, checks=checks)


# ---------------------------------------------------------------- CLI
def check_paths(args):
    inside = lambda a, b: a == b or b in a.parents
    blocked = [args.data_dir] + [ROOT / n for n in ("cache", "output", "models", ".git")]
    if args.reuse_sparse is not None:
        blocked.append(args.reuse_sparse)
        require(not inside(args.reuse_sparse, args.run_dir), 2)
    require(not any(inside(args.run_dir, p) for p in blocked), 2)


def parser_for():
    parser = ge.NumericParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    def paths(p, suppress=False):
        default = lambda value: argparse.SUPPRESS if suppress else value
        p.add_argument("--data-dir", type=Path, default=default(Path(os.environ.get(
            "PROJECT_DATA", ROOT.parent / "project_release" / "project_release"))))
        p.add_argument("--run-dir", type=Path, default=default(ROOT / "gpu_runs" / "ce_pretrained_seed42"))
        p.add_argument("--reuse-sparse", type=Path, default=default(None))

    def gpu(p):
        p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
        p.add_argument("--precision", choices=("fp16", "bf16", "fp32"), default="fp16")
        p.add_argument("--eval-batch-size", type=int, default=200, help="pairs per forward call")

    paths(parser)
    commands = parser.add_subparsers(dest="command", required=True, parser_class=ge.NumericParser)
    p = commands.add_parser("download-model", help="pinned model download only; no data read")
    paths(p, True)
    p.set_defaults(func=download_model)
    p = commands.add_parser("prepare", help="CPU: sparse RRF pools for fit/dev/test and joint tokens")
    paths(p, True)
    p.add_argument("--k", type=int, default=400)
    p.add_argument("--candidates", type=int, default=400)
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--doc-length", type=int, default=160)
    p.add_argument("--truncation", choices=("head-tail", "head"), default="head-tail")
    p.set_defaults(func=prepare)
    p = commands.add_parser("train", help="frozen dev eval, then listwise fine-tuning; dev R@10 selection")
    paths(p, True)
    gpu(p)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=4, help="queries per microbatch (x8 pairs)")
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--hard-negatives", type=int, default=7)
    p.add_argument("--negative-pool", type=int, default=30)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--weight-decay", type=float, default=.01)
    p.add_argument("--warmup-ratio", type=float, default=.1)
    p.add_argument("--train-limit", type=int, default=0, help="0 = all 16,000 fit queries")
    p.add_argument("--save-every", type=int, default=100, help="optimizer steps between last.pt saves")
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--resume", action="store_true")
    p.set_defaults(func=train)
    for name, func, help_text in (("evaluate", evaluate, "dev only, resumable shards"),
                                  ("predict", predict, "test rerank, verified CSV")):
        p = commands.add_parser(name, help=help_text)
        paths(p, True)
        gpu(p)
        p.add_argument("--score-chunk", type=int, default=512, help="queries per resumable score shard")
        p.add_argument("--checkpoint", choices=("best", "frozen"), default="best",
                       help="selected best.pt, or the pretrained weights (no training needed)")
        p.set_defaults(func=func)
    p = commands.add_parser("self-test", help="synthetic CPU checks; no data, no download")
    paths(p, True)
    p.set_defaults(func=self_test)
    return parser


def main(argv=None):
    try:
        args = parser_for().parse_args(argv)
        for name in ("data_dir", "run_dir", "reuse_sparse"):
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
