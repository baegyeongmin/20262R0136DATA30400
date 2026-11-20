"""Second-stage cross-encoder reranker for the Colab retrieval run (no score claimed).

CLI (path flags may precede or follow the subcommand)::

    python gpu_crossencoder.py self-test
    python gpu_crossencoder.py --data-dir D --retrieval-run R --run-dir X prepare
    python gpu_crossencoder.py --data-dir D --retrieval-run R --run-dir X train [--resume]
    python gpu_crossencoder.py --data-dir D --retrieval-run R --run-dir X evaluate
    python gpu_crossencoder.py --data-dir D --retrieval-run R --run-dir X predict

R is a finished gpu_experiment.py run (prepared.json, model/, selection.json,
checkpoints/best.pt). R is only read and hash-verified, never written. X must be a
new directory outside R, the data directory and legacy cache/output/models/.git.

Model: the SAME pinned MS MARCO MiniLM (R/model, verified against its download
receipt) plus a scalar linear head on the mean-pooled joint sequence. No new
pretrained checkpoint is introduced. Every encoder parameter is trainable; the
unused BERT pooler gets no gradient.

prepare: loads R's dev-selected first-stage checkpoint. For fit and dev queries it
searches all 50,000 products with (a) that dense encoder and (b) catalog-fitted
TF-IDF, and fuses both top-k lists by reciprocal rank (offset 30, ties go to the
lower catalog index). The top --candidates of the union are saved with their ids,
dense, lexical and fused scores. The gold item is never inserted. Fit candidates
come from a first stage that was trained on those fit queries (in-sample), so
they are used only as negatives. Training negatives exclude the gold item and all
dev/audit gold products. Joint input: [CLS] r1 [SEP] .. r5 [SEP] doc [SEP],
with token types 0/1, total <= --max-length (512 max). Each of the five reviews
gets floor((L-6)/5) tokens, where L = max_length - doc_length - 1 (gpu_experiment
query packing, head+tail truncation by default).

train: listwise softmax cross-entropy over 1 positive + --hard-negatives sampled
from the top --negative-pool non-gold candidates. Uses AMP (fp16 default; T4
lacks bf16), gradient checkpointing and accumulation. After every epoch, dev is
reranked and best.pt is chosen by dev reranked Recall@10 (ties keep the earlier
epoch). evaluate reports dev candidate_recall_at_<C>, first_stage_recall_at_10
and reranked_recall_at_10/1. There is no audit command: audit is never scored
or tuned here. predict builds test candidates the same way, reranks with best.pt
and writes a verified 10-product CSV (refuses to overwrite).

Limits: one GPU. --resume restarts at the last completed epoch, so an interrupted
epoch is redone. Scoring costs C pairs per query (2,000 x C on dev every epoch).
prepare/predict hold the catalog, TF-IDF and dense matrices in RAM. Base models
stay fit-only; there is no refit on dev/audit labels. Edit this file and use a
new X rather than reusing artifacts across code changes; receipts record hashes.

Stdout is JSON with numeric values only. Error codes match gpu_experiment.py:
1 unexpected, 2 invalid CLI/config, 3 missing/mismatched inputs, 4 overwrite
refused, 5 no CUDA, 6 nonfinite values, 7 checkpoint/run mismatch.
"""

from __future__ import annotations

import argparse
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
from gpu_experiment import atomic_json, digest, emit, read_json, require, save_arrays, signature

VERSION = 1
SEED = ge.SEED
OFFSET = 30
ROOT = Path(__file__).resolve().parent
TRAIN_KEYS = ("epochs", "batch_size", "grad_accum", "hard_negatives", "negative_pool", "lr",
              "weight_decay", "warmup_ratio", "precision", "gradient_checkpointing",
              "eval_batch_size", "train_limit")


def code_hashes():
    return {name: digest(ROOT / name) for name in (Path(__file__).name, "gpu_experiment.py", "common.py")}


def environment(args):
    import transformers
    path = args.run_dir / "environment.json"
    value = read_json(path) if path.exists() else {"executions": []}
    value["executions"].append({
        "command": args.command, "time": time.time(), "torch": torch.__version__,
        "transformers": transformers.__version__, "cuda": torch.version.cuda,
        "gpu": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "precision": getattr(args, "precision", None), "code_hashes": code_hashes()})
    atomic_json(path, value)


def retrieval(args):
    """Verify and load the first-stage run without writing to it."""
    rargs = argparse.Namespace(data_dir=args.data_dir, run_dir=args.retrieval_run, download_model=False)
    rmeta = ge.prepared(rargs)
    checkpoint, selection = ge.selected_checkpoint(rargs, rmeta)
    return rargs, rmeta, checkpoint, selection


# ---------------------------------------------------------------- candidates
def lexical_index(common, catalog):
    # Same catalog-only TF-IDF settings as gpu_experiment.mine_negatives.
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize
    vectorizer = TfidfVectorizer(lowercase=True, strip_accents="unicode", ngram_range=(1, 2),
                                 min_df=1, max_df=.95, max_features=300000, sublinear_tf=True,
                                 dtype=np.float32)
    documents = vectorizer.fit_transform([common.product_text(r) for r in catalog])
    titles = vectorizer.transform([str(r.get("title", "")) for r in catalog])
    return vectorizer, normalize(documents + .5 * titles).T.tocsr()


def dense_search(queries, documents, k, device, batch_size=64):
    docs = torch.as_tensor(documents, device=device, dtype=torch.float32)
    ids = np.empty((len(queries), k), dtype=np.int32)
    values = np.empty((len(queries), k), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(queries), batch_size):
            scores = torch.as_tensor(queries[start:start + batch_size], device=device,
                                     dtype=torch.float32) @ docs.T
            require(torch.isfinite(scores).all().item(), 6)
            v, i = torch.sort(scores, dim=1, descending=True, stable=True)
            ids[start:start + len(v)] = i[:, :k].cpu().numpy()
            values[start:start + len(v)] = v[:, :k].cpu().numpy()
    return ids, values


def fuse_candidates(lexical_ids, dense_ids, count):
    """Reciprocal-rank union of two full-catalog top-k lists; no label input."""
    ids = np.empty((len(lexical_ids), count), dtype=np.int32)
    fused = np.empty((len(lexical_ids), count), dtype=np.float32)
    for i in range(len(lexical_ids)):
        score = {}
        for ranked in (lexical_ids[i], dense_ids[i]):
            for rank, doc in enumerate(ranked.tolist()):
                score[doc] = score.get(doc, 0.) + 1. / (OFFSET + rank + 1)
        docs = np.fromiter(score, dtype=np.int64, count=len(score))
        values = np.array([score[d] for d in docs.tolist()])
        require(len(docs) >= count, 2)
        order = np.lexsort((docs, -values))[:count]
        ids[i], fused[i] = docs[order], values[order]
    return ids, fused


def build_candidates(common, rows, qemb, demb, vectorizer, lexical, config, device):
    dense_ids, _ = dense_search(qemb, demb, config["k_dense"], device)
    n, count = len(rows), config["candidates"]
    out = {"candidates": np.empty((n, count), np.int32), "first_score": np.empty((n, count), np.float32),
           "lexical_score": np.empty((n, count), np.float32), "dense_score": np.empty((n, count), np.float32)}
    for start in range(0, n, 32):
        end = min(n, start + 32)
        scores = (vectorizer.transform([common.query_text(r) for r in rows[start:end]]) @ lexical).toarray()
        lexical_ids, _ = common.topk(scores, config["k_lexical"])  # all 50,000 columns
        ids, fused = fuse_candidates(lexical_ids, dense_ids[start:end], count)
        out["candidates"][start:end], out["first_score"][start:end] = ids, fused
        out["lexical_score"][start:end] = np.take_along_axis(scores, ids, 1)
        out["dense_score"][start:end] = np.einsum("bd,bcd->bc", qemb[start:end], demb[ids])
    require(all(np.isfinite(v).all() for k, v in out.items() if k != "candidates"), 6)
    return out


# ---------------------------------------------------------------- joint input
def ce_query_tokens(rows, tokenizer, length, policy):
    ids = np.full((len(rows), length), tokenizer.pad_token_id, dtype=np.int32)
    lengths = np.empty(len(rows), dtype=np.int32)
    for j, row in enumerate(rows):
        packed = ge.query_ids(row, tokenizer, length, policy)  # [CLS] five equal budgets, each + [SEP]
        ids[j, :len(packed)], lengths[j] = packed, len(packed)
    return {"q_ids": ids, "q_len": lengths}


def ce_doc_tokens(catalog, tokenizer, length, common):
    ids = np.full((len(catalog), length), tokenizer.pad_token_id, dtype=np.int32)
    lengths = np.empty(len(catalog), dtype=np.int32)
    for start in range(0, len(catalog), 256):
        packed = tokenizer([common.product_text(r) for r in catalog[start:start + 256]],
                           add_special_tokens=False, truncation=True, max_length=length,
                           verbose=False)["input_ids"]
        for j, tokens in enumerate(packed, start):
            ids[j, :len(tokens)], lengths[j] = tokens, len(tokens)
    return {"ids": ids, "len": lengths}


def pair_inputs(queries, docs, qi, di, meta, device):
    ql, dl = queries["q_len"][qi], docs["len"][di]
    width = int((ql + dl).max()) + 1
    ids = np.full((len(qi), width), meta["pad_id"], dtype=np.int64)
    types = np.zeros((len(qi), width), dtype=np.int64)
    mask = np.zeros((len(qi), width), dtype=np.int64)
    for p, (a, b, n, m) in enumerate(zip(qi, di, ql, dl)):
        ids[p, :n] = queries["q_ids"][a, :n]
        ids[p, n:n + m] = docs["ids"][b, :m]
        ids[p, n + m] = meta["sep_id"]
        types[p, n:n + m + 1] = 1
        mask[p, :n + m + 1] = 1
    as_tensor = lambda x: torch.as_tensor(x, device=device)
    return {"input_ids": as_tensor(ids), "token_type_ids": as_tensor(types), "attention_mask": as_tensor(mask)}


class CrossEncoder(torch.nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.head = torch.nn.Linear(encoder.config.hidden_size, 1)
        self.types = getattr(encoder.config, "type_vocab_size", 1) >= 2

    def forward(self, inputs):
        if not self.types:
            inputs = {k: v for k, v in inputs.items() if k != "token_type_ids"}
        hidden = self.encoder(**inputs).last_hidden_state
        mask = inputs["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
        return self.head(pooled).float().squeeze(-1)


def load_model(rargs, device, state=None, checkpointing=False):
    model = CrossEncoder(ge.encoder_for(rargs, device, None, checkpointing)).to(device)
    if state is not None:
        model.load_state_dict(state, strict=True)
    return model


def score_candidates(model, queries, docs, candidates, meta, device, args):
    model.eval()
    n, count = candidates.shape
    # Flatten all (query, candidate) pairs so every forward call has <= eval_batch_size pairs.
    qi, di = np.repeat(np.arange(n), count), candidates.ravel()
    out = np.empty(n * count, dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(qi), args.eval_batch_size):
            end = start + args.eval_batch_size
            inputs = pair_inputs(queries, docs, qi[start:end], di[start:end], meta, device)
            with ge.amp_context(device, args.precision):
                values = model(inputs).float().cpu().numpy()
            require(np.isfinite(values).all(), 6)
            out[start:start + len(values)] = values
    return out.reshape(n, count)


def rerank(candidates, scores):
    # Stable: equal scores keep the first-stage order.
    return np.take_along_axis(candidates, np.argsort(-scores, axis=1, kind="stable"), 1)


def recall_at(ranked, labels, k):
    return float(np.mean(np.any(ranked[:, :k] == labels[:, None], axis=1)))


def sample_negatives(candidates, gold, forbidden, count, pool, rng, catalog_size):
    blocked = set(np.asarray(forbidden).tolist())
    bad = np.isin(candidates, forbidden) | (candidates == gold[:, None])
    result = np.empty((len(candidates), count), dtype=np.int32)
    for i in range(len(candidates)):
        valid = candidates[i][~bad[i]][:max(pool, count)].tolist()
        while len(valid) < count:  # rare: too few eligible candidates
            x = int(rng.integers(catalog_size))
            if x != gold[i] and x not in blocked and x not in valid:
                valid.append(x)
        result[i] = rng.choice(valid, count, replace=False)
    return result


# ---------------------------------------------------------------- commands
def prepare(args):
    count = args.candidates
    qlen = args.max_length - args.doc_length - 1
    require(10 <= count <= args.k_lexical + args.k_dense and args.k_lexical > 0 and args.k_dense > 0
            and args.doc_length >= 8 and qlen >= 11 and args.max_length <= 512
            and args.encode_batch_size > 0, 2)
    manifest = args.run_dir / "prepared.json"
    require(not manifest.exists(), 4)
    rargs, rmeta, rcheckpoint, rselection = retrieval(args)
    require(args.max_length <= read_json(ge.model_dir(rargs) / "config.json")["max_position_embeddings"], 2)
    device = ge.device_for(args)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    environment(args)
    ge.seed_all()
    common, catalog, train, _, splits = ge.common_data(args)
    fit, dev, audit = splits
    require(signature([s.tolist() for s in splits]) == rmeta["split_hash"], 7)
    labels = common.gold_indices(catalog, train)
    tokenizer = ge.tokenizer_for(rargs)
    cache = args.run_dir / "prepared"
    cache.mkdir(exist_ok=True)
    config = {"k_lexical": args.k_lexical, "k_dense": args.k_dense, "candidates": count,
              "max_length": args.max_length, "doc_length": args.doc_length, "truncation": args.truncation}
    encoder = ge.encoder_for(rargs, device, rcheckpoint)
    demb = ge.encode(encoder, ge.arrays(rargs, "documents"), device, args.encode_batch_size, args.precision)
    vectorizer, lexical = lexical_index(common, catalog)
    save_arrays(cache / "documents.npz", **ce_doc_tokens(catalog, tokenizer, args.doc_length, common))
    metrics = {}
    for tag, indices in (("fit", fit), ("dev", dev)):
        tokens = ge.arrays(rargs, tag)
        require(np.array_equal(tokens["labels"], labels[indices]), 7)
        qemb = ge.encode(encoder, tokens, device, args.encode_batch_size, args.precision)
        rows = [train[int(i)] for i in indices]
        out = build_candidates(common, rows, qemb, demb, vectorizer, lexical, config, device)
        out.update(ce_query_tokens(rows, tokenizer, qlen, args.truncation))
        save_arrays(cache / (tag + ".npz"), **out, labels=labels[indices])
        metrics[f"{tag}_candidate_recall_at_{count}"] = recall_at(out["candidates"], labels[indices], count)
        metrics[f"{tag}_first_stage_recall_at_10"] = recall_at(out["candidates"], labels[indices], 10)
        emit(split_prepared=1 if tag == "fit" else 2, queries=len(rows), **{
            k: v for k, v in metrics.items() if k.startswith(tag)})
    save_arrays(cache / "forbidden.npz", products=np.unique(labels[np.concatenate((dev, audit))]))
    meta = {"version": VERSION, "seed": SEED, "model": ge.MODEL, "revision": ge.REVISION,
            "retrieval_fingerprint": rmeta["fingerprint"],
            "retrieval_checkpoint_sha256": rselection["checkpoint_sha256"],
            "retrieval_best_epoch": rselection["best_epoch"], "split_hash": rmeta["split_hash"],
            "config": config, "query_length": qlen, "sep_id": int(tokenizer.sep_token_id),
            "pad_id": int(tokenizer.pad_token_id), "source_hashes": ge.source_hashes(args),
            "code_hashes": code_hashes(), "metrics": metrics, "catalog_count": len(catalog),
            "gold_injected": False, "audit_prepared": False,
            "fit_negatives_exclude": "own gold and all dev/audit gold products",
            "artifacts": {p.name: digest(p) for p in sorted(cache.glob("*.npz"))}}
    meta["fingerprint"] = signature(meta)
    atomic_json(manifest, meta)
    emit(prepared=1, catalog=len(catalog), candidates=count, max_length=args.max_length)


def load_prepared(args):
    path = args.run_dir / "prepared.json"
    require(path.is_file())
    meta = read_json(path)
    fingerprint = meta.pop("fingerprint")
    require(signature(meta) == fingerprint and meta["version"] == VERSION)
    meta["fingerprint"] = fingerprint
    # Artifacts are only valid for the exact code that built them (checked before any data IO).
    require(meta["code_hashes"] == code_hashes(), 7)
    r = retrieval(args)
    require(r[1]["fingerprint"] == meta["retrieval_fingerprint"]
            and r[3]["checkpoint_sha256"] == meta["retrieval_checkpoint_sha256"], 7)
    require(meta["source_hashes"] == ge.source_hashes(args))
    for name, expected in meta["artifacts"].items():
        require(digest(args.run_dir / "prepared" / name) == expected)
    return meta, r


def load_state(path, meta):
    require(path.is_file(), 7)
    value = torch.load(path, map_location="cpu", weights_only=False)  # own run files only
    require(value["version"] == VERSION and value["fingerprint"] == meta["fingerprint"], 7)
    return value


def reconcile_best(state, best, meta, config):
    """best.pt is written before last.pt, so after a crash it may be newer than last.pt.
    Adopt its score/epoch so a replayed epoch only replaces it when strictly better."""
    if not best.is_file():
        require(state["best_recall"] < 0, 7)  # only valid before any epoch finished
        return
    saved = load_state(best, meta)
    require(saved["config"] == config and saved["dev_recall_at_10"] >= state["best_recall"], 7)
    state["best_recall"], state["best_epoch"] = saved["dev_recall_at_10"], saved["epoch"]


def train(args):
    require(args.epochs > 0 and args.batch_size > 0 and args.grad_accum > 0 and args.hard_negatives > 0
            and args.negative_pool >= args.hard_negatives and args.lr > 0 and args.weight_decay >= 0
            and 0 <= args.warmup_ratio < 1 and args.train_limit >= 0 and args.log_every > 0
            and args.eval_batch_size > 0, 2)
    meta, (rargs, *_) = load_prepared(args)
    device = ge.device_for(args, training=True)
    environment(args)
    ge.seed_all()
    docs, fit, dev = ge.arrays(args, "documents"), ge.arrays(args, "fit"), ge.arrays(args, "dev")
    forbidden = ge.arrays(args, "forbidden")["products"]
    config = {k: getattr(args, k) for k in TRAIN_KEYS}
    directory = args.run_dir / "checkpoints"
    last, best = directory / "last.pt", directory / "best.pt"
    state = None
    if args.resume:
        state = load_state(last, meta)
        require(state["config"] == config, 7)
        reconcile_best(state, best, meta, config)
    else:
        require(not last.exists() and not best.exists() and not (args.run_dir / "selection.json").exists(), 4)
    model = load_model(rargs, device, state["model"] if state else None, args.gradient_checkpointing)
    require(all(p.requires_grad for p in model.parameters()), 7)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_queries = len(fit["labels"])
    n = min(args.train_limit, total_queries) if args.train_limit else total_queries
    batches = math.ceil(n / args.batch_size)
    total_steps = math.ceil(batches / args.grad_accum) * args.epochs
    warmup = int(total_steps * args.warmup_ratio)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: (s + 1) / max(1, warmup) if s < warmup
                                                  else max(0., (total_steps - s) / max(1, total_steps - warmup)))
    scaler = torch.amp.GradScaler("cuda", enabled=args.precision == "fp16")
    if state:
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        ge.restore_rng(state["rng"])
    else:
        state = {"version": VERSION, "fingerprint": meta["fingerprint"], "config": config, "epoch": 0,
                 "step": 0, "best_recall": -1., "best_epoch": 0, "history": []}
        # Resumable epoch-0 state exists before any best.pt can be written.
        state.update(model=model.state_dict(), optimizer=optimizer.state_dict(),
                     scheduler=scheduler.state_dict(), scaler=scaler.state_dict(), rng=ge.rng_state())
        ge.save_checkpoint(last, state)
    group = 1 + args.hard_negatives
    started = time.monotonic()
    for epoch in range(state["epoch"], args.epochs):
        rng = np.random.default_rng(SEED + 1000 + epoch)
        order = rng.permutation(total_queries)[:n]
        negatives = sample_negatives(fit["candidates"][order], fit["labels"][order], forbidden,
                                     args.hard_negatives, args.negative_pool, rng, len(docs["len"]))
        model.train()
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for b in range(batches):
            rows = slice(b * args.batch_size, (b + 1) * args.batch_size)
            qi = order[rows]
            di = np.concatenate((fit["labels"][qi][:, None], negatives[rows]), axis=1)  # positive first
            with ge.amp_context(device, args.precision):
                scores = model(pair_inputs(fit, docs, np.repeat(qi, group), di.ravel(), meta, device))
            loss = F.cross_entropy(scores.view(len(qi), group), torch.zeros(len(qi), dtype=torch.long, device=device))
            require(torch.isfinite(loss).item(), 6)
            size = min(args.grad_accum, batches - (b // args.grad_accum) * args.grad_accum)
            scaler.scale(loss / size).backward()
            losses.append(float(loss.detach()))
            if (b + 1) % args.grad_accum == 0 or b + 1 == batches:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= old_scale:  # fp16 overflow skips do not advance LR
                    scheduler.step()
                    state["step"] += 1
                optimizer.zero_grad(set_to_none=True)
                if state["step"] % args.log_every == 0:
                    emit(epoch=epoch + 1, step=state["step"], loss=float(np.mean(losses[-50:])),
                         elapsed_s=time.monotonic() - started)
        ranked = rerank(dev["candidates"], score_candidates(model, dev, docs, dev["candidates"], meta, device, args))
        record = {"epoch": epoch + 1, "loss": float(np.mean(losses)),
                  "dev_reranked_recall_at_10": recall_at(ranked, dev["labels"], 10),
                  "dev_reranked_recall_at_1": recall_at(ranked, dev["labels"], 1)}
        state["history"].append(record)
        if record["dev_reranked_recall_at_10"] > state["best_recall"]:
            state["best_recall"], state["best_epoch"] = record["dev_reranked_recall_at_10"], epoch + 1
            ge.save_checkpoint(best, {"version": VERSION, "fingerprint": meta["fingerprint"],
                                      "model": model.state_dict(), "epoch": epoch + 1,
                                      "dev_recall_at_10": state["best_recall"], "config": config})
        state.update(epoch=epoch + 1, model=model.state_dict(), optimizer=optimizer.state_dict(),
                     scheduler=scheduler.state_dict(), scaler=scaler.state_dict(), rng=ge.rng_state())
        ge.save_checkpoint(last, state)
        atomic_json(args.run_dir / "history.json", state["history"])
        emit(**record, best_dev_reranked_recall_at_10=state["best_recall"])
    require(best.is_file(), 7)
    atomic_json(args.run_dir / "selection.json", {
        "version": VERSION, "fingerprint": meta["fingerprint"], "checkpoint_sha256": digest(best),
        "best_epoch": state["best_epoch"], "dev_reranked_recall_at_10": state["best_recall"],
        "dev_first_stage_recall_at_10": meta["metrics"]["dev_first_stage_recall_at_10"],
        "selection_metric": "dev_reranked_recall_at_10", "config": config, "fit_only": True,
        "audit_used": False, "code_hashes": code_hashes()})
    emit(training_complete=1, best_epoch=state["best_epoch"], dev_reranked_recall_at_10=state["best_recall"])


def selected(args, meta):
    path = args.run_dir / "selection.json"
    require(path.is_file(), 7)
    selection = read_json(path)
    best = args.run_dir / "checkpoints" / "best.pt"
    require(selection["fingerprint"] == meta["fingerprint"] and selection["checkpoint_sha256"] == digest(best), 7)
    return load_state(best, meta), selection


def evaluate(args):
    meta, (rargs, *_) = load_prepared(args)
    checkpoint, selection = selected(args, meta)
    device = ge.device_for(args)
    environment(args)
    ge.seed_all()
    docs, dev = ge.arrays(args, "documents"), ge.arrays(args, "dev")
    model = load_model(rargs, device, checkpoint["model"])
    scores = score_candidates(model, dev, docs, dev["candidates"], meta, device, args)
    ranked = rerank(dev["candidates"], scores)
    count = meta["config"]["candidates"]
    result = {f"candidate_recall_at_{count}": recall_at(dev["candidates"], dev["labels"], count),
              "first_stage_recall_at_10": recall_at(dev["candidates"], dev["labels"], 10),
              "reranked_recall_at_10": recall_at(ranked, dev["labels"], 10),
              "reranked_recall_at_1": recall_at(ranked, dev["labels"], 1),
              "queries": len(dev["labels"]), "catalog": meta["catalog_count"], "best_epoch": selection["best_epoch"]}
    np.save(args.run_dir / "dev_scores.npy", scores)
    atomic_json(args.run_dir / "dev_metrics.json", {**result, "checkpoint_sha256": selection["checkpoint_sha256"]})
    emit(**result)


def predict(args):
    meta, (rargs, rmeta, rcheckpoint, _) = load_prepared(args)
    checkpoint, selection = selected(args, meta)
    target = args.run_dir / "predictions.csv"
    require(not target.exists(), 4)
    require(args.encode_batch_size > 0 and args.eval_batch_size > 0, 2)
    device = ge.device_for(args)
    environment(args)
    ge.seed_all()
    common, catalog, _, test, splits = ge.common_data(args, test=True)
    require(signature([s.tolist() for s in splits]) == meta["split_hash"], 7)
    tokenizer = ge.tokenizer_for(rargs)
    first = rmeta["tokenization"]
    encoder = ge.encoder_for(rargs, device, rcheckpoint)
    demb = ge.encode(encoder, ge.arrays(rargs, "documents"), device, args.encode_batch_size, args.precision)
    qemb = ge.encode(encoder, ge.tokenize_rows(test, tokenizer, first["query_length"], first["truncation"], common),
                     device, args.encode_batch_size, args.precision)
    del encoder
    if device.type == "cuda":
        torch.cuda.empty_cache()
    vectorizer, lexical = lexical_index(common, catalog)
    out = build_candidates(common, test, qemb, demb, vectorizer, lexical, meta["config"], device)
    out.update(ce_query_tokens(test, tokenizer, meta["query_length"], meta["config"]["truncation"]))
    save_arrays(args.run_dir / "test_candidates.npz", **out)
    model = load_model(rargs, device, checkpoint["model"])
    scores = score_candidates(model, out, ge.arrays(args, "documents"), out["candidates"], meta, device, args)
    ranked = rerank(out["candidates"], scores)
    ge.write_predictions(target, catalog, test, ranked[:, :10])
    atomic_json(args.run_dir / "prediction_receipt.json", {
        "rows": len(test), "columns": 11, "distinct_products_per_row": 10, "catalog_count": len(catalog),
        "checkpoint_sha256": selection["checkpoint_sha256"], "csv_sha256": digest(target),
        "test_sha256": digest(args.data_dir / "test_queries.json"), "source_hashes": meta["source_hashes"],
        "retrieval_checkpoint_sha256": meta["retrieval_checkpoint_sha256"], "fingerprint": meta["fingerprint"],
        "code_hashes": code_hashes(), "fit_only": True, "gold_injected": False})
    emit(prediction_complete=1, rows=len(test), columns=11, catalog=len(catalog))


# ---------------------------------------------------------------- self-test
def self_test(args):
    """Synthetic only: no project data, no model download, CPU."""
    ge.offline()
    ge.seed_all()
    cpu, checks = torch.device("cpu"), 0
    # Full 50,000-row dense search finds a winner at the LAST catalog index.
    docs = np.zeros((50000, 3), np.float32)
    docs[:, 0] = 1
    docs[-1] = [0, 1, 0]
    ids, _ = dense_search(np.array([[0, 1, 0]], np.float32), docs, 3, cpu)
    require(ids[0, 0] == 49999)
    checks += 1
    fused, first = fuse_candidates(np.array([[5, 1, 2]]), np.array([[49999, 5, 3]]), 4)
    require(fused[0].tolist() == [5, 49999, 1, 2] and first[0, 0] > first[0, 1])
    # No gold injection: a gold item absent from the union stays a miss.
    require(recall_at(fused, np.array([7]), 4) == 0. and recall_at(fused, np.array([2]), 4) == 1.)
    checks += 1

    class Tiny:
        cls_token_id, sep_token_id, pad_token_id = 1, 2, 0

        def __call__(self, texts, **kwargs):
            return {"input_ids": [[int(t) + 10 for t in text.split()] for text in texts]}

    row = {"reviews": [{"text": " ".join(str(j * 100 + k) for k in range(40))} for j in range(5)]}
    queries = ce_query_tokens([row], Tiny(), 56, "head-tail")
    require(queries["q_len"][0] == 56 and queries["q_ids"][0].tolist().count(2) == 5)
    small = {"ids": np.array([[7, 8, 9, 0], [11, 0, 0, 0]], np.int32), "len": np.array([3, 1], np.int32)}
    meta = {"sep_id": 2, "pad_id": 0}
    inputs = pair_inputs(queries, small, np.array([0, 0]), np.array([0, 1]), meta, cpu)
    require(tuple(inputs["input_ids"].shape) == (2, 60))
    require(inputs["input_ids"][0].tolist() == queries["q_ids"][0].tolist() + [7, 8, 9, 2])
    require(inputs["token_type_ids"][0].tolist() == [0] * 56 + [1] * 4)
    require(inputs["attention_mask"][1].sum().item() == 58 and inputs["input_ids"][1, 57].item() == 2)
    checks += 1
    rng = np.random.default_rng(0)
    neg = np.concatenate([  # second call exercises the too-few-candidates fill path
        sample_negatives(np.array([[3, 4, 5, 6, 7, 8, 9, 10, 11, 12]]), np.array([4]), np.array([5, 6]), 7, 3, rng, 50000),
        sample_negatives(np.array([[4, 5, 6, 3]]), np.array([4]), np.array([5, 6]), 7, 3, rng, 50000)])
    require(all(len(set(r.tolist())) == 7 and not {4, 5, 6} & set(r.tolist()) for r in neg) and 3 in neg[1])
    checks += 1
    require(rerank(np.array([[9, 8, 7]]), np.array([[1., 1., .5]])).tolist() == [[9, 8, 7]]
            and rerank(np.array([[9, 8, 7]]), np.array([[0., 2., 1.]])).tolist() == [[8, 7, 9]])
    checks += 1
    # Tiny random BERT: listwise CE, gradient checkpointing, all used weights learn.
    from transformers import BertConfig, BertModel
    config = BertConfig(vocab_size=600, hidden_size=16, num_hidden_layers=2, num_attention_heads=2,
                        intermediate_size=32, max_position_embeddings=128, type_vocab_size=2,
                        hidden_dropout_prob=0., attention_probs_dropout_prob=0.)
    encoder = BertModel(config)
    encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = CrossEncoder(encoder)
    model.train()
    eight = {"ids": (500 + np.arange(24, dtype=np.int32)).reshape(8, 3), "len": np.full(8, 3, np.int32)}
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-3)
    losses = []
    for step in range(30):
        scores = model(pair_inputs(queries, eight, np.zeros(8, int), np.arange(8), meta, cpu))
        loss = F.cross_entropy(scores.view(1, 8), torch.zeros(1, dtype=torch.long))
        optimizer.zero_grad()
        loss.backward()
        if step == 0:
            require(all(p.grad is not None and p.grad.abs().sum() > 0
                        for name, p in model.named_parameters() if "pooler" not in name))
        optimizer.step()
        losses.append(loss.item())
    require(losses[-1] < losses[0])
    ns = argparse.Namespace(eval_batch_size=4, precision="fp32")
    scored = score_candidates(model, queries, eight, np.arange(8)[None, :], meta, cpu, ns)
    require(scored.shape == (1, 8) and rerank(np.arange(8)[None, :], scored)[0, 0] == 0)
    checks += 1
    # Candidates per query (8) exceed the pair limit (3): every forward call must stay
    # <= 3 pairs, and the flattened scores must reshape back to the per-pair scores.
    sizes = []
    hook = model.register_forward_pre_hook(lambda module, inputs: sizes.append(len(inputs[0]["input_ids"])))
    grid = np.array([np.arange(8), np.arange(8)[::-1]])
    batched = score_candidates(model, {k: np.repeat(v, 2, axis=0) for k, v in queries.items()},
                               eight, grid, meta, cpu, argparse.Namespace(eval_batch_size=3, precision="fp32"))
    hook.remove()
    require(max(sizes) <= 3 and sum(sizes) == 16 and len(sizes) == 6)
    require(np.allclose(batched[0], scored[0], atol=1e-5) and np.allclose(batched[1], scored[0][::-1], atol=1e-5))
    checks += 1
    with tempfile.TemporaryDirectory(prefix="crossencoder_synthetic_") as temporary:
        root = Path(temporary)
        state = {"version": VERSION, "fingerprint": "synthetic", "model": model.state_dict()}
        ge.save_checkpoint(root / "best.pt", state)
        restored = CrossEncoder(BertModel(config))
        restored.load_state_dict(load_state(root / "best.pt", {"fingerprint": "synthetic"})["model"])
        again = score_candidates(restored, queries, eight, np.arange(8)[None, :], meta, cpu, ns)
        require(np.allclose(scored, again, atol=1e-6))
        checks += 1
        ge.write_predictions(root / "p.csv", [{"item_id": str(i)} for i in range(12)],
                             [{"query_id": "synthetic"}], np.arange(10)[None, :])
        checks += 1
        base = argparse.Namespace(data_dir=root / "data", retrieval_run=root / "r", run_dir=root / "r" / "x")
        for run in (root / "r" / "x", root / "r", root / "data" / "x"):
            base.run_dir = run
            try:
                check_paths(base)
            except ge.ExperimentError as error:
                require(error.code == 2)
            else:
                raise ge.ExperimentError(2)
        base.run_dir = root / "x"
        check_paths(base)
        checks += 1
        # Stale code: a correctly signed manifest whose recorded hashes differ from the
        # current files is rejected with 7. Current hashes pass that check and only then
        # fail on the missing synthetic retrieval run (3), proving the order of checks.
        base.run_dir.mkdir()
        for hashes, expected in (({**code_hashes(), Path(__file__).name: "0" * 64}, 7), (code_hashes(), 3)):
            manifest = {"version": VERSION, "code_hashes": hashes}
            manifest["fingerprint"] = signature(manifest)
            atomic_json(base.run_dir / "prepared.json", manifest)
            try:
                load_prepared(base)
            except ge.ExperimentError as error:
                require(error.code == expected)
            else:
                raise ge.ExperimentError(7)
        checks += 1
        # Crash-window reconciliation of last.pt metadata against best.pt.
        meta_s, config_s = {"fingerprint": "synthetic"}, {"epochs": 3}
        best = root / "ck" / "best.pt"

        def write_best(score, epoch, config=config_s, fingerprint="synthetic"):
            ge.save_checkpoint(best, {"version": VERSION, "fingerprint": fingerprint, "model": {},
                                      "epoch": epoch, "dev_recall_at_10": score, "config": config})

        def expect(code, state):
            try:
                reconcile_best(state, best, meta_s, config_s)
            except ge.ExperimentError as error:
                require(error.code == code)
            else:
                raise ge.ExperimentError(7)

        fresh = {"best_recall": -1., "best_epoch": 0}
        reconcile_best(fresh, best, meta_s, config_s)  # epoch-0 resume, no best.pt yet
        require(fresh == {"best_recall": -1., "best_epoch": 0})
        expect(7, {"best_recall": .3, "best_epoch": 1})  # finished epoch but best.pt missing
        write_best(.4, 2)  # crash after best.pt(epoch 2), before last.pt(epoch 1)
        stale = {"best_recall": .3, "best_epoch": 1}
        reconcile_best(stale, best, meta_s, config_s)
        require(stale == {"best_recall": .4, "best_epoch": 2})
        require(not (.35 > stale["best_recall"]))  # replayed weaker epoch 2 cannot overwrite
        write_best(.4, 2, config={"epochs": 4})
        expect(7, {"best_recall": .3, "best_epoch": 1})
        write_best(.2, 1)  # best.pt older/worse than last.pt metadata: inconsistent
        expect(7, {"best_recall": .3, "best_epoch": 1})
        write_best(.4, 2, fingerprint="other")
        expect(7, {"best_recall": .3, "best_epoch": 1})
        checks += 1
    emit(self_test_passed=1, checks=checks, synthetic_catalog=50000)


# ---------------------------------------------------------------- CLI
def check_paths(args):
    inside = lambda a, b: a == b or b in a.parents
    blocked = [args.data_dir, args.retrieval_run] + [ROOT / n for n in ("cache", "output", "models", ".git")]
    require(not any(inside(args.run_dir, p) for p in blocked) and not inside(args.retrieval_run, args.run_dir), 2)


def parser_for():
    parser = ge.NumericParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    def paths(p, suppress=False):
        default = lambda value: argparse.SUPPRESS if suppress else value
        p.add_argument("--data-dir", type=Path, default=default(Path(os.environ.get(
            "PROJECT_DATA", ROOT.parent / "project_release" / "project_release"))))
        p.add_argument("--retrieval-run", type=Path, default=default(ROOT / "gpu_runs" / "minilm_seed42"))
        p.add_argument("--run-dir", type=Path, default=default(ROOT / "gpu_runs" / "crossencoder_seed42"))

    def device_flags(p):
        p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
        p.add_argument("--precision", choices=("fp16", "bf16", "fp32"), default="fp16")
        p.add_argument("--eval-batch-size", type=int, default=200, help="query-document pairs per scoring batch")
        p.add_argument("--encode-batch-size", type=int, default=64, help="first-stage encoding rows per batch")

    paths(parser)
    commands = parser.add_subparsers(dest="command", required=True, parser_class=ge.NumericParser)
    p = commands.add_parser("prepare", help="full-catalog lexical+dense candidates and joint tokens")
    paths(p, True)
    device_flags(p)
    p.add_argument("--k-lexical", type=int, default=100)
    p.add_argument("--k-dense", type=int, default=100)
    p.add_argument("--candidates", type=int, default=100)
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--doc-length", type=int, default=160)
    p.add_argument("--truncation", choices=("head-tail", "head"), default="head-tail")
    p.set_defaults(func=prepare)
    p = commands.add_parser("train", help="fit-only listwise cross-encoder training, dev R@10 selection")
    paths(p, True)
    device_flags(p)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=4, help="queries per microbatch (x(1+negatives) pairs)")
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--hard-negatives", type=int, default=7)
    p.add_argument("--negative-pool", type=int, default=30)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--weight-decay", type=float, default=.01)
    p.add_argument("--warmup-ratio", type=float, default=.1)
    p.add_argument("--train-limit", type=int, default=0, help="0 = all fit queries; else first N of each epoch's order")
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--resume", action="store_true")
    p.set_defaults(func=train)
    p = commands.add_parser("evaluate", help="dev only: candidate, first-stage and reranked recall")
    paths(p, True)
    device_flags(p)
    p.set_defaults(func=evaluate)
    p = commands.add_parser("predict", help="test candidates, rerank, verified CSV")
    paths(p, True)
    device_flags(p)
    p.set_defaults(func=predict)
    p = commands.add_parser("self-test", help="synthetic CPU checks; reads no project data")
    paths(p, True)
    p.set_defaults(func=self_test)
    return parser


def main(argv=None):
    try:
        args = parser_for().parse_args(argv)
        for name in ("data_dir", "retrieval_run", "run_dir"):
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
        # Never print tracebacks that could contain dataset text.
        emit(error_code=1)
        return 1


if __name__ == "__main__":
    sys.exit(main())
