"""Independent Colab full-transformer retrieval experiment (no score claimed).

CLI (flags may also follow the subcommand)::

    python gpu_experiment.py --data-dir /content/data --run-dir /content/drive/MyDrive/gpu_run prepare --download-model
    python gpu_experiment.py --data-dir /content/data --run-dir /content/drive/MyDrive/gpu_run train
    python gpu_experiment.py --data-dir /content/data --run-dir /content/drive/MyDrive/gpu_run train --resume
    python gpu_experiment.py --data-dir /content/data --run-dir /content/drive/MyDrive/gpu_run evaluate
    python gpu_experiment.py --data-dir /content/data --run-dir /content/drive/MyDrive/gpu_run predict
    python gpu_experiment.py self-test

Dependencies: the existing requirements.txt (Colab's CUDA PyTorch is sufficient).
Only prepare --download-model uses the network, downloading the documented pinned
MS MARCO model. All data processing/inference is local. No additional datasets,
API inference, Amazon-trained models, old caches, or historical results are used.
All generated artifacts, including resumable checkpoints, live under --run-dir.
Use a new run directory for each configuration; never point it at old outputs.

Prepare uses common.load_data(False) and common.split_indices (seed 42). It
tokenizes fit/dev only and mines lexical negatives for fit only; audit reviews
are neither tokenized nor evaluated. Held-out positive products are also excluded
from training negatives. All 50,000 metadata documents remain searchable at eval.
The shared encoder's ENTIRE transformer is updated, using mean pooling and L2
normalization, in-batch and sampled lexical hard negatives, a symmetric
multi-positive contrastive loss, AMP and gradient accumulation. Accumulation
increases optimizer batch size; in-batch negatives span each microbatch only.
Default query/doc limits are 384/256; each of five reviews receives floor((L-6)/5)
tokens with head+tail truncation. --query-length 512 is supported.

Every epoch re-encodes/searches ALL 50,000 products; only dev Recall@10 selects
best.pt (ties keep the earlier checkpoint). best.pt can be epoch zero. last.pt
includes optimizer/scheduler/scaler/RNG state and a microbatch cursor, written
only at accumulation boundaries, so interruptions replay at most the work since
the last save. Atomic replace protects the previous checkpoint on local/Drive
filesystems that support it; a hard Drive disconnect can still lose recent work.

evaluate defaults to dev. Explicit evaluate --split audit is allowed only AFTER
train freezes selection.json. It evaluates the frozen best checkpoint once and
locks this run against further training. The existing audit is a previously
inspected holdout, not a fresh untouched test. Do not use its score for tuning.
predict uses the dev-selected fit-only model; it does not refit on held-out labels.
Outputs are numeric metrics and the required CSV. Runtime stdout is JSON with
numeric values only; model/tokenizer progress and telemetry are disabled.

Error codes (numeric-only logs): 1 unexpected/dependency failure, 2 invalid CLI
or configuration, 3 missing/incompatible prepared artifacts or model, 4 existing
artifact/overwrite refused, 5 missing CUDA, 6 nonfinite training or embeddings,
7 checkpoint/run mismatch, 8 audit protocol violation. No exception text or
dataset/review text is printed. Check CLI/configuration and installed dependencies
when diagnosing an error; self-test does not read project data or download models.
The >0.80 target is a goal, not a measured or guaranteed result.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile
import time
import warnings

os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
warnings.filterwarnings("ignore")

MODEL = "sentence-transformers/msmarco-MiniLM-L6-cos-v5"
REVISION = "14ca9be4bbcf1402eac0f43a2e2ccb6e0f994ba3"
VERSION = 1
SEED = 42


class ExperimentError(Exception):
    def __init__(self, code):
        self.code = code


def require(condition, code=3):
    if not condition:
        raise ExperimentError(code)


def emit(**values):
    require(all(isinstance(v, (int, float)) and math.isfinite(v)
                for v in values.values()), 6)
    print(json.dumps(values, sort_keys=True), flush=True)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def offline():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"


def libs():
    global np, torch, F
    import numpy as np
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(4)


def seed_all():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def common_data(args, test=False):
    # Redirect common's legacy directory creation into this experiment too.
    # No other project module (which might reuse old caches) is imported.
    os.environ["PROJECT_DATA"] = str(args.data_dir)
    import types
    import importlib.util
    spec = importlib.util.find_spec("common")
    require(spec is not None)
    source = spec.loader.get_source("common")
    require(source is not None)
    module = types.ModuleType("_gpu_experiment_common")
    module.__file__ = str(Path(args.run_dir) / "common.py")
    # Execute unmodified common.py with its ROOT redirected to this run directory.
    # Its functions/data schema/split are the existing authoritative implementation.
    args.run_dir.mkdir(parents=True, exist_ok=True)
    exec(compile(source, spec.origin, "exec"), module.__dict__)
    catalog, train, queries = module.load_data(include_test=test)
    fit, dev, audit = module.split_indices(train)
    require(module.SEED == SEED)
    sets = [{train[int(i)]["item_id"] for i in ids} for ids in (fit, dev, audit)]
    require(not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]))
    return module, catalog, train, queries, (fit, dev, audit)


def source_hashes(args):
    return {name: digest(args.data_dir / name)
            for name in ("catalog.json", "train_gold.json")}


def code_hashes():
    source = Path(__file__).resolve()
    return {source.name: digest(source), "common.py": digest(source.with_name("common.py"))}


def record_environment(args):
    import transformers
    path = args.run_dir / "environment.json"
    value = read_json(path) if path.exists() else {}
    value.update(python=sys.version, torch=torch.__version__, numpy=np.__version__,
                 transformers=transformers.__version__, cuda_runtime=torch.version.cuda,
                 cuda_available=torch.cuda.is_available(), cudnn=torch.backends.cudnn.version(),
                 gpu=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                 code_hashes=code_hashes())
    precision = getattr(args, "precision", None)
    value["precision"] = precision
    if args.command == "train":
        value["training_precision"] = precision
    value.setdefault("executions", []).append({"command": args.command,
                                               "precision": precision,
                                               "device": getattr(args, "device", None)})
    atomic_json(path, value)


def model_dir(args):
    return args.run_dir / "model"


def provision_model(args):
    destination = model_dir(args)
    receipt = destination / "download.json"
    if receipt.exists():
        saved = read_json(receipt)
        require(saved["model"] == MODEL and saved["revision"] == REVISION)
        require(all((destination / name).is_file() and digest(destination / name) == sha
                    for name, sha in saved["files"].items()))
        offline()
        return
    require(args.download_model)
    # This is the only network operation in the experiment. No project data is
    # loaded until the model download has finished and offline mode is enabled.
    os.environ.pop("HF_HUB_OFFLINE", None)
    os.environ.pop("TRANSFORMERS_OFFLINE", None)
    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import disable_progress_bars
    disable_progress_bars()
    snapshot_download(
        MODEL, revision=REVISION, local_dir=destination, max_workers=2,
        allow_patterns=["config.json", "model.safetensors", "tokenizer.json",
                        "tokenizer_config.json", "special_tokens_map.json", "vocab.txt",
                        "modules.json", "1_Pooling/config.json", "sentence_bert_config.json"],
    )
    require((destination / "model.safetensors").is_file())
    pooling = read_json(destination / "1_Pooling" / "config.json")
    require(pooling.get("pooling_mode_mean_tokens") is True)
    require(not pooling.get("pooling_mode_cls_token", False)
            and not pooling.get("pooling_mode_max_tokens", False))
    files = {str(p.relative_to(destination)): digest(p)
             for p in destination.rglob("*") if p.is_file() and ".cache" not in p.parts}
    atomic_json(receipt, {"model": MODEL, "revision": REVISION, "files": files})
    offline()


def tokenizer_for(args):
    offline()
    from transformers import AutoTokenizer
    from transformers.utils import logging
    logging.set_verbosity_error()
    logging.disable_progress_bar()
    return AutoTokenizer.from_pretrained(model_dir(args), local_files_only=True)


def shorten(tokens, budget, policy):
    if len(tokens) <= budget:
        return tokens
    if policy == "head":
        return tokens[:budget]
    front = (budget + 1) // 2
    back = budget - front
    return tokens[:front] + (tokens[-back:] if back else [])


def query_ids(row, tokenizer, length, policy):
    require(len(row["reviews"]) == 5)
    budget = (length - 6) // 5
    require(budget >= 1, 2)
    tokens = tokenizer([r["text"] for r in row["reviews"]],
                       add_special_tokens=False, truncation=False,
                       verbose=False)["input_ids"]
    packed = [tokenizer.cls_token_id]
    for review in tokens:
        packed.extend(shorten(review, budget, policy))
        packed.append(tokenizer.sep_token_id)
    require(len(packed) <= length)
    return packed


def tokenize_rows(rows, tokenizer, length, policy, common, products=False):
    ids = np.full((len(rows), length), tokenizer.pad_token_id, dtype=np.int32)
    mask = np.zeros((len(rows), length), dtype=np.uint8)
    for start in range(0, len(rows), 128):
        subset = rows[start:start + 128]
        if products:
            packed = tokenizer([common.product_text(r) for r in subset],
                               truncation=True, max_length=length)["input_ids"]
        else:
            packed = [query_ids(row, tokenizer, length, policy) for row in subset]
        for j, tokens in enumerate(packed, start):
            ids[j, :len(tokens)] = tokens
            mask[j, :len(tokens)] = 1
    return {"ids": ids, "mask": mask}


def save_arrays(path, **arrays):
    tmp = Path(path).with_name(Path(path).name + ".tmp")
    with tmp.open("wb") as handle:
        np.savez(handle, **arrays)
    os.replace(tmp, path)


def mine_negatives(common, catalog, rows, labels, forbidden, count):
    from sklearn.feature_extraction.text import TfidfVectorizer
    vectorizer = TfidfVectorizer(
        lowercase=True, strip_accents="unicode", ngram_range=(1, 2),
        min_df=1, max_df=.95, max_features=300000, sublinear_tf=True,
        dtype=np.float32,
    )
    # Vocabulary/IDF use catalog metadata only; no held-out reviews or labels fit it.
    documents = vectorizer.fit_transform([common.product_text(r) for r in catalog])
    titles = vectorizer.transform([str(r.get("title", "")) for r in catalog])
    from sklearn.preprocessing import normalize
    documents = normalize(documents + .5 * titles).T.tocsr()
    require(count < len(catalog) - len(forbidden) - 1, 2)
    result = np.empty((len(rows), count), dtype=np.int32)
    for start in range(0, len(rows), 32):
        queries = vectorizer.transform([common.query_text(r) for r in rows[start:start + 32]])
        scores = (queries @ documents).toarray()
        scores[:, forbidden] = -np.inf
        scores[np.arange(len(scores)), labels[start:start + len(scores)]] = -np.inf
        # common.topk searches the full catalog, excluding positives/held-out items.
        indices, values = common.topk(scores, count)
        require(np.isfinite(values).all())
        result[start:start + len(scores)] = indices
    require(not np.any(result == labels[:, None]))
    require(not np.isin(result, forbidden).any())
    return result


def prepare(args):
    require(11 <= args.query_length <= 512 and 8 <= args.doc_length <= 512, 2)
    require(args.mine_k > 0, 2)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.run_dir / "prepared.json"
    require(not manifest_path.exists(), 4)
    require(not (args.run_dir / "checkpoints").exists(), 4)
    provision_model(args)
    record_environment(args)
    common, catalog, train, _, splits = common_data(args)
    fit, dev, audit = splits
    tokenizer = tokenizer_for(args)
    lengths = {"query_length": args.query_length, "doc_length": args.doc_length,
               "truncation": args.truncation, "mine_k": args.mine_k}
    require(tokenizer.cls_token_id is not None and tokenizer.sep_token_id is not None
            and tokenizer.pad_token_id is not None)
    cache = args.run_dir / "prepared"
    cache.mkdir(exist_ok=True)
    labels = common.gold_indices(catalog, train)
    fit_rows = [train[int(i)] for i in fit]
    arrays = tokenize_rows(catalog, tokenizer, args.doc_length, args.truncation, common, True)
    save_arrays(cache / "documents.npz", **arrays)
    for tag, indices in (("fit", fit), ("dev", dev)):
        rows = [train[int(i)] for i in indices]
        arrays = tokenize_rows(rows, tokenizer, args.query_length, args.truncation, common)
        save_arrays(cache / (tag + ".npz"), **arrays, labels=labels[indices])
    forbidden = np.unique(labels[np.concatenate((dev, audit))])
    negatives = mine_negatives(common, catalog, fit_rows, labels[fit], forbidden, args.mine_k)
    save_arrays(cache / "negatives.npz", indices=negatives)
    meta = {"version": VERSION, "seed": SEED, "model": MODEL, "revision": REVISION,
            "tokenization": lengths, "source_hashes": source_hashes(args),
            "code_hashes": code_hashes(),
            "split_hash": signature([part.tolist() for part in splits]),
            "catalog_count": len(catalog), "fit_count": len(fit), "dev_count": len(dev),
            "audit_count": len(audit), "audit_prepared": False,
            "artifacts": {p.name: digest(p) for p in cache.glob("*.npz")}}
    meta["fingerprint"] = signature(meta)
    atomic_json(manifest_path, meta)
    emit(prepared=1, catalog=len(catalog), fit=len(fit), dev=len(dev), audit=len(audit),
         query_length=args.query_length, doc_length=args.doc_length)


def prepared(args):
    require((args.run_dir / "prepared.json").is_file())
    meta = read_json(args.run_dir / "prepared.json")
    fingerprint = meta.pop("fingerprint")
    require(signature(meta) == fingerprint)
    meta["fingerprint"] = fingerprint
    require(meta["version"] == VERSION and meta["model"] == MODEL
            and meta["revision"] == REVISION and meta["seed"] == SEED)
    require(meta["source_hashes"] == source_hashes(args))
    require(meta["code_hashes"] == code_hashes(), 7)
    for name, expected in meta["artifacts"].items():
        require(digest(args.run_dir / "prepared" / name) == expected)
    require((model_dir(args) / "download.json").is_file())
    # Recheck model files, so cached snapshots cannot silently change provenance.
    provision_model(args)
    return meta


def arrays(args, name):
    with np.load(args.run_dir / "prepared" / (name + ".npz"), allow_pickle=False) as values:
        return {key: values[key] for key in values.files}


def device_for(args, training=False):
    if args.device == "cpu":
        require(not training, 5)
        return torch.device("cpu")
    require(torch.cuda.is_available(), 5)
    return torch.device("cuda")


def amp_context(device, precision):
    if device.type != "cuda" or precision == "fp32":
        return contextlib.nullcontext()
    require(precision != "bf16" or torch.cuda.is_bf16_supported(), 2)
    return torch.autocast(device_type="cuda", dtype=(torch.float16 if precision == "fp16"
                                                    else torch.bfloat16))


def encoder_for(args, device, checkpoint=None, gradient_checkpointing=False):
    offline()
    from transformers import AutoModel
    from transformers.utils import logging
    logging.set_verbosity_error()
    logging.disable_progress_bar()
    model = AutoModel.from_pretrained(model_dir(args), local_files_only=True)
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model"], strict=True)
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    if gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model.to(device)


def batch_tokens(tokens, indices, device):
    ids = torch.as_tensor(tokens["ids"][indices].astype(np.int64), device=device)
    mask = torch.as_tensor(tokens["mask"][indices].astype(np.int64), device=device)
    # Trim only common padding, retaining balanced review content.
    width = int(mask.sum(dim=1).max().item())
    return {"input_ids": ids[:, :width], "attention_mask": mask[:, :width]}


def embed(model, inputs):
    hidden = model(**inputs).last_hidden_state
    mask = inputs["attention_mask"].unsqueeze(-1).float()
    pooled = (hidden.float() * mask).sum(1) / mask.sum(1).clamp_min(1)
    return F.normalize(pooled, p=2, dim=-1)


def encode(model, tokens, device, batch_size, precision):
    require(batch_size > 0, 2)
    model.eval()
    result = np.empty((len(tokens["ids"]), model.config.hidden_size), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(result), batch_size):
            with amp_context(device, precision):
                embeddings = embed(model, batch_tokens(tokens, slice(start, start + batch_size), device))
            values = embeddings.float().cpu().numpy()
            require(np.isfinite(values).all(), 6)
            result[start:start + len(values)] = values
    return result


def retrieve(documents, queries, device, k=10, batch_size=64):
    require(len(documents) >= k and len(queries) > 0, 2)
    # Exact float32 dot products against every catalog entry, no candidate filter.
    docs = torch.as_tensor(documents, device=device, dtype=torch.float32)
    result = np.empty((len(queries), k), dtype=np.int32)
    with torch.inference_mode():
        for start in range(0, len(queries), batch_size):
            q = torch.as_tensor(queries[start:start + batch_size], device=device, dtype=torch.float32)
            scores = q @ docs.T
            require(torch.isfinite(scores).all().item(), 6)
            # Stable sorting makes exact ties prefer lower catalog positions.
            result[start:start + len(q)] = torch.argsort(
                scores, dim=1, descending=True, stable=True)[:, :k].cpu().numpy()
    return result


def metrics_for(indices, labels):
    return {"recall_at_1": float(np.mean(indices[:, 0] == labels)),
            "recall_at_10": float(np.mean(np.any(indices[:, :10] == labels[:, None], axis=1)))}


def score_model(model, documents, queries, args, device):
    require(len(documents["ids"]) == 50000)
    d = encode(model, documents, device, args.eval_batch_size, args.precision)
    q = encode(model, queries, device, args.eval_batch_size, args.precision)
    return metrics_for(retrieve(d, q, device), queries["labels"])


def contrastive_loss(q, d, gold, candidates, temperature, symmetric_weight):
    # Multi-positive masks prevent duplicate-product queries becoming negatives.
    positive = gold[:, None] == candidates[None, :]
    require(positive.any(dim=1).all().item(), 7)
    logits = q.float() @ d.float().T / temperature
    forward = (torch.logsumexp(logits, dim=1)
               - torch.logsumexp(logits.masked_fill(~positive, -torch.inf), dim=1)).mean()
    # Only positive document columns enter the reverse in-batch objective.
    selected = positive.any(dim=0)
    reverse = logits[:, selected].T
    reverse_positive = positive[:, selected].T
    backward = (torch.logsumexp(reverse, dim=1)
                - torch.logsumexp(reverse.masked_fill(~reverse_positive, -torch.inf), dim=1)).mean()
    return forward + symmetric_weight * backward


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def load_checkpoint(path, fingerprint):
    require(path.is_file(), 7)
    # Only load this experiment's trusted local checkpoints; never untrusted .pt files.
    value = torch.load(path, map_location="cpu", weights_only=False)
    require(value["fingerprint"] == fingerprint, 7)
    require(value["version"] == VERSION and value["revision"] == REVISION, 7)
    return value


def training_config(args):
    keys = ("epochs", "batch_size", "grad_accum", "hard_negatives", "lr",
            "weight_decay", "temperature", "symmetric_weight", "warmup_ratio",
            "precision", "gradient_checkpointing", "document_microbatch", "eval_batch_size")
    return {key: getattr(args, key) for key in keys}


def train(args):
    require(not (args.run_dir / "audit_metrics.json").exists(), 8)
    require(args.epochs > 0 and args.batch_size >= 2 and args.grad_accum > 0
            and args.document_microbatch > 0 and args.lr > 0 and args.temperature > 0
            and args.hard_negatives > 0 and args.weight_decay >= 0
            and 0 <= args.warmup_ratio < 1 and args.symmetric_weight >= 0
            and args.save_every > 0, 2)
    meta = prepared(args)
    device = device_for(args, training=True)
    record_environment(args)
    seed_all()
    documents, fitting, dev = arrays(args, "documents"), arrays(args, "fit"), arrays(args, "dev")
    negatives = arrays(args, "negatives")["indices"]
    require(args.hard_negatives <= negatives.shape[1], 2)
    require(len(fitting["ids"]) == meta["fit_count"] and len(dev["ids"]) == meta["dev_count"])
    checkpoint_dir = args.run_dir / "checkpoints"
    last_path, best_path = checkpoint_dir / "last.pt", checkpoint_dir / "best.pt"
    config = training_config(args)
    if args.resume:
        state = load_checkpoint(last_path, meta["fingerprint"])
        require(state["training_config"] == config, 7)
        require(best_path.exists(), 7)
        best = load_checkpoint(best_path, meta["fingerprint"])
        require(best["training_config"] == config, 7)
        # A disconnect between best.pt and last.pt writes can leave best ahead.
        # Preserve the best verified score rather than replacing it with a worse one.
        require(best["best_recall"] >= state["best_recall"], 7)
        state["best_recall"], state["best_epoch"] = best["best_recall"], best["best_epoch"]
        del best
    else:
        require(not last_path.exists() and not best_path.exists()
                and not (args.run_dir / "selection.json").exists(), 4)
        state = None
    model = encoder_for(args, device, state, args.gradient_checkpointing)
    require(all(p.requires_grad for p in model.parameters()), 7)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    batches = math.ceil(len(fitting["ids"]) / args.batch_size)
    steps_per_epoch = math.ceil(batches / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    warmup = int(total_steps * args.warmup_ratio)

    def schedule(step):
        if step < warmup:
            return (step + 1) / max(1, warmup)
        return max(0., (total_steps - step) / max(1, total_steps - warmup))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    scaler = torch.amp.GradScaler("cuda", enabled=args.precision == "fp16")
    if state is None:
        baseline = score_model(model, documents, dev, args, device)
        state = {"version": VERSION, "revision": REVISION, "fingerprint": meta["fingerprint"],
                 "training_config": config, "epoch": 0, "cursor": 0, "step": 0,
                 "best_recall": baseline["recall_at_10"], "best_epoch": 0,
                 "loss_sum": 0., "loss_count": 0, "history": [{"epoch": 0, **baseline}]}
        state["model"] = model.state_dict()
        save_checkpoint(best_path, state)
        emit(epoch=0, **baseline, catalog=50000)
    else:
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        restore_rng(state["rng"])

    def snapshot():
        state.update(model=model.state_dict(), optimizer=optimizer.state_dict(),
                     scheduler=scheduler.state_dict(), scaler=scaler.state_dict(), rng=rng_state())
        save_checkpoint(last_path, state)

    snapshot()
    start_time = time.monotonic()
    # A completed run may be resumed only with its identical frozen config.
    for epoch in range(state["epoch"], args.epochs):
        model.train()
        order = np.random.default_rng(SEED + epoch).permutation(len(fitting["ids"]))
        first_batch = state["cursor"]
        optimizer.zero_grad(set_to_none=True)
        for batch in range(first_batch, batches):
            ids = order[batch * args.batch_size:(batch + 1) * args.batch_size]
            gold_np = fitting["labels"][ids]
            hard = np.stack([np.random.choice(negatives[i], args.hard_negatives, replace=False)
                             for i in ids])
            candidate_np = np.unique(np.concatenate((gold_np, hard.ravel())))
            gold = torch.as_tensor(gold_np.astype(np.int64), device=device)
            candidates = torch.as_tensor(candidate_np.astype(np.int64), device=device)
            group_start = (batch // args.grad_accum) * args.grad_accum
            group_size = min(args.grad_accum, batches - group_start)
            with amp_context(device, args.precision):
                q = embed(model, batch_tokens(fitting, ids, device))
                document_parts = []
                for start in range(0, len(candidate_np), args.document_microbatch):
                    document_parts.append(embed(model, batch_tokens(
                        documents, candidate_np[start:start + args.document_microbatch], device)))
                d = torch.cat(document_parts, dim=0)
                loss = contrastive_loss(q, d, gold, candidates, args.temperature, args.symmetric_weight)
            require(torch.isfinite(loss).item(), 6)
            scaler.scale(loss / group_size).backward()
            state["loss_sum"] += float(loss.detach())
            state["loss_count"] += 1
            boundary = ((batch + 1) % args.grad_accum == 0 or batch + 1 == batches)
            if boundary:
                scaler.unscale_(optimizer)
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                # AMP may overflow at its initial scale. GradScaler skips that
                # update and reduces the scale; only actual updates advance LR.
                if not scaler.is_enabled():
                    require(torch.isfinite(norm).item(), 6)
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                updated = scaler.get_scale() >= old_scale
                if updated:
                    scheduler.step()
                    state["step"] += 1
                else:
                    state["skipped_steps"] = state.get("skipped_steps", 0) + 1
                optimizer.zero_grad(set_to_none=True)
                state["cursor"] = batch + 1
                if state["step"] % args.save_every == 0:
                    snapshot()
                    emit(epoch=epoch + 1, step=state["step"],
                         loss=state["loss_sum"] / max(1, state["loss_count"]),
                         elapsed_s=time.monotonic() - start_time)
        scores = score_model(model, documents, dev, args, device)
        record = {"epoch": epoch + 1, **scores,
                  "loss": state["loss_sum"] / max(1, state["loss_count"])}
        state["history"].append(record)
        if scores["recall_at_10"] > state["best_recall"]:
            state["best_recall"] = scores["recall_at_10"]
            state["best_epoch"] = epoch + 1
            # Save inference state only; resumable training always uses last.pt.
            save_checkpoint(best_path, {"version": VERSION, "revision": REVISION,
                            "fingerprint": meta["fingerprint"], "model": model.state_dict(),
                            "training_config": config, "best_epoch": epoch + 1,
                            "best_recall": state["best_recall"]})
        state.update(epoch=epoch + 1, cursor=0, loss_sum=0., loss_count=0)
        snapshot()
        atomic_json(args.run_dir / "history.json", state["history"])
        emit(**record, best_recall_at_10=state["best_recall"], catalog=50000)
    atomic_json(args.run_dir / "selection.json", {
        "version": VERSION, "fingerprint": meta["fingerprint"],
        "checkpoint_sha256": digest(best_path), "best_epoch": state["best_epoch"],
        "dev_recall_at_10": state["best_recall"], "selection_metric": "dev_recall_at_10",
        "catalog_count": 50000, "training_config": config, "fit_only": True,
        "audit_used_for_selection": False, "target_recall": .80,
    })
    emit(training_complete=1, best_epoch=state["best_epoch"],
         dev_recall_at_10=state["best_recall"])


def selected_checkpoint(args, meta):
    path = args.run_dir / "selection.json"
    require(path.is_file(), 7)
    selection = read_json(path)
    checkpoint_path = args.run_dir / "checkpoints" / "best.pt"
    require(selection["fingerprint"] == meta["fingerprint"]
            and selection["checkpoint_sha256"] == digest(checkpoint_path), 7)
    return load_checkpoint(checkpoint_path, meta["fingerprint"]), selection


def evaluate(args):
    meta = prepared(args)
    checkpoint, selection = selected_checkpoint(args, meta)
    device = device_for(args)
    record_environment(args)
    seed_all()
    if args.split == "audit":
        require(not (args.run_dir / "audit_metrics.json").exists(), 8)
        # Lock training BEFORE any audit review is tokenized; failed/interrupted
        # audit jobs also cannot accidentally re-open this run for tuning.
        atomic_json(args.run_dir / "audit_metrics.json", {
            "complete": 0, "previously_inspected_holdout": 1,
            "checkpoint_sha256": selection["checkpoint_sha256"],
        })
        common, catalog, train_rows, _, splits = common_data(args)
        audit = splits[2]
        rows = [train_rows[int(i)] for i in audit]
        require(signature([s.tolist() for s in splits]) == meta["split_hash"])
        tokenizer = tokenizer_for(args)
        config = meta["tokenization"]
        tokens = tokenize_rows(rows, tokenizer, config["query_length"], config["truncation"], common)
        # Catalog order is identical to the fingerprinted prepared documents.
        tokens["labels"] = common.gold_indices(catalog, rows)
    else:
        tokens = arrays(args, "dev")
    model = encoder_for(args, device, checkpoint)
    scores = score_model(model, arrays(args, "documents"), tokens, args, device)
    result = {"complete": 1, **scores, "queries": len(tokens["ids"]), "catalog": 50000,
              "best_epoch": selection["best_epoch"]}
    if args.split == "audit":
        result["previously_inspected_holdout"] = 1
        result["checkpoint_sha256"] = selection["checkpoint_sha256"]
    target = args.run_dir / (args.split + "_metrics.json")
    atomic_json(target, result)
    emit(**{k: v for k, v in result.items() if isinstance(v, (int, float))})


def write_predictions(path, catalog, test, predictions):
    require(predictions.shape == (len(test), 10))
    require(predictions.min() >= 0 and predictions.max() < len(catalog))
    require(all(len(set(row.tolist())) == 10 for row in predictions))
    require(not path.exists(), 4)
    tmp = path.with_name(path.name + ".tmp")
    columns = ["query_id"] + [f"item_id_{i}" for i in range(1, 11)]
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for row, pred in zip(test, predictions):
            writer.writerow([row["query_id"]] + [catalog[int(i)]["item_id"] for i in pred])
    # Verify every saved field locally, without printing any identifier or text.
    with tmp.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        require(next(reader) == columns)
        count = 0
        for count, row in enumerate(reader, 1):
            require(count <= len(test))
            expected = [str(test[count - 1]["query_id"])] + [
                str(catalog[int(i)]["item_id"]) for i in predictions[count - 1]]
            require(row == expected)
        require(count == len(test))
    os.replace(tmp, path)


def predict(args):
    meta = prepared(args)
    checkpoint, selection = selected_checkpoint(args, meta)
    target = args.run_dir / "predictions.csv"
    require(not target.exists(), 4)
    device = device_for(args)
    record_environment(args)
    seed_all()
    common, catalog, _, test, splits = common_data(args, test=True)
    require(signature([part.tolist() for part in splits]) == meta["split_hash"])
    tokenizer = tokenizer_for(args)
    config = meta["tokenization"]
    queries = tokenize_rows(test, tokenizer, config["query_length"], config["truncation"], common)
    model = encoder_for(args, device, checkpoint)
    d = encode(model, arrays(args, "documents"), device, args.eval_batch_size, args.precision)
    q = encode(model, queries, device, args.eval_batch_size, args.precision)
    predictions = retrieve(d, q, device)
    write_predictions(target, catalog, test, predictions)
    atomic_json(args.run_dir / "prediction_receipt.json", {
        "rows": len(test), "columns": 11, "distinct_products_per_row": 10,
        "catalog_count": len(catalog), "checkpoint_sha256": selection["checkpoint_sha256"],
        "csv_sha256": digest(target), "test_sha256": digest(args.data_dir / "test_queries.json"),
        "fingerprint": meta["fingerprint"], "fit_only": True,
    })
    emit(prediction_complete=1, rows=len(test), columns=11, catalog=len(catalog))


def self_test(args):
    """Small, offline, synthetic-only checks; no common import or project data IO."""
    offline()
    seed_all()
    checks = 0

    class TinyTokenizer:
        cls_token_id, sep_token_id, pad_token_id = 1, 2, 0

        def __call__(self, texts, **kwargs):
            return {"input_ids": [[int(t) + 10 for t in text.split()] for text in texts]}

    tokenizer = TinyTokenizer()
    row = {"reviews": [{"text": " ".join(str(j * 100 + k) for k in range(40))}
                       for j in range(5)]}
    packed = query_ids(row, tokenizer, 56, "head-tail")
    require(len(packed) == 56 and packed.count(2) == 5)
    for j in range(5):
        segment = packed[1 + j * 11:1 + j * 11 + 10]
        require(segment == [j * 100 + k + 10 for k in list(range(5)) + list(range(35, 40))])
    checks += 1
    require(shorten([1, 2], 4, "head-tail") == [1, 2]
            and shorten(list(range(8)), 3, "head") == [0, 1, 2])
    checks += 1
    device = torch.device("cpu")
    # Test exact retrieval against a 50,000-document synthetic catalog, including
    # a winner at the LAST position (catches candidate-only/prefix evaluation).
    docs = np.tile(np.array([[1., 0., 0.]], dtype=np.float32), (50000, 1))
    docs[-1] = [0., 1., 0.]
    queries = np.array([[0., 1., 0.], [1., 0., 0.]], dtype=np.float32)
    ranked = retrieve(docs, queries, device, k=10, batch_size=1)
    require(ranked[0, 0] == 49999 and np.array_equal(ranked[1], np.arange(10)))
    require(metrics_for(ranked, np.array([49999, 0]))["recall_at_10"] == 1.)
    checks += 1
    # Full tiny transformer update, using random initialization and synthetic IDs.
    from transformers import BertConfig, BertModel
    config = BertConfig(vocab_size=512, hidden_size=16, num_hidden_layers=1,
                        num_attention_heads=2, intermediate_size=32,
                        hidden_dropout_prob=0., attention_probs_dropout_prob=0.)
    model = BertModel(config)
    before = model.encoder.layer[0].attention.self.query.weight.detach().clone()
    tokens = {"ids": np.array([[1, 15, 16, 2], [1, 17, 18, 2], [1, 19, 20, 2]], dtype=np.int32),
              "mask": np.ones((3, 4), dtype=np.uint8)}
    optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
    for _ in range(2):
        q = embed(model, batch_tokens(tokens, np.array([0, 0, 1]), device))
        d = embed(model, batch_tokens(tokens, np.array([0, 1, 2]), device))
        loss = contrastive_loss(q, d, torch.tensor([3, 3, 7]), torch.tensor([3, 7, 9]), .07, .25)
        require(torch.isfinite(loss).item())
        (loss / 2).backward()
    require(model.encoder.layer[0].attention.self.query.weight.grad.abs().sum().item() > 0)
    optimizer.step()
    require(not torch.equal(before, model.encoder.layer[0].attention.self.query.weight))
    checks += 1
    # All-identical product IDs are all positives, yielding zero loss in BOTH directions.
    require(abs(contrastive_loss(q.detach(), d[:1].detach(), torch.tensor([3, 3, 3]),
                                torch.tensor([3]), .07, .25).item()) < 1e-6)
    checks += 1
    with tempfile.TemporaryDirectory(prefix="gpu_synthetic_") as temporary:
        root = Path(temporary)
        save_arrays(root / "tokens.npz", **tokens)
        with np.load(root / "tokens.npz") as loaded:
            require(np.array_equal(loaded["ids"], tokens["ids"]))
        checks += 1
        state = {"version": VERSION, "revision": REVISION, "fingerprint": "synthetic",
                 "model": model.state_dict(), "optimizer": optimizer.state_dict(), "rng": rng_state(),
                 "epoch": 0, "cursor": 2, "step": 1}
        save_checkpoint(root / "last.pt", state)
        restored = load_checkpoint(root / "last.pt", "synthetic")
        restored_model = BertModel(config)
        restored_model.load_state_dict(restored["model"])
        restored_optimizer = torch.optim.AdamW(restored_model.parameters(), lr=.01)
        restored_optimizer.load_state_dict(restored["optimizer"])
        require(restored["cursor"] == 2 and restored["step"] == 1)
        require(all(torch.equal(a, b) for a, b in zip(model.parameters(), restored_model.parameters())))
        restore_rng(restored["rng"])
        random_values = (random.random(), float(np.random.random()), float(torch.rand(())))
        restore_rng(restored["rng"])
        require(random_values == (random.random(), float(np.random.random()), float(torch.rand(()))))
        checks += 1
        # Optimizer state replay must reproduce the next transformer update.
        for current_model, current_optimizer in ((model, optimizer), (restored_model, restored_optimizer)):
            current_optimizer.zero_grad(set_to_none=True)
            q2 = embed(current_model, batch_tokens(tokens, np.array([0, 1]), device))
            d2 = embed(current_model, batch_tokens(tokens, np.arange(3), device))
            contrastive_loss(q2, d2, torch.tensor([3, 7]), torch.tensor([3, 7, 9]), .07, .25).backward()
            current_optimizer.step()
        require(all(torch.equal(a, b) for a, b in zip(model.parameters(), restored_model.parameters())))
        checks += 1
        tiny_catalog = [{"item_id": str(i)} for i in range(12)]
        tiny_test = [{"query_id": "synthetic"}]
        write_predictions(root / "predictions.csv", tiny_catalog, tiny_test, np.arange(10)[None, :])
        checks += 1
        try:
            write_predictions(root / "predictions.csv", tiny_catalog, tiny_test, np.arange(10)[None, :])
        except ExperimentError as error:
            require(error.code == 4)
        else:
            raise ExperimentError(4)
        checks += 1
    emit(self_test_passed=1, checks=checks, synthetic_catalog=50000,
         transformer_parameters=sum(p.numel() for p in model.parameters()))


class NumericParser(argparse.ArgumentParser):
    def error(self, message):
        raise ExperimentError(2)


def parser_for():
    parser = NumericParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    def paths(parser, suppress=False):
        kwargs = {"default": argparse.SUPPRESS} if suppress else {}
        parser.add_argument("--data-dir", type=Path, **({"default": Path(os.environ.get(
            "PROJECT_DATA", Path(__file__).resolve().parent.parent / "project_release" / "project_release"))}
            if not suppress else kwargs))
        parser.add_argument("--run-dir", type=Path, **({"default": Path(__file__).resolve().parent /
            "gpu_runs" / "minilm_seed42"} if not suppress else kwargs))

    def evaluation_flags(parser):
        parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
        parser.add_argument("--eval-batch-size", type=int, default=64)
        parser.add_argument("--precision", choices=("fp16", "bf16", "fp32"), default="fp16")

    paths(parser)
    commands = parser.add_subparsers(dest="command", required=True, parser_class=NumericParser)
    prepare_parser = commands.add_parser("prepare", help="download model optionally; prepare local tokens/negatives")
    paths(prepare_parser, True)
    prepare_parser.add_argument("--download-model", action="store_true")
    prepare_parser.add_argument("--query-length", type=int, default=384)
    prepare_parser.add_argument("--doc-length", type=int, default=256)
    prepare_parser.add_argument("--truncation", choices=("head-tail", "head"), default="head-tail")
    prepare_parser.add_argument("--mine-k", type=int, default=64)
    prepare_parser.set_defaults(func=prepare)
    training = commands.add_parser("train", help="fit-only full-transformer contrastive training")
    paths(training, True)
    evaluation_flags(training)
    training.add_argument("--epochs", type=int, default=6)
    training.add_argument("--batch-size", type=int, default=16)
    training.add_argument("--grad-accum", type=int, default=4)
    training.add_argument("--hard-negatives", type=int, default=4)
    training.add_argument("--document-microbatch", type=int, default=32)
    training.add_argument("--lr", type=float, default=2e-5)
    training.add_argument("--weight-decay", type=float, default=.01)
    training.add_argument("--temperature", type=float, default=.05)
    training.add_argument("--symmetric-weight", type=float, default=.25)
    training.add_argument("--warmup-ratio", type=float, default=.1)
    training.add_argument("--save-every", type=int, default=50, help="optimizer steps between resumable saves")
    training.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    training.add_argument("--resume", action="store_true")
    training.set_defaults(func=train)
    evaluation = commands.add_parser("evaluate", help="full-catalog dev evaluation; explicit frozen audit optionally")
    paths(evaluation, True)
    evaluation_flags(evaluation)
    evaluation.add_argument("--split", choices=("dev", "audit"), default="dev")
    evaluation.set_defaults(func=evaluate)
    prediction = commands.add_parser("predict", help="verified ten-product CSV from frozen best checkpoint")
    paths(prediction, True)
    evaluation_flags(prediction)
    prediction.set_defaults(func=predict)
    test = commands.add_parser("self-test", help="offline synthetic tests only; no project data read")
    paths(test, True)
    test.set_defaults(func=self_test)
    return parser


def main(argv=None):
    try:
        args = parser_for().parse_args(argv)
        args.data_dir = args.data_dir.expanduser().resolve()
        args.run_dir = args.run_dir.expanduser().resolve()
        # Keep every experiment artifact out of legacy cache/output/model trees.
        legacy = Path(__file__).resolve().parent
        forbidden = [args.data_dir] + [legacy / name for name in ("cache", "output", "models", ".git")]
        require(not any(args.run_dir == p or p in args.run_dir.parents for p in forbidden), 2)
        if hasattr(args, "eval_batch_size"):
            require(args.eval_batch_size > 0, 2)
        libs()
        args.func(args)
        return 0
    except ExperimentError as error:
        emit(error_code=error.code)
        return error.code
    except KeyboardInterrupt:
        emit(interrupted=1)
        return 130
    except Exception:
        # Never expose a loader/tokenizer traceback that might include private text.
        emit(error_code=1)
        return 1


if __name__ == "__main__":
    sys.exit(main())
