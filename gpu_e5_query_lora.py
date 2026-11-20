"""Query-encoder-only LoRA on E5 with FIXED product vectors (predeclared plan); no score claimed.

    python gpu_e5_query_lora.py self-test
    python gpu_e5_query_lora.py --e5-run E --seal-dir S --run-dir L train [--resume] [--device cuda]
    python gpu_e5_query_lora.py --e5-run E --seal-dir S --run-dir L test  [--device cuda]

GPU_E5_QUERY_LORA_PLAN.json is the only configuration (its sha256 is in every key).
Every stage re-verifies: gpu_e5_probe.load_encoded (prepared/code/public model files in the
HF cache/vector hashes/order) for products and dev; the prepared fit/dev/test token files
(hash-checked by load_prepared); the portable seal via the unedited gpu_e5_adapter.load_seal,
whose E5 identity, product vector sha, order ids and labels must equal the E5 run. Nothing in
E, S or the model cache is written; L must be new (or resumed).

Model: frozen intfloat/e5-base-v2 (BERT, 768-d, 12 layers) with a manual LoRA (r 8, alpha 16,
dropout .05; A kaiming-uniform, B zero) on attention.self.query and .value of every layer
(exactly 24 modules). Only LoRA parameters train; step 0 equals frozen E5 (zero B). Queries
use the original prepared tokens (five reviews, <= 512) and the frozen pooling (mask mean,
L2). Documents are the fixed verified E5 product vectors on the device in float32; no
document forward/backward. Loss: softmax cross-entropy over ALL 50,000 products of
cos/0.03 against each fit query's own gold (fit labels from the seal; no other filter).
fp16 autocast encoder, fp32 logits; non-reentrant gradient checkpointing plus
enable_input_require_grads; batch 8 x accumulation 4 = 32; exactly 500 optimizer steps (one
epoch over a fixed seed-42 permutation); AdamW lr 1e-4 wd .01 on LoRA only; 5% warmup then
cosine; clip 1 after unscale.

Eval at steps 0/250/500 on all 2,000 dev queries: parent-600 pool Recall@10 (selection; pool
ties keep pool order) and full-catalog exact gold ranks in 64-query chunks (ties to the lower
catalog index) for Recall@1/10/200 diagnostics, plus drift from the frozen dev vectors. The
best step must STRICTLY beat step 0, otherwise the run is marked rejected and no test encoding
happens. Checkpoints (adapter-only + optimizer/scheduler/scaler/CPU+CUDA RNG/step) are atomic,
every 50 optimizer steps and before/after each eval; resume uses best.pt if it is ahead of
last.pt. checkpoint_manifest.json = {"files": {"checkpoints/best.pt": {"sha256","size"},
"checkpoints/last.pt": {...}}, "step": int, "epoch": int} after every write. Exports
{dev,test}_e5_lora_pool_scores.npz in the standard extra-score schema. Numeric stdout only;
every exception becomes a numeric code (1 unexpected, 2 CLI, 3 missing, 4 overwrite,
5 no CUDA, 6 nonfinite, 7 hash/identity mismatch).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import gpu_experiment as ge
import gpu_e5_probe as e5
import gpu_e5_adapter as adapter
from gpu_experiment import atomic_json, digest, emit, read_json, require, save_arrays, signature

VERSION = 1
SEED = 42
ROOT = Path(__file__).resolve().parent
PLAN_FILE = ROOT / "GPU_E5_QUERY_LORA_PLAN.json"
CONFIG = {"rank": 8, "alpha": 16, "dropout": .05, "temperature": .03, "batch": 8, "accum": 4, "steps": 500,
          "lr": 1e-4, "weight_decay": .01, "warmup": .05, "clip": 1., "eval_steps": [0, 250, 500],
          "save_every": 50, "rank_chunk": 64, "pool_chunk": 16, "encode_batch": 64, "layers": 12, "hidden": 768}


class Interrupted(Exception):
    """Self-test only."""


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha, dropout):
        super().__init__()
        self.base = base
        for parameter in base.parameters():
            parameter.requires_grad_(False)
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self.scale = alpha / rank
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.base(x) + (self.drop(x) @ self.lora_a.t() @ self.lora_b.t()) * self.scale


def wrap_lora(model, config):
    torch.manual_seed(SEED)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    count = 0
    for layer in model.encoder.layer:
        attention = layer.attention.self
        attention.query = LoRALinear(attention.query, config["rank"], config["alpha"], config["dropout"])
        attention.value = LoRALinear(attention.value, config["rank"], config["alpha"], config["dropout"])
        count += 2
    require(count == 2 * len(model.encoder.layer), 7)
    return count


def lora_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if ".lora_" in k}


def lora_parameters(model):
    return [p for n, p in model.named_parameters() if ".lora_" in n]


# ---------------------------------------------------------------- metrics (pure)
def gold_ranks(q, docs, gold, chunk):
    """Exact 0-based rank of each gold product over the whole catalog; ties to the lower index."""
    ranks = torch.empty(len(q), dtype=torch.long)
    index = torch.arange(docs.shape[0], device=docs.device)
    for start in range(0, len(q), chunk):
        scores = q[start:start + chunk].to(docs.device, torch.float32) @ docs.T
        g = gold[start:start + chunk].to(docs.device)
        target = scores.gather(1, g[:, None])
        higher = (scores > target).sum(1)
        tied_lower = ((scores == target) & (index[None, :] < g[:, None])).sum(1)
        ranks[start:start + chunk] = (higher + tied_lower).cpu()
    return ranks


def pool_scores(q, docs, pool, chunk):
    out = torch.full(pool.shape, float("-inf"))
    for start in range(0, len(pool), chunk):
        part = torch.as_tensor(pool[start:start + chunk], device=docs.device, dtype=torch.long)
        values = torch.einsum("bd,bkd->bk", q[start:start + chunk].to(docs.device, torch.float32), docs[part.clamp_min(0)])
        out[start:start + chunk] = torch.where(part >= 0, values, torch.full_like(values, float("-inf"))).cpu()
    return out.numpy()


def pool_recall(pool, scores, gold, k):
    order = np.argsort(-scores, axis=1, kind="stable")
    return float(np.mean(np.any(np.take_along_axis(pool, order, 1)[:, :k] == gold[:, None], axis=1)))


PREFLIGHT = {"min_mean_cosine": .9999, "max_abs_diff": .005, "max_pool_recall_gap": .002}


def preflight(q_new, q_frozen, docs, pool, gold, chunk):
    """Zero-LoRA queries must reproduce the verified frozen E5 dev vectors and their pool Recall@10."""
    q_new = torch.as_tensor(np.asarray(q_new), dtype=torch.float32)
    q_frozen = torch.as_tensor(np.asarray(q_frozen), dtype=torch.float32)
    require(q_new.shape == q_frozen.shape, 7)
    cosine = (F.normalize(q_new, dim=1) * F.normalize(q_frozen, dim=1)).sum(1)
    original = pool_recall(pool, pool_scores(q_frozen, docs, pool, chunk), gold, 10)  # recomputed, not hard-coded
    baseline = pool_recall(pool, pool_scores(q_new, docs, pool, chunk), gold, 10)
    result = {"mean_cosine": float(cosine.mean()), "max_abs_diff": float((q_new - q_frozen).abs().max()),
              "original_pool_recall_at_10": original, "zero_lora_pool_recall_at_10": baseline}
    require(result["mean_cosine"] > PREFLIGHT["min_mean_cosine"] and result["max_abs_diff"] < PREFLIGHT["max_abs_diff"]
            and abs(baseline - original) <= PREFLIGHT["max_pool_recall_gap"], 7)
    return result


def encode_queries(model, tokens, device, config, precision):
    return torch.from_numpy(ge.encode(model, tokens, device, config["encode_batch"], precision))


def evaluate(model, dev, docs, gold, pool, frozen, device, config, precision, step):
    q = encode_queries(model, dev, device, config, precision)
    require(torch.isfinite(q).all().item(), 6)
    ranks = gold_ranks(q, docs, torch.as_tensor(gold), config["rank_chunk"])
    scores = pool_scores(q, docs, pool, config["pool_chunk"])
    return {"step": step, "pool_recall_at_10": pool_recall(pool, scores, gold, 10),
            "pool_recall_at_1": pool_recall(pool, scores, gold, 1),
            **{f"full_recall_at_{k}": float((ranks < k).float().mean()) for k in (1, 10, 200)},
            "max_abs_drift_from_frozen": float((q - torch.as_tensor(np.asarray(frozen))).abs().max())}


# ---------------------------------------------------------------- training engine
TRACKED = ("checkpoints/best.pt", "checkpoints/last.pt", "adapter_best.pt", "dev_e5_lora_pool_scores.npz",
           "test_e5_lora_pool_scores.npz")
METADATA = ("selection.json", "preflight.json")


def write_manifest(root, step, epoch):
    """colab_checkpoint_sync schema: {"files": {name: {sha256, size}}, "step", "epoch"}; every tracked
    file and selection/preflight metadata that exists is listed under "files" so the mirror verifies it."""
    record = lambda name: {"sha256": digest(root / name), "size": (root / name).stat().st_size}
    atomic_json(root / "checkpoint_manifest.json", {
        "files": {n: record(n) for n in TRACKED + METADATA if (root / n).is_file()},
        "step": int(step), "epoch": int(epoch)})


def atomic_torch(path, value):
    tmp = path.with_name(path.name + ".tmp")
    torch.save(value, tmp)
    os.replace(tmp, path)


def optimizer_step(optimizer, scheduler, scaler, parameters, clip):
    """One update of an accumulation group. The schedule advances only when the scaler
    really applied the update (an fp16 overflow skip leaves weights and LR untouched)."""
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(parameters, clip)
    old = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    updated = scaler.get_scale() >= old
    if updated:
        scheduler.step()
    return updated


def schedule(config):
    warmup = max(1, int(round(config["steps"] * config["warmup"])))
    return lambda s: (s + 1) / warmup if s < warmup else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, config["steps"] - warmup)))


class Trainer:
    def __init__(self, model, root, key, config, device, precision, checkpoint=None):
        self.model, self.root, self.key, self.config, self.device, self.precision = model, root, key, config, device, precision
        (root / "checkpoints").mkdir(parents=True, exist_ok=True)
        self.optimizer = torch.optim.AdamW(lora_parameters(model), lr=config["lr"], weight_decay=config["weight_decay"])
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, schedule(config))
        self.scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16" and device.type == "cuda")
        self.state = {"step": 0, "evaluated": -1, "history": [], "best": None, "skipped": 0}
        if checkpoint is not None:
            model.load_state_dict(checkpoint["adapter"], strict=False)
            self.optimizer.load_state_dict(checkpoint["optimizer"])
            self.scheduler.load_state_dict(checkpoint["scheduler"])
            self.scaler.load_state_dict(checkpoint["scaler"])
            self.state = checkpoint["state"]
            torch.set_rng_state(checkpoint["rng_cpu"])
            if torch.cuda.is_available() and checkpoint["rng_cuda"]:
                torch.cuda.set_rng_state_all(checkpoint["rng_cuda"])

    def payload(self):
        return {"version": VERSION, "key": self.key, "state": self.state, "adapter": lora_state(self.model),
                "optimizer": self.optimizer.state_dict(), "scheduler": self.scheduler.state_dict(),
                "scaler": self.scaler.state_dict(), "rng_cpu": torch.get_rng_state(),
                "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}

    def save(self, name):
        atomic_torch(self.root / "checkpoints" / name, self.payload())
        write_manifest(self.root, self.state["step"], self.state["step"] >= self.config["steps"])

    def run(self, fit, fit_gold, docs, dev, dev_gold, dev_pool, frozen_dev, stop_after=None):
        config, state = self.config, self.state
        need = config["steps"] * config["batch"] * config["accum"]
        order = np.random.default_rng(SEED).permutation(len(fit_gold))
        require(len(order) >= need, 7)
        gold_device = torch.as_tensor(fit_gold, dtype=torch.long, device=self.device)
        if not (self.root / "checkpoints" / "last.pt").exists():
            self.save("last.pt")
        while True:
            if state["step"] in config["eval_steps"] and state["evaluated"] < state["step"]:
                self.save("last.pt")  # before evaluation
                record = evaluate(self.model, dev, docs, dev_gold, dev_pool, frozen_dev, self.device, config,
                                  self.precision, state["step"])
                state["history"].append(record)
                state["evaluated"] = state["step"]
                if state["best"] is None or record["pool_recall_at_10"] > state["best"]["pool_recall_at_10"]:
                    state["best"] = record
                    self.save("best.pt")
                self.save("last.pt")  # after evaluation
                emit(**record, best_step=state["best"]["step"])
            if state["step"] >= config["steps"]:
                return state
            self.model.train()
            self.optimizer.zero_grad(set_to_none=True)
            for k in range(config["accum"]):
                micro = state["step"] * config["accum"] + k
                ids = order[micro * config["batch"]:(micro + 1) * config["batch"]]
                inputs = ge.batch_tokens(fit, ids, self.device)
                with ge.amp_context(self.device, self.precision):
                    q = ge.embed(self.model, inputs)
                logits = q.float() @ docs.T / config["temperature"]  # fp32 over the whole catalog
                loss = F.cross_entropy(logits, gold_device[torch.as_tensor(ids, device=self.device)])
                require(torch.isfinite(loss).item(), 6)
                self.scaler.scale(loss / config["accum"]).backward()
            updated = optimizer_step(self.optimizer, self.scheduler, self.scaler, lora_parameters(self.model), config["clip"])
            state["skipped"] += int(not updated)
            state["step"] += 1  # counts the 500 fixed batch groups (one epoch), updated or skipped
            if state["step"] % config["save_every"] == 0:
                self.save("last.pt")
                emit(step=state["step"], loss=float(loss.detach()), lr=float(self.scheduler.get_last_lr()[0]),
                     skipped_updates=state["skipped"])
                if stop_after is not None and state["step"] >= stop_after:
                    raise Interrupted()


def load_checkpoint(path, key):
    require(path.is_file(), 7)
    value = torch.load(path, map_location="cpu", weights_only=False)  # own run files only
    require(value["version"] == VERSION and value["key"] == key, 7)
    return value


def resumed(root, key):
    last = load_checkpoint(root / "checkpoints" / "last.pt", key)
    best_path = root / "checkpoints" / "best.pt"
    if best_path.exists():
        best = load_checkpoint(best_path, key)
        if (best["state"]["evaluated"], best["state"]["step"]) > (last["state"]["evaluated"], last["state"]["step"]):
            last = best
    return last


# ---------------------------------------------------------------- verified inputs
def verified_inputs(args, splits):
    require(args.seal_dir is not None and args.e5_run is not None, 3)
    require((args.seal_dir / "seal.json").is_file(), 3)
    products = e5.load_encoded(args.e5_run, "products")  # public weights, code, prepared, vector hash, order
    dev = e5.load_encoded(args.e5_run, "dev")
    manifest, vectors, order, labels, pools = adapter.load_seal(args.seal_dir)
    meta = products["meta"]
    require(manifest["e5_meta"] == meta and dev["meta"] == meta
            and manifest["splits"]["products"]["vector_sha256"] == products["vector_sha256"]
            and order["products"] == products["order_ids"] and order["dev"] == dev["order_ids"], 7)
    tokens = {}
    for split in splits:
        with np.load(args.e5_run / "prepared" / f"{split}.npz", allow_pickle=False) as z:  # hash-checked artifact
            tokens[split] = {"ids": z["ids"], "mask": z["mask"], "query_ids": [str(v) for v in z["query_ids"].tolist()]}
        require(tokens[split]["query_ids"] == order[split] and len(tokens[split]["ids"]) == meta["counts"][split], 7)
    require(len(labels["fit"]) == meta["counts"]["fit"] and len(labels["dev"]) == meta["counts"]["dev"], 7)
    key = {"version": VERSION, "config": CONFIG, "plan_sha256": digest(PLAN_FILE), "code_sha256": digest(Path(__file__)),
           "seal_fingerprint": manifest["fingerprint"], "e5_fingerprint": meta["fingerprint"],
           "weights_sha256": meta["weights_sha256"], "products_vector_sha256": products["vector_sha256"],
           "pool_fingerprint": manifest["pool_fingerprint"]}
    return {"products": products, "dev": dev, "manifest": manifest, "labels": labels, "pools": pools,
            "tokens": tokens, "key": key}


def lora_model(args, device, gradient_checkpointing):
    model = e5.load_model(argparse.Namespace(run_dir=args.e5_run), device)  # verified public weights, frozen
    require(model.config.hidden_size == CONFIG["hidden"] and model.config.num_hidden_layers == CONFIG["layers"], 7)
    require(wrap_lora(model, CONFIG) == 2 * CONFIG["layers"], 7)
    model.to(device)
    if gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    return model


def scoring_config(key, best):
    return {"kind": "e5_query_lora_fixed_documents", **key, "selected_step": best["step"],
            "selection": "dev parent-600 pool Recall@10, strict improvement over step 0; selection-biased"}


def export(path, pool, scores, ids, checkpoint, hashes, config):
    save_arrays(path, pool=pool, scores=scores.astype(np.float32), query_ids=np.asarray(ids),
                checkpoint_sha256=np.array(checkpoint), data_hashes_json=np.array(json.dumps(hashes, sort_keys=True)),
                scoring_config_json=np.array(json.dumps(config, sort_keys=True)))


def device_of(args):
    if args.device == "cuda":
        require(torch.cuda.is_available(), 5)
    return torch.device(args.device)


def train(args):
    device = device_of(args)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    bundle = verified_inputs(args, ("fit", "dev"))
    require("dev" in bundle["pools"], 3)
    require(not (args.run_dir / "selection.json").exists(), 4)
    if not args.resume:
        require(not args.run_dir.exists() or not any(args.run_dir.iterdir()), 4)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    key = bundle["key"]
    docs = torch.as_tensor(np.asarray(bundle["products"]["vectors"]), dtype=torch.float32, device=device)
    model = lora_model(args, device, gradient_checkpointing=True)
    # Integration preflight BEFORE any checkpoint load or gradient: zero LoRA == verified frozen E5.
    check = preflight(encode_queries(model, bundle["tokens"]["dev"], device, CONFIG, args.precision),
                      bundle["dev"]["vectors"], docs, bundle["pools"]["dev"], bundle["labels"]["dev"], CONFIG["pool_chunk"])
    atomic_json(args.run_dir / "preflight.json", {**check, "thresholds": PREFLIGHT, "key": key})
    emit(preflight_passed=1, **check)
    checkpoint = resumed(args.run_dir, key) if args.resume and (args.run_dir / "checkpoints" / "last.pt").exists() else None
    trainer = Trainer(model, args.run_dir, key, CONFIG, device, args.precision, checkpoint)
    state = trainer.run(bundle["tokens"]["fit"], bundle["labels"]["fit"], docs, bundle["tokens"]["dev"],
                        bundle["labels"]["dev"], bundle["pools"]["dev"], bundle["dev"]["vectors"])
    best = state["best"]
    accepted = best["step"] > 0
    result = {"key": key, "history": state["history"], "best": best, "accepted": accepted,
              "skipped_fp16_steps": state["skipped"], "selection_biased_dev": True, "audit_used": False}
    if accepted:
        chosen = load_checkpoint(args.run_dir / "checkpoints" / "best.pt", key)
        adapter_path = args.run_dir / "adapter_best.pt"
        atomic_torch(adapter_path, {"adapter": chosen["adapter"], "key": key, "step": best["step"]})
        model.load_state_dict(chosen["adapter"], strict=False)
        q = encode_queries(model, bundle["tokens"]["dev"], device, CONFIG, args.precision)
        sha = digest(adapter_path)
        export(args.run_dir / "dev_e5_lora_pool_scores.npz", bundle["pools"]["dev"],
               pool_scores(q, docs, bundle["pools"]["dev"], CONFIG["pool_chunk"]), bundle["tokens"]["dev"]["query_ids"],
               sha, bundle["manifest"]["data_hashes"], scoring_config(key, best))
        result["adapter_sha256"] = sha
    atomic_json(args.run_dir / "selection.json", result)
    write_manifest(args.run_dir, state["step"], state["step"] >= CONFIG["steps"])  # adds adapter/dev export/selection
    emit(training_complete=1, best_step=best["step"], accepted=int(accepted),
         best_pool_recall_at_10=best["pool_recall_at_10"], baseline_pool_recall_at_10=state["history"][0]["pool_recall_at_10"])


def test(args):
    device = device_of(args)
    target = args.run_dir / "test_e5_lora_pool_scores.npz"
    require(not target.exists(), 4)
    require((args.run_dir / "selection.json").is_file(), 3)  # train has not completed
    selection = read_json(args.run_dir / "selection.json")
    require(selection["accepted"] is True, 7)  # rejected baseline: no test encoding
    bundle = verified_inputs(args, ("test",))
    require(selection["key"] == bundle["key"] and "test" in bundle["pools"], 7)
    require(digest(args.run_dir / "adapter_best.pt") == selection["adapter_sha256"], 7)
    chosen = torch.load(args.run_dir / "adapter_best.pt", map_location="cpu", weights_only=False)
    require(chosen["key"] == bundle["key"] and chosen["step"] == selection["best"]["step"], 7)
    model = lora_model(args, device, gradient_checkpointing=False)
    model.load_state_dict(chosen["adapter"], strict=False)
    docs = torch.as_tensor(np.asarray(bundle["products"]["vectors"]), dtype=torch.float32, device=device)
    q = encode_queries(model, bundle["tokens"]["test"], device, CONFIG, args.precision)
    export(target, bundle["pools"]["test"], pool_scores(q, docs, bundle["pools"]["test"], CONFIG["pool_chunk"]),
           bundle["tokens"]["test"]["query_ids"], selection["adapter_sha256"], bundle["manifest"]["data_hashes"],
           scoring_config(bundle["key"], selection["best"]))
    previous = read_json(args.run_dir / "checkpoint_manifest.json")
    write_manifest(args.run_dir, previous["step"], previous["epoch"])  # adds the test export
    emit(test_export_complete=1, queries=len(bundle["tokens"]["test"]["query_ids"]))


# ---------------------------------------------------------------- self-test
def self_test(args):
    """Synthetic tiny BERT + tokens + fixed documents; CPU fp32. No data, no download."""
    from transformers import BertConfig, BertModel
    torch.set_num_threads(1)
    rng = np.random.default_rng(0)
    checks = 0
    config = dict(CONFIG, steps=6, accum=2, batch=2, eval_steps=[0, 3, 6], save_every=1, rank_chunk=3, pool_chunk=2,
                  encode_batch=3, layers=2, hidden=16, warmup=.2)
    bert = BertConfig(vocab_size=200, hidden_size=16, num_hidden_layers=2, num_attention_heads=2, intermediate_size=32,
                      max_position_embeddings=64, hidden_dropout_prob=0., attention_probs_dropout_prob=0.)

    def fresh():
        torch.manual_seed(1)
        model = BertModel(bert, add_pooling_layer=False)
        for p in model.parameters():
            p.requires_grad_(False)
        return model

    def tokens(n):
        ids = rng.integers(5, 200, size=(n, 12)).astype(np.int32)
        mask = np.ones((n, 12), np.uint8)
        mask[:, 9:] = 0
        ids[:, 9:] = 0
        return {"ids": ids, "mask": mask}

    cpu = torch.device("cpu")
    fit, dev = tokens(24), tokens(5)
    docs = F.normalize(torch.randn(40, 16), dim=1)
    fit_gold, dev_gold = rng.integers(0, 40, 24), rng.integers(0, 40, 5)
    pool = np.stack([np.r_[dev_gold[i], rng.choice(40, 7, replace=False)] for i in range(5)]).astype(np.int32)
    pool[:, -1] = -1
    base = fresh()
    frozen = ge.encode(base, dev, cpu, 3, "fp32")
    model = fresh()
    require(wrap_lora(model, config) == 4 and len(lora_parameters(model)) == 8)
    require(all(p.requires_grad == (".lora_" in n) for n, p in model.named_parameters()))
    require(np.allclose(ge.encode(model, dev, cpu, 3, "fp32"), frozen, atol=1e-6))  # zero B == frozen
    zero = ge.encode(model, dev, cpu, 3, "fp32")
    passed = preflight(zero, frozen, docs, pool, dev_gold, 2)
    require(passed["mean_cosine"] > .9999 and abs(passed["zero_lora_pool_recall_at_10"] - passed["original_pool_recall_at_10"]) <= .002)
    for broken in (zero[::-1].copy(), F.normalize(torch.as_tensor(zero) + .2 * torch.randn(zero.shape), dim=1).numpy()):
        try:  # wrong query order / wrong pooling-like drift must stop before training
            preflight(broken, frozen, docs, pool, dev_gold, 2)
        except ge.ExperimentError as error:
            require(error.code == 7)
        else:
            raise AssertionError("broken preflight accepted")
    checks += 1
    before = {k: v.clone() for k, v in model.state_dict().items() if ".lora_" not in k}
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.train()
    q = ge.embed(model, ge.batch_tokens(fit, np.arange(4), cpu))
    loss = F.cross_entropy(q.float() @ docs.T / .03, torch.as_tensor(fit_gold[:4]))
    loss.backward()
    grads = {n: p.grad for n, p in model.named_parameters() if p.grad is not None}
    require(grads and all(".lora_" in n for n in grads) and any(g.abs().sum() > 0 for n, g in grads.items() if "lora_b" in n))
    checks += 1
    ranks = gold_ranks(torch.tensor([[1., 0.], [0., 1.]]), torch.tensor([[1., 0.], [1., 0.], [0., 1.], [0., 1.]]),
                       torch.tensor([1, 2]), chunk=1)
    require(ranks.tolist() == [1, 0])  # ties: the lower index ranks first
    out = pool_scores(torch.tensor([[1., 0.]]), torch.tensor([[1., 0.], [0., 1.]]), np.array([[1, 0, -1]]), chunk=1)
    require(np.isneginf(out[0, 2]) and out[0, 1] == 1 and pool_recall(np.array([[1, 0, -1]]), out, np.array([0]), 1) == 1)
    checks += 1
    old = dict(CONFIG)
    CONFIG.update(config)
    try:
        with tempfile.TemporaryDirectory(prefix="e5_lora_", ignore_cleanup_errors=True) as temporary:
            root = Path(temporary)
            key = {"synthetic": 1}
            full_model = fresh()
            wrap_lora(full_model, config)
            full = Trainer(full_model, root / "full", key, config, cpu, "fp32")
            state = full.run(fit, fit_gold, docs, dev, dev_gold, pool, frozen)
            require([h["step"] for h in state["history"]] == [0, 3, 6] and state["step"] == 6)
            require(state["history"][0]["max_abs_drift_from_frozen"] < 1e-5)  # step 0 == frozen
            after = {k: v for k, v in full_model.state_dict().items() if ".lora_" not in k}
            require(all(torch.equal(before[k], after[k]) for k in before))  # frozen base unchanged
            require(any(v.abs().sum() > 0 for k, v in lora_state(full_model).items() if "lora_b" in k))
            manifest = read_json(root / "full" / "checkpoint_manifest.json")
            require(set(manifest["files"]) == {"checkpoints/best.pt", "checkpoints/last.pt"} and manifest["step"] == 6
                    and manifest["epoch"] == 1 and state["skipped"] == 0)
            # Final artifacts join the manifest: adapter, dev/test exports, selection/preflight metadata.
            atomic_torch(root / "full" / "adapter_best.pt", {"adapter": lora_state(full_model), "key": key, "step": 6})
            for name in ("dev_e5_lora_pool_scores.npz", "test_e5_lora_pool_scores.npz"):
                export(root / "full" / name, pool, np.zeros(pool.shape, np.float32), [f"q{i}" for i in range(5)], "sha",
                       {"catalog.json": "c"}, {"kind": "synthetic"})
            atomic_json(root / "full" / "selection.json", {"accepted": True})
            atomic_json(root / "full" / "preflight.json", {"ok": 1})
            write_manifest(root / "full", 6, 1)
            final = read_json(root / "full" / "checkpoint_manifest.json")
            require(set(final["files"]) == set(TRACKED + METADATA) and set(final) == {"files", "step", "epoch"}
                    and all(final["files"][n]["sha256"] == digest(root / "full" / n) for n in TRACKED + METADATA)
                    and not list((root / "full").glob("*.tmp")))
            import colab_checkpoint_sync as sync  # the real mirror validator with the root's name overrides
            saved_names = (sync.CHECKPOINTS, sync.METADATA)
            sync.CHECKPOINTS, sync.METADATA = TRACKED, METADATA
            try:
                sync.validate_manifest(final)
            finally:
                sync.CHECKPOINTS, sync.METADATA = saved_names
            checks += 1
            # GradScaler overflow skip: no weight change, no LR advance; a real update advances once.
            class FakeScaler:
                def __init__(self, skip):
                    self.scale, self.skip = 8., skip
                def unscale_(self, optimizer):
                    pass
                def get_scale(self):
                    return self.scale
                def step(self, optimizer):
                    if not self.skip:
                        optimizer.step()
                def update(self):
                    self.scale = self.scale / 2 if self.skip else self.scale
            weight = nn.Parameter(torch.ones(3))
            opt = torch.optim.AdamW([weight], lr=.1)
            sched = torch.optim.lr_scheduler.LambdaLR(opt, schedule(config))
            weight.grad = torch.ones(3)
            require(optimizer_step(opt, sched, FakeScaler(True), [weight], 1.) is False
                    and sched.last_epoch == 0 and torch.equal(weight.detach(), torch.ones(3)))
            weight.grad = torch.ones(3)
            require(optimizer_step(opt, sched, FakeScaler(False), [weight], 1.) is True
                    and sched.last_epoch == 1 and not torch.equal(weight.detach(), torch.ones(3)))
            checks += 1
            part_model = fresh()
            wrap_lora(part_model, config)
            try:
                Trainer(part_model, root / "part", key, config, cpu, "fp32").run(
                    fit, fit_gold, docs, dev, dev_gold, pool, frozen, stop_after=4)
            except Interrupted:
                pass
            else:
                raise AssertionError
            again_model = fresh()
            wrap_lora(again_model, config)
            again = Trainer(again_model, root / "part", key, config, cpu, "fp32", resumed(root / "part", key))
            state2 = again.run(fit, fit_gold, docs, dev, dev_gold, pool, frozen)
            require(all(torch.equal(a, b) for a, b in zip(lora_state(full_model).values(), lora_state(again_model).values()))
                    and state2["history"] == state["history"])
            checks += 1
            stale = load_checkpoint(root / "full" / "checkpoints" / "best.pt", key)
            gap = root / "gap" / "checkpoints"
            gap.mkdir(parents=True)
            torch.save(stale, gap / "best.pt")
            torch.save({**stale, "state": {**stale["state"], "evaluated": stale["state"]["evaluated"] - 1}}, gap / "last.pt")
            require(resumed(root / "gap", key)["state"]["evaluated"] == stale["state"]["evaluated"])
            checks += 1
            config_out = scoring_config({"seal_fingerprint": "s"}, state["best"])
            for name in ("dev.npz", "test.npz"):
                export(root / name, pool, out.repeat(5, 0)[:, :1].repeat(8, 1) * 0, [f"q{i}" for i in range(5)], "sha",
                       {"catalog.json": "c"}, config_out)
            configs = []
            for name in ("dev.npz", "test.npz"):
                with np.load(root / name, allow_pickle=False) as z:
                    require(set(z.files) == {"pool", "scores", "query_ids", "checkpoint_sha256", "data_hashes_json",
                                             "scoring_config_json"})
                    configs.append(str(z["scoring_config_json"]))
            require(configs[0] == configs[1])
            checks += 1
    finally:
        CONFIG.clear()
        CONFIG.update(old)
    require(json.loads(PLAN_FILE.read_text(encoding="utf-8"))["optimisation"]["optimizer_steps"] == CONFIG["steps"])
    emit(self_test_passed=1, checks=checks)


# ---------------------------------------------------------------- CLI
def parser_for():
    parser = ge.NumericParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    def paths(p, suppress=False):
        default = lambda value: argparse.SUPPRESS if suppress else value
        p.add_argument("--e5-run", type=Path, default=default(None))
        p.add_argument("--seal-dir", type=Path, default=default(None))
        p.add_argument("--run-dir", type=Path, default=default(ROOT / "gpu_runs" / "e5_query_lora_v1"))
        p.add_argument("--device", choices=("cuda", "cpu"), default=default("cuda"))
        p.add_argument("--precision", choices=("fp16", "fp32"), default=default("fp16"))

    paths(parser)
    commands = parser.add_subparsers(dest="command", required=True, parser_class=ge.NumericParser)
    for name, func in (("train", train), ("test", test), ("self-test", self_test)):
        p = commands.add_parser(name)
        paths(p, True)
        if name == "train":
            p.add_argument("--resume", action="store_true")
        p.set_defaults(func=func)
    return parser


def main(argv=None):
    try:
        args = parser_for().parse_args(argv)
        for name in ("e5_run", "seal_dir", "run_dir"):
            value = getattr(args, name)
            setattr(args, name, None if value is None else value.expanduser().resolve())
        inside = lambda a, b: a == b or b in a.parents
        sources = [p for p in (args.e5_run, args.seal_dir) if p is not None]
        legacy = [ROOT / n for n in ("cache", "output", "models", ".git")]
        require(not any(inside(args.run_dir, p) or inside(p, args.run_dir) for p in sources + legacy), 2)
        ge.libs()
        args.func(args)
        return 0
    except ge.ExperimentError as error:
        emit(error_code=error.code)
        return error.code
    except KeyboardInterrupt:
        emit(interrupted=1)
        return 130
    except Exception as error:
        code = getattr(error, "code", None)  # numeric codes from reused modules
        emit(error_code=code if isinstance(code, int) else 1)
        return code if isinstance(code, int) else 1


if __name__ == "__main__":
    sys.exit(main())
