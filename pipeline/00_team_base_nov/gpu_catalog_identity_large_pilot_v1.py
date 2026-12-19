"""Paired pristine E5-large catalog-identity curriculum. OFFLINE; no DEV/TEST.

run --mode profile|full --preparer FILE --preparer-sha SHA --prepared-dir DIR
 --prepared-sha SHA --model-dir LOCAL --mining-vectors NPY --mining-sha SHA
 --model-proof JSON --model-proof-sha SHA --plan JSON --plan-sha SHA
 --run-dir NEW [--max-seconds CAP]
Default profile: ONLY discarded FIT/catalog steps, no quality or retained fit.
Full plans authorize inline mandatory profiling/reset/admission, not a blind fit.
Public weights never appear in outputs. No automatic resume/fallback/network.
"""
from __future__ import annotations
import argparse
import contextlib
import copy
import hashlib
import importlib.util
import json
import logging
import math
import os
from pathlib import Path
import random
import sys
import tempfile
import time
PROCESS_START = time.monotonic()
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.dont_write_bytecode = True
if __name__ == "__main__" and sys.argv[1:] == ["self-test"]: os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as TF

PREPARER_SHA = "beb0bde4b37774197ff272a9ed11a343bccb34187a93e742b16d50f8f3b7cd2c"
PREPARER_FILE = "catalog_identity_prepare_v1.py"
BASE_MINING_MODEL = "intfloat/e5-base-v2"
BASE_MINING_REVISION = "f52bf8ec8c7124536f0efb74aca902b2995e5bcd"
BASE_MINING_WEIGHTS_SHA = "d0d559c47d5f71b1d280b13b62a2657f3e3bc70c0786f9ab91a36545e6a8f693"
MODEL = "intfloat/e5-large-v2"
MODEL_REPO = "intfloat/e5-large-v2"
REVISION = "f169b11e22de13617baa190a028a32f3493550b6"
WEIGHTS_SHA = "d741c1a688a6169af0ecb5a047c44645cd992c31e1bf431269f98bba9ae2911a"
WEIGHTS_SIZE = 1340616616
CONFIG_SHA = "2394ce5c9ffac96c88496de5d7a92f5d3fec1015b9d25f9f85545f13dfd7a269"
HIDDEN_SIZE, LAYERS, HEADS = 1024, 24, 16
TOKENIZER_PROOF_SHA = "c4c56ad33331763e129c4c02b65f9efbf98a5a435f07f57a31341c1e5f297fd4"
MODEL_PROOF_SHA = "218447068fce7e764fe7af1504cafcd1bda5c412076a434aaec465af61579858"
ORDER_SHA = "ea184bafcecd6e712cf7df1adeafdd455c72724793ffe703d5157e069f2061a4"
MODEL_FILES = {
    "config.json": ("2394ce5c9ffac96c88496de5d7a92f5d3fec1015b9d25f9f85545f13dfd7a269", 616),
    "model.safetensors": ("d741c1a688a6169af0ecb5a047c44645cd992c31e1bf431269f98bba9ae2911a", 1340616616),
    "tokenizer.json": ("d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66", 711396),
    "tokenizer_config.json": ("ae83fa6ca0333117ff12606020af925d648667ef70d92ff7f27d781ba0ca4544", 314),
    "special_tokens_map.json": ("b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3", 125),
    "vocab.txt": ("07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3", 231508),
}
PROFILE_CHILD, PROFILE_OUTER, FULL_CHILD, FULL_OUTER = 1200, 1800, 28200, 28800
CHILD_MAX_CAP, OUTER_CAP = 28200, 28800
GPU_COUNT = 2
CONFIG = {
    "kind": "catalog_identity_large_paired_pilot_v1", "version": 1, "seed": 42,
    "preparer": "catalog_identity_prepare_v1.py", "preparer_sha256": "beb0bde4b37774197ff272a9ed11a343bccb34187a93e742b16d50f8f3b7cd2c",
    "model": MODEL, "revision": REVISION, "weights_sha256": WEIGHTS_SHA,
    "model_proof_sha256": MODEL_PROOF_SHA, "tokenizer_proof_sha256": TOKENIZER_PROOF_SHA,
    "hidden_size": 1024, "layers": 24, "heads": 16, "trainable_tensors": 96,
    "rank": 8, "alpha": 16, "dropout": 0.0, "trainable_parameters": 786432,
    "modules": ["query", "value"], "precision": "fp16_autocast_fp32_pool_loss",
    "batch": 64, "micro_global": 8, "evaluation_batch": 64, "temperature": 0.03,
    "ssl_updates": 782, "query_updates": 250, "negatives": 7, "hard_prefix": 32,
    "query_schedule_amendment": "PM_20261130_500_to_250_before_any_large_profile_or_quality",
    "query_bank_positions": 512, "ssl_symmetric": True, "ssl_min_eligible": 30000,
    "ssl_order": "seeded_greedy_unused_anchor_then_seven_unused_siblings",
    "sibling_k": 16, "sibling_groups": 7, "stable_ties": "catalog_index",
    "mining_vectors_use": "generic_base_mining_only", "product_alias": "exact_native_d_ids",
    "lr": 0.0001, "weight_decay": 0.01, "betas": [0.9, 0.999], "eps": 1e-8,
    "ssl_warmup": 79, "query_warmup": 25, "schedule": "warmup_cosine", "clip": 1.0,
    "amp_initial_scale": 1024.0, "amp_growth_interval": 2000, "same_batch_max_retries": 7,
    "replay_tolerance": 0.00001, "data_parallel": True, "gpu_count": 2,
    "profile_steps": 3, "forecast_factor": 1.5, "reserve_seconds": 900,
    "peak_cuda_bytes_per_gpu": 13958643712, "anchor_dtype": "float16_renorm_float32",
    "trim_batch_padding": True, "supervised_train": 14400, "validation": 1600,
    "query_row_policy": "exclude_report_fewer_than_seven_nonalias_negatives_cycle_eligible",
    "validation_after_both_terminals": True, "terminal_only": True,
    "transductive_unlabeled_catalog": True, "dev_used": False, "test_used": False,
    "audit_used": False, "internal_promotion_net_hits": 32, "no_automatic_dev_or_test": True,
}
SCIENCE = CONFIG


class Error(Exception):
    def __init__(self, code=7): self.code = code
def need(v, code=7):
    if not v: raise Error(code)
def canonical(x): return json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
def signature(x): return hashlib.sha256(canonical(x)).hexdigest()
def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""): h.update(b)
    return h.hexdigest()
def record(p): return {"sha256": sha(p), "size": Path(p).stat().st_size}
def emit(**values):
    need(all(type(v) in (int, float) and math.isfinite(v) for v in values.values()), 6)
    print(json.dumps(values, sort_keys=True, allow_nan=False), flush=True)
def typed_subset(body, expected):
    need(type(body) is type(expected))
    if type(expected) is dict:
        for k, v in expected.items(): need(k in body); typed_subset(body[k], v)
    elif type(expected) in (list, tuple):
        need(len(body) == len(expected))
        for a, b in zip(body, expected): typed_subset(a, b)
    else: need(body == expected)


class Clock:
    def __init__(self, seconds, start=None): self.start = time.monotonic() if start is None else start; self.seconds = float(seconds)
    def remaining(self): return self.seconds - (time.monotonic() - self.start)
    def check(self): need(self.remaining() > 0, 4)


def load_preparer(path, expected):
    need(expected == PREPARER_SHA and sha(path) == expected and not Path(path).is_symlink())
    spec = importlib.util.spec_from_file_location("_catalog_identity_preparer", path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    need(sha(path) == expected); return module


def atomic_torch(path, value):
    p = Path(path); temp = p.with_name(p.name + ".partial"); need(not p.exists() and not temp.exists(), 4)
    with temp.open("xb") as f: torch.save(value, f); f.flush(); os.fsync(f.fileno())
    os.replace(temp, p)


def atomic_npy(path, array):
    p = Path(path); temp = p.with_name(p.name + ".partial"); need(not p.exists() and not temp.exists(), 4)
    with temp.open("xb") as f: np.save(f, array, allow_pickle=False); f.flush(); os.fsync(f.fileno())
    os.replace(temp, p)


def capture_rng():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}
def restore_rng(x):
    random.setstate(x["python"]); np.random.set_state(x["numpy"]); torch.set_rng_state(x["torch"])
    if x["cuda"]: torch.cuda.set_rng_state_all(x["cuda"])


def same_tree(a, b):
    if type(a) is not type(b): return False
    if isinstance(a, torch.Tensor): return torch.equal(a, b)
    if isinstance(a, dict): return set(a) == set(b) and all(same_tree(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)): return len(a) == len(b) and all(same_tree(x, y) for x, y in zip(a, b))
    return a == b


class LoRA(nn.Module):
    def __init__(self, base, rank=8, alpha=16):
        super().__init__(); self.base = base; base.requires_grad_(False); self.scale = alpha / rank
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features, dtype=base.weight.dtype, device=base.weight.device))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, dtype=base.weight.dtype, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
    def forward(self, x): return self.base(x) + ((x @ self.lora_a.T) @ self.lora_b.T) * self.scale


def inject_lora(backbone, production=True):
    backbone.requires_grad_(False)
    for layer in backbone.encoder.layer:
        layer.attention.self.query = LoRA(layer.attention.self.query)
        layer.attention.self.value = LoRA(layer.attention.self.value)
    named = [(k, p) for k, p in backbone.named_parameters() if p.requires_grad]
    need(all(k.endswith(("lora_a", "lora_b")) for k, p in named))
    if production: need(len(named) == 96 and sum(p.numel() for k, p in named) == 786432)
    return backbone


class Encoder(nn.Module):
    def __init__(self, backbone): super().__init__(); self.backbone = backbone
    def forward(self, ids, masks):
        ctx = torch.autocast("cuda", dtype=torch.float16) if ids.is_cuda else contextlib.nullcontext()
        with ctx: hidden = self.backbone(input_ids=ids, attention_mask=masks).last_hidden_state
        w = masks.float().unsqueeze(-1)
        pooled = (hidden.float() * w).sum(1) / w.sum(1)
        need(bool(torch.isfinite(pooled).all()) and bool((pooled.norm(dim=-1) > 0).all()), 6)
        return TF.normalize(pooled, dim=-1)


def underlying(net): return net.module if isinstance(net, nn.DataParallel) else net
def trainable(net): return [p for p in net.parameters() if p.requires_grad]
def adapter_state(net):
    return {k: p.detach().cpu().clone() for k, p in underlying(net).named_parameters() if p.requires_grad}
def restore_adapter(net, state):
    named = {k: p for k, p in underlying(net).named_parameters() if p.requires_grad}; need(set(named) == set(state))
    with torch.no_grad():
        for k, p in named.items(): need(p.shape == state[k].shape); p.copy_(state[k].to(p.device))
def adapter_hash(state): return signature({k: hashlib.sha256(v.numpy().tobytes()).hexdigest() for k, v in state.items()})


def verify_assets(p, directory):
    # Prepared IDs originate from BASE. Only the four tokenizer assets must be
    # identical; the Large config/weights are a separate pristine backbone.
    need(all(MODEL_FILES[k] == value for k, value in p.ASSETS.items() if k != "config.json"))
    result = {name: p.verify(Path(directory) / name, digest, size) for name, (digest, size) in MODEL_FILES.items()}
    cfg = p.read(Path(directory) / "config.json")
    typed_subset(cfg, {"model_type": "bert", "hidden_size": 1024, "num_hidden_layers": 24,
        "num_attention_heads": 16, "intermediate_size": 4096, "vocab_size": 30522, "max_position_embeddings": 512})
    return result


def check_model_proof(body):
    typed_subset(body, {"version": 1, "kind": "root_public_large_catalog_model_proof_v1", "signed_by": "PM",
        "model": MODEL, "revision": REVISION,
        "architecture": {"hidden_size": HIDDEN_SIZE, "num_hidden_layers": LAYERS,
            "num_attention_heads": HEADS, "vocab_size": 30522},
        "local_weight_download": False, "private_data_read": False, "trained_checkpoint_used_as_base": False,
        "runtime_weights_must_be_verified": True, "tokenizer_proof_sha256": TOKENIZER_PROOF_SHA,
        "files": {k: {"sha256": digest, "size": size} for k, (digest, size) in MODEL_FILES.items() if k != "model.safetensors"},
        "weights": {"file": "model.safetensors", "sha256": WEIGHTS_SHA, "size": WEIGHTS_SIZE}})
    proof = body["tokenizer_proof"]
    # c4c56... identifies the original CRLF proof bytes, not canonical JSON.
    # The complete nested proof is sealed by the outer raw MODEL_PROOF_SHA.
    typed_subset(proof, {"model": MODEL, "revision": REVISION, "weights_sha256": WEIGHTS_SHA,
        "weights_size": WEIGHTS_SIZE, "hidden_size": HIDDEN_SIZE, "layers": LAYERS, "vocab_size": 30522,
        "provided_token_arrays_reusable": True, "weights_downloaded": False, "provided_data_read": False})
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        typed_subset(proof["tokenizer_compatibility"][name], {"base_sha256": MODEL_FILES[name][0],
            "large_sha256": MODEL_FILES[name][0], "semantic_compatibility": True})


def verify_model_proof(p, path, expected):
    need(expected == MODEL_PROOF_SHA)
    rec = p.verify(path, expected); need(rec["size"] <= 2 << 20)
    check_model_proof(p.read(path)); return rec


def load_model(directory):
    from transformers import AutoModel
    logging.disable(logging.CRITICAL)
    with open(os.devnull, "w") as quiet, contextlib.redirect_stdout(quiet), contextlib.redirect_stderr(quiet):
        base, info = AutoModel.from_pretrained(directory, local_files_only=True, use_safetensors=True,
            output_loading_info=True, attn_implementation="eager")
    need(not any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")))
    need(base.config.hidden_size == HIDDEN_SIZE and base.config.num_hidden_layers == LAYERS
        and base.config.num_attention_heads == HEADS)
    torch.manual_seed(42); model = Encoder(inject_lora(base)).eval().cuda(0)
    return nn.DataParallel(model, device_ids=[0, 1]).eval()


def resources():
    for i in range(GPU_COUNT): need(torch.cuda.max_memory_allocated(i) <= SCIENCE["peak_cuda_bytes_per_gpu"], 5)


def packed(data, name, rows): return data[name + "_ids"][rows], data[name + "_mask"][rows]


def encode(net, ids, masks, device, batch, clock=None):
    chunks = []
    for start in range(0, len(ids), batch):
        if clock: clock.check()
        x, a = ids[start:start + batch], masks[start:start + batch]
        width = int(a.sum(1).max()); need(width > 0)
        chunks.append(net(torch.as_tensor(x[:, :width].astype(np.int64), device=device),
                          torch.as_tensor(a[:, :width].astype(np.int64), device=device)))
    return torch.cat(chunks)


@torch.no_grad()
def encode_eval(net, ids, masks, device, batch, clock=None):
    return encode(net, ids, masks, device, batch, clock)


def info_loss(a, b, positives, symmetric=False):
    scores = a.float() @ b.float().T / SCIENCE["temperature"]
    need(positives.shape == scores.shape and bool(positives.any(1).all()))
    row = (torch.logsumexp(scores, 1) - torch.logsumexp(scores.masked_fill(~positives, -torch.inf), 1)).mean()
    if not symmetric: return row
    need(bool(positives.any(0).all()))
    col = (torch.logsumexp(scores, 0) - torch.logsumexp(scores.masked_fill(~positives, -torch.inf), 0)).mean()
    return .5 * (row + col)


def gradcache(net, streams, positives, device, scaler, bank=None, micro=8, clock=None):
    latents = []
    with torch.no_grad():
        for ids, masks in streams: latents.append(encode(net, ids, masks, device, micro, clock).detach())
    leaves = [x.detach().requires_grad_(True) for x in latents]
    loss = info_loss(leaves[0], bank if bank is not None else leaves[1], positives, symmetric=bank is None)
    need(bool(torch.isfinite(loss)), 6); scaler.scale(loss).backward()
    for (ids, masks), old, leaf in zip(streams, latents, leaves):
        gradients = leaf.grad.detach()
        for start in range(0, len(ids), micro):
            if clock: clock.check()
            new = encode(net, ids[start:start + micro], masks[start:start + micro], device, micro, clock)
            diff = float((new.detach() - old[start:start + len(new)]).abs().max())
            need(math.isfinite(diff) and diff <= SCIENCE["replay_tolerance"], 8)
            (new * gradients[start:start + len(new)]).sum().backward()
    need(all(p.grad is None for p in net.parameters() if not p.requires_grad))
    return float(loss.detach())


def optimizer(net, total, warmup, device):
    opt = torch.optim.AdamW(trainable(net), lr=SCIENCE["lr"], weight_decay=SCIENCE["weight_decay"],
        betas=tuple(SCIENCE["betas"]), eps=SCIENCE["eps"], foreach=False)
    def factor(s):
        if s < warmup: return (s + 1) / warmup
        return .5 * (1 + math.cos(math.pi * min(s - warmup, total - warmup) / (total - warmup)))
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, factor)
    scaler = torch.amp.GradScaler("cuda", enabled=str(device).startswith("cuda"),
        init_scale=SCIENCE["amp_initial_scale"], growth_interval=SCIENCE["amp_growth_interval"])
    return opt, schedule, scaler


def update(net, state, streams, positives, device, bank=None, micro=8, clock=None):
    opt, schedule, scaler = state; origin = capture_rng(); skipped = 0
    for retry in range(SCIENCE["same_batch_max_retries"] + 1):
        if clock: clock.check()
        if retry: restore_rng(origin)
        opt.zero_grad(set_to_none=True)
        loss = gradcache(net, streams, positives, device, scaler, bank, micro, clock)
        scaler.unscale_(opt); params = trainable(net)
        finite = all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in params)
        if finite:
            norm = float(torch.nn.utils.clip_grad_norm_(params, SCIENCE["clip"])); need(math.isfinite(norm), 6)
        else: need(scaler.is_enabled(), 6)
        old_scale = scaler.get_scale(); scaler.step(opt); scaler.update()
        if scaler.get_scale() < old_scale:
            skipped += 1; continue
        need(finite and all(bool(torch.isfinite(p).all()) for p in params), 6)
        schedule.step(); return loss, skipped
    raise Error(6)


def normalize_anchors(values):
    x = values.float(); need(bool(torch.isfinite(x).all()) and bool((x.norm(dim=-1) > 0).all()), 6)
    return TF.normalize(x, dim=-1)


def load_mining(p, path, expected):
    rec = p.verify(path, expected, 50000 * 768 * 4 + 128)
    x = np.load(path, mmap_mode="r", allow_pickle=False)
    need(x.dtype == np.float32 and x.shape == (50000, 768))
    for start in range(0, len(x), 1024):
        b = x[start:start + 1024]; need(bool(np.isfinite(b).all()) and bool((abs(np.linalg.norm(b, axis=1) - 1) <= .005).all()), 6)
    return x, rec


@torch.no_grad()
def neighbors(vectors, catalog, query_rows, device, clock=None):
    eligible = np.flatnonzero(catalog["ssl_eligible"]).astype(np.int64)
    bank = torch.as_tensor(np.array(vectors[eligible]), device=device)
    group = torch.as_tensor(catalog["product_alias"][eligible].astype(np.int64), device=device)
    result = np.empty((len(query_rows), 16), np.int32)
    for start in range(0, len(query_rows), 64):
        if clock: clock.check()
        rows = query_rows[start:start + 64]; q = torch.as_tensor(np.array(vectors[rows]), device=device)
        scores = q @ bank.T; bad = torch.as_tensor(catalog["product_alias"][rows].astype(np.int64), device=device)[:, None] == group[None, :]
        scores.masked_fill_(bad, -torch.inf)
        order = torch.argsort(scores, dim=1, descending=True, stable=True)[:, :16]
        need(bool(torch.isfinite(scores.gather(1, order)).all()))
        result[start:start + len(rows)] = eligible[order.cpu().numpy()].astype(np.int32)
    return result


class CatalogSampler:
    def __init__(self, eligible, neighbor, seed=42):
        self.eligible, self.neighbor = eligible, neighbor; self.rng = np.random.default_rng(seed); self.order = np.empty(0, np.int64); self.offset = 0
    def epoch(self):
        remaining = set(self.eligible.tolist()); out = []
        for anchor in self.rng.permutation(self.eligible):
            if int(anchor) not in remaining: continue
            for item in [int(anchor), *self.neighbor[int(anchor), :7].tolist()]:
                if item in remaining: out.append(item); remaining.remove(item)
        need(not remaining and len(out) == len(self.eligible)); self.order = np.array(out, np.int64); self.offset = 0
    def batch(self, size=64):
        out = []
        while len(out) < size:
            if self.offset == len(self.order): self.epoch()
            n = min(size - len(out), len(self.order) - self.offset)
            out.extend(self.order[self.offset:self.offset + n]); self.offset += n
        return np.array(out, np.int64)


class QuerySampler:
    def __init__(self, fit, aliases, seed=42):
        self.fit, self.aliases = fit, aliases; original = np.flatnonzero(fit["internal_validation"] == 0).astype(np.int64)
        self.candidates = {}; self.rng = np.random.default_rng(seed); eligible = []
        for row in original:
            positive = fit["gold"][row]; valid = []
            for item in fit["pool"][row]:
                if item < 0 or aliases[item] == aliases[positive] or int(item) in valid: continue
                valid.append(int(item))
                if len(valid) == 32: break
            if len(valid) >= 7:
                eligible.append(int(row)); self.candidates[int(row)] = np.array(valid, np.int32)
        self.rows = np.array(eligible, np.int64); need(len(self.rows) > 0, 4)
        self.eligibility = {"declared_train_rows": len(original), "eligible_train_rows": len(self.rows),
                            "excluded_fewer_than_seven": len(original) - len(self.rows)}
        self.order = self.rng.permutation(self.rows); self.offset = 0
    def batch(self, size=64):
        rows = []
        while len(rows) < size:
            if self.offset == len(self.order): self.order = self.rng.permutation(self.rows); self.offset = 0
            n = min(size - len(rows), len(self.order) - self.offset)
            rows.extend(self.order[self.offset:self.offset + n]); self.offset += n
        rows = np.array(rows, np.int64); bank = np.empty((size, 8), np.int32); bank[:, 0] = self.fit["gold"][rows]
        for i, row in enumerate(rows): bank[i, 1:] = self.rng.choice(self.candidates[int(row)], 7, replace=False)
        return rows, bank.reshape(-1)


def positive_groups(aliases, a, b, device):
    return torch.as_tensor(aliases[a][:, None] == aliases[b][None, :], device=device)


@torch.no_grad()
def derive(net, catalog, device, clock):
    result = encode(net, catalog["d_ids"], catalog["d_mask"], device, 64, clock).cpu().numpy().astype(np.float16)
    need(np.isfinite(result).all() and (np.linalg.norm(result.astype(np.float32), axis=1) > 0).all(), 6)
    return result


@torch.no_grad()
def rank_full(queries, anchor, device, clock=None):
    documents = normalize_anchors(torch.as_tensor(anchor, device=device)); output = []
    for start in range(0, len(queries), 32):
        if clock: clock.check()
        scores = queries[start:start + 32].float() @ documents.T
        output.append(torch.argsort(scores, dim=1, descending=True, stable=True)[:, :200].cpu().numpy().astype(np.int32))
    return np.concatenate(output)


def profile_all(net, data, mining, device, clock, out, p, identity):
    catalog, fit = data["catalog"], data["fit"]; aliases = catalog["product_alias"]
    eligible = np.flatnonzero(catalog["ssl_eligible"]); need(len(eligible) >= SCIENCE["ssl_min_eligible"], 4)
    initial = adapter_state(net); rng = capture_rng(); initial_hash = adapter_hash(initial)
    profile = {name: [] for name in ("ssl_seconds", "query_a_seconds", "query_b_seconds", "doc_seconds_per_row",
                                    "query_seconds_per_row", "score_seconds_per_row", "mine_seconds_per_row")}
    def timed(fn):
        clock.check(); torch.cuda.synchronize(); start = time.monotonic(); value = fn(); torch.cuda.synchronize()
        return value, float(time.monotonic() - start)
    source_rng = np.random.default_rng(42); ssl_rows = source_rng.choice(eligible, 64, replace=False)
    doc_rows = source_rng.choice(len(aliases), 512, replace=False)
    for _ in range(3):
        _, seconds = timed(lambda: neighbors(mining, catalog, ssl_rows, device, clock)); profile["mine_seconds_per_row"].append(seconds / 64)
        anchors, seconds = timed(lambda: encode_eval(net, *packed(catalog, "d", doc_rows), device, 64, clock))
        profile["doc_seconds_per_row"].append(seconds / 512)
    stage_skips = {}
    def query_profile(key):
        sampler = QuerySampler(fit, aliases); rows, bank = sampler.batch(); unique, inverse = np.unique(bank, return_inverse=True)
        if "query_eligibility" not in profile: profile["query_eligibility"] = dict(sampler.eligibility)
        need(profile["query_eligibility"] == sampler.eligibility)
        with torch.no_grad():
            bank_vectors = encode(net, *packed(catalog, "d", unique), device, 64, clock).detach().half()
            bank_vectors = normalize_anchors(bank_vectors[torch.as_tensor(inverse, device=device)])
        state = optimizer(net, SCIENCE["query_updates"], SCIENCE["query_warmup"], device); skipped = 0
        for _ in range(3):
            (_, nskip), seconds = timed(lambda: update(net, state, [(fit["query_ids"][rows], fit["query_mask"][rows])],
                positive_groups(aliases, fit["gold"][rows], bank, device), device, bank_vectors, clock=clock))
            skipped += nskip; profile[key].append(seconds)
            with torch.no_grad():
                query, seconds = timed(lambda: encode(net, fit["query_ids"][rows], fit["query_mask"][rows], device, 64, clock).detach())
            profile["query_seconds_per_row"].append(seconds / 64)
            repeated = anchors.repeat((len(aliases) + 511) // 512, 1)[:len(aliases)].half()
            _, seconds = timed(lambda: rank_full(query, repeated, device, clock)); profile["score_seconds_per_row"].append(seconds / 64)
            resources()
        stage_skips[key] = skipped
    query_profile("query_a_seconds"); restore_adapter(net, initial); restore_rng(rng)
    ssl_state = optimizer(net, 782, 79, device); skipped = 0
    for _ in range(3):
        (_, nskip), seconds = timed(lambda: update(net, ssl_state,
            [packed(catalog, "a", ssl_rows), packed(catalog, "b", ssl_rows)], positive_groups(aliases, ssl_rows, ssl_rows, device), device, clock=clock))
        skipped += nskip; profile["ssl_seconds"].append(seconds); resources()
    stage_skips["ssl"] = skipped
    query_profile("query_b_seconds")
    temp = out / ".profile_adapter.pt"; start = time.monotonic()
    saved = {"adapter": adapter_state(net), "optimizer": copy.deepcopy(ssl_state[0].state_dict())}
    atomic_torch(temp, saved)
    check = torch.load(temp, map_location="cpu", weights_only=True)
    expected = {"adapter": saved["adapter"], "optimizer": saved["optimizer"]}
    # Check optimizer tensors after a CPU move, not merely key names. Original
    # optimizer is discarded; full phases always instantiate fresh optimizers.
    for state in expected["optimizer"]["state"].values():
        for key, value in state.items():
            if isinstance(value, torch.Tensor): state[key] = value.cpu()
    need(same_tree(check, expected)); del check, expected, saved; temp.unlink()
    profile["checkpoint_seconds"] = float(time.monotonic() - start)
    restore_adapter(net, initial); restore_rng(rng); need(adapter_hash(adapter_state(net)) == initial_hash)
    profile.update({"eligible_catalog": len(eligible), "skipped_profile_attempts": stage_skips,
        "exact_adapter_rng_reset": True, "optimizer_recreated_for_full": True,
        "sampler_recreated_for_full": True,
        "initial_adapter_sha256": initial_hash, "validation_used": False, "identity": identity})
    return profile


def forecast(profile, hash_seconds, catalog=50000, validation=1600):
    def steady(key):
        values = profile[key]; need(len(values) >= 3 and all(type(x) is float and math.isfinite(x) and x > 0 for x in values), 6)
        return max(values[-2:])
    raw = SCIENCE["ssl_updates"] * steady("ssl_seconds")
    raw += SCIENCE["query_updates"] * (steady("query_a_seconds") + steady("query_b_seconds"))
    raw += catalog * steady("mine_seconds_per_row") + 2 * catalog * steady("doc_seconds_per_row")
    # Six inference timings are A then B; use the slower A/B steady pair.
    q = profile["query_seconds_per_row"]; s = profile["score_seconds_per_row"]
    raw += 2 * validation * (max(q[1:3] + q[4:6]) + max(s[1:3] + s[4:6]))
    need(math.isfinite(hash_seconds) and hash_seconds > 0 and profile["checkpoint_seconds"] > 0)
    raw += 5 * profile["checkpoint_seconds"] + hash_seconds
    return SCIENCE["forecast_factor"] * raw + SCIENCE["reserve_seconds"]


def train_phase(net, data, aliases, sampler, total, warmup, device, clock, anchors=None, phase=1):
    state = optimizer(net, total, warmup, device); attempted, skipped = 0, 0; sequence = hashlib.sha256(); visited = set()
    anchor_gpu = None if anchors is None else normalize_anchors(torch.as_tensor(anchors, device=device))
    for step in range(total):
        clock.check()
        if anchors is None:
            rows = sampler.batch(); streams = [packed(data, "a", rows), packed(data, "b", rows)]
            positive = positive_groups(aliases, rows, rows, device); bank = None
            sequence.update(rows.astype("<i8").tobytes())
        else:
            rows, bank_ids = sampler.batch(); streams = [(data["query_ids"][rows], data["query_mask"][rows])]
            positive = positive_groups(aliases, data["gold"][rows], bank_ids, device)
            bank = anchor_gpu[torch.as_tensor(bank_ids.astype(np.int64), device=device)]
            sequence.update(rows.astype("<i8").tobytes()); sequence.update(bank_ids.astype("<i4").tobytes())
        loss, nskip = update(net, state, streams, positive, device, bank, clock=clock)
        skipped += nskip; attempted += 1 + nskip; visited.update(rows.tolist()); resources()
        if (step + 1) % 50 == 0: emit(stage=phase, applied=step + 1, attempted=attempted, skipped=skipped, loss=loss, elapsed_seconds=time.monotonic() - clock.start)
    return {"applied": total, "attempted": attempted, "skipped": skipped, "last_fit_loss": loss,
        "unique_rows": len(visited), "eligibility": sampler.eligibility if isinstance(sampler, QuerySampler) else {"eligible_catalog": len(sampler.eligible)},
        "batch_sequence_sha256": sequence.hexdigest(), "sampler_rng": copy.deepcopy(sampler.rng.bit_generator.state)}


def check_plan(plan, args=None, p=None):
    mode = plan.get("mode"); need(mode in ("profile", "full"))
    child, outer = (PROFILE_CHILD, PROFILE_OUTER) if mode == "profile" else (FULL_CHILD, FULL_OUTER)
    prepared_sha, mining_sha = plan.get("prepared_sha256"), plan.get("mining", {}).get("sha256")
    for digest in (prepared_sha, mining_sha): need(type(digest) is str and len(digest) == 64 and all(c in "0123456789abcdef" for c in digest))
    typed_subset(plan, {"version": 1, "kind": "catalog_identity_large_pilot_plan_v1", "signed_by": "PM", "source_sha256": sha(__file__),
        "preparer_sha256": PREPARER_SHA, "prepared_sha256": prepared_sha, "mode": mode, "protocol": CONFIG,
        "model_proof_sha256": MODEL_PROOF_SHA,
        "model": {"repo": MODEL, "revision": REVISION, "weights_sha256": WEIGHTS_SHA},
        "mining": {"sha256": mining_sha, "shape": [50000, 768], "dtype": "float32", "model": BASE_MINING_MODEL,
            "revision": BASE_MINING_REVISION, "base_weights_sha256": BASE_MINING_WEIGHTS_SHA,
            "order_sha256": ORDER_SHA, "use": "mining_only"},
        "resource": {"gpu_count": 2, "child_seconds": child, "outer_seconds": outer, "paid": False},
        "dev_used": False, "test_used": False, "audit_used": False})
    need(plan["protocol"] == CONFIG)
    if args is not None:
        need(args.mode == mode and args.prepared_sha == prepared_sha and args.mining_sha == mining_sha
            and args.model_proof_sha == MODEL_PROOF_SHA)


def rehash_inputs(p, args, data, identity, assets, mining_record, plan_record):
    need(record(args.plan) == plan_record and sha(__file__) == identity["source_sha256"] and sha(args.preparer) == PREPARER_SHA)
    need(verify_model_proof(p, args.model_proof, args.model_proof_sha) == identity["model_proof_record"])
    need(verify_assets(p, args.model_dir) == assets and p.verify(args.mining_vectors, args.mining_sha) == mining_record)
    for name, rec in identity["prepared_files"].items(): p.verify(Path(args.prepared_dir) / name, rec["sha256"], rec["size"])
    p.verify(Path(args.prepared_dir) / p.MANIFEST, args.prepared_sha)


def run(args):
    cap = PROFILE_CHILD if args.mode == "profile" else FULL_CHILD
    need(args.max_seconds is None or args.max_seconds == cap, 4); clock = Clock(cap, PROCESS_START)
    p = load_preparer(args.preparer, args.preparer_sha)
    plan_record = p.verify(args.plan, args.plan_sha); plan = p.read(args.plan); check_plan(plan, args, p)
    need(not Path(args.run_dir).exists(), 4); out = Path(args.run_dir); out.mkdir(parents=True)
    hash_begin = time.monotonic(); model_proof_record = verify_model_proof(p, args.model_proof, args.model_proof_sha)
    assets = verify_assets(p, args.model_dir)
    data = p.load_prepared(args.prepared_dir, args.prepared_sha); catalog, fit = data["catalog"], data["fit"]
    mining, mining_record = load_mining(p, args.mining_vectors, args.mining_sha)
    hash_seconds = float(time.monotonic() - hash_begin)
    identity = {"source_sha256": sha(__file__), "preparer_sha256": PREPARER_SHA, "prepared_sha256": args.prepared_sha,
        "model_proof_record": model_proof_record, "model_records": assets,
        "mining_record": mining_record, "mining_model": {"model": BASE_MINING_MODEL,
            "revision": BASE_MINING_REVISION, "weights_sha256": BASE_MINING_WEIGHTS_SHA, "use": "mining_only"},
        "protocol": SCIENCE,
        "prepared_files": data["manifest"]["files"], "packing": data["manifest"]["packing"], "alignment": data["manifest"]["alignment"]}
    need(torch.cuda.is_available() and torch.cuda.device_count() == 2 and all("T4" in torch.cuda.get_device_name(i) for i in range(2)), 5)
    torch.manual_seed(42); np.random.seed(42); random.seed(42); torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    for i in range(2): torch.cuda.reset_peak_memory_stats(i)
    net = load_model(args.model_dir); device = torch.device("cuda:0"); pristine = adapter_state(net)
    p.atomic_json(out / "run_identity.json", {"identity": identity, "plan_sha256": args.plan_sha, "mode": args.mode})
    profile = profile_all(net, data, mining, device, clock, out, p, identity)
    estimate = forecast(profile, hash_seconds)
    rehash_inputs(p, args, data, identity, assets, mining_record, plan_record)
    available = FULL_CHILD - (time.monotonic() - clock.start) if args.mode == "profile" else clock.remaining()
    accepted = estimate <= available
    p.atomic_json(out / "profile.json", {"version": 1, "kind": "catalog_identity_large_profile_v1", "mode": args.mode,
        "identity": identity, "plan_sha256": args.plan_sha, "profile": profile, "estimated_remaining_seconds": estimate,
        "accepted_for_full_cap": accepted, "full_child_cap": FULL_CHILD, "quality_evaluated": False})
    emit(stage=0, profile_complete=1, accepted=int(accepted), estimated_full_seconds=estimate, remaining_seconds=clock.remaining())
    clock.check(); need(accepted, 4)
    if args.mode == "profile": return
    aliases = catalog["product_alias"]; eligible = np.flatnonzero(catalog["ssl_eligible"]).astype(np.int64)
    table = np.full((len(aliases), 16), -1, np.int32); table[eligible] = neighbors(mining, catalog, eligible, device, clock)
    p.atomic_json(out / "mining_proof.json", {"source": mining_record, "use": "mining_only", "rows": len(eligible),
        "neighbor_sha256": hashlib.sha256(table.tobytes()).hexdigest(), "k": 16, "labels_used": False})
    restore_adapter(net, pristine)
    ssl_stats = train_phase(net, catalog, aliases, CatalogSampler(eligible, table), 782, 79, device, clock, phase=1)
    catalog_adapter = adapter_state(net)
    atomic_torch(out / "catalog_adapter.pt", {"identity": identity, "adapter": catalog_adapter, "stats": ssl_stats, "validation_used": False})
    b_anchor = derive(net, catalog, device, clock); need(b_anchor.shape == (50000, HIDDEN_SIZE), 6)
    atomic_npy(out / "b_anchors.npy", b_anchor)
    restore_adapter(net, pristine)
    a_anchor = derive(net, catalog, device, clock); need(a_anchor.shape == (50000, HIDDEN_SIZE), 6)
    atomic_npy(out / "a_anchors.npy", a_anchor)
    stats_a = train_phase(net, fit, aliases, QuerySampler(fit, aliases), SCIENCE["query_updates"], SCIENCE["query_warmup"], device, clock, a_anchor, phase=2)
    a_state = adapter_state(net)
    atomic_torch(out / "a_terminal.pt", {"identity": identity, "adapter": a_state, "stats": stats_a, "validation_used": False})
    restore_adapter(net, catalog_adapter)
    stats_b = train_phase(net, fit, aliases, QuerySampler(fit, aliases), SCIENCE["query_updates"], SCIENCE["query_warmup"], device, clock, b_anchor, phase=3)
    b_state = adapter_state(net)
    need(stats_a["batch_sequence_sha256"] == stats_b["batch_sequence_sha256"] and stats_a["eligibility"] == stats_b["eligibility"])
    atomic_torch(out / "b_terminal.pt", {"identity": identity, "adapter": b_state, "stats": stats_b, "validation_used": False})
    p.atomic_json(out / "models_frozen.json", {"identity": identity, "validation_used": False,
        "models": {name: record(out / name) for name in ("a_terminal.pt", "b_terminal.pt")}})
    # First internal scoring happens only after both terminal checkpoints/proof.
    rows = np.flatnonzero(fit["internal_validation"] == 1); need(len(rows) == 1600)
    metrics, top = {}, {}
    for label, state, anchor in (("a", a_state, a_anchor), ("b", b_state, b_anchor)):
        clock.check(); restore_adapter(net, state)
        with torch.no_grad(): q = encode(net, fit["query_ids"][rows], fit["query_mask"][rows], device, 64, clock)
        top[label] = rank_full(q, anchor, device, clock)
        metrics[label] = {"hits" + str(k): int((top[label][:, :k] == fit["gold"][rows, None]).any(1).sum()) for k in (1, 10, 200)}
        p.atomic_npz(out / (label + "_internal_top200.npz"), rows=rows.astype(np.int32), top200=top[label])
    a_hit = (top["a"][:, :10] == fit["gold"][rows, None]).any(1); b_hit = (top["b"][:, :10] == fit["gold"][rows, None]).any(1)
    rehash_inputs(p, args, data, identity, assets, mining_record, plan_record); clock.check(); resources()
    files = {file.name: record(file) for file in out.iterdir() if file.is_file()}
    result = {"version": 1, "kind": "catalog_identity_large_paired_complete_v1", "identity": identity, "plan_sha256": args.plan_sha,
        "comparison_axis": "catalog_ssl_curriculum_including_782_extra_updates",
        "arms": {"a": {"catalog_updates": 0, "query_updates": SCIENCE["query_updates"]},
            "b": {"catalog_updates": 782, "query_updates": SCIENCE["query_updates"]}},
        "complete": True, "metrics": metrics, "wins": int((~a_hit & b_hit).sum()), "losses": int((a_hit & ~b_hit).sum()),
        "promote_internal_only": int(b_hit.sum() - a_hit.sum()) >= 32, "internal_selection_biased": True,
        "dev_used": False, "test_used": False, "audit_used": False, "future_dev_requires_new_approval": True,
        "stats": {"ssl": ssl_stats, "a": stats_a, "b": stats_b}, "files": files, "elapsed_seconds": time.monotonic() - clock.start}
    p.atomic_json(out / "completion.json", result)
    emit(stage=4, complete=1, internal_a_hits10=metrics["a"]["hits10"], internal_b_hits10=metrics["b"]["hits10"],
         wins=result["wins"], losses=result["losses"], elapsed_seconds=time.monotonic() - clock.start)


def self_test():
    from transformers import BertConfig, BertModel
    from types import SimpleNamespace
    count = 0
    def check(value):
        nonlocal count
        need(value, 99); count += 1
    def reject(fn):
        try: fn()
        except Error: check(True)
        else: check(False)
    torch.set_num_threads(1); torch.manual_seed(42)
    cfg = BertConfig(vocab_size=200, hidden_size=12, num_hidden_layers=2, num_attention_heads=3,
        intermediate_size=24, hidden_dropout_prob=0., attention_probs_dropout_prob=0.)
    model = Encoder(inject_lora(BertModel(cfg), production=False)).eval()
    check(sum(p.numel() for p in trainable(model)) == 2 * 2 * 2 * 12 * 8)
    check(24 * 2 * (1024 * 8 + 8 * 1024) == SCIENCE["trainable_parameters"] == 786432)
    # Meta-only Large-shaped attention skeleton: no real weights or 1.34GB
    # backbone allocation. Check actual named_parameter counts, not math alone.
    skeleton = nn.Module(); skeleton.encoder = nn.Module(); skeleton.encoder.layer = nn.ModuleList()
    for _ in range(LAYERS):
        layer = nn.Module(); layer.attention = nn.Module(); layer.attention.self = nn.Module()
        layer.attention.self.query = nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE, device="meta")
        layer.attention.self.value = nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE, device="meta")
        skeleton.encoder.layer.append(layer)
    inject_lora(skeleton)
    check(len([p for p in skeleton.parameters() if p.requires_grad]) == 96)
    check(sum(p.numel() for p in skeleton.parameters() if p.requires_grad) == 786432)
    init = LoRA(nn.Linear(1024, 1024))
    check(float(init.lora_a.detach().abs().max()) <= 1 / math.sqrt(1024) and bool((init.lora_b == 0).all()))
    del skeleton, init
    check(all(not p.requires_grad for k, p in model.named_parameters() if not k.endswith(("lora_a", "lora_b"))))
    ids = np.array([[101, 4, 5, 102, 0], [101, 6, 7, 102, 0], [101, 8, 9, 102, 0]], np.int32)
    masks = (ids != 0).astype(np.uint8); stream = [(ids, masks), (ids[:, [0, 2, 1, 3, 4]], masks)]
    positive = torch.eye(3, dtype=torch.bool); positive[0, 1] = positive[1, 0] = True
    direct = [encode(model, a, b, "cpu", 3) for a, b in stream]
    reference = info_loss(*direct, positive, symmetric=True); reference.backward()
    gradients = {k: p.grad.clone() for k, p in model.named_parameters() if p.requires_grad}
    model.zero_grad(set_to_none=True); scaler = torch.amp.GradScaler("cuda", enabled=False)
    loss = gradcache(model, stream, positive, "cpu", scaler, micro=1)
    diff = max(float((gradients[k] - p.grad).abs().max()) for k, p in model.named_parameters() if p.requires_grad)
    check(abs(loss - float(reference.detach())) <= 1e-6 and diff < 2e-5)
    check(all(p.grad is None for p in model.parameters() if not p.requires_grad))
    model.zero_grad(set_to_none=True)
    fixed_bank = TF.normalize(torch.randn(6, 12), dim=-1)
    positive_q = torch.zeros(3, 6, dtype=torch.bool); positive_q[torch.arange(3), torch.arange(3)] = True
    q = encode(model, ids, masks, "cpu", 3); qloss = info_loss(q, fixed_bank, positive_q); qloss.backward()
    qgrads = {k: p.grad.clone() for k, p in model.named_parameters() if p.requires_grad}
    model.zero_grad(set_to_none=True); qcached = gradcache(model, [(ids, masks)], positive_q, "cpu", scaler, fixed_bank, micro=2)
    check(abs(qcached - float(qloss.detach())) < 1e-6)
    check(max(float((qgrads[k] - p.grad).abs().max()) for k, p in model.named_parameters() if p.requires_grad) < 2e-5)
    reject(lambda: info_loss(direct[0].detach(), direct[1].detach(), torch.zeros_like(positive)))
    initial = adapter_state(model); rng = capture_rng()
    first = optimizer(model, 4, 1, "cpu"); update(model, first, stream, positive, "cpu", micro=1); once = adapter_state(model)
    restore_adapter(model, initial); restore_rng(rng)
    fresh = optimizer(model, 4, 1, "cpu"); update(model, fresh, stream, positive, "cpu", micro=1)
    check(all(torch.equal(v, adapter_state(model)[k]) for k, v in once.items()))
    eligible = np.arange(10); n = np.array([[(i + j + 1) % 10 for j in range(16)] for i in range(10)], np.int32)
    sampler = CatalogSampler(eligible, n); sampler.epoch(); check(sorted(sampler.order.tolist()) == eligible.tolist())
    check(len(sampler.batch(25)) == 25)
    fit = {"gold": np.arange(4, dtype=np.int32), "internal_validation": np.array([0, 0, 0, 1], np.uint8),
        "pool": np.tile(np.arange(4, 54, dtype=np.int32), (4, 1))}
    qa, qb = QuerySampler(fit, np.arange(60)), QuerySampler(fit, np.arange(60))
    for _ in range(3): check(all(np.array_equal(a, b) for a, b in zip(qa.batch(), qb.batch())))
    rows, bank = qa.batch(); check(not bool((rows == 3).any()) and bank.shape == (512,))
    excluded = copy.deepcopy(fit); excluded["pool"][0] = -1
    filtered = QuerySampler(excluded, np.arange(60)); rr, _ = filtered.batch()
    check(filtered.eligibility == {"declared_train_rows": 3, "eligible_train_rows": 2, "excluded_fewer_than_seven": 1})
    check(not bool(((rr == 0) | (rr == 3)).any()))
    excluded["pool"][:] = -1; reject(lambda: QuerySampler(excluded, np.arange(60)))
    check(SCIENCE["ssl_updates"] == 782 and SCIENCE["query_updates"] == 250 and SCIENCE["query_warmup"] == 25)
    profile = {k: [99., 2., 3.] for k in ("ssl_seconds", "query_a_seconds", "query_b_seconds", "mine_seconds_per_row", "doc_seconds_per_row")}
    profile.update({"query_seconds_per_row": [99., 2., 3., 99., 4., 5.], "score_seconds_per_row": [99., 2., 3., 99., 4., 5.], "checkpoint_seconds": 1.})
    check(forecast(profile, 1., catalog=10, validation=2) == 1.5 * (782 * 3 + 500 * 3 + 10 * 3 + 20 * 3 + 4 * 10 + 6) + 900)
    bad = copy.deepcopy(profile); bad["ssl_seconds"][1] = float("nan"); reject(lambda: forecast(bad, 1.))
    with tempfile.TemporaryDirectory(prefix="catalog_core_fabricated_") as td:
        target = Path(td) / "adapter.pt"; atomic_torch(target, {"adapter": once})
        stored = torch.load(target, map_location="cpu", weights_only=True)
        check(all(torch.equal(v, stored["adapter"][k]) for k, v in once.items())); reject(lambda: atomic_torch(target, {}))
        check(target.stat().st_size < 100000)
        # Real profile/reset/control flow with only a fabricated tiny model and
        # arrays. CUDA synchronization/resource probes are mocked, never called.
        synthetic_ids = np.tile(np.array([101, 4, 5, 102, 0], np.int32), (600, 1))
        synthetic_ids[:, 1] = 4 + np.arange(600) % 40
        synthetic_mask = (synthetic_ids != 0).astype(np.uint8)
        cat = {"d_ids": synthetic_ids, "d_mask": synthetic_mask, "a_ids": synthetic_ids,
            "a_mask": synthetic_mask, "b_ids": synthetic_ids[:, [0, 2, 1, 3, 4]], "b_mask": synthetic_mask,
            "product_alias": np.arange(600, dtype=np.int32), "ssl_eligible": np.r_[np.ones(80, np.uint8), np.zeros(520, np.uint8)]}
        tiny_fit = {"query_ids": synthetic_ids[:20], "query_mask": synthetic_mask[:20], "gold": np.arange(20, dtype=np.int32),
            "internal_validation": np.r_[np.zeros(18, np.uint8), np.ones(2, np.uint8)],
            "pool": np.tile(np.arange(100, 150, dtype=np.int32), (20, 1))}
        vec = np.random.default_rng(42).normal(size=(600, 12)).astype(np.float32); vec /= np.linalg.norm(vec, axis=1, keepdims=True)
        old_sync, old_resources, old_min = torch.cuda.synchronize, globals()["resources"], CONFIG["ssl_min_eligible"]
        before = adapter_state(model); before_rng = capture_rng()
        torch.cuda.synchronize = lambda *a, **k: None; globals()["resources"] = lambda: None; CONFIG["ssl_min_eligible"] = 64
        try:
            pp = profile_all(model, {"catalog": cat, "fit": tiny_fit}, vec, "cpu", Clock(120), Path(td), None, {"synthetic": 1})
            check(pp["exact_adapter_rng_reset"] and pp["sampler_recreated_for_full"])
            check(all(torch.equal(value, adapter_state(model)[key]) for key, value in before.items()))
            check(torch.equal(before_rng["torch"], torch.get_rng_state()))
            check(all(len(pp[key]) == 3 for key in ("ssl_seconds", "query_a_seconds", "query_b_seconds")))
            check(pp["validation_used"] is False and not (Path(td) / ".profile_adapter.pt").exists())
        finally:
            torch.cuda.synchronize = old_sync; globals()["resources"] = old_resources; CONFIG["ssl_min_eligible"] = old_min
    plan = {"version": 1, "kind": "catalog_identity_large_pilot_plan_v1", "signed_by": "PM", "source_sha256": sha(__file__),
        "preparer_sha256": PREPARER_SHA, "prepared_sha256": "a" * 64, "mode": "full", "protocol": copy.deepcopy(CONFIG),
        "model_proof_sha256": MODEL_PROOF_SHA,
        "model": {"repo": MODEL, "revision": REVISION, "weights_sha256": WEIGHTS_SHA},
        "mining": {"sha256": "b" * 64, "shape": [50000, 768], "dtype": "float32", "model": BASE_MINING_MODEL,
            "revision": BASE_MINING_REVISION, "base_weights_sha256": BASE_MINING_WEIGHTS_SHA,
            "order_sha256": ORDER_SHA, "use": "mining_only"},
        "resource": {"gpu_count": 2, "child_seconds": 28200, "outer_seconds": 28800, "paid": False},
        "dev_used": False, "test_used": False, "audit_used": False}
    check_plan(plan); check(True)
    for key, value in (("source_sha256", "0" * 64), ("preparer_sha256", "0" * 64), ("dev_used", True),
                       ("test_used", True), ("model_proof_sha256", "0" * 64)):
        bad = copy.deepcopy(plan); bad[key] = value; reject(lambda bad=bad: check_plan(bad))
    for part, key, value in (("protocol", "trainable_parameters", 393216), ("resource", "gpu_count", True),
                              ("resource", "paid", True), ("mining", "use", "anchors"),
                              ("mining", "model", MODEL), ("mining", "revision", REVISION),
                              ("mining", "base_weights_sha256", WEIGHTS_SHA), ("protocol", "query_updates", 500),
                              ("protocol", "query_warmup", 50), ("resource", "child_seconds", 13800),
                              ("resource", "outer_seconds", 14400)):
        bad = copy.deepcopy(plan); bad[part][key] = value; reject(lambda bad=bad: check_plan(bad))
    bad = copy.deepcopy(plan); bad["protocol"]["extra"] = 1; reject(lambda: check_plan(bad))
    proof = {"version": 1, "kind": "root_public_large_catalog_model_proof_v1", "signed_by": "PM",
        "model": MODEL, "revision": REVISION,
        "architecture": {"hidden_size": HIDDEN_SIZE, "num_hidden_layers": LAYERS, "num_attention_heads": HEADS, "vocab_size": 30522},
        "local_weight_download": False, "private_data_read": False, "trained_checkpoint_used_as_base": False,
        "runtime_weights_must_be_verified": True, "tokenizer_proof_sha256": TOKENIZER_PROOF_SHA,
        "files": {k: {"sha256": h, "size": s} for k, (h, s) in MODEL_FILES.items() if k != "model.safetensors"},
        "weights": {"file": "model.safetensors", "sha256": WEIGHTS_SHA, "size": WEIGHTS_SIZE},
        "tokenizer_proof": {"model": MODEL, "revision": REVISION, "weights_sha256": WEIGHTS_SHA,
            "weights_size": WEIGHTS_SIZE, "hidden_size": HIDDEN_SIZE, "layers": LAYERS, "vocab_size": 30522,
            "provided_token_arrays_reusable": True, "weights_downloaded": False, "provided_data_read": False,
            "tokenizer_compatibility": {k: {"base_sha256": MODEL_FILES[k][0], "large_sha256": MODEL_FILES[k][0],
                "semantic_compatibility": True} for k in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")}}}
    check_model_proof(proof); check(True)
    for part, key, value in (("weights", "file", "pytorch_model.bin"), ("weights", "sha256", BASE_MINING_WEIGHTS_SHA),
                              ("architecture", "hidden_size", 768), ("architecture", "num_hidden_layers", 12)):
        bad = copy.deepcopy(proof); bad[part][key] = value; reject(lambda bad=bad: check_model_proof(bad))
    bad = copy.deepcopy(proof); bad["tokenizer_proof"]["tokenizer_compatibility"]["tokenizer.json"]["semantic_compatibility"] = False
    reject(lambda: check_model_proof(bad))
    check(FULL_CHILD == CHILD_MAX_CAP == 28200 and FULL_OUTER == OUTER_CAP == 28800)
    check(MODEL_FILES["config.json"] != ("01cc39aa39538a8179aa131c8a16adc03b506c92009f091502e4eb0c702f5f78", 650))
    emit(self_test=1, checks=count, max_gradient_diff=diff, actual_data=0, network=0, gpu=0)


def main(argv=None):
    class Parser(argparse.ArgumentParser):
        def error(self, message): raise Error(2)
    p = Parser(description=__doc__); sub = p.add_subparsers(dest="command", required=True); sub.add_parser("self-test")
    cp = sub.add_parser("check-plan"); cp.add_argument("--plan", required=True); cp.add_argument("--plan-sha", required=True)
    r = sub.add_parser("run")
    r.add_argument("--mode", choices=("profile", "full"), default="profile")
    for key in ("preparer", "preparer-sha", "prepared-dir", "prepared-sha", "model-dir", "model-proof", "model-proof-sha", "mining-vectors", "mining-sha", "plan", "plan-sha", "run-dir"):
        r.add_argument("--" + key, required=True)
    r.add_argument("--max-seconds", type=float)
    try:
        args = p.parse_args(argv)
        if args.command == "self-test": self_test()
        elif args.command == "check-plan":
            need(sha(args.plan) == args.plan_sha and Path(args.plan).stat().st_size <= 2 << 20)
            check_plan(json.loads(Path(args.plan).read_text(encoding="utf-8-sig"))); emit(plan_valid=1)
        else: run(args)
        return 0
    except torch.cuda.OutOfMemoryError: emit(error=5); return 5
    except Exception as e:
        code = getattr(e, "code", 8); code = code if type(code) is int else 8
        emit(error=code); return code


if __name__ == "__main__": raise SystemExit(main())
