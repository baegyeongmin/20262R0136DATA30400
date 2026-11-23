"""Bounded independent ColBERT one-epoch learner and full-catalog retrieval.

SOURCE ONLY until the separate PM execution declaration. See the raw-pinned
GPU_COLBERT_TRAIN_V1_PLAN.json. No API/download, legacy score, candidate pool,
audit data, public submission, raw process log, or per-query quality output.
Self-test uses only fabricated tiny CPU tensors, never actual inputs/assets.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import signal
import sys
import tempfile
import time
import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
T0 = time.perf_counter()
PLAN_SHA = "8c1b224995ba09f50452fe7b5084081fdeafe7b8d4b673c6f9ee00d914a716b5"
CORE_SHA = "d994f1b2f70fffbd777bb3e2c87b1f3c04a3957670faa312ced26a1955a88003"
CORE_FILE, PREPARER_FILE = "gpu_colbert_core.py", "prepare_colbert_train_v1.py"
WORLD, CATALOG, FIT, DEV, TEST = 2, 50000, 16000, 2000, 19858
VIEWS, QLEN, DLEN, DIM = 5, 128, 180, 128
Q_TILE, D_TILE, DOC_BATCH = 4, 256, 64
TEMPERATURE, LR, WEIGHT_DECAY, CLIP = .02, .00002, .01, 1.
BASELINE, CHILD_CAP = .7465, 21000
PARENT_RATES = {"queries": 5.053803409397712, "documents": 517.7405477291339, "reviews": 1298.8821933495633}
PARENT_PROFILE_SHA = "3539fdc0f655bc0c61a22ce784f92ffb08a9e43b501038efc2125c7a17fb01c5"
PINS = {"transformers": "4.57.3", "huggingface-hub": "0.36.2", "tokenizers": "0.22.2", "safetensors": "0.8.0"}
STAGE = 0


class Error(Exception):
    def __init__(self, code=7): self.code = code


def need(value, code=7):
    if not value: raise Error(code)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""): h.update(b)
    return h.hexdigest()


def valid_sha(v): return isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)
def emit(**v): print(json.dumps(v, sort_keys=True, allow_nan=False), flush=True)


def atomic_json(path, value, replace=False):
    path = Path(path); need(replace or not path.exists(), 4)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("x", encoding="utf8") as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False); f.write("\n"); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_npy(path, value):
    path = Path(path); need(not path.exists(), 4); tmp = path.with_name(path.name + ".tmp")
    with tmp.open("xb") as f: np.save(f, value, allow_pickle=False); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def load_source(name, expected):
    need(valid_sha(expected), 2); path = ROOT / name
    need(path.is_file() and not path.is_symlink() and sha(path) == expected, 7)
    spec = importlib.util.spec_from_file_location("colbert_train_" + path.stem, path)
    module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module; spec.loader.exec_module(module)
    need(sha(path) == expected, 7); return module


def plan_check(path, expected):
    need(expected == PLAN_SHA and sha(path) == expected)
    p = json.loads(Path(path).read_bytes())
    need(p["core_sha256"] == CORE_SHA and p["training"]["epochs"] == 1 and p["training"]["queries_per_rank"] == 4)
    need(p["training"]["temperature"] == TEMPERATURE and p["original_dev"]["baseline_recall_at_10"] == BASELINE)
    need(p["selection"]["checkpoints"] == [0, 1] and p["runtime"]["child_seconds"] == CHILD_CAP)
    return p


def validate_section(name, a):
    n = {"catalog": CATALOG, "fit": FIT, "dev": DEV, "test": TEST}[name]
    shape = (n, DLEN) if name == "catalog" else (n, VIEWS, QLEN)
    keys = {"input_ids", "attention_mask", "document_mask"} if name == "catalog" else {"input_ids", "attention_mask", "view_valid"}
    if name in ("fit", "dev"): keys.add("gold_catalog_index")
    if name == "fit": keys.add("internal_validation")
    need(isinstance(a, dict) and set(a) == keys)
    for k in keys:
        target = (n, VIEWS) if k == "view_valid" else (n,) if k in ("gold_catalog_index", "internal_validation") else shape
        need(isinstance(a[k], np.ndarray) and a[k].shape == target)
        need(a[k].dtype == (np.int32 if k in ("input_ids", "gold_catalog_index") else np.uint8))
        if k not in ("input_ids", "gold_catalog_index"): need(bool(((a[k] == 0) | (a[k] == 1)).all()))
    need(bool(((a["input_ids"] >= 0) & (a["input_ids"] < 30522)).all()))
    if name == "catalog":
        need(bool(a["document_mask"].any(1).all()) and not bool((a["document_mask"] & ~a["attention_mask"]).any()))
    else: need(bool(a["view_valid"].any(1).all()))
    if "gold_catalog_index" in a: need(bool(((a["gold_catalog_index"] >= 0) & (a["gold_catalog_index"] < CATALOG)).all()))


def load_sections(preparer, args, sections):
    out = preparer.load_prepared(args.input_dir, args.prepared_sha, expected_core_sha=args.core_sha,
        expected_plan_sha=args.plan_sha, sections=tuple(sections))
    need(isinstance(out, dict) and set(out) == {"manifest", *sections})
    for name in sections: validate_section(name, out[name])
    return out


def training_schedule(gold, internal_validation, catalog_size=CATALOG):
    """Fixed product-disjoint split revalidation, one global permutation, own-gold-safe random draw."""
    need(gold.ndim == internal_validation.ndim == 1 and len(gold) == len(internal_validation))
    groups = np.unique(gold); need(len(groups) > 1)
    heldout = np.random.default_rng(42).choice(groups, size=math.ceil(.1 * len(groups)), replace=False)
    expected = np.isin(gold, heldout).astype(np.uint8); need(np.array_equal(expected, internal_validation))
    positions = np.flatnonzero(expected == 0); need(len(positions) >= 24)
    shuffled = np.random.default_rng(42).permutation(positions); used = len(shuffled) // 8 * 8
    batches = shuffled[:used].reshape(-1, 8); need(len(batches) >= 3)
    negatives = np.random.default_rng(43).integers(0, catalog_size, size=len(gold), dtype=np.int64)
    negatives[negatives == gold] = (negatives[negatives == gold] + 1) % catalog_size
    return batches, negatives, np.flatnonzero(expected == 1), {"train_queries": len(positions), "validation_queries": int(expected.sum()),
        "train_products": len(np.unique(gold[expected == 0])), "validation_products": len(heldout),
        "product_disjoint": not bool(np.intersect1d(gold[expected == 0], gold[expected == 1]).size),
        "epoch_attempts": len(batches), "dropped_final_queries": len(shuffled) - used}


def lr_multiplier(attempt_zero_based, attempts):
    warm = math.ceil(.1 * attempts); step = attempt_zero_based + 1
    return step / warm if step <= warm else max(0., (attempts - step) / max(1, attempts - warm))


def differentiable_scores(Q, valid, D, mask):
    """Native score arithmetic without inference decorators; gradients reach BOTH encoders."""
    import torch
    b, views, slots, dim = Q.shape; docs, dslots, ddim = D.shape
    need(dim == ddim and valid.shape == (b, views) and mask.shape == (docs, dslots))
    need(bool(valid.any(1).all()) and bool(mask.any(1).all()))
    dots = (Q.reshape(-1, dim) @ D.reshape(-1, dim).T).reshape(b, views, slots, docs, dslots)
    per_view = dots.masked_fill(~mask[None, None, None, :, :], -torch.inf).amax(-1).float().mean(2)
    return per_view.masked_fill(~valid[:, :, None], 0.).sum(1) / valid.sum(1).float()[:, None]


def listwise_loss(scores, query_gold, candidates):
    import torch
    positive = query_gold[:, None] == candidates[None, :]; need(bool(positive.any(1).all()))
    logits = scores.float() / TEMPERATURE
    return (torch.logsumexp(logits, 1) - torch.logsumexp(logits.masked_fill(~positive, -torch.inf), 1)).mean()


def enable_training(model):
    model.requires_grad_(True)
    need(hasattr(model, "bert") and hasattr(model.bert, "pooler"))
    model.bert.pooler.requires_grad_(False); model.train()
    return [p for p in model.parameters() if p.requires_grad]


def pair_module(encoder):
    import torch
    class Pair(torch.nn.Module):
        def __init__(self, model): super().__init__(); self.encoder = model
        def forward(self, qi, qa, di, da):
            b, views, slots = qi.shape
            q = self.encoder(qi.reshape(-1, slots).long(), qa.reshape(-1, slots).long()).reshape(b, views, slots, -1)
            d = self.encoder(di.long(), da.long()); return q, d
    return Pair(encoder)


def sync(device):
    import torch
    if device.type == "cuda": torch.cuda.synchronize(device)


def deterministic_attention():
    """Fixed math-only SDPA BEFORE fresh rates and train; never an adaptive fallback."""
    import torch
    switches = {"enable_flash_sdp": False, "enable_mem_efficient_sdp": False,
        "enable_cudnn_sdp": False, "enable_math_sdp": True}
    need(all(callable(getattr(torch.backends.cuda, name, None)) for name in switches), 5)
    for name, enabled in switches.items(): getattr(torch.backends.cuda, name)(enabled)
    need(not torch.backends.cuda.flash_sdp_enabled() and not torch.backends.cuda.mem_efficient_sdp_enabled()
        and not torch.backends.cuda.cudnn_sdp_enabled() and torch.backends.cuda.math_sdp_enabled(), 5)


class Clock:
    def __init__(self, cap): self.cap = cap
    def elapsed(self): return time.perf_counter() - T0
    def check(self): need(self.elapsed() < self.cap, 4)
    def remaining(self): return self.cap - self.elapsed()


def tensor(a, device):
    import torch
    return torch.as_tensor(np.ascontiguousarray(a), device=device)


def global_min(value, device):
    import torch
    import torch.distributed as dist
    v = torch.tensor(float(value), dtype=torch.float64, device=device); dist.all_reduce(v, op=dist.ReduceOp.MIN); return float(v)


def gather_objects(value):
    import torch.distributed as dist
    out = [None] * WORLD; dist.all_gather_object(out, value); return out


def scaled_optimizer_step(loss, parameters, optimizer, scaler, all_min):
    """Identical collective order and scale transitions on every rank, including failed steps."""
    import torch
    loss_ok = all_min(float(bool(torch.isfinite(loss)))) == 1.
    safe_loss = torch.nan_to_num(loss, nan=0., posinf=0., neginf=0.)
    scaler.scale(safe_loss).backward(); scaler.unscale_(optimizer)
    norm = torch.nn.utils.clip_grad_norm_(parameters, CLIP)
    gradients_ok = all_min(float(bool(torch.isfinite(norm)))) == 1.
    if loss_ok and gradients_ok:
        # finite unscaled global norm implies GradScaler's recorded found_inf is zero.
        # Its return value is deliberately ignored: AdamW.step normally returns None.
        scaler.step(optimizer); scaler.update(); return True
    scaler.update(new_scale=max(float(scaler.get_scale()) / 2., 1.)); return False


def true_catalog(core, encoder, catalog, rank, device, clock):
    """Shard encoding + exact ordered GPU gather. All50000 TRUE documents on each GPU."""
    import torch
    import torch.distributed as dist
    positions = np.array_split(np.arange(CATALOG), WORLD)[rank]; need(len(positions) * WORLD == CATALOG)
    clock.check(); dist.barrier(); sync(device); begin = time.perf_counter()
    local = torch.empty((len(positions), DLEN, DIM), dtype=torch.float16, device=device)
    # Collective outputs must be ordinary mutable tensors: an NCCL worker may
    # write outside the caller's inference-mode dispatch context.
    with torch.no_grad():
        for start in range(0, len(positions), DOC_BATCH):
            clock.check(); indices = positions[start:start + DOC_BATCH]
            d, derived = core.encode_documents(encoder, tensor(catalog["input_ids"][indices], device), tensor(catalog["attention_mask"][indices], device))
            need(torch.equal(derived, tensor(catalog["document_mask"][indices], device).bool()))
            local[start:start + len(indices)].copy_(d)
        full = torch.empty((CATALOG, DLEN, DIM), dtype=torch.float16, device=device)
        dist.all_gather_into_tensor(full, local.contiguous()); sync(device)
    elapsed = time.perf_counter() - begin; del local
    mask = tensor(catalog["document_mask"], device).bool()
    need(bool(torch.isfinite(full).all()) and tuple(full.shape) == (CATALOG, DLEN, DIM))
    return full, mask, elapsed


def encode_queries(core, encoder, rows, positions, device):
    return core.encode_queries(encoder, tensor(rows["input_ids"][positions], device), tensor(rows["attention_mask"][positions], device))


def fresh_rates(core, encoder, catalog, fit, rank, device, clock, cache):
    """No label access/Recall: real catalog + 32 FIT query workload, three fixed search cycles."""
    import torch
    import torch.distributed as dist
    D, mask, doc_seconds = true_catalog(core, encoder, catalog, rank, device, clock)
    positions = np.array_split(np.arange(32), WORLD)[rank]
    clock.check(); dist.barrier(); sync(device); begin = time.perf_counter()
    with torch.inference_mode(): Q = encode_queries(core, encoder, fit, positions, device)
    sync(device); review_seconds = time.perf_counter() - begin
    valid = tensor(fit["view_valid"][positions], device).bool(); times = []; digests = []
    for cycle in range(4):
        clock.check(); dist.barrier(); sync(device); begin = time.perf_counter()
        scores = core.exact_scores(Q, valid, D, mask, doc_tile=D_TILE, query_tile=Q_TILE); sync(device)
        elapsed = time.perf_counter() - begin
        need(bool(torch.isfinite(scores).all()))
        digests.append(hashlib.sha256(scores.float().cpu().numpy().tobytes()).hexdigest())
        if cycle: times.append(elapsed)
        del scores
    need(len(set(digests)) == 1)
    sync(device); cache_begin = time.perf_counter()
    if rank == 0: atomic_npy(cache / "epoch0_catalog.npy", D.cpu().numpy())
    dist.barrier()
    cache_write_wait_seconds = time.perf_counter() - cache_begin
    del D; torch.cuda.empty_cache(); cache_begin = time.perf_counter()
    cached = np.load(cache / "epoch0_catalog.npy", mmap_mode="r", allow_pickle=False)
    need(cached.shape == (CATALOG, DLEN, DIM) and cached.dtype == np.float16)
    loaded = torch.from_numpy(cached).to(device); sync(device)
    cache_read_to_gpu_seconds = time.perf_counter() - cache_begin
    del loaded, cached
    measured = gather_objects({"rank": rank, "documents": CATALOG // WORLD, "document_encode_seconds": doc_seconds,
        "reviews": len(positions) * VIEWS, "review_encode_seconds": review_seconds, "queries": len(positions),
        "cycle_seconds": times, "native_score_digest": digests[0], "true_full_catalog": True,
        "cache_write_wait_seconds": cache_write_wait_seconds, "cache_read_to_gpu_seconds": cache_read_to_gpu_seconds,
        "device_name": torch.cuda.get_device_name(device), "device_total_bytes": int(torch.cuda.mem_get_info(device)[1])})
    doc_rate = CATALOG / max(r["document_encode_seconds"] for r in measured)
    review_rate = 32 * VIEWS / max(r["review_encode_seconds"] for r in measured)
    qps = min(32 / max(r["cycle_seconds"][cycle] for r in measured) for cycle in range(3))
    fresh = {"documents": doc_rate, "reviews": review_rate, "queries": qps}
    rates = {k: min(PARENT_RATES[k], fresh[k]) for k in fresh}
    del mask, Q; torch.cuda.empty_cache()
    return rates, {"ranks": measured, "fresh_rates": fresh, "parent_rates": PARENT_RATES.copy(), "used_rates": rates,
        "parent_profile_sha256": PARENT_PROFILE_SHA, "epoch0_true_catalog_cached": True,
        "epoch0_cache_bytes": (cache / "epoch0_catalog.npy").stat().st_size,
        "reserve_covers": ["cache persistence and reload", "selected checkpoint restore", "accepted model/catalog export", "setup and shutdown"],
        "future_io_and_export_not_directly_measured": True}


def resource_estimate(total_attempts, completed_attempts, step_times, validation_queries, rates, remaining):
    need(total_attempts >= completed_attempts >= 3 and len(step_times) == 3 and all(math.isfinite(s) and s > 0 for s in step_times))
    need(all(math.isfinite(v) and v > 0 for v in rates.values()))
    queries = 2 * validation_queries + DEV + TEST
    parts = {"remaining_train": (total_attempts - completed_attempts) * max(step_times),
        "catalog_encoding": 2 * CATALOG / rates["documents"],
        "review_encoding": queries * VIEWS / rates["reviews"], "fullcatalog_search": queries / rates["queries"]}
    forecast = 1.5 * sum(parts.values()) + 1800
    return {"remaining_seconds": remaining, "projected_remaining_seconds": forecast, "parts_seconds": parts,
        "factor": 1.5, "reserve_seconds": 1800, "feasible": forecast <= remaining,
        "rates": rates, "future_queries": queries, "remaining_attempts": total_attempts - completed_attempts,
        "initial_attempts_retained": True, "quality_evaluated": False, "EXTRAPOLATED": True}


def train_epoch(core, encoder, fit, catalog, batches, negatives, rank, device, clock, rates, validation_count, run_dir, identity, measurement):
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    parameters = enable_training(encoder)
    wrapped = DDP(pair_module(encoder), device_ids=[device.index], output_device=device.index, broadcast_buffers=False,
        find_unused_parameters=False)
    optimizer = torch.optim.AdamW(parameters, lr=LR, betas=(.9, .999), eps=1e-8, weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda"); attempted = applied = skipped = 0; step_times = []; history = []
    resource = None; total_loss = 0.; loss_count = 0
    for step, global_positions in enumerate(batches):
        clock.check(); positions = global_positions[rank * 4:(rank + 1) * 4]
        candidates = np.unique(np.concatenate((fit["gold_catalog_index"][positions], negatives[positions])))
        qgold = tensor(fit["gold_catalog_index"][positions], device).long(); cids = tensor(candidates, device).long()
        qi, qa, valid = (tensor(fit[k][positions], device) for k in ("input_ids", "attention_mask", "view_valid"))
        di, da, mask = (tensor(catalog[k][candidates], device) for k in ("input_ids", "attention_mask", "document_mask"))
        optimizer.zero_grad(set_to_none=True)
        for group in optimizer.param_groups: group["lr"] = LR * lr_multiplier(step, len(batches))
        sync(device); start = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.float16):
            Q, D = wrapped(qi, qa, di, da)
            scores = differentiable_scores(Q, valid.bool(), D, mask.bool())
            loss = listwise_loss(scores, qgold, cids)
        if scaled_optimizer_step(loss, parameters, optimizer, scaler, lambda v: global_min(v, device)):
            applied += 1
            total_loss += float(loss.detach()); loss_count += 1
        else:
            skipped += 1
        attempted += 1; sync(device); elapsed = time.perf_counter() - start
        profile = {"rank": rank, "step_seconds": elapsed, "applied": applied, "skipped": skipped}
        if attempted <= 3:
            profile.update(peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)),
                peak_reserved_bytes=int(torch.cuda.max_memory_reserved(device)))
        gathered = gather_objects(profile)
        need(len({(r["applied"], r["skipped"]) for r in gathered}) == 1)
        if attempted <= 3: step_times.append(max(r["step_seconds"] for r in gathered))
        if attempted == 3:
            need(applied > 0, 6)  # full-epoch skip-fraction gate is checked before any quality below
            remaining = global_min(clock.remaining(), device)
            resource = {**identity, **resource_estimate(len(batches), attempted, step_times, validation_count, rates, remaining),
                "measurement": measurement, "training_profile_ranks": gathered}
            if rank == 0: atomic_json(run_dir / "resource.json", resource)
            need(resource["feasible"], 5)
        if attempted % 100 == 0 or attempted == len(batches):
            loss_sum = torch.tensor([total_loss, loss_count], dtype=torch.float64, device=device); dist.all_reduce(loss_sum)
            record = {"attempted": attempted, "applied": applied, "skipped": skipped,
                "mean_finite_train_loss": float(loss_sum[0] / max(1., float(loss_sum[1]))), "elapsed_seconds": clock.elapsed()}
            history.append(record)
            if rank == 0:
                atomic_json(run_dir / "train_history.json", {**identity, "epoch": 1, "history": history, "attempted": attempted, "applied": applied, "skipped": skipped}, replace=True)
                emit(train_attempted=attempted, applied=applied, skipped=skipped)
        del Q, D, scores, loss
    need(applied > 0 and skipped / attempted <= .25, 6)
    state = {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()}
    stats = {"attempted": attempted, "applied": applied, "skipped": skipped, "scheduled": len(batches), "first_three_step_seconds": step_times}
    optimizer.zero_grad(set_to_none=True); del wrapped, optimizer, scaler, parameters
    encoder.requires_grad_(False); encoder.eval(); torch.cuda.empty_cache()
    return state, stats


def rank_queries(core, encoder, rows, positions, D, mask, rank, device, clock, metrics=True):
    """Exact truecatalog ranking. Stable sort makes equal-score ties catalog-index ascending."""
    import torch
    import torch.distributed as dist
    owned = np.array_split(np.asarray(positions, dtype=np.int64), WORLD)[rank]
    counts = torch.zeros(4, dtype=torch.float64, device=device); top10 = []
    with torch.inference_mode():
        for start in range(0, len(owned), Q_TILE):
            clock.check(); idx = owned[start:start + Q_TILE]
            Q = encode_queries(core, encoder, rows, idx, device); valid = tensor(rows["view_valid"][idx], device).bool()
            scores = core.exact_scores(Q, valid, D, mask, doc_tile=D_TILE, query_tile=Q_TILE)
            need(tuple(scores.shape) == (len(idx), CATALOG) and bool(torch.isfinite(scores).all()))
            order = torch.argsort(scores, dim=1, descending=True, stable=True)[:, :200]
            if metrics:
                gold = tensor(rows["gold_catalog_index"][idx], device)
                for j, k in enumerate((1, 10, 200)): counts[j] += (order[:, :k] == gold[:, None]).any(1).sum()
                counts[3] += len(idx)
            else: top10.append(order[:, :10].to(torch.int32).cpu().numpy())
    if metrics:
        dist.all_reduce(counts); need(int(counts[3]) == len(positions))
        return {"queries": len(positions), **{"recall_at_" + str(k): float(counts[j] / counts[3]) for j, k in enumerate((1, 10, 200))}}, None
    local = np.concatenate(top10) if top10 else np.empty((0, 10), np.int32)
    pieces = gather_objects(local)
    return None, np.concatenate(pieces) if rank == 0 else None


def selected_epoch(history):
    need([h["epoch"] for h in history] == [0, 1])
    return 1 if history[1]["recall_at_10"] > history[0]["recall_at_10"] else 0


def accepted_dev(metrics): return metrics["recall_at_10"] > BASELINE


def resource_preflight(device):
    import torch
    need(torch.cuda.device_count() == WORLD and torch.cuda.get_device_name(device) == "Tesla T4", 5)
    need(torch.cuda.mem_get_info(device)[0] >= 10 << 30, 5)
    need(shutil.disk_usage("/tmp").free >= 10 << 30, 5)
    need(all(importlib.metadata.version(k) == v for k, v in PINS.items()), 5)


def run(args):
    global STAGE
    import torch
    import torch.distributed as dist
    rank = int(os.environ.get("RANK", "-1")); local = int(os.environ.get("LOCAL_RANK", "-1"))
    need(rank in (0, 1) and local == rank and os.environ.get("WORLD_SIZE") == "2", 2)
    need(args.core_sha == CORE_SHA and args.max_seconds == CHILD_CAP, 2)
    need(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8", 2)
    device = torch.device("cuda", local); torch.cuda.set_device(device)
    dist.init_process_group("nccl"); clock = Clock(args.max_seconds); run_dir = Path(args.run_dir)
    def terminated(signum, frame): raise Error(4)
    signal.signal(signal.SIGTERM, terminated)
    cache = None
    try:
        STAGE = 1; plan_check(args.plan, args.plan_sha); resource_preflight(device)
        torch.manual_seed(42); torch.cuda.manual_seed_all(42); np.random.seed(42)
        torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
        torch.use_deterministic_algorithms(True)
        deterministic_attention()
        core = load_source(CORE_FILE, args.core_sha); preparer = load_source(PREPARER_FILE, args.preparer_sha)
        data = load_sections(preparer, args, ("catalog", "fit")); catalog, fit = data["catalog"], data["fit"]
        batches, negatives, validation, split = training_schedule(fit["gold_catalog_index"], fit["internal_validation"])
        need(split["product_disjoint"] and len(validation) > 0)
        identity = {"trainer_sha256": sha(__file__), "core_sha256": args.core_sha, "preparer_sha256": args.preparer_sha,
            "plan_sha256": args.plan_sha, "prepared_sha256": args.prepared_sha, "order_sha256": "ea184bafcecd6e712cf7df1adeafdd455c72724793ffe703d5157e069f2061a4"}
        identity["attention_backend"] = "fixed_math_only_SDPA_before_fresh_profile_and_training"
        flags = {"audit_used": False, "old_scores_used": False, "selection_biased_dev": True}
        if rank == 0:
            need(not run_dir.exists(), 4); run_dir.mkdir(parents=True)
            atomic_json(run_dir / "attempt.json", {"version": 1, **identity, **flags, "split": split, "labels_scope": "FIT only", "dev_opened": False, "test_opened": False})
            cache = tempfile.mkdtemp(prefix="colbert_train_v1_", dir="/tmp")
        names = [cache]; dist.broadcast_object_list(names, src=0); cache = Path(names[0]); dist.barrier()
        need(cache.is_dir() and not cache.is_relative_to(run_dir.resolve()), 4)
        STAGE = 2; encoder = core.load_encoder(args.model_dir, device)
        rates, measured = fresh_rates(core, encoder, catalog, fit, rank, device, clock, cache)
        if rank == 0: atomic_json(cache / "fresh_rates.json", measured)
        STAGE = 3
        trained_state, train_stats = train_epoch(core, encoder, fit, catalog, batches, negatives, rank, device, clock, rates, len(validation), run_dir, identity, measured)
        # One fixed epoch is complete before ANY internal or original-DEV quality.
        need(train_stats["attempted"] == len(batches)); del encoder; torch.cuda.empty_cache()
        STAGE = 4; history = []; encoder = core.load_encoder(args.model_dir, device)
        D = torch.from_numpy(np.load(cache / "epoch0_catalog.npy", mmap_mode="r")).to(device)
        mask = tensor(catalog["document_mask"], device).bool()
        m0, _ = rank_queries(core, encoder, fit, validation, D, mask, rank, device, clock)
        history.append({"epoch": 0, **m0}); del D, mask; torch.cuda.empty_cache()
        encoder.load_state_dict(trained_state, strict=True); encoder.requires_grad_(False); encoder.eval()
        D, mask, epoch1_doc_seconds = true_catalog(core, encoder, catalog, rank, device, clock)
        m1, _ = rank_queries(core, encoder, fit, validation, D, mask, rank, device, clock)
        history.append({"epoch": 1, **m1}); chosen = selected_epoch(history)
        if chosen == 0:
            del D, mask, encoder; torch.cuda.empty_cache(); encoder = core.load_encoder(args.model_dir, device)
            D = torch.from_numpy(np.load(cache / "epoch0_catalog.npy", mmap_mode="r")).to(device)
            mask = tensor(catalog["document_mask"], device).bool()
        selection = {"version": 1, **identity, **flags, "history": history, "selected_epoch": chosen,
            "criterion": "earliest strict maximum internal FIT product-validation full-catalog Recall@10", "train": train_stats,
            "full_catalog_encoded": True, "epoch1_catalog_encode_seconds": epoch1_doc_seconds, "old_scores_used": False}
        if rank == 0: atomic_json(run_dir / "selection.json", selection)
        STAGE = 5
        dev = load_sections(preparer, args, ("dev",))["dev"]
        dev_metrics, _ = rank_queries(core, encoder, dev, np.arange(DEV), D, mask, rank, device, clock)
        accepted = accepted_dev(dev_metrics)
        decision = {"version": 1, **identity, **flags, "selected_epoch": chosen, "dev": dev_metrics,
            "baseline_recall_at_10": BASELINE, "accepted": accepted, "dev_passes": 1, "test_opened": False,
            "warning": "Repeated incumbent original-DEV selection makes comparison selection-biased, not unbiased."}
        if rank == 0: atomic_json(run_dir / "dev_decision.json", decision)
        exports = {}
        if accepted:
            STAGE = 6
            test = load_sections(preparer, args, ("test",))["test"]
            _, predictions = rank_queries(core, encoder, test, np.arange(TEST), D, mask, rank, device, clock, metrics=False)
            if rank == 0:
                need(predictions.shape == (TEST, 10) and predictions.dtype == np.int32)
                need(bool(((predictions >= 0) & (predictions < CATALOG)).all()) and bool((np.diff(np.sort(predictions, axis=1), axis=1) > 0).all()))
                atomic_npy(run_dir / "test_top10.npy", predictions)
                atomic_npy(run_dir / "catalog_vectors.npy", D.cpu().numpy())
                atomic_npy(run_dir / "catalog_mask.npy", catalog["document_mask"])
                destination = run_dir / "selected_encoder.pt"; need(not destination.exists(), 4)
                torch.save({k: v.detach().cpu() for k, v in encoder.state_dict().items()}, destination)
                exports = {n: {"sha256": sha(run_dir / n), "size": (run_dir / n).stat().st_size}
                    for n in ("test_top10.npy", "catalog_vectors.npy", "catalog_mask.npy", "selected_encoder.pt")}
        STAGE = 7; clock.check()
        need(sha(__file__) == identity["trainer_sha256"] and sha(ROOT / CORE_FILE) == args.core_sha
            and sha(ROOT / PREPARER_FILE) == args.preparer_sha and sha(args.plan) == args.plan_sha)
        if rank == 0:
            resource = json.loads((run_dir / "resource.json").read_bytes()); resource["measurement"] = measured
            atomic_json(run_dir / "resource.json", resource, replace=True)
            atomic_json(run_dir / "completion.json", {"version": 1, **identity, **flags, "accepted": accepted,
                "selected_epoch": chosen, "dev": dev_metrics, "test_opened": accepted, "test_encoded_passes": int(accepted),
                "exports": exports, "elapsed_seconds": clock.elapsed(), "train": train_stats,
                "quality_complete": True, "csv_created": False, "public_submission": False})
            emit(completed=1, accepted=int(accepted), selected_epoch=chosen, dev_recall_at_10=dev_metrics["recall_at_10"])
        dist.barrier()
    except BaseException as error:
        code = getattr(error, "code", 1); code = code if type(code) is int and 0 < code < 256 else 1
        if rank == 0 and run_dir.is_dir() and not (run_dir / "completion.json").exists():
            name = "interrupted.json" if code == 4 or isinstance(error, KeyboardInterrupt) else "refusal.json"
            if not (run_dir / name).exists(): atomic_json(run_dir / name, {"error_code": code, "error_type": type(error).__name__, "stage": STAGE, "elapsed_seconds": clock.elapsed()})
        raise
    finally:
        if dist.is_initialized(): dist.destroy_process_group()
        # Cache is /tmp only. No provided files are moved or deleted.
        if rank == 0 and cache is not None and cache.is_dir() and cache.parent == Path("/tmp") and cache.name.startswith("colbert_train_v1_"):
            shutil.rmtree(cache)


class Parser(argparse.ArgumentParser):
    def error(self, message): raise Error(2)


def parser():
    p = Parser(description=__doc__); sub = p.add_subparsers(dest="command", required=True, parser_class=Parser)
    r = sub.add_parser("run")
    for flag in ("--input-dir", "--prepared-sha", "--model-dir", "--run-dir", "--core-sha", "--preparer-sha", "--plan", "--plan-sha"):
        r.add_argument(flag, required=True)
    r.add_argument("--max-seconds", type=float, required=True); sub.add_parser("self-test"); return p


def self_test():
    import ast
    import torch
    from types import SimpleNamespace
    from unittest import mock
    torch.set_num_threads(1); torch.manual_seed(42); checks = 0
    def check(value):
        nonlocal checks
        need(value); checks += 1
    def fails(call):
        nonlocal checks
        try: call()
        except Exception: checks += 1
        else: raise AssertionError("missing synthetic refusal")
    gold = np.repeat(np.arange(40, dtype=np.int32), 2)
    groups = np.unique(gold); hold = np.random.default_rng(42).choice(groups, size=4, replace=False)
    valid = np.isin(gold, hold).astype(np.uint8)
    batches, negatives, val, split = training_schedule(gold, valid, 40)
    check(batches.shape == (9, 8) and split["product_disjoint"] and len(val) == 8)
    check(np.unique(batches).size == batches.size and not np.isin(batches, val).any())
    check(np.array_equal(batches, np.random.default_rng(42).permutation(np.flatnonzero(valid == 0)).reshape(-1, 8)))
    check(bool((negatives != gold).all()) and bool((negatives < 40).all()))
    corrupt = valid.copy(); corrupt[0] ^= 1; fails(lambda: training_schedule(gold, corrupt, 40))
    fails(lambda: training_schedule(np.arange(8), np.zeros(8, np.uint8), 8))
    check(lr_multiplier(0, 100) == .1 and lr_multiplier(9, 100) == 1. and lr_multiplier(99, 100) == 0.)
    check(lr_multiplier(2, 9) < lr_multiplier(1, 9))
    q = torch.nn.functional.normalize(torch.randn(2, 3, 4, 6), dim=-1).requires_grad_()
    d = torch.nn.functional.normalize(torch.randn(5, 7, 6), dim=-1).requires_grad_()
    view = torch.tensor([[1, 0, 1], [1, 1, 1]], dtype=torch.bool); mask = torch.ones(5, 7, dtype=torch.bool); mask[:, -1] = False
    scores = differentiable_scores(q, view, d, mask)
    ref = torch.empty(2, 5)
    for b in range(2):
        for j in range(5): ref[b, j] = torch.stack([(q[b, v] @ d[j, mask[j]].T).max(-1).values.mean() for v in range(3) if view[b, v]]).mean()
    check(torch.allclose(scores, ref, atol=1e-7))
    candidates = torch.tensor([2, 3, 2, 7, 9]); query_gold = torch.tensor([2, 7])
    loss = listwise_loss(scores, query_gold, candidates)
    logits = scores / TEMPERATURE; expected = (torch.logsumexp(logits, 1) - torch.stack((torch.logsumexp(logits[0, [0, 2]], 0), logits[1, 3]))).mean()
    check(torch.allclose(loss, expected)); loss.backward()
    check(q.grad is not None and d.grad is not None and bool(torch.isfinite(q.grad).all()) and bool(torch.isfinite(d.grad).all()))
    check(float(q.grad.abs().sum()) > 0 and float(d.grad.abs().sum()) > 0)
    fails(lambda: listwise_loss(scores, torch.tensor([100, 7]), candidates))
    invalid = view.clone(); invalid[0] = False; fails(lambda: differentiable_scores(q, invalid, d, mask))
    changed = d.detach().clone(); changed[:, -1] = 1000
    check(torch.equal(differentiable_scores(q.detach(), view, changed, mask), scores.detach()))
    qchange = q.detach().clone(); qchange[0, 1] = 1000
    check(torch.equal(differentiable_scores(qchange, view, d.detach(), mask), scores.detach()))
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.embedding = torch.nn.Embedding(20, 6); self.bert = torch.nn.Module(); self.bert.pooler = torch.nn.Linear(6, 6)
        def forward(self, ids, attention): return torch.nn.functional.normalize(self.embedding(ids) + attention[..., None].float() * .01, dim=-1)
    model = Tiny(); params = enable_training(model)
    check(model.training and all(not p.requires_grad for p in model.bert.pooler.parameters()) and model.embedding.weight.requires_grad)
    pair = pair_module(model); qi = torch.ones(2, 3, 4, dtype=torch.int32); qa = torch.zeros_like(qi)
    di = torch.ones(5, 7, dtype=torch.int32); da = torch.ones_like(di)
    Q, D = pair(qi, qa, di, da); check(Q.shape == (2, 3, 4, 6) and D.shape == (5, 7, 6))
    check(torch.equal(Q, model(qi.reshape(-1, 4).long(), qa.reshape(-1, 4).long()).reshape(2, 3, 4, 6)))
    qhalf = Q.detach().half(); dhalf = D.detach().half(); check(torch.isfinite(differentiable_scores(qhalf, torch.ones(2, 3, dtype=torch.bool), dhalf, mask)).all())
    # Exact same scoring equation as the frozen production core, at native dimensions.
    core = load_source(CORE_FILE, CORE_SHA)
    native_q = torch.nn.functional.normalize(torch.randn(2, VIEWS, QLEN, DIM), dim=-1).requires_grad_()
    native_d = torch.nn.functional.normalize(torch.randn(3, DLEN, DIM), dim=-1).requires_grad_()
    native_valid = torch.tensor([[1, 0, 1, 1, 1], [1, 1, 1, 1, 1]], dtype=torch.bool)
    native_mask = torch.ones(3, DLEN, dtype=torch.bool); native_mask[:, -7:] = False
    ours = differentiable_scores(native_q, native_valid, native_d, native_mask)
    frozen = core.exact_scores(native_q.detach(), native_valid, native_d.detach(), native_mask, doc_tile=2, query_tile=1)
    check(torch.allclose(ours.detach(), frozen, atol=1e-7, rtol=1e-6))
    ours.sum().backward(); check(float(native_q.grad.abs().sum()) > 0 and float(native_d.grad.abs().sum()) > 0)
    q_native_half = native_q.detach().half(); d_native_half = native_d.detach().half()
    check(torch.equal(differentiable_scores(q_native_half, native_valid, d_native_half, native_mask),
        core.exact_scores(q_native_half, native_valid, d_native_half, native_mask, doc_tile=2, query_tile=1)))
    # CPU GradScaler exercises the same step/unscale/skip state machine without CUDA.
    pstep = torch.nn.Parameter(torch.tensor([1.])); opt = torch.optim.AdamW([pstep], lr=.01)
    cpu_scaler = torch.amp.GradScaler("cpu", init_scale=16.); collectives = []
    def local_min(v): collectives.append(v); return v
    def remote_bad(v): collectives.append(v); return next(remote)
    before = pstep.detach().clone()
    check(scaled_optimizer_step((pstep ** 2).sum(), [pstep], opt, cpu_scaler, local_min))
    check(not torch.equal(pstep.detach(), before) and len(collectives) == 2)
    opt.zero_grad(set_to_none=True); before = pstep.detach().clone(); oldscale = cpu_scaler.get_scale(); collectives.clear()
    check(not scaled_optimizer_step((pstep * torch.tensor(float("nan"))).sum(), [pstep], opt, cpu_scaler, local_min))
    check(torch.equal(pstep.detach(), before) and cpu_scaler.get_scale() == oldscale / 2 and len(collectives) == 2)
    opt.zero_grad(set_to_none=True); before = pstep.detach().clone(); oldscale = cpu_scaler.get_scale(); remote = iter([0., 1.]); collectives.clear()
    check(not scaled_optimizer_step((pstep ** 2).sum(), [pstep], opt, cpu_scaler, remote_bad))
    check(torch.equal(pstep.detach(), before) and cpu_scaler.get_scale() == oldscale / 2 and len(collectives) == 2)
    # Real true_catalog orchestration with tiny fabricated arrays and a mocked
    # collective writer explicitly operating OUTSIDE inference mode.
    class SyntheticCore:
        @staticmethod
        @torch.inference_mode()
        def encode_documents(model, ids, attention):
            return torch.ones((len(ids), 3, 2), dtype=torch.float16), (ids != 0)
    collective_checks = []
    def mutable_collective(output, source):
        collective_checks.append(not torch.is_inference(output) and not torch.is_inference(source))
        with torch.inference_mode(False): output.copy_(torch.cat((source, source)))
    fake_catalog = {"input_ids": np.ones((4, 3), np.int32), "attention_mask": np.ones((4, 3), np.uint8), "document_mask": np.ones((4, 3), np.uint8)}
    with mock.patch.multiple(sys.modules[__name__], CATALOG=4, DLEN=3, DIM=2, DOC_BATCH=1), \
            mock.patch("torch.distributed.barrier", lambda: None), \
            mock.patch("torch.distributed.all_gather_into_tensor", mutable_collective):
        full, fullmask, elapsed = true_catalog(SyntheticCore(), None, fake_catalog, 0, torch.device("cpu"), SimpleNamespace(check=lambda: None))
        check(full.shape == (4, 3, 2) and fullmask.shape == (4, 3) and elapsed > 0 and collective_checks == [True])
    deterministic_attention()
    check(not torch.backends.cuda.flash_sdp_enabled() and not torch.backends.cuda.mem_efficient_sdp_enabled()
        and not torch.backends.cuda.cudnn_sdp_enabled() and torch.backends.cuda.math_sdp_enabled())
    opt.zero_grad(set_to_none=True); before = pstep.detach().clone(); oldscale = cpu_scaler.get_scale(); remote = iter([1., 0.]); collectives.clear()
    check(not scaled_optimizer_step((pstep ** 2).sum(), [pstep], opt, cpu_scaler, remote_bad))
    check(torch.equal(pstep.detach(), before) and cpu_scaler.get_scale() == oldscale / 2 and len(collectives) == 2)
    rates = {"queries": 5., "documents": 500., "reviews": 1000.}
    estimate = resource_estimate(100, 3, [1., 2., 1.], 100, rates, 21000)
    expected_seconds = 1.5 * (97 * 2 + 2 * CATALOG / 500 + (200 + DEV + TEST) * 5 / 1000 + (200 + DEV + TEST) / 5) + 1800
    check(estimate["feasible"] and abs(estimate["projected_remaining_seconds"] - expected_seconds) < 1e-9)
    check(not resource_estimate(100, 3, [1., 2., 1.], 100, rates, 100)["feasible"])
    fails(lambda: resource_estimate(100, 2, [1., 2.], 100, rates, 21000))
    fails(lambda: resource_estimate(100, 3, [float("nan"), 2., 1.], 100, rates, 21000))
    check(selected_epoch([{"epoch": 0, "recall_at_10": .5}, {"epoch": 1, "recall_at_10": .5}]) == 0)
    check(selected_epoch([{"epoch": 0, "recall_at_10": .5}, {"epoch": 1, "recall_at_10": .6}]) == 1)
    check(not accepted_dev({"recall_at_10": BASELINE}) and accepted_dev({"recall_at_10": BASELINE + .0001}))
    stable = torch.argsort(torch.tensor([[1., 2., 2., 0.]]), descending=True, stable=True)
    check(stable.tolist() == [[1, 2, 0, 3]])
    with tempfile.TemporaryDirectory(prefix="colbert_train_synthetic_") as temp:
        p = Path(temp); atomic_json(p / "proof.json", {"a": 1}); fails(lambda: atomic_json(p / "proof.json", {"a": 2}))
        atomic_json(p / "proof.json", {"a": 2}, replace=True); check(json.loads((p / "proof.json").read_bytes()) == {"a": 2})
        atomic_npy(p / "array.npy", np.zeros((2, 3), np.int32)); check(np.load(p / "array.npy", allow_pickle=False).shape == (2, 3))
        fails(lambda: atomic_npy(p / "array.npy", np.ones(2)))
    a = parser().parse_args(["run", "--input-dir", "P", "--prepared-sha", "0" * 64, "--model-dir", "M", "--run-dir", "R",
        "--core-sha", CORE_SHA, "--preparer-sha", "1" * 64, "--plan", "F", "--plan-sha", PLAN_SHA, "--max-seconds", "21000"])
    check(a.command == "run" and a.max_seconds == 21000 and a.preparer_sha == "1" * 64)
    fails(lambda: parser().parse_args(["run", "--input-dir", "P"]))
    tree = ast.parse(Path(__file__).read_text(encoding="utf8"))
    imported = {n.names[0].name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import)} | {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    check(not imported & {"requests", "kaggle", "huggingface_hub", "subprocess", "socket"})
    check(CORE_SHA == "d994f1b2f70fffbd777bb3e2c87b1f3c04a3957670faa312ced26a1955a88003")
    return {"self_test_passed": 1, "checks": checks, "data_used": 0, "network_used": 0, "gpu_used": 0}


def main(argv=None):
    try:
        args = parser().parse_args(sys.argv[1:] if argv is None else argv)
        if args.command == "self-test": emit(**self_test())
        else: run(args)
        return 0
    except BaseException as error:
        code = getattr(error, "code", 1); code = code if type(code) is int and 0 < code < 256 else 1
        emit(error_code=code, error_type=type(error).__name__, stage=STAGE); return code


if __name__ == "__main__": sys.exit(main())
