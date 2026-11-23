"""Own-model hard-negative ColBERT trial; SOURCE ONLY until PM declaration.

Six pinned adjacent sources; original prepared data retains its parent plan.
No API/download, old scores/candidates, audit, CSV or public submission. The
self-test uses fabricated CPU tensors only and never supplied data or assets.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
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
import traceback
from types import SimpleNamespace
import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
T0 = time.perf_counter()
PLAN_SHA = "a14083ef677bcd5e0e6a4cac8643313337ebebcefaabd6a08bee20ef0709d089"
DATA_PLAN_SHA = "8c1b224995ba09f50452fe7b5084081fdeafe7b8d4b673c6f9ee00d914a716b5"
CORE_SHA = "d994f1b2f70fffbd777bb3e2c87b1f3c04a3957670faa312ced26a1955a88003"
BASE_SHA = "43f47c48c693d2d8666607bfb954efa6a4c0c31df3740998fd0e222237427492"
PREPARER_SHA = "52aedcfa0f1a9e46dc8dcfce5cfd147ac7d5be0f91d9b44376048a533ac4562f"
PREPARED_SHA = "58ddb220d881f4612ca77a632c33808661246a1edb08ae1f49eec9a8b9064014"
ORDER_SHA = "ea184bafcecd6e712cf7df1adeafdd455c72724793ffe703d5157e069f2061a4"
WORLD, CATALOG, FIT, TRAIN, VALID, DEV, TEST = 2, 50000, 16000, 14400, 1600, 2000, 19858
VIEWS, QLEN, DLEN, DIM, Q_TILE, D_TILE = 5, 128, 180, 128, 4, 256
POOL, PROFILE, EPOCH_STEPS, HARD_STEPS, PROFILE_STEPS = 64, 24, 3600, 7200, 6
CHILD_CAP, WARM_CAP, HARD_SCALE, BASELINE = 28200, 3600, 4096., .7465
PARENT_RATES = {"documents": 517.7405477291339, "reviews": 1298.8821933495633, "queries": 5.053803409397712}
STAGE = 0


class Error(Exception):
    def __init__(self, code=7): self.code = code


def need(v, code=7):
    if not v: raise Error(code)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""): h.update(b)
    return h.hexdigest()


def valid_sha(s): return isinstance(s, str) and len(s) == 64 and all(c in "0123456789abcdef" for c in s)
def emit(**v): print(json.dumps(v, sort_keys=True, allow_nan=False), flush=True)


def load_source(name, expected):
    need(valid_sha(expected), 2); path = ROOT / name
    need(path.is_file() and not path.is_symlink() and sha(path) == expected)
    spec = importlib.util.spec_from_file_location("colbert_hard_" + path.stem, path)
    out = importlib.util.module_from_spec(spec); sys.modules[spec.name] = out; spec.loader.exec_module(out)
    need(sha(path) == expected); return out


def plan_check(args):
    need(args.plan_sha == PLAN_SHA and sha(args.plan) == PLAN_SHA)
    need(args.data_plan_sha == DATA_PLAN_SHA and sha(args.data_plan) == DATA_PLAN_SHA)
    need(args.core_sha == CORE_SHA and args.base_sha == BASE_SHA and args.preparer_sha == PREPARER_SHA
        and args.prepared_sha == PREPARED_SHA and args.max_seconds == CHILD_CAP)
    p = json.loads(Path(args.plan).read_bytes())
    need(p["data"]["parent_plan_sha256"] == DATA_PLAN_SHA and p["data"]["prepared_manifest_sha256"] == PREPARED_SHA)
    need(p["hard_training"]["total_attempts"] == HARD_STEPS and p["hard_training"]["queries_per_rank"] == 2)
    need(p["mining"]["pool_size"] == POOL and p["runtime"]["child_seconds"] == CHILD_CAP)
    return p


def data_arguments(args):
    """Do not relabel the frozen payload with the new science plan."""
    values = vars(args).copy(); values["plan"], values["plan_sha"] = args.data_plan, args.data_plan_sha
    return SimpleNamespace(**values)


def load_sections(preparer, args, sections, base=None):
    """Stable Root/runtime adapter: prepared data always validates PARENT8c1b, not harda140."""
    if base is None: base = load_source("gpu_colbert_train_v1.py", BASE_SHA)
    return base.load_sections(preparer, data_arguments(args), tuple(sections))


class Clock:
    def __init__(self, cap): self.cap = cap
    def elapsed(self): return time.perf_counter() - T0
    def remaining(self): return self.cap - self.elapsed()
    def check(self): need(self.remaining() > 0, 4)


class PhaseClock:
    def __init__(self, total, cap): self.total, self.cap, self.start = total, cap, time.perf_counter()
    def elapsed(self): return self.total.elapsed()
    def remaining(self): return min(self.total.remaining(), self.cap - (time.perf_counter() - self.start))
    def check(self): need(self.remaining() > 0, 4)


def timing_fields(times, cold_applied, cold_skipped, profile_applied, profile_skipped):
    need(len(times) in (3, 6) and all(math.isfinite(x) and x > 0 for x in times))
    return {"profiling_attempts": PROFILE_STEPS, "cold_startup_step_seconds": times[:3], "steady_step_seconds": times[3:6],
        "first_six_step_seconds": times[:6], "cold_applied_updates": cold_applied, "cold_skipped_updates": cold_skipped,
        "steady_applied_updates": profile_applied - cold_applied, "steady_skipped_updates": profile_skipped - cold_skipped}


def warm_resource(timing, remaining):
    need(len(timing["steady_step_seconds"]) == 3 and len(timing["first_six_step_seconds"]) == 6)
    forecast = 1.5 * (1800 - PROFILE_STEPS) * max(timing["steady_step_seconds"]) + 120
    return {**timing, "kind": "warmup_resource_gate_v2", "phase": "warmup",
        "remaining_warmup_attempts": 1800 - PROFILE_STEPS, "remaining_seconds": remaining,
        "projected_remaining_seconds": forecast, "factor": 1.5, "reserve_seconds": 120,
        "phasecap_seconds": WARM_CAP, "quality_evaluated": False, "feasible": forecast <= remaining}


def warm_step_arithmetic(base, wrapped, parameters, optimizer, scaler, qi, qa, valid, di, da, mask, qgold, cids, step, device, all_min):
    """Same ordered arithmetic as pinned43f train_epoch; only outer profiling/gate location changes."""
    import torch
    optimizer.zero_grad(set_to_none=True)
    for group in optimizer.param_groups: group["lr"] = base.LR * base.lr_multiplier(step, 1800)
    base.sync(device); start = time.perf_counter()
    with torch.autocast("cuda", dtype=torch.float16):
        Q, D = wrapped(qi, qa, di, da)
        scores = base.differentiable_scores(Q, valid.bool(), D, mask.bool())
        loss = base.listwise_loss(scores, qgold, cids)
    applied = base.scaled_optimizer_step(loss, parameters, optimizer, scaler, all_min)
    value = float(loss.detach()) if applied else None
    base.sync(device); elapsed = time.perf_counter() - start
    del Q, D, scores, loss
    return applied, value, elapsed


def warm_replay(base, core, encoder, fit, catalog, batches, negatives, rank, device, phase_clock, cache, run_dir, identity):
    """Copied43f training arithmetic, no mutation/override of the frozen base helper."""
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    parameters = base.enable_training(encoder)
    wrapped = DDP(base.pair_module(encoder), device_ids=[device.index], output_device=device.index, broadcast_buffers=False,
        find_unused_parameters=False)
    optimizer = torch.optim.AdamW(parameters, lr=base.LR, betas=(.9, .999), eps=1e-8, weight_decay=base.WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda")
    attempted = applied = skipped = 0; total_loss = 0.; loss_count = 0; history = []; times = []
    cold_applied = cold_skipped = 0; timing = {}; resource = None; completed = False; stats = None
    def progress():
        pair = torch.tensor([total_loss, loss_count], dtype=torch.float64, device=device); dist.all_reduce(pair)
        history.append({"attempted": attempted, "applied": applied, "skipped": skipped,
            "mean_finite_train_loss": float(pair[0] / max(1., float(pair[1]))), "elapsed_seconds": phase_clock.elapsed()})
    def publish():
        if rank == 0:
            base.atomic_json(run_dir / "warmup_history.json", {**identity, **timing, "phase": "warmup", "scheduled": 1800,
                "attempted": attempted, "applied": applied, "skipped": skipped, "history": history, "resource": resource,
                "completed": completed, "warmup_arithmetic": "pinned_base43f_training_arithmetic_timing_gate_at6",
                "base_source_unchanged": sha(ROOT / "gpu_colbert_train_v1.py") == BASE_SHA}, replace=True)
    try:
        need(len(batches) == 1800)
        for step, global_positions in enumerate(batches):
            phase_clock.check(); positions = global_positions[rank * 4:(rank + 1) * 4]
            candidates = np.unique(np.concatenate((fit["gold_catalog_index"][positions], negatives[positions])))
            qgold = base.tensor(fit["gold_catalog_index"][positions], device).long(); cids = base.tensor(candidates, device).long()
            qi, qa, valid = (base.tensor(fit[k][positions], device) for k in ("input_ids", "attention_mask", "view_valid"))
            di, da, mask = (base.tensor(catalog[k][candidates], device) for k in ("input_ids", "attention_mask", "document_mask"))
            update, value, elapsed = warm_step_arithmetic(base, wrapped, parameters, optimizer, scaler,
                qi, qa, valid, di, da, mask, qgold, cids, step, device, lambda v: base.global_min(v, device))
            if update: applied += 1; total_loss += value; loss_count += 1
            else: skipped += 1
            attempted += 1
            profile = {"rank": rank, "step_seconds": elapsed, "applied": applied, "skipped": skipped}
            if attempted <= PROFILE_STEPS:
                profile.update(peak_allocated_bytes=int(torch.cuda.max_memory_allocated(device)),
                    peak_reserved_bytes=int(torch.cuda.max_memory_reserved(device)))
            if attempted > 3 and attempted <= PROFILE_STEPS:
                profile.update(cold_applied=cold_applied, cold_skipped=cold_skipped,
                    steady_applied=applied - cold_applied, steady_skipped=skipped - cold_skipped)
            gathered = base.gather_objects(profile); need(len({(r["applied"], r["skipped"]) for r in gathered}) == 1)
            if attempted <= PROFILE_STEPS: times.append(max(r["step_seconds"] for r in gathered))
            if attempted == 3: cold_applied, cold_skipped = applied, skipped
            if attempted in (3, PROFILE_STEPS): timing = timing_fields(times, cold_applied, cold_skipped, applied, skipped)
            if attempted == PROFILE_STEPS:
                resource = {**identity, **warm_resource(timing, base.global_min(phase_clock.remaining(), device)),
                    "training_profile_ranks": gathered}
            if attempted in (3, PROFILE_STEPS) or attempted % 100 == 0:
                progress(); publish()
            if attempted == PROFILE_STEPS:
                need(timing["steady_applied_updates"] >= 1, 6); need(resource["feasible"], 5)
        need(applied > 0 and skipped / attempted <= .25, 6)
        phase_clock.check()
        state = state_cpu(encoder)
        stats = {"attempted": attempted, "applied": applied, "skipped": skipped, "scheduled": 1800, **timing}
        completed = True; publish()
    finally:
        publish()
        optimizer.zero_grad(set_to_none=True); del wrapped, optimizer, scaler, parameters
        encoder.requires_grad_(False); encoder.eval(); torch.cuda.empty_cache()
    need(stats is not None and stats["attempted"] == 1800)
    return state, stats


def hard_schedules(train_positions, fit_gold, catalog_size=CATALOG):
    train = np.asarray(train_positions, dtype=np.int64); need(np.array_equal(train, np.unique(train)))
    need(len(train) % 4 == 0 and len(train) >= 12)
    out = []
    for epoch in range(2):
        batches = np.random.default_rng(44 + epoch).permutation(train).reshape(-1, 4)
        offsets = np.full((len(fit_gold), 4), -1, np.int32); rng = np.random.default_rng(46 + epoch)
        for position in train: offsets[position] = rng.choice(POOL, 4, replace=False)
        randoms = np.random.default_rng(48 + epoch).integers(0, catalog_size, size=len(fit_gold), dtype=np.int64)
        own = randoms == fit_gold; randoms[own] = (randoms[own] + 1) % catalog_size
        out.append({"batches": batches, "offsets": offsets, "randoms": randoms})
    return out


def exclude_own(order, gold, pool_size=POOL):
    order = np.asarray(order)
    need(order.ndim == 2 and order.shape[1] >= pool_size + 1 and len(order) == len(gold))
    out = np.empty((len(gold), pool_size), np.int32)
    for i, label in enumerate(gold):
        row = order[i][order[i] != label][:pool_size]
        need(len(row) == pool_size and len(np.unique(row)) == pool_size and label not in row)
        out[i] = row
    return out


def insert_pools(matrix, positions, values):
    pos = np.asarray(positions, np.int64)
    need(len(np.unique(pos)) == len(pos) and values.shape == (len(pos), POOL))
    need(bool((matrix[pos] == -1).all()))  # immutable first24 pools cannot be refreshed accidentally
    matrix[pos] = values


def pool_digest(matrix, positions): return hashlib.sha256(np.asarray(matrix[positions], dtype="<i4").tobytes()).hexdigest()


def state_cpu(encoder): return {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()}


def state_digest(state):
    h = hashlib.sha256()
    for key in sorted(state):
        tensor = state[key].detach().cpu().contiguous()
        h.update(key.encode()); h.update(str(tensor.dtype).encode()); h.update(str(tuple(tensor.shape)).encode()); h.update(tensor.numpy().tobytes())
    return h.hexdigest()


def cache_index(base, D, path, rank, device):
    import torch.distributed as dist
    base.sync(device); begin = time.perf_counter()
    if rank == 0: base.atomic_npy(path, D.cpu().numpy())
    dist.barrier(); return time.perf_counter() - begin


def read_index(base, path, device):
    import torch
    begin = time.perf_counter(); a = np.load(path, mmap_mode="r", allow_pickle=False)
    need(a.shape == (CATALOG, DLEN, DIM) and a.dtype == np.float16)
    D = torch.from_numpy(a).to(device); base.sync(device)
    return D, time.perf_counter() - begin


def fresh_rates(base, core, encoder, fit, sorted_train, D, mask, document_seconds, warm_hash, rank, device, clock):
    import torch
    import torch.distributed as dist
    positions = np.array_split(sorted_train[:32], WORLD)[rank]
    clock.check(); dist.barrier(); base.sync(device); begin = time.perf_counter()
    with torch.inference_mode(): Q = base.encode_queries(core, encoder, fit, positions, device)
    base.sync(device); review_seconds = time.perf_counter() - begin
    valid = base.tensor(fit["view_valid"][positions], device).bool(); cycles = []; digests = []
    for cycle in range(4):
        clock.check(); dist.barrier(); base.sync(device); begin = time.perf_counter()
        scores = core.exact_scores(Q, valid, D, mask, doc_tile=D_TILE, query_tile=Q_TILE); base.sync(device)
        elapsed = time.perf_counter() - begin; need(bool(torch.isfinite(scores).all()), 6)
        digests.append(hashlib.sha256(scores.float().cpu().numpy().tobytes()).hexdigest())
        if cycle: cycles.append(elapsed)
        del scores
    need(len(set(digests)) == 1)
    rows = base.gather_objects({"rank": rank, "documents": CATALOG // WORLD, "document_encode_seconds": document_seconds,
        "queries": len(positions), "reviews": len(positions) * VIEWS, "review_encode_seconds": review_seconds,
        "cycle_seconds": cycles, "native_score_digest": digests[0], "device_name": torch.cuda.get_device_name(device),
        "device_total_bytes": int(torch.cuda.mem_get_info(device)[1]), "true_full_catalog": True})
    fresh = {"documents": CATALOG / max(r["document_encode_seconds"] for r in rows),
        "reviews": 32 * VIEWS / max(r["review_encode_seconds"] for r in rows),
        "queries": min(32 / max(r["cycle_seconds"][c] for r in rows) for c in range(3))}
    rates = {k: min(PARENT_RATES[k], fresh[k]) for k in fresh}
    del Q, valid
    return rates, {"ranks": rows, "fresh_rates": fresh, "parent_rates": PARENT_RATES.copy(), "used_rates": rates,
        "warm_state_sha256": warm_hash, "profile_fit_train_queries": 32, "internal_validation_profiled": False,
        "future_io_and_export_not_directly_measured": True}


def mine(base, core, encoder, fit, positions, D, mask, rank, device, clock):
    """Only caller-authorized FIT-TRAIN rows. Exactly65 retrieved, own-gold excluded, first64 retained."""
    import torch
    positions = np.asarray(positions, np.int64); owned = np.array_split(positions, WORLD)[rank]
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(owned), Q_TILE):
            clock.check(); idx = owned[start:start + Q_TILE]
            Q = base.encode_queries(core, encoder, fit, idx, device); valid = base.tensor(fit["view_valid"][idx], device).bool()
            scores = core.exact_scores(Q, valid, D, mask, doc_tile=D_TILE, query_tile=Q_TILE)
            need(bool(torch.isfinite(scores).all()), 6)
            ranked = torch.argsort(scores, dim=1, descending=True, stable=True)[:, :POOL + 1].cpu().numpy()
            chunks.append(exclude_own(ranked, fit["gold_catalog_index"][idx]))
    local = np.concatenate(chunks) if chunks else np.empty((0, POOL), np.int32)
    rows = base.gather_objects({"positions": owned, "pools": local})
    need(np.array_equal(np.concatenate([r["positions"] for r in rows]), positions))
    return np.concatenate([r["pools"] for r in rows])


def hard_candidates(fit_gold, positions, matrix, offsets, randoms):
    positions = np.asarray(positions, np.int64)
    need(len(positions) == 2 and bool((matrix[positions] >= 0).all()))
    hard = matrix[positions[:, None], offsets[positions]]
    candidates = np.unique(np.concatenate((fit_gold[positions], hard.reshape(-1), randoms[positions])))
    need(len(candidates) <= 12 and bool(np.isin(fit_gold[positions], candidates).all()))
    return candidates


def resource_estimate(timing, rates, remaining):
    steady = timing["steady_step_seconds"]
    need(len(steady) == 3 and all(math.isfinite(x) and x > 0 for x in steady))
    need(all(math.isfinite(x) and x > 0 for x in rates.values()))
    rest_mining = TRAIN - PROFILE; quality = 3 * VALID + DEV + TEST
    parts = {"remaining_hard_training": (HARD_STEPS - PROFILE_STEPS) * max(steady), "remaining_mining": rest_mining / rates["queries"],
        "review_encoding": (rest_mining + quality) * VIEWS / rates["reviews"], "quality_search": quality / rates["queries"],
        "catalog_encoding": 3 * CATALOG / rates["documents"]}
    forecast = 1.5 * sum(parts.values()) + 1800
    return {**timing, "kind": "hard_full_resource_gate_v2", "remaining_hard_attempts": HARD_STEPS - PROFILE_STEPS,
        "remaining_mining_queries": rest_mining, "quality_query_count": quality, "review_query_count": rest_mining + quality,
        "parts_seconds": parts, "rates": rates, "projected_remaining_seconds": forecast, "remaining_seconds": remaining,
        "factor": 1.5, "reserve_seconds": 1800, "feasible": forecast <= remaining,
        "quality_evaluated": False, "initial_attempts_retained": True, "EXTRAPOLATED": True}


def optimizer_signature(optimizer, scaler):
    """Numeric/object identity only; do not copy or serialize optimizer tensors."""
    return {"optimizer_id": id(optimizer), "scaler_id": id(scaler), "scaler": copy.deepcopy(scaler.state_dict()),
        "parameter_ids": [[id(p) for p in group["params"]] for group in optimizer.param_groups],
        "steps": sorted(float(value["step"]) for value in optimizer.state.values() if "step" in value)}


def pause_for_warm_mining(encoder, train_wrapper, optimizer, scaler, warm_state, device, action):
    """Retain hard6 optimizer/scaler and restore hard6 weights, mode and BOTH Torch RNG streams."""
    import torch
    hard_state = state_cpu(encoder); cpu_rng = torch.get_rng_state().clone()
    cuda_rng = torch.cuda.get_rng_state(device).clone() if device.type == "cuda" else None
    signature = optimizer_signature(optimizer, scaler); was_training = train_wrapper.training
    try:
        encoder.load_state_dict(warm_state, strict=True); encoder.eval()
        result = action()
    finally:
        encoder.load_state_dict(hard_state, strict=True); train_wrapper.train(was_training)
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None: torch.cuda.set_rng_state(cuda_rng, device)
        need(optimizer_signature(optimizer, scaler) == signature)
    return result


class HardSession:
    def __init__(self, base, encoder, rank, device):
        import torch
        from torch.nn.parallel import DistributedDataParallel as DDP
        self.base, self.encoder, self.rank, self.device = base, encoder, rank, device
        self.parameters = base.enable_training(encoder)
        self.wrapper = DDP(base.pair_module(encoder), device_ids=[device.index], output_device=device.index,
            broadcast_buffers=False, find_unused_parameters=False)
        self.optimizer = torch.optim.AdamW(self.parameters, lr=base.LR, betas=(.9, .999), eps=1e-8, weight_decay=base.WEIGHT_DECAY)
        self.scaler = torch.amp.GradScaler("cuda", init_scale=HARD_SCALE)
        self.attempted = self.applied = self.skipped = 0; self.total_loss = 0.; self.loss_count = 0
        self.times = []; self.profile = []; self.history = []; self.epoch_stats = []
        self.cold_applied = self.cold_skipped = 0; self.timing = {}

    def step(self, positions, matrix, epoch, fit, catalog, clock):
        import torch
        base = self.base; clock.check(); idx = positions[self.rank * 2:(self.rank + 1) * 2]
        candidates = hard_candidates(fit["gold_catalog_index"], idx, matrix, epoch["offsets"], epoch["randoms"])
        qi, qa, valid = (base.tensor(fit[k][idx], self.device) for k in ("input_ids", "attention_mask", "view_valid"))
        di, da, mask = (base.tensor(catalog[k][candidates], self.device) for k in ("input_ids", "attention_mask", "document_mask"))
        qgold = base.tensor(fit["gold_catalog_index"][idx], self.device); cids = base.tensor(candidates, self.device)
        self.optimizer.zero_grad(set_to_none=True)
        for group in self.optimizer.param_groups: group["lr"] = base.LR * base.lr_multiplier(self.attempted, HARD_STEPS)
        self.wrapper.train(); base.sync(self.device); begin = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.float16):
            Q, D = self.wrapper(qi, qa, di, da)
            scores = base.differentiable_scores(Q, valid.bool(), D, mask.bool())
            loss = base.listwise_loss(scores, qgold, cids)
        applied = base.scaled_optimizer_step(loss, self.parameters, self.optimizer, self.scaler,
            lambda value: base.global_min(value, self.device))
        if applied: self.applied += 1; self.total_loss += float(loss.detach()); self.loss_count += 1
        else: self.skipped += 1
        self.attempted += 1; base.sync(self.device)
        record = {"rank": self.rank, "step_seconds": time.perf_counter() - begin, "applied": self.applied, "skipped": self.skipped}
        if self.attempted <= PROFILE_STEPS:
            record.update(peak_allocated_bytes=int(torch.cuda.max_memory_allocated(self.device)),
                peak_reserved_bytes=int(torch.cuda.max_memory_reserved(self.device)))
        if self.attempted > 3 and self.attempted <= PROFILE_STEPS:
            record.update(cold_applied=self.cold_applied, cold_skipped=self.cold_skipped,
                steady_applied=self.applied - self.cold_applied, steady_skipped=self.skipped - self.cold_skipped)
        gathered = base.gather_objects(record); need(len({(x["applied"], x["skipped"]) for x in gathered}) == 1)
        if self.attempted <= PROFILE_STEPS:
            self.times.append(max(x["step_seconds"] for x in gathered)); self.profile = gathered
        if self.attempted == 3: self.cold_applied, self.cold_skipped = self.applied, self.skipped
        if self.attempted in (3, PROFILE_STEPS):
            self.timing = timing_fields(self.times, self.cold_applied, self.cold_skipped, self.applied, self.skipped)
        del Q, D, scores, loss

    def progress(self, clock):
        import torch
        import torch.distributed as dist
        pair = torch.tensor([self.total_loss, self.loss_count], dtype=torch.float64, device=self.device); dist.all_reduce(pair)
        self.history.append({"attempted": self.attempted, "applied": self.applied, "skipped": self.skipped,
            "mean_finite_train_loss": float(pair[0] / max(1., float(pair[1]))), "elapsed_seconds": clock.elapsed()})

    def stats(self):
        return {"attempted": self.attempted, "applied": self.applied, "skipped": self.skipped, "scheduled": HARD_STEPS, **self.timing}

    def close(self):
        import torch
        self.optimizer.zero_grad(set_to_none=True); del self.wrapper, self.optimizer, self.scaler, self.parameters
        self.encoder.requires_grad_(False); self.encoder.eval(); torch.cuda.empty_cache()


def rank_rows(base, core, encoder, rows, positions, D, mask, rank, device, clock, metrics=True, keep=None):
    import torch
    import torch.distributed as dist
    positions = np.asarray(positions, np.int64); owned = np.array_split(positions, WORLD)[rank]
    counts = torch.zeros(4, dtype=torch.float64, device=device); chunks = []
    with torch.inference_mode():
        for start in range(0, len(owned), Q_TILE):
            clock.check(); idx = owned[start:start + Q_TILE]
            Q = base.encode_queries(core, encoder, rows, idx, device)
            scores = core.exact_scores(Q, base.tensor(rows["view_valid"][idx], device).bool(), D, mask, doc_tile=D_TILE, query_tile=Q_TILE)
            need(scores.shape == (len(idx), CATALOG) and bool(torch.isfinite(scores).all()), 6)
            order = torch.argsort(scores, descending=True, stable=True, dim=1)[:, :200]
            if metrics:
                gold = base.tensor(rows["gold_catalog_index"][idx], device)
                for j, k in enumerate((1, 10, 200)): counts[j] += (order[:, :k] == gold[:, None]).any(1).sum()
                counts[3] += len(idx)
            if keep: chunks.append(order[:, :keep].to(torch.int32).cpu().numpy())
    values = None
    if metrics:
        dist.all_reduce(counts); need(int(counts[3]) == len(positions))
        values = {"queries": len(positions), **{"recall_at_" + str(k): float(counts[j] / counts[3]) for j, k in enumerate((1, 10, 200))}}
    prediction = None
    if keep:
        local = np.concatenate(chunks) if chunks else np.empty((0, keep), np.int32)
        all_rows = base.gather_objects(local)
        if rank == 0: prediction = np.concatenate(all_rows)
    return values, prediction


def choose_checkpoint(history):
    labels = ["warmup", "hard1", "hard2"]; need([h["checkpoint"] for h in history] == labels)
    need(all(math.isfinite(h["recall_at_10"]) and 0 <= h["recall_at_10"] <= 1 for h in history))
    return max(range(3), key=lambda i: history[i]["recall_at_10"])


def export_names(accepted):
    return {"selected_encoder.pt", "dev_top200.npy"} | ({"test_top10.npy"} if accepted else set())


def validate_predictions(a, queries, width):
    need(isinstance(a, np.ndarray) and a.shape == (queries, width) and a.dtype == np.int32)
    need(bool(((a >= 0) & (a < CATALOG)).all()) and bool((np.diff(np.sort(a, axis=1), axis=1) > 0).all()))


def run(args):
    global STAGE
    import torch
    import torch.distributed as dist
    rank = int(os.environ.get("RANK", "-1")); local = int(os.environ.get("LOCAL_RANK", "-1"))
    need(rank in (0, 1) and local == rank and os.environ.get("WORLD_SIZE") == "2", 2)
    need(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8", 2)
    device = torch.device("cuda", local); torch.cuda.set_device(device); dist.init_process_group("nccl")
    clock = Clock(args.max_seconds); run_dir = Path(args.run_dir); cache = None; identity = {}
    def terminated(signum, frame): raise Error(4)
    signal.signal(signal.SIGTERM, terminated)
    try:
        STAGE = 1; plan_check(args)
        base = load_source("gpu_colbert_train_v1.py", args.base_sha)
        base.plan_check(args.data_plan, args.data_plan_sha); base.resource_preflight(device)
        core = load_source("gpu_colbert_core.py", args.core_sha)
        preparer = load_source("prepare_colbert_train_v1.py", args.preparer_sha)
        torch.manual_seed(42); torch.cuda.manual_seed_all(42); np.random.seed(42)
        torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
        torch.use_deterministic_algorithms(True); base.deterministic_attention()
        data = load_sections(preparer, args, ("catalog", "fit"), base=base)
        catalog, fit = data["catalog"], data["fit"]
        batches, negatives, validation, split = base.training_schedule(fit["gold_catalog_index"], fit["internal_validation"])
        train = np.flatnonzero(fit["internal_validation"] == 0)
        need(len(train) == TRAIN and len(validation) == VALID and len(batches) == 1800 and split["product_disjoint"])
        epochs = hard_schedules(train, fit["gold_catalog_index"])
        need(all(len(e["batches"]) == EPOCH_STEPS for e in epochs))
        identity = {"version": 1, "trainer_sha256": sha(__file__), "core_sha256": args.core_sha, "preparer_sha256": args.preparer_sha,
            "base_sha256": args.base_sha, "data_plan_sha256": args.data_plan_sha, "plan_sha256": args.plan_sha,
            "prepared_sha256": args.prepared_sha, "order_sha256": ORDER_SHA,
            "attention_backend": "fixed_math_only_SDPA_before_fresh_profile_and_training", "audit_used": False,
            "old_scores_used": False, "selection_biased_dev": True}
        if rank == 0:
            need(not run_dir.exists(), 4); run_dir.mkdir(parents=True)
            base.atomic_json(run_dir / "attempt.json", {**identity, "split": split, "quality_evaluated": False, "dev_opened": False, "test_opened": False})
            cache = tempfile.mkdtemp(prefix="colbert_hard_v2_", dir="/tmp")
        names = [cache]; dist.broadcast_object_list(names, src=0); cache = Path(names[0]); dist.barrier()
        need(cache.parent == Path("/tmp") and cache.name.startswith("colbert_hard_v2_"))
        STAGE = 2; warm_clock = PhaseClock(clock, WARM_CAP); encoder = core.load_encoder(args.model_dir, device)
        warm_state, warm_stats = warm_replay(base, core, encoder, fit, catalog, batches, negatives,
            rank, device, warm_clock, cache, run_dir, identity)
        warm_hash = state_digest(warm_state); need(len(warm_state) == 200)
        STAGE = 3; D, mask, doc_seconds = base.true_catalog(core, encoder, catalog, rank, device, clock)
        rates, measured = fresh_rates(base, core, encoder, fit, train, D, mask, doc_seconds, warm_hash, rank, device, clock)
        measured["warm_index_cache_write_wait_seconds"] = cache_index(base, D, cache / "warm_catalog.npy", rank, device)
        profile_positions = epochs[0]["batches"][:PROFILE_STEPS].reshape(-1); need(len(np.unique(profile_positions)) == PROFILE)
        matrix = np.full((FIT, POOL), -1, np.int32)
        initial_pools = mine(base, core, encoder, fit, profile_positions, D, mask, rank, device, clock)
        insert_pools(matrix, profile_positions, initial_pools); initial_hash = pool_digest(matrix, np.sort(profile_positions))
        del D, mask; torch.cuda.empty_cache()
        STAGE = 4; session = HardSession(base, encoder, rank, device)
        for positions in epochs[0]["batches"][:PROFILE_STEPS]:
            session.step(positions, matrix, epochs[0], fit, catalog, clock)
            if session.attempted in (3, PROFILE_STEPS):
                session.progress(clock)
                if rank == 0:
                    base.atomic_json(run_dir / "train_history.json", {**identity, "phase": "hard", **session.stats(), "epochs": 2,
                        "hard_initial_scale": HARD_SCALE, "history": session.history, "epoch_stats": session.epoch_stats,
                        "completed": False}, replace=True)
        remaining = base.global_min(clock.remaining(), device)
        resource = {**identity, **resource_estimate(session.timing, rates, remaining), "measurement": measured,
            "training_profile_ranks": session.profile, "warm_state_sha256": warm_hash}
        if rank == 0: base.atomic_json(run_dir / "resource.json", resource)
        need(session.timing["steady_applied_updates"] >= 1, 6)
        need(resource["feasible"], 5)
        remaining_positions = np.setdiff1d(train, profile_positions, assume_unique=True)
        need(len(remaining_positions) == TRAIN - PROFILE and not np.intersect1d(remaining_positions, validation).size)
        session.optimizer.zero_grad(set_to_none=True)
        STAGE = 5
        def remaining_mining():
            D0, read_seconds = read_index(base, cache / "warm_catalog.npy", device)
            M0 = base.tensor(catalog["document_mask"], device).bool()
            pools = mine(base, core, encoder, fit, remaining_positions, D0, M0, rank, device, clock)
            del D0, M0; torch.cuda.empty_cache(); return pools, read_seconds
        final_pools, read_seconds = pause_for_warm_mining(encoder, session.wrapper, session.optimizer, session.scaler,
            warm_state, device, remaining_mining)
        insert_pools(matrix, remaining_positions, final_pools)
        need(initial_hash == pool_digest(matrix, np.sort(profile_positions)))
        need(bool((matrix[train] >= 0).all()) and bool((matrix[validation] == -1).all()))
        need(not bool((matrix[train] == fit["gold_catalog_index"][train, None]).any()))
        mining = {**identity, "rounds": 1, "encoder": "warmup", "warm_state_sha256": warm_hash, "pool_size": POOL,
            "profile_queries": PROFILE, "remaining_queries": len(remaining_positions), "total_queries": len(train),
            "own_gold_excluded": True, "internal_validation_mined": False, "dev_mined": False, "test_mined": False,
            "profile_pools_unchanged": True, "pool_sha256": pool_digest(matrix, train), "completed": True,
            "warm_index_cache_read_to_gpu_seconds": read_seconds, "optimizer_scaler_rng_restored": True}
        if rank == 0: base.atomic_json(run_dir / "mining.json", mining)
        STAGE = 6; hard_states = []; previous_applied = previous_skipped = 0
        for epoch_no, epoch in enumerate(epochs):
            begin = PROFILE_STEPS if epoch_no == 0 else 0
            for positions in epoch["batches"][begin:]:
                session.step(positions, matrix, epoch, fit, catalog, clock)
                if session.attempted % 100 == 0:
                    session.progress(clock)
                    if rank == 0:
                        base.atomic_json(run_dir / "train_history.json", {**identity, "phase": "hard", **session.stats(),
                            "epochs": 2, "hard_initial_scale": HARD_SCALE, "history": session.history, "epoch_stats": session.epoch_stats,
                            "completed": False}, replace=True)
                        emit(hard_attempted=session.attempted, applied=session.applied, skipped=session.skipped)
            need(session.attempted == (epoch_no + 1) * EPOCH_STEPS)
            hard_states.append(state_cpu(encoder))
            session.epoch_stats.append({"checkpoint": "hard" + str(epoch_no + 1), "attempted": EPOCH_STEPS,
                "applied": session.applied - previous_applied, "skipped": session.skipped - previous_skipped})
            previous_applied, previous_skipped = session.applied, session.skipped
        hard_stats = session.stats(); need(hard_stats["attempted"] == HARD_STEPS and session.applied > 0 and session.skipped / HARD_STEPS <= .25, 6)
        if rank == 0:
            base.atomic_json(run_dir / "train_history.json", {**identity, "phase": "hard", **hard_stats, "epochs": 2,
                "hard_initial_scale": HARD_SCALE, "history": session.history, "epoch_stats": session.epoch_stats, "completed": True}, replace=True)
        session.close(); del session, matrix, initial_pools, final_pools; torch.cuda.empty_cache()
        STAGE = 7; states = [warm_state, *hard_states]; labels = ["warmup", "hard1", "hard2"]; history = []
        for i, (label, state) in enumerate(zip(labels, states)):
            encoder.load_state_dict(state, strict=True); encoder.requires_grad_(False); encoder.eval()
            if i == 0: D, _ = read_index(base, cache / "warm_catalog.npy", device); mask = base.tensor(catalog["document_mask"], device).bool()
            else: D, mask, _ = base.true_catalog(core, encoder, catalog, rank, device, clock)
            values, _ = rank_rows(base, core, encoder, fit, validation, D, mask, rank, device, clock)
            history.append({"checkpoint": label, **values, "state_sha256": state_digest(state)})
            if i == 1: cache_index(base, D, cache / "hard1_catalog.npy", rank, device)
            if i != 2: del D, mask; torch.cuda.empty_cache()
        chosen = choose_checkpoint(history); label = labels[chosen]
        if chosen != 2:
            del D, mask; torch.cuda.empty_cache(); encoder.load_state_dict(states[chosen], strict=True); encoder.eval()
            D, _ = read_index(base, cache / ("warm_catalog.npy" if chosen == 0 else "hard1_catalog.npy"), device)
            mask = base.tensor(catalog["document_mask"], device).bool()
        train_stats = {"warmup": warm_stats, "hard": hard_stats}
        selection = {**identity, "history": history, "selected_checkpoint": label, "full_catalog_encoded": True,
            "train": train_stats, "criterion": "earliest strict maximum internal FIT product-validation full-catalog Recall@10"}
        if rank == 0: base.atomic_json(run_dir / "selection.json", selection)
        STAGE = 8; dev = load_sections(preparer, args, ("dev",), base=base)["dev"]
        dev_metrics, dev_top200 = rank_rows(base, core, encoder, dev, np.arange(DEV), D, mask, rank, device, clock, keep=200)
        accepted = dev_metrics["recall_at_10"] > BASELINE
        decision = {**identity, "selected_checkpoint": label, "dev": dev_metrics, "accepted": accepted,
            "baseline_recall_at_10": BASELINE, "dev_passes": 1, "test_opened": False,
            "warning": "Repeated originalDEV and incumbent selection make this comparison selection-biased, not unbiased."}
        exports = {}
        if rank == 0:
            base.atomic_json(run_dir / "dev_decision.json", decision); validate_predictions(dev_top200, DEV, 200)
            base.atomic_npy(run_dir / "dev_top200.npy", dev_top200)
            destination = run_dir / "selected_encoder.pt"; need(not destination.exists(), 4)
            torch.save(states[chosen], destination)
            exports = {name: {"size": (run_dir / name).stat().st_size, "sha256": sha(run_dir / name)}
                for name in ("dev_top200.npy", "selected_encoder.pt")}
        if accepted:
            STAGE = 9; test = load_sections(preparer, args, ("test",), base=base)["test"]
            _, top10 = rank_rows(base, core, encoder, test, np.arange(TEST), D, mask, rank, device, clock, metrics=False, keep=10)
            if rank == 0:
                validate_predictions(top10, TEST, 10); base.atomic_npy(run_dir / "test_top10.npy", top10)
                exports["test_top10.npy"] = {"size": (run_dir / "test_top10.npy").stat().st_size, "sha256": sha(run_dir / "test_top10.npy")}
        STAGE = 10; clock.check()
        need(sha(__file__) == identity["trainer_sha256"] and sha(ROOT / "gpu_colbert_core.py") == CORE_SHA
            and sha(ROOT / "prepare_colbert_train_v1.py") == PREPARER_SHA and sha(ROOT / "gpu_colbert_train_v1.py") == BASE_SHA
            and sha(args.data_plan) == DATA_PLAN_SHA and sha(args.plan) == PLAN_SHA)
        if rank == 0:
            need(set(exports) == export_names(accepted))
            base.atomic_json(run_dir / "completion.json", {**identity, "accepted": accepted, "selected_checkpoint": label,
                "dev": dev_metrics, "train": train_stats, "test_opened": accepted, "test_encoded_passes": int(accepted),
                "exports": exports, "quality_complete": True, "csv_created": False, "public_submission": False,
                "elapsed_seconds": clock.elapsed()})
            emit(completed=1, accepted=int(accepted), selected_checkpoint=label, dev_recall_at_10=dev_metrics["recall_at_10"])
        dist.barrier()
    except BaseException as error:
        code = getattr(error, "code", 1); code = code if type(code) is int and 0 < code < 256 else 1
        if rank == 0 and run_dir.is_dir() and not (run_dir / "completion.json").exists():
            name = "interrupted.json" if code == 4 or isinstance(error, KeyboardInterrupt) else "refusal.json"
            if not (run_dir / name).exists():
                raw = {**identity, "error_code": code, "error_type": type(error).__name__, "stage": STAGE, "elapsed_seconds": clock.elapsed(),
                    "frames": [{"file": Path(f.filename).name, "line": f.lineno, "function": f.name} for f in traceback.extract_tb(error.__traceback__)]}
                path = run_dir / name
                with path.open("x", encoding="utf8") as f: json.dump(raw, f, indent=2, sort_keys=True); f.write("\n")
        raise
    finally:
        if dist.is_initialized(): dist.destroy_process_group()
        if rank == 0 and cache is not None and cache.is_dir() and cache.parent == Path("/tmp") and cache.name.startswith("colbert_hard_v2_"):
            shutil.rmtree(cache)


class Parser(argparse.ArgumentParser):
    def error(self, message): raise Error(2)


def parser():
    p = Parser(description=__doc__); sub = p.add_subparsers(dest="command", required=True, parser_class=Parser); r = sub.add_parser("run")
    for flag in ("--input-dir", "--prepared-sha", "--model-dir", "--run-dir", "--core-sha", "--preparer-sha", "--base-sha",
            "--data-plan", "--data-plan-sha", "--plan", "--plan-sha"):
        r.add_argument(flag, required=True)
    r.add_argument("--max-seconds", type=float, required=True); sub.add_parser("self-test"); return p


def self_test():
    import ast
    import torch
    from unittest import mock
    torch.set_num_threads(1); torch.manual_seed(42); checks = 0
    base = load_source("gpu_colbert_train_v1.py", BASE_SHA); base_result = base.self_test()
    def check(value):
        nonlocal checks
        need(value); checks += 1
    def fails(call):
        nonlocal checks
        try: call()
        except Exception: checks += 1
        else: raise AssertionError("missing synthetic refusal")
    gold = np.arange(40, dtype=np.int32); train = np.arange(32, dtype=np.int64)
    schedules = hard_schedules(train, gold, 100)
    for epoch, spec in enumerate(schedules):
        check(np.array_equal(spec["batches"].reshape(-1), np.random.default_rng(44 + epoch).permutation(train)))
        rng = np.random.default_rng(46 + epoch)
        check(np.array_equal(spec["offsets"][train], np.asarray([rng.choice(64, 4, replace=False) for _ in train])))
        check(bool((spec["randoms"] != gold).all()) and bool((spec["offsets"][32:] == -1).all()))
    check(not np.array_equal(schedules[0]["batches"], schedules[1]["batches"]))
    check(base.lr_multiplier(0, 7200) == 1 / 720 and base.lr_multiplier(719, 7200) == 1.)
    check(base.lr_multiplier(3599, 7200) > base.lr_multiplier(3600, 7200) > base.lr_multiplier(7199, 7200) == 0.)
    ranked = np.tile(np.arange(65), (2, 1)); pools = exclude_own(ranked, np.array([0, 99]))
    check(np.array_equal(pools[0], np.arange(1, 65)) and np.array_equal(pools[1], np.arange(64)))
    fails(lambda: exclude_own(np.zeros((1, 65), np.int32), np.array([0])))
    matrix = np.full((40, 64), -1, np.int32); first = schedules[0]["batches"][:6].reshape(-1)
    initial = np.tile(np.arange(64), (24, 1)).astype(np.int32); insert_pools(matrix, first, initial)
    before = pool_digest(matrix, np.sort(first)); rest = np.setdiff1d(train, first)
    insert_pools(matrix, rest, np.tile(np.arange(64), (len(rest), 1)).astype(np.int32))
    check(before == pool_digest(matrix, np.sort(first)) and (matrix[32:] == -1).all() and len(rest) == 8)
    fails(lambda: insert_pools(matrix, first, initial))
    candidates = hard_candidates(gold, np.array([0, 1]), matrix, schedules[0]["offsets"], schedules[0]["randoms"])
    check(len(candidates) <= 12 and 0 in candidates and 1 in candidates)
    # Own-gold is excluded from mining only; another query's positive remains a
    # valid candidate and receives a positive mask from pinnedbase listwise_loss.
    logits = torch.tensor([[1., .1, 1.], [.1, 1., .1]], requires_grad=True)
    value = base.listwise_loss(logits, torch.tensor([0, 1]), torch.tensor([0, 1, 0])); value.backward()
    check(torch.isfinite(value) and logits.grad is not None)
    timing = timing_fields([2.343132706, .455965558, .355091196, .4, .6, .5], 2, 1, 5, 1)
    wr = warm_resource(timing, 3600)
    check(wr["feasible"] and abs(wr["projected_remaining_seconds"] - (1.5 * 1794 * .6 + 120)) < 1e-9)
    check(wr["cold_startup_step_seconds"][0] > max(wr["steady_step_seconds"]) and wr["profiling_attempts"] == 6)
    check(wr["steady_applied_updates"] == 3 and wr["steady_skipped_updates"] == 0)
    check(not warm_resource(timing, 1)["feasible"])
    fails(lambda: timing_fields([1., 2.], 1, 1, 1, 1))
    # Extract ACTUAL43f optimizer/forward/backward statements by AST, without
    # calling base.run/train_epoch or mutating its helpers. Compare six fixed
    # tiny CPU batches, real AdamW/GradScaler state and dropout RNG decisions.
    import contextlib
    source_tree = ast.parse((ROOT / "gpu_colbert_train_v1.py").read_text(encoding="utf8"))
    reference_train = next(n for n in source_tree.body if isinstance(n, ast.FunctionDef) and n.name == "train_epoch")
    loop = next(n for n in reference_train.body if isinstance(n, ast.For))
    start = next(i for i, n in enumerate(loop.body) if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
        and isinstance(n.value.func, ast.Attribute) and isinstance(n.value.func.value, ast.Name)
        and n.value.func.value.id == "optimizer" and n.value.func.attr == "zero_grad")
    stop = next(i for i, n in enumerate(loop.body[start:], start) if isinstance(n, ast.AugAssign)
        and isinstance(n.target, ast.Name) and n.target.id == "attempted")
    reference_code = compile(ast.Module(body=loop.body[start:stop], type_ignores=[]), "pinned_base43f_synthetic_step", "exec")
    class TinyEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.embedding = torch.nn.Embedding(40, 6); self.linear = torch.nn.Linear(6, 6)
            self.dropout = torch.nn.Dropout(.1); self.bert = torch.nn.Module(); self.bert.pooler = torch.nn.Linear(6, 6); self.force_nan = False
        def forward(self, ids, attention):
            v = torch.nn.functional.normalize(self.linear(self.dropout(self.embedding(ids) + attention[..., None] * .03)).float(), dim=-1)
            return v * float("nan") if self.force_nan else v
    model_a = TinyEncoder(); model_b = copy.deepcopy(model_a)
    params_a, params_b = base.enable_training(model_a), base.enable_training(model_b)
    pair_a, pair_b = base.pair_module(model_a), base.pair_module(model_b)
    opt_a = torch.optim.AdamW(params_a, lr=base.LR, betas=(.9, .999), eps=1e-8, weight_decay=base.WEIGHT_DECAY)
    opt_b = torch.optim.AdamW(params_b, lr=base.LR, betas=(.9, .999), eps=1e-8, weight_decay=base.WEIGHT_DECAY)
    scale_a, scale_b = torch.amp.GradScaler("cpu"), torch.amp.GradScaler("cpu")
    qi = torch.arange(48).reshape(4, 3, 4) % 35 + 1; qa = torch.ones_like(qi); qa[:, :, -1] = 0
    di = torch.arange(56).reshape(8, 7) % 35 + 1; da = torch.ones_like(di); da[:, -1] = 0
    valid = torch.ones(4, 3, dtype=torch.bool); valid[0, 1] = False; mask = da.bool()
    qgold, cids = torch.arange(4), torch.arange(8)
    def equal_tree(a, b):
        if isinstance(a, torch.Tensor): return isinstance(b, torch.Tensor) and torch.equal(a, b)
        if isinstance(a, dict): return a.keys() == b.keys() and all(equal_tree(a[k], b[k]) for k in a)
        if isinstance(a, (tuple, list)): return len(a) == len(b) and all(equal_tree(x, y) for x, y in zip(a, b))
        return a == b
    applied_flags = []
    for step in range(6):
        model_a.force_nan = model_b.force_nan = step == 5
        ns = {"optimizer": opt_a, "LR": base.LR, "lr_multiplier": base.lr_multiplier, "step": step, "batches": range(1800),
            "sync": base.sync, "device": torch.device("cpu"), "time": time, "torch": torch, "wrapped": pair_a,
            "qi": qi, "qa": qa, "valid": valid, "di": di, "da": da, "mask": mask, "qgold": qgold, "cids": cids,
            "differentiable_scores": base.differentiable_scores, "listwise_loss": base.listwise_loss,
            "scaled_optimizer_step": base.scaled_optimizer_step, "parameters": params_a, "scaler": scale_a,
            "global_min": lambda v, device: v, "applied": 0, "skipped": 0, "total_loss": 0., "loss_count": 0}
        torch.manual_seed(900 + step)
        with mock.patch("torch.autocast", lambda *a, **k: contextlib.nullcontext()): exec(reference_code, ns)
        rng_after_reference = torch.get_rng_state().clone(); torch.manual_seed(900 + step)
        with mock.patch("torch.autocast", lambda *a, **k: contextlib.nullcontext()):
            update, _, _ = warm_step_arithmetic(base, pair_b, params_b, opt_b, scale_b,
                qi, qa, valid, di, da, mask, qgold, cids, step, torch.device("cpu"), lambda v: v)
        applied_flags.append(update)
        check(update == bool(ns["applied"]) and torch.equal(torch.get_rng_state(), rng_after_reference))
        check(equal_tree(model_a.state_dict(), model_b.state_dict()))
        check(equal_tree(opt_a.state_dict(), opt_b.state_dict()) and scale_a.state_dict() == scale_b.state_dict())
    check(applied_flags == [True] * 5 + [False])
    # Exercise actual warm_replay control/publish/finally with fabricated tiny
    # arrays, CPU optimizer, mocked DDP/collectives/autocast/CUDA statistics.
    # Abort BEFORE100 logging: first at scheduled3, then at the real6-step gate.
    fake_base = SimpleNamespace(**{name: getattr(base, name) for name in ("enable_training", "pair_module", "LR", "WEIGHT_DECAY",
        "lr_multiplier", "sync", "tensor", "differentiable_scores", "listwise_loss", "scaled_optimizer_step", "atomic_json")})
    fake_base.global_min = lambda v, device: v
    fake_base.gather_objects = lambda row: [{**row, "rank": 0}, {**row, "rank": 1}]
    fit_mock = {"input_ids": np.arange(96, dtype=np.int32).reshape(8, 3, 4) % 35 + 1,
        "attention_mask": np.ones((8, 3, 4), np.uint8), "view_valid": np.ones((8, 3), np.uint8),
        "gold_catalog_index": np.arange(8, dtype=np.int32)}
    catalog_mock = {"input_ids": np.arange(112, dtype=np.int32).reshape(16, 7) % 35 + 1,
        "attention_mask": np.ones((16, 7), np.uint8), "document_mask": np.ones((16, 7), np.uint8)}
    warm_batches = np.tile(np.arange(8), (1800, 1)); warm_negatives = np.arange(8, 16)
    class DiagnosticClock:
        def __init__(self, fail_after): self.calls = 0; self.fail_after = fail_after
        def check(self):
            self.calls += 1
            if self.fail_after is not None and self.calls > self.fail_after: raise Error(4)
        def elapsed(self): return float(self.calls)
        def remaining(self): return .001
    real_scaler = torch.amp.GradScaler
    with tempfile.TemporaryDirectory(prefix="colbert_hard2_diagnostic_synthetic_") as temp:
        for actual_steps in (3, 6):
            output = Path(temp) / str(actual_steps); output.mkdir()
            with mock.patch("torch.nn.parallel.DistributedDataParallel", lambda module, **kw: module), \
                    mock.patch("torch.distributed.all_reduce", lambda value, **kw: value.mul_(2)), \
                    mock.patch("torch.amp.GradScaler", lambda *a, **kw: real_scaler("cpu", **kw)), \
                    mock.patch("torch.autocast", lambda *a, **kw: contextlib.nullcontext()), \
                    mock.patch("torch.cuda.max_memory_allocated", lambda *a: 0), \
                    mock.patch("torch.cuda.max_memory_reserved", lambda *a: 0), \
                    mock.patch("torch.cuda.empty_cache", lambda: None):
                fails(lambda: warm_replay(fake_base, None, TinyEncoder(), fit_mock, catalog_mock, warm_batches,
                    warm_negatives, 0, torch.device("cpu"), DiagnosticClock(3 if actual_steps == 3 else None),
                    Path(temp), output, {"version": 1}))
            receipt = json.loads((output / "warmup_history.json").read_bytes())
            check(receipt["attempted"] == actual_steps and receipt["applied"] + receipt["skipped"] == actual_steps
                and receipt["completed"] is False and receipt["base_source_unchanged"] is True)
            check([x["attempted"] for x in receipt["history"]] == ([3] if actual_steps == 3 else [3, 6]))
            if actual_steps == 6:
                check(receipt["resource"]["profiling_attempts"] == 6 and receipt["resource"]["remaining_warmup_attempts"] == 1794
                    and receipt["resource"]["feasible"] is False and receipt["steady_applied_updates"] >= 1)
    rates = {"documents": 500., "reviews": 1000., "queries": 5.}
    resource = resource_estimate(timing, rates, 28000)
    expected = 1.5 * (7194 * .6 + 14376 / 5 + 41034 * 5 / 1000 + 26658 / 5 + 3 * 50000 / 500) + 1800
    check(resource["feasible"] and abs(resource["projected_remaining_seconds"] - expected) < 1e-9)
    check(not resource_estimate(timing, rates, 10)["feasible"])
    bad_timing = copy.deepcopy(timing); bad_timing["steady_step_seconds"] = [1., 2.]
    fails(lambda: resource_estimate(bad_timing, rates, 28000))
    # Real optimizer/scaler state, exact weights and Torch RNG survive a mocked
    # warm-mining action that deliberately changes weights/mode and consumes RNG.
    model = torch.nn.Linear(2, 2); wrapper = torch.nn.Sequential(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.01); scaler = torch.amp.GradScaler("cpu", init_scale=4096.)
    optimizer.zero_grad(); loss = model(torch.ones(1, 2)).square().sum()
    scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
    snapshot = state_cpu(model); digest = state_digest(snapshot); rng = torch.get_rng_state().clone()
    warm = {k: v + 1 for k, v in snapshot.items()}; signature = optimizer_signature(optimizer, scaler)
    def action():
        check(not model.training and state_digest(state_cpu(model)) == state_digest(warm)); torch.rand(17); return 9
    check(pause_for_warm_mining(model, wrapper, optimizer, scaler, warm, torch.device("cpu"), action) == 9)
    check(model.training and state_digest(state_cpu(model)) == digest and torch.equal(torch.get_rng_state(), rng))
    check(optimizer_signature(optimizer, scaler) == signature)
    def fail_action(): torch.rand(3); raise Error(5)
    fails(lambda: pause_for_warm_mining(model, wrapper, optimizer, scaler, warm, torch.device("cpu"), fail_action))
    check(state_digest(state_cpu(model)) == digest and torch.equal(torch.get_rng_state(), rng) and optimizer_signature(optimizer, scaler) == signature)
    history = [{"checkpoint": k, "recall_at_10": .5} for k in ("warmup", "hard1", "hard2")]
    check(choose_checkpoint(history) == 0); history[1]["recall_at_10"] = .6; check(choose_checkpoint(history) == 1)
    corrupt_history = copy.deepcopy(history); corrupt_history[2]["recall_at_10"] = float("nan")
    fails(lambda: choose_checkpoint(corrupt_history))
    check(export_names(False) == {"selected_encoder.pt", "dev_top200.npy"})
    check(export_names(True) == {"selected_encoder.pt", "dev_top200.npy", "test_top10.npy"})
    good = np.tile(np.arange(200, dtype=np.int32), (2, 1)); validate_predictions(good, 2, 200); checks += 1
    bad = good.copy(); bad[0, 1] = bad[0, 0]; fails(lambda: validate_predictions(bad, 2, 200))
    args = parser().parse_args(["run", "--input-dir", "P", "--prepared-sha", PREPARED_SHA, "--model-dir", "M", "--run-dir", "R",
        "--core-sha", CORE_SHA, "--preparer-sha", PREPARER_SHA, "--base-sha", BASE_SHA, "--data-plan", "D", "--data-plan-sha", DATA_PLAN_SHA,
        "--plan", "H", "--plan-sha", PLAN_SHA, "--max-seconds", "28200"])
    da = data_arguments(args); check(da.plan_sha == DATA_PLAN_SHA and args.plan_sha == PLAN_SHA and da.plan == "D")
    seen = []
    def fake_loader(preparer, mapped, sections): seen.append((mapped.plan_sha, mapped.plan, sections)); return {"synthetic": True}
    check(load_sections(None, args, ("catalog", "fit"), base=SimpleNamespace(load_sections=fake_loader)) == {"synthetic": True})
    check(seen == [(DATA_PLAN_SHA, "D", ("catalog", "fit"))] and args.plan_sha == PLAN_SHA)
    fails(lambda: parser().parse_args(["run", "--input-dir", "P"]))
    tree = ast.parse(Path(__file__).read_text(encoding="utf8"))
    imported = {n.names[0].name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import)} | {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    check(not imported & {"requests", "kaggle", "huggingface_hub", "subprocess", "socket"})
    check(not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name)
        and n.func.value.id == "base" and n.func.attr == "run" for n in ast.walk(tree)))
    check(sha(ROOT / "gpu_colbert_train_v1.py") == BASE_SHA and sha(ROOT / "gpu_colbert_core.py") == CORE_SHA)
    return {"self_test_passed": 1, "checks": checks, "base_checks": base_result["checks"], "data_used": 0, "network_used": 0, "gpu_used": 0}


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
