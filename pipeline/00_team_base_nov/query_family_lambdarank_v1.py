"""CPU query-conditioned gate over three TRUE-OOF312 feature families only.

train --frame-dir F --frame-sha H --summaries-dir S --summaries-sha H
 --plan P --plan-sha H --run-dir NEW [--max-seconds 3600]
evaluate --help: one fixed P* tree-slot replacement, no grid/TEST/CSV.
self-test: tiny fabricated arrays/source fixtures only; never opens real assets.

Family scorers:231/57/24 ->32 ReLU ->1. Query gate:full400 mean/std104
->32 ReLU ->3 softmax. Candidate-permutation equivariant; no ids/positions.
Six fixed epochs, B32 groups of the old64 sampler, CPU2, terminal only.
Objective-only LambdaRank NDCG@10 with expected swaps within tied-score blocks.
"""
from __future__ import annotations
import argparse
import copy
import gc
import hashlib
import importlib.util
import io
import json
import math
import mmap
import os
from pathlib import Path
import random
import sys
import tempfile
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
PREPARER = ("prepare_query_family_summaries_v1.py", "3ff251c9c9a2408fecb14380bc7757bc5a7c1577ceedc3107e0fe8a17eba8957")
RECEIVER_SHA = "d62a9f0e27746f772f1c5d172527135968b1cc1eda552bfd20d1d31df41701c3"
FRAME_PLAN_SHA = "cb0519eb68a9be9f85bdceb69df3ab57e3a9e18766e49dce17e97a6ba691e6b2"
ACCEPTANCE_SHA = "1888aed861b848a074202c42ef42cd5c09686776bc9c0981bb4b7df52b620609"
PARENT = ("append_frozen_view_head_v1.py", "afc00db7778d59908f58483e6d49163b0cfc6a9cc4ca458ed08bc95964deafc2")
INCUMBENT_RESULT_SHA = "46682f2dee4ce33449d0a91009f609594e9951a7eb4e852f9fcf01d3dc468119"
SELECTION_DECLARATION_SHA = "ad894e5c0aaab9fb026b0789b6ccaafc7407fcd2a74c4f3a2f53e2b9b9e16572"
CONFIG = {"version": 1, "kind": "query_family_lambdarank_v1", "seed": 42, "threads": 2,
    "base_width": 104, "width": 312, "summary_width": 208,
    "families": [[0, 77], [77, 96], [96, 104]], "family_hidden": 32, "gate_hidden": 32,
    "dropout": 0.0, "epochs": 6, "batch": 32, "lr": 0.001, "weight_decay": 0.01, "clip": 1.0,
    "optimizer": "AdamW", "scheduler": "none", "loss": "lambdarank_ndcg10_expected_tie_swap_logistic",
    "ndcg_k": 10, "gains": "binary_positive", "loss_sigma": 1.0,
    "rank_weights_detached": True, "tie_policy": "uniform_distinct_positions_expected_absolute_swap",
    "group_normalization": "positive_negative_pair_count_including_zero_weight_swaps_then_mean_groups",
    "objective_parent_source_sha256": "8726804fecdbfa2162bd3636b6f5e5d4d68c9995182ccff748b14ccf2b923183",
    "incumbent_hits": 1501, "closed_comparison_used": False,
    "train_groups": 15708, "excluded_groups": 292, "train_candidates": 64, "dev_candidates": 400,
    "normalization": "signlog_fit_only_global_clip8", "norm_sample_groups": 128, "std_floor": 0.03,
    "profile_steps": 3, "forecast_factor": 1.5, "reserve_seconds": 300, "max_seconds": 3600,
    "rss_cap_bytes": 4 * 1024**3, "terminal_only": True, "dev_checkpoint_selection": False,
    "test_used": False, "new_audit_access": False, "summary_context": 400,
    "permutation_equivariant": True, "index_features": False,
    "parent_hits": 1500, "tree_weight": 1.0, "offset": 30, "fusion_configurations": 1}


class Error(Exception):
    def __init__(self, code=7): self.code = code
def need(v, code=7):
    if not v: raise Error(code)
def canonical(v): return json.dumps(v, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
def digest(v): return hashlib.sha256(v).hexdigest()
def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(4 << 20), b""): h.update(b)
    return h.hexdigest()
def record(p): return {"size": Path(p).stat().st_size, "sha256": sha(p)}
def read(p): return json.loads(Path(p).read_bytes())
def verify(p, h):
    p = Path(p); need(p.is_file() and not any(q.is_symlink() for q in (p, *p.parents)), 3)
    need(sha(p) == h); return record(p)
def subset(obj, expected):
    need(type(obj) is dict)
    for k, v in expected.items():
        need(k in obj and type(obj[k]) is type(v) and canonical(obj[k]) == canonical(v))
def atomic_json(p, obj):
    p = Path(p); need(not p.exists(), 4)
    with tempfile.TemporaryDirectory(prefix=".gate_seal_", dir=p.parent) as d:
        q = Path(d) / "json"
        with q.open("xb") as f: f.write(canonical(obj) + b"\n"); f.flush(); os.fsync(f.fileno())
        os.link(q, p)
def save_torch(p, value):
    p = Path(p); need(not p.exists(), 4)
    with tempfile.TemporaryDirectory(prefix=".gate_model_", dir=p.parent) as d:
        q = Path(d) / "pt"
        with q.open("xb") as f: torch.save(value, f); f.flush(); os.fsync(f.fileno())
        os.link(q, p)
def load_source(pair, alias):
    p = ROOT / pair[0]; verify(p, pair[1])
    sp = importlib.util.spec_from_file_location(alias, p); m = importlib.util.module_from_spec(sp)
    sys.modules[alias] = m; sp.loader.exec_module(m); verify(p, pair[1]); return m
def seed(seed=42): random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
def param_hash(model): return digest(b"".join(v.detach().cpu().contiguous().numpy().tobytes() for v in model.state_dict().values()))


class Clock:
    def __init__(self, cap): need(0 < cap <= CONFIG["max_seconds"], 2); self.start = time.monotonic(); self.cap = cap; self.last = 0
    def remaining(self): return self.cap - (time.monotonic() - self.start)
    def check(self): need(self.remaining() > 0, 4)
    def beat(self, **v):
        self.check(); elapsed = time.monotonic() - self.start
        if elapsed - self.last >= 30 or v.get("complete"):
            need(all(type(x) in (int, float, bool) and math.isfinite(x) for x in v.values()), 6)
            print(json.dumps({"elapsed_seconds": elapsed, **v}, sort_keys=True), flush=True); self.last = elapsed


def resources(production=True, require_linux=True):
    if not production: return 0
    import psutil
    if require_linux: need(sys.platform.startswith("linux") and hasattr(mmap.mmap, "madvise") and hasattr(mmap, "MADV_DONTNEED"), 9)
    rss = psutil.Process().memory_info().rss
    need(rss <= CONFIG["rss_cap_bytes"] and psutil.virtual_memory().available >= 512 * 1024**2, 9)
    return rss
def evict(*arrays):
    for a in arrays:
        m = getattr(a, "_mmap", None)
        if m is not None and hasattr(m, "madvise"): m.madvise(mmap.MADV_DONTNEED)
def close(*arrays):
    for a in arrays:
        m = getattr(a, "_mmap", None)
        if m is not None: m.close()


def family_columns(base=104, families=((0, 77), (77, 96), (96, 104))):
    return [np.concatenate([np.arange(lo + k * base, hi + k * base) for k in range(3)]) for lo, hi in families]


class FamilyGate(nn.Module):
    def __init__(self, base=104, families=((0, 77), (77, 96), (96, 104)), hidden=32):
        super().__init__(); cols = family_columns(base, families)
        for i, v in enumerate(cols): self.register_buffer("cols" + str(i), torch.tensor(v, dtype=torch.long))
        self.scorers = nn.ModuleList([nn.Sequential(nn.Linear(len(c), hidden), nn.ReLU(), nn.Linear(hidden, 1)) for c in cols])
        self.gate = nn.Sequential(nn.Linear(2 * base, hidden), nn.ReLU(), nn.Linear(hidden, len(cols)))
    def forward(self, x, summary, return_weights=False):
        need(x.ndim == 3 and summary.shape[0] == x.shape[0], 3)
        weights = self.gate(summary).softmax(-1)
        family = torch.stack([m(x.index_select(-1, getattr(self, "cols" + str(i)))).squeeze(-1) for i, m in enumerate(self.scorers)], -1)
        scores = (family * weights[:, None, :]).sum(-1)
        return (scores, weights) if return_weights else scores


def ndcg_swap_weights(scores, positive, k=10):
    """Detached expected absolute NDCG swaps, invariant within exact score ties.

    Distinct tied blocks use abs(mean discount A - mean discount B).
    Within one block: average |D_i-D_j| over DISTINCT ordered positions.
    No gold/index tie-break. Stable ranks only delimit equal-score blocks.
    """
    need(scores.ndim == 2 and scores.shape == positive.shape and positive.dtype == torch.bool and bool(positive.any(1).all()), 7)
    need(bool(torch.isfinite(scores).all()), 6)
    with torch.no_grad():
        batch, count = scores.shape
        order = scores.detach().argsort(dim=1, descending=True, stable=True)
        ranked = scores.detach().gather(1, order)
        position = torch.arange(count, device=scores.device)
        discount = torch.where(position < k, 1 / torch.log2(position.to(scores.dtype) + 2), torch.zeros(count, dtype=scores.dtype, device=scores.device))
        means = discount[None].expand(batch, -1).clone()
        block_ids = position[None].expand(batch, -1).clone()
        same_delta = torch.zeros_like(means)
        for row in range(batch):
            if count < 2 or not bool((ranked[row, 1:] == ranked[row, :-1]).any()): continue
            starts = [0] + (torch.nonzero(ranked[row, 1:] != ranked[row, :-1]).flatten() + 1).tolist() + [count]
            for lo, hi in zip(starts[:-1], starts[1:]):
                length = hi - lo
                if length == 1: continue
                d = discount[lo:hi]
                means[row, lo:hi] = d.mean(); block_ids[row, lo:hi] = lo
                coefficient = (length - 1 - 2 * torch.arange(length, device=scores.device)).to(scores.dtype)
                same_delta[row, lo:hi] = 2 * (coefficient * d).sum() / (length * (length - 1))
        inverse = order.argsort(dim=1)
        means = means.gather(1, inverse); block_ids = block_ids.gather(1, inverse); same_delta = same_delta.gather(1, inverse)
        delta = (means[:, :, None] - means[:, None, :]).abs()
        delta = torch.where(block_ids[:, :, None] == block_ids[:, None, :], same_delta[:, :, None].expand_as(delta), delta)
        delta.diagonal(dim1=1, dim2=2).zero_()
        ideal = (discount[None] * (position[None] < positive.sum(1, keepdim=True))).sum(1)
        weights = delta / ideal[:, None, None]
        weights *= (positive[:, :, None] & ~positive[:, None, :])
        need(bool(torch.isfinite(weights).all()) and bool((weights >= 0).all()), 6)
        return weights


def group_loss(scores, positive):
    weights = ndcg_swap_weights(scores, positive, CONFIG["ndcg_k"])
    pair_loss = F.softplus(scores[:, None, :] - scores[:, :, None])
    total = positive.sum(1) * (~positive).sum(1)
    divisor = total.clamp_min(1).to(scores.dtype)
    # Fixed positive-negative pair-count normalization RETAINS IDCG query scale.
    # Zero-discount swaps count in the denominator; all-positive rows give zero.
    loss = ((pair_loss * weights).sum((1, 2)) / divisor).mean()
    need(bool(torch.isfinite(loss)), 6); return loss


def signlog(x): return np.sign(x) * np.log1p(np.abs(x))
def normalization(x, summaries, sample_groups=128):
    n = min(len(x), sample_groups); need(n > 0)
    z = signlog(np.array(x[:n, :, :312], np.float32)); q = signlog(np.asarray(summaries[:n], np.float32))
    need(bool(np.isfinite(z).all()) and bool(np.isfinite(q).all()), 6)
    return {"x_mean": z.mean((0, 1)), "x_std": np.maximum(z.std((0, 1)), .03),
        "q_mean": q.mean(0), "q_std": np.maximum(q.std(0), .03)}
def transform(x, summary, norm):
    a = np.clip((signlog(x) - norm["x_mean"]) / norm["x_std"], -8, 8).astype(np.float32)
    b = np.clip((signlog(summary) - norm["q_mean"]) / norm["q_std"], -8, 8).astype(np.float32)
    need(bool(np.isfinite(a).all()) and bool(np.isfinite(b).all()), 6)
    return torch.from_numpy(a), torch.from_numpy(b)


def step(model, opt, x, q, mask, norm):
    model.train(); opt.zero_grad(set_to_none=True)
    xx, qq = transform(x, q, norm); loss = group_loss(model(xx, qq), torch.from_numpy(mask))
    loss.backward(); grad = torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG["clip"])
    need(bool(torch.isfinite(grad)) and math.isfinite(loss.item()), 6); opt.step()
    return float(loss.detach())


def check_plan(plan, frame_sha, summaries_sha):
    subset(plan, {"version": 1, "kind": "query_family_lambdarank_plan_v1", "signed_by": "PM",
        "source_sha256": sha(__file__), "summary_source_sha256": PREPARER[1], "protocol": CONFIG,
        "frame_sha256": frame_sha, "summaries_sha256": summaries_sha, "test_used": False, "new_audit_access": False,
        "dev_selection": False, "public_score_used_to_tune": False})
    subset(plan.get("fusion"), {"parent_adapter_sha256": PARENT[1],
        "parent_large_result_sha256": "5dee340f3b69507ef52932c9be95155eb834e7c6a40c517ea95211c7deb12ba0",
        "global_selection_sha256": "bfe834abe31499fdc33ca8b53cf2532cbe2c55d08f797d80460e6153571d0150",
        "recipe_sha256": "724eadcb46fa99fa2767a29fff5fa5199ac8c4cddd01001bccada7ad974b6009",
        "original_ltr_slot": "tree", "replacement_weight": 1.0, "offset": 30,
        "parent_hits": 1500, "incumbent_hits": 1501, "incumbent_result_sha256": INCUMBENT_RESULT_SHA,
        "selection_declaration_sha256": SELECTION_DECLARATION_SHA, "closed_comparison_used": False,
        "configurations": 1, "strict_gain_only": True})


def bind_metadata(m, sm, prep, s):
    subset(m, {"version": 1, "kind": "ltr_augment_frame_v1", "complete": True,
        "source_sha256": RECEIVER_SHA, "stream_source_sha256": prep.STREAM[1], "plan_sha256": FRAME_PLAN_SHA,
        "legacy_width": 312, "new_width": 42, "dtype": "<f4", "dev_used_in_training": False,
        "internal_validation_used": False, "test_used": False, "new_audit_access": False})
    a, accept = m["audit"], m["acceptance"]
    need(digest(canonical(a) + b"\n") == m["audit_sha256"])
    s.check_acceptance(accept, a, m["audit_sha256"])
    need(digest(canonical(accept)) == m["acceptance_fingerprint"])
    need(accept["original_ltr_slot"] == "tree" and accept["new_ltr_weight"] == 1)
    need(a["source_sha256"] == prep.STREAM[1] and a["legacy_fingerprint"] == s.FP)
    need(a["archive"] == {"sha256": s.PRODUCTION.archive_sha, "size": s.PRODUCTION.archive_size})
    need({k: v["sha256"] for k, v in a["members"].items()} == s.PRODUCTION.member_hashes())
    subset(sm, {"version": 1, "kind": "query_family_full400_summaries_v1", "complete": True,
        "source_sha256": PREPARER[1], "stream_source_sha256": prep.STREAM[1], "ltr_source_sha256": prep.LTR[1],
        "layout": prep.LAYOUT, "archive": a["archive"], "members": a["members"], "legacy_fingerprint": s.FP,
        "audit_sha256": m["audit_sha256"], "acceptance_fingerprint": m["acceptance_fingerprint"],
        "audit_metadata": a["metadata"], "alignment": a["alignment"], "legacy_slice_sha256": m["legacy_slice_sha256"],
        "shapes": {"fit": [15708, 208], "dev": [2000, 208]}, "training_performed": False,
        "gold_used_in_summary": False, "full_context_before_sampling": True, "dev_quality_computed": False,
        "test_used": False, "new_audit_access": False, "historical_negative_blocking_acknowledged": True})
    need(sm["acceptance_sha256"] == ACCEPTANCE_SHA)  # raw PM JSON is pretty-printed, not canonical encoding.
    need(m["shape"] == {"train": [15708 * 64, 354], "dev": [2000 * 400, 354]})
    return a


def load_inputs(frame_dir, frame_sha, summary_dir, summary_sha, clock, *, production=True):
    prep = load_source(PREPARER, "query_gate_summary_source"); s = prep.load_stream()
    root, sd = Path(frame_dir), Path(summary_dir)
    verify(root / "frame_manifest.json", frame_sha); m = read(root / "frame_manifest.json")
    verify(sd / "summary_manifest.json", summary_sha); sm = read(sd / "summary_manifest.json")
    a = bind_metadata(m, sm, prep, s)
    records = {}; paths = {}
    def add(key, p, rec):
        clock.check(); need(verify(p, rec["sha256"]) == rec); paths[key] = p; records[key] = rec; clock.check()
    need(set(m["files"]) == {"train_features.npy", "dev_features.npy", "audit_metadata.npz"})
    for name, rec in m["files"].items(): add("frame/" + name, root / name, rec)
    need(m["files"]["audit_metadata.npz"] == a["metadata"])
    need(set(sm["files"]) == {"fit_summaries.npy", "dev_summaries.npy"})
    for name, rec in sm["files"].items(): add("summary/" + name, sd / name, rec)
    for key, shape in (("frame/train_features.npy", (15708 * 64, 354)), ("frame/dev_features.npy", (2000 * 400, 354)),
                       ("summary/fit_summaries.npy", (15708, 208)), ("summary/dev_summaries.npy", (2000, 208))):
        with paths[key].open("rb") as f:
            r = s.HashReader(f); info = s.npy_header(r, shape, "<f4")
            need(records[key]["size"] == info["header_bytes"] + math.prod(shape) * 4)
    paths["frame/manifest"], records["frame/manifest"] = root / "frame_manifest.json", record(root / "frame_manifest.json")
    paths["summary/manifest"], records["summary/manifest"] = sd / "summary_manifest.json", record(sd / "summary_manifest.json")
    # Only FIT labels/pools selected; no DEV label or feature mmap until terminal is frozen.
    with np.load(root / "audit_metadata.npz", allow_pickle=False) as z:
        meta = {k: z[k].copy() for k in ("fit_pool", "fit_gold", "fit_rows", "fit_positions")}
    rr, pp = s.select_positions(meta["fit_pool"], meta["fit_gold"], s.PRODUCTION)
    need(np.array_equal(rr, meta["fit_rows"]) and np.array_equal(pp, meta["fit_positions"]))
    need(digest(rr.tobytes()) == sm["fit_rows_sha256"] and digest(pp.tobytes()) == sm["fit_positions_sha256"])
    chosen = np.take_along_axis(meta["fit_pool"][rr], pp, axis=1)
    mask = chosen == meta["fit_gold"][rr, None]
    need(mask.shape == (15708, 64) and bool((mask.sum(1) == 1).all()))
    tx = np.load(root / "train_features.npy", mmap_mode="r", allow_pickle=False)
    need(tx.dtype == np.float32 and tx.shape == (15708 * 64, 354))
    fs = np.load(sd / "fit_summaries.npy", mmap_mode="r", allow_pickle=False)
    need(fs.dtype == np.float32 and fs.shape == (15708, 208) and bool(np.isfinite(fs).all()), 6)
    x = tx.reshape(15708, 64, 354)
    h = hashlib.sha256()
    for start in range(0, len(x), 32):
        clock.check(); chunk = np.ascontiguousarray(x[start:start + 32, :, :312])
        need(bool(np.isfinite(chunk).all()), 6); h.update(chunk.tobytes()); evict(tx); resources(production)
    need(h.hexdigest() == m["legacy_slice_sha256"]["fit"])
    return {"frame": m, "summary": sm, "paths": paths, "records": records, "x": x, "tx": tx,
        "fit_summaries": fs, "positive": mask, "fit_rows": rr}


def fit_terminal(x, summaries, positive, out, identity, clock, *, cfg=None, production=True, before_dev=None):
    """FIT-only profile/reset then exactly six epochs; terminal saved before callback."""
    c = dict(CONFIG if cfg is None else cfg); out = Path(out); need(not out.exists(), 4); out.mkdir(parents=True)
    atomic_json(out / "attempt.json", {"kind": "query_family_lambdarank_attempt_v1", "identity": identity, "complete": False})
    torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
    seed(c["seed"]); norm = normalization(x, summaries, c["norm_sample_groups"]); evict(x, summaries)
    def fresh():
        seed(c["seed"])
        model = FamilyGate(); opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"], foreach=False)
        return model, opt, np.random.default_rng(c["seed"])
    model, opt, rng = fresh(); pristine = param_hash(model)
    n = len(x); steps_epoch = math.ceil(n / c["batch"]); total = c["epochs"] * steps_epoch
    order = rng.permutation(n); durations = []; infer_durations = []
    for i in range(c["profile_steps"]):
        clock.check(); ix = order[np.arange(i * c["batch"], (i + 1) * c["batch"]) % n]
        start = time.monotonic()
        xx = np.array(x[ix, :, :312], np.float32); qq = np.array(summaries[ix], np.float32)
        step(model, opt, xx, qq, positive[ix], norm); durations.append(time.monotonic() - start)
        # FIT-only simulated400 rows; no DEV arrays or labels for profiling.
        start = time.monotonic()
        fake400 = np.tile(xx, (1, math.ceil(400 / xx.shape[1]), 1))[:, :400]
        with torch.no_grad():
            model.eval(); a, b = transform(fake400, qq, norm); model(a, b)
        infer_durations.append(time.monotonic() - start); evict(x, summaries); resources(production)
    checkpoint = out / ".profile.pt"
    start = time.monotonic(); save_torch(checkpoint, {"model": model.state_dict(), "optimizer": opt.state_dict(), "norm": norm})
    restored = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(restored["model"]); checkpoint_seconds = time.monotonic() - start
    del restored; checkpoint.unlink(); del model, opt; gc.collect()
    model, opt, rng = fresh(); need(param_hash(model) == pristine)
    forecast = c["forecast_factor"] * (total * max(durations) + math.ceil(2000 / c["batch"]) * max(infer_durations) + 2 * checkpoint_seconds) + c["reserve_seconds"]
    profile = {"train_seconds": durations, "fit_simulated400_inference_seconds": infer_durations,
        "checkpoint_write_restore_seconds": checkpoint_seconds, "forecast_seconds": forecast,
        "remaining_seconds": clock.remaining(), "pristine_reset": True, "dev_accessed": False}
    atomic_json(out / "profile.json", profile)
    need(forecast <= clock.remaining(), 4)
    epochs = []; updates = 0
    for epoch in range(c["epochs"]):
        order = rng.permutation(n); epochs.append(digest(order.astype(np.int64).tobytes()))
        for start in range(0, n, c["batch"]):
            clock.check(); ix = order[start:start + c["batch"]]
            loss = step(model, opt, np.array(x[ix, :, :312], np.float32), np.array(summaries[ix], np.float32), positive[ix], norm)
            updates += 1; evict(x, summaries); rss = resources(production)
            clock.beat(updates=updates, total_updates=total, epoch=epoch + 1, loss=loss, rss_bytes=rss)
    need(updates == total); model.eval().requires_grad_(False)
    payload = {"version": 1, "kind": "query_family_lambdarank_terminal_v1", "identity": identity, "config": c,
        "model": model.state_dict(), "normalization": norm, "updates": updates, "epochs": c["epochs"],
        "epoch_permutation_sha256": epochs, "profile": profile, "torch_rng": torch.get_rng_state(),
        "numpy_rng": rng.bit_generator.state, "optimizer": opt.state_dict(), "dev_selected": False}
    save_torch(out / "terminal.pt", payload)
    frozen = {"version": 1, "kind": "query_family_lambdarank_frozen_v1", "source_sha256": sha(__file__),
        "identity": identity, "model": record(out / "terminal.pt"), "updates": updates, "epochs": c["epochs"],
        "dev_loaded": False, "dev_selection": False, "terminal_only": True}
    atomic_json(out / "model_frozen.json", frozen)
    if before_dev is not None: before_dev(model, norm, frozen)
    return model, norm, frozen


def export_dev(model, norm, frozen, inputs, out, clock, production=True):
    m, sm = inputs["frame"], inputs["summary"]
    vx = np.load(inputs["paths"]["frame/dev_features.npy"], mmap_mode="r", allow_pickle=False)
    qs = np.load(inputs["paths"]["summary/dev_summaries.npy"], mmap_mode="r", allow_pickle=False)
    try:
        need(vx.dtype == np.float32 and vx.shape == (2000 * 400, 354))
        need(qs.dtype == np.float32 and qs.shape == (2000, 208) and bool(np.isfinite(qs).all()), 6)
        with np.load(inputs["paths"]["frame/audit_metadata.npz"], allow_pickle=False) as z: pool = z["dev_pool"].copy()  # no DEV gold key selected.
        need(pool.dtype == np.int32 and pool.shape == (2000, 400))
        scores = np.empty(pool.shape, np.float32); h = hashlib.sha256()
        for start in range(0, 2000, 32):
            clock.check(); end = min(2000, start + 32)
            x = np.ascontiguousarray(vx[start * 400:end * 400, :312]).reshape(end - start, 400, 312)
            need(bool(np.isfinite(x).all()), 6); h.update(x.tobytes())
            a, b = transform(x, np.array(qs[start:end], np.float32), norm)
            with torch.no_grad(): scores[start:end] = model(a, b).numpy()
            evict(vx, qs); resources(production)
        need(h.hexdigest() == m["legacy_slice_sha256"]["dev"] and bool(np.isfinite(scores).all()), 6)
    finally: close(vx, qs)
    for key, p in inputs["paths"].items(): clock.check(); need(record(p) == inputs["records"][key])
    need(record(Path(out) / "terminal.pt") == frozen["model"])
    config = {"version": 1, "kind": CONFIG["kind"], "identity": frozen["identity"], "config": CONFIG,
        "model_sha256": frozen["model"]["sha256"], "terminal_only": True, "selection_biased_dev": True,
        "original_ltr_slot": "tree", "replacement_weight": 1.0, "offset": 30, "full_pool_context": 400}
    p = Path(out) / "dev_scores.npz"
    with p.open("xb") as f:
        np.savez_compressed(f, pool=pool, scores=scores, query_rows=np.arange(2000, dtype=np.int32),
            checkpoint_sha256=np.array(frozen["model"]["sha256"]), model_sha256=np.array(frozen["model"]["sha256"]),
            data_hashes_json=np.array(canonical(sm["data_hashes"]).decode()), scoring_config_json=np.array(canonical(config).decode()))
        f.flush(); os.fsync(f.fileno())
    comp = {"version": 1, "kind": "query_family_lambdarank_completion_v1", "complete": True, "source_sha256": sha(__file__),
        "identity": frozen["identity"], "model": frozen["model"], "model_frozen_sha256": sha(Path(out) / "model_frozen.json"),
        "files": {"dev_scores.npz": record(p)}, "epochs": 6, "updates": 2946, "fit_groups": 15708,
        "excluded_groups": 292, "dev_export_phases": 1, "dev_labels_read": False, "dev_selection": False,
        "test_used": False, "new_audit_access": False, "historical_negative_blocking_acknowledged": True}
    atomic_json(Path(out) / "completion.json", comp); return comp


def train(args):
    clock = Clock(args.max_seconds); resources()
    verify(args.plan, args.plan_sha); plan = read(args.plan); check_plan(plan, args.frame_sha, args.summaries_sha)
    inputs = load_inputs(args.frame_dir, args.frame_sha, args.summaries_dir, args.summaries_sha, clock)
    for key, path in (("source/self", Path(__file__)), ("source/preparer", ROOT / PREPARER[0]),
                      ("source/stream", ROOT / "ltr_augment_stream_v1.py"), ("plan", Path(args.plan))):
        inputs["paths"][key] = path; inputs["records"][key] = record(path)
    identity = {"version": 1, "kind": CONFIG["kind"], "source_sha256": sha(__file__), "summary_source_sha256": PREPARER[1],
        "plan_sha256": args.plan_sha, "frame_sha256": args.frame_sha, "summaries_sha256": args.summaries_sha,
        "alignment": inputs["frame"]["audit"]["alignment"], "legacy_slice_sha256": inputs["frame"]["legacy_slice_sha256"],
        "data_hashes": inputs["summary"]["data_hashes"], "torch": torch.__version__, "numpy": np.__version__,
        "device": "cpu", "threads": 2, "config": CONFIG}
    try:
        model, norm, frozen = fit_terminal(inputs["x"], inputs["fit_summaries"], inputs["positive"], args.run_dir, identity, clock)
        close(inputs["tx"], inputs["fit_summaries"])
        result = export_dev(model, norm, frozen, inputs, args.run_dir, clock)
        verify(args.plan, args.plan_sha)
    finally: close(inputs["tx"], inputs["fit_summaries"])
    return {"complete": True, "epochs": 6, "updates": result["updates"], "completion_sha256": sha(Path(args.run_dir) / "completion.json")}


def check_completion(comp, frozen):
    subset(comp, {"version": 1, "kind": "query_family_lambdarank_completion_v1", "complete": True,
        "source_sha256": sha(__file__), "epochs": 6, "updates": 2946, "fit_groups": 15708, "excluded_groups": 292,
        "dev_export_phases": 1, "dev_labels_read": False, "dev_selection": False, "test_used": False,
        "new_audit_access": False, "historical_negative_blocking_acknowledged": True})
    i = comp["identity"]
    subset(i, {"version": 1, "kind": CONFIG["kind"], "source_sha256": sha(__file__), "summary_source_sha256": PREPARER[1],
        "config": CONFIG, "device": "cpu", "threads": 2})
    subset(frozen, {"version": 1, "kind": "query_family_lambdarank_frozen_v1", "source_sha256": sha(__file__),
        "identity": i, "model": comp["model"], "updates": 2946, "epochs": 6,
        "dev_loaded": False, "dev_selection": False, "terminal_only": True})
    need(set(comp["files"]) == {"dev_scores.npz"})


def check_gate_export(z, comp, pool, alignment, data_hashes):
    need(set(z) == {"pool", "scores", "query_rows", "model_sha256", "checkpoint_sha256", "data_hashes_json", "scoring_config_json"}, 3)
    need(z["pool"].dtype == np.int32 and np.array_equal(z["pool"], pool))
    score = z["scores"]; need(score.dtype == np.float32 and score.shape == pool.shape and bool(np.isfinite(score).all()), 6)
    need(z["query_rows"].dtype == np.int32 and np.array_equal(z["query_rows"], np.arange(len(pool), dtype=np.int32)))
    model = comp["model"]["sha256"]
    need(str(z["model_sha256"]) == str(z["checkpoint_sha256"]) == model)
    need(json.loads(str(z["data_hashes_json"])) == data_hashes)
    need(comp["identity"]["alignment"] == alignment and comp["identity"]["data_hashes"] == data_hashes)
    cfg = {"version": 1, "kind": CONFIG["kind"], "identity": comp["identity"], "config": CONFIG,
        "model_sha256": model, "terminal_only": True, "selection_biased_dev": True,
        "original_ltr_slot": "tree", "replacement_weight": 1.0, "offset": 30, "full_pool_context": 400}
    need(canonical(json.loads(str(z["scoring_config_json"]))) == canonical(cfg))
    return z["pool"], score


def check_decision(d, comp, completion_sha, parent):
    subset(d, {"version": 1, "kind": "query_family_lambdarank_replacement_decision_v1", "signed_by": "PM",
        "source_sha256": sha(__file__), "plan_sha256": comp["identity"]["plan_sha256"],
        "completion_sha256": completion_sha, "model_sha256": comp["model"]["sha256"],
        "parent_large_result_sha256": parent.PARENT_RESULT_SHA, "global_selection_sha256": parent.GLOBAL_RESULT_SHA,
        "parent_hits": 1500, "original_ltr_slot": "tree", "replacement_weight": 1.0, "offset": 30,
        "configurations": 1, "rule": "strictly_greater_than_incumbent_1501", "incumbent_hits": 1501,
        "incumbent_result_sha256": INCUMBENT_RESULT_SHA, "selection_declaration_sha256": SELECTION_DECLARATION_SHA,
        "closed_comparison_used": False, "metrics_seen_before_declaration": False,
        "allow_quality_release": True, "test_used": False, "new_audit_access": False})


def replace_numeric(parent, math, inputs, load_large, load_gate, original_hits=1493, expected_hits=1500):
    cached = {}
    def large():
        if "large" not in cached: cached["large"] = load_large()
        return cached["large"]
    _, before = parent.replay_parent(math, inputs, large, original_hits, expected_hits)
    gp, gs = load_gate()  # no new score decoded until exact P* replay succeeds.
    # Recompute all twelve additions: subtracting/replacing in an already rounded
    # running sum is NOT equivalent to the frozen float32 protocol.
    lt = parent.lt
    terms = lt.component_terms(math, inputs["pool"], inputs["ranks"], inputs["sources"])
    lp, ls = large(); terms["large"] = math["align"](inputs["pool"], lp, math["source_rrf"](lp, ls))
    terms["tree"] = math["align"](inputs["pool"], gp, math["source_rrf"](gp, gs))
    after = lt.top_k(math, inputs["pool"], lt.frozen_sum(terms))
    a, b = (before == inputs["gold"][:, None]).any(1), (after == inputs["gold"][:, None]).any(1)
    diag = {"parent_hits": int(a.sum()), "new_hits": int(b.sum()), "wins": int((~a & b).sum()),
        "losses": int((a & ~b).sum()), "both_hit": int((a & b).sum()), "both_miss": int((~a & ~b).sum()),
        "strict_gain": bool(b.sum() > 1501), "incumbent_hits": 1501,
        "incumbent_excess_hits": int(b.sum()) - 1501}
    need(diag["new_hits"] - diag["parent_hits"] == diag["wins"] - diag["losses"])
    return before, after, diag


def evaluate(args):
    clock = Clock(args.max_seconds); resources(require_linux=False); torch.set_num_threads(2)
    parent = load_source(PARENT, "query_gate_frozen_parent"); t = parent.Inputs()
    run, out = Path(args.run_dir).resolve(), Path(args.output_dir).absolute(); root = Path(args.root).resolve()
    need(not out.exists() and not any(p.is_symlink() for p in (out, *out.parents)), 4)
    need(out.resolve().is_relative_to(root / "output") and out.resolve() != root / "output", 2)
    t.add("source/gate", __file__, sha(__file__)); t.add("source/parent_adapter", ROOT / PARENT[0], PARENT[1])
    t.add("source/summary_preparer", ROOT / PREPARER[0], PREPARER[1])
    comp = read(t.add("gate/completion.json", run / "completion.json", args.completion_sha))
    frozen = read(t.add("gate/model_frozen.json", run / "model_frozen.json", comp["model_frozen_sha256"]))
    check_completion(comp, frozen)
    plan = read(t.add("gate/plan", args.plan, args.plan_sha))
    need(comp["identity"]["plan_sha256"] == args.plan_sha)
    check_plan(plan, comp["identity"]["frame_sha256"], comp["identity"]["summaries_sha256"])
    t.add("gate/terminal.pt", run / "terminal.pt", comp["model"]["sha256"]); need(t.records["gate/terminal.pt"] == comp["model"])
    t.add("gate/dev_scores.npz", run / "dev_scores.npz", comp["files"]["dev_scores.npz"]["sha256"])
    need(t.records["gate/dev_scores.npz"] == comp["files"]["dev_scores.npz"])
    decision = read(t.add("gate/decision", args.decision, args.decision_sha)); check_decision(decision, comp, args.completion_sha, parent)
    incumbent = read(t.add("incumbent/result", args.incumbent_result, INCUMBENT_RESULT_SHA))
    subset(incumbent, {"kind": "query_family_gate_replacement_dev_v1", "source_sha256": CONFIG["objective_parent_source_sha256"],
        "complete": True, "parent_reproduced": True, "parent_top10_bit_equal": True, "test_used": False, "configurations": 1})
    subset(incumbent["diagnostics"], {"parent_hits": 1500, "new_hits": 1501})
    math_fns, inputs, load_large, _ = parent.load_parent(args, t)
    clock.check(); resources(require_linux=False)
    raw_align = math_fns["align"]
    def bounded_align(*values):
        clock.check(); result = raw_align(*values); resources(require_linux=False); clock.check(); return result
    math_fns["align"] = bounded_align  # private dictionary only; math/results unchanged.
    alignment = comp["identity"]["alignment"]
    need(alignment["dev_order_sha256"] == parent.fr.fingerprint(inputs["ids"].tolist()))
    need(alignment["catalog_order_sha256"] == parent.lt.CANONICAL_CATALOG_SHA)
    out.mkdir(parents=True)
    atomic_json(out / "attempt.json", {"kind": "query_family_lambdarank_replacement_attempt_v1", "source_sha256": sha(__file__),
        "inputs": t.records, "metrics_computed": False})
    def load_gate():
        with np.load(run / "dev_scores.npz", allow_pickle=False) as z:
            return check_gate_export({k: z[k] for k in z.files}, comp, inputs["sources"]["tree"][0], alignment, parent.fr.DATA_HASHES)
    before, after, diag = replace_numeric(parent, math_fns, inputs, load_large, load_gate)
    clock.check(); resources(require_linux=False)
    t.rehash()
    path = out / "replacement_dev_top10.npz"
    with path.open("xb") as f:
        np.savez_compressed(f, parent=before, query_family_lambdarank=after); f.flush(); os.fsync(f.fileno())
    result = {"version": 1, "kind": "query_family_lambdarank_replacement_dev_v1", "source_sha256": sha(__file__),
        "inputs": t.records, "decision_sha256": args.decision_sha, "diagnostics": diag,
        "parent_large_result_sha256": parent.PARENT_RESULT_SHA, "global_selection_sha256": parent.GLOBAL_RESULT_SHA,
        "parent_reproduced": True, "parent_top10_bit_equal": True, "term_order": list(parent.lt.ORDER),
        "weights": parent.lt.WEIGHTS, "sum_dtype": "float32", "original_ltr_slot": "tree", "replacement_weight": 1.0,
        "offset": 30, "configurations": 1, "weight_grid": False, "selection_biased_dev": True,
        "winner": CONFIG["kind"] if diag["strict_gain"] else None, "strict_gain": diag["strict_gain"],
        "incumbent_hits": 1501, "incumbent_result_sha256": INCUMBENT_RESULT_SHA,
        "selection_declaration_sha256": SELECTION_DECLARATION_SHA, "closed_comparison_used": False,
        "win_loss_reference": "replayed_pstar_1500_not_incumbent_1501",
        "test_used": False, "new_audit_access": False, "csv_created": False,
        "files": {path.name: record(path)}, "complete": True}
    atomic_json(out / "result.json", result)
    return {**diag, "result_sha256": sha(out / "result.json")}


def self_test():
    from types import SimpleNamespace
    n = 0
    def ok(v):
        nonlocal n
        need(v, 99); n += 1
    def fail(fn, codes=(7,)):
        nonlocal n
        try: fn()
        except Exception as e: need(getattr(e, "code", None) in codes, 99); n += 1
        else: need(False, 99)
    torch.set_num_threads(1); seed()
    # Independent scalar-reference LambdaRank checks, including exact score ties.
    two = torch.tensor([[1., 0.]], dtype=torch.float64, requires_grad=True)
    pm = torch.tensor([[True, False]])
    delta = 1 - 1 / math.log2(3)
    val = group_loss(two, pm); val.backward()
    ok(abs(val.item() - math.log1p(math.exp(-1)) * delta) < 1e-12)
    ok(torch.allclose(two.grad, torch.tensor([[-delta / (1 + math.e), delta / (1 + math.e)]], dtype=torch.float64), atol=1e-12))
    tied = torch.zeros(2, 6, dtype=torch.float64, requires_grad=True)
    tm = torch.tensor([[True, False, False, False, False, False], [True, True, False, False, False, False]])
    tw = ndcg_swap_weights(tied, tm); ok(not tw.requires_grad and bool((tw >= 0).all()))
    tl = group_loss(tied, tm); tl.backward(); ok(tl.item() > 0 and bool((tied.grad[tm] < 0).all()) and bool((tied.grad[~tm] > 0).all()))
    pp = torch.tensor([4, 1, 5, 0, 3, 2]); invp = pp.argsort()
    tp = tied.detach()[:, pp].requires_grad_(True); pl = group_loss(tp, tm[:, pp]); pl.backward()
    ok(torch.allclose(tl, pl, atol=1e-12) and torch.allclose(tied.grad, tp.grad[:, invp], atol=1e-12))
    zero = torch.zeros(1, 4, requires_grad=True); all_positive = torch.ones_like(zero, dtype=torch.bool)
    zl = group_loss(zero, all_positive); zl.backward(); ok(zl.item() == 0 and not zero.grad.any())
    scores = torch.arange(12, 0, -1, dtype=torch.float64)[None].requires_grad_(True)
    late = torch.zeros_like(scores, dtype=torch.bool); late[0, 11] = True
    lw = ndcg_swap_weights(scores, late); ok(lw[0, 11, 10].item() == 0 and lw[0, 11, 9].item() > 0)
    near = torch.zeros_like(late); near[0, 9] = True
    ok(ndcg_swap_weights(scores, near)[0, 9, 10].item() > 0)
    # Three tied positions straddling the top10 cutoff; enumerate distinct slots.
    ts = scores.detach().clone(); ts[0, 8:11] = 3
    mask = torch.zeros_like(late); mask[0, 8] = True
    ds = [1 / math.log2(10), 1 / math.log2(11), 0.]
    expected = sum(abs(a - b) for i, a in enumerate(ds) for j, b in enumerate(ds) if i != j) / 6
    ok(abs(ndcg_swap_weights(ts, mask)[0, 8, 9].item() - expected) < 1e-12)
    multi = torch.tensor([[4., 1., 3., 2.]], dtype=torch.float64, requires_grad=True)
    mp = torch.tensor([[True, True, False, False]])
    weights = ndcg_swap_weights(multi, mp)
    manual = sum(weights[0, i, j] * F.softplus(multi[0, j] - multi[0, i]) for i in (0, 1) for j in (2, 3)) / 4
    ok(torch.allclose(group_loss(multi, mp), manual, atol=1e-12))
    ok(torch.allclose(group_loss(multi.repeat(3, 1), mp.repeat(3, 1)), manual, atol=1e-12))
    cols = family_columns()
    ok([len(c) for c in cols] == [231, 57, 24])
    ok(sorted(np.concatenate(cols).tolist()) == list(range(312)))
    model = FamilyGate(); gen = np.random.default_rng(42)
    x = gen.normal(size=(8, 64, 354)).astype(np.float32)
    q = gen.normal(size=(8, 208)).astype(np.float32)
    positive = np.zeros((8, 64), bool); positive[np.arange(8), [0, 1, 2, 3, 4, 5, 6, 7]] = True
    norm = normalization(x, q, 4); xx, qq = transform(x[:, :, :312], q, norm)
    model.eval(); score, weights = model(xx, qq, return_weights=True)
    perm = torch.randperm(64); inv = perm.argsort()
    reordered, gate = model(xx[:, perm], qq, return_weights=True)
    ok(torch.allclose(score, reordered[:, inv], atol=1e-7, rtol=1e-6))
    ok(torch.equal(weights, gate) and torch.allclose(weights.sum(1), torch.ones(8)))
    ok(not torch.equal(weights[0], weights[1]))
    uniform = xx[:, :1].expand(-1, 64, -1)
    uniform_score = model(uniform, qq)
    ok(torch.allclose(uniform_score, uniform_score[:, :1].expand_as(uniform_score), atol=1e-7, rtol=1e-6))  # no gold-first index shortcut.
    ma, mb = copy.deepcopy(model), copy.deepcopy(model)
    group_loss(ma(xx, qq), torch.from_numpy(positive)).backward()
    group_loss(mb(xx[:, perm], qq), torch.from_numpy(positive)[:, perm]).backward()
    ok(all(torch.allclose(a.grad, b.grad, atol=1e-7, rtol=1e-5) for a, b in zip(ma.parameters(), mb.parameters())))
    z = torch.tensor([[1., 2., 3.]], requires_grad=True); positives = torch.tensor([[True, True, False]])
    loss = group_loss(z, positives)
    w = ndcg_swap_weights(z, positives)
    ref = (F.softplus(z[:, None, :] - z[:, :, None]) * w).sum() / 2
    ok(torch.allclose(loss, ref))
    loss.backward(); ok(bool(torch.isfinite(z.grad).all()))
    fail(lambda: group_loss(z, torch.zeros_like(positives)))
    fail(lambda: group_loss(torch.full_like(z, float("nan")), positives), (6,))
    untouched = normalization(x, q, 4)
    changed = x.copy(); changed[4:] = 1e20; cq = q.copy(); cq[4:] = 1e20
    altered = normalization(changed, cq, 4)
    ok(all(np.array_equal(untouched[k], altered[k]) for k in untouched))
    old = x.copy(); old[:, :, 312:] = 1e20
    ok(all(np.array_equal(normalization(old, q, 4)[k], untouched[k]) for k in untouched))
    prep = load_source(PREPARER, "query_family_summary_test"); s = prep.load_stream()
    ok(prep.self_test()["self_test_passed"])
    # Pure manifest proof checks, production shapes but NO actual frame/data bytes.
    members = {k: {"size": 1, "sha256": h} for k, h in s.PRODUCTION.member_hashes().items()}
    audit = {"version": 1, "kind": "ltr_augment_audit_v1", "source_sha256": prep.STREAM[1], "plan_sha256": FRAME_PLAN_SHA,
        "metadata": {"size": 1, "sha256": "a" * 64}, "alignment": {"fit_order_sha256": "b" * 64, "dev_order_sha256": "c" * 64, "catalog_order_sha256": "d" * 64},
        "archive": {"sha256": s.PRODUCTION.archive_sha, "size": s.PRODUCTION.archive_size},
        "legacy_fingerprint": s.FP, "members": members}
    audit_sha = digest(canonical(audit) + b"\n")
    acceptance = s.synthetic_acceptance(audit, audit_sha); acceptance["original_ltr_slot"] = "tree"
    frame = {"version": 1, "kind": "ltr_augment_frame_v1", "complete": True, "source_sha256": RECEIVER_SHA,
        "stream_source_sha256": prep.STREAM[1], "plan_sha256": FRAME_PLAN_SHA, "legacy_width": 312, "new_width": 42,
        "dtype": "<f4", "dev_used_in_training": False, "internal_validation_used": False, "test_used": False, "new_audit_access": False,
        "audit": audit, "audit_sha256": audit_sha, "acceptance": acceptance,
        "acceptance_fingerprint": digest(canonical(acceptance)), "legacy_slice_sha256": {"fit": "1" * 64, "dev": "2" * 64},
        "shape": {"train": [15708 * 64, 354], "dev": [2000 * 400, 354]}}
    summaries = {"version": 1, "kind": "query_family_full400_summaries_v1", "complete": True,
        "source_sha256": PREPARER[1], "stream_source_sha256": prep.STREAM[1], "ltr_source_sha256": prep.LTR[1],
        "layout": prep.LAYOUT, "archive": audit["archive"], "members": members, "legacy_fingerprint": s.FP,
        "audit_sha256": audit_sha, "acceptance_fingerprint": frame["acceptance_fingerprint"], "audit_metadata": audit["metadata"],
        "alignment": audit["alignment"], "legacy_slice_sha256": frame["legacy_slice_sha256"], "shapes": {"fit": [15708, 208], "dev": [2000, 208]},
        "training_performed": False, "gold_used_in_summary": False, "full_context_before_sampling": True,
        "dev_quality_computed": False, "test_used": False, "new_audit_access": False, "historical_negative_blocking_acknowledged": True,
        "acceptance_sha256": ACCEPTANCE_SHA}
    ok(bind_metadata(frame, summaries, prep, s) == audit)
    for key, value in (("complete", False), ("source_sha256", "0" * 64), ("legacy_width", 354), ("dev_used_in_training", True)):
        fail(lambda key=key, value=value: bind_metadata({**frame, key: value}, summaries, prep, s))
    for key, value in (("full_context_before_sampling", False), ("layout", {**prep.LAYOUT, "context": 64}),
                       ("legacy_slice_sha256", {"fit": "0" * 64, "dev": "2" * 64}), ("acceptance_sha256", "0" * 64)):
        fail(lambda key=key, value=value: bind_metadata(frame, {**summaries, key: value}, prep, s))
    bad = copy.deepcopy(frame); bad["acceptance"]["fold_proofs_verified"] = False
    fail(lambda: bind_metadata(bad, summaries, prep, s))
    plan = {"version": 1, "kind": "query_family_lambdarank_plan_v1", "signed_by": "PM", "source_sha256": sha(__file__),
        "summary_source_sha256": PREPARER[1], "protocol": CONFIG, "frame_sha256": "e" * 64, "summaries_sha256": "f" * 64,
        "test_used": False, "new_audit_access": False, "dev_selection": False, "public_score_used_to_tune": False,
        "fusion": {"parent_adapter_sha256": PARENT[1],
            "parent_large_result_sha256": "5dee340f3b69507ef52932c9be95155eb834e7c6a40c517ea95211c7deb12ba0",
            "global_selection_sha256": "bfe834abe31499fdc33ca8b53cf2532cbe2c55d08f797d80460e6153571d0150",
            "recipe_sha256": "724eadcb46fa99fa2767a29fff5fa5199ac8c4cddd01001bccada7ad974b6009",
            "original_ltr_slot": "tree", "replacement_weight": 1.0, "offset": 30,
            "parent_hits": 1500, "incumbent_hits": 1501, "incumbent_result_sha256": INCUMBENT_RESULT_SHA,
            "selection_declaration_sha256": SELECTION_DECLARATION_SHA, "closed_comparison_used": False,
            "configurations": 1, "strict_gain_only": True}}
    check_plan(plan, "e" * 64, "f" * 64); ok(True)
    fail(lambda: check_plan({**plan, "source_sha256": "0" * 64}, "e" * 64, "f" * 64))
    fail(lambda: check_plan({**plan, "protocol": {**CONFIG, "epochs": 5}}, "e" * 64, "f" * 64))
    fail(lambda: check_plan({**plan, "fusion": {**plan["fusion"], "replacement_weight": 2.0}}, "e" * 64, "f" * 64))
    with tempfile.TemporaryDirectory(prefix="query_family_lambdarank_synthetic_") as td:
        td = Path(td); cfg = {**CONFIG, "epochs": 2, "batch": 4, "norm_sample_groups": 4, "reserve_seconds": 0}
        events = []
        def dev_spy(mod, norm_, frozen):
            ok((td / "trained/model_frozen.json").is_file() and (td / "trained/terminal.pt").is_file())
            ok(record(td / "trained/terminal.pt") == frozen["model"]); events.append("dev")
        trained, norm2, frozen = fit_terminal(x, q, positive, td / "trained", {"synthetic": True}, Clock(3600),
            cfg=cfg, production=False, before_dev=dev_spy)
        ok(events == ["dev"] and frozen["updates"] == 4 and frozen["epochs"] == 2)
        seed(); ref = FamilyGate(); opt = torch.optim.AdamW(ref.parameters(), lr=.001, weight_decay=.01, foreach=False)
        rng = np.random.default_rng(42)
        for epoch in range(2):
            order = rng.permutation(8)
            for start in range(0, 8, 4):
                ix = order[start:start + 4]
                step(ref, opt, x[ix, :, :312], q[ix], positive[ix], norm2)
        ok(param_hash(trained) == param_hash(ref))  # all three profile updates + sampler/RNG fully discarded.
        before = param_hash(trained)
        saved = torch.load(td / "trained/terminal.pt", map_location="cpu", weights_only=False)
        restored = FamilyGate(); restored.load_state_dict(saved["model"])
        ok(param_hash(restored) == before and saved["dev_selected"] is False)
        bad_clock = SimpleNamespace(check=lambda: None, remaining=lambda: -1., beat=lambda **kw: None)
        fail(lambda: fit_terminal(x, q, positive, td / "budget", {}, bad_clock, cfg=cfg, production=False, before_dev=lambda *a: events.append("bad")), (4,))
        ok(events == ["dev"] and not (td / "budget/terminal.pt").exists())
        fail(lambda: fit_terminal(x, q, positive, td / "trained", {}, Clock(3600), cfg=cfg, production=False), (4,))
        atomic_json(td / "sealed.json", {"complete": True}); old_bytes = (td / "sealed.json").read_bytes()
        fail(lambda: atomic_json(td / "sealed.json", {"complete": False}), (4,))
        ok((td / "sealed.json").read_bytes() == old_bytes)
        fail(lambda: verify(td / "trained/terminal.pt", "0" * 64))
    # Real frozen parent math on fabricated pools; unchanged tree must reproduce P* exactly.
    parent = load_source(PARENT, "query_gate_parent_synthetic"); lt = parent.lt
    math_fns = parent.fr.pure_math(ROOT / "gpu_late_fusion.py", lt.PINS["math"])
    pool = np.tile(np.arange(16, dtype=np.int32), (4, 1))
    ranks = {k: np.tile(np.arange(16, dtype=np.int32), (4, 1)) for k in lt.ORDER[:3]}
    sources = {k: (pool, gen.normal(size=pool.shape).astype(np.float32)) for k in lt.ORDER[3:]}
    terms = lt.component_terms(math_fns, pool, ranks, sources)
    cached_top = lt.top_k(math_fns, pool, lt.frozen_sum(terms))
    ls = gen.normal(size=pool.shape).astype(np.float32); terms["large"] = math_fns["source_rrf"](pool, ls)
    parent_top = lt.top_k(math_fns, pool, lt.frozen_sum(terms)); gold = np.array([0, 5, 10, 15], np.int32)
    inp = dict(pool=pool, ranks=ranks, sources=sources, gold=gold, cached_top=cached_top, parent_top=parent_top)
    old_hits, ph = lt.hits(cached_top, gold), lt.hits(parent_top, gold); calls = []
    def load_gate(): calls.append("gate"); return sources["tree"]
    before, after, dd = replace_numeric(parent, math_fns, inp, lambda: (pool, ls), load_gate, old_hits, ph)
    ok(np.array_equal(before, after) and dd["wins"] == dd["losses"] == 0 and dd["strict_gain"] is False)
    ok(calls == ["gate"])
    calls.clear(); bad = dict(inp, parent_top=np.flip(parent_top, 1))
    fail(lambda: replace_numeric(parent, math_fns, bad, lambda: (pool, ls), load_gate, old_hits, ph))
    ok(not calls)
    # Exact DEV-export ABI fixtures and metadata-only completion checks.
    identity = {"version": 1, "kind": CONFIG["kind"], "source_sha256": sha(__file__), "summary_source_sha256": PREPARER[1],
        "config": CONFIG, "device": "cpu", "threads": 2, "plan_sha256": "e" * 64, "alignment": {"synthetic": 1}, "data_hashes": {"synthetic": "f" * 64}}
    comp = {"version": 1, "kind": "query_family_lambdarank_completion_v1", "complete": True, "source_sha256": sha(__file__),
        "identity": identity, "model": {"size": 1, "sha256": "a" * 64}, "files": {"dev_scores.npz": {}},
        "epochs": 6, "updates": 2946, "fit_groups": 15708, "excluded_groups": 292, "dev_export_phases": 1,
        "dev_labels_read": False, "dev_selection": False, "test_used": False, "new_audit_access": False,
        "historical_negative_blocking_acknowledged": True}
    frozen = {"version": 1, "kind": "query_family_lambdarank_frozen_v1", "source_sha256": sha(__file__), "identity": identity,
        "model": comp["model"], "updates": 2946, "epochs": 6, "dev_loaded": False, "dev_selection": False, "terminal_only": True}
    check_completion(comp, frozen); ok(True)
    fail(lambda: check_completion({**comp, "updates": 2945}, frozen))
    fail(lambda: check_completion({**comp, "dev_selection": True}, frozen))
    cfg = {"version": 1, "kind": CONFIG["kind"], "identity": identity, "config": CONFIG, "model_sha256": "a" * 64,
        "terminal_only": True, "selection_biased_dev": True, "original_ltr_slot": "tree", "replacement_weight": 1.0,
        "offset": 30, "full_pool_context": 400}
    zz = {"pool": pool, "scores": np.ones(pool.shape, np.float32), "query_rows": np.arange(4, dtype=np.int32),
        "checkpoint_sha256": np.array("a" * 64), "model_sha256": np.array("a" * 64),
        "scoring_config_json": np.array(canonical(cfg).decode()), "data_hashes_json": np.array(canonical(identity["data_hashes"]).decode())}
    check_gate_export(zz, comp, pool, identity["alignment"], identity["data_hashes"]); ok(True)
    for key, value in (("query_rows", np.arange(4, dtype=np.int32)[::-1]), ("checkpoint_sha256", np.array("b" * 64)),
                       ("data_hashes_json", np.array('{}')), ("scoring_config_json", np.array(canonical({**cfg, "replacement_weight": 2.0}).decode()))):
        fail(lambda key=key, value=value: check_gate_export({**zz, key: value}, comp, pool, identity["alignment"], identity["data_hashes"]))
    decision = {"version": 1, "kind": "query_family_lambdarank_replacement_decision_v1", "signed_by": "PM",
        "source_sha256": sha(__file__), "plan_sha256": "e" * 64, "completion_sha256": "b" * 64,
        "model_sha256": "a" * 64, "parent_large_result_sha256": parent.PARENT_RESULT_SHA,
        "global_selection_sha256": parent.GLOBAL_RESULT_SHA, "parent_hits": 1500, "original_ltr_slot": "tree",
        "replacement_weight": 1.0, "offset": 30, "configurations": 1, "rule": "strictly_greater_than_incumbent_1501", "incumbent_hits": 1501,
        "incumbent_result_sha256": INCUMBENT_RESULT_SHA, "selection_declaration_sha256": SELECTION_DECLARATION_SHA, "closed_comparison_used": False,
        "metrics_seen_before_declaration": False, "allow_quality_release": True, "test_used": False, "new_audit_access": False}
    check_decision(decision, comp, "b" * 64, parent); ok(True)
    for key, value in (("replacement_weight", 1), ("configurations", 2), ("model_sha256", "0" * 64),
                       ("completion_sha256", "0" * 64), ("metrics_seen_before_declaration", True), ("test_used", True)):
        fail(lambda key=key, value=value: check_decision({**decision, key: value}, comp, "b" * 64, parent))
    return {"self_test_passed": True, "checks": n, "actual_data_accessed": False, "api_calls": 0}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__); sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("self-test"); r = sub.add_parser("train")
    for name in ("frame-dir", "frame-sha", "summaries-dir", "summaries-sha", "plan", "plan-sha", "run-dir"): r.add_argument("--" + name, required=True)
    r.add_argument("--max-seconds", type=float, default=3600)
    e = sub.add_parser("evaluate")
    for name in ("root", "large-run", "large-completion-sha", "large-decision", "large-decision-sha", "large-result", "incumbent-result",
                 "global-result", "run-dir", "completion-sha", "plan", "plan-sha", "decision", "decision-sha", "output-dir"):
        e.add_argument("--" + name, required=True)
    e.add_argument("--max-seconds", type=float, default=3600)
    a = p.parse_args(argv)
    try: result = self_test() if a.command == "self-test" else train(a) if a.command == "train" else evaluate(a)
    except Exception as e:
        print(json.dumps({"error_code": getattr(e, "code", 7), "error_type": type(e).__name__}), flush=True); return getattr(e, "code", 7)
    print(json.dumps(result, sort_keys=True), flush=True); return 0


if __name__ == "__main__": raise SystemExit(main())
