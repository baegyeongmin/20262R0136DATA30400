"""Frozen-multiview asymmetric low-rank residual metric head (rank 16, pure FP32, Zero-B).

    python -B gpu_frozen_view_metric_head_v1.py self-test   (CPU, tiny fabricated arrays only)
    python -B gpu_frozen_view_metric_head_v1.py run \
        --views-dir VIEWS_ENCODED_DIR --views-manifest-sha SHA \
        --prepared-dir PREPARED_DIR --prepared-sha SHA \
        --native-dev-pool DEV_POOL600.npz --native-dev-pool-sha SHA \
        --plan PLAN.json --plan-sha SHA --run-dir NEW_OR_RESUME \
        [--gpus 2] [--max-seconds 3000]

Pure PyTorch + NumPy + stdlib. No transformers, tokenizers, model weight uploads, re-encoding,
network/API calls, DEV gold reads, DEV checkpoint selection, TEST access, or CSV writing.

Implements PM_FROZEN_VIEW_METRIC_HEAD_PLAN_20261125.txt (Rev 4; source review required):
 - Two FP32 residual linear towers (D=768, rank=16, 49,152 params total):
     W_q = I + U_q V_q,  W_d = I + U_d V_d, with V in R^{16x768} initialized via
     kaiming_uniform_(a=sqrt(5)) -> exact LoRA fan_in=768 bound 1/sqrt(768) (~0.0361, FH1),
     single seeded generator draw order V_q then V_d (FH7), and U in R^{768x16} zero ("Zero-B").
 - Fail-closed view_valid/vector checks on all splits (code 6/7; zero dead all-invalid fallbacks, FH5).
 - Canonical-SET valid frozen F16 span-row alias grouping (invariant to span order/duplicates).
 - All-FIT eligible 900 applied FP32 updates, B=64, AdamW lr=1e-3, wd=0.01, warmup=90 cosine decay,
   clip=1.0, seed=42, tau=0.03 whole-512-bank (positive + 7 clean50 non-alias negatives)
   multi-positive InfoNCE.
 - Admission requires two T4s; all projection/scoring/training uses cuda:0 only, no DataParallel.
   One GLOBAL 512-bank InfoNCE; results do not depend on GPU splitting.
 - FIT-only 3 discarded profile updates -> exact model/optimizer/scheduler/cursor/RNG reset ->
   1.5 * forecast + 300 s reserve <= max_seconds (<= 3000 s, outer 3600 s; no fallback, FH6).
 - Hard-pinned upstream SHAs + sizes for views2 manifest + 3 .npy files, Large-inputs prepared
   manifest + 3 .npz files, native DEV-600 pool, and fixed parent P* (5dee340f / bfe834ab) (FH2/FH3).
 - Terminal 900-update head_terminal.pt + completion.json committed BEFORE opening DEV files;
   dev.npz["gold"] is NEVER read; exports frozen 7-key DEV ABI (pool, scores, query_ids,
   checkpoint_sha256, model_sha256, scoring_config_json, data_hashes_json) + dev_receipt.json LAST (FH4).

Errors: 2 CLI/path, 3 missing/schema, 4 budget/exists/complete, 5 device/OOM, 6 non-finite/parity,
        7 integrity/provenance/mask mismatch.
"""
from __future__ import annotations
import argparse
import contextlib
import copy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile
import time

if __name__ == "__main__" and sys.argv[1:] == ["self-test"]:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch
from torch import nn

sys.dont_write_bytecode = True

# Hard-pinned upstream provenance (FH2 + FH3; zero unpinned kernel_sources/member drift).
VIEWS_KERNEL = "pure30101/data304-frozen-views-20261125/2"
VIEWS_MANIFEST_SHA = "3afb9910017536928440500d97f25a60082f75d408faa0e7f9a847a28d076a3a"
VIEWS_FILES = {
    "catalog_chunk_vectors.npy": ("8545d9355c86194bb9b9ff464ec59e2b8e0c90cca0369922dc704ed456a5e1e1", 230400128),
    "fit_review_vectors.npy": ("7e657cca64d79fc8a8ed7791c83ca3b0f4e7a3352fd292bdedfbe439de0941e3", 122880128),
    "dev_review_vectors.npy": ("7342b81071c12d01330fe2563fd3e9627688faf0dbf5bbfd79a447747d8a330d", 15360128),
}
PREPARED_SHA = "b5e8a5b91bac66f56b0a6870d85c9ef5076caaa81c6dbd972b545fa7e9295be9"
PREPARED_SIZE = 8115
PREPARED_FILES = {
    "documents.npz": ("c4321d93d8216f411dff28bd9bcda6e69508fbe0c767ac15f753011140fed558", 189150784),
    "fit.npz": ("3746640329c4cac37caa479a2b87882443368e88f2b93e4959151a0d01177ea1", 126242292),
    "dev.npz": ("72c70fdeeaf415a2abda2cd14adbf7dac2d16d034785d0ceb36b395511f4255b", 12579770),
}
NATIVE_DEV_POOL_SHA = "cbb1c1ac845b2765af83cdd0ba612bba9f38cf0bffdd09e83217ea7fa1a19632"
NATIVE_DEV_POOL_SIZE = 4856512
PREPARER_SHA = "757b2763128090fa555e18f353e0c91d15658d09e618c254a3a2a69a54cebeef"
ENCODER_SHA = "91da5d2e9539317f521801865dc0cd795708729a98c3ad3b183eca9c234f5348"
DEV_QUERY_LEGACY_SHA = "3547803978fc48748779dcfdd15e8b571be9aafb78514822caa9ac3a03fcf2a6"
DATA_HASHES = {
    "catalog.json": "8862de3da0ad211eae04beff4dfeecabbc4ba68a346e014b63670bb9362f440d",
    "train_gold.json": "8802f520f524f430ab796fc15ab14bb6acc6f6d0c414573faf5258798df4c80c",
    "test_queries.json": "3f175c4a9517df20b15547b04f5ac556ccee56c51862d0ebc0705477429d87a8",
}
# Fixed future parent P* hard pins (FH2; 637b3ff4 unchanged).
SELECTION_POLICY_SHA = "637b3ff407e2ad782eed2bdf59ebceecf78eeb629f643396db5b1ebbc33960e5"
LARGE_ADAPTER_SHA = "dd731aed27848267e1c3a307226dc7b3fd92d7949914fdd330d8f7ffd9e478f5"
PARENT_LARGE_RESULT_SHA = "5dee340f3b69507ef52932c9be95155eb834e7c6a40c517ea95211c7deb12ba0"
GLOBAL_SELECTION_RESULT_SHA = "bfe834abe31499fdc33ca8b53cf2532cbe2c55d08f797d80460e6153571d0150"
MODEL_ID = "intfloat/e5-base-v2"
MODEL_REVISION = "f52bf8ec8c7124536f0efb74aca902b2995e5bcd"
MODEL_WEIGHTS_SHA = "d0d559c47d5f71b1d280b13b62a2657f3e3bc70c0786f9ab91a36545e6a8f693"
MODEL_CONFIG_SHA = "01cc39aa39538a8179aa131c8a16adc03b506c92009f091502e4eb0c702f5f78"

DIM, RANK, DOC_VIEWS, Q_VIEWS = 768, 16, 3, 5
CATALOG, NFIT, NDEV, CLEAN_W, DEV_POOL_W = 50000, 16000, 2000, 50, 600
NORM_TOL = 5e-3
ZERO_B_TOL = 1e-6
CHILD_MAX_CAP, OUTER_CAP = 3000, 3600
EXPORT_KEYS = frozenset({
    "pool", "scores", "query_ids", "checkpoint_sha256", "model_sha256",
    "scoring_config_json", "data_hashes_json",
})

CONFIG = {
    "kind": "frozen_view_metric_head_v1",
    "version": 1,
    "seed": 42,
    "dim": DIM,
    "rank": RANK,
    "v_shape": [RANK, DIM],
    "u_shape": [DIM, RANK],
    "v_init": "kaiming_uniform_a_sqrt5_fan_in_dim",
    "u_init": "zeros",
    "draw_order": ["q_tower.v", "d_tower.v", "fit_epoch_permutations_and_negatives"],
    "rng_policy": "single_cpu_torch_generator",
    "projection_device": "cuda:0",
    "active_gpu_count": 1,
    "admission_gpu_count": 2,
    "data_parallel": False,
    "doc_views": DOC_VIEWS,
    "query_views": Q_VIEWS,
    "precision": "fp32",
    "zero_b": True,
    "batch": 64,
    "negatives": 7,
    "bank_size": 512,
    "updates": 900,
    "temperature": 0.03,
    "lr": 1e-3,
    "weight_decay": 0.01,
    "warmup": 90,
    "schedule": "linear_warmup_cosine_decay",
    "clip": 1.0,
    "alias_policy": "canonical_valid_f16_span_set",
    "whole_bank_multipositive": True,
    "profile_steps": 3,
    "checkpoint_every": 100,
    "dev_chunk": 64,
    "forecast_factor": 1.5,
    "reserve_seconds": 300,
    "child_max_seconds": CHILD_MAX_CAP,
    "outer_max_seconds": OUTER_CAP,
    "dev_selection": False,
    "dev_gold_read": False,
    "test_used": False,
    "audit_used": False,
    "future_parent_hits": 1500,
    "future_append_weight": 1.0,
    "future_rrf_offset": 30,
}


class Error(Exception):
    def __init__(self, code=7):
        self.code = code


class BudgetStop(Exception):
    pass


def need(ok, code=7):
    if not ok:
        raise Error(code)


def valid_sha(v):
    return type(v) is str and len(v) == 64 and all(c in "0123456789abcdef" for c in v)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def signature(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()


def record(path):
    p = Path(path)
    need(p.is_file() and not any(q.is_symlink() for q in (p, *p.parents)), 3)
    return {"size": p.stat().st_size, "sha256": sha(p)}


def verify(path, expected, size=None):
    need(valid_sha(expected), 2)
    r = record(path)
    need(r["sha256"] == expected and (size is None or r["size"] == size), 7)
    return r


def read_json(path):
    def bad_const(_):
        raise Error(6)
    try:
        raw = Path(path).read_text(encoding="utf-8-sig")
        obj = json.loads(raw, parse_constant=bad_const)
    except Error:
        raise
    except (OSError, UnicodeDecodeError, ValueError):
        raise Error(3)
    need(isinstance(obj, dict), 3)
    return obj


def emit(**values):
    need(all(type(v) in (int, float) and math.isfinite(v) for v in values.values()), 6)
    print(json.dumps(values, sort_keys=True), flush=True)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_torch(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        torch.save(value, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_npz(path, **values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        np.savez(f, **values)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def seed_all(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def capture_rng():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "cpu": torch.get_rng_state().clone(),
        "cuda": [v.clone() for v in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else [],
    }


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["cpu"])
    if state["cuda"]:
        need(len(state["cuda"]) == torch.cuda.device_count(), 7)
        torch.cuda.set_rng_state_all(state["cuda"])


def check_exact_types(obj, required):
    need(isinstance(obj, dict), 7)
    for k, v in required.items():
        need(k in obj and type(obj[k]) is type(v) and obj[k] == v, 7)
        if type(v) in (dict, list):
            need(json.dumps(obj[k], sort_keys=True, allow_nan=False) == json.dumps(v, sort_keys=True, allow_nan=False), 7)


class Deadline:
    def __init__(self, seconds):
        self.seconds = float(seconds)
        self.prior = 0.0
        self.start = time.monotonic()

    def elapsed(self):
        return self.prior + (time.monotonic() - self.start)

    def check(self):
        if self.elapsed() >= self.seconds:
            raise BudgetStop


# ---------------------------------------------------------------- model & pure math (FH1, FH5, FH7)
class ResidualTower(nn.Module):
    """W = I + U V in pure FP32: V [rank, dim] with exact LoRA fan_in=dim bound 1/sqrt(dim), U [dim, rank] = 0."""

    def __init__(self, dim=DIM, rank=RANK, generator=None):
        super().__init__()
        self.dim = int(dim)
        self.rank = int(rank)
        # Shape [rank, dim] matches PEFT lora_A so kaiming_uniform_(a=sqrt(5)) uses fan_in = dim (bound 1/sqrt(dim)).
        self.v = nn.Parameter(torch.empty(self.rank, self.dim, dtype=torch.float32))
        self.u = nn.Parameter(torch.zeros(self.dim, self.rank, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.v, a=math.sqrt(5), generator=generator)

    def forward(self, x, valid):
        xf = x.float()
        h = xf + (xf @ self.v.T) @ self.u.T
        norm = (h * h).sum(dim=-1, keepdim=True).clamp_min(1e-12).sqrt()
        return (h / norm) * valid.unsqueeze(-1).float()


class FrozenViewMetricHead(nn.Module):
    """Asymmetric rank-16 residual metric head over frozen multiview E5 vectors (draw order: q_tower.v then d_tower.v)."""

    def __init__(self, dim=DIM, rank=RANK, production=True, generator=None):
        super().__init__()
        self.q_tower = ResidualTower(dim, rank, generator=generator)
        self.d_tower = ResidualTower(dim, rank, generator=generator)
        named = [(n, p) for n, p in self.named_parameters() if p.requires_grad]
        need(len(named) == 4 and all(p.dtype == torch.float32 for _, p in named), 7)
        if production:
            need(sum(p.numel() for _, p in named) == 4 * DIM * RANK == 49152, 7)

    def delta_frobenius(self):
        with torch.no_grad():
            # ||U V||_F = sqrt(trace((U^T U)(V V^T))) in O(D r^2) without materializing DxD.
            dq = float(torch.trace((self.q_tower.u.T @ self.q_tower.u) @ (self.q_tower.v @ self.q_tower.v.T)).clamp_min(0.0).sqrt())
            dd = float(torch.trace((self.d_tower.u.T @ self.d_tower.u) @ (self.d_tower.v @ self.d_tower.v.T)).clamp_min(0.0).sqrt())
        return dq, dd


def param_hash(head):
    h = hashlib.sha256()
    for n, p in sorted(head.named_parameters()):
        h.update(n.encode("utf-8"))
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def head_state(head):
    return {n: v.detach().cpu().clone() for n, v in head.state_dict().items()}


def load_head_state(head, state):
    cur = dict(head.named_parameters())
    need(set(state) == set(cur), 7)
    with torch.no_grad():
        for n, v in state.items():
            need(v.shape == cur[n].shape and v.dtype == torch.float32 and bool(torch.isfinite(v).all()), 6)
            cur[n].copy_(v.to(cur[n].device))


def score_matrix(q_proj, q_valid, d_proj, d_valid):
    """Valid-review mean of valid-span max cosines for [B, Vq, D] vs [M, Vd, D] -> [B, M]."""
    need(q_proj.ndim == 3 and d_proj.ndim == 3 and q_proj.shape[2] == d_proj.shape[2], 6)
    need(q_valid.shape == q_proj.shape[:2] and d_valid.shape == d_proj.shape[:2], 6)
    qv = q_valid.bool()
    dv = d_valid.bool()
    need(bool(qv.any(dim=-1).all()) and bool(dv.any(dim=-1).all()), 6)
    sim = torch.einsum("qvd,mcd->qmvc", q_proj.float(), d_proj.float())
    best_span = sim.masked_fill(~dv[None, :, None, :], -torch.inf).max(dim=-1).values
    rev_masked = best_span.masked_fill(~qv[:, None, :], 0.0)
    scores = rev_masked.sum(dim=-1) / qv.float().sum(dim=-1, keepdim=True)
    need(bool(torch.isfinite(scores).all()), 6)
    return scores


def multipositive_infonce(scores, gold_ids, bank_ids, doc_groups, temperature=0.03):
    """Whole-bank multi-positive InfoNCE (same catalog ID OR same canonical valid-span-set group)."""
    need(scores.ndim == 2 and scores.shape == (len(gold_ids), len(bank_ids)), 6)
    g_ids = torch.as_tensor(gold_ids, device=scores.device, dtype=torch.long)
    b_ids = torch.as_tensor(bank_ids, device=scores.device, dtype=torch.long)
    g_grp = torch.as_tensor(doc_groups[gold_ids], device=scores.device, dtype=torch.long)
    b_grp = torch.as_tensor(doc_groups[bank_ids], device=scores.device, dtype=torch.long)
    need(bool((g_grp >= 0).all()) and bool((b_grp >= 0).all()), 6)
    pos = g_ids[:, None].eq(b_ids[None, :]) | g_grp[:, None].eq(b_grp[None, :])
    need(bool(pos.any(dim=1).all()), 6)
    logits = scores.float() / float(temperature)
    loss = (torch.logsumexp(logits, dim=1) - torch.logsumexp(logits.masked_fill(~pos, -torch.inf), dim=1)).mean()
    need(bool(torch.isfinite(loss)), 6)
    return loss


@torch.inference_mode()
def score_pool_batch(q_proj, q_valid, d_all_proj, d_all_valid, pool_batch):
    """Score [b, W] candidate pool: fail-closed on zero-valid query/doc (FH5), pad (-1) -> -inf."""
    p = torch.as_tensor(pool_batch, device=q_proj.device, dtype=torch.long)
    pool_valid = p >= 0
    safe_idx = p.clamp_min(0)
    d_cand = d_all_proj[safe_idx]
    dv_cand = d_all_valid[safe_idx].bool()
    qv = q_valid.bool()
    need(bool(qv.any(dim=-1).all()) and bool(dv_cand.any(dim=-1)[pool_valid].all()), 6)
    sim = torch.einsum("bvd,bkcd->bkvc", q_proj.float(), d_cand.float())
    span_vals = sim.masked_fill(~dv_cand[:, :, None, :], -torch.inf).max(dim=-1).values
    rev_vals = span_vals.masked_fill(~qv[:, None, :], 0.0)
    scores = rev_vals.sum(dim=-1) / qv.float().sum(dim=-1, keepdim=True)
    scores = scores.masked_fill(~pool_valid, -torch.inf)
    need(bool(torch.isfinite(scores[pool_valid]).all()), 6)
    need(bool(torch.isneginf(scores[~pool_valid]).all()), 6)
    return scores.float()


def reference_frozen_maxsim(q_vecs, q_valid, d_vecs, d_valid):
    """Independent NumPy FP32 unit-normalized frozen MaxSim reference (Zero-B check, FH8)."""
    qf = np.asarray(q_vecs, dtype=np.float32)
    df = np.asarray(d_vecs, dtype=np.float32)
    qv = np.asarray(q_valid, dtype=bool)
    dv = np.asarray(d_valid, dtype=bool)
    need(bool(qv.any(axis=-1).all()) and bool(dv.any(axis=-1).all()), 6)
    qn = np.sqrt(np.maximum((qf * qf).sum(axis=-1, keepdims=True), 1e-12))
    dn = np.sqrt(np.maximum((df * df).sum(axis=-1, keepdims=True), 1e-12))
    qu = (qf / qn) * qv[..., None]
    du = (df / dn) * dv[..., None]
    sim = np.einsum("qvd,mcd->qmvc", qu, du)
    sim = np.where(dv[None, :, None, :], sim, -np.inf)
    best = sim.max(axis=-1)
    best = np.where(qv[:, None, :], best, 0.0)
    return (best.sum(axis=-1) / qv.sum(axis=-1, keepdims=True)).astype(np.float32)


# ---------------------------------------------------------------- alias grouping, eligibility, optimizer, batching
def canonical_alias_groups(doc_vecs, doc_valid):
    """Canonical sorted SET of unique valid frozen F16 span rows (invariant to span order/duplicates).

    Fail-closed (code 7) if any document has zero valid spans (FH5).
    """
    need(isinstance(doc_vecs, np.ndarray) and doc_vecs.ndim == 3 and doc_vecs.dtype == np.float16, 6)
    need(isinstance(doc_valid, np.ndarray) and doc_valid.shape == doc_vecs.shape[:2] and doc_valid.dtype == np.uint8, 7)
    need(bool((doc_valid.sum(axis=1) > 0).all()), 7)
    n, views, _ = doc_vecs.shape
    lookup = {}
    groups = np.empty(n, dtype=np.int32)
    for j in range(n):
        spans = set()
        for c in range(views):
            if doc_valid[j, c] == 1:
                row = doc_vecs[j, c]
                if np.any(row == 0):
                    row = np.where(row == 0, np.float16(0.0), row)
                spans.add(row.tobytes(order="C"))
        need(bool(spans), 7)
        ordered = sorted(spans)
        h = hashlib.sha256(b"|".join([f"valid_set:{len(ordered)}".encode("ascii")] + ordered)).digest()
        gid = lookup.get(h)
        if gid is None:
            gid = len(lookup)
            lookup[h] = gid
        groups[j] = gid
    stats = {
        "catalog_rows": int(n),
        "unique_alias_groups": int(len(lookup)),
        "aliased_catalog_rows": int(n - len(lookup)),
    }
    return groups, stats


def build_fit_eligibility(fit_gold, fit_pool, fit_valid, doc_groups, negatives=7):
    """All-FIT eligible queries with >= 7 unique non-alias clean50 negatives (fail-closed on all-invalid)."""
    n = len(fit_gold)
    need(fit_pool.ndim == 2 and len(fit_pool) == n and fit_valid.shape[0] == n, 7)
    need(bool((fit_valid.sum(axis=1) > 0).all()) and bool((doc_groups >= 0).all()), 7)
    eligible = []
    neg_pools = []
    skip_few = 0
    for i in range(n):
        g = int(fit_gold[i])
        gg = int(doc_groups[g])
        seen = set()
        negs = []
        for raw_p in fit_pool[i]:
            p = int(raw_p)
            if p < 0 or p == g or p in seen or int(doc_groups[p]) == gg:
                continue
            seen.add(p)
            negs.append(p)
        if len(negs) < negatives:
            skip_few += 1
            continue
        eligible.append(i)
        neg_pools.append(np.asarray(negs, dtype=np.int32))
    stats = {
        "total_fit_queries": int(n),
        "eligible_fit_queries": int(len(eligible)),
        "skipped_too_few_negatives": int(skip_few),
    }
    return np.asarray(eligible, dtype=np.int32), neg_pools, stats


class BatchCursor:
    """Wrapping epoch order and negative sampling share the model-init CPU generator."""

    def __init__(self, n_eligible, batch_size, generator=None):
        need(n_eligible >= batch_size > 0, 7)
        self.n = int(n_eligible)
        self.batch_size = int(batch_size)
        self.order = np.empty(0, dtype=np.int32)
        self.pos = 0
        self.generator = torch.default_generator if generator is None else generator

    def next_indices(self):
        while len(self.order) - self.pos < self.batch_size:
            rem = self.order[self.pos:]
            fresh = torch.randperm(self.n, generator=self.generator).numpy().astype(np.int32)
            self.order = np.concatenate([rem, fresh]) if len(rem) else fresh
            self.pos = 0
        idx = self.order[self.pos:self.pos + self.batch_size]
        self.pos += self.batch_size
        return idx

    def state_dict(self):
        return {"n": self.n, "batch_size": self.batch_size, "order": self.order.copy(), "pos": self.pos,
                "generator_state": self.generator.get_state().clone()}

    def load_state_dict(self, st):
        need(st["n"] == self.n and st["batch_size"] == self.batch_size, 7)
        self.order = np.asarray(st["order"], dtype=np.int32).copy()
        self.pos = int(st["pos"])
        self.generator.set_state(st["generator_state"])


def sample_batch_bank(positions, eligible_rows, fit_gold, neg_pools, negatives=7, generator=None):
    q_rows = eligible_rows[positions]
    gold_ids = fit_gold[q_rows].astype(np.int64)
    bank = []
    for pos, g in zip(positions, gold_ids):
        cand = neg_pools[int(pos)]
        chosen = cand[torch.randperm(len(cand), generator=generator)[:negatives].numpy()]
        bank.append(np.r_[int(g), chosen.astype(np.int64)])
    return q_rows, gold_ids, np.concatenate(bank).astype(np.int64)


def optimizer_for(head, lr=1e-3, weight_decay=0.01, warmup=90, updates=900):
    params = [p for p in head.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, foreach=False)
    decay_steps = max(1, updates - warmup)
    def rate(step):
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = min(1.0, float(step - warmup) / float(decay_steps))
        return 0.5 * (1.0 + math.cos(math.pi * prog))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, rate)
    return opt, sched


def build_projectors(head, gpus, device):
    """Two-T4 admission is separate; arithmetic always stays on cuda:0, without DP."""
    return head.q_tower, head.d_tower


def train_step(head, q_proj_fn, d_proj_fn, opt, sched, fit_vecs_t, fit_valid_t, doc_vecs_t, doc_valid_t,
               doc_groups, q_rows, gold_ids, bank_ids, temperature=0.03, clip=1.0):
    """One pure-FP32 update: cuda:0 projections -> global 512-bank score & InfoNCE."""
    head.train()
    opt.zero_grad(set_to_none=True)
    device = next(head.parameters()).device
    q_idx = torch.as_tensor(q_rows, device=device, dtype=torch.long)
    b_idx = torch.as_tensor(bank_ids, device=device, dtype=torch.long)
    qv = fit_valid_t[q_idx]
    dv = doc_valid_t[b_idx]
    qp = q_proj_fn(fit_vecs_t[q_idx], qv)
    dp = d_proj_fn(doc_vecs_t[b_idx], dv)
    scores = score_matrix(qp, qv, dp, dv)
    loss = multipositive_infonce(scores, gold_ids, bank_ids, doc_groups, temperature=temperature)
    loss.backward()
    params = [p for p in head.parameters() if p.requires_grad]
    for p in params:
        need(p.grad is not None and bool(torch.isfinite(p.grad).all()), 6)
    gnorm = float(torch.nn.utils.clip_grad_norm_(params, clip))
    need(math.isfinite(gnorm), 6)
    opt.step()
    sched.step()
    for p in params:
        need(bool(torch.isfinite(p).all()), 6)
    return float(loss.detach().item()), gnorm


def forecast_seconds(profile, updates=900, dev_queries=2000, checkpoints=9, factor=1.5, reserve=300.0):
    need(len(profile["update_seconds"]) == 3 and all(math.isfinite(v) and v > 0 for v in profile["update_seconds"]), 6)
    need(math.isfinite(profile["dev_seconds_per_query"]) and profile["dev_seconds_per_query"] > 0, 6)
    need(math.isfinite(profile["checkpoint_seconds"]) and profile["checkpoint_seconds"] > 0, 6)
    raw = (updates * max(profile["update_seconds"])
           + dev_queries * profile["dev_seconds_per_query"]
           + checkpoints * profile["checkpoint_seconds"])
    return float(factor * raw + reserve)


# ---------------------------------------------------------------- strict input & plan verification (FH2, FH3, FH4, FH5)
def validate_vectors(array, valid, shape, require_first_col=False):
    need(isinstance(array, np.ndarray) and array.shape == shape and array.dtype == np.float16, 7)
    need(isinstance(valid, np.ndarray) and valid.shape == shape[:-1] and valid.dtype == np.uint8, 7)
    need(bool(((valid == 0) | (valid == 1)).all()), 7)
    need(bool((valid.sum(axis=1) > 0).all()), 7)
    if require_first_col:
        need(bool((valid[:, 0] == 1).all()), 7)
    for start in range(0, len(array), 1024):
        block = np.asarray(array[start:start + 1024], dtype=np.float32)
        flags = valid[start:start + 1024].astype(bool)
        need(bool(np.isfinite(block).all()), 6)
        need(not bool(block[~flags].any()), 6)
        norms = np.linalg.norm(block[flags], axis=-1)
        need(bool((np.abs(norms - 1.0) <= NORM_TOL).all()), 6)


def check_plan(plan, views_manifest_sha, prepared_sha, native_dev_pool_sha, gpus):
    check_exact_types(plan, {
        "version": 1, "kind": "frozen_view_metric_head_plan_v1", "signed_by": "PM",
        "source_sha256": sha(__file__),
        "views_kernel": VIEWS_KERNEL, "views_manifest_sha256": VIEWS_MANIFEST_SHA,
        "prepared_sha256": PREPARED_SHA, "native_dev_pool_sha256": NATIVE_DEV_POOL_SHA,
        "protocol": CONFIG,
        "test_used": False, "audit_used": False, "dev_gold_read": False,
        "no_child_csv_or_public_submission": True,
    })
    need(views_manifest_sha == VIEWS_MANIFEST_SHA and prepared_sha == PREPARED_SHA and native_dev_pool_sha == NATIVE_DEV_POOL_SHA, 7)
    fp = plan.get("future_parent")
    check_exact_types(fp, {
        "parent_name": "large_warm_lora", "parent_adapter_sha256": LARGE_ADAPTER_SHA,
        "large_result_sha256": PARENT_LARGE_RESULT_SHA,
        "global_selection_sha256": GLOBAL_SELECTION_RESULT_SHA,
        "selection_policy_sha256": SELECTION_POLICY_SHA,
        "parent_hits": 1500, "accept_only_strict_gain_over": 1500,
        "append_weight": 1.0, "rrf_offset": 30, "configurations": 1,
        "no_current_selection_edits": True,
    })
    res = plan.get("resource")
    check_exact_types(res, {
        "gpu_count": int(gpus), "child_seconds": CHILD_MAX_CAP, "outer_seconds": OUTER_CAP,
        "forecast_factor": 1.5, "reserve_seconds": 300, "paid": False, "no_fallback": True,
    })
    return fp


def check_views_manifest(views_dir, expected_sha, prepared_sha):
    """Hard-pin views2 manifest SHA AND all 3 .npy SHAs + exact byte sizes (FH3)."""
    vdir = Path(views_dir)
    need(expected_sha == VIEWS_MANIFEST_SHA and prepared_sha == PREPARED_SHA, 7)
    m_rec = verify(vdir / "manifest.json", VIEWS_MANIFEST_SHA)
    m = read_json(vdir / "manifest.json")
    check_exact_types(m, {
        "version": 1, "kind": "multiview_evidence_vectors_v1",
        "labels_used": False, "audit_used": False, "test_used": False,
        "training": False, "metrics": False,
    })
    ident = m.get("identity")
    need(isinstance(ident, dict) and m.get("identity_sha256") == signature(ident), 7)
    check_exact_types(ident, {
        "encoder_sha256": ENCODER_SHA, "preparer_sha256": PREPARER_SHA,
        "prepared_sha256": PREPARED_SHA, "sections": ["documents", "fit", "dev"],
    })
    model = ident.get("model")
    need(isinstance(model, dict) and model.get("id") == MODEL_ID and model.get("revision") == MODEL_REVISION, 7)
    check_exact_types(model.get("pins"), {"model.safetensors": MODEL_WEIGHTS_SHA, "config.json": MODEL_CONFIG_SHA})
    arrays = m.get("arrays")
    expected_files = {
        "documents": ("catalog_chunk_vectors.npy", [CATALOG, DOC_VIEWS, DIM]),
        "fit": ("fit_review_vectors.npy", [NFIT, Q_VIEWS, DIM]),
        "dev": ("dev_review_vectors.npy", [NDEV, Q_VIEWS, DIM]),
    }
    need(isinstance(arrays, dict) and set(arrays) == set(expected_files), 3)
    records = {"views/manifest.json": m_rec}
    paths = {"views/manifest.json": vdir / "manifest.json"}
    for split, (fname, shape) in expected_files.items():
        pin_sha, pin_size = VIEWS_FILES[fname]
        rec = arrays[split]
        need(isinstance(rec, dict) and rec.get("file") == fname and rec.get("shape") == shape and rec.get("dtype") == "float16", 7)
        need(rec.get("sha256") == pin_sha, 7)
        p = vdir / fname
        records["views/" + fname] = verify(p, pin_sha, pin_size)
        paths["views/" + fname] = p
    return m, records, paths


def check_prepared_manifest(prepared_dir, expected_sha):
    """Hard-pin multiview_prepared.json + all 3 NPZ files by exact SHA + size without decoding tokens/gold (FH3)."""
    pdir = Path(prepared_dir)
    need(expected_sha == PREPARED_SHA, 7)
    m_rec = verify(pdir / "multiview_prepared.json", PREPARED_SHA, PREPARED_SIZE)
    m = read_json(pdir / "multiview_prepared.json")
    check_exact_types(m, {
        "version": 1, "kind": "multiview_evidence_prepared_v1", "source_sha256": PREPARER_SHA,
        "audit_used": False, "test_used": False, "quality_evaluated": False,
        "gold_injected": False, "model_weights_read": False,
    })
    check_exact_types(m.get("counts"), {"catalog": CATALOG, "fit": NFIT, "dev": NDEV})
    check_exact_types(m.get("pool_policy"), {
        "fit": "parent_clean50", "dev": "parent_incumbent50", "lexical400": "FIT_sparse_first400_only",
    })
    need(m.get("legacy_alignment", {}).get("dev_order_sha256") == DEV_QUERY_LEGACY_SHA, 7)
    inputs = m.get("inputs", {})
    for dname in ("catalog.json", "train_gold.json"):
        need(inputs.get(dname, {}).get("sha256") == DATA_HASHES[dname], 7)
    files = m.get("files")
    need(isinstance(files, dict) and set(files) == set(PREPARED_FILES), 3)
    records = {"prepared/multiview_prepared.json": m_rec}
    paths = {"prepared/multiview_prepared.json": pdir / "multiview_prepared.json"}
    for fname, (pin_sha, pin_size) in PREPARED_FILES.items():
        frec = files[fname]
        need(frec == {"size": pin_size, "sha256": pin_sha}, 7)
        p = pdir / fname
        records["prepared/" + fname] = verify(p, pin_sha, pin_size)
        paths["prepared/" + fname] = p
    return m, records, paths


def load_selected_fit_keys(prepared_dir):
    """Decode ONLY doc view_valid and FIT gold/pool/view_valid (never tokens, text, or DEV)."""
    pdir = Path(prepared_dir)
    with np.load(pdir / "documents.npz", allow_pickle=False) as z:
        need("view_valid" in z.files, 3)
        doc_valid = z["view_valid"].copy()
    with np.load(pdir / "fit.npz", allow_pickle=False) as z:
        need({"gold", "pool", "view_valid"} <= set(z.files), 3)
        fit_gold = z["gold"].copy()
        fit_pool = z["pool"].copy()
        fit_valid = z["view_valid"].copy()
    need(doc_valid.dtype == np.uint8 and doc_valid.shape == (CATALOG, DOC_VIEWS), 7)
    need(fit_gold.dtype == np.int32 and fit_gold.shape == (NFIT,) and bool(((fit_gold >= 0) & (fit_gold < CATALOG)).all()), 7)
    need(fit_pool.dtype == np.int32 and fit_pool.shape == (NFIT, CLEAN_W) and bool(((fit_pool >= -1) & (fit_pool < CATALOG)).all()), 7)
    need(fit_valid.dtype == np.uint8 and fit_valid.shape == (NFIT, Q_VIEWS), 7)
    return doc_valid, fit_gold, fit_pool, fit_valid


def load_selected_dev_keys(prepared_dir, native_dev_pool_path, expected_legacy_dev_order=DEV_QUERY_LEGACY_SHA):
    """Decode ONLY dev.npz['view_valid'] (NEVER dev.npz['gold']!) + native DEV-600 pool & query_ids (FH4)."""
    with np.load(Path(prepared_dir) / "dev.npz", allow_pickle=False) as z:
        need("view_valid" in z.files, 3)
        dev_valid = z["view_valid"].copy()
    with np.load(native_dev_pool_path, allow_pickle=False) as z:
        need({"pool", "query_ids"} <= set(z.files), 3)
        dev_pool = z["pool"].copy()
        query_ids = z["query_ids"].copy()
    need(dev_valid.dtype == np.uint8 and dev_valid.shape == (NDEV, Q_VIEWS), 7)
    need(dev_pool.dtype == np.int32 and dev_pool.shape == (NDEV, DEV_POOL_W), 7)
    need(bool(((dev_pool >= -1) & (dev_pool < CATALOG)).all()), 7)
    valid = dev_pool >= 0
    need(bool((valid.sum(axis=1) >= 10).all()), 7)
    need(all(len(set(row[mask].tolist())) == int(mask.sum()) for row, mask in zip(dev_pool, valid)), 7)
    need(query_ids.ndim == 1 and query_ids.shape == (NDEV,) and query_ids.dtype.kind in "USiu", 7)
    q_list = query_ids.astype(str).tolist()
    need(len(set(q_list)) == NDEV and signature(q_list) == expected_legacy_dev_order, 7)
    return dev_valid, dev_pool, query_ids.astype(str)


# ---------------------------------------------------------------- core training + terminal-before-DEV pipeline
def save_checkpoint(path, head, opt, sched, cursor, step, identity, profile):
    atomic_torch(path, {
        "identity": identity,
        "head": head_state(head),
        "optimizer": opt.state_dict(),
        "scheduler": sched.state_dict(),
        "cursor": cursor.state_dict(),
        "rng": capture_rng(),
        "step": int(step),
        "profile": profile,
    })


def load_checkpoint(path, head, opt, sched, cursor, identity):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    need(ck["identity"] == identity, 7)
    load_head_state(head, ck["head"])
    opt.load_state_dict(ck["optimizer"])
    sched.load_state_dict(ck["scheduler"])
    cursor.load_state_dict(ck["cursor"])
    restore_rng(ck["rng"])
    return int(ck["step"]), ck["profile"]


@torch.inference_mode()
def export_dev_scores(head, q_proj_fn, d_proj_fn, doc_vecs_t, doc_valid_t, dev_vecs, dev_valid, dev_pool,
                      device, chunk=64, clock=None):
    """Project catalog chunks once, then score DEV-600 in chunks; anonymous scores only."""
    head.eval()
    n_docs = len(doc_vecs_t)
    d_all_proj = torch.empty((n_docs, doc_vecs_t.shape[1], doc_vecs_t.shape[2]), device=device, dtype=torch.float32)
    for start in range(0, n_docs, 2048):
        if clock:
            clock.check()
        end = min(n_docs, start + 2048)
        d_all_proj[start:end] = d_proj_fn(doc_vecs_t[start:end], doc_valid_t[start:end])
    n_dev = len(dev_vecs)
    out = np.empty(dev_pool.shape, dtype=np.float32)
    for start in range(0, n_dev, chunk):
        if clock:
            clock.check()
        end = min(n_dev, start + chunk)
        qv_t = torch.as_tensor(dev_valid[start:end], device=device, dtype=torch.bool)
        q_in = torch.as_tensor(dev_vecs[start:end], device=device, dtype=torch.float16)
        qp = q_proj_fn(q_in, qv_t)
        part = score_pool_batch(qp, qv_t, d_all_proj, doc_valid_t, dev_pool[start:end])
        out[start:end] = part.cpu().numpy()
    return out


def execute_training_and_export(
    *, doc_vecs, doc_valid, fit_vecs, fit_valid, fit_gold, fit_pool,
    load_dev_fn, run_dir, identity, rehash_fn,
    device, gpus, max_seconds, cfg=None, production=True,
):
    """Full fail-closed pipeline: alias -> Zero-B -> 3-step profile & reset -> forecast -> train -> terminal -> DEV."""
    c = dict(CONFIG if cfg is None else cfg)
    if production:
        need(c["profile_steps"] == 3 and c["updates"] == 900 and c["batch"] == 64 and c["negatives"] == 7, 7)
    clock = Deadline(max_seconds)
    out = Path(run_dir)
    if out.exists():
        need(out.is_dir() and not out.is_symlink(), 4)
        need(not (out / "dev_receipt.json").exists(), 4)
        existing = {p.name for p in out.iterdir()}
        if existing:
            need((out / "checkpoint_latest.pt").is_file() or (out / "completion.json").is_file(), 4)
    else:
        out.mkdir(parents=True)

    # 1. Alias grouping & FIT eligibility (zero DEV access).
    doc_groups, alias_stats = canonical_alias_groups(doc_vecs, doc_valid)
    eligible, neg_pools, elig_stats = build_fit_eligibility(fit_gold, fit_pool, fit_valid, doc_groups, negatives=c["negatives"])
    min_elig = 15000 if production else c["batch"]
    need(len(eligible) >= min_elig, 7)

    # 2. Initialize model (single seeded RNG: V_q then V_d, then epoch permutations/negatives), optimizer, projectors.
    seed_all(c["seed"])
    generator = torch.Generator(device="cpu").manual_seed(c["seed"])
    head = FrozenViewMetricHead(dim=c["dim"], rank=c["rank"], production=production, generator=generator).to(device)
    q_proj_fn, d_proj_fn = build_projectors(head, gpus, device)
    opt, sched = optimizer_for(head, lr=c["lr"], weight_decay=c["weight_decay"], warmup=c["warmup"], updates=c["updates"])
    cursor = BatchCursor(len(eligible), c["batch"], generator=generator)
    doc_vecs_t = torch.as_tensor(doc_vecs, device=device, dtype=torch.float16)
    doc_valid_t = torch.as_tensor(doc_valid, device=device, dtype=torch.bool)
    fit_vecs_t = torch.as_tensor(fit_vecs, device=device, dtype=torch.float16)
    fit_valid_t = torch.as_tensor(fit_valid, device=device, dtype=torch.bool)

    # 3. Pre-training Zero-B exact baseline check vs independent NumPy reference (FH8).
    with torch.no_grad():
        head.eval()
        zb_q = eligible[:min(16, len(eligible))]
        zb_docs = np.unique(np.concatenate([fit_gold[zb_q], fit_pool[zb_q][fit_pool[zb_q] >= 0]]))[:64].astype(np.int64)
        need(len(zb_docs) > 0, 7)
        qp0 = q_proj_fn(fit_vecs_t[torch.as_tensor(zb_q, device=device)], fit_valid_t[torch.as_tensor(zb_q, device=device)])
        dp0 = d_proj_fn(doc_vecs_t[torch.as_tensor(zb_docs, device=device)], doc_valid_t[torch.as_tensor(zb_docs, device=device)])
        s0 = score_matrix(qp0, fit_valid_t[torch.as_tensor(zb_q, device=device)], dp0, doc_valid_t[torch.as_tensor(zb_docs, device=device)]).cpu().numpy()
        ref0 = reference_frozen_maxsim(fit_vecs[zb_q], fit_valid[zb_q], doc_vecs[zb_docs], doc_valid[zb_docs])
        zero_b_diff = float(np.abs(s0 - ref0).max())
        need(math.isfinite(zero_b_diff) and zero_b_diff <= ZERO_B_TOL, 6)

    ck_path = out / "checkpoint_latest.pt"
    comp_path = out / "completion.json"
    head_path = out / "head_terminal.pt"

    if comp_path.exists():
        comp = read_json(comp_path)
        need(comp.get("identity") == identity and comp.get("updates") == c["updates"], 7)
        verify(head_path, comp["adapter_sha256"])
        load_head_state(head, torch.load(head_path, map_location="cpu", weights_only=True))
    else:
        if ck_path.exists():
            start_step, profile = load_checkpoint(ck_path, head, opt, sched, cursor, identity)
        elif c["profile_steps"] == 0:
            profile = {"discarded": True, "profile_steps": 0, "pristine_param_sha256": param_hash(head), "restored_param_sha256": param_hash(head)}
            start_step = 0
        else:
            # 4. FIT-only 3 discarded profile updates -> exact model/optimizer/scheduler/cursor/RNG reset (FH6)!
            pristine_head = head_state(head)
            pristine_opt = copy.deepcopy(opt.state_dict())
            pristine_sched = copy.deepcopy(sched.state_dict())
            pristine_cursor = cursor.state_dict()
            pristine_rng = capture_rng()
            pristine_sha = param_hash(head)
            upd_times = []
            for pstep in range(1, c["profile_steps"] + 1):
                clock.check()
                t0 = time.perf_counter()
                pos = cursor.next_indices()
                qr, gi, bi = sample_batch_bank(pos, eligible, fit_gold, neg_pools, negatives=c["negatives"], generator=cursor.generator)
                train_step(head, q_proj_fn, d_proj_fn, opt, sched, fit_vecs_t, fit_valid_t,
                           doc_vecs_t, doc_valid_t, doc_groups, qr, gi, bi, temperature=c["temperature"], clip=c["clip"])
                if device.type == "cuda":
                    torch.cuda.synchronize()
                dt = max(time.perf_counter() - t0, 1e-6)
                upd_times.append(dt)
                emit(profile_step=pstep, seconds=round(dt, 4))
            t0 = time.perf_counter()
            n_proxy = min(c["dev_chunk"], len(eligible))
            proxy_q = eligible[:n_proxy]
            proxy_w = min(c["dev_pool_w"], len(doc_vecs))
            proxy_pool = np.broadcast_to(np.arange(proxy_w, dtype=np.int32), (n_proxy, proxy_w)).copy()
            with torch.no_grad():
                head.eval()
                qp_p = q_proj_fn(fit_vecs_t[torch.as_tensor(proxy_q, device=device)], fit_valid_t[torch.as_tensor(proxy_q, device=device)])
                d_sub = d_proj_fn(doc_vecs_t[:proxy_w], doc_valid_t[:proxy_w])
                score_pool_batch(qp_p, fit_valid_t[torch.as_tensor(proxy_q, device=device)], d_sub, doc_valid_t[:proxy_w], proxy_pool)
            if device.type == "cuda":
                torch.cuda.synchronize()
            dev_spq = max((time.perf_counter() - t0) / float(n_proxy), 1e-6)
            t0 = time.perf_counter()
            tmp_ck = out / ".profile_ck.tmp"
            save_checkpoint(tmp_ck, head, opt, sched, cursor, 0, identity, {})
            ck_sec = max(time.perf_counter() - t0, 1e-6)
            tmp_ck.unlink()
            load_head_state(head, pristine_head)
            opt.load_state_dict(pristine_opt)
            sched.load_state_dict(pristine_sched)
            cursor.load_state_dict(pristine_cursor)
            restore_rng(pristine_rng)
            need(param_hash(head) == pristine_sha and len(opt.state) == 0 and sched.last_epoch == 0, 7)
            need(float(head.q_tower.u.detach().abs().max()) == 0.0 and float(head.d_tower.u.detach().abs().max()) == 0.0, 7)
            profile = {
                "update_seconds": upd_times, "dev_seconds_per_query": dev_spq,
                "checkpoint_seconds": ck_sec, "discarded": True,
                "pristine_param_sha256": pristine_sha, "restored_param_sha256": param_hash(head),
            }
            est = forecast_seconds(
                profile, updates=c["updates"], dev_queries=c["ndev"],
                checkpoints=max(1, c["updates"] // c["checkpoint_every"]),
                factor=c["forecast_factor"], reserve=c["reserve_seconds"],
            )
            remaining = max_seconds - clock.elapsed()
            if est > remaining:
                emit(budget_rejected=1, estimated_seconds=round(est, 2), remaining_seconds=round(max(0., remaining), 2))
                raise Error(4)
            start_step = 0

        # 5. Fixed 900 applied FP32 updates (no DEV access, resumable checkpoints).
        last_loss = last_gnorm = 0.0
        for step in range(start_step + 1, c["updates"] + 1):
            try:
                clock.check()
            except BudgetStop:
                save_checkpoint(ck_path, head, opt, sched, cursor, step - 1, identity, profile)
                emit(budget_stop=1, updates=step - 1)
                raise Error(4)
            pos = cursor.next_indices()
            qr, gi, bi = sample_batch_bank(pos, eligible, fit_gold, neg_pools, negatives=c["negatives"], generator=cursor.generator)
            last_loss, last_gnorm = train_step(
                head, q_proj_fn, d_proj_fn, opt, sched, fit_vecs_t, fit_valid_t,
                doc_vecs_t, doc_valid_t, doc_groups, qr, gi, bi, temperature=c["temperature"], clip=c["clip"],
            )
            if step % c["checkpoint_every"] == 0 or step == c["updates"]:
                save_checkpoint(ck_path, head, opt, sched, cursor, step, identity, profile)
                dq, dd = head.delta_frobenius()
                emit(updates=step, loss=round(last_loss, 6), grad_norm=round(last_gnorm, 4),
                     delta_q_frob=round(dq, 5), delta_d_frob=round(dd, 5), elapsed=round(clock.elapsed(), 1))

        # 6. Terminal commit BEFORE opening ANY DEV vector, mask, or pool!
        head.eval().requires_grad_(False)
        atomic_torch(head_path, head_state(head))
        adapter_sha = sha(head_path)
        model_sha = signature({"views_manifest_sha256": identity["views_manifest_sha256"], "adapter_sha256": adapter_sha, "config": c})
        dq, dd = head.delta_frobenius()
        comp = {
            "version": 1, "kind": "frozen_view_metric_head_completion_v1",
            "identity": identity, "adapter_sha256": adapter_sha, "model_sha256": model_sha,
            "updates": c["updates"], "dev_selected": False, "dev_gold_read": False,
            "test_used": False, "audit_used": False,
            "zero_b_max_abs_diff": zero_b_diff,
            "final_loss": last_loss, "final_grad_norm": last_gnorm,
            "delta_q_frob": dq, "delta_d_frob": dd,
            "alias_stats": alias_stats, "eligibility_stats": elig_stats, "profile": profile,
        }
        atomic_json(comp_path, comp)

    # 7. DEV export ONLY AFTER completion.json + head_terminal.pt are committed (dev.npz['gold'] NEVER read!).
    dev_vecs, dev_valid, dev_pool, dev_query_ids = load_dev_fn()
    validate_vectors(dev_vecs, dev_valid, (c["ndev"], c["query_views"], c["dim"]), require_first_col=False)
    scores = export_dev_scores(
        head, q_proj_fn, d_proj_fn, doc_vecs_t, doc_valid_t, dev_vecs, dev_valid, dev_pool,
        device, chunk=c["dev_chunk"], clock=clock,
    )
    rehash_fn()
    adapter_sha = comp["adapter_sha256"]
    model_sha = comp["model_sha256"]
    scoring_cfg = {
        **identity, "adapter_sha256": adapter_sha, "model_sha256": model_sha,
        "applied_updates": c["updates"], "terminal_only": True, "dev_gold_read": False,
        "selection_biased_dev": True, "split": "dev",
    }
    # Frozen 7-key DEV export ABI (FH4): includes query_ids + data_hashes_json.
    scores_path = out / "dev_scores.npz"
    atomic_npz(
        scores_path,
        pool=dev_pool.astype(np.int32),
        scores=scores.astype(np.float32),
        query_ids=np.asarray(dev_query_ids),
        checkpoint_sha256=np.array(adapter_sha),
        model_sha256=np.array(model_sha),
        scoring_config_json=np.array(json.dumps(scoring_cfg, sort_keys=True)),
        data_hashes_json=np.array(json.dumps(DATA_HASHES, sort_keys=True)),
    )
    dev_receipt = {
        "version": 1, "kind": "frozen_view_metric_head_dev_receipt_v1",
        "identity": signature(identity), "adapter_sha256": adapter_sha, "model_sha256": model_sha,
        "completion_sha256": sha(comp_path), "file": record(scores_path),
        "rows": int(len(dev_pool)), "pool_width": int(dev_pool.shape[1]),
        "dev_gold_read": False, "test_used": False, "audit_used": False,
        "csv_created": False, "public_submission": False, "complete": True,
    }
    atomic_json(out / "dev_receipt.json", dev_receipt)
    emit(dev_complete=1, rows=int(len(dev_pool)))
    return comp, dev_receipt


def run(args):
    need(args.gpus == 2 and 0 < args.max_seconds <= CHILD_MAX_CAP, 2)
    need(torch.cuda.is_available() and torch.cuda.device_count() == 2
         and all("T4" in torch.cuda.get_device_name(i) for i in range(2)), 5)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for h in (args.views_manifest_sha, args.prepared_sha, args.native_dev_pool_sha, args.plan_sha):
        need(valid_sha(h), 2)
    need(args.views_manifest_sha == VIEWS_MANIFEST_SHA and args.prepared_sha == PREPARED_SHA and args.native_dev_pool_sha == NATIVE_DEV_POOL_SHA, 7)

    # 1. Pre-hash plan, hard-pinned views2 manifest + 3 .npy files, prepared manifest + 3 .npz files, native DEV-600 pool.
    records = {}
    source_paths = {}
    own_path = Path(__file__).resolve()
    own_sha = sha(own_path)
    records["source/" + own_path.name] = record(own_path)
    source_paths["source/" + own_path.name] = own_path
    records["plan.json"] = verify(args.plan, args.plan_sha)
    source_paths["plan.json"] = Path(args.plan)
    plan = read_json(args.plan)
    future_parent = check_plan(plan, args.views_manifest_sha, args.prepared_sha, args.native_dev_pool_sha, args.gpus)
    views_m, v_recs, v_paths = check_views_manifest(args.views_dir, args.views_manifest_sha, args.prepared_sha)
    prep_m, p_recs, p_paths = check_prepared_manifest(args.prepared_dir, args.prepared_sha)
    records.update(v_recs); source_paths.update(v_paths)
    records.update(p_recs); source_paths.update(p_paths)
    records["native_dev_pool.npz"] = verify(args.native_dev_pool, NATIVE_DEV_POOL_SHA, NATIVE_DEV_POOL_SIZE)
    source_paths["native_dev_pool.npz"] = Path(args.native_dev_pool)

    # 2. Load ONLY FIT/document vectors & selected NPZ keys (doc view_valid, FIT gold/pool/view_valid).
    doc_valid, fit_gold, fit_pool, fit_valid = load_selected_fit_keys(args.prepared_dir)
    doc_vecs = np.load(v_paths["views/catalog_chunk_vectors.npy"], allow_pickle=False)
    fit_vecs = np.load(v_paths["views/fit_review_vectors.npy"], allow_pickle=False)
    validate_vectors(doc_vecs, doc_valid, (CATALOG, DOC_VIEWS, DIM), require_first_col=True)
    validate_vectors(fit_vecs, fit_valid, (NFIT, Q_VIEWS, DIM), require_first_col=False)
    need(int(doc_valid.sum()) == int(views_m["arrays"]["documents"]["valid_views"]), 7)
    need(int(fit_valid.sum()) == int(views_m["arrays"]["fit"]["valid_views"]), 7)

    identity = {
        "version": 1, "kind": CONFIG["kind"], "code_sha256": own_sha,
        "plan_sha256": args.plan_sha, "config": CONFIG,
        "views_kernel": VIEWS_KERNEL, "views_manifest_sha256": VIEWS_MANIFEST_SHA,
        "views_identity_sha256": views_m["identity_sha256"],
        "prepared_sha256": PREPARED_SHA, "preparer_sha256": PREPARER_SHA,
        "encoder_sha256": ENCODER_SHA, "native_dev_pool_sha256": NATIVE_DEV_POOL_SHA,
        "future_parent": future_parent,
        "gpus": int(args.gpus), "devices": [torch.cuda.get_device_name(i) for i in range(args.gpus)],
        "active_gpu_count": 1, "projection_device": "cuda:0", "data_parallel": False,
        "torch": torch.__version__, "cuda": torch.version.cuda, "precision": "fp32",
        "max_seconds": int(args.max_seconds),
    }

    def load_dev_fn():
        dev_valid, dev_pool, dev_query_ids = load_selected_dev_keys(args.prepared_dir, args.native_dev_pool, DEV_QUERY_LEGACY_SHA)
        dev_vecs = np.load(v_paths["views/dev_review_vectors.npy"], allow_pickle=False)
        need(int(dev_valid.sum()) == int(views_m["arrays"]["dev"]["valid_views"]), 7)
        return dev_vecs, dev_valid, dev_pool, dev_query_ids

    def rehash_fn():
        for key, rec in records.items():
            need(verify(source_paths[key], rec["sha256"], rec["size"]) == rec, 7)

    cfg = {**CONFIG, "ndev": NDEV, "dev_pool_w": DEV_POOL_W}
    execute_training_and_export(
        doc_vecs=doc_vecs, doc_valid=doc_valid, fit_vecs=fit_vecs, fit_valid=fit_valid,
        fit_gold=fit_gold, fit_pool=fit_pool, load_dev_fn=load_dev_fn,
        run_dir=args.run_dir, identity=identity, rehash_fn=rehash_fn,
        device=torch.device("cuda:0"), gpus=args.gpus, max_seconds=args.max_seconds,
        cfg=cfg, production=True,
    )


# ---------------------------------------------------------------- fabricated CPU self-test
def self_test():
    torch.set_num_threads(1)
    checks = 0
    def check(ok):
        nonlocal checks
        need(ok, 99)
        checks += 1
    def fails(fn, code):
        nonlocal checks
        try:
            fn()
        except Error as e:
            need(e.code == code, 99)
        else:
            need(False, 99)
        checks += 1

    rng = np.random.default_rng(7)
    def unit_f16(shape):
        x = rng.standard_normal(shape).astype(np.float32)
        x /= np.linalg.norm(x, axis=-1, keepdims=True)
        return x.astype(np.float16)

    # 1. FH1 & FH7: production param count (49,152), V shape [16, 768], exact 1/sqrt(768) bound, V_q != V_d, Zero-B!
    seed_all(42)
    prod_head = FrozenViewMetricHead(dim=DIM, rank=RANK, production=True)
    check(sum(p.numel() for p in prod_head.parameters()) == 49152)
    check(prod_head.q_tower.v.shape == (RANK, DIM) and prod_head.q_tower.u.shape == (DIM, RANK))
    check(prod_head.d_tower.v.shape == (RANK, DIM) and prod_head.d_tower.u.shape == (DIM, RANK))
    bound = 1.0 / math.sqrt(DIM)
    check(float(prod_head.q_tower.v.detach().abs().max()) <= bound + 1e-6)
    check(float(prod_head.d_tower.v.detach().abs().max()) <= bound + 1e-6)
    check(not torch.equal(prod_head.q_tower.v.detach(), prod_head.d_tower.v.detach()))
    check(float(prod_head.q_tower.u.detach().abs().max()) == 0.0 and float(prod_head.d_tower.u.detach().abs().max()) == 0.0)
    # Verify unit-vector projection ||q V^T|| matches LoRA scale (~0.083, NOT 0.564)!
    q_probe = torch.nn.functional.normalize(torch.randn(128, DIM), dim=-1)
    mean_qv = float((q_probe @ prod_head.q_tower.v.detach().T).norm(dim=-1).mean())
    check(0.05 < mean_qv < 0.15)
    del prod_head
    # ONE private CPU generator: exact Vq,Vd draws then permutation/negatives;
    # unrelated global NumPy/Torch draws cannot perturb it. Cursor persists it.
    private = torch.Generator(device="cpu").manual_seed(42)
    reference = torch.Generator(device="cpu").manual_seed(42)
    state_before = torch.get_rng_state().clone()
    isolated = FrozenViewMetricHead(generator=private)
    expected_q = torch.empty(RANK, DIM); expected_d = torch.empty(RANK, DIM)
    nn.init.kaiming_uniform_(expected_q, a=math.sqrt(5), generator=reference)
    nn.init.kaiming_uniform_(expected_d, a=math.sqrt(5), generator=reference)
    check(torch.equal(isolated.q_tower.v, expected_q) and torch.equal(isolated.d_tower.v, expected_d)
          and torch.equal(private.get_state(), reference.get_state()) and torch.equal(state_before, torch.get_rng_state()))
    isolated_cursor = BatchCursor(32, 8, generator=private)
    saved_cursor = isolated_cursor.state_dict()
    fake_eligible = np.arange(32, dtype=np.int32)
    fake_negatives = [np.arange(32, 48, dtype=np.int32) for _ in range(32)]
    positions = isolated_cursor.next_indices()
    bank1 = sample_batch_bank(positions, fake_eligible, fake_eligible, fake_negatives, generator=private)[2]
    state_after = private.get_state().clone()
    np.random.random(11); torch.rand(13)
    isolated_cursor.load_state_dict(saved_cursor)
    positions2 = isolated_cursor.next_indices()
    bank2 = sample_batch_bank(positions2, fake_eligible, fake_eligible, fake_negatives, generator=private)[2]
    check(np.array_equal(positions, positions2) and np.array_equal(bank1, bank2)
          and torch.equal(private.get_state(), state_after) and "generator_state" in saved_cursor)
    q1, d1 = build_projectors(isolated, 1, torch.device("cpu"))
    q2, d2 = build_projectors(isolated, 2, torch.device("cpu"))
    check(q1 is q2 is isolated.q_tower and d1 is d2 is isolated.d_tower)
    del isolated

    # 2. Canonical-SET alias grouping: span permutation & duplicate invariance + FH5 fail-closed on all-invalid!
    u, v, w = unit_f16((16,)), unit_f16((16,)), unit_f16((16,))
    z0 = np.zeros(16, dtype=np.float16)
    zneg = np.full(16, np.float16(-0.0), dtype=np.float16)
    alias_vecs = np.stack([
        np.stack([u, v, z0]),      # 0: {u, v}
        np.stack([v, u, z0]),      # 1: {v, u} == {u, v} (permuted)
        np.stack([u, v, u]),       # 2: {u, v, u} == {u, v} (duplicated valid)
        np.stack([u, z0, z0]),     # 3: {u} != {u, v}
        np.stack([w, zneg, z0]),   # 4: {w, -0.0}
        np.stack([w, z0, z0]),     # 5: {w, +0.0}
    ])
    alias_valid = np.array([[1, 1, 0], [1, 1, 0], [1, 1, 1], [1, 0, 0], [1, 1, 0], [1, 1, 0]], dtype=np.uint8)
    grps, astats = canonical_alias_groups(alias_vecs, alias_valid)
    check(grps[0] == grps[1] == grps[2] >= 0 and grps[3] != grps[0] and grps[4] == grps[5] >= 0)
    check(astats["unique_alias_groups"] == 3 and astats["aliased_catalog_rows"] == 3)
    # FH5: all-invalid document row MUST refuse (code 7) in canonical_alias_groups AND validate_vectors!
    bad_av = alias_valid.copy(); bad_av[3] = 0
    fails(lambda: canonical_alias_groups(alias_vecs, bad_av), 7)
    fails(lambda: validate_vectors(alias_vecs, bad_av, alias_vecs.shape), 7)

    # 3. Verify mean/max scorer is literally bit-invariant across canonical aliases (rows 0, 1, 2) for arbitrary W_q, W_d!
    seed_all(42)
    tiny_head = FrozenViewMetricHead(dim=16, rank=4, production=False)
    with torch.no_grad():
        tiny_head.q_tower.u.normal_(0, 0.2)
        tiny_head.d_tower.u.normal_(0, 0.2)
    q_syn = unit_f16((3, 5, 16))
    q_val_syn = np.array([[1, 0, 1, 0, 0], [1, 1, 1, 1, 1], [0, 0, 1, 0, 0]], dtype=np.uint8)
    q_syn[q_val_syn == 0] = 0.0
    qp = tiny_head.q_tower(torch.as_tensor(q_syn), torch.as_tensor(q_val_syn, dtype=torch.bool))
    dp = tiny_head.d_tower(torch.as_tensor(alias_vecs[:4]), torch.as_tensor(alias_valid[:4], dtype=torch.bool))
    sc_alias = score_matrix(qp, torch.as_tensor(q_val_syn, dtype=torch.bool), dp, torch.as_tensor(alias_valid[:4], dtype=torch.bool))
    check(torch.allclose(sc_alias[:, 0], sc_alias[:, 1], atol=1e-6) and torch.allclose(sc_alias[:, 0], sc_alias[:, 2], atol=1e-6))

    # 4. Masking & pad checks (FH5): negative valid cosine beats invalid 0.0 chunk; pad -> -inf; all-invalid refuses (code 6)!
    q_neg = torch.zeros((1, 5, 4), dtype=torch.float32)
    q_neg[0, 0] = torch.tensor([1.0, 0.0, 0.0, 0.0])
    qv_neg = torch.tensor([[1, 0, 0, 0, 0]], dtype=torch.bool)
    d_neg = torch.zeros((2, 3, 4), dtype=torch.float32)
    d_neg[0, 0] = torch.tensor([-1.0, 0.0, 0.0, 0.0])  # cosine -1.0; chunks 1,2 invalid (0.0)
    d_neg[1, 0] = torch.tensor([0.5, 0.0, 0.0, 0.0])
    dv_neg = torch.tensor([[1, 0, 0], [1, 0, 0]], dtype=torch.bool)
    sp_neg = score_pool_batch(q_neg, qv_neg, d_neg, dv_neg, np.array([[0, 1, -1]], dtype=np.int32))
    check(abs(float(sp_neg[0, 0]) - (-1.0)) < 1e-6 and abs(float(sp_neg[0, 1]) - 0.5) < 1e-6 and torch.isneginf(sp_neg[0, 2]))
    # Zero-valid query or doc refuses (code 6; no dead -2.0 floor!).
    fails(lambda: score_pool_batch(q_neg, torch.zeros_like(qv_neg), d_neg, dv_neg, np.array([[0, 1, -1]], dtype=np.int32)), 6)
    fails(lambda: score_pool_batch(q_neg, qv_neg, d_neg, torch.tensor([[0, 0, 0], [1, 0, 0]], dtype=torch.bool), np.array([[0, 1, -1]], dtype=np.int32)), 6)

    # 5. Zero-B exact parity + Step-1 nonzero U grad (V grad == 0) + Step-2 nonzero U & V grad + NaN-free zero-view backward!
    seed_all(42)
    dim_t, rank_t, n_cat_t, n_fit_t, n_dev_t = 16, 4, 80, 32, 10
    d_vecs = unit_f16((n_cat_t, DOC_VIEWS, dim_t))
    d_val = np.ones((n_cat_t, DOC_VIEWS), dtype=np.uint8)
    d_val[:20, 2] = 0; d_val[:8, 1:] = 0
    d_vecs[d_val == 0] = 0.0
    # Make doc 1 a permuted-span alias of doc 0.
    d_vecs[1, 0], d_vecs[1, 1], d_vecs[1, 2] = d_vecs[0, 1].copy(), d_vecs[0, 0].copy(), 0.0
    d_val[1] = [1, 1, 0]; d_val[0] = [1, 1, 0]; d_vecs[0, 2] = 0.0
    f_vecs = unit_f16((n_fit_t, Q_VIEWS, dim_t))
    f_val = np.ones((n_fit_t, Q_VIEWS), dtype=np.uint8)
    f_val[::2, 3:] = 0
    f_vecs[f_val == 0] = 0.0
    f_gold = np.arange(n_fit_t, dtype=np.int32)
    f_pool = np.stack([rng.choice(n_cat_t, 20, replace=False) for _ in range(n_fit_t)]).astype(np.int32)
    f_pool[0, 0] = 1  # alias of gold 0 inside clean50 -> excluded from negatives!

    d_grps, _ = canonical_alias_groups(d_vecs, d_val)
    check(d_grps[0] == d_grps[1] >= 0)
    elig, negs, estats = build_fit_eligibility(f_gold, f_pool, f_val, d_grps, negatives=7)
    check(len(elig) == n_fit_t and estats["skipped_too_few_negatives"] == 0 and 1 not in negs[0])

    head_g = FrozenViewMetricHead(dim=dim_t, rank=rank_t, production=False)
    opt_g, sched_g = optimizer_for(head_g, lr=1e-3, weight_decay=0.01, warmup=2, updates=10)
    qp_z = head_g.q_tower(torch.as_tensor(f_vecs[:8]), torch.as_tensor(f_val[:8], dtype=torch.bool))
    dp_z = head_g.d_tower(torch.as_tensor(d_vecs[:16]), torch.as_tensor(d_val[:16], dtype=torch.bool))
    sc_z = score_matrix(qp_z, torch.as_tensor(f_val[:8], dtype=torch.bool), dp_z, torch.as_tensor(d_val[:16], dtype=torch.bool)).detach().numpy()
    ref_z = reference_frozen_maxsim(f_vecs[:8], f_val[:8], d_vecs[:16], d_val[:16])
    check(float(np.abs(sc_z - ref_z).max()) <= ZERO_B_TOL)

    b_rows = elig[:8]
    b_gold = f_gold[b_rows].astype(np.int64)
    b_bank = np.concatenate([np.r_[int(g), negs[int(i)][:7].astype(np.int64)] for i, g in enumerate(b_gold)]).astype(np.int64)
    b_bank[-1] = 1  # alias of gold 0 inside bank -> multi-positive!
    opt_g.zero_grad(set_to_none=True)
    qp1 = head_g.q_tower(torch.as_tensor(f_vecs[b_rows]), torch.as_tensor(f_val[b_rows], dtype=torch.bool))
    dp1 = head_g.d_tower(torch.as_tensor(d_vecs[b_bank]), torch.as_tensor(d_val[b_bank], dtype=torch.bool))
    l1 = multipositive_infonce(score_matrix(qp1, torch.as_tensor(f_val[b_rows], dtype=torch.bool), dp1, torch.as_tensor(d_val[b_bank], dtype=torch.bool)),
                               b_gold, b_bank, d_grps, temperature=0.03)
    l1.backward()
    check(bool(torch.isfinite(head_g.q_tower.u.grad).all()) and bool(torch.isfinite(head_g.d_tower.u.grad).all()))
    check(float(head_g.q_tower.u.grad.abs().max()) > 1e-6 and float(head_g.d_tower.u.grad.abs().max()) > 1e-6)
    check(float(head_g.q_tower.v.grad.abs().max()) == 0.0 and float(head_g.d_tower.v.grad.abs().max()) == 0.0)
    opt_g.step(); sched_g.step()

    opt_g.zero_grad(set_to_none=True)
    qp2 = head_g.q_tower(torch.as_tensor(f_vecs[b_rows]), torch.as_tensor(f_val[b_rows], dtype=torch.bool))
    dp2 = head_g.d_tower(torch.as_tensor(d_vecs[b_bank]), torch.as_tensor(d_val[b_bank], dtype=torch.bool))
    l2 = multipositive_infonce(score_matrix(qp2, torch.as_tensor(f_val[b_rows], dtype=torch.bool), dp2, torch.as_tensor(d_val[b_bank], dtype=torch.bool)),
                               b_gold, b_bank, d_grps, temperature=0.03)
    l2.backward()
    check(all(float(p.grad.abs().max()) > 1e-6 and bool(torch.isfinite(p.grad).all()) for p in head_g.parameters()))

    # 6. Full-bank gradient reference + finite-difference + simulated 2-GPU DP split vs local half-bank!
    saved_grads = {n: p.grad.detach().clone() for n, p in head_g.named_parameters()}
    def ref_full_bank_loss(head_mod):
        qf = torch.as_tensor(f_vecs[b_rows], dtype=torch.float32)
        qv = torch.as_tensor(f_val[b_rows], dtype=torch.bool)
        df = torch.as_tensor(d_vecs[b_bank], dtype=torch.float32)
        dv = torch.as_tensor(d_val[b_bank], dtype=torch.bool)
        qp_r = head_mod.q_tower(qf, qv)
        dp_r = head_mod.d_tower(df, dv)
        losses = []
        for qi in range(len(b_rows)):
            v_idx = torch.nonzero(qv[qi], as_tuple=False).squeeze(-1)
            row_scores = []
            for bi in range(len(b_bank)):
                c_idx = torch.nonzero(dv[bi], as_tuple=False).squeeze(-1)
                mat = qp_r[qi, v_idx] @ dp_r[bi, c_idx].T
                row_scores.append(mat.max(dim=-1).values.mean())
            logits = torch.stack(row_scores) / 0.03
            pos_mask = torch.tensor([(b_bank[bi] == b_gold[qi]) or (d_grps[b_bank[bi]] == d_grps[b_gold[qi]]) for bi in range(len(b_bank))], dtype=torch.bool)
            losses.append(torch.logsumexp(logits, dim=0) - torch.logsumexp(logits[pos_mask], dim=0))
        return torch.stack(losses).mean()

    head_ref = copy.deepcopy(head_g)
    head_ref.zero_grad(set_to_none=True)
    l_ref = ref_full_bank_loss(head_ref)
    l_ref.backward()
    check(abs(float(l_ref.detach()) - float(l2.detach())) < 1e-5)
    for n, p in head_ref.named_parameters():
        check(float((p.grad - saved_grads[n]).abs().max()) < 1e-4)
    eps = 1e-3
    for pname, idx in (("q_tower.u", (0, 0)), ("d_tower.v", (1, 1))):
        p_t = dict(head_ref.named_parameters())[pname]
        with torch.no_grad():
            orig = float(p_t[idx])
            p_t[idx] = orig + eps; lp = float(ref_full_bank_loss(head_ref))
            p_t[idx] = orig - eps; lm = float(ref_full_bank_loss(head_ref))
            p_t[idx] = orig
        fd = (lp - lm) / (2.0 * eps)
        check(abs(fd - float(saved_grads[pname][idx])) < 5e-3 * max(1.0, abs(fd)))

    head_dp_sim = copy.deepcopy(head_g)
    head_dp_sim.zero_grad(set_to_none=True)
    half = len(b_rows) // 2
    half_b = len(b_bank) // 2
    def split2(tower, x, v):
        m = len(x) // 2
        return torch.cat([tower(x[:m], v[:m]), tower(x[m:], v[m:])], dim=0)
    qp_dp = split2(head_dp_sim.q_tower, torch.as_tensor(f_vecs[b_rows]), torch.as_tensor(f_val[b_rows], dtype=torch.bool))
    dp_dp = split2(head_dp_sim.d_tower, torch.as_tensor(d_vecs[b_bank]), torch.as_tensor(d_val[b_bank], dtype=torch.bool))
    l_dp = multipositive_infonce(score_matrix(qp_dp, torch.as_tensor(f_val[b_rows], dtype=torch.bool),
                                              dp_dp, torch.as_tensor(d_val[b_bank], dtype=torch.bool)),
                                 b_gold, b_bank, d_grps, temperature=0.03)
    l_dp.backward()
    check(abs(float(l_dp.detach()) - float(l2.detach())) < 1e-6)
    for n, p in head_dp_sim.named_parameters():
        check(float((p.grad - saved_grads[n]).abs().max()) < 1e-5)
    l_h1 = multipositive_infonce(score_matrix(qp2[:half], torch.as_tensor(f_val[b_rows[:half]], dtype=torch.bool),
                                              dp2[:half_b], torch.as_tensor(d_val[b_bank[:half_b]], dtype=torch.bool)),
                                 b_gold[:half], b_bank[:half_b], d_grps, temperature=0.03)
    l_h2 = multipositive_infonce(score_matrix(qp2[half:], torch.as_tensor(f_val[b_rows[half:]], dtype=torch.bool),
                                              dp2[half_b:], torch.as_tensor(d_val[b_bank[half_b:]], dtype=torch.bool)),
                                 b_gold[half:], b_bank[half_b:], d_grps, temperature=0.03)
    check(abs(float(0.5 * (l_h1.detach() + l_h2.detach())) - float(l2.detach())) > 1e-3)

    # 7. End-to-end profile-reset, budget refusal, resume bit-parity, DEV-after-terminal spy, FH4 7-key ABI, & poisoned-key proof!
    dev_vecs = unit_f16((n_dev_t, Q_VIEWS, dim_t))
    dev_val = np.ones((n_dev_t, Q_VIEWS), dtype=np.uint8)
    dev_val[0, 4] = 0; dev_vecs[dev_val == 0] = 0.0
    dev_pool = np.stack([np.r_[rng.choice(n_cat_t, 14, replace=False), -1, -1] for _ in range(n_dev_t)]).astype(np.int32)
    dev_qids = np.array([f"syn_dev_q_{i:03d}" for i in range(n_dev_t)])
    syn_dev_legacy = signature(dev_qids.tolist())
    syn_cfg = {
        **CONFIG, "dim": dim_t, "rank": rank_t, "batch": 8, "negatives": 7, "bank_size": 64,
        "updates": 6, "warmup": 2, "checkpoint_every": 3, "dev_chunk": 4,
        "ndev": n_dev_t, "dev_pool_w": 16, "reserve_seconds": 0.0,
    }
    syn_ident = {"kind": CONFIG["kind"], "views_manifest_sha256": VIEWS_MANIFEST_SHA, "syn": 1}

    with tempfile.TemporaryDirectory(prefix="fv_head_syn_") as td, contextlib.redirect_stdout(io.StringIO()):
        td = Path(td)
        dev_calls = []
        def load_dev_spy():
            dev_calls.append(((run1 / "completion.json").is_file(), (run1 / "head_terminal.pt").is_file()))
            return dev_vecs, dev_val, dev_pool, dev_qids

        run1 = td / "run1"
        comp1, rec1 = execute_training_and_export(
            doc_vecs=d_vecs, doc_valid=d_val, fit_vecs=f_vecs, fit_valid=f_val,
            fit_gold=f_gold, fit_pool=f_pool, load_dev_fn=load_dev_spy,
            run_dir=run1, identity=syn_ident, rehash_fn=lambda: None,
            device=torch.device("cpu"), gpus=1, max_seconds=600.0, cfg=syn_cfg, production=False,
        )
        check(dev_calls == [(True, True)] and comp1["updates"] == 6 and comp1["dev_gold_read"] is False)
        check(rec1["complete"] is True and rec1["dev_gold_read"] is False)
        check(comp1["profile"]["pristine_param_sha256"] == comp1["profile"]["restored_param_sha256"])
        # FH4: verify exact 7-key DEV export ABI (including query_ids + data_hashes_json)!
        with np.load(run1 / "dev_scores.npz", allow_pickle=False) as z1:
            check(set(z1.files) == EXPORT_KEYS)
            check(z1["query_ids"].astype(str).tolist() == dev_qids.tolist())
            check(json.loads(str(z1["data_hashes_json"])) == DATA_HASHES)
            check(str(z1["checkpoint_sha256"]) == comp1["adapter_sha256"] and str(z1["model_sha256"]) == comp1["model_sha256"])

        junk = td / "junk"; junk.mkdir(); (junk / "foreign.txt").write_text("x", encoding="utf-8")
        fails(lambda: execute_training_and_export(
            doc_vecs=d_vecs, doc_valid=d_val, fit_vecs=f_vecs, fit_valid=f_val,
            fit_gold=f_gold, fit_pool=f_pool, load_dev_fn=lambda: (dev_vecs, dev_val, dev_pool, dev_qids),
            run_dir=junk, identity=syn_ident, rehash_fn=lambda: None,
            device=torch.device("cpu"), gpus=1, max_seconds=600.0, cfg=syn_cfg, production=False,
        ), 4)
        fails(lambda: execute_training_and_export(
            doc_vecs=d_vecs, doc_valid=d_val, fit_vecs=f_vecs, fit_valid=f_val,
            fit_gold=f_gold, fit_pool=f_pool, load_dev_fn=load_dev_spy,
            run_dir=run1, identity=syn_ident, rehash_fn=lambda: None,
            device=torch.device("cpu"), gpus=1, max_seconds=600.0, cfg=syn_cfg, production=False,
        ), 4)

        # Profile-reset proof: 3 discarded profile steps -> BIT-IDENTICAL terminal weights & DEV scores to 0-profile run!
        run_np = td / "run_noprof"
        comp_np, _ = execute_training_and_export(
            doc_vecs=d_vecs, doc_valid=d_val, fit_vecs=f_vecs, fit_valid=f_val,
            fit_gold=f_gold, fit_pool=f_pool, load_dev_fn=lambda: (dev_vecs, dev_val, dev_pool, dev_qids),
            run_dir=run_np, identity=syn_ident, rehash_fn=lambda: None,
            device=torch.device("cpu"), gpus=1, max_seconds=600.0, cfg={**syn_cfg, "profile_steps": 0}, production=False,
        )
        check(comp_np["adapter_sha256"] == comp1["adapter_sha256"])
        with np.load(run1 / "dev_scores.npz", allow_pickle=False) as z1, np.load(run_np / "dev_scores.npz", allow_pickle=False) as z2:
            check(np.array_equal(z1["scores"].view(np.uint32), z2["scores"].view(np.uint32)))

        # Rehash tamper failure before DEV publish leaves zero dev_scores.npz / dev_receipt.json!
        run_rh = td / "run_rehash_fail"
        def bad_rehash():
            raise Error(7)
        fails(lambda: execute_training_and_export(
            doc_vecs=d_vecs, doc_valid=d_val, fit_vecs=f_vecs, fit_valid=f_val,
            fit_gold=f_gold, fit_pool=f_pool, load_dev_fn=lambda: (dev_vecs, dev_val, dev_pool, dev_qids),
            run_dir=run_rh, identity=syn_ident, rehash_fn=bad_rehash,
            device=torch.device("cpu"), gpus=1, max_seconds=600.0, cfg={**syn_cfg, "profile_steps": 0}, production=False,
        ), 7)
        check(not (run_rh / "dev_scores.npz").exists() and not (run_rh / "dev_receipt.json").exists())

        # Resume parity proof: interrupt at step 3, resume -> BIT-IDENTICAL to run1; changed identity refuses (code 7)!
        run_res = td / "run_res"; run_res.mkdir()
        orig_check = Deadline.check
        calls_dl = {"n": 0}
        def stop_at_step4(self):
            calls_dl["n"] += 1
            if calls_dl["n"] == 7:
                raise BudgetStop
        Deadline.check = stop_at_step4
        dev_called_early = []
        try:
            fails(lambda: execute_training_and_export(
                doc_vecs=d_vecs, doc_valid=d_val, fit_vecs=f_vecs, fit_valid=f_val,
                fit_gold=f_gold, fit_pool=f_pool, load_dev_fn=lambda: dev_called_early.append(1) or (dev_vecs, dev_val, dev_pool, dev_qids),
                run_dir=run_res, identity=syn_ident, rehash_fn=lambda: None,
                device=torch.device("cpu"), gpus=1, max_seconds=600.0, cfg=syn_cfg, production=False,
            ), 4)
        finally:
            Deadline.check = orig_check
        check(dev_called_early == [] and (run_res / "checkpoint_latest.pt").is_file() and not (run_res / "completion.json").exists())
        fails(lambda: execute_training_and_export(
            doc_vecs=d_vecs, doc_valid=d_val, fit_vecs=f_vecs, fit_valid=f_val,
            fit_gold=f_gold, fit_pool=f_pool, load_dev_fn=lambda: (dev_vecs, dev_val, dev_pool, dev_qids),
            run_dir=run_res, identity={**syn_ident, "syn": 2}, rehash_fn=lambda: None,
            device=torch.device("cpu"), gpus=1, max_seconds=600.0, cfg=syn_cfg, production=False,
        ), 7)
        comp_r, _ = execute_training_and_export(
            doc_vecs=d_vecs, doc_valid=d_val, fit_vecs=f_vecs, fit_valid=f_val,
            fit_gold=f_gold, fit_pool=f_pool, load_dev_fn=lambda: (dev_vecs, dev_val, dev_pool, dev_qids),
            run_dir=run_res, identity=syn_ident, rehash_fn=lambda: None,
            device=torch.device("cpu"), gpus=1, max_seconds=600.0, cfg=syn_cfg, production=False,
        )
        check(comp_r["adapter_sha256"] == comp1["adapter_sha256"])

        # Forecast budget rejection (reserve_seconds=500 > max_seconds=100 -> code 4 before training or DEV!).
        run_rej = td / "run_rej"
        dev_rej = []
        fails(lambda: execute_training_and_export(
            doc_vecs=d_vecs, doc_valid=d_val, fit_vecs=f_vecs, fit_valid=f_val,
            fit_gold=f_gold, fit_pool=f_pool, load_dev_fn=lambda: dev_rej.append(1) or (dev_vecs, dev_val, dev_pool, dev_qids),
            run_dir=run_rej, identity=syn_ident, rehash_fn=lambda: None,
            device=torch.device("cpu"), gpus=1, max_seconds=100.0, cfg={**syn_cfg, "reserve_seconds": 500.0}, production=False,
        ), 4)
        check(dev_rej == [] and not (run_rej / "completion.json").exists())
        # Forecast may fit the original cap yet exceed remaining time after
        # profiling; refuse before training update1 and before any DEV load.
        old_elapsed, old_forecast, old_step = Deadline.elapsed, forecast_seconds, train_step
        calls_before_gate = []
        def tracked_step(*args, **kwargs):
            calls_before_gate.append(1)
            return old_step(*args, **kwargs)
        try:
            Deadline.elapsed = lambda self: 42.0
            globals()["forecast_seconds"] = lambda *args, **kwargs: 590.0
            globals()["train_step"] = tracked_step
            run_remaining = td / "run_remaining_budget"
            fails(lambda: execute_training_and_export(
                doc_vecs=d_vecs, doc_valid=d_val, fit_vecs=f_vecs, fit_valid=f_val,
                fit_gold=f_gold, fit_pool=f_pool, load_dev_fn=lambda: dev_rej.append(1),
                run_dir=run_remaining, identity=syn_ident, rehash_fn=lambda: None,
                device=torch.device("cpu"), gpus=1, max_seconds=600.0, cfg=syn_cfg, production=False,
            ), 4)
            check(len(calls_before_gate) == 3 and dev_rej == [] and not (run_remaining / "completion.json").exists())
        finally:
            Deadline.elapsed = old_elapsed
            globals()["forecast_seconds"] = old_forecast
            globals()["train_step"] = old_step

        # Selected-NPZ-keys proof: poisoned object arrays for input_ids/attention_mask/dev.npz['gold'] NEVER opened!
        pdir = td / "prep_syn"; pdir.mkdir()
        forbid = np.array([{"FORBIDDEN_TOKEN_OR_GOLD": True}], dtype=object)
        with (pdir / "documents.npz").open("wb") as f:
            np.savez(f, view_valid=d_val, input_ids=forbid, attention_mask=forbid)
        with (pdir / "fit.npz").open("wb") as f:
            np.savez(f, gold=f_gold, pool=f_pool, view_valid=f_val, input_ids=forbid, attention_mask=forbid, bundle_ids=forbid)
        with (pdir / "dev.npz").open("wb") as f:
            np.savez(f, view_valid=dev_val, gold=forbid, input_ids=forbid, attention_mask=forbid)
        pool_f = td / "pool_dev_syn.npz"
        with pool_f.open("wb") as f:
            np.savez(f, pool=dev_pool, query_ids=dev_qids)
        g = globals()
        saved_dims = {k: g[k] for k in ("CATALOG", "NFIT", "NDEV", "CLEAN_W", "DEV_POOL_W")}
        try:
            g.update(CATALOG=n_cat_t, NFIT=n_fit_t, NDEV=n_dev_t, CLEAN_W=20, DEV_POOL_W=16)
            dv_o, fg_o, fp_o, fv_o = load_selected_fit_keys(pdir)
            dev_v_o, dev_p_o, dev_q_o = load_selected_dev_keys(pdir, pool_f, syn_dev_legacy)
            check(np.array_equal(dv_o, d_val) and np.array_equal(fg_o, f_gold) and np.array_equal(dev_v_o, dev_val)
                  and np.array_equal(dev_p_o, dev_pool) and dev_q_o.tolist() == dev_qids.tolist())
            fails(lambda: load_selected_dev_keys(pdir, pool_f, "0" * 64), 7)
        finally:
            g.update(saved_dims)

        # Provenance, hard-pin (FH2/FH3), & vector-mask validation refusals.
        bad_v = d_vecs.copy(); bad_v[0, 2, 0] = 0.5
        fails(lambda: validate_vectors(bad_v, d_val, d_vecs.shape), 6)
        bad_n = d_vecs.copy(); bad_n[0, 0] *= 0.8
        fails(lambda: validate_vectors(bad_n, d_val, d_vecs.shape), 6)
        good_plan = {
            "version": 1, "kind": "frozen_view_metric_head_plan_v1", "signed_by": "PM",
            "source_sha256": sha(__file__), "views_kernel": VIEWS_KERNEL,
            "views_manifest_sha256": VIEWS_MANIFEST_SHA, "prepared_sha256": PREPARED_SHA,
            "native_dev_pool_sha256": NATIVE_DEV_POOL_SHA, "protocol": CONFIG,
            "test_used": False, "audit_used": False, "dev_gold_read": False,
            "no_child_csv_or_public_submission": True,
            "future_parent": {
                "parent_name": "large_warm_lora", "parent_adapter_sha256": LARGE_ADAPTER_SHA,
                "large_result_sha256": PARENT_LARGE_RESULT_SHA,
                "global_selection_sha256": GLOBAL_SELECTION_RESULT_SHA,
                "selection_policy_sha256": SELECTION_POLICY_SHA,
                "parent_hits": 1500, "accept_only_strict_gain_over": 1500,
                "append_weight": 1.0, "rrf_offset": 30, "configurations": 1,
                "no_current_selection_edits": True,
            },
            "resource": {
                "gpu_count": 2, "child_seconds": CHILD_MAX_CAP, "outer_seconds": OUTER_CAP,
                "forecast_factor": 1.5, "reserve_seconds": 300, "paid": False, "no_fallback": True,
            },
        }
        check_plan(good_plan, VIEWS_MANIFEST_SHA, PREPARED_SHA, NATIVE_DEV_POOL_SHA, 2)
        check(True)
        for bad_p in (
            {**good_plan, "source_sha256": "0" * 64},
            {**good_plan, "views_manifest_sha256": "0" * 64},
            {**good_plan, "dev_gold_read": True},
            {**good_plan, "future_parent": {**good_plan["future_parent"], "parent_hits": 1493}},
            {**good_plan, "future_parent": {**good_plan["future_parent"], "large_result_sha256": "0" * 64}},
            {**good_plan, "future_parent": {**good_plan["future_parent"], "global_selection_sha256": "0" * 64}},
            {**good_plan, "resource": {**good_plan["resource"], "gpu_count": 1}},
        ):
            fails(lambda bp=bad_p: check_plan(bp, VIEWS_MANIFEST_SHA, PREPARED_SHA, NATIVE_DEV_POOL_SHA, 2), 7)

        # FH3: hard-pinned views_manifest + 3 .npy SHAs/sizes verification & drift refusal!
        vdir = td / "views_syn"; vdir.mkdir()
        syn_vfiles = {}
        for fn, arr in (("catalog_chunk_vectors.npy", d_vecs), ("fit_review_vectors.npy", f_vecs), ("dev_review_vectors.npy", dev_vecs)):
            p = vdir / fn; np.save(p, arr); syn_vfiles[fn] = (sha(p), p.stat().st_size)
        v_ident = {
            "encoder_sha256": ENCODER_SHA, "preparer_sha256": PREPARER_SHA,
            "prepared_sha256": PREPARED_SHA, "sections": ["documents", "fit", "dev"],
            "model": {"id": MODEL_ID, "revision": MODEL_REVISION,
                      "pins": {"model.safetensors": MODEL_WEIGHTS_SHA, "config.json": MODEL_CONFIG_SHA}},
        }
        v_man = {
            "version": 1, "kind": "multiview_evidence_vectors_v1",
            "identity": v_ident, "identity_sha256": signature(v_ident),
            "arrays": {
                "documents": {"file": "catalog_chunk_vectors.npy", "sha256": syn_vfiles["catalog_chunk_vectors.npy"][0], "shape": list(d_vecs.shape), "dtype": "float16", "valid_views": int(d_val.sum())},
                "fit": {"file": "fit_review_vectors.npy", "sha256": syn_vfiles["fit_review_vectors.npy"][0], "shape": list(f_vecs.shape), "dtype": "float16", "valid_views": int(f_val.sum())},
                "dev": {"file": "dev_review_vectors.npy", "sha256": syn_vfiles["dev_review_vectors.npy"][0], "shape": list(dev_vecs.shape), "dtype": "float16", "valid_views": int(dev_val.sum())},
            },
            "labels_used": False, "audit_used": False, "test_used": False, "training": False, "metrics": False,
        }
        atomic_json(vdir / "manifest.json", v_man)
        v_sha = sha(vdir / "manifest.json")
        saved_v = {k: g[k] for k in ("CATALOG", "NFIT", "NDEV", "DIM", "VIEWS_MANIFEST_SHA", "VIEWS_FILES")}
        try:
            g.update(CATALOG=n_cat_t, NFIT=n_fit_t, NDEV=n_dev_t, DIM=dim_t, VIEWS_MANIFEST_SHA=v_sha, VIEWS_FILES=syn_vfiles)
            vm_o, vr_o, _ = check_views_manifest(vdir, v_sha, PREPARED_SHA)
            check(len(vr_o) == 4 and vm_o["identity_sha256"] == signature(v_ident))
            # Self-consistent manifest with a DIFFERENT .npy SHA (simulating kernel_sources moving to /3) MUST refuse (code 7)!
            g["VIEWS_FILES"] = {**syn_vfiles, "catalog_chunk_vectors.npy": ("0" * 64, syn_vfiles["catalog_chunk_vectors.npy"][1])}
            fails(lambda: check_views_manifest(vdir, v_sha, PREPARED_SHA), 7)
            g["VIEWS_FILES"] = syn_vfiles
            atomic_json(vdir / "manifest.json", {**v_man, "labels_used": True})
            g["VIEWS_MANIFEST_SHA"] = sha(vdir / "manifest.json")
            fails(lambda: check_views_manifest(vdir, g["VIEWS_MANIFEST_SHA"], PREPARED_SHA), 7)
        finally:
            g.update(saved_v)

    return {"self_test_passed": 1, "checks": checks, "gpu_used": 0, "network_used": 0, "actual_data_used": 0}


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise Error(2)


def main(argv=None):
    try:
        p = Parser(description=__doc__)
        sub = p.add_subparsers(dest="command", required=True, parser_class=Parser)
        sub.add_parser("self-test")
        r = sub.add_parser("run")
        for flag in ("--views-dir", "--views-manifest-sha", "--prepared-dir", "--prepared-sha",
                     "--native-dev-pool", "--native-dev-pool-sha", "--plan", "--plan-sha", "--run-dir"):
            r.add_argument(flag, required=True)
        r.add_argument("--gpus", type=int, default=2)
        r.add_argument("--max-seconds", type=int, default=CHILD_MAX_CAP)
        a = p.parse_args(argv)
        if a.command == "self-test":
            out = self_test()
            emit(**out)
        else:
            run(a)
        return 0
    except BaseException as e:
        code = getattr(e, "code", 7)
        code = code if type(code) is int and 0 < code < 256 else 7
        emit(error_code=code)
        return code


if __name__ == "__main__":
    raise SystemExit(main())
