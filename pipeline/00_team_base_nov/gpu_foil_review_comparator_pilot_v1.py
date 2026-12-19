"""FIT-TRAIN-only foil-conditioned review comparator pilot; no original DEV/TEST.

run --views-dir V --views-manifest-sha H --prepared-dir P --prepared-sha H
 --plan J --plan-sha H --run-dir NEW [--max-seconds 1800]
check-plan --plan J --plan-sha H       (source/JSON only, no data)
self-test                            (fabricated CPU arrays/models only)

Two matched200-update heads are frozen BEFORE unfiltered512 holdout evaluation.
No backbone/model download, token decoding, originalDEV, TEST, CSV or API.
"""
from __future__ import annotations
import argparse
import ast
import contextlib
import copy
import hashlib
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
import zipfile

PROCESS_STARTED = time.monotonic()
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false", CUBLAS_WORKSPACE_CONFIG=":4096:8")
sys.dont_write_bytecode = True
if __name__ == "__main__" and sys.argv[1:] == ["self-test"]: os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

REFERENCE_SOURCE_SHA = "025b842c0cab1e3bdfa2429c92d7826e58c455d037f4d87d3a8c342f84eb27bf"
VIEWS_KERNEL = "pure30101/data304-frozen-views-20261125/2"
VIEWS_MANIFEST_SHA = "3afb9910017536928440500d97f25a60082f75d408faa0e7f9a847a28d076a3a"
VIEWS_FILES = {
    "catalog_chunk_vectors.npy": ("8545d9355c86194bb9b9ff464ec59e2b8e0c90cca0369922dc704ed456a5e1e1", 230400128),
    "fit_review_vectors.npy": ("7e657cca64d79fc8a8ed7791c83ca3b0f4e7a3352fd292bdedfbe439de0941e3", 122880128),
}
PREPARED_SHA = "b5e8a5b91bac66f56b0a6870d85c9ef5076caaa81c6dbd972b545fa7e9295be9"
PREPARED_SIZE = 8115
PREPARED_FILES = {
    "documents.npz": ("c4321d93d8216f411dff28bd9bcda6e69508fbe0c767ac15f753011140fed558", 189150784),
    "fit.npz": ("3746640329c4cac37caa479a2b87882443368e88f2b93e4959151a0d01177ea1", 126242292),
}
PREPARER_SHA = "757b2763128090fa555e18f353e0c91d15658d09e618c254a3a2a69a54cebeef"
ENCODER_SHA = "91da5d2e9539317f521801865dc0cd795708729a98c3ad3b183eca9c234f5348"
MODEL_ID = "intfloat/e5-base-v2"
MODEL_REVISION = "f52bf8ec8c7124536f0efb74aca902b2995e5bcd"
MODEL_WEIGHTS_SHA = "d0d559c47d5f71b1d280b13b62a2657f3e3bc70c0786f9ab91a36545e6a8f693"
MODEL_CONFIG_SHA = "01cc39aa39538a8179aa131c8a16adc03b506c92009f091502e4eb0c702f5f78"
ALIGNMENT = {"catalog_order_sha256": "459ccd01263a4c495b765bd0968e172255e3b6e4e811a242f79f838544c32758",
    "fit_order_sha256": "991195a8ba3f2cf4a2e91c0a9d6303963b38d3ae4f53c8294b716d1acc16b67f",
    "dev_order_sha256": "8218bc08e7467b9c218d78193b017ee02d2d38290c92d542d43fe5edc2db6b0a"}
CHILD_MAX_CAP, OUTER_CAP = 1800, 2400
GPU_COUNT = 1
CONFIG = {
    "version": 1, "kind": "foil_review_comparator_pilot_v1", "seed": 42,
    "train_groups": 2048, "holdout_groups": 512, "original_fit_train_groups": 14400,
    "dim": 768, "projection": 32, "hidden": 32, "query_views": 5, "document_views": 3,
    "union_max": 450, "union_policy": "clean50_then_lexical400_stable_unique_no_gold",
    "foils": 16, "foil_policy": "first16_clean50_label_free_before_sampling_keep_gold_aliases",
    "score": "mean_review_span_cosine_plus_centered_foil_residual", "foil_denominator": 16,
    "document_centroid": "unnormalized_mean_valid_unit_spans", "cosine_clamp": True,
    "control": "all_foil_conditioned_channels_zero_same_parameter_init",
    "zero_init": "last_linear_weight_bias_zero", "dropout": 0.0,
    "updates": 200, "batch": 8, "candidates": 64, "hard": 32, "tail": 31,
    "optimizer": "AdamW", "lr": 0.001, "weight_decay": 0.01, "clip": 1.0,
    "loss_temperature": 0.03, "schedule": "none", "precision": "float32",
    "alias_policy": "canonical_valid_f16_span_multiset_training_negatives_only",
    "train_selection_before_eligibility": True, "gold_injected": False,
    "holdout_unfiltered": True, "min_net_wins": 16, "min_win_loss_ratio": 2,
    "profile_steps": 3, "profile_full_pool_queries": 8, "forecast_factor": 1.5,
    "reserve_seconds": 300, "child_seconds": 1800, "outer_seconds": 2400,
    "gpu_count": 1, "threads": 4, "rss_cap_bytes": 4294967296,
    "cuda_cap_bytes": 4294967296, "eval_batch": 8,
    "terminal_only": True, "original_dev_used": False, "test_used": False, "audit_used": False,
}
ARMS = ("control", "foil")


class Error(Exception):
    def __init__(self, code=7): self.code = code
def need(v, code=7):
    if not v: raise Error(code)
def canonical(v): return json.dumps(v, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
def signature(v): return hashlib.sha256(canonical(v)).hexdigest()
def legacy_signature(v): return hashlib.sha256(json.dumps(v, sort_keys=True, allow_nan=False).encode()).hexdigest()
def array_sha(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(canonical({"shape": list(a.shape), "dtype": a.dtype.str}) + b"\n" + a.tobytes()).hexdigest()
def sha(path, clock=None):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(4 << 20), b""):
            if clock is not None: clock.check()
            h.update(b)
    return h.hexdigest()
def record(p, clock=None): return {"size": Path(p).stat().st_size, "sha256": sha(p, clock)}
def verify(p, h, size=None, clock=None):
    p = Path(p); need(p.is_file() and not any(q.is_symlink() for q in (p, *p.parents)), 3)
    r = record(p, clock); need(r["sha256"] == h and (size is None or r["size"] == size)); return r
def read(p):
    need(Path(p).stat().st_size <= 2 << 20, 3); return json.loads(Path(p).read_text(encoding="utf-8-sig"))
def subset(v, expected):
    need(type(v) is dict)
    for k, x in expected.items(): need(k in v and type(v[k]) is type(x) and canonical(v[k]) == canonical(x))
def emit(**v):
    need(all(type(x) in (bool, int, float) and math.isfinite(x) for x in v.values()), 6)
    print(json.dumps({k: int(x) if type(x) is bool else x for k, x in v.items()}, sort_keys=True, allow_nan=False), flush=True)
def atomic_json(path, obj):
    path = Path(path); need(not path.exists(), 4)
    with tempfile.TemporaryDirectory(prefix=".foil_json_", dir=path.parent) as td:
        p = Path(td) / "json"
        with p.open("xb") as f: f.write(canonical(obj) + b"\n"); f.flush(); os.fsync(f.fileno())
        os.link(p, path)
def atomic_torch(path, value):
    path = Path(path); need(not path.exists(), 4)
    with tempfile.TemporaryDirectory(prefix=".foil_model_", dir=path.parent) as td:
        p = Path(td) / "pt"
        with p.open("xb") as f: torch.save(value, f); f.flush(); os.fsync(f.fileno())
        os.link(p, path)
def seed_all(seed=42): random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
def capture_rng():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}
def restore_rng(s):
    random.setstate(s["python"]); np.random.set_state(s["numpy"]); torch.set_rng_state(s["torch"])
    if s["cuda"]: torch.cuda.set_rng_state_all(s["cuda"])
def model_hash(model): return hashlib.sha256(b"".join(x.detach().cpu().contiguous().numpy().tobytes() for x in model.state_dict().values())).hexdigest()


class Clock:
    def __init__(self, seconds, start=None):
        need(type(seconds) in (int, float) and math.isfinite(seconds) and 0 < seconds <= CHILD_MAX_CAP, 2)
        self.cap = seconds; self.start = time.monotonic() if start is None else start
    def remaining(self): return self.cap - (time.monotonic() - self.start)
    def check(self): need(self.remaining() > 0, 4)


def resources(device, production=True):
    if not production: return 0
    need(sys.platform.startswith("linux"), 9)
    with open("/proc/self/status", encoding="ascii") as f:
        rss = next(int(s.split()[1]) * 1024 for s in f if s.startswith("VmRSS:"))
    need(rss <= CONFIG["rss_cap_bytes"], 9)
    if str(device).startswith("cuda"): need(torch.cuda.max_memory_allocated(device) <= CONFIG["cuda_cap_bytes"], 5)
    return rss


def check_plan(plan):
    subset(plan, {"version": 1, "kind": "foil_review_comparator_plan_v1", "signed_by": "PM",
        "source_sha256": sha(__file__), "views_kernel": VIEWS_KERNEL, "views_manifest_sha256": VIEWS_MANIFEST_SHA,
        "prepared_sha256": PREPARED_SHA, "protocol": CONFIG, "original_dev_used": False, "test_used": False, "audit_used": False})
    subset(plan.get("resource"), {"gpu_count": 1, "child_seconds": CHILD_MAX_CAP, "outer_seconds": OUTER_CAP, "paid": False})


def stream_header(f, size, shape, dtype):
    prefix = f.read(8); need(len(prefix) == 8 and prefix[:6] == b"\x93NUMPY" and prefix[6:8] in (b"\x01\x00", b"\x02\x00"), 3)
    raw = f.read(2 if prefix[6] == 1 else 4); n = int.from_bytes(raw, "little"); need(0 < n <= 4096, 3)
    raw = f.read(n); need(len(raw) == n, 3); obj = ast.literal_eval(raw.decode("latin1"))
    need(type(obj) is dict and set(obj) == {"shape", "descr", "fortran_order"} and obj["fortran_order"] is False)
    need(type(obj["shape"]) is tuple and all(type(i) is int for i in obj["shape"]) and obj["shape"] == shape)
    need(np.dtype(obj["descr"]) == np.dtype(dtype) and not np.dtype(obj["descr"]).hasobject)
    need(size == f.tell() + math.prod(shape) * np.dtype(dtype).itemsize)


def npy_header(path, shape, dtype):
    with Path(path).open("rb") as f: stream_header(f, Path(path).stat().st_size, shape, dtype)


def selected_npz(path, spec):
    """Bound only selected numeric fields before NumPy allocation; tokens stay unopened."""
    with zipfile.ZipFile(path) as z:
        items = z.infolist(); need(len({i.filename for i in items}) == len(items), 3)
        entries = {i.filename: i for i in items}
        for key, (shape, dtype) in spec.items():
            name = key + ".npy"; need(name in entries and not entries[name].flag_bits & 1, 3)
            with z.open(entries[name]) as f: stream_header(f, entries[name].file_size, shape, dtype)
    with np.load(path, allow_pickle=False) as z: out = {key: z[key].copy() for key in spec}
    for key, a in out.items(): need(a.shape == spec[key][0] and a.dtype == np.dtype(spec[key][1])); a.flags.writeable = False
    return out


def load_inputs(args, clock):
    need(args.views_manifest_sha == VIEWS_MANIFEST_SHA and args.prepared_sha == PREPARED_SHA)
    vdir, pdir = Path(args.views_dir), Path(args.prepared_dir); records, paths = {}, {}
    def add(key, path, pin, size=None):
        records[key] = verify(path, pin, size, clock); paths[key] = Path(path); return path
    vm = read(add("views/manifest.json", vdir / "manifest.json", VIEWS_MANIFEST_SHA))
    pm = read(add("prepared/multiview_prepared.json", pdir / "multiview_prepared.json", PREPARED_SHA, PREPARED_SIZE))
    subset(vm, {"version": 1, "kind": "multiview_evidence_vectors_v1", "labels_used": False, "audit_used": False,
        "test_used": False, "training": False, "metrics": False})
    ident = vm["identity"]; need(vm["identity_sha256"] == legacy_signature(ident))
    subset(ident, {"encoder_sha256": ENCODER_SHA, "preparer_sha256": PREPARER_SHA, "prepared_sha256": PREPARED_SHA})
    subset(ident["model"], {"id": MODEL_ID, "revision": MODEL_REVISION})
    subset(ident["model"]["pins"], {"model.safetensors": MODEL_WEIGHTS_SHA, "config.json": MODEL_CONFIG_SHA})
    subset(pm, {"version": 1, "kind": "multiview_evidence_prepared_v1", "source_sha256": PREPARER_SHA,
        "alignment": ALIGNMENT, "audit_used": False, "test_used": False, "quality_evaluated": False,
        "gold_injected": False, "model_weights_read": False})
    subset(pm["counts"], {"catalog": 50000, "fit": 16000, "internal_train": 14400, "internal_validation": 1600})
    subset(pm["pool_policy"], {"fit": "parent_clean50", "lexical400": "FIT_sparse_first400_only"})
    for name, (h, size) in PREPARED_FILES.items():
        need(pm["files"][name] == {"sha256": h, "size": size}); add("prepared/" + name, pdir / name, h, size)
    for section, name, shape in (("documents", "catalog_chunk_vectors.npy", (50000, 3, 768)), ("fit", "fit_review_vectors.npy", (16000, 5, 768))):
        h, size = VIEWS_FILES[name]; subset(vm["arrays"][section], {"file": name, "shape": list(shape), "dtype": "float16", "sha256": h})
        path = add("views/" + name, vdir / name, h, size); npy_header(path, shape, "<f2")
    docs = selected_npz(pdir / "documents.npz", {"view_valid": ((50000, 3), "u1")})
    fit = selected_npz(pdir / "fit.npz", {"view_valid": ((16000, 5), "u1"), "gold": ((16000,), "<i4"),
        "pool": ((16000, 50), "<i4"), "lexical400": ((16000, 400), "<i4"), "internal_validation": ((16000,), "u1")})
    for mask in (docs["view_valid"], fit["view_valid"]):
        need(bool(((mask == 0) | (mask == 1)).all()) and bool((mask.sum(1) > 0).all()), 6)
    need(array_sha(fit["gold"]) == pm["gold_sha256"]["fit"])
    need(bool(((fit["gold"] >= 0) & (fit["gold"] < 50000)).all()))
    need(np.array_equal(fit["internal_validation"], internal_flags(fit["gold"])))
    need(int(fit["internal_validation"].sum()) == 1600 and int((fit["internal_validation"] == 0).sum()) == 14400)
    for p in (fit["pool"], fit["lexical400"]):
        need(bool(((p >= 0) & (p < 50000)).all()) and bool((np.diff(np.sort(p, axis=1), axis=1) > 0).all()))
    train, holdout = pilot_split(fit["gold"], fit["internal_validation"])
    doc = np.load(paths["views/catalog_chunk_vectors.npy"], mmap_mode="r", allow_pickle=False)
    query = np.load(paths["views/fit_review_vectors.npy"], mmap_mode="r", allow_pickle=False)
    return {"paths": paths, "records": records, "manifest": pm, "views_manifest": vm, "fit": fit,
        "doc": doc, "query": query, "doc_valid": docs["view_valid"], "train_rows": train, "holdout_rows": holdout}


def internal_flags(gold):
    groups = np.unique(gold); selected = np.random.default_rng(42).choice(groups, math.ceil(.1 * len(groups)), replace=False)
    return np.isin(gold, selected).astype(np.uint8)


def pilot_split(gold, flags, train_n=2048, holdout_n=512, seed=42):
    """Select BEFORE coverage/eligibility. Never split one product across arms."""
    allowed = np.flatnonzero(flags == 0); groups = np.unique(gold[allowed]); order = np.random.default_rng(seed).permutation(groups)
    train, held = [], []; train_products = set()
    for product in order:
        rows = allowed[gold[allowed] == product]
        if len(train) < train_n:
            train.extend(rows[:train_n - len(train)].tolist()); train_products.add(int(product))
        elif len(held) < holdout_n:
            held.extend(rows[:holdout_n - len(held)].tolist())
        if len(train) == train_n and len(held) == holdout_n: break
    train, held = np.asarray(train, np.int32), np.asarray(held, np.int32)
    need(len(train) == train_n and len(held) == holdout_n)
    need(not np.isin(gold[train], gold[held]).any() and not flags[np.r_[train, held]].any())
    return train, held


def clean_union(clean, lexical, catalog, width=450, foil_count=16):
    need(clean.ndim == lexical.ndim == 2 and len(clean) == len(lexical) and clean.dtype == lexical.dtype == np.int32)
    pool = np.full((len(clean), width), -1, np.int32); foils = np.empty((len(clean), foil_count), np.int32)
    for i, (a, b) in enumerate(zip(clean, lexical)):
        need(bool(((a >= -1) & (a < catalog)).all()) and bool(((b >= -1) & (b < catalog)).all()))
        av, bv = a[a >= 0], b[b >= 0]
        need(len(np.unique(av)) == len(av) and len(np.unique(bv)) == len(bv) and len(av) >= foil_count)
        foils[i] = av[:foil_count]  # NO label argument, alias removal or sampling here.
        seen = set(); ids = []
        for x in np.r_[av, bv]:
            if int(x) not in seen: seen.add(int(x)); ids.append(int(x))
        need(len(ids) <= width); pool[i, :len(ids)] = ids
    return pool, foils


def alias_groups(doc, valid, clock=None):
    """Canonical raw F16 valid-span MULTISET, consistent with mean-span centroid."""
    groups = np.empty(len(doc), np.int32); seen = {}
    for i in range(len(doc)):
        if clock is not None and i % 512 == 0: clock.check()
        parts = []
        for v in doc[i][valid[i].astype(bool)]:
            parts.append(np.where(v == 0, np.float16(0), v).astype("<f2").tobytes())
        need(parts); key = hashlib.sha256(len(parts).to_bytes(4, "little") + b"".join(sorted(parts))).digest()
        groups[i] = seen.setdefault(key, len(seen))
    return groups


def eligible_training(pool, gold, groups):
    eligible, negative = [], {}; missing = few = 0
    for i, (row, label) in enumerate(zip(pool, gold)):
        if not np.any(row == label): missing += 1; continue
        ids = row[row >= 0]; ids = ids[groups[ids] != groups[label]]
        if len(ids) < 63: few += 1; continue
        eligible.append(i); negative[i] = ids.astype(np.int32)
    need(len(eligible) >= CONFIG["batch"], 7)
    return np.asarray(eligible, np.int32), negative, {"selected_train": len(pool), "eligible_train": len(eligible),
        "gold_absent_excluded": missing, "few_negative_excluded": few, "refilled": False}


class Sampler:
    def __init__(self, eligible, negative, gold, seed=42):
        self.eligible, self.negative, self.gold = eligible, negative, gold
        self.rng = np.random.default_rng(seed); self.order = self.rng.permutation(len(eligible)); self.offset = 0
    def batch(self, size=8):
        rows = []
        while len(rows) < size:
            if self.offset == len(self.order): self.order = self.rng.permutation(len(self.eligible)); self.offset = 0
            n = min(size - len(rows), len(self.order) - self.offset)
            rows.extend(self.eligible[self.order[self.offset:self.offset + n]].tolist()); self.offset += n
        rows = np.asarray(rows, np.int32); ids = np.empty((size, 64), np.int32)
        for k, row in enumerate(rows):
            neg = self.negative[int(row)]; ids[k] = np.r_[self.gold[row], neg[:32], self.rng.choice(neg[32:], 31, replace=False)]
        return rows, ids
    def state(self): return {"order": self.order.copy(), "offset": self.offset, "rng": copy.deepcopy(self.rng.bit_generator.state)}
    def restore(self, s): self.order = s["order"].copy(); self.offset = s["offset"]; self.rng.bit_generator.state = copy.deepcopy(s["rng"])


class FoilComparator(nn.Module):
    def __init__(self, conditioned=True, dim=768, width=32):
        super().__init__(); self.conditioned = conditioned
        self.projection = nn.Linear(dim, width, bias=False)
        self.gate = nn.Sequential(nn.Linear(width * 4, width), nn.ReLU(), nn.Linear(width, 1))
        nn.init.zeros_(self.gate[-1].weight); nn.init.zeros_(self.gate[-1].bias)
    def attention(self, q, valid, d, a):
        q, d, a = self.projection(q), self.projection(d), self.projection(a)
        delta, sigma = (d[:, :, None] - a[:, None]).abs(), d[:, :, None] + a[:, None]
        if not self.conditioned: delta, sigma = torch.zeros_like(delta), torch.zeros_like(sigma)
        shape = (len(q), d.shape[1], a.shape[1], q.shape[1], q.shape[-1])
        qv = q[:, None, None].expand(shape); dv = delta[:, :, :, None].expand(shape); sv = sigma[:, :, :, None].expand(shape)
        logits = self.gate(torch.cat((qv, dv, sv, qv * dv), -1)).squeeze(-1)
        need(bool(valid.any(1).all()), 6)
        return logits.masked_fill(~valid[:, None, None], -torch.inf).softmax(-1)
    def forward(self, q, valid, d, a, rd, ra):
        need(a.shape[1] == 16, 3)
        alpha = self.attention(q, valid, d, a)
        uniform = torch.zeros_like(alpha).masked_fill(~valid[:, None, None], -torch.inf).softmax(-1)
        baseline = (rd * valid[:, None]).sum(-1) / valid.sum(1, keepdim=True)
        residual = ((alpha - uniform) * (rd[:, :, None] - ra[:, None])).sum(-1).sum(-1) / 16
        return baseline + residual  # query-wide anchor constant removed: exact zero-init baseline bits.
    def comparison(self, q, valid, d, a, rd, ra):
        return (self.attention(q, valid, d, a) * (rd[:, :, None] - ra[:, None])).sum(-1)


class FeatureStore:
    def __init__(self, doc, doc_valid, query, query_valid, device, clock, production=True):
        self.device, self.clock, self.production = device, clock, production
        self.doc_valid = torch.as_tensor(doc_valid.astype(bool), device=device)
        self.doc = self._transfer(doc, doc_valid, clock)
        self.centroid = self.doc.sum(1) / self.doc_valid.sum(1, keepdim=True)
        self.query_source, self.query_valid_source = query, query_valid
    def _transfer(self, array, valid, clock):
        need(array.dtype == np.float16 and valid.dtype == np.uint8 and valid.shape == array.shape[:2])
        need(bool(((valid == 0) | (valid == 1)).all()) and bool((valid.sum(1) > 0).all()), 6)
        out = torch.empty(array.shape, dtype=torch.float32, device=self.device)
        for start in range(0, len(array), 512):
            clock.check(); end = min(len(array), start + 512); x = np.array(array[start:end], np.float32); flags = valid[start:end].astype(bool)
            need(bool(np.isfinite(x).all()) and not bool(x[~flags].any()), 6)
            norm = np.linalg.norm(x[flags], axis=-1); need(bool((np.abs(norm - 1) <= .005).all()), 6)
            t = torch.as_tensor(x, device=self.device); mask = torch.as_tensor(flags, device=self.device)
            out[start:end] = F.normalize(t, dim=-1) * mask[:, :, None]
            resources(self.device, self.production)
        return out
    def queries(self, rows):
        v = self.query_valid_source[rows].copy(); q = self._transfer(np.array(self.query_source[rows]), v, self.clock)
        return q, torch.as_tensor(v.astype(bool), device=self.device)
    def evidence(self, q, ids):
        idx = torch.as_tensor(np.maximum(ids, 0), dtype=torch.long, device=self.device)
        vectors = self.doc[idx]; flags = self.doc_valid[idx]
        r = torch.einsum("bvd,bctd->bcvt", q, vectors).clamp(-1, 1)
        return self.centroid[idx], r.masked_fill(~flags[:, :, None], -torch.inf).amax(-1)
    def score(self, model, q, valid, ids, foils):
        d, rd = self.evidence(q, ids); a, ra = self.evidence(q, foils)
        scores = model(q, valid, d, a, rd, ra)
        return scores.masked_fill(torch.as_tensor(ids < 0, device=self.device), -torch.inf)


def training_step(model, opt, store, q, valid, rows, ids, foils):
    opt.zero_grad(set_to_none=True)
    score = store.score(model, q[rows], valid[rows], ids, foils[rows])
    loss = F.cross_entropy(score / CONFIG["loss_temperature"], torch.zeros(len(rows), dtype=torch.long, device=score.device))
    need(bool(torch.isfinite(loss)), 6); loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    need(bool(torch.isfinite(norm)) and all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters()), 6)
    opt.step(); need(all(bool(torch.isfinite(p).all()) for p in model.parameters()), 6)
    return float(loss.detach())


def rng_hash(s):
    h = hashlib.sha256(repr(s["python"]).encode())
    h.update(repr((s["numpy"][0], s["numpy"][2:])).encode()); h.update(s["numpy"][1].tobytes())
    for x in [s["torch"], *s["cuda"]]: h.update(x.cpu().numpy().tobytes())
    return h.hexdigest()


def sampler_hash(s): return signature({"order": array_sha(s["order"]), "offset": s["offset"], "rng": s["rng"]})


def synchronize(device):
    if str(device).startswith("cuda"): torch.cuda.synchronize(device)


def zero_check(model, store, q, valid, ids, foils):
    """Same masked arithmetic as forward; independent mean, no softmax-weighted sum."""
    with torch.no_grad():
        d, rd = store.evidence(q, ids); a, ra = store.evidence(q, foils)
        actual = model(q, valid, d, a, rd, ra)
        expected = (rd * valid[:, None]).sum(-1) / valid.sum(1, keepdim=True)
        need(torch.equal(actual, expected), 6)
        alpha = model.attention(q, valid, d, a)
        uniform = torch.zeros_like(alpha).masked_fill(~valid[:, None, None], -torch.inf).softmax(-1)
        need(torch.equal(alpha, uniform), 6)
    return {"baseline_bitwise_equal": True, "residual_exact_zero": True}


def forecast_allowed(train_seconds, eval_seconds, checkpoint_seconds, hash_seconds, holdout_n, remaining):
    forecast = CONFIG["forecast_factor"] * (CONFIG["updates"] * sum(train_seconds) +
        math.ceil(holdout_n / CONFIG["eval_batch"]) * sum(eval_seconds) + sum(checkpoint_seconds) + 2 * hash_seconds)
    required = forecast + CONFIG["reserve_seconds"]
    return required <= remaining, required


def score_holdout(models, store, rows, pool, foils, gold, clock, batch=8):
    """All supplied rows and the complete stable union, including gold-absent rows."""
    scores = {name: np.empty(pool.shape, np.float32) for name in ARMS}
    with torch.no_grad():
        for start in range(0, len(rows), batch):
            clock.check(); end = min(len(rows), start + batch); q, valid = store.queries(rows[start:end])
            for name in ARMS:
                scores[name][start:end] = store.score(models[name], q, valid, pool[start:end], foils[start:end]).cpu().numpy()
            resources(store.device, store.production)
    hits = {}
    for name in ARMS:
        need(bool(np.isfinite(scores[name][pool >= 0]).all()) and bool(np.isneginf(scores[name][pool < 0]).all()), 6)
        # Stable sort preserves the label-free union's order on exact score ties.
        order = np.argsort(-scores[name], axis=1, kind="stable")[:, :10]
        hits[name] = (np.take_along_axis(pool, order, axis=1) == gold[:, None]).any(1)
    wins = int((hits["foil"] & ~hits["control"]).sum()); losses = int((hits["control"] & ~hits["foil"]).sum())
    result = {"holdout_rows": len(rows), "pool_width": pool.shape[1], "coverage_hits": int((pool == gold[:, None]).any(1).sum()),
        "control_hits10": int(hits["control"].sum()), "foil_hits10": int(hits["foil"].sum()),
        "control_r10": float(hits["control"].mean()), "foil_r10": float(hits["foil"].mean()),
        "wins": wins, "losses": losses, "net_wins": wins - losses,
        "accepted": wins - losses >= CONFIG["min_net_wins"] and wins >= CONFIG["min_win_loss_ratio"] * losses}
    return scores, result


def execute_pilot(store, train_rows, train_pool, train_foils, train_gold, groups, output, identity,
                  clock, holdout_loader, rehash, *, production=True, updates=200):
    """Synthetic-callable engine. Production fixes 200 updates and evaluates only after both seals."""
    if production: need(updates == CONFIG["updates"] and len(train_rows) == 2048, 3)
    output = Path(output); need(output.is_dir())
    eligible, negative, eligibility = eligible_training(train_pool, train_gold, groups)
    atomic_json(output / "eligibility.json", {**eligibility, "train_rows_sha256": array_sha(train_rows), "eligible_sha256": array_sha(eligible)})
    q, valid = store.queries(train_rows)
    models, initial, profiles, reset_rng = {}, {}, {}, {}
    init_hashes = {}; rng_hashes = {}; sampler_hashes = {}
    for name in ARMS:
        seed_all(); model = FoilComparator(name == "foil", dim=q.shape[-1], width=CONFIG["projection"]).to(store.device)
        initial[name] = copy.deepcopy(model.state_dict()); models[name] = model
        init_hashes[name] = model_hash(model); reset_rng[name] = capture_rng(); rng_hashes[name] = rng_hash(reset_rng[name])
        sampler = Sampler(eligible, negative, train_gold); sampler_hashes[name] = sampler_hash(sampler.state())
        rows0, ids0 = sampler.batch(); sampler = Sampler(eligible, negative, train_gold)
        parity = zero_check(model, store, q[rows0], valid[rows0], ids0, train_foils[rows0])
        opt = torch.optim.AdamW(model.parameters(), lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"], foreach=False)
        durations = []
        for _ in range(CONFIG["profile_steps"]):
            clock.check(); synchronize(store.device); start = time.monotonic()
            rows, ids = sampler.batch(); training_step(model, opt, store, q, valid, rows, ids, train_foils)
            synchronize(store.device); durations.append(time.monotonic() - start); resources(store.device, production)
        synchronize(store.device); start = time.monotonic()
        with torch.no_grad(): store.score(model, q[rows0], valid[rows0], train_pool[rows0], train_foils[rows0])
        synchronize(store.device); inference_seconds = time.monotonic() - start
        start = time.monotonic(); path = output / (name + "_profile.pt")
        atomic_torch(path, {"model": model.state_dict(), "optimizer": opt.state_dict(), "rng": capture_rng(), "sampler": sampler.state()})
        loaded = torch.load(path, map_location=store.device, weights_only=False)
        model.load_state_dict(loaded["model"], strict=True); opt.load_state_dict(loaded["optimizer"])
        need(model_hash(model) == model_hash_from_state(loaded["model"]), 6)
        checkpoint_seconds = time.monotonic() - start; del loaded, opt
        model.load_state_dict(initial[name], strict=True); restore_rng(reset_rng[name])
        need(model_hash(model) == init_hashes[name] and rng_hash(capture_rng()) == rng_hashes[name], 6)
        profiles[name] = {**parity, "train_step_seconds": float(np.median(durations)), "full450_batch_seconds": inference_seconds,
            "checkpoint_write_restore_seconds": checkpoint_seconds, "profile_discarded": True, "reset_exact": True}
    need(len(set(init_hashes.values())) == len(set(rng_hashes.values())) == len(set(sampler_hashes.values())) == 1, 6)
    start = time.monotonic(); rehash(); hash_seconds = time.monotonic() - start
    ok, required = forecast_allowed([profiles[n]["train_step_seconds"] for n in ARMS],
        [profiles[n]["full450_batch_seconds"] for n in ARMS], [profiles[n]["checkpoint_write_restore_seconds"] for n in ARMS],
        hash_seconds, CONFIG["holdout_groups"], clock.remaining())
    atomic_json(output / "profile.json", {"arms": profiles, "required_seconds": required, "remaining_seconds": clock.remaining(),
        "admitted": ok, "initial_model_sha256": init_hashes, "initial_rng_sha256": rng_hashes,
        "initial_sampler_sha256": sampler_hashes, "holdout_quality_read": False})
    emit(stage=2, admitted=ok, required_seconds=required, remaining_seconds=clock.remaining())
    need(ok, 4)
    terminals = {}; streams = {}
    for arm_index, name in enumerate(ARMS):
        model = models[name]; model.load_state_dict(initial[name], strict=True); model.train(); restore_rng(reset_rng[name])
        sampler = Sampler(eligible, negative, train_gold)
        need(model_hash(model) == init_hashes[name] and rng_hash(capture_rng()) == rng_hashes[name] and
            sampler_hash(sampler.state()) == sampler_hashes[name], 6)
        opt = torch.optim.AdamW(model.parameters(), lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"], foreach=False)
        stream = hashlib.sha256(); visited = set()
        for step in range(updates):
            clock.check(); rows, ids = sampler.batch(); stream.update(rows.tobytes()); stream.update(ids.tobytes()); visited.update(rows.tolist())
            loss = training_step(model, opt, store, q, valid, rows, ids, train_foils); resources(store.device, production)
            if (step + 1) % 50 == 0: emit(stage=3, arm=arm_index, updates=step + 1, loss=loss, remaining_seconds=clock.remaining())
        streams[name] = stream.hexdigest(); model.eval(); model.requires_grad_(False)
        path = output / (name + "_terminal.pt")
        atomic_torch(path, {"version": 1, "identity": identity, "config": CONFIG, "arm": name, "updates": updates,
            "model": model.state_dict(), "optimizer": opt.state_dict(), "rng": capture_rng(), "sampler": sampler.state(),
            "initial_model_sha256": init_hashes[name], "batch_stream_sha256": streams[name], "unique_train_rows_visited": len(visited)})
        terminals[name] = record(path, clock); need(terminals[name]["size"] < 16 << 20, 6)
        del opt
    need(streams["control"] == streams["foil"], 6)
    frozen = {"version": 1, "kind": "foil_review_comparator_models_frozen_v1", "identity": identity,
        "models": terminals, "updates": {n: updates for n in ARMS}, "terminal_only": True, "holdout_scored": False,
        "batch_stream_sha256": streams, "initial_model_sha256": init_hashes}
    atomic_json(output / "models_frozen.json", frozen)
    del q, valid
    clock.check(); rehash()
    # The callback is deliberately invoked only after BOTH write-once terminal files and their seal exist.
    held_rows, held_pool, held_foils, held_gold = holdout_loader()
    if production: need(len(held_rows) == 512 and held_pool.shape == (512, 450), 3)
    scores, metrics = score_holdout(models, store, held_rows, held_pool, held_foils, held_gold, clock)
    score_path = output / "holdout_scores.npz"
    with score_path.open("xb") as f:
        np.savez(f, pool=held_pool, control_scores=scores["control"], foil_scores=scores["foil"],
            row_indices=held_rows, identity_json=np.asarray(canonical(identity).decode())); f.flush(); os.fsync(f.fileno())
    result = {"version": 1, "kind": "foil_review_comparator_result_v1", "identity": identity,
        "models_frozen_sha256": sha(output / "models_frozen.json"), **metrics, "training": eligibility,
        "score_file": record(score_path, clock), "original_dev_used": False, "test_used": False, "audit_used": False}
    clock.check(); rehash(); atomic_json(output / "result.json", result)
    files = {name: record(output / name, clock) for name in ("result.json", "models_frozen.json", "control_terminal.pt", "foil_terminal.pt")}
    atomic_json(output / "completion.json", {"version": 1, "kind": "foil_review_comparator_pilot_v1", "complete": True,
        "identity": identity, "files": files, "original_dev_used": False, "test_used": False, "audit_used": False})
    emit(stage=5, complete=1, control_hits10=metrics["control_hits10"], foil_hits10=metrics["foil_hits10"],
        wins=metrics["wins"], losses=metrics["losses"], accepted=metrics["accepted"])
    return result


def model_hash_from_state(state):
    return hashlib.sha256(b"".join(x.detach().cpu().contiguous().numpy().tobytes() for x in state.values())).hexdigest()


def run(args):
    clock = Clock(args.max_seconds, PROCESS_STARTED); clock.check()
    verify(args.plan, args.plan_sha, clock=clock); plan = read(args.plan); check_plan(plan)
    need(args.device == "cuda:0" and torch.cuda.is_available() and 1 <= torch.cuda.device_count() <= 2, 5)
    need(all("T4" in torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())), 5)
    torch.set_num_threads(CONFIG["threads"]); torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    output = Path(args.run_dir).resolve()
    for parent in (Path(args.views_dir).resolve(), Path(args.prepared_dir).resolve()):
        need(output != parent and parent not in output.parents and output not in parent.parents, 3)
    output.mkdir(parents=True, exist_ok=False); resources(args.device)
    inputs = load_inputs(args, clock); fit = inputs["fit"]
    groups = alias_groups(inputs["doc"], inputs["doc_valid"], clock)
    train_rows = inputs["train_rows"]; held_rows = inputs["holdout_rows"]
    pool, foils = clean_union(fit["pool"][train_rows], fit["lexical400"][train_rows], 50000)
    identity = {"source_sha256": sha(__file__), "plan_sha256": args.plan_sha, "views_manifest_sha256": VIEWS_MANIFEST_SHA,
        "prepared_sha256": PREPARED_SHA, "active_gpu_count": 1, "visible_gpu_count": torch.cuda.device_count(),
        "reference_source_sha256": REFERENCE_SOURCE_SHA, "input_records": inputs["records"],
        "train_rows_sha256": array_sha(train_rows), "holdout_rows_sha256": array_sha(held_rows),
        "alias_groups_sha256": array_sha(groups), "data_hashes": inputs["manifest"].get("data_hashes"),
        "training_only_selected_fields": True, "original_dev_bytes_opened": False, "config_sha256": signature(CONFIG)}
    atomic_json(output / "identity.json", identity)
    atomic_json(output / "environment.json", {"torch": torch.__version__, "numpy": np.__version__, "cuda": torch.version.cuda,
        "active_gpu_count": 1, "visible_gpu_count": torch.cuda.device_count(), "threads": torch.get_num_threads(), "precision": "float32"})
    store = FeatureStore(inputs["doc"], inputs["doc_valid"], inputs["query"], fit["view_valid"], args.device, clock)
    def rehash():
        verify(__file__, identity["source_sha256"], clock=clock); verify(args.plan, args.plan_sha, clock=clock)
        for key, path in inputs["paths"].items(): verify(path, inputs["records"][key]["sha256"], inputs["records"][key]["size"], clock)
    def held():
        p, a = clean_union(fit["pool"][held_rows], fit["lexical400"][held_rows], 50000)
        return held_rows, p, a, fit["gold"][held_rows]
    emit(stage=1, selected_train=len(train_rows), holdout_rows=len(held_rows), active_gpu_count=1, remaining_seconds=clock.remaining())
    return execute_pilot(store, train_rows, pool, foils, fit["gold"][train_rows], groups, output, identity, clock, held, rehash)


def self_test():
    """Only fabricated unit vectors, models, numeric fields and temporary files."""
    torch.set_num_threads(1); seed_all(); checks = 0
    def ok(value):
        nonlocal checks
        assert bool(value); checks += 1
    def reject(fn, code=None):
        nonlocal checks
        try: fn()
        except Error as e:
            assert code is None or e.code == code; checks += 1; return
        raise AssertionError()
    b, c, a, v, dim = 2, 4, 16, 5, 6
    q = torch.randn(b, v, dim); valid = torch.tensor([[1, 1, 0, 1, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)
    d, anchor = torch.randn(b, c, dim), torch.randn(b, a, dim)
    rd, ra = torch.randn(b, c, v), torch.randn(b, a, v)
    model = FoilComparator(True, dim, 4)
    baseline = (rd * valid[:, None]).sum(-1) / valid.sum(1, keepdim=True)
    ok(torch.equal(model(q, valid, d, anchor, rd, ra), baseline))
    near = rd.clone(); near[:, 1] = near[:, 0]; near[:, 1, 0] = torch.nextafter(near[:, 0, 0], torch.full((b,), torch.inf))
    ok(torch.equal(model(q, valid, d, anchor, near, ra), (near * valid[:, None]).sum(-1) / valid.sum(1, keepdim=True)))
    ok(not model.attention(q, valid, d, anchor)[~valid[:, None, None].expand(b, c, a, v)].any())
    reject(lambda: model(q, torch.zeros_like(valid), d, anchor, rd, ra), 6)
    reject(lambda: model(q, valid, d, anchor[:, :15], rd, ra[:, :15]), 3)
    with torch.no_grad(): model.gate[-1].weight.normal_(0, .2)
    ab = model.comparison(q, valid, d[:, :1], anchor[:, :1], rd[:, :1], ra[:, :1])
    ba = model.comparison(q, valid, anchor[:, :1], d[:, :1], ra[:, :1], rd[:, :1])
    ok(torch.equal(ab, -ba)); ok(torch.equal(model.comparison(q, valid, d[:, :1], d[:, :1], rd[:, :1], rd[:, :1]), torch.zeros_like(ab)))
    x, y, z = d[:, :1], d[:, 1:2], d[:, 2:3]; rx, ry, rz = rd[:, :1], rd[:, 1:2], rd[:, 2:3]
    cycle = model.comparison(q, valid, x, y, rx, ry) + model.comparison(q, valid, y, z, ry, rz) + model.comparison(q, valid, z, x, rz, rx)
    ok(float(cycle.detach().abs().max()) > 1e-5)  # Separable f(d)-f(a) would telescope to zero.
    before = model(q, valid, d, anchor, rd, ra); perm = torch.tensor([4, 2, 0, 3, 1])
    ok(torch.allclose(before, model(q[:, perm], valid[:, perm], d, anchor, rd[:, :, perm], ra[:, :, perm]), atol=1e-6))
    ap = torch.randperm(16); ok(torch.allclose(before, model(q, valid, d, anchor[:, ap], rd, ra[:, ap]), atol=1e-6))
    cp = torch.randperm(c); ok(torch.equal(before[:, cp], model(q, valid, d[:, cp], anchor, rd[:, cp], ra)))
    model.zero_grad(); model(q, valid, d, anchor, rd, ra).sum().backward()
    ok(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))
    centered_grads = [p.grad.clone() for p in model.parameters()]
    model.zero_grad(); model.comparison(q, valid, d, anchor, rd, ra).mean(-1).sum().backward()
    ok(all(torch.allclose(g, p.grad, atol=2e-6, rtol=2e-5) for g, p in zip(centered_grads, model.parameters())))
    actual = model(q, valid, d, anchor, rd, ra)
    native = model.comparison(q, valid, d, anchor, rd, ra).mean(-1)
    gauge = actual - native
    ok(torch.allclose(gauge, gauge[:, :1].expand_as(gauge), atol=2e-6))
    control = FoilComparator(False, dim, 4); control.load_state_dict(model.state_dict())
    ct = control.attention(q, valid, d, anchor)
    ok(torch.equal(ct[:, :1, :1].expand_as(ct), ct))
    ids = np.arange(100, dtype=np.int32); clean = np.tile(ids[:50], (10, 1)); lex = np.tile(ids[20:], (10, 1))
    pool, foils = clean_union(clean, lex, 100)
    ok(pool.shape == (10, 450) and np.array_equal(pool[0, :100], ids)); ok(np.array_equal(foils[0], ids[:16]))
    ok((pool[:, 100:] == -1).all())
    groups = ids.copy(); groups[1] = 0; gold = np.zeros(10, np.int32)
    eligible, negatives, stats = eligible_training(pool, gold, groups)
    ok(0 in foils[0] and 1 in foils[0]); ok(not np.isin(negatives[0], [0, 1]).any())
    missing_pool = pool.copy(); missing_pool[0, 0] = -1
    e, n, st = eligible_training(missing_pool, gold, groups); ok(len(e) == 9 and st["gold_absent_excluded"] == 1 and st["refilled"] is False)
    s1, s2 = Sampler(eligible, negatives, gold), Sampler(eligible, negatives, gold)
    state = s1.state(); r1, i1 = s1.batch(); r2, i2 = s2.batch()
    ok(np.array_equal(r1, r2) and np.array_equal(i1, i2)); ok(i1.shape == (8, 64) and all(len(np.unique(row)) == 64 for row in i1))
    s1.restore(state); r2, i2 = s1.batch(); ok(np.array_equal(r1, r2) and np.array_equal(i1, i2))
    fg = np.arange(16000, dtype=np.int32); flags = internal_flags(fg)
    tr, he = pilot_split(fg, flags); ok(flags.sum() == 1600 and len(tr) == 2048 and len(he) == 512)
    ok(not flags[np.r_[tr, he]].any() and not np.isin(fg[tr], fg[he]).any())
    tr2, he2 = pilot_split(fg, flags); ok(np.array_equal(tr, tr2) and np.array_equal(he, he2))
    reject(lambda: emit(private="text"), 6)
    ok(forecast_allowed([.1, .2], [.1, .2], [.1, .1], 1, 512, 1000)[0])
    ok(not forecast_allowed([10, 10], [1, 1], [1, 1], 1, 512, 100)[0])
    rng = capture_rng(); x = torch.rand(3); restore_rng(rng); ok(torch.equal(x, torch.rand(3)))
    ok(rng_hash(rng) == rng_hash(rng)); reject(lambda: Clock(float("nan")), 2)
    def vectors(n, views):
        x = np.random.default_rng(12 + n).normal(size=(n, views, dim)).astype(np.float32)
        return (x / np.linalg.norm(x, axis=-1, keepdims=True)).astype(np.float16)
    dv, qv = vectors(100, 3), vectors(14, 5); dm, qm = np.ones((100, 3), np.uint8), np.ones((14, 5), np.uint8)
    duplicate = dv.copy(); duplicate[1] = duplicate[0, ::-1]
    ag = alias_groups(duplicate, dm); ok(ag[0] == ag[1]); ok(len(np.unique(ag)) == 99)
    with tempfile.TemporaryDirectory(prefix="foil_synthetic_") as td:
        root = Path(td); zpath = root / "selected.npz"
        np.savez(zpath, gold=np.arange(3, dtype=np.int32), tokens=np.asarray([object()], dtype=object))
        ok(np.array_equal(selected_npz(zpath, {"gold": ((3,), "<i4")})["gold"], np.arange(3)))
        reject(lambda: selected_npz(zpath, {"gold": ((4,), "<i4")}))
        p = root / "atomic.json"; atomic_json(p, {"ok": 1}); ok(read(p) == {"ok": 1})
        reject(lambda: atomic_json(p, {}), 4); reject(lambda: verify(p, "0" * 64))
        need_plan = {"version": 1, "kind": "foil_review_comparator_plan_v1", "signed_by": "PM", "source_sha256": sha(__file__),
            "views_kernel": VIEWS_KERNEL, "views_manifest_sha256": VIEWS_MANIFEST_SHA, "prepared_sha256": PREPARED_SHA,
            "protocol": CONFIG, "original_dev_used": False, "test_used": False, "audit_used": False,
            "resource": {"gpu_count": 1, "child_seconds": 1800, "outer_seconds": 2400, "paid": False}}
        check_plan(need_plan); ok(True); bad = copy.deepcopy(need_plan); bad["source_sha256"] = "0" * 64
        reject(lambda: check_plan(bad)); bad = copy.deepcopy(need_plan); bad["resource"]["child_seconds"] = 1800.0
        reject(lambda: check_plan(bad))
        store = FeatureStore(dv, dm, qv, qm, "cpu", Clock(1800), False)
        q0, v0 = store.queries(np.arange(8)); m = FoilComparator(True, dim, 4)
        zero_check(m, store, q0, v0, pool[:8], foils[:8]); ok(True)
        out = root / "run"; out.mkdir(); held_called = []
        def held():
            ok((out / "control_terminal.pt").is_file() and (out / "foil_terminal.pt").is_file())
            seal = read(out / "models_frozen.json"); ok(seal["holdout_scored"] is False)
            held_called.append(1)
            return np.arange(10, 14), pool[:4], foils[:4], np.asarray([0, 99, 101, 5], np.int32)
        with contextlib.redirect_stdout(io.StringIO()):
            result = execute_pilot(store, np.arange(10), pool, foils, gold, ids, out, {"synthetic": True}, Clock(1800), held, lambda: None, production=False, updates=3)
        ok(held_called == [1] and result["holdout_rows"] == 4 and result["coverage_hits"] == 3)
        done = read(out / "completion.json"); ok(done["complete"] is True and len(done["files"]) == 4)
        ok(all(record(out / n) == rec for n, rec in done["files"].items()))
        seal = read(out / "models_frozen.json"); ok(len(set(seal["initial_model_sha256"].values())) == 1)
        ok(len(set(seal["batch_stream_sha256"].values())) == 1)
        profile = read(out / "profile.json")
        ok(all(profile["arms"][n]["reset_exact"] and profile["arms"][n]["baseline_bitwise_equal"] for n in ARMS))
        ok(len(set(profile["initial_rng_sha256"].values())) == len(set(profile["initial_sampler_sha256"].values())) == 1)
        for name in ARMS:
            pt = torch.load(out / (name + "_terminal.pt"), weights_only=False); ok(pt["updates"] == 3)
        # A budget refusal cannot publish terminals, call holdout, or claim a completed negative.
        denied = root / "denied"; denied.mkdir(); calls = []
        with contextlib.redirect_stdout(io.StringIO()):
            reject(lambda: execute_pilot(store, np.arange(10), pool, foils, gold, ids, denied, {}, Clock(1),
                lambda: calls.append(1), lambda: None, production=False, updates=1), 4)
        ok(not calls and not (denied / "completion.json").exists() and not (denied / "control_terminal.pt").exists())
    emit(self_test_passed=1, checks=checks)


def main(argv=None):
    class Parser(argparse.ArgumentParser):
        def error(self, message): raise Error(2)
    p = Parser(description=__doc__); sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("self-test"); cp = sub.add_parser("check-plan")
    cp.add_argument("--plan", required=True); cp.add_argument("--plan-sha", required=True)
    r = sub.add_parser("run")
    for name in ("views-dir", "views-manifest-sha", "prepared-dir", "prepared-sha", "plan", "plan-sha", "run-dir"):
        r.add_argument("--" + name, required=True)
    r.add_argument("--max-seconds", type=float, default=CHILD_MAX_CAP)
    r.add_argument("--device", default="cuda:0")
    try:
        a = p.parse_args(argv)
        if a.command == "self-test": self_test()
        elif a.command == "check-plan": verify(a.plan, a.plan_sha); check_plan(read(a.plan)); emit(plan_valid=1)
        else: run(a)
        return 0
    except torch.cuda.OutOfMemoryError: emit(error=5); return 5
    except Exception as e:
        code = getattr(e, "code", 8); code = code if type(code) is int and 1 <= code <= 99 else 8
        emit(error=code); return code


if __name__ == "__main__": raise SystemExit(main())
