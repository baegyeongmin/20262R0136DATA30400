"""CONDITIONAL catalog-B DEV export: exact internal replay FIRST, then one anonymous DEV-600 export.

run --core FILE --preparer FILE --prepared-dir D --prepared-sha H --model-dir M
    --run-receipt J --run-receipt-sha H --collection-receipt J --collection-receipt-sha H
    --completion J --completion-sha H --b-terminal PT --b-terminal-sha H --b-anchors NPY --b-anchors-sha H
    --b-top200 NPZ --b-top200-sha H --decision J --decision-sha H
    (--parent-prepared-dir P --native-dev-pool NPZ | --parent-archive ZIP --parent-archive-sha H --parent-extract-dir NEW)
    --run-dir NEW [--max-seconds 1500]
Archive mode: AFTER the replay proof, ONLY prepared/multiview_prepared.json, prepared/dev.npz and dev/pool_dev.npz are
streamed out of the raw-SHA-pinned archive (exact size + SHA each; --parent-archive-sha is the ZIP's own SHA-256) into a
fresh extract dir OUTSIDE the run dir (dev.npz never lands in run outputs); no other member is read.
self-test   (CPU, tiny fabricated model/arrays/JSON; no real asset, weight, data or API)

Inert unless the PM decision cites the d887 completion with promote_internal_only and B - A >= 32 hits@10 on the
internal 1600. Reuses the frozen d887 core (model, LoRA, encode, normalise, rank) and beb0 preparer (query packing)
by SHA. The inline profile uses FIT rows and a synthetic label-free pool only; original DEV files are verified and
opened ONLY after the restored B terminal reproduces the run's internal-1600 top-200 bit-exactly. No DEV gold, no
metric, no CSV, no TEST. Errors: 2 CLI, 3 missing, 4 budget/state, 5 device, 6 numeric, 7 integrity.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
PROCESS_START = time.monotonic()
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
sys.dont_write_bytecode = True
if __name__ == "__main__" and sys.argv[1:] == ["self-test"]: os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
CORE = ("gpu_catalog_identity_pilot_v1.py", "d887338ffaaae281bd8ec90db3b9701a7dd3c1006c073d87937f55840850a4a9")
PREPARER = ("catalog_identity_prepare_v1.py", "beb0bde4b37774197ff272a9ed11a343bccb34187a93e742b16d50f8f3b7cd2c")
PINS = {
    "parent_manifest": ("b5e8a5b91bac66f56b0a6870d85c9ef5076caaa81c6dbd972b545fa7e9295be9", 8115),
    "dev_npz": ("72c70fdeeaf415a2abda2cd14adbf7dac2d16d034785d0ceb36b395511f4255b", 12579770),
    "pool": ("cbb1c1ac845b2765af83cdd0ba612bba9f38cf0bffdd09e83217ea7fa1a19632", 4856512),
    "dev_order_legacy": "3547803978fc48748779dcfdd15e8b571be9aafb78514822caa9ac3a03fcf2a6",
}
DATA_HASHES = {"catalog.json": "8862de3da0ad211eae04beff4dfeecabbc4ba68a346e014b63670bb9362f440d",
    "train_gold.json": "8802f520f524f430ab796fc15ab14bb6acc6f6d0c414573faf5258798df4c80c",
    "test_queries.json": "3f175c4a9517df20b15547b04f5ac556ccee56c51862d0ebc0705477429d87a8"}
COUNTS = {"internal": 1600, "dev": 2000, "catalog": 50000, "pool": 600, "dim": 768, "top": 200}
CHILD_MAX_CAP, OUTER_CAP = 1500, 1800
QUERY_PREFIX = [23032, 1024]
CONFIG = {"kind": "catalog_b_dev_export_v1", "version": 1, "core_sha256": CORE[1], "preparer_sha256": PREPARER[1],
    "arm": "b", "min_internal_net_hits10": 32, "encode_batch": 64, "precision": "fp16_autocast_fp32_pool_loss",
    "data_parallel": True, "gpu_count": 2, "anchor_dtype": "float16_renorm_float32", "similarity": "cosine",
    "dev_pool": "native_dev600", "dev_packing": "beb0_pack_query_five101_native512", "profile": "fit_only_plus_synthetic_pool",
    "profile_repeats": 3, "forecast_factor": 1.5, "reserve_seconds": 300, "child_seconds": CHILD_MAX_CAP,
    "outer_seconds": OUTER_CAP, "future_append_weight": 1.0, "future_rrf_offset": 30, "future_parent_hits": 1502,
    "combine_with_other_arms": False, "dev_gold_read": False, "test_used": False}


class Error(Exception):
    def __init__(self, code=7): self.code = code
def need(v, code=7):
    if not v: raise Error(code)
def canonical(v): return json.dumps(v, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
def signature(v): return hashlib.sha256(canonical(v)).hexdigest()
def legacy_signature(v): return hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()
def valid_sha(v): return type(v) is str and len(v) == 64 and all(c in "0123456789abcdef" for c in v)
def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""): h.update(b)
    return h.hexdigest()
def record(path):
    p = Path(path); need(p.is_file() and not any(q.is_symlink() for q in (p, *p.parents)), 3)
    return {"sha256": sha(p), "size": p.stat().st_size}
def verify(path, digest, size=None):
    need(valid_sha(digest), 2); r = record(path); need(r["sha256"] == digest and (size is None or r["size"] == size)); return r
def read(path):
    need(Path(path).stat().st_size <= 8 << 20, 3)
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=lambda c: need(False, 6))
def subset(obj, expected):
    need(type(obj) is dict)
    for k, v in expected.items(): need(k in obj and type(obj[k]) is type(v) and canonical(obj[k]) == canonical(v))
def emit(**values):
    need(all(type(v) in (int, float) and math.isfinite(v) for v in values.values()), 6)
    print(json.dumps(values, sort_keys=True), flush=True)
def write_new(path, obj):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(obj, f, sort_keys=True, allow_nan=False); f.write("\n"); f.flush(); os.fsync(f.fileno())
    return sha(path)
def load_module(pair, alias):
    p = ROOT / pair[0]; verify(p, pair[1])
    spec = importlib.util.spec_from_file_location(alias, p); m = importlib.util.module_from_spec(spec)
    sys.modules[alias] = m; spec.loader.exec_module(m); verify(p, pair[1]); return m


class Clock:
    def __init__(self, cap, start):
        need(type(cap) in (int, float) and math.isfinite(cap) and 0 < cap <= CHILD_MAX_CAP, 2); self.cap, self.start = float(cap), start
    def remaining(self): return self.cap - (time.monotonic() - self.start)
    def check(self): need(self.remaining() > 0, 4)


def check_gate(args, inputs, own_sha):
    """Run receipt -> collection receipt -> completion -> terminal/anchors/top200, and the PM decision. JSON only."""
    run_r, coll, comp, dec = (read(inputs[k]["path"]) for k in ("run_receipt", "collection", "completion", "decision"))
    subset(run_r, {"phase": "run", "mode": "full", "no_run": False, "core_sha256": CORE[1], "preparer_sha256": PREPARER[1],
        "prepared_sha256": args.prepared_sha})
    subset(coll, {"kind": "catalog_identity_collection_v1", "complete": True, "run_receipt_sha256": args.run_receipt_sha,
        "core_sha256": CORE[1], "array_or_model_decoded": False})
    need(coll["files"]["completion.json"] == inputs["completion"]["record"])
    need(coll["files"]["b_terminal.pt"] == inputs["b_terminal"]["record"])
    subset(comp, {"version": 1, "kind": "catalog_identity_paired_complete_v1", "complete": True, "promote_internal_only": True,
        "dev_used": False, "test_used": False, "audit_used": False, "comparison_axis": "catalog_ssl_curriculum_including_782_extra_updates"})
    subset(comp["identity"], {"source_sha256": CORE[1], "preparer_sha256": PREPARER[1], "prepared_sha256": args.prepared_sha})
    for name in ("b_terminal.pt", "b_anchors.npy", "b_internal_top200.npz"):
        need(comp["files"][name] == inputs[name.split(".")[0].replace("b_internal_top200", "b_top200")]["record"])
    a10, b10 = comp["metrics"]["a"]["hits10"], comp["metrics"]["b"]["hits10"]
    need(type(a10) is int and type(b10) is int and b10 - a10 >= CONFIG["min_internal_net_hits10"], 4)
    subset(dec, {"version": 1, "kind": "catalog_b_dev_export_decision_v1", "signed_by": "PM", "source_sha256": own_sha,
        "core_sha256": CORE[1], "preparer_sha256": PREPARER[1], "run_receipt_sha256": args.run_receipt_sha,
        "collection_receipt_sha256": args.collection_receipt_sha, "completion_sha256": args.completion_sha,
        "b_terminal_sha256": args.b_terminal_sha, "b_anchors_sha256": args.b_anchors_sha, "b_internal_top200_sha256": args.b_top200_sha,
        "internal_b_minus_a_hits10": b10 - a10, "dev_quality_seen": False, "test_used": False,
        "future_append_weight": 1.0, "future_rrf_offset": 30, "future_parent_hits": 1502, "combine_with_other_arms": False})
    return comp


def load_terminal(path, comp, core):
    state = torch.load(path, map_location="cpu", weights_only=True)
    need(type(state) is dict and state.get("validation_used") is False and type(state.get("adapter")) is dict, 7)
    need(canonical(state["identity"]) == canonical(comp["identity"]))
    adapter = state["adapter"]; need(all(type(k) is str and isinstance(v, torch.Tensor) and bool(torch.isfinite(v).all()) for k, v in adapter.items()), 6)
    return adapter


def load_anchors(path, n, dim):
    a = np.load(path, allow_pickle=False); need(a.dtype == np.float16 and a.shape == (n, dim), 7)
    need(bool(np.isfinite(a).all()) and bool((np.linalg.norm(a.astype(np.float32), axis=1) > 0).all()), 6); return a


def load_top200(path, rows, top):
    with np.load(path, allow_pickle=False) as z:
        need(set(z.files) == {"rows", "top200"}); r, t = z["rows"].copy(), z["top200"].copy()
    need(r.dtype == np.int32 and np.array_equal(r, rows.astype(np.int32)) and t.dtype == np.int32 and t.shape == (len(rows), top)); return t


ARCHIVE_MEMBERS = {"prepared/multiview_prepared.json": "parent_manifest", "prepared/dev.npz": "dev_npz", "dev/pool_dev.npz": "pool"}


def parent_mode(args):
    dir_mode = args.parent_prepared_dir is not None or args.native_dev_pool is not None
    zip_mode = args.parent_archive is not None or args.parent_archive_sha is not None or args.parent_extract_dir is not None
    need(dir_mode != zip_mode, 2)
    if dir_mode: need(args.parent_prepared_dir is not None and args.native_dev_pool is not None, 2)
    else:
        need(args.parent_archive is not None and valid_sha(args.parent_archive_sha) and args.parent_extract_dir is not None, 2)
        x, r = Path(args.parent_extract_dir).absolute(), Path(args.run_dir).absolute()
        need(not x.exists() and x != r and r not in x.parents and x not in r.parents, 2)
    return "directory" if dir_mode else "archive"


def parent_inputs(args, out, pins):
    """Called ONLY after the replay proof. Directory mode: as given. Archive mode: stream out exactly 3 pinned members."""
    if parent_mode(args) == "directory": return Path(args.parent_prepared_dir), Path(args.native_dev_pool), None
    import stat, zipfile
    archive_rec = verify(args.parent_archive, args.parent_archive_sha)
    dest = Path(args.parent_extract_dir).absolute(); need(not dest.exists(), 4); dest.mkdir(parents=True)
    with zipfile.ZipFile(args.parent_archive) as zf:
        infos = zf.infolist(); names = [i.filename for i in infos]; need(len(names) == len(set(names)))
        for name, key in ARCHIVE_MEMBERS.items():
            digest, size = pins[key]; info = zf.getinfo(name)
            need(not info.is_dir() and stat.S_IFMT(info.external_attr >> 16) != stat.S_IFLNK and not info.flag_bits & 1 and info.file_size == size)
            target = dest / name; need(target.resolve().is_relative_to(dest.resolve())); target.parent.mkdir(parents=True, exist_ok=True)
            h, total = hashlib.sha256(), 0
            with zf.open(info) as src, target.open("xb") as f:
                for block in iter(lambda: src.read(min(4 << 20, size - total + 1)), b""):
                    total += len(block); need(total <= size); h.update(block); f.write(block)
                f.flush(); os.fsync(f.fileno())
            need(total == size and h.hexdigest() == digest)
    return dest / "prepared", dest / "dev" / "pool_dev.npz", archive_rec


def scoring_config(own, args, assets):
    """Model + encoding identity only: no split, pool, query, proof, decision or metric field."""
    return {"version": 1, "kind": "catalog_b_scoring_v1", "source_sha256": own, "core_sha256": CORE[1], "preparer_sha256": PREPARER[1],
        "prepared_sha256": args.prepared_sha, "arm": "b", "base_weights": assets.get("model.safetensors"),
        "b_terminal_sha256": args.b_terminal_sha, "b_anchors_sha256": args.b_anchors_sha, "catalog_rows": COUNTS["catalog"],
        "dim": COUNTS["dim"], "encode_batch": CONFIG["encode_batch"], "precision": CONFIG["precision"],
        "data_parallel": CONFIG["data_parallel"], "anchor_dtype": CONFIG["anchor_dtype"], "similarity": CONFIG["similarity"],
        "query_packing": "beb0_pack_query_five101_native512", "query_prefix": QUERY_PREFIX}


@torch.no_grad()
def score_pool(queries, anchors_norm, pool, device, clock=None):
    out = np.full(pool.shape, -np.inf, np.float32)
    for start in range(0, len(pool), 64):
        if clock: clock.check()
        p = torch.as_tensor(pool[start:start + 64].astype(np.int64), device=device); valid = p >= 0
        s = torch.einsum("bd,bkd->bk", queries[start:start + 64].float(), anchors_norm[p.clamp_min(0)]).masked_fill(~valid, -torch.inf)
        out[start:start + 64] = s.cpu().numpy()
    need(bool(np.isfinite(out[pool >= 0]).all()) and bool(np.isneginf(out[pool < 0]).all()), 6); return out


def forecast(profile, hash_seconds, counts):
    steady = {k: max(v[-2:]) for k, v in profile.items()}
    chunks_internal, chunks_dev = math.ceil(counts["internal"] / 64), math.ceil(counts["dev"] / 64)
    raw = chunks_internal * (steady["encode64"] + steady["rank64"]) + chunks_dev * (steady["encode64"] + steady["score64"]) + 2 * hash_seconds
    return CONFIG["forecast_factor"] * raw + CONFIG["reserve_seconds"]


def execute(args, *, core, prep, model_factory, load_fit, device, counts=COUNTS, pins=PINS, production=True, start=PROCESS_START):
    clock = Clock(args.max_seconds, start); own = sha(__file__); t0 = time.monotonic(); parent_mode(args)
    out = Path(args.run_dir).absolute(); need(not out.exists(), 4)
    inputs = {}
    for key, path_attr, sha_attr in (("run_receipt", "run_receipt", "run_receipt_sha"), ("collection", "collection_receipt", "collection_receipt_sha"),
            ("completion", "completion", "completion_sha"), ("b_terminal", "b_terminal", "b_terminal_sha"), ("b_anchors", "b_anchors", "b_anchors_sha"),
            ("b_top200", "b_top200", "b_top200_sha"), ("decision", "decision", "decision_sha")):
        path = Path(getattr(args, path_attr)); inputs[key] = {"path": path, "record": verify(path, getattr(args, sha_attr))}
    comp = check_gate(args, inputs, own)
    assets = core.verify_assets(prep, args.model_dir) if production else {}
    fit = load_fit(); hash_seconds = max(time.monotonic() - t0, 1e-6)
    if production:
        need(torch.cuda.is_available() and torch.cuda.device_count() == 2 and all("T4" in torch.cuda.get_device_name(i) for i in range(2)), 5)
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(42); np.random.seed(42); torch.use_deterministic_algorithms(True)
    net = model_factory(args.model_dir); adapter = load_terminal(inputs["b_terminal"]["path"], comp, core)
    core.restore_adapter(net, adapter); need(core.adapter_hash(core.adapter_state(net)) == core.adapter_hash(adapter)); net.eval()
    rows = np.flatnonzero(fit["internal_validation"] == 1); need(len(rows) == counts["internal"])
    anchors = load_anchors(inputs["b_anchors"]["path"], counts["catalog"], counts["dim"])
    anchors_norm = core.normalize_anchors(torch.as_tensor(anchors, device=device))
    expected = load_top200(inputs["b_top200"]["path"], rows, counts["top"])
    out.mkdir(parents=True)
    write_new(out / "attempt.json", {"kind": "catalog_b_dev_export_attempt_v1", "source_sha256": own, "inputs": {k: v["record"] for k, v in inputs.items()},
        "assets": assets, "dev_opened": False, "quality_seen": False})
    # Profile: FIT rows + a synthetic label-free pool only (no original DEV array).
    prof = {"encode64": [], "rank64": [], "score64": []}; probe = rows[:64]
    synthetic = np.stack([np.random.default_rng(42 + i).permutation(counts["catalog"])[:counts["pool"]] for i in range(len(probe))]).astype(np.int32)
    def timed(fn):
        clock.check()
        if production: torch.cuda.synchronize()
        s = time.monotonic(); v = fn()
        if production: torch.cuda.synchronize()
        return v, max(time.monotonic() - s, 1e-6)
    for _ in range(CONFIG["profile_repeats"]):
        with torch.no_grad(): q, s = timed(lambda: core.encode(net, fit["query_ids"][probe], fit["query_mask"][probe], device, 64, clock))
        prof["encode64"].append(s)
        _, s = timed(lambda: core.rank_full(q, anchors, device, clock)); prof["rank64"].append(s)
        _, s = timed(lambda: score_pool(q, anchors_norm, synthetic, device, clock)); prof["score64"].append(s)
    estimate = forecast(prof, hash_seconds, counts); admitted = estimate <= clock.remaining()
    write_new(out / "profile.json", {"profile": prof, "hash_seconds": hash_seconds, "estimate_seconds": estimate,
        "remaining_seconds": clock.remaining(), "admitted": admitted, "dev_opened": False})
    emit(stage=1, admitted=int(admitted), estimated_seconds=estimate, remaining_seconds=clock.remaining())
    need(admitted, 4)
    # Exact internal-1600 replay BEFORE any original DEV file is verified or opened.
    with torch.no_grad(): q = core.encode(net, fit["query_ids"][rows], fit["query_mask"][rows], device, 64, clock)
    top = core.rank_full(q, anchors, device, clock); need(top.dtype == np.int32 and top.tobytes() == expected.tobytes(), 7)
    replay = write_new(out / "replay_proof.json", {"kind": "catalog_b_internal_replay_v1", "rows": len(rows), "top": counts["top"],
        "top200_bit_equal": True, "b_top200_sha256": args.b_top200_sha, "dev_opened": False})
    emit(stage=2, replay_bit_equal=1, rows=len(rows))
    # Original DEV: parent manifest -> dev.npz (content keys only) -> native DEV600 pool.
    parent, pool_path, archive_rec = parent_inputs(args, out, pins)
    pm_rec = verify(parent / "multiview_prepared.json", *pins["parent_manifest"]); pm = read(parent / "multiview_prepared.json")
    need(pm["files"]["dev.npz"] == {"sha256": pins["dev_npz"][0], "size": pins["dev_npz"][1]})
    need(pm["legacy_alignment"]["dev_order_sha256"] == pins["dev_order_legacy"])
    dev_rec = verify(parent / "dev.npz", *pins["dev_npz"]); pool_rec = verify(pool_path, *pins["pool"])
    with np.load(parent / "dev.npz", allow_pickle=False) as z: content, attention = z["input_ids"].copy(), z["attention_mask"].copy()
    need(content.shape == (counts["dev"], 5, 192))
    ids, masks = prep.pack_query(content, attention, QUERY_PREFIX); prep.validate_native(ids, masks, (counts["dev"], 512), QUERY_PREFIX)
    with np.load(pool_path, allow_pickle=False) as z: pool, qids = z["pool"].copy(), z["query_ids"].copy()
    need(pool.dtype == np.int32 and pool.shape == (counts["dev"], counts["pool"]) and bool(((pool >= -1) & (pool < counts["catalog"])).all()))
    need(all(len(set(r[r >= 0].tolist())) == int((r >= 0).sum()) for r in pool))
    qids = qids.astype(str); need(len(set(qids.tolist())) == counts["dev"] and legacy_signature(qids.tolist()) == pins["dev_order_legacy"])
    with torch.no_grad(): qd = core.encode(net, ids, masks, device, 64, clock)
    scores = score_pool(qd, anchors_norm, pool, device, clock)
    # Close the input chain, then export (7-key ABI) and receipt LAST.
    for k, v in inputs.items(): need(record(v["path"]) == v["record"])
    need(record(parent / "multiview_prepared.json") == pm_rec and record(parent / "dev.npz") == dev_rec and record(pool_path) == pool_rec)
    if archive_rec is not None: need(record(args.parent_archive) == archive_rec)
    need(sha(__file__) == own); clock.check()
    # Split-INDEPENDENT scoring config (identical for any future split); split/proofs/decision live in the receipt.
    cfg = scoring_config(own, args, assets)
    model = signature(cfg)
    with (out / "dev_scores.npz").open("xb") as f:
        np.savez(f, pool=pool, scores=scores, query_ids=qids, checkpoint_sha256=np.array(args.b_terminal_sha), model_sha256=np.array(model),
            scoring_config_json=np.array(canonical(cfg).decode()), data_hashes_json=np.array(canonical(DATA_HASHES).decode())); f.flush(); os.fsync(f.fileno())
    receipt = write_new(out / "dev_receipt.json", {"version": 1, "kind": "catalog_b_dev_export_receipt_v1", "source_sha256": own,
        "split": "dev", "protocol": CONFIG, "scoring_config_sha256": signature(cfg), "completion_sha256": args.completion_sha,
        "decision_sha256": args.decision_sha, "collection_receipt_sha256": args.collection_receipt_sha, "run_receipt_sha256": args.run_receipt_sha,
        "model_sha256": model, "checkpoint_sha256": args.b_terminal_sha, "file": record(out / "dev_scores.npz"), "replay_proof_sha256": replay,
        "inputs": {**{k: v["record"] for k, v in inputs.items()}, "parent_manifest": pm_rec, "dev_npz": dev_rec, "native_dev_pool": pool_rec,
            "parent_archive": archive_rec}, "parent_mode": "archive" if archive_rec is not None else "directory",
        "rows": counts["dev"], "pool_width": counts["pool"], "dev_gold_read": False, "quality_seen": False, "csv_created": False,
        "test_used": False, "complete": True})
    emit(stage=3, complete=1, rows=counts["dev"], elapsed_seconds=time.monotonic() - start)
    return receipt


def run(args):
    core = load_module(CORE, "_b_export_core"); prep = core.load_preparer(ROOT / PREPARER[0], PREPARER[1])
    load_fit = lambda: prep.load_prepared(args.prepared_dir, args.prepared_sha, sections=("fit",))["fit"]
    return execute(args, core=core, prep=prep, model_factory=core.load_model, load_fit=load_fit, device=torch.device("cuda:0"))


def self_test():
    """Tiny CPU fabrications: real d887/beb0 functions, fake backbone, small counts; proves order and refusals."""
    from types import SimpleNamespace as NS
    from torch import nn
    core = load_module(CORE, "_b_export_core_test"); prep = core.load_preparer(ROOT / PREPARER[0], PREPARER[1])
    checks = 0
    def ok(v):
        nonlocal checks; need(v, 99); checks += 1
    def fails(fn, code=None):
        nonlocal checks
        try: fn()
        except Error as e: need(code is None or e.code == code, 99)
        else: need(False, 99)
        checks += 1
    class Backbone(nn.Module):
        def __init__(self):
            super().__init__(); g = torch.Generator().manual_seed(1)
            self.emb = nn.Parameter(torch.randn(30522, 16, generator=g), requires_grad=False)
            self.lora_a = nn.Parameter(torch.zeros(16, 16))
        def forward(self, input_ids, attention_mask):
            return NS(last_hidden_state=self.emb[input_ids] + self.emb[input_ids] @ self.lora_a)
    counts = {"internal": 6, "dev": 5, "catalog": 256, "pool": 20, "dim": 16, "top": 200}
    factory = lambda _: core.Encoder(Backbone()).eval()
    rng = np.random.default_rng(3)
    def content(n):
        c = np.zeros((n, 5, 192), np.int32); m = np.zeros((n, 5, 192), np.uint8)
        for i in range(n):
            for v in range(5):
                L = int(rng.integers(3, 30)); c[i, v, :L] = rng.integers(1000, 29000, L); m[i, v, :L] = 1
        return c, m
    fc, fm = content(12); fq, fqm = prep.pack_query(fc, fm, QUERY_PREFIX)
    flags = np.zeros(12, np.uint8); flags[[1, 3, 4, 7, 9, 11]] = 1
    fit = {"query_ids": fq, "query_mask": fqm, "internal_validation": flags}
    trained = factory(None); state = {"backbone.lora_a": torch.full((16, 16), .01)}
    core.restore_adapter(trained, state)
    anchors = rng.standard_normal((256, 16)).astype(np.float16)
    rows = np.flatnonzero(flags == 1)
    with torch.no_grad(): q = core.encode(trained, fq[rows], fqm[rows], torch.device("cpu"), 64)
    top = core.rank_full(q, anchors, torch.device("cpu"))
    with tempfile.TemporaryDirectory(dir=ROOT / "output") as td:
        t = Path(td); identity = {"source_sha256": CORE[1], "preparer_sha256": PREPARER[1], "prepared_sha256": "c" * 64}
        torch.save({"identity": identity, "adapter": state, "stats": {"applied": 500}, "validation_used": False}, t / "b_terminal.pt")
        np.save(t / "b_anchors.npy", anchors); np.savez(t / "b_top200.npz", rows=rows.astype(np.int32), top200=top)
        files = {"b_terminal.pt": record(t / "b_terminal.pt"), "b_anchors.npy": record(t / "b_anchors.npy"), "b_internal_top200.npz": record(t / "b_top200.npz")}
        comp = {"version": 1, "kind": "catalog_identity_paired_complete_v1", "complete": True, "promote_internal_only": True, "dev_used": False,
            "test_used": False, "audit_used": False, "comparison_axis": "catalog_ssl_curriculum_including_782_extra_updates", "identity": identity,
            "files": files, "metrics": {"a": {"hits10": 900}, "b": {"hits10": 940}}}
        (t / "completion.json").write_text(json.dumps(comp)); run_r = {"phase": "run", "mode": "full", "no_run": False, "core_sha256": CORE[1],
            "preparer_sha256": PREPARER[1], "prepared_sha256": "c" * 64}; (t / "run.json").write_text(json.dumps(run_r))
        coll = {"kind": "catalog_identity_collection_v1", "complete": True, "run_receipt_sha256": sha(t / "run.json"), "core_sha256": CORE[1],
            "array_or_model_decoded": False, "files": {"completion.json": record(t / "completion.json"), "b_terminal.pt": files["b_terminal.pt"]}}
        (t / "coll.json").write_text(json.dumps(coll))
        parent = t / "parent"; parent.mkdir(); dc, dm = content(5)
        np.savez(parent / "dev.npz", input_ids=dc, attention_mask=dm, gold=np.arange(5, dtype=np.int32))
        qids = np.array(["q%d" % i for i in range(5)]); pool = np.stack([rng.permutation(256)[:20] for _ in range(5)]).astype(np.int32); pool[0, -3:] = -1
        np.savez(t / "pool.npz", pool=pool, query_ids=qids)
        pins = {"dev_npz": (sha(parent / "dev.npz"), (parent / "dev.npz").stat().st_size), "pool": (sha(t / "pool.npz"), (t / "pool.npz").stat().st_size),
            "dev_order_legacy": legacy_signature(qids.tolist())}
        (parent / "multiview_prepared.json").write_text(json.dumps({"files": {"dev.npz": {"sha256": pins["dev_npz"][0], "size": pins["dev_npz"][1]}},
            "legacy_alignment": {"dev_order_sha256": pins["dev_order_legacy"]}}))
        pins["parent_manifest"] = (sha(parent / "multiview_prepared.json"), (parent / "multiview_prepared.json").stat().st_size)
        def decision(**o):
            d = {"version": 1, "kind": "catalog_b_dev_export_decision_v1", "signed_by": "PM", "source_sha256": sha(__file__), "core_sha256": CORE[1],
                "preparer_sha256": PREPARER[1], "run_receipt_sha256": sha(t / "run.json"), "collection_receipt_sha256": sha(t / "coll.json"),
                "completion_sha256": sha(t / "completion.json"), "b_terminal_sha256": files["b_terminal.pt"]["sha256"],
                "b_anchors_sha256": files["b_anchors.npy"]["sha256"], "b_internal_top200_sha256": files["b_internal_top200.npz"]["sha256"],
                "internal_b_minus_a_hits10": 40, "dev_quality_seen": False, "test_used": False, "future_append_weight": 1.0,
                "future_rrf_offset": 30, "future_parent_hits": 1502, "combine_with_other_arms": False}; d.update(o)
            p = t / ("dec%d.json" % time.monotonic_ns()); p.write_text(json.dumps(d)); return p
        def args(**o):
            dp = o.pop("dec", None) or decision()
            a = dict(prepared_sha="c" * 64, model_dir="unused", run_receipt=t / "run.json", run_receipt_sha=sha(t / "run.json"),
                collection_receipt=t / "coll.json", collection_receipt_sha=sha(t / "coll.json"), completion=t / "completion.json",
                completion_sha=sha(t / "completion.json"), b_terminal=t / "b_terminal.pt", b_terminal_sha=files["b_terminal.pt"]["sha256"],
                b_anchors=t / "b_anchors.npy", b_anchors_sha=files["b_anchors.npy"]["sha256"], b_top200=t / "b_top200.npz",
                b_top200_sha=files["b_internal_top200.npz"]["sha256"], decision=dp, decision_sha=sha(dp), parent_prepared_dir=parent,
                native_dev_pool=t / "pool.npz", parent_archive=None, parent_archive_sha=None, parent_extract_dir=None,
                run_dir=t / ("run%d" % time.monotonic_ns()), max_seconds=600.0); a.update(o); return NS(**a)
        opened = []
        real_load = np.load
        def spy(path, *x, **k):
            opened.append(Path(path).name); return real_load(path, *x, **k)
        go = lambda a, f=factory: execute(a, core=core, prep=prep, model_factory=f, load_fit=lambda: fit, device=torch.device("cpu"),
            counts=counts, pins=pins, production=False, start=time.monotonic())
        with __import__("contextlib").redirect_stdout(__import__("io").StringIO()):
            np.load = spy
            try:
                a = args(); go(a)
                ok("dev.npz" in opened and opened.index("b_top200.npz") < opened.index("dev.npz"))
                with real_load(Path(a.run_dir) / "dev_scores.npz", allow_pickle=False) as zf: z = {k: zf[k] for k in zf.files}
                ok(set(z) == {"pool", "scores", "query_ids", "checkpoint_sha256", "model_sha256", "scoring_config_json", "data_hashes_json"})
                ok(z["scores"].dtype == np.float32 and bool(np.isneginf(z["scores"][0, -3:]).all()) and bool(np.isfinite(z["scores"][1:]).all()))
                ok(str(z["checkpoint_sha256"]) == files["b_terminal.pt"]["sha256"] and z["query_ids"].tolist() == qids.tolist())
                sc = json.loads(str(z["scoring_config_json"]))
                ok(not any(k in sc for k in ("split", "dev_pool", "decision_sha256", "completion_sha256", "replay_proof_sha256"))
                   and not any("dev" in k or "query_ids" in k for k in sc) and str(z["model_sha256"]) == signature(sc))
                rc = read(Path(a.run_dir) / "dev_receipt.json")
                ok(rc["split"] == "dev" and rc["scoring_config_sha256"] == signature(sc) and rc["protocol"]["future_parent_hits"] == 1502)
                ok(read(Path(a.run_dir) / "replay_proof.json")["top200_bit_equal"] is True)
                # A different B adapter (no exact replay) never opens DEV.
                opened.clear()
                bad_state = {"backbone.lora_a": torch.full((16, 16), .3)}
                torch.save({"identity": identity, "adapter": bad_state, "stats": {}, "validation_used": False}, t / "bad.pt")
                bad_dec = decision(b_terminal_sha256=sha(t / "bad.pt"))
                fails(lambda: go(args(b_terminal=t / "bad.pt", b_terminal_sha=sha(t / "bad.pt"), dec=bad_dec)), 7)
                ok("dev.npz" not in opened)
                opened.clear(); fails(lambda: go(args(dec=decision(internal_b_minus_a_hits10=39)))); ok("dev.npz" not in opened)
                fails(lambda: go(args(dec=decision(dev_quality_seen=True))))
                fails(lambda: go(args(dec=decision(future_parent_hits=1500))))
                fails(lambda: go(args(decision_sha="0" * 64)))
                fails(lambda: go(args(max_seconds=0.001)), 4)  # budget refusal before replay/DEV
                comp2 = dict(comp, metrics={"a": {"hits10": 900}, "b": {"hits10": 931}}); (t / "c2.json").write_text(json.dumps(comp2))
                fails(lambda: go(args(completion=t / "c2.json", completion_sha=sha(t / "c2.json"))))  # completion not the collected one
                # Archive mode: only the 3 pinned members leave the ZIP, and only after the replay proof.
                import zipfile
                zp = t / "large_inputs.zip"
                with zipfile.ZipFile(zp, "w") as zf:
                    zf.write(parent / "multiview_prepared.json", "prepared/multiview_prepared.json"); zf.write(parent / "dev.npz", "prepared/dev.npz")
                    zf.write(t / "pool.npz", "dev/pool_dev.npz"); zf.writestr("prepared/fit.npz", b"never extracted"); zf.writestr("other/labels.npz", b"never")
                arch = lambda: dict(parent_prepared_dir=None, native_dev_pool=None, parent_archive=zp, parent_archive_sha=sha(zp),
                    parent_extract_dir=t / ("x%d" % time.monotonic_ns()) / "large")
                a2 = args(**arch()); go(a2); xd = Path(a2.parent_extract_dir)
                got = sorted(str(q.relative_to(xd)).replace("\\", "/") for q in xd.rglob("*") if q.is_file())
                ok(got == sorted(ARCHIVE_MEMBERS) and read(Path(a2.run_dir) / "dev_receipt.json")["parent_mode"] == "archive")
                ok(not any(q.name == "dev.npz" for q in Path(a2.run_dir).rglob("*")))  # DEV file never inside run outputs
                ok(read(Path(a2.run_dir) / "dev_receipt.json")["inputs"]["parent_archive"] == record(zp))
                a3 = args(b_terminal=t / "bad.pt", b_terminal_sha=sha(t / "bad.pt"), dec=bad_dec, **arch())
                fails(lambda: go(a3), 7); ok(not Path(a3.parent_extract_dir).exists())  # failed replay never touches the archive
                fails(lambda: go(args(**{**arch(), "parent_archive_sha": "0" * 64})), 7)
                fails(lambda: go(args(parent_archive=zp, parent_archive_sha=sha(zp), parent_extract_dir=t / "y")), 2)  # both modes
                fails(lambda: go(args(**{**arch(), "parent_extract_dir": None})), 2)  # archive mode needs an extract dir
                r4 = t / ("run%d" % time.monotonic_ns()); fails(lambda: go(args(run_dir=r4, **{**arch(), "parent_extract_dir": r4 / "large"})), 2)
                fails(lambda: go(args(native_dev_pool=None)), 2)
                ok(forecast({"encode64": [9., 1., 1.], "rank64": [1., 1., 1.], "score64": [1., 1., 1.]}, 2., COUNTS) == 1.5 * (25 * 2 + 32 * 2 + 4) + 300)
            finally:
                np.load = real_load
    emit(self_test_passed=1, checks=checks, actual_data=0, gpu=0, network=0)


def main(argv=None):
    class Parser(argparse.ArgumentParser):
        def error(self, message): raise Error(2)
    p = Parser(description=__doc__); sub = p.add_subparsers(dest="command", required=True); sub.add_parser("self-test")
    r = sub.add_parser("run")
    for k in ("prepared-dir", "prepared-sha", "model-dir", "run-receipt", "run-receipt-sha", "collection-receipt", "collection-receipt-sha",
              "completion", "completion-sha", "b-terminal", "b-terminal-sha", "b-anchors", "b-anchors-sha", "b-top200", "b-top200-sha",
              "decision", "decision-sha", "run-dir"):
        r.add_argument("--" + k, required=True)
    for k in ("parent-prepared-dir", "native-dev-pool", "parent-archive", "parent-archive-sha", "parent-extract-dir"): r.add_argument("--" + k)
    r.add_argument("--max-seconds", type=float, default=CHILD_MAX_CAP)
    try:
        a = p.parse_args(argv)
        if a.command == "self-test": self_test()
        else: run(a)
        return 0
    except torch.cuda.OutOfMemoryError: emit(error=5); return 5
    except Exception as e:
        code = getattr(e, "code", 8); code = code if type(code) is int and 1 <= code <= 99 else 8
        emit(error=code); return code


if __name__ == "__main__": raise SystemExit(main())
