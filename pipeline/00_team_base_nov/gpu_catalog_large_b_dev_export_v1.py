"""CONDITIONAL Large catalog-B DEV export (core b1873c16): BOTH internal replays FIRST, then one anonymous DEV-600 export.

run --model-dir M --model-proof J --model-proof-sha H --prepared-dir D --prepared-sha H
    --run-receipt J --run-receipt-sha H --collection-receipt J --collection-receipt-sha H --completion J --completion-sha H
    --a-terminal PT --a-terminal-sha H --a-anchors NPY --a-anchors-sha H --a-top200 NPZ --a-top200-sha H
    --b-terminal PT --b-terminal-sha H --b-anchors NPY --b-anchors-sha H --b-top200 NPZ --b-top200-sha H
    --decision J --decision-sha H
    (--parent-prepared-dir P --native-dev-pool NPZ | --parent-archive ZIP --parent-archive-sha H --parent-extract-dir NEW)
    --run-dir NEW [--max-seconds 6600]
self-test   (CPU, tiny fabricated model/arrays/JSON; no real asset, weight, data or API)

Sibling of gpu_catalog_b_dev_export_v1.py 88193d1b (unchanged). Inert unless the PM decision cites the sealed Large /2
completion with promote_internal_only and B - A >= 32 hits@10 on the internal 1600. Reuses the frozen b187 core (model
proof, assets, model, LoRA, encode, normalise, rank) and beb0 preparer (query packing) by SHA. No training. The inline
profile uses FIT rows and a synthetic label-free pool only. Original DEV files are verified and opened ONLY after the
restored A terminal and then the restored B terminal both reproduce the run's internal-1600 top-200 bit-exactly; the
export uses B + B's catalog-SSL anchors only. No DEV gold, no metric, no CSV, no TEST.
Errors: 2 CLI, 3 missing, 4 budget/state, 5 device, 6 numeric, 7 integrity.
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
CORE = ("gpu_catalog_identity_large_pilot_v1.py", "b1873c163f53d454c0d08d47d3019669116652e8de43e3a4e6f8030fc81994df")
PREPARER = ("catalog_identity_prepare_v1.py", "beb0bde4b37774197ff272a9ed11a343bccb34187a93e742b16d50f8f3b7cd2c")
WATCHER_SHA = "c8ae4e53d523bfab71fac2c51f89553a894b52c4ad79802868f43a8b60586a8b"
MODEL_PROOF_SHA = "218447068fce7e764fe7af1504cafcd1bda5c412076a434aaec465af61579858"
MODEL = {"id": "intfloat/e5-large-v2", "revision": "f169b11e22de13617baa190a028a32f3493550b6",
    "weights_sha256": "d741c1a688a6169af0ecb5a047c44645cd992c31e1bf431269f98bba9ae2911a"}
PINS = {
    "parent_manifest": ("b5e8a5b91bac66f56b0a6870d85c9ef5076caaa81c6dbd972b545fa7e9295be9", 8115),
    "dev_npz": ("72c70fdeeaf415a2abda2cd14adbf7dac2d16d034785d0ceb36b395511f4255b", 12579770),
    "pool": ("cbb1c1ac845b2765af83cdd0ba612bba9f38cf0bffdd09e83217ea7fa1a19632", 4856512),
    "dev_order_legacy": "3547803978fc48748779dcfdd15e8b571be9aafb78514822caa9ac3a03fcf2a6",
}
DATA_HASHES = {"catalog.json": "8862de3da0ad211eae04beff4dfeecabbc4ba68a346e014b63670bb9362f440d",
    "train_gold.json": "8802f520f524f430ab796fc15ab14bb6acc6f6d0c414573faf5258798df4c80c",
    "test_queries.json": "3f175c4a9517df20b15547b04f5ac556ccee56c51862d0ebc0705477429d87a8"}
COUNTS = {"internal": 1600, "dev": 2000, "catalog": 50000, "pool": 600, "dim": 1024, "top": 200}
CHILD_MAX_CAP, OUTER_CAP = 6600, 7200
QUERY_PREFIX = [23032, 1024]
ARMS = ("a", "b")
CONFIG = {"kind": "catalog_large_b_dev_export_v1", "version": 1, "core_sha256": CORE[1], "preparer_sha256": PREPARER[1],
    "model": MODEL["id"], "revision": MODEL["revision"], "weights_sha256": MODEL["weights_sha256"], "model_proof_sha256": MODEL_PROOF_SHA,
    "export_arm": "b", "replayed_arms": ["a", "b"], "min_internal_net_hits10": 32, "encode_batch": 64,
    "precision": "fp16_autocast_fp32_pool_loss", "data_parallel": True, "gpu_count": 2, "anchor_dtype": "float16_renorm_float32",
    "similarity": "cosine", "dev_pool": "native_dev600", "dev_packing": "beb0_pack_query_five101_native512",
    "profile": "fit_only_plus_synthetic_pool", "profile_repeats": 3, "forecast_factor": 1.5, "reserve_seconds": 300,
    "child_seconds": CHILD_MAX_CAP, "outer_seconds": OUTER_CAP, "training": False,
    "future_use": "replace_only_large_terminal500_slot_in_full12", "future_rrf_offset": 30, "future_parent_hits": 1502,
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


# (input key, CLI attribute stem, completion file name)
ARTIFACTS = [(arm + suffix, arm + cli, arm + name) for arm in ARMS for suffix, cli, name in
    (("_terminal", "_terminal", "_terminal.pt"), ("_anchors", "_anchors", "_anchors.npy"), ("_top200", "_top200", "_internal_top200.npz"))]


def check_gate(args, inputs, own_sha):
    """Run receipt -> c8ae collection receipt -> Large completion -> A/B artifacts, and the PM decision. JSON only."""
    run_r, coll, comp, dec = (read(inputs[k]["path"]) for k in ("run_receipt", "collection", "completion", "decision"))
    subset(run_r, {"phase": "run", "mode": "full", "no_run": False, "kernel_version": 2, "core_sha256": CORE[1],
        "preparer_sha256": PREPARER[1], "prepared_sha256": args.prepared_sha, "large_proof_sha256": MODEL_PROOF_SHA})
    subset(coll, {"version": 1, "kind": "catalog_identity_large_collection_v1", "complete": True, "watcher_sha256": WATCHER_SHA,
        "run_receipt_sha256": args.run_receipt_sha, "array_tensor_decoded": False})
    need(coll["files"]["completion.json"] == inputs["completion"]["record"])
    for arm in ARMS: need(coll["files"][arm + "_terminal.pt"] == inputs[arm + "_terminal"]["record"])
    subset(comp, {"version": 1, "kind": "catalog_identity_large_paired_complete_v1", "complete": True, "promote_internal_only": True,
        "dev_used": False, "test_used": False, "audit_used": False, "comparison_axis": "catalog_ssl_curriculum_including_782_extra_updates",
        "plan_sha256": coll["plan_sha256"], "arms": {"a": {"catalog_updates": 0, "query_updates": 250}, "b": {"catalog_updates": 782, "query_updates": 250}}})
    subset(comp["identity"], {"source_sha256": CORE[1], "preparer_sha256": PREPARER[1], "prepared_sha256": args.prepared_sha})
    need(comp["identity"]["model_proof_record"]["sha256"] == MODEL_PROOF_SHA)
    need(canonical(comp["identity"]) == canonical(coll["identity"]))
    for key, _, name in ARTIFACTS: need(comp["files"][name] == inputs[key]["record"])
    a10, b10 = comp["metrics"]["a"]["hits10"], comp["metrics"]["b"]["hits10"]
    need(type(a10) is int and type(b10) is int and b10 - a10 >= CONFIG["min_internal_net_hits10"], 4)
    subset(dec, {"version": 1, "kind": "catalog_large_b_dev_export_decision_v1", "signed_by": "PM", "source_sha256": own_sha,
        "core_sha256": CORE[1], "preparer_sha256": PREPARER[1], "model_proof_sha256": MODEL_PROOF_SHA,
        "run_receipt_sha256": args.run_receipt_sha, "collection_receipt_sha256": args.collection_receipt_sha,
        "completion_sha256": args.completion_sha, **{key + "_sha256": inputs[key]["record"]["sha256"] for key, _, _ in ARTIFACTS},
        "internal_b_minus_a_hits10": b10 - a10, "dev_quality_seen": False, "test_used": False, "future_use": CONFIG["future_use"],
        "future_rrf_offset": 30, "future_parent_hits": 1502, "combine_with_other_arms": False})
    return comp


def load_terminal(path, comp):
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
    """Called ONLY after both replay proofs. Directory mode: as given. Archive mode: stream out exactly 3 pinned members."""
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


def scoring_config(own, args, assets, b_terminal_sha, b_anchors_sha):
    """Model + encoding identity only: no split, pool, query, proof, decision or metric field."""
    return {"version": 1, "kind": "catalog_large_b_scoring_v1", "source_sha256": own, "core_sha256": CORE[1], "preparer_sha256": PREPARER[1],
        "prepared_sha256": args.prepared_sha, "arm": "b", "model": MODEL["id"], "revision": MODEL["revision"],
        "base_weights": assets.get("model.safetensors"), "b_terminal_sha256": b_terminal_sha, "b_anchors_sha256": b_anchors_sha,
        "catalog_rows": COUNTS["catalog"], "dim": COUNTS["dim"], "encode_batch": CONFIG["encode_batch"], "precision": CONFIG["precision"],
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
    raw = len(ARMS) * chunks_internal * (steady["encode64"] + steady["rank64"]) + chunks_dev * (steady["encode64"] + steady["score64"]) + 2 * hash_seconds
    return CONFIG["forecast_factor"] * raw + CONFIG["reserve_seconds"]


def execute(args, *, core, prep, model_factory, load_fit, device, counts=COUNTS, pins=PINS, production=True, start=PROCESS_START):
    clock = Clock(args.max_seconds, start); own = sha(__file__); t0 = time.monotonic(); parent_mode(args)
    out = Path(args.run_dir).absolute(); need(not out.exists(), 4)
    inputs = {}
    for key, attr in (("run_receipt", "run_receipt"), ("collection", "collection_receipt"), ("completion", "completion"),
            *((k, cli) for k, cli, _ in ARTIFACTS), ("decision", "decision")):
        path = Path(getattr(args, attr)); inputs[key] = {"path": path, "record": verify(path, getattr(args, attr + "_sha"))}
    comp = check_gate(args, inputs, own)
    if production:
        proof_rec = core.verify_model_proof(prep, args.model_proof, args.model_proof_sha); assets = core.verify_assets(prep, args.model_dir)
        need(proof_rec == comp["identity"]["model_proof_record"] and assets == comp["identity"]["model_records"])
    else: proof_rec, assets = None, {}
    fit = load_fit(); hash_seconds = max(time.monotonic() - t0, 1e-6)
    if production:
        need(torch.cuda.is_available() and torch.cuda.device_count() == 2 and all("T4" in torch.cuda.get_device_name(i) for i in range(2)), 5)
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(42); np.random.seed(42); torch.use_deterministic_algorithms(True)
    net = model_factory(args.model_dir); net.eval()
    adapters = {arm: load_terminal(inputs[arm + "_terminal"]["path"], comp) for arm in ARMS}
    anchors = {arm: load_anchors(inputs[arm + "_anchors"]["path"], counts["catalog"], counts["dim"]) for arm in ARMS}
    rows = np.flatnonzero(fit["internal_validation"] == 1); need(len(rows) == counts["internal"])
    expected = {arm: load_top200(inputs[arm + "_top200"]["path"], rows, counts["top"]) for arm in ARMS}
    def use(arm):
        core.restore_adapter(net, adapters[arm]); need(core.adapter_hash(core.adapter_state(net)) == core.adapter_hash(adapters[arm]))
    out.mkdir(parents=True)
    write_new(out / "attempt.json", {"kind": "catalog_large_b_dev_export_attempt_v1", "source_sha256": own,
        "inputs": {k: v["record"] for k, v in inputs.items()}, "model_proof": proof_rec, "assets": assets, "dev_opened": False, "quality_seen": False})
    # Profile with B: FIT rows + a synthetic label-free pool only (no original DEV array).
    use("b"); b_norm = core.normalize_anchors(torch.as_tensor(anchors["b"], device=device))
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
        _, s = timed(lambda: core.rank_full(q, anchors["b"], device, clock)); prof["rank64"].append(s)
        _, s = timed(lambda: score_pool(q, b_norm, synthetic, device, clock)); prof["score64"].append(s)
    estimate = forecast(prof, hash_seconds, counts); admitted = estimate <= clock.remaining()
    write_new(out / "profile.json", {"profile": prof, "hash_seconds": hash_seconds, "estimate_seconds": estimate,
        "remaining_seconds": clock.remaining(), "admitted": admitted, "dev_opened": False})
    emit(stage=1, admitted=int(admitted), estimated_seconds=estimate, remaining_seconds=clock.remaining())
    need(admitted, 4)
    # Exact internal-1600 replays (A, then B) BEFORE any original DEV file is verified or opened. B stays loaded.
    for arm in ARMS:
        use(arm)
        with torch.no_grad(): q = core.encode(net, fit["query_ids"][rows], fit["query_mask"][rows], device, 64, clock)
        top = core.rank_full(q, anchors[arm], device, clock); need(top.dtype == np.int32 and top.tobytes() == expected[arm].tobytes(), 7)
        emit(stage=2, replay_bit_equal=1, arm=ARMS.index(arm), rows=len(rows))
    replay = write_new(out / "replay_proof.json", {"kind": "catalog_large_internal_replay_v1", "rows": len(rows), "top": counts["top"],
        "arms": {arm: {"top200_bit_equal": True, "top200_sha256": inputs[arm + "_top200"]["record"]["sha256"]} for arm in ARMS},
        "export_arm": "b", "dev_opened": False})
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
    need(core.adapter_hash(core.adapter_state(net)) == core.adapter_hash(adapters["b"]))
    with torch.no_grad(): qd = core.encode(net, ids, masks, device, 64, clock)
    scores = score_pool(qd, b_norm, pool, device, clock)
    # Close the input chain, then export (7-key ABI) and receipt LAST.
    for k, v in inputs.items(): need(record(v["path"]) == v["record"])
    if production: need(record(args.model_proof) == proof_rec)
    need(record(parent / "multiview_prepared.json") == pm_rec and record(parent / "dev.npz") == dev_rec and record(pool_path) == pool_rec)
    if archive_rec is not None: need(record(args.parent_archive) == archive_rec)
    need(sha(__file__) == own); clock.check()
    b_terminal_sha, b_anchors_sha = inputs["b_terminal"]["record"]["sha256"], inputs["b_anchors"]["record"]["sha256"]
    cfg = scoring_config(own, args, assets, b_terminal_sha, b_anchors_sha)
    model = signature(cfg)
    with (out / "dev_scores.npz").open("xb") as f:
        np.savez(f, pool=pool, scores=scores, query_ids=qids, checkpoint_sha256=np.array(b_terminal_sha), model_sha256=np.array(model),
            scoring_config_json=np.array(canonical(cfg).decode()), data_hashes_json=np.array(canonical(DATA_HASHES).decode())); f.flush(); os.fsync(f.fileno())
    receipt = write_new(out / "dev_receipt.json", {"version": 1, "kind": "catalog_large_b_dev_export_receipt_v1", "source_sha256": own,
        "split": "dev", "protocol": CONFIG, "scoring_config_sha256": model, "completion_sha256": args.completion_sha,
        "decision_sha256": args.decision_sha, "collection_receipt_sha256": args.collection_receipt_sha, "run_receipt_sha256": args.run_receipt_sha,
        "model_sha256": model, "checkpoint_sha256": b_terminal_sha, "file": record(out / "dev_scores.npz"), "replay_proof_sha256": replay,
        "model_proof": proof_rec, "inputs": {**{k: v["record"] for k, v in inputs.items()}, "parent_manifest": pm_rec, "dev_npz": dev_rec,
            "native_dev_pool": pool_rec, "parent_archive": archive_rec}, "parent_mode": "archive" if archive_rec is not None else "directory",
        "rows": counts["dev"], "pool_width": counts["pool"], "training": False, "dev_gold_read": False, "quality_seen": False,
        "csv_created": False, "test_used": False, "complete": True})
    emit(stage=3, complete=1, rows=counts["dev"], elapsed_seconds=time.monotonic() - start)
    return receipt


def run(args):
    core = load_module(CORE, "_large_b_export_core"); prep = core.load_preparer(ROOT / PREPARER[0], PREPARER[1])
    load_fit = lambda: prep.load_prepared(args.prepared_dir, args.prepared_sha, sections=("fit",))["fit"]
    return execute(args, core=core, prep=prep, model_factory=core.load_model, load_fit=load_fit, device=torch.device("cuda:0"))


def self_test():
    """Tiny CPU fabrications: real b187/beb0 functions, fake backbone, small counts; proves order and refusals."""
    from types import SimpleNamespace as NS
    from torch import nn
    core = load_module(CORE, "_large_b_export_core_test"); prep = core.load_preparer(ROOT / PREPARER[0], PREPARER[1])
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
    rows = np.flatnonzero(flags == 1)
    states = {"a": {"backbone.lora_a": torch.full((16, 16), .02)}, "b": {"backbone.lora_a": torch.full((16, 16), -.01)}}
    arm_anchors = {arm: rng.standard_normal((256, 16)).astype(np.float16) for arm in ARMS}
    with tempfile.TemporaryDirectory(dir=ROOT / "output") as td:
        t = Path(td); identity = {"source_sha256": CORE[1], "preparer_sha256": PREPARER[1], "prepared_sha256": "c" * 64,
            "model_proof_record": {"sha256": MODEL_PROOF_SHA, "size": 1}, "model_records": {}}
        files = {}
        for arm in ARMS:
            net = factory(None); core.restore_adapter(net, states[arm])
            with torch.no_grad(): q = core.encode(net, fq[rows], fqm[rows], torch.device("cpu"), 64)
            top = core.rank_full(q, arm_anchors[arm], torch.device("cpu"))
            torch.save({"identity": identity, "adapter": states[arm], "stats": {"applied": 250}, "validation_used": False}, t / (arm + "_terminal.pt"))
            np.save(t / (arm + "_anchors.npy"), arm_anchors[arm]); np.savez(t / (arm + "_top200.npz"), rows=rows.astype(np.int32), top200=top)
            files[arm + "_terminal.pt"] = record(t / (arm + "_terminal.pt")); files[arm + "_anchors.npy"] = record(t / (arm + "_anchors.npy"))
            files[arm + "_internal_top200.npz"] = record(t / (arm + "_top200.npz"))
        comp = {"version": 1, "kind": "catalog_identity_large_paired_complete_v1", "complete": True, "promote_internal_only": True, "dev_used": False,
            "test_used": False, "audit_used": False, "comparison_axis": "catalog_ssl_curriculum_including_782_extra_updates", "identity": identity,
            "plan_sha256": "d" * 64, "arms": {"a": {"catalog_updates": 0, "query_updates": 250}, "b": {"catalog_updates": 782, "query_updates": 250}},
            "files": files, "metrics": {"a": {"hits10": 900}, "b": {"hits10": 940}}}
        (t / "completion.json").write_text(json.dumps(comp))
        run_r = {"phase": "run", "mode": "full", "no_run": False, "kernel_version": 2, "core_sha256": CORE[1], "preparer_sha256": PREPARER[1],
            "prepared_sha256": "c" * 64, "large_proof_sha256": MODEL_PROOF_SHA}; (t / "run.json").write_text(json.dumps(run_r))
        def collection(**o):
            c = {"version": 1, "kind": "catalog_identity_large_collection_v1", "complete": True, "watcher_sha256": WATCHER_SHA,
                "run_receipt_sha256": sha(t / "run.json"), "array_tensor_decoded": False, "plan_sha256": "d" * 64, "identity": identity,
                "files": {"completion.json": record(t / "completion.json"), "a_terminal.pt": files["a_terminal.pt"], "b_terminal.pt": files["b_terminal.pt"]}}
            c.update(o); p = t / ("coll%d.json" % time.monotonic_ns()); p.write_text(json.dumps(c)); return p
        coll = collection()
        parent = t / "parent"; parent.mkdir(); dc, dm = content(5)
        np.savez(parent / "dev.npz", input_ids=dc, attention_mask=dm, gold=np.arange(5, dtype=np.int32))
        qids = np.array(["q%d" % i for i in range(5)]); pool = np.stack([rng.permutation(256)[:20] for _ in range(5)]).astype(np.int32); pool[0, -3:] = -1
        np.savez(t / "pool.npz", pool=pool, query_ids=qids)
        pins = {"dev_npz": (sha(parent / "dev.npz"), (parent / "dev.npz").stat().st_size), "pool": (sha(t / "pool.npz"), (t / "pool.npz").stat().st_size),
            "dev_order_legacy": legacy_signature(qids.tolist())}
        (parent / "multiview_prepared.json").write_text(json.dumps({"files": {"dev.npz": {"sha256": pins["dev_npz"][0], "size": pins["dev_npz"][1]}},
            "legacy_alignment": {"dev_order_sha256": pins["dev_order_legacy"]}}))
        pins["parent_manifest"] = (sha(parent / "multiview_prepared.json"), (parent / "multiview_prepared.json").stat().st_size)
        artifact_paths = {"a_terminal": t / "a_terminal.pt", "a_anchors": t / "a_anchors.npy", "a_top200": t / "a_top200.npz",
            "b_terminal": t / "b_terminal.pt", "b_anchors": t / "b_anchors.npy", "b_top200": t / "b_top200.npz"}
        def decision(coll_path=coll, **o):
            d = {"version": 1, "kind": "catalog_large_b_dev_export_decision_v1", "signed_by": "PM", "source_sha256": sha(__file__), "core_sha256": CORE[1],
                "preparer_sha256": PREPARER[1], "model_proof_sha256": MODEL_PROOF_SHA, "run_receipt_sha256": sha(t / "run.json"),
                "collection_receipt_sha256": sha(coll_path), "completion_sha256": sha(t / "completion.json"),
                **{k + "_sha256": sha(p) for k, p in artifact_paths.items()}, "internal_b_minus_a_hits10": 40, "dev_quality_seen": False,
                "test_used": False, "future_use": CONFIG["future_use"], "future_rrf_offset": 30, "future_parent_hits": 1502, "combine_with_other_arms": False}
            d.update(o); p = t / ("dec%d.json" % time.monotonic_ns()); p.write_text(json.dumps(d)); return p
        def args(**o):
            dp = o.pop("dec", None) or decision(o.get("collection_receipt", coll))
            a = dict(prepared_sha="c" * 64, model_dir="unused", model_proof="unused", model_proof_sha=MODEL_PROOF_SHA,
                run_receipt=t / "run.json", run_receipt_sha=sha(t / "run.json"), collection_receipt=coll, collection_receipt_sha=sha(coll),
                completion=t / "completion.json", completion_sha=sha(t / "completion.json"),
                **{k: p for k, p in artifact_paths.items()}, **{k + "_sha": sha(p) for k, p in artifact_paths.items()},
                decision=dp, decision_sha=sha(dp), parent_prepared_dir=parent, native_dev_pool=t / "pool.npz", parent_archive=None,
                parent_archive_sha=None, parent_extract_dir=None, run_dir=t / ("run%d" % time.monotonic_ns()), max_seconds=600.0)
            a.update(o)
            if "collection_receipt" in o: a["collection_receipt_sha"] = sha(o["collection_receipt"])
            return NS(**a)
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
                ok("dev.npz" in opened and opened.index("a_top200.npz") < opened.index("dev.npz") and opened.index("b_top200.npz") < opened.index("dev.npz"))
                with real_load(Path(a.run_dir) / "dev_scores.npz", allow_pickle=False) as zf: z = {k: zf[k] for k in zf.files}
                ok(set(z) == {"pool", "scores", "query_ids", "checkpoint_sha256", "model_sha256", "scoring_config_json", "data_hashes_json"})
                ok(z["scores"].dtype == np.float32 and bool(np.isneginf(z["scores"][0, -3:]).all()) and bool(np.isfinite(z["scores"][1:]).all()))
                ok(str(z["checkpoint_sha256"]) == files["b_terminal.pt"]["sha256"] and z["query_ids"].tolist() == qids.tolist())
                # Scores are B's: recompute with the B adapter + B anchors directly.
                ref = factory(None); core.restore_adapter(ref, states["b"])
                ids, masks = prep.pack_query(dc, dm, QUERY_PREFIX)
                with torch.no_grad(): qd = core.encode(ref, ids, masks, torch.device("cpu"), 64)
                want = score_pool(qd, core.normalize_anchors(torch.as_tensor(arm_anchors["b"])), pool, torch.device("cpu"))
                ok(np.array_equal(want, z["scores"]))
                sc = json.loads(str(z["scoring_config_json"]))
                ok(not any(k in sc for k in ("split", "dev_pool", "decision_sha256", "completion_sha256", "replay_proof_sha256"))
                   and not any("dev" in k or "query_ids" in k for k in sc) and str(z["model_sha256"]) == signature(sc) and sc["dim"] == 1024 and sc["model"] == MODEL["id"])
                rc = read(Path(a.run_dir) / "dev_receipt.json")
                ok(rc["split"] == "dev" and rc["scoring_config_sha256"] == signature(sc) and rc["protocol"]["future_parent_hits"] == 1502 and rc["training"] is False)
                rp = read(Path(a.run_dir) / "replay_proof.json"); ok(all(rp["arms"][arm]["top200_bit_equal"] is True for arm in ARMS))
                # Either arm failing its exact replay never opens DEV.
                for arm in ARMS:
                    opened.clear(); bad = t / ("bad_%s.pt" % arm)
                    torch.save({"identity": identity, "adapter": {"backbone.lora_a": torch.full((16, 16), .3)}, "stats": {}, "validation_used": False}, bad)
                    files_bad = dict(files); files_bad[arm + "_terminal.pt"] = record(bad)
                    comp_bad = dict(comp, files=files_bad); cb = t / ("cb_%s.json" % arm); cb.write_text(json.dumps(comp_bad))
                    files_coll = {"completion.json": record(cb), "a_terminal.pt": files_bad["a_terminal.pt"], "b_terminal.pt": files_bad["b_terminal.pt"]}
                    cl = collection(files=files_coll)
                    over = {arm + "_terminal": bad, arm + "_terminal_sha": sha(bad), "completion": cb, "completion_sha": sha(cb), "collection_receipt": cl}
                    d = decision(cl, **{arm + "_terminal_sha256": sha(bad), "completion_sha256": sha(cb)})
                    fails(lambda: go(args(dec=d, **over)), 7); ok("dev.npz" not in opened)
                # Swapped anchors (B anchors given as A) fail the A replay.
                opened.clear()
                fails(lambda: go(args(a_anchors=t / "b_anchors.npy", a_anchors_sha=sha(t / "b_anchors.npy")))); ok("dev.npz" not in opened)
                opened.clear(); fails(lambda: go(args(dec=decision(internal_b_minus_a_hits10=39)))); ok("dev.npz" not in opened)
                fails(lambda: go(args(dec=decision(dev_quality_seen=True))))
                fails(lambda: go(args(dec=decision(future_parent_hits=1500))))
                fails(lambda: go(args(dec=decision(future_use="append_last"))))
                fails(lambda: go(args(decision_sha="0" * 64)))
                fails(lambda: go(args(collection_receipt=collection(watcher_sha256="0" * 64))))
                fails(lambda: go(args(collection_receipt=collection(array_tensor_decoded=True))))
                fails(lambda: go(args(max_seconds=0.001)), 4)  # budget refusal before replay/DEV
                fails(lambda: go(args(max_seconds=CHILD_MAX_CAP + 1)), 2)
                comp2 = dict(comp, metrics={"a": {"hits10": 900}, "b": {"hits10": 931}}); (t / "c2.json").write_text(json.dumps(comp2))
                fails(lambda: go(args(completion=t / "c2.json", completion_sha=sha(t / "c2.json"))))  # not the collected completion
                # Archive mode: only the 3 pinned members leave the ZIP, and only after both replay proofs.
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
                ok(not any(q.name == "dev.npz" for q in Path(a2.run_dir).rglob("*")))
                a3 = args(a_anchors=t / "b_anchors.npy", a_anchors_sha=sha(t / "b_anchors.npy"), **arch())
                fails(lambda: go(a3)); ok(not Path(a3.parent_extract_dir).exists())  # failed replay never touches the archive
                fails(lambda: go(args(**{**arch(), "parent_archive_sha": "0" * 64})), 7)
                fails(lambda: go(args(parent_archive=zp, parent_archive_sha=sha(zp), parent_extract_dir=t / "y")), 2)
                fails(lambda: go(args(**{**arch(), "parent_extract_dir": None})), 2)
                r4 = t / ("run%d" % time.monotonic_ns()); fails(lambda: go(args(run_dir=r4, **{**arch(), "parent_extract_dir": r4 / "large"})), 2)
                fails(lambda: go(args(native_dev_pool=None)), 2)
                ok(forecast({"encode64": [9., 1., 1.], "rank64": [1., 1., 1.], "score64": [1., 1., 1.]}, 2., COUNTS) == 1.5 * (2 * 25 * 2 + 32 * 2 + 4) + 300)
            finally:
                np.load = real_load
    emit(self_test_passed=1, checks=checks, actual_data=0, gpu=0, network=0)


def main(argv=None):
    class Parser(argparse.ArgumentParser):
        def error(self, message): raise Error(2)
    p = Parser(description=__doc__); sub = p.add_subparsers(dest="command", required=True); sub.add_parser("self-test")
    r = sub.add_parser("run")
    for k in ("model-dir", "model-proof", "model-proof-sha", "prepared-dir", "prepared-sha", "run-receipt", "run-receipt-sha",
              "collection-receipt", "collection-receipt-sha", "completion", "completion-sha", "decision", "decision-sha", "run-dir",
              *(arm + "-" + kind + suffix for arm in ARMS for kind in ("terminal", "anchors", "top200") for suffix in ("", "-sha"))):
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
