"""Fit-only ColBERTv2 COST probe for GPU_COLBERT_PROBE_PLAN.json. No labels/dev/test/audit/quality metric.

    torchrun --nproc_per_node 2 gpu_colbert_probe.py run --input-dir P --prepared-sha SHA --model-dir M \
        --run-dir R --core-sha SHA --preparer-sha SHA --plan FILE --plan-sha SHA --max-seconds 2700
    python -B gpu_colbert_probe.py self-test        (CPU mock core/preparer; no GPU/API/data)

Interface: COLBERT_PROBE_ABI.json. Adjacent sources are bound by raw SHA: gpu_colbert_core.py (--core-sha) and
prepare_colbert_probe.py (--preparer-sha; its load_prepared verifies the prepared manifest). The prepared catalog
(2048) and fit (32) arrays are ALREADY sampled in saved order; each rank takes its array_split half of
arange(2048) / arange(32) (no resampling, no population indices). Each rank encodes 1024 documents and 16 queries x 5
views with the SAVED attention masks unchanged (queries: core.encode, flattened; documents: core.encode_documents,
which wraps encode and returns its PAD+punctuation mask, required EQUAL to catalog.document_mask). document_mask
is used for MaxSim only (never as BERT attention), and view_valid for aggregation only. It then SIMULATES the 50000-document catalog by
repeating its own encoded vectors+masks on its GPU (NOT a full-catalog index or a quality result). After one warmup
search it times 3 exact-search cycles (query_tile 4, doc_tile 256; no adaptive fallback). Plan: elapsed = max
across ranks; projection = 1.5 * (50000/doc_rate + 109290/review_rate + 21858/min_cycle_qps) + 600 vs 21600,
recorded and never forced. EXTRAPOLATED; I/O, setup and persistence are unmeasured. Outputs: small numeric JSON
only; no vectors, scores, IDs, text or weights. Errors: 2 CLI/env, 3 missing/API, 4 cap/overwrite/terminated,
5 resources/GPU/pins, 6 non-finite, 7 integrity.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import time

sys.dont_write_bytecode = True
T0 = time.perf_counter()
import numpy as np

ROOT = Path(__file__).resolve().parent
CORE_FILE, PREPARER_FILE = "gpu_colbert_core.py", "prepare_colbert_probe.py"
SAMPLE_DOCS, FIT_QUERIES, WORLD, CATALOG = 2048, 32, 2, 50000
DOC_LEN, QUERY_LEN, VIEWS, DIM = 180, 128, 5, 128
DOC_TILE, QUERY_TILE, CYCLES, DOC_BATCH = 256, 4, 3, 64
FUTURE = {"documents": 50000, "reviews": 109290, "queries": 21858}
CHILD_CAP, TARGET, FACTOR, RESERVE = 2700, 21600, 1.5, 600
MIN_GPU_FREE, MIN_HOST_AVAILABLE, MIN_DISK_FREE = 1 << 30, 4 << 30, 2 << 30
PINS = {"transformers": "4.57.3", "huggingface-hub": "0.36.2", "tokenizers": "0.22.2", "safetensors": "0.8.0"}
MODEL_FILE = ("model.safetensors", 438349816, "3f58890b1dfdfec066ef12ba431fa9d56992da9e30a53489242c4156e37e9017")
CORE_API = ("load_encoder", "encode", "encode_documents", "exact_scores")
CORE_CONSTANTS = {"DOC_LEN": DOC_LEN, "QUERY_LEN": QUERY_LEN, "VIEWS": VIEWS, "DIM": DIM}
STAGE = 0


class Error(Exception):
    def __init__(self, code=7): self.code = code


def need(value, code=7):
    if not value: raise Error(code)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""): h.update(block)
    return h.hexdigest()


def valid_sha(v): return type(v) is str and len(v) == 64 and all(c in "0123456789abcdef" for c in v)
def emit(**values): print(json.dumps(values, sort_keys=True), flush=True)


def atomic_json(path, value):
    path = Path(path); temp = path.with_name(path.name + ".tmp")
    with temp.open("x", encoding="utf-8") as f:
        f.write(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"); f.flush(); os.fsync(f.fileno())
    os.replace(temp, path)


def layout():
    return {"catalog": {"input_ids": (SAMPLE_DOCS, DOC_LEN), "attention_mask": (SAMPLE_DOCS, DOC_LEN), "document_mask": (SAMPLE_DOCS, DOC_LEN)},
        "fit": {"input_ids": (FIT_QUERIES, VIEWS, QUERY_LEN), "attention_mask": (FIT_QUERIES, VIEWS, QUERY_LEN), "view_valid": (FIT_QUERIES, VIEWS)}}


def load_source(name, expected):
    """Import an adjacent source by path only after its raw bytes match the CLI SHA; re-hash after import."""
    need(valid_sha(expected), 2); path = ROOT / name; need(path.is_file() and not path.is_symlink(), 3)
    need(sha(path) == expected, 7)
    spec = importlib.util.spec_from_file_location("colbert_probe_" + path.stem, path)
    module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module; spec.loader.exec_module(module)
    need(sha(path) == expected, 7)
    return module


def load_core(expected):
    core = load_source(CORE_FILE, expected)
    need(all(callable(getattr(core, n, None)) for n in CORE_API) and all(getattr(core, k, None) == v for k, v in CORE_CONSTANTS.items()), 3)
    return core


def load_inputs(preparer, input_dir, prepared_sha, core_sha, plan_sha):
    """ABI: {manifest, catalog, fit}, exact keys, dtypes and shapes; empty views allowed, all five empty fails."""
    need(callable(getattr(preparer, "load_prepared", None)), 3)
    prepared = preparer.load_prepared(input_dir, prepared_sha, expected_core_sha=core_sha, expected_plan_sha=plan_sha)
    need(isinstance(prepared, dict) and set(prepared) == {"manifest", "catalog", "fit"} and isinstance(prepared["manifest"], dict), 3)
    for group, arrays in layout().items():
        need(isinstance(prepared[group], dict) and set(prepared[group]) == set(arrays), 3)  # exact keys: no labels
        for name, shape in arrays.items():
            a = prepared[group][name]; need(isinstance(a, np.ndarray) and tuple(a.shape) == shape, 7)
            need(a.dtype == (np.int32 if name == "input_ids" else np.uint8), 7)
            if name != "input_ids": need(bool(((a == 0) | (a == 1)).all()), 7)
    catalog, fit = prepared["catalog"], prepared["fit"]; valid = fit["view_valid"].astype(bool)
    scored, attended = catalog["document_mask"].astype(bool), catalog["attention_mask"].astype(bool)
    need(bool(valid.any(1).all()) and bool(scored.any(1).all()) and not bool((scored & ~attended).any()), 7)
    need(bool(fit["attention_mask"][valid].astype(bool).any(-1).all()), 7)
    return prepared


def verify_model(model_dir):
    name, size, digest = MODEL_FILE; path = Path(model_dir) / name
    need(path.is_file() and not path.is_symlink(), 3); need(path.stat().st_size == size and sha(path) == digest, 7)
    return {"file": name, "size": size, "sha256": digest}


def host_available_bytes():
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"): return int(line.split()[1]) * 1024
    except OSError: return None
    return None


def resources(run_parent, device):
    import torch
    out = {"disk_free_bytes": int(shutil.disk_usage(run_parent).free), "host_available_bytes": host_available_bytes()}
    if device.type == "cuda": out["gpu_free_bytes"] = int(torch.cuda.mem_get_info(device)[0])
    return out


def preflight(res):
    need(res["disk_free_bytes"] >= MIN_DISK_FREE and (res["host_available_bytes"] is None or res["host_available_bytes"] >= MIN_HOST_AVAILABLE)
        and res.get("gpu_free_bytes", MIN_GPU_FREE) >= MIN_GPU_FREE, 5)
    try: need(all(importlib.metadata.version(k) == v for k, v in PINS.items()), 5)
    except importlib.metadata.PackageNotFoundError: raise Error(5)


def digest_tensor(t):
    import torch
    data = t.detach().to("cpu", torch.float32).contiguous().numpy()
    return hashlib.sha256(str(data.shape).encode() + data.tobytes()).hexdigest()


def sync(device):
    import torch
    if device.type == "cuda": torch.cuda.synchronize(device)


def profile_rank(core, handle, prepared, rank, world, device, clock, barrier=lambda: None):
    """Encode this rank's shard, simulate the full catalog, warmup + CYCLES timed exact searches. Numeric only."""
    import torch
    docs, queries = np.array_split(np.arange(SAMPLE_DOCS), world)[rank], np.array_split(np.arange(FIT_QUERIES), world)[rank]
    t = lambda group, name, idx: torch.as_tensor(np.ascontiguousarray(prepared[group][name][idx]), device=device)
    ids, attention, dmask = t("catalog", "input_ids", docs), t("catalog", "attention_mask", docs), t("catalog", "document_mask", docs).bool()
    clock.check(); barrier(); sync(device); start = time.perf_counter(); parts, derived = [], []
    for s in range(0, len(docs), DOC_BATCH):
        d, m = core.encode_documents(handle, ids[s:s + DOC_BATCH], attention[s:s + DOC_BATCH]); parts.append(d); derived.append(m)
    D = torch.cat(parts); sync(device); doc_seconds = time.perf_counter() - start; derived = torch.cat(derived); del parts
    need(tuple(D.shape) == (len(docs), DOC_LEN, DIM) and D.dtype == torch.float16, 7)
    need(bool(torch.isfinite(D).all()), 6)
    need(derived.dtype == torch.bool and torch.equal(derived, dmask), 7)  # core-derived scoring mask == prepared document_mask
    qids, qattention, valid = t("fit", "input_ids", queries), t("fit", "attention_mask", queries), t("fit", "view_valid", queries).bool()
    clock.check(); barrier(); sync(device); start = time.perf_counter()
    # saved native attention, flattened unchanged; never inferred from MASK ids or view_valid
    Q = core.encode(handle, qids.reshape(-1, QUERY_LEN), qattention.reshape(-1, QUERY_LEN)).reshape(len(queries), VIEWS, QUERY_LEN, DIM)
    sync(device); query_seconds = time.perf_counter() - start
    need(Q.dtype == torch.float16 and bool(torch.isfinite(Q).all()), 6)
    clock.check(); reps = -(-CATALOG // len(docs))  # SIMULATION ONLY: repeat this rank's encoded docs to catalog size
    D_full, mask_full = D.repeat(reps, 1, 1)[:CATALOG], dmask.repeat(reps, 1)[:CATALOG]; sync(device)
    def search():
        clock.check(); barrier(); sync(device); begin = time.perf_counter()
        scores = core.exact_scores(Q, valid, D_full, mask_full, doc_tile=DOC_TILE, query_tile=QUERY_TILE)
        sync(device); elapsed = time.perf_counter() - begin
        need(tuple(scores.shape) == (len(queries), CATALOG) and scores.dtype == torch.float32 and bool(torch.isfinite(scores).all()), 6)
        return elapsed, digest_tensor(scores)
    warmup, warm_digest = search(); timed = [search() for _ in range(CYCLES)]
    need(len({warm_digest, *(d for _, d in timed)}) == 1, 7)  # repeated exact search is deterministic
    memory = {}
    if device.type == "cuda":
        memory = {"peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)), "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
            "device_total_bytes": int(torch.cuda.mem_get_info(device)[1]), "device_name": torch.cuda.get_device_name(device)}
    resident = int(D_full.numel() * D_full.element_size() + mask_full.numel() * mask_full.element_size())
    del D_full, mask_full, D, dmask, Q
    return {"rank": rank, "documents": len(docs), "queries": len(queries), "reviews": len(queries) * VIEWS,
        "nonempty_reviews": int(valid.sum()), "document_encode_seconds": doc_seconds, "review_encode_seconds": query_seconds,
        "warmup_search_seconds": warmup, "search_cycle_seconds": [s for s, _ in timed], "simulated_full_catalog": True,
        "simulated_documents": CATALOG, "simulated_resident_bytes": resident, "score_sha256": warm_digest, "memory": memory}


def extrapolate(ranks):
    """Plan formula; elapsed = max across ranks; min over cycles of aggregate full-catalog queries/s."""
    need(len(ranks) == WORLD and sorted(r["rank"] for r in ranks) == list(range(WORLD)), 7)
    doc_rate = sum(r["documents"] for r in ranks) / max(r["document_encode_seconds"] for r in ranks)
    review_rate = sum(r["reviews"] for r in ranks) / max(r["review_encode_seconds"] for r in ranks)
    cycle_qps = [sum(r["queries"] for r in ranks) / max(r["search_cycle_seconds"][c] for r in ranks) for c in range(CYCLES)]
    seconds = {"documents": FUTURE["documents"] / doc_rate, "reviews": FUTURE["reviews"] / review_rate, "queries": FUTURE["queries"] / min(cycle_qps)}
    projected = FACTOR * sum(seconds.values()) + RESERVE
    return {"EXTRAPOLATED": True, "unmeasured": ["index_persistence", "io", "setup", "longer_run_performance"],
        "doc_encoding_per_second": doc_rate, "review_encoding_per_second": review_rate, "cycle_queries_per_second": cycle_qps,
        "min_fullcatalog_queries_per_second": min(cycle_qps), "future": dict(FUTURE), "seconds": seconds, "factor": FACTOR,
        "reserve_seconds": RESERVE, "projected_seconds": projected, "target_seconds": TARGET, "feasible": projected <= TARGET,
        "warmup_search_seconds_max": max(r["warmup_search_seconds"] for r in ranks)}


class Clock:
    def __init__(self, cap): self.cap = cap
    def elapsed(self): return time.perf_counter() - T0
    def check(self): need(self.elapsed() <= self.cap, 4)


def terminate(*_): raise Error(4)


def run(args):
    global STAGE
    import torch
    import torch.distributed as dist
    need(0 < args.max_seconds <= CHILD_CAP and os.environ.get("WORLD_SIZE") == str(WORLD), 2)
    rank, local = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"]); clock = Clock(args.max_seconds)
    signal.signal(signal.SIGTERM, terminate)  # torchrun/outer kill -> interrupted.json, not a silent death
    need(torch.cuda.is_available() and torch.cuda.device_count() == WORLD and rank == local
        and all("T4" in torch.cuda.get_device_name(i) for i in range(WORLD)), 5)
    device = torch.device("cuda", local); torch.cuda.set_device(device); dist.init_process_group("nccl")
    run_dir = Path(args.run_dir).resolve()
    try:
        STAGE = 1
        need(valid_sha(args.plan_sha) and valid_sha(args.prepared_sha), 2)
        need(Path(args.plan).is_file() and sha(args.plan) == args.plan_sha, 7)
        core = load_core(args.core_sha); preparer = load_source(PREPARER_FILE, args.preparer_sha)
        model = verify_model(args.model_dir); res = resources(run_dir.parent, device); preflight(res)
        identity = {"probe_sha256": sha(Path(__file__)), "core_sha256": args.core_sha, "preparer_sha256": args.preparer_sha,
            "plan_sha256": args.plan_sha, "prepared_sha256": args.prepared_sha, "model": model}
        flags = {"labels_used": False, "dev_used": False, "test_used": False, "audit_used": False, "simulated_full_catalog": True}
        if rank == 0:
            need(not run_dir.exists(), 4); run_dir.mkdir(parents=True); atomic_json(run_dir / "attempt.json", {**identity, **flags})
        dist.barrier()
        STAGE = 2; start = time.perf_counter(); handle = core.load_encoder(args.model_dir, device)
        prepared = load_inputs(preparer, args.input_dir, args.prepared_sha, args.core_sha, args.plan_sha); sync(device)
        load_seconds = time.perf_counter() - start
        STAGE = 3; profile = profile_rank(core, handle, prepared, rank, WORLD, device, clock, dist.barrier)
        profile.update(startup_seconds=start - T0, load_seconds=load_seconds, rank_elapsed_seconds=clock.elapsed(), preflight=res)
        gathered = [None] * WORLD; dist.all_gather_object(gathered, profile)
        if rank == 0:
            STAGE = 4
            need(sha(ROOT / CORE_FILE) == args.core_sha and sha(ROOT / PREPARER_FILE) == args.preparer_sha and sha(args.plan) == args.plan_sha, 7)
            estimate = extrapolate(gathered)
            atomic_json(run_dir / "profile.json", {"version": 1, "kind": "colbert_fit_only_cost_probe_v1", **identity, **flags,
                "fixed": {"documents": SAMPLE_DOCS, "queries": FIT_QUERIES, "doc_len": DOC_LEN, "query_len": QUERY_LEN, "views": VIEWS,
                    "dim": DIM, "doc_tile": DOC_TILE, "query_tile": QUERY_TILE, "cycles": CYCLES, "world": WORLD},
                "ranks": sorted(gathered, key=lambda r: r["rank"]), "rank_max_elapsed_seconds": max(r["rank_elapsed_seconds"] for r in gathered),
                "estimate": estimate, "full_catalog_encoded": False, "quality_metrics": False, "vectors_written": False})
            emit(probe_complete=1, feasible=int(estimate["feasible"]), projected_seconds=round(estimate["projected_seconds"], 1),
                min_qps=round(estimate["min_fullcatalog_queries_per_second"], 4))
        dist.barrier()
    except BaseException as error:
        code = getattr(error, "code", 1); code = code if type(code) is int and 0 < code < 256 else 1
        if rank == 0 and run_dir.is_dir() and not (run_dir / "profile.json").exists():
            name = "interrupted.json" if code == 4 or isinstance(error, KeyboardInterrupt) else "refusal.json"
            if not (run_dir / name).exists():
                atomic_json(run_dir / name, {"error_code": code, "stage": STAGE, "error_type": type(error).__name__,
                    "elapsed_seconds": time.perf_counter() - T0})
        raise
    finally:
        if dist.is_initialized(): dist.destroy_process_group()


def self_test():
    import tempfile, types
    from unittest.mock import patch
    import torch
    checks = 0
    def check(v):
        nonlocal checks
        need(v); checks += 1
    def fails(fn, code):
        nonlocal checks
        try: fn()
        except Error as e: need(e.code == code)
        else: need(False)
        checks += 1
    g = sys.modules[__name__]
    small = {"SAMPLE_DOCS": 16, "FIT_QUERIES": 8, "CATALOG": 96, "DOC_LEN": 6, "QUERY_LEN": 4, "DIM": 8, "DOC_BATCH": 4}
    with patch.multiple(g, **small):
        rng = np.random.default_rng(0)
        make = lambda shape, name: rng.integers(1000, 2000, shape).astype(np.int32) if name == "input_ids" else np.ones(shape, np.uint8)
        prepared = {"manifest": {"version": 1}, **{grp: {n: make(sh, n) for n, sh in arrays.items()} for grp, arrays in layout().items()}}
        cat, fit = prepared["catalog"], prepared["fit"]
        cat["document_mask"][:, -2:] = 0; cat["attention_mask"][:, -1] = 0  # punctuation: attended but not scored; PAD neither
        fit["view_valid"][0, 4] = 0; fit["attention_mask"][:, :, -1] = 0  # empty view; MASK slots attention 0
        def mock_core(nonfinite=False, wrong_mask=False):
            m = types.SimpleNamespace(DOC_LEN=g.DOC_LEN, QUERY_LEN=g.QUERY_LEN, VIEWS=g.VIEWS, DIM=g.DIM, seen=[])
            def encode(h, ids, attention):
                need(ids.ndim == 2 and ids.shape == attention.shape and ids.shape[1] in (g.QUERY_LEN, g.DOC_LEN), 6)
                m.seen.append((ids.shape[1], attention.clone()))
                x = torch.nn.functional.normalize(torch.sin(ids.to(torch.float32)[..., None] * torch.arange(1, g.DIM + 1)), dim=-1).half()
                if nonfinite and ids.shape[1] == g.QUERY_LEN: x[0, 0, 0] = float("nan")
                return x
            def exact_scores(Q, valid, D, dmask, doc_tile, query_tile):
                need(doc_tile == DOC_TILE and query_tile == QUERY_TILE, 7)
                sim = torch.einsum("bvqd,ptd->bvpqt", Q.float(), D.float()).masked_fill(~dmask[None, None, :, None, :], float("-inf"))
                w = valid.float()[:, :, None]; return (sim.max(-1).values.mean(-1) * w).sum(1) / w.sum(1)
            def encode_documents(h, ids, attention):
                mask = torch.ones(ids.shape, dtype=torch.bool); mask[:, -2:] = False  # mock PAD+punctuation rule
                if wrong_mask: mask[0, 0] = False
                return encode(h, ids, attention) * mask.unsqueeze(-1), mask
            m.load_encoder, m.encode, m.encode_documents, m.exact_scores = (lambda d, device: "handle"), encode, encode_documents, exact_scores
            return m
        core = mock_core(); clock = Clock(10 ** 9); cpu = torch.device("cpu"); barriers = []
        ranks = [profile_rank(core, "handle", prepared, r, 2, cpu, clock, lambda: barriers.append(1)) for r in range(2)]
        check(all(r["documents"] == g.SAMPLE_DOCS // 2 and r["queries"] == g.FIT_QUERIES // 2 and r["simulated_full_catalog"]
            and r["simulated_documents"] == g.CATALOG and len(r["search_cycle_seconds"]) == CYCLES for r in ranks))
        check(ranks[0]["nonempty_reviews"] == g.FIT_QUERIES // 2 * g.VIEWS - 1 and len(barriers) == 2 * (2 + 1 + CYCLES))
        seen_q = [a for n, a in core.seen if n == g.QUERY_LEN][-1]
        check(torch.equal(seen_q, torch.as_tensor(fit["attention_mask"][4:8]).reshape(-1, g.QUERY_LEN)))  # saved, flattened, unchanged
        seen_d = torch.cat([a for n, a in core.seen if n == g.DOC_LEN][-2:])
        check(torch.equal(seen_d, torch.as_tensor(cat["attention_mask"][8:16])))  # attention_mask, NOT document_mask
        check(ranks[0]["score_sha256"] != ranks[1]["score_sha256"] and len(json.dumps(ranks)) < 4000)  # small numeric proof
        fails(lambda: profile_rank(mock_core(nonfinite=True), "h", prepared, 0, 2, cpu, clock), 6)
        fails(lambda: profile_rank(core, "h", prepared, 0, 2, cpu, Clock(-1.)), 4)
        fails(lambda: profile_rank(mock_core(wrong_mask=True), "h", prepared, 0, 2, cpu, clock), 7)
        loader = lambda value: types.SimpleNamespace(load_prepared=lambda d, s, expected_core_sha=None, expected_plan_sha=None: value)
        check(load_inputs(loader(prepared), "d", "0" * 64, "1" * 64, "2" * 64) is prepared)
        edit = lambda grp, name, value: {**prepared, grp: {**prepared[grp], name: value}}
        for bad, code in ((edit("fit", "labels", np.zeros(g.FIT_QUERIES)), 3), ({k: v for k, v in prepared.items() if k != "manifest"}, 3),
                (edit("fit", "input_ids", fit["input_ids"].astype(np.int64)), 7), (edit("catalog", "document_mask", cat["document_mask"] * 2), 7),
                (edit("fit", "view_valid", np.zeros_like(fit["view_valid"])), 7), (edit("fit", "input_ids", fit["input_ids"][:-1]), 7),
                (edit("catalog", "document_mask", np.ones_like(cat["document_mask"])), 7)):  # scored PAD slot
            fails(lambda: load_inputs(loader(bad), "d", "0" * 64, "1" * 64, "2" * 64), code)
        fails(lambda: load_inputs(types.SimpleNamespace(), "d", "0" * 64, "1" * 64, "2" * 64), 3)
    # extrapolation = plan formula with max-across-ranks elapsed and min-over-cycles qps
    fake = [{"rank": r, "documents": 1024, "document_encode_seconds": 10. + r, "reviews": 80, "review_encode_seconds": 2. + r,
        "queries": 16, "search_cycle_seconds": [4., 5. + r, 4.5], "warmup_search_seconds": 9.} for r in range(2)]
    e = extrapolate(fake)
    want = 1.5 * (50000 / (2048 / 11.) + 109290 / (160 / 3.) + 21858 / min(32 / 5., 32 / 6., 32 / 4.5)) + 600
    check(abs(e["projected_seconds"] - want) < 1e-9 and e["feasible"] is (want <= 21600) and e["EXTRAPOLATED"] is True)
    check(extrapolate([{**r, "search_cycle_seconds": [500.] * 3} for r in fake])["feasible"] is False)  # recorded, never forced
    fails(lambda: extrapolate(fake[:1]), 7)
    # resources/pins preflight
    ok = {"disk_free_bytes": MIN_DISK_FREE, "host_available_bytes": MIN_HOST_AVAILABLE, "gpu_free_bytes": MIN_GPU_FREE}
    with patch.object(importlib.metadata, "version", side_effect=lambda k: PINS[k]):
        preflight(ok); check(True)
        for key in ok: fails(lambda: preflight({**ok, key: ok[key] - 1}), 5)
    with patch.object(importlib.metadata, "version", side_effect=lambda k: "0.0"): fails(lambda: preflight(ok), 5)
    with patch.object(importlib.metadata, "version", side_effect=importlib.metadata.PackageNotFoundError("x")): fails(lambda: preflight(ok), 5)
    fails(terminate, 4)
    # adjacent source binding and model file verification
    with tempfile.TemporaryDirectory() as t:
        t = Path(t); api = "".join(f"def {n}(*a, **k): pass\n" for n in CORE_API)
        with patch.object(g, "ROOT", t):
            (t / CORE_FILE).write_text("DOC_LEN, QUERY_LEN, VIEWS, DIM = 180, 128, 5, 128\n" + api, encoding="utf-8")
            check(load_core(sha(t / CORE_FILE)).DIM == 128)
            fails(lambda: load_core("0" * 64), 7); fails(lambda: load_core("short"), 2)
            for text in ("DOC_LEN, QUERY_LEN, VIEWS, DIM = 180, 32, 5, 128\n" + api, "DOC_LEN, QUERY_LEN, VIEWS, DIM = 180, 128, 5, 128\n"):
                (t / CORE_FILE).write_text(text, encoding="utf-8"); fails(lambda: load_core(sha(t / CORE_FILE)), 3)
            fails(lambda: load_source(PREPARER_FILE, "0" * 64), 3)
        model = t / "model"; model.mkdir(); (model / "model.safetensors").write_bytes(b"not public weights")
        fails(lambda: verify_model(model), 7); fails(lambda: verify_model(t / "absent"), 3)
    # canonical CLI and import/write hygiene
    a = parser().parse_args(["run", "--input-dir", "P", "--prepared-sha", "0" * 64, "--model-dir", "M", "--run-dir", "R",
        "--core-sha", "1" * 64, "--preparer-sha", "3" * 64, "--plan", "F", "--plan-sha", "2" * 64, "--max-seconds", "2700"])
    check(a.command == "run" and a.max_seconds == 2700. and a.preparer_sha == "3" * 64)
    fails(lambda: parser().parse_args(["run", "--input-dir", "P"]), 2)
    import ast
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    modules = {n.names[0].name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import)} | \
        {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    check(modules <= {"__future__", "argparse", "hashlib", "importlib", "json", "os", "pathlib", "shutil", "signal", "sys", "time",
        "numpy", "torch", "tempfile", "types", "unittest", "ast"})  # no legacy project modules
    calls = {n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
    check(not calls & {"save", "savez", "savez_compressed", "tofile"})
    return {"self_test_passed": 1, "checks": checks, "gpu_used": 0, "network_used": 0, "data_used": 0}


class Parser(argparse.ArgumentParser):
    def error(self, message): raise Error(2)


def parser():
    p = Parser(description=__doc__); sub = p.add_subparsers(dest="command", required=True, parser_class=Parser)
    r = sub.add_parser("run")
    for flag in ("--input-dir", "--prepared-sha", "--model-dir", "--run-dir", "--core-sha", "--preparer-sha", "--plan", "--plan-sha"):
        r.add_argument(flag, required=True)
    r.add_argument("--max-seconds", type=float, required=True); sub.add_parser("self-test")
    return p


def main(argv=None):
    try:
        args = parser().parse_args(sys.argv[1:] if argv is None else argv)
        if args.command == "self-test": emit(**self_test())
        else: run(args)
        return 0
    except KeyboardInterrupt: emit(interrupted=1, stage=STAGE); return 130
    except BaseException as error:
        code = getattr(error, "code", 1); code = code if type(code) is int and 0 < code < 256 else 1
        emit(error_code=code, stage=STAGE, error_type=type(error).__name__); return code


if __name__ == "__main__": sys.exit(main())
