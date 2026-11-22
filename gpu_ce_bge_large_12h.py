"""Separate offline BGE LARGE; immutable Base pack is TOKEN ORIGIN, never model config.

prepare --base-prepared-dir P --large-metadata M --large-metadata-sha H --output NEW
torchrun --standalone --nproc_per_node=2 gpu_ce_bge_large_12h.py train \
  --base-prepared-dir P --input-dir SIDECAR --sidecar-sha H --model-dir LARGE --run-dir NEW
self-test: fabricated numeric inputs/models only, no downloads or provided data.
Companion gpu_ce_bge_rank.py/GPU_CE_BGE_PLAN.json must be exact pinned siblings,
or pass --base-code to a relocated exact companion with its plan next to it.
No Base globals are patched. No original data/parent/request paths are reopened.
"""
from __future__ import annotations
import argparse, contextlib, copy, gc, hashlib, importlib.util, io, json, math, os
from pathlib import Path
import shutil, sys, tempfile, time, traceback, types
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.dont_write_bytecode = True
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
ROOT = Path(__file__).resolve().parent
PLAN_SHA = "e6a23ba449b1430f090e0f34489853e83726777b34e0da6a28f52219b661474d"
BASE_SHA = "a0a98747a534ea01fd71d6469d7a4acf82da2320c8e32bffb43a895989e1c886"
BASE_PLAN_SHA = "409cbbd3039941dfdd038bfa94faf3b9060294bfa8ffe959830d7163a8ecb50b"
ORIGIN_SHA = "d5faef1b220d18a9113dd5a16913eaea9e88589a06dd0a5f3187307bce959695"
ORIGIN_FP = "81e41f892b6a9d40e3ca0a57e5976ea49aaa01677c97d8a33f7d91384d4b25d4"
MODEL = "BAAI/bge-reranker-large"
REVISION = "55611d7bca2a7133960a6d3b71e083071bbfc312"
WEIGHTS_SHA = "c5ae4e262c60ed2fb507ec587358285377ec36ee0a2e6da029f0534272b06d36"
WEIGHTS_SIZE = 2239618772
PARAMETERS = 559891457
TOPK, EVAL_MICRO, GRID, BASELINE = 100, 32, (0., 1., 2., 4.), .7395
PINS = {"transformers": "4.57.3", "huggingface-hub": "0.36.2", "tokenizers": "0.22.2", "safetensors": "0.8.0"}
SELECTOR = {"kind": "fixed_incumbent_top100_v1", "k": 100, "parent_width": 600, "ties": "stable_parent_position"}
TOKEN_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")
ASSETS = {
    "config.json": {"size": 801, "sha256": "25dda0319f57e9de243c32eb7ecefa0768271afac6b5d8a94ba7f779198ab102"},
    "tokenizer.json": {"size": 17098107, "sha256": "9eb652ac4e40cc093272bbbe0f55d521cf67570060227109b5cdc20945a4489e"},
    "tokenizer_config.json": {"size": 443, "sha256": "a1d6bc8734a6f635dc158508bef000f8e2e5a759c7d92f984b2c86e5ff53425b"},
    "special_tokens_map.json": {"size": 279, "sha256": "d5469a60db23249c7f8945013d78df30b44b6bf686c6bb4740f4223f77b1b535"}}
SP = {"size": 5069051, "sha256": "cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865"}
RUNTIME = {"world_size": 2, "effective_queries": 64, "attempts": 250, "train_pairs_per_micro": 8, "accumulation": 32,
    "eval_pairs_per_gpu_micro": 32, "attention": "sdpa", "checkpoint_reentrant": False, "preserve_rng_state": True,
    "gradient_as_bucket_view": True, "foreach": False, "fused": False, "zero_grad_set_to_none": False}
STAGE = 0

class Error(Exception):
    def __init__(self, code=7): self.code = code
class BudgetStop(Exception): pass
def require(value, code=7):
    if not value: raise Error(code)
def emit(**values):
    require(all(type(x) in (int, float) and math.isfinite(x) for x in values.values()), 6)
    print(json.dumps(values, sort_keys=True), flush=True)
def read(path): return json.loads(Path(path).read_text(encoding="utf-8-sig"))
def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for part in iter(lambda: f.read(4 << 20), b""): h.update(part)
    return h.hexdigest()
def signature(value): return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
def record(path): return {"size": Path(path).stat().st_size, "sha256": sha(path)}
def verify(path, proof): require(Path(path).is_file() and not Path(path).is_symlink() and record(path) == {k: proof[k] for k in ("size", "sha256")})
def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_name(path.name+".tmp")
    tmp.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False), encoding="utf-8"); os.replace(tmp, path)
def atomic_npz(path, **values):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_name(path.name+".tmp")
    with tmp.open("wb") as f: np.savez(f, **values)
    os.replace(tmp, path)
def atomic_torch(path, value):
    """Stream GPU storages through torch serialization; no whole optimizer CPU clone."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_name(path.name+".tmp")
    torch.save(value, tmp); os.replace(tmp, path)
def valid_sha(value): return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)
def companion(code=None):
    path = Path(code) if code is not None else ROOT / "gpu_ce_bge_rank.py"
    require(path.is_file() and sha(path) == BASE_SHA and sha(path.parent / "GPU_CE_BGE_PLAN.json") == BASE_PLAN_SHA, 7)
    name = "_bge_large_base_" + signature(str(path.resolve()))[:16]
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path); mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod; spec.loader.exec_module(mod)
    return sys.modules[name]
def verify_plan():
    require(sha(ROOT / "GPU_CE_BGE_LARGE_12H_PLAN.json") == PLAN_SHA)
    p = read(ROOT / "GPU_CE_BGE_LARGE_12H_PLAN.json")
    require(p["base_companion"]["source_sha256"] == BASE_SHA and p["base_origin"]["prepared_sha256"] == ORIGIN_SHA
        and p["inference"]["pairs_per_gpu_microbatch"] == EVAL_MICRO == 32)
    return p

def metadata_check(meta):
    require(meta["version"] == 1 and meta["model"] == MODEL and meta["revision"] == REVISION)
    wanted = {**ASSETS, "model.safetensors": {"size": WEIGHTS_SIZE, "sha256": WEIGHTS_SHA}}
    require(set(meta["files"]) in (set(wanted), set(wanted)|{"sentencepiece.bpe.model"}))
    require(all(meta["files"][n] == v for n, v in wanted.items()))
    if "sentencepiece.bpe.model" in meta["files"]: require(meta["files"]["sentencepiece.bpe.model"] == SP)
def check_config(c):
    require(c.get("model_type") == "xlm-roberta" and c.get("architectures") == ["XLMRobertaForSequenceClassification"]
        and c.get("hidden_size") == 1024 and c.get("num_hidden_layers") == 24 and c.get("intermediate_size") == 4096
        and c.get("num_attention_heads") == 16 and c.get("vocab_size") == 250002 and c.get("max_position_embeddings") == 514
        and c.get("type_vocab_size") == 1 and c.get("num_labels", len(c.get("id2label", {}))) == 1
        and c.get("bos_token_id") == 0 and c.get("eos_token_id") == 2 and c.get("pad_token_id") == 1
        and c.get("position_embedding_type", "absolute") == "absolute")
def assets_check(directory, meta):
    metadata_check(meta)
    for name, item in meta["files"].items(): verify(directory / name, item)
    check_config(read(directory / "config.json"))
def shared_origin(b, origin):
    proof = origin["compatibility"]
    require(all(proof["assets"][n] == ASSETS[n] for n in TOKEN_FILES)
        and proof["native_pair_template"] == b.NATIVE_PAIR_TEMPLATE and proof["special_ids"] == b.SPECIAL
        and proof["packing"] == b.PACKING and proof["pins"] == PINS)
    return {"tokenizer_files": {n: ASSETS[n] for n in TOKEN_FILES}, "special_ids": dict(b.SPECIAL),
        "native_pair_template": list(b.NATIVE_PAIR_TEMPLATE), "packing": dict(b.PACKING),
        "origin_compatibility_sha256": origin["manifest"]["tokenizer_proof_sha256"]}
def select100(inc):
    pool, scores = inc["pool"], inc["scores"]
    require(pool.shape == scores.shape and pool.shape[1] == 600 and np.isfinite(scores[pool >= 0]).all()
        and np.isneginf(scores[pool < 0]).all())
    order = np.argsort(-scores, axis=1, kind="stable")[:, :TOPK]
    chosen = np.take_along_axis(pool, order, axis=1).astype(np.int32)
    require((chosen >= 0).all() and all(len(np.unique(row)) == TOPK for row in chosen))
    return chosen

def create_sidecar(b, origin, origin_sha, origin_fp, meta_path, meta_sha, output):
    require(origin["prepared_sha256"] == origin_sha and origin["manifest"]["fingerprint"] == origin_fp)
    require(sha(meta_path) == meta_sha); meta = read(meta_path); metadata_check(meta); shared = shared_origin(b, origin)
    root = b.empty_output(output, (origin["root"], meta_path))
    (root / "large_model_metadata.json").write_bytes(Path(meta_path).read_bytes())
    for split in ("dev", "test"):
        atomic_npz(root / (split+"_candidates.npz"), pool=select100(origin["incumbents"][split]), query_ids=origin["order"][split])
    files = {n: record(root / n) for n in ("large_model_metadata.json", "dev_candidates.npz", "test_candidates.npz")}
    body = {"version": 1, "kind": "ce_bge_large_sidecar_v1", "code_sha256": sha(Path(__file__)), "plan_sha256": PLAN_SHA,
        "base_source_sha256": BASE_SHA, "base_plan_sha256": BASE_PLAN_SHA, "base_prepared_sha256": origin_sha,
        "base_prepared_fingerprint": origin_fp, "shared_tokenizer": shared, "large_metadata_sha256": meta_sha,
        "selector": SELECTOR, "files": files, "fit_file": origin["manifest"]["files"]["fit.npz"],
        "incumbent_sha256": origin["manifest"]["incumbent_sha256"], "audit_used": False, "test_labels": False}
    atomic_json(root / "large_prepared.json", {**body, "fingerprint": signature(body)})
    return root
def prepare(args):
    verify_plan(); b = companion(args.base_code)
    origin = b.load_prepared(args.base_prepared_dir, ORIGIN_SHA)
    require(origin["manifest"]["fingerprint"] == ORIGIN_FP)
    path = create_sidecar(b, origin, ORIGIN_SHA, ORIGIN_FP, args.large_metadata, args.large_metadata_sha, args.output)
    emit(sidecar_prepared=1, topk=TOPK, inference_micro=EVAL_MICRO, files=3)
    return path
def bundle_from(b, origin, sidecar, sidecar_sha, expected_origin_sha, expected_origin_fp):
    require(sha(sidecar / "large_prepared.json") == sidecar_sha)
    m = read(sidecar / "large_prepared.json"); body = dict(m); fp = body.pop("fingerprint")
    require(signature(body) == fp and m["version"] == 1 and m["kind"] == "ce_bge_large_sidecar_v1"
        and m["code_sha256"] == sha(Path(__file__)) and m["plan_sha256"] == PLAN_SHA
        and m["base_source_sha256"] == BASE_SHA and m["base_plan_sha256"] == BASE_PLAN_SHA
        and m["base_prepared_sha256"] == expected_origin_sha == origin["prepared_sha256"]
        and m["base_prepared_fingerprint"] == expected_origin_fp == origin["manifest"]["fingerprint"]
        and m["shared_tokenizer"] == shared_origin(b, origin) and m["selector"] == SELECTOR
        and m["audit_used"] is False and m["test_labels"] is False
        and m["fit_file"] == origin["manifest"]["files"]["fit.npz"]
        and m["incumbent_sha256"] == origin["manifest"]["incumbent_sha256"])
    require(set(m["files"]) == {"large_model_metadata.json", "dev_candidates.npz", "test_candidates.npz"})
    for name, item in m["files"].items(): verify(b.safe_child(sidecar, name), item)
    meta = read(sidecar / "large_model_metadata.json"); metadata_check(meta)
    require(m["large_metadata_sha256"] == sha(sidecar / "large_model_metadata.json"))
    splits = dict(origin["splits"])
    for split in ("dev", "test"):
        with np.load(sidecar / (split+"_candidates.npz"), allow_pickle=False) as z:
            require(set(z.files) == {"pool", "query_ids"} and np.array_equal(z["query_ids"], origin["order"][split]))
            candidates = z["pool"]
        require(np.array_equal(candidates, select100(origin["incumbents"][split])))
        splits[split] = {**splits[split], "candidates": candidates}
    return {"origin": origin, "manifest": m, "sidecar_sha256": sidecar_sha, "large_metadata": meta,
        "splits": splits, "docs": origin["docs"], "order": origin["order"],
        "incumbents": origin["incumbents"], "incumbent": origin["incumbent"]}
def load_bundle(args, b):
    origin = b.load_prepared(args.base_prepared_dir, ORIGIN_SHA)
    return bundle_from(b, origin, args.input_dir, args.sidecar_sha, ORIGIN_SHA, ORIGIN_FP)

def source_rrf(scores):
    require(scores.ndim == 2 and scores.shape[1] == TOPK and np.isfinite(scores).all(), 6)
    order = np.argsort(-scores, axis=1, kind="stable"); rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.broadcast_to(np.arange(TOPK), order.shape), axis=1)
    return (1. / (31 + rank)).astype(np.float32)
def fused_scores(inc, candidates, scores, weight):
    require(weight in GRID and candidates.shape == scores.shape)
    result = inc["scores"].copy(); terms = source_rrf(scores)
    for i, row in enumerate(inc["pool"]):
        columns = {int(x): j for j, x in enumerate(row) if x >= 0}
        require(len(np.unique(candidates[i])) == TOPK and all(int(x) in columns for x in candidates[i]))
        if weight:
            for item, term in zip(candidates[i], terms[i]): result[i, columns[int(item)]] += weight * term
    return result
def optimizer_for(model, device):
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=.01, foreach=False, fused=False)
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: (step+1)/25 if step < 25 else max(0., (250-step)/225))
    return opt, schedule, torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
def train_update(b, model, opt, schedule, scaler, fit, docs, indices, device, rank, world=2):
    require(len(indices) == 64 and world in (1, 2) and 0 <= rank < world)
    model.train(); opt.zero_grad(set_to_none=False); accumulation = 64//world; total = 0.
    for micro in range(accumulation):
        q = int(indices[micro*world+rank]); di = np.r_[fit["labels"][q], fit["negatives"][q]]
        inputs = b.pair_inputs(fit, docs, np.repeat(q, 8), di, device, pad_to512=True)
        with model.no_sync() if hasattr(model, "no_sync") and micro+1 < accumulation else contextlib.nullcontext():
            with torch.autocast("cuda", dtype=torch.float16) if device.type == "cuda" else contextlib.nullcontext():
                loss = b.grouped_loss(model(**inputs).logits.float().squeeze(-1))
            total += float(loss.detach()); scaler.scale(loss/accumulation).backward()
    update = b.optimizer_update(model, opt, scaler, schedule)
    if b.distributed():
        status = torch.tensor([update["applied"], -update["applied"], scaler.get_scale(), -scaler.get_scale()], device=device, dtype=torch.float64)
        torch.distributed.all_reduce(status, op=torch.distributed.ReduceOp.MAX)
        require(status[0] == -status[1] and status[2] == -status[3], 8)
    return {"loss": total/accumulation, **update}
def score_pairs(b, model, queries, docs, candidates, device, clock=None, root=None, key=None):
    require(candidates.ndim == 2 and len(candidates) == len(queries["q_ids"]))
    if root is not None:
        ready = b.broadcast((root / "scores.json").is_file() if b.world_rank() == 0 else None)
        if ready:
            if b.world_rank() == 0:
                proof = read(root / "scores.json"); require(proof["key"] == key); verify(root / "scores.npz", proof["file"])
                with np.load(root / "scores.npz", allow_pickle=False) as z:
                    require(np.array_equal(z["pool"], candidates)); result = z["scores"]
                require(result.shape == candidates.shape and np.isfinite(result).all(), 6)
                return result
            return None
    total = candidates.size; rank = b.world_rank(); world = b.world_size(); require(total % world == 0)
    positions = np.arange(rank, total, world); values = np.zeros(total, np.float32); b.base_model(model).eval()
    with torch.inference_mode():
        for start in range(0, len(positions), EVAL_MICRO):
            if clock is not None: b.budget_check(clock, device)
            part = positions[start:start+EVAL_MICRO]; qi = part//candidates.shape[1]; di = candidates[qi, part%candidates.shape[1]]
            inputs = b.pair_inputs(queries, docs, qi, di, device, pad_to512=True)
            with torch.autocast("cuda", dtype=torch.float16) if device.type == "cuda" else contextlib.nullcontext():
                logits = b.base_model(model)(**inputs).logits.float().squeeze(-1)
            require(bool(torch.isfinite(logits).all()), 6); values[part] = logits.cpu().numpy()
    if b.distributed():
        tensor = torch.as_tensor(values, device=device); torch.distributed.all_reduce(tensor); values = tensor.cpu().numpy()
    result = values.reshape(candidates.shape)
    if root is not None and rank == 0:
        atomic_npz(root / "scores.npz", pool=candidates, scores=result)
        atomic_json(root / "scores.json", {"key": key, "file": record(root / "scores.npz")})
    return result if rank == 0 else None

def strict_model(snapshot, device):
    from transformers import AutoModelForSequenceClassification
    from transformers.utils import logging
    logging.set_verbosity_error(); logging.disable_progress_bar()
    model, info = AutoModelForSequenceClassification.from_pretrained(snapshot, local_files_only=True,
        attn_implementation="sdpa", output_loading_info=True)
    require(not info["missing_keys"] and not info["unexpected_keys"] and not info["mismatched_keys"] and model.config.num_labels == 1)
    require(all(p.dtype == torch.float32 for p in model.parameters()))
    for param in model.parameters(): param.requires_grad_(True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False, "preserve_rng_state": True})
    return model.to(device)
def model_for(snapshot, bundle, device):
    assets_check(snapshot, bundle["large_metadata"])
    model = strict_model(snapshot, device)
    require(model.config.hidden_size == 1024 and model.config.num_hidden_layers == 24 and model.config._attn_implementation == "sdpa")
    return torch.nn.parallel.DistributedDataParallel(model, device_ids=[device.index], broadcast_buffers=False,
        gradient_as_bucket_view=True, find_unused_parameters=False)

def save_state(b, root, model, opt, schedule, scaler, state, identity, clock, name="last.pt"):
    rngs = [None] * b.world_size(); local = b.rng_state()
    if b.distributed(): torch.distributed.all_gather_object(rngs, local)
    else: rngs = [local]
    if b.world_rank() == 0:
        state["elapsed"] = clock.elapsed()
        atomic_torch(root / name, {"identity": identity, "model": b.base_model(model).state_dict(), "optimizer": opt.state_dict(),
            "scheduler": schedule.state_dict(), "scaler": scaler.state_dict(), "rng_states": rngs, "state": state})
        atomic_json(root / "progress.json", {k: state[k] for k in ("cursor", "phase", "elapsed", "attempted", "applied", "skipped", "consecutive_skips") if k in state})
    return b.broadcast(state)
def restore_local(b, path, model, opt, schedule, scaler, identity, rank):
    value = torch.load(path, map_location="cpu", weights_only=False, mmap=True); require(value["identity"] == identity)
    b.base_model(model).load_state_dict(value["model"], strict=True); opt.load_state_dict(value["optimizer"])
    # Do not retain deleted old checkpoint mappings through Adam's CPU step scalars.
    for item in opt.state.values():
        for k, tensor in list(item.items()):
            if torch.is_tensor(tensor) and tensor.device.type == "cpu": item[k] = tensor.clone()
    schedule.load_state_dict(value["scheduler"]); scaler.load_state_dict(value["scaler"])
    require(len(value["rng_states"]) == b.world_size()); b.restore_rng(value["rng_states"][rank]); state = value["state"]
    del value; gc.collect(); return state
def restore_serial(b, path, model, opt, schedule, scaler, identity):
    state = None
    for turn in range(b.world_size()):
        if b.world_rank() == turn: state = restore_local(b, path, model, opt, schedule, scaler, identity, turn)
        if b.distributed(): torch.distributed.barrier()
    return state
def local_resources(device, root):
    info = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"): info["host_available"] = int(line.split()[1])*1024
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmHWM:"): info["host_peak_rss"] = int(line.split()[1])*1024
    free, total = torch.cuda.mem_get_info(device)
    resident = sum((root/n).stat().st_size for n in ("last.pt", "best_model.pt", "benchmark_checkpoint.pt") if (root/n).is_file())
    return {**info, "gpu_free": free, "gpu_total": total, "gpu_peak_reserved": torch.cuda.max_memory_reserved(device),
        "gpu_peak_allocated": torch.cuda.max_memory_allocated(device), "disk_free": shutil.disk_usage(root).free, "resident_checkpoint_bytes": resident}
def resource_gate(stats, checkpoint_bytes, parameter_bytes=PARAMETERS*4):
    require(len(stats) == 2)
    for x in stats:
        require(x["gpu_free"] >= 805306368 and max(x["gpu_peak_reserved"], x["gpu_peak_allocated"]) <= x["gpu_total"]-805306368
            and x["host_available"] >= 2147483648 and x["host_peak_rss"] > 0
            and x["disk_free"]+x.get("resident_checkpoint_bytes", 0) >= 2*checkpoint_bytes+parameter_bytes+1073741824, 5)
def resources(b, device, root):
    local = local_resources(device, root); values = [None]*b.world_size()
    if b.distributed(): torch.distributed.all_gather_object(values, local)
    else: values = [local]
    return values
def budget_estimate(profile, remaining, attempts=250, inference_pairs=2385800, checkpoints=16):
    ts, rates = profile["training_seconds"], profile["inference_pairs_per_second"]
    require(len(ts) == len(rates) == 3 and all(math.isfinite(v) and v > 0 for v in [*ts, *rates]))
    cold = ts[0] if attempts else 0.; steady = max(ts[1:]); rate = min(rates)
    cost = max(profile["checkpoint_write_seconds"], profile["checkpoint_restore_seconds"])
    require(math.isfinite(cost) and cost > 0 and 0 <= attempts <= 250 and inference_pairs >= 0 and checkpoints >= 0)
    reserve = 0. if attempts == inference_pairs == checkpoints == 0 else 3600.
    estimate = cold+max(0, attempts-1)*steady+inference_pairs/rate+checkpoints*cost+reserve
    return {"estimated_seconds": estimate, "remaining_seconds": remaining, "attempts": attempts, "inference_pairs": inference_pairs,
        "checkpoint_operations": checkpoints, "checkpoint_seconds_each": cost, "inference_pairs_per_gpu_microbatch": EVAL_MICRO,
        "reserve_seconds": reserve, "accepted": estimate <= remaining}

def validate_profile(profile, identity):
    require(profile["identity_fingerprint"] == signature(identity) and profile["attempted"] == 3
        and type(profile["applied"]) is int and profile["applied"] > 0 and profile["applied"]+profile["skipped"] == 3
        and profile["inference_microbatch"] == 32 and profile["padding"] == 512
        and profile["post_adam_inference"] is True and profile["full_checkpoint_restore_passed"] is True
        and profile["quality_metrics_computed"] is False and profile["profile_checkpoint_removed"] is True
        and valid_sha(profile["pristine_parameter_hash"]) and valid_sha(profile["checkpoint_file"]["sha256"])
        and len(profile["resource_checks"]) == 8)
    budget_estimate(profile, 43200.)  # validates three train/rate samples and measured checkpoint timings
    for stats in profile["resource_checks"]: resource_gate(stats, profile["checkpoint_file"]["size"])

def benchmark(b, root, snapshot, bundle, device, identity, clock):
    ready = b.broadcast((root / "benchmark.json").is_file() if b.world_rank() == 0 else None)
    if ready:
        profile = b.broadcast(read(root / "benchmark.json") if b.world_rank() == 0 else None)
        validate_profile(profile, identity)
        return profile
    b.seed_all(42+b.world_rank()); torch.cuda.reset_peak_memory_stats(device)
    model = model_for(snapshot, bundle, device); pristine = b.compare_pristine(model, device)
    resource_gate(resources(b, device, root), PARAMETERS*12)
    opt, schedule, scaler = optimizer_for(model, device)
    state = {"cursor": 0, "attempted": 0, "applied": 0, "skipped": 0, "phase": "profile", "consecutive_skips": 0,
        "order": np.random.default_rng(42).permutation(16000)}
    times, checks = [], []
    for step in range(3):
        b.budget_check(clock, device); torch.cuda.synchronize(device); started = time.monotonic()
        out = train_update(b, model, opt, schedule, scaler, bundle["splits"]["fit"], bundle["docs"],
            state["order"][step*64:(step+1)*64], device, b.world_rank())
        b.advance_attempt(state, out["applied"]); torch.cuda.synchronize(device)
        times.append(b.maximum(time.monotonic()-started, device)); checks.append(resources(b, device, root))
        if b.world_rank() == 0: emit(profile_train_step=step+1, seconds=times[-1], applied=state["applied"], skipped=state["skipped"])
    require(state["applied"] > 0, 8)
    rates = []; fit = bundle["splits"]["fit"]
    q = {k: fit[k][:32] for k in ("q_ids", "q_len", "q_boundaries")}; candidates = fit["candidates"][:32]
    for cycle in range(3):
        b.budget_check(clock, device); torch.cuda.synchronize(device); started = time.monotonic()
        scores = score_pairs(b, model, q, bundle["docs"], candidates, device, clock)
        if b.world_rank() == 0: atomic_npz(root / ("profile_inference_"+str(cycle)+".npz"), scores=scores)
        torch.cuda.synchronize(device); duration = b.maximum(time.monotonic()-started, device)
        rates.append(candidates.size/duration); checks.append(resources(b, device, root))
    expected = b.compare_pristine(model, device); torch.cuda.synchronize(device); started = time.monotonic()
    state = save_state(b, root, model, opt, schedule, scaler, state, identity, clock, "benchmark_checkpoint.pt")
    file = b.broadcast(record(root / "benchmark_checkpoint.pt") if b.world_rank() == 0 else None)
    write_seconds = b.maximum(time.monotonic()-started, device); checks.append(resources(b, device, root))
    del model, opt, schedule, scaler; gc.collect(); torch.cuda.empty_cache()
    model = model_for(snapshot, bundle, device); opt, schedule, scaler = optimizer_for(model, device)
    torch.cuda.synchronize(device); started = time.monotonic()
    state2 = restore_serial(b, root / "benchmark_checkpoint.pt", model, opt, schedule, scaler, identity)
    require(state2["cursor"] == 3 and state2["applied"] == state["applied"] and schedule.last_epoch == state["applied"])
    require(b.compare_pristine(model, device) == expected)
    torch.cuda.synchronize(device); restore_seconds = b.maximum(time.monotonic()-started, device)
    checks.append(resources(b, device, root))
    for stats in checks: resource_gate(stats, file["size"])
    del model, opt, schedule, scaler; gc.collect(); torch.cuda.empty_cache()
    if b.distributed(): torch.distributed.barrier()
    if b.world_rank() == 0: (root / "benchmark_checkpoint.pt").unlink()
    profile = {"version": 1, "identity_fingerprint": signature(identity), "attempted": 3, "applied": state["applied"],
        "skipped": state["skipped"], "training_seconds": times, "inference_pairs_per_second": rates,
        "inference_microbatch": 32, "profile_fit_pairs": int(candidates.size), "padding": 512, "post_adam_inference": True,
        "full_checkpoint_restore_passed": True, "checkpoint_file": file, "checkpoint_write_seconds": write_seconds,
        "checkpoint_restore_seconds": restore_seconds, "pristine_parameter_hash": pristine,
        "resource_checks": checks, "quality_metrics_computed": False, "profile_checkpoint_removed": True}
    validate_profile(profile, identity)
    if b.world_rank() == 0: atomic_json(root / "benchmark.json", profile)
    return b.broadcast(profile)

def phase_metrics(b, bundle, scores, weight):
    data = bundle["splits"]["dev"]; fused = fused_scores(bundle["incumbents"]["dev"], data["candidates"], scores, weight)
    return {"ce_r1": b.recall(data["candidates"], scores, data["labels"], 1),
        "ce_r10": b.recall(data["candidates"], scores, data["labels"]),
        "fused_r10": b.recall(bundle["incumbents"]["dev"]["pool"], fused, data["labels"])}
def selection_for(b, state, identity, bundle):
    best, accepted = b.choose_trial(state["history"], BASELINE)
    require(state["cursor"] == state["attempted"] == 250 and state["applied"]+state["skipped"] == 250 and state["best"] == best)
    return {"selected_epoch": best["epoch"], "new_rrf_weight": best["new_rrf_weight"], "accepted": accepted,
        "baseline_r10": BASELINE, "history": state["history"], "best": best, "checkpoint_sha256": state["checkpoint_sha256"],
        "best_dev_sha256": state["best_dev_sha256"], "attempted": 250, "applied": state["applied"], "skipped": state["skipped"],
        "schedule_max_updates": 250, "identity": identity, "benchmark_sha256": state["benchmark_sha256"],
        "incumbent_sha256": bundle["manifest"]["incumbent_sha256"],
        "audit_used": False, "test_tuning": False, "public_tuning": False, "selection_biased_dev": True}
def validate_selection(b, root, selection, identity, bundle):
    require(read(root / "selection.json") == selection and selection["identity"] == identity
        and selection["baseline_r10"] == BASELINE and selection["schedule_max_updates"] == 250
        and selection["attempted"] == 250 and selection["applied"]+selection["skipped"] == 250
        and selection["incumbent_sha256"] == bundle["manifest"]["incumbent_sha256"]
        and selection["benchmark_sha256"] == sha(root / "benchmark.json")
        and selection["audit_used"] is False and selection["test_tuning"] is False and selection["public_tuning"] is False
        and selection["selection_biased_dev"] is True)
    best, accepted = b.choose_trial(selection["history"], BASELINE)
    require(selection["best"] == best and selection["accepted"] is accepted and selection["selected_epoch"] == best["epoch"]
        and selection["new_rrf_weight"] == best["new_rrf_weight"]
        and sha(root / "best_model.pt") == selection["checkpoint_sha256"]
        and sha(root / "best_dev.npz") == selection["best_dev_sha256"])
def export_scores(b, root, split, bundle, scores, selection, identity):
    validate_selection(b, root, selection, identity, bundle)
    require(selection["accepted"] is True and selection["new_rrf_weight"] in (1., 2., 4.))
    data = bundle["splits"][split]; require(scores.shape == data["candidates"].shape and np.isfinite(scores).all(), 6)
    cfg = {"kind": "ce_bge_large_incumbent100_rrf_addition", "version": 1, "model": MODEL, "revision": REVISION,
        "base_weights_sha256": WEIGHTS_SHA, "large_metadata_sha256": bundle["manifest"]["large_metadata_sha256"],
        "code_sha256": sha(Path(__file__)), "plan_sha256": PLAN_SHA, "base_companion_sha256": BASE_SHA,
        "base_companion_plan_sha256": BASE_PLAN_SHA, "base_prepared_sha256": bundle["manifest"]["base_prepared_sha256"],
        "base_prepared_fingerprint": bundle["manifest"]["base_prepared_fingerprint"], "sidecar_sha256": bundle["sidecar_sha256"],
        "shared_tokenizer": bundle["manifest"]["shared_tokenizer"], "selector": SELECTOR,
        "fit_file_sha256": bundle["manifest"]["fit_file"]["sha256"], "runtime": RUNTIME,
        "incumbent_sha256": bundle["manifest"]["incumbent_sha256"], "selected_epoch": selection["selected_epoch"],
        "selected_checkpoint_sha256": selection["checkpoint_sha256"], "selection_receipt_sha256": sha(root / "selection.json"),
        "new_rrf_weight": selection["new_rrf_weight"], "attempted": 250, "applied": selection["applied"], "skipped": selection["skipped"]}
    cfg["benchmark_sha256"] = selection["benchmark_sha256"]
    common = {"query_ids": bundle["order"][split], "checkpoint_sha256": np.array(selection["checkpoint_sha256"]),
        "model_sha256": np.array(selection["checkpoint_sha256"]),
        "data_hashes_json": np.array(json.dumps(bundle["origin"]["manifest"]["split_proof"]["data_hashes"], sort_keys=True))}
    atomic_npz(root / (split+"_scores.npz"), pool=data["candidates"], scores=scores,
        scoring_config_json=np.array(json.dumps(cfg, sort_keys=True)), **common)
    inc = bundle["incumbents"][split]; fused = fused_scores(inc, data["candidates"], scores, selection["new_rrf_weight"])
    atomic_npz(root / ("fused_"+split+"_scores.npz"), pool=inc["pool"], scores=fused,
        scoring_config_json=np.array(json.dumps({**cfg, "kind": "ce_bge_large_incumbent100_rrf_fused"}, sort_keys=True)), **common)
    atomic_json(root / (split+"_export.json"), {"source": record(root / (split+"_scores.npz")),
        "fused": record(root / ("fused_"+split+"_scores.npz")), "scoring_config": cfg, "test_labels_used": False})

def finish(b, root, identity, bundle, clock):
    selection = read(root / "selection.json"); validate_selection(b, root, selection, identity, bundle)
    proofs = {}
    if selection["accepted"]:
        configs = []
        for split in ("dev", "test"):
            receipt = read(root / (split+"_export.json"))
            verify(root / (split+"_scores.npz"), receipt["source"])
            verify(root / ("fused_"+split+"_scores.npz"), receipt["fused"])
            require(receipt["test_labels_used"] is False); configs.append(receipt["scoring_config"])
            proofs[split] = record(root / (split+"_export.json"))
        require(configs[0] == configs[1])
    path = root / "completion.json"
    stable = {"identity": identity, "selection_sha256": sha(root / "selection.json"), "accepted": selection["accepted"], "export_receipts": proofs}
    if path.exists():
        old = read(path); require(all(old[k] == v for k, v in stable.items()))
    else: atomic_json(path, {**stable, "elapsed": clock.elapsed()})
    emit(experiment_complete=1, accepted=int(selection["accepted"]), selected_epoch=selection["selected_epoch"])

def train(args):
    global STAGE
    verify_plan(); require(0 < args.max_seconds <= 43200 and os.environ.get("WORLD_SIZE") == "2", 2)
    b = companion(args.base_code); b.dependency_pins(); clock = b.Clock(args.max_seconds)
    require(torch.cuda.is_available() and torch.cuda.device_count() == 2, 5)
    rank, local = int(os.environ.get("RANK", "-1")), int(os.environ.get("LOCAL_RANK", "-1"))
    require(rank == local and rank in (0, 1) and all("T4" in torch.cuda.get_device_name(i) for i in range(2)), 5)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"; torch.cuda.set_device(local); device = torch.device("cuda", local)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False; torch.set_num_threads(4)
    torch.distributed.init_process_group("nccl"); STAGE = 1
    root = args.run_dir.resolve()
    for source in (args.base_prepared_dir, args.input_dir, args.model_dir):
        source = source.resolve(); require(root != source and not root.is_relative_to(source) and not source.is_relative_to(root), 2)
    bundle = load_bundle(args, b); assets_check(args.model_dir, bundle["large_metadata"])
    identity = {"version": 1, "code_sha256": sha(Path(__file__)), "plan_sha256": PLAN_SHA, "model": MODEL, "revision": REVISION,
        "weights_sha256": WEIGHTS_SHA, "runtime": RUNTIME, "sidecar_sha256": args.sidecar_sha,
        "base_prepared_sha256": ORIGIN_SHA, "base_prepared_fingerprint": ORIGIN_FP, "base_source_sha256": BASE_SHA,
        "base_plan_sha256": BASE_PLAN_SHA, "large_metadata_sha256": bundle["manifest"]["large_metadata_sha256"],
        "torch": torch.__version__, "cuda": torch.version.cuda, "numpy": np.__version__, "pins": PINS,
        "max_seconds": args.max_seconds, "selector": SELECTOR}
    if rank == 0:
        root.mkdir(parents=True, exist_ok=True)
        if (root / "identity.json").exists(): require(read(root / "identity.json") == identity)
        else: require(not any(root.iterdir()), 4); atomic_json(root / "identity.json", identity)
        previous = read(root / "runtime_budget.json") if (root / "runtime_budget.json").exists() else None
        if previous: require(previous["identity_fingerprint"] == signature(identity))
        prior = previous["elapsed"] if previous else 0.
    else: prior = None
    clock.prior = b.broadcast(prior); b.save_clock(root, clock, identity)
    completed = False; model = opt = schedule = scaler = state = None
    try:
        STAGE = 2; profile = benchmark(b, root, args.model_dir, bundle, device, identity, clock)
        b.budget_check(clock, device); b.seed_all(42+rank); model = model_for(args.model_dir, bundle, device)
        require(b.compare_pristine(model, device) == profile["pristine_parameter_hash"])
        opt, schedule, scaler = optimizer_for(model, device); require(not opt.state); b.seed_all(42+rank)
        state = {"cursor": 0, "phase": "eval0", "history": [], "best": None, "attempted": 0, "applied": 0, "skipped": 0,
            "consecutive_skips": 0, "order": np.random.default_rng(42).permutation(16000)}
        resume = b.broadcast((root / "last.pt").is_file() if rank == 0 else None)
        if resume:
            state = restore_serial(b, root / "last.pt", model, opt, schedule, scaler, identity)
            require(state["benchmark_sha256"] == sha(root / "benchmark.json"))
        else: state["benchmark_sha256"] = sha(root / "benchmark.json")
        require(np.array_equal(state["order"], np.random.default_rng(42).permutation(16000)))
        b.validate_training_state(state, schedule)
        resource_gate(resources(b, device, root), profile["checkpoint_file"]["size"])
        phase = state["phase"]; evals = {"eval0": 2, "train": 1, "eval1": 1, "export": 0, "done": 0}[phase]
        pairs = evals*2000*100+(0 if phase == "done" else 19858*100)
        estimate = budget_estimate(profile, args.max_seconds-b.maximum(clock.elapsed(), device), 250-state["cursor"], pairs,
            checkpoints=0 if phase == "done" else max(1, 16-state["cursor"]//25))
        if rank == 0:
            atomic_json(root / "budget_estimate.json", estimate)
            atomic_json(root / "reset_receipt.json", {"identity_fingerprint": signature(identity), "benchmark_discarded": True,
                "pristine_parameter_hash": profile["pristine_parameter_hash"], "fresh_optimizer_before_resume": True,
                "resume_restored": resume, "inference_microbatch": 32})
        if not estimate["accepted"]:
            if rank == 0: emit(budget_rejected=1, estimated_seconds=estimate["estimated_seconds"], remaining_seconds=estimate["remaining_seconds"])
            completed = True; return
        STAGE = 3
        while state["phase"] != "done":
            b.budget_check(clock, device)
            if state["phase"] in ("eval0", "eval1"):
                epoch = 0 if state["phase"] == "eval0" else 1
                key = {"identity_fingerprint": signature(identity), "epoch": epoch, "parameters": b.compare_pristine(model, device), "micro": 32}
                scores = score_pairs(b, model, bundle["splits"]["dev"], bundle["docs"], bundle["splits"]["dev"]["candidates"],
                    device, clock, root / "eval" / str(epoch), key)
                if rank == 0:
                    trials = [{"epoch": epoch, "new_rrf_weight": w, **phase_metrics(b, bundle, scores, w)} for w in GRID]
                    require(trials[0]["fused_r10"] == BASELINE); state["history"].extend(trials)
                    best = max(trials, key=lambda x: x["fused_r10"])
                    if state["best"] is None or best["fused_r10"] > state["best"]["fused_r10"]:
                        atomic_torch(root / "best_model.pt", b.base_model(model).state_dict()); atomic_npz(root / "best_dev.npz", scores=scores)
                        state.update(best=best, checkpoint_sha256=sha(root / "best_model.pt"), best_dev_sha256=sha(root / "best_dev.npz"))
                    state["phase"] = "train" if epoch == 0 else "export"
                    for trial in trials: emit(**trial)
                state = b.broadcast(state); state = save_state(b, root, model, opt, schedule, scaler, state, identity, clock)
            elif state["phase"] == "train":
                while state["cursor"] < 250:
                    b.budget_check(clock, device); before = b.rng_state(); idx = state["order"][state["cursor"]*64:(state["cursor"]+1)*64]
                    try: out = train_update(b, model, opt, schedule, scaler, bundle["splits"]["fit"], bundle["docs"], idx, device, rank)
                    except b.BudgetStop:
                        b.restore_rng(before); opt.zero_grad(set_to_none=False); raise
                    b.advance_attempt(state, out["applied"]); require(state["consecutive_skips"] < 8, 8)
                    b.save_clock(root, clock, identity)
                    if rank == 0: emit(attempted=state["attempted"], applied=state["applied"], skipped=state["skipped"],
                        loss=out["loss"], gradient_norm=out["gradient_norm"], gradient_nonfinite=out["gradient_nonfinite"])
                    if state["cursor"] % 25 == 0: state = save_state(b, root, model, opt, schedule, scaler, state, identity, clock)
                state["phase"] = "eval1"; state = save_state(b, root, model, opt, schedule, scaler, state, identity, clock)
            else:
                if rank == 0:
                    selection = selection_for(b, state, identity, bundle); atomic_json(root / "selection.json", selection)
                    validate_selection(b, root, selection, identity, bundle)
                else: selection = None
                selection = b.broadcast(selection)
                if selection["accepted"]:
                    require(sha(root / "best_model.pt") == selection["checkpoint_sha256"])
                    # mmap limits host loading peaks; copy into existing model, then release mapping.
                    values = torch.load(root / "best_model.pt", map_location="cpu", weights_only=True, mmap=True)
                    b.base_model(model).load_state_dict(values, strict=True); del values; gc.collect()
                    if rank == 0:
                        with np.load(root / "best_dev.npz", allow_pickle=False) as z: scores = z["scores"]
                        export_scores(b, root, "dev", bundle, scores, selection, identity)
                    scores = score_pairs(b, model, bundle["splits"]["test"], bundle["docs"], bundle["splits"]["test"]["candidates"],
                        device, clock, root / "test", {"identity": signature(identity), "checkpoint": selection["checkpoint_sha256"], "micro": 32})
                    if rank == 0: export_scores(b, root, "test", bundle, scores, selection, identity)
                state["phase"] = "done"; state = save_state(b, root, model, opt, schedule, scaler, state, identity, clock)
        if rank == 0: finish(b, root, identity, bundle, clock)
        completed = True
    except b.BudgetStop:
        if model is not None and opt is not None and state is not None:
            state = save_state(b, root, model, opt, schedule, scaler, state, identity, clock)
        if rank == 0:
            atomic_json(root / "budget_stop.json", {"elapsed": clock.elapsed(), "stage": STAGE}); emit(budget_exhausted=1, stage=STAGE)
        completed = True
    finally:
        b.save_clock(root, clock, identity)
        if completed and b.distributed(): torch.distributed.destroy_process_group()
def self_test():
    """Synthetic-only; the original Base verifier is exercised without any patch."""
    b = companion(); verify_plan(); torch.set_num_threads(4); checks = 0
    def fails(fn):
        try: fn()
        except Exception as error:
            require(type(error).__name__ == "Error" and getattr(error, "code", None) in (2, 3, 4, 5, 6, 7, 8)); return
        require(False)
    require(EVAL_MICRO == RUNTIME["eval_pairs_per_gpu_micro"] == 32 and TOPK == 100); checks += 1
    config = {"architectures": ["XLMRobertaForSequenceClassification"], "model_type": "xlm-roberta", "hidden_size": 1024,
        "num_hidden_layers": 24, "intermediate_size": 4096, "num_attention_heads": 16, "vocab_size": 250002,
        "max_position_embeddings": 514, "type_vocab_size": 1, "num_labels": 1, "bos_token_id": 0, "eos_token_id": 2, "pad_token_id": 1}
    check_config(config); fails(lambda: check_config({**config, "hidden_size": 768, "num_hidden_layers": 12})); checks += 1
    meta = {"version": 1, "model": MODEL, "revision": REVISION,
        "files": {**ASSETS, "model.safetensors": {"size": WEIGHTS_SIZE, "sha256": WEIGHTS_SHA}}}
    metadata_check(meta); fails(lambda: metadata_check({**meta, "model": b.MODEL})); checks += 1
    # Native pretrained scalar-head preservation and nonreentrant SDPA/dropout gradients.
    from transformers import XLMRobertaConfig, XLMRobertaForSequenceClassification
    with tempfile.TemporaryDirectory(prefix="bge_large_synthetic_") as temp:
        root = Path(temp); tiny_dir = root / "tiny_model"; tiny_dir.mkdir(); cpu = torch.device("cpu")
        b.seed_all(42)
        cfg = XLMRobertaConfig(vocab_size=64, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
            intermediate_size=24, num_labels=1, max_position_embeddings=32, pad_token_id=1,
            hidden_dropout_prob=.2, attention_probs_dropout_prob=.2)
        pristine = XLMRobertaForSequenceClassification(cfg)
        with torch.no_grad(): pristine.classifier.out_proj.bias.fill_(.123)
        pristine.save_pretrained(tiny_dir)
        loaded = strict_model(tiny_dir, cpu)
        require(b.parameter_hash(pristine) == b.parameter_hash(loaded) and all(p.requires_grad for p in loaded.parameters())); checks += 1
        inputs = {"input_ids": torch.randint(4, 64, (8, 12)), "attention_mask": torch.ones(8, 12, dtype=torch.long)}
        pristine.train(); loaded.train(); start = b.rng_state()
        loss1 = b.grouped_loss(pristine(**inputs).logits.squeeze(-1)); loss1.backward(); after = b.rng_state(); b.restore_rng(start)
        loss2 = b.grouped_loss(loaded(**inputs).logits.squeeze(-1)); loss2.backward()
        grad_diff = max(float((x.grad-y.grad).abs().max()) for x, y in zip(pristine.parameters(), loaded.parameters()))
        require(grad_diff < 3e-5 and torch.equal(after["cpu"], b.rng_state()["cpu"])); checks += 1
        del pristine, loaded, loss1, loss2; gc.collect()  # release any synthetic safetensors mappings on Windows
        # A grad view remains the same storage when zeroing False; no detach_ or None.
        linear = nn.Linear(3, 1); opt, sch, sc = optimizer_for(linear, cpu)
        store = torch.ones(linear.weight.numel()); linear.weight.grad = store.view_as(linear.weight)
        ptr = linear.weight.grad.data_ptr(); opt.zero_grad(set_to_none=False)
        require(linear.weight.grad.data_ptr() == ptr and not bool(store.any()) and opt.defaults["foreach"] is False
            and opt.defaults["fused"] is False); checks += 1
        # Grouped accumulation has exactly the arithmetic of global B64 and two ranks.
        class Tiny(nn.Module):
            def __init__(self, dropout=.0):
                super().__init__(); self.embed = nn.Embedding(64, 6); self.drop = nn.Dropout(dropout); self.head = nn.Linear(6, 1)
            def forward(self, input_ids, attention_mask):
                h = self.drop(self.embed(input_ids)); h = (h*attention_mask[..., None]).sum(1)/attention_mask.sum(1, keepdim=True)
                return types.SimpleNamespace(logits=self.head(h))
        docs = {"ids": np.full((32, 160), 1, np.int32), "len": np.ones(32, np.int32)}; docs["ids"][:, 0] = np.arange(4, 36)
        fit = {"q_ids": np.full((128, 344), 1, np.int32), "q_len": np.full(128, 9, np.int32),
            "q_boundaries": np.tile(np.array([1, 3, 5, 7, 9], np.int32), (128, 1)),
            "labels": np.arange(128, dtype=np.int32)%8,
            "negatives": np.tile(np.arange(16, 23, dtype=np.int32), (128, 1))}
        fit["q_ids"][:, :9] = np.array([4, 2, 5, 2, 6, 2, 7, 2, 8], np.int32)
        group = Tiny(); original = copy.deepcopy(group); rank0, rank1 = copy.deepcopy(group), copy.deepcopy(group)
        qi = np.repeat(np.arange(64), 8); di = np.c_[fit["labels"][:64], fit["negatives"][:64]].reshape(-1)
        reference = b.pair_inputs(fit, docs, qi, di, cpu)
        b.grouped_loss(original(**reference).logits.squeeze(-1)).backward()
        captured = []
        for rank, model in enumerate((rank0, rank1)):
            o, s, c = optimizer_for(model, cpu)
            # lr0 retains the generated gradients while exercising actual update/scaler.
            for pg in o.param_groups: pg["lr"] = 0.
            train_update(b, model, o, s, c, fit, docs, np.arange(64), cpu, rank)
            captured.append([x.grad.clone() for x in model.parameters()])
        require(all(torch.allclose(p.grad, (x+y)/2, atol=3e-6, rtol=1e-4) for p, x, y in zip(original.parameters(), *captured))); checks += 1
        # Fixed32 inference, full512 pairing, cache/order binding, no adaptive fallback.
        class Counting(Tiny):
            def __init__(self): super().__init__(); self.sizes = []
            def forward(self, **kw):
                self.sizes.append((len(kw["input_ids"]), kw["input_ids"].shape[1])); return super().forward(**kw)
        counter = Counting(); queries = {k: fit[k][:2] for k in ("q_ids", "q_len", "q_boundaries")}
        # Scoring accepts generic profiling width; actual dev/test candidates are100.
        matrix = np.tile(np.arange(32), (2, 1)); scored = score_pairs(b, counter, queries, docs, matrix, cpu)
        require(scored.shape == (2, 32) and counter.sizes == [(32, 512), (32, 512)]); checks += 1
        cache = root / "score_cache"; score_pairs(b, counter, queries, docs, matrix, cpu, root=cache, key={"synthetic": 1})
        fails(lambda: score_pairs(b, counter, queries, docs, matrix[:, ::-1], cpu, root=cache, key={"synthetic": 1})); checks += 1
        # Exact resumed model/Adam/scheduler/numpy+dropout RNG after synthetic mid-epoch.
        a, z = Tiny(.2), Tiny(.2); z.load_state_dict(a.state_dict()); o1, s1, c1 = optimizer_for(a, cpu); o2, s2, c2 = optimizer_for(z, cpu)
        state1 = {"cursor": 0, "order": np.arange(128)}; state2 = copy.deepcopy(state1); identity = {"runtime": RUNTIME, "synthetic": True}
        clock = b.Clock(1000); initial = b.rng_state()
        def step(model, o, s, c, state):
            # numpy state is deliberately consumed, just as a future sampler would be.
            np.random.randint(0, 100)
            train_update(b, model, o, s, c, fit, docs, state["order"][state["cursor"]:state["cursor"]+64], cpu, 0, 1); state["cursor"] += 64
        step(a, o1, s1, c1, state1); step(a, o1, s1, c1, state1); expected = b.parameter_hash(a); expected_rng = b.rng_state()
        b.restore_rng(initial); step(z, o2, s2, c2, state2)
        state2 = save_state(b, root, z, o2, s2, c2, state2, identity, clock)
        resumed = Tiny(.2); o3, s3, c3 = optimizer_for(resumed, cpu)
        restored = restore_serial(b, root / "last.pt", resumed, o3, s3, c3, identity); require(restored["cursor"] == 64)
        step(resumed, o3, s3, c3, restored)
        require(b.parameter_hash(resumed) == expected and torch.equal(expected_rng["cpu"], b.rng_state()["cpu"])
            and np.array_equal(expected_rng["numpy"][1], b.rng_state()["numpy"][1])); checks += 1
        fails(lambda: restore_serial(b, root / "last.pt", resumed, o3, s3, c3, {**identity, "runtime": {**RUNTIME, "eval_pairs_per_gpu_micro": 8}})); checks += 1
        # Full-shape synthetic immutable Base prepared pack: exact original verifier,
        # no monkeypatch, raw data paths nonexistent. This is ~200MB numeric fixtures.
        prepared = root / "base_pack"; prepared.mkdir()
        counts = b.COUNTS; order = {s: np.array(["synthetic_"+s+"_"+str(i) for i in range(n)]) for s, n in counts.items()}
        documents = {"ids": np.full((counts["products"], 160), 1, np.int32), "len": np.ones(counts["products"], np.int32)}
        documents["ids"][:, 0] = np.arange(counts["products"])+10
        b.atomic_npz(prepared / "documents.npz", **documents); groups = b.content_groups(documents); del documents
        labels = {"fit": np.arange(counts["fit"], dtype=np.int32), "dev": np.arange(counts["dev"], dtype=np.int32)+16000}
        b.atomic_npz(prepared / "order.npz", **{s+"_ids": v for s, v in order.items()})
        for split in ("fit", "dev", "test"):
            n = counts[split]; value = {"q_ids": np.full((n, 344), 1, np.int32), "q_len": np.full(n, 9, np.int32),
                "q_boundaries": np.tile(np.array([1, 3, 5, 7, 9], np.int32), (n, 1)), "query_ids": order[split]}
            value["q_ids"][:, :9] = [4, 2, 5, 2, 6, 2, 7, 2, 8]
            pool = np.tile(np.arange(600, dtype=np.int32), (n, 1))
            if split == "dev":
                # EXACT .7395 required by unmodified Base verifier, all fabricated.
                pool[:1479, 0] = labels[split][:1479]; pool[1479:, 99] = labels[split][1479:]
            value["candidates"] = pool[:, :50].copy()
            if split != "test": value["labels"] = labels[split]
            if split == "fit":
                value["top32"] = value["candidates"][:, :32].copy(); value["negatives"] = b.sample_negatives(value["candidates"], labels[split], groups)
            else:
                scores = np.broadcast_to(np.arange(600, 0, -1, dtype=np.float32), pool.shape).copy()
                b.atomic_npz(prepared / ("incumbent_"+split+".npz"), pool=pool, scores=scores, query_ids=order[split])
            b.atomic_npz(prepared / (split+".npz"), **value); del value, pool
        base_meta = {"version": 1, "model": b.MODEL, "revision": b.REVISION,
            "files": {**b.ASSET_PINS, "model.safetensors": {"size": b.WEIGHTS_SIZE, "sha256": b.WEIGHTS_SHA}}}
        b.atomic_json(prepared / "model_metadata.json", base_meta)
        compatibility = {"version": 1, "kind": "fresh_bge_xlmr_packing_v1", "model": b.MODEL, "revision": b.REVISION,
            "model_metadata_sha256": sha(prepared / "model_metadata.json"), "assets": {n: base_meta["files"][n] for n in ("config.json", *b.TOKENIZER_FILES)},
            "packing": b.PACKING, "special_ids": b.SPECIAL, "native_pair_template": b.NATIVE_PAIR_TEMPLATE,
            "reuse_bert_arrays": False, "reuse_e5_arrays": False, "code_sha256": BASE_SHA, "plan_sha256": BASE_PLAN_SHA, "pins": PINS}
        b.atomic_json(prepared / "compatibility.json", compatibility)
        incumbent = {"engine_sha256": b.PARALLEL_SHA, "allowed_rrf_weights": list(GRID), "audit_used": False, "test_tuning": False,
            "recipe_sha256": b.INCUMBENT_RECIPE_SHA, "dev_receipt_sha256": b.INCUMBENT_RECEIPT_SHA,
            "recipe_fingerprint": b.INCUMBENT_FINGERPRINT, "dev_r10": BASELINE, "fixed_weights": {"dual": 2., "query_full": 0.}}
        b.atomic_json(prepared / "incumbent.json", incumbent)
        proof = {"input_manifest_sha256": b.INPUT_MANIFEST_SHA, "input_fingerprint": b.INPUT_FINGERPRINT, "seed": 42,
            "split_hash": signature("synthetic-split"), "order_sha256": {s: signature(v.astype(str).tolist()) for s, v in order.items()},
            "labels_sha256": {s: b.array_sha(v) for s, v in labels.items()}, "data_hashes": {"synthetic.json": signature("no data")}}
        files = {p.name: record(p) for p in prepared.iterdir()}
        body = {"version": 1, "kind": "ce_bge_prepared_v1", "code_sha256": BASE_SHA, "plan_sha256": BASE_PLAN_SHA,
            "request_sha256": signature("Z:/unavailable/request.json"), "rank_pack_manifest_sha256": signature("Z:/unavailable/rankpack.json"),
            "split_proof": proof, "selector_sha256": signature(b.SELECTOR), "packing": b.PACKING, "counts": counts,
            "model_metadata_sha256": sha(prepared / "model_metadata.json"), "tokenizer_proof_sha256": sha(prepared / "compatibility.json"),
            "incumbent_sha256": sha(prepared / "incumbent.json"), "files": files, "rank_pack_source_hashes": {}, "parent_models": {},
            "fresh_bge_arrays": True, "audit_used": False, "test_labels": False, "heldout_labels_used_for_negatives": False, "pins": PINS}
        b.atomic_json(prepared / "prepared.json", {**body, "fingerprint": signature(body)})
        prepared_sha = sha(prepared / "prepared.json"); before = {p.name: sha(p) for p in prepared.iterdir()}
        origin = b.load_prepared(prepared, prepared_sha); require(origin["metadata"]["model"] == b.MODEL); checks += 1
        metadata_path = root / "large_metadata.json"; atomic_json(metadata_path, meta)
        sidecar = create_sidecar(b, origin, prepared_sha, origin["manifest"]["fingerprint"], metadata_path, sha(metadata_path), root / "sidecar")
        sidecar_sha = sha(sidecar / "large_prepared.json")
        bundle = bundle_from(b, origin, sidecar, sidecar_sha, prepared_sha, origin["manifest"]["fingerprint"])
        require(bundle["large_metadata"]["model"] == MODEL and bundle["origin"]["metadata"]["model"] == b.MODEL
            and bundle["splits"]["fit"] is origin["splits"]["fit"]
            and np.array_equal(bundle["splits"]["dev"]["candidates"], select100(origin["incumbents"]["dev"]))); checks += 1
        require(before == {p.name: sha(p) for p in prepared.iterdir()}); checks += 1
        # Stable ties, not gold-driven; masked entries never selected.
        inc = {"pool": np.tile(np.arange(600), (1, 1)), "scores": np.ones((1, 600), np.float32)}
        require(np.array_equal(select100(inc), np.arange(100)[None, :])); checks += 1
        bad_meta = {**meta, "files": {**meta["files"], "config.json": b.ASSET_PINS["config.json"]}}
        fails(lambda: metadata_check(bad_meta)); checks += 1
        original = (sidecar / "large_prepared.json").read_bytes(); altered = read(sidecar / "large_prepared.json")
        altered.pop("fingerprint"); altered["shared_tokenizer"]["origin_compatibility_sha256"] = signature("wrong")
        altered["fingerprint"] = signature(altered); atomic_json(sidecar / "large_prepared.json", altered)
        fails(lambda: bundle_from(b, origin, sidecar, sha(sidecar / "large_prepared.json"), prepared_sha, origin["manifest"]["fingerprint"])); checks += 1
        (sidecar / "large_prepared.json").write_bytes(original)
        # Relocate exact companion/plan plus prepared and sidecar; original paths vanish.
        moved = root / "portable"; moved.mkdir(); shutil.copyfile(Path(b.__file__), moved / "gpu_ce_bge_rank.py")
        shutil.copyfile(Path(b.__file__).parent / "GPU_CE_BGE_PLAN.json", moved / "GPU_CE_BGE_PLAN.json")
        del bundle, origin; gc.collect(); prepared.rename(moved / "prepared"); sidecar.rename(moved / "sidecar"); metadata_path.unlink()
        b2 = companion(moved / "gpu_ce_bge_rank.py"); origin = b2.load_prepared(moved / "prepared", prepared_sha)
        bundle = bundle_from(b2, origin, moved / "sidecar", sidecar_sha, prepared_sha, origin["manifest"]["fingerprint"])
        require(not prepared.exists() and not metadata_path.exists() and bundle["splits"]["test"]["candidates"].shape == (19858, 100)); checks += 1
        # Eight-trial selection and standard split-independent exports, no actual quality.
        trials = [{"epoch": e, "new_rrf_weight": w, "ce_r1": .2, "ce_r10": .5,
            "fused_r10": BASELINE if w == 0 else .8} for e in (0, 1) for w in GRID]
        best, accepted = b.choose_trial(trials, BASELINE); require(accepted and best == trials[1]); checks += 1
        require(b.choose_trial([{**t, "fused_r10": BASELINE} for t in trials], BASELINE)[0]["new_rrf_weight"] == 0); checks += 1
        fails(lambda: b.choose_trial(trials[::-1], BASELINE)); checks += 1
        output = root / "export"; output.mkdir(); (output / "best_model.pt").write_bytes(b"synthetic-not-model")
        atomic_npz(output / "best_dev.npz", scores=np.zeros((2000, 100), np.float32))
        state = {"cursor": 250, "attempted": 250, "applied": 249, "skipped": 1, "history": trials, "best": best,
            "checkpoint_sha256": sha(output / "best_model.pt"), "best_dev_sha256": sha(output / "best_dev.npz")}
        atomic_json(output / "benchmark.json", {"synthetic": True}); state["benchmark_sha256"] = sha(output / "benchmark.json")
        identity = {"runtime": RUNTIME, "synthetic": True}
        selection = selection_for(b, state, identity, bundle); atomic_json(output / "selection.json", selection)
        for split in ("dev", "test"):
            export_scores(b, output, split, bundle, np.zeros(bundle["splits"][split]["candidates"].shape, np.float32), selection, identity)
        with np.load(output / "dev_scores.npz", allow_pickle=False) as d, np.load(output / "test_scores.npz", allow_pickle=False) as t:
            cfg = json.loads(str(d["scoring_config_json"]))
            require(str(d["scoring_config_json"]) == str(t["scoring_config_json"])
                and cfg["runtime"]["eval_pairs_per_gpu_micro"] == 32 and cfg["model"] == MODEL
                and cfg["base_prepared_sha256"] == prepared_sha); checks += 1
        zero_scores = np.zeros(bundle["splits"]["dev"]["candidates"].shape, np.float32)
        require(np.array_equal(fused_scores(bundle["incumbents"]["dev"], bundle["splits"]["dev"]["candidates"], zero_scores, 0.), bundle["incumbents"]["dev"]["scores"])); checks += 1
        with contextlib.redirect_stdout(io.StringIO()):
            finish(b, output, identity, bundle, b.Clock(1000)); first = sha(output / "completion.json")
            finish(b, output, identity, bundle, b.Clock(1000))
        require(sha(output / "completion.json") == first); checks += 1
    # Pure resource/budget gates; no actual device/host reads in this CPU test.
    stats = {"gpu_free": 2**30, "gpu_total": 16*2**30, "gpu_peak_reserved": 10*2**30, "gpu_peak_allocated": 9*2**30,
        "host_available": 4*2**30, "host_peak_rss": 2**30, "disk_free": 100*2**30}
    resource_gate([stats, stats], 100); checks += 1
    for field, value in (("gpu_free", 0), ("gpu_peak_reserved", 16*2**30), ("host_available", 0), ("disk_free", 0)):
        fails(lambda: resource_gate([{**stats, field: value}, stats], 100)); checks += 1
    profile = {"training_seconds": [2., 1., 1.], "inference_pairs_per_second": [200., 201., 202.],
        "checkpoint_write_seconds": 2., "checkpoint_restore_seconds": 1.}
    estimate = budget_estimate(profile, 43200.)
    require(estimate["accepted"] and estimate["inference_pairs"] == 2385800 and estimate["inference_pairs_per_gpu_microbatch"] == 32
        and not budget_estimate(profile, estimate["estimated_seconds"]-1)["accepted"]); checks += 1
    require(budget_estimate(profile, 1., attempts=0, inference_pairs=0, checkpoints=0)["estimated_seconds"] == 0.); checks += 1
    pid = {"synthetic": True}
    proof = {**profile, "identity_fingerprint": signature(pid), "attempted": 3, "applied": 2, "skipped": 1,
        "inference_microbatch": 32, "padding": 512, "post_adam_inference": True,
        "full_checkpoint_restore_passed": True, "quality_metrics_computed": False, "profile_checkpoint_removed": True,
        "pristine_parameter_hash": signature("synthetic-parameters"), "checkpoint_file": {"size": 100, "sha256": signature("synthetic-checkpoint")},
        "resource_checks": [[stats, stats] for _ in range(8)]}
    validate_profile(proof, pid); checks += 1
    for field, value in (("inference_microbatch", 8), ("applied", 0), ("full_checkpoint_restore_passed", False), ("post_adam_inference", False)):
        fails(lambda: validate_profile({**proof, field: value}, pid)); checks += 1
    emit(self_test_passed=1, checks=checks, max_gradient_difference=grad_diff, provided_data_used=0, network_used=0)
def main(argv=None):
    global STAGE
    class NumericParser(argparse.ArgumentParser):
        def error(self, message): raise Error(2)
    try:
        parser = NumericParser(description=__doc__); subs = parser.add_subparsers(dest="command", required=True, parser_class=NumericParser)
        subs.add_parser("self-test")
        prep = subs.add_parser("prepare"); prep.add_argument("--base-prepared-dir", type=Path, required=True)
        prep.add_argument("--large-metadata", type=Path, required=True); prep.add_argument("--large-metadata-sha", required=True)
        prep.add_argument("--output", type=Path, required=True); prep.add_argument("--base-code", type=Path)
        p = subs.add_parser("train"); p.add_argument("--base-prepared-dir", type=Path, required=True)
        p.add_argument("--input-dir", type=Path, required=True); p.add_argument("--sidecar-sha", required=True)
        p.add_argument("--model-dir", type=Path, required=True); p.add_argument("--run-dir", type=Path, required=True)
        p.add_argument("--base-code", type=Path); p.add_argument("--max-seconds", type=float, default=43200.)
        args = parser.parse_args(argv)
        if args.command == "self-test": os.environ["CUDA_VISIBLE_DEVICES"] = ""; self_test()
        elif args.command == "prepare": STAGE = 1; prepare(args)
        else: train(args)
        return 0
    except KeyboardInterrupt: emit(interrupted=1, stage=STAGE); return 130
    except Exception as error:
        code = getattr(error, "code", 1)
        if "args" in locals() and args.command == "train" and STAGE:
            try: atomic_json(args.run_dir / ("error_rank"+os.environ.get("RANK", "0")+".json"), {"error_code": code,
                "stage": STAGE, "type": type(error).__name__, "frames": [{"source": Path(x.filename).name, "line": x.lineno} for x in traceback.extract_tb(error.__traceback__)]})
            except Exception: pass
        emit(error_code=code, stage=STAGE); return code
if __name__ == "__main__": sys.exit(main())
