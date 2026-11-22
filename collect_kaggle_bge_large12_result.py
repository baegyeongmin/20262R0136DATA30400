"""Read-only exact-version 12-hour Large BGE collection. Numeric stdout; no inference.

collect/check-binding require --launch-binding, --base-prepared-json and
--large-prepared-json (JSON metadata only). collect also requires --output-dir;
--include-best optionally downloads selected best_model.pt, NEVER last.pt.
self-test uses fabricated files and the actual frozen producer writers only.

Binding schema is BINDING_KEYS below. source_sha256 and raw_payload_sha256
both map the FOUR original filenames to their raw uncompressed SHA256s.
Wrapper bytes must exactly match approved packager.wrapper_bytes(..., True).
No latest-version discovery, allocation, launch, mutation or submission API.
"""
from __future__ import annotations
import argparse
import ast
import base64
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
import types
import zipfile
import zlib

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
HELPER_SHA = "f98cfc8c7da64f1b39693337d007f6ce173fab81e493a5718c18d09222853e3e"
PACKAGER_SHA = "c72a99445510eefec6860534bfccfe8409b2d1c2c94cba61d331162aaa3b1f69"
SOURCES = {
    "gpu_ce_bge_large_12h.py": "6fa8aa5879a98213f6003f10149034a880fdfde305ba5e9351399f86d930d50f",
    "GPU_CE_BGE_LARGE_12H_PLAN.json": "e6a23ba449b1430f090e0f34489853e83726777b34e0da6a28f52219b661474d",
    "gpu_ce_bge_rank.py": "a0a98747a534ea01fd71d6469d7a4acf82da2320c8e32bffb43a895989e1c886",
    "GPU_CE_BGE_PLAN.json": "409cbbd3039941dfdd038bfa94faf3b9060294bfa8ffe959830d7163a8ecb50b"}
KERNEL = "pure30101/data304-bge-large12-rerank-20261123"
RUN = "bge_large_run"
BOOT = "bge_large_bootstrap_receipt.json"
RETENTION = "bge_large_retention_receipt.json"
META = ("completion.json", "selection.json", "identity.json", "progress.json", "benchmark.json",
        "budget_estimate.json", "reset_receipt.json", "runtime_budget.json")
EXPORTS = ("dev_export.json", "test_export.json")
SCORES = ("dev_scores.npz", "test_scores.npz", "fused_dev_scores.npz", "fused_test_scores.npz")
NPZ_KEYS = {"pool", "scores", "query_ids", "model_sha256", "checkpoint_sha256", "data_hashes_json", "scoring_config_json"}
BINDING_KEYS = {"version", "kind", "signed_by", "pm_config_approved", "kernel", "kernel_version",
    "child_source_sha256", "plan_sha256", "child_seconds", "outer_seconds",
    "source_sha256", "raw_payload_sha256", "wrapper_path", "wrapper_sha256", "packager_sha256",
    "kernel_metadata_sha256", "base_prepared_sha256", "base_prepared_fingerprint", "sidecar_sha256",
    "sidecar_fingerprint", "declaration_sha256", "remove_completed_last", "created_unix"}

def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""): h.update(block)
    return h.hexdigest()

def load_pinned(name, expected):
    path = ROOT / name
    if not path.is_file() or path.is_symlink() or digest(path) != expected: raise RuntimeError(7)
    spec = importlib.util.spec_from_file_location("large_collector_" + path.stem, path)
    module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    if digest(path) != expected: raise RuntimeError(7)
    return module

try:
    base = load_pinned("collect_kaggle_e5_result.py", HELPER_SHA)
except Exception:
    print(json.dumps({"error_code": 7})); raise SystemExit(7)
Error, require, read, sha = base.Error, base.require, base.read, base.sha

def approved():
    require(base.valid_sha(PACKAGER_SHA), 7)
    p = load_pinned("prepare_bge_large12_kaggle.py", PACKAGER_SHA)
    require(p.SOURCE_PINS == SOURCES and p.KERNEL_ID == KERNEL and p.CHILD_SECONDS == 42600 and p.OUTER_SECONDS == 43200
        and p.SIDECAR_SHA == "fd38204e7f0c8c067b5f13be7e6a1d1bab618c717895ffe7efa6a99dcfed6bd3"
        and p.SIDECAR_FP == "f7c1867be140b4deb6a362dff2f99ccbff8d98f822b2094bbc297da2e7a42f4c", 7)
    return p
def signature(x): return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()
def finite(x, low=0., high=float("inf")):
    return type(x) in (int, float) and math.isfinite(x) and low <= x <= high
def valid_record(x):
    return type(x) is dict and set(x) == {"size", "sha256"} and type(x["size"]) is int and x["size"] > 0 and base.valid_sha(x["sha256"])

def local_file(value):
    path = Path(value).resolve()
    require(path.is_relative_to(ROOT) and path.is_file() and not Path(value).is_symlink(), 3)
    return path

def binding_check(path, base_json, side_json):
    p = approved(); b = read(local_file(path))
    require(set(b) == BINDING_KEYS and b["version"] == 1 and b["kind"] == "ce_bge_large"
        and b["signed_by"] == "PM" and b["pm_config_approved"] is True and b["kernel"] == KERNEL
        and type(b["kernel_version"]) is int and b["kernel_version"] > 0
        and b["child_source_sha256"] == SOURCES["gpu_ce_bge_large_12h.py"]
        and b["plan_sha256"] == SOURCES["GPU_CE_BGE_LARGE_12H_PLAN.json"]
        and type(b["child_seconds"]) is int and b["child_seconds"] == 42600
        and type(b["outer_seconds"]) is int and b["outer_seconds"] == 43200
        and b["source_sha256"] == b["raw_payload_sha256"] == p.SOURCE_PINS
        and b["packager_sha256"] == PACKAGER_SHA and b["remove_completed_last"] is True
        and b["base_prepared_sha256"] == p.ORIGIN_SHA and b["base_prepared_fingerprint"] == p.ORIGIN_FP
        and b["sidecar_sha256"] == p.SIDECAR_SHA and b["sidecar_fingerprint"] == p.SIDECAR_FP
        and finite(b["created_unix"]) and base.valid_sha(b["declaration_sha256"]), 7)
    declaration = ROOT / "PM_CE_BGE_LARGE_12H_DECLARATION.json"
    require(sha(declaration) == b["declaration_sha256"], 7)
    raw = p.verify_sources({n: ROOT / n for n in p.SOURCE_PINS})
    kernel = (json.dumps(p.kernel_metadata(), sort_keys=True, indent=2) + "\n").encode()
    require(b["kernel_metadata_sha256"] == base.sha_bytes(kernel), 7)
    wrapper_path = local_file(ROOT / b["wrapper_path"])
    wrapper = wrapper_path.read_bytes()
    require(base.sha_bytes(wrapper) == b["wrapper_sha256"]
        and wrapper == p.wrapper_bytes(raw, b["sidecar_sha256"], b["sidecar_fingerprint"], b["declaration_sha256"], b["kernel_metadata_sha256"], True), 7)
    constants = p.literals(wrapper); cfg = json.loads(constants["CONFIG_JSON"])
    require(cfg["REMOVE_COMPLETED_LAST"] is True and set(cfg["ENCODED_SOURCES"]) == set(raw), 7)
    for n in raw:
        require(zlib.decompress(base64.b64decode(cfg["ENCODED_SOURCES"][n], validate=True)) == raw[n], 7)
    origin_path, side_path = local_file(base_json), local_file(side_json)
    require(sha(origin_path) == p.ORIGIN_SHA and sha(side_path) == b["sidecar_sha256"], 7)
    origin, side = read(origin_path), read(side_path)
    for doc, fp in ((origin, p.ORIGIN_FP), (side, b["sidecar_fingerprint"])):
        require(doc["fingerprint"] == fp == signature({k: v for k, v in doc.items() if k != "fingerprint"}), 7)
    require(side["base_prepared_sha256"] == p.ORIGIN_SHA and side["base_prepared_fingerprint"] == p.ORIGIN_FP
        and side["fit_file"] == origin["files"]["fit.npz"] and side["incumbent_sha256"] == origin["incumbent_sha256"]
        and side["large_metadata_sha256"] == side["files"]["large_model_metadata.json"]["sha256"]
        and side["selector"] == p.SELECTOR and side["kind"] == "ce_bge_large_sidecar_v1"
        and side["code_sha256"] == SOURCES["gpu_ce_bge_large_12h.py"]
        and side["plan_sha256"] == SOURCES["GPU_CE_BGE_LARGE_12H_PLAN.json"]
        and side["base_source_sha256"] == SOURCES["gpu_ce_bge_rank.py"]
        and side["base_plan_sha256"] == SOURCES["GPU_CE_BGE_PLAN.json"]
        and side["audit_used"] is False and side["test_labels"] is False, 7)
    return b, p, origin, side, sha(path)

def output_request(request_type, reference, token=None):
    owner, slug, version = reference.split("/")
    require(owner + "/" + slug == KERNEL and version.isdigit() and int(version) > 0, 2)
    request = request_type(); request.user_name = owner; request.kernel_slug = slug
    request.version_label = "v" + version; request.page_size = 20
    if token: request.page_token = token
    return request

class LargeSDK(base.OfficialSDK):
    def list_outputs(self, reference):
        from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
        entries, token, seen = {}, None, set()
        while True:
            with base.silent(), self.api.build_kaggle_client() as client:
                response = client.kernels.kernels_api_client.list_kernel_session_output(
                    output_request(ApiListKernelSessionOutputRequest, reference, token))
            for item in response.files or []:
                name = base.remote_safe(item.file_name); require(name not in entries, 7); entries[name] = item
            token = response.next_page_token
            if not token: break
            require(token not in seen and len(seen) < 1000, 7); seen.add(token)
        return entries

def metadata_complete(paths, b, p, origin, side):
    d = {n: read(paths[n]) for n in (BOOT, *META)}
    boot, c, s, identity = (d[n] for n in (BOOT, "completion.json", "selection.json", "identity.json"))
    profile, budget, progress, reset = (d[n] for n in ("benchmark.json", "budget_estimate.json", "progress.json", "reset_receipt.json"))
    require(c["identity"] == s["identity"] == identity, 7)
    expected = {"version": 1, "code_sha256": p.SOURCE_PINS["gpu_ce_bge_large_12h.py"],
        "plan_sha256": p.SOURCE_PINS["GPU_CE_BGE_LARGE_12H_PLAN.json"], "model": p.MODEL, "revision": p.REVISION,
        "weights_sha256": p.WEIGHTS_SHA, "runtime": p.RUNTIME, "sidecar_sha256": b["sidecar_sha256"],
        "base_prepared_sha256": p.ORIGIN_SHA, "base_prepared_fingerprint": p.ORIGIN_FP,
        "base_source_sha256": p.SOURCE_PINS["gpu_ce_bge_rank.py"], "base_plan_sha256": p.SOURCE_PINS["GPU_CE_BGE_PLAN.json"],
        "large_metadata_sha256": side["large_metadata_sha256"], "pins": p.PINS, "max_seconds": p.CHILD_SECONDS, "selector": p.SELECTOR}
    require(all(identity[k] == v for k, v in expected.items()) and all(type(identity[k]) is str and identity[k] for k in ("torch", "cuda", "numpy")), 7)
    p.validate_profile(profile, identity)
    require(profile["version"] == 1 and profile["profile_fit_pairs"] == 1600, 7)
    require(budget["accepted"] is True and budget["attempts"] == 250 and budget["inference_pairs"] == 2385800
        and budget["inference_pairs_per_gpu_microbatch"] == 32 and budget["reserve_seconds"] == 3600
        and finite(budget["estimated_seconds"]) and finite(budget["remaining_seconds"])
        and budget["estimated_seconds"] <= budget["remaining_seconds"] <= p.CHILD_SECONDS, 7)
    # Recalculate the hard gate from the measured profile, not an untrusted accepted flag.
    cold = profile["training_seconds"][0]; steady = max(profile["training_seconds"][1:])
    require(budget["checkpoint_operations"] == 16
        and budget["checkpoint_seconds_each"] == max(profile["checkpoint_write_seconds"], profile["checkpoint_restore_seconds"]), 7)
    estimate = cold + 249 * steady + 2385800 / min(profile["inference_pairs_per_second"]) + 16 * budget["checkpoint_seconds_each"] + 3600
    require(abs(estimate - budget["estimated_seconds"]) <= 1e-8, 7)
    history = s["history"]
    require(type(history) is list and len(history) == 8
        and [(t["epoch"], t["new_rrf_weight"]) for t in history] == [(e, w) for e in (0, 1) for w in (0, 1, 2, 4)]
        and all(set(t) == {"epoch", "new_rrf_weight", "ce_r1", "ce_r10", "fused_r10"} for t in history)
        and all(finite(t[k], 0, 1) for t in history for k in ("ce_r1", "ce_r10", "fused_r10"))
        and all(t["fused_r10"] == .7395 for t in history if t["new_rrf_weight"] == 0), 7)
    for epoch in (0, 1):
        require(len({(t["ce_r1"], t["ce_r10"]) for t in history if t["epoch"] == epoch}) == 1, 7)
    best = max(history, key=lambda t: t["fused_r10"]); accepted = best["fused_r10"] > .7395
    require(s["best"] == best and s["selected_epoch"] == best["epoch"] and s["new_rrf_weight"] == best["new_rrf_weight"]
        and s["accepted"] is c["accepted"] is accepted and s["baseline_r10"] == .7395
        and s["audit_used"] is False and s["test_tuning"] is False and s["public_tuning"] is False
        and s["selection_biased_dev"] is True and s["attempted"] == s["schedule_max_updates"] == 250
        and type(s["applied"]) is int and 1 <= s["applied"] <= 250 and s["skipped"] == 250 - s["applied"]
        and s["incumbent_sha256"] == origin["incumbent_sha256"]
        and s["benchmark_sha256"] == sha(paths["benchmark.json"])
        and base.valid_sha(s["checkpoint_sha256"]) and base.valid_sha(s["best_dev_sha256"]), 7)
    require(progress["phase"] == "done" and progress["cursor"] == 250
        and all(type(progress[k]) is int and progress[k] == s[k] for k in ("attempted", "applied", "skipped"))
        and type(progress["consecutive_skips"]) is int and 0 <= progress["consecutive_skips"] < 8, 4)
    require(reset["identity_fingerprint"] == signature(identity) == d["runtime_budget.json"]["identity_fingerprint"]
        and reset["benchmark_discarded"] is True and reset["fresh_optimizer_before_resume"] is True
        and reset["resume_restored"] is False and reset["inference_microbatch"] == 32
        and reset["pristine_parameter_hash"] == profile["pristine_parameter_hash"], 7)
    require(finite(c["elapsed"], 0, p.CHILD_SECONDS) and finite(progress["elapsed"], 0, p.CHILD_SECONDS)
        and finite(d["runtime_budget.json"]["elapsed"], 0, p.CHILD_SECONDS), 7)
    for k in ("source_sha256", "wrapper_sha256", "packager_sha256", "kernel_metadata_sha256", "declaration_sha256",
              "base_prepared_sha256", "base_prepared_fingerprint", "sidecar_sha256", "sidecar_fingerprint"):
        require(boot[k] == b[k], 7)
    require(boot["private_required"] is True and boot["gpu_count"] == 2 and boot["process_returncode"] == 0
        and boot["model"] == p.MODEL and boot["revision"] == p.REVISION and boot["pins"] == p.PINS
        and boot["assets"] == p.LARGE_ASSETS and boot["base_dataset"] == p.BASE_DATASET and boot["sidecar_dataset"] == p.SIDECAR_DATASET
        and boot["child_seconds"] == p.CHILD_SECONDS and boot["outer_seconds"] == p.OUTER_SECONDS
        and boot["remove_completed_last"] is True and finite(boot["total_elapsed"], 0, p.OUTER_SECONDS), 7)
    argv = boot["argv"]
    require(type(argv) is list and len(argv) == 22 and all(type(x) is str and x and "\x00" not in x for x in argv)
        and boot["cache_root"] == p.CACHE_ROOT and boot["model_dir"] == p.CACHE_ROOT + "/verified_large"
        and argv[1:] == p.launch_command("/kaggle/working/bge_large_code", argv[9], argv[11], b["sidecar_sha256"],
            boot["model_dir"], "/kaggle/working")[1:]
        and finite(boot["bootstrap_elapsed"], 0, 570), 7)
    summary = {"accepted": accepted, "completion_sha256": sha(paths["completion.json"]),
        "selection_sha256": sha(paths["selection.json"]), "identity_sha256": sha(paths["identity.json"]),
        "benchmark_sha256": sha(paths["benchmark.json"]), "checkpoint_sha256": s["checkpoint_sha256"],
        "best_dev_sha256": s["best_dev_sha256"], "export_receipts": {}, "exports": {}}
    require(c["selection_sha256"] == summary["selection_sha256"], 7)
    if accepted:
        require(set(c["export_receipts"]) == {"dev", "test"} and all(valid_record(x) for x in c["export_receipts"].values()), 7)
    else: require(c["export_receipts"] == {}, 7)
    require(all(boot["validation"][k] == v for k, v in summary.items() if k not in ("export_receipts", "exports")), 7)
    return d, summary

def scoring_config(d, p, origin, side, paths):
    s = d["selection.json"]
    return {"kind": "ce_bge_large_incumbent100_rrf_addition", "version": 1, "model": p.MODEL, "revision": p.REVISION,
        "base_weights_sha256": p.WEIGHTS_SHA, "large_metadata_sha256": side["large_metadata_sha256"],
        "code_sha256": p.SOURCE_PINS["gpu_ce_bge_large_12h.py"], "plan_sha256": p.SOURCE_PINS["GPU_CE_BGE_LARGE_12H_PLAN.json"],
        "base_companion_sha256": p.SOURCE_PINS["gpu_ce_bge_rank.py"], "base_companion_plan_sha256": p.SOURCE_PINS["GPU_CE_BGE_PLAN.json"],
        "base_prepared_sha256": p.ORIGIN_SHA, "base_prepared_fingerprint": p.ORIGIN_FP, "sidecar_sha256": d["identity.json"]["sidecar_sha256"],
        "shared_tokenizer": side["shared_tokenizer"], "selector": p.SELECTOR, "fit_file_sha256": origin["files"]["fit.npz"]["sha256"],
        "runtime": p.RUNTIME, "incumbent_sha256": origin["incumbent_sha256"], "selected_epoch": s["selected_epoch"],
        "selected_checkpoint_sha256": s["checkpoint_sha256"], "selection_receipt_sha256": sha(paths["selection.json"]),
        "new_rrf_weight": s["new_rrf_weight"], "attempted": 250, "applied": s["applied"], "skipped": s["skipped"],
        "benchmark_sha256": sha(paths["benchmark.json"])}

def export_complete(paths, d, summary, p, origin, side):
    import numpy as np
    cfg = scoring_config(d, p, origin, side, paths)
    for split in ("dev", "test"):
        proof = read(paths[split + "_export.json"])
        base.verify(paths[split + "_export.json"], d["completion.json"]["export_receipts"][split])
        require(proof == {"source": proof["source"], "fused": proof["fused"], "scoring_config": cfg, "test_labels_used": False}, 7)
        summary["export_receipts"][split + "_export.json"] = base.file_record(paths[split + "_export.json"])
        pair = []
        for key, name, width, config in (("source", split + "_scores.npz", 100, cfg),
                ("fused", "fused_" + split + "_scores.npz", 600, {**cfg, "kind": "ce_bge_large_incumbent100_rrf_fused"})):
            path = paths[name]; base.verify(path, proof[key]); summary["exports"][name] = proof[key]
            with np.load(path, allow_pickle=False) as z:
                require(set(z.files) == NPZ_KEYS and str(z["model_sha256"]) == str(z["checkpoint_sha256"]) == cfg["selected_checkpoint_sha256"]
                    and json.loads(str(z["scoring_config_json"])) == config
                    and json.loads(str(z["data_hashes_json"])) == origin["split_proof"]["data_hashes"], 7)
                pool, scores, ids = z["pool"], z["scores"], z["query_ids"]
                count = origin["counts"][split]
                require(pool.shape == scores.shape == (count, width) and ids.shape == (count,) and pool.dtype.kind in "iu"
                    and scores.dtype.kind == "f" and ids.dtype.kind in "USiu"
                    and signature(ids.astype(str).tolist()) == origin["split_proof"]["order_sha256"][split], 7)
                valid = pool >= 0
                require(valid.any(1).all() and (pool[valid] < 50000).all() and (pool[~valid] == -1).all()
                    and np.isfinite(scores[valid]).all() and np.isneginf(scores[~valid]).all(), 7)
                require(all(len(set(row[row >= 0].tolist())) == int((row >= 0).sum()) for row in pool), 7)
                pair.append((pool, ids))
        require(np.array_equal(pair[0][1], pair[1][1]) and all(set(a[a >= 0]).issubset(set(b[b >= 0])) for a, b in zip(pair[0][0], pair[1][0])), 7)
    return signature(cfg)

def retention_complete(paths, d, summary, p):
    boot = d[BOOT]
    require(boot["validation"] == summary, 7)
    if RETENTION not in paths:
        require("retention_receipt_sha256" not in boot and "last_removed" not in boot, 7)
        return
    receipt = read(paths[RETENTION]); require(sha(paths[RETENTION]) == boot["retention_receipt_sha256"], 7)
    require(receipt["version"] == 1 and receipt["policy"] == "completed_only_last_pt_v1"
        and receipt["target"] == "/kaggle/working/bge_large_run/last.pt" and receipt["validation"] == summary
        and receipt["child_sha256"] == p.SOURCE_PINS["gpu_ce_bge_large_12h.py"]
        and receipt["plan_sha256"] == p.SOURCE_PINS["GPU_CE_BGE_LARGE_12H_PLAN.json"]
        and type(receipt["size"]) is int and receipt["size"] > 0 and type(receipt["removed"]) is bool
        and boot["last_removed"] is receipt["removed"], 7)
    if receipt["removed"]:
        require(base.valid_sha(receipt["sha256"]) and receipt["reclaimed_bytes"] == receipt["size"]
            and not receipt.get("unlink_failed", False) and not receipt.get("skipped_budget", False), 7)
    else:
        require(receipt.get("skipped_budget") is True or receipt.get("unlink_failed") is True, 7)
        if receipt.get("unlink_failed"): require(base.valid_sha(receipt["sha256"]), 7)

def collect(binding_path, base_json, side_json, output, include_best=False, backend=None):
    b, p, origin, side, binding_sha = binding_check(binding_path, base_json, side_json)
    reference = KERNEL + "/" + str(b["kernel_version"])
    output = base.guard_output(output); backend = backend if backend is not None else LargeSDK()
    require(backend.status(reference) == "COMPLETE", 4)
    entries = backend.list_outputs(reference)
    for n in entries: base.remote_safe(n)
    require(not any(n == "bge_large_bootstrap_error.json" or n == RUN + "/budget_stop.json"
        or n.startswith(RUN + "/error_rank") for n in entries), 4)
    require(BOOT in entries and all(RUN + "/" + n in entries for n in META), 3)
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".large_collect_", dir=output) as temporary:
        stage = Path(temporary); paths = {}
        def fetch(name, remote):
            require(remote in entries, 3); target = base.local_path(stage, name)
            backend.download(entries[remote], target); require(target.is_file() and not target.is_symlink(), 3); paths[name] = target
        fetch(BOOT, BOOT)
        for n in META: fetch(n, RUN + "/" + n)
        d, summary = metadata_complete(paths, b, p, origin, side)
        accepted = summary["accepted"]; fingerprint = None
        if accepted:
            for n in EXPORTS:
                fetch(n, RUN + "/" + n)
                base.verify(paths[n], d["completion.json"]["export_receipts"][n.removesuffix("_export.json")])
                require(read(paths[n])["scoring_config"] == scoring_config(d, p, origin, side, paths), 7)
            for split in ("dev", "test"):
                proof = read(paths[split + "_export.json"])
                for key, n in (("source", split + "_scores.npz"), ("fused", "fused_" + split + "_scores.npz")):
                    fetch(n, RUN + "/" + n); base.verify(paths[n], proof[key])
            fingerprint = export_complete(paths, d, summary, p, origin, side)
        else: require(not any(RUN + "/" + n in entries for n in (*EXPORTS, *SCORES)), 7)
        if RETENTION in entries: fetch(RETENTION, RETENTION)
        retention_complete(paths, d, summary, p)
        if include_best and accepted:
            fetch("best_model.pt", RUN + "/best_model.pt")
            require(sha(paths["best_model.pt"]) == summary["checkpoint_sha256"], 7)
        records = {n: base.file_record(v) for n, v in paths.items()}
        receipt = {"version": 1, "kind": "ce_bge_large", "kernel": reference, "remote_status": "COMPLETE",
            "launch_binding_sha256": binding_sha, "source_sha256": sha(Path(__file__)), "producer_sources": p.SOURCE_PINS,
            "sdk_version": base.SDK_VERSION, "child_source_sha256": p.SOURCE_PINS["gpu_ce_bge_large_12h.py"],
            "plan_sha256": p.SOURCE_PINS["GPU_CE_BGE_LARGE_12H_PLAN.json"], "raw_payload_sha256": b["raw_payload_sha256"],
            "declaration_sha256": b["declaration_sha256"], "base_prepared_sha256": p.ORIGIN_SHA,
            "base_prepared_fingerprint": p.ORIGIN_FP, "sidecar_sha256": b["sidecar_sha256"], "sidecar_fingerprint": b["sidecar_fingerprint"],
            "packager_sha256": PACKAGER_SHA, "wrapper_sha256": b["wrapper_sha256"], "accepted": accepted,
            "grid_eligible": accepted, "checkpoint_sha256": summary["checkpoint_sha256"], "files": records,
            "selected_epoch": d["selection.json"]["selected_epoch"], "new_rrf_weight": d["selection.json"]["new_rrf_weight"],
            "completion_sha256": summary["completion_sha256"], "selection_sha256": summary["selection_sha256"],
            "benchmark_sha256": summary["benchmark_sha256"], "test_exports_collected": accepted,
            "selected_scoring_config_fingerprint": fingerprint, "weights_requested": include_best,
            "weights_downloaded": "best_model.pt" in paths, "last_checkpoint_downloaded": False,
            "network_read_only": True, "job_launched": False, "model_inference": False, "kaggle_score_claimed": False}
        receipt_name = "collection_receipt.json"; paths[receipt_name] = stage / receipt_name
        paths[receipt_name].write_bytes(base.encoded(receipt))
        for n, v in paths.items():
            target = base.local_path(output, n)
            if target.exists(): base.verify(target, base.file_record(v))
        for n, v in paths.items(): base.publish(v, base.local_path(output, n), base.file_record(v))
    return {"collection_complete": 1, "kernel_version": b["kernel_version"], "accepted": int(accepted),
        "files": len(records), "bytes": sum(v["size"] for v in records.values()), "weights_downloaded": int("best_model.pt" in records)}

def self_test():
    import copy
    import contextlib
    import io
    import numpy as np
    from unittest.mock import patch
    checks = 0
    def check(value):
        nonlocal checks
        require(value, 7); checks += 1
    def fails(call):
        nonlocal checks
        try: call()
        except Exception: checks += 1
        else: raise AssertionError("synthetic rejection missing")
    p = approved()
    for name, value in (("CHILD_SECONDS", 24600), ("OUTER_SECONDS", 25200),
            ("KERNEL_ID", "pure30101/data304-bge-large-rerank-20261123"),
            ("SIDECAR_SHA", "05b758d653177514c3a1fd00f8fb45a9a1cd54f6a0e0481eeb0e8cea637f8e40"),
            ("SIDECAR_FP", "0" * 64), ("SOURCE_PINS", {})):
        with patch.object(p, name, value), patch(__name__ + ".load_pinned", return_value=p):
            fails(approved)
    raw = p.verify_sources({n: ROOT / n for n in p.SOURCE_PINS})
    producer = load_pinned("gpu_ce_bge_large_12h.py", p.SOURCE_PINS["gpu_ce_bge_large_12h.py"])
    companion = producer.companion()
    synthetic_root = ROOT / "output/kaggle_20261123"
    synthetic_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".large_collector_synthetic_", dir=synthetic_root) as temporary:
        root = Path(temporary); run = root / RUN; run.mkdir()
        order = {s: np.array([s + str(i) for i in range(n)]) for s, n in (("dev", 2), ("test", 3))}
        origin = {"counts": {"dev": 2, "test": 3}, "files": {"fit.npz": {"size": 1, "sha256": "1" * 64}},
            "incumbent_sha256": "2" * 64, "split_proof": {"data_hashes": {"synthetic.json": "3" * 64},
            "order_sha256": {s: signature(x.astype(str).tolist()) for s, x in order.items()}}}
        origin["fingerprint"] = signature(origin)
        origin_path = root / "prepared.json"; origin_path.write_bytes(base.encoded(origin))
        side = {"base_prepared_sha256": sha(origin_path), "base_prepared_fingerprint": origin["fingerprint"],
            "large_metadata_sha256": "9" * 64, "fit_file": origin["files"]["fit.npz"],
            "incumbent_sha256": origin["incumbent_sha256"], "selector": p.SELECTOR, "shared_tokenizer": {"fabricated": True},
            "files": {"large_model_metadata.json": {"size": 1, "sha256": "9" * 64}},
            "kind": "ce_bge_large_sidecar_v1", "code_sha256": SOURCES["gpu_ce_bge_large_12h.py"],
            "plan_sha256": SOURCES["GPU_CE_BGE_LARGE_12H_PLAN.json"], "base_source_sha256": SOURCES["gpu_ce_bge_rank.py"],
            "base_plan_sha256": SOURCES["GPU_CE_BGE_PLAN.json"], "audit_used": False, "test_labels": False}
        side["fingerprint"] = signature(side)
        side_path = root / "large_prepared.json"; side_path.write_bytes(base.encoded(side))
        # Only this synthetic utility instance's metadata identities are replaced.
        # Frozen producer/Base modules and their source bytes are NEVER patched.
        with patch.multiple(p, ORIGIN_SHA=sha(origin_path), ORIGIN_FP=origin["fingerprint"],
                SIDECAR_SHA=sha(side_path), SIDECAR_FP=side["fingerprint"], create=True), patch(__name__ + ".approved", return_value=p):
            kernel_sha = base.sha_bytes((json.dumps(p.kernel_metadata(), sort_keys=True, indent=2) + "\n").encode())
            declaration_sha = sha(ROOT / "PM_CE_BGE_LARGE_12H_DECLARATION.json")
            wrapper = p.wrapper_bytes(raw, p.SIDECAR_SHA, p.SIDECAR_FP, declaration_sha, kernel_sha, True)
            wrapper_path = root / "wrapper.py"; wrapper_path.write_bytes(wrapper)
            b = {"version": 1, "kind": "ce_bge_large", "signed_by": "PM", "pm_config_approved": True,
                "kernel": KERNEL, "kernel_version": 31, "source_sha256": p.SOURCE_PINS, "raw_payload_sha256": p.SOURCE_PINS,
                "child_source_sha256": SOURCES["gpu_ce_bge_large_12h.py"], "plan_sha256": SOURCES["GPU_CE_BGE_LARGE_12H_PLAN.json"],
                "child_seconds": 42600, "outer_seconds": 43200,
                "wrapper_path": str(wrapper_path.relative_to(ROOT)), "wrapper_sha256": sha(wrapper_path),
                "packager_sha256": PACKAGER_SHA, "kernel_metadata_sha256": kernel_sha,
                "base_prepared_sha256": p.ORIGIN_SHA, "base_prepared_fingerprint": p.ORIGIN_FP,
                "sidecar_sha256": p.SIDECAR_SHA, "sidecar_fingerprint": p.SIDECAR_FP,
                "declaration_sha256": declaration_sha, "remove_completed_last": True, "created_unix": 1.}
            binding_path = root / "binding.json"; binding_path.write_bytes(base.encoded(b))
            check(binding_check(binding_path, origin_path, side_path)[0] == b)
            for key, value in (("kernel_version", 0), ("kernel", "pure30101/wrong"), ("remove_completed_last", False),
                    ("packager_sha256", "0" * 64), ("raw_payload_sha256", {}),
                    ("child_source_sha256", "0" * 64), ("plan_sha256", "0" * 64),
                    ("child_seconds", 24600), ("outer_seconds", 25200)):
                binding_path.write_bytes(base.encoded({**b, key: value}))
                fails(lambda: binding_check(binding_path, origin_path, side_path))
            binding_path.write_bytes(base.encoded(b))
            for key in ("child_source_sha256", "plan_sha256", "child_seconds", "outer_seconds"):
                binding_path.write_bytes(base.encoded({k: v for k, v in b.items() if k != key}))
                fails(lambda: binding_check(binding_path, origin_path, side_path))
            binding_path.write_bytes(base.encoded(b))
            wrapper_path.write_bytes(wrapper + b"\n# mutation\n")
            fails(lambda: binding_check(binding_path, origin_path, side_path)); wrapper_path.write_bytes(wrapper)
            config = json.loads(p.literals(wrapper)["CONFIG_JSON"])
            check(config["REMOVE_COMPLETED_LAST"] is True and all(zlib.decompress(base64.b64decode(config["ENCODED_SOURCES"][n])) == raw[n] for n in raw))
            # Deterministic JSON canonicalization, irrespective of source dict/set order.
            check(p.wrapper_bytes(dict(reversed(list(raw.items()))), p.SIDECAR_SHA, p.SIDECAR_FP, declaration_sha, kernel_sha, True) == wrapper)
            identity = {"version": 1, "code_sha256": p.SOURCE_PINS["gpu_ce_bge_large_12h.py"],
                "plan_sha256": p.SOURCE_PINS["GPU_CE_BGE_LARGE_12H_PLAN.json"], "model": p.MODEL, "revision": p.REVISION,
                "weights_sha256": p.WEIGHTS_SHA, "runtime": p.RUNTIME, "sidecar_sha256": p.SIDECAR_SHA,
                "base_prepared_sha256": p.ORIGIN_SHA, "base_prepared_fingerprint": p.ORIGIN_FP,
                "base_source_sha256": p.SOURCE_PINS["gpu_ce_bge_rank.py"], "base_plan_sha256": p.SOURCE_PINS["GPU_CE_BGE_PLAN.json"],
                "large_metadata_sha256": side["large_metadata_sha256"], "pins": p.PINS, "max_seconds": p.CHILD_SECONDS,
                "selector": p.SELECTOR, "torch": "synthetic", "cuda": "synthetic", "numpy": "synthetic"}
            stats = {"gpu_free": 2**30, "gpu_total": 16*2**30, "gpu_peak_reserved": 10*2**30,
                "gpu_peak_allocated": 9*2**30, "host_available": 8*2**30, "host_peak_rss": 2**30, "disk_free": 100*2**30}
            profile = {"version": 1, "identity_fingerprint": signature(identity), "attempted": 3, "applied": 2, "skipped": 1,
                "inference_microbatch": 32, "padding": 512, "post_adam_inference": True, "profile_fit_pairs": 1600,
                "full_checkpoint_restore_passed": True, "quality_metrics_computed": False, "profile_checkpoint_removed": True,
                "pristine_parameter_hash": "4" * 64, "checkpoint_file": {"size": 100, "sha256": "5" * 64},
                "training_seconds": [4., 2., 2.5], "inference_pairs_per_second": [300., 250., 275.],
                "checkpoint_write_seconds": 1., "checkpoint_restore_seconds": 2., "resource_checks": [[stats, stats] for _ in range(8)]}
            def write(name, value): (run / name).write_bytes(base.encoded(value))
            write("identity.json", identity); write("benchmark.json", profile)
            write("budget_estimate.json", producer.budget_estimate(profile, 24000.))
            write("reset_receipt.json", {"identity_fingerprint": signature(identity), "benchmark_discarded": True,
                "pristine_parameter_hash": profile["pristine_parameter_hash"], "fresh_optimizer_before_resume": True,
                "resume_restored": False, "inference_microbatch": 32})
            write("runtime_budget.json", {"identity_fingerprint": signature(identity), "elapsed": 900.})
            write("progress.json", {"phase": "done", "cursor": 250, "attempted": 250, "applied": 249,
                "skipped": 1, "consecutive_skips": 0, "elapsed": 901.})
            (run / "best_model.pt").write_bytes(b"SYNTHETIC OPAQUE NOT MODEL")
            producer.atomic_npz(run / "best_dev.npz", scores=np.zeros((2, 100), np.float32))
            bundle = {"manifest": side, "sidecar_sha256": p.SIDECAR_SHA, "origin": {"manifest": origin},
                "order": order, "splits": {}, "incumbents": {}}
            for split in order:
                pool = np.tile(np.arange(600), (len(order[split]), 1))
                bundle["splits"][split] = {"candidates": pool[:, :100]}
                bundle["incumbents"][split] = {"pool": pool, "scores": np.tile(np.arange(600, 0, -1, dtype=np.float32), (len(pool), 1))}
            history = [{"epoch": e, "new_rrf_weight": w, "ce_r1": .2, "ce_r10": .5,
                "fused_r10": .7395 if w == 0 else .75} for e in (0, 1) for w in (0, 1, 2, 4)]
            state = {"cursor": 250, "attempted": 250, "applied": 249, "skipped": 1, "history": history, "best": history[1],
                "checkpoint_sha256": sha(run / "best_model.pt"), "best_dev_sha256": sha(run / "best_dev.npz"),
                "benchmark_sha256": sha(run / "benchmark.json")}
            # ACTUAL producer selection/export/completion APIs: no hand-invented NPZ interface.
            selection = producer.selection_for(companion, state, identity, bundle); write("selection.json", selection)
            for split in order:
                producer.export_scores(companion, run, split, bundle, np.zeros((len(order[split]), 100), np.float32), selection, identity)
            with contextlib.redirect_stdout(io.StringIO()): producer.finish(companion, run, identity, bundle, types.SimpleNamespace(elapsed=lambda: 902.))
            summary = p.validate_completion(run, p.SIDECAR_SHA, {"manifest": origin}, {"manifest": side})
            boot = {k: b[k] for k in ("source_sha256", "wrapper_sha256", "packager_sha256", "kernel_metadata_sha256",
                "declaration_sha256", "base_prepared_sha256", "base_prepared_fingerprint", "sidecar_sha256", "sidecar_fingerprint")}
            boot.update(private_required=True, gpu_count=2, process_returncode=0, model=p.MODEL, revision=p.REVISION,
                pins=p.PINS, assets=p.LARGE_ASSETS, base_dataset=p.BASE_DATASET, sidecar_dataset=p.SIDECAR_DATASET,
                child_seconds=p.CHILD_SECONDS, outer_seconds=p.OUTER_SECONDS, remove_completed_last=True, total_elapsed=903., validation=summary,
                cache_root=p.CACHE_ROOT, model_dir=p.CACHE_ROOT + "/verified_large", bootstrap_elapsed=1.,
                argv=p.launch_command("/kaggle/working/bge_large_code", "/kaggle/input/synthetic_base", "/kaggle/input/synthetic_sidecar",
                    p.SIDECAR_SHA, p.CACHE_ROOT + "/verified_large", "/kaggle/working"))
            def save_boot(): (root / BOOT).write_bytes(base.encoded(boot))
            save_boot()
            paths = {n: run / n for n in (*META, *EXPORTS, *SCORES)}; paths[BOOT] = root / BOOT
            d, got = metadata_complete(paths, b, p, origin, side)
            check(export_complete(paths, d, got, p, origin, side) == signature(scoring_config(d, p, origin, side, paths)))
            check(got == summary and selection["selected_epoch"] == 0 and selection["new_rrf_weight"] == 1)
            retention_complete(paths, d, got, p); check(True)
            retained = {"version": 1, "policy": "completed_only_last_pt_v1", "target": "/kaggle/working/bge_large_run/last.pt",
                "size": 21, "sha256": "8" * 64, "removed": True, "reclaimed_bytes": 21, "validation": summary,
                "child_sha256": p.SOURCE_PINS["gpu_ce_bge_large_12h.py"], "plan_sha256": p.SOURCE_PINS["GPU_CE_BGE_LARGE_12H_PLAN.json"]}
            (root / RETENTION).write_bytes(base.encoded(retained)); paths[RETENTION] = root / RETENTION
            boot.update(retention_receipt_sha256=sha(paths[RETENTION]), last_removed=True); save_boot()
            d, got = metadata_complete(paths, b, p, origin, side); export_complete(paths, d, got, p, origin, side)
            retention_complete(paths, d, got, p); check(not (run / "last.pt").exists())
            class Fake:
                def __init__(self, status="COMPLETE"): self.state = status; self.calls = []; self.extra = {}
                def status(self, reference): check(reference.endswith("/31")); return self.state
                def list_outputs(self, reference):
                    self.entries = {RUN + "/" + f.name: f for f in run.iterdir()}
                    self.entries.update({BOOT: root / BOOT, RETENTION: root / RETENTION}, **self.extra)
                    return self.entries
                def download(self, item, target): self.calls.append(item.name); target.write_bytes(item.read_bytes())
            fake = Fake(); result = collect(binding_path, origin_path, side_path, root / "collected", backend=fake)
            check(result["accepted"] == 1 and not result["weights_downloaded"] and "best_model.pt" not in fake.calls and "last.pt" not in fake.calls)
            check(fake.calls[:9] == [BOOT, *META])
            fake2 = Fake(); check(collect(binding_path, origin_path, side_path, root / "with_best", True, fake2)["weights_downloaded"] == 1)
            check("best_model.pt" in fake2.calls and "last.pt" not in fake2.calls)
            running = Fake("RUNNING"); fails(lambda: collect(binding_path, origin_path, side_path, root / "running", backend=running)); check(not running.calls)
            failed = Fake(); failed.extra[RUN + "/budget_stop.json"] = run / "progress.json"
            fails(lambda: collect(binding_path, origin_path, side_path, root / "stopped", backend=failed)); check(not failed.calls)
            # Single-field metadata mutants, including Large-vs-Base and profile32.
            for name, key, value in (("identity.json", "model", "BAAI/bge-reranker-base"),
                    ("benchmark.json", "inference_microbatch", 8), ("benchmark.json", "full_checkpoint_restore_passed", False),
                    ("benchmark.json", "applied", 0), ("budget_estimate.json", "accepted", False),
                    ("budget_estimate.json", "estimated_seconds", 0.), ("progress.json", "phase", "export"),
                    ("progress.json", "attempted", 249), ("selection.json", "public_tuning", True),
                    ("selection.json", "selected_epoch", 1), ("selection.json", "checkpoint_sha256", "0" * 64)):
                file = run / name; old = file.read_bytes(); value_doc = read(file); value_doc[key] = value
                file.write_bytes(base.encoded(value_doc)); fails(lambda: metadata_complete(paths, b, p, origin, side)); file.write_bytes(old)
            bad_d = copy.deepcopy(d); bad_d[BOOT]["validation"]["checkpoint_sha256"] = "0" * 64
            fails(lambda: retention_complete(paths, bad_d, got, p))
            original = paths[RETENTION].read_bytes(); paths[RETENTION].write_bytes(original + b" ")
            fails(lambda: retention_complete(paths, d, got, p)); paths[RETENTION].write_bytes(original)
            # Export array tamper plus fully re-signed record is still rejected by order/config checks.
            file = run / "dev_scores.npz"; original = file.read_bytes()
            with np.load(file, allow_pickle=False) as z: values = {k: z[k] for k in z.files}
            values["query_ids"] = values["query_ids"][::-1]; producer.atomic_npz(file, **values)
            fails(lambda: export_complete(paths, d, copy.deepcopy(summary), p, origin, side))
            # Re-sign EVERY opaque export/completion record. Order validation must
            # independently reject, beyond merely noticing a changed file digest.
            proof_path = run / "dev_export.json"; original_proof = proof_path.read_bytes()
            altered_proof = read(proof_path); altered_proof["source"] = base.file_record(file)
            proof_path.write_bytes(base.encoded(altered_proof))
            altered_d = copy.deepcopy(d)
            altered_d["completion.json"]["export_receipts"]["dev"] = base.file_record(proof_path)
            fails(lambda: export_complete(paths, altered_d, copy.deepcopy(summary), p, origin, side))
            file.write_bytes(original); proof_path.write_bytes(original_proof)
            for key, value in (("inference_microbatch", 8), ("full_checkpoint_restore_passed", False)):
                bad = copy.deepcopy(profile); bad[key] = value; fails(lambda: p.validate_profile(bad, identity))
            for key, value in (("gpu_free", 0), ("host_available", 0), ("disk_free", 0)):
                bad = copy.deepcopy(profile); bad["resource_checks"][0][0][key] = value
                fails(lambda: p.validate_profile(bad, identity))
            # Publication never overwrites a conflicting previous result.
            (root / "collected/identity.json").write_bytes(b"synthetic-conflict")
            fails(lambda: collect(binding_path, origin_path, side_path, root / "collected", backend=Fake()))
            # COMPLETED negative: real producer writers, no exports/weights requested even with include-best.
            for n in (*EXPORTS, *SCORES): (run / n).unlink()
            state["history"] = [{**t, "fused_r10": .7395} for t in history]; state["best"] = state["history"][0]
            selection = producer.selection_for(companion, state, identity, bundle); write("selection.json", selection)
            (run / "completion.json").unlink()
            with contextlib.redirect_stdout(io.StringIO()): producer.finish(companion, run, identity, bundle, types.SimpleNamespace(elapsed=lambda: 904.))
            summary = p.validate_completion(run, p.SIDECAR_SHA, {"manifest": origin}, {"manifest": side})
            boot["validation"] = summary; retained["validation"] = summary
            (root / RETENTION).write_bytes(base.encoded(retained)); boot["retention_receipt_sha256"] = sha(root / RETENTION); save_boot()
            negative = Fake(); result = collect(binding_path, origin_path, side_path, root / "negative", True, negative)
            check(result["accepted"] == 0 and not result["weights_downloaded"] and not any(n.endswith(".npz") or n.endswith(".pt") for n in negative.calls))
            check(not (root / "negative/best_model.pt").exists())
            # Exact version request; typed pagination has no latest alias.
            request = output_request(types.SimpleNamespace, KERNEL + "/31")
            check(request.version_label == "v31" and request.page_size == 20)
            fails(lambda: output_request(types.SimpleNamespace, KERNEL + "/0"))
    print(json.dumps({"self_test_passed": 1, "checks": checks, "provided_data_used": 0, "network_used": 0,
        "actual_producer_writers": 1}, sort_keys=True))

def main(argv=None):
    parser = base.NumericParser(description=__doc__); sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("self-test")
    for command in ("collect", "check-binding"):
        p = sub.add_parser(command)
        for flag in ("launch-binding", "base-prepared-json", "large-prepared-json"): p.add_argument("--" + flag, type=Path, required=True)
        if command == "collect":
            p.add_argument("--output-dir", type=Path, required=True); p.add_argument("--include-best", action="store_true")
    try:
        a = parser.parse_args(argv)
        if a.command == "self-test": self_test()
        elif a.command == "check-binding":
            binding_check(a.launch_binding, a.base_prepared_json, a.large_prepared_json); print(json.dumps({"binding_verified": 1}))
        else: print(json.dumps(collect(a.launch_binding, a.base_prepared_json, a.large_prepared_json, a.output_dir, a.include_best), sort_keys=True))
        return 0
    except Exception as e:
        print(json.dumps({"error_code": getattr(e, "code", 1)}, sort_keys=True)); return getattr(e, "code", 1)

if __name__ == "__main__": sys.exit(main())
