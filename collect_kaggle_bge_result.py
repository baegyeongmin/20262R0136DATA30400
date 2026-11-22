"""Read-only selective collection of the PM-launched BGE reranker kernel, after COMPLETE (source-only now).

    python -B collect_kaggle_bge_result.py collect --launch-binding B [--include-weights]
        [--output-dir output/kaggle_20261123/collected/bge_rerank]
    python -B collect_kaggle_bge_result.py check-binding --launch-binding B   (local only, no network)
    python -B collect_kaggle_bge_result.py self-test

The kernel VERSION and the approved child come only from the PM launch binding (exact keys BINDING_KEYS):
the child source path + raw SHA must equal the PM-approved fixed child a0a98747 (the fa93 child is rejected),
with the approved plan 409cbbd3, the exact pushed wrapper, the packager, kernel metadata, prepared SHA and
fingerprint (supplied later by the PM), declaration, and pm_config_approved=true. The packager is pinned to the
reviewed 6b65315e; after its bytes verify it is loaded and the wrapper must EQUAL packager.wrapper_bytes(child,
plan, prepared, fingerprint, declaration, kernel metadata SHA), and that SHA must equal its kernel_metadata()
in stage() encoding. Producer constants are read from the approved child source by AST, never imported. Reuses the frozen collect_kaggle_e5_result.py (f98cfc8c) OfficialSDK
status/download, path guard, verify and atomic no-overwrite publish. Listing uses typed pagination (page 20) for
EXACT kernel/version only. The child writes no checkpoint manifest and the SDK listing has no sizes, so
integrity anchors are the producer's own chain: bootstrap receipt -> completion -> selection -> export records
-> NPZs. Metadata first; accepted runs add exports; rejected runs are metadata-only, a normal outcome.
Budget stops, bootstrap or rank errors and incomplete progress fail (4). Weights only with --include-weights.
Never last.pt, eval/test caches, prepared inputs, tokens, IDs or reviews. Numeric stdout only.
Errors: 2 CLI/path, 3 missing, 4 incomplete/conflicting destination, 7 integrity.
"""
from __future__ import annotations

import argparse
import ast
import base64
import json
import math
from pathlib import Path
import sys
import tempfile
import types
import zipfile
import zlib

sys.dont_write_bytecode = True
import collect_kaggle_e5_result as base
from gpu_experiment import signature

Error, require, sha, encoded, read, valid_sha = base.Error, base.require, base.sha, base.encoded, base.read, base.valid_sha
ROOT = Path(__file__).resolve().parent
BASE_COLLECTOR_SHA = "f98cfc8c7da64f1b39693337d007f6ce173fab81e493a5718c18d09222853e3e"
KERNEL = "pure30101/data304-bge-rerank-20261123"
PLAN = ("GPU_CE_BGE_PLAN.json", "409cbbd3039941dfdd038bfa94faf3b9060294bfa8ffe959830d7163a8ecb50b")
# PM-approved narrow label-serialization fix of the fa93 child (PM_CE_BGE_PREPARE_FIX_DECLARATION.json f3fab0c1).
APPROVED_CHILD = ("gpu_ce_bge_rank.py", "a0a98747a534ea01fd71d6469d7a4acf82da2320c8e32bffb43a895989e1c886")
PACKAGER = "prepare_bge_kaggle.py"
APPROVED_PACKAGER_SHA = "6b65315ee9b8cb1b83d74486c09a2252cf9d01fbd4f2427147a8471bfeb5f7bd"  # reviewed packager (CL1)
RUN = "bge_run"
BINDING_KEYS = {"version", "kind", "signed_by", "pm_config_approved", "kernel", "kernel_version", "child_source_path",
    "child_source_sha256", "plan_sha256", "wrapper_path", "wrapper_sha256", "packager_sha256", "kernel_metadata_sha256",
    "prepared_sha256", "prepared_fingerprint", "declaration_sha256", "created_unix"}
BOOTSTRAP_RECEIPT, BOOTSTRAP_ERROR = "bge_bootstrap_receipt.json", "bge_bootstrap_error.json"
METADATA = ("completion.json", "selection.json", "identity.json", "progress.json", "budget_estimate.json",
    "reset_receipt.json", "runtime_budget.json")
EXPORTS = ("dev_export.json", "test_export.json")
SCORES = ("dev_scores.npz", "test_scores.npz", "fused_dev_scores.npz", "fused_test_scores.npz")
WEIGHTS = "best_model.pt"
NPZ_KEYS = {"pool", "scores", "scoring_config_json", "query_ids", "model_sha256", "checkpoint_sha256", "data_hashes_json"}
CHILD_CONSTANTS = ("PLAN_SHA", "MODEL", "REVISION", "WEIGHTS_SHA", "GRID", "BASELINE", "TOPK", "COUNTS")


def literals(path):
    out = {}
    for node in ast.parse(Path(path).read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try: out[node.targets[0].id] = ast.literal_eval(node.value)
            except (ValueError, TypeError, SyntaxError): pass
    return out


def launch_binding(path):
    """Local-only: exact approved child/plan/wrapper/packager/prepared identities; no network."""
    path = base.guard_output(path); require(path.is_file(), 3)
    b = read(path)
    require(set(b) == BINDING_KEYS and b["version"] == 1 and b["kind"] == "ce_bge" and b["signed_by"] == "PM"
        and b["pm_config_approved"] is True and b["kernel"] == KERNEL
        and type(b["kernel_version"]) is int and b["kernel_version"] > 0 and b["plan_sha256"] == PLAN[1]
        and b["child_source_sha256"] == APPROVED_CHILD[1] and b["packager_sha256"] == APPROVED_PACKAGER_SHA
        and all(valid_sha(b[k]) for k in ("child_source_sha256", "wrapper_sha256", "packager_sha256", "kernel_metadata_sha256",
            "prepared_sha256", "prepared_fingerprint", "declaration_sha256"))
        and type(b["created_unix"]) in (int, float) and math.isfinite(b["created_unix"]), 7)
    for name, value in ((PLAN[0], PLAN[1]), ("collect_kaggle_e5_result.py", BASE_COLLECTOR_SHA), (PACKAGER, APPROVED_PACKAGER_SHA)):
        require((ROOT / name).is_file() and sha(ROOT / name) == value, 7)
    child, wrapper = (ROOT / str(b["child_source_path"])).resolve(), (ROOT / str(b["wrapper_path"])).resolve()
    require(child.is_relative_to(ROOT) and wrapper.is_relative_to(ROOT) and child.is_file() and wrapper.is_file(), 3)
    child_bytes, plan_bytes, wrapper_bytes = child.read_bytes(), (ROOT / PLAN[0]).read_bytes(), wrapper.read_bytes()
    require(base.sha_bytes(child_bytes) == b["child_source_sha256"] and base.sha_bytes(plan_bytes) == PLAN[1]
        and base.sha_bytes(wrapper_bytes) == b["wrapper_sha256"], 7)
    constants = literals(child)
    require(all(n in constants for n in CHILD_CONSTANTS) and constants["PLAN_SHA"] == PLAN[1]
        and tuple(constants["GRID"]) == (0., 1., 2., 4.) and constants["TOPK"] == 50, 7)
    packager = approved_packager()
    kernel = (json.dumps(packager.kernel_metadata(), sort_keys=True, indent=2) + "\n").encode()  # exactly as stage() writes it
    require(packager.KERNEL_ID == KERNEL and b["kernel_metadata_sha256"] == base.sha_bytes(kernel), 7)
    expected = packager.wrapper_bytes(child_bytes, plan_bytes, b["prepared_sha256"], b["prepared_fingerprint"],
        b["declaration_sha256"], b["kernel_metadata_sha256"])
    # One byte equality pins the whole executable body, CHILD_SECONDS/OUTER_SECONDS caps and every embedded constant;
    # only the set-valued PREPARED_FILES line is canonicalized, because repr(set) order depends on PYTHONHASHSEED (CL1b).
    files = packager.PREPARED_FILES
    require(canonical_wrapper(wrapper_bytes, files) == canonical_wrapper(expected, files)
        and sha(ROOT / PACKAGER) == APPROVED_PACKAGER_SHA, 7)  # re-hash after load
    return b, sha(path), constants, packager.CHILD_SECONDS


def canonical_wrapper(data, prepared_files):
    """Exactly one top-level single-line PREPARED_FILES= assignment whose literal set equals the reviewed packager's;
    that line is replaced by a sorted canonical literal. Every other byte is left untouched for exact comparison."""
    require(type(prepared_files) is set and all(type(n) is str for n in prepared_files), 7)
    try:
        text = data.decode("utf-8"); tree = ast.parse(text)
    except (UnicodeDecodeError, SyntaxError, ValueError): raise Error(7)
    lines = text.split("\n")
    textual = [i for i, line in enumerate(lines) if line.lstrip().startswith("PREPARED_FILES")]
    nodes = [n for n in ast.walk(tree) if isinstance(n, (ast.Assign, ast.AugAssign, ast.AnnAssign))
        and any(isinstance(t, ast.Name) and t.id == "PREPARED_FILES" for t in (n.targets if isinstance(n, ast.Assign) else [n.target]))]
    require(len(textual) == 1 and len(nodes) == 1 and nodes[0] in tree.body and isinstance(nodes[0], ast.Assign)
        and len(nodes[0].targets) == 1 and nodes[0].col_offset == 0 and nodes[0].lineno == nodes[0].end_lineno == textual[0] + 1
        and lines[textual[0]].startswith("PREPARED_FILES=") and nodes[0].end_col_offset == len(lines[textual[0]].encode("utf-8")), 7)
    try: value = ast.literal_eval(lines[textual[0]][len("PREPARED_FILES="):])
    except (ValueError, SyntaxError, TypeError): raise Error(7)
    require(type(value) is set and value == prepared_files, 7)
    lines[textual[0]] = "PREPARED_FILES={" + ",".join(repr(n) for n in sorted(value)) + "}"
    return "\n".join(lines).encode("utf-8")


def approved_packager():
    """Import ONLY the reviewed packager, and only after its exact bytes verify (stdlib-only module body)."""
    path = ROOT / PACKAGER; data = path.read_bytes()
    require(base.sha_bytes(data) == APPROVED_PACKAGER_SHA, 7)
    module = types.ModuleType("approved_bge_packager"); module.__file__ = str(path)
    sys.modules[module.__name__] = module  # inspect.getsource (used by wrapper_bytes) resolves classes via sys.modules
    exec(compile(data, str(path), "exec"), module.__dict__)  # __main__ guard: defines constants/functions only
    return module


def output_request(request_type, reference, token=None):
    owner, slug, version = reference.split("/")
    require(f"{owner}/{slug}" == KERNEL and version.isdigit() and int(version) > 0, 2)
    request = request_type()
    request.user_name, request.kernel_slug, request.version_label, request.page_size = owner, slug, "v" + version, 20
    if token: request.page_token = token
    return request


class BgeSDK(base.OfficialSDK):
    """Frozen OfficialSDK status/download; typed paginated listing restricted to the binding's exact version."""
    def list_outputs(self, reference):
        from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
        entries, token, seen = {}, None, set()
        while True:
            request = output_request(ApiListKernelSessionOutputRequest, reference, token)
            with base.silent(), self.api.build_kaggle_client() as client:
                response = client.kernels.kernels_api_client.list_kernel_session_output(request)
            for item in response.files or []:
                name = base.remote_safe(item.file_name); require(name not in entries, 7); entries[name] = item
            token = response.next_page_token
            if not token: break
            require(token not in seen and len(seen) < 1000, 7); seen.add(token)
        return entries  # response.log ignored; never saved or printed


def finite(value, low=0., high=1.):
    return type(value) in (int, float) and not isinstance(value, bool) and math.isfinite(value) and low <= value <= high


def metadata_complete(docs, binding, constants, child_seconds):
    """Exact producer contract: identity, 250 counters, 8-trial history with earliest ties, completion chain."""
    completion, selection, identity = docs["completion.json"], docs["selection.json"], docs["identity.json"]
    progress, budget, reset, boot = docs["progress.json"], docs["budget_estimate.json"], docs["reset_receipt.json"], docs[BOOTSTRAP_RECEIPT]
    grid, baseline = tuple(constants["GRID"]), constants["BASELINE"]
    require(progress["phase"] == "done" and progress["cursor"] == 250 and progress["attempted"] == 250
        and all(type(progress[k]) is int and progress[k] >= 0 for k in ("applied", "skipped", "consecutive_skips"))
        and progress["applied"] + progress["skipped"] == 250 and progress["consecutive_skips"] < 8, 4)
    require(completion["identity"] == identity == selection["identity"]
        and identity["code_sha256"] == binding["child_source_sha256"] and identity["plan_sha256"] == PLAN[1]
        and identity["model"] == constants["MODEL"] and identity["revision"] == constants["REVISION"]
        and identity["base_weights_sha256"] == constants["WEIGHTS_SHA"]
        and identity["prepared_sha256"] == binding["prepared_sha256"] and identity["prepared_fingerprint"] == binding["prepared_fingerprint"]
        and identity["world_size"] == 2 and identity["effective_queries"] == 64
        and identity["query_batch_attempts"] == identity["schedule_max_updates"] == 250
        and identity["allowed_rrf_weights"] == list(grid) and identity["max_seconds"] == child_seconds
        and all(valid_sha(identity[k]) for k in ("tokenizer_proof_sha256", "incumbent_sha256")), 7)
    history = selection["history"]
    require(isinstance(history, list) and len(history) == 8
        and [(x["epoch"], x["new_rrf_weight"]) for x in history] == [(e, w) for e in (0, 1) for w in grid]
        and all(finite(x["fused_r10"]) for x in history)
        and all(x["fused_r10"] == baseline for x in history if x["new_rrf_weight"] == 0), 7)
    best = max(history, key=lambda x: x["fused_r10"])  # max keeps the EARLIEST tied trial
    accepted = best["fused_r10"] > baseline
    require(selection["best"] == best and selection["selected_epoch"] == best["epoch"]
        and selection["new_rrf_weight"] == best["new_rrf_weight"] and selection["accepted"] is accepted
        and selection["baseline_r10"] == baseline and selection["audit_used"] is False and selection["test_tuning"] is False
        and selection["selection_biased_dev"] is True and selection["attempted"] == 250
        and type(selection["applied"]) is int and 0 <= selection["applied"] <= 250
        and selection["skipped"] == 250 - selection["applied"] and selection["updates"] == selection["applied"] == progress["applied"]
        and selection["schedule_max_updates"] == 250 and selection["incumbent_sha256"] == identity["incumbent_sha256"]
        and valid_sha(selection["checkpoint_sha256"]) and (not accepted or best["new_rrf_weight"] in (1., 2., 4.)), 7)
    require(completion["accepted"] is accepted and budget["accepted"] is True and reset["benchmark_discarded"] is True
        and reset["identity_fingerprint"] == signature(identity) == docs["runtime_budget.json"]["identity_fingerprint"], 7)
    require(boot["child_sha256"] == binding["child_source_sha256"] and boot["plan_sha256"] == PLAN[1]
        and boot["wrapper_sha256"] == binding["wrapper_sha256"] and boot["packager_sha256"] == binding["packager_sha256"]
        and boot["kernel_metadata_sha256"] == binding["kernel_metadata_sha256"] and boot["prepared_sha256"] == binding["prepared_sha256"]
        and boot["prepared_fingerprint"] == binding["prepared_fingerprint"] and boot["declaration_sha256"] == binding["declaration_sha256"]
        and boot["private_required"] is True and boot["gpu_count"] == 2 and boot["process_returncode"] == 0
        and boot["accepted"] is accepted, 7)
    return accepted


def npz_members(path, count, width):
    """Exact key set; numeric members by npy HEADER only; small string members parsed. No rows printed."""
    require(zipfile.is_zipfile(path), 7)
    shapes = {}
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        require(sorted(names) == sorted(k + ".npy" for k in NPZ_KEYS), 7)
        for key in ("pool", "scores", "query_ids"):
            with archive.open(key + ".npy") as stream:
                version = base_np().lib.format.read_magic(stream)
                require(version in ((1, 0), (2, 0)), 7)
                reader = base_np().lib.format.read_array_header_1_0 if version == (1, 0) else base_np().lib.format.read_array_header_2_0
                shape, fortran, dtype = reader(stream); shapes[key] = (tuple(shape), str(dtype))
    np = base_np()
    require(shapes["pool"][0] == shapes["scores"][0] == (count, width) and shapes["query_ids"][0] == (count,)
        and np.dtype(shapes["scores"][1]).kind == "f" and np.dtype(shapes["pool"][1]).kind in "iu", 7)
    with np.load(path, allow_pickle=False) as z:
        strings = {k: str(z[k]) for k in ("scoring_config_json", "model_sha256", "checkpoint_sha256", "data_hashes_json")}
    return {"config": json.loads(strings["scoring_config_json"]), "checkpoint": strings["checkpoint_sha256"],
        "model": strings["model_sha256"], "data_hashes": json.loads(strings["data_hashes_json"])}


def base_np():
    import numpy
    return numpy


def exports_complete(sources, docs, binding, constants):
    selection, boot, counts = docs["selection.json"], docs[BOOTSTRAP_RECEIPT], constants["COUNTS"]
    configs, records = [], {}
    for split in ("dev", "test"):
        proof = read(sources[f"{split}_export.json"]); cfg = proof["scoring_config"]
        source = npz_members(sources[f"{split}_scores.npz"], counts[split], constants["TOPK"])
        fused = npz_members(sources[f"fused_{split}_scores.npz"], counts[split], 600)
        require(proof["test_labels_used"] is False and source["config"] == cfg and fused["config"] == {**cfg, "kind": "ce_bge_fixed_rrf_fused"}
            and source["checkpoint"] == source["model"] == fused["checkpoint"] == fused["model"] == selection["checkpoint_sha256"]
            and source["data_hashes"] == fused["data_hashes"], 7)
        records[f"{split}_scores.npz"], records[f"fused_{split}_scores.npz"] = proof["source"], proof["fused"]
        configs.append(cfg)
    cfg = configs[0]
    require(configs[0] == configs[1] and cfg["kind"] == "ce_bge_fixed_rrf_addition" and cfg["version"] == 1
        and cfg["code_sha256"] == binding["child_source_sha256"] and cfg["plan_sha256"] == PLAN[1]
        and cfg["prepared_sha256"] == binding["prepared_sha256"] and cfg["prepared_fingerprint"] == binding["prepared_fingerprint"]
        and cfg["model"] == constants["MODEL"] and cfg["revision"] == constants["REVISION"] and cfg["base_weights_sha256"] == constants["WEIGHTS_SHA"]
        and cfg["selection_receipt_sha256"] == sha(sources["selection.json"]) and cfg["selected_checkpoint_sha256"] == selection["checkpoint_sha256"]
        and cfg["selected_epoch"] == selection["selected_epoch"] and cfg["new_rrf_weight"] == selection["new_rrf_weight"]
        and cfg["allowed_rrf_weights"] == list(constants["GRID"]) and cfg["dev_trial_count"] == 8 and cfg["topk"] == constants["TOPK"]
        and cfg["rank_offset"] == 30 and cfg["incumbent_sha256"] == selection["incumbent_sha256"]
        and all(cfg[k] == selection[k] for k in ("attempted", "applied", "skipped")) and cfg["schedule_max_updates"] == 250, 7)
    require(boot["exports"] == records and boot["checkpoint_sha256"] == selection["checkpoint_sha256"], 7)
    return signature(cfg)


def collect(binding_path, output, include_weights=False, backend=None):
    binding, binding_sha, constants, child_seconds = launch_binding(binding_path)
    reference = f"{KERNEL}/{binding['kernel_version']}"
    output = base.guard_output(output)
    backend = backend if backend is not None else BgeSDK()
    require(backend.status(reference) == "COMPLETE", 4)  # before any download
    entries = backend.list_outputs(reference)
    for name in entries: base.remote_safe(name)
    run = lambda n: RUN + "/" + n
    stopped = [n for n in entries if n == BOOTSTRAP_ERROR or n == run("budget_stop.json")
        or (n.startswith(run("error_rank")) and n.endswith(".json"))]
    require(not stopped, 4)  # budget stop, bootstrap failure or rank error: incomplete, never a negative result
    require(BOOTSTRAP_RECEIPT in entries and all(run(n) in entries for n in METADATA), 3)
    output.mkdir(parents=True, exist_ok=True)
    transfers, reused = 0, 0
    with tempfile.TemporaryDirectory(prefix=".collect_stage_", dir=output) as temporary:
        staging = Path(temporary).resolve(); require(staging.parent == output, 2)
        sources = {}
        def fetch(local, remote):
            nonlocal transfers
            target = base.local_path(staging, local); target.parent.mkdir(parents=True, exist_ok=True)
            backend.download(entries[remote], target); transfers += 1; require(target.is_file(), 3); sources[local] = target
        fetch(BOOTSTRAP_RECEIPT, BOOTSTRAP_RECEIPT)
        for name in METADATA: fetch(name, run(name))  # metadata FIRST
        docs = {n: read(sources[n]) for n in (BOOTSTRAP_RECEIPT, *METADATA)}
        require(docs["completion.json"]["selection_sha256"] == sha(sources["selection.json"]) == docs[BOOTSTRAP_RECEIPT]["selection_sha256"]
            and docs[BOOTSTRAP_RECEIPT]["completion_sha256"] == sha(sources["completion.json"]), 7)
        accepted = metadata_complete(docs, binding, constants, child_seconds)
        fingerprint, weights = None, False
        if accepted:
            require(all(run(n) in entries for n in (*EXPORTS, *SCORES)), 3)
            for name in EXPORTS: fetch(name, run(name))
            for split in ("dev", "test"):
                proof = read(sources[f"{split}_export.json"])
                for key, name in (("source", f"{split}_scores.npz"), ("fused", f"fused_{split}_scores.npz")):
                    fetch(name, run(name)); base.verify(sources[name], proof[key])  # SHA/size anchored by the export record
            fingerprint = exports_complete(sources, docs, binding, constants)
            if include_weights:
                require(run(WEIGHTS) in entries, 3); fetch(WEIGHTS, run(WEIGHTS))
                require(sha(sources[WEIGHTS]) == docs["selection.json"]["checkpoint_sha256"], 7); weights = True
        else:
            # A completed negative result must not carry test exports.
            require(run("test_export.json") not in entries and run("test_scores.npz") not in entries, 7)
        records = {n: base.file_record(p) for n, p in sources.items()}
        proof = {"version": 1, "kind": "ce_bge", "kernel": reference, "remote_status": "COMPLETE", "sdk_version": base.SDK_VERSION,
            "launch_binding_sha256": binding_sha, "child_source_sha256": binding["child_source_sha256"], "plan_sha256": PLAN[1],
            "wrapper_sha256": binding["wrapper_sha256"], "prepared_sha256": binding["prepared_sha256"],
            "accepted": accepted, "selected_epoch": docs["selection.json"]["selected_epoch"],
            "new_rrf_weight": docs["selection.json"]["new_rrf_weight"], "checkpoint_sha256": docs["selection.json"]["checkpoint_sha256"],
            "completion_sha256": records["completion.json"]["sha256"], "selection_sha256": records["selection.json"]["sha256"],
            "files": records, "selected_scoring_config_fingerprint": fingerprint,
            "grid_eligible": accepted, "test_exports_collected": accepted, "weights_requested": include_weights,
            "weights_downloaded": weights, "source_sha256": sha(Path(__file__)), "network_read_only": True,
            "job_launched": False, "model_inference": False, "kaggle_score_claimed": False}
        name = "collection_receipt.json"
        sources[name] = base.local_path(staging, name); sources[name].write_bytes(encoded(proof))
        publish = {**records, name: base.file_record(sources[name])}
        for item, expected in publish.items():  # check EVERY destination before publishing ANY file
            target = base.local_path(output, item)
            if target.exists(): base.verify(target, expected)
        for item, expected in publish.items():
            target = base.local_path(output, item)
            if not base.publish(sources[item], target, expected): reused += 1
    return {"collection_complete": 1, "kernel_version": binding["kernel_version"], "accepted": int(accepted),
        "files": len(records), "transferred_files": transfers, "reused_files": reused,
        "bytes": sum(v["size"] for v in records.values()), "receipt_sha256": sha(output / name)}


def self_test():
    import io
    from unittest.mock import patch
    np = base_np()
    checks = 0
    def fails(fn, code):
        try: fn()
        except Error as error: require(error.code == code)
        else: require(False)
    class Request: pass
    request = output_request(Request, KERNEL + "/5", "next")
    require((request.user_name, request.kernel_slug, request.version_label, request.page_size, request.page_token)
        == ("pure30101", "data304-bge-rerank-20261123", "v5", 20, "next"), 7); checks += 1
    for bad in (KERNEL + "/0", KERNEL + "/latest", "pure30101/data304-dual-continue-20261123/3"):
        fails(lambda: output_request(Request, bad), 2); checks += 1
    class Fake:
        def __init__(self, blobs, status="COMPLETE"): self.blobs, self.state, self.calls, self.refs = blobs, status, [], []
        def status(self, reference): self.refs.append(reference); return self.state
        def list_outputs(self, reference): self.refs.append(reference); return {n: n for n in self.blobs}
        def download(self, item, destination): self.calls.append(item); destination.write_bytes(self.blobs[item])
    with tempfile.TemporaryDirectory(prefix="bge_collect_synthetic_") as temporary:
        root = Path(temporary); (root / "output/kaggle_20261123").mkdir(parents=True)
        for name in (PLAN[0], "collect_kaggle_e5_result.py", PACKAGER):
            (root / name).write_bytes((ROOT / name).read_bytes())
        # The approved child is whatever the binding names: here a FABRICATED fixed child with the real constants.
        child = root / "approved/gpu_ce_bge_rank_fixed.py"; child.parent.mkdir()
        constants = {n: literals(ROOT / "gpu_ce_bge_rank.py")[n] for n in CHILD_CONSTANTS}
        child.write_text("\n".join(f"{k}={v!r}" for k, v in constants.items()) + "\n# synthetic approved child, not executed\n", encoding="utf-8")
        child_sha, plan_bytes = sha(child), (ROOT / PLAN[0]).read_bytes()
        prepared, fingerprint = signature("prepared"), signature("prepared-fingerprint")
        packed = lambda b: base64.b64encode(zlib.compress(b, 9)).decode()
        def load_packager(path=None, **module_changes):
            path = path or root / PACKAGER; module = types.ModuleType("fixture_packager"); module.__file__ = str(path)
            sys.modules[module.__name__] = module
            exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
            for k, v in module_changes.items(): setattr(module, k, v)
            return module
        KMETA = base.sha_bytes((json.dumps(load_packager().kernel_metadata(), sort_keys=True, indent=2) + "\n").encode())
        def write_wrapper(child_bytes=None, plan_override=None, kmeta=None, suffix=b"", packager_path=None, **module_changes):
            data = load_packager(packager_path, **module_changes).wrapper_bytes(child.read_bytes() if child_bytes is None else child_bytes,
                plan_bytes if plan_override is None else plan_override, prepared, fingerprint, signature("decl"), kmeta or KMETA) + suffix
            wrapper = root / "staged/kaggle_bge.py"; wrapper.parent.mkdir(exist_ok=True); wrapper.write_bytes(data)
            return sha(wrapper)
        binding_path = root / "output/kaggle_20261123/bge_launch_binding.json"
        def write_binding(**changes):
            b = {"version": 1, "kind": "ce_bge", "signed_by": "PM", "pm_config_approved": True, "kernel": KERNEL, "kernel_version": 1,
                "child_source_path": "approved/gpu_ce_bge_rank_fixed.py", "child_source_sha256": child_sha, "plan_sha256": PLAN[1],
                "wrapper_path": "staged/kaggle_bge.py", "wrapper_sha256": write_wrapper(), "packager_sha256": sha(root / PACKAGER),
                "kernel_metadata_sha256": KMETA, "prepared_sha256": prepared, "prepared_fingerprint": fingerprint,
                "declaration_sha256": signature("decl"), "created_unix": 1795372000.}
            b.update(changes); binding_path.write_bytes(encoded(b)); return b
        grid, baseline = tuple(constants["GRID"]), constants["BASELINE"]
        tiny = {**constants, "COUNTS": {"dev": 2, "test": 3}}
        identity = {"version": 1, "code_sha256": child_sha, "plan_sha256": PLAN[1], "model": constants["MODEL"],
            "revision": constants["REVISION"], "base_weights_sha256": constants["WEIGHTS_SHA"], "prepared_sha256": prepared,
            "prepared_fingerprint": fingerprint, "tokenizer_proof_sha256": signature("tok"), "incumbent_sha256": signature("inc"),
            "world_size": 2, "effective_queries": 64, "query_batch_attempts": 250, "schedule_max_updates": 250,
            "pairs_per_gpu_microbatch": 8, "accumulation": 32, "eval_pairs_per_gpu_batch": 64, "allowed_rrf_weights": list(grid),
            "torch": "synthetic", "cuda": "synthetic", "pins": {}, "max_seconds": 14100}
        def fixture(gains=None, applied=249, extra=None, drop=(), progress=None):
            gains = gains or {}  # (epoch, weight) -> fused_r10
            history = [{"epoch": e, "new_rrf_weight": w, "fused_r10": gains.get((e, w), baseline), "ce_r10": .5, "ce_r1": .2,
                "coverage": .9} for e in (0, 1) for w in grid]
            best = max(history, key=lambda x: x["fused_r10"]); accepted = best["fused_r10"] > baseline
            weights_bytes = b"synthetic-bge-weights-not-a-model"; checkpoint = base.sha_bytes(weights_bytes)
            selection = {"selected_epoch": best["epoch"], "accepted": accepted, "baseline_r10": baseline, "history": history, "best": best,
                "checkpoint_sha256": checkpoint, "updates": applied, "attempted": 250, "applied": applied, "skipped": 250 - applied,
                "schedule_max_updates": 250, "new_rrf_weight": best["new_rrf_weight"], "audit_used": False, "test_tuning": False,
                "selection_biased_dev": True, "identity": identity, "incumbent_sha256": identity["incumbent_sha256"]}
            run_files = {"selection.json": encoded(selection), "identity.json": encoded(identity),
                "progress.json": encoded(progress or {"cursor": 250, "phase": "done", "elapsed": 1., "attempted": 250, "applied": applied,
                    "skipped": 250 - applied, "consecutive_skips": 0}),
                "budget_estimate.json": encoded({"accepted": True}),
                "reset_receipt.json": encoded({"benchmark_discarded": True, "identity_fingerprint": signature(identity)}),
                "runtime_budget.json": encoded({"identity_fingerprint": signature(identity), "elapsed": 1.}),
                "best_model.pt": weights_bytes, "last.pt": b"never-collected", "best_dev.npz": b"never-collected"}
            run_files["completion.json"] = encoded({"identity": identity, "selection_sha256": base.sha_bytes(run_files["selection.json"]),
                "accepted": accepted, "elapsed": 1.})
            boot = {"child_sha256": child_sha, "plan_sha256": PLAN[1], "packager_sha256": sha(root / PACKAGER),
                "wrapper_sha256": json.loads(binding_path.read_bytes())["wrapper_sha256"], "kernel_metadata_sha256": KMETA,
                "prepared_sha256": prepared, "prepared_fingerprint": fingerprint, "declaration_sha256": signature("decl"),
                "private_required": True, "gpu_count": 2, "process_returncode": 0, "accepted": accepted,
                "completion_sha256": base.sha_bytes(run_files["completion.json"]), "selection_sha256": base.sha_bytes(run_files["selection.json"])}
            if accepted:
                cfg = {"kind": "ce_bge_fixed_rrf_addition", "version": 1, "model": constants["MODEL"], "revision": constants["REVISION"],
                    "base_weights_sha256": constants["WEIGHTS_SHA"], "code_sha256": child_sha, "plan_sha256": PLAN[1],
                    "prepared_sha256": prepared, "prepared_fingerprint": fingerprint, "incumbent_sha256": identity["incumbent_sha256"],
                    "selected_epoch": best["epoch"], "selected_checkpoint_sha256": checkpoint,
                    "selection_receipt_sha256": base.sha_bytes(run_files["selection.json"]), "new_rrf_weight": best["new_rrf_weight"],
                    "allowed_rrf_weights": list(grid), "dev_trial_count": 8, "rank_offset": 30, "topk": 50,
                    "attempted": 250, "applied": applied, "skipped": 250 - applied, "schedule_max_updates": 250}
                exports = {}
                for split, count in (("dev", 2), ("test", 3)):  # tiny synthetic row counts (COUNTS patched below)
                    for prefix, width, kind in (("", 50, cfg["kind"]), ("fused_", 600, "ce_bge_fixed_rrf_fused")):
                        buffer = io.BytesIO()
                        np.savez(buffer, pool=np.zeros((count, width), np.int32), scores=np.zeros((count, width), np.float32),
                            query_ids=np.array([f"synthetic_{i}" for i in range(count)]), model_sha256=np.array(checkpoint),
                            checkpoint_sha256=np.array(checkpoint), data_hashes_json=np.array("{}"),
                            scoring_config_json=np.array(json.dumps({**cfg, "kind": kind}, sort_keys=True)))
                        run_files[f"{prefix}{split}_scores.npz"] = buffer.getvalue()
                    run_files[f"{split}_export.json"] = encoded({"source": {"size": len(run_files[f"{split}_scores.npz"]),
                        "sha256": base.sha_bytes(run_files[f"{split}_scores.npz"])}, "fused": {"size": len(run_files[f"fused_{split}_scores.npz"]),
                        "sha256": base.sha_bytes(run_files[f"fused_{split}_scores.npz"])}, "scoring_config": cfg, "test_labels_used": False})
                    exports[f"{split}_scores.npz"] = json.loads(run_files[f"{split}_export.json"])["source"]
                    exports[f"fused_{split}_scores.npz"] = json.loads(run_files[f"{split}_export.json"])["fused"]
                boot.update(exports=exports, checkpoint_sha256=checkpoint)
            blobs = {RUN + "/" + n: b for n, b in run_files.items() if n not in drop}
            blobs[BOOTSTRAP_RECEIPT] = encoded(boot)
            blobs.update(extra or {})
            return blobs
        # Tiny synthetic row counts in the fabricated child; its SHA stands in for the approved pin in this sandbox.
        child.write_text(child.read_text(encoding="utf-8").replace(repr(constants["COUNTS"]), repr(tiny["COUNTS"])), encoding="utf-8")
        child_sha = sha(child); identity["code_sha256"] = child_sha
        with patch(__name__ + ".ROOT", root), patch.object(base, "ROOT", root), \
             patch(__name__ + ".APPROVED_CHILD", ("approved/gpu_ce_bge_rank_fixed.py", child_sha)):
            write_binding(child_source_sha256=child_sha)
            b, bsha, consts, seconds = launch_binding(binding_path)
            require(b["kernel_version"] == 1 and consts["COUNTS"] == tiny["COUNTS"] and seconds == 14100, 7); checks += 1
            fresh = lambda: root / "output/kaggle_20261123/collected" / f"case{checks}"
            # ---- accepted: metadata first, then anchored exports; no weights by default
            gain = {(1, 2.): baseline + .01, (1, 4.): baseline + .01}  # tie: earliest (1, 2.) must win
            api = Fake(fixture(gain)); out = fresh(); result = collect(binding_path, out, backend=api)
            order = [c.split("/")[-1] for c in api.calls]
            proof = read(out / "collection_receipt.json")
            require(result["accepted"] == 1 and api.refs == [KERNEL + "/1"] * 2 and order[:8] == [BOOTSTRAP_RECEIPT, *METADATA]
                and set(order) == {BOOTSTRAP_RECEIPT, *METADATA, *EXPORTS, *SCORES} and "best_model.pt" not in order
                and proof["new_rrf_weight"] == 2. and proof["selected_epoch"] == 1 and proof["grid_eligible"] is True
                and proof["weights_downloaded"] is False and proof["selected_scoring_config_fingerprint"] is not None, 7); checks += 1
            again = Fake(fixture(gain)); collect(binding_path, out, backend=again); checks += 1  # identical files reused
            api_w = Fake(fixture(gain)); out_w = fresh(); collect(binding_path, out_w, include_weights=True, backend=api_w)
            require(read(out_w / "collection_receipt.json")["weights_downloaded"] is True and (out_w / WEIGHTS).is_file(), 7); checks += 1
            # ---- rejected: normal metadata-only receipt, even with --include-weights
            api_r = Fake(fixture()); out_r = fresh(); collect(binding_path, out_r, include_weights=True, backend=api_r)
            proof_r = read(out_r / "collection_receipt.json")
            require({c.split("/")[-1] for c in api_r.calls} == {BOOTSTRAP_RECEIPT, *METADATA} and proof_r["accepted"] is False
                and proof_r["grid_eligible"] is False and proof_r["weights_downloaded"] is False
                and proof_r["selected_scoring_config_fingerprint"] is None, 7); checks += 1
            # ---- incomplete / stopped runs fail (4), never a negative result
            for extra in ({BOOTSTRAP_ERROR: b"{}"}, {RUN + "/budget_stop.json": b"{}"}, {RUN + "/error_rank1.json": b"{}"}):
                fails(lambda: collect(binding_path, fresh(), backend=Fake(fixture(extra=extra))), 4); checks += 1
            fails(lambda: collect(binding_path, fresh(), backend=Fake(fixture(), status="RUNNING")), 4); checks += 1
            for progress in ({"cursor": 249, "phase": "done", "elapsed": 1., "attempted": 249, "applied": 249, "skipped": 0, "consecutive_skips": 0},
                    {"cursor": 250, "phase": "export", "elapsed": 1., "attempted": 250, "applied": 249, "skipped": 1, "consecutive_skips": 0},
                    {"cursor": 250, "phase": "done", "elapsed": 1., "attempted": 250, "applied": 249, "skipped": 1, "consecutive_skips": 8}):
                fails(lambda: collect(binding_path, fresh(), backend=Fake(fixture(progress=progress))), 4); checks += 1
            fails(lambda: collect(binding_path, fresh(), backend=Fake(fixture(drop=("completion.json",)))), 3); checks += 1
            fails(lambda: collect(binding_path, fresh(), backend=Fake(fixture(gain, drop=("fused_test_scores.npz",)))), 3); checks += 1
            # ---- metadata integrity: tampered docs (and consistently re-anchored ones) reject
            def tampered(name, mutate, gains=None):
                blobs = fixture(gains); key = BOOTSTRAP_RECEIPT if name == BOOTSTRAP_RECEIPT else RUN + "/" + name
                body = json.loads(blobs[key]); mutate(body); blobs[key] = encoded(body); return blobs
            for name, mutate in (("identity.json", lambda d: d.__setitem__("code_sha256", signature("x"))),
                    ("identity.json", lambda d: d.__setitem__("max_seconds", 14400)),
                    ("progress.json", lambda d: d.update(applied=248, skipped=2)),  # complete sum, but != selection.applied
                    ("budget_estimate.json", lambda d: d.__setitem__("accepted", False)),
                    ("reset_receipt.json", lambda d: d.__setitem__("benchmark_discarded", False)),
                    ("runtime_budget.json", lambda d: d.__setitem__("identity_fingerprint", signature("x"))),
                    (BOOTSTRAP_RECEIPT, lambda d: d.__setitem__("wrapper_sha256", signature("x"))),
                    (BOOTSTRAP_RECEIPT, lambda d: d.__setitem__("child_sha256", signature("x"))),
                    (BOOTSTRAP_RECEIPT, lambda d: d.__setitem__("plan_sha256", signature("x"))),
                    (BOOTSTRAP_RECEIPT, lambda d: d.__setitem__("process_returncode", 1)),
                    (BOOTSTRAP_RECEIPT, lambda d: d.__setitem__("completion_sha256", signature("x"))),
                    ("completion.json", lambda d: d.__setitem__("accepted", True)),
                    ("selection.json", lambda d: d.__setitem__("accepted", True))):  # selection edit breaks the hash chain
                fails(lambda: collect(binding_path, fresh(), backend=Fake(tampered(name, mutate))), 7); checks += 1
            # Selection rules, with the completion/bootstrap chain consistently re-anchored so only the rule rejects.
            def rechained(change_selection, gains=None):
                blobs = fixture(gains); key = RUN + "/selection.json"
                selection = json.loads(blobs[key]); change_selection(selection); blobs[key] = encoded(selection)
                completion = json.loads(blobs[RUN + "/completion.json"]); completion["selection_sha256"] = base.sha_bytes(blobs[key])
                blobs[RUN + "/completion.json"] = encoded(completion)
                boot = json.loads(blobs[BOOTSTRAP_RECEIPT]); boot.update(selection_sha256=base.sha_bytes(blobs[key]),
                    completion_sha256=base.sha_bytes(blobs[RUN + "/completion.json"])); blobs[BOOTSTRAP_RECEIPT] = encoded(boot)
                return blobs
            def later_tie(s):
                s["best"] = s["history"][7]; s["selected_epoch"], s["new_rrf_weight"] = 1, 4.
            for change in (later_tie, lambda s: s["history"].reverse(), lambda s: s["history"].pop(),
                    lambda s: s["history"][4].__setitem__("fused_r10", baseline - .001),  # weight-0 trial must reproduce baseline
                    lambda s: s.__setitem__("skipped", 2), lambda s: s.__setitem__("schedule_max_updates", 750),
                    lambda s: s.__setitem__("attempted", 750), lambda s: s.__setitem__("test_tuning", True),
                    lambda s: s.__setitem__("baseline_r10", .711)):
                fails(lambda: collect(binding_path, fresh(), backend=Fake(rechained(change, gain))), 7); checks += 1
            # Weight-0 rule ALONE: rejected run (no exports), best trial unchanged, one weight-0 trial off baseline.
            fails(lambda: collect(binding_path, fresh(), backend=Fake(rechained(
                lambda s: s["history"][4].__setitem__("fused_r10", baseline - .001)))), 7); checks += 1
            # ---- export integrity: corrupt NPZ bytes, config drift, wrong fused kind, wrong shape
            blobs = fixture(gain); blobs[RUN + "/fused_dev_scores.npz"] = b"corrupt"
            fails(lambda: collect(binding_path, fresh(), backend=Fake(blobs)), 7); checks += 1
            def rewritten_fused(kind=None, scores_value=0., reanchor=True):
                blobs = fixture(gain); key = RUN + "/fused_dev_scores.npz"
                with np.load(io.BytesIO(blobs[key]), allow_pickle=False) as z: arrays = {k: z[k] for k in z.files}
                cfg = json.loads(str(arrays["scoring_config_json"]))
                if kind: cfg["kind"] = kind
                arrays.update(scoring_config_json=np.array(json.dumps(cfg, sort_keys=True)),
                    scores=np.full(arrays["scores"].shape, scores_value, np.float32))
                buffer = io.BytesIO(); np.savez(buffer, **arrays); blobs[key] = buffer.getvalue()
                if reanchor:  # export record AND bootstrap exports consistently re-signed
                    record = {"size": len(blobs[key]), "sha256": base.sha_bytes(blobs[key])}
                    proof = json.loads(blobs[RUN + "/dev_export.json"]); proof["fused"] = record; blobs[RUN + "/dev_export.json"] = encoded(proof)
                    boot = json.loads(blobs[BOOTSTRAP_RECEIPT]); boot["exports"]["fused_dev_scores.npz"] = record
                    blobs[BOOTSTRAP_RECEIPT] = encoded(boot)
                return blobs
            fails(lambda: collect(binding_path, fresh(), backend=Fake(rewritten_fused(scores_value=1., reanchor=False))), 7); checks += 1  # valid NPZ != record
            fails(lambda: collect(binding_path, fresh(), backend=Fake(rewritten_fused(kind="ce_bge_fixed_rrf_addition"))), 7); checks += 1  # wrong fused kind
            collect(binding_path, fresh(), backend=Fake(rewritten_fused(scores_value=1.))); checks += 1  # consistent re-anchor of valid bytes passes
            for name, mutate in (("test_export.json", lambda d: d["scoring_config"].__setitem__("new_rrf_weight", 4.)),
                    ("dev_export.json", lambda d: d.__setitem__("test_labels_used", True))):
                fails(lambda: collect(binding_path, fresh(), backend=Fake(tampered(name, mutate, gain))), 7); checks += 1
            # ---- launch binding: exact keys, version, approval, pins, wrapper/child/plan/packager identities
            for change in ({"kernel_version": 0}, {"kernel_version": True}, {"kernel_version": "latest"}, {"kernel": "pure30101/other-bge"},
                    {"signed_by": "agent"}, {"pm_config_approved": False}, {"plan_sha256": signature("x")},
                    {"child_source_sha256": signature("x")}, {"wrapper_sha256": signature("x")}, {"packager_sha256": signature("x")},
                    {"prepared_sha256": signature("x")}, {"prepared_fingerprint": signature("x")}, {"kernel_metadata_sha256": signature("x")},
                    {"declaration_sha256": signature("x")}):
                write_binding(**{"child_source_sha256": child_sha, **change})
                fails(lambda: launch_binding(binding_path), 7); checks += 1
            write_binding(child_source_sha256=child_sha, child_source_path="approved/missing.py"); fails(lambda: launch_binding(binding_path), 3); checks += 1
            old_child = root / "approved/old_child.py"; old_child.write_text(child.read_text(encoding="utf-8") + "# pre-fix child\n", encoding="utf-8")
            b = write_binding(child_source_sha256=sha(old_child), child_source_path="approved/old_child.py")
            b["wrapper_sha256"] = write_wrapper(child_bytes=old_child.read_bytes())  # wrapper genuinely built for the old child
            binding_path.write_bytes(encoded(b))
            fails(lambda: launch_binding(binding_path), 7); checks += 1  # self-consistent wrapper+child, but not the approved child
            write_wrapper()
            body = write_binding(child_source_sha256=child_sha); body.pop("created_unix"); binding_path.write_bytes(encoded(body))
            fails(lambda: launch_binding(binding_path), 7); checks += 1
            # CL1: the wrapper must be EXACTLY what the reviewed packager builds; each variant is otherwise self-consistent.
            for override in ({"suffix": b"\n# arbitrary appended bootstrap body\nprint(1)\n"}, {"CHILD_SECONDS": 14400},
                    {"OUTER_SECONDS": 14700}, {"MODEL": "other/model"}, {"child_bytes": b"other child"}, {"plan_override": b"other plan"}):
                b = write_binding(child_source_sha256=child_sha); b["wrapper_sha256"] = write_wrapper(**override); binding_path.write_bytes(encoded(b))
                fails(lambda: launch_binding(binding_path), 7); checks += 1
            # Kernel metadata SHA consistent between binding and wrapper, but not the packager's kernel_metadata().
            b = write_binding(child_source_sha256=child_sha, kernel_metadata_sha256=signature("other-metadata"))
            b["wrapper_sha256"] = write_wrapper(kmeta=signature("other-metadata")); binding_path.write_bytes(encoded(b))
            fails(lambda: launch_binding(binding_path), 7); checks += 1
            # Arbitrary packager: edited bytes (binding re-signed to it) and the reviewer's combined probe.
            original_packager = (root / PACKAGER).read_bytes()
            (root / PACKAGER).write_bytes(original_packager + b"\n# unreviewed edit\n")
            b = write_binding(child_source_sha256=child_sha, packager_sha256=sha(root / PACKAGER))
            b["wrapper_sha256"] = write_wrapper(suffix=b"\n# probe body\n", CHILD_SECONDS=14400); binding_path.write_bytes(encoded(b))
            fails(lambda: launch_binding(binding_path), 7); checks += 1  # reviewer probe: edited packager + edited body + 14400 cap
            b["packager_sha256"] = APPROVED_PACKAGER_SHA; binding_path.write_bytes(encoded(b))
            fails(lambda: launch_binding(binding_path), 7); checks += 1  # pinned SHA named, but the file on disk is edited
            fails(approved_packager, 7); checks += 1
            (root / PACKAGER).write_bytes(original_packager)
            write_binding(child_source_sha256=child_sha); launch_binding(binding_path); checks += 1  # exact reviewed build passes
            # CL1b: the genuine wrapper built in ANOTHER process (different string-hash seed) must pass.
            import os, subprocess
            builder = ("import json,sys,types;from pathlib import Path\n"
                "p=Path(sys.argv[1]);m=types.ModuleType('fixture_packager');m.__file__=str(p);sys.modules[m.__name__]=m\n"
                "exec(compile(p.read_bytes(),str(p),'exec'),m.__dict__)\n"
                "a=json.loads(Path(sys.argv[2]).read_text())\n"
                "Path(sys.argv[3]).write_bytes(m.wrapper_bytes(Path(a['child']).read_bytes(),Path(a['plan']).read_bytes(),"
                "a['prepared'],a['fingerprint'],a['declaration'],a['kmeta']))\n")
            args_file = root / "builder_args.json"
            args_file.write_text(json.dumps({"child": str(child), "plan": str(root / PLAN[0]), "prepared": prepared,
                "fingerprint": fingerprint, "declaration": signature("decl"), "kmeta": KMETA}), encoding="utf-8")
            built = {}
            for seed in ("1", "2", "3", "4"):
                target = root / f"wrapper_seed{seed}.py"
                subprocess.run([sys.executable, "-I", "-B", "-c", builder, str(root / PACKAGER), str(args_file), str(target)],
                    env={**os.environ, "PYTHONHASHSEED": seed}, check=True, capture_output=True, timeout=120)
                built[seed] = target.read_bytes()
            require(len(set(built.values())) > 1, 7)  # the regression is real: raw bytes differ across seeds
            line_diffs = {i for a in built.values() for b in built.values()
                for i, (x, y) in enumerate(zip(a.split(b"\n"), b.split(b"\n"))) if x != y}
            require(all(a.split(b"\n")[i].startswith(b"PREPARED_FILES=") for a in built.values() for i in line_diffs), 7)
            for seed, data in built.items():  # binding FIRST (it rebuilds the wrapper), then the cross-process bytes
                b = write_binding(child_source_sha256=child_sha); (root / "staged/kaggle_bge.py").write_bytes(data)
                require(sha(root / "staged/kaggle_bge.py") == base.sha_bytes(data), 7); b["wrapper_sha256"] = base.sha_bytes(data)
                binding_path.write_bytes(encoded(b)); launch_binding(binding_path); checks += 1  # every seed passes
            genuine = built["1"].decode("utf-8")
            line = next(l for l in genuine.split("\n") if l.startswith("PREPARED_FILES="))
            files_value = load_packager().PREPARED_FILES
            for variant in (genuine.replace(line, "PREPARED_FILES=" + repr(set(sorted(files_value)[:-1]))),  # missing a file
                    genuine.replace(line, "PREPARED_FILES=" + repr(files_value | {"extra.npz"})),  # extra file
                    genuine.replace(line, "PREPARED_FILES=" + repr(sorted(files_value))),  # list, not a set
                    genuine.replace(line, line + "; CHILD_SECONDS=14400"),  # second statement on the line
                    genuine.replace(line, line + "\n" + line),  # duplicate assignment line
                    genuine + "\nPREPARED_FILES=" + repr(files_value) + "\n",  # later re-assignment
                    genuine + "\ndef f():\n    PREPARED_FILES=set()\n",  # nested assignment
                    genuine + "\n# appended body\n",  # body tamper elsewhere
                    genuine.replace("CHILD_SECONDS=14100", "CHILD_SECONDS=14400")):  # cap
                b = write_binding(child_source_sha256=child_sha)  # FIRST: it rebuilds the wrapper
                (root / "staged/kaggle_bge.py").write_bytes(variant.encode("utf-8")); b["wrapper_sha256"] = sha(root / "staged/kaggle_bge.py")
                binding_path.write_bytes(encoded(b)); fails(lambda: launch_binding(binding_path), 7); checks += 1
            fails(lambda: canonical_wrapper(b"\xff\xfe not utf-8", files_value), 7); checks += 1
            write_binding(child_source_sha256=child_sha)
            fails(lambda: launch_binding(root / "outside.json"), 2); checks += 1
            # ---- destination conflict preserved; output root refused
            conflict = fresh(); conflict.mkdir(parents=True); (conflict / "selection.json").write_bytes(b"different-existing")
            fails(lambda: collect(binding_path, conflict, backend=Fake(fixture(gain))), 7)
            require((conflict / "selection.json").read_bytes() == b"different-existing", 7); checks += 1
            fails(lambda: collect(binding_path, root / "output/kaggle_20261123", backend=Fake(fixture(gain))), 2); checks += 1
    print(json.dumps({"self_test_passed": 1, "checks": checks, "network_executed": 0}), flush=True)


def main(argv=None):
    parser = base.NumericParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True, parser_class=base.NumericParser)
    p = sub.add_parser("collect"); p.add_argument("--launch-binding", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, default=ROOT / "output/kaggle_20261123/collected/bge_rerank")
    p.add_argument("--include-weights", action="store_true")
    p = sub.add_parser("check-binding"); p.add_argument("--launch-binding", type=Path, required=True)
    sub.add_parser("self-test")
    try:
        args = parser.parse_args(argv)
        if args.command == "self-test": self_test()
        elif args.command == "check-binding":
            b, digest_value, _, seconds = launch_binding(args.launch_binding)
            print(json.dumps({"binding_valid": 1, "kernel_version": b["kernel_version"], "binding_sha256": digest_value,
                "child_seconds": seconds}, sort_keys=True), flush=True)
        else: print(json.dumps(collect(args.launch_binding, args.output_dir, args.include_weights), sort_keys=True), flush=True)
        return 0
    except KeyboardInterrupt: print('{"interrupted":1}'); return 130
    except BaseException as error:
        code = getattr(error, "code", 1)
        if type(code) is not int or code <= 0 or code > 255: code = 1
        print(json.dumps({"error_code": code, "error_type": type(error).__name__}), flush=True); return code


if __name__ == "__main__": sys.exit(main())
