"""Read-only selective collection of the PM-launched dual CONTINUATION kernel, after COMPLETE.

    python -B collect_kaggle_dual_continue_result.py collect --launch-receipt R [--consumer-files]
        [--output-dir output/kaggle_20261123/collected/e5_dual_continue]
    python -B collect_kaggle_dual_continue_result.py self-test

The kernel VERSION is never guessed: it comes only from the PM-signed local launch receipt
(schema LAUNCH_KEYS below) for the fixed kernel pure30101/data304-dual-continue-20261123.
No latest-version or other-kernel fallback. Reuses the frozen collect_kaggle_e5_result.py
(f98cfc8c) OfficialSDK/path guard/verify/atomic publish helpers unchanged.
Always (small metadata): selection, manifest, identity, plan, parent_receipt, environment,
progress, warmstart_comparison, benchmark, budget_estimate, negative_pool.json.
Accepted only: dev/test_pool_scores.npz, dev/test_export.json, best_dev.npy.
--consumer-files (accepted only, explicit PM opt-in): the extra files the frozen consumer
gpu_dual_continue_fusion.py REQUIRED list byte-checks (best_products.npy, warm_fit.npy,
negative_pool.npz and the best_encoder.pt WEIGHTS). Never last.pt, tokens, eval caches,
reviews or logs. Rejected completed runs are metadata-only and marked grid-ineligible.
Errors: 2 CLI/path, 3 missing, 4 incomplete/conflicting destination, 7 integrity.
"""
from __future__ import annotations

import argparse
import ast
import json
import math
from pathlib import Path
import sys
import tempfile

sys.dont_write_bytecode = True
import collect_kaggle_e5_result as base
from gpu_experiment import signature

Error, require, sha, encoded, read, valid_sha = base.Error, base.require, base.sha, base.encoded, base.read, base.valid_sha
ROOT = Path(__file__).resolve().parent
KERNEL = "pure30101/data304-dual-continue-20261123"
PREFIX = "e5_dual_continue"
BASE_COLLECTOR_SHA = "f98cfc8c7da64f1b39693337d007f6ce173fab81e493a5718c18d09222853e3e"
CHILD = ("gpu_e5_dual_continue.py", "d7b44384521a9118a8b897538d57e33979de804fe9470a26712456ab3177fad9")
PLAN = ("GPU_E5_DUAL_CONTINUE_PLAN.json", "369de5379750d5515ad9dbc9e272c5dfc079829c829504f0506ada8952e6f5b1")
CORE = ("gpu_e5_dual.py", "ae389ddf8688de681c15f519a793abdddd1b15405858186699c272bf3161c928")
CONSUMER = "gpu_dual_continue_fusion.py"
PARENT_KERNEL, PARENT_VERSION = "pure30101/data304-private-e5-dual-20261123", 3
PARENT_PLAN_SHA = "b718d280b6992862aa095cd0514d0ae8edfdcfda38f5ecd3f7168ef161f06079"
INPUT_FINGERPRINT = "5045d483c646806337cfd67950e60d446738384043b62db94448cc3e6233d271"
INPUT_MANIFEST_SHA = "56d7ba8bad7f88a61b785dc4349f5d6cd487d26a7147c750f47eba698ace3d65"
TRAINING = {"epochs": 2, "attempts": 500, "batch": 64, "microbatch": 16, "gpus": 2, "precision": "fp16",
    "encode_order": "all query microbatches then positive+negative document microbatches", "lr": 1e-5,
    "weight_decay": .01, "warmup": 25, "temperature": .03, "reverse_weight": .25, "clip_norm": 1., "replay_tolerance": 1e-5}
LAUNCH_KEYS = {"version", "kind", "signed_by", "kernel", "kernel_version", "child_source_sha256", "plan_sha256",
    "core_sha256", "wrapper_path", "wrapper_sha256", "parent_kernel", "parent_version",
    "parent_selection_sha256", "parent_manifest_sha256", "created_unix"}
BOOTSTRAP = base.BOOTSTRAP
METADATA = ("identity.json", "plan.json", "parent_receipt.json", "environment.json", "progress.json",
    "warmstart_comparison.json", "benchmark.json", "budget_estimate.json", "negative_pool.json")
ACCEPTED = ("dev_pool_scores.npz", "test_pool_scores.npz", "dev_export.json", "test_export.json", "best_dev.npy")
CONSUMER_ALLOWED = ("best_products.npy", "warm_fit.npy", "negative_pool.npz", "best_encoder.pt")
NEVER = ("last.pt", "budget_stop.json", "error.json")
METRICS = base.METRICS


def pins():
    """Raw local source/plan/core bytes, the frozen base collector, and the consumer's REQUIRED list."""
    for name, value in (CHILD, PLAN, CORE, ("collect_kaggle_e5_result.py", BASE_COLLECTOR_SHA)):
        require((ROOT / name).is_file() and sha(ROOT / name) == value, 7)
    tree = ast.parse((ROOT / CONSUMER).read_text(encoding="utf-8"))
    found = [ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
        and any(getattr(t, "id", None) == "REQUIRED" for t in n.targets)]
    require(len(found) == 1, 7)
    extra = tuple(n for n in found[0] if n not in (*BOOTSTRAP, *METADATA, *ACCEPTED))
    require(set(extra) <= set(CONSUMER_ALLOWED), 7)  # consumer may never pull last.pt/tokens/logs
    return extra


def launch_receipt(path):
    path = base.guard_output(path); require(path.is_file(), 3)
    receipt = read(path); wrapper = (ROOT / str(receipt.get("wrapper_path", ""))).resolve()
    require(set(receipt) == LAUNCH_KEYS and receipt["version"] == 1 and receipt["kind"] == "e5_dual_continue"
        and receipt["signed_by"] == "PM" and receipt["kernel"] == KERNEL
        and type(receipt["kernel_version"]) is int and receipt["kernel_version"] > 0
        and receipt["child_source_sha256"] == CHILD[1] and receipt["plan_sha256"] == PLAN[1] and receipt["core_sha256"] == CORE[1]
        and receipt["parent_kernel"] == PARENT_KERNEL and receipt["parent_version"] == PARENT_VERSION
        and all(valid_sha(receipt[k]) for k in ("wrapper_sha256", "parent_selection_sha256", "parent_manifest_sha256"))
        and type(receipt["created_unix"]) in (int, float) and math.isfinite(receipt["created_unix"]), 7)
    require(wrapper.is_relative_to(ROOT) and wrapper.is_file(), 3)
    lines = wrapper.read_text(encoding="utf-8").splitlines()
    require(sha(wrapper) == receipt["wrapper_sha256"]
        and f"PARENT_SELECTION_SHA = {receipt['parent_selection_sha256']!r}" in lines
        and f"PARENT_MANIFEST_SHA = {receipt['parent_manifest_sha256']!r}" in lines
        and f"PARENT_CODE_SHA = {CORE[1]!r}" in lines, 7)
    return receipt, sha(path)


def output_request(request_type, reference, token=None):
    owner, slug, version = reference.split("/")
    require(f"{owner}/{slug}" == KERNEL and version.isdigit() and int(version) > 0, 2)
    request = request_type()
    request.user_name, request.kernel_slug, request.version_label, request.page_size = owner, slug, "v" + version, 20
    if token: request.page_token = token
    return request


class ContinuationSDK(base.OfficialSDK):
    """Frozen OfficialSDK status/download; listing restricted to the receipt's exact kernel version."""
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
        return entries


def valid_metrics(value):
    return isinstance(value, dict) and set(value) == set(METRICS) and all(type(value[n]) in (int, float)
        and not isinstance(value[n], bool) and math.isfinite(value[n]) and 0 <= value[n] <= 1 for n in METRICS)


def producer_complete(selection, manifest, docs, receipt, local_plan):
    """Actual continuation-writer contract (2 epochs, 500 attempts), not the parent 750 schema."""
    files, progress, identity = manifest["files"], docs["progress.json"], docs["identity.json"]
    require(not any(n in files for n in ("budget_stop.json", "error.json")), 4)  # stopped or failed run
    require(progress["phase"] == "done" and type(progress["epoch"]) is int and progress["epoch"] == manifest["epoch"] == 2
        and progress["cursor"] == 16000 and progress["attempted"] == 500
        and all(type(progress[k]) is int and progress[k] >= 0 for k in ("applied", "skipped"))
        and progress["applied"] + progress["skipped"] == 500 and manifest["step"] == progress["applied"], 4)
    history = selection["history"]
    require(isinstance(history, list) and len(history) == 3 and all(valid_metrics(h) for h in history), 7)
    chosen = max(range(3), key=lambda i: history[i]["pool_r10"])  # earliest strict maximum
    require(type(selection["selected_epoch"]) is int and selection["selected_epoch"] == chosen
        and selection["accepted"] is (chosen > 0 and history[chosen]["pool_r10"] > history[0]["pool_r10"])
        and selection["audit_used"] is False and selection["selection_biased_dev"] is True
        and type(selection["fixed_schedule_updates"]) is int and selection["fixed_schedule_updates"] == 500
        and selection["best"] == {"epoch": chosen, **history[chosen], "checkpoint_sha256": selection["checkpoint_sha256"]}
        and valid_sha(selection["checkpoint_sha256"]) and files["best_encoder.pt"]["sha256"] == selection["checkpoint_sha256"]
        and selection["identity"] == identity and selection["warmstart_parity_sha256"] == files["warmstart_comparison.json"]["sha256"], 7)
    parent = identity["parent"]
    require(identity["version"] == 1 and identity["kind"] == "e5_dual_continue_gradcache"
        and identity["code_sha256"] == CHILD[1] and identity["plan_sha256"] == PLAN[1] and identity["core_sha256"] == CORE[1]
        and identity["input_fingerprint"] == INPUT_FINGERPRINT and identity["input_manifest_sha256"] == INPUT_MANIFEST_SHA
        and identity["training"] == TRAINING and valid_sha(identity["public_config_sha256"])
        and docs["parent_receipt.json"] == parent and docs["plan.json"] == local_plan
        and parent["source_sha256"] == CORE[1] and parent["plan_sha256"] == PARENT_PLAN_SHA
        and parent["selection_sha256"] == receipt["parent_selection_sha256"]
        and parent["manifest_sha256"] == receipt["parent_manifest_sha256"]
        and all(valid_sha(parent[k]) for k in ("checkpoint_sha256", "products_sha256", "dev_sha256", "identity_sha256", "parity_sha256"))
        and parent["input_fingerprint"] == INPUT_FINGERPRINT and parent["selected_epoch"] in (1, 2, 3), 7)
    warm, mining = docs["warmstart_comparison.json"], docs["negative_pool.json"]
    bench, budget, environment = docs["benchmark.json"], docs["budget_estimate.json"], docs["environment.json"]
    require(warm["version"] == 1 and warm["accepted"] is True and warm["parent"] == parent
        and warm["identity_fingerprint"] == signature(identity) and warm["fresh_metrics"] == history[0]
        and all(valid_metrics(warm[k]) for k in ("saved_parent_metrics", "fresh_query_parent_product_metrics", "fresh_metrics"))
        and mining["identity"] == signature(identity) and mining["products_sha256"] == parent["products_sha256"]
        and mining["file"] == files["negative_pool.npz"] and mining["fit"] == files["warm_fit.npy"]
        and bench["identity"] == signature(identity) and bench["discarded"] is True
        and bench["pristine_parameter_hash"] == bench["restored_parameter_hash"] and len(bench["seconds"]) == 3
        and budget["accepted"] is True and len(environment["gpus"]) == 2 and all("T4" in g for g in environment["gpus"]), 7)
    return chosen


def export_proof(sources, selection, receipt):
    import numpy as np
    configs = []
    for split in ("dev", "test"):
        with np.load(sources[f"{split}_pool_scores.npz"], allow_pickle=False) as z:  # string members only
            cfg = json.loads(str(z["scoring_config_json"])); checkpoint = str(z["checkpoint_sha256"])
            require(str(z["model_sha256"]) == checkpoint == selection["checkpoint_sha256"], 7)
        export = read(sources[f"{split}_export.json"])
        require(export["scoring_config"] == cfg and export["checkpoint_sha256"] == checkpoint
            and export["file"] == base.file_record(sources[f"{split}_pool_scores.npz"]) and export["test_labels_used"] is False, 7)
        configs.append(cfg)
    cfg = configs[0]
    require(configs[0] == configs[1] and cfg["kind"] == "e5_dual_continue_gradcache" and cfg["code_sha256"] == CHILD[1]
        and cfg["plan_sha256"] == PLAN[1] and cfg["core_sha256"] == CORE[1] and cfg["parent"] == selection["identity"]["parent"]
        and cfg["selected_epoch"] == selection["selected_epoch"] and cfg["selected_checkpoint_sha256"] == selection["checkpoint_sha256"]
        and cfg["selection_receipt_sha256"] == sha(sources["selection.json"])
        and cfg["warmstart_parity_sha256"] == selection["warmstart_parity_sha256"]
        and cfg["training_config_sha256"] == signature(TRAINING) and cfg["input_fingerprint"] == INPUT_FINGERPRINT, 7)
    return signature(cfg)


def collect(receipt_path, output, consumer_files=False, backend=None):
    receipt, receipt_sha = launch_receipt(receipt_path); extra = pins()
    local_plan = json.loads((ROOT / PLAN[0]).read_text(encoding="utf-8"))
    reference = f"{KERNEL}/{receipt['kernel_version']}"
    output = base.guard_output(output)
    backend = backend if backend is not None else ContinuationSDK()
    require(backend.status(reference) == "COMPLETE", 4)  # before any download
    entries = backend.list_outputs(reference)
    for name in entries: base.remote_safe(name)
    remote = lambda name: PREFIX + "/" + name
    require(all(remote(n) in entries for n in BOOTSTRAP), 3)
    output.mkdir(parents=True, exist_ok=True)
    transfers, reused = 0, 0
    with tempfile.TemporaryDirectory(prefix=".collect_stage_", dir=output) as temporary:
        staging = Path(temporary).resolve(); require(staging.parent == output, 2)
        sources, records = {}, {}
        for name in BOOTSTRAP:
            target = base.local_path(staging, name); backend.download(entries[remote(name)], target); transfers += 1
            require(target.is_file(), 3); sources[name] = target; records[name] = base.file_record(target)
        selection, manifest = read(sources["selection.json"]), read(sources["checkpoint_manifest.json"])
        files = manifest["files"]
        require(type(selection.get("accepted")) is bool and type(manifest.get("epoch")) is int and type(manifest.get("step")) is int
            and "selection.json" in files and "best_encoder.pt" in files, 3)
        base.verify(sources["selection.json"], files["selection.json"])
        selected = list(METADATA) + (list(ACCEPTED) if selection["accepted"] else [])
        # Opportunistic: a watcher cannot know the selection before collection. Extras only when accepted;
        # a rejected run under the same flag yields the normal metadata-only receipt (no error, no weights).
        extras = list(extra) if consumer_files and selection["accepted"] else []
        selected += extras
        require(not set(selected) & set(NEVER), 7)
        require(all(remote(n) in entries and n in files for n in selected), 3)
        for name in selected:
            final = base.local_path(output, name); expected = files[name]
            if final.is_file(): base.verify(final, expected); sources[name] = final; reused += 1
            else:
                target = base.local_path(staging, name); target.parent.mkdir(parents=True, exist_ok=True)
                backend.download(entries[remote(name)], target); transfers += 1
                base.verify(target, expected); sources[name] = target
            records[name] = {n: expected[n] for n in ("size", "sha256")}
        docs = {n: read(sources[n]) for n in METADATA}
        chosen = producer_complete(selection, manifest, docs, receipt, local_plan)
        export = export_proof(sources, selection, receipt) if selection["accepted"] else None
        proof = {"version": 1, "kind": "e5_dual_continue", "kernel": reference, "remote_status": "COMPLETE",
            "sdk_version": base.SDK_VERSION, "launch_receipt_sha256": receipt_sha, "wrapper_sha256": receipt["wrapper_sha256"],
            "child_source_sha256": CHILD[1], "plan_sha256": PLAN[1], "core_sha256": CORE[1],
            "parent": selection["identity"]["parent"], "accepted": selection["accepted"], "selected_epoch": chosen,
            "checkpoint_sha256": selection["checkpoint_sha256"], "checkpoint_manifest_sha256": records["checkpoint_manifest.json"]["sha256"],
            "files": records, "consumer_files_requested": consumer_files, "consumer_files_collected": sorted(extras),
            "selected_scoring_config_fingerprint": export,
            # A rejected (completed) continuation is metadata-only: never a grid/test input.
            "continuation_grid_eligible": selection["accepted"], "test_exports_collected": selection["accepted"],
            "source_sha256": sha(Path(__file__)), "network_read_only": True,
            "weights_downloaded": "best_encoder.pt" in records, "job_launched": False,
            "model_inference": False, "kaggle_score_claimed": False}
        name = "collection_with_consumer_files_receipt.json" if extras else "collection_receipt.json"
        sources[name] = base.local_path(staging, name); sources[name].write_bytes(encoded(proof))
        publish = {**records, name: base.file_record(sources[name])}
        for item, expected in publish.items():  # check EVERY destination before publishing ANY file
            target = base.local_path(output, item)
            if target.exists(): base.verify(target, expected)
        for item, expected in publish.items():
            target = base.local_path(output, item)
            if sources[item] != target and not base.publish(sources[item], target, expected): reused += 1
    return {"collection_complete": 1, "kernel_version": receipt["kernel_version"], "accepted": int(selection["accepted"]),
        "files": len(records), "transferred_files": transfers, "reused_files": reused,
        "bytes": sum(v["size"] for v in records.values()), "receipt_sha256": sha(output / name)}


def self_test():
    from unittest.mock import patch
    checks = 0
    def fails(fn, code):
        try: fn()
        except Error as error: require(error.code == code)
        else: require(False)
    extra = pins()
    require(set(extra) == set(CONSUMER_ALLOWED), 7); checks += 1  # actual frozen consumer REQUIRED list
    class Request: pass
    request = output_request(Request, KERNEL + "/4", "next")
    require((request.user_name, request.kernel_slug, request.version_label, request.page_size, request.page_token)
        == ("pure30101", "data304-dual-continue-20261123", "v4", 20, "next"), 7); checks += 1
    for bad in (PARENT_KERNEL + "/3", KERNEL + "/0", KERNEL + "/latest", "pure30101/data304-query-full-20261123/2"):
        fails(lambda: output_request(Request, bad), 2); checks += 1
    class Fake:
        def __init__(self, blobs, status="COMPLETE"): self.blobs, self.state, self.calls, self.refs = blobs, status, [], []
        def status(self, reference): self.refs.append(reference); return self.state
        def list_outputs(self, reference): self.refs.append(reference); return {n: n for n in self.blobs}
        def download(self, item, destination): self.calls.append(item); destination.write_bytes(self.blobs[item])
    with tempfile.TemporaryDirectory(prefix="continue_collect_synthetic_") as temporary:
        root = Path(temporary); (root / "output/kaggle_20261123").mkdir(parents=True)
        for name, _ in (CHILD, PLAN, CORE, ("collect_kaggle_e5_result.py", None), (CONSUMER, None)):
            (root / name).write_bytes((ROOT / name).read_bytes())  # real pinned bytes, copied read-only
        local_plan = json.loads((ROOT / PLAN[0]).read_text(encoding="utf-8"))
        parent_sel, parent_man = signature("parent-selection"), signature("parent-manifest")
        wrapper = root / "staged/kaggle_dual_continue.py"; wrapper.parent.mkdir()
        wrapper.write_text(f"PARENT_CODE_SHA = {CORE[1]!r}\nPARENT_SELECTION_SHA = {parent_sel!r}\n"
            f"PARENT_MANIFEST_SHA = {parent_man!r}\n# synthetic wrapper, not executed\n", encoding="utf-8")
        launch = {"version": 1, "kind": "e5_dual_continue", "signed_by": "PM", "kernel": KERNEL, "kernel_version": 1,
            "child_source_sha256": CHILD[1], "plan_sha256": PLAN[1], "core_sha256": CORE[1],
            "wrapper_path": "staged/kaggle_dual_continue.py", "wrapper_sha256": sha(wrapper),
            "parent_kernel": PARENT_KERNEL, "parent_version": 3, "parent_selection_sha256": parent_sel,
            "parent_manifest_sha256": parent_man, "created_unix": 1795370000.}
        launch_path = root / "output/kaggle_20261123/dual_continue_launch_receipt.json"
        def write_launch(**changes): launch_path.write_bytes(encoded({**launch, **changes}))
        parent = {"source_sha256": CORE[1], "plan_sha256": PARENT_PLAN_SHA, "selection_sha256": parent_sel,
            "manifest_sha256": parent_man, "checkpoint_sha256": signature("pc"), "products_sha256": signature("pp"),
            "dev_sha256": signature("pd"), "identity_sha256": signature("pi"), "parity_sha256": signature("pq"),
            "selected_epoch": 1, "input_fingerprint": INPUT_FINGERPRINT}
        identity = {"version": 1, "kind": "e5_dual_continue_gradcache", "code_sha256": CHILD[1], "plan_sha256": PLAN[1],
            "core_sha256": CORE[1], "parent": parent, "public_config_sha256": signature("config"),
            "input_fingerprint": INPUT_FINGERPRINT, "input_manifest_sha256": INPUT_MANIFEST_SHA, "training": TRAINING,
            "torch": "synthetic", "numpy": "synthetic", "pins": {}}
        metric = lambda r: {"full_r1": .3, "full_r10": .6, "full_r200": .95, "pool_r10": r}
        def fixture(accepted=True, history=None, progress=None, extra_manifest=None):
            history = history or ([metric(.6), metric(.65), metric(.64)] if accepted else [metric(.6), metric(.6), metric(.59)])
            chosen = max(range(3), key=lambda i: history[i]["pool_r10"])
            weights = f"synthetic-weights-epoch{chosen}".encode(); checkpoint = base.sha_bytes(weights)
            payloads = {"identity.json": encoded(identity), "plan.json": encoded(local_plan), "parent_receipt.json": encoded(parent),
                "environment.json": encoded({"gpus": ["Tesla T4", "Tesla T4"]}),
                "progress.json": encoded(progress or {"epoch": 2, "cursor": 16000, "attempted": 500, "applied": 498, "skipped": 2,
                    "phase": "done", "elapsed": 1.}),
                "best_encoder.pt": b"synthetic-weights", "best_products.npy": b"synthetic-products", "best_dev.npy": b"synthetic-dev",
                "warm_fit.npy": b"synthetic-fit", "negative_pool.npz": b"synthetic-negatives", "last.pt": b"synthetic-last",
                "budget_estimate.json": encoded({"accepted": True})}
            payloads["warmstart_comparison.json"] = encoded({"version": 1, "accepted": True, "parent": parent,
                "identity_fingerprint": signature(identity), "saved_parent_metrics": metric(.6),
                "fresh_query_parent_product_metrics": metric(.6), "fresh_metrics": history[0]})
            payloads["negative_pool.json"] = encoded({"identity": signature(identity), "products_sha256": parent["products_sha256"],
                "file": {"size": len(payloads["negative_pool.npz"]), "sha256": base.sha_bytes(payloads["negative_pool.npz"])},
                "fit": {"size": len(payloads["warm_fit.npy"]), "sha256": base.sha_bytes(payloads["warm_fit.npy"])}})
            payloads["benchmark.json"] = encoded({"identity": signature(identity), "discarded": True, "seconds": [1., 1., 1.],
                "pristine_parameter_hash": signature("p"), "restored_parameter_hash": signature("p")})
            selection = {"selected_epoch": chosen, "checkpoint_sha256": checkpoint, "accepted": accepted, "history": history,
                "best": {"epoch": chosen, **history[chosen], "checkpoint_sha256": checkpoint}, "identity": identity,
                "selection_biased_dev": True, "audit_used": False, "fixed_schedule_updates": 500,
                "warmstart_parity_sha256": base.sha_bytes(payloads["warmstart_comparison.json"])}
            payloads["best_encoder.pt"] = weights
            payloads["selection.json"] = encoded(selection)
            if accepted:
                import io as _io, numpy as np
                cfg = {"kind": "e5_dual_continue_gradcache", "code_sha256": CHILD[1], "plan_sha256": PLAN[1], "core_sha256": CORE[1],
                    "parent": parent, "selected_epoch": chosen, "selected_checkpoint_sha256": checkpoint,
                    "selection_receipt_sha256": base.sha_bytes(payloads["selection.json"]),
                    "warmstart_parity_sha256": selection["warmstart_parity_sha256"], "training_config_sha256": signature(TRAINING),
                    "input_fingerprint": INPUT_FINGERPRINT}
                for split in ("dev", "test"):
                    buffer = _io.BytesIO()
                    np.savez(buffer, scoring_config_json=np.array(json.dumps(cfg, sort_keys=True)), checkpoint_sha256=np.array(checkpoint),
                        model_sha256=np.array(checkpoint), data_hashes_json=np.array("{}"))
                    payloads[f"{split}_pool_scores.npz"] = buffer.getvalue()
                    payloads[f"{split}_export.json"] = encoded({"file": {"size": len(buffer.getvalue()), "sha256": base.sha_bytes(buffer.getvalue())},
                        "checkpoint_sha256": checkpoint, "scoring_config": cfg, "test_labels_used": False})
            manifest = {"files": {n: {"size": len(b), "sha256": base.sha_bytes(b)} for n, b in payloads.items()},
                "step": json.loads(payloads["progress.json"])["applied"], "epoch": 2, **(extra_manifest or {})}
            payloads["checkpoint_manifest.json"] = encoded(manifest)
            return {PREFIX + "/" + n: b for n, b in payloads.items()}, payloads
        with patch(__name__ + ".ROOT", root), patch.object(base, "ROOT", root):
            write_launch()
            out = root / "output/kaggle_20261123/collected/e5_dual_continue"
            blobs, payloads = fixture(accepted=True)
            api = Fake(blobs); result = collect(launch_path, out, backend=api)
            downloaded = {c.split("/", 1)[1] for c in api.calls}
            proof = read(out / "collection_receipt.json")
            require(result["accepted"] == 1 and api.refs == [KERNEL + "/1"] * 2
                and downloaded == {*BOOTSTRAP, *METADATA, *ACCEPTED} and not downloaded & {*CONSUMER_ALLOWED, *NEVER}
                and proof["continuation_grid_eligible"] is True and proof["weights_downloaded"] is False
                and proof["consumer_files_requested"] is False and proof["consumer_files_collected"] == []
                and proof["launch_receipt_sha256"] == sha(launch_path) and proof["parent"]["selection_sha256"] == parent_sel, 7); checks += 1
            again = Fake(blobs); collect(launch_path, out, backend=again)
            require(again.calls == [PREFIX + "/" + n for n in BOOTSTRAP], 7); checks += 1  # identical files reused
            out_c = root / "output/kaggle_20261123/collected/consumer"; api_c = Fake(blobs)
            collect(launch_path, out_c, consumer_files=True, backend=api_c)
            got = {c.split("/", 1)[1] for c in api_c.calls}
            require(set(CONSUMER_ALLOWED) <= got and "last.pt" not in got
                and read(out_c / "collection_with_consumer_files_receipt.json")["weights_downloaded"] is True
                and read(out_c / "collection_with_consumer_files_receipt.json")["consumer_files_collected"] == sorted(CONSUMER_ALLOWED), 7); checks += 1
            # Rejected normal completed run: metadata-only; grid-ineligible receipt.
            out_r = root / "output/kaggle_20261123/collected/rejected"; blobs_r, _ = fixture(accepted=False); api_r = Fake(blobs_r)
            collect(launch_path, out_r, backend=api_r)
            proof_r = read(out_r / "collection_receipt.json")
            require({c.split("/", 1)[1] for c in api_r.calls} == {*BOOTSTRAP, *METADATA}
                and proof_r["accepted"] is False and proof_r["continuation_grid_eligible"] is False
                and proof_r["test_exports_collected"] is False and proof_r["selected_scoring_config_fingerprint"] is None
                and not (out_r / "best_dev.npy").exists() and not (out_r / "dev_pool_scores.npz").exists(), 7); checks += 1
            # Realistic rejected run collected WITH --consumer-files: same valid metadata-only receipt, zero extras.
            out_r2 = root / "output/kaggle_20261123/collected/r2"; api_r2 = Fake(blobs_r)
            result_r2 = collect(launch_path, out_r2, consumer_files=True, backend=api_r2)
            proof_r2 = read(out_r2 / "collection_receipt.json")
            require(result_r2["accepted"] == 0 and {c.split("/", 1)[1] for c in api_r2.calls} == {*BOOTSTRAP, *METADATA}
                and proof_r2["consumer_files_requested"] is True and proof_r2["consumer_files_collected"] == []
                and proof_r2["weights_downloaded"] is False and proof_r2["continuation_grid_eligible"] is False
                and proof_r2["test_exports_collected"] is False and proof_r2["files"] == proof_r["files"]
                and not (out_r2 / "collection_with_consumer_files_receipt.json").exists()
                and not any((out_r2 / n).exists() for n in (*CONSUMER_ALLOWED, *ACCEPTED, *NEVER)), 7); checks += 1
            # Launch receipt: no guessed version, no other kernel, exact pins, wrapper bound.
            fresh = lambda: root / "output/kaggle_20261123/collected" / f"case{checks}"
            for change in ({"kernel_version": 0}, {"kernel_version": True}, {"kernel_version": "latest"}, {"kernel_version": 2.},
                    {"kernel": PARENT_KERNEL}, {"signed_by": "agent"}, {"child_source_sha256": signature("x")},
                    {"plan_sha256": signature("x")}, {"core_sha256": signature("x")}, {"parent_version": 2},
                    {"parent_kernel": "pure30101/data304-query-full-20261123"}, {"wrapper_sha256": signature("x")},
                    {"parent_selection_sha256": signature("other")}, {"parent_manifest_sha256": signature("other")}):
                write_launch(**change); fails(lambda: collect(launch_path, fresh(), backend=Fake(blobs)), 7); checks += 1
            write_launch(); body = json.loads(launch_path.read_bytes()); body.pop("created_unix"); launch_path.write_bytes(encoded(body))
            fails(lambda: collect(launch_path, fresh(), backend=Fake(blobs)), 7); checks += 1
            write_launch(wrapper_path="staged/missing.py"); fails(lambda: collect(launch_path, fresh(), backend=Fake(blobs)), 3); checks += 1
            write_launch()
            missing = root / "output/kaggle_20261123/absent_receipt.json"
            fails(lambda: collect(missing, fresh(), backend=Fake(blobs)), 3); checks += 1
            fails(lambda: collect(root / "elsewhere.json", fresh(), backend=Fake(blobs)), 2); checks += 1
            api_v = Fake(blobs); write_launch(kernel_version=7); collect(launch_path, fresh(), backend=api_v)
            require(api_v.refs == [KERNEL + "/7"] * 2, 7); checks += 1  # exactly the receipt's version
            write_launch()
            # Remote state and completeness.
            api_s = Fake(blobs, status="RUNNING"); fails(lambda: collect(launch_path, fresh(), backend=api_s), 4)
            require(not api_s.calls, 7); checks += 1  # nothing downloaded before COMPLETE
            for kwargs, code in (({"progress": {"epoch": 2, "cursor": 16000, "attempted": 499, "applied": 499, "skipped": 0, "phase": "done", "elapsed": 1.}}, 4),
                    ({"progress": {"epoch": 1, "cursor": 16000, "attempted": 250, "applied": 250, "skipped": 0, "phase": "train", "elapsed": 1.}}, 4),
                    ({"extra_manifest": {"step": 1}}, 4),
                    ({"progress": {"epoch": 2, "cursor": 15936, "attempted": 500, "applied": 498, "skipped": 2, "phase": "done", "elapsed": 1.}}, 4),
                    ({"progress": {"epoch": 2, "cursor": 16000, "attempted": 499, "applied": 498, "skipped": 2, "phase": "done", "elapsed": 1.}}, 4),
                    ({"history": [metric(.6), metric(.65), metric(.65)]}, None),  # earliest strict max -> epoch1: valid
                    ({"history": [metric(.6), metric(.6), metric(.6)], "accepted": True}, 7)):  # claims a gain it lacks
                blobs_x, _ = fixture(**kwargs)
                if code is None: collect(launch_path, fresh(), backend=Fake(blobs_x))
                else: fails(lambda: collect(launch_path, fresh(), backend=Fake(blobs_x)), code)
                checks += 1
            blobs_b, payloads_b = fixture()
            manifest_b = json.loads(payloads_b["checkpoint_manifest.json"]); manifest_b["files"]["budget_stop.json"] = {"size": 1, "sha256": signature("b")}
            blobs_b[PREFIX + "/checkpoint_manifest.json"] = encoded(manifest_b)
            fails(lambda: collect(launch_path, fresh(), backend=Fake(blobs_b)), 4); checks += 1
            # Metadata integrity: each tampered (and manifest-re-signed) document rejects.
            def resigned(name, mutate, accepted=True):
                blobs_t, payloads_t = fixture(accepted=accepted)
                body = json.loads(payloads_t[name]); mutate(body); payloads_t[name] = encoded(body)
                manifest_t = json.loads(payloads_t["checkpoint_manifest.json"])
                manifest_t["files"][name] = {"size": len(payloads_t[name]), "sha256": base.sha_bytes(payloads_t[name])}
                return {**blobs_t, PREFIX + "/" + name: payloads_t[name], PREFIX + "/checkpoint_manifest.json": encoded(manifest_t)}
            for name, mutate in (("identity.json", lambda d: d.__setitem__("code_sha256", signature("x"))),
                    ("identity.json", lambda d: d.__setitem__("training", {**TRAINING, "attempts": 750})),
                    ("parent_receipt.json", lambda d: d.__setitem__("selection_sha256", signature("x"))),
                    ("plan.json", lambda d: d.__setitem__("epochs", 3)),
                    ("warmstart_comparison.json", lambda d: d.__setitem__("accepted", False)),
                    ("negative_pool.json", lambda d: d.__setitem__("products_sha256", signature("x"))),
                    ("benchmark.json", lambda d: d.__setitem__("discarded", False)),
                    ("budget_estimate.json", lambda d: d.__setitem__("accepted", False)),
                    ("environment.json", lambda d: d.__setitem__("gpus", ["Tesla P100", "Tesla T4"])),
                    ("dev_export.json", lambda d: d.__setitem__("test_labels_used", True)),
                    ("test_export.json", lambda d: d["scoring_config"].__setitem__("selected_epoch", 2))):
                fails(lambda: collect(launch_path, fresh(), backend=Fake(resigned(name, mutate))), 7); checks += 1
            # A parent proof that is wrong for THIS launch receipt (wrong parent run) rejects even when self-consistent.
            wrapper.write_text(wrapper.read_text(encoding="utf-8").replace(parent_sel, signature("other-parent")), encoding="utf-8")
            write_launch(parent_selection_sha256=signature("other-parent"), wrapper_sha256=sha(wrapper))
            fails(lambda: collect(launch_path, fresh(), backend=Fake(blobs)), 7); checks += 1
            wrapper.write_text(wrapper.read_text(encoding="utf-8").replace(signature("other-parent"), parent_sel), encoding="utf-8")
            write_launch(wrapper_sha256=sha(wrapper))
            # Wrapper embeds a DIFFERENT parent than the (otherwise correct) receipt names: rejected on the wrapper alone.
            original_wrapper = wrapper.read_bytes()
            wrapper.write_text(original_wrapper.decode("utf-8").replace(parent_sel, signature("wrapper-parent")), encoding="utf-8")
            write_launch(wrapper_sha256=sha(wrapper)); fails(lambda: collect(launch_path, fresh(), backend=Fake(blobs)), 7); checks += 1
            wrapper.write_bytes(original_wrapper); write_launch()
            # Payload byte integrity and destination conflict.
            corrupt = dict(blobs); corrupt[PREFIX + "/best_dev.npy"] = b"wrong"
            fails(lambda: collect(launch_path, fresh(), backend=Fake(corrupt)), 7); checks += 1
            conflict = fresh(); conflict.mkdir(parents=True); (conflict / "best_dev.npy").write_bytes(b"different-existing")
            fails(lambda: collect(launch_path, conflict, backend=Fake(blobs)), 7)
            require((conflict / "best_dev.npy").read_bytes() == b"different-existing", 7); checks += 1
            fails(lambda: collect(launch_path, root / "output/kaggle_20261123", backend=Fake(blobs)), 2); checks += 1
        # Pinned local bytes: a changed child/plan/core/base collector rejects before any contact.
        with patch.object(sys.modules[__name__], "CHILD", (CHILD[0], signature("other"))):
            fails(pins, 7); checks += 1
    print(json.dumps({"self_test_passed": 1, "checks": checks, "network_executed": 0}), flush=True)


def main(argv=None):
    parser = base.NumericParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True, parser_class=base.NumericParser)
    p = sub.add_parser("collect"); p.add_argument("--launch-receipt", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, default=ROOT / "output/kaggle_20261123/collected/e5_dual_continue")
    p.add_argument("--consumer-files", action="store_true")
    sub.add_parser("self-test")
    try:
        args = parser.parse_args(argv)
        if args.command == "self-test": self_test()
        else: print(json.dumps(collect(args.launch_receipt, args.output_dir, args.consumer_files), sort_keys=True), flush=True)
        return 0
    except KeyboardInterrupt: print('{"interrupted":1}'); return 130
    except BaseException as error:
        code = getattr(error, "code", 1)
        if type(code) is not int or code <= 0 or code > 255: code = 1
        print(json.dumps({"error_code": code, "error_type": type(error).__name__}), flush=True); return code


if __name__ == "__main__": sys.exit(main())
