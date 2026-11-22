"""PM foreground BGE-v2 completion/collection/delivery controller; no submission.

SYSTEM_PYTHON -B finish_kaggle_bge.py run --approval CONFIG --approval-sha SHA --expected-self-sha SHA
VENV_PYTHON -B finish_kaggle_bge.py self-test

Future collector/runner source approvals are configuration-pinned, never guessed.
No action occurs on import or during preparation. Synthetic tests use no SDK.
"""
from __future__ import annotations
import argparse
import contextlib
import csv
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import time
import traceback
import numpy as np
import finish_kaggle_parallel as shared

ROOT = Path(__file__).resolve().parent
FIXED = {
    "finish_kaggle_parallel.py": "658f9affb2884877f210f949ef143d1ee4e4d3aec009caccb8149e0048437012",
    "collect_kaggle_e5_result.py": "f98cfc8c7da64f1b39693337d007f6ce173fab81e493a5718c18d09222853e3e",
    "gpu_ce_bge_rank.py": "a0a98747a534ea01fd71d6469d7a4acf82da2320c8e32bffb43a895989e1c886",
    "GPU_CE_BGE_PLAN.json": "409cbbd3039941dfdd038bfa94faf3b9060294bfa8ffe959830d7163a8ecb50b",
    "prepare_bge_kaggle.py": "6b65315ee9b8cb1b83d74486c09a2252cf9d01fbd4f2427147a8471bfeb5f7bd"}
KERNEL = "pure30101/data304-bge-rerank-20261123/2"
BINDING = ROOT / "output/kaggle_20261123/bge_launch_binding.json"
BINDING_SHA = "dee6f1370b82619755f6cdd126cb7536b49a8896f9e06455ab0683cfe8916c6c"
PREPARED = ROOT / "output/kaggle_20261123/bge_prepared_v2"
PREPARED_SHA = "d5faef1b220d18a9113dd5a16913eaea9e88589a06dd0a5f3187307bce959695"
PREPARED_FP = "81e41f892b6a9d40e3ca0a57e5976ea49aaa01677c97d8a33f7d91384d4b25d4"
COLLECTION = ROOT / "output/kaggle_20261123/collected/bge_rerank_v2"
DELIVERY = ROOT / "gpu_runs/bge_delivery_kaggle_v2"
STATE = ROOT / "output/kaggle_20261123/bge_controller"
STAGE = 0
require, Error, sha, read, signature = shared.require, shared.Error, shared.sha, shared.read, shared.signature
write_once, emit = shared.write_once, shared.emit


@contextlib.contextmanager
def shared_context():
    old = {n: getattr(shared, n) for n in ("KERNEL", "STATE", "FUSION_DIR", "STAGE")}
    try:
        shared.KERNEL, shared.STATE, shared.FUSION_DIR, shared.STAGE = KERNEL, STATE, DELIVERY, STAGE
        yield
    finally:
        for n, v in old.items(): setattr(shared, n, v)


def configuration(path, digest, self_sha):
    require(shared.valid_sha(digest) and shared.valid_sha(self_sha) and sha(path) == digest, 7)
    cfg = read(path)
    require(set(cfg) == {"version", "kind", "signed_by", "pm_config_approved", "controller_sha256", "collector_sha256", "runner_sha256",
        "launch_binding_sha256", "prepared_sha256", "prepared_fingerprint"}
        and cfg["version"] == 1 and cfg["kind"] == "pm_bge_controller_approval_v1" and cfg["signed_by"] == "PM"
        and cfg["pm_config_approved"] is True and cfg["controller_sha256"] == self_sha == sha(Path(__file__))
        and cfg["launch_binding_sha256"] == BINDING_SHA and cfg["prepared_sha256"] == PREPARED_SHA and cfg["prepared_fingerprint"] == PREPARED_FP
        and all(shared.valid_sha(cfg[n]) for n in ("collector_sha256", "runner_sha256")), 7)
    sources = {**FIXED, "collect_kaggle_bge_result.py": cfg["collector_sha256"], "run_bge_delivery.py": cfg["runner_sha256"]}
    require(all((ROOT / n).is_file() and sha(ROOT / n) == h for n, h in sources.items()), 7)
    require(shared.SDK_PYTHON.is_file() and shared.RUNNER_PYTHON.is_file(), 3)
    return cfg, {**sources, Path(__file__).name: self_sha}


def load_collector(cfg):
    require(sha(ROOT / "collect_kaggle_bge_result.py") == cfg["collector_sha256"], 7)
    spec = importlib.util.spec_from_file_location("_approved_bge_controller_collector", ROOT / "collect_kaggle_bge_result.py")
    module = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()): spec.loader.exec_module(module)
    return module


def launch(module, cfg):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()): b, digest, constants, seconds = module.launch_binding(BINDING)
    require(digest == BINDING_SHA == cfg["launch_binding_sha256"] and b["kernel_version"] == 2
        and f"{b['kernel']}/{b['kernel_version']}" == KERNEL and b["prepared_sha256"] == PREPARED_SHA
        and b["prepared_fingerprint"] == PREPARED_FP and b["packager_sha256"] == FIXED["prepare_bge_kaggle.py"]
        and seconds == 14100, 7)
    return b, constants, seconds


def wait_complete(sdk, state, seconds, now=time.monotonic, sleep=time.sleep):
    started = now()
    while True:
        status = sdk.status(KERNEL)
        code = {"QUEUED": 0, "RUNNING": 1, "COMPLETE": 2, "ERROR": 3,
                "CANCEL_REQUESTED": 4, "CANCEL_ACKNOWLEDGED": 5}.get(status)
        require(code is not None, 7)
        shared.status_file(state, kernel_status_code=code, elapsed_seconds=now() - started)
        emit(waiting=1, kernel_status=code, elapsed_seconds=now() - started)
        if status == "COMPLETE": return
        require(status in ("QUEUED", "RUNNING"), 4)
        remaining = seconds - (now() - started); require(remaining > 0, 4)
        sleep(min(45, remaining))


def collection_proof(module, cfg, b, constants, seconds):
    path = COLLECTION / "collection_receipt.json"; require(path.is_file(), 3)
    proof = read(path)
    require(proof["kind"] == "ce_bge" and proof["remote_status"] == "COMPLETE" and proof["kernel"] == KERNEL
        and proof["launch_binding_sha256"] == BINDING_SHA and proof["source_sha256"] == cfg["collector_sha256"]
        and proof["child_source_sha256"] == FIXED["gpu_ce_bge_rank.py"] and proof["plan_sha256"] == FIXED["GPU_CE_BGE_PLAN.json"]
        and proof["wrapper_sha256"] == b["wrapper_sha256"] and proof["prepared_sha256"] == PREPARED_SHA
        and proof["network_read_only"] is True and all(proof[n] is False for n in
            ("weights_requested", "weights_downloaded", "job_launched", "model_inference", "kaggle_score_claimed")), 7)
    for n, expected in proof["files"].items(): module.base.verify(module.base.local_path(COLLECTION, n), expected)
    require({p.name for p in COLLECTION.iterdir()} == set(proof["files"]) | {"collection_receipt.json"}, 7)
    docs = {n: read(COLLECTION / n) for n in (module.BOOTSTRAP_RECEIPT, *module.METADATA)}
    require(docs["completion.json"]["selection_sha256"] == sha(COLLECTION / "selection.json") == docs[module.BOOTSTRAP_RECEIPT]["selection_sha256"]
        and docs[module.BOOTSTRAP_RECEIPT]["completion_sha256"] == sha(COLLECTION / "completion.json"), 7)
    accepted = module.metadata_complete(docs, b, constants, seconds)
    names = {module.BOOTSTRAP_RECEIPT, *module.METADATA} | (set(module.EXPORTS) | set(module.SCORES) if accepted else set())
    require(set(proof["files"]) == names and proof["accepted"] is accepted and proof["grid_eligible"] is accepted
        and proof["test_exports_collected"] is accepted and proof["checkpoint_sha256"] == docs["selection.json"]["checkpoint_sha256"]
        and proof["completion_sha256"] == sha(COLLECTION / "completion.json") and proof["selection_sha256"] == sha(COLLECTION / "selection.json")
        and proof["selected_epoch"] == docs["selection.json"]["selected_epoch"] and proof["new_rrf_weight"] == docs["selection.json"]["new_rrf_weight"], 7)
    fingerprint = module.exports_complete({n: COLLECTION / n for n in names}, docs, b, constants) if accepted else None
    require(fingerprint == proof["selected_scoring_config_fingerprint"], 7)
    return {"receipt_sha256": sha(path), "accepted": accepted, "kernel": KERNEL,
        "selection_sha256": sha(COLLECTION / "selection.json"), "completion_sha256": sha(COLLECTION / "completion.json")}


def runner_approval(cfg, collected):
    return {"version": 1, "kind": "pm_bge_delivery_approval_v1", "pm_config_approved": True,
        "runner_sha256": cfg["runner_sha256"], "collector_sha256": cfg["collector_sha256"], "packager_sha256": FIXED["prepare_bge_kaggle.py"],
        "launch_binding": {"path": str(BINDING), "sha256": BINDING_SHA}, "prepared": {"path": str(PREPARED), "sha256": PREPARED_SHA},
        "collection": {"path": str(COLLECTION), "receipt_sha256": collected["receipt_sha256"]}}


def csv_matches(path, queries, products, pool, scores):
    require(pool.shape == scores.shape == (len(queries), 600) and pool.dtype.kind in "iu" and scores.dtype == np.float32
        and np.isfinite(scores[pool >= 0]).all() and np.isneginf(scores[pool < 0]).all(), 7)
    top = np.take_along_axis(pool, np.argsort(-scores, axis=1, kind="stable")[:, :10], 1)
    require((top >= 0).all() and top.max() < len(products) and all(len(np.unique(r)) == 10 for r in top), 7)
    with Path(path).open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        require(next(reader) == ["query_id"] + [f"item_id_{i}" for i in range(1, 11)], 7)
        count = 0
        for count, row in enumerate(reader, 1):
            require(count <= len(queries) and row == [str(queries[count - 1])] + [str(products[int(i)]) for i in top[count - 1]], 7)
        require(count == len(queries), 7)


def candidate_rows(module, path):
    require(sha(PREPARED / "prepared.json") == PREPARED_SHA, 7); manifest = read(PREPARED / "prepared.json")
    require(manifest["fingerprint"] == PREPARED_FP, 7)
    module.base.verify(PREPARED / "order.npz", manifest["files"]["order.npz"])
    with np.load(PREPARED / "order.npz", allow_pickle=False) as z: queries, products = z["test_ids"], z["products_ids"]
    require(queries.shape == (19858,) and products.shape == (50000,) and len(np.unique(queries)) == 19858 and len(np.unique(products)) == 50000
        and signature(queries.astype(str).tolist()) == manifest["split_proof"]["order_sha256"]["test"]
        and signature(products.astype(str).tolist()) == manifest["split_proof"]["order_sha256"]["products"], 7)
    receipt = read(COLLECTION / "test_export.json"); module.base.verify(COLLECTION / "fused_test_scores.npz", receipt["fused"])
    with np.load(COLLECTION / "fused_test_scores.npz", allow_pickle=False) as z:
        require(np.array_equal(z["query_ids"], queries), 7); pool, scores = z["pool"], z["scores"]
    csv_matches(path, queries, products, pool, scores)


def validate_delivery(module, cfg, collected, approval_path):
    require(read(approval_path) == runner_approval(cfg, collected), 7)
    pm_path, recipe_path = DELIVERY / "pm_receipt.json", DELIVERY / "recipe.json"
    require(pm_path.is_file() and recipe_path.is_file() and (DELIVERY / "attempt.json").is_file(), 3)
    pm, recipe, selection = read(pm_path), read(recipe_path), read(COLLECTION / "selection.json")
    accepted = collected["accepted"]
    require(type(pm["candidate_ready"]) is bool and pm["candidate_ready"] is accepted and recipe["accepted"] is accepted
        and pm["recipe_sha256"] == sha(recipe_path) and pm["approval_sha256"] == recipe["approval_sha256"] == sha(approval_path)
        and pm["prepared_sha256"] == recipe["prepared_sha256"] == PREPARED_SHA
        and pm["selection_sha256"] == recipe["selection_sha256"] == collected["selection_sha256"]
        and pm["collection_receipt_sha256"] == recipe["collection_receipt_sha256"] == collected["receipt_sha256"]
        and pm["checkpoint_sha256"] == recipe["checkpoint_sha256"] == selection["checkpoint_sha256"]
        and pm["kernel"] == KERNEL and pm["weight_bytes_verified"] is False and pm["source_files_unchanged"] is True
        and all(pm[n] is False for n in ("new_grid_executed", "model_loaded", "network_used", "submitted", "audit_used", "test_tuning", "public_tuning"))
        and recipe["kind"] == "ce_bge_delivery_recipe_v1" and recipe["baseline_r10"] == .7395
        and recipe["history"] == selection["history"] and recipe["best"] == selection["best"] and recipe["identity"] == selection["identity"]
        and recipe["selected_epoch"] == selection["selected_epoch"] and recipe["new_rrf_weight"] == selection["new_rrf_weight"]
        and recipe["source_fused_scores_recomputed"] is accepted
        and all(recipe[n] is False for n in ("new_grid_executed", "audit_used", "test_tuning", "public_tuning")), 7)
    attempt = read(DELIVERY / "attempt.json")
    require(attempt == {"approval_sha256": sha(approval_path), "selection_sha256": collected["selection_sha256"],
        "prepared_sha256": PREPARED_SHA, "new_grid_executed": False}, 7)
    outcome = {"candidate_ready": accepted, "no_csv_rejected": not accepted, "manual_submission_required": accepted,
        "pm_receipt_sha256": sha(pm_path), "recipe_sha256": sha(recipe_path), "selection_sha256": collected["selection_sha256"]}
    if not accepted:
        require(recipe["scoring_config"] is None and not any((DELIVERY / n).exists() for n in (shared.OFFICIAL, "predictions.csv")), 7)
        return outcome
    cfg_export = read(COLLECTION / "dev_export.json")["scoring_config"]
    require(recipe["scoring_config"] == cfg_export == read(COLLECTION / "test_export.json")["scoring_config"]
        and selection["best"]["fused_r10"] > .7395 and pm["selected_dev_r10"] == selection["best"]["fused_r10"]
        and pm["incumbent_dev_r10"] == .7395 and pm["rows"] == 19858 and pm["items_per_row"] == 10, 7)
    actual = {n: module.base.file_record(DELIVERY / n) for n in (shared.OFFICIAL, "predictions.csv")}
    require(pm["csv_files"] == actual and actual[shared.OFFICIAL]["sha256"] == actual["predictions.csv"]["sha256"] == pm["csv_sha256"], 7)
    candidate_rows(module, DELIVERY / shared.OFFICIAL)
    outcome.update(csv_sha256=pm["csv_sha256"], csv_bytes=actual[shared.OFFICIAL]["size"], rows=19858, items_per_row=10,
        selected_dev_r10=pm["selected_dev_r10"], incumbent_dev_r10=.7395)
    return outcome


def runner_command(approval_path):
    return [str(shared.RUNNER_PYTHON), "-B", str(ROOT / "run_bge_delivery.py"), "run", "--approval", str(approval_path),
            "--approval-sha", sha(approval_path), "--run-dir", str(DELIVERY)]


def deliver_once(state, cfg, collected, approval_path, invoke=shared.process, verify=None):
    verify = verify or (lambda: validate_delivery(load_collector(cfg), cfg, collected, approval_path))
    expected = {"runner_sha256": cfg["runner_sha256"], "collector_sha256": cfg["collector_sha256"],
        "collection": collected, "runner_approval_sha256": sha(approval_path), "command_sha256": signature(runner_command(approval_path))}
    attempt, done = state / "runner_attempt.json", state / "runner_done.json"
    if attempt.exists(): require(read(attempt) == expected, 7)
    if done.exists():
        require(attempt.is_file(), 7); outcome = verify(); require(outcome == read(done), 7); return outcome
    if (DELIVERY / "pm_receipt.json").is_file():
        outcome = verify(); write_once(attempt, expected); write_once(done, outcome); return outcome
    require(not attempt.exists(), 8); require(not DELIVERY.exists(), 4)
    write_once(attempt, expected)  # durable and fsynced BEFORE exactly one CPU call
    invoke(runner_command(approval_path), 3600)
    outcome = verify(); write_once(done, outcome); return outcome


def run(args):
    global STAGE
    require(Path(sys.executable).resolve() == shared.SDK_PYTHON.resolve(), 2)
    require(0 < args.max_wait_seconds <= 21600, 2)
    cfg, sources = configuration(args.approval, args.approval_sha, args.expected_self_sha)
    module = load_collector(cfg); b, constants, seconds = launch(module, cfg)
    with shared.controller_lock(STATE), shared_context():
        write_once(STATE / "launch.json", {"sources": sources, "approval_sha256": args.approval_sha,
            "kernel": KERNEL, "binding_sha256": BINDING_SHA, "poll_seconds": 45,
            "max_wait_seconds": args.max_wait_seconds, "manual_submission_only": True})
        if (STATE / "runner_attempt.json").exists() and not (DELIVERY / "pm_receipt.json").is_file(): raise Error(8)
        STAGE = shared.STAGE = 1
        if not (COLLECTION / "collection_receipt.json").is_file():
            wait_file = STATE / "wait_started.json"
            if not wait_file.exists(): write_once(wait_file, {"started_unix": time.time(), "max_seconds": args.max_wait_seconds})
            wait = read(wait_file); require(wait["max_seconds"] == args.max_wait_seconds, 7)
            remaining = wait["started_unix"] + args.max_wait_seconds - time.time(); require(remaining > 0, 4)
            with module.base.silent(): sdk = module.BgeSDK()  # official authenticated read-only SDK2.2.5
            wait_complete(sdk, STATE, remaining)
            configuration(args.approval, args.approval_sha, args.expected_self_sha)
            shared.process([str(shared.SDK_PYTHON), "-B", str(ROOT / "collect_kaggle_bge_result.py"), "collect",
                "--launch-binding", str(BINDING), "--output-dir", str(COLLECTION)], 3600)  # no weights flag
        STAGE = shared.STAGE = 2; collected = collection_proof(module, cfg, b, constants, seconds)
        write_once(STATE / "collection_done.json", collected)
        approval_path = STATE / "runner_approval.json"; write_once(approval_path, runner_approval(cfg, collected))
        STAGE = shared.STAGE = 3; configuration(args.approval, args.approval_sha, args.expected_self_sha)
        outcome = deliver_once(STATE, cfg, collected, approval_path,
            verify=lambda: validate_delivery(module, cfg, collected, approval_path))
        configuration(args.approval, args.approval_sha, args.expected_self_sha)
        require(collection_proof(module, cfg, b, constants, seconds) == collected, 7)
        result = {"sources": sources, "approval_sha256": args.approval_sha, "collection": collected, "candidate": outcome,
            "manual_submission_only": True, "submitted": False, "gpu_job_launched": False, "audit_used": False, "public_tuning": False}
        write_once(STATE / "result.json", result); shared.status_file(STATE, complete=True)
        message = {"controller_complete": 1, "candidate_ready": int(outcome["candidate_ready"]),
            "no_csv_rejected": int(outcome["no_csv_rejected"]), "manual_submission_required": int(outcome["manual_submission_required"]),
            "recipe_sha256": outcome["recipe_sha256"], "pm_receipt_sha256": outcome["pm_receipt_sha256"]}
        if outcome["candidate_ready"]: message.update(csv_sha256=outcome["csv_sha256"], selected_dev_r10=outcome["selected_dev_r10"])
        emit(**message)
        return result


def self_test():
    from unittest.mock import patch
    checks = 0
    def check(value):
        nonlocal checks
        require(value); checks += 1
    def fails(fn, code=None):
        try: fn()
        except Exception as error:
            if code is not None: require(getattr(error, "code", None) == code, 7)
            check(True); return
        raise Error(7)
    before = {n: getattr(shared, n) for n in ("KERNEL", "STATE", "FUSION_DIR", "STAGE")}
    with shared_context(): check(shared.KERNEL == KERNEL and shared.STATE == STATE and shared.FUSION_DIR == DELIVERY)
    check(before == {n: getattr(shared, n) for n in before})
    with tempfile.TemporaryDirectory(prefix="bge_watch_synthetic_") as temporary:
        root = Path(temporary); state = root / "state"; state.mkdir()
        cfg = {"version": 1, "kind": "pm_bge_controller_approval_v1", "signed_by": "PM", "pm_config_approved": True,
            "controller_sha256": sha(Path(__file__)), "collector_sha256": sha(ROOT / "collect_kaggle_bge_result.py"),
            "runner_sha256": sha(ROOT / "run_bge_delivery.py"), "launch_binding_sha256": BINDING_SHA,
            "prepared_sha256": PREPARED_SHA, "prepared_fingerprint": PREPARED_FP}
        approval = root / "config.json"; write_once(approval, cfg)
        check(configuration(approval, sha(approval), cfg["controller_sha256"])[0] == cfg)
        fails(lambda: configuration(approval, "0" * 64, cfg["controller_sha256"]), 7)
        fails(lambda: configuration(approval, sha(approval), "0" * 64), 7)
        for field in ("collector_sha256", "runner_sha256", "launch_binding_sha256", "prepared_sha256"):
            wrong = root / (field + ".json"); write_once(wrong, {**cfg, field: "0" * 64})
            fails(lambda: configuration(wrong, sha(wrong), cfg["controller_sha256"]), 7)
        class Clock:
            def __init__(self): self.value = 0
            def now(self): return self.value
            def sleep(self, seconds): require(0 < seconds <= 45); self.value += seconds
        class SDK:
            def __init__(self, statuses): self.statuses = list(statuses); self.refs = []
            def status(self, reference): self.refs.append(reference); return self.statuses.pop(0)
        clock = Clock(); sdk = SDK(["QUEUED", "RUNNING", "COMPLETE"])
        with contextlib.redirect_stdout(io.StringIO()): wait_complete(sdk, state, 100, clock.now, clock.sleep)
        check(clock.value == 90 and sdk.refs == [KERNEL] * 3)
        for status in ("ERROR", "CANCEL_REQUESTED", "CANCEL_ACKNOWLEDGED"):
            with contextlib.redirect_stdout(io.StringIO()): fails(lambda: wait_complete(SDK([status]), state, 100, clock.now, clock.sleep), 4)
        clock = Clock()
        with contextlib.redirect_stdout(io.StringIO()): fails(lambda: wait_complete(SDK(["RUNNING"] * 3), state, 90, clock.now, clock.sleep), 4)
        check(clock.value == 90)
        pool = np.tile(np.arange(600, dtype=np.int32), (2, 1)); scores = np.zeros((2, 600), np.float32)
        queries = np.array(["fabricated_q0", "fabricated_q1"]); products = np.array([f"fabricated_p{i}" for i in range(600)])
        target = root / "tiny.csv"
        with target.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream); writer.writerow(["query_id"] + [f"item_id_{i}" for i in range(1, 11)])
            for q in queries: writer.writerow([q] + products[:10].tolist())
        csv_matches(target, queries, products, pool, scores); check(True)
        fails(lambda: csv_matches(target, queries[::-1], products, pool, scores), 7)
        scores[:, 599] = 1.; fails(lambda: csv_matches(target, queries, products, pool, scores), 7)
        approval_path = root / "runner_approval.json"; collected = {"receipt_sha256": "a" * 64, "accepted": True}
        write_once(approval_path, runner_approval(cfg, collected))
        command = runner_command(approval_path)
        check(command[0] == str(shared.RUNNER_PYTHON) and "--approval-sha" in command and "--include-weights" not in command)
        delivery = root / "delivery"; calls = []; outcome = {"candidate_ready": True, "manual_submission_required": True}
        with patch(__name__ + ".DELIVERY", delivery):
            def invoke(command, timeout):
                require((state / "runner_attempt.json").is_file(), 7); calls.append(command)
                delivery.mkdir(); write_once(delivery / "pm_receipt.json", {"fabricated": True})
            deliver_once(state, cfg, collected, approval_path, invoke, lambda: outcome)
            deliver_once(state, cfg, collected, approval_path, invoke, lambda: outcome); check(len(calls) == 1)
            (state / "runner_done.json").unlink()
            deliver_once(state, cfg, collected, approval_path, invoke, lambda: outcome); check(len(calls) == 1)
            fails(lambda: deliver_once(state, {**cfg, "runner_sha256": "0" * 64}, collected, approval_path, invoke, lambda: outcome), 7)
        partial = root / "partial"; partial.mkdir(); state2 = root / "state2"; state2.mkdir()
        with patch(__name__ + ".DELIVERY", partial):
            expected = {"runner_sha256": cfg["runner_sha256"], "collector_sha256": cfg["collector_sha256"],
                "collection": collected, "runner_approval_sha256": sha(approval_path), "command_sha256": signature(runner_command(approval_path))}
            write_once(state2 / "runner_attempt.json", expected)
            fails(lambda: deliver_once(state2, cfg, collected, approval_path, lambda *x: check(False), lambda: outcome), 8)
        adopted = root / "adopted"; adopted.mkdir(); state3 = root / "state3"; state3.mkdir()
        write_once(adopted / "pm_receipt.json", {"fabricated_complete": True})
        with patch(__name__ + ".DELIVERY", adopted):
            deliver_once(state3, cfg, collected, approval_path, lambda *x: check(False), lambda: outcome)
            check((state3 / "runner_done.json").is_file() and (state3 / "runner_attempt.json").is_file())
        # Local-only protocol tests using the approved collector's real metadata
        # validator. Its accepted NPZ-header/export validator is a mocked seam.
        module = load_collector(cfg); constants = module.literals(ROOT / "gpu_ce_bge_rank.py")
        b = {"kernel": KERNEL.rsplit("/", 1)[0], "kernel_version": 2, "prepared_sha256": PREPARED_SHA,
            "prepared_fingerprint": PREPARED_FP, "child_source_sha256": FIXED["gpu_ce_bge_rank.py"],
            "plan_sha256": FIXED["GPU_CE_BGE_PLAN.json"], "packager_sha256": FIXED["prepare_bge_kaggle.py"],
            **{n: signature(n) for n in ("wrapper_sha256", "kernel_metadata_sha256", "declaration_sha256")}}
        with patch.object(module, "launch_binding", return_value=(b, BINDING_SHA, constants, 14100)):
            check(launch(module, cfg)[0]["kernel_version"] == 2)
        with patch.object(module, "launch_binding", return_value=({**b, "kernel_version": 3}, BINDING_SHA, constants, 14100)):
            fails(lambda: launch(module, cfg), 7)
        local = root / "collected"; local.mkdir()
        def put(path, value): path.write_bytes(shared.encoded(value))
        def fixture(accepted, incomplete=False):
            for p in local.iterdir(): p.unlink()
            history = [{"epoch": e, "new_rrf_weight": w, "fused_r10": .7395} for e in (0, 1) for w in (0., 1., 2., 4.)]
            if accepted: history[1]["fused_r10"] = history[5]["fused_r10"] = .75
            best = max(history, key=lambda x: x["fused_r10"])
            identity = {"version": 1, "code_sha256": b["child_source_sha256"], "plan_sha256": b["plan_sha256"],
                "model": constants["MODEL"], "revision": constants["REVISION"], "base_weights_sha256": constants["WEIGHTS_SHA"],
                "prepared_sha256": PREPARED_SHA, "prepared_fingerprint": PREPARED_FP, "world_size": 2, "effective_queries": 64,
                "query_batch_attempts": 250, "schedule_max_updates": 250, "allowed_rrf_weights": [0., 1., 2., 4.],
                "max_seconds": 14100, "tokenizer_proof_sha256": signature("opaque-tok"), "incumbent_sha256": signature("opaque-inc")}
            selection = {"identity": identity, "history": history, "best": best, "selected_epoch": best["epoch"],
                "new_rrf_weight": best["new_rrf_weight"], "accepted": accepted, "baseline_r10": .7395,
                "audit_used": False, "test_tuning": False, "selection_biased_dev": True, "attempted": 250,
                "applied": 249, "skipped": 1, "updates": 249, "schedule_max_updates": 250,
                "incumbent_sha256": identity["incumbent_sha256"], "checkpoint_sha256": signature("opaque-remote-weights")}
            put(local / "selection.json", selection); put(local / "identity.json", identity)
            put(local / "completion.json", {"identity": identity, "selection_sha256": sha(local / "selection.json"), "accepted": accepted})
            put(local / "progress.json", {"phase": "eval" if incomplete else "done", "cursor": 250, "attempted": 250,
                "applied": 249, "skipped": 1, "consecutive_skips": 0})
            put(local / "budget_estimate.json", {"accepted": True})
            put(local / "reset_receipt.json", {"benchmark_discarded": True, "identity_fingerprint": signature(identity)})
            put(local / "runtime_budget.json", {"identity_fingerprint": signature(identity)})
            boot = {"child_sha256": b["child_source_sha256"], "plan_sha256": b["plan_sha256"], "prepared_sha256": PREPARED_SHA,
                "prepared_fingerprint": PREPARED_FP, **{n: b[n] for n in ("wrapper_sha256", "packager_sha256", "kernel_metadata_sha256", "declaration_sha256")},
                "private_required": True, "gpu_count": 2, "process_returncode": 0, "accepted": accepted,
                "selection_sha256": sha(local / "selection.json"), "completion_sha256": sha(local / "completion.json")}
            put(local / module.BOOTSTRAP_RECEIPT, boot)
            if accepted:
                for n in (*module.EXPORTS, *module.SCORES): (local / n).write_bytes(b"opaque-export-header-mocked")
            names = {module.BOOTSTRAP_RECEIPT, *module.METADATA} | (set(module.EXPORTS) | set(module.SCORES) if accepted else set())
            proof = {"kind": "ce_bge", "remote_status": "COMPLETE", "kernel": KERNEL, "launch_binding_sha256": BINDING_SHA,
                "source_sha256": cfg["collector_sha256"], "child_source_sha256": b["child_source_sha256"], "plan_sha256": b["plan_sha256"],
                "wrapper_sha256": b["wrapper_sha256"], "prepared_sha256": PREPARED_SHA, "network_read_only": True,
                **{n: False for n in ("weights_requested", "weights_downloaded", "job_launched", "model_inference", "kaggle_score_claimed")},
                "files": {n: module.base.file_record(local / n) for n in names}, "accepted": accepted, "grid_eligible": accepted,
                "test_exports_collected": accepted, "checkpoint_sha256": selection["checkpoint_sha256"],
                "selected_epoch": selection["selected_epoch"], "new_rrf_weight": selection["new_rrf_weight"],
                "completion_sha256": sha(local / "completion.json"), "selection_sha256": sha(local / "selection.json"),
                "selected_scoring_config_fingerprint": signature("cfg") if accepted else None}
            put(local / "collection_receipt.json", proof)
            return proof, selection
        with patch(__name__ + ".COLLECTION", local):
            fixture(False); negative = collection_proof(module, cfg, b, constants, 14100); check(negative["accepted"] is False)
            (local / "test_scores.npz").write_bytes(b"unexpected"); fails(lambda: collection_proof(module, cfg, b, constants, 14100), 7)
            fixture(False, incomplete=True); fails(lambda: collection_proof(module, cfg, b, constants, 14100), 4)
            proof, selection = fixture(True)
            with patch.object(module, "exports_complete", return_value=signature("cfg")) as exports:
                positive = collection_proof(module, cfg, b, constants, 14100); check(positive["accepted"] is True and exports.call_count == 1)
                (local / "fused_test_scores.npz").unlink(); fails(lambda: collection_proof(module, cfg, b, constants, 14100))
            proof, selection = fixture(False)
            # Real completed delivery metadata adoption, no numeric arrays.
            delivered = root / "negative_delivery"; delivered.mkdir()
            runner_cfg = runner_approval(cfg, negative); runner_path = root / "negative_runner.json"; write_once(runner_path, runner_cfg)
            recipe = {"kind": "ce_bge_delivery_recipe_v1", "accepted": False, "baseline_r10": .7395,
                "history": selection["history"], "best": selection["best"], "identity": selection["identity"],
                "selected_epoch": selection["selected_epoch"], "new_rrf_weight": selection["new_rrf_weight"],
                "approval_sha256": sha(runner_path), "prepared_sha256": PREPARED_SHA,
                "selection_sha256": negative["selection_sha256"], "collection_receipt_sha256": negative["receipt_sha256"],
                "checkpoint_sha256": selection["checkpoint_sha256"], "source_fused_scores_recomputed": False, "scoring_config": None,
                **{n: False for n in ("new_grid_executed", "audit_used", "test_tuning", "public_tuning")}}
            write_once(delivered / "recipe.json", recipe)
            write_once(delivered / "attempt.json", {"approval_sha256": sha(runner_path), "selection_sha256": negative["selection_sha256"],
                "prepared_sha256": PREPARED_SHA, "new_grid_executed": False})
            pm = {"candidate_ready": False, "recipe_sha256": sha(delivered / "recipe.json"), "approval_sha256": sha(runner_path),
                "prepared_sha256": PREPARED_SHA, "selection_sha256": negative["selection_sha256"],
                "collection_receipt_sha256": negative["receipt_sha256"], "checkpoint_sha256": selection["checkpoint_sha256"], "kernel": KERNEL,
                "weight_bytes_verified": False, "source_files_unchanged": True,
                **{n: False for n in ("new_grid_executed", "model_loaded", "network_used", "submitted", "audit_used", "test_tuning", "public_tuning")}}
            write_once(delivered / "pm_receipt.json", pm)
            with patch(__name__ + ".DELIVERY", delivered):
                check(validate_delivery(module, cfg, negative, runner_path)["no_csv_rejected"] is True)
                (delivered / shared.OFFICIAL).write_bytes(b"unexpected"); fails(lambda: validate_delivery(module, cfg, negative, runner_path), 7)
                (delivered / shared.OFFICIAL).unlink()
                # Full controller resume/adoption seam: existing valid negative
                # output must need neither SDK/auth nor collector/CPU subprocess.
                state4 = root / "full_resume_state"
                args = argparse.Namespace(approval=approval, approval_sha=sha(approval), expected_self_sha=cfg["controller_sha256"], max_wait_seconds=21600)
                with patch(__name__ + ".STATE", state4), patch(__name__ + ".load_collector", return_value=module), \
                     patch(__name__ + ".launch", return_value=(b, constants, 14100)), \
                     patch.object(shared, "SDK_PYTHON", Path(sys.executable)), patch.object(shared, "process") as process, \
                     patch.object(module, "BgeSDK", side_effect=AssertionError), contextlib.redirect_stdout(io.StringIO()):
                    result = run(args)
                    check(result["candidate"]["no_csv_rejected"] is True and result["submitted"] is False and process.call_count == 0)
                    check(run(args) == result and process.call_count == 0)
            # Accepted receipt/CSV hash adoption uses the SAME approved runner
            # schema. Actual row comparison is separately tested above.
            proof, selected = fixture(True)
            cfg_export = {"fabricated_scoring_config": True}
            put(local / "dev_export.json", {"scoring_config": cfg_export})
            put(local / "test_export.json", {"scoring_config": cfg_export})
            proof["files"].update({n: module.base.file_record(local / n) for n in module.EXPORTS})
            put(local / "collection_receipt.json", proof)
            with patch.object(module, "exports_complete", return_value=signature("cfg")):
                positive = collection_proof(module, cfg, b, constants, 14100)
            positive_approval = root / "positive_runner.json"; write_once(positive_approval, runner_approval(cfg, positive))
            accepted_dir = root / "accepted_delivery"; accepted_dir.mkdir()
            accepted_recipe = {**recipe, "accepted": True, "history": selected["history"], "best": selected["best"],
                "identity": selected["identity"], "new_rrf_weight": selected["new_rrf_weight"], "source_fused_scores_recomputed": True,
                "approval_sha256": sha(positive_approval), "selection_sha256": positive["selection_sha256"],
                "collection_receipt_sha256": positive["receipt_sha256"], "scoring_config": cfg_export}
            write_once(accepted_dir / "recipe.json", accepted_recipe)
            for n in (shared.OFFICIAL, "predictions.csv"): (accepted_dir / n).write_bytes(b"opaque-csv-row-validator-mocked")
            csv_record = {n: module.base.file_record(accepted_dir / n) for n in (shared.OFFICIAL, "predictions.csv")}
            accepted_pm = {**pm, "candidate_ready": True, "recipe_sha256": sha(accepted_dir / "recipe.json"),
                "approval_sha256": sha(positive_approval), "selection_sha256": positive["selection_sha256"],
                "collection_receipt_sha256": positive["receipt_sha256"], "selected_dev_r10": .75, "incumbent_dev_r10": .7395,
                "rows": 19858, "items_per_row": 10, "csv_files": csv_record, "csv_sha256": csv_record[shared.OFFICIAL]["sha256"]}
            write_once(accepted_dir / "pm_receipt.json", accepted_pm)
            write_once(accepted_dir / "attempt.json", {"approval_sha256": sha(positive_approval), "selection_sha256": positive["selection_sha256"],
                "prepared_sha256": PREPARED_SHA, "new_grid_executed": False})
            with patch(__name__ + ".DELIVERY", accepted_dir), patch(__name__ + ".candidate_rows") as rows:
                ready = validate_delivery(module, cfg, positive, positive_approval)
                check(ready["candidate_ready"] is True and ready["manual_submission_required"] is True and rows.call_count == 1)
                (accepted_dir / "predictions.csv").write_bytes(b"changed")
                fails(lambda: validate_delivery(module, cfg, positive, positive_approval), 7)
                (accepted_dir / "predictions.csv").write_bytes(b"opaque-csv-row-validator-mocked")
                put(accepted_dir / "pm_receipt.json", {**accepted_pm, "selected_dev_r10": .7495})
                fails(lambda: validate_delivery(module, cfg, positive, positive_approval), 7)
    import ast
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    attrs = {n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
    check(not attrs.intersection({"submit", "submit_once", "competition_submit", "API", "from_pretrained"}))
    options = {n.args[0].value for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
        and n.func.attr == "add_argument" and n.args and isinstance(n.args[0], ast.Constant)}
    check("--submit" not in options)
    emit(self_test_passed=1, checks=checks, network_executed=0, real_delivery_executed=0, gpu_job_launched=0)


def main(argv=None):
    parser = shared.NumericParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True, parser_class=shared.NumericParser)
    p = sub.add_parser("run"); p.add_argument("--approval", type=Path, required=True); p.add_argument("--approval-sha", required=True)
    p.add_argument("--expected-self-sha", required=True); p.add_argument("--max-wait-seconds", type=int, default=21600)
    sub.add_parser("self-test")
    try:
        args = parser.parse_args(argv)
        if args.command == "self-test": self_test()
        else: run(args)
        return 0
    except KeyboardInterrupt: emit(interrupted=1); return 130
    except Exception as error:
        code = getattr(error, "code", 1)
        if type(code) is not int or not 0 < code < 256: code = 1
        print(json.dumps({"error_code": code, "error_type": type(error).__name__, "stage": STAGE,
            "frames": [{"source": Path(f.filename).name, "line": f.lineno} for f in traceback.extract_tb(error.__traceback__)]}, sort_keys=True), flush=True)
        return code


if __name__ == "__main__": sys.exit(main())
