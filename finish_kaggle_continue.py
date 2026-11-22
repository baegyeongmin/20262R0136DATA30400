"""PM foreground continuation controller; preparation never starts it.

SYSTEM_PYTHON -B finish_kaggle_continue.py run --expected-self-sha PM_SHA
VENV_PYTHON -B finish_kaggle_continue.py self-test

Fixed CONT v3 + completed Large decision, selective read-only collection,
optional exact Main-v3 parent bytes, ONE frozen CPU runner, validated CSV.
No competition API or automatic submission; PM reviews any candidate manually.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import time
import traceback

import finish_kaggle_parallel as shared
import run_dual_continue_fusion as runner

ROOT = Path(__file__).resolve().parent
FIXED = {**runner.PINS,
    "finish_kaggle_parallel.py": "658f9affb2884877f210f949ef143d1ee4e4d3aec009caccb8149e0048437012",
    "run_dual_continue_fusion.py": "d7c5d1dee73502b61b9f506656df8f43cabe6bf7675c696f9a382177c5a5caac",
    "collect_kaggle_e5_result.py": "f98cfc8c7da64f1b39693337d007f6ce173fab81e493a5718c18d09222853e3e",
    "run_parallel_dense_fusion.py": "1118bf4e317681d0d296184a8620618e53831704df24e470107b812d81f0b1fd",
    "gpu_parallel_dense_fusion.py": "42d07afcf103f9f20870e36ffbe4cfb573bf369a523feb3f08da79c261cf4d3d",
    "gpu_large_dense_fusion.py": "97696c6152e06e43d96b8f6a7b1da624b83d270ddba16f4461a55bff5f4beab1",
    "GPU_LARGE_FUSION_PLAN.json": "837afd3792433b780e69a060b912b0c233e636e5d55b419428010ea467589c01",
    "PM_LARGE_FUSION_USE_POLICY.json": "c5caffbddede2a8252bc597a64771c0c8c2fac92e163e69baf64707d0a822ce2"}
KERNEL = "pure30101/data304-dual-continue-20261123/3"
PARENT_KERNEL = "pure30101/data304-private-e5-dual-20261123/3"
PARENT_MANIFEST_SHA = "c3ac439d36bfa5de0f812fb4cc087f2c0004183b986d5d085067c3964eda3c90"
PARENT_SELECTION_SHA = "04a699cfb9d2a93b31a30d31ad9f223365a3e7e97421997e9f60df8076ed0457"
PARENT_FILES = {
    "best_encoder.pt": {"size": 435631245, "sha256": "55de79e8ab2d23249021fd5d3888a79d841dfc962ded9622105d1511d299fd8c"},
    "best_products.npy": {"size": 153600128, "sha256": "16971d43c2b6e09c795baba1572913cbfef9a1bd3a7f3f03d7cf712bbc8bc148"}}
STATE = ROOT / "output/kaggle_20261123/continue_controller"
CONTINUE_DIR = ROOT / runner.DEFAULTS["continue_run"]
PARENT_DIR = ROOT / runner.DEFAULTS["parent_run"]
LARGE_RUN = ROOT / runner.DEFAULTS["large_fusion_run"]
FUSION_DIR = ROOT / runner.DEFAULTS["run_dir"]
STAGE = 0
require, Error, sha, read = shared.require, shared.Error, shared.sha, shared.read
write_once, emit, signature = shared.write_once, shared.emit, shared.signature


@contextlib.contextmanager
def shared_context():
    previous = {n: getattr(shared, n) for n in ("KERNEL", "STATE", "FUSION_DIR", "STAGE")}
    try:
        shared.KERNEL, shared.STATE, shared.FUSION_DIR, shared.STAGE = KERNEL, STATE, FUSION_DIR, STAGE
        yield
    finally:
        for n, v in previous.items(): setattr(shared, n, v)


def arguments():
    return argparse.Namespace(**{n: ROOT / v for n, v in runner.DEFAULTS.items()},
        data_dir=ROOT.parent / "project_release/project_release")


def verify_sources(expected_self=None):
    require(all((ROOT / n).is_file() and sha(ROOT / n) == h for n, h in FIXED.items()), 7)
    if expected_self is not None: require(shared.valid_sha(expected_self) and sha(Path(__file__)) == expected_self, 7)
    require(shared.SDK_PYTHON.is_file() and shared.RUNNER_PYTHON.is_file(), 3)
    runner.binding()
    launch, digest = runner.collector.launch_receipt(ROOT / runner.BINDING)
    require(digest == FIXED[runner.BINDING] and launch["kernel_version"] == 3
        and launch["parent_manifest_sha256"] == PARENT_MANIFEST_SHA
        and launch["parent_selection_sha256"] == PARENT_SELECTION_SHA, 7)
    return {**FIXED, Path(__file__).name: sha(Path(__file__))}


def large_marker():
    """Atomic completed PM receipt marker only; full decision revalidated later."""
    path = LARGE_RUN / "pm_receipt.json"
    if not path.is_file(): return False
    pm = read(path)
    require(type(pm["fusion_accepted"]) is bool and type(pm["new_grid_executed"]) is bool
        and pm["test_exported"] is pm["fusion_accepted"]
        and (pm["new_grid_executed"] or pm["fusion_accepted"] is False)
        and all(pm[n] is False for n in ("audit_used", "test_tuning", "public_tuning", "network_used", "submitted", "kaggle_measured")), 7)
    return True


def wait_ready(sdk, state, seconds, now=time.monotonic, sleep=time.sleep):
    started = now()
    while True:
        status = sdk.status(KERNEL)
        code = {"QUEUED": 0, "RUNNING": 1, "COMPLETE": 2, "ERROR": 3,
                "CANCEL_REQUESTED": 4, "CANCEL_ACKNOWLEDGED": 5}.get(status)
        require(code is not None, 7)
        done = large_marker()
        shared.status_file(state, kernel_status_code=code, large_decision_present=done, elapsed_seconds=now() - started)
        emit(waiting=1, kernel_status=code, large_decision_present=int(done), elapsed_seconds=now() - started)
        if status == "COMPLETE" and done: return
        require(status in ("QUEUED", "RUNNING", "COMPLETE"), 4)
        remaining = seconds - (now() - started); require(remaining > 0, 4)
        sleep(min(45, remaining))


def parent_records():
    base = runner.collector.base
    require(PARENT_DIR.resolve() == (ROOT / runner.DEFAULTS["parent_run"]).resolve() and not PARENT_DIR.is_symlink(), 2)
    manifest, selection = PARENT_DIR / "checkpoint_manifest.json", PARENT_DIR / "selection.json"
    require(manifest.is_file() and selection.is_file(), 3)
    require(sha(manifest) == PARENT_MANIFEST_SHA and sha(selection) == PARENT_SELECTION_SHA, 7)
    launch, _ = runner.collector.launch_receipt(ROOT / runner.BINDING)
    require(launch["parent_manifest_sha256"] == PARENT_MANIFEST_SHA and launch["parent_selection_sha256"] == PARENT_SELECTION_SHA, 7)
    files = read(manifest)["files"]
    require(files["selection.json"]["sha256"] == PARENT_SELECTION_SHA and read(selection)["checkpoint_sha256"] == PARENT_FILES["best_encoder.pt"]["sha256"], 7)
    require(all(files[n] == value for n, value in PARENT_FILES.items()), 7)
    for n, expected in PARENT_FILES.items():
        target = base.local_path(PARENT_DIR, n)
        require(not target.is_symlink(), 2)
        if target.exists(): base.verify(target, expected)  # corrupt existing bytes never overwritten
    return {"parent_manifest_sha256": PARENT_MANIFEST_SHA, "parent_selection_sha256": PARENT_SELECTION_SHA,
            "kernel": PARENT_KERNEL, "files": PARENT_FILES}


def fetch_parent(accepted, sdk_factory=None):
    if not accepted: return {"required": False, "files": {}}  # no SDK, no large files
    proof = parent_records(); base = runner.collector.base
    missing = [n for n in PARENT_FILES if not (PARENT_DIR / n).is_file()]
    if missing:
        # Use ORIGINAL base OfficialSDK: ContinuationSDK deliberately disallows this parent reference.
        sdk = (sdk_factory or base.OfficialSDK)()
        require(sdk.status(PARENT_KERNEL) == "COMPLETE", 4)
        entries = sdk.list_outputs(PARENT_KERNEL)
        for name in entries: base.remote_safe(name)
        names = {n: "e5_dual/" + n for n in missing}
        require(all(remote in entries for remote in names.values()), 3)
        with tempfile.TemporaryDirectory(prefix=".continue_parent_", dir=PARENT_DIR) as temporary:
            staging = Path(temporary).resolve(); require(staging.parent == PARENT_DIR.resolve(), 2)
            for name in missing:
                target = base.local_path(staging, name)
                sdk.download(entries[names[name]], target)
                base.verify(target, PARENT_FILES[name])
            # Recheck lineage and all destinations BEFORE publishing any new bytes.
            require(parent_records() == proof, 7)
            for name in missing: base.publish(staging / name, PARENT_DIR / name, PARENT_FILES[name])
    require(parent_records() == proof and all((PARENT_DIR / n).is_file() for n in PARENT_FILES), 7)
    return {"required": True, **proof}


def collection():
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        result, observed = runner.continuation_collected(CONTINUE_DIR, PARENT_DIR)
    require(result["kernel"] == KERNEL, 7)
    require(all(sha(Path(p)) == h for p, h in observed.items()), 7)
    return result


def decision():
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        decided, observed = runner.large_decision(arguments())
    require(all(sha(Path(p)) == h for p, h in observed.items()), 7)
    return decided


def validate_candidate_rows(path):
    # Cross-bind the reused CSV validator to the original private input manifest,
    # so its seal.json cannot substitute a different catalog/query order.
    manifest = ROOT / "output/kaggle_20261123/input_manifest.json"
    require(sha(manifest) == runner.collector.INPUT_MANIFEST_SHA, 7)
    order = ROOT / "gpu_runs/e5_seal_v1/order.npz"
    runner.collector.base.verify(order, read(manifest)["files"]["order.npz"])
    shared.validate_rows(path)


def validate_outcome(decided, cont):
    c = runner.consumer; path = FUSION_DIR / "pm_receipt.json"
    require(path.is_file(), 3); pm = read(path); bound = runner.binding()
    require(all(pm.get(n) == v for n, v in bound.items()) and pm["decision"] == decided and pm["continuation"] == cont
        and all(pm[n] is False for n in ("audit_used", "test_tuning", "public_tuning", "network_used", "submitted", "kaggle_measured")), 7)
    outcome = {"candidate_ready": False, "continuation_eligible": cont["accepted"], "manual_submission_required": False,
               "pm_receipt_sha256": sha(path)}
    exports = [FUSION_DIR / n for n in (shared.OFFICIAL, "predictions.csv", "prediction_receipt.json")]
    if not cont["accepted"]:
        require(pm["continuation_eligible"] is False and pm["consumer_called"] is False and pm["new_grid_executed"] is False
            and pm["test_exported"] is False and pm["fusion_accepted"] is False
            and not (FUSION_DIR / "recipe.json").exists() and not any(p.exists() for p in exports), 7)
        return outcome
    require(pm["continuation_eligible"] is True and pm["consumer_called"] is True and pm["new_grid_executed"] is True
        and type(pm["fusion_accepted"]) is bool and pm["test_exported"] is pm["fusion_accepted"] and pm["source_files_unchanged"] is True, 7)
    recipe_path = FUSION_DIR / "recipe.json"; recipe = read(recipe_path)
    runner.validate_fusion(recipe, decided)
    require(read(FUSION_DIR / "dev_receipt.json") == c.receipt_for(recipe)
        and pm["recipe_sha256"] == sha(recipe_path) and pm["recipe_fingerprint"] == recipe["fingerprint"]
        and pm["fusion_accepted"] is recipe["accepted"] and pm["weights"] == recipe["weights"] and pm["trials"] == 4
        and pm["continuation_weight"] == recipe["best"]["continuation"]
        and pm["dev_recall_at_10"] == recipe["dev_recall_at_10"]
        and pm["incumbent_dev_recall_at_10"] == recipe["incumbent_dev_recall_at_10"], 7)
    addition = recipe["provenance"]["continuation"]
    require(addition["parent"] == cont["parent"] == recipe["provenance"]["incumbent"]["decision"]["parent"]
        and addition["selected_epoch"] == cont["selected_epoch"]
        and addition["metadata"]["checkpoint_sha256"] == cont["checkpoint_sha256"]
        and addition["checkpoint_manifest_sha256"] == sha(CONTINUE_DIR / "checkpoint_manifest.json")
        and signature(json.loads(addition["metadata"]["scoring_config_json"])) == cont["scoring_config_fingerprint"], 7)
    outcome.update(recipe_sha256=sha(recipe_path), recipe_fingerprint=recipe["fingerprint"],
        incumbent_dev_recall_at_10=recipe["incumbent_dev_recall_at_10"], dev_recall_at_10=recipe["dev_recall_at_10"])
    require(recipe["accepted"] is (recipe["dev_recall_at_10"] > recipe["incumbent_dev_recall_at_10"]), 7)
    if not recipe["accepted"]:
        require(not any(p.exists() for p in exports), 7); return outcome
    proof = read(FUSION_DIR / "prediction_receipt.json"); csv_sha = sha(FUSION_DIR / shared.OFFICIAL)
    require(proof["recipe_fingerprint"] == recipe["fingerprint"] and proof["provenance"] == recipe["provenance"]
        and proof["weights"] == recipe["weights"] and proof["incumbent_weights_frozen"] is True
        and proof["plan_sha256"] == c.PLAN_SHA
        and all(proof[n] is False for n in ("gold_used", "audit_used", "test_tuning", "public_tuning", "kaggle_claim"))
        and pm["rows"] == proof["rows"] == 19858 and pm["items_per_row"] == proof["items_per_row"] == 10
        and pm["prediction_receipt_sha256"] == sha(FUSION_DIR / "prediction_receipt.json")
        and csv_sha == sha(FUSION_DIR / "predictions.csv") == pm["csv_sha256"] == proof["csv_sha256"]
        and proof["csv_files"] == {"predictions.csv": csv_sha, shared.OFFICIAL: csv_sha}, 7)
    validate_candidate_rows(FUSION_DIR / shared.OFFICIAL)
    outcome.update(candidate_ready=True, manual_submission_required=True, csv_sha256=csv_sha,
        csv_bytes=(FUSION_DIR / shared.OFFICIAL).stat().st_size, rows=19858, items_per_row=10)
    return outcome


def fusion_command():
    return [str(shared.RUNNER_PYTHON), "-B", str(ROOT / "run_dual_continue_fusion.py"), "run"]


def fusion_once(state, decided, cont, parent, invoke=shared.process, verify=None):
    verify = verify or (lambda: validate_outcome(decided, cont))
    expected = {"decision": decided, "continuation": cont, "parent_files": parent,
                "runner_sha256": FIXED["run_dual_continue_fusion.py"], "command_sha256": signature(fusion_command())}
    attempt, done = state / "fusion_attempt.json", state / "fusion_done.json"
    if attempt.exists(): require(read(attempt) == expected, 7)
    if done.exists():
        require(attempt.is_file(), 7); result = verify(); require(read(done) == result, 7); return result
    if (FUSION_DIR / "pm_receipt.json").is_file():
        result = verify(); write_once(attempt, expected); write_once(done, result); return result
    require(not attempt.exists(), 8)  # ambiguous prior attempt: NEVER invoke again
    require(not FUSION_DIR.exists(), 4)
    write_once(attempt, expected)  # durable/fsync BEFORE the only real CPU call
    invoke(fusion_command(), 3600)
    result = verify(); write_once(done, result); return result


def run(args):
    global STAGE
    require(Path(sys.executable).resolve() == shared.SDK_PYTHON.resolve(), 2)
    require(0 < args.max_wait_seconds <= 14400, 2)
    sources = verify_sources(args.expected_self_sha)
    launch = {"sources": sources, "kernel": KERNEL, "parent_kernel": PARENT_KERNEL,
        "poll_seconds": 45, "max_wait_seconds": args.max_wait_seconds,
        "sdk_python": str(shared.SDK_PYTHON), "runner_python": str(shared.RUNNER_PYTHON), "manual_submission_only": True}
    with shared.controller_lock(STATE), shared_context():
        write_once(STATE / "launch.json", launch)
        if (STATE / "result.json").exists():
            result = read(STATE / "result.json"); cont = collection(); decided = decision()
            parent = fetch_parent(cont["accepted"])
            require(result["sources"] == sources and result["decision"] == decided and result["continuation"] == cont
                and result["candidate"] == validate_outcome(decided, cont) and result["parent_files"] == parent
                and result["manual_submission_only"] is True and result["submitted"] is False
                and all(result[n] is False for n in ("audit_used", "public_tuning", "gpu_job_launched")), 7)
            emit(controller_complete=1, candidate_ready=int(result["candidate"]["candidate_ready"])); return result
        STAGE = shared.STAGE = 1
        wait_ready(runner.collector.ContinuationSDK(), STATE, args.max_wait_seconds)
        verify_sources(args.expected_self_sha); decided = decision()
        STAGE = shared.STAGE = 2
        if not (STATE / "collection_done.json").exists():
            shared.process([str(shared.SDK_PYTHON), "-B", str(ROOT / "collect_kaggle_dual_continue_result.py"), "collect",
                "--launch-receipt", str(ROOT / runner.BINDING), "--output-dir", str(CONTINUE_DIR), "--consumer-files"], 3600)
        cont = collection(); write_once(STATE / "collection_done.json", cont)
        STAGE = shared.STAGE = 3; parent = fetch_parent(cont["accepted"])
        write_once(STATE / "parent_files_done.json", parent)
        verify_sources(args.expected_self_sha); require(decision() == decided, 7)
        STAGE = shared.STAGE = 4; outcome = fusion_once(STATE, decided, cont, parent)
        verify_sources(args.expected_self_sha); require(decision() == decided and collection() == cont, 7)
        require(fetch_parent(cont["accepted"]) == parent, 7)
        result = {"sources": sources, "decision": decided, "continuation": cont, "parent_files": parent,
            "candidate": outcome, "manual_submission_only": True, "audit_used": False,
            "public_tuning": False, "gpu_job_launched": False, "submitted": False}
        write_once(STATE / "result.json", result); shared.status_file(STATE, complete=True)
        emit(controller_complete=1, candidate_ready=int(outcome["candidate_ready"]),
             manual_submission_required=int(outcome["manual_submission_required"]))
        return result


def self_test():
    from unittest.mock import patch
    checks = 0
    def check(v):
        nonlocal checks
        require(v); checks += 1
    def fails(fn, code=None):
        try: fn()
        except Exception as e:
            if code is not None: require(getattr(e, "code", None) == code)
            check(True); return
        raise Error(7)
    verify_sources(); check(True)
    with patch.dict(FIXED, {"run_dual_continue_fusion.py": "0" * 64}): fails(verify_sources, 7)
    previous = {n: getattr(shared, n) for n in ("KERNEL", "STATE", "FUSION_DIR", "STAGE")}
    with shared_context(): check(shared.KERNEL == KERNEL and shared.STATE == STATE and shared.FUSION_DIR == FUSION_DIR)
    check(previous == {n: getattr(shared, n) for n in previous})
    class NoSDK:
        def __init__(self): raise AssertionError()
    check(fetch_parent(False, NoSDK) == {"required": False, "files": {}})
    with tempfile.TemporaryDirectory(prefix="continue_controller_synthetic_") as temporary:
        root = Path(temporary); state = root / "state"; state.mkdir(); parent = root / "parent"; parent.mkdir()
        products = {"best_encoder.pt": b"fabricated-encoder", "best_products.npy": b"fabricated-products"}
        records = {n: {"size": len(b), "sha256": runner.collector.base.sha_bytes(b)} for n, b in products.items()}
        class SDK:
            def __init__(self): self.calls = []
            def status(self, reference): self.calls.append(("status", reference)); return "COMPLETE"
            def list_outputs(self, reference):
                self.calls.append(("list", reference)); return {"e5_dual/" + n: n for n in products}
            def download(self, item, destination): self.calls.append(("download", item)); destination.write_bytes(products[item])
        sdk = SDK(); parent_proof = {"kernel": PARENT_KERNEL, "files": records}
        with patch(__name__ + ".PARENT_DIR", parent), patch.dict(PARENT_FILES, records, clear=True), \
             patch(__name__ + ".parent_records", return_value=parent_proof):
            result = fetch_parent(True, lambda: sdk)
            check(result["required"] is True and sum(x[0] == "download" for x in sdk.calls) == 2)
            check(all(sha(parent / n) == record["sha256"] for n, record in records.items()))
            check(all(x[1] == PARENT_KERNEL for x in sdk.calls if x[0] in ("status", "list")))
            fetch_parent(True, NoSDK); check(True)  # correct existing bytes need no SDK
            (parent / "best_products.npy").unlink(); one = SDK()
            fetch_parent(True, lambda: one)
            check([x[1] for x in one.calls if x[0] == "download"] == ["best_products.npy"])
            for n in products: (parent / n).unlink()
            broken = SDK(); broken.download = lambda item, destination: destination.write_bytes(b"corrupt")
            fails(lambda: fetch_parent(True, lambda: broken), 7)
            check(not any((parent / n).exists() for n in products))
        with patch(__name__ + ".parent_records", side_effect=Error(7)):
            fails(lambda: fetch_parent(True, NoSDK), 7)  # wrong manifest before auth/download
        # Exercise the REAL lineage/file checks, with fabricated pinned metadata.
        fake_root = root / "parent_binding"; actual_parent = fake_root / runner.DEFAULTS["parent_run"]
        actual_parent.mkdir(parents=True)
        write_once(actual_parent / "selection.json", {"checkpoint_sha256": records["best_encoder.pt"]["sha256"]})
        sel_sha = sha(actual_parent / "selection.json")
        write_once(actual_parent / "checkpoint_manifest.json", {"files": {**records,
            "selection.json": runner.collector.base.file_record(actual_parent / "selection.json")}})
        man_sha = sha(actual_parent / "checkpoint_manifest.json")
        launch = {"parent_manifest_sha256": man_sha, "parent_selection_sha256": sel_sha}
        with patch(__name__ + ".ROOT", fake_root), patch(__name__ + ".PARENT_DIR", actual_parent), \
             patch(__name__ + ".PARENT_MANIFEST_SHA", man_sha), patch(__name__ + ".PARENT_SELECTION_SHA", sel_sha), \
             patch.dict(PARENT_FILES, records, clear=True), patch.object(runner.collector, "launch_receipt", return_value=(launch, "a" * 64)):
            check(parent_records()["parent_manifest_sha256"] == man_sha)
            with patch(__name__ + ".PARENT_MANIFEST_SHA", "0" * 64): fails(lambda: fetch_parent(True, NoSDK), 7)
            (actual_parent / "best_encoder.pt").write_bytes(b"corrupt-existing")
            fails(lambda: fetch_parent(True, NoSDK), 7)
            check((actual_parent / "best_encoder.pt").read_bytes() == b"corrupt-existing")
            (actual_parent / "best_encoder.pt").unlink()
            with patch.object(runner.collector, "launch_receipt", return_value=({**launch, "parent_selection_sha256": "0" * 64}, "a" * 64)):
                fails(parent_records, 7)
        large = root / "large"; large.mkdir()
        with patch(__name__ + ".LARGE_RUN", large):
            check(large_marker() is False)
            write_once(large / "pm_receipt.json", {"fusion_accepted": True, "new_grid_executed": True,
                "test_exported": False, **{n: False for n in ("audit_used", "test_tuning", "public_tuning", "network_used", "submitted", "kaggle_measured")}})
            fails(large_marker, 7)
        class Clock:
            def __init__(self): self.value = 0
            def now(self): return self.value
            def sleep(self, seconds): require(0 < seconds <= 45); self.value += seconds
        clock = Clock(); sdk = SDK()
        with patch(__name__ + ".large_marker", return_value=False), contextlib.redirect_stdout(io.StringIO()):
            fails(lambda: wait_ready(sdk, state, 90, clock.now, clock.sleep), 4)
        check(clock.value == 90)
        clock = Clock()
        with patch(__name__ + ".large_marker", side_effect=[False, True]), contextlib.redirect_stdout(io.StringIO()):
            wait_ready(sdk, state, 90, clock.now, clock.sleep)
        check(clock.value == 45)
        fusion = root / "fusion"; calls = []; outcome = {"candidate_ready": True, "manual_submission_required": True}
        with patch(__name__ + ".FUSION_DIR", fusion):
            def invoke(command, timeout):
                require((state / "fusion_attempt.json").is_file() and command == fusion_command())
                calls.append(command); fusion.mkdir(); write_once(fusion / "pm_receipt.json", {"fabricated": True})
            fusion_once(state, {}, {}, {}, invoke, lambda: outcome)
            fusion_once(state, {}, {}, {}, invoke, lambda: outcome); check(len(calls) == 1)
            (state / "fusion_done.json").unlink()
            fusion_once(state, {}, {}, {}, invoke, lambda: outcome); check(len(calls) == 1)
            fails(lambda: fusion_once(state, {"changed": True}, {}, {}, invoke, lambda: outcome), 7)
        ambiguous = root / "ambiguous"; ambiguous.mkdir(); state2 = root / "state2"; state2.mkdir()
        with patch(__name__ + ".FUSION_DIR", ambiguous):
            expected = {"decision": {}, "continuation": {}, "parent_files": {},
                "runner_sha256": FIXED["run_dual_continue_fusion.py"], "command_sha256": signature(fusion_command())}
            write_once(state2 / "fusion_attempt.json", expected)
            fails(lambda: fusion_once(state2, {}, {}, {}, lambda *x: check(False), lambda: outcome), 8)
        adopted = root / "adopted"; adopted.mkdir(); state3 = root / "state3"; state3.mkdir()
        write_once(adopted / "pm_receipt.json", {"fabricated_complete": True})
        with patch(__name__ + ".FUSION_DIR", adopted):
            fusion_once(state3, {}, {}, {}, lambda *x: check(False), lambda: outcome)
            check((state3 / "fusion_done.json").is_file() and (state3 / "fusion_attempt.json").is_file())
        # Real frozen recipe validator + controller metadata adoption, no arrays.
        c = runner.consumer; cb = c.binding(); code = c.code_hashes()
        result_dir = root / "result_fixture"; result_dir.mkdir(); cont_dir = root / "cont_fixture"; cont_dir.mkdir()
        write_once(cont_dir / "checkpoint_manifest.json", {"fabricated": True})
        lineage = {"fabricated_parent": "a" * 64}
        decided = {"large_pm_sha256": "b" * 64, "large_accepted": False, "cohort_recipe_sha256": "c" * 64, "parent": lineage}
        cfg = {"fabricated": True}; cont = {"accepted": True, "parent": lineage, "selected_epoch": 1,
            "checkpoint_sha256": "d" * 64, "scoring_config_fingerprint": signature(cfg)}
        trials = [{"continuation": w, "dev_recall_at_10": v} for w, v in zip(c.GRID, (.7395, .74, .74, .7395))]
        best = trials[1]
        held = {"mode": "cohort", "decision": decided, "weights": {"sparse": 1.}, "dev_recall_at_10": .7395}
        addition = {"parent": lineage, "selected_epoch": 1, "metadata": {"checkpoint_sha256": "d" * 64,
            "scoring_config_json": json.dumps(cfg)}, "checkpoint_manifest_sha256": sha(cont_dir / "checkpoint_manifest.json")}
        prov = {"incumbent": held, "continuation": addition, "plan_sha256": c.PLAN_SHA,
                "frozen_dependencies": cb["frozen_dependencies"], "code_hashes": code}
        recipe = {"version": 1, "offset": 30, "grid": list(c.GRID), "plan_sha256": c.PLAN_SHA, "provenance": prov,
            "code_hashes": code, "incumbent_weights_frozen": True, "selection_biased_dev": True,
            "audit_used": False, "test_tuning": False, "public_tuning": False,
            "trials": trials, "best": best, "weights": {"sparse": 1., "continuation": 1.}, "dev_recall_at_10": .74,
            "incumbent_dev_recall_at_10": .7395, "accepted": True, "rejected": False, "dev_inputs": {"fabricated": True}}
        recipe["fingerprint"] = signature(recipe)
        write_once(result_dir / "recipe.json", recipe); write_once(result_dir / "dev_receipt.json", c.receipt_for(recipe))
        for n in (shared.OFFICIAL, "predictions.csv"): (result_dir / n).write_bytes(b"fabricated-csv")
        csv_sha = sha(result_dir / shared.OFFICIAL)
        prediction = {"recipe_fingerprint": recipe["fingerprint"], "provenance": prov, "weights": recipe["weights"],
            "incumbent_weights_frozen": True, "plan_sha256": c.PLAN_SHA,
            **{n: False for n in ("gold_used", "audit_used", "test_tuning", "public_tuning", "kaggle_claim")},
            "rows": 19858, "items_per_row": 10, "csv_sha256": csv_sha,
            "csv_files": {shared.OFFICIAL: csv_sha, "predictions.csv": csv_sha}}
        write_once(result_dir / "prediction_receipt.json", prediction)
        pm = {**runner.binding(), "decision": decided, "continuation": cont,
            **{n: False for n in ("audit_used", "test_tuning", "public_tuning", "network_used", "submitted", "kaggle_measured")},
            "continuation_eligible": True, "consumer_called": True, "new_grid_executed": True, "fusion_accepted": True,
            "test_exported": True, "source_files_unchanged": True, "recipe_sha256": sha(result_dir / "recipe.json"),
            "recipe_fingerprint": recipe["fingerprint"], "weights": recipe["weights"], "trials": 4, "continuation_weight": 1.,
            "dev_recall_at_10": .74, "incumbent_dev_recall_at_10": .7395, "rows": 19858, "items_per_row": 10,
            "prediction_receipt_sha256": sha(result_dir / "prediction_receipt.json"), "csv_sha256": csv_sha}
        write_once(result_dir / "pm_receipt.json", pm)
        with patch(__name__ + ".FUSION_DIR", result_dir), patch(__name__ + ".CONTINUE_DIR", cont_dir), \
             patch(__name__ + ".validate_candidate_rows") as rows:
            accepted = validate_outcome(decided, cont)
            check(accepted["candidate_ready"] is True and accepted["manual_submission_required"] is True and rows.call_count == 1)
            (result_dir / "predictions.csv").write_bytes(b"corrupt")
            fails(lambda: validate_outcome(decided, cont), 7)
            (result_dir / "predictions.csv").write_bytes(b"fabricated-csv")
            fails(lambda: validate_outcome({**decided, "large_accepted": True}, cont), 7)
            fails(lambda: validate_outcome(decided, {**cont, "checkpoint_sha256": "0" * 64}), 7)
        rejected_dir = root / "rejected_fusion"; rejected_dir.mkdir()
        rejected = json.loads(json.dumps(recipe)); rejected.pop("fingerprint")
        rejected["trials"] = [{"continuation": w, "dev_recall_at_10": .7395} for w in c.GRID]
        rejected.update(best=rejected["trials"][0], dev_recall_at_10=.7395, accepted=False, rejected=True,
                        weights={"sparse": 1., "continuation": 0.})
        rejected["fingerprint"] = signature(rejected)
        write_once(rejected_dir / "recipe.json", rejected); write_once(rejected_dir / "dev_receipt.json", c.receipt_for(rejected))
        rejected_pm = {**pm, "fusion_accepted": False, "test_exported": False,
            "recipe_sha256": sha(rejected_dir / "recipe.json"), "recipe_fingerprint": rejected["fingerprint"],
            "weights": rejected["weights"], "continuation_weight": 0., "dev_recall_at_10": .7395}
        for n in ("rows", "items_per_row", "prediction_receipt_sha256", "csv_sha256"): rejected_pm.pop(n)
        write_once(rejected_dir / "pm_receipt.json", rejected_pm)
        with patch(__name__ + ".FUSION_DIR", rejected_dir), patch(__name__ + ".CONTINUE_DIR", cont_dir), \
             patch(__name__ + ".validate_candidate_rows") as rows:
            check(validate_outcome(decided, cont)["candidate_ready"] is False and not rows.called)
        negative_dir = root / "negative_result"; negative_dir.mkdir()
        negative_cont = {"accepted": False}
        negative_pm = {**runner.binding(), "decision": decided, "continuation": negative_cont,
            **{n: False for n in ("audit_used", "test_tuning", "public_tuning", "network_used", "submitted", "kaggle_measured",
                                 "continuation_eligible", "consumer_called", "new_grid_executed", "test_exported", "fusion_accepted")}}
        write_once(negative_dir / "pm_receipt.json", negative_pm)
        with patch(__name__ + ".FUSION_DIR", negative_dir), patch(__name__ + ".validate_candidate_rows") as rows:
            check(validate_outcome(decided, negative_cont)["candidate_ready"] is False and not rows.called)
            (negative_dir / shared.OFFICIAL).write_bytes(b"unexpected")
            fails(lambda: validate_outcome(decided, negative_cont), 7)
        sealed = root / "sealed_order"; order_path = sealed / "gpu_runs/e5_seal_v1/order.npz"
        manifest_path = sealed / "output/kaggle_20261123/input_manifest.json"
        order_path.parent.mkdir(parents=True); order_path.write_bytes(b"fabricated-numeric-order")
        write_once(manifest_path, {"files": {"order.npz": runner.collector.base.file_record(order_path)}})
        with patch(__name__ + ".ROOT", sealed), patch.object(runner.collector, "INPUT_MANIFEST_SHA", sha(manifest_path)), \
             patch.object(shared, "validate_rows") as rows:
            validate_candidate_rows(root / "unused-csv"); check(rows.call_count == 1)
            order_path.write_bytes(b"different-order"); fails(lambda: validate_candidate_rows(root / "unused-csv"), 7)
            check(rows.call_count == 1)
        import csv
        miniature = root / "tiny.csv"
        with miniature.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle); writer.writerow(["query_id"] + [f"item_id_{i}" for i in range(1, 11)])
            writer.writerow(["fabricated_query"] + [f"fabricated_product_{i}" for i in range(10)])
        products_ids = [f"fabricated_product_{i}" for i in range(10)]
        shared.csv_contract(miniature, ["fabricated_query"], products_ids); check(True)
        fails(lambda: shared.csv_contract(miniature, ["other_query"], products_ids), 7)
    import ast
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    calls = {n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
    check(not calls.intersection({"submit", "submit_once", "competition_submit", "API"}))
    check(not hasattr(SDK, "submit"))
    emit(self_test_passed=1, checks=checks, network_executed=0, real_grid_executed=0, real_test_executed=0)


def main(argv=None):
    global STAGE
    parser = shared.NumericParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True, parser_class=shared.NumericParser)
    p = sub.add_parser("run"); p.add_argument("--expected-self-sha", required=True)
    p.add_argument("--max-wait-seconds", type=int, default=14400); sub.add_parser("self-test")
    try:
        args = parser.parse_args(argv)
        if args.command == "self-test": self_test()
        else: run(args)
        return 0
    except KeyboardInterrupt: emit(interrupted=1); return 130
    except Exception as error:
        code = getattr(error, "code", 1)
        if type(code) is not int or not 0 < code < 256: code = 1
        payload = {"error_code": code, "error_type": type(error).__name__, "stage": STAGE,
            "frames": [{"source": Path(f.filename).name, "line": f.lineno} for f in traceback.extract_tb(error.__traceback__)]}
        print(json.dumps(payload, sort_keys=True), flush=True); return code


if __name__ == "__main__": sys.exit(main())
