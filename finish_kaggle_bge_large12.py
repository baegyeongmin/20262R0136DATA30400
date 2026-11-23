"""PM-activated exact-version completion/collection only. Stdlib parent process.

run --approval JSON --approval-sha SHA --expected-self-sha SHA
self-test (fabricated metadata and mocked child processes only)
No launch/cancel/submit/quality/CSV/report API. Host deadline <=13h, polling45s.
"""
from __future__ import annotations
import argparse
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent
COLLECTION = ROOT / "output/kaggle_20261123/collected/bge_large12_rerank"
KERNEL = "pure30101/data304-bge-large12-rerank-20261123"
LAUNCH_BINDING_SHA = "8e9cef065ea9cd9147d84afa05d06de9fa4fa6566a5f1b553cf89240243dad6d"
ORIGIN_SHA = "d5faef1b220d18a9113dd5a16913eaea9e88589a06dd0a5f3187307bce959695"
SIDECAR_SHA = "fd38204e7f0c8c067b5f13be7e6a1d1bab618c717895ffe7efa6a99dcfed6bd3"
FIXED = {
    "collect_kaggle_bge_large12_result.py": "16260b5fe898e45470ca72b4e1a1a069decb3c54f40a604511c50ab7d24f1a0d",
    "prepare_bge_large12_kaggle.py": "c72a99445510eefec6860534bfccfe8409b2d1c2c94cba61d331162aaa3b1f69",
    "collect_kaggle_e5_result.py": "f98cfc8c7da64f1b39693337d007f6ce173fab81e493a5718c18d09222853e3e",
    "gpu_ce_bge_large_12h.py": "6fa8aa5879a98213f6003f10149034a880fdfde305ba5e9351399f86d930d50f",
    "GPU_CE_BGE_LARGE_12H_PLAN.json": "e6a23ba449b1430f090e0f34489853e83726777b34e0da6a28f52219b661474d",
    "gpu_ce_bge_rank.py": "a0a98747a534ea01fd71d6469d7a4acf82da2320c8e32bffb43a895989e1c886",
    "GPU_CE_BGE_PLAN.json": "409cbbd3039941dfdd038bfa94faf3b9060294bfa8ffe959830d7163a8ecb50b",
    "PM_CE_BGE_LARGE_12H_DECLARATION.json": "a3afce6c2f33b25d433e3d9f6e845fcd24b48a5884b482d6b2a82feaa31a56ca"}
APPROVAL_KEYS = {"version", "kind", "signed_by", "pm_config_approved", "watcher_sha256", "source_sha256",
    "launch_binding", "base_prepared_json", "large_prepared_json", "python", "pythonpath", "state_dir",
    "collection_dir", "poll_seconds", "host_max_seconds"}
STATUS_CODE = {"RUNNING": 1, "QUEUED": 2, "COMPLETE": 3, "ERROR": 4, "CANCELLED": 5, "CANCELED": 5}
STATUS_SCRIPT = r'''
import contextlib,hashlib,importlib.util,json,os,sys
try:
    path,expected,reference=sys.argv[1:]
    with open(os.devnull,"w") as sink,contextlib.redirect_stdout(sink),contextlib.redirect_stderr(sink):
        if hashlib.sha256(open(path,"rb").read()).hexdigest()!=expected: raise RuntimeError()
        spec=importlib.util.spec_from_file_location("approved_large12_status",path)
        module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
        value=module.LargeSDK().status(reference)
    code={"RUNNING":1,"QUEUED":2,"COMPLETE":3,"ERROR":4,"CANCELLED":5,"CANCELED":5}.get(value,0)
    print(json.dumps({"status_code":code}))
except Exception:
    print(json.dumps({"error_code":7}));sys.exit(7)
'''

class Error(Exception):
    def __init__(self, code=7): self.code = code

def need(value, code=7):
    if not value: raise Error(code)

def emit(**values):
    need(all(type(v) in (int, float) and math.isfinite(v) for v in values.values()))
    print(json.dumps(values, sort_keys=True), flush=True)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""): h.update(block)
    return h.hexdigest()

def encoded(value): return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
def signature(value): return hashlib.sha256(encoded(value)).hexdigest()
def read(path): return json.loads(Path(path).read_bytes())
def valid_sha(value): return type(value) is str and len(value) == 64 and all(c in "0123456789abcdef" for c in value)
def record(path): return {"size": Path(path).stat().st_size, "sha256": sha(path)}

def file_path(value, inside=True):
    raw = Path(value); path = raw.resolve()
    need(path.is_file() and not raw.is_symlink(), 3)
    if inside: need(path.is_relative_to(ROOT), 2)
    return path

def verify(path, expected):
    need(type(expected) is dict and type(expected.get("size")) is int and expected["size"] >= 0
        and valid_sha(expected.get("sha256")), 7)
    path = file_path(path)
    need(record(path) == {k: expected[k] for k in ("size", "sha256")}, 7)

def output_path(value):
    raw = Path(value); path = raw.resolve(); allowed = ROOT / "output/kaggle_20261123"
    need(path != allowed and path.is_relative_to(allowed) and not raw.is_symlink(), 2)
    return path

def write_json(path, value, immutable=False):
    data = encoded(value); path = Path(path)
    if immutable and path.exists(): need(path.read_bytes() == data, 4); return
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".watch_write_", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f: f.write(data); f.flush(); os.fsync(f.fileno())
        if immutable:
            try: os.link(temporary, path)
            except FileExistsError: need(path.read_bytes() == data, 4)
        else: os.replace(temporary, path)
    finally:
        if Path(temporary).exists(): Path(temporary).unlink()

@contextlib.contextmanager
def lease(path, fingerprint):
    """OS-held byte/file lock survives as a durable file; crashes release the lock.
    Never unlink a lock or guess whether an old PID is alive."""
    path = Path(path); need(not path.is_symlink(), 2)
    with path.open("a+b") as f:
        if f.tell() == 0: f.write(b"\0"); f.flush()
        f.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError: raise Error(4) from None
        try:
            f.seek(1); f.truncate(); f.write(encoded({"pid": os.getpid(), "identity_fingerprint": fingerprint})); f.flush(); os.fsync(f.fileno())
            yield
        finally:
            f.seek(0)
            if os.name == "nt": msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else: fcntl.flock(f.fileno(), fcntl.LOCK_UN)

def configuration(path, approval_sha, expected_self_sha):
    need(valid_sha(approval_sha) and valid_sha(expected_self_sha), 7)
    path = file_path(path); need(sha(path) == approval_sha and sha(__file__) == expected_self_sha, 7)
    cfg = read(path)
    need(set(cfg) == APPROVAL_KEYS and cfg["version"] == 1 and cfg["kind"] == "pm_large12_completion_watcher_v1"
        and cfg["signed_by"] == "PM" and cfg["pm_config_approved"] is True
        and cfg["watcher_sha256"] == expected_self_sha and cfg["source_sha256"] == FIXED
        and type(cfg["poll_seconds"]) is int and cfg["poll_seconds"] == 45
        and type(cfg["host_max_seconds"]) is int and 0 < cfg["host_max_seconds"] <= 46800, 7)
    for name, digest in FIXED.items(): need(sha(file_path(ROOT / name)) == digest, 7)
    for key, digest in (("base_prepared_json", ORIGIN_SHA), ("large_prepared_json", SIDECAR_SHA)):
        item = cfg[key]; need(set(item) == {"path", "size", "sha256"} and item["sha256"] == digest, 7); verify(item["path"], item)
    item = cfg["launch_binding"]; need(set(item) == {"path", "size", "sha256"} and item["sha256"] == LAUNCH_BINDING_SHA, 7); verify(item["path"], item)
    b = read(item["path"])
    need(b["kernel"] == KERNEL and type(b["kernel_version"]) is int and b["kernel_version"] > 0, 7)
    python = cfg["python"]
    need(set(python) == {"path", "size", "sha256"} and Path(python["path"]).resolve() == Path(sys.executable).resolve()
        and record(file_path(python["path"], inside=False)) == {k: python[k] for k in ("size", "sha256")}, 7)
    need(type(cfg["pythonpath"]) is str and cfg["pythonpath"] and "\x00" not in cfg["pythonpath"], 7)
    need(all(Path(p).is_absolute() and Path(p).is_dir() for p in cfg["pythonpath"].split(os.pathsep)), 7)
    state, collection = output_path(cfg["state_dir"]), output_path(cfg["collection_dir"])
    need(collection == COLLECTION.resolve() and state != collection and not state.is_relative_to(collection)
        and not collection.is_relative_to(state), 2)
    return cfg, KERNEL + "/" + str(b["kernel_version"]), state, collection

def child(argv, env, timeout):
    # The frozen children emit short numeric JSON. Never forward stdout/stderr.
    flags = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
    return subprocess.run(argv, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        timeout=timeout, check=False, **flags)

def answer(result):
    need(result.returncode == 0, 8)
    lines = result.stdout.decode("utf-8").strip().splitlines()
    need(len(lines) == 1, 8)
    value = json.loads(lines[0]); need(type(value) is dict and all(type(x) in (int, float) and math.isfinite(x) for x in value.values()), 8)
    return value

def published(collection, cfg, reference):
    path = collection / "collection_receipt.json"
    if not path.exists(): return None
    receipt = read(file_path(path))
    need(receipt["version"] == 1 and receipt["kind"] == "ce_bge_large" and receipt["kernel"] == reference
        and receipt["remote_status"] == "COMPLETE" and receipt["source_sha256"] == FIXED["collect_kaggle_bge_large12_result.py"]
        and receipt["packager_sha256"] == FIXED["prepare_bge_large12_kaggle.py"]
        and receipt["launch_binding_sha256"] == cfg["launch_binding"]["sha256"]
        and receipt["base_prepared_sha256"] == ORIGIN_SHA and receipt["sidecar_sha256"] == SIDECAR_SHA
        and type(receipt["accepted"]) is bool and receipt["grid_eligible"] is receipt["accepted"]
        and receipt["weights_requested"] is False and receipt["weights_downloaded"] is False
        and receipt["last_checkpoint_downloaded"] is False and receipt["job_launched"] is False
        and receipt["model_inference"] is False, 7)
    names = {"bge_large_bootstrap_receipt.json", "completion.json", "selection.json", "identity.json", "progress.json",
        "benchmark.json", "budget_estimate.json", "reset_receipt.json", "runtime_budget.json"}
    if receipt["accepted"]: names |= {"dev_export.json", "test_export.json", "dev_scores.npz", "test_scores.npz", "fused_dev_scores.npz", "fused_test_scores.npz"}
    need(set(receipt["files"]) in (names, names | {"bge_large_retention_receipt.json"}), 7)
    for name, item in receipt["files"].items(): verify(collection / name, item)
    selection, completion, progress = (read(collection / n) for n in ("selection.json", "completion.json", "progress.json"))
    need(completion["selection_sha256"] == sha(collection / "selection.json") == receipt["selection_sha256"]
        and receipt["completion_sha256"] == sha(collection / "completion.json")
        and selection["accepted"] is completion["accepted"] is receipt["accepted"]
        and progress["phase"] == "done" and progress["cursor"] == 250, 7)
    # Integrity of an already published collector transaction; no score/quality math.
    return {"receipt": record(path), "accepted": int(receipt["accepted"])}

def run(path, approval_sha, self_sha, runner=child, now=time.time, sleep=time.sleep, monotonic=time.monotonic):
    cfg, reference, state, collection = configuration(path, approval_sha, self_sha)
    identity = {"watcher_sha256": self_sha, "approval_sha256": approval_sha,
        "binding_sha256": cfg["launch_binding"]["sha256"], "kernel": reference}
    fingerprint = signature(identity); state.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy(); env["PYTHONPATH"] = cfg["pythonpath"]; env["PYTHONDONTWRITEBYTECODE"] = "1"
    python = cfg["python"]["path"]; collector = str(ROOT / "collect_kaggle_bge_large12_result.py")
    common = ["--launch-binding", cfg["launch_binding"]["path"], "--base-prepared-json", cfg["base_prepared_json"]["path"],
        "--large-prepared-json", cfg["large_prepared_json"]["path"]]
    with lease(state / "watch.lock", fingerprint):
        start_file = state / "start.json"
        if start_file.exists():
            start = read(start_file)
            need(start["identity"] == identity and start["deadline_unix"] == start["started_unix"] + cfg["host_max_seconds"], 7)
        else:
            started = now(); start = {"version": 1, "identity": identity, "started_unix": started, "deadline_unix": started + cfg["host_max_seconds"]}
            write_json(start_file, start, immutable=True)
        deadline = start["deadline_unix"]; monotonic_deadline = monotonic() + max(0, deadline - now())
        def remaining(): return min(deadline - now(), monotonic_deadline - monotonic())
        def finish(outcome, status, proof=None):
            result = {"version": 1, "identity": identity, "outcome_code": outcome, "status_code": status,
                "finished_unix": now(), "collection": proof}
            write_json(state / "result.json", result, immutable=True)
            return {"watch_complete": 1, "outcome_code": outcome, "status_code": status,
                "accepted": proof["accepted"] if proof else 0, "error_code": 0 if outcome == 1 else 4}
        if remaining() <= 0:
            if (state / "result.json").exists():
                result = read(state / "result.json"); need(result["identity"] == identity, 7)
                if result["outcome_code"] == 1: need(published(collection, cfg, reference) == result["collection"], 7)
                return {"watch_complete": 1, "reused_result": 1, "outcome_code": result["outcome_code"], "error_code": 0 if result["outcome_code"] == 1 else 4}
            return finish(3, 0)
        # Frozen local check-binding MUST precede even SDK construction/auth.
        verified = answer(runner([python, "-B", collector, "check-binding", *common], env, min(180, remaining())))
        need(verified == {"binding_verified": 1}, 7)
        previous = published(collection, cfg, reference)
        if (state / "result.json").exists():
            result = read(state / "result.json"); need(result["identity"] == identity, 7)
            if result["outcome_code"] == 1: need(previous == result["collection"], 7)
            return {"watch_complete": 1, "reused_result": 1, "outcome_code": result["outcome_code"], "error_code": 0 if result["outcome_code"] == 1 else 4}
        if previous: return finish(1, 3, previous)  # crash after collector publication: never re-run it
        polls = 0
        while remaining() > 0:
            # Fail closed if local code/approval/input identities change while waiting.
            configuration(path, approval_sha, self_sha)
            status = answer(runner([python, "-B", "-c", STATUS_SCRIPT, collector, FIXED["collect_kaggle_bge_large12_result.py"], reference], env, min(180, remaining())))["status_code"]
            need(type(status) is int and status in (1, 2, 3, 4, 5), 8); polls += 1
            write_json(state / "progress.json", {"identity_fingerprint": fingerprint, "status_code": status, "polls_this_process": polls,
                "observed_unix": now(), "deadline_unix": deadline})
            emit(status_code=status, polls=polls)
            if status in (4, 5): return finish(2, status)
            if status == 3:
                if remaining() <= 0: return finish(3, status)
                try:
                    answer(runner([python, "-B", collector, "collect", *common, "--output-dir", str(collection)], env, remaining()))
                    proof = published(collection, cfg, reference); need(proof is not None, 7)
                except Exception:
                    # Preserve partial files and numeric failure only; never label this a negative experiment.
                    return finish(4, status)
                return finish(1, status, proof)
            sleep(max(0, min(45, remaining())))
        return finish(3, 0)

def self_test():
    from types import SimpleNamespace
    from unittest.mock import patch
    checks = 0
    def check(value):
        nonlocal checks
        need(value); checks += 1
    def fails(call):
        nonlocal checks
        try: call()
        except Error: checks += 1
        else: raise AssertionError("missing synthetic rejection")
    class Clock:
        def __init__(self): self.t = 1000.; self.interrupt = False
        def now(self): return self.t
        def sleep(self, seconds):
            check(0 < seconds <= 45); self.t += seconds
            if self.interrupt: self.interrupt = False; raise KeyboardInterrupt
    synthetic_parent = ROOT / "output/kaggle_20261123"; synthetic_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".large12_watch_synthetic_", dir=synthetic_parent) as tmp:
        root = Path(tmp); origin = root / "origin.json"; side = root / "side.json"
        write_json(origin, {"synthetic_numeric_manifest": 1}); write_json(side, {"synthetic_numeric_manifest": 2})
        pythonpath = root / "pythonpath"; pythonpath.mkdir()
        binding = root / "binding.json"
        # Synthetic writer mirrors the frozen collector's exact field names.
        source_map = {n: h for n, h in FIXED.items() if n in ("gpu_ce_bge_large_12h.py", "GPU_CE_BGE_LARGE_12H_PLAN.json", "gpu_ce_bge_rank.py", "GPU_CE_BGE_PLAN.json")}
        b = {"version": 1, "kind": "ce_bge_large", "signed_by": "PM", "pm_config_approved": True,
            "kernel": KERNEL, "kernel_version": 31, "child_source_sha256": source_map["gpu_ce_bge_large_12h.py"],
            "plan_sha256": source_map["GPU_CE_BGE_LARGE_12H_PLAN.json"], "child_seconds": 42600, "outer_seconds": 43200,
            "source_sha256": source_map, "raw_payload_sha256": source_map, "wrapper_path": "synthetic_wrapper.py",
            "wrapper_sha256": "1" * 64, "packager_sha256": FIXED["prepare_bge_large12_kaggle.py"],
            "kernel_metadata_sha256": "2" * 64, "base_prepared_sha256": sha(origin), "base_prepared_fingerprint": "3" * 64,
            "sidecar_sha256": sha(side), "sidecar_fingerprint": "4" * 64, "declaration_sha256": FIXED["PM_CE_BGE_LARGE_12H_DECLARATION.json"],
            "remove_completed_last": True, "created_unix": 1.}
        write_json(binding, b)
        def reference(path): return {"path": str(path), **record(path)}
        def approval(name, seconds=180):
            collection = root / name / "collected"; state = root / name / "state"
            cfg = {"version": 1, "kind": "pm_large12_completion_watcher_v1", "signed_by": "PM", "pm_config_approved": True,
                "watcher_sha256": sha(__file__), "source_sha256": FIXED, "launch_binding": reference(binding),
                "base_prepared_json": reference(origin), "large_prepared_json": reference(side),
                "python": reference(Path(sys.executable).resolve()), "pythonpath": str(pythonpath),
                "state_dir": str(state), "collection_dir": str(collection), "poll_seconds": 45, "host_max_seconds": seconds}
            path = root / name / "approval.json"; write_json(path, cfg)
            return cfg, path, collection, state
        def publish_fake(collection, cfg, accepted):
            collection.mkdir(parents=True, exist_ok=True)
            names = {"bge_large_bootstrap_receipt.json", "completion.json", "selection.json", "identity.json", "progress.json",
                "benchmark.json", "budget_estimate.json", "reset_receipt.json", "runtime_budget.json"}
            if accepted: names |= {"dev_export.json", "test_export.json", "dev_scores.npz", "test_scores.npz", "fused_dev_scores.npz", "fused_test_scores.npz"}
            for n in names: (collection / n).write_bytes(b"SYNTHETIC OPAQUE NOT DATA/MODEL")
            write_json(collection / "selection.json", {"accepted": accepted})
            write_json(collection / "completion.json", {"accepted": accepted, "selection_sha256": sha(collection / "selection.json")})
            write_json(collection / "progress.json", {"phase": "done", "cursor": 250})
            receipt = {"version": 1, "kind": "ce_bge_large", "kernel": KERNEL + "/31", "remote_status": "COMPLETE",
                "source_sha256": FIXED["collect_kaggle_bge_large12_result.py"], "packager_sha256": FIXED["prepare_bge_large12_kaggle.py"],
                "launch_binding_sha256": cfg["launch_binding"]["sha256"], "base_prepared_sha256": sha(origin), "sidecar_sha256": sha(side),
                "accepted": accepted, "grid_eligible": accepted, "weights_requested": False, "weights_downloaded": False,
                "last_checkpoint_downloaded": False, "job_launched": False, "model_inference": False,
                "selection_sha256": sha(collection / "selection.json"), "completion_sha256": sha(collection / "completion.json"),
                "files": {n: record(collection / n) for n in names}}
            write_json(collection / "collection_receipt.json", receipt)
        class MockRunner:
            def __init__(self, cfg, collection, statuses, accepted=True):
                self.cfg, self.collection, self.statuses, self.accepted = cfg, collection, list(statuses), accepted
                self.calls = []; self.precheck_ok = True; self.collect_ok = True
            def __call__(self, argv, env, timeout):
                check(argv[0] == self.cfg["python"]["path"] and env["PYTHONPATH"] == self.cfg["pythonpath"] and timeout > 0)
                check("--include-best" not in argv and "--include-weights" not in argv)
                if argv[2] == "-c":
                    check(self.calls and self.calls[0] == "check-binding" and argv[-1] == KERNEL + "/31")
                    self.calls.append("status"); value = {"status_code": self.statuses.pop(0) if self.statuses else 1}; code = 0
                elif argv[3] == "check-binding":
                    self.calls.append("check-binding")
                    # The actual frozen command is mocked here; no SDK or packager runs.
                    check(read(argv[argv.index("--launch-binding") + 1]) == b)
                    value = {"binding_verified": 1} if self.precheck_ok else {"error_code": 7}; code = 0 if self.precheck_ok else 7
                else:
                    check(argv[3] == "collect" and self.calls[-1] == "status")
                    self.calls.append("collect"); code = 0 if self.collect_ok else 7
                    if self.collect_ok: publish_fake(self.collection, self.cfg, self.accepted)
                    value = {"collection_complete": 1} if self.collect_ok else {"error_code": 7}
                return SimpleNamespace(returncode=code, stdout=(json.dumps(value) + "\n").encode())
        with patch.multiple(sys.modules[__name__], ORIGIN_SHA=sha(origin), SIDECAR_SHA=sha(side), LAUNCH_BINDING_SHA=sha(binding)):
            def exercise(name, statuses, accepted=True, seconds=180):
                cfg, path, collection, state = approval(name, seconds); clock = Clock(); mock = MockRunner(cfg, collection, statuses, accepted)
                with patch(__name__ + ".COLLECTION", collection):
                    out = run(path, sha(path), sha(__file__), mock, clock.now, clock.sleep, clock.now)
                return cfg, path, collection, state, clock, mock, out
            cfg, path, collection, state, clock, mock, out = exercise("success", [2, 1, 3])
            check(out["error_code"] == 0 and out["accepted"] == 1 and mock.calls == ["check-binding", "status", "status", "status", "collect"])
            first_result = (state / "result.json").read_bytes(); deadline = read(state / "start.json")["deadline_unix"]
            with patch(__name__ + ".COLLECTION", collection):
                again = run(path, sha(path), sha(__file__), mock, clock.now, clock.sleep, clock.now)
            check(again["reused_result"] == 1 and mock.calls[-1] == "check-binding" and (state / "result.json").read_bytes() == first_result)
            check(read(state / "start.json")["deadline_unix"] == deadline)
            (collection / "selection.json").write_bytes(b"tampered")
            with patch(__name__ + ".COLLECTION", collection): fails(lambda: run(path, sha(path), sha(__file__), mock, clock.now, clock.sleep, clock.now))
            for name, status in (("error", 4), ("cancel", 5)):
                *_, runner, result = exercise(name, [status])
                check(result["outcome_code"] == 2 and result["error_code"] == 4 and "collect" not in runner.calls)
            *_, runner, result = exercise("negative", [3], accepted=False)
            check(result["outcome_code"] == 1 and result["accepted"] == 0 and runner.calls.count("collect") == 1)
            cfg, path, collection, state, clock, mock, out = exercise("deadline", [1, 1], seconds=90)
            check(out["outcome_code"] == 3 and "collect" not in mock.calls and read(state / "start.json")["deadline_unix"] == 1090.)
            cfg, path, collection, state = approval("restart"); clock = Clock(); clock.interrupt = True; mock = MockRunner(cfg, collection, [1, 3])
            with patch(__name__ + ".COLLECTION", collection):
                try: run(path, sha(path), sha(__file__), mock, clock.now, clock.sleep, clock.now)
                except KeyboardInterrupt: pass
                else: need(False)
                original_start = (state / "start.json").read_bytes()
                check(not (state / "result.json").exists())
                out = run(path, sha(path), sha(__file__), mock, clock.now, clock.sleep, clock.now)
                check(out["error_code"] == 0 and (state / "start.json").read_bytes() == original_start and mock.calls.count("collect") == 1)
            cfg, path, collection, state = approval("published"); publish_fake(collection, cfg, True); clock = Clock(); mock = MockRunner(cfg, collection, [])
            with patch(__name__ + ".COLLECTION", collection):
                out = run(path, sha(path), sha(__file__), mock, clock.now, clock.sleep, clock.now)
            check(out["error_code"] == 0 and mock.calls == ["check-binding"])
            cfg, path, collection, state = approval("checkfail"); clock = Clock(); mock = MockRunner(cfg, collection, [3]); mock.precheck_ok = False
            with patch(__name__ + ".COLLECTION", collection): fails(lambda: run(path, sha(path), sha(__file__), mock, clock.now, clock.sleep, clock.now))
            check(mock.calls == ["check-binding"])
            mock.precheck_ok = True; mock.collect_ok = False
            with patch(__name__ + ".COLLECTION", collection): out = run(path, sha(path), sha(__file__), mock, clock.now, clock.sleep, clock.now)
            check(out["outcome_code"] == 4 and out["error_code"] == 4 and read(state / "result.json")["collection"] is None)
            lock = root / "test.lock"
            with lease(lock, "synthetic"):
                fails(lambda: lease_probe(lock))
            with lease(lock, "synthetic"): check(True)
            check(lock.exists())
            cfg, path, collection, state = approval("approvalfail")
            with patch(__name__ + ".COLLECTION", collection):
                for key, value in (("watcher_sha256", "0" * 64), ("source_sha256", {}), ("poll_seconds", 1), ("host_max_seconds", 46801)):
                    bad = {**cfg, key: value}; write_json(path, bad)
                    fails(lambda: configuration(path, sha(path), sha(__file__)))
                write_json(path, cfg); fails(lambda: configuration(path, "0" * 64, sha(__file__)))
                with patch(__name__ + ".LAUNCH_BINDING_SHA", "0" * 64):
                    fails(lambda: configuration(path, sha(path), sha(__file__)))
        # Numeric parser never forwards a raw child's diagnostics, even on failure.
        fails(lambda: answer(SimpleNamespace(returncode=1, stdout=b"PRIVATE SYNTHETIC ERROR")))
        fails(lambda: answer(SimpleNamespace(returncode=0, stdout=b'{"raw":"PRIVATE"}')))
    emit(self_test_passed=1, checks=checks, network_used=0, provided_data_used=0, subprocesses_started=0)

def lease_probe(path):
    with lease(path, "synthetic_second"): pass

def main(argv=None):
    class Parser(argparse.ArgumentParser):
        def error(self, message): raise Error(2)
    try:
        parser = Parser(description=__doc__); sub = parser.add_subparsers(dest="command", required=True)
        sub.add_parser("self-test"); p = sub.add_parser("run")
        p.add_argument("--approval", type=Path, required=True); p.add_argument("--approval-sha", required=True); p.add_argument("--expected-self-sha", required=True)
        a = parser.parse_args(argv)
        if a.command == "self-test": self_test(); return 0
        out = run(a.approval, a.approval_sha, a.expected_self_sha); emit(**out); return out["error_code"]
    except KeyboardInterrupt: emit(interrupted=1, error_code=130); return 130
    except Exception as e:
        emit(error_code=getattr(e, "code", 1)); return getattr(e, "code", 1)

if __name__ == "__main__": sys.exit(main())
