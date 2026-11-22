"""PM-reviewed foreground controller; never starts a model/GPU job or cleans artifacts.

  SYSTEM_PYTHON -B finish_kaggle_parallel.py run --expected-self-sha APPROVED_SHA [--submit]
  VENV_PYTHON -B finish_kaggle_parallel.py self-test

Wait dual v3 COMPLETE every45s (maximum4h), run the exact pinned read-only
collector under system Python, then run the pinned fixed-grid controller under
.venv Python EXACTLY ONCE. A durable fusion_attempt prevents blind grid retries.
An interrupted completed fusion can be validated/recovered without rerunning it.
Query v2 is the existing completed collection; all paths below are fixed.

--submit is the explicit PM authorization flag for ONE CSV submission to ONLY
big-data-analysis-final-project-1, after strict dev>.711 and CSV validation.
Stable recipe/CSV descriptions and a durable PRE-CALL submission_attempt guard
duplicates. Ambiguous submission failures STOP; an explicit later restart can
only adopt a matching remote submission, never blindly submit again.

SDK2.2.5 official competition_submit/get_submission and typed paginated
list_submissions were inspected locally. No exception messages, URLs, reviews,
tokens, vocabulary, data rows or credentials enter output. Synthetic self-test
never imports/authenticates the SDK, sleeps, runs a grid or submits anything.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import traceback
import uuid

ROOT = Path(__file__).resolve().parent
SDK_PYTHON = Path("C:/Users/pure3/AppData/Local/Programs/Python/Python312/python.exe")
RUNNER_PYTHON = ROOT / ".venv/Scripts/python.exe"
PINS = {
    "collect_kaggle_e5_result.py": "f98cfc8c7da64f1b39693337d007f6ce173fab81e493a5718c18d09222853e3e",
    "run_parallel_dense_fusion.py": "1118bf4e317681d0d296184a8620618e53831704df24e470107b812d81f0b1fd",
    "gpu_parallel_dense_fusion.py": "42d07afcf103f9f20870e36ffbe4cfb573bf369a523feb3f08da79c261cf4d3d",
}
COMPETITION = "big-data-analysis-final-project-1"
KERNEL = "pure30101/data304-private-e5-dual-20261123/3"
OFFICIAL = "2025320605_final.csv"
POLL_SECONDS = 45
STATE = ROOT / "output/kaggle_20261123/parallel_controller"
DUAL_DIR = ROOT / "output/kaggle_20261123/collected/e5_dual"
QUERY_DIR = ROOT / "output/kaggle_20261123/query_completed/e5_query_full"
FUSION_DIR = ROOT / "gpu_runs/parallel_e5_kaggle_v1"
STAGE = 0


class Error(Exception):
    def __init__(self, code): self.code = code


class NumericParser(argparse.ArgumentParser):
    def error(self, message): raise Error(2)


def require(value, code=7):
    if not value: raise Error(code)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""): h.update(block)
    return h.hexdigest()


def signature(value): return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
def encoded(value): return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
def read(path): return json.loads(Path(path).read_text(encoding="utf-8-sig"))
def valid_sha(value): return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def emit(**values):
    require(all((type(v) in (int, float) and math.isfinite(v)) or (isinstance(v, str) and valid_sha(v))
        for v in values.values()), 7)
    print(json.dumps(values, sort_keys=True), flush=True)


def write_once(path, value):
    """Fsync then atomic no-overwrite publication, including PRE-submit attempts."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); payload = encoded(value)
    if path.exists(): require(path.read_bytes() == payload, 4); return
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("xb") as stream:
            stream.write(payload); stream.flush(); os.fsync(stream.fileno())
        try: os.link(temporary, path)
        except FileExistsError: require(path.read_bytes() == payload, 4)
    finally:
        if temporary.exists(): temporary.unlink()


def status_file(state, **fields):
    state.mkdir(parents=True, exist_ok=True)
    path = state / "controller_status.json"; temporary = path.with_suffix(".tmp")
    temporary.write_bytes(encoded({"stage": STAGE, **fields})); os.replace(temporary, path)


@contextlib.contextmanager
def controller_lock(state):
    state.mkdir(parents=True, exist_ok=True)
    with (state / "controller.lock").open("a+b") as stream:
        if stream.tell() == 0: stream.write(b"0"); stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError: raise Error(4) from None
        try: yield
        finally:
            stream.seek(0)
            if os.name == "nt": msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else: fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def verify_sources(expected_self=None):
    require(all((ROOT / name).is_file() and sha(ROOT / name) == value for name, value in PINS.items()), 7)
    if expected_self is not None: require(valid_sha(expected_self) and sha(Path(__file__)) == expected_self, 7)
    require(SDK_PYTHON.is_file() and RUNNER_PYTHON.is_file(), 3)
    return {**PINS, Path(__file__).name: sha(Path(__file__))}


class API:
    def __init__(self):
        import collect_kaggle_e5_result as collector
        self.collector, self.sdk = collector, collector.OfficialSDK()

    def status(self): return self.sdk.status(KERNEL)

    def matching(self, description):
        from kagglesdk.competitions.types.competition_api_service import ApiListSubmissionsRequest
        found, token, seen = [], None, set()
        while True:
            request = ApiListSubmissionsRequest(); request.competition_name = COMPETITION
            request.page_size = 20
            if token: request.page_token = token
            with self.collector.silent(), self.sdk.api.build_kaggle_client() as client:
                response = client.competitions.competition_api_client.list_submissions(request)
            found += [int(s.ref) for s in response.submissions or [] if s.description == description]
            token = response.next_page_token
            if not token: break
            require(token not in seen and len(seen) < 1000, 7); seen.add(token)
        return found

    def submit(self, path, description):
        with self.collector.silent():
            response = self.sdk.api.competition_submit(str(path), description, COMPETITION, quiet=True)
        require(type(response.ref) is int and response.ref > 0, 8)
        return response.ref

    def get(self, reference):
        with self.collector.silent():
            try: item = self.sdk.api.get_submission(reference)
            except Exception as error:
                response = getattr(error, "response", None)
                if response is not None and getattr(response, "status_code", None) == 404: return None
                raise
        return {"ref": int(item.ref), "description": item.description, "file_name": item.file_name,
            "total_bytes": item.total_bytes, "status": item.status.name, "public_score": item.public_score}


def wait_complete(api, state, seconds, now=time.monotonic, sleep=time.sleep):
    start = now()
    while True:
        status = api.status()
        code = {"QUEUED": 0, "RUNNING": 1, "COMPLETE": 2, "ERROR": 3,
            "CANCEL_REQUESTED": 4, "CANCEL_ACKNOWLEDGED": 5}.get(status)
        require(code is not None, 7)
        status_file(state, kernel_status_code=code, elapsed_seconds=now() - start)
        emit(waiting=1, kernel_status=code, elapsed_seconds=now() - start)
        if status == "COMPLETE": return
        require(status in ("QUEUED", "RUNNING"), 4)
        remaining = seconds - (now() - start); require(remaining > 0, 4)
        sleep(min(POLL_SECONDS, remaining))


def process(command, timeout):
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=timeout)
    # Child stderr is intentionally never echoed/saved: no URL/message leakage.
    require(result.returncode == 0, 4)


def collection_proof(directory, kind, reference):
    receipt = directory / "collection_receipt.json"
    require(receipt.is_file(), 3); proof = read(receipt)
    require(proof["kind"] == kind and proof["kernel"] == reference and proof["remote_status"] == "COMPLETE"
        and proof["weights_downloaded"] is False and proof["job_launched"] is False, 7)
    for name, expected in proof["files"].items():
        require(isinstance(name, str) and "\\" not in name and ":" not in name, 7)
        path = (directory / name).resolve()
        require(path.is_relative_to(directory.resolve()) and path.is_file()
            and path.stat().st_size == expected["size"] and sha(path) == expected["sha256"], 7)
    return {"receipt_sha256": sha(receipt), "accepted": proof["accepted"], "kind": kind}


def csv_contract(path, query_ids, product_ids):
    valid = set(str(v) for v in product_ids)
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        require(next(reader) == ["query_id"] + [f"item_id_{i}" for i in range(1, 11)], 7)
        count = 0
        for count, row in enumerate(reader, 1):
            require(count <= len(query_ids) and len(row) == 11 and row[0] == str(query_ids[count - 1])
                and len(set(row[1:])) == 10 and all(item in valid for item in row[1:]), 7)
        require(count == len(query_ids), 7)


def validate_rows(path):
    import numpy as np
    directory = ROOT / "gpu_runs/e5_seal_v1"; meta = read(directory / "seal.json")
    order = directory / "order.npz"; expected = meta["files"]["order.npz"]
    require(order.stat().st_size == expected["size"] and sha(order) == expected["sha256"], 7)
    with np.load(order, allow_pickle=False) as z:
        queries, products = z["test_ids"], z["products_ids"]
    require(len(queries) == len(set(queries.tolist())) == 19858
        and len(products) == len(set(products.tolist())) == 50000, 7)
    csv_contract(path, queries, products)


def validate_fusion():
    pm_path = FUSION_DIR / "pm_receipt.json"; require(pm_path.is_file(), 3); pm = read(pm_path)
    require(pm["audit_used"] is False and pm["test_tuning"] is False and pm["public_tuning"] is False
        and pm["submitted"] is False and pm["kaggle_measured"] is False
        and pm["parallel_module_sha256"] == PINS["gpu_parallel_dense_fusion.py"]
        and pm["baseline_preflight"]["frozen_eight_dev_recall_at_10"] == .711
        and pm["baseline_preflight"]["hits_at_10"] == 1422, 7)
    result = {"candidate_accepted": pm["fusion_accepted"], "pm_receipt_sha256": sha(pm_path),
        "dev_recall_at_10": pm.get("dev_recall_at_10", .711)}
    if not pm["new_grid_executed"]:
        require(pm["fusion_accepted"] is False and pm["test_exported"] is False, 7); return result
    recipe_path = FUSION_DIR / "recipe.json"; recipe = read(recipe_path); body = dict(recipe)
    fingerprint = body.pop("fingerprint")
    require(signature(body) == fingerprint == pm["recipe_fingerprint"]
        and sha(recipe_path) == pm["recipe_sha256"] and recipe["base_weights_frozen"] is True
        and all(recipe[n] is False for n in ("audit_used", "test_tuning", "public_tuning"))
        and recipe["grid"] == [0., 1., 2., 4.] and recipe["offset"] == 30
        and recipe["code_hashes"]["gpu_parallel_dense_fusion.py"] == PINS["gpu_parallel_dense_fusion.py"]
        and recipe["plan_sha256"] == sha(ROOT / "GPU_PARALLEL_DENSE_PLAN.json")
        and recipe["grid_amendment_sha256"] == sha(ROOT / "GPU_PARALLEL_GRID_AMENDMENT.json"), 7)
    trials = recipe["trials"]; best = max(trials, key=lambda t: t["dev_recall_at_10"])
    base_path = ROOT / "gpu_runs/eight_lora_resume2_v1/recipe.json"; base = read(base_path)
    require(trials[0]["dev_recall_at_10"] == .711 and recipe["best"] == best
        and recipe["provenance"]["eight"]["recipe_sha256"] == sha(base_path)
        and recipe["weights"] == {**base["weights"], "dual": best["dual"], "query_full": best["query_full"]}
        and recipe["accepted"] is (best["dev_recall_at_10"] > .711) is pm["fusion_accepted"]
        and recipe["dev_recall_at_10"] == best["dev_recall_at_10"] == result["dev_recall_at_10"], 7)
    result.update(recipe_fingerprint=fingerprint, recipe_sha256=sha(recipe_path))
    if not recipe["accepted"]:
        require(pm["test_exported"] is False and not (FUSION_DIR / OFFICIAL).exists(), 7); return result
    prediction_path = FUSION_DIR / "prediction_receipt.json"; prediction = read(prediction_path)
    target = FUSION_DIR / OFFICIAL; csv_sha = sha(target)
    require(pm["test_exported"] is True and pm["rows"] == prediction["rows"] == 19858
        and pm["items_per_row"] == prediction["items_per_row"] == 10
        and all(prediction[n] is False for n in ("gold_used", "audit_used", "test_tuning", "public_tuning", "kaggle_claim"))
        and prediction["recipe_fingerprint"] == fingerprint and prediction["provenance"] == recipe["provenance"]
        and prediction["base_weights_frozen"] is True
        and prediction["plan_sha256"] == recipe["plan_sha256"]
        and prediction["grid_amendment_sha256"] == recipe["grid_amendment_sha256"]
        and prediction["weights"] == recipe["weights"]
        and csv_sha == sha(FUSION_DIR / "predictions.csv") == pm["csv_sha256"] == prediction["csv_sha256"]
        and prediction["csv_files"] == {"predictions.csv": csv_sha, OFFICIAL: csv_sha}
        and sha(prediction_path) == pm["prediction_receipt_sha256"], 7)
    validate_rows(target)
    result.update(csv_sha256=csv_sha, csv_bytes=target.stat().st_size, rows=19858, items_per_row=10)
    return result


def fusion_command():
    return [str(RUNNER_PYTHON), "-B", str(ROOT / "run_parallel_dense_fusion.py"), "run",
        "--dual-dir", str(DUAL_DIR), "--query-full-dir", str(QUERY_DIR), "--run-dir", str(FUSION_DIR)]


def fusion_attempt(cohort):
    return {"cohort": cohort, "runner_sha256": PINS["run_parallel_dense_fusion.py"],
        "consumer_sha256": PINS["gpu_parallel_dense_fusion.py"], "command_sha256": signature(fusion_command())}


def fusion_once(state, cohort, invoke=process, verify=validate_fusion):
    attempt_path, done_path = state / "fusion_attempt.json", state / "fusion_done.json"
    expected = fusion_attempt(cohort)
    if attempt_path.exists(): require(read(attempt_path) == expected, 7)
    if done_path.exists():
        require(attempt_path.is_file(), 7)
        outcome = verify(); require(read(done_path) == outcome, 7); return outcome
    if attempt_path.exists():
        require((FUSION_DIR / "pm_receipt.json").is_file(), 8)  # NEVER retry an ambiguous grid
        outcome = verify(); write_once(done_path, outcome); return outcome
    require(not FUSION_DIR.exists(), 4)
    write_once(attempt_path, expected)
    invoke(fusion_command(), 3600)
    outcome = verify(); write_once(done_path, outcome)
    return outcome


def submit_once(api, state, outcome, enabled, score_seconds, now=time.monotonic, sleep=time.sleep):
    if not enabled: return {"submitted": False, "kaggle_measured": False}
    require(outcome["candidate_accepted"] is True and outcome["dev_recall_at_10"] > .711, 7)
    target = FUSION_DIR / OFFICIAL
    require(sha(target) == outcome["csv_sha256"], 7)
    description = "pm-parallel-" + outcome["recipe_fingerprint"][:20] + "-" + outcome["csv_sha256"][:16]
    payload = {"competition": COMPETITION, "description": description,
        "recipe_fingerprint": outcome["recipe_fingerprint"], "csv_sha256": outcome["csv_sha256"],
        "csv_bytes": target.stat().st_size, "filename": OFFICIAL}
    attempt, ack, scored = state / "submission_attempt.json", state / "submission_ack.json", state / "submission_score.json"
    if attempt.exists(): require(read(attempt) == payload, 7)
    if ack.exists():
        saved = read(ack); require(saved["attempt"] == payload and type(saved["ref"]) is int and saved["ref"] > 0, 7)
        reference = saved["ref"]
    else:
        matches = api.matching(description)
        require(len(matches) <= 1 and all(type(ref) is int and ref > 0 for ref in matches), 8)
        if matches:
            reference = matches[0]; write_once(attempt, payload)
        else:
            require(not attempt.exists(), 8)  # prior call may have succeeded; NEVER blind-resubmit
            write_once(attempt, payload)  # durable BEFORE the only mutating call
            try:
                reference = api.submit(target, description)
                require(type(reference) is int and reference > 0 and sha(target) == outcome["csv_sha256"], 8)
            except BaseException as error:
                write_once(state / "submission_ambiguous.json", {"attempt": payload, "error_type": type(error).__name__})
                raise Error(8) from None
        write_once(ack, {"attempt": payload, "ref": reference})
    start = now()
    while True:
        current = api.get(reference)
        if current is not None:
            require(current["ref"] == reference and current["description"] == description
                and Path(current["file_name"]).name == OFFICIAL
                and current["total_bytes"] == outcome["csv_bytes"], 7)
            require(current["status"] != "ERROR", 8)
            if current["status"] == "COMPLETE" and current["public_score"] != "":
                score = float(current["public_score"]); require(math.isfinite(score) and 0 <= score <= 1, 7)
                result = {"submitted": True, "kaggle_measured": True, "submission_ref": reference,
                    "public_score": score, "competition": COMPETITION,
                    "recipe_fingerprint": outcome["recipe_fingerprint"], "csv_sha256": outcome["csv_sha256"]}
                write_once(scored, result); return result
        emit(submission_pending=1, submission_ref=reference, elapsed_seconds=now() - start)
        remaining = score_seconds - (now() - start); require(remaining > 0, 8)
        sleep(min(POLL_SECONDS, remaining))


def run(args):
    global STAGE
    require(Path(sys.executable).resolve() == SDK_PYTHON.resolve(), 2)
    sources = verify_sources(args.expected_self_sha)
    require(0 < args.max_wait_seconds <= 14400 and 0 < args.score_wait_seconds <= 14400, 2)
    launch = {"sources": sources, "sdk_python": str(SDK_PYTHON), "runner_python": str(RUNNER_PYTHON),
        "dual_dir": str(DUAL_DIR), "query_dir": str(QUERY_DIR), "fusion_dir": str(FUSION_DIR),
        "submit_authorized": args.submit, "competition": COMPETITION,
        "poll_seconds": POLL_SECONDS, "max_wait_seconds": args.max_wait_seconds, "score_wait_seconds": args.score_wait_seconds}
    with controller_lock(STATE):
        write_once(STATE / "launch.json", launch)
        if (STATE / "result.json").exists():
            result = read(STATE / "result.json")
            if result["candidate"]["candidate_accepted"]: require(validate_fusion() == result["candidate"], 7)
            emit(controller_complete=1, submitted=int(result["submission"]["submitted"])); return result
        api = API(); STAGE = 1
        wait_complete(api, STATE, args.max_wait_seconds)
        verify_sources(args.expected_self_sha)
        STAGE = 2
        collect_command = [str(SDK_PYTHON), "-B", str(ROOT / "collect_kaggle_e5_result.py"), "collect",
            "--kind", "dual", "--output-dir", str(DUAL_DIR)]
        if not (STATE / "collection_done.json").exists():
            process(collect_command, 2400)
            cohort = {"dual": collection_proof(DUAL_DIR, "dual", KERNEL),
                "query": collection_proof(QUERY_DIR, "query", "pure30101/data304-query-full-20261123/2")}
            write_once(STATE / "collection_done.json", cohort)
        else:
            cohort = {"dual": collection_proof(DUAL_DIR, "dual", KERNEL),
                "query": collection_proof(QUERY_DIR, "query", "pure30101/data304-query-full-20261123/2")}
            require(cohort == read(STATE / "collection_done.json"), 7)
        STAGE = 3; verify_sources(args.expected_self_sha)
        outcome = fusion_once(STATE, cohort)
        STAGE = 4; verify_sources(args.expected_self_sha)
        submission = submit_once(api, STATE, outcome, args.submit and outcome["candidate_accepted"], args.score_wait_seconds)
        result = {"sources": sources, "candidate": outcome, "submission": submission,
            "audit_used": False, "gpu_job_launched": False, "cleanup_performed": False}
        write_once(STATE / "result.json", result); status_file(STATE, complete=True)
        final = {"controller_complete": 1, "candidate_accepted": int(outcome["candidate_accepted"]),
            "submitted": int(submission["submitted"])}
        if submission["kaggle_measured"]: final["public_score"] = submission["public_score"]
        if outcome["candidate_accepted"]: final["csv_sha256"] = outcome["csv_sha256"]
        emit(**final)
        return result


def self_test():
    from unittest.mock import patch
    checks = 0
    verify_sources(); checks += 1
    def fails(fn, code):
        try: fn()
        except Error as error: require(error.code == code)
        else: require(False)
    class Clock:
        def __init__(self): self.value = 0
        def now(self): return self.value
        def sleep(self, seconds): require(0 < seconds <= 45); self.value += seconds
    with tempfile.TemporaryDirectory(prefix="parallel_controller_synthetic_") as temporary:
        root = Path(temporary); state = root / "state"; state.mkdir(); folder = root / "fusion"; folder.mkdir()
        target = folder / OFFICIAL
        rows = [["synthetic_0"] + [str(i) for i in range(10)], ["synthetic_1"] + [str(i) for i in range(10, 20)]]
        with target.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream); writer.writerow(["query_id"] + [f"item_id_{i}" for i in range(1, 11)]); writer.writerows(rows)
        csv_contract(target, ["synthetic_0", "synthetic_1"], [str(i) for i in range(24)]); checks += 1
        fails(lambda: csv_contract(target, ["wrong", "synthetic_1"], [str(i) for i in range(24)]), 7); checks += 1
        outcome = {"candidate_accepted": True, "dev_recall_at_10": .72, "recipe_fingerprint": "a" * 64,
            "csv_sha256": sha(target), "csv_bytes": target.stat().st_size}
        class FakeAPI:
            def __init__(self, directory, matches=None, ambiguous=False):
                self.directory, self.matches, self.ambiguous = directory, matches or [], ambiguous
                self.submits, self.statuses = 0, ["RUNNING", "COMPLETE"]
            def status(self): return self.statuses.pop(0)
            def matching(self, description): self.description = description; return self.matches
            def submit(self, path, description):
                require((self.directory / "submission_attempt.json").is_file())
                self.submits += 1; self.description = description
                if self.ambiguous: raise RuntimeError("synthetic ambiguous failure")
                return 123
            def get(self, reference):
                return {"ref": reference, "description": self.description, "file_name": OFFICIAL,
                    "total_bytes": outcome["csv_bytes"], "status": "COMPLETE", "public_score": ".72"}
        api = FakeAPI(state); clock = Clock()
        with contextlib.redirect_stdout(io.StringIO()): wait_complete(api, state, 100, clock.now, clock.sleep)
        require(clock.value == 45, 7); checks += 1
        api.statuses = ["ERROR"]
        with contextlib.redirect_stdout(io.StringIO()): fails(lambda: wait_complete(api, state, 100, clock.now, clock.sleep), 4)
        checks += 1
        with patch(__name__ + ".FUSION_DIR", folder):
            require(submit_once(api, state, outcome, False, 100)["submitted"] is False and api.submits == 0); checks += 1
            result = submit_once(api, state, outcome, True, 100, clock.now, clock.sleep)
            require(api.submits == 1 and result["public_score"] == .72 and (state / "submission_attempt.json").is_file()); checks += 1
            submit_once(api, state, outcome, True, 100, clock.now, clock.sleep)
            require(api.submits == 1, 7); checks += 1
            duplicate_state = root / "remote-existing"; duplicate_state.mkdir()
            duplicate = FakeAPI(duplicate_state, [456]); result = submit_once(duplicate, duplicate_state, outcome, True, 100)
            require(duplicate.submits == 0 and result["submission_ref"] == 456); checks += 1
            ambiguous_state = root / "ambiguous"; ambiguous_state.mkdir(); ambiguous = FakeAPI(ambiguous_state, ambiguous=True)
            fails(lambda: submit_once(ambiguous, ambiguous_state, outcome, True, 100), 8)
            require(ambiguous.submits == 1 and (ambiguous_state / "submission_ambiguous.json").is_file()); checks += 1
            fails(lambda: submit_once(ambiguous, ambiguous_state, outcome, True, 100), 8)
            require(ambiguous.submits == 1, 7); checks += 1
            ambiguous.matches = [789]
            result = submit_once(ambiguous, ambiguous_state, outcome, True, 100)
            require(ambiguous.submits == 1 and result["submission_ref"] == 789); checks += 1
            multiple_state = root / "multiple"; multiple_state.mkdir(); multiple = FakeAPI(multiple_state, [1, 2])
            fails(lambda: submit_once(multiple, multiple_state, outcome, True, 100), 8)
            require(multiple.submits == 0); checks += 1
            fusion_state = root / "ambiguous-grid"; fusion_state.mkdir()
            write_once(fusion_state / "fusion_attempt.json", fusion_attempt({}))
            calls = []
            fails(lambda: fusion_once(fusion_state, {}, invoke=lambda *a: calls.append(a), verify=lambda: outcome), 8)
            require(not calls, 7); checks += 1
        grid_state = root / "grid-state"; grid_state.mkdir(); grid_target = root / "grid-target"
        with patch(__name__ + ".FUSION_DIR", grid_target):
            invocations = []
            def fake_process(command, timeout):
                require((grid_state / "fusion_attempt.json").is_file()
                    and command[0] == str(RUNNER_PYTHON) and command == fusion_command(), 7)
                invocations.append(command); grid_target.mkdir()
                write_once(grid_target / "pm_receipt.json", {"synthetic_complete": True})
            fusion_once(grid_state, {}, fake_process, lambda: outcome)
            fusion_once(grid_state, {}, fake_process, lambda: outcome)
            require(len(invocations) == 1, 7); checks += 1
            (grid_state / "fusion_done.json").unlink()  # simulated crash after child completion
            fusion_once(grid_state, {}, fake_process, lambda: outcome)
            require(len(invocations) == 1 and (grid_state / "fusion_done.json").is_file(), 7); checks += 1
            wrong = read(grid_state / "fusion_attempt.json"); wrong["cohort"] = {"wrong": True}
            (grid_state / "fusion_attempt.json").write_bytes(encoded(wrong))
            fails(lambda: fusion_once(grid_state, {}, fake_process, lambda: outcome), 7); checks += 1
    emit(self_test_passed=1, checks=checks, network_executed=0, real_grid_executed=0, real_submission_executed=0)


def main(argv=None):
    parser = NumericParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True, parser_class=NumericParser)
    p = sub.add_parser("run"); p.add_argument("--expected-self-sha", required=True)
    p.add_argument("--submit", action="store_true")
    p.add_argument("--max-wait-seconds", type=int, default=14400)
    p.add_argument("--score-wait-seconds", type=int, default=3600)
    sub.add_parser("self-test")
    try:
        args = parser.parse_args(argv)
        if args.command == "self-test": self_test()
        else: run(args)
        return 0
    except KeyboardInterrupt: emit(interrupted=1); return 130
    except BaseException as error:
        if isinstance(error, SystemExit) and error.code in (0, None): return 0
        code = getattr(error, "code", 1)
        if type(code) is not int or code <= 0 or code > 255: code = 1
        if STAGE:
            try: status_file(STATE, error_code=code, error_type=type(error).__name__)
            except Exception: pass
        emit(error_code=code, stage=STAGE); return code


if __name__ == "__main__": sys.exit(main())
