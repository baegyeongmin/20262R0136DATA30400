"""Conditional PM foreground controller for Large v2; NOT started by preparation.

SYSTEM_PYTHON -B finish_kaggle_large.py run --expected-self-sha APPROVED_SHA [--submit]
VENV_PYTHON -B finish_kaggle_large.py self-test

Fail closed until PM supplies the approved run_large_dense_fusion.py SHA below.
Wait Large v2 COMPLETE (45s/max4h), selectively collect metadata/scores/best_dev/
anchors derivation only, then consume the COMPLETED prior parallel recipe.
PM_LARGE_FUSION_USE_POLICY.json is mandatory: missing prior recipe aborts;
the approved Large runner internally passes --incumbent-run to the consumer.
No omission fallback, retuning of incumbent weights, or public-score selection.

Reuses the frozen parent controller's SDK, lock, poll, atomic journal, CSV
validator and submission_once. Only this process's imported module globals are
temporarily rebound; no parent file or other process is modified. Separate
Large state/attempt ledgers prevent repeated grids/submissions. --submit is
explicit PM authorization, only after a STRICT incumbent gain. No model/job
launch, cleanup, network or execution in synthetic tests.
"""
from __future__ import annotations

import argparse
import contextlib
import io
from pathlib import Path
import sys
import tempfile

import finish_kaggle_parallel as shared

ROOT = Path(__file__).resolve().parent
LARGE_RUNNER_SHA = "fe32c6ba0155711d9a805accc9e6a67855134882da2a5f53274ed55c73bcdd23"
FIXED = {
    "finish_kaggle_parallel.py": "658f9affb2884877f210f949ef143d1ee4e4d3aec009caccb8149e0048437012",
    "collect_kaggle_e5_result.py": "f98cfc8c7da64f1b39693337d007f6ce173fab81e493a5718c18d09222853e3e",
    "run_parallel_dense_fusion.py": "1118bf4e317681d0d296184a8620618e53831704df24e470107b812d81f0b1fd",
    "gpu_parallel_dense_fusion.py": "42d07afcf103f9f20870e36ffbe4cfb573bf369a523feb3f08da79c261cf4d3d",
    "gpu_large_dense_fusion.py": "97696c6152e06e43d96b8f6a7b1da624b83d270ddba16f4461a55bff5f4beab1",
    "GPU_LARGE_FUSION_PLAN.json": "837afd3792433b780e69a060b912b0c233e636e5d55b419428010ea467589c01",
    "PM_LARGE_FUSION_USE_POLICY.json": "c5caffbddede2a8252bc597a64771c0c8c2fac92e163e69baf64707d0a822ce2",
}
KERNEL = "pure30101/data304-large-query-20261123/2"
STATE = ROOT / "output/kaggle_20261123/large_controller"
LARGE_DIR = ROOT / "output/kaggle_20261123/collected/e5_large_query"
DUAL_DIR = ROOT / "output/kaggle_20261123/collected/e5_dual"
QUERY_DIR = ROOT / "output/kaggle_20261123/query_completed/e5_query_full"
INCUMBENT = ROOT / "gpu_runs/parallel_e5_kaggle_v1"
FUSION_DIR = ROOT / "gpu_runs/large_e5_kaggle_v1"
PRIOR_STATE = ROOT / "output/kaggle_20261123/parallel_controller"
STAGE = 0
require, Error, sha, read, signature = shared.require, shared.Error, shared.sha, shared.read, shared.signature
write_once, emit = shared.write_once, shared.emit


@contextlib.contextmanager
def parent_context(fusion_dir=None):
    """Private in-memory bindings only; the running parent is another OS process."""
    values = {"KERNEL": KERNEL, "STATE": STATE, "FUSION_DIR": fusion_dir or FUSION_DIR, "STAGE": STAGE}
    previous = {n: getattr(shared, n) for n in values}
    try:
        for name, value in values.items(): setattr(shared, name, value)
        yield
    finally:
        for name, value in previous.items(): setattr(shared, name, value)


def verify_sources(expected_self=None, require_runner=True):
    require(all((ROOT / n).is_file() and sha(ROOT / n) == value for n, value in FIXED.items()), 7)
    if expected_self is not None:
        require(shared.valid_sha(expected_self) and sha(Path(__file__)) == expected_self, 7)
    if require_runner:
        require(shared.valid_sha(LARGE_RUNNER_SHA), 3)
        require((ROOT / "run_large_dense_fusion.py").is_file()
            and sha(ROOT / "run_large_dense_fusion.py") == LARGE_RUNNER_SHA, 7)
    policy = read(ROOT / "PM_LARGE_FUSION_USE_POLICY.json")
    require(policy["required_incumbent_run"] == "gpu_runs/parallel_e5_kaggle_v1"
        and policy["consumer_sha256"] == FIXED["gpu_large_dense_fusion.py"]
        and policy["plan_sha256"] == FIXED["GPU_LARGE_FUSION_PLAN.json"], 7)
    return {**FIXED, "run_large_dense_fusion.py": LARGE_RUNNER_SHA, Path(__file__).name: sha(Path(__file__))}


def incumbent_state():
    for name in ("recipe.json", "dev_receipt.json", "pm_receipt.json"):
        require((INCUMBENT / name).is_file(), 3)  # forbidden to fall back by omission
    require((PRIOR_STATE / "fusion_done.json").is_file(), 3)
    with parent_context(INCUMBENT): prior = shared.validate_fusion()
    require(read(PRIOR_STATE / "fusion_done.json") == prior, 7)
    recipe = read(INCUMBENT / "recipe.json")
    return {"required_incumbent_run": "gpu_runs/parallel_e5_kaggle_v1",
        "recipe_sha256": sha(INCUMBENT / "recipe.json"), "recipe_fingerprint": recipe["fingerprint"],
        "pm_receipt_sha256": sha(INCUMBENT / "pm_receipt.json"), "cohort_accepted": recipe["accepted"],
        "incumbent_dev_recall_at_10": recipe["dev_recall_at_10"] if recipe["accepted"] else .711}


def validate_gain(outcome):
    require(outcome["incumbent_dev_recall_at_10"] >= .711
        and outcome["candidate_accepted"] is (outcome["dev_recall_at_10"] > outcome["incumbent_dev_recall_at_10"]), 7)


def validate_large(held):
    pm_path = FUSION_DIR / "pm_receipt.json"; require(pm_path.is_file(), 3); pm = read(pm_path)
    require(all(pm[n] is False for n in ("audit_used", "test_tuning", "public_tuning", "submitted", "kaggle_measured"))
        and pm["consumer_sha256"] == FIXED["gpu_large_dense_fusion.py"]
        and pm["use_policy_sha256"] == FIXED["PM_LARGE_FUSION_USE_POLICY.json"]
        and pm["baseline_preflight"]["frozen_eight_dev_recall_at_10"] == .711
        and pm["baseline_preflight"]["hits_at_10"] == 1422
        and all(pm["incumbent"][n] == held[n] for n in
            ("recipe_sha256", "recipe_fingerprint", "pm_receipt_sha256", "cohort_accepted", "incumbent_dev_recall_at_10"))
        and pm["incumbent"]["incumbent_run"] == held["required_incumbent_run"], 7)
    outcome = {"candidate_accepted": pm["fusion_accepted"], "pm_receipt_sha256": sha(pm_path),
        "incumbent_dev_recall_at_10": held["incumbent_dev_recall_at_10"],
        "dev_recall_at_10": pm.get("dev_recall_at_10", held["incumbent_dev_recall_at_10"])}
    validate_gain(outcome)
    if not pm["new_grid_executed"]:
        require(pm["fusion_accepted"] is False and pm["test_exported"] is False, 7); return outcome
    import gpu_large_dense_fusion as consumer
    recipe_path = FUSION_DIR / "recipe.json"; recipe = read(recipe_path); consumer.validate_recipe(recipe)
    prior = recipe["provenance"]["incumbent"]
    require(recipe["fingerprint"] == pm["recipe_fingerprint"] and sha(recipe_path) == pm["recipe_sha256"]
        and recipe["incumbent_dev_recall_at_10"] == held["incumbent_dev_recall_at_10"]
        and recipe["accepted"] is pm["fusion_accepted"] and recipe["dev_recall_at_10"] == outcome["dev_recall_at_10"]
        and recipe["plan_sha256"] == FIXED["GPU_LARGE_FUSION_PLAN.json"]
        and prior["cohort_recipe"] is not None and prior["cohort_recipe"]["recipe_sha256"] == held["recipe_sha256"]
        and prior["mode"] == ("cohort" if held["cohort_accepted"] else "eight"), 7)
    outcome.update(recipe_fingerprint=recipe["fingerprint"], recipe_sha256=sha(recipe_path))
    if not recipe["accepted"]:
        require(pm["test_exported"] is False and not (FUSION_DIR / shared.OFFICIAL).exists(), 7); return outcome
    prediction_path = FUSION_DIR / "prediction_receipt.json"; prediction = read(prediction_path)
    target = FUSION_DIR / shared.OFFICIAL; csv_sha = sha(target)
    require(pm["test_exported"] is True and pm["rows"] == prediction["rows"] == 19858
        and pm["items_per_row"] == prediction["items_per_row"] == 10
        and prediction["recipe_fingerprint"] == recipe["fingerprint"] and prediction["weights"] == recipe["weights"]
        and prediction["provenance"] == recipe["provenance"]
        and prediction["cohort_recipe"] == prior["cohort_recipe"] and prediction["incumbent_weights_frozen"] is True
        and prediction["plan_sha256"] == FIXED["GPU_LARGE_FUSION_PLAN.json"]
        and all(prediction[n] is False for n in ("gold_used", "audit_used", "test_tuning", "public_tuning", "kaggle_claim"))
        and csv_sha == sha(FUSION_DIR / "predictions.csv") == prediction["csv_sha256"] == pm["csv_sha256"]
        and prediction["csv_files"] == {"predictions.csv": csv_sha, shared.OFFICIAL: csv_sha}
        and sha(prediction_path) == pm["prediction_receipt_sha256"], 7)
    shared.validate_rows(target)
    outcome.update(csv_sha256=csv_sha, csv_bytes=target.stat().st_size, rows=19858, items_per_row=10)
    return outcome


def fusion_command():
    # Approved runner verifies policy and internally ALWAYS passes --incumbent-run.
    return [str(shared.RUNNER_PYTHON), "-B", str(ROOT / "run_large_dense_fusion.py"), "run",
        "--large-dir", str(LARGE_DIR), "--dual-dir", str(DUAL_DIR), "--query-full-dir", str(QUERY_DIR),
        "--run-dir", str(FUSION_DIR)]


def fusion_once(state, held, collection, invoke=shared.process, verify=None):
    verify = verify or (lambda: validate_large(held))
    expected = {"incumbent": held, "collection": collection, "runner_sha256": LARGE_RUNNER_SHA,
        "consumer_sha256": FIXED["gpu_large_dense_fusion.py"], "command_sha256": signature(fusion_command())}
    attempt, done = state / "fusion_attempt.json", state / "fusion_done.json"
    if attempt.exists(): require(read(attempt) == expected, 7)
    if done.exists():
        require(attempt.is_file(), 7); outcome = verify(); require(read(done) == outcome, 7); return outcome
    if attempt.exists():
        require((FUSION_DIR / "pm_receipt.json").is_file(), 8)
        outcome = verify(); write_once(done, outcome); return outcome
    require(not FUSION_DIR.exists(), 4)
    write_once(attempt, expected); invoke(fusion_command(), 3600)
    outcome = verify(); write_once(done, outcome); return outcome


def run(args):
    global STAGE
    require(Path(sys.executable).resolve() == shared.SDK_PYTHON.resolve(), 2)
    sources = verify_sources(args.expected_self_sha)  # pending runner -> STOP before SDK auth/network
    require(0 < args.max_wait_seconds <= 14400 and 0 < args.score_wait_seconds <= 14400, 2)
    launch = {"sources": sources, "required_incumbent_run": "gpu_runs/parallel_e5_kaggle_v1",
        "large_dir": str(LARGE_DIR), "fusion_dir": str(FUSION_DIR), "submit_authorized": args.submit,
        "competition": shared.COMPETITION, "poll_seconds": 45,
        "max_wait_seconds": args.max_wait_seconds, "score_wait_seconds": args.score_wait_seconds,
        "sdk_python": str(shared.SDK_PYTHON), "runner_python": str(shared.RUNNER_PYTHON)}
    with shared.controller_lock(STATE), parent_context():
        write_once(STATE / "launch.json", launch)
        if (STATE / "result.json").exists():
            result = read(STATE / "result.json"); held = incumbent_state()
            require(validate_large(held) == result["candidate"], 7)
            emit(controller_complete=1, submitted=int(result["submission"]["submitted"])); return result
        STAGE = shared.STAGE = 1; api = shared.API()
        shared.wait_complete(api, STATE, args.max_wait_seconds)
        verify_sources(args.expected_self_sha); STAGE = shared.STAGE = 2
        held = incumbent_state()  # missing prior recipe aborts, even if Large is eligible
        if not (STATE / "collection_done.json").exists():
            shared.process([str(shared.SDK_PYTHON), "-B", str(ROOT / "collect_kaggle_e5_result.py"), "collect",
                "--kind", "large", "--output-dir", str(LARGE_DIR)], 2400)
        collection = shared.collection_proof(LARGE_DIR, "large", KERNEL)
        write_once(STATE / "collection_done.json", collection)
        STAGE = shared.STAGE = 3; verify_sources(args.expected_self_sha)
        require(incumbent_state() == held, 7)
        outcome = fusion_once(STATE, held, collection); validate_gain(outcome)
        STAGE = shared.STAGE = 4; verify_sources(args.expected_self_sha)
        require(incumbent_state() == held, 7)
        submission = shared.submit_once(api, STATE, outcome, args.submit and outcome["candidate_accepted"], args.score_wait_seconds)
        result = {"sources": sources, "incumbent": held, "candidate": outcome, "submission": submission,
            "audit_used": False, "public_tuning": False, "gpu_job_launched": False, "cleanup_performed": False}
        write_once(STATE / "result.json", result); shared.status_file(STATE, complete=True)
        final = {"controller_complete": 1, "candidate_accepted": int(outcome["candidate_accepted"]),
            "submitted": int(submission["submitted"])}
        if submission["kaggle_measured"]: final["public_score"] = submission["public_score"]
        if outcome["candidate_accepted"]: final["csv_sha256"] = outcome["csv_sha256"]
        emit(**final); return result


def self_test():
    from unittest.mock import patch
    checks = 0; verify_sources(require_runner=False); checks += 1
    def fails(fn, code):
        try: fn()
        except Error as error: require(error.code == code)
        else: require(False)
    with patch(__name__ + ".LARGE_RUNNER_SHA", None): fails(verify_sources, 3)
    checks += 1
    before = {n: getattr(shared, n) for n in ("KERNEL", "FUSION_DIR", "STATE", "STAGE")}
    with parent_context():
        require(shared.KERNEL == KERNEL and shared.FUSION_DIR == FUSION_DIR and shared.STATE == STATE
            and shared.STATE != before["STATE"] and shared.FUSION_DIR != before["FUSION_DIR"], 7); checks += 1
    require(before == {n: getattr(shared, n) for n in before}, 7); checks += 1
    fails(lambda: validate_gain({"candidate_accepted": True, "dev_recall_at_10": .72, "incumbent_dev_recall_at_10": .73}), 7); checks += 1
    validate_gain({"candidate_accepted": True, "dev_recall_at_10": .74, "incumbent_dev_recall_at_10": .73}); checks += 1
    with tempfile.TemporaryDirectory(prefix="large_controller_synthetic_") as temporary:
        root = Path(temporary); state = root / "state"; state.mkdir(); fusion = root / "fusion"
        with patch(__name__ + ".INCUMBENT", root / "missing-prior"):
            fails(incumbent_state, 3); checks += 1
        held = {"required_incumbent_run": "gpu_runs/parallel_e5_kaggle_v1", "recipe_sha256": "a" * 64,
            "incumbent_dev_recall_at_10": .73}
        outcome = {"candidate_accepted": True, "dev_recall_at_10": .74, "incumbent_dev_recall_at_10": .73}
        calls = []
        with patch(__name__ + ".FUSION_DIR", fusion), patch(__name__ + ".LARGE_RUNNER_SHA", "b" * 64):
            def fake_process(command, timeout):
                require((state / "fusion_attempt.json").is_file() and command == fusion_command()
                    and command[0] == str(shared.RUNNER_PYTHON) and "--large-dir" in command, 7)
                calls.append(command); fusion.mkdir(); write_once(fusion / "pm_receipt.json", {"synthetic": True})
            fusion_once(state, held, {}, fake_process, lambda: outcome)
            fusion_once(state, held, {}, fake_process, lambda: outcome)
            require(len(calls) == 1, 7); checks += 1
            (state / "fusion_done.json").unlink()
            fusion_once(state, held, {}, fake_process, lambda: outcome)
            require(len(calls) == 1, 7); checks += 1
            fails(lambda: fusion_once(state, {**held, "recipe_sha256": "c" * 64}, {}, fake_process, lambda: outcome), 7); checks += 1
        with parent_context():
            class NoNetwork:
                def __getattr__(self, name): raise AssertionError("synthetic no SDK calls allowed")
            require(shared.submit_once(NoNetwork(), state, outcome, False, 100)["submitted"] is False, 7); checks += 1
        require(before == {n: getattr(shared, n) for n in before}, 7); checks += 1
    emit(self_test_passed=1, checks=checks, runner_approved=int(shared.valid_sha(LARGE_RUNNER_SHA)),
        network_executed=0, real_grid_executed=0, real_submission_executed=0)


def main(argv=None):
    parser = shared.NumericParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True, parser_class=shared.NumericParser)
    p = sub.add_parser("run"); p.add_argument("--expected-self-sha", required=True)
    p.add_argument("--submit", action="store_true"); p.add_argument("--max-wait-seconds", type=int, default=14400)
    p.add_argument("--score-wait-seconds", type=int, default=3600); sub.add_parser("self-test")
    try:
        args = parser.parse_args(argv)
        if args.command == "self-test": self_test()
        else: run(args)
        return 0
    except KeyboardInterrupt: emit(interrupted=1); return 130
    except BaseException as error:
        if isinstance(error, SystemExit) and error.code in (None, 0): return 0
        code = getattr(error, "code", 1)
        if type(code) is not int or code <= 0 or code > 255: code = 1
        if STAGE:
            try:
                with parent_context(): shared.status_file(STATE, error_code=code, error_type=type(error).__name__)
            except Exception: pass
        emit(error_code=code, stage=STAGE); return code


if __name__ == "__main__": sys.exit(main())
