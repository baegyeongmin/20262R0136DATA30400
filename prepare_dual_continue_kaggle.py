"""Stage the reviewed continuation; code/plan only, never contacts Kaggle/HF.

PM alone pushes the resulting PRIVATE script after parent v3 completes.
The child verifies the mounted parent's selected files before any training.
"""
from pathlib import Path
import argparse
import ast
import base64
import hashlib
import json
import os
import tempfile
import zlib
import prepare_query_kaggle as base

ROOT = Path(__file__).resolve().parent
BASE_SHA = "27861ab66a2dee5efdcced6f62b9545405a5829c190f06508add5f139c48d6ae"
PARENT_SHA = "ae389ddf8688de681c15f519a793abdddd1b15405858186699c272bf3161c928"
CHILD_NAME = "gpu_e5_dual_continue.py"
PLAN_NAME = "GPU_E5_DUAL_CONTINUE_PLAN.json"
CODE_NAME = "kaggle_dual_continue.py"
KERNEL = "pure30101/data304-dual-continue-20261123"
sha = lambda b: hashlib.sha256(b).hexdigest()
require = base.require

PARENT_INVOCATION = '''    candidates = list(Path("/kaggle/input").rglob("e5_dual/selection.json"))
    require(len(candidates) == 1, 3)
    parent = candidates[0].parent
    require(sha(candidates[0]) == PARENT_SELECTION_SHA
        and sha(parent / "checkpoint_manifest.json") == PARENT_MANIFEST_SHA, 7)
    selected = json.loads(candidates[0].read_text(encoding="utf-8"))
    progress = json.loads((parent / "progress.json").read_text(encoding="utf-8"))
    require(selected["identity"]["code_sha256"] == PARENT_CODE_SHA
        and selected["accepted"] is True and progress["phase"] == "done", 7)
    # Complete manifest/selected-byte validation is performed by the child.
    sys.argv = [str(child), "run", "--parent-run", str(parent),
        "--model-dir", str(snapshot), "--max-seconds", "10500"]'''


def wrapper(child, plan, parent_selection_sha, parent_manifest_sha):
    require(base.valid_sha(parent_selection_sha) and base.valid_sha(parent_manifest_sha))
    require(sha((ROOT / "prepare_query_kaggle.py").read_bytes()) == BASE_SHA)
    source = base.wrapper_bytes(child, plan, sha(child), sha(plan)).decode("utf-8")
    old = '    sys.argv = [str(child), "run", "--max-seconds", "6900"]'
    require(source.count(old) == 1)
    source = source.replace(old, PARENT_INVOCATION)
    parent_constants = ('PARENT_CODE_SHA = ' + repr(PARENT_SHA)
        + '\nPARENT_SELECTION_SHA = ' + repr(parent_selection_sha)
        + '\nPARENT_MANIFEST_SHA = ' + repr(parent_manifest_sha) + '\nSTAGE = 0\n')
    source = source.replace('STAGE = 0\n', parent_constants, 1)
    for old, new in (("gpu_e5_query_full.py", CHILD_NAME),
                     ("GPU_E5_QUERY_FULL_PLAN.json", PLAN_NAME),
                     ("query_bootstrap_", "dual_continue_bootstrap_"),
                     ('"child_max_seconds": 6900', '"child_max_seconds": 10500'),
                     ('"pm_kernel_max_seconds": 7200', '"pm_kernel_max_seconds": 10800')):
        source = source.replace(old, new)
    ast.parse(source)
    return source.encode("utf-8")


def metadata():
    result = base.metadata()
    result.update(id=KERNEL, title="data304 dual continue 20261123", code_file=CODE_NAME,
        kernel_sources=["pure30101/data304-private-e5-dual-20261123"])
    return result


def stage(output, receipt, child_sha, plan_sha, parent_selection_sha, parent_manifest_sha):
    require(base.valid_sha(child_sha) and base.valid_sha(plan_sha), 2)
    child, plan = (ROOT / CHILD_NAME).read_bytes(), (ROOT / PLAN_NAME).read_bytes()
    require(sha(child) == child_sha and sha(plan) == plan_sha)
    constants, declared = base.literal_assignments(child), json.loads(plan)
    require(constants["PLAN_SHA"] == plan_sha and constants["CORE_SHA"] == PARENT_SHA
        and sha(zlib.decompress(base64.b85decode(constants["PLAN_B85"]))) == plan_sha
        and sha(zlib.decompress(base64.b85decode(constants["CORE_B85"]))) == PARENT_SHA)
    require(declared["parent_source_sha256"] == PARENT_SHA and declared["epochs"] == 2
        and declared["schedule_attempt_horizon"] == 500 and declared["max_seconds"] == 10800
        and declared["model"] == base.MODEL and declared["revision"] == base.REVISION
        and declared["base_weights_sha256"] == base.WEIGHTS_SHA)
    output, receipt = output.resolve(), receipt.resolve()
    allowed = (ROOT / "output/kaggle_20261123").resolve()
    require(output.is_relative_to(allowed) and receipt.is_relative_to(allowed)
        and output != allowed and not receipt.is_relative_to(output), 2)
    require(not output.exists() and not receipt.exists(), 4)
    code = wrapper(child, plan, parent_selection_sha, parent_manifest_sha)
    meta = (json.dumps(metadata(), sort_keys=True, indent=2) + "\n").encode()
    proof = {"child_sha256": child_sha, "plan_sha256": plan_sha, "wrapper_sha256": sha(code),
        "metadata_sha256": sha(meta), "packager_sha256": sha(Path(__file__).read_bytes()),
        "bootstrap_dependency_sha256": BASE_SHA, "kernel": KERNEL,
        "parent_kernel_source": metadata()["kernel_sources"][0], "parent_core_sha256": PARENT_SHA,
        "private": True, "child_max_seconds": 10500, "pm_kernel_max_seconds": 10800,
        "versioned_parent_source_rejected_by_server_in_saved_nonrunning_v1": True,
        "parent_selection_sha256": parent_selection_sha, "parent_manifest_sha256": parent_manifest_sha,
        "parent_version": 3,
        "parent_bytes_and_completed_selection_verified_by_child": True,
        "network_used": False, "job_launched": False}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".continue_stage_", dir=output.parent) as tmp:
        directory = Path(tmp)
        (directory / CODE_NAME).write_bytes(code)
        (directory / "kernel-metadata.json").write_bytes(meta)
        os.rename(directory, output)
    receipt.parent.mkdir(parents=True, exist_ok=True)
    with receipt.open("x", encoding="utf-8") as stream: json.dump(proof, stream, indent=2)
    print(json.dumps({"staged": 1, "wrapper_sha256": sha(code), "private": 1, "job_launched": 0}))


def self_test():
    child = b'PLAN_SHA = "synthetic"\n'
    plan = b'{"synthetic":true}\n'
    parent_selection_sha, parent_manifest_sha = "a" * 64, "b" * 64
    code = wrapper(child, plan, parent_selection_sha, parent_manifest_sha)
    constants = base.literal_assignments(code)
    require(zlib.decompress(base64.b64decode(constants["ENCODED_CHILD"])) == child)
    require(zlib.decompress(base64.b64decode(constants["ENCODED_PLAN"])) == plan)
    require(constants["EXPECTED_CHILD_SHA"] == sha(child) and constants["EXPECTED_PLAN_SHA"] == sha(plan))
    require(constants["PARENT_SELECTION_SHA"] == parent_selection_sha
        and constants["PARENT_MANIFEST_SHA"] == parent_manifest_sha)
    tree = ast.parse(code)
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Assign) and any(
        isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name)
        and t.value.id == "sys" and t.attr == "argv" for t in n.targets)]
    require(len(calls) == 1 and ast.literal_eval(calls[0].value.elts[1]) == "run")
    literals = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
    require("--parent-run" in literals and "10500" in literals and "--model-dir" in literals)
    require("progress" in code.decode() and 'progress["phase"] == "done"' in code.decode())
    meta = metadata()
    require(meta["is_private"] is True and meta["enable_gpu"] is True
        and meta["dataset_sources"] == ["pure30101/data304-e5-private-inputs-20261123"]
        and meta["kernel_sources"] == ["pure30101/data304-private-e5-dual-20261123"]
        and meta["competition_sources"] == [] and meta["model_sources"] == [])
    require(meta["id"] == KERNEL and meta["title"].replace(" ", "-") == KERNEL.split("/")[1])
    require('"child_max_seconds": 10500' in code.decode()
        and '"pm_kernel_max_seconds": 10800' in code.decode())
    require('sha(candidates[0]) == PARENT_SELECTION_SHA' in code.decode()
        and 'sha(parent / "checkpoint_manifest.json") == PARENT_MANIFEST_SHA' in code.decode())
    print(json.dumps({"self_test_passed": 1, "checks": 11, "network_executed": 0, "job_launched": 0}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("self-test")
    p = sub.add_parser("stage")
    p.add_argument("--expected-child-sha", required=True)
    p.add_argument("--expected-plan-sha", required=True)
    p.add_argument("--expected-parent-selection-sha", required=True)
    p.add_argument("--expected-parent-manifest-sha", required=True)
    p.add_argument("--output-dir", type=Path, default=ROOT / "output/kaggle_20261123/dual_continue_code")
    p.add_argument("--receipt", type=Path, default=ROOT / "output/kaggle_20261123/dual_continue_staging.json")
    args = parser.parse_args()
    try:
        if args.command == "self-test": self_test()
        else: stage(args.output_dir, args.receipt, args.expected_child_sha, args.expected_plan_sha,
            args.expected_parent_selection_sha, args.expected_parent_manifest_sha)
        return 0
    except Exception as error:
        print(json.dumps({"error_code": getattr(error, "code", 1), "error_type": type(error).__name__}))
        return getattr(error, "code", 1)


if __name__ == "__main__": raise SystemExit(main())
