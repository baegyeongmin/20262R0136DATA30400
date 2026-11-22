"""Stage a PM-accepted LARGE query-only child as a self-contained PRIVATE Kaggle script.

No install, download, model, provided data, credentials, training or job launch
runs in this utility. Actual staging requires BOTH PM-approved byte digests:

  python prepare_large_query_kaggle.py stage --expected-child-sha SHA --expected-plan-sha SHA
  python prepare_large_query_kaggle.py self-test

The generated wrapper (executed later only by PM) installs the four pinned
dependencies if needed, downloads only the pinned PUBLIC E5 config/weights,
verifies the weights, restores child AND training plan as exact bytes, and invokes its run
with 14100 seconds. PM's external Kaggle cap remains 14400 seconds.
Self-test fabricates UTF-8/LF source and parses the wrapper; it NEVER executes it.
The tokenizer compatibility proof must already be embedded in the child bytes;
staging verifies its SHA against the accepted plan, without any external proof file.
"""
from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import zlib

ROOT = Path(__file__).resolve().parent
MODEL = "intfloat/e5-large-v2"
REVISION = "f169b11e22de13617baa190a028a32f3493550b6"
WEIGHTS_SHA = "d741c1a688a6169af0ecb5a047c44645cd992c31e1bf431269f98bba9ae2911a"
WEIGHTS_SIZE = 1340616616
PINS = {"transformers": "4.57.3", "huggingface-hub": "0.36.2",
    "tokenizers": "0.22.2", "safetensors": "0.8.0"}


class Error(Exception):
    def __init__(self, code): self.code = code


def require(value, code=7):
    if not value: raise Error(code)


def sha_bytes(value): return hashlib.sha256(value).hexdigest()


def valid_sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def literal_assignments(source):
    tree = ast.parse(source.decode("utf-8-sig"))
    values = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    try: values[target.id] = ast.literal_eval(node.value)
                    except (ValueError, TypeError): pass
    return values


def metadata():
    return {"id": "pure30101/data304-large-query-20261123", "title": "data304 large query 20261123",
        "code_file": "kaggle_large_query.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": True,
        "dataset_sources": ["pure30101/data304-e5-private-inputs-20261123"],
        "competition_sources": [], "kernel_sources": [], "model_sources": []}


WRAPPER = r'''"""Private PM-owned bootstrap; embedded payloads are code and plan only, no course data."""
import base64, hashlib, importlib.metadata, json, os, runpy, subprocess, sys, traceback, zlib
from pathlib import Path
sys.dont_write_bytecode = True
PINS = @PINS@
MODEL = @MODEL@
REVISION = @REVISION@
WEIGHTS_SHA = @WEIGHTS_SHA@
WEIGHTS_SIZE = @WEIGHTS_SIZE@
EXPECTED_CHILD_SHA = @CHILD_SHA@
EXPECTED_PLAN_SHA = @PLAN_SHA@
ENCODED_CHILD = @PAYLOAD@
ENCODED_PLAN = @PLAN_PAYLOAD@
STAGE = 0

class BootstrapError(Exception):
    def __init__(self, code): self.code = code
def require(value, code=7):
    if not value: raise BootstrapError(code)
def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""): h.update(block)
    return h.hexdigest()
def bootstrap():
    global STAGE
    STAGE = 1
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    mismatch = False
    for name, version in PINS.items():
        try: current = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: current = None
        mismatch = mismatch or current != version
    if mismatch:
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-cache-dir"]
            + [name + "==" + version for name, version in PINS.items()],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    require(all(importlib.metadata.version(name) == version for name, version in PINS.items()), 4)
    STAGE = 2
    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import disable_progress_bars
    disable_progress_bars()
    snapshot = Path(snapshot_download(repo_id=MODEL, revision=REVISION,
        allow_patterns=["config.json", "model.safetensors"]))
    weights = snapshot / "model.safetensors"
    require(snapshot.name == REVISION and (snapshot / "config.json").is_file()
        and weights.is_file() and weights.stat().st_size == WEIGHTS_SIZE and sha(weights) == WEIGHTS_SHA)
    STAGE = 3
    payload = zlib.decompress(base64.b64decode(ENCODED_CHILD, validate=True))
    require(hashlib.sha256(payload).hexdigest() == EXPECTED_CHILD_SHA)
    plan_payload = zlib.decompress(base64.b64decode(ENCODED_PLAN, validate=True))
    require(hashlib.sha256(plan_payload).hexdigest() == EXPECTED_PLAN_SHA)
    directory = Path("/kaggle/working/code")
    directory.mkdir(parents=True, exist_ok=True)
    child = directory / "gpu_e5_large_query.py"
    if child.exists(): require(sha(child) == EXPECTED_CHILD_SHA)
    else:
        temporary = child.with_name(child.name + ".tmp")
        temporary.write_bytes(payload)
        require(sha(temporary) == EXPECTED_CHILD_SHA)
        os.replace(temporary, child)
    require(sha(child) == EXPECTED_CHILD_SHA)
    plan = directory / "GPU_E5_LARGE_QUERY_PLAN.json"
    if plan.exists(): require(sha(plan) == EXPECTED_PLAN_SHA)
    else:
        temporary = plan.with_name(plan.name + ".tmp")
        temporary.write_bytes(plan_payload)
        require(sha(temporary) == EXPECTED_PLAN_SHA)
        os.replace(temporary, plan)
    require(sha(plan) == EXPECTED_PLAN_SHA)
    os.environ["E5_MODEL_DIR"] = str(snapshot)
    # Child is deliberately offline after the PM bootstrap of public files.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    receipt = {"child_sha256": EXPECTED_CHILD_SHA, "child_bytes": len(payload),
        "training_plan_sha256": EXPECTED_PLAN_SHA, "training_plan_bytes": len(plan_payload), "weights_sha256": WEIGHTS_SHA,
        "weights_bytes": WEIGHTS_SIZE, "revision": REVISION, "pins": PINS,
        "child_max_seconds": 14100, "pm_kernel_max_seconds": 14400}
    Path("/kaggle/working/large_query_bootstrap_receipt.json").write_text(
        json.dumps(receipt, sort_keys=True, indent=2), encoding="utf-8")
    print(json.dumps({"bootstrap_complete": 1, "child_bytes": len(payload), "child_max_seconds": 14100}), flush=True)
    STAGE = 4
    sys.argv = [str(child), "run", "--max-seconds", "14100"]
    runpy.run_path(str(child), run_name="__main__")

if __name__ == "__main__":
    try: bootstrap()
    except BaseException as error:
        if isinstance(error, SystemExit) and error.code in (None, 0): raise
        code = 130 if isinstance(error, KeyboardInterrupt) else getattr(error, "code", 1)
        if type(code) is not int or code <= 0 or code > 255: code = 1
        proof = {"error_type": type(error).__name__, "stage": STAGE, "error_code": code,
            "frames": [{"file": Path(frame.filename).name, "function": frame.name, "line": frame.lineno}
                for frame in traceback.extract_tb(error.__traceback__)]}
        try:
            Path("/kaggle/working/large_query_bootstrap_error.json").write_text(
                json.dumps(proof, sort_keys=True, indent=2), encoding="utf-8")
        except Exception: pass
        print(json.dumps({"bootstrap_failed": 1, "stage": STAGE, "error_code": code}), flush=True)
        raise SystemExit(code) from None
'''


def wrapper_bytes(child, plan, child_sha, plan_sha):
    replacements = {"@PINS@": repr(PINS), "@MODEL@": repr(MODEL), "@REVISION@": repr(REVISION),
        "@WEIGHTS_SHA@": repr(WEIGHTS_SHA), "@WEIGHTS_SIZE@": repr(WEIGHTS_SIZE),
        "@CHILD_SHA@": repr(child_sha), "@PLAN_SHA@": repr(plan_sha),
        "@PAYLOAD@": repr(base64.b64encode(zlib.compress(child, level=9)).decode("ascii")),
        "@PLAN_PAYLOAD@": repr(base64.b64encode(zlib.compress(plan, level=9)).decode("ascii"))}
    value = WRAPPER
    for old, new in replacements.items(): value = value.replace(old, new)
    encoded = value.encode("utf-8")
    ast.parse(value)
    return encoded


def stage(child_path, plan_path, output_dir, receipt_path, expected_child_sha, expected_plan_sha):
    require(valid_sha(expected_child_sha) and valid_sha(expected_plan_sha), 2)
    child_path, plan_path = Path(child_path).resolve(), Path(plan_path).resolve()
    output_dir, receipt_path = Path(output_dir).resolve(), Path(receipt_path).resolve()
    require(child_path.suffix == ".py" and plan_path.suffix == ".json", 2)
    require(child_path.is_file() and plan_path.is_file(), 3)
    child, plan = child_path.read_bytes(), plan_path.read_bytes()
    require(sha_bytes(child) == expected_child_sha and sha_bytes(plan) == expected_plan_sha)
    constants = literal_assignments(child)
    require(constants.get("PLAN_SHA") == expected_plan_sha and constants.get("MODEL") == MODEL
        and constants.get("REVISION") == REVISION and constants.get("WEIGHTS_SHA") == WEIGHTS_SHA
        and constants.get("WEIGHTS_SIZE") == WEIGHTS_SIZE)
    training_plan = json.loads(plan.decode("utf-8-sig"))
    require(training_plan.get("experiment") == "e5_large_query_full_gradcache_20261123"
        and training_plan.get("model") == MODEL and training_plan.get("revision") == REVISION
        and training_plan.get("weights_sha256") == WEIGHTS_SHA
        and training_plan.get("weights_size") == WEIGHTS_SIZE)
    proof_bytes, proof_sha = constants.get("TOKENIZER_PROOF_BYTES"), constants.get("TOKENIZER_PROOF_SHA")
    require(isinstance(proof_bytes, bytes) and valid_sha(proof_sha) and sha_bytes(proof_bytes) == proof_sha
        == training_plan.get("tokenizer_compatibility_proof_sha256"))
    require(not output_dir.exists() and not receipt_path.exists(), 4)
    require(not receipt_path.is_relative_to(output_dir) and not child_path.is_relative_to(output_dir)
        and not plan_path.is_relative_to(output_dir), 2)
    source = wrapper_bytes(child, plan, expected_child_sha, expected_plan_sha)
    meta = (json.dumps(metadata(), sort_keys=True, indent=2) + "\n").encode("utf-8")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".large_query_stage_", dir=output_dir.parent) as temporary:
        directory = Path(temporary).resolve()
        require(directory.parent == output_dir.parent)
        (directory / "kaggle_large_query.py").write_bytes(source)
        (directory / "kernel-metadata.json").write_bytes(meta)
        require(sha_bytes((directory / "kaggle_large_query.py").read_bytes()) == sha_bytes(source))
        directory.rename(output_dir)
    proof = {"version": 1, "child_sha256": expected_child_sha, "child_bytes": len(child),
        "training_plan_sha256": expected_plan_sha, "training_plan_bytes": len(plan),
        "wrapper_sha256": sha_bytes(source), "wrapper_bytes": len(source),
        "metadata_sha256": sha_bytes(meta), "metadata_bytes": len(meta),
        "pins": PINS, "public_model": MODEL, "revision": REVISION,
        "weights_sha256": WEIGHTS_SHA, "weights_bytes": WEIGHTS_SIZE,
        "child_max_seconds": 14100, "pm_kernel_max_seconds": 14400,
        "tokenizer_proof_sha256": proof_sha, "proof_embedded_in_child": True,
        "source_only_payload": True, "private_required": True, "job_launched": False,
        "network_executed": False, "model_loaded": False}
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_bytes((json.dumps(proof, sort_keys=True, indent=2) + "\n").encode("utf-8"))
    require(child_path.read_bytes() == child and plan_path.read_bytes() == plan)
    return proof


def self_test():
    checks = 0
    def fails(fn, code):
        try: fn()
        except Error as error: require(error.code == code)
        else: require(False)
    with tempfile.TemporaryDirectory(prefix="large_query_packaging_synthetic_") as temporary:
        root = Path(temporary); child = root / "synthetic_child.py"; plan = root / "synthetic_plan.json"
        compatibility_proof = b"synthetic-public-tokenizer-compatibility-proof"
        compatibility_sha = sha_bytes(compatibility_proof)
        plan_bytes = (json.dumps({"experiment": "e5_large_query_full_gradcache_20261123", "model": MODEL,
            "revision": REVISION, "weights_sha256": WEIGHTS_SHA, "weights_size": WEIGHTS_SIZE,
            "tokenizer_compatibility_proof_sha256": compatibility_sha}, sort_keys=True) + "\n").encode("utf-8")
        plan.write_bytes(plan_bytes); plan_sha = sha_bytes(plan_bytes)
        child_bytes = ("# UTF-8와 LF를 그대로 보존하는 합성 소스\nPLAN_SHA = " + repr(plan_sha)
            + "\nMODEL = " + repr(MODEL) + "\nREVISION = " + repr(REVISION)
            + "\nWEIGHTS_SHA = " + repr(WEIGHTS_SHA) + "\nWEIGHTS_SIZE = " + repr(WEIGHTS_SIZE)
            + "\nTOKENIZER_PROOF_SHA = " + repr(compatibility_sha)
            + "\nTOKENIZER_PROOF_BYTES = " + repr(compatibility_proof)
            + "\nSYNTHETIC_VALUE = '실행하지 않음'\n").encode("utf-8")
        child.write_bytes(child_bytes); child_sha = sha_bytes(child_bytes)
        proof = stage(child, plan, root / "code", root / "receipt.json", child_sha, plan_sha)
        generated = (root / "code/kaggle_large_query.py").read_bytes()
        constants = literal_assignments(generated)
        recovered = zlib.decompress(base64.b64decode(constants["ENCODED_CHILD"], validate=True))
        require(recovered == child_bytes and sha_bytes(recovered) == child_sha
            and b"\r\n" not in recovered and recovered.decode("utf-8").startswith("# UTF-8")); checks += 1
        recovered_plan = zlib.decompress(base64.b64decode(constants["ENCODED_PLAN"], validate=True))
        require(recovered_plan == plan_bytes and sha_bytes(recovered_plan) == plan_sha
            and b"\r\n" not in recovered_plan); checks += 1
        require(constants["EXPECTED_CHILD_SHA"] == child_sha and constants["EXPECTED_PLAN_SHA"] == plan_sha
            and constants["PINS"] == PINS and proof["wrapper_sha256"] == sha_bytes(generated)); checks += 1
        require(constants["MODEL"] == MODEL and constants["REVISION"] == REVISION
            and constants["WEIGHTS_SHA"] == WEIGHTS_SHA and constants["WEIGHTS_SIZE"] == WEIGHTS_SIZE); checks += 1
        actual = json.loads((root / "code/kernel-metadata.json").read_bytes())
        require(actual == metadata() and actual["is_private"] is True and actual["enable_gpu"] is True
            and actual["dataset_sources"] == ["pure30101/data304-e5-private-inputs-20261123"]); checks += 1
        fails(lambda: stage(child, plan, root / "wrong_child", root / "wrong_child.json", "0" * 64, plan_sha), 7); checks += 1
        fails(lambda: stage(child, plan, root / "wrong_plan", root / "wrong_plan.json", child_sha, "0" * 64), 7); checks += 1
        altered = child_bytes.replace(plan_sha.encode("ascii"), b"f" * 64)
        child.write_bytes(altered)
        fails(lambda: stage(child, plan, root / "wrong_embedded_plan", root / "wrong_embedded_plan.json",
            sha_bytes(altered), plan_sha), 7)
        child.write_bytes(child_bytes); checks += 1
        altered = child_bytes.replace(compatibility_proof, b"different-public-tokenizer-compatibility-proof")
        child.write_bytes(altered)
        fails(lambda: stage(child, plan, root / "wrong_proof", root / "wrong_proof.json",
            sha_bytes(altered), plan_sha), 7)
        child.write_bytes(child_bytes); checks += 1
        require(not (root / "wrong_child").exists() and not (root / "wrong_plan").exists()
            and child.read_bytes() == child_bytes); checks += 1
        fails(lambda: stage(child, plan, root / "code", root / "receipt.json", child_sha, plan_sha), 4); checks += 1
    print(json.dumps({"self_test_passed": 1, "checks": checks, "bootstrap_executed": 0}), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    s = commands.add_parser("stage")
    s.add_argument("--child-source", type=Path, default=ROOT / "gpu_e5_large_query.py")
    s.add_argument("--training-plan", type=Path, default=ROOT / "GPU_E5_LARGE_QUERY_PLAN.json")
    s.add_argument("--output-dir", type=Path, default=ROOT / "output/kaggle_20261123/large_query_code")
    s.add_argument("--receipt", type=Path, default=ROOT / "output/kaggle_20261123/large_query_stage_receipt.json")
    s.add_argument("--expected-child-sha", required=True)
    s.add_argument("--expected-plan-sha", required=True)
    commands.add_parser("self-test")
    try:
        args = parser.parse_args(argv)
        if args.command == "self-test": self_test()
        else:
            proof = stage(args.child_source, args.training_plan, args.output_dir, args.receipt,
                args.expected_child_sha, args.expected_plan_sha)
            print(json.dumps({"stage_complete": 1, "child_bytes": proof["child_bytes"],
                "wrapper_bytes": proof["wrapper_bytes"], "job_launched": 0}), flush=True)
        return 0
    except KeyboardInterrupt: print('{"interrupted":1}'); return 130
    except Exception as error:
        code = getattr(error, "code", 1); print(json.dumps({"error_code": code})); return code


if __name__ == "__main__": sys.exit(main())
