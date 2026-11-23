"""Read-only, exact-version ColBERT collector; no raw logs or large assets.

collect/watch require a raw-SHA-pinned PM run binding. watch polls every30s,
with a durable23400s total deadline across resume. Only terminal numeric JSON
and accepted test_top10.npy are downloaded. Never maps IDs, creates a CSV,
submits, starts a job or downloads an encoder/catalog. self-test is synthetic.
"""
from __future__ import annotations
import argparse
import ast
import contextlib
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import struct
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
KERNEL = "pure30101/data304-colbert-train-20261123"
SOURCE_SHA = {
    "gpu_colbert_core.py": "d994f1b2f70fffbd777bb3e2c87b1f3c04a3957670faa312ced26a1955a88003",
    "prepare_colbert_train_v1.py": "52aedcfa0f1a9e46dc8dcfce5cfd147ac7d5be0f91d9b44376048a533ac4562f",
    "gpu_colbert_train_v1.py": "43f47c48c693d2d8666607bfb954efa6a4c0c31df3740998fd0e222237427492",
    "GPU_COLBERT_TRAIN_V1_PLAN.json": "8c1b224995ba09f50452fe7b5084081fdeafe7b8d4b673c6f9ee00d914a716b5"}
PLAN_SHA = SOURCE_SHA["GPU_COLBERT_TRAIN_V1_PLAN.json"]
ORDER_SHA = "ea184bafcecd6e712cf7df1adeafdd455c72724793ffe703d5157e069f2061a4"
PUBLIC_SHA = "62f06151191ee7a284edea21398dcafc1f000298a81e43a7ea971c83b786bbe8"
PARENT_PROFILE_SHA = "3539fdc0f655bc0c61a22ce784f92ffb08a9e43b501038efc2125c7a17fb01c5"
PARENT_RATES = {"queries": 5.053803409397712, "documents": 517.7405477291339, "reviews": 1298.8821933495633}
SMALL_ASSETS = {
    "config.json": {"size": 743, "sha256": "cbdcc01dc7772fd0e5e1d85d5de695faf8c4935ae3c7ea3fdb6c24397b284f3c"},
    "artifact.metadata": {"size": 1633, "sha256": "0ddc5a54234cff6d13bc9411250a5479d9d96f3ffbace76d8a1884144377e434"},
    "tokenizer.json": {"size": 466081, "sha256": "5fd1c882abbd30517dced455a2c9768945ec726b96727927e4959348d9de550b"},
    "tokenizer_config.json": {"size": 405, "sha256": "a16a31c8d474339d7a46afe7eb8583b24f8b74806af6e25294506523f9d0acfb"},
    "special_tokens_map.json": {"size": 112, "sha256": "303df45a03609e4ead04bc3dc1536d0ab19b5358db685b6f3da123d05ec200e3"},
    "vocab.txt": {"size": 231508, "sha256": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3"}}
PREFIX = "colbert_train_run/"
JSON_NAMES = ("attempt.json", "resource.json", "train_history.json", "selection.json", "dev_decision.json", "completion.json", "refusal.json", "interrupted.json")
BOOT_NAMES = ("colbert_bootstrap_receipt.json", "colbert_bootstrap_error.json")
ALLOWED_JSON = {*BOOT_NAMES, *(PREFIX + n for n in JSON_NAMES)}
EXPORTS = {"test_top10.npy", "catalog_vectors.npy", "catalog_mask.npy", "selected_encoder.pt"}
REQUIRED = {BOOT_NAMES[0], *(PREFIX + n for n in JSON_NAMES[:6])}
TERMINAL = {"COMPLETE", "ERROR", "CANCELED", "CANCELLED"}
ACTIVE = {"QUEUED", "RUNNING", "PENDING", "INITIALIZING"}
MAX_JSON, MAX_NPY, WATCH_CAP, POLL_SECONDS = 1 << 20, 1 << 20, 23400, 30
IDENTITY_KEYS = ("trainer_sha256", "core_sha256", "preparer_sha256", "plan_sha256", "prepared_sha256", "order_sha256", "attention_backend")


class Error(Exception):
    def __init__(self, code=7): self.code = code


def need(value, code=7):
    if not value: raise Error(code)


def valid_sha(v): return type(v) is str and len(v) == 64 and all(c in "0123456789abcdef" for c in v)
def digest(raw): return hashlib.sha256(raw).hexdigest()
def encoded(value): return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
def file_record(raw): return {"sha256": digest(raw), "size": len(raw)}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""): h.update(block)
    return h.hexdigest()


def read_json(raw):
    need(isinstance(raw, bytes) and len(raw) <= MAX_JSON)
    def bad_constant(value): raise Error(7)
    result = json.loads(raw, parse_constant=bad_constant)
    need(type(result) is dict); return result


def regular(path):
    p = Path(path); need(p.is_file() and not any(x.is_symlink() for x in (p, *p.parents)), 2)
    return p


def remote_safe(name):
    need(type(name) is str and name and "\\" not in name and ":" not in name and "\x00" not in name)
    need(not PurePosixPath(name).is_absolute() and all(x not in ("", ".", "..") for x in name.split("/")))
    return name


def output_path(path):
    p = Path(path).expanduser().absolute()
    need(not any(x.is_symlink() for x in (p, *p.parents)), 2)
    p = p.resolve(); parent = (ROOT / "output/kaggle_20261123").resolve()
    need(p != parent and p.is_relative_to(parent), 2); return p


def local_path(root, name):
    remote_safe(name); p = root / name
    need(not any(x.is_symlink() for x in (p, *p.parents)), 2)
    need(p.resolve().is_relative_to(root.resolve()), 2); return p


def publish(root, name, raw):
    target = local_path(root, name); target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists(): need(regular(target).read_bytes() == raw, 4); return False
    with tempfile.NamedTemporaryFile(prefix=".publish_", dir=target.parent, delete=False) as f:
        tmp = Path(f.name); f.write(raw); f.flush(); os.fsync(f.fileno())
    try:
        try: os.link(tmp, target)
        except FileExistsError: need(regular(target).read_bytes() == raw, 4)
    finally: tmp.unlink(missing_ok=True)
    return True


def replace_json(root, name, value):
    target = local_path(root, name); raw = encoded(value)
    with tempfile.NamedTemporaryFile(prefix=".checkpoint_", dir=root, delete=False) as f:
        tmp = Path(f.name); f.write(raw); f.flush(); os.fsync(f.fileno())
    try: os.replace(tmp, target)
    finally: tmp.unlink(missing_ok=True)


def binding_read(path, expected):
    p = regular(path); need(valid_sha(expected) and p.stat().st_size <= MAX_JSON)
    raw = p.read_bytes(); need(digest(raw) == expected); b = read_json(raw)
    need(b.get("kernel") == KERNEL and type(b.get("kernel_version")) is int and b["kernel_version"] > 0)
    need(b.get("source_sha256") == SOURCE_SHA and valid_sha(b.get("prepared_sha256")) and valid_sha(b.get("wrapper_sha256")))
    need(b.get("phase") == "run" and b.get("signed_by") == "PM" and b.get("gpu_jobs_launched") == 1)
    need(b.get("no_run") is False and b.get("one_explicit_run") is True and b.get("audit_used") is False and b.get("paid") is False)
    need(b.get("server_source_and_private_inputs_verified") is True and b.get("server_timeout_requested_seconds") == 21600)
    return b


def reference(binding): return binding["kernel"] + "/" + str(binding["kernel_version"])


def output_request(request_type, binding, token=None):
    request = request_type(); request.user_name, request.kernel_slug = binding["kernel"].split("/")
    request.version_label = "v" + str(binding["kernel_version"]); request.page_size = 20
    if token: request.page_token = token
    return request


@contextlib.contextmanager
def silent():
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()): yield


class OfficialSDK:
    """Read-only official SDK2.2.5. Signed URLs remain opaque in memory."""
    def __init__(self):
        import importlib.metadata
        need(importlib.metadata.version("kaggle") == "2.2.5")
        with silent():
            from kaggle.api.kaggle_api_extended import KaggleApi
            self.api = KaggleApi(); self.api.authenticate()

    def status(self, binding):
        with silent(): result = self.api.kernels_status(reference(binding))
        return result.status.name

    def list_outputs(self, binding):
        from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
        result, seen, token = {}, set(), None
        while True:
            request = output_request(ApiListKernelSessionOutputRequest, binding, token)
            with silent(), self.api.build_kaggle_client() as k:
                response = k.kernels.kernels_api_client.list_kernel_session_output(request)
            for item in response.files or []:
                name = remote_safe(item.file_name); need(name not in result); result[name] = item
            token = response.next_page_token
            if not token: break
            need(token not in seen and len(seen) < 100); seen.add(token)
        return result  # response.log is intentionally never accessed.

    def download_bytes(self, opaque, limit):
        import requests
        with silent(), requests.get(opaque.url, stream=True, timeout=60) as response:
            response.raise_for_status(); declared = response.headers.get("Content-Length")
            if declared is not None: need(0 <= int(declared) <= limit)
            result = bytearray()
            for block in response.iter_content(16384):
                need(len(result) + len(block) <= limit); result.extend(block)
        return bytes(result)


def finite(v, positive=False):
    need(type(v) in (int, float) and math.isfinite(v) and (v > 0 if positive else v >= 0)); return float(v)


def close(a, b): need(math.isclose(finite(a), finite(b), rel_tol=1e-8, abs_tol=1e-7))


def identity(binding):
    return {"trainer_sha256": SOURCE_SHA["gpu_colbert_train_v1.py"], "core_sha256": SOURCE_SHA["gpu_colbert_core.py"],
            "preparer_sha256": SOURCE_SHA["prepare_colbert_train_v1.py"], "plan_sha256": PLAN_SHA,
            "prepared_sha256": binding["prepared_sha256"], "order_sha256": ORDER_SHA,
            "attention_backend": "fixed_math_only_SDPA_before_fresh_profile_and_training"}


def check_identity(value, binding):
    need(all(value.get(k) == v for k, v in identity(binding).items()))


def check_flags(value):
    need(value.get("audit_used") is False and value.get("old_scores_used") is False and value.get("selection_biased_dev") is True)


def metrics(value, queries):
    need(type(value) is dict and set(value) == {"queries", "recall_at_1", "recall_at_10", "recall_at_200"})
    need(type(value["queries"]) is int and value["queries"] == queries)
    r = [finite(value["recall_at_" + str(k)]) for k in (1, 10, 200)]
    need(0 <= r[0] <= r[1] <= r[2] <= 1)
    for v in r: need(abs(v * queries - round(v * queries)) < 1e-6)


def train_stats(value, attempts):
    need(type(value) is dict and set(value) == {"attempted", "applied", "skipped", "scheduled", "first_three_step_seconds"})
    need(all(type(value[k]) is int and value[k] >= 0 for k in ("attempted", "applied", "skipped", "scheduled")))
    need(value["attempted"] == value["scheduled"] == attempts and value["applied"] > 0)
    need(value["applied"] + value["skipped"] == attempts and value["skipped"] / attempts <= .25)
    need(type(value["first_three_step_seconds"]) is list and len(value["first_three_step_seconds"]) == 3)
    for v in value["first_three_step_seconds"]: finite(v, True)


def bootstrap(value, binding):
    need(value.get("version") == 1 and value.get("source_sha256") == SOURCE_SHA)
    need(value.get("prepared_sha256") == binding["prepared_sha256"] and value.get("public_metadata_sha256") == PUBLIC_SHA)
    need(valid_sha(value.get("archive_sha256")) and value.get("world_size") == 2 and value.get("quality_evaluated_by_bootstrap") is False)
    need((value.get("child_max_seconds"), value.get("outer_max_seconds"), value.get("setup_max_seconds"), value.get("shutdown_reserve_seconds")) == (21000, 21600, 570, 30))
    need(finite(value.get("setup_seconds")) <= 570)
    names = {"config.json", "artifact.metadata", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt", "model.safetensors"}
    need(type(value.get("assets")) is dict and set(value["assets"]) == names)
    for rec in value["assets"].values(): export_record(rec)
    need(all(value["assets"][name] == rec for name, rec in SMALL_ASSETS.items()))
    need(value["assets"]["model.safetensors"] == {"sha256": "3f58890b1dfdfec066ef12ba431fa9d56992da9e30a53489242c4156e37e9017", "size": 438349816})


def export_record(rec):
    need(type(rec) is dict and set(rec) == {"sha256", "size"} and valid_sha(rec["sha256"]))
    need(type(rec["size"]) is int and rec["size"] > 0)


def validate_complete(objects, binding, entries):
    need(REQUIRED.issubset(objects) and not ({BOOT_NAMES[1], PREFIX + "refusal.json", PREFIX + "interrupted.json"} & objects.keys()))
    bootstrap(objects[BOOT_NAMES[0]], binding)
    for n in JSON_NAMES[:6]: check_identity(objects[PREFIX + n], binding)
    for n in ("attempt.json", "selection.json", "dev_decision.json", "completion.json"): check_flags(objects[PREFIX + n])
    attempt, resource, hist, selection, decision, completion = (objects[PREFIX + n] for n in JSON_NAMES[:6])
    need(attempt.get("version") == 1 and attempt.get("labels_scope") == "FIT only" and attempt.get("dev_opened") is False and attempt.get("test_opened") is False)
    sp = attempt["split"]
    for k in ("train_queries", "validation_queries", "train_products", "validation_products", "epoch_attempts"):
        need(type(sp[k]) is int and sp[k] > 0)
    need(sp["product_disjoint"] is True and sp["train_queries"] + sp["validation_queries"] == 16000)
    need(sp["validation_products"] == math.ceil(.1 * (sp["train_products"] + sp["validation_products"])))
    need(type(sp["dropped_final_queries"]) is int and 0 <= sp["dropped_final_queries"] < 8)
    attempts = sp["epoch_attempts"]; need(3 <= attempts <= 2000 and attempts * 8 + sp["dropped_final_queries"] == sp["train_queries"])
    train_stats(selection["train"], attempts); need(completion["train"] == selection["train"])
    need(hist["epoch"] == 1 and all(hist[k] == selection["train"][k] for k in ("attempted", "applied", "skipped")))
    expected_steps = list(range(100, attempts + 1, 100))
    if not expected_steps or expected_steps[-1] != attempts: expected_steps.append(attempts)
    need(type(hist["history"]) is list and [r["attempted"] for r in hist["history"]] == expected_steps)
    previous_applied = previous_skipped = 0
    for r in hist["history"]:
        need(type(r["applied"]) is type(r["skipped"]) is int and r["applied"] >= previous_applied and r["skipped"] >= previous_skipped)
        need(r["applied"] + r["skipped"] == r["attempted"]); finite(r["mean_finite_train_loss"]); finite(r["elapsed_seconds"])
        previous_applied, previous_skipped = r["applied"], r["skipped"]
    need((previous_applied, previous_skipped) == (hist["applied"], hist["skipped"]))
    need(resource.get("feasible") is True and resource.get("quality_evaluated") is False and resource.get("initial_attempts_retained") is True and resource.get("EXTRAPOLATED") is True)
    need(resource["remaining_attempts"] == attempts - 3 and resource["future_queries"] == 2 * sp["validation_queries"] + 21858)
    need(resource["factor"] == 1.5 and resource["reserve_seconds"] == 1800)
    need(finite(resource["remaining_seconds"], True) <= 21000)
    rates = resource["rates"]; need(set(rates) == set(PARENT_RATES))
    for k, v in rates.items(): need(finite(v, True) <= PARENT_RATES[k] * (1 + 1e-12))
    q = resource["future_queries"]
    parts = {"remaining_train": (attempts - 3) * max(selection["train"]["first_three_step_seconds"]),
             "catalog_encoding": 100000 / rates["documents"], "review_encoding": q * 5 / rates["reviews"], "fullcatalog_search": q / rates["queries"]}
    need(set(resource["parts_seconds"]) == set(parts))
    for k, v in parts.items(): close(resource["parts_seconds"][k], v)
    close(resource["projected_remaining_seconds"], 1.5 * sum(parts.values()) + 1800)
    need(resource["projected_remaining_seconds"] <= resource["remaining_seconds"])
    measurement = resource["measurement"]
    need(measurement["parent_profile_sha256"] == PARENT_PROFILE_SHA and measurement["parent_rates"] == PARENT_RATES and measurement["used_rates"] == rates)
    need(measurement["epoch0_true_catalog_cached"] is True and measurement["future_io_and_export_not_directly_measured"] is True)
    ranks = measurement["ranks"]; need(type(ranks) is list and len(ranks) == 2 and sorted(r["rank"] for r in ranks) == [0, 1])
    for r in ranks:
        need(r["documents"] == 25000 and r["queries"] == 16 and r["reviews"] == 80 and r["true_full_catalog"] is True)
        need(type(r["device_name"]) is str and "T4" in r["device_name"] and valid_sha(r["native_score_digest"]))
        finite(r["document_encode_seconds"], True); finite(r["review_encode_seconds"], True)
        need(len(r["cycle_seconds"]) == 3)
        for v in r["cycle_seconds"]: finite(v, True)
    fresh = {"documents": 50000 / max(r["document_encode_seconds"] for r in ranks), "reviews": 160 / max(r["review_encode_seconds"] for r in ranks),
             "queries": min(32 / max(r["cycle_seconds"][i] for r in ranks) for i in range(3))}
    for k, v in fresh.items(): close(measurement["fresh_rates"][k], v); close(rates[k], min(v, PARENT_RATES[k]))
    history = selection["history"]; need(type(history) is list and [r["epoch"] for r in history] == [0, 1])
    for r in history: metrics({k: v for k, v in r.items() if k != "epoch"}, sp["validation_queries"])
    chosen = int(history[1]["recall_at_10"] > history[0]["recall_at_10"])
    need(type(selection["selected_epoch"]) is int and selection["selected_epoch"] == chosen and selection["full_catalog_encoded"] is True)
    need(selection["version"] == decision["version"] == completion["version"] == 1 and decision["selected_epoch"] == completion["selected_epoch"] == chosen)
    finite(selection["epoch1_catalog_encode_seconds"], True); metrics(decision["dev"], 2000)
    accepted = decision["dev"]["recall_at_10"] > .7465
    need(type(decision["accepted"]) is bool and decision["accepted"] is accepted and decision["baseline_recall_at_10"] == .7465 and decision["dev_passes"] == 1 and decision["test_opened"] is False)
    need(completion["accepted"] is accepted and completion["dev"] == decision["dev"] and completion["test_opened"] is accepted and completion["test_encoded_passes"] == int(accepted))
    need(completion["quality_complete"] is True and completion["csv_created"] is False and completion["public_submission"] is False)
    need(finite(completion["elapsed_seconds"], True) <= 21000)
    exports = completion["exports"]; need(type(exports) is dict and set(exports) == (EXPORTS if accepted else set()))
    if accepted:
        for name, rec in exports.items(): export_record(rec); need(PREFIX + name in entries)
        for name, body in (("test_top10.npy", 19858 * 10 * 4), ("catalog_vectors.npy", 50000 * 180 * 128 * 2), ("catalog_mask.npy", 50000 * 180)):
            need(body + 10 <= exports[name]["size"] <= body + 65548)
        need(350000000 <= exports["selected_encoder.pt"]["size"] <= 600000000)
    else: need(not ({PREFIX + name for name in EXPORTS} & entries.keys()))
    return {"accepted": accepted, "selected_epoch": chosen, "dev_recall_at_10": decision["dev"]["recall_at_10"], "exports": exports}


def validate_top10(raw, rows=19858):
    need(type(raw) is bytes and len(raw) <= MAX_NPY and raw[:6] == b"\x93NUMPY")
    version = tuple(raw[6:8]); need(version in ((1, 0), (2, 0), (3, 0)))
    length_size = 2 if version == (1, 0) else 4
    need(len(raw) >= 8 + length_size)
    length = int.from_bytes(raw[8:8 + length_size], "little"); need(0 < length <= 65536)
    start = 8 + length_size + length; need(start <= len(raw))
    header = ast.literal_eval(raw[8 + length_size:start].decode("utf8" if version == (3, 0) else "latin1"))
    need(type(header) is dict and set(header) == {"descr", "fortran_order", "shape"})
    shape = header["shape"]
    need(type(shape) is tuple and len(shape) == 2 and all(type(dimension) is int for dimension in shape))
    need(header["descr"] == "<i4" and header["fortran_order"] is False and shape == (rows, 10))
    need(len(raw) == start + rows * 10 * 4)
    for row in struct.iter_unpack("<10i", raw[start:]): need(min(row) >= 0 and max(row) < 50000 and len(set(row)) == 10)
    return {"dtype": "int32", "shape": [rows, 10], "catalog_indices_valid": True, "distinct_per_row": True}


def collection_identity(output, binding, binding_sha):
    output.mkdir(parents=True, exist_ok=True)
    value = {"version": 1, "kind": "exact_colbert_train_collection", "binding_sha256": binding_sha,
             "kernel": reference(binding), "collector_sha256": sha(__file__)}
    publish(output, "collection_identity.json", encoded(value)); return value


def diagnostic(value, bootstrap_error=False):
    need(type(value.get("error_code")) is int and 0 < value["error_code"] < 256)
    need(type(value.get("stage")) is int and 0 <= value["stage"] <= 7)
    t = value.get("error_type"); need(type(t) is str and len(t) <= 80 and t.isidentifier())
    if not bootstrap_error: finite(value["elapsed_seconds"])
    if "frames" in value:
        need(type(value["frames"]) is list and len(value["frames"]) <= 128)
        for frame in value["frames"]:
            need(set(frame) == {"file", "line", "function"})
            need(type(frame["line"]) is int and frame["line"] > 0)
            need(type(frame["file"]) is str and "/" not in frame["file"] and "\\" not in frame["file"])
            need(type(frame["function"]) is str and len(frame["function"]) <= 200)


def collect_bound(binding, binding_sha, output, backend, status=None):
    ident = collection_identity(output, binding, binding_sha)
    status = backend.status(binding) if status is None else status
    need(status in TERMINAL | ACTIVE)
    if status not in TERMINAL: return {"terminal": False, "status": status, "kernel_version": binding["kernel_version"]}
    entries = backend.list_outputs(binding)
    for name in entries: remote_safe(name)
    prior = None
    if (output / "collection_receipt.json").exists():
        prior = read_json(regular(output / "collection_receipt.json").read_bytes())
        need(all(prior.get(k) == v for k, v in ident.items()))
        need(prior.get("remote_status") == status and type(prior.get("files")) is dict)
        need(set(prior["files"]).issubset(ALLOWED_JSON | {PREFIX + "test_top10.npy"}))
        for name, rec in prior["files"].items():
            export_record(rec)
            local = local_path(output, name)
            if local.exists(): need(file_record(regular(local).read_bytes()) == rec)
    raw_files, objects = {}, {}
    for name in sorted(ALLOWED_JSON & entries.keys()):
        target = local_path(output, name)
        raw = regular(target).read_bytes() if target.exists() and prior is not None else backend.download_bytes(entries[name], MAX_JSON)
        if prior is not None: need(name in prior["files"] and file_record(raw) == prior["files"][name])
        objects[name] = read_json(raw); raw_files[name] = raw
    if status == "COMPLETE":
        result = validate_complete(objects, binding, entries)
        classification = "accepted" if result["accepted"] else "completed_negative"
        if result["accepted"]:
            name = PREFIX + "test_top10.npy"; expected = result["exports"]["test_top10.npy"]
            target = local_path(output, name)
            raw = regular(target).read_bytes() if target.exists() and prior is not None else backend.download_bytes(entries[name], MAX_NPY)
            need(file_record(raw) == expected); result["test_indices_validation"] = validate_top10(raw); raw_files[name] = raw
    else:
        # ERROR never becomes completed_negative, even if partial quality exists.
        result = {"accepted": None, "selected_epoch": None, "exports": {}, "quality_outcome_claimed": False}
        classification = "terminal_error_diagnostics"
        if BOOT_NAMES[0] in objects: bootstrap(objects[BOOT_NAMES[0]], binding)
        for name in (BOOT_NAMES[1], PREFIX + "refusal.json", PREFIX + "interrupted.json"):
            if name in objects: diagnostic(objects[name], bootstrap_error=name == BOOT_NAMES[1])
        for name in (PREFIX + "attempt.json", PREFIX + "resource.json", PREFIX + "train_history.json", PREFIX + "selection.json", PREFIX + "dev_decision.json", PREFIX + "completion.json"):
            if name in objects: check_identity(objects[name], binding)
        need(bool(objects), 3)
    for name, raw in raw_files.items(): publish(output, name, raw)
    proof = {**ident, "remote_status": status, "classification": classification, **result,
             "files": {n: file_record(raw) for n, raw in raw_files.items()}, "sdk_version": "2.2.5",
             "raw_logs_downloaded": False, "large_exports_downloaded": False, "csv_created": False, "public_submission": False}
    publish(output, "collection_receipt.json", encoded(proof))
    return {"terminal": True, "status": status, "classification": classification, "accepted": result["accepted"],
            "selected_epoch": result["selected_epoch"], "receipt_sha256": digest(encoded(proof)), "kernel_version": binding["kernel_version"],
            **({"dev_recall_at_10": result["dev_recall_at_10"]} if "dev_recall_at_10" in result else {})}


def collect(binding_path, expected, output, backend=None):
    binding = binding_read(binding_path, expected); output = output_path(output)
    backend = backend if backend is not None else OfficialSDK()
    return collect_bound(binding, expected, output, backend)


def watch_checkpoint(output, ident, clock):
    """Same durable identity/deadline check in parent and read-only worker."""
    checkpoint = output / "watch_checkpoint.json"
    if checkpoint.exists():
        state = read_json(regular(checkpoint).read_bytes())
        need(all(state.get(k) == v for k, v in ident.items()))
        close(state["deadline_unix"] - state["started_unix"], WATCH_CAP)
        need(type(state["polls"]) is int and state["polls"] >= 0)
        need(state.get("poll_seconds") == POLL_SECONDS)
    else:
        now = clock.time(); state = {**ident, "started_unix": now, "deadline_unix": now + WATCH_CAP, "poll_seconds": POLL_SECONDS, "polls": 0}
        publish(output, "watch_checkpoint.json", encoded(state))
    need(clock.time() >= finite(state["started_unix"]))
    if "last_unix" in state: need(clock.time() >= finite(state["last_unix"]))
    finite(state["deadline_unix"], True)
    return state


def watch(binding_path, expected, output, backend=None, clock=None):
    binding = binding_read(binding_path, expected); output = output_path(output)
    ident = collection_identity(output, binding, expected)
    clock = clock if clock is not None else time
    state = watch_checkpoint(output, ident, clock)
    monotonic = getattr(clock, "monotonic", clock.time); local_deadline = monotonic() + min(WATCH_CAP, max(0., state["deadline_unix"] - clock.time()))
    # Checkpoint is durable before SDK/auth can perform any network operation.
    if clock.time() >= state["deadline_unix"]:
        state.update(last_unix=clock.time(), watch_timed_out=True); replace_json(output, "watch_checkpoint.json", state)
        return {"terminal": False, "watch_timed_out": True, "kernel_version": binding["kernel_version"]}
    backend = backend if backend is not None else OfficialSDK()
    if (output / "collection_receipt.json").exists(): return collect_bound(binding, expected, output, backend)
    while True:
        now = clock.time()
        if now >= state["deadline_unix"] or monotonic() >= local_deadline:
            state.update(last_unix=now, watch_timed_out=True); replace_json(output, "watch_checkpoint.json", state)
            return {"terminal": False, "watch_timed_out": True, "kernel_version": binding["kernel_version"]}
        try: status = backend.status(binding)
        except Exception as e:
            if not transient(e): raise
            state.update(last_unix=now, last_error_type=type(e).__name__, polls=state["polls"] + 1)
            replace_json(output, "watch_checkpoint.json", state)
            print(json.dumps({"kernel_version": binding["kernel_version"], "transient_error": True, "poll": state["polls"]}), flush=True)
            clock.sleep(min(POLL_SECONDS, max(0., state["deadline_unix"] - clock.time()))); continue
        need(status in TERMINAL | ACTIVE)
        state.update(last_unix=now, last_status=status, polls=state["polls"] + 1); replace_json(output, "watch_checkpoint.json", state)
        print(json.dumps({"kernel_version": binding["kernel_version"], "status": status, "poll": state["polls"]}), flush=True)
        if status in TERMINAL:
            try: return collect_bound(binding, expected, output, backend, status=status)
            except Exception as e:
                if not transient(e): raise
                state.update(last_error_type=type(e).__name__); replace_json(output, "watch_checkpoint.json", state)
        clock.sleep(min(POLL_SECONDS, max(0., state["deadline_unix"] - clock.time())))


def transient(error):
    status = getattr(getattr(error, "response", None), "status_code", None)
    if type(status) is int: return status in (408, 429) or 500 <= status < 600
    return type(error).__module__.startswith(("requests.", "urllib3.")) and type(error).__name__ in ("ConnectionError", "Timeout", "ConnectTimeout", "ReadTimeout", "ProtocolError")


def watch_cli(args, runner=None, clock=None):
    """Hard outer wall guard also covers a hung SDK/socket call on Windows.

    Only the same read-only watch worker is spawned, never a service/GPU job.
    A timeout kills that helper; its atomically published checkpoint remains
    resumable. No raw log capture, shell command or credential argument is used.
    """
    # Parent must own the durable budget before any helper/SDK/auth. A resume
    # cannot gain another full23400s allowance while the SDK hangs in worker.
    binding = binding_read(args.binding, args.expected_binding_sha); output = output_path(args.output_dir)
    ident = collection_identity(output, binding, args.expected_binding_sha)
    clock = clock if clock is not None else time
    state = watch_checkpoint(output, ident, clock)
    remaining = min(WATCH_CAP, max(0., state["deadline_unix"] - clock.time()))
    if remaining <= 0:
        state.update(last_unix=clock.time(), watch_timed_out=True); replace_json(output, "watch_checkpoint.json", state)
        return {"terminal": False, "watch_timed_out": True, "kernel_version": binding["kernel_version"], "outer_wall_limit_seconds": 0}, 4
    command = [sys.executable, "-B", str(Path(__file__).resolve()), "watch", "--binding", args.binding,
               "--expected-binding-sha", args.expected_binding_sha, "--output-dir", args.output_dir]
    options = {"stdin": subprocess.DEVNULL, "check": False}
    if os.name == "nt": options["creationflags"] = subprocess.CREATE_NO_WINDOW
    runner = subprocess.run if runner is None else runner
    try:
        # Account for parent setup time too; do not launch when it exhausted
        # the durable deadline between validation and subprocess dispatch.
        remaining = min(remaining, max(0., state["deadline_unix"] - clock.time()))
        if remaining <= 0: return {"terminal": False, "watch_timed_out": True, "kernel_version": binding["kernel_version"], "outer_wall_limit_seconds": 0}, 4
        options["timeout"] = remaining
        completed = runner(command, env={**os.environ, "COLBERT_COLLECTOR_WATCH_WORKER": "1"}, **options)
        return {"watch_worker_exit_code": completed.returncode}, completed.returncode
    except subprocess.TimeoutExpired:
        state = watch_checkpoint(output, ident, clock)
        state.update(last_unix=clock.time(), watch_timed_out=True); replace_json(output, "watch_checkpoint.json", state)
        return {"terminal": False, "watch_timed_out": True, "outer_wall_limit_seconds": remaining,
                "total_watch_cap_seconds": WATCH_CAP, "kernel_version": binding["kernel_version"]}, 4


def self_test():
    """No real binding, private arrays, SDK import/auth/network or GPU."""
    import copy
    from types import SimpleNamespace
    checks = 0
    def check(v):
        nonlocal checks
        need(v); checks += 1
    def reject(fn):
        try: fn()
        except (Error, KeyError, ValueError, TypeError): check(True)
        else: raise AssertionError("expected synthetic rejection")
    binding = {"kernel": KERNEL, "kernel_version": 7, "source_sha256": SOURCE_SHA, "prepared_sha256": "a" * 64,
               "wrapper_sha256": "b" * 64, "phase": "run", "signed_by": "PM", "gpu_jobs_launched": 1, "no_run": False,
               "one_explicit_run": True, "audit_used": False, "paid": False, "server_source_and_private_inputs_verified": True,
               "server_timeout_requested_seconds": 21600}
    request = output_request(SimpleNamespace, binding, "opaque_page_token")
    check(request.version_label == "v7" and request.page_size == 20 and request.page_token == "opaque_page_token")
    for name in ("../x", "/x", "a//b", "a\\b", "a:b"): reject(lambda name=name: remote_safe(name))
    def npy(rows=19858, values=None, descr="<i4", fortran=False, shape=None):
        h = repr({"descr": descr, "fortran_order": fortran, "shape": (rows, 10) if shape is None else shape}).encode()
        h += b" " * ((64 - (10 + len(h) + 1) % 64) % 64) + b"\n"
        return b"\x93NUMPY\x01\x00" + len(h).to_bytes(2, "little") + h + struct.pack("<10i", *(values if values is not None else range(10))) * rows
    predictions = npy(); check(validate_top10(predictions)["shape"] == [19858, 10])
    for raw in (npy(2), npy(values=[0] * 10), npy(values=[-1, *range(9)]), npy(values=[50000, *range(9)]), npy(descr=">i4"), npy(fortran=True),
                npy(shape=(19858.0, 10)), npy(shape=(19858, 10.0)), npy(shape=[19858, 10]), predictions + b"extra", predictions[:-1]):
        reject(lambda raw=raw: validate_top10(raw))
    ident = identity(binding); flags = {"audit_used": False, "old_scores_used": False, "selection_biased_dev": True}
    split = {"train_queries": 14400, "validation_queries": 1600, "train_products": 14400, "validation_products": 1600, "product_disjoint": True, "epoch_attempts": 1800, "dropped_final_queries": 0}
    stats = {"attempted": 1800, "applied": 1799, "skipped": 1, "scheduled": 1800, "first_three_step_seconds": [.1, .2, .15]}
    rates = PARENT_RATES.copy(); q = 25058
    parts = {"remaining_train": 1797 * .2, "catalog_encoding": 100000 / rates["documents"], "review_encoding": q * 5 / rates["reviews"], "fullcatalog_search": q / rates["queries"]}
    def met(n, r10): return {"queries": n, "recall_at_1": .25, "recall_at_10": r10, "recall_at_200": .9}
    ranks = [{"rank": rank, "documents": 25000, "queries": 16, "reviews": 80, "true_full_catalog": True,
              "device_name": "Tesla T4", "native_score_digest": "f" * 64, "document_encode_seconds": 50000 / rates["documents"],
              "review_encode_seconds": 160 / rates["reviews"], "cycle_seconds": [32 / rates["queries"]] * 3} for rank in (0, 1)]
    measurement = {"parent_profile_sha256": PARENT_PROFILE_SHA, "parent_rates": rates, "used_rates": rates, "fresh_rates": rates,
                   "ranks": ranks, "epoch0_true_catalog_cached": True, "future_io_and_export_not_directly_measured": True}
    bootstrap_value = {"version": 1, "source_sha256": SOURCE_SHA, "prepared_sha256": binding["prepared_sha256"], "public_metadata_sha256": PUBLIC_SHA,
                       "archive_sha256": "c" * 64, "world_size": 2, "quality_evaluated_by_bootstrap": False, "child_max_seconds": 21000,
                       "outer_max_seconds": 21600, "setup_max_seconds": 570, "shutdown_reserve_seconds": 30, "setup_seconds": 50,
                       "assets": copy.deepcopy(SMALL_ASSETS)}
    bootstrap_value["assets"]["model.safetensors"] = {"sha256": "3f58890b1dfdfec066ef12ba431fa9d56992da9e30a53489242c4156e37e9017", "size": 438349816}
    objects = {BOOT_NAMES[0]: bootstrap_value,
               PREFIX + "attempt.json": {"version": 1, **ident, **flags, "split": split, "labels_scope": "FIT only", "dev_opened": False, "test_opened": False},
               PREFIX + "resource.json": {**ident, "feasible": True, "quality_evaluated": False, "initial_attempts_retained": True, "EXTRAPOLATED": True,
                                          "remaining_attempts": 1797, "future_queries": q, "factor": 1.5, "reserve_seconds": 1800, "remaining_seconds": 20000,
                                          "rates": rates, "parts_seconds": parts, "projected_remaining_seconds": 1.5 * sum(parts.values()) + 1800, "measurement": measurement},
               PREFIX + "train_history.json": {**ident, "epoch": 1, "attempted": 1800, "applied": 1799, "skipped": 1,
                                               "history": [{"attempted": n, "applied": n - 1, "skipped": 1, "mean_finite_train_loss": .2, "elapsed_seconds": n} for n in range(100, 1801, 100)]},
               PREFIX + "selection.json": {"version": 1, **ident, **flags, "history": [{"epoch": 0, **met(1600, .5)}, {"epoch": 1, **met(1600, .6)}],
                                           "selected_epoch": 1, "train": stats, "full_catalog_encoded": True, "epoch1_catalog_encode_seconds": 100},
               PREFIX + "dev_decision.json": {"version": 1, **ident, **flags, "selected_epoch": 1, "dev": met(2000, .7465), "accepted": False,
                                              "baseline_recall_at_10": .7465, "dev_passes": 1, "test_opened": False},
               PREFIX + "completion.json": {"version": 1, **ident, **flags, "selected_epoch": 1, "dev": met(2000, .7465), "accepted": False, "train": stats,
                                            "test_opened": False, "test_encoded_passes": 0, "quality_complete": True, "csv_created": False, "public_submission": False, "elapsed_seconds": 3000, "exports": {}}}
    entries = {name: name for name in objects}
    check(validate_complete(objects, binding, entries)["accepted"] is False)
    def changed(name, key, value):
        result = copy.deepcopy(objects); result[PREFIX + name][key] = value; return result
    for name, key, value in (("completion.json", "accepted", True), ("completion.json", "test_encoded_passes", 1),
                             ("dev_decision.json", "dev_passes", 2), ("selection.json", "selected_epoch", 0),
                             ("attempt.json", "dev_opened", True), ("resource.json", "feasible", False),
                             ("resource.json", "projected_remaining_seconds", 1), ("completion.json", "trainer_sha256", "0" * 64),
                             ("completion.json", "csv_created", True), ("selection.json", "old_scores_used", True)):
        reject(lambda name=name, key=key, value=value: validate_complete(changed(name, key, value), binding, entries))
    accepted_objects = copy.deepcopy(objects)
    for name in ("dev_decision.json", "completion.json"):
        accepted_objects[PREFIX + name].update(accepted=True, dev=met(2000, .75))
    exports = {"test_top10.npy": file_record(predictions), "catalog_vectors.npy": {"sha256": "1" * 64, "size": 2304000128},
               "catalog_mask.npy": {"sha256": "2" * 64, "size": 9000128}, "selected_encoder.pt": {"sha256": "3" * 64, "size": 438400000}}
    accepted_objects[PREFIX + "completion.json"].update(test_opened=True, test_encoded_passes=1, exports=exports)
    accepted_entries = {**entries, **{PREFIX + n: PREFIX + n for n in exports}}
    check(validate_complete(accepted_objects, binding, accepted_entries)["accepted"] is True)
    class FakeSDK:
        def __init__(self, values, status="COMPLETE"):
            self.values = {name: encoded(value) for name, value in values.items()}
            accepted = values.get(PREFIX + "completion.json", {}).get("accepted") is True
            if accepted: self.values[PREFIX + "test_top10.npy"] = predictions
            self.entries = {name: name for name in self.values}
            if accepted: self.entries.update({PREFIX + n: PREFIX + n for n in EXPORTS})
            self.current_status = status; self.reads = []; self.status_refs = []
        def status(self, b): self.status_refs.append(reference(b)); return self.current_status
        def list_outputs(self, b): self.status_refs.append(reference(b)); return self.entries
        def download_bytes(self, item, limit):
            need(item in ALLOWED_JSON or item == PREFIX + "test_top10.npy"); self.reads.append(item)
            raw = self.values[item]; need(len(raw) <= limit); return raw
    global ROOT
    saved_root = ROOT
    try:
        with tempfile.TemporaryDirectory(prefix="colbert_collect_synthetic_") as td:
            ROOT = Path(td); base = ROOT / "output/kaggle_20261123"; base.mkdir(parents=True)
            bpath = base / "binding.json"; bpath.write_bytes(encoded(binding)); pin = sha(bpath)
            check(binding_read(bpath, pin)["kernel_version"] == 7)
            reject(lambda: binding_read(bpath, "0" * 64))
            for key, value in (("kernel", "pure30101/wrong-kernel"), ("kernel_version", 0), ("no_run", True),
                               ("paid", True), ("source_sha256", {}), ("server_source_and_private_inputs_verified", False)):
                wrong = {**binding, key: value}; wrong_path = base / ("bad_" + key + ".json"); wrong_path.write_bytes(encoded(wrong))
                reject(lambda wrong_path=wrong_path: binding_read(wrong_path, sha(wrong_path)))
            reject(lambda: output_path(ROOT / "outside"))
            backend = FakeSDK(accepted_objects); dest = base / "accepted"
            result = collect(bpath, pin, dest, backend); check(result["accepted"] is True)
            check(not any(PREFIX + n in backend.reads for n in EXPORTS - {"test_top10.npy"}))
            check(set(backend.status_refs) == {KERNEL + "/7"})
            before = len(backend.reads); result2 = collect(bpath, pin, dest, backend)
            check(result == result2 and len(backend.reads) == before)
            # Local-file reuse is bound to the completed receipt's byte hashes.
            saved_raw = (dest / (PREFIX + "attempt.json")).read_bytes()
            (dest / (PREFIX + "attempt.json")).write_bytes(saved_raw + b" ")
            reject(lambda: collect(bpath, pin, dest, backend))
            (dest / (PREFIX + "attempt.json")).write_bytes(saved_raw)
            # A missing collected prediction can be recovered by its pinned hash.
            (dest / (PREFIX + "test_top10.npy")).unlink()
            before = len(backend.reads); check(collect(bpath, pin, dest, backend)["accepted"] is True and len(backend.reads) == before + 1)
            negative = FakeSDK(objects)
            nr = collect(bpath, pin, base / "negative", negative)
            check(nr["classification"] == "completed_negative" and nr["accepted"] is False and PREFIX + "test_top10.npy" not in negative.reads)
            missing = FakeSDK(objects); missing.entries.pop(PREFIX + "selection.json")
            reject(lambda: collect(bpath, pin, base / "missing", missing))
            backend.values[PREFIX + "test_top10.npy"] = predictions[:-1]
            reject(lambda: collect(bpath, pin, base / "wrong_prediction", backend))
            diag = FakeSDK({BOOT_NAMES[0]: bootstrap_value, PREFIX + "attempt.json": objects[PREFIX + "attempt.json"], PREFIX + "refusal.json": {"error_code": 5, "error_type": "Error", "stage": 3, "elapsed_seconds": 120}}, "ERROR")
            r = collect(bpath, pin, base / "error", diag); check(r["classification"] == "terminal_error_diagnostics" and r["accepted"] is None)
            check(PREFIX + "test_top10.npy" not in diag.reads)
            pending = FakeSDK({}, "RUNNING"); check(collect(bpath, pin, base / "pending", pending)["terminal"] is False and not pending.reads)
            class Clock:
                def __init__(self): self.now = 1000.; self.sleeps = []
                def time(self): return self.now
                def sleep(self, seconds): self.sleeps.append(seconds); self.now += seconds; pending.current_status = "ERROR"
            pending.values = diag.values; pending.entries = diag.entries
            clk = Clock()
            with silent(): wr = watch(bpath, pin, base / "watch", pending, clk)
            check(wr["terminal"] is True and clk.sleeps == [30])
            class TransientHTTP(Exception):
                response = SimpleNamespace(status_code=503)
            check(transient(TransientHTTP()))
            denied = TransientHTTP(); denied.response = SimpleNamespace(status_code=403)
            check(not transient(denied))
            calls = []; original_status = pending.status
            def flaky(b):
                calls.append(1)
                if len(calls) == 1: raise TransientHTTP()
                return original_status(b)
            pending.status = flaky; transient_clock = Clock()
            with silent(): tr = watch(bpath, pin, base / "transient", pending, transient_clock)
            check(tr["terminal"] is True and transient_clock.sleeps == [30] and len(calls) == 2)
            pending.status = original_status
            # Finished watch resumes collection immediately; it does not wait.
            before = len(clk.sleeps)
            check(watch(bpath, pin, base / "watch", pending, clk)["terminal"] is True and len(clk.sleeps) == before)
            checkpoint = read_json((base / "watch/watch_checkpoint.json").read_bytes()); checkpoint["deadline_unix"] = 999
            replace_json(base / "watch", "watch_checkpoint.json", checkpoint)
            checkpoint_dest = base / "bad_checkpoint"; collection_identity(checkpoint_dest, binding, pin)
            publish(checkpoint_dest, "watch_checkpoint.json", encoded(checkpoint))
            reject(lambda: watch(bpath, pin, checkpoint_dest, pending, clk))
            timeout_dest = base / "timed_out"; collection_identity(timeout_dest, binding, pin)
            ident2 = read_json((timeout_dest / "collection_identity.json").read_bytes())
            publish(timeout_dest, "watch_checkpoint.json", encoded({**ident2, "started_unix": 1, "deadline_unix": 23401, "polls": 2, "poll_seconds": POLL_SECONDS}))
            clk.now = 23401; before = len(pending.status_refs)
            check(watch(bpath, pin, timeout_dest, pending, clk)["watch_timed_out"] is True and len(pending.status_refs) == before)
            badbinding = copy.deepcopy(binding); badbinding["kernel_version"] = 8; bpath2 = base / "other.json"; bpath2.write_bytes(encoded(badbinding))
            reject(lambda: collect(bpath2, sha(bpath2), dest, backend))
    finally: ROOT = saved_root
    reject(lambda: parser().parse_args(["collect", "--binding", "x"]))
    check(parser().parse_args(["watch", "--binding", "x", "--expected-binding-sha", "a" * 64, "--output-dir", "y"]).command == "watch")
    try:
        with tempfile.TemporaryDirectory(prefix="colbert_watch_parent_synthetic_") as td:
            ROOT = Path(td); base = ROOT / "output/kaggle_20261123"; base.mkdir(parents=True)
            bpath = base / "binding.json"; bpath.write_bytes(encoded(binding)); pin = sha(bpath)
            args = SimpleNamespace(binding=str(bpath), expected_binding_sha=pin, output_dir=str(base / "parent_watch"))
            launches = []
            def runner(command, **kwargs):
                launches.append((command, kwargs)); return SimpleNamespace(returncode=0)
            parent_clock = Clock()
            result, code = watch_cli(args, runner, parent_clock)
            check(code == 0 and result["watch_worker_exit_code"] == 0 and launches[0][1]["timeout"] == WATCH_CAP)
            check(launches[0][0][3] == "watch" and launches[0][1]["env"]["COLBERT_COLLECTOR_WATCH_WORKER"] == "1")
            checkpoint_path = Path(args.output_dir) / "watch_checkpoint.json"
            initial_state = read_json(checkpoint_path.read_bytes())
            check(initial_state["collector_sha256"] == sha(__file__) and initial_state["binding_sha256"] == pin)
            parent_clock.now = initial_state["deadline_unix"] - 10
            def timed_out(command, **kwargs):
                launches.append((command, kwargs)); parent_clock.now += kwargs["timeout"]
                raise subprocess.TimeoutExpired("synthetic hung SDK", kwargs["timeout"])
            result, code = watch_cli(args, timed_out, parent_clock)
            check(code == 4 and result["outer_wall_limit_seconds"] == 10 and launches[-1][1]["timeout"] == 10)
            after_state = read_json(checkpoint_path.read_bytes())
            check(after_state["deadline_unix"] == initial_state["deadline_unix"] and after_state["watch_timed_out"] is True)
            before = len(launches); result, code = watch_cli(args, runner, parent_clock)
            check(code == 4 and result["outer_wall_limit_seconds"] == 0 and len(launches) == before)
            # Rollback and checkpoint identity/duration tampering fail before spawn.
            parent_clock.now = initial_state["started_unix"] - 1
            reject(lambda: watch_cli(args, runner, parent_clock)); check(len(launches) == before)
            parent_clock.now = initial_state["started_unix"] + 1
            for key, value in (("collector_sha256", "0" * 64), ("binding_sha256", "0" * 64),
                               ("kernel", KERNEL + "/8"), ("deadline_unix", initial_state["deadline_unix"] + 1)):
                altered = {**initial_state, key: value}; replace_json(Path(args.output_dir), "watch_checkpoint.json", altered)
                reject(lambda: watch_cli(args, runner, parent_clock)); check(len(launches) == before)
            replace_json(Path(args.output_dir), "watch_checkpoint.json", initial_state)
            bad_args = SimpleNamespace(**vars(args)); bad_args.expected_binding_sha = "0" * 64
            reject(lambda: watch_cli(bad_args, runner, parent_clock)); check(len(launches) == before)
            future_last = {**initial_state, "last_unix": parent_clock.now + 1}
            replace_json(Path(args.output_dir), "watch_checkpoint.json", future_last)
            reject(lambda: watch_cli(args, runner, parent_clock)); check(len(launches) == before)
    finally: ROOT = saved_root
    return {"self_test_passed": True, "checks": checks, "actual_data_used": False, "network_used": False, "gpu_used": False}


class Parser(argparse.ArgumentParser):
    def error(self, message): raise Error(2)


def parser():
    p = Parser(description=__doc__); sub = p.add_subparsers(dest="command", required=True, parser_class=Parser)
    sub.add_parser("self-test")
    for name in ("collect", "watch"):
        q = sub.add_parser(name)
        for flag in ("binding", "expected-binding-sha", "output-dir"): q.add_argument("--" + flag, required=True)
    return p


def main(argv=None):
    try:
        args = parser().parse_args(argv)
        if args.command == "self-test": result = self_test()
        elif args.command == "watch" and os.environ.get("COLBERT_COLLECTOR_WATCH_WORKER") != "1":
            result, code = watch_cli(args)
            print(json.dumps(result, sort_keys=True, allow_nan=False)); return code
        else:
            operation = collect if args.command == "collect" else watch
            result = operation(args.binding, args.expected_binding_sha, args.output_dir)
        print(json.dumps(result, sort_keys=True, allow_nan=False)); return 0
    except SystemExit as e:
        if e.code == 0: return 0
        print(json.dumps({"error_code": 2, "error_type": "SystemExit"})); return 2
    except BaseException as e:
        code = getattr(e, "code", 7); code = code if type(code) is int and 0 < code < 256 else 7
        print(json.dumps({"error_code": code, "error_type": type(e).__name__,
                          "http_status": getattr(getattr(e, "response", None), "status_code", None)})); return code


if __name__ == "__main__": sys.exit(main())
