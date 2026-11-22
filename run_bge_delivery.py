"""CPU delivery of an already selected completed BGE result; no search/model/API.

python -B run_bge_delivery.py run --approval PRIVATE.json --approval-sha SHA --run-dir NEW
python -B run_bge_delivery.py self-test

Only the exact approved child is imported. Input arrays never reach stdout.
Approval binds the future prepared bytes, exact PM launch version and collector.
"""
from __future__ import annotations
import argparse
import ast
import base64
import contextlib
import csv
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import traceback
import zlib
import numpy as np

ROOT = Path(__file__).resolve().parent
CHILD = ("gpu_ce_bge_rank.py", "a0a98747a534ea01fd71d6469d7a4acf82da2320c8e32bffb43a895989e1c886")
PLAN = ("GPU_CE_BGE_PLAN.json", "409cbbd3039941dfdd038bfa94faf3b9060294bfa8ffe959830d7163a8ecb50b")
PACKAGER = ("prepare_bge_kaggle.py", "6b65315ee9b8cb1b83d74486c09a2252cf9d01fbd4f2427147a8471bfeb5f7bd")
RANK_PACK_SHA = "f1a1e2526e803c19a233c7ab3b8ba9141249668e9bfa3db3060325757a9f967f"
CHILD_SECONDS = 14100
KERNEL = "pure30101/data304-bge-rerank-20261123"
OFFICIAL = "2025320605_final.csv"
BOOT = "bge_bootstrap_receipt.json"
META = {BOOT, "completion.json", "selection.json", "identity.json", "progress.json", "budget_estimate.json", "reset_receipt.json", "runtime_budget.json"}
EXPORTS = {"dev_export.json", "test_export.json", "dev_scores.npz", "test_scores.npz", "fused_dev_scores.npz", "fused_test_scores.npz"}
NPZ_KEYS = {"pool", "scores", "query_ids", "model_sha256", "checkpoint_sha256", "data_hashes_json", "scoring_config_json"}
STAGE = 0


class Error(Exception):
    def __init__(self, code=7): self.code = code


def need(value, code=7):
    if not value: raise Error(code)


def valid_sha(v): return type(v) is str and len(v) == 64 and all(c in "0123456789abcdef" for c in v)
def sha_bytes(v): return hashlib.sha256(v).hexdigest()
def signature(v): return sha_bytes(json.dumps(v, sort_keys=True).encode())
def read(p): return json.loads(Path(p).read_bytes())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""): h.update(block)
    return h.hexdigest()


def record(p): return {"size": Path(p).stat().st_size, "sha256": sha(p)}


def verify(path, expected):
    path = Path(path)
    need(path.is_file() and not path.is_symlink() and type(expected.get("size")) is int and expected["size"] >= 0
         and valid_sha(expected.get("sha256")) and record(path) == {n: expected[n] for n in ("size", "sha256")})


def safe(root, name):
    root = Path(root).resolve()
    need(type(name) is str and Path(name).name == name and "/" not in name and "\\" not in name and ":" not in name)
    p = root / name; need(not p.is_symlink() and p.resolve().is_relative_to(root)); return p


def immutable(path, value):
    path = Path(path); need(not path.exists(), 4)
    raw = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    temp = path.with_suffix(path.suffix + ".tmp")
    try:
        with temp.open("xb") as stream: stream.write(raw); stream.flush(); os.fsync(stream.fileno())
        try: os.link(temp, path)
        except FileExistsError: raise Error(4) from None
    finally:
        if temp.exists(): temp.unlink()


def check_unchanged(before): need(all(record(p) == r for p, r in before.items()))
def finite(x): return type(x) in (int, float) and math.isfinite(x) and 0 <= x <= 1


def load_child():
    for name, digest in (CHILD, PLAN, PACKAGER): need(sha(ROOT / name) == digest)
    spec = importlib.util.spec_from_file_location("_approved_bge_delivery_child", ROOT / CHILD[0])
    child = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()): spec.loader.exec_module(child)
    child.verify_plan(); need(child.TOPK == 50 and child.GRID == (0., 1., 2., 4.) and child.BASELINE == .7395)
    return child


def approval(path, digest):
    need(valid_sha(digest) and sha(path) == digest)
    a = read(path)
    need(set(a) == {"version", "kind", "pm_config_approved", "runner_sha256", "collector_sha256", "packager_sha256", "launch_binding", "prepared", "collection"}
        and a["version"] == 1 and a["kind"] == "pm_bge_delivery_approval_v1" and a["pm_config_approved"] is True
        and a["runner_sha256"] == sha(Path(__file__)) and a["packager_sha256"] == PACKAGER[1]
        and valid_sha(a["collector_sha256"]) and sha(ROOT / "collect_kaggle_bge_result.py") == a["collector_sha256"])
    for k in ("launch_binding", "prepared"):
        need(set(a[k]) == {"path", "sha256"} and valid_sha(a[k]["sha256"]))
    need(Path(a["launch_binding"]["path"]).is_absolute() and not Path(path).is_symlink())
    need(set(a["collection"]) == {"path", "receipt_sha256"} and valid_sha(a["collection"]["receipt_sha256"]))
    for k in ("prepared", "collection"):
        p = Path(a[k]["path"]); need(p.is_absolute() and p.is_dir() and not p.is_symlink())
    return a


def metadata_prepared(root, digest, child):
    root = Path(root); need(not root.is_symlink() and not (root / "prepared.json").is_symlink() and sha(root / "prepared.json") == digest)
    m = read(root / "prepared.json"); body = dict(m); fp = body.pop("fingerprint")
    need(signature(body) == fp and body["version"] == 1 and body["kind"] == "ce_bge_prepared_v1"
        and body["code_sha256"] == CHILD[1] and body["plan_sha256"] == PLAN[1]
        and body["rank_pack_manifest_sha256"] == RANK_PACK_SHA
        and body["packing"] == child.PACKING and body["counts"] == child.COUNTS and body["pins"] == child.PINS
        and body["selector_sha256"] == child.signature(child.SELECTOR)
        and body["fresh_bge_arrays"] is True and all(body[n] is False for n in ("audit_used", "test_labels", "heldout_labels_used_for_negatives"))
        and set(body["files"]) == child.PREPARED_FILES)
    need({p.name for p in root.iterdir()} == child.PREPARED_FILES | {"prepared.json"})
    for n, expected in body["files"].items(): verify(safe(root, n), expected)
    metadata, compatibility = read(root / "model_metadata.json"), read(root / "compatibility.json")
    child.validate_tokenizer_proof(compatibility, metadata)
    need(metadata["model"] == child.MODEL and metadata["revision"] == child.REVISION
        and metadata["files"]["model.safetensors"] == {"size": child.WEIGHTS_SIZE, "sha256": child.WEIGHTS_SHA}
        and sha(root / "model_metadata.json") == m["model_metadata_sha256"] == compatibility["model_metadata_sha256"]
        and sha(root / "compatibility.json") == m["tokenizer_proof_sha256"] and sha(root / "incumbent.json") == m["incumbent_sha256"])
    return m


def binding(path, digest, a, manifest, child):
    path = Path(path); need(sha(path) == digest and not path.is_symlink())
    b = read(path)
    need(set(b) == {"version", "kind", "signed_by", "pm_config_approved", "kernel", "kernel_version", "child_source_path",
        "child_source_sha256", "plan_sha256", "wrapper_path", "wrapper_sha256", "packager_sha256", "kernel_metadata_sha256",
        "prepared_sha256", "prepared_fingerprint", "declaration_sha256", "created_unix"}
        and type(b["created_unix"]) in (int, float) and math.isfinite(b["created_unix"])
        and b["version"] == 1 and b["kind"] == "ce_bge" and b["signed_by"] == "PM" and b["pm_config_approved"] is True
        and b["kernel"] == KERNEL and type(b["kernel_version"]) is int and b["kernel_version"] > 0
        and b["child_source_sha256"] == CHILD[1] and b["plan_sha256"] == PLAN[1]
        and b["packager_sha256"] == a["packager_sha256"]
        and b["prepared_sha256"] == a["prepared"]["sha256"] and b["prepared_fingerprint"] == manifest["fingerprint"])
    for key in ("wrapper_sha256", "kernel_metadata_sha256", "declaration_sha256"): need(valid_sha(b[key]))
    for field, expected in (("child_source_path", CHILD[1]), ("wrapper_path", b["wrapper_sha256"])):
        p = (ROOT / b[field]).resolve(); need(p.is_relative_to(ROOT) and p.is_file() and not p.is_symlink() and sha(p) == expected)
    literals = {}
    for node in ast.parse((ROOT / b["wrapper_path"]).read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try: literals[node.targets[0].id] = ast.literal_eval(node.value)
            except (ValueError, TypeError): pass
    need(literals.get("CHILD_SECONDS") == CHILD_SECONDS and literals.get("APPROVED_CHILD_SHA") == CHILD[1]
        and literals.get("APPROVED_PLAN_SHA") == PLAN[1] and literals.get("PACKAGER_SHA") == PACKAGER[1]
        and literals.get("EXPECTED_PREPARED_SHA") == b["prepared_sha256"]
        and literals.get("EXPECTED_PREPARED_FINGERPRINT") == b["prepared_fingerprint"]
        and literals.get("KERNEL_METADATA_SHA") == b["kernel_metadata_sha256"] and literals.get("DECLARATION_SHA") == b["declaration_sha256"]
        and all(literals.get(k) == getattr(child, k) for k in ("MODEL", "REVISION", "WEIGHTS_SHA"))
        and sha_bytes(zlib.decompress(base64.b64decode(literals["ENCODED_CHILD"]))) == CHILD[1]
        and sha_bytes(zlib.decompress(base64.b64decode(literals["ENCODED_PLAN"]))) == PLAN[1])
    return b


def selection_contract(docs, b, manifest, child):
    sel, identity, progress = docs["selection.json"], docs["identity.json"], docs["progress.json"]
    completion, boot = docs["completion.json"], docs[BOOT]
    need(sel["identity"] == identity == completion["identity"] and identity["version"] == 1
        and identity["code_sha256"] == CHILD[1] and identity["plan_sha256"] == PLAN[1]
        and identity["model"] == child.MODEL and identity["revision"] == child.REVISION
        and identity["base_weights_sha256"] == child.WEIGHTS_SHA
        and identity["prepared_sha256"] == b["prepared_sha256"] and identity["prepared_fingerprint"] == manifest["fingerprint"]
        and identity["tokenizer_proof_sha256"] == manifest["tokenizer_proof_sha256"] and identity["incumbent_sha256"] == manifest["incumbent_sha256"]
        and identity["world_size"] == 2 and identity["effective_queries"] == 64 and identity["query_batch_attempts"] == identity["schedule_max_updates"] == 250
        and identity["pairs_per_gpu_microbatch"] == 8 and identity["accumulation"] == 32 and identity["eval_pairs_per_gpu_batch"] == 64
        and identity["allowed_rrf_weights"] == list(child.GRID) and identity["pins"] == child.PINS
        and identity["max_seconds"] == CHILD_SECONDS)
    history = sel["history"]
    need(len(history) == 8 and all(set(h) == {"epoch", "new_rrf_weight", "fused_r10", "ce_r10", "ce_r1", "coverage"}
        and type(h["epoch"]) is int and type(h["new_rrf_weight"]) in (int, float)
        and all(finite(h[k]) for k in ("fused_r10", "ce_r10", "ce_r1", "coverage")) for h in history))
    best, accepted = child.choose_trial(history, child.BASELINE)
    need(type(sel["selected_epoch"]) is int and sel["selected_epoch"] == best["epoch"] and sel["best"] == best
        and type(sel["new_rrf_weight"]) in (int, float) and sel["new_rrf_weight"] == best["new_rrf_weight"] and sel["accepted"] is accepted and completion["accepted"] is accepted
        and sel["baseline_r10"] == child.BASELINE and valid_sha(sel["checkpoint_sha256"])
        and all(sel[n] is False for n in ("audit_used", "test_tuning")) and sel["selection_biased_dev"] is True
        and type(sel["attempted"]) is int and sel["attempted"] == 250 and type(sel["applied"]) is int and 0 <= sel["applied"] <= 250
        and type(sel["skipped"]) is int and sel["skipped"] == 250 - sel["applied"]
        and sel["updates"] == sel["applied"] and sel["schedule_max_updates"] == 250
        and sel["incumbent_sha256"] == manifest["incumbent_sha256"])
    need(progress["phase"] == "done" and type(progress["cursor"]) is int and progress["cursor"] == 250
        and all(type(progress[n]) is int for n in ("attempted", "applied", "skipped"))
        and progress["attempted"] == 250 and progress["applied"] == sel["applied"] and progress["skipped"] == sel["skipped"]
        and type(progress["consecutive_skips"]) is int and 0 <= progress["consecutive_skips"] < 8, 4)
    need(docs["budget_estimate.json"]["accepted"] is True and docs["reset_receipt.json"]["benchmark_discarded"] is True
        and docs["reset_receipt.json"]["identity_fingerprint"] == signature(identity) == docs["runtime_budget.json"]["identity_fingerprint"])
    for key, value in {"child_sha256": CHILD[1], "plan_sha256": PLAN[1], "wrapper_sha256": b["wrapper_sha256"],
        "packager_sha256": b["packager_sha256"], "kernel_metadata_sha256": b["kernel_metadata_sha256"], "prepared_sha256": b["prepared_sha256"],
        "prepared_fingerprint": manifest["fingerprint"], "declaration_sha256": b["declaration_sha256"]}.items(): need(boot[key] == value)
    need(boot["private_required"] is True and boot["gpu_count"] == 2 and boot["process_returncode"] == 0 and boot["accepted"] is accepted
        and boot["pins"] == child.PINS and boot["child_seconds"] == identity["max_seconds"])
    return sel


def collected(root, a, b, m, child):
    root = Path(root); receipt = root / "collection_receipt.json"
    need(sha(receipt) == a["collection"]["receipt_sha256"])
    proof = read(receipt)
    need(proof["version"] == 1 and proof["kind"] == "ce_bge" and proof["remote_status"] == "COMPLETE"
        and proof["kernel"] == f"{KERNEL}/{b['kernel_version']}" and proof["source_sha256"] == a["collector_sha256"]
        and proof["launch_binding_sha256"] == a["launch_binding"]["sha256"] and proof["child_source_sha256"] == CHILD[1]
        and proof["plan_sha256"] == PLAN[1] and proof["wrapper_sha256"] == b["wrapper_sha256"] and proof["prepared_sha256"] == b["prepared_sha256"]
        and proof["network_read_only"] is True and all(proof[n] is False for n in ("job_launched", "model_inference", "kaggle_score_claimed")))
    for n, expected in proof["files"].items(): verify(safe(root, n), expected)
    need({p.name for p in root.iterdir()} == set(proof["files"]) | {"collection_receipt.json"})
    docs = {n: read(safe(root, n)) for n in META}
    sel = selection_contract(docs, b, m, child); accepted = sel["accepted"]
    expected = META | (EXPORTS if accepted else set()) | ({"best_model.pt"} if proof["weights_downloaded"] else set())
    need(set(proof["files"]) == expected and type(proof["weights_downloaded"]) is bool and (not proof["weights_downloaded"] or accepted)
        and proof["accepted"] is accepted and proof["grid_eligible"] is accepted and proof["test_exports_collected"] is accepted
        and proof["selected_epoch"] == sel["selected_epoch"] and proof["new_rrf_weight"] == sel["new_rrf_weight"]
        and proof["checkpoint_sha256"] == sel["checkpoint_sha256"])
    need(proof["completion_sha256"] == sha(root / "completion.json") == docs[BOOT]["completion_sha256"]
        and proof["selection_sha256"] == sha(root / "selection.json") == docs[BOOT]["selection_sha256"] == docs["completion.json"]["selection_sha256"])
    if proof["weights_downloaded"]: need(proof["files"]["best_model.pt"]["sha256"] == sel["checkpoint_sha256"])
    if not accepted: need(proof["selected_scoring_config_fingerprint"] is None)
    return proof, docs, sel


def expected_config(bundle, sel, selection_sha, child):
    m, inc = bundle["manifest"], bundle["incumbent"]
    return {"kind": "ce_bge_fixed_rrf_addition", "version": 1, "model": child.MODEL, "revision": child.REVISION,
        "base_weights_sha256": child.WEIGHTS_SHA, "code_sha256": CHILD[1], "plan_sha256": PLAN[1],
        "prepared_sha256": bundle["prepared_sha256"], "prepared_fingerprint": m["fingerprint"],
        "tokenizer_proof_sha256": m["tokenizer_proof_sha256"], "packing": child.PACKING, "incumbent_sha256": m["incumbent_sha256"],
        "incumbent_recipe_sha256": inc["recipe_sha256"], "incumbent_dev_receipt_sha256": inc["dev_receipt_sha256"],
        "incumbent_engine_sha256": child.PARALLEL_SHA, "incumbent_fixed_weights": inc["fixed_weights"], "incumbent_input_receipts": inc["input_receipts"],
        "selector_sha256": child.signature(child.SELECTOR), "rank_pack_manifest_sha256": m["rank_pack_manifest_sha256"], "split_proof": m["split_proof"],
        "selected_epoch": sel["selected_epoch"], "selected_checkpoint_sha256": sel["checkpoint_sha256"], "selection_receipt_sha256": selection_sha,
        "new_rrf_weight": sel["new_rrf_weight"], "allowed_rrf_weights": list(child.GRID), "dev_trial_count": 8,
        "native_pair_template": child.NATIVE_PAIR_TEMPLATE, "rank_offset": 30, "topk": child.TOPK, "similarity": "pretrained_relevance_logit",
        "attempted": sel["attempted"], "applied": sel["applied"], "skipped": sel["skipped"], "schedule_max_updates": 250}


def score_file(path, pool, ids, cfg, bundle, sel):
    with np.load(path, allow_pickle=False) as z:
        need(set(z.files) == NPZ_KEYS and len(z.files) == len(NPZ_KEYS)
            and z["pool"].dtype.kind in "iu" and z["pool"].shape == pool.shape
            and z["query_ids"].shape == ids.shape and z["query_ids"].dtype.kind in "US")
        for n in ("model_sha256", "checkpoint_sha256", "data_hashes_json", "scoring_config_json"): need(z[n].shape == () and z[n].dtype.kind in "US")
        need(str(z["model_sha256"]) == str(z["checkpoint_sha256"]) == sel["checkpoint_sha256"]
            and str(z["scoring_config_json"]) == json.dumps(cfg, sort_keys=True)
            and json.loads(str(z["data_hashes_json"])) == bundle["manifest"]["split_proof"]["data_hashes"]
            and np.array_equal(z["pool"], pool) and np.array_equal(z["query_ids"], ids))
        scores = z["scores"]
    need(scores.shape == pool.shape and scores.dtype == np.float32
        and np.isfinite(scores[pool >= 0]).all() and np.isneginf(scores[pool < 0]).all())
    return scores


def verify_exports(root, bundle, proof, docs, sel, child):
    root = Path(root); cfg = expected_config(bundle, sel, sha(root / "selection.json"), child)
    need(proof["selected_scoring_config_fingerprint"] == signature(cfg))
    outputs, exports = {}, {}
    for split in ("dev", "test"):
        inc = bundle["incumbents"][split]; data = bundle["splits"][split]; ids = bundle["order"][split]
        need(data["candidates"].shape == (child.COUNTS[split], 50))
        receipt = read(root / (split + "_export.json"))
        need(receipt["scoring_config"] == cfg and receipt["test_labels_used"] is False)
        for key, name in (("source", split + "_scores.npz"), ("fused", "fused_" + split + "_scores.npz")):
            verify(root / name, receipt[key]); exports[name] = receipt[key]
        source = score_file(root / (split + "_scores.npz"), data["candidates"], ids, cfg, bundle, sel)
        fused = score_file(root / ("fused_" + split + "_scores.npz"), inc["pool"], ids, {**cfg, "kind": "ce_bge_fixed_rrf_fused"}, bundle, sel)
        recomputed = child.fused_scores(inc["pool"], inc["scores"], data["candidates"], source, sel["new_rrf_weight"])
        need(np.array_equal(recomputed, fused))
        if split == "dev":
            metrics = child.phase_metrics(bundle, source, sel["new_rrf_weight"])
            need(all(abs(metrics[k] - sel["best"][k]) < 1e-12 for k in metrics))
            need(metrics["fused_r10"] > child.BASELINE and abs(child.recall(inc["pool"], inc["scores"], data["labels"]) - child.BASELINE) < 1e-12)
        outputs[split] = fused
    need(docs[BOOT]["exports"] == exports and docs[BOOT]["checkpoint_sha256"] == sel["checkpoint_sha256"])
    return outputs, cfg


def csv_write(path, pool, scores, query_ids, products):
    top = np.take_along_axis(pool, np.argsort(-scores, axis=1, kind="stable")[:, :10], 1)
    need(top.shape == (len(query_ids), 10) and (top >= 0).all() and top.max() < len(products)
        and all(len(np.unique(r)) == 10 for r in top))
    with Path(path).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream); writer.writerow(["query_id"] + [f"item_id_{i}" for i in range(1, 11)])
        for qi, row in zip(query_ids, top): writer.writerow([str(qi)] + [str(products[int(x)]) for x in row])
        stream.flush(); os.fsync(stream.fileno())
    csv_check(path, query_ids, products)


def csv_check(path, query_ids, products):
    valid = set(products.astype(str).tolist())
    with Path(path).open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream); need(next(reader) == ["query_id"] + [f"item_id_{i}" for i in range(1, 11)])
        count = 0
        for count, row in enumerate(reader, 1):
            need(count <= len(query_ids) and len(row) == 11 and row[0] == str(query_ids[count - 1])
                and len(set(row[1:])) == 10 and all(x in valid for x in row[1:]))
        need(count == len(query_ids))


def run(args):
    global STAGE
    STAGE = 1; a = approval(args.approval, args.approval_sha); child = load_child()
    prepared, root = Path(a["prepared"]["path"]), Path(a["collection"]["path"])
    out = args.run_dir.resolve(); need(not out.exists() and out.is_relative_to(ROOT / "gpu_runs") and out != ROOT / "gpu_runs", 4)
    need(all(not out.is_relative_to(p.resolve()) and not p.resolve().is_relative_to(out) for p in (prepared, root, args.approval)), 2)
    m = metadata_prepared(prepared, a["prepared"]["sha256"], child)
    b = binding(a["launch_binding"]["path"], a["launch_binding"]["sha256"], a, m, child)
    proof, docs, sel = collected(root, a, b, m, child)
    tracked = [Path(args.approval), Path(a["launch_binding"]["path"]), (ROOT / b["wrapper_path"]).resolve(), prepared / "prepared.json", root / "collection_receipt.json",
        *(prepared / n for n in m["files"]), *(root / n for n in proof["files"]),
        *(ROOT / n for n in (CHILD[0], PLAN[0], PACKAGER[0], "collect_kaggle_bge_result.py", Path(__file__).name))]
    before = {str(p.resolve()): record(p) for p in tracked}
    out.mkdir(parents=True); immutable(out / "attempt.json", {"approval_sha256": args.approval_sha,
        "selection_sha256": sha(root / "selection.json"), "prepared_sha256": a["prepared"]["sha256"], "new_grid_executed": False})
    STAGE = 2; arrays = cfg = None
    if sel["accepted"]:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()): bundle = child.load_prepared(prepared, a["prepared"]["sha256"])
        arrays, cfg = verify_exports(root, bundle, proof, docs, sel, child)
        STAGE = 3
        with tempfile.TemporaryDirectory(prefix=".bge_delivery_", dir=out) as temporary:
            stage = Path(temporary); csv_write(stage / "predictions.csv", bundle["incumbents"]["test"]["pool"], arrays["test"], bundle["order"]["test"], bundle["order"]["products"])
            need(len(bundle["order"]["test"]) == 19858 and len(bundle["order"]["products"]) == 50000)
            shutil.copyfile(stage / "predictions.csv", stage / OFFICIAL)
            check_unchanged(before)
            for n in ("predictions.csv", OFFICIAL): need(not (out / n).exists(), 4); os.rename(stage / n, out / n)
    check_unchanged(before)
    recipe = {"version": 1, "kind": "ce_bge_delivery_recipe_v1", "accepted": sel["accepted"], "best": sel["best"],
        "history": sel["history"], "selected_epoch": sel["selected_epoch"], "new_rrf_weight": sel["new_rrf_weight"],
        "baseline_r10": child.BASELINE, "checkpoint_sha256": sel["checkpoint_sha256"], "identity": sel["identity"],
        "approval_sha256": args.approval_sha, "collection_receipt_sha256": a["collection"]["receipt_sha256"],
        "selection_sha256": sha(root / "selection.json"), "prepared_sha256": a["prepared"]["sha256"],
        "scoring_config": cfg, "new_grid_executed": False, "source_fused_scores_recomputed": sel["accepted"],
        "audit_used": False, "test_tuning": False, "public_tuning": False}
    immutable(out / "recipe.json", recipe)
    pm = {"version": 1, "candidate_ready": sel["accepted"], "recipe_sha256": sha(out / "recipe.json"),
        "approval_sha256": args.approval_sha, "kernel": proof["kernel"], "prepared_sha256": a["prepared"]["sha256"],
        "selection_sha256": sha(root / "selection.json"), "collection_receipt_sha256": a["collection"]["receipt_sha256"],
        "checkpoint_sha256": sel["checkpoint_sha256"], "weight_bytes_verified": proof["weights_downloaded"],
        "new_grid_executed": False, "model_loaded": False, "network_used": False, "submitted": False,
        "audit_used": False, "test_tuning": False, "public_tuning": False, "source_files_unchanged": True}
    if sel["accepted"]:
        need(sha(out / OFFICIAL) == sha(out / "predictions.csv"))
        pm.update(csv_sha256=sha(out / OFFICIAL), csv_files={n: record(out / n) for n in (OFFICIAL, "predictions.csv")}, rows=19858, items_per_row=10,
            selected_dev_r10=sel["best"]["fused_r10"], incumbent_dev_r10=child.BASELINE)
    check_unchanged(before); immutable(out / "pm_receipt.json", pm)
    return {"candidate_ready": int(sel["accepted"]), "pm_receipt_sha256": sha(out / "pm_receipt.json"), "new_grid_executed": 0}


def self_test():
    # Extended fabricated fixtures below exercise actual approved child arithmetic.
    child = load_child(); checks = 0
    def check(v):
        nonlocal checks
        need(v); checks += 1
    def rejects(fn):
        try: fn()
        except Exception: check(True); return
        raise Error()
    pool = np.tile(np.arange(600, dtype=np.int32), (2, 1)); shortlist = pool[:, :50].copy()
    incumbent = np.zeros((2, 600), np.float32); source = np.tile(np.arange(50, dtype=np.float32), (2, 1))
    check(np.array_equal(child.fused_scores(pool, incumbent, shortlist, source, 0.), incumbent))
    fused = child.fused_scores(pool, incumbent, shortlist, source, 1.)
    check(np.array_equal(np.argsort(-fused, axis=1, kind="stable")[:, :10], np.tile(np.arange(49, 39, -1), (2, 1))))
    history = [{"epoch": e, "new_rrf_weight": w, "fused_r10": .7395} for e in (0, 1) for w in child.GRID]
    best, accepted = child.choose_trial(history, .7395); check(not accepted and best["epoch"] == 0 and best["new_rrf_weight"] == 0.)
    history[1]["fused_r10"] = history[5]["fused_r10"] = .74
    best, accepted = child.choose_trial(history, .7395); check(accepted and best is history[1])
    broken = [dict(v) for v in history]; broken[0]["fused_r10"] = .74
    rejects(lambda: child.choose_trial(broken, .7395))
    with tempfile.TemporaryDirectory(prefix="bge_delivery_synthetic_") as temporary:
        r = Path(temporary); q = np.array(["fabricated_q0", "fabricated_q1"]); products = np.array([f"fabricated_p{i}" for i in range(600)])
        csv_write(r / "test.csv", pool, fused, q, products); check(True)
        rejects(lambda: csv_check(r / "test.csv", q[::-1], products))
        rejects(lambda: csv_write(r / "test.csv", pool, fused, q, products))
        rejects(lambda: safe(r, "../escape")); rejects(lambda: safe(r, "nested/file"))
        immutable(r / "seal.json", {"fabricated": True}); rejects(lambda: immutable(r / "seal.json", {}))
        snap = {str(r / "seal.json"): record(r / "seal.json")}; check_unchanged(snap); check(True)
        (r / "seal.json").write_bytes(b"mutated"); rejects(lambda: check_unchanged(snap))
        import copy
        from unittest.mock import patch
        m = {"fingerprint": signature("fabricated-prepared"), "tokenizer_proof_sha256": signature("fabricated-tokenizer"),
             "incumbent_sha256": signature("fabricated-incumbent"), "rank_pack_manifest_sha256": RANK_PACK_SHA,
             "split_proof": {"data_hashes": {"fabricated.json": signature("fabricated-data")}}}
        b = {"prepared_sha256": signature("fabricated-prepared-bytes"), "prepared_fingerprint": m["fingerprint"],
             **{n: signature(n) for n in ("wrapper_sha256", "packager_sha256", "kernel_metadata_sha256", "declaration_sha256")}}
        identity = {"version": 1, "code_sha256": CHILD[1], "plan_sha256": PLAN[1], "model": child.MODEL,
            "revision": child.REVISION, "base_weights_sha256": child.WEIGHTS_SHA,
            "prepared_sha256": b["prepared_sha256"], "prepared_fingerprint": m["fingerprint"],
            "tokenizer_proof_sha256": m["tokenizer_proof_sha256"], "incumbent_sha256": m["incumbent_sha256"],
            "world_size": 2, "effective_queries": 64, "query_batch_attempts": 250, "schedule_max_updates": 250,
            "pairs_per_gpu_microbatch": 8, "accumulation": 32, "eval_pairs_per_gpu_batch": 64,
            "allowed_rrf_weights": list(child.GRID), "pins": child.PINS, "max_seconds": CHILD_SECONDS}
        def documents(accepted):
            hist = [{"epoch": e, "new_rrf_weight": w, "fused_r10": .7395, "ce_r10": .8, "ce_r1": .5, "coverage": .9}
                    for e in (0, 1) for w in child.GRID]
            if accepted: hist[1]["fused_r10"] = hist[5]["fused_r10"] = .75
            best = max(hist, key=lambda x: x["fused_r10"])
            selection = {"identity": identity, "history": hist, "best": best, "selected_epoch": best["epoch"],
                "new_rrf_weight": best["new_rrf_weight"], "accepted": accepted, "baseline_r10": .7395,
                "checkpoint_sha256": signature("opaque-remote-checkpoint"), "audit_used": False, "test_tuning": False,
                "selection_biased_dev": True, "attempted": 250, "applied": 249, "skipped": 1, "updates": 249,
                "schedule_max_updates": 250, "incumbent_sha256": m["incumbent_sha256"]}
            return {"selection.json": selection, "identity.json": identity, "completion.json": {"identity": identity, "accepted": accepted},
                "progress.json": {"phase": "done", "cursor": 250, "attempted": 250, "applied": 249, "skipped": 1, "consecutive_skips": 0},
                "budget_estimate.json": {"accepted": True}, "reset_receipt.json": {"benchmark_discarded": True, "identity_fingerprint": signature(identity)},
                "runtime_budget.json": {"identity_fingerprint": signature(identity)},
                BOOT: {"child_sha256": CHILD[1], "plan_sha256": PLAN[1], "prepared_sha256": b["prepared_sha256"],
                    "prepared_fingerprint": m["fingerprint"], **{n: b[n] for n in ("wrapper_sha256", "packager_sha256", "kernel_metadata_sha256", "declaration_sha256")},
                    "private_required": True, "gpu_count": 2, "process_returncode": 0, "accepted": accepted, "pins": child.PINS, "child_seconds": CHILD_SECONDS}}
        for accepted in (False, True):
            docs = documents(accepted); selected = selection_contract(docs, b, m, child)
            check(selected["accepted"] is accepted and selected["selected_epoch"] == 0)
            mutations = [lambda d: d["selection.json"].__setitem__("accepted", not accepted),
                lambda d: d["selection.json"].__setitem__("attempted", 249),
                lambda d: d["selection.json"].__setitem__("applied", True),
                lambda d: d["progress.json"].__setitem__("phase", "eval"),
                lambda d: d["progress.json"].__setitem__("cursor", 249),
                lambda d: d["selection.json"]["history"][0].__setitem__("fused_r10", .74),
                lambda d: d["selection.json"]["history"].reverse(),
                lambda d: d["selection.json"]["history"][1].__setitem__("fused_r10", float("nan")),
                lambda d: d["identity.json"].__setitem__("tokenizer_proof_sha256", "0" * 64),
                lambda d: d["identity.json"].__setitem__("max_seconds", 14099),
                lambda d: d[BOOT].__setitem__("process_returncode", 1)]
            for mutation in mutations:
                changed = copy.deepcopy(docs); mutation(changed)
                rejects(lambda: selection_contract(changed, b, m, child))
        # A complete negative collection is metadata-only; no weight or NPZ read.
        negative = r / "negative"; negative.mkdir(); docs = documents(False)
        def put(path, value): path.write_bytes((json.dumps(value, sort_keys=True) + "\n").encode())
        put(negative / "selection.json", docs["selection.json"])
        docs["completion.json"]["selection_sha256"] = sha(negative / "selection.json")
        put(negative / "completion.json", docs["completion.json"])
        docs[BOOT].update(selection_sha256=sha(negative / "selection.json"), completion_sha256=sha(negative / "completion.json"))
        for n, v in docs.items(): put(negative / n, v)
        a = {"collector_sha256": signature("approved-collector"), "launch_binding": {"sha256": signature("approved-binding")}, "collection": {}}
        b["kernel_version"] = 7
        proof = {"version": 1, "kind": "ce_bge", "remote_status": "COMPLETE", "kernel": KERNEL + "/7",
            "source_sha256": a["collector_sha256"], "launch_binding_sha256": a["launch_binding"]["sha256"],
            "child_source_sha256": CHILD[1], "plan_sha256": PLAN[1], "wrapper_sha256": b["wrapper_sha256"],
            "prepared_sha256": b["prepared_sha256"], "network_read_only": True,
            **{n: False for n in ("job_launched", "model_inference", "kaggle_score_claimed", "weights_downloaded", "accepted", "grid_eligible", "test_exports_collected")},
            "files": {n: record(negative / n) for n in META}, "selected_epoch": 0, "new_rrf_weight": 0.,
            "checkpoint_sha256": docs["selection.json"]["checkpoint_sha256"], "completion_sha256": sha(negative / "completion.json"),
            "selection_sha256": sha(negative / "selection.json"), "selected_scoring_config_fingerprint": None}
        put(negative / "collection_receipt.json", proof); a["collection"]["receipt_sha256"] = sha(negative / "collection_receipt.json")
        check(collected(negative, a, b, m, child)[2]["accepted"] is False)
        (negative / "test_scores.npz").write_bytes(b"not-a-score-file")
        rejects(lambda: collected(negative, a, b, m, child)); (negative / "test_scores.npz").unlink()
        changed = dict(proof); changed["kernel"] = KERNEL + "/latest"; put(negative / "collection_receipt.json", changed)
        a["collection"]["receipt_sha256"] = sha(negative / "collection_receipt.json")
        rejects(lambda: collected(negative, a, b, m, child))
        # Actual child numerical fusion on small fabricated exports. Only the
        # synthetic baseline/counts are patched; approved source bytes unchanged.
        exports_dir = r / "exports"; exports_dir.mkdir()
        selected = documents(True)["selection.json"]; selected["best"].update(fused_r10=1., ce_r10=1., ce_r1=1., coverage=1.)
        put(exports_dir / "selection.json", selected)
        tiny_pool = np.tile(np.arange(600, dtype=np.int32), (2, 1)); tiny_candidates = np.stack((np.arange(50), np.arange(550, 600))).astype(np.int32)
        logits = np.stack((np.arange(50, 0, -1), np.arange(50))).astype(np.float32)
        bundle = {"manifest": m, "prepared_sha256": b["prepared_sha256"], "incumbent": {
            "recipe_sha256": child.INCUMBENT_RECIPE_SHA, "dev_receipt_sha256": child.INCUMBENT_RECEIPT_SHA,
            "fixed_weights": {"dual": 2., "query_full": 0.}, "input_receipts": {"fabricated": True}},
            "order": {s: q for s in ("dev", "test")},
            "splits": {s: {"candidates": tiny_candidates, **({"labels": np.array([0, 599])} if s == "dev" else {})} for s in ("dev", "test")},
            "incumbents": {s: {"pool": tiny_pool, "scores": np.zeros_like(tiny_pool, dtype=np.float32)} for s in ("dev", "test")}}
        def write_exports(source_change=None, fused_change=None):
            cfg = expected_config(bundle, selected, sha(exports_dir / "selection.json"), child); records = {}
            for split in ("dev", "test"):
                fused = child.fused_scores(tiny_pool, bundle["incumbents"][split]["scores"], tiny_candidates, logits, 1.)
                for kind, name, pp, ss in (("source", split + "_scores.npz", tiny_candidates, logits.copy()),
                                           ("fused", "fused_" + split + "_scores.npz", tiny_pool, fused)):
                    config = cfg if kind == "source" else {**cfg, "kind": "ce_bge_fixed_rrf_fused"}
                    values = {"pool": pp.copy(), "scores": ss.copy(), "query_ids": q.copy(),
                        "model_sha256": np.array(selected["checkpoint_sha256"]), "checkpoint_sha256": np.array(selected["checkpoint_sha256"]),
                        "scoring_config_json": np.array(json.dumps(config, sort_keys=True)),
                        "data_hashes_json": np.array(json.dumps(m["split_proof"]["data_hashes"], sort_keys=True))}
                    change = source_change if kind == "source" else fused_change
                    if split == "test" and change is not None: change(values)
                    np.savez(exports_dir / name, **values); records[name] = record(exports_dir / name)
                put(exports_dir / (split + "_export.json"), {"source": records[split + "_scores.npz"],
                    "fused": records["fused_" + split + "_scores.npz"], "scoring_config": cfg, "test_labels_used": False})
            return {"selected_scoring_config_fingerprint": signature(cfg)}, {BOOT: {"exports": records, "checkpoint_sha256": selected["checkpoint_sha256"]}}
        with patch.object(child, "COUNTS", {"dev": 2, "test": 2}), patch.object(child, "BASELINE", .5):
            pp, dd = write_exports(); result, cfg = verify_exports(exports_dir, bundle, pp, dd, selected, child)
            check(set(result) == {"dev", "test"} and cfg["native_pair_template"] == child.NATIVE_PAIR_TEMPLATE)
            for change in (lambda v: v["pool"].__setitem__((0, 0), 599),
                           lambda v: v.__setitem__("pool", v["pool"].astype(np.float32)),
                           lambda v: v["query_ids"].__setitem__(0, "wrong"),
                           lambda v: v["scores"].__setitem__((0, 0), float("nan")),
                           lambda v: v.__setitem__("checkpoint_sha256", np.array("0" * 64)),
                           lambda v: v.__setitem__("scoring_config_json", np.array(json.dumps({**cfg, "native_pair_template": []}, sort_keys=True)))):
                pp, dd = write_exports(source_change=change)
                rejects(lambda: verify_exports(exports_dir, bundle, pp, dd, selected, child))
            pp, dd = write_exports(fused_change=lambda v: v["scores"].__setitem__((0, 599), .123))
            rejects(lambda: verify_exports(exports_dir, bundle, pp, dd, selected, child))
            pp, dd = write_exports(fused_change=lambda v: v.__setitem__("scoring_config_json", np.array(json.dumps(cfg, sort_keys=True))))
            rejects(lambda: verify_exports(exports_dir, bundle, pp, dd, selected, child))
            pp, dd = write_exports(); altered = copy.deepcopy(selected); altered["best"]["fused_r10"] = .999
            rejects(lambda: verify_exports(exports_dir, bundle, pp, dd, altered, child))
        # Real code bytes and synthetic PM binding: exercises the actual adapter.
        fake_root = r / "binding_root"; fake_root.mkdir()
        (fake_root / "child.py").write_bytes((ROOT / CHILD[0]).read_bytes())
        values = {"CHILD_SECONDS": CHILD_SECONDS, "APPROVED_CHILD_SHA": CHILD[1], "APPROVED_PLAN_SHA": PLAN[1],
            "PACKAGER_SHA": PACKAGER[1], "EXPECTED_PREPARED_SHA": b["prepared_sha256"],
            "EXPECTED_PREPARED_FINGERPRINT": m["fingerprint"], "KERNEL_METADATA_SHA": b["kernel_metadata_sha256"],
            "DECLARATION_SHA": b["declaration_sha256"], **{k: getattr(child, k) for k in ("MODEL", "REVISION", "WEIGHTS_SHA")},
            "ENCODED_CHILD": base64.b64encode(zlib.compress((ROOT / CHILD[0]).read_bytes())).decode(),
            "ENCODED_PLAN": base64.b64encode(zlib.compress((ROOT / PLAN[0]).read_bytes())).decode()}
        launch = {"version": 1, "kind": "ce_bge", "signed_by": "PM", "pm_config_approved": True, "kernel": KERNEL,
            "kernel_version": 7, "child_source_path": "child.py", "child_source_sha256": CHILD[1], "plan_sha256": PLAN[1],
            "wrapper_path": "wrapper.py", "packager_sha256": PACKAGER[1], "kernel_metadata_sha256": b["kernel_metadata_sha256"],
            "prepared_sha256": b["prepared_sha256"], "prepared_fingerprint": m["fingerprint"],
            "declaration_sha256": b["declaration_sha256"], "created_unix": 1795379000.}
        def stage_binding(changes=None):
            v = {**values, **(changes or {})}
            (fake_root / "wrapper.py").write_text("\n".join(k + "=" + repr(x) for k, x in v.items()), encoding="utf-8")
            launch["wrapper_sha256"] = sha(fake_root / "wrapper.py"); put(fake_root / "binding.json", launch)
            return sha(fake_root / "binding.json")
        with patch(__name__ + ".ROOT", fake_root):
            raw = stage_binding(); check(binding(fake_root / "binding.json", raw, {"packager_sha256": PACKAGER[1], "prepared": {"sha256": b["prepared_sha256"]}}, m, child)["kernel_version"] == 7)
            for mutation in ({"MODEL": "wrong-model"}, {"ENCODED_CHILD": base64.b64encode(zlib.compress(b"wrong-source")).decode()},
                             {"CHILD_SECONDS": CHILD_SECONDS - 1}, {"EXPECTED_PREPARED_FINGERPRINT": "0" * 64}):
                raw = stage_binding(mutation)
                rejects(lambda: binding(fake_root / "binding.json", raw, {"packager_sha256": PACKAGER[1], "prepared": {"sha256": b["prepared_sha256"]}}, m, child))
        approved = {"version": 1, "kind": "pm_bge_delivery_approval_v1", "pm_config_approved": True,
            "runner_sha256": sha(Path(__file__)), "collector_sha256": sha(ROOT / "collect_kaggle_bge_result.py"), "packager_sha256": PACKAGER[1],
            "launch_binding": {"path": str((fake_root / "binding.json").resolve()), "sha256": raw},
            "prepared": {"path": str(r.resolve()), "sha256": b["prepared_sha256"]},
            "collection": {"path": str(negative.resolve()), "receipt_sha256": sha(negative / "collection_receipt.json")}}
        put(r / "approval.json", approved)
        check(approval(r / "approval.json", sha(r / "approval.json"))["pm_config_approved"] is True)
        rejects(lambda: approval(r / "approval.json", "0" * 64))
        for key, value in (("collector_sha256", "0" * 64), ("runner_sha256", "0" * 64), ("pm_config_approved", False)):
            changed = {**approved, key: value}; put(r / "approval.json", changed)
            rejects(lambda: approval(r / "approval.json", sha(r / "approval.json")))
        portable = r / "opaque_prepared"; portable.mkdir()
        metadata = {"model": child.MODEL, "revision": child.REVISION, "files": {**child.ASSET_PINS,
            "model.safetensors": {"size": child.WEIGHTS_SIZE, "sha256": child.WEIGHTS_SHA}}}
        put(portable / "model_metadata.json", metadata)
        compatibility = {"version": 1, "kind": "fresh_bge_xlmr_packing_v1", "model": child.MODEL, "revision": child.REVISION,
            "model_metadata_sha256": sha(portable / "model_metadata.json"), "assets": child.ASSET_PINS,
            "packing": child.PACKING, "special_ids": child.SPECIAL, "native_pair_template": child.NATIVE_PAIR_TEMPLATE,
            "reuse_bert_arrays": False, "reuse_e5_arrays": False, "code_sha256": CHILD[1], "plan_sha256": PLAN[1], "pins": child.PINS}
        put(portable / "compatibility.json", compatibility); put(portable / "incumbent.json", {"fabricated": True})
        for n in child.PREPARED_FILES - {"model_metadata.json", "compatibility.json", "incumbent.json"}:
            (portable / n).write_bytes(b"opaque-numeric-fixture-not-a-real-dataset")
        body = {"version": 1, "kind": "ce_bge_prepared_v1", "code_sha256": CHILD[1], "plan_sha256": PLAN[1],
            "rank_pack_manifest_sha256": RANK_PACK_SHA, "packing": child.PACKING, "counts": child.COUNTS, "pins": child.PINS,
            "selector_sha256": child.signature(child.SELECTOR), "fresh_bge_arrays": True,
            "audit_used": False, "test_labels": False, "heldout_labels_used_for_negatives": False,
            "model_metadata_sha256": sha(portable / "model_metadata.json"), "tokenizer_proof_sha256": sha(portable / "compatibility.json"),
            "incumbent_sha256": sha(portable / "incumbent.json"), "files": {n: record(portable / n) for n in child.PREPARED_FILES}}
        put(portable / "prepared.json", {**body, "fingerprint": signature(body)})
        with patch.object(np, "load", side_effect=AssertionError):
            check(metadata_prepared(portable, sha(portable / "prepared.json"), child)["counts"] == child.COUNTS)
        (portable / "test.npz").write_bytes(b"mutated")
        rejects(lambda: metadata_prepared(portable, sha(portable / "prepared.json"), child))
        (portable / "test.npz").write_bytes(b"opaque-numeric-fixture-not-a-real-dataset")
        compatibility["native_pair_template"] = []; put(portable / "compatibility.json", compatibility)
        body["files"]["compatibility.json"] = record(portable / "compatibility.json"); body["tokenizer_proof_sha256"] = sha(portable / "compatibility.json")
        put(portable / "prepared.json", {**body, "fingerprint": signature(body)})
        rejects(lambda: metadata_prepared(portable, sha(portable / "prepared.json"), child))
        # Orchestration seam: a validated negative publishes JSON only and no
        # numeric-array/model path is reachable, even with unusable opaque NPZs.
        run_root = r / "negative_run_root"; run_root.mkdir(); prepared_stub = run_root / "prepared"; prepared_stub.mkdir()
        stub_manifest = {**m, "files": {}}; put(prepared_stub / "prepared.json", stub_manifest)
        for name in (CHILD[0], PLAN[0], PACKAGER[0], "collect_kaggle_bge_result.py", Path(__file__).name):
            (run_root / name).write_bytes((ROOT / name).read_bytes())
        (run_root / "wrapper.py").write_bytes(b"opaque-approved-wrapper")
        run_a = {**approved, "prepared": {"path": str(prepared_stub), "sha256": sha(prepared_stub / "prepared.json")},
            "collection": {"path": str(negative), "receipt_sha256": sha(negative / "collection_receipt.json")}}
        run_args = argparse.Namespace(approval=r / "approval.json", approval_sha=sha(r / "approval.json"), run_dir=run_root / "gpu_runs/result")
        negative_docs = documents(False)
        with patch(__name__ + ".ROOT", run_root), patch(__name__ + ".approval", return_value=run_a), \
             patch(__name__ + ".load_child", return_value=child), patch(__name__ + ".metadata_prepared", return_value=stub_manifest), \
             patch(__name__ + ".binding", return_value={**b, "wrapper_path": "wrapper.py"}), \
             patch(__name__ + ".collected", return_value=(proof, negative_docs, negative_docs["selection.json"])), \
             patch.object(np, "load", side_effect=AssertionError), patch.object(child, "load_prepared", side_effect=AssertionError):
            check(run(run_args)["candidate_ready"] == 0)
            check({p.name for p in run_args.run_dir.iterdir()} == {"attempt.json", "recipe.json", "pm_receipt.json"})
            rejects(lambda: run(run_args))
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    attributes = {n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
    check(not attributes.intersection({"train", "train_update", "from_pretrained", "search", "submit", "competition_submit", "download"}))
    check(not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "load"
        and isinstance(n.func.value, ast.Name) and n.func.value.id == "torch" for n in ast.walk(tree)))
    return {"self_test_checks": checks, "real_data": False, "model_loaded": False, "network": False}


def main(argv=None):
    class Parser(argparse.ArgumentParser):
        def error(self, message): raise Error(2)
    try:
        parser = Parser(); sub = parser.add_subparsers(dest="command", required=True, parser_class=Parser)
        sub.add_parser("self-test"); p = sub.add_parser("run")
        p.add_argument("--approval", type=Path, required=True); p.add_argument("--approval-sha", required=True); p.add_argument("--run-dir", type=Path, required=True)
        args = parser.parse_args(argv)
        result = self_test() if args.command == "self-test" else run(args)
        print(json.dumps(result, sort_keys=True), flush=True); return 0
    except Exception as error:
        code = getattr(error, "code", 1)
        if type(code) is not int or not 0 < code < 256: code = 1
        print(json.dumps({"error_code": code, "error_type": type(error).__name__, "stage": STAGE,
            "frames": [{"source": Path(f.filename).name, "line": f.lineno} for f in traceback.extract_tb(error.__traceback__)]}, sort_keys=True), flush=True)
        return code


if __name__ == "__main__": sys.exit(main())
