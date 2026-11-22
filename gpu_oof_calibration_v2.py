"""Operational v2 clone: same fixed OOF science, exact Large CE 12h lineage.

Constituents were selected on global dev. OOF here is NOT an unbiased estimate.
Source/synthetic preparation never authorizes actual data processing or fitting.
"""
from __future__ import annotations
import argparse, contextlib, csv, hashlib, importlib.metadata, json, math, os
from pathlib import Path
import shutil, sys, tempfile, traceback
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
PLAN_SHA = "b15d1158482773fcf0a34f594f60b44723a2457afec2c792d0ab3008958267ff"
ORIGINAL_SOURCE_SHA = "f102686eda32e6dd5482cae8f2e6cbf1c0b2979da050cfc7d8532736371f4bf2"
ORIGINAL_PLAN_SHA = "c8f3c74e750806f460c6ab06bb3df06699e1343b0cc01864437c53eda331f1f4"
OLD_LARGE_SOURCE_SHA = "1bf6deb0d066aff577608e83c6fdbab6da1bd823e3d940be74be6cc223b17a6e"
OLD_LARGE_PLAN_SHA = "8e4fb9157e1dfa483a6156e8504a3223520ddec70e882363dc9d35672f3a012a"
LARGE12_KERNEL = "pure30101/data304-bge-large12-rerank-20261123"
OP_LIMITS = {"model_cap_seconds": 43200, "child_max_seconds": 42600, "outer_max_seconds": 43200}
ORIGIN_SHA = "d5faef1b220d18a9113dd5a16913eaea9e88589a06dd0a5f3187307bce959695"
ORIGIN_FP = "81e41f892b6a9d40e3ca0a57e5976ea49aaa01677c97d8a33f7d91384d4b25d4"
CONT_FUSION_PLAN_SHA = "6025d27a912dd4c848b002a4950cdb708f948a2d07b1c8cf176f9395fa3e1780"
BIAS = "global_dev_selected_components;original_dev_repurposed_for_meta_training;NOT_UNBIASED"
DENSE = ("main", "query_full", "e5_large", "continue")
CE = ("base_ce", "large_ce")
FEATURES = ("original_fused_z", "main_cosine_z", "query_full_cosine_z", "e5_large_cosine_z", "continue_cosine_z",
            "base_ce_logit_z", "base_ce_rrf", "base_ce_present", "large_ce_logit_z", "large_ce_rrf", "large_ce_present")
KINDS = dict(zip((*DENSE, *CE), ("e5_dual_gradcache", "e5_query_full_gradcache", "e5_large_query_full_gradcache",
    "e5_dual_continue_gradcache", "ce_bge_fixed_rrf_addition", "ce_bge_large_incumbent100_rrf_addition")))
REFS = {"main": "pure30101/data304-private-e5-dual-20261123/3", "query_full": "pure30101/data304-query-full-20261123/2",
    "e5_large": "pure30101/data304-large-query-20261123/2", "continue": "pure30101/data304-dual-continue-20261123/3",
    "base_ce": "pure30101/data304-bge-rerank-20261123/2"}
NPZ_KEYS = {"pool", "scores", "query_ids", "model_sha256", "checkpoint_sha256", "scoring_config_json", "data_hashes_json"}
OFFICIAL = "2025320605_final.csv"
STAGE = 0


class Error(Exception):
    def __init__(self, code=7): self.code = code


def need(v, code=7):
    if not v: raise Error(code)


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(4 << 20), b""): h.update(b)
    return h.hexdigest()


def signature(v): return hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()
def read(p): return json.loads(Path(p).read_bytes())
def valid_sha(v): return type(v) is str and len(v) == 64 and all(c in "0123456789abcdef" for c in v)
def record(p): return {"path": str(Path(p).resolve()), "size": Path(p).stat().st_size, "sha256": sha(p)}


def array_sha(v):
    v = np.ascontiguousarray(v); h = hashlib.sha256()
    h.update(str(v.dtype).encode()); h.update(str(v.shape).encode()); h.update(v.tobytes()); return h.hexdigest()


def publish(path, value):
    path = Path(path); need(not path.exists(), 4); temp = path.with_suffix(path.suffix + ".tmp")
    try:
        with temp.open("xb") as f:
            f.write((json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()); f.flush(); os.fsync(f.fileno())
        try: os.link(temp, path)
        except FileExistsError: raise Error(4) from None
    finally:
        if temp.exists(): temp.unlink()


class Seal:
    def __init__(self): self.verified, self.deferred = {}, {}
    def check(self, rec, defer=False):
        need(set(rec) == {"path", "size", "sha256"} and type(rec["size"]) is int and rec["size"] >= 0 and valid_sha(rec["sha256"]))
        p = Path(rec["path"]); need(p.is_absolute() and p.is_file() and not p.is_symlink() and p.stat().st_size == rec["size"])
        if defer:
            self.deferred[str(p)] = (rec, p.stat().st_mtime_ns)
        else:
            need(sha(p) == rec["sha256"]); self.verified[str(p)] = rec; self.deferred.pop(str(p), None)
        return p
    def unchanged(self):
        for rec in self.verified.values(): need(record(rec["path"]) == rec)
        for path, (rec, stamp) in self.deferred.items(): need(Path(path).stat().st_size == rec["size"] and Path(path).stat().st_mtime_ns == stamp)


def plan():
    need(sha(ROOT / "GPU_OOF_CALIBRATION_V2_PLAN.json") == PLAN_SHA)
    p = read(ROOT / "GPU_OOF_CALIBRATION_V2_PLAN.json")
    need(tuple(p["features"]) == FEATURES and p["selection_bias"] == BIAS)
    op = p["operational_amendment"]
    need(op["scientific_choices_unchanged"] is True and op["original_scientific_plan_sha256"] == ORIGINAL_PLAN_SHA
        and op["original_calibrator_source_sha256"] == ORIGINAL_SOURCE_SHA and op["large_ce_kernel"] == LARGE12_KERNEL
        and op["operational_limits"] == OP_LIMITS)
    need(all(importlib.metadata.version(k) == v for k, v in p["environment"].items()))
    return p


def pool_check(pool, scores, ids, expected_ids, width, catalog):
    need(pool.shape == scores.shape == (len(expected_ids), width) and pool.dtype.kind in "iu" and scores.dtype == np.float32
        and np.array_equal(ids, expected_ids) and pool.min() >= -1 and pool.max() < catalog
        and np.isfinite(scores[pool >= 0]).all() and np.isneginf(scores[pool < 0]).all()
        and all(len(np.unique(r[r >= 0])) == int((r >= 0).sum()) and (r >= 0).sum() >= min(10, width) for r in pool))


def zscore(values, valid):
    need(values.shape == valid.shape and np.isfinite(values[valid]).all() and (valid.sum(1) > 0).all())
    count = valid.sum(1, keepdims=True); safe = np.where(valid, values, 0.).astype(np.float64)
    mean = safe.sum(1, keepdims=True) / count
    centered = np.where(valid, safe - mean, 0.); std = np.sqrt((centered * centered).sum(1, keepdims=True) / count)
    return np.divide(centered, std, out=np.zeros_like(centered), where=std > 0)


def source_rrf(scores, dtype=np.float32):
    need(scores.ndim == 2 and np.isfinite(scores).all())
    order = np.argsort(-scores, axis=1, kind="stable"); rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.broadcast_to(np.arange(scores.shape[1]), scores.shape), 1)
    return (1. / (31 + rank)).astype(dtype)


def features(parent, original, raw):
    need(set(raw) == {*DENSE, *CE} and parent.shape == original.shape)
    valid = parent >= 0; x = np.zeros((*parent.shape, 11), np.float64); x[:, :, 0] = zscore(original, valid)
    for j, name in enumerate(DENSE, 1): x[:, :, j] = zscore(raw[name], valid)
    for j, name in ((5, "base_ce"), (8, "large_ce")):
        if raw[name] is None: continue  # only validated dispositions can supply None
        candidates, scores = raw[name]; need(candidates.shape == scores.shape and len(scores) == len(parent))
        zz = zscore(scores, np.ones(scores.shape, bool)); rr = source_rrf(scores, np.float64)
        for i, row in enumerate(parent):
            lookup = {int(v): k for k, v in enumerate(row) if v >= 0}
            need(len(np.unique(candidates[i])) == candidates.shape[1] and all(int(v) in lookup for v in candidates[i]))
            cols = [lookup[int(v)] for v in candidates[i]]
            x[i, cols, j], x[i, cols, j + 1], x[i, cols, j + 2] = zz[i], rr[i], 1.
    need(np.isfinite(x).all() and not x[~valid].any()); return x


def folds(groups):
    groups = np.asarray(groups).astype(str); unique = np.unique(groups); need(len(unique) >= 5)
    shuffled = np.random.default_rng(42).permutation(unique)
    assignment = {value: i for i, part in enumerate(np.array_split(shuffled, 5)) for value in part}
    out = np.array([assignment[v] for v in groups], np.int8)
    need(set(out.tolist()) == set(range(5))); return out


def positive_columns(pool, gold):
    return np.array([int(np.flatnonzero(row == label)[0]) if (row == label).any() else -1 for row, label in zip(pool, gold)], np.int32)


def column_stats(x, valid, query_indices):
    rows = x[query_indices][valid[query_indices]]; need(len(rows) > 0)
    mean, scale = rows.mean(0), rows.std(0); scale = np.where(scale > 0, scale, 1.)
    return mean, scale


def objective(w, x, valid, positives, query_indices, mean, scale):
    use = np.asarray(query_indices)[positives[query_indices] >= 0]; need(len(use) > 0)
    loss = 0.; grad = np.zeros(11, np.float64)
    for start in range(0, len(use), 64):
        rows = use[start:start + 64]; z = (x[rows] - mean) / scale; z[~valid[rows]] = 0.
        logits = np.einsum("nkd,d->nk", z, w); logits[~valid[rows]] = -np.inf
        total = logsumexp(logits, axis=1); loss += np.sum(total - logits[np.arange(len(rows)), positives[rows]])
        residual = np.exp(logits - total[:, None]); residual[np.arange(len(rows)), positives[rows]] -= 1.
        grad += np.einsum("nkd,nk->d", z, residual)
    loss = loss / len(use) + .5 * .01 * np.dot(w, w); grad = grad / len(use) + .01 * w
    need(np.isfinite(loss) and np.isfinite(grad).all()); return float(loss), grad


def fit_estimator(x, valid, positives, query_indices):
    mean, scale = column_stats(x, valid, query_indices)
    result = minimize(objective, np.zeros(11, np.float64), args=(x, valid, positives, query_indices, mean, scale), jac=True,
        method="L-BFGS-B", options={"maxiter": 100, "gtol": 1e-8, "ftol": 1e-12, "maxls": 20, "maxcor": 10})
    need(result.status in (0, 1) and result.nit <= 100 and np.isfinite(result.x).all() and np.isfinite(result.fun))
    return result.x, mean, scale, {"selection_bias": BIAS, "iterations": int(result.nit), "status": int(result.status),
        "training_nll_plus_l2": float(result.fun), "training_queries": len(query_indices), "nll_queries": int((positives[query_indices] >= 0).sum())}


def predict(x, valid, weights, mean, scale):
    z = (x - mean) / scale; z[~valid] = 0.; scores = np.einsum("nkd,d->nk", z, weights)
    scores[~valid] = -np.inf; need(np.isfinite(scores[valid]).all()); return scores


def top10(pool, scores): return np.take_along_axis(pool, np.argsort(-scores, axis=1, kind="stable")[:, :10], 1)
def recall(top, gold): return float(np.any(top == gold[:, None], axis=1).mean())


def oof(x, pool, gold, groups):
    valid = pool >= 0; pos = positive_columns(pool, gold); fid = folds(groups); pred = np.full((len(pool), 10), -1, np.int32)
    ww, mm, ss, metrics = [], [], [], []
    for fold in range(5):
        train, held = np.flatnonzero(fid != fold), np.flatnonzero(fid == fold)
        need(not set(groups[train].astype(str)) & set(groups[held].astype(str)))
        w, mean, scale, info = fit_estimator(x, valid, pos, train)
        pred[held] = top10(pool[held], predict(x[held], valid[held], w, mean, scale))
        metrics.append({**info, "fold": fold, "held_queries": len(held), "held_r10": recall(pred[held], gold[held])})
        ww.append(w); mm.append(mean); ss.append(scale)
    need((pred >= 0).all())
    return {"fold_ids": fid, "oof_top10": pred, "fold_weights": np.stack(ww), "fold_mean": np.stack(mm), "fold_scale": np.stack(ss)}, metrics


def kernel_reference(doc):
    kernel = doc.get("kernel"); version = doc.get("kernel_version")
    if kernel is None: return None
    need(type(kernel) is str)
    if len(kernel.split("/")) == 2: need(type(version) is int and version > 0); kernel += "/" + str(version)
    parts = kernel.split("/"); need(len(parts) == 3 and all(parts[:2]) and parts[2].isdigit() and int(parts[2]) > 0)
    return kernel


def operational_binding(name, spec, verification, binding):
    """Only v2 job identity/cap and Base cancellation proof; no science changes."""
    if name == "large_ce":
        need(binding.get("signed_by") == "PM" and binding.get("pm_config_approved") is True
            and binding.get("kernel") == LARGE12_KERNEL and type(binding.get("kernel_version")) is int and binding["kernel_version"] > 0
            and verification["kernel"] == LARGE12_KERNEL + "/" + str(binding["kernel_version"])
            and verification.get("launch_binding_sha256") == spec["files"]["binding"]["sha256"]
            and binding.get("child_source_sha256") == verification["source_code_sha256"] != OLD_LARGE_SOURCE_SHA
            and binding.get("plan_sha256") == verification["plan_sha256"] != OLD_LARGE_PLAN_SHA
            and verification.get("scientific_protocol_unchanged") is True
            and verification.get("scientific_source_parent_sha256") == OLD_LARGE_SOURCE_SHA
            and verification.get("scientific_plan_parent_sha256") == OLD_LARGE_PLAN_SHA
            and verification.get("operational_limits") == OP_LIMITS)
    if name == "base_ce" and spec["disposition"] == "prequality_resource_rejected":
        need("cancellation_proof" in spec["files"])
        proof = read(spec["files"]["cancellation_proof"]["path"])
        need(proof.get("version") == 1 and proof.get("kind") == "pm_base_ce_cancel_noquality_v1" and proof.get("signed_by") == "PM"
            and proof.get("kernel") == REFS["base_ce"] and proof.get("cancel_verified") is True and proof.get("unstarted") is True
            and proof.get("no_quality_verified") is True and type(proof.get("quality_evaluations")) is int and proof["quality_evaluations"] == 0
            and proof.get("source_code_sha256") == verification["source_code_sha256"] and proof.get("plan_sha256") == verification["plan_sha256"])


def validate_producer(name, spec, manifest, seal):
    need(set(spec) == {"disposition", "verification", "files", "scoring_config"})
    disposition = spec["disposition"]; files = spec["files"]
    need(disposition in ("accepted", "completed_negative", "prequality_resource_rejected"))
    if name in DENSE: need(disposition == "accepted")
    v = read(seal.check(spec["verification"]))
    need(v["version"] == 1 and v["kind"] == "pm_verified_calibration_source_v1" and v["signed_by"] == "PM"
        and v["selection_bias"] == BIAS
        and v["producer"] == name and v["disposition"] == disposition and v["files"] == files
        and v["origin_prepared_sha256"] == ORIGIN_SHA and v["data_hashes"] == manifest["split_proof"]["data_hashes"]
        and v["producer_protocol_verified"] is True and v["source_closure_verified"] is True
        and all(v[k] is False for k in ("audit_used", "test_labels_used", "features_use_labels")))
    need({"binding", "source_code", "source_plan"}.issubset(files) and not any("audit" in k.lower() for k in files))
    for key, rec in files.items(): seal.check(rec, defer=key in ("test", "fused_test"))
    need(files["source_code"]["sha256"] == v["source_code_sha256"] and files["source_plan"]["sha256"] == v["plan_sha256"])
    bound = read(files["binding"]["path"]); ref = kernel_reference(bound)
    need(ref == v["kernel"])
    operational_binding(name, spec, v, bound)
    if disposition == "prequality_resource_rejected":
        need(name in CE and v["before_quality"] is True and v["quality_evaluations"] == 0 and v["completed"] is False
            and spec["scoring_config"] is None and "formal_rejection" in files
            and not {"dev", "test", "fused_dev", "fused_test", "selection", "completion"} & set(files))
        rejection = read(files["formal_rejection"]["path"])
        need(rejection["signed_by"] == "PM" and rejection["producer"] == name and rejection["before_quality"] is True
            and rejection["quality_evaluations"] == 0 and rejection["reason_kind"] in ("budget", "resource")
            and rejection["origin_prepared_sha256"] == ORIGIN_SHA
            and rejection["source_code_sha256"] == v["source_code_sha256"] and rejection["plan_sha256"] == v["plan_sha256"])
        return
    need(v["completed"] is True and v["before_quality"] is False and type(v["quality_evaluations"]) is int and v["quality_evaluations"] > 0
        and {"selection", "identity", "completion"}.issubset(files))
    need(ref == REFS[name] if name in REFS else ref is not None)
    selected, identity = read(files["selection"]["path"]), read(files["identity"]["path"])
    need(selected["identity"] == identity and selected["accepted"] is (disposition == "accepted")
        and selected["audit_used"] is False and valid_sha(selected["checkpoint_sha256"]) and selected["checkpoint_sha256"] == v["checkpoint_sha256"])
    completion = read(files["completion"]["path"])
    if name in CE:
        need(completion["identity"] == identity and completion["accepted"] is selected["accepted"]
            and completion["selection_sha256"] == files["selection"]["sha256"])
        history = selected["history"]
        need(len(history) == 8 and [(h["epoch"], h["new_rrf_weight"]) for h in history] == [(e, w) for e in (0, 1) for w in (0., 1., 2., 4.)]
            and all(type(h["fused_r10"]) in (int, float) and math.isfinite(h["fused_r10"]) and 0 <= h["fused_r10"] <= 1 for h in history)
            and all(h["fused_r10"] == .7395 for h in history if h["new_rrf_weight"] == 0)
            and selected["best"] == max(history, key=lambda h: h["fused_r10"])
            and type(selected["selected_epoch"]) is int and selected["selected_epoch"] == selected["best"]["epoch"]
            and selected["new_rrf_weight"] == selected["best"]["new_rrf_weight"]
            and selected["accepted"] is (selected["best"]["fused_r10"] > .7395)
            and all(type(selected[k]) is int for k in ("attempted", "applied", "skipped", "schedule_max_updates"))
            and selected["attempted"] == 250 and selected["applied"] >= 0 and selected["skipped"] >= 0
            and selected["applied"] + selected["skipped"] == 250 and selected["schedule_max_updates"] == 250)
    else: need(completion["remote_status"] == "COMPLETE" and completion["accepted"] is True and completion["kernel"] == ref)
    if disposition == "completed_negative":
        need(name in CE and spec["scoring_config"] is None and not {"dev", "test", "fused_dev", "fused_test"} & set(files)); return
    need({"dev", "test"}.issubset(files))
    if name in CE: need({"fused_dev", "fused_test"}.issubset(files))
    cfg = spec["scoring_config"]
    need(cfg["kind"] == KINDS[name] and cfg["code_sha256"] == v["source_code_sha256"] and cfg["plan_sha256"] == v["plan_sha256"]
        and cfg["model"] == v["model"] and cfg["selected_checkpoint_sha256"] == v["checkpoint_sha256"]
        and cfg["selected_epoch"] == selected["selected_epoch"] and cfg["selection_receipt_sha256"] == files["selection"]["sha256"])
    if name in DENSE: need(cfg["similarity"] == "cosine")
    if name == "base_ce": need(cfg["prepared_sha256"] == ORIGIN_SHA)
    if name == "large_ce": need(cfg["base_prepared_sha256"] == ORIGIN_SHA)


def load_score(spec, key, pool, ids, hashes, seal, fused=False):
    path = seal.check(spec["files"][key]); cfg = dict(spec["scoring_config"])
    if fused: cfg["kind"] = cfg["kind"].replace("_addition", "_fused")
    with np.load(path, allow_pickle=False) as z:
        need(set(z.files) == NPZ_KEYS and len(z.files) == 7)
        need(all(z[k].shape == () and z[k].dtype.kind in "US" for k in ("model_sha256", "checkpoint_sha256", "scoring_config_json", "data_hashes_json")))
        need(str(z["model_sha256"]) == str(z["checkpoint_sha256"]) == cfg["selected_checkpoint_sha256"]
            and str(z["scoring_config_json"]) == json.dumps(cfg, sort_keys=True)
            and json.loads(str(z["data_hashes_json"])) == hashes and np.array_equal(z["pool"], pool)
            and np.array_equal(z["query_ids"], ids) and z["pool"].dtype.kind in "iu")
        scores = z["scores"]
    need(scores.shape == pool.shape and scores.dtype == np.float32 and np.isfinite(scores[pool >= 0]).all() and np.isneginf(scores[pool < 0]).all())
    return scores


def origin_split(root, manifest, split, seal):
    def item(name): return {"path": str(root / name), **manifest["files"][name]}
    order_path = seal.check(item("order.npz"))
    with np.load(order_path, allow_pickle=False) as z: products, ids = z["products_ids"], z[split + "_ids"]
    n = 2000 if split == "dev" else 19858
    need(len(products) == len(np.unique(products)) == 50000 and len(ids) == len(np.unique(ids)) == n
        and signature(products.astype(str).tolist()) == manifest["split_proof"]["order_sha256"]["products"]
        and signature(ids.astype(str).tolist()) == manifest["split_proof"]["order_sha256"][split])
    with np.load(seal.check(item(split + ".npz")), allow_pickle=False) as z:
        need(np.array_equal(z["query_ids"], ids) and ("labels" in z.files) is (split == "dev")); candidates = z["candidates"]
        gold = z["labels"] if split == "dev" else None
    with np.load(seal.check(item("incumbent_" + split + ".npz")), allow_pickle=False) as z:
        need(set(z.files) == {"pool", "scores", "query_ids"}); pool, scores, qids = z["pool"], z["scores"], z["query_ids"]
    pool_check(pool, scores, qids, ids, 600, 50000)
    need(candidates.shape == (n, 50) and candidates.dtype.kind in "iu" and (candidates >= 0).all()
        and all(len(np.unique(r)) == 50 and set(r).issubset(set(p)) for r, p in zip(candidates, pool)))
    if split == "dev": need(gold.shape == (n,) and gold.dtype.kind in "iu" and gold.min() >= 0 and gold.max() < 50000
        and array_sha(gold) == manifest["split_proof"]["labels_sha256"]["dev"] and recall(top10(pool, scores), gold) == .7395)
    return {"pool": pool, "original": scores, "ids": ids, "products": products, "base_candidates": candidates, "gold": gold}


def raw_sources(approval, manifest, base, split, seal):
    raw, ce_fused = {}, {}
    for name, spec in approval["producers"].items():
        if spec["disposition"] != "accepted": raw[name] = None; continue
        if name in DENSE: p = base["pool"]
        elif name == "base_ce": p = base["base_candidates"]
        else: p = np.take_along_axis(base["pool"], np.argsort(-base["original"], axis=1, kind="stable")[:, :100], 1)
        need((p >= 0).all() if name in CE else True)
        scores = load_score(spec, split, p, base["ids"], manifest["split_proof"]["data_hashes"], seal)
        raw[name] = scores if name in DENSE else (p, scores)
        if name in CE and split == "dev":
            fused = load_score(spec, "fused_dev", base["pool"], base["ids"], manifest["split_proof"]["data_hashes"], seal, True)
            selection = read(spec["files"]["selection"]["path"]); weight = selection["new_rrf_weight"]
            need(weight in (1., 2., 4.)); recomputed = base["original"].copy(); rr = source_rrf(scores)
            for i, row in enumerate(base["pool"]):
                columns = {int(v): j for j, v in enumerate(row) if v >= 0}
                for value, term in zip(p[i], rr[i]): recomputed[i, columns[int(value)]] += weight * term
            metric = recall(top10(base["pool"], fused), base["gold"])
            need(np.array_equal(fused, recomputed) and metric == selection["best"]["fused_r10"])
            ce_fused[name] = metric
    return raw, ce_fused


def validate_csv(path, queries, products):
    valid = set(products.astype(str).tolist())
    with Path(path).open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f); need(next(reader) == ["query_id"] + [f"item_id_{i}" for i in range(1, 11)])
        count = 0
        for count, row in enumerate(reader, 1):
            need(count <= len(queries) and len(row) == 11 and row[0] == str(queries[count - 1])
                and len(set(row[1:])) == 10 and all(v in valid for v in row[1:]))
        need(count == len(queries))


def incumbent(approval, manifest, base, seal, ce_fused):
    spec = approval["continuation_incumbent"]; v = read(seal.check(spec["verification"]))
    need(v["kind"] == "pm_verified_oof_incumbent_v1" and v["signed_by"] == "PM" and v["producer_protocol_verified"] is True
        and v["selection_bias"] == BIAS and v["producer"] == "continue_fusion"
        and v["files"] == spec["files"] and v["origin_prepared_sha256"] == ORIGIN_SHA
        and v["data_hashes"] == manifest["split_proof"]["data_hashes"] and v["audit_used"] is False and v["test_tuning"] is False)
    for rec in spec["files"].values(): seal.check(rec)
    recipe, pm, receipt = (read(spec["files"][k]["path"]) for k in ("recipe", "pm_receipt", "dev_receipt"))
    body = dict(recipe); fp = body.pop("fingerprint")
    need(signature(body) == fp == pm["recipe_fingerprint"] == receipt["recipe_fingerprint"] and pm["recipe_sha256"] == spec["files"]["recipe"]["sha256"]
        and recipe["plan_sha256"] == receipt["plan_sha256"] == CONT_FUSION_PLAN_SHA and recipe["grid"] == [0., 1., 2., 4.]
        and receipt["trials"] == recipe["trials"] and receipt["best"] == recipe["best"] and receipt["accepted"] is recipe["accepted"]
        and recipe["audit_used"] is False and recipe["test_tuning"] is False and recipe["public_tuning"] is False
        and pm["new_grid_executed"] is True and pm["consumer_called"] is True and pm["continuation_eligible"] is True
        and pm["fusion_accepted"] is recipe["accepted"] and pm["test_exported"] is recipe["accepted"]
        and all(pm[k] is False for k in ("audit_used", "test_tuning", "public_tuning", "network_used", "submitted", "kaggle_measured")))
    with np.load(spec["files"]["dev"]["path"], allow_pickle=False) as z:
        need(set(z.files) == {"pool", "scores", "query_ids"} and np.array_equal(z["pool"], base["pool"]) and np.array_equal(z["query_ids"], base["ids"]))
        scores = z["scores"]
    pool_check(base["pool"], scores, base["ids"], base["ids"], 600, 50000)
    r10 = recall(top10(base["pool"], scores), base["gold"])
    need(r10 == recipe["dev_recall_at_10"] == pm["dev_recall_at_10"] == v["dev_r10"])
    return best_incumbent(r10, ce_fused)


def best_incumbent(continuation_r10, ce_fused):
    need(set(ce_fused).issubset(CE) and all(type(v) in (int, float) and math.isfinite(v) and 0 <= v <= 1 for v in (continuation_r10, *ce_fused.values())))
    trials = [{"name": "continue_fusion", "dev_r10": continuation_r10, "selection_bias": BIAS}]
    for name in CE:
        if name in ce_fused: trials.append({"name": name, "dev_r10": ce_fused[name], "selection_bias": BIAS})
    return max(trials, key=lambda x: x["dev_r10"]), trials


def run(args):
    global STAGE
    declaration = plan(); seal = Seal(); STAGE = 1
    out = args.output.resolve(); need(not out.exists() and out.is_relative_to(ROOT / "gpu_runs") and out != ROOT / "gpu_runs", 4)
    need(sha(args.approval) == args.approval_sha and valid_sha(args.approval_sha))
    a = read(args.approval)
    need(set(a) == {"version", "kind", "pm_config_approved", "code_sha256", "plan_sha256", "origin_manifest", "producers", "continuation_incumbent"}
        and a["version"] == 1 and a["kind"] == "pm_oof_calibration_approval_v1" and a["pm_config_approved"] is True
        and a["code_sha256"] == sha(Path(__file__)) and a["plan_sha256"] == PLAN_SHA and set(a["producers"]) == {*DENSE, *CE}
        and a["origin_manifest"]["sha256"] == ORIGIN_SHA)
    for p in (args.approval, Path(__file__), ROOT / "GPU_OOF_CALIBRATION_V2_PLAN.json"): seal.check(record(p))
    origin_path = seal.check(a["origin_manifest"]); root = origin_path.parent; m = read(origin_path)
    body = dict(m); fp = body.pop("fingerprint")
    need(signature(body) == fp == ORIGIN_FP and m["kind"] == "ce_bge_prepared_v1" and m["audit_used"] is False and m["test_labels"] is False
        and m["counts"] == {"products": 50000, "fit": 16000, "dev": 2000, "test": 19858})
    for name in ("test.npz", "incumbent_test.npz"): seal.check({"path": str(root / name), **m["files"][name]}, defer=True)
    for name, spec in a["producers"].items(): validate_producer(name, spec, m, seal)
    base = origin_split(root, m, "dev", seal); raw, ce_fused = raw_sources(a, m, base, "dev", seal)
    held, prior_trials = incumbent(a, m, base, seal, ce_fused)
    need(all(not Path(p).resolve().is_relative_to(out) and not out.is_relative_to(Path(p).resolve()) for p in seal.verified), 4)
    out.mkdir(parents=True); publish(out / "attempt.json", {"selection_bias": BIAS, "approval_sha256": args.approval_sha,
        "code_sha256": a["code_sha256"], "plan_sha256": PLAN_SHA, "meta_training": "original_DEV2000", "test_features_loaded": False})
    STAGE = 2; x = features(base["pool"], base["original"], raw)
    groups = base["products"][base["gold"]].astype(str)
    arrays, fold_metrics = oof(x, base["pool"], base["gold"], groups)
    r10 = recall(arrays["oof_top10"], base["gold"]); accepted = r10 > held["dev_r10"]
    missing = int((positive_columns(base["pool"], base["gold"]) < 0).sum())
    np.savez(out / "oof_private.npz", **arrays)
    metrics = {"selection_bias": BIAS, "original_dev_repurposed_for_meta_training": True, "oof_r10": r10,
        "oof_queries": len(x), "missing_gold_queries_counted_zero": missing, "folds": fold_metrics, "incumbent_candidates": prior_trials,
        "incumbent": held, "accepted": accepted, "estimator_refit": False, "test_features_loaded": False, "test_predictions": False}
    if accepted:
        STAGE = 3; w, mean, scale, info = fit_estimator(x, base["pool"] >= 0, positive_columns(base["pool"], base["gold"]), np.arange(len(x)))
        np.savez(out / "final_estimator_private.npz", weights=w, mean=mean, scale=scale)
        metrics.update(estimator_refit=True, final_training=info)
        del x, raw
        for rec, _ in list(seal.deferred.values()): seal.check(rec)
        test = origin_split(root, m, "test", seal); test_raw, _ = raw_sources(a, m, test, "test", seal)
        STAGE = 4
        with (out / "predictions.csv").open("x", encoding="utf-8", newline="") as f:
            writer = csv.writer(f); writer.writerow(["query_id"] + [f"item_id_{i}" for i in range(1, 11)])
            for start in range(0, len(test["pool"]), 64):
                sl = slice(start, start + 64)
                batch = {name: (None if v is None else (v[0][sl], v[1][sl]) if name in CE else v[sl]) for name, v in test_raw.items()}
                xx = features(test["pool"][sl], test["original"][sl], batch)
                top = top10(test["pool"][sl], predict(xx, test["pool"][sl] >= 0, w, mean, scale))
                need((top >= 0).all() and all(len(np.unique(r)) == 10 for r in top))
                for qi, row in zip(test["ids"][sl], top): writer.writerow([str(qi)] + [str(test["products"][int(v)]) for v in row])
            f.flush(); os.fsync(f.fileno())
        validate_csv(out / "predictions.csv", test["ids"], test["products"])
        shutil.copyfile(out / "predictions.csv", out / OFFICIAL)
        need(sha(out / OFFICIAL) == sha(out / "predictions.csv"))
        metrics.update(test_features_loaded=True, test_predictions=True, csv_sha256=sha(out / OFFICIAL), rows=len(test["ids"]), items_per_row=10)
    seal.unchanged(); publish(out / "metrics.json", metrics)
    receipt = {"selection_bias": BIAS, "original_dev_repurposed_for_meta_training": True, "accepted": accepted,
        "approval_sha256": args.approval_sha, "plan_sha256": PLAN_SHA, "code_sha256": a["code_sha256"], "origin_prepared_sha256": ORIGIN_SHA,
        "feature_names": FEATURES, "incumbent": held, "oof_r10": r10, "source_unchanged": True, "verified_files": seal.verified,
        "deferred_test_hashes_verified": not bool(seal.deferred), "audit_used": False, "test_labels_used": False, "public_tuning": False,
        "submitted": False, "metrics_sha256": sha(out / "metrics.json"), "files": {p.name: record(p) for p in out.iterdir() if p.is_file()}}
    publish(out / "pm_receipt.json", receipt)
    return {"selection_bias": BIAS, "accepted": int(accepted), "oof_r10": r10, "incumbent_r10": held["dev_r10"], "pm_receipt_sha256": sha(out / "pm_receipt.json")}


def self_test():
    plan(); checks = 0
    def check(v):
        nonlocal checks
        need(v); checks += 1
    def rejects(fn):
        try: fn()
        except Exception: check(True); return
        raise Error()
    rng = np.random.default_rng(7); pool = np.tile(np.arange(15, dtype=np.int32), (30, 1)); original = rng.normal(size=pool.shape).astype(np.float32)
    raw = {n: rng.normal(size=pool.shape).astype(np.float32) for n in DENSE}
    raw.update(base_ce=(pool[:, :5], rng.normal(size=(30, 5)).astype(np.float32)), large_ce=None)
    x = features(pool, original, raw); check(x.shape == (30, 15, 11) and (x[:, 5:, 5:8] == 0).all() and (x[:, :, 8:] == 0).all())
    check((features(pool, original, {**raw, "base_ce": None})[:, :, 5:] == 0).all())
    groups = np.array([f"fabricated_product_{i // 3}" for i in range(30)])
    fid = folds(groups); check(np.array_equal(fid, folds(groups)))
    check(all(not set(groups[fid == f]) & set(groups[fid != f]) for f in range(5)))
    valid = pool >= 0; train = np.arange(15); shifted = x.copy(); shifted[15:] += 100.
    mean, scale = column_stats(shifted, valid, train)
    check(np.array_equal(mean, column_stats(x, valid, train)[0]) and not np.allclose(mean, shifted.mean((0, 1))))
    gold = np.arange(30) % 15; pos = positive_columns(pool, gold)
    w = rng.normal(size=11) * .05; loss, grad = objective(w, x, valid, pos, train, mean, scale)
    numeric = np.empty(11)
    for k in range(11):
        delta = np.zeros(11); delta[k] = 1e-6
        numeric[k] = (objective(w + delta, x, valid, pos, train, mean, scale)[0] - objective(w - delta, x, valid, pos, train, mean, scale)[0]) / 2e-6
    check(np.max(np.abs(grad - numeric)) < 1e-6 and math.isfinite(loss))
    zero_x = np.zeros((2, 15, 11), np.float64); masks = np.ones((2, 15), bool); masks[0, 10:] = False
    vv, gg = objective(np.zeros(11), zero_x, masks, np.array([0, 1]), np.array([0, 1]), np.zeros(11), np.ones(11))
    check(abs(vv - (math.log(10) + math.log(15)) / 2) < 1e-12 and np.array_equal(gg, np.zeros(11)))
    vv, _ = objective(np.zeros(11), zero_x, masks, np.array([-1, 1]), np.array([0, 1]), np.zeros(11), np.ones(11))
    check(abs(vv - math.log(15)) < 1e-12)
    fitted, mm, ss, info = fit_estimator(x, valid, pos, train); check(np.isfinite(fitted).all() and info["iterations"] <= 100)
    missing_gold = gold.copy(); missing_gold[0] = 999
    check(positive_columns(pool, missing_gold)[0] == -1)
    need(recall(np.tile(np.arange(10), (30, 1)), missing_gold) <= 29 / 30); check(True)
    out, records = oof(x, pool, missing_gold, groups); check(len(records) == 5 and out["oof_top10"].shape == (30, 10) and not (out["oof_top10"][0] == 999).any())
    padded = pool.copy(); padded[:, 14] = -1; xx = features(padded, np.where(padded >= 0, original, -np.inf).astype(np.float32), {**raw, "base_ce": None})
    check((xx[:, 14] == 0).all())
    check(np.array_equal(top10(pool, np.zeros(pool.shape)), pool[:, :10]))
    check(array_sha(np.array([1, 2], np.int64)) != array_sha(np.array([1, 2], np.int32)))
    check(best_incumbent(.8, {"base_ce": .8, "large_ce": .8})[0]["name"] == "continue_fusion")
    check(best_incumbent(.7, {"base_ce": .8, "large_ce": .8})[0]["name"] == "base_ce")
    rejects(lambda: features(pool, original, {k: v for k, v in raw.items() if k != "main"}))
    with tempfile.TemporaryDirectory(prefix="oof_calibration_synthetic_") as tmp:
        p = Path(tmp) / "weights.npz"; np.savez(p, weights=fitted, mean=mm, scale=ss)
        with np.load(p, allow_pickle=False) as z: check(np.array_equal(predict(x, valid, fitted, mm, ss), predict(x, valid, z["weights"], z["mean"], z["scale"])))
        seal = Seal(); rec = record(p); seal.check(rec); seal.unchanged(); check(True)
        p.write_bytes(b"mutated"); rejects(seal.unchanged)
        def put(path, v): Path(path).write_bytes((json.dumps(v, sort_keys=True) + "\n").encode())
        source = Path(tmp) / "source.py"; source.write_bytes(b"# fabricated source only\n")
        source_plan = Path(tmp) / "producer_plan.json"; put(source_plan, {"fabricated": True})
        binding = Path(tmp) / "binding.json"; put(binding, {"kernel": REFS["main"]})
        identity = Path(tmp) / "identity.json"; ident = {"fabricated": True}; put(identity, ident)
        selection = Path(tmp) / "selection.json"; checkpoint = signature("fabricated-checkpoint")
        chosen = {"identity": ident, "accepted": True, "audit_used": False, "checkpoint_sha256": checkpoint, "selected_epoch": 1}
        put(selection, chosen)
        completion = Path(tmp) / "completion.json"; put(completion, {"remote_status": "COMPLETE", "accepted": True, "kernel": REFS["main"]})
        cfg = {"kind": KINDS["main"], "code_sha256": sha(source), "plan_sha256": sha(source_plan), "model": "fabricated_model",
            "selected_checkpoint_sha256": checkpoint, "selected_epoch": 1, "selection_receipt_sha256": sha(selection), "similarity": "cosine"}
        small_pool = pool[:2]; ids = np.array(["fabricated_q0", "fabricated_q1"]); data = {"fabricated_data.json": signature("data")}
        dev_file, test_file = Path(tmp) / "dev.npz", Path(tmp) / "test.npz"
        def score_npz(path, **changes):
            payload = {"pool": small_pool, "scores": original[:2], "query_ids": ids, "model_sha256": np.array(checkpoint),
                "checkpoint_sha256": np.array(checkpoint), "scoring_config_json": np.array(json.dumps(cfg, sort_keys=True)),
                "data_hashes_json": np.array(json.dumps(data, sort_keys=True))}
            payload.update(changes); np.savez(path, **payload)
        score_npz(dev_file); score_npz(test_file)
        files = {k: record(v) for k, v in {"binding": binding, "source_code": source, "source_plan": source_plan,
            "selection": selection, "identity": identity, "completion": completion, "dev": dev_file, "test": test_file}.items()}
        verification = {"version": 1, "kind": "pm_verified_calibration_source_v1", "signed_by": "PM", "producer": "main",
            "selection_bias": BIAS,
            "disposition": "accepted", "files": files, "origin_prepared_sha256": ORIGIN_SHA, "data_hashes": data,
            "producer_protocol_verified": True, "source_closure_verified": True, "audit_used": False, "test_labels_used": False,
            "features_use_labels": False, "source_code_sha256": sha(source), "plan_sha256": sha(source_plan),
            "kernel": REFS["main"], "completed": True, "before_quality": False, "quality_evaluations": 1,
            "checkpoint_sha256": checkpoint, "model": "fabricated_model"}
        verification_file = Path(tmp) / "verification.json"; put(verification_file, verification)
        spec = {"disposition": "accepted", "files": files, "scoring_config": cfg, "verification": record(verification_file)}
        manifest = {"split_proof": {"data_hashes": data}}
        validate_producer("main", spec, manifest, Seal()); check(True)
        check(np.array_equal(load_score(spec, "dev", small_pool, ids, data, Seal()), original[:2]))
        for mutation in ({"pool": small_pool[:, ::-1]}, {"query_ids": ids[::-1]}, {"data_hashes_json": np.array("{}")},
                         {"scoring_config_json": np.array(json.dumps({**cfg, "model": "wrong"}, sort_keys=True))},
                         {"scores": original[:2, :-1]}, {"checkpoint_sha256": np.array("0" * 64)}):
            score_npz(dev_file, **mutation); files["dev"] = record(dev_file)
            rejects(lambda: load_score(spec, "dev", small_pool, ids, data, Seal()))
        score_npz(dev_file); files["dev"] = record(dev_file); put(verification_file, verification); spec["verification"] = record(verification_file)
        source.write_bytes(b"changed source\n"); rejects(lambda: validate_producer("main", spec, manifest, Seal()))
        source.write_bytes(b"# fabricated source only\n")
        test_file.unlink(); rejects(lambda: validate_producer("main", spec, manifest, Seal())); score_npz(test_file)
        rejects(lambda: validate_producer("main", {**spec, "disposition": "completed_negative"}, manifest, Seal()))
        # Missing CE may be zero ONLY after an explicit PM prequality disposition.
        put(binding, {"kernel": None})
        formal = Path(tmp) / "formal_rejection.json"
        put(formal, {"signed_by": "PM", "producer": "base_ce", "before_quality": True, "quality_evaluations": 0,
            "reason_kind": "resource", "source_code_sha256": sha(source), "plan_sha256": sha(source_plan), "origin_prepared_sha256": ORIGIN_SHA})
        rejected_files = {"binding": record(binding), "source_code": record(source), "source_plan": record(source_plan), "formal_rejection": record(formal)}
        cancellation = Path(tmp) / "cancellation_proof.json"
        put(cancellation, {"version": 1, "kind": "pm_base_ce_cancel_noquality_v1", "signed_by": "PM", "kernel": REFS["base_ce"],
            "cancel_verified": True, "unstarted": True, "no_quality_verified": True, "quality_evaluations": 0,
            "source_code_sha256": sha(source), "plan_sha256": sha(source_plan)})
        rejected_files["cancellation_proof"] = record(cancellation)
        rv = {**verification, "producer": "base_ce", "disposition": "prequality_resource_rejected", "files": rejected_files,
            "kernel": None, "completed": False, "before_quality": True, "quality_evaluations": 0}
        put(verification_file, rv)
        rejected_spec = {"disposition": "prequality_resource_rejected", "files": rejected_files, "scoring_config": None, "verification": record(verification_file)}
        validate_producer("base_ce", rejected_spec, manifest, Seal()); check(True)
        rv["quality_evaluations"] = 1; put(verification_file, rv); rejected_spec["verification"] = record(verification_file)
        rejects(lambda: validate_producer("base_ce", rejected_spec, manifest, Seal()))
        rejects(lambda: validate_producer("base_ce", {**rejected_spec, "disposition": "missing"}, manifest, Seal()))
        # Complete negative producer is a different, explicit allowed disposition.
        put(binding, {"kernel": REFS["base_ce"]})
        history = [{"epoch": e, "new_rrf_weight": w, "fused_r10": .7395} for e in (0, 1) for w in (0., 1., 2., 4.)]
        negative = {"identity": ident, "accepted": False, "audit_used": False, "checkpoint_sha256": checkpoint,
            "history": history, "best": history[0], "selected_epoch": 0, "new_rrf_weight": 0.,
            "attempted": 250, "applied": 249, "skipped": 1, "schedule_max_updates": 250}
        put(selection, negative); put(completion, {"identity": ident, "accepted": False, "selection_sha256": sha(selection)})
        nf = {k: record(v) for k, v in {"binding": binding, "source_code": source, "source_plan": source_plan,
            "selection": selection, "identity": identity, "completion": completion}.items()}
        nv = {**verification, "producer": "base_ce", "disposition": "completed_negative", "files": nf,
            "kernel": REFS["base_ce"], "completed": True, "before_quality": False, "quality_evaluations": 2}
        put(verification_file, nv)
        ns = {"disposition": "completed_negative", "files": nf, "scoring_config": None, "verification": record(verification_file)}
        validate_producer("base_ce", ns, manifest, Seal()); check(True)
        negative["selected_epoch"] = 1; put(selection, negative); nf["selection"] = record(selection)
        put(completion, {"identity": ident, "accepted": False, "selection_sha256": sha(selection)}); nf["completion"] = record(completion)
        put(verification_file, nv); ns["verification"] = record(verification_file)
        rejects(lambda: validate_producer("base_ce", ns, manifest, Seal()))
        # Numeric CONT incumbent adapter, including exact recipe/PM/dev receipt.
        cont_pool = np.tile(np.arange(600, dtype=np.int32), (2, 1)); cont_scores = np.zeros((2, 600), np.float32)
        cont_gold = np.array([0, 599]); cont_ids = ids
        cont_dev = Path(tmp) / "continue_fused_dev.npz"
        np.savez(cont_dev, pool=cont_pool, scores=cont_scores, query_ids=cont_ids)
        trials = [{"continuation": w, "dev_recall_at_10": .5} for w in (0., 1., 2., 4.)]
        recipe = {"plan_sha256": CONT_FUSION_PLAN_SHA, "grid": [0., 1., 2., 4.], "trials": trials, "best": trials[0],
            "dev_recall_at_10": .5, "accepted": False, "audit_used": False, "test_tuning": False, "public_tuning": False}
        recipe["fingerprint"] = signature(recipe)
        cont_recipe = Path(tmp) / "cont_recipe.json"; put(cont_recipe, recipe)
        cont_receipt = Path(tmp) / "cont_dev_receipt.json"
        put(cont_receipt, {"plan_sha256": CONT_FUSION_PLAN_SHA, "recipe_fingerprint": recipe["fingerprint"],
            "trials": trials, "best": trials[0], "accepted": False})
        cont_pm = Path(tmp) / "cont_pm.json"
        put(cont_pm, {"recipe_sha256": sha(cont_recipe), "recipe_fingerprint": recipe["fingerprint"], "new_grid_executed": True,
            "consumer_called": True, "continuation_eligible": True, "fusion_accepted": False, "test_exported": False, "dev_recall_at_10": .5,
            **{k: False for k in ("audit_used", "test_tuning", "public_tuning", "network_used", "submitted", "kaggle_measured")}})
        cf = {k: record(v) for k, v in {"recipe": cont_recipe, "pm_receipt": cont_pm, "dev_receipt": cont_receipt, "dev": cont_dev}.items()}
        cv = {"kind": "pm_verified_oof_incumbent_v1", "signed_by": "PM", "producer_protocol_verified": True,
            "selection_bias": BIAS, "producer": "continue_fusion", "files": cf, "origin_prepared_sha256": ORIGIN_SHA,
            "data_hashes": data, "audit_used": False, "test_tuning": False, "dev_r10": .5}
        cont_verify = Path(tmp) / "cont_verification.json"; put(cont_verify, cv)
        ca = {"continuation_incumbent": {"verification": record(cont_verify), "files": cf}}
        cb = {"pool": cont_pool, "ids": cont_ids, "gold": cont_gold}
        check(incumbent(ca, manifest, cb, Seal(), {})[0]["dev_r10"] == .5)
        cv["data_hashes"] = {}; put(cont_verify, cv); ca["continuation_incumbent"]["verification"] = record(cont_verify)
        rejects(lambda: incumbent(ca, manifest, cb, Seal(), {}))
        cv["data_hashes"] = data
        cont_scores[1, 599] = 1.; np.savez(cont_dev, pool=cont_pool, scores=cont_scores, query_ids=cont_ids)
        cf["dev"] = record(cont_dev); put(cont_verify, cv); ca["continuation_incumbent"]["verification"] = record(cont_verify)
        rejects(lambda: incumbent(ca, manifest, cb, Seal(), {}))
        # Test the ACTUAL run() strict gate with validated-input/OOF seams. No
        # provided arrays, real folds, model, or input verification is bypassed in
        # production; mocks only isolate whether test/refit paths are entered.
        from unittest.mock import patch
        synthetic_root = Path(tmp) / "pipeline"; synthetic_root.mkdir()
        shutil.copyfile(ROOT / "GPU_OOF_CALIBRATION_V2_PLAN.json", synthetic_root / "GPU_OOF_CALIBRATION_V2_PLAN.json")
        fake_origin = synthetic_root / "origin"; fake_origin.mkdir()
        for name in ("test.npz", "incumbent_test.npz"): (fake_origin / name).write_bytes(b"opaque-test-unread-unless-gate")
        origin_body = {"kind": "ce_bge_prepared_v1", "audit_used": False, "test_labels": False,
            "counts": {"products": 50000, "fit": 16000, "dev": 2000, "test": 19858},
            "files": {name: {"size": (fake_origin / name).stat().st_size, "sha256": sha(fake_origin / name)} for name in ("test.npz", "incumbent_test.npz")}}
        origin_fp = signature(origin_body); put(fake_origin / "prepared.json", {**origin_body, "fingerprint": origin_fp})
        fake_origin_sha = sha(fake_origin / "prepared.json")
        approval = {"version": 1, "kind": "pm_oof_calibration_approval_v1", "pm_config_approved": True,
            "code_sha256": sha(Path(__file__)), "plan_sha256": PLAN_SHA, "origin_manifest": record(fake_origin / "prepared.json"),
            "producers": {n: {} for n in (*DENSE, *CE)}, "continuation_incumbent": {}}
        approval_path = synthetic_root / "approval.json"; put(approval_path, approval)
        products = np.array([f"fabricated_catalog_{i}" for i in range(1000)])
        base = {"pool": pool, "original": original, "ids": np.array([f"fabricated_query_{i}" for i in range(30)]),
                "products": products, "gold": gold, "base_candidates": pool[:, :5]}
        fake_oof = {"oof_top10": pool[:, :10].copy(), "fold_ids": fid}
        value = recall(fake_oof["oof_top10"], gold)
        for i, baseline in enumerate((value, min(1., value + .1), max(0., value - .1))):
            calls = {"refit": 0, "test": 0}
            def split_loader(root, manifest, split, seal):
                if split == "test": calls["test"] += 1; return {**base, "gold": None}
                return base
            def final_fit(*args):
                calls["refit"] += 1
                return np.zeros(11), np.zeros(11), np.ones(11), {"selection_bias": BIAS, "synthetic": True}
            held = {"name": "continue_fusion", "dev_r10": baseline, "selection_bias": BIAS}
            args = argparse.Namespace(approval=approval_path, approval_sha=sha(approval_path), output=synthetic_root / f"gpu_runs/case{i}")
            with patch(__name__ + ".ROOT", synthetic_root), patch(__name__ + ".ORIGIN_SHA", fake_origin_sha), patch(__name__ + ".ORIGIN_FP", origin_fp), \
                 patch(__name__ + ".validate_producer"), patch(__name__ + ".origin_split", side_effect=split_loader), \
                 patch(__name__ + ".raw_sources", return_value=(raw, {})), patch(__name__ + ".incumbent", return_value=(held, [held])), \
                 patch(__name__ + ".oof", return_value=(fake_oof, [])), patch(__name__ + ".fit_estimator", side_effect=final_fit):
                result = run(args); accepted = value > baseline
                check(bool(result["accepted"]) is accepted and calls == {"refit": int(accepted), "test": int(accepted)})
                metrics = read(args.output / "metrics.json")
                check(metrics["test_predictions"] is accepted and (args.output / OFFICIAL).exists() is accepted)
                if not accepted: check(not (args.output / "final_estimator_private.npz").exists())
                rejects(lambda: run(args))
        accepted_csv = synthetic_root / "gpu_runs/case2" / OFFICIAL
        validate_csv(accepted_csv, base["ids"], products); check(True)
        rejects(lambda: validate_csv(accepted_csv, base["ids"][::-1], products))
        with accepted_csv.open(encoding="utf-8", newline="") as f: rows = list(csv.reader(f))
        rows[1][2] = rows[1][1]
        with accepted_csv.open("w", encoding="utf-8", newline="") as f: csv.writer(f).writerows(rows)
        rejects(lambda: validate_csv(accepted_csv, base["ids"], products))
    import ast, inspect
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    imports = [a.name for node in ast.walk(tree) if isinstance(node, ast.Import) for a in node.names]
    imports += [node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module]
    check(not any(n.startswith(("torch", "transformers", "kaggle", "requests", "gpu_", "huggingface")) for n in imports))
    check(not {"gold", "labels", "query_ids", "product_ids"} & set(inspect.signature(features).parameters))
    # Source-only equivalence proof against immutable f102/C8; no old module import.
    old_path = ROOT / "gpu_oof_calibration.py"; old_plan = ROOT / "GPU_OOF_CALIBRATION_PLAN.json"
    need(sha(old_path) == ORIGINAL_SOURCE_SHA and sha(old_plan) == ORIGINAL_PLAN_SHA)
    old_text, new_text = old_path.read_text(encoding="utf-8"), Path(__file__).read_text(encoding="utf-8")
    old_nodes = {n.name: n for n in ast.parse(old_text).body if isinstance(n, ast.FunctionDef)}
    new_nodes = {n.name: n for n in ast.parse(new_text).body if isinstance(n, ast.FunctionDef)}
    equal_names = sorted(set(old_nodes) - {"plan", "validate_producer", "run", "self_test"})
    check(all(ast.get_source_segment(old_text, old_nodes[n]) == ast.get_source_segment(new_text, new_nodes[n]) for n in equal_names))
    check(ast.get_source_segment(old_text, old_nodes["run"]).replace("GPU_OOF_CALIBRATION_PLAN.json", "GPU_OOF_CALIBRATION_V2_PLAN.json")
          == ast.get_source_segment(new_text, new_nodes["run"]))
    check(ast.get_source_segment(old_text, old_nodes["validate_producer"])
          == ast.get_source_segment(new_text, new_nodes["validate_producer"]).replace("    operational_binding(name, spec, v, bound)\n", ""))
    old_science = read(old_plan); new_science = read(ROOT / "GPU_OOF_CALIBRATION_V2_PLAN.json"); new_science.pop("operational_amendment")
    check(old_science == new_science)
    with tempfile.TemporaryDirectory(prefix="oof_v2_binding_synthetic_") as temporary:
        r = Path(temporary); binding_path = r / "launch.json"
        b = {"signed_by": "PM", "pm_config_approved": True, "kernel": LARGE12_KERNEL, "kernel_version": 7,
             "child_source_sha256": "a" * 64, "plan_sha256": "b" * 64}
        put(binding_path, b)
        spec = {"disposition": "accepted", "files": {"binding": record(binding_path)}}
        v = {"kernel": LARGE12_KERNEL + "/7", "source_code_sha256": "a" * 64, "plan_sha256": "b" * 64,
            "launch_binding_sha256": spec["files"]["binding"]["sha256"], "scientific_protocol_unchanged": True,
            "scientific_source_parent_sha256": OLD_LARGE_SOURCE_SHA, "scientific_plan_parent_sha256": OLD_LARGE_PLAN_SHA,
            "operational_limits": dict(OP_LIMITS)}
        operational_binding("large_ce", spec, v, b); check(True)
        for change in ({"kernel": "pure30101/data304-bge-large-rerank-20261123"}, {"kernel_version": 0}, {"kernel_version": "latest"},
                       {"kernel_version": True}, {"kernel_version": 8}, {"signed_by": "agent"}, {"pm_config_approved": False},
                       {"child_source_sha256": OLD_LARGE_SOURCE_SHA}, {"plan_sha256": OLD_LARGE_PLAN_SHA}):
            rejects(lambda: operational_binding("large_ce", spec, v, {**b, **change}))
        for change in ({"launch_binding_sha256": "0" * 64}, {"source_code_sha256": "0" * 64}, {"plan_sha256": "0" * 64},
                       {"scientific_protocol_unchanged": False}, {"scientific_source_parent_sha256": "0" * 64},
                       {"scientific_plan_parent_sha256": "0" * 64}, {"operational_limits": {**OP_LIMITS, "outer_max_seconds": 25200}}):
            rejects(lambda: operational_binding("large_ce", spec, {**v, **change}, b))
        # Consistently re-signed aliases of the old7h source/plan are also rejected.
        rejects(lambda: operational_binding("large_ce", spec, {**v, "source_code_sha256": OLD_LARGE_SOURCE_SHA}, {**b, "child_source_sha256": OLD_LARGE_SOURCE_SHA}))
        rejects(lambda: operational_binding("large_ce", spec, {**v, "plan_sha256": OLD_LARGE_PLAN_SHA}, {**b, "plan_sha256": OLD_LARGE_PLAN_SHA}))
        proof_path = r / "cancel.json"
        cancel = {"version": 1, "kind": "pm_base_ce_cancel_noquality_v1", "signed_by": "PM", "kernel": REFS["base_ce"],
            "cancel_verified": True, "unstarted": True, "no_quality_verified": True, "quality_evaluations": 0,
            "source_code_sha256": "a" * 64, "plan_sha256": "b" * 64}
        put(proof_path, cancel); bs = {"disposition": "prequality_resource_rejected", "files": {"cancellation_proof": record(proof_path)}}
        operational_binding("base_ce", bs, v, {}); check(True)
        rejects(lambda: operational_binding("base_ce", {"disposition": "prequality_resource_rejected", "files": {}}, v, {}))
        for change in ({"cancel_verified": False}, {"unstarted": False}, {"no_quality_verified": False}, {"quality_evaluations": 1},
                       {"quality_evaluations": False}, {"kernel": REFS["base_ce"].rsplit("/", 1)[0] + "/1"}, {"source_code_sha256": "0" * 64}):
            put(proof_path, {**cancel, **change}); rejects(lambda: operational_binding("base_ce", bs, v, {}))
    return {"selection_bias": BIAS, "checks": checks, "unchanged_function_bodies": len(equal_names),
        "scientific_plan_keys_identical": True, "provided_data_read": False, "real_oof_run": False, "network": False}


def main(argv=None):
    class Parser(argparse.ArgumentParser):
        def error(self, message): raise Error(2)
    try:
        p = Parser(); sub = p.add_subparsers(dest="command", required=True, parser_class=Parser); sub.add_parser("self-test")
        r = sub.add_parser("run"); r.add_argument("--approval", type=Path, required=True); r.add_argument("--approval-sha", required=True); r.add_argument("--output", type=Path, required=True)
        args = p.parse_args(argv)
        with threadpool_limits(limits=1): result = self_test() if args.command == "self-test" else run(args)
        print(json.dumps(result, sort_keys=True), flush=True); return 0
    except Exception as error:
        code = getattr(error, "code", 1)
        if type(code) is not int or not 0 < code < 256: code = 1
        print(json.dumps({"selection_bias": BIAS, "error_code": code, "error_type": type(error).__name__, "stage": STAGE,
            "frames": [{"source": Path(f.filename).name, "line": f.lineno} for f in traceback.extract_tb(error.__traceback__)]}), flush=True); return code


if __name__ == "__main__": sys.exit(main())
