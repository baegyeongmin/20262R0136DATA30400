"""Fixed partial transport vs matched mean-max, FIT-TRAIN 2048/512 only.

No training, Torch, original DEV/TEST, global product assignment or tuning.
The entropy objective is over the FULL augmented coupling (including slack).
check-plan --plan J --plan-sha H          source/JSON only
run --input-dir P --prepared-sha H --preparer FILE --preparer-sha H
    --plan J --plan-sha H --run-dir NEW --max-seconds 1800
self-test                                fabricated tiny arrays only
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

PROCESS_START = time.monotonic()
os.environ.update(OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", NUMEXPR_NUM_THREADS="2")
sys.dont_write_bytecode = True
import numpy as np

CONFIG = {
    "version": 1, "seed": 42, "train": 2048, "heldout": 512, "pool_max": 450,
    "query_views": 5, "document_views": 3, "dim": 768,
    "dedup": "exact_valid_F16_rows_stable_first_then_F32_normalize",
    "score": "augmented_entropy_partial_transport_real_cosine_div_mass",
    "real_mass": 0.6, "epsilon": 0.05, "iterations": 100, "scaling_dtype": "float64",
    "dummy_dummy": "forbidden", "residual_limit": 1e-6,
    "control": "same_dedup_cosine_mean_review_best_span",
    "tie": "descending_score_then_original_pool_order", "missing_gold": "count_as_miss_never_filter",
    "profile_train_queries": 64, "forecast_factor": 1.5, "reserve_seconds": 120,
    "max_seconds": 1800, "rss_cap_bytes": 2147483648, "threads": 2,
    "holdout_min_net": 10, "train_min_net": 0,
    "original_dev_used": False, "test_used": False, "audit_used": False,
    "training": False, "configurations": 1,
}


class Error(Exception):
    def __init__(self, code=7): self.code = code


def need(v, code=7):
    if not v: raise Error(code)


def canonical(x): return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha(p):
    p = Path(p); need(p.is_file() and not any(x.is_symlink() for x in (p, *p.parents)), 3)
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(4 << 20), b""): h.update(b)
    return h.hexdigest()


def read(p):
    need(Path(p).stat().st_size <= 2 << 20, 3)
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def subset(x, y):
    need(type(x) is dict)
    for k, v in y.items(): need(k in x and type(x[k]) is type(v) and canonical(x[k]) == canonical(v))


def emit(**x):
    need(all(type(v) in (int, float) and math.isfinite(v) for v in x.values()), 6)
    print(json.dumps(x, sort_keys=True, allow_nan=False), flush=True)


class Clock:
    def __init__(self, cap=1800, start=None):
        need(type(cap) in (int, float) and math.isfinite(cap) and 0 < cap <= CONFIG["max_seconds"], 2)
        self.start = PROCESS_START if start is None else start
        self.cap = cap
    def remaining(self): return self.cap - (time.monotonic() - self.start)
    def check(self): need(self.remaining() > 0, 4)


def rss(production=True):
    if not production: return 0
    need(sys.platform.startswith("linux"), 9)
    with open("/proc/self/status", encoding="ascii") as f:
        value = next(int(s.split()[1]) * 1024 for s in f if s.startswith("VmRSS:"))
    need(value <= CONFIG["rss_cap_bytes"], 9)
    return value


def check_plan(p):
    subset(p, {"version": 1, "kind": "partial_ot_pilot_plan_v1", "signed_by": "PM",
        "source_sha256": sha(__file__), "protocol": CONFIG,
        "original_dev_used": False, "test_used": False, "audit_used": False})
    subset(p.get("resource"), {"cpu_cores": 2, "max_seconds": 1800, "rss_cap_bytes": 2147483648, "paid": False})
    for k in ("preparer_sha256", "prepared_sha256"):
        need(type(p.get(k)) is str and len(p[k]) == 64 and all(c in "0123456789abcdef" for c in p[k]), 3)


def load_preparer(path, expected):
    need(sha(path) == expected, 3)
    spec = importlib.util.spec_from_file_location("sealed_partial_ot_preparer", path)
    need(spec is not None and spec.loader is not None, 3)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    need(sha(path) == expected, 3)
    return module


def normalize_dedup(a, valid, clock=None):
    """Dedup raw F16 values before normalization; invalid slots never contribute."""
    need(a.dtype == np.float16 and a.ndim == 3 and valid.dtype == np.uint8 and valid.shape == a.shape[:2], 6)
    need(((valid == 0) | (valid == 1)).all() and (valid.sum(1) > 0).all(), 6)
    out = np.zeros(a.shape, np.float32); mask = valid.copy()
    for row in range(len(a)):
        if clock is not None and row % 256 == 0: clock.check(); rss()
        seen = []
        for v in range(a.shape[1]):
            if not mask[row, v]: continue
            raw = a[row, v]
            need(np.isfinite(raw).all(), 6)
            if any(np.array_equal(raw, prev) for prev in seen): mask[row, v] = 0; continue
            seen.append(raw.copy()); x = raw.astype(np.float32); norm = np.linalg.norm(x)
            need(np.isfinite(norm) and norm > 0, 6); out[row, v] = x / norm
    return out, mask


def transport(c):
    """Batch same-shape real cosine matrices -> scores, residuals, full plans.

    a=[1/m]*m+[.4], b=[1/n]*n+[.4], K=exp(C/.05) on real
    edges, 1 on dummy-real, 0 on dummy-dummy. Exactly 100 u/v scalings.
    Maximizes <P,S> - epsilon*sum(P*(log(P)-1)) over ALL allowed edges.
    Dummy capacities force exactly .6 real mass, without global assignment.
    """
    need(c.ndim == 3 and 1 <= c.shape[1] <= 5 and 1 <= c.shape[2] <= 3, 6)
    need(len(c) <= CONFIG["pool_max"] and np.isfinite(c).all() and (np.abs(c) <= 1).all(), 6)
    count, m, n = c.shape
    a = np.r_[np.full(m, 1 / m), 0.4]
    b = np.r_[np.full(n, 1 / n), 0.4]
    k = np.ones((count, m + 1, n + 1), np.float64)
    k[:, :m, :n] = np.exp(c.astype(np.float64) / CONFIG["epsilon"]); k[:, -1, -1] = 0
    v = np.ones((count, n + 1), np.float64)
    for _ in range(CONFIG["iterations"]):
        den = np.einsum("bij,bj->bi", k, v)
        need(np.isfinite(den).all() and (den > 0).all(), 6)
        u = a / den
        den = np.einsum("bij,bi->bj", k, u)
        need(np.isfinite(den).all() and (den > 0).all(), 6)
        v = b / den
    p = u[:, :, None] * k * v[:, None, :]
    real = p[:, :m, :n]
    residual = np.maximum(np.max(np.abs(p.sum(2) - a), axis=1), np.max(np.abs(p.sum(1) - b), axis=1))
    residual = np.maximum(residual, np.abs(real.sum((1, 2)) - CONFIG["real_mass"]))
    need(np.isfinite(p).all() and (residual <= CONFIG["residual_limit"]).all(), 8)
    need((p[:, -1, -1] == 0).all() and (real.sum(2) <= 1 / m + 1e-6).all() and (real.sum(1) <= 1 / n + 1e-6).all(), 8)
    score = (real * c).sum((1, 2)) / CONFIG["real_mass"]
    return score, residual, p


def score_row(query, qvalid, docs, dvalid, pool):
    ids = pool[pool >= 0]; need(len(ids) and len(np.unique(ids)) == len(ids), 6)
    q = query[qvalid.astype(bool)]
    dm = dvalid[ids].astype(bool); d = docs[ids]
    cos = np.clip(np.einsum("vd,kcd->kvc", q, d, optimize=False), -1, 1)
    control = np.where(dm[:, None, :], cos, -np.inf).max(2).mean(1, dtype=np.float64)
    scores = np.empty(len(ids), np.float64); max_residual = 0.0
    # Compact valid span columns without changing their stable order.
    for n in range(1, 4):
        rows = np.flatnonzero(dm.sum(1) == n)
        if not len(rows): continue
        compact = np.stack([cos[r][:, dm[r]] for r in rows])
        value, residual, _ = transport(compact)
        scores[rows] = value; max_residual = max(max_residual, float(residual.max()))
    need(np.isfinite(scores).all() and np.isfinite(control).all(), 6)
    return scores, control, max_residual


def hits(pool, scores, gold):
    # Stable score sort leaves original label-free pool order as exact tie-break.
    order = np.argsort(-scores, kind="stable")[:10]
    return int(np.any(pool[pool >= 0][order] == gold))


def metrics(mask, hp, hc, coverage):
    a, b = hp[mask], hc[mask]
    return {"count": int(mask.sum()), "partial_hits": int(a.sum()), "control_hits": int(b.sum()),
        "wins": int(((a == 1) & (b == 0)).sum()), "losses": int(((a == 0) & (b == 1)).sum()),
        "net": int(a.sum()) - int(b.sum()), "coverage": int(coverage[mask].sum())}


def run(args):
    clock = Clock(args.max_seconds); out = Path(args.run_dir); need(not out.exists(), 4)
    need(sha(args.plan) == args.plan_sha, 3); plan = read(args.plan); check_plan(plan)
    subset(plan, {"preparer_sha256": args.preparer_sha, "prepared_sha256": args.prepared_sha})
    prep = load_preparer(args.preparer, args.preparer_sha)
    a = prep.load_prepared(args.input_dir, args.prepared_sha, args.preparer_sha)
    out.mkdir(parents=True); clock.check(); rss()
    identity = {"source_sha256": sha(__file__), "preparer_sha256": args.preparer_sha,
        "prepared_sha256": args.prepared_sha, "plan_sha256": args.plan_sha,
        "prepared_fingerprint": a["manifest"]["fingerprint"], "protocol": CONFIG}
    docs, dv = normalize_dedup(a["catalog_vectors"], a["document_valid"], clock)
    query, qv = normalize_dedup(a["query_vectors"], a["query_valid"], clock)
    train = np.flatnonzero(a["split"] == 0); profile_n = CONFIG["profile_train_queries"]
    need(len(train) == CONFIG["train"] and len(a["split"]) == CONFIG["train"] + CONFIG["heldout"], 3)
    # No gold access/metrics in profile. Discard profile scores and rescore later.
    timings = []; residual_max = 0.0
    for row in train[:profile_n]:
        clock.check(); rss(); start = time.monotonic()
        _, _, r = score_row(query[row], qv[row], docs, dv, a["pool"][row])
        timings.append(time.monotonic() - start); residual_max = max(residual_max, r)
    remaining_rows = len(query)
    estimate = CONFIG["forecast_factor"] * max(float(np.mean(timings)), float(np.max(timings))) * remaining_rows + CONFIG["reserve_seconds"]
    prep.write_json(out / "profile.json", {"identity": identity, "queries": profile_n,
        "forecast_seconds": estimate, "remaining_seconds": clock.remaining(), "quality_seen": False,
        "residual_max": residual_max, "rss_bytes": rss()})
    need(estimate <= clock.remaining(), 4)
    emit(admitted=1, estimate_seconds=estimate, remaining_seconds=clock.remaining(), profile_queries=profile_n)
    # Admission precedes first quality computation. Loader used gold only for
    # range/group-isolation validation; both scorers remain label-independent.
    hp = np.empty(len(query), np.uint8); hc = np.empty_like(hp); coverage = np.empty_like(hp)
    for row in range(len(query)):
        clock.check(); rss()
        sp, sc, r = score_row(query[row], qv[row], docs, dv, a["pool"][row])
        residual_max = max(residual_max, r); pool = a["pool"][row]; gold = a["gold"][row]
        hp[row], hc[row] = hits(pool, sp, gold), hits(pool, sc, gold)
        coverage[row] = np.any(pool == gold)
        if (row + 1) % 64 == 0: emit(queries=row + 1, total=len(query), remaining_seconds=clock.remaining())
    tr = metrics(a["split"] == 0, hp, hc, coverage)
    he = metrics(a["split"] == 1, hp, hc, coverage)
    accepted = he["net"] >= CONFIG["holdout_min_net"] and tr["net"] >= CONFIG["train_min_net"]
    # Rehash sealed bytes/sources before any result can commit. No source paths stored.
    need(sha(__file__) == identity["source_sha256"] and sha(args.preparer) == args.preparer_sha and sha(args.plan) == args.plan_sha, 3)
    need(sha(Path(args.input_dir) / prep.MANIFEST) == args.prepared_sha, 3)
    for name, rec in a["manifest"]["files"].items(): need(prep.record(Path(args.input_dir) / name) == rec, 3)
    clock.check(); rss()
    result = {"kind": "partial_ot_pilot_result_v1", "version": 1, "identity": identity,
        "accepted": bool(accepted), "train": tr, "heldout": he, "residual_max": residual_max,
        "original_dev_used": False, "test_used": False, "audit_used": False, "incumbent_comparison": False}
    prep.write_json(out / "result.json", result)
    prep.write_json(out / "completion.json", {"kind": "partial_ot_pilot_completion_v1", "version": 1,
        "complete": True, "identity": identity, "files": {n: prep.record(out / n) for n in ("profile.json", "result.json")}})
    emit(complete=1, accepted=int(accepted), train_net=tr["net"], heldout_net=he["net"], heldout_count=he["count"])


def self_test():
    count = 0
    def ok(v):
        nonlocal count
        need(v, 10); count += 1
    def bad(fn, code=None):
        nonlocal count
        try: fn()
        except Error as e:
            need(code is None or e.code == code, 10); count += 1; return
        raise Error(10)
    c = np.zeros((2, 5, 3), np.float32)
    s, residual, p = transport(c)
    ok(np.all(s == 0)); ok(np.max(residual) <= 1e-6)
    ok(np.allclose(p[:, :5, :3].sum((1, 2)), .6, atol=1e-6)); ok((p[:, -1, -1] == 0).all())
    one, _, _ = transport(np.full((1, 1, 1), .25, np.float32)); ok(np.allclose(one, .25, atol=1e-6))
    c = np.random.default_rng(42).uniform(-.2, .2, (7, 5, 3)).astype(np.float32)
    score, _, p = transport(c)
    ok(np.allclose(score, (p[:, :5, :3] * c).sum((1, 2)) / .6))
    perm, _, _ = transport(c[:, ::-1, ::-1]); ok(np.allclose(score, perm, atol=1e-10))
    ok(np.array_equal(score, transport(c)[0]))
    # Independent scalar-loop reference for the full augmented coupling.
    cm = c[0].astype(np.float64); kernel = np.ones((6, 4)); kernel[:5, :3] = np.exp(cm / .05); kernel[-1, -1] = 0
    refv = np.ones(4); aa = np.r_[np.full(5, .2), .4]; bb = np.r_[np.full(3, 1/3), .4]
    for _ in range(100):
        refu = np.array([aa[i] / sum(kernel[i, j] * refv[j] for j in range(4)) for i in range(6)])
        refv = np.array([bb[j] / sum(kernel[i, j] * refu[i] for i in range(6)) for j in range(4)])
    refp = np.array([[refu[i] * kernel[i, j] * refv[j] for j in range(4)] for i in range(6)])
    ok(np.allclose(p[0], refp, atol=1e-13, rtol=1e-13))
    bad(lambda: transport(np.full((1, 2, 2), np.nan)), 6)
    bad(lambda: transport(np.full((1, 2, 2), 1.01)), 6)
    raw = np.array([[[1, 0], [1, 0], [0, 1], [np.nan, 0], [0, 0]]], np.float16)
    valid = np.array([[1, 1, 1, 0, 0]], np.uint8)
    q, qv = normalize_dedup(raw, valid)
    ok(qv.tolist() == [[1, 0, 1, 0, 0]]); ok(np.array_equal(q[0, 1], np.zeros(2)))
    bad(lambda: normalize_dedup(raw, np.ones((1, 5), np.uint8)), 6)
    bad(lambda: normalize_dedup(raw, np.zeros((1, 5), np.uint8)), 6)
    d = np.array([[[1, 0], [0, 1], [0, 0]], [[-1, 0], [0, -1], [0, 0]]], np.float16)
    dd, dm = normalize_dedup(d, np.array([[1, 1, 0], [1, 1, 0]], np.uint8))
    sp, sc, _ = score_row(q[0], qv[0], dd, dm, np.array([0, 1, -1], np.int32))
    ok(sc.tolist() == [1, 0]); ok(sp[0] > sp[1])
    ok(hits(np.array([4, 1, -1], np.int32), np.array([0., 0.]), 4) == 1)
    ok(hits(np.array([4, 1, -1], np.int32), np.array([0., 0.]), 2) == 0)
    # Gold does not appear in score_row API; arbitrary labels cannot change scores.
    ok(np.array_equal(sp, score_row(q[0], qv[0], dd, dm, np.array([0, 1, -1], np.int32))[0]))
    bad(lambda: score_row(q[0], qv[0], dd, dm, np.array([0, 0], np.int32)), 6)
    met = metrics(np.array([1, 1, 1], bool), np.array([1, 0, 0]), np.array([0, 1, 0]), np.array([1, 1, 0]))
    ok(met["net"] == 0 and met["wins"] == met["losses"] == 1 and met["count"] == 3)
    bad(lambda: Clock(1801), 2); bad(lambda: Clock(1, time.monotonic() - 2).check(), 4)
    # Portable prepared loader uses ONLY relocated numerics, not parent paths.
    prep_path = Path(__file__).with_name("prepare_partial_ot_pilot_v1.py")
    ph = sha(prep_path); prep = load_preparer(prep_path, ph)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "original"; root.mkdir()
        rng = np.random.default_rng(7)
        docraw = rng.normal(size=(12, 3, 2)).astype(np.float16)
        qraw = rng.normal(size=(4, 5, 2)).astype(np.float16)
        np.save(root / prep.MEMBERS[0], docraw, allow_pickle=False)
        np.save(root / prep.MEMBERS[1], qraw, allow_pickle=False)
        np.savez(root / prep.MEMBERS[2], document_valid=np.ones((12, 3), np.uint8), query_valid=np.ones((4, 5), np.uint8),
            pool=np.tile(np.arange(12, dtype=np.int32), (4, 1)), gold=np.arange(4, dtype=np.int32),
            split=np.array([0, 0, 1, 1], np.uint8), source_rows=np.arange(4, dtype=np.int32))
        manifest = {"kind": "partial_ot_prepared_v1", "version": 1, "preparer_sha256": ph,
            "policy_sha256": prep.POLICY_SHA, "original_dev_used": False, "test_used": False,
            "audit_used": False, "gold_injected": False, "missing_gold": "count_as_miss_never_filter",
            "catalog": 12, "queries": 4, "dim": 2, "pool_width": 12, "train": 2, "heldout": 2,
            "files": {n: prep.record(root / n) for n in prep.MEMBERS}}
        manifest["fingerprint"] = prep.signature(manifest); prep.write_json(root / prep.MANIFEST, manifest)
        mh = sha(root / prep.MANIFEST); moved = Path(td) / "relocated"; root.rename(moved)
        loaded = prep.load_prepared(moved, mh, ph, production=False)
        ok(not root.exists() and np.array_equal(loaded["catalog_vectors"], docraw))
        ok(np.array_equal(loaded["query_vectors"], qraw) and np.array_equal(loaded["split"], [0, 0, 1, 1]))
        # Close Windows read-only maps before temp cleanup.
        loaded["catalog_vectors"]._mmap.close(); loaded["query_vectors"]._mmap.close()
        (moved / "unknown").write_bytes(b"x")
        try: prep.load_prepared(moved, mh, ph, production=False)
        except prep.Error: count += 1
        else: raise Error(10)
        (moved / "unknown").unlink()
        with (moved / prep.MEMBERS[2]).open("ab") as f: f.write(b"tamper")
        try: prep.load_prepared(moved, mh, ph, production=False)
        except prep.Error: count += 1
        else: raise Error(10)
    emit(checks=count, self_test_passed=1, actual_data=0, gpu=0, network=0)


def main(argv=None):
    parser = argparse.ArgumentParser(); sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("self-test")
    for name in ("check-plan", "run"):
        p = sub.add_parser(name)
        p.add_argument("--plan", required=True); p.add_argument("--plan-sha", required=True)
        if name == "run":
            for key in ("input-dir", "prepared-sha", "preparer", "preparer-sha", "run-dir"): p.add_argument("--" + key, required=True)
            p.add_argument("--max-seconds", type=float, default=1800)
    args = parser.parse_args(argv)
    try:
        if args.command == "self-test": self_test()
        elif args.command == "check-plan":
            need(sha(args.plan) == args.plan_sha, 3); check_plan(read(args.plan)); emit(plan_valid=1)
        else: run(args)
    except Exception as e:
        emit(error=e.code if isinstance(e, Error) else getattr(e, "code", 6)); return 1
    return 0


if __name__ == "__main__": raise SystemExit(main())
