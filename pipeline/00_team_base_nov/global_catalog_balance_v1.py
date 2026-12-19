"""Fixed sparse-edge global column-mass balancing. NumPy and stdlib only.

    python -B global_catalog_balance_v1.py self-test

No input-file loader, fitting, gold, text, IDs, ranking writer, CSV or API.
balance(pool_i32, scores_f32, catalog_size=50000, check=None, clock=None,
        profile_hook=None, resource_hook=None) returns (scores_f64, diagnostics).
clock() must report elapsed WHOLE caller phase, including source/input/replay.
check() is an optional caller proof/hold guard; it may raise to stop immediately.
profile_hook(dict) receives the measured numeric admission proof before update1.
resource_hook(), if supplied, returns rss_bytes and disk_free_bytes integers.
The default clock starts before this module's NumPy import. Actual callers must
pass their earlier phase clock if parent preparation preceded module import.

Returned valid scores remove a per-row constant before adding log(v). This is
the same ranking as z+log(v), and avoids a huge arbitrary row offset swallowing
the correction in float64. Pads remain -inf. Caller owns catalog-index ties.
The exact unchanged float32 control is parent_control(), not a fitted lambda.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

PROCESS_START = time.monotonic()
for _thread_key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_thread_key] = "2"

import numpy as np

sys.dont_write_bytecode = True
PREDECLARATION_SHA = "0f75bca8447985de78dc6d4e489a10fff5fc470b16e9a62dbb1ff73b161fc7e8"
CONFIG = {
    "kind": "global_catalog_balance_v1",
    "catalog_size": 50000,
    "native_pool_width": 600,
    "input_scores": "Exact existing float32 full12 sum in its original order; no expert weights or constituent predictions changed",
    "score_scale": "One pooled within-row population standard deviation over all valid edges: sqrt(sum((s-row_mean)^2)/valid_edge_count); preserve relative score margins between queries",
    "scale_floor": 0.000001,
    "entropy_tau": 1.0,
    "column_kl_lambda": 1.0,
    "column_target": "N_queries / 50000 for every catalog item; soft KL mass prior only",
    "objective": "min_P -sum(P*z) + sum(P*(log(P)-1)) + sum_d(m_d*log(m_d/c)-m_d+c), subject to each row summing to1 and P existing only on its original native600 candidate edges; m=column sums",
    "kernel": "K=exp(z-row_max(z)) on valid edges, zero outside; float64 throughout numerical balancing",
    "initial_column_scaling": 1.0,
    "iterations": 100,
    "iteration_rule": "u_i=1/sum_j(K_ij*v_dij); b_d=sum_i(K_id*u_i); v_d=sqrt(c/b_d) on nonempty columns,1 on empty columns",
    "final_row_normalization": "P_ij=K_ij*v_dij/sum_k(K_ik*v_dik)",
    "ranking_score": "z_ij + log(v_dij); sort descending with the existing catalog-index tie policy",
    "certificate": "All finite, valid row sums within1e-10, and max absolute(log(v_d)+log(m_d/c)) over nonempty columns <=1e-6; final primal objective no worse than the initial row-softmax objective within numerical tolerance",
    "row_sum_tolerance": 1e-10,
    "kkt_tolerance": 0.000001,
    "hard_product_capacity": False,
    "train_product_exclusion": False,
    "test_product_uniqueness_assumed": False,
    "test_train_disjointness_assumed": False,
    "product_ids_as_learned_features": False,
    "gold_labels_in_solver": False,
    "new_retrieval_or_candidate_injection": False,
    "fit_or_parameter_search": False,
    "configurations": 1,
    "control": "lambda0 bypass reproduces the unchanged parent top10 exactly; no control training",
    "profile": "Three discarded complete-matrix iterations with exact reset of column scalings; charge source/input/parent replay/kernel construction/profile/output and forecast the remaining100 iterations at1.5x plus120seconds before retained iteration1",
    "forecast_factor": 1.5,
    "reserve_seconds": 120,
    "on_failure": "Stop without quality release for resource/certificate/proof failure. Stop this fixed configuration after a negative DEV result; no lambda/tau/iteration/parent grid."
}
RESOURCE = {"cpu_cores": 2, "rss_cap_bytes": 2147483648,
            "max_seconds_per_phase": 1200, "disk_floor_bytes": 8589934592,
            "gpu_count": 0, "paid": False}


class BalanceError(Exception):
    """Numeric-only failure. diagnostics contains no input values or paths."""
    def __init__(self, code, diagnostics=None):
        self.code = int(code)
        self.diagnostics = {} if diagnostics is None else dict(diagnostics)
        super().__init__(self.code)


def need(condition, code=7, diagnostics=None):
    if not condition:
        raise BalanceError(code, diagnostics)


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            result.update(block)
    return result.hexdigest()


def _resources():
    if os.name == "nt":
        class Counters(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("faults", ctypes.c_ulong),
                        *[(key, ctypes.c_size_t) for key in
                          ("peak", "working", "peak_paged", "paged",
                           "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile")]]
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p,
                                              ctypes.POINTER(Counters), ctypes.c_ulong]
        need(bool(psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(),
                                             ctypes.byref(counters), counters.cb)), 9)
        rss = int(counters.peak)
    else:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss = int(peak if sys.platform == "darwin" else peak * 1024)
    return {"rss_bytes": rss, "disk_free_bytes": int(shutil.disk_usage(Path.cwd()).free)}


class _Budget:
    def __init__(self, clock, check, resource_hook):
        self.clock = (lambda: time.monotonic() - PROCESS_START) if clock is None else clock
        self.check = check
        self.resource_hook = _resources if resource_hook is None else resource_hook
        need(callable(self.clock) and callable(self.resource_hook)
             and (check is None or callable(check)), 2)
        self.peak_rss = 0
        self.last_elapsed = -1.0

    def elapsed(self):
        value = self.clock()
        need(type(value) in (int, float) and math.isfinite(value) and value >= 0, 6)
        value = float(value)
        need(value >= self.last_elapsed, 6)
        self.last_elapsed = value
        return value

    def guard(self):
        if self.check is not None:
            self.check()
        elapsed = self.elapsed()
        need(elapsed < RESOURCE["max_seconds_per_phase"], 9,
             {"elapsed_seconds": elapsed, "time_refused": 1})
        value = self.resource_hook()
        need(isinstance(value, dict) and set(value) == {"rss_bytes", "disk_free_bytes"}, 9)
        need(all(type(value[key]) is int and value[key] >= 0 for key in value), 9)
        self.peak_rss = max(self.peak_rss, value["rss_bytes"])
        need(value["rss_bytes"] <= RESOURCE["rss_cap_bytes"]
             and value["disk_free_bytes"] >= RESOURCE["disk_floor_bytes"], 9,
             {"rss_bytes": value["rss_bytes"], "disk_free_bytes": value["disk_free_bytes"],
              "resource_refused": 1})
        # A slow hook must not leave an expired mutation/computation admission.
        need(self.elapsed() < RESOURCE["max_seconds_per_phase"], 9)


def _validate(pool, scores, catalog_size):
    need(isinstance(pool, np.ndarray) and isinstance(scores, np.ndarray), 3)
    need(pool.dtype == np.dtype("int32") and scores.dtype == np.dtype("float32"), 3)
    need(type(catalog_size) is int and 10 <= catalog_size <= CONFIG["catalog_size"], 3)
    need(pool.ndim == 2 and scores.shape == pool.shape and pool.shape[0] > 0
         and pool.shape[1] == CONFIG["native_pool_width"], 3)
    need(bool(((pool >= -1) & (pool < catalog_size)).all()), 3)
    valid = pool >= 0
    counts = valid.sum(axis=1)
    need(bool((counts >= 10).all()), 3)
    ordered = np.sort(pool, axis=1)
    need(not bool(((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)).any()), 3)
    del ordered
    need(bool(np.isfinite(scores[valid]).all()) and bool(np.isneginf(scores[~valid]).all()), 6)
    return valid, counts


def parent_control(pool, scores, catalog_size=50000):
    """The lambda0 control: return an exact float32 bit copy, no normalization."""
    _validate(pool, scores, catalog_size)
    return scores.copy()


def _kernel(scores, valid, counts):
    # Pooled within-row population variance; float32 inputs are widened first.
    values = scores.astype(np.float64)
    values[~valid] = 0.0
    means = values.sum(axis=1) / counts
    residuals = values - means[:, None]
    residuals[~valid] = 0.0
    variance = float(np.einsum("ij,ij->", residuals, residuals) / counts.sum())
    need(math.isfinite(variance) and variance >= 0.0, 6)
    scale = max(math.sqrt(variance), CONFIG["scale_floor"])
    del residuals, means
    values[~valid] = -np.inf
    row_max = values.max(axis=1)
    values -= row_max[:, None]
    values /= scale
    kernel = np.zeros_like(values)
    np.exp(values, out=kernel, where=valid)
    need(bool(np.isfinite(values[valid]).all()) and bool(np.isfinite(kernel).all()), 6)
    # Exact declared kernel: do not clip, floor or silently drop an existing edge.
    need(bool((kernel[valid] > 0.0).all()), 6, {"kernel_underflow_refused": 1})
    return values, kernel, float(scale)


def _iteration(kernel, ids, nonempty, scaling, target, scratch, edge_count):
    np.multiply(kernel, scaling[ids], out=scratch)
    need(int(np.count_nonzero(scratch)) == edge_count, 6)
    denom = scratch.sum(axis=1)
    need(bool(np.isfinite(denom).all()) and bool((denom > 0.0).all()), 6)
    np.divide(kernel, denom[:, None], out=scratch)
    need(int(np.count_nonzero(scratch)) == edge_count, 6)
    base_mass = np.bincount(ids.ravel(), weights=scratch.ravel(), minlength=len(scaling))
    need(bool(np.isfinite(base_mass).all()) and bool((base_mass[nonempty] > 0.0).all()), 6)
    updated = np.ones_like(scaling)
    updated[nonempty] = np.sqrt(target / base_mass[nonempty])
    need(bool(np.isfinite(updated).all()) and bool((updated > 0.0).all()), 6)
    return updated


def _probabilities(kernel, ids, scaling, scratch, edge_count):
    np.multiply(kernel, scaling[ids], out=scratch)
    need(int(np.count_nonzero(scratch)) == edge_count, 6)
    denom = scratch.sum(axis=1)
    need(bool(np.isfinite(denom).all()) and bool((denom > 0.0).all()), 6)
    scratch /= denom[:, None]
    need(int(np.count_nonzero(scratch)) == edge_count, 6)
    return scratch


def _primal(probability, shifted_z, valid, ids, catalog_size, target):
    # Row constants have been removed from BOTH initial/final objectives. The
    # comparison and minimizer equal the declared unshifted objective exactly.
    terms = np.zeros_like(probability)
    positive = valid & (probability > 0.0)
    np.log(probability, out=terms, where=positive)
    terms[positive] -= 1.0 + shifted_z[positive]
    terms *= probability
    row_value = float(terms.sum())
    row_abs = float(np.abs(terms).sum())
    mass = np.bincount(ids.ravel(), weights=probability.ravel(), minlength=catalog_size)
    positive_columns = mass > 0.0
    column_terms = mass[positive_columns] * np.log(mass[positive_columns] / target)
    column_terms -= mass[positive_columns]
    column_terms += target
    empty_constant = int((~positive_columns).sum()) * target
    primal = row_value + float(column_terms.sum()) + empty_constant
    absolute_work = row_abs + float(np.abs(column_terms).sum()) + empty_constant
    need(math.isfinite(primal) and math.isfinite(absolute_work)
         and bool(np.isfinite(mass).all()), 6)
    return primal, absolute_work, mass


def _accept_certificate(row_error, kkt_error, initial, final, tolerance):
    need(all(math.isfinite(float(x)) for x in
             (row_error, kkt_error, initial, final, tolerance)), 6)
    need(row_error <= CONFIG["row_sum_tolerance"] and kkt_error <= CONFIG["kkt_tolerance"]
         and final <= initial + tolerance, 7,
         {"certificate_refused": 1, "row_sum_error": float(row_error),
          "kkt_error": float(kkt_error), "initial_primal": float(initial),
          "final_primal": float(final), "primal_tolerance": float(tolerance)})


def balance(pool, scores, catalog_size=50000, *, check=None, clock=None,
            profile_hook=None, resource_hook=None):
    """Fixed100-iteration solver. No retained result on any admission failure.

    catalog_size differs from50000 only in fabricated tests. The production
    caller must bind the declared50000 size/source/CONFIG and parent proofs.
    No constructor knob exposes temperature, lambda, iterations or clipping.
    """
    need(profile_hook is None or callable(profile_hook), 2)
    budget = _Budget(clock, check, resource_hook)
    budget.guard()
    valid, counts = _validate(pool, scores, catalog_size)
    budget.guard()
    shifted_z, kernel, scale = _kernel(scores, valid, counts)
    # Padded edges get an arbitrary routing index0 with EXACT zero weight.
    # No N_queries x catalog_size array is ever allocated.
    ids = np.maximum(pool, 0).astype(np.int64)
    column_edges = np.bincount(pool[valid], minlength=catalog_size)
    nonempty = column_edges > 0
    del column_edges
    target = pool.shape[0] / float(catalog_size)
    scratch = np.empty_like(kernel)
    scaling = np.ones(catalog_size, np.float64)
    edge_count = int(counts.sum())
    initial, initial_abs, _ = _primal(_probabilities(kernel, ids, scaling, scratch, edge_count),
                                    shifted_z, valid, ids, catalog_size, target)
    budget.guard()
    timings = []
    for _ in range(3):
        started = time.perf_counter()
        budget.guard()
        scaling = _iteration(kernel, ids, nonempty, scaling, target, scratch, edge_count)
        budget.guard()
        seconds = time.perf_counter() - started
        need(math.isfinite(seconds) and seconds > 0.0, 6)
        timings.append(seconds)
    # The profile states never initialize the retained run.
    scaling.fill(CONFIG["initial_column_scaling"])
    need(bool((scaling == 1.0).all()), 7)
    elapsed = budget.elapsed()
    pending = CONFIG["iterations"] * max(timings) * CONFIG["forecast_factor"]
    forecast = pending + CONFIG["reserve_seconds"]
    profile = {"profile_iterations": 3, "profile_seconds": timings,
               "elapsed_seconds_before_retained": elapsed,
               "remaining_seconds": RESOURCE["max_seconds_per_phase"] - elapsed,
               "forecast_seconds_with_reserve": forecast,
               "retained_iterations": CONFIG["iterations"], "reset_verified": 1,
               "rows": int(pool.shape[0]), "edges": edge_count,
               "global_scale": scale, "peak_rss_bytes": budget.peak_rss}
    profile["admitted"] = int(forecast <= profile["remaining_seconds"])
    if profile_hook is not None:
        profile_hook(dict(profile))
    budget.guard()
    # Hooks and proof writes are charged; admission is checked again at iter1.
    remaining = RESOURCE["max_seconds_per_phase"] - budget.elapsed()
    need(profile["admitted"] == 1 and forecast <= remaining, 9, profile)
    for _ in range(CONFIG["iterations"]):
        budget.guard()
        scaling = _iteration(kernel, ids, nonempty, scaling, target, scratch, edge_count)
        budget.guard()
    probability = _probabilities(kernel, ids, scaling, scratch, edge_count)
    row_error = float(np.max(np.abs(probability.sum(axis=1) - 1.0)))
    final, final_abs, mass = _primal(probability, shifted_z, valid, ids, catalog_size, target)
    need(bool((mass[nonempty] > 0.0).all()), 6)
    kkt = float(np.max(np.abs(np.log(scaling[nonempty]) + np.log(mass[nonempty] / target))))
    primal_tolerance = 256 * np.finfo(np.float64).eps * max(
        1.0, abs(initial), abs(final), initial_abs, final_abs)
    _accept_certificate(row_error, kkt, initial, final, primal_tolerance)
    # Reuse shifted_z allocation for the only returned full-sized matrix.
    shifted_z += np.log(scaling)[ids]
    shifted_z[~valid] = -np.inf
    need(bool(np.isfinite(shifted_z[valid]).all()) and bool(np.isneginf(shifted_z[~valid]).all()), 6)
    budget.guard()
    diagnostic = {**profile, "admitted": 1, "complete": 1,
                  "iterations": CONFIG["iterations"], "catalog_size": catalog_size,
                  "nonempty_columns": int(nonempty.sum()),
                  "empty_columns": int((~nonempty).sum()), "target_mass": target,
                  "row_sum_error": row_error, "kkt_error": kkt,
                  "initial_primal": initial, "final_primal": final,
                  "primal_abs_term_sum": max(initial_abs, final_abs),
                  "primal_tolerance": float(primal_tolerance),
                  "column_mass_max": float(mass.max()),
                  "elapsed_seconds": budget.elapsed(), "peak_rss_bytes": budget.peak_rss,
                  "row_constant_removed": 1}
    return shifted_z, diagnostic


def self_test():
    """Meaningful fabricated tests only. No project file or actual data access."""
    checks = 0
    maximum = 0.0

    def check(value):
        nonlocal checks
        if not value:
            raise AssertionError(checks + 1)
        checks += 1

    def near(left, right, tolerance=1e-10):
        nonlocal maximum
        delta = float(np.max(np.abs(np.asarray(left) - np.asarray(right))))
        maximum = max(maximum, delta)
        check(math.isfinite(delta) and delta <= tolerance)

    def refuses(callback, code=None):
        try:
            callback()
        except BalanceError as error:
            check(code is None or error.code == code)
        else:
            check(False)

    def resources():
        return {"rss_bytes": 0, "disk_free_bytes": RESOURCE["disk_floor_bytes"] + 1}

    def solve(pool, score, size, **kwargs):
        return balance(pool, score, size, clock=lambda: 0.0, resource_hook=resources, **kwargs)

    def pack(raw, columns=None):
        raw = np.asarray(raw, np.float32)
        if raw.ndim == 1:
            raw = raw[None]
        rows, width = raw.shape
        pool = np.full((rows, 600), -1, np.int32)
        score = np.full((rows, 600), -np.inf, np.float32)
        pool[:, :width] = (np.arange(width, dtype=np.int32) if columns is None else columns)
        score[:, :width] = raw
        return pool, score

    def probs(adjusted, pool):
        valid = pool >= 0
        value = np.zeros_like(adjusted)
        np.exp(adjusted - np.max(adjusted, axis=1)[:, None], out=value, where=valid)
        return value / value.sum(axis=1)[:, None]

    def top(pool, score):
        return np.array([row[np.lexsort((row, -value))[:10]] for row, value in zip(pool, score)])

    def objective_loop(pool, raw, probability, size):
        valid = pool >= 0
        mean = [float(row[mask].mean()) for row, mask in zip(raw.astype(np.float64), valid)]
        var = sum((float(raw[i, j]) - mean[i]) ** 2
                  for i, j in zip(*np.nonzero(valid))) / int(valid.sum())
        scale = max(math.sqrt(var), CONFIG["scale_floor"])
        mass = [0.0] * size
        total = 0.0
        for i, j in zip(*np.nonzero(valid)):
            p = float(probability[i, j])
            z = (float(raw[i, j]) - float(raw[i, valid[i]].max())) / scale
            if p > 0:
                total += p * (math.log(p) - 1 - z)
            mass[int(pool[i, j])] += p
        target = len(pool) / size
        for value in mass:
            total += value * math.log(value / target) - value + target if value else target
        return total

    # 1-query closed form: two entropy terms give softmax(z/2), not softmax(z).
    pool, score = pack(np.arange(10) / 8)
    result, diag = solve(pool, score, 10)
    scale = float(score[0, :10].astype(np.float64).std())
    reference = np.exp((score[0, :10].astype(np.float64) - score[0, :10].max()) / (2 * scale))
    reference /= reference.sum()
    near(probs(result, pool)[0, :10], reference)
    check(result.dtype == np.float64 and diag["iterations"] == 100 and diag["reset_verified"] == 1)
    check(diag["row_sum_error"] <= 1e-10 and diag["kkt_error"] <= 1e-6)
    near(diag["final_primal"], objective_loop(pool, score, probs(result, pool), 10))
    check(diag["final_primal"] <= diag["initial_primal"] + diag["primal_tolerance"])
    control = parent_control(pool, score, 10)
    check(control.dtype == np.float32 and control.tobytes() == score.tobytes())
    check(np.array_equal(top(pool, control), top(pool, score)))

    raw = np.array([[0, 2, 1, -1, 4, 3, 6, 5, -2, 7],
                    [4, 1, 5, 2, 6, -1, 3, 0, -2, 7],
                    [7, 6, -2, 5, -1, 4, 0, 3, 1, 2]], np.float32) / 8
    pool, score = pack(raw)
    base, diag = solve(pool, score, 13)
    check(diag["empty_columns"] == 3 and np.isneginf(base[:, 10:]).all())
    near(diag["final_primal"], objective_loop(pool, score, probs(base, pool), 13))
    check(np.isfinite(base[pool >= 0]).all())
    query_order = np.array([2, 0, 1])
    permuted, _ = solve(pool[query_order], score[query_order], 13)
    near(permuted[:, :10], base[query_order, :10])
    candidate_order = np.r_[np.arange(10)[::-1], np.arange(10, 600)]
    permuted, _ = solve(pool[:, candidate_order], score[:, candidate_order], 13)
    near(permuted[:, :10], base[:, :10][:, ::-1])
    catalog_order = np.array([9, 4, 11, 0, 7, 2, 12, 1, 10, 5, 8, 3, 6], np.int32)
    changed = pool.copy()
    changed[changed >= 0] = catalog_order[changed[changed >= 0]]
    permuted, _ = solve(changed, score, 13)
    near(permuted[:, :10], base[:, :10])
    replicated, _ = solve(np.tile(pool, (3, 1)), np.tile(score, (3, 1)), 13)
    near(replicated[:, :10], np.tile(base[:, :10], (3, 1)))
    shifted = score.copy()
    shifted[:, :10] += np.array([8, -16, 32], np.float32)[:, None]
    shifted_result, _ = solve(pool, shifted, 13)
    near(shifted_result[:, :10], base[:, :10])
    scaled = score.copy()
    scaled[:, :10] *= 4
    scaled_result, _ = solve(pool, scaled, 13)
    near(scaled_result[:, :10], base[:, :10])

    # Global scale preserves relative query certainty: weak evidence can move
    # off an over-concentrated item while a strong query keeps that same item.
    strong = np.zeros((2, 10), np.float32)
    strong[:, 0] = [8, .125]
    pp, ss = pack(strong)
    rr, _ = solve(pp, ss, 10)
    check(int(pp[0, np.argmax(rr[0])]) == 0 and int(pp[1, np.argmax(rr[1])]) != 0)
    both = np.zeros((4, 10), np.float32)
    both[:, 0] = 8
    pp, ss = pack(both)
    rr, _ = solve(pp, ss, 10)
    check((pp[np.arange(4), np.argmax(rr, axis=1)] == 0).all())
    check(probs(rr, pp)[:, 0].sum() > 1.0)  # soft prior, no hard capacity1
    pp, ss = pack(np.zeros((2, 10), np.float32))
    rr, dd = solve(pp, ss, 15)
    near(probs(rr, pp)[:, :10], np.full((2, 10), .1))
    check(dd["global_scale"] == CONFIG["scale_floor"])
    check(np.array_equal(top(pp, rr), np.tile(np.arange(10), (2, 1))))
    extreme = np.array([[1, -1, .5, -.5, .25, -.25, .125, -.125, 0, .75]], np.float32)
    extreme *= np.finfo(np.float32).max / 2
    pp, ss = pack(extreme)
    rr, _ = solve(pp, ss, 10)
    check(np.isfinite(rr[pp >= 0]).all())
    pp, ss = pack(np.full((2, 10), np.float32(1e30)))
    rr, _ = solve(pp, ss, 10)
    near(probs(rr, pp)[:, :10], np.full((2, 10), .1))

    # Exact input boundaries; cross-row repeats permitted, in-row repeats not.
    pp, ss = pack(np.zeros((2, 10)))
    bad = pp.copy(); bad[0, 1] = bad[0, 0]
    refuses(lambda: solve(bad, ss, 10), 3)
    bad = pp.copy(); bad[0, 0] = 10
    refuses(lambda: solve(bad, ss, 10), 3)
    bad = pp.copy(); bad[0, 0] = -2
    refuses(lambda: solve(bad, ss, 10), 3)
    refuses(lambda: solve(pp.astype(np.int64), ss, 10), 3)
    refuses(lambda: solve(pp, ss.astype(np.float64), 10), 3)
    refuses(lambda: solve(pp[:, :-1], ss[:, :-1], 10), 3)
    bad = pp.copy(); bad[0, 9] = -1
    other = ss.copy(); other[0, 9] = -np.inf
    refuses(lambda: solve(bad, other, 10), 3)
    for value in (np.nan, np.inf, -np.inf):
        bad = ss.copy(); bad[0, 0] = value
        refuses(lambda bad=bad: solve(pp, bad, 10), 6)
    bad = ss.copy(); bad[0, 10] = 0
    refuses(lambda: solve(pp, bad, 10), 6)
    refuses(lambda: solve(pp, ss, True), 3)
    refuses(lambda: _accept_certificate(1e-8, 0, 1, 0, 1e-12), 7)
    refuses(lambda: _accept_certificate(0, 1e-4, 1, 0, 1e-12), 7)
    refuses(lambda: _accept_certificate(0, 0, 0, 1, 1e-12), 7)
    refuses(lambda: _accept_certificate(0, float("nan"), 0, 0, 1e-12), 6)

    # Existing-edge underflow refuses rather than changing the objective.
    pp = np.tile(np.arange(600, dtype=np.int32), (1000, 1))
    ss = np.zeros(pp.shape, np.float32); ss[0, 0] = -1
    refuses(lambda: solve(pp, ss, 600), 6)
    del pp, ss
    pp, ss = pack(np.zeros((1, 10)))
    refuses(lambda: balance(pp, ss, 10, clock=lambda: 1200.0, resource_hook=resources), 9)
    refuses(lambda: balance(pp, ss, 10, clock=lambda: float("nan"), resource_hook=resources), 6)
    refuses(lambda: balance(pp, ss, 10, clock=lambda: 0.0,
                           resource_hook=lambda: {"rss_bytes": 2147483649,
                                                  "disk_free_bytes": 8589934592}), 9)
    refuses(lambda: balance(pp, ss, 10, clock=lambda: 0.0,
                           resource_hook=lambda: {"rss_bytes": 0,
                                                  "disk_free_bytes": 8589934591}), 9)
    profile = []
    refuses(lambda: balance(pp, ss, 10, clock=lambda: 1100.0,
                           resource_hook=resources, profile_hook=profile.append), 9)
    check(len(profile) == 1 and profile[0]["admitted"] == 0
          and profile[0]["profile_iterations"] == 3 and profile[0]["reset_verified"] == 1)
    moved = [0.0]
    def late_hook(value):
        moved[0] = 1200.0
    refuses(lambda: balance(pp, ss, 10, clock=lambda: moved[0],
                           resource_hook=resources, profile_hook=late_hook), 9)
    called = [0]
    def stop():
        called[0] += 1
        raise BalanceError(4)
    refuses(lambda: solve(pp, ss, 10, check=stop), 4)
    check(called[0] == 1)
    check(CONFIG["entropy_tau"] == CONFIG["column_kl_lambda"] == 1.0
          and CONFIG["iterations"] == 100 and CONFIG["hard_product_capacity"] is False)
    return {"self_test_passed": checks, "max_reference_error": maximum,
            "actual_data_used": 0, "api_calls": 0, "gpu_used": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("self-test",))
    args = parser.parse_args()
    if args.command == "self-test":
        print(json.dumps(self_test(), sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    try:
        main()
    except BalanceError as failure:
        print(json.dumps({"error": failure.code}, allow_nan=False), flush=True)
        raise SystemExit(failure.code)
