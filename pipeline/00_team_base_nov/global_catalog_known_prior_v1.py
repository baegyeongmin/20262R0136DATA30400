"""Fixed half-known soft vector prior; sparse-edge balancing, NumPy/stdlib only.

    python -B global_catalog_known_prior_v1.py self-test

No input-file loader, fitting, gold, text, IDs, ranking writer, CSV or API.
balance(pool_i32, scores_f32, known_bool_mask, catalog_size=50000, check=None, clock=None,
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
PREDECLARATION_SHA = "8274ee703fd583417a8a1698e41fc941c53e5e325325743ee07b4b934046c537"
UNIFORM_SOURCE_SHA = "e73f79ef2cca9d763d53065df76426d7e2037ae47c77fe4881d040a286769664"
CONFIG = {
    "kind": "global_catalog_known_prior_v1",
    "catalog_size": 50000,
    "native_pool_width": 600,
    "input_scores": "Exact existing float32 full12 sum in its original order; no expert weights or constituent predictions changed",
    "score_scale": "One pooled within-row population standard deviation over all valid edges: sqrt(sum((s-row_mean)^2)/valid_edge_count); preserve relative score margins between queries",
    "scale_floor": 0.000001,
    "entropy_tau": 1.0,
    "column_kl_lambda": 1.0,
    "known_prior_factor": 0.5,
    "column_target": "For N rows, D catalog items and K known: c[known]=.5*N/D, c[unknown]=N*(1-.5*K/D)/(D-K); all positive and totalN; soft KL only",
    "known_mask": "Boolean native catalog-order labeled-parent membership, sealed by caller; production K16000 for pre-refit DEV or20000 for all20k TEST, not inferred from scores",
    "objective": "min_P -sum(P*z) + sum(P*(log(P)-1)) + sum_d(m_d*log(m_d/c_d)-m_d+c_d), subject to each row summing to1 and P existing only on its original native600 candidate edges; m=column sums",
    "kernel": "K=exp(z-row_max(z)) on valid edges, zero outside; float64 throughout numerical balancing",
    "initial_column_scaling": 1.0,
    "iterations": 100,
    "iteration_rule": "u_i=1/sum_j(K_ij*v_dij); b_d=sum_i(K_id*u_i); v_d=sqrt(c_d/b_d) on nonempty columns,1 on empty columns",
    "final_row_normalization": "P_ij=K_ij*v_dij/sum_k(K_ik*v_dik)",
    "ranking_score": "z_ij + log(v_dij); sort descending with the existing catalog-index tie policy",
    "certificate": "All finite, valid row sums within1e-10, and max absolute(log(v_d)+log(m_d/c_d)) over nonempty columns <=1e-6; final primal objective no worse than the initial row-softmax objective within numerical tolerance",
    "row_sum_tolerance": 1e-10,
    "kkt_tolerance": 0.000001,
    "hard_product_capacity": False,
    "train_product_exclusion": False,
    "test_product_uniqueness_assumed": False,
    "test_train_disjointness_assumed": False,
    "product_ids_as_learned_features": False,
    "query_gold_labels_in_solver": False,
    "labeled_parent_membership_in_prior": True,
    "known_target_zero": False,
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


def targets(rows, known, catalog_size=50000):
    """Native bool membership -> positive vector c. No data/order/label loading.

    Tiny sizes are fabricated-only. All-unknown K0 gives the uniform control;
    K==D is refused because the declared unknown-target denominator is zero.
    Production caller must verify the source/lineage/order of the bool mask.
    """
    need(type(rows) is int and rows>0 and type(catalog_size) is int
         and 10<=catalog_size<=CONFIG["catalog_size"],3)
    need(isinstance(known,np.ndarray) and known.dtype==np.dtype("bool")
         and known.shape==(catalog_size,),3)
    count=int(known.sum()); need(count<catalog_size,3)
    if catalog_size==CONFIG["catalog_size"]: need(count in (16000,20000),3)
    known_target=CONFIG["known_prior_factor"]*rows/catalog_size
    unknown_target=rows*(1-CONFIG["known_prior_factor"]*count/catalog_size)/(catalog_size-count)
    target=np.where(known,known_target,unknown_target).astype(np.float64)
    need(bool(np.isfinite(target).all()) and bool((target>0).all()),6)
    total=float(target.sum()); need(abs(total-rows)<=64*np.finfo(np.float64).eps*max(1,rows),6)
    return target,{"known_count":count,"unknown_count":catalog_size-count,
        "known_mask_sha256":hashlib.sha256(known.tobytes(order="C")).hexdigest(),
        "known_target_mass":float(known_target),"unknown_target_mass":float(unknown_target),
        "target_mass_sum":total,"target_vector_sha256":hashlib.sha256(target.astype("<f8").tobytes(order="C")).hexdigest()}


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
    updated[nonempty] = np.sqrt(target[nonempty] / base_mass[nonempty])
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
    column_terms = mass[positive_columns] * np.log(mass[positive_columns] / target[positive_columns])
    column_terms -= mass[positive_columns]
    column_terms += target[positive_columns]
    empty_constant = float(target[~positive_columns].sum())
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


def balance(pool, scores, known, catalog_size=50000, *, check=None, clock=None,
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
    target,prior = targets(int(pool.shape[0]),known,catalog_size)
    budget.guard()
    shifted_z, kernel, scale = _kernel(scores, valid, counts)
    # Padded edges get an arbitrary routing index0 with EXACT zero weight.
    # No N_queries x catalog_size array is ever allocated.
    ids = np.maximum(pool, 0).astype(np.int64)
    column_edges = np.bincount(pool[valid], minlength=catalog_size)
    nonempty = column_edges > 0
    del column_edges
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
    profile = {**prior,"profile_iterations": 3, "profile_seconds": timings,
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
    stationarity = np.log(scaling[nonempty]) + np.log(mass[nonempty] / target[nonempty])
    kkt = float(np.max(np.abs(stationarity)))
    primal_tolerance = 256 * np.finfo(np.float64).eps * max(
        1.0, abs(initial), abs(final), initial_abs, final_abs)
    _accept_certificate(row_error, kkt, initial, final, primal_tolerance)
    # Reuse shifted_z allocation for the only returned full-sized matrix.
    shifted_z += np.log(scaling)[ids]
    shifted_z[~valid] = -np.inf
    need(bool(np.isfinite(shifted_z[valid]).all()) and bool(np.isneginf(shifted_z[~valid]).all()), 6)
    budget.guard()
    need(hashlib.sha256(known.tobytes(order="C")).hexdigest()==prior["known_mask_sha256"],7)
    diagnostic = {**profile, "admitted": 1, "complete": 1,
                  "iterations": CONFIG["iterations"], "catalog_size": catalog_size,
                  "nonempty_columns": int(nonempty.sum()),
                  "empty_columns": int((~nonempty).sum()), **prior,
                  "known_supported_columns":int((nonempty & known).sum()),
                  "unknown_supported_columns":int((nonempty & ~known).sum()),
                  "row_sum_error": row_error, "kkt_error": kkt,
                  "initial_primal": initial, "final_primal": final,
                  "primal_abs_term_sum": max(initial_abs, final_abs),
                  "primal_tolerance": float(primal_tolerance),
                  "column_mass_max": float(mass.max()),
                  "elapsed_seconds": budget.elapsed(), "peak_rss_bytes": budget.peak_rss,
                  "row_constant_removed": 1}
    return shifted_z, diagnostic


def self_test():
    """Bounded fabricated inputs and independent dense reference; no data access."""
    checks=0; maximum=0.
    def check(v):
        nonlocal checks
        need(bool(v),99); checks+=1
    def close(a,b,tol=2e-12):
        nonlocal maximum
        delta=float(np.max(np.abs(np.asarray(a)-np.asarray(b))))
        maximum=max(maximum,delta); check(math.isfinite(delta) and delta<=tol)
    def refuses(fn,code):
        try: fn()
        except BalanceError as e: check(e.code==code)
        else: check(False)
    def resources(): return {"rss_bytes":0,"disk_free_bytes":1<<40}
    def pack(dense,ids=None):
        dense=np.asarray(dense,np.float32); n,w=dense.shape
        p=np.full((n,600),-1,np.int32); s=np.full((n,600),-np.inf,np.float32)
        p[:,:w]=np.arange(w,dtype=np.int32) if ids is None else ids
        s[:,:w]=dense; return p,s
    def solve(p,s,known,d,**kwargs):
        return balance(p,s,known,d,clock=kwargs.pop("clock",lambda:0.),resource_hook=kwargs.pop("resource_hook",resources),**kwargs)
    def dense_reference(p,s,known,d):
        # Independent dense N x D implementation, fabricated small shapes only.
        rows=len(p); support=np.zeros((rows,d),bool); score=np.zeros((rows,d),np.float64)
        for i in range(rows):
            mask=p[i]>=0; support[i,p[i,mask]]=True; score[i,p[i,mask]]=s[i,mask].astype(np.float64)
        count=support.sum(1); means=(score*support).sum(1)/count
        centered=np.where(support,score-means[:,None],0.)
        scale=max(float(np.sqrt((centered*centered).sum()/count.sum())),1e-6)
        rowmax=np.where(support,score,-np.inf).max(1)
        z=np.where(support,(score-rowmax[:,None])/scale,-np.inf)
        kernel=np.where(support,np.exp(z),0.)
        k=int(known.sum()); c=np.empty(d,np.float64)
        for j in range(d): c[j]=.5*rows/d if known[j] else rows*(1-.5*k/d)/(d-k)
        nonempty=support.any(0); v=np.ones(d)
        def probabilities(v):
            values=kernel*v[None]; return values/values.sum(1,keepdims=True)
        def objective(probability):
            m=probability.sum(0); pi=probability[support]
            row=float(np.sum(pi*(np.log(pi)-1-z[support])))
            positive=m>0
            return row+float(np.sum(m[positive]*np.log(m[positive]/c[positive])-m[positive]+c[positive]))+float(c[~positive].sum())
        initial=objective(probabilities(v))
        for _ in range(100):
            u=1./(kernel@v); b=kernel.T@u
            v=np.ones(d); v[nonempty]=np.sqrt(c[nonempty]/b[nonempty])
        probability=probabilities(v); adjusted=z+np.log(v)[None]
        return adjusted,objective(probability),initial,probability
    rng=np.random.default_rng(812)
    d=13; known=np.arange(d)%3==0
    p,s=pack(rng.normal(0,.2,(6,d)))
    before=(p.tobytes(),s.tobytes(),known.tobytes())
    adjusted,proof=solve(p,s,known,d)
    ref,final,initial,prob=dense_reference(p,s,known,d)
    close(adjusted[:,:d],ref)
    close(proof["final_primal"],final); close(proof["initial_primal"],initial)
    check(proof["row_sum_error"]<=1e-10 and proof["kkt_error"]<=1e-6)
    check(proof["final_primal"]<=proof["initial_primal"]+proof["primal_tolerance"])
    check(proof["profile_iterations"]==3 and proof["reset_verified"]==1 and proof["iterations"]==100)
    check((p.tobytes(),s.tobytes(),known.tobytes())==before and np.isneginf(adjusted[:,d:]).all())
    c,t=targets(6,known,d)
    close(c[known],np.full(int(known.sum()),.5*6/d))
    close(c[~known],np.full(int((~known).sum()),6*(1-.5*int(known.sum())/d)/(d-int(known.sum()))))
    check((c>0).all() and abs(c.sum()-6)<1e-12 and t["known_mask_sha256"]==hashlib.sha256(known.tobytes()).hexdigest())
    check(t["target_vector_sha256"]==hashlib.sha256(c.astype("<f8").tobytes()).hexdigest())
    # Constant single-row kernel has closed-form P proportional sqrt(c).
    one=np.arange(10)<5; pp,ss=pack(np.zeros((1,10)))
    aa,diag=solve(pp,ss,one,10); cc,_=targets(1,one,10)
    prob=np.exp(aa[0,:10]); prob/=prob.sum()
    close(prob,np.sqrt(cc)/np.sqrt(cc).sum())
    check(np.all(prob>0) and prob[0]<prob[-1])
    # K0 is the mathematically uniform target; all-known denominator is refused.
    no_known=np.zeros(d,bool); ua,ud=solve(p,s,no_known,d)
    ur,uf,ui,_=dense_reference(p,s,no_known,d)
    close(ua[:,:d],ur); close(ud["final_primal"],uf)
    close(targets(6,no_known,d)[0],np.full(d,6/d))
    refuses(lambda:targets(6,np.ones(d,bool),d),3)
    refuses(lambda:targets(True,known,d),3)
    refuses(lambda:solve(p,s,known.astype(np.uint8),d),3)
    refuses(lambda:solve(p,s,known[None],d),3)
    # Known columns can have NO support: their positive KL constants remain.
    unsupported=np.r_[np.zeros(10,bool),np.ones(10,bool)]
    zp,zs=pack(rng.normal(0,.1,(4,10)))
    za,zd=solve(zp,zs,unsupported,20)
    zr,zf,zi,_=dense_reference(zp,zs,unsupported,20)
    close(za[:,:10],zr[:,:10]); close(zd["final_primal"],zf)
    check(zd["known_supported_columns"]==0 and zd["unknown_supported_columns"]==10 and zd["empty_columns"]==10)
    check(zd["known_target_mass"]>0 and zd["unknown_target_mass"]>0)
    # Native row, candidate-column and catalog permutations; vector prior follows IDs.
    order=np.array([2,0,5,1,4,3]); ar,_=solve(p[order],s[order],known,d)
    close(ar[:,:d],adjusted[order,:d])
    column=rng.permutation(d); cp=p.copy(); cs=s.copy(); cp[:,:d]=p[:,column]; cs[:,:d]=s[:,column]
    ca,_=solve(cp,cs,known,d); close(ca[:,:d],adjusted[:,column])
    permutation=rng.permutation(d); renamed=p.copy(); mask=p>=0; renamed[mask]=permutation[p[mask]]
    renamed_known=np.empty_like(known); renamed_known[permutation]=known
    ra,_=solve(renamed,s,renamed_known,d); close(ra[:,:d],adjusted[:,:d])
    scaled,_=solve(p,s*np.float32(2),known,d); close(scaled[:,:d],adjusted[:,:d])
    control=parent_control(p,s,d); check(control.dtype==np.float32 and control.tobytes()==s.tobytes() and not np.shares_memory(control,s))
    def ranks(p,s):
        out=[]
        for i in range(len(p)):
            ix=np.flatnonzero(p[i]>=0); order=np.lexsort((p[i,ix],-s[i,ix]))[:10]
            out.append(p[i,ix[order]])
        return np.array(out)
    check(np.array_equal(ranks(p,control),ranks(p,s)))
    # Production-shaped sparse rows, both known and unknown, no full N x D cache.
    production_known=np.arange(50000)<16000
    ids=np.r_[np.arange(10),40000+np.arange(10)].astype(np.int32)
    rp,rs=pack(np.zeros((2,20)),np.tile(ids,(2,1)))
    real,rd=solve(rp,rs,production_known,50000)
    check(real.shape==(2,600) and rd["known_count"]==16000 and rd["unknown_count"]==34000)
    close(rd["known_target_mass"],.5*2/50000)
    close(rd["unknown_target_mass"],2*(1-.5*16000/50000)/34000)
    check(rd["known_supported_columns"]==10 and rd["unknown_supported_columns"]==10)
    production_known=np.arange(50000)<20000
    cc,tt=targets(19858,production_known,50000)
    check(tt["known_count"]==20000 and (cc>0).all() and abs(cc.sum()-19858)<1e-9)
    bad=s.copy(); bad[0,0]=np.nan; refuses(lambda:solve(p,bad,known,d),6)
    badp=p.copy(); badp[0,1]=badp[0,0]; refuses(lambda:solve(badp,s,known,d),3)
    refuses(lambda:solve(p,s.astype(np.float64),known,d),3)
    profile=[]
    refuses(lambda:solve(pp,ss,one,10,clock=lambda:1100.,profile_hook=profile.append),9)
    check(len(profile)==1 and profile[0]["admitted"]==0 and profile[0]["reset_verified"]==1)
    moved=[0.]
    def late(_): moved[0]=1200.
    refuses(lambda:solve(pp,ss,one,10,clock=lambda:moved[0],profile_hook=late),9)
    refuses(lambda:solve(pp,ss,one,10,resource_hook=lambda:{"rss_bytes":2147483649,"disk_free_bytes":1<<40}),9)
    refuses(lambda:solve(pp,ss,one,10,resource_hook=lambda:{"rss_bytes":0,"disk_free_bytes":8589934591}),9)
    refuses(lambda:solve(pp,ss,one,10,clock=lambda:float("nan")),6)
    def stop(): raise BalanceError(4)
    refuses(lambda:solve(pp,ss,one,10,check=stop),4)
    refuses(lambda:_accept_certificate(0.,1e-5,0.,-1.,1e-12),7)
    refuses(lambda:_accept_certificate(0.,0.,0.,1.,1e-12),7)
    # Strict kernel underflow is not rescued by clipping/floors or edge deletion.
    up=np.tile(np.arange(600,dtype=np.int32),(1000,1)); us=np.zeros(up.shape,np.float32); us[0,0]=-1
    uk=np.arange(600)<100; refuses(lambda:solve(up,us,uk,600),6)
    return {"self_test_passed":checks,"max_reference_error":maximum,
            "actual_data_used":0,"api_calls":0,"gpu_used":0}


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
