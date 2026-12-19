"""One fixed DEV append of the untrained partial-OT score LAST onto the reproduced full LambdaRank 1502.

  python -B append_partial_ot_v1.py evaluate --root R --large-run L --large-completion-sha S --large-decision D
      --large-decision-sha S --large-result R --global-result G --lambda-run LR --lambda-completion-sha S
      --lambda-plan P --lambda-plan-sha S --lambda-decision D --lambda-decision-sha S --incumbent-result F7C0.json
      --incumbent-top10 TOP.npz --incumbent-selection 7CF8.json --wave PM_FIXED_NEXT_WAVE_20261126.json
      --pilot-result R.json --pilot-completion C.json --ot-export DIR --ot-export-receipt-sha S
      --decision PM_DECISION.json --decision-sha S --output-dir R/output/NEW [--max-seconds 3600]
  python -B append_partial_ot_v1.py self-test     (fabricated JSON/arrays; the REAL frozen afc fusion math)

Contract PM_PARTIAL_OT_APPEND_CONTRACT.txt. Order (fail closed, no fallback):
 1. bind JSON/raw hashes: wave 01fb, Root decision, OT pilot admission, selection 7cf8 -> result f7c0, the lambda
    run records == f7c0 inputs, OT dev_receipt + dev_scores record (bytes hashed, not decoded);
 2. attempt.json;
 3. afc replays cached 1493 -> P* 1500; the 3cd-checked lambda export replaces the tree slot; all 12 terms are
    summed again in float32 (3cd.replace_numeric order); top-10 BYTES == stored f7c0 top-10 (both keys) and hits
    == 1502; incumbent_reproduced.json is written BEFORE the OT export is decoded;
 4. the OT export is decoded once and afc.append_once adds it LAST at weight 1.0, offset 30;
 5. strict hits > 1502 only, ties to the incumbent; one candidate; cross-candidate choice stays with Root.
No OT recomputation, TEST, CSV, submission or grid. Errors: 2 path/cap, 3 missing/schema, 4 exists/deadline,
6 non-finite, 7 integrity/replay/admission, 8 unexpected.
"""
from __future__ import annotations
import argparse, ast, hashlib, importlib.util, json, math, os, sys, tempfile, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
PARENT_ADAPTER = ("append_frozen_view_head_v1.py", "afc00db7778d59908f58483e6d49163b0cfc6a9cc4ca458ed08bc95964deafc2")
LAMBDA = ("query_family_lambdarank_v1.py", "3cd1ffa122cbe3c7afb736f588acd05fbca5a1efefe0155c3b384a15bdda310c")
OT = ("partial_ot_review_span_pilot_v1.py", "92cf0ed0409db2f1caff05852212bdf3bf346a96163cb9ced55dafeeb3683038")
WAVE_SHA = "01fb40ecc5bd749db2bbd037855f1be5fa4c28518d93ed6ffede5985c0fac592"
NATIVE_DEV_POOL_SHA = "cbb1c1ac845b2765af83cdd0ba612bba9f38cf0bffdd09e83217ea7fa1a19632"
INCUMBENT_RESULT_SHA = "f7c07d54641d50fb9f3d1494586f7965df68cd895d6018d418d9182b7aad41df"
INCUMBENT_TOP10 = {"sha256": "a71d65607e02beaba2893310da3b225e76bceec6b9fa8033cdab34e629bf7c33", "size": 105912}
PINS = {"wave": WAVE_SHA, "native": NATIVE_DEV_POOL_SHA, "result": INCUMBENT_RESULT_SHA, "top10": INCUMBENT_TOP10,
    "hits": 1502, "pstar": (1493, 1500)}
RULE = "maximum_hits_strictly_above_1502_earliest_on_ties_incumbent_first"
NAME, INCUMBENT_HITS = "partial_ot", 1502
EXPORT_KEYS = {"pool", "scores", "query_ids", "checkpoint_sha256", "model_sha256", "scoring_config_json", "data_hashes_json"}
SCORE_KEYS = ("dedup", "score", "real_mass", "epsilon", "iterations", "scaling_dtype",  # == export 7e15 SCORE_KEYS
    "dummy_dummy", "residual_limit", "query_views", "document_views", "dim", "tie")
FORBIDDEN = {"split", "train", "heldout", "query_vectors", "pool", "row_order", "source_rows", "plan", "plan_sha256", "gold"}
LAMBDA_KEYS = {"lambda/completion.json": "gate/completion.json", "lambda/model_frozen.json": "gate/model_frozen.json",
    "lambda/plan": "gate/plan", "lambda/terminal.pt": "gate/terminal.pt", "lambda/dev_scores.npz": "gate/dev_scores.npz",
    "lambda/decision": "gate/decision"}


def load_pinned(pair, alias):
    p = ROOT / pair[0]
    if hashlib.sha256(p.read_bytes()).hexdigest() != pair[1]: raise SystemExit('{"error":7}')
    spec = importlib.util.spec_from_file_location(alias, p); mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod; spec.loader.exec_module(mod)
    if hashlib.sha256(p.read_bytes()).hexdigest() != pair[1]: raise SystemExit('{"error":7}')
    return mod


ap = load_pinned(PARENT_ADAPTER, "ot_append_frozen_parent")
lt, fr = ap.lt, ap.fr
need, Error, sha, verify, read, subset, typed_equal = ap.need, ap.Error, ap.sha, ap.verify, ap.read, ap.subset, ap.typed_equal
need(ap.WEIGHT == 1.0 and ap.OFFSET == 30 and ap.PARENT_HITS == 1500)


def hex64(v): return type(v) is str and len(v) == 64 and all(c in "0123456789abcdef" for c in v)


def ot_config(path=ROOT / OT[0]):
    """The pinned OT core's CONFIG literal, by AST; the core is never executed here."""
    raw = Path(path).read_bytes(); need(hashlib.sha256(raw).hexdigest() == OT[1])
    for n in ast.parse(raw.decode("utf-8")).body:
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "CONFIG" for t in n.targets):
            c = ast.literal_eval(n.value); need(type(c) is dict and set(SCORE_KEYS) <= set(c)); return c
    need(False, 3)


def check_wave(w):
    subset(w, {"version": 1, "kind": "fixed_next_retrieval_wave_v1", "signed_by": "PM", "incumbent": "query_family_lambdarank_6",
        "incumbent_hits": INCUMBENT_HITS, "queries": 2000, "rule": RULE, "candidate_combinations": False, "weight_grid": False,
        "original_dev_checkpoint_selection": False, "public_score_used_to_tune": False, "test_used": False,
        "automatic_test_or_submission": False, "reproduce_incumbent_1502_top10_before_each_new_score_decode": True,
        "no_result_allowed_for_failed_admission_or_execution": True})
    subset(w["candidates"]["partial_ot"], {"fusion": "append_LAST_weight1_float32_RRF_offset30_to_reproduced_1502",
        "scoring": "same_untrained_fixed_score_on_native_DEV600"})
    need(NAME in w["candidate_order"] and hex64(w["incumbent_selection_sha256"]) and hex64(w["incumbent_result_sha256"]))


def check_decision(d, w, receipt_sha):
    subset(d, {"version": 1, "kind": "partial_ot_append_decision_v1", "signed_by": "PM",
        "wave_sha256": WAVE_SHA, "incumbent_selection_sha256": w["incumbent_selection_sha256"],
        "incumbent_result_sha256": w["incumbent_result_sha256"], "incumbent_hits": INCUMBENT_HITS, "ot_source_sha256": OT[1],
        "export_receipt_sha256": receipt_sha, "append": "LAST", "weight": 1.0, "offset": 30, "sum_dtype": "float32",
        "configurations": 1, "rule": RULE, "metrics_seen_before_declaration": False, "candidate_combinations": False,
        "weight_grid": False, "original_dev_checkpoint_selection": False, "test_used": False, "csv_created": False,
        "automatic_submission": False})
    need(all(hex64(d[k]) for k in ("pilot_result_sha256", "pilot_completion_sha256", "export_source_sha256")))


def check_pilot(r, comp, r_record):
    subset(r, {"version": 1, "kind": "partial_ot_pilot_result_v1", "accepted": True, "original_dev_used": False,
        "test_used": False, "audit_used": False})
    subset(r["identity"], {"source_sha256": OT[1]})
    h, t = r["heldout"], r["train"]
    need(type(h["net"]) is int and h["net"] >= 10 and type(t["net"]) is int and t["net"] >= 0)  # fixed 92cf admission
    subset(h, {"count": 512}); subset(t, {"count": 2048})
    subset(comp, {"version": 1, "kind": "partial_ot_pilot_completion_v1", "complete": True, "identity": r["identity"]})
    need(comp["files"]["result.json"] == r_record)


def check_selection(s, result_sha):
    subset(s, {"version": 1, "kind": "fixed_lambda_comparison_result_v1", "signed_by": "PM", "complete": True,
        "candidate_result_sha256": result_sha, "test_used": False})


def check_incumbent(r, top_record, lambda_decision_sha):
    subset(r, {"version": 1, "kind": "query_family_lambdarank_replacement_dev_v1", "source_sha256": LAMBDA[1], "complete": True,
        "parent_reproduced": True, "parent_top10_bit_equal": True, "strict_gain": True, "configurations": 1,
        "sum_dtype": "float32", "original_ltr_slot": "tree", "replacement_weight": 1.0, "offset": 30,
        "decision_sha256": lambda_decision_sha, "test_used": False, "csv_created": False})
    subset(r["diagnostics"], {"parent_hits": 1500, "new_hits": INCUMBENT_HITS, "strict_gain": True})
    need(r["files"] == {"replacement_dev_top10.npz": top_record})


def check_receipt(r, d):
    subset(r, {"kind": "partial_ot_dev_export_v1", "export_source_sha256": d["export_source_sha256"], "ot_source_sha256": OT[1],
        "native_dev_pool_sha256": NATIVE_DEV_POOL_SHA, "dev_gold_read": False})
    rec = r["dev_scores"]; need(type(rec) is dict and set(rec) == {"sha256", "size"} and hex64(rec["sha256"]))
    need(type(rec["size"]) is int and rec["size"] > 0 and type(r["scoring_config"]) is dict)
    need(type(r["residual_max"]) is float and 0.0 <= r["residual_max"] <= 1e-6)


def check_snapshot(cfg, ot):
    """Export 7e15 snapshot(): score == the 92cf CONFIG literals for exactly SCORE_KEYS; no split/row/plan keys at any depth."""
    subset(cfg, {"kind": "partial_ot_review_span_stateless_v1", "version": 1,
        "checkpoint_kind": "stateless_algorithm_snapshot", "ot_source_sha256": OT[1]})
    need(typed_equal(cfg["score"], {k: ot[k] for k in SCORE_KEYS}))
    def walk(v):
        if isinstance(v, dict):
            for k, x in v.items(): need(k not in FORBIDDEN); walk(x)
        elif isinstance(v, list):
            for x in v: walk(x)
    walk(cfg)


def check_export(z, receipt, native, ids, ot):
    need(set(z) == EXPORT_KEYS, 3)
    p, s = z["pool"], z["scores"]
    need(p.dtype == np.int32 and p.shape == native.shape and np.array_equal(p, native))  # native DEV600 == Large pool
    valid = lt.validate_pool(p, len(ids), native.shape[1], at_least=lt.K)
    need(s.dtype == np.float32 and s.shape == p.shape and bool(np.isfinite(s[valid]).all()), 6)
    need(bool(np.isneginf(s[~valid]).all()), 6)
    need(z["query_ids"].dtype.kind in "US" and z["query_ids"].tolist() == ids.tolist())
    raw = str(z["scoring_config_json"]).encode("utf-8")
    need(str(z["checkpoint_sha256"]) == str(z["model_sha256"]) == hashlib.sha256(raw).hexdigest())
    cfg = json.loads(raw); need(type(cfg) is dict and typed_equal(cfg, receipt["scoring_config"])); check_snapshot(cfg, ot)
    need(typed_equal(json.loads(str(z["data_hashes_json"])), fr.DATA_HASHES))
    return p, s


def bind_lambda(t, args, qf, inputs, incumbent):
    """3cd.evaluate's own binding checks, by its frozen functions; returns the gate loader (not called here)."""
    run = Path(args.lambda_run)
    comp = read(t.add("lambda/completion.json", run / "completion.json", args.lambda_completion_sha))
    frozen = read(t.add("lambda/model_frozen.json", run / "model_frozen.json", comp["model_frozen_sha256"]))
    qf.check_completion(comp, frozen)
    plan = read(t.add("lambda/plan", args.lambda_plan, args.lambda_plan_sha)); need(comp["identity"]["plan_sha256"] == args.lambda_plan_sha)
    qf.check_plan(plan, comp["identity"]["frame_sha256"], comp["identity"]["summaries_sha256"])
    t.add("lambda/terminal.pt", run / "terminal.pt", comp["model"]["sha256"]); need(t.records["lambda/terminal.pt"] == comp["model"])
    t.add("lambda/dev_scores.npz", run / "dev_scores.npz", comp["files"]["dev_scores.npz"]["sha256"])
    need(t.records["lambda/dev_scores.npz"] == comp["files"]["dev_scores.npz"])
    dec = read(t.add("lambda/decision", args.lambda_decision, args.lambda_decision_sha))
    qf.check_decision(dec, comp, args.lambda_completion_sha, ap)
    for mine, theirs in LAMBDA_KEYS.items(): need(t.records[mine] == incumbent["inputs"][theirs])  # the exact f7c0 inputs
    alignment = comp["identity"]["alignment"]
    need(alignment["dev_order_sha256"] == fr.fingerprint(inputs["ids"].tolist()) and alignment["catalog_order_sha256"] == lt.CANONICAL_CATALOG_SHA)
    def load_gate():
        with np.load(t.paths["lambda/dev_scores.npz"], allow_pickle=False) as z:
            return qf.check_gate_export({k: z[k] for k in z.files}, comp, inputs["sources"]["tree"][0], alignment, fr.DATA_HASHES)
    return load_gate


def replay_incumbent(math_fns, inputs, load_large, load_gate, stored, hits=INCUMBENT_HITS, pstar=(1493, 1500)):
    """FULL 1502: P* gates, then all 12 terms again with the lambda tree slot (no running-sum subtraction)."""
    cache = {}
    def large():
        if "v" not in cache: cache["v"] = load_large()
        return cache["v"]
    _, parent_top = ap.replay_parent(math_fns, inputs, large, *pstar)
    gp, gs = load_gate()
    terms = lt.component_terms(math_fns, inputs["pool"], inputs["ranks"], inputs["sources"])
    lp, ls = large(); terms["large"] = math_fns["align"](inputs["pool"], lp, math_fns["source_rrf"](lp, ls))
    terms["tree"] = math_fns["align"](inputs["pool"], gp, math_fns["source_rrf"](gp, gs))
    running = lt.frozen_sum(terms); top = lt.top_k(math_fns, inputs["pool"], running)
    need(running.dtype == np.float32)
    with np.load(stored, allow_pickle=False) as z:
        need(set(z.files) == {"parent", "query_family_lambdarank"}, 3)
        for key, mine in (("parent", parent_top), ("query_family_lambdarank", top)):
            x = z[key]; need(x.dtype == mine.dtype and x.shape == mine.shape and x.ndim == 2 and x.shape[1] == 10)
            need(x.tobytes(order="C") == np.ascontiguousarray(mine).tobytes(order="C"))
    need(lt.hits(top, inputs["gold"]) == hits)
    return running, top


def execute(args, *, parent=None, lambda_core=None, pins=None):
    """parent/lambda_core/pins are overridable ONLY by the fabricated self-test; the CLI passes none."""
    pins = pins or PINS; hits, pstar = pins["hits"], pins["pstar"]
    need(type(args.max_seconds) in (int, float) and math.isfinite(args.max_seconds) and 0 < args.max_seconds <= 3600, 2)
    deadline = time.monotonic() + args.max_seconds
    def clock(): need(time.monotonic() < deadline, 4)
    out, root = Path(args.output_dir).absolute(), Path(args.root).resolve()
    need(not out.exists() and not any(p.is_symlink() for p in (out, *out.parents)), 4)
    need(out.resolve().is_relative_to(root / "output") and out.resolve() != root / "output", 2)
    self_sha = sha(__file__); t = ap.Inputs()
    t.add("source/self", __file__, self_sha); t.add("source/parent_adapter", ROOT / PARENT_ADAPTER[0], PARENT_ADAPTER[1])
    t.add("source/lambda", ROOT / LAMBDA[0], LAMBDA[1]); ot = ot_config(t.add("source/ot", ROOT / OT[0], OT[1]))
    wave = read(t.add("wave", args.wave, pins["wave"])); check_wave(wave); need(wave["incumbent_result_sha256"] == pins["result"])
    d = read(t.add("decision", args.decision, args.decision_sha)); check_decision(d, wave, args.ot_export_receipt_sha)
    pilot = read(t.add("ot/pilot_result", args.pilot_result, d["pilot_result_sha256"]))
    check_pilot(pilot, read(t.add("ot/pilot_completion", args.pilot_completion, d["pilot_completion_sha256"])), t.records["ot/pilot_result"])
    check_selection(read(t.add("incumbent/selection", args.incumbent_selection, wave["incumbent_selection_sha256"])), wave["incumbent_result_sha256"])
    inc = read(t.add("incumbent/result", args.incumbent_result, wave["incumbent_result_sha256"]))
    t.add("incumbent/top10", args.incumbent_top10, pins["top10"]["sha256"])
    need(t.records["incumbent/top10"] == pins["top10"])
    check_incumbent(inc, t.records["incumbent/top10"], args.lambda_decision_sha)
    export = Path(args.ot_export)
    receipt = read(t.add("ot/dev_receipt.json", export / "dev_receipt.json", args.ot_export_receipt_sha)); check_receipt(receipt, d)
    t.add("ot/dev_scores.npz", export / "dev_scores.npz", receipt["dev_scores"]["sha256"])  # bytes hashed only
    need(t.records["ot/dev_scores.npz"] == receipt["dev_scores"]); clock()
    qf = lambda_core or load_pinned(LAMBDA, "ot_append_frozen_lambda")
    math_fns, inputs, load_large, native = (parent or ap.load_parent)(args, t)
    need(t.records["native_pool"]["sha256"] == pins["native"])
    load_gate = bind_lambda(t, args, qf, inputs, inc); clock()
    identity = {"source_sha256": self_sha, "parent_adapter_sha256": PARENT_ADAPTER[1], "lambda_source_sha256": LAMBDA[1],
        "ot_source_sha256": OT[1], "wave_sha256": WAVE_SHA, "decision_sha256": args.decision_sha,
        "incumbent_result_sha256": wave["incumbent_result_sha256"], "export_receipt_sha256": args.ot_export_receipt_sha}
    out.mkdir(parents=True)
    ap.write_new(out / "attempt.json", {"kind": "partial_ot_append_attempt_v1", "identity": identity, "inputs": t.records,
        "new_score_decoded": False, "metrics_computed": False})
    running, top = replay_incumbent(math_fns, inputs, load_large, load_gate, t.paths["incumbent/top10"], hits, pstar)
    clock(); t.rehash()
    ap.write_new(out / "incumbent_reproduced.json", {"version": 1, "kind": "lambda_1502_reproduced_v1", "identity": identity,
        "incumbent_hits": INCUMBENT_HITS, "pstar_hits": 1500, "parent_top10_bit_equal": True, "incumbent_top10_bit_equal": True,
        "stored_top10": t.records["incumbent/top10"], "new_score_decoded": False})
    with np.load(t.paths["ot/dev_scores.npz"], allow_pickle=False) as z:  # FIRST and only OT decode
        op, osc = check_export({k: z[k] for k in z.files}, receipt, native, inputs["ids"], ot)
    final_top, diag = ap.append_once(math_fns, inputs["pool"], running, top, inputs["gold"], op, osc)
    need(diag["parent_hits"] == hits); clock(); t.rehash()
    top_path = out / "append_dev_top10.npz"
    with top_path.open("xb") as f: np.savez_compressed(f, incumbent_1502=top, partial_ot=final_top); f.flush(); os.fsync(f.fileno())
    strict = diag["new_hits"] > diag["parent_hits"]
    result = {"version": 1, "kind": "partial_ot_append_dev_v1", "identity": identity, "inputs": t.records,
        "incumbent_reproduced": verify(out / "incumbent_reproduced.json", sha(out / "incumbent_reproduced.json")),
        "diagnostics": {**diag, "incumbent_hits": INCUMBENT_HITS}, "strict_gain": strict, "winner": NAME if strict else None,
        "earliest_incumbent_on_ties": True, "term_order": [*lt.ORDER, NAME], "parent_weights": lt.WEIGHTS,
        "tree_slot": "query_family_lambdarank_6", "append_weight": ap.WEIGHT, "offset": ap.OFFSET, "sum_dtype": "float32",
        "configurations": 1, "weight_grid": False, "candidate_combinations": False, "selection_biased_dev": True,
        "test_used": False, "csv_created": False, "automatic_submission": False,
        "files": {top_path.name: verify(top_path, sha(top_path))}, "complete": True}
    verify(__file__, self_sha); ap.write_new(out / "result.json", result)
    return {"complete": 1, "incumbent_reproduced": 1, "incumbent_hits": INCUMBENT_HITS, "candidate_hits": diag["new_hits"],
        "wins": diag["wins"], "losses": diag["losses"], "strict_gain": int(strict)}


def self_test():
    checks = 0
    def check(v):
        nonlocal checks
        need(v, 99); checks += 1
    def fails(fn, code=None):
        nonlocal checks
        try: fn()
        except Error as e: need(code is None or e.code == code, 99)
        else: need(False, 99)
        checks += 1
    def canon(v): return json.dumps(v, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ot = ot_config(); check(typed_equal(ot["epsilon"], 0.05) and typed_equal(ot["iterations"], 100) and ot["real_mass"] == 0.6)
    # ---- snapshot / export ABI
    snap = {"kind": "partial_ot_review_span_stateless_v1", "version": 1, "checkpoint_kind": "stateless_algorithm_snapshot",
        "ot_source_sha256": OT[1], "score": {k: ot[k] for k in SCORE_KEYS},  # mirrors export 7e15 snapshot() layout
        "entropy_objective": "full_augmented_coupling_including_slack", "score_output": "real_transport_cosine_div_mass_float32",
        "model": "intfloat/e5-base-v2", "base_weights_sha256": "a" * 64, "catalog_vectors": {"sha256": "b" * 64, "size": 1},
        "document_valid_sha256": "c" * 64}
    check_snapshot(snap, ot); check(True)
    for bad in ({**snap, "split": 1}, {**snap, "catalog_vectors": {**snap["catalog_vectors"], "plan": "x"}}, {**snap, "extra": [{"row_order": 1}]},
            {**snap, "score": {**snap["score"], "epsilon": 0.1}}, {**snap, "score": {**snap["score"], "iterations": 100.0}},
            {**snap, "score": {k: v for k, v in snap["score"].items() if k != "dedup"}}, {**snap, "score": {**snap["score"], "pool_max": 450}},
            {**snap, "ot_source_sha256": "0" * 64}, {**snap, "checkpoint_kind": "trained"}, {**snap, "kind": "trained_v1"}):
        fails(lambda bad=bad: check_snapshot(bad, ot), 7)
    rng = np.random.default_rng(3); ids = np.array(["q%d" % i for i in range(4)])
    native = np.stack([rng.permutation(50)[:20] for _ in range(4)]).astype(np.int32); native[0, -2:] = -1
    scores = np.where(native >= 0, rng.standard_normal(native.shape), -np.inf).astype(np.float32)
    raw = canon(snap).decode(); h = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    ex = {"pool": native, "scores": scores, "query_ids": ids, "checkpoint_sha256": np.array(h), "model_sha256": np.array(h),
        "scoring_config_json": np.array(raw), "data_hashes_json": np.array(canon(fr.DATA_HASHES).decode())}
    rc = {"scoring_config": snap}
    check_export(ex, rc, native, ids, ot); check(True)
    for k, v in (("pool", np.roll(native, 1, 0)), ("checkpoint_sha256", np.array(OT[1])), ("model_sha256", np.array("0" * 64)),
            ("query_ids", ids[::-1]), ("data_hashes_json", np.array("{}")),
            ("scoring_config_json", np.array(canon({**snap, "note": 1}).decode()))):
        fails(lambda k=k, v=v: check_export({**ex, k: v}, rc, native, ids, ot), 7)
    fails(lambda: check_export(ex, {"scoring_config": {**snap, "note": 1}}, native, ids, ot), 7)
    fails(lambda: check_export({**ex, "scores": scores.astype(np.float64)}, rc, native, ids, ot), 6)
    nan = scores.copy(); nan[1, 0] = np.nan; fails(lambda: check_export({**ex, "scores": nan}, rc, native, ids, ot), 6)
    pad = scores.copy(); pad[0, -1] = 0.; fails(lambda: check_export({**ex, "scores": pad}, rc, native, ids, ot), 6)
    fails(lambda: check_export({**ex, "extra": np.zeros(1)}, rc, native, ids, ot), 3)
    # ---- REAL frozen afc math on fabricated arrays: full 1502-style replay gates the OT decode
    math_fns = fr.pure_math(ROOT / "gpu_late_fusion.py", lt.PINS["math"]); gen = np.random.default_rng(5)
    n, w = 4, 16; pool = np.tile(np.arange(w, dtype=np.int32), (n, 1)); gold = np.array([0, 5, 10, 15], np.int32)
    ranks = {k: np.tile(np.arange(w, dtype=np.int32), (n, 1)) for k in lt.ORDER[:3]}
    sources = {k: (pool, gen.normal(size=pool.shape).astype(np.float32)) for k in lt.ORDER[3:]}
    check("tree" in sources and "large" in sources)
    terms = lt.component_terms(math_fns, pool, ranks, sources); cached_top = lt.top_k(math_fns, pool, lt.frozen_sum(terms))
    ls = gen.normal(size=pool.shape).astype(np.float32); terms["large"] = math_fns["source_rrf"](pool, ls)
    parent_top = lt.top_k(math_fns, pool, lt.frozen_sum(terms))
    gs = gen.normal(size=pool.shape).astype(np.float32); terms["tree"] = math_fns["source_rrf"](pool, gs)
    inc_running = lt.frozen_sum(terms); inc_top = lt.top_k(math_fns, pool, inc_running)
    gold = gold.copy(); gold[0] = pool[0, np.argsort(-inc_running[0], kind="stable")[10]]  # incumbent near-miss (11th)
    oh, ph, ih = lt.hits(cached_top, gold), lt.hits(parent_top, gold), lt.hits(inc_top, gold)
    inp = dict(pool=pool, ranks=ranks, sources=sources, gold=gold, cached_top=cached_top, parent_top=parent_top, ids=np.array(["d%d" % i for i in range(n)]))
    with tempfile.TemporaryDirectory(prefix="ot_append_fake_") as td:
        R = Path(td); (R / "output").mkdir(); run = R / "lrun"; run.mkdir(); exp = R / "export"; exp.mkdir()
        def put(p, v): Path(p).write_bytes(canon(v)); return verify(p, sha(p))
        stored = R / "inc_top10.npz"; np.savez(stored, parent=parent_top, query_family_lambdarank=inc_top)
        # replay gate: OT export is never decoded when any replay check fails
        check(np.array_equal(replay_incumbent(math_fns, inp, lambda: (pool, ls), lambda: (pool, gs), stored, ih, (oh, ph))[1], inc_top))
        bad_top = R / "bad_top10.npz"; flipped = inc_top.copy(); flipped[0, [0, 1]] = flipped[0, [1, 0]]
        np.savez(bad_top, parent=parent_top, query_family_lambdarank=flipped)
        fails(lambda: replay_incumbent(math_fns, inp, lambda: (pool, ls), lambda: (pool, gs), bad_top, ih, (oh, ph)), 7)
        wide = R / "i64_top10.npz"; np.savez(wide, parent=parent_top, query_family_lambdarank=inc_top.astype(np.int64))
        fails(lambda: replay_incumbent(math_fns, inp, lambda: (pool, ls), lambda: (pool, gs), wide, ih, (oh, ph)), 7)
        fails(lambda: replay_incumbent(math_fns, inp, lambda: (pool, ls), lambda: (pool, gs * -1), stored, ih, (oh, ph)), 7)
        fails(lambda: replay_incumbent(math_fns, dict(inp, cached_top=np.flip(cached_top, 1)), lambda: (pool, ls), lambda: (pool, gs), stored, ih, (oh, ph)), 7)
        # fabricated lambda run / receipts (fake 3cd validators; the real ones run only under the CLI)
        files = {"completion.json": None, "model_frozen.json": {"fake": "frozen"}, "terminal.pt": None, "dev_scores.npz": None}
        put(run / "model_frozen.json", files["model_frozen.json"]); (run / "terminal.pt").write_bytes(b"fake-terminal")
        np.savez(run / "dev_scores.npz", pool=pool, scores=gs)
        lplan, ldec = R / "lplan.json", R / "ldec.json"; pr = put(lplan, {"plan": "fake"}); dr = put(ldec, {"decision": "fake"})
        lcomp = {"model_frozen_sha256": sha(run / "model_frozen.json"), "model": verify(run / "terminal.pt", sha(run / "terminal.pt")),
            "files": {"dev_scores.npz": verify(run / "dev_scores.npz", sha(run / "dev_scores.npz"))},
            "identity": {"plan_sha256": pr["sha256"], "frame_sha256": "e" * 64, "summaries_sha256": "f" * 64,
                "alignment": {"dev_order_sha256": fr.fingerprint(inp["ids"].tolist()), "catalog_order_sha256": lt.CANONICAL_CATALOG_SHA}}}
        cr = put(run / "completion.json", lcomp)
        qcalls = []
        qf = SimpleNamespace(check_completion=lambda c, f: qcalls.append("completion"), check_plan=lambda *a: qcalls.append("plan"),
            check_decision=lambda *a: qcalls.append("decision"), check_gate_export=lambda z, c, p, al, dh: (qcalls.append("gate"), (z["pool"], z["scores"]))[1])
        inc_rec = {"version": 1, "kind": "query_family_lambdarank_replacement_dev_v1", "source_sha256": LAMBDA[1], "complete": True,
            "parent_reproduced": True, "parent_top10_bit_equal": True, "strict_gain": True, "configurations": 1, "sum_dtype": "float32",
            "original_ltr_slot": "tree", "replacement_weight": 1.0, "offset": 30, "decision_sha256": dr["sha256"], "test_used": False,
            "csv_created": False, "diagnostics": {"parent_hits": 1500, "new_hits": 1502, "strict_gain": True},
            "files": {"replacement_dev_top10.npz": verify(stored, sha(stored))},
            "inputs": {"gate/completion.json": cr, "gate/model_frozen.json": verify(run / "model_frozen.json", sha(run / "model_frozen.json")),
                "gate/plan": pr, "gate/terminal.pt": lcomp["model"], "gate/dev_scores.npz": lcomp["files"]["dev_scores.npz"], "gate/decision": dr}}
        ir = put(R / "inc_result.json", inc_rec)
        sr = put(R / "selection.json", {"version": 1, "kind": "fixed_lambda_comparison_result_v1", "signed_by": "PM", "complete": True,
            "candidate_result_sha256": ir["sha256"], "test_used": False})
        wave = {**read(ROOT / "PM_FIXED_NEXT_WAVE_20261126.json"), "incumbent_selection_sha256": sr["sha256"], "incumbent_result_sha256": ir["sha256"]}
        check(sha(ROOT / "PM_FIXED_NEXT_WAVE_20261126.json") == WAVE_SHA)
        check_wave(read(ROOT / "PM_FIXED_NEXT_WAVE_20261126.json")); check(True)
        wr = put(R / "wave.json", wave)
        ident = {"source_sha256": OT[1]}
        pres = {"version": 1, "kind": "partial_ot_pilot_result_v1", "identity": ident, "accepted": True, "train": {"count": 2048, "net": 115},
            "heldout": {"count": 512, "net": 15}, "original_dev_used": False, "test_used": False, "audit_used": False}
        prr = put(R / "pilot_result.json", pres)
        pcr = put(R / "pilot_completion.json", {"version": 1, "kind": "partial_ot_pilot_completion_v1", "complete": True, "identity": ident,
            "files": {"result.json": prr, "profile.json": {"sha256": "1" * 64, "size": 9}}})
        # OT export on the fake native pool: a strong OT term that ranks gold first
        onat = pool.copy(); osc = np.where(onat == gold[:, None], 50., 0.).astype(np.float32)
        oraw = canon(snap).decode(); oh_ = hashlib.sha256(oraw.encode("utf-8")).hexdigest()
        np.savez(exp / "dev_scores.npz", pool=onat, scores=osc, query_ids=inp["ids"], checkpoint_sha256=np.array(oh_), model_sha256=np.array(oh_),
            scoring_config_json=np.array(oraw), data_hashes_json=np.array(canon(fr.DATA_HASHES).decode()))
        rcpt = {"kind": "partial_ot_dev_export_v1", "export_source_sha256": "9" * 64, "ot_source_sha256": OT[1], "scoring_config": snap,
            "dev_scores": verify(exp / "dev_scores.npz", sha(exp / "dev_scores.npz")), "native_dev_pool_sha256": NATIVE_DEV_POOL_SHA,
            "dev_gold_read": False, "residual_max": 2.0e-16, "pilot_result_sha256": prr["sha256"]}
        rr = put(exp / "dev_receipt.json", rcpt)
        dec = {"version": 1, "kind": "partial_ot_append_decision_v1", "signed_by": "PM", "source_sha256": sha(__file__), "wave_sha256": WAVE_SHA,
            "incumbent_selection_sha256": sr["sha256"], "incumbent_result_sha256": ir["sha256"], "incumbent_hits": 1502, "ot_source_sha256": OT[1],
            "pilot_result_sha256": prr["sha256"], "pilot_completion_sha256": pcr["sha256"], "export_receipt_sha256": rr["sha256"],
            "export_source_sha256": "9" * 64, "append": "LAST", "weight": 1.0, "offset": 30, "sum_dtype": "float32", "configurations": 1,
            "rule": RULE, "metrics_seen_before_declaration": False, "candidate_combinations": False, "weight_grid": False,
            "original_dev_checkpoint_selection": False, "test_used": False, "csv_created": False, "automatic_submission": False, "note": "extra ok"}
        decr = put(R / "decision.json", dec)
        nat_file = R / "native.npz"; np.savez(nat_file, pool=onat)
        fpins = {"wave": wr["sha256"], "native": sha(nat_file), "result": ir["sha256"], "top10": verify(stored, sha(stored)), "hits": ih, "pstar": (oh, ph)}
        pcalls = []
        def fake_parent(a, t):
            pcalls.append(1); t.add("native_pool", nat_file, sha(nat_file)); return math_fns, inp, (lambda: (pool, ls)), onat
        base = dict(root=str(R), large_run="x", large_completion_sha="x", large_decision="x", large_decision_sha="x", large_result="x",
            global_result="x", lambda_run=str(run), lambda_completion_sha=cr["sha256"], lambda_plan=str(lplan), lambda_plan_sha=pr["sha256"],
            lambda_decision=str(ldec), lambda_decision_sha=dr["sha256"], incumbent_result=str(R / "inc_result.json"), incumbent_top10=str(stored),
            incumbent_selection=str(R / "selection.json"), wave=str(R / "wave.json"), pilot_result=str(R / "pilot_result.json"),
            pilot_completion=str(R / "pilot_completion.json"), ot_export=str(exp), ot_export_receipt_sha=rr["sha256"],
            decision=str(R / "decision.json"), decision_sha=decr["sha256"], max_seconds=3600.0)
        case = [0]
        def go(**over):
            case[0] += 1; a = SimpleNamespace(**{**base, "output_dir": str(R / "output" / ("c%d" % case[0])), **over}); qcalls.clear(); pcalls.clear()
            return execute(a, parent=fake_parent, lambda_core=qf, pins=fpins), Path(a.output_dir)
        res, o = go()
        expect = lt.top_k(math_fns, pool, inc_running + np.float32(1.0) * math_fns["align"](pool, onat, math_fns["source_rrf"](onat, osc)))
        eh = lt.hits(expect, gold); check(eh > ih)  # fixture is chosen so the strict-gain branch is exercised
        check(res["complete"] == 1 and res["candidate_hits"] == eh and res["strict_gain"] == 1 and res["incumbent_hits"] == 1502)
        check(qcalls == ["completion", "plan", "decision", "gate"] and pcalls == [1])
        got = read(o / "result.json"); check(got["complete"] is True and got["term_order"][-1] == NAME and got["diagnostics"]["parent_hits"] == ih)
        proof = read(o / "incumbent_reproduced.json"); check(proof["new_score_decoded"] is False)
        with np.load(o / "append_dev_top10.npz") as z:
            final = inc_running + 1.0 * math_fns["align"](pool, onat, math_fns["source_rrf"](onat, osc))
            check(np.array_equal(z["incumbent_1502"], inc_top) and np.array_equal(z["partial_ot"], lt.top_k(math_fns, pool, final)))
        fails(lambda: go(output_dir=str(o)), 4)  # existing output
        # failures BEFORE the OT decode leave no proof/result
        def no_proof(**over):
            nonlocal checks
            try: go(**over)
            except Error: pass
            else: need(False, 99)
            od = R / "output" / ("c%d" % case[0])
            need(not (od / "incumbent_reproduced.json").exists() and not (od / "result.json").exists(), 99); checks += 1
        no_proof(incumbent_top10=str(bad_top))
        no_proof(decision_sha="0" * 64)
        no_proof(ot_export_receipt_sha="0" * 64)
        no_proof(lambda_decision_sha="0" * 64)
        no_proof(max_seconds=3601.0)
        def rewrite(p, obj): put(p, obj); return sha(p)
        for p, obj in ((R / "pilot_result.json", {**pres, "heldout": {"count": 512, "net": 9}}), (R / "pilot_result.json", {**pres, "accepted": False}),
                (R / "pilot_result.json", {**pres, "train": {"count": 2048, "net": -1}}), (R / "pilot_result.json", {**pres, "heldout": {"count": 512, "net": 10.0}})):
            s2 = rewrite(p, obj); d2 = {**dec, "pilot_result_sha256": s2}; d2s = rewrite(R / "decision.json", d2)
            no_proof(decision_sha=d2s)
        put(R / "pilot_result.json", pres); put(R / "decision.json", dec)
        for k, v in (("weight", 1), ("offset", 31), ("rule", "ge"), ("metrics_seen_before_declaration", True),
                ("candidate_combinations", True), ("ot_source_sha256", "0" * 64), ("wave_sha256", "0" * 64), ("incumbent_hits", 1501)):
            d2s = rewrite(R / "decision.json", {**dec, k: v}); no_proof(decision_sha=d2s)
        put(R / "decision.json", dec)
        for obj in ({**rcpt, "dev_gold_read": True}, {**rcpt, "residual_max": 2e-6}, {**rcpt, "native_dev_pool_sha256": "0" * 64}, {**rcpt, "residual_max": 0}):
            s2 = rewrite(exp / "dev_receipt.json", obj); d2s = rewrite(R / "decision.json", {**dec, "export_receipt_sha256": s2})
            no_proof(decision_sha=d2s, ot_export_receipt_sha=s2)
        put(exp / "dev_receipt.json", rcpt); put(R / "decision.json", dec)
        # an export that fails its ABI after a good replay: proof exists, result does not
        good = (exp / "dev_scores.npz").read_bytes()
        np.savez(exp / "dev_scores.npz", pool=onat, scores=osc, query_ids=inp["ids"], checkpoint_sha256=np.array(OT[1]), model_sha256=np.array(OT[1]),
            scoring_config_json=np.array(oraw), data_hashes_json=np.array(canon(fr.DATA_HASHES).decode()))
        r2 = {**rcpt, "dev_scores": verify(exp / "dev_scores.npz", sha(exp / "dev_scores.npz"))}; s2 = rewrite(exp / "dev_receipt.json", r2)
        d2s = rewrite(R / "decision.json", {**dec, "export_receipt_sha256": s2})
        fails(lambda: go(decision_sha=d2s, ot_export_receipt_sha=s2), 7); od = R / "output" / ("c%d" % case[0])
        check((od / "incumbent_reproduced.json").exists() and not (od / "result.json").exists())
        (exp / "dev_scores.npz").write_bytes(good); put(exp / "dev_receipt.json", rcpt); put(R / "decision.json", dec)
        # the lambda run records must equal the f7c0 inputs exactly
        tampered = {**inc_rec, "inputs": {**inc_rec["inputs"], "gate/plan": {"sha256": "0" * 64, "size": 1}}}
        s2 = rewrite(R / "inc_result.json", tampered)
        w2 = rewrite(R / "wave.json", {**wave, "incumbent_result_sha256": s2})
        a = SimpleNamespace(**{**base, "output_dir": str(R / "output" / "tamper")})
        fails(lambda: execute(a, parent=fake_parent, lambda_core=qf, pins={**fpins, "wave": w2, "result": s2}), 7)
        check(not (R / "output" / "tamper").exists())
        put(R / "inc_result.json", inc_rec); put(R / "wave.json", wave)
        res2, _ = go(); check(res2 == res)  # restored fixtures reproduce the same numbers
    attrs = {x.attr for x in ast.walk(ast.parse(Path(__file__).read_text(encoding="utf-8"))) if isinstance(x, ast.Attribute)}
    check(not any("submit" in a for a in attrs) and "to_csv" not in attrs and "torch" not in sys.modules)
    return {"self_test_passed": 1, "checks": checks, "actual_data": 0, "api_calls": 0}


def main(argv=None):
    class Parser(argparse.ArgumentParser):
        def error(self, message): raise Error(2)
    p = Parser(description=__doc__); sub = p.add_subparsers(dest="command", required=True); sub.add_parser("self-test")
    r = sub.add_parser("evaluate")
    for k in ("root", "large-run", "large-completion-sha", "large-decision", "large-decision-sha", "large-result", "global-result",
              "lambda-run", "lambda-completion-sha", "lambda-plan", "lambda-plan-sha", "lambda-decision", "lambda-decision-sha",
              "incumbent-result", "incumbent-top10", "incumbent-selection", "wave", "pilot-result", "pilot-completion",
              "ot-export", "ot-export-receipt-sha", "decision", "decision-sha", "output-dir"):
        r.add_argument("--" + k, required=True)
    r.add_argument("--max-seconds", type=float, default=3600.0)
    try:
        a = p.parse_args(argv)
        print(json.dumps(self_test() if a.command == "self-test" else execute(a), sort_keys=True), flush=True); return 0
    except BaseException as e:
        code = getattr(e, "code", 8); code = code if type(code) is int and 1 <= code <= 99 else 8
        print(json.dumps({"error": code}), flush=True); return code


if __name__ == "__main__": raise SystemExit(main())
