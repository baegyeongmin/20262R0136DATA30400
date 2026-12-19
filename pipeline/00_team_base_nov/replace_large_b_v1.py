"""ONE fixed CPU comparison: the Large-B DEV export REPLACES ONLY the Large terminal500 slot of the full 12-term 1502 recipe.

  python -B replace_large_b_v1.py evaluate --root R --large-run L --large-completion-sha S --large-decision D
      --large-decision-sha S --large-result R --global-result G --lambda-run LR --lambda-completion-sha S
      --lambda-plan P --lambda-plan-sha S --lambda-decision D --lambda-decision-sha S --incumbent-result F7C0.json
      --incumbent-top10 A71D.npz --incumbent-selection 7CF8.json --wave PM_FIXED_NEXT_WAVE_20261126.json
      --new-large-dir COLLECTED_LARGE_V2 --export DIR --export-receipt-sha S
      --decision DECISION.json --decision-sha S --output-dir R/output/NEW [--max-seconds 1800]
  python -B replace_large_b_v1.py self-test     (fabricated JSON/arrays; the REAL frozen afc fusion math)

PM delegation v3 cea24a61 (supersedes v2 3a2fec3b, v1 b19d9dab) branch conditional_large_B_original_DEV_export. Sibling append_partial_ot_v1.py d87f27a8 is imported by
SHA, unchanged: incumbent binding (wave 01fb -> 7cf8 -> f7c0 -> a71d), lambda-run binding and the FULL 1502 replay (top-10
BYTES + hits 1502), with the proof written BEFORE the new export is decoded. Admission: the sealed Large /2 completion
has promote_internal_only and int B - A >= 32 of 1600 and both terminals frozen (models_frozen.json) before validation.
Then the original 12 terms are rebuilt with tree = the frozen LambdaRank export (incumbent) and large = the NEW Large-B
export at the SAME frozen slot weight (2.0) / offset 30 / order; float32 frozen_sum; top-10. Strict hits > 1502; ties keep the incumbent.
No TEST, CSV, submission, grid or combination. Errors: 2 path/cap, 3 missing/schema, 4 exists/deadline,
6 non-finite, 7 integrity/replay/admission, 8 unexpected.
"""
from __future__ import annotations
import argparse, ast, hashlib, importlib.util, json, math, os, sys, tempfile, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
SIBLING = ("append_partial_ot_v1.py", "d87f27a857c2d005b222560c002873da3de4a8650b8858d25a97fb1a9b1cf5e5")
DELEGATION_SHA = "cea24a6102f0d9e977fa3211273545b5a92cc37f24fd9682ebca4aa6a0b59e65"  # v3 (supersedes v2 3a2f / v1 b19d; frozen slot10 weight 2.0)
LARGE_CORE_SHA = "b1873c163f53d454c0d08d47d3019669116652e8de43e3a4e6f8030fc81994df"
LARGE_RUN_REF = "pure30101/data304-catalog-identity-large-20261130/2"
NAME = "large_b_replacement"
# ---- export ABI (final-research Large-B exporter; set at its freeze)
EXPORT = ("gpu_catalog_large_b_dev_export_v1.py", "358099e97cf2a5506a59512335ae09c35d0296ce012239f4486855322a3c2f0a")
EXPORT_RECEIPT_KIND = "catalog_large_b_dev_export_receipt_v1"
REPLAY_KIND = "catalog_large_internal_replay_v1"
SCORING_KIND = "catalog_large_b_scoring_v1"


def _pinned(pair, alias):
    p = ROOT / pair[0]
    if hashlib.sha256(p.read_bytes()).hexdigest() != pair[1]: raise SystemExit('{"error":7}')
    spec = importlib.util.spec_from_file_location(alias, p); mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod; spec.loader.exec_module(mod)
    if hashlib.sha256(p.read_bytes()).hexdigest() != pair[1]: raise SystemExit('{"error":7}')
    return mod


sib = _pinned(SIBLING, "large_b_replace_frozen_sibling")
ap, lt, fr = sib.ap, sib.lt, sib.fr
need, Error, sha, verify, read, subset, typed_equal, hex64 = sib.need, sib.Error, sib.sha, sib.verify, sib.read, sib.subset, sib.typed_equal, sib.hex64
INCUMBENT_HITS, PINS = sib.INCUMBENT_HITS, sib.PINS
RULE = "strictly_greater_than_1502_ties_keep_incumbent_replace_large_slot_only"
need(list(lt.ORDER).index("large") == 10 and lt.WEIGHTS["large"] == 2.0)  # the slot keeps its EXACT frozen recipe weight (2.0) and order


def canon(v): return json.dumps(v, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def check_decision(d, w, receipt_sha, export_sha):
    subset(d, {"version": 1, "kind": "large_b_global_replacement_decision_v1", "signed_by": "PM", "delegation_sha256": DELEGATION_SHA,
        "wave_sha256": sib.WAVE_SHA, "incumbent_selection_sha256": w["incumbent_selection_sha256"], "incumbent_result_sha256": w["incumbent_result_sha256"],
        "incumbent_hits": INCUMBENT_HITS, "large_core_sha256": LARGE_CORE_SHA, "large_run_reference": LARGE_RUN_REF,
        "export_source_sha256": export_sha, "export_receipt_sha256": receipt_sha, "replaced_slot": "large", "weight": 2.0, "offset": 30,
        "sum_dtype": "float32", "configurations": 1, "rule": RULE, "metrics_seen_before_declaration": False, "candidate_combinations": False,
        "weight_grid": False, "original_dev_checkpoint_selection": False, "test_used": False, "csv_created": False, "automatic_submission": False})
    need(hex64(d.get("large_completion_sha256")) and hex64(d.get("models_frozen_sha256")))


def check_admission(comp, frozen, frozen_record, d):
    """Sealed Large /2: B - A >= 32 (int) on internal 1600; both terminals frozen BEFORE validation (models_frozen)."""
    subset(comp, {"version": 1, "kind": "catalog_identity_large_paired_complete_v1", "complete": True, "promote_internal_only": True,
        "comparison_axis": "catalog_ssl_curriculum_including_782_extra_updates", "dev_used": False, "test_used": False, "audit_used": False})
    subset(comp["identity"], {"source_sha256": LARGE_CORE_SHA})
    a10, b10 = comp["metrics"]["a"]["hits10"], comp["metrics"]["b"]["hits10"]
    need(type(a10) is int and type(b10) is int and 0 <= a10 <= 1600 and 0 <= b10 <= 1600 and b10 - a10 >= 32)
    f = comp["files"]
    need(all(n in f for n in ("b_terminal.pt", "a_terminal.pt", "b_anchors.npy", "b_internal_top200.npz", "a_internal_top200.npz", "models_frozen.json")))
    need(f["models_frozen.json"] == frozen_record and frozen_record["sha256"] == d["models_frozen_sha256"])
    subset(frozen, {"validation_used": False}); need(frozen["identity"] == comp["identity"])
    need(frozen["models"] == {"a_terminal.pt": f["a_terminal.pt"], "b_terminal.pt": f["b_terminal.pt"]})
    return {"a_hits10": a10, "b_hits10": b10, "b_minus_a": b10 - a10}


def check_receipt(r, d, comp, proof_record, scores_record, export_sha):
    f = comp["files"]
    subset(r, {"version": 1, "kind": EXPORT_RECEIPT_KIND, "source_sha256": export_sha, "split": "dev", "completion_sha256": d["large_completion_sha256"],
        "checkpoint_sha256": f["b_terminal.pt"]["sha256"], "replay_proof_sha256": proof_record["sha256"], "file": scores_record,
        "rows": 2000, "pool_width": 600, "training": False, "dev_gold_read": False, "quality_seen": False, "csv_created": False, "test_used": False, "complete": True})
    need(hex64(r["model_sha256"]) and r["model_sha256"] == r["scoring_config_sha256"])
    i = r["inputs"]; need(i["b_terminal"]["sha256"] == f["b_terminal.pt"]["sha256"] and i["b_anchors"]["sha256"] == f["b_anchors.npy"]["sha256"])
    need(i["native_dev_pool"] == {"sha256": sib.NATIVE_DEV_POOL_SHA, "size": 4856512})


def check_replay(p, r, comp):
    """BOTH internal-1600 top-200 replays were bit-exact BEFORE any DEV read."""
    subset(p, {"kind": REPLAY_KIND, "rows": 1600, "top": 200, "export_arm": "b", "dev_opened": False}); need(set(p["arms"]) == {"a", "b"})
    for arm in ("a", "b"): subset(p["arms"][arm], {"top200_bit_equal": True, "top200_sha256": comp["files"][arm + "_internal_top200.npz"]["sha256"]})


def check_export(z, receipt, native, ids, b_terminal_sha):
    need(set(z) == sib.EXPORT_KEYS, 3)
    p, s = z["pool"], z["scores"]
    need(p.dtype == np.int32 and p.shape == native.shape and np.array_equal(p, native))
    valid = lt.validate_pool(p, len(ids), native.shape[1], at_least=lt.K)
    need(s.dtype == np.float32 and s.shape == p.shape and bool(np.isfinite(s[valid]).all()), 6); need(bool(np.isneginf(s[~valid]).all()), 6)
    need(z["query_ids"].dtype.kind in "US" and z["query_ids"].tolist() == ids.tolist())
    raw = str(z["scoring_config_json"]).encode("utf-8"); cfg = json.loads(raw)
    need(type(cfg) is dict and canon(cfg) == raw and cfg.get("kind") == SCORING_KIND and cfg.get("b_terminal_sha256") == b_terminal_sha)
    need(not ({"split", "dev_pool", "decision_sha256", "completion_sha256", "replay_proof_sha256", "query_ids"} & set(cfg)))
    need(str(z["model_sha256"]) == hashlib.sha256(raw).hexdigest() == receipt["scoring_config_sha256"] == receipt["model_sha256"])
    need(str(z["checkpoint_sha256"]) == b_terminal_sha == receipt["checkpoint_sha256"])
    need(typed_equal(json.loads(str(z["data_hashes_json"])), fr.DATA_HASHES))
    return p, s


def replace_large(math_fns, inputs, load_gate, new_pool, new_scores):
    """Original 12 terms; tree = frozen LambdaRank (incumbent); large := NEW Large-B; full float32 re-sum."""
    terms = lt.component_terms(math_fns, inputs["pool"], inputs["ranks"], inputs["sources"])
    terms["large"] = math_fns["align"](inputs["pool"], new_pool, math_fns["source_rrf"](new_pool, new_scores))
    gp, gs = load_gate(); terms["tree"] = math_fns["align"](inputs["pool"], gp, math_fns["source_rrf"](gp, gs))
    running = lt.frozen_sum(terms); need(running.dtype == np.float32 and bool(np.isfinite(running).all()), 6)
    return lt.top_k(math_fns, inputs["pool"], running)


def compare(incumbent_top, top, gold):
    a, b = (incumbent_top == gold[:, None]).any(1), (top == gold[:, None]).any(1)
    d = {"incumbent_hits": int(a.sum()), "new_hits": int(b.sum()), "wins": int((~a & b).sum()), "losses": int((a & ~b).sum()),
        "both_hit": int((a & b).sum()), "both_miss": int((~a & ~b).sum())}
    need(d["new_hits"] - d["incumbent_hits"] == d["wins"] - d["losses"]); return d


def execute(args, *, parent=None, lambda_core=None, pins=None, export_sha=None, export_path=None):
    pins = pins or PINS; hits, pstar = pins["hits"], pins["pstar"]; export_sha = export_sha or EXPORT[1]; need(hex64(export_sha), 3)
    need(type(args.max_seconds) in (int, float) and math.isfinite(args.max_seconds) and 0 < args.max_seconds <= 1800, 2)
    deadline = time.monotonic() + args.max_seconds
    def clock(): need(time.monotonic() < deadline, 4)
    out, root = Path(args.output_dir).absolute(), Path(args.root).resolve()
    need(not out.exists() and not any(p.is_symlink() for p in (out, *out.parents)), 4)
    need(out.resolve().is_relative_to(root / "output") and out.resolve() != root / "output", 2)
    self_sha = sha(__file__); t = ap.Inputs()
    t.add("source/self", __file__, self_sha); t.add("source/sibling", ROOT / SIBLING[0], SIBLING[1])
    t.add("source/parent_adapter", ROOT / sib.PARENT_ADAPTER[0], sib.PARENT_ADAPTER[1]); t.add("source/lambda", ROOT / sib.LAMBDA[0], sib.LAMBDA[1])
    t.add("source/large_core", ROOT / "gpu_catalog_identity_large_pilot_v1.py", LARGE_CORE_SHA); t.add("source/export", export_path or ROOT / EXPORT[0], export_sha)
    wave = read(t.add("wave", args.wave, pins["wave"])); sib.check_wave(wave); need(wave["incumbent_result_sha256"] == pins["result"])
    d = read(t.add("decision", args.decision, args.decision_sha)); check_decision(d, wave, args.export_receipt_sha, export_sha)
    ld = Path(args.new_large_dir)
    comp = read(t.add("large_b/completion.json", ld / "completion.json", d["large_completion_sha256"]))
    frozen = read(t.add("large_b/models_frozen.json", ld / "models_frozen.json", d["models_frozen_sha256"]))
    gate = check_admission(comp, frozen, t.records["large_b/models_frozen.json"], d)
    ex = Path(args.export)
    receipt = read(t.add("export/dev_receipt.json", ex / "dev_receipt.json", args.export_receipt_sha))
    proof = read(t.add("export/replay_proof.json", ex / "replay_proof.json", receipt["replay_proof_sha256"]))
    t.add("export/dev_scores.npz", ex / "dev_scores.npz", receipt["file"]["sha256"])  # bytes hashed only
    check_receipt(receipt, d, comp, t.records["export/replay_proof.json"], t.records["export/dev_scores.npz"], export_sha); check_replay(proof, receipt, comp)
    sib.check_selection(read(t.add("incumbent/selection", args.incumbent_selection, wave["incumbent_selection_sha256"])), wave["incumbent_result_sha256"])
    inc = read(t.add("incumbent/result", args.incumbent_result, wave["incumbent_result_sha256"]))
    t.add("incumbent/top10", args.incumbent_top10, pins["top10"]["sha256"]); need(t.records["incumbent/top10"] == pins["top10"])
    sib.check_incumbent(inc, t.records["incumbent/top10"], args.lambda_decision_sha); clock()
    qf = lambda_core or sib.load_pinned(sib.LAMBDA, "large_b_replace_frozen_lambda")
    math_fns, inputs, load_large, native = (parent or ap.load_parent)(args, t)
    need(t.records["native_pool"]["sha256"] == pins["native"])
    load_gate = sib.bind_lambda(t, args, qf, inputs, inc); clock()
    identity = {"source_sha256": self_sha, "sibling_sha256": SIBLING[1], "export_source_sha256": export_sha, "large_core_sha256": LARGE_CORE_SHA,
        "delegation_sha256": DELEGATION_SHA, "decision_sha256": args.decision_sha, "incumbent_result_sha256": wave["incumbent_result_sha256"],
        "large_completion_sha256": d["large_completion_sha256"], "export_receipt_sha256": args.export_receipt_sha}
    out.mkdir(parents=True)
    ap.write_new(out / "attempt.json", {"kind": "large_b_replacement_attempt_v1", "identity": identity, "inputs": t.records, "admission": gate,
        "new_score_decoded": False, "metrics_computed": False})
    cache = {}
    def large():
        if "v" not in cache: cache["v"] = load_large()
        return cache["v"]
    _, top1502 = sib.replay_incumbent(math_fns, inputs, large, load_gate, t.paths["incumbent/top10"], hits, pstar)
    clock(); t.rehash()
    ap.write_new(out / "incumbent_reproduced.json", {"version": 1, "kind": "lambda_1502_reproduced_v1", "identity": identity,
        "incumbent_hits": INCUMBENT_HITS, "pstar_hits": 1500, "parent_top10_bit_equal": True, "incumbent_top10_bit_equal": True,
        "stored_top10": t.records["incumbent/top10"], "new_score_decoded": False})
    with np.load(t.paths["export/dev_scores.npz"], allow_pickle=False) as z:  # FIRST and only new-score decode
        npool, nsc = check_export({k: z[k] for k in z.files}, receipt, native, inputs["ids"], comp["files"]["b_terminal.pt"]["sha256"])
    top = replace_large(math_fns, inputs, load_gate, npool, nsc)
    diag = compare(top1502, top, inputs["gold"]); need(diag["incumbent_hits"] == hits); clock(); t.rehash()
    top_path = out / "replacement_dev_top10.npz"
    with top_path.open("xb") as f: np.savez_compressed(f, incumbent_1502=top1502, large_b_replacement=top); f.flush(); os.fsync(f.fileno())
    strict = diag["new_hits"] > diag["incumbent_hits"]
    result = {"version": 1, "kind": "large_b_replacement_dev_v1", "identity": identity, "inputs": t.records, "admission": gate,
        "incumbent_reproduced": verify(out / "incumbent_reproduced.json", sha(out / "incumbent_reproduced.json")),
        "diagnostics": {**diag, "strict_gain": strict, "reference": "reproduced_incumbent_1502"}, "strict_gain": strict,
        "winner": NAME if strict else None, "earliest_incumbent_on_ties": True, "term_order": list(lt.ORDER), "weights": lt.WEIGHTS,
        "replaced_slot": "large", "replacement_weight": lt.WEIGHTS["large"], "offset": 30, "sum_dtype": "float32", "configurations": 1,
        "weight_grid": False, "candidate_combinations": False, "selection_biased_dev": True, "test_used": False, "csv_created": False,
        "automatic_submission": False, "files": {top_path.name: verify(top_path, sha(top_path))}, "complete": True}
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
        except Exception as e: need(type(getattr(e, "code", None)) is int and (code is None or e.code == code), 99)
        else: need(False, 99)
        checks += 1
    wave_real = read(ROOT / "PM_FIXED_NEXT_WAVE_20261126.json"); sib.check_wave(wave_real)
    math_fns = fr.pure_math(ROOT / "gpu_late_fusion.py", lt.PINS["math"]); gen = np.random.default_rng(5)
    n, w = 4, 16; pool = np.tile(np.arange(w, dtype=np.int32), (n, 1)); gold = np.array([0, 5, 10, 15], np.int32)
    ranks = {k: np.tile(np.arange(w, dtype=np.int32), (n, 1)) for k in lt.ORDER[:3]}
    sources = {k: (pool, gen.normal(size=pool.shape).astype(np.float32)) for k in lt.ORDER[3:]}
    terms = lt.component_terms(math_fns, pool, ranks, sources); cached_top = lt.top_k(math_fns, pool, lt.frozen_sum(terms))
    ls = gen.normal(size=pool.shape).astype(np.float32); terms["large"] = math_fns["source_rrf"](pool, ls)
    parent_top = lt.top_k(math_fns, pool, lt.frozen_sum(terms))
    gs = gen.normal(size=pool.shape).astype(np.float32); terms["tree"] = math_fns["source_rrf"](pool, gs)
    inc_running = lt.frozen_sum(terms); inc_top = lt.top_k(math_fns, pool, inc_running)
    gold = gold.copy(); gold[0] = pool[0, np.argsort(-inc_running[0], kind="stable")[10]]  # incumbent near-miss (11th)
    oh, ph, ih = lt.hits(cached_top, gold), lt.hits(parent_top, gold), lt.hits(inc_top, gold)
    nb = np.where(pool == gold[:, None], 9., gen.normal(size=pool.shape)).astype(np.float32)  # NEW Large-B scores
    t2 = dict(terms); t2["large"] = math_fns["source_rrf"](pool, nb); expect = lt.top_k(math_fns, pool, lt.frozen_sum(t2)); eh = lt.hits(expect, gold)
    check(eh > ih and t2["tree"] is terms["tree"])  # only the large slot differs; strict-gain branch exercised
    ids = np.array(["d%d" % i for i in range(n)])
    inp = dict(pool=pool, ranks=ranks, sources=sources, gold=gold, cached_top=cached_top, parent_top=parent_top, ids=ids)
    with tempfile.TemporaryDirectory(prefix="large_b_replace_fake_") as td:
        R = Path(td); (R / "output").mkdir(); run = R / "lrun"; run.mkdir(); ld = R / "large_v2"; ld.mkdir(); ex = R / "export"; ex.mkdir(); src = R / "src"; src.mkdir()
        def put(p, v): Path(p).write_bytes(canon(v)); return verify(p, sha(p))
        def rewrite(p, obj): put(p, obj); return sha(p)
        stored = R / "inc_top10.npz"; np.savez(stored, parent=parent_top, query_family_lambdarank=inc_top)
        put(run / "model_frozen.json", {"fake": "frozen"}); (run / "terminal.pt").write_bytes(b"fake-terminal"); np.savez(run / "dev_scores.npz", pool=pool, scores=gs)
        lplan, ldec = R / "lplan.json", R / "ldec.json"; pr = put(lplan, {"plan": "fake"}); dr = put(ldec, {"decision": "fake"})
        align = {"dev_order_sha256": fr.fingerprint(ids.tolist()), "catalog_order_sha256": lt.CANONICAL_CATALOG_SHA}
        lcomp = {"model_frozen_sha256": sha(run / "model_frozen.json"), "model": verify(run / "terminal.pt", sha(run / "terminal.pt")),
            "files": {"dev_scores.npz": verify(run / "dev_scores.npz", sha(run / "dev_scores.npz"))},
            "identity": {"plan_sha256": pr["sha256"], "frame_sha256": "e" * 64, "summaries_sha256": "f" * 64, "alignment": align}}
        cr = put(run / "completion.json", lcomp); qcalls = []
        qf = SimpleNamespace(check_completion=lambda c, f: qcalls.append("completion"), check_plan=lambda *a: qcalls.append("plan"),
            check_decision=lambda *a: qcalls.append("decision"), check_gate_export=lambda z, c, p, al, dh: (qcalls.append("gate"), (z["pool"], z["scores"]))[1])
        inc_rec = {"version": 1, "kind": "query_family_lambdarank_replacement_dev_v1", "source_sha256": sib.LAMBDA[1], "complete": True,
            "parent_reproduced": True, "parent_top10_bit_equal": True, "strict_gain": True, "configurations": 1, "sum_dtype": "float32",
            "original_ltr_slot": "tree", "replacement_weight": 1.0, "offset": 30, "decision_sha256": dr["sha256"], "test_used": False, "csv_created": False,
            "diagnostics": {"parent_hits": 1500, "new_hits": 1502, "strict_gain": True}, "files": {"replacement_dev_top10.npz": verify(stored, sha(stored))},
            "inputs": {"gate/completion.json": cr, "gate/model_frozen.json": verify(run / "model_frozen.json", sha(run / "model_frozen.json")),
                "gate/plan": pr, "gate/terminal.pt": lcomp["model"], "gate/dev_scores.npz": lcomp["files"]["dev_scores.npz"], "gate/decision": dr}}
        ir = put(R / "inc_result.json", inc_rec)
        sr = put(R / "selection.json", {"version": 1, "kind": "fixed_lambda_comparison_result_v1", "signed_by": "PM", "complete": True, "candidate_result_sha256": ir["sha256"], "test_used": False})
        wave = {**wave_real, "incumbent_selection_sha256": sr["sha256"], "incumbent_result_sha256": ir["sha256"]}; wr = put(R / "wave.json", wave)
        # sealed Large /2 collection (fabricated records only)
        recs = {n: {"sha256": c * 64, "size": 9} for n, c in (("a_terminal.pt", "1"), ("b_terminal.pt", "2"), ("b_anchors.npy", "3"), ("a_internal_top200.npz", "4"), ("b_internal_top200.npz", "5"))}
        ident = {"source_sha256": LARGE_CORE_SHA, "kind": "fabricated"}
        mfr = put(ld / "models_frozen.json", {"identity": ident, "validation_used": False, "models": {k: recs[k] for k in ("a_terminal.pt", "b_terminal.pt")}})
        lcomp2 = {"version": 1, "kind": "catalog_identity_large_paired_complete_v1", "identity": ident, "complete": True, "promote_internal_only": True,
            "comparison_axis": "catalog_ssl_curriculum_including_782_extra_updates", "metrics": {"a": {"hits10": 1000}, "b": {"hits10": 1040}},
            "dev_used": False, "test_used": False, "audit_used": False, "files": {**recs, "models_frozen.json": mfr}}
        lcr = put(ld / "completion.json", lcomp2)
        # Large-B export (fabricated per the 88193d1b-style 7-key ABI)
        srcx = src / EXPORT[0]; srcx.write_bytes(b"# fabricated exporter source\n"); xs = sha(srcx)
        cfg = {"version": 1, "kind": SCORING_KIND, "b_terminal_sha256": recs["b_terminal.pt"]["sha256"], "b_anchors_sha256": recs["b_anchors.npy"]["sha256"]}
        raw = canon(cfg).decode(); model = hashlib.sha256(raw.encode()).hexdigest()
        def write_scores(**over):
            vals = dict(pool=pool, scores=nb, query_ids=ids, checkpoint_sha256=np.array(recs["b_terminal.pt"]["sha256"]), model_sha256=np.array(model),
                scoring_config_json=np.array(raw), data_hashes_json=np.array(canon(fr.DATA_HASHES).decode())); vals.update(over)
            (ex / "dev_scores.npz").unlink(missing_ok=True); np.savez(ex / "dev_scores.npz", **vals); return verify(ex / "dev_scores.npz", sha(ex / "dev_scores.npz"))
        srec = write_scores()
        prf = {"kind": REPLAY_KIND, "rows": 1600, "top": 200, "export_arm": "b", "dev_opened": False,
            "arms": {arm: {"top200_bit_equal": True, "top200_sha256": recs[arm + "_internal_top200.npz"]["sha256"]} for arm in ("a", "b")}}
        prec = put(ex / "replay_proof.json", prf)
        rcpt = {"version": 1, "kind": EXPORT_RECEIPT_KIND, "source_sha256": xs, "split": "dev", "completion_sha256": lcr["sha256"],
            "checkpoint_sha256": recs["b_terminal.pt"]["sha256"], "model_sha256": model, "scoring_config_sha256": model, "replay_proof_sha256": prec["sha256"],
            "file": srec, "inputs": {"b_terminal": recs["b_terminal.pt"], "b_anchors": recs["b_anchors.npy"], "native_dev_pool": {"sha256": sib.NATIVE_DEV_POOL_SHA, "size": 4856512}},
            "rows": 2000, "pool_width": 600, "training": False, "dev_gold_read": False, "quality_seen": False, "csv_created": False, "test_used": False, "complete": True}
        rr = put(ex / "dev_receipt.json", rcpt)
        dec = {"version": 1, "kind": "large_b_global_replacement_decision_v1", "signed_by": "PM", "delegation_sha256": DELEGATION_SHA, "wave_sha256": sib.WAVE_SHA,
            "incumbent_selection_sha256": sr["sha256"], "incumbent_result_sha256": ir["sha256"], "incumbent_hits": 1502, "large_core_sha256": LARGE_CORE_SHA,
            "large_run_reference": LARGE_RUN_REF, "export_source_sha256": xs, "export_receipt_sha256": rr["sha256"], "large_completion_sha256": lcr["sha256"],
            "models_frozen_sha256": mfr["sha256"], "replaced_slot": "large", "weight": 2.0, "offset": 30, "sum_dtype": "float32", "configurations": 1, "rule": RULE,
            "metrics_seen_before_declaration": False, "candidate_combinations": False, "weight_grid": False, "original_dev_checkpoint_selection": False,
            "test_used": False, "csv_created": False, "automatic_submission": False}
        decr = put(R / "decision.json", dec)
        nat_file = R / "native.npz"; np.savez(nat_file, pool=pool)
        fpins = {"wave": wr["sha256"], "native": sha(nat_file), "result": ir["sha256"], "top10": verify(stored, sha(stored)), "hits": ih, "pstar": (oh, ph)}
        pcalls = []
        def fake_parent(a, t): pcalls.append(1); t.add("native_pool", nat_file, sha(nat_file)); return math_fns, inp, (lambda: (pool, ls)), pool
        base = dict(root=str(R), large_run="x", large_completion_sha="x", large_decision="x", large_decision_sha="x", large_result="x", global_result="x",
            lambda_run=str(run), lambda_completion_sha=cr["sha256"], lambda_plan=str(lplan), lambda_plan_sha=pr["sha256"], lambda_decision=str(ldec),
            lambda_decision_sha=dr["sha256"], incumbent_result=str(R / "inc_result.json"), incumbent_top10=str(stored), incumbent_selection=str(R / "selection.json"),
            wave=str(R / "wave.json"), new_large_dir=str(ld), export=str(ex), export_receipt_sha=rr["sha256"], decision=str(R / "decision.json"),
            decision_sha=decr["sha256"], max_seconds=1800.0)
        case = [0]
        def go(**over):
            case[0] += 1; a = SimpleNamespace(**{**base, "output_dir": str(R / "output" / ("c%d" % case[0])), **over}); qcalls.clear(); pcalls.clear()
            return execute(a, parent=fake_parent, lambda_core=qf, pins=fpins, export_sha=xs, export_path=srcx), Path(a.output_dir)
        try:
            res, o = go()
            check(res["complete"] == 1 and res["candidate_hits"] == eh and res["strict_gain"] == 1 and res["incumbent_hits"] == 1502)
            check(qcalls == ["completion", "plan", "decision", "gate", "gate"] and pcalls == [1])  # lambda gate re-validated for the candidate rebuild
            got = read(o / "result.json"); check(got["replaced_slot"] == "large" and got["admission"]["b_minus_a"] == 40 and got["winner"] == NAME)
            with np.load(o / "replacement_dev_top10.npz") as z: check(np.array_equal(z["incumbent_1502"], inc_top) and np.array_equal(z["large_b_replacement"], expect))
            fails(lambda: go(output_dir=str(o)), 4)
            def no_proof(**over):
                nonlocal checks
                try: go(**over)
                except Exception as e: need(type(getattr(e, "code", None)) is int, 99)
                else: need(False, 99)
                od = R / "output" / ("c%d" % case[0]); need(not (od / "incumbent_reproduced.json").exists() and not (od / "result.json").exists(), 99); checks += 1
            no_proof(decision_sha="0" * 64); no_proof(max_seconds=1801.0)
            for c2 in ({**lcomp2, "metrics": {"a": {"hits10": 1000}, "b": {"hits10": 1031}}}, {**lcomp2, "promote_internal_only": False},
                    {**lcomp2, "metrics": {"a": {"hits10": 1000}, "b": {"hits10": 1040.0}}}, {**lcomp2, "dev_used": True}, {**lcomp2, "identity": {**ident, "source_sha256": "0" * 64}}):
                no_proof(decision_sha=rewrite(R / "decision.json", {**dec, "large_completion_sha256": rewrite(ld / "completion.json", c2)}))
            put(ld / "completion.json", lcomp2); put(R / "decision.json", dec)
            for k, v in (("replaced_slot", "tree"), ("weight", 1.0), ("weight", 2), ("offset", 31), ("delegation_sha256", "0" * 64), ("rule", "ge"), ("test_used", True), ("export_source_sha256", "0" * 64)):
                no_proof(decision_sha=rewrite(R / "decision.json", {**dec, k: v}))
            put(R / "decision.json", dec)
            for p2 in ({**prf, "arms": {**prf["arms"], "a": {**prf["arms"]["a"], "top200_bit_equal": False}}}, {**prf, "dev_opened": True},
                    {**prf, "arms": {**prf["arms"], "b": {**prf["arms"]["b"], "top200_sha256": "0" * 64}}}, {**prf, "arms": {"b": prf["arms"]["b"]}}):
                s2 = rewrite(ex / "replay_proof.json", p2); r2 = rewrite(ex / "dev_receipt.json", {**rcpt, "replay_proof_sha256": s2})
                no_proof(decision_sha=rewrite(R / "decision.json", {**dec, "export_receipt_sha256": r2}), export_receipt_sha=r2)
            put(ex / "replay_proof.json", prf); put(ex / "dev_receipt.json", rcpt); put(R / "decision.json", dec)
            # an export ABI break after a good replay: the proof exists, the result does not
            r2 = rewrite(ex / "dev_receipt.json", {**rcpt, "file": write_scores(checkpoint_sha256=np.array("0" * 64))})
            fails(lambda: go(decision_sha=rewrite(R / "decision.json", {**dec, "export_receipt_sha256": r2}), export_receipt_sha=r2), 7)
            od = R / "output" / ("c%d" % case[0]); check((od / "incumbent_reproduced.json").exists() and not (od / "result.json").exists())
            write_scores(); put(ex / "dev_receipt.json", rcpt); put(R / "decision.json", dec)
            res2, _ = go(); check(res2 == res)
        finally:
            pass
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
              "incumbent-result", "incumbent-top10", "incumbent-selection", "wave", "new-large-dir", "export", "export-receipt-sha",
              "decision", "decision-sha", "output-dir"):
        r.add_argument("--" + k, required=True)
    r.add_argument("--max-seconds", type=float, default=1800.0)
    try:
        a = p.parse_args(argv)
        print(json.dumps(self_test() if a.command == "self-test" else execute(a), sort_keys=True), flush=True); return 0
    except BaseException as e:
        code = getattr(e, "code", 8); code = code if type(code) is int and 1 <= code <= 99 else 8
        print(json.dumps({"error": code}), flush=True); return code


if __name__ == "__main__": raise SystemExit(main())
