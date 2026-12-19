"""Two fixed protected-warm DEV replacements; no TEST, CSV, API or model load.

evaluate: same historical parent/Lambda CLI as consumer160658, plus
 --pair-dir D --collection-receipt J --collection-receipt-sha H
 --predeclaration J --decision J --decision-sha H --output-dir ROOT/output/NEW.

Reproduce public-parent1500 and global-incumbent1502 BOTH top10 BYTES before
decoding EITHER new C/F score export. Each candidate changes only Large at
slot10/weight2/offset30 in the ORIGINAL public TREE twelve-term FP32 sum.
Earliest maximum(parent1500,c,f), promotion ONLY strictly above1502; otherwise
the existing global incumbent stays. No original-DEV choices inside the GPU
producer, new weight search, Lambda candidate recipe or public tuning.
"""
from __future__ import annotations
import argparse, ast, copy, hashlib, importlib.util, json, math, os, sys, tempfile, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
PARENT = ("replace_incumbent_catalog_objective_f_v1.py", "160658f8d482495c9bcd1c656da258b9dc8e4d3c395371e95bd9873fc5560ca4")
PRODUCER = ("gpu_protected_warm_objective_pair_v1.py", "b426980e1ccbb0533996c343cc217e9f74cf1d3828a08a97160a9fd3d6c0aabb")
PREDECLARATION_SHA = "d43386b2a6418f0debaaa2ef7c0873d36094f838d6a4997eab6fa53393a86db5"
ORDER = ("parent", "c", "f")
RULE = "earliest_max_parent_c_f_promote_strictly_above_1502"
DATA_HASHES = {"catalog.json": "8862de3da0ad211eae04beff4dfeecabbc4ba68a346e014b63670bb9362f440d",
    "train_gold.json": "8802f520f524f430ab796fc15ab14bb6acc6f6d0c414573faf5258798df4c80c"}


def load_parent():
    path = ROOT / PARENT[0]
    if hashlib.sha256(path.read_bytes()).hexdigest() != PARENT[1]: raise SystemExit('{"error":7}')
    spec = importlib.util.spec_from_file_location("protected_warm_frozen_replay_helpers", path)
    m = importlib.util.module_from_spec(spec); sys.modules[spec.name] = m; spec.loader.exec_module(m)
    if hashlib.sha256(path.read_bytes()).hexdigest() != PARENT[1]: raise SystemExit('{"error":7}')
    return m


old = load_parent()
sib, ap, lt, fr = old.sib, old.ap, old.lt, old.fr
need, Error, sha, verify, read, subset, typed_equal, hex64, canon = old.need, old.Error, old.sha, old.verify, old.read, old.subset, old.typed_equal, old.hex64, old.canon


def check_predeclaration(p):
    subset(p, {"version": 1, "kind": "protected_warm_objective_pair_predeclaration_v1", "signed_by": "PM",
        "known_global_dev_hits": 1502, "known_public_recipe_dev_hits": 1500,
        "new_candidate_dev_metrics_seen": False, "new_training_started": False, "test_used": False, "audit_used": False,
        "parent_adapter_sha256": "f7771b448d120a1135db03d0e88b8bf8d4d121b3f78cb9f9d5bbbe2755d5a5a4",
        "parent_completion_sha256": "7f549c85f595dd21856ec2752d42a25f075f7329c21582b4d1fc923d1f5fe76e",
        "base_warm_sha256": "4a57d5327132021533fc3cb80d70c5e2ebf4105595ed4a844873ee46b933bb12",
        "anchors_sha256": "9ff9d9f555c8d74ed11b27fef235d4de79578a8c3c749ee7604e13425f6b15c7",
        "native_dev_pool_sha256": sib.NATIVE_DEV_POOL_SHA})
    subset(p["science"], {"arms": ["c", "f"], "candidate_configurations": 2, "batch": 32, "updates_each": 250,
        "c_bank_positions": 256, "f_bank_rows": 50000, "same_rows_and_negative_draw_trace": True,
        "both_terminals_before_original_dev": True, "no_dev_selection_inside_gpu_core": True,
        "native_pool_width": 600, "original_dev_rows": 2000, "test_or_public_tuning": False,
        "internal_holdout_claim": False, "parent_already_trained_fit16000": True})


def check_decision(d, p, source_sha, completion_sha, collection_sha):
    subset(d, {"version": 1, "kind": "protected_warm_pair_evaluation_decision_v1", "signed_by": "PM",
        "consumer_source_sha256": source_sha, "predeclaration_sha256": PREDECLARATION_SHA,
        "producer_source_sha256": PRODUCER[1], "completion_sha256": completion_sha,
        "collection_receipt_sha256": collection_sha, "allow_quality_release": True,
        "candidate_configurations": 2, "order": list(ORDER), "public_parent_hits": 1500, "incumbent_hits": 1502,
        "slot": "large", "index": 10, "weight": 2.0, "offset": 30, "tree": "original_public_tree", "rule": RULE,
        "new_candidate_dev_metrics_seen_before_declaration": False, "test_used": False, "audit_used": False, "public_tuning": False})
    need(all(hex64(d.get(k)) for k in ("completion_sha256", "models_frozen_sha256", "collection_receipt_sha256")))


def select(hits):
    need(set(hits) == set(ORDER) and all(type(hits[m]) is int and 0 <= hits[m] <= 2000 for m in ORDER))
    selected = max(ORDER, key=lambda m: hits[m]); strict = hits[selected] > 1502
    return {"selected_arm": selected, "selected_hits": hits[selected], "strict_gain": strict,
        "winner": selected if strict else None, "kept_existing_global_incumbent": not strict, "tie_order": list(ORDER)}


def replay_then_decode(math_fns, inputs, large, gate, stored, proof_writer, decoders, hits=1502, pstar=(1493, 1500)):
    need(set(decoders) == {"c", "f"})
    _, incumbent = sib.replay_incumbent(math_fns, inputs, large, gate, stored, hits, pstar)
    proof_writer()  # MUST succeed durably before either callback can open a new NPZ
    tops = {}
    for arm in ("c", "f"):
        pool, scores = decoders[arm]()
        tops[arm] = old.replace_public_large(math_fns, inputs, pool, scores)
    return inputs["parent_top"], incumbent, tops


def check_export(z, receipt, native, ids, cfg):
    # Producer b426 truthfully exports757b DATA_SHA (catalog/train ONLY).
    # Do not import the old F export's TEST-inclusive data-hash contract.
    need(set(z) == sib.EXPORT_KEYS, 3)
    pool, scores = z["pool"], z["scores"]
    need(pool.dtype == np.int32 and pool.shape == native.shape and np.array_equal(pool, native))
    valid = lt.validate_pool(pool, len(ids), native.shape[1], at_least=lt.K)
    need(scores.dtype == np.float32 and scores.shape == pool.shape and bool(np.isfinite(scores[valid]).all()), 6)
    need(bool(np.isneginf(scores[~valid]).all()), 6)
    need(z["query_ids"].dtype.kind in "US" and z["query_ids"].tolist() == ids.tolist())
    raw = str(z["scoring_config_json"]).encode("utf-8")
    need(raw == canon(cfg) and str(z["model_sha256"]) == hashlib.sha256(raw).hexdigest() == receipt["model_sha256"])
    need(str(z["checkpoint_sha256"]) == receipt["checkpoint_sha256"])
    need(typed_equal(json.loads(str(z["data_hashes_json"])), DATA_HASHES))
    return pool, scores


def producer_contract():
    """Frozen literal constants + pure config writer only, never a CUDA/model import."""
    need(hex64(PRODUCER[1]), 3); path = ROOT / PRODUCER[0]; verify(path, PRODUCER[1])
    names = {"CORE", "PREPARER", "COMPANION", "PREPARED_SHA", "PROTECTED_ADAPTER_SHA", "PROTECTED_COMPLETION_SHA",
        "MINED_FIT_SHA", "MINING_PROOF_SHA", "PROTECTED_DEV_SCORES_SHA", "PREDECLARATION_SHA",
        "NATIVE_DEV_POOL_SHA", "PROTECTED_KERNEL", "PROTECTED_DEV_RESULT_SHA", "CONFIG"}
    nodes = []
    for node in ast.parse(path.read_text(encoding="utf-8-sig")).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id in names:
            nodes.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name == "scoring_config": nodes.append(node)
    scope = {"__builtins__": {}}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), scope)
    need(names <= set(scope) and callable(scope.get("scoring_config")), 3)
    verify(path, PRODUCER[1]); return scope


def check_pair(comp, frozen, p, contract, frozen_record):
    subset(comp, {"kind": "protected_warm_objective_pair_complete_v1", "version": 1, "complete": True,
        "source_sha256": PRODUCER[1], "protected_adapter_sha256": p["parent_adapter_sha256"], "both_terminals_frozen_before_dev": True,
        "matched_query_draw_trace": True, "equal_compute_claim": False, "internal_holdout_claim": False,
        "parent_saw_all_fit": True, "selection_biased_dev": True, "fixed_fusion_computed": False,
        "dev_gold_read": False, "dev_metrics_computed": False, "dev_checkpoint_selection": False, "test_used": False, "audit_used": False,
        "automatic_test": False, "automatic_public_submission": False})
    need("metrics" not in comp)
    identity = comp["identity"]
    subset(identity, {"source_sha256": PRODUCER[1], "core_sha256": contract["CORE"][1], "preparer_sha256": contract["PREPARER"][1],
        "protocol": contract["CONFIG"], "prepared_manifest_sha256": p["prepared_sha256"],
        "anchors_frozen": True, "protected_terminal500_start": True, "internal_holdout_claim": False, "gpus": 2})
    records = identity["inputs"]
    for k, digest in (("protected_adapter", p["parent_adapter_sha256"]), ("protected_completion", p["parent_completion_sha256"]),
            ("warm_state", p["base_warm_sha256"]), ("anchors", p["anchors_sha256"]), ("mined_fit", p["mined_fit_sha256"]), ("source", PRODUCER[1])):
        old.check_record(records[k]); need(records[k]["sha256"] == digest)
    need(records["anchors"]["size"] == 204800128 and records["warm_state"]["size"] == 1336496589)
    old.check_record(records["plan"])
    need(comp["plan_sha256"] == records["plan"]["sha256"])
    need(records["protected_dev_scores"]["sha256"] == contract["PROTECTED_DEV_SCORES_SHA"])
    need(records["mining_proof"]["sha256"] == contract["MINING_PROOF_SHA"])
    subset(identity["parent_identity"], {"code_sha256": contract["CORE"][1], "prepared_sha256": p["prepared_sha256"],
        "preparer_sha256": contract["PREPARER"][1], "warm_sha256": p["base_warm_sha256"], "anchors_sha256": p["anchors_sha256"]})
    identity_sha = hashlib.sha256(canon(identity)).hexdigest()
    need(comp["models_frozen"] == frozen_record == comp["files"]["models_frozen.json"])
    subset(frozen, {"identity_sha256": identity_sha, "dev_decoded": False, "protected_adapter": records["protected_adapter"]})
    need(frozen["models"] == {m: comp["files"][m + "_adapter_terminal.pt"] for m in ("c", "f")})
    need(typed_equal(frozen["stats"], comp["stats"]))
    for m, bank in (("c", 256), ("f", 50000)):
        stats = comp["stats"][m]; subset(stats, {"applied": 250, "bank_positions": bank, "unique_train_rows": 8000})
        need(type(stats["attempted"]) is int and type(stats["skipped"]) is int and stats["skipped"] >= 0 and stats["attempted"] == 250 + stats["skipped"])
        need(hex64(stats["batch_sequence_sha256"]))
    need(comp["stats"]["c"]["batch_sequence_sha256"] == comp["stats"]["f"]["batch_sequence_sha256"])
    subset(comp["recipe_export"], {"recipe": "original_public_full12_replace_only_large", "slot_index": 10,
        "large_weight": 2.0, "rrf_offset": 30, "sum_dtype": "float32", "lambda_tree_used": False})
    return identity_sha


def bind_pair(args, t, p, d):
    contract = producer_contract(); directory = Path(args.pair_dir)
    comp = read(t.add("pair/completion.json", directory / "completion.json", args.pair_completion_sha))
    frozen = read(t.add("pair/models_frozen.json", directory / "models_frozen.json", d["models_frozen_sha256"]))
    coll = read(t.add("pair/collection_receipt.json", args.collection_receipt, args.collection_receipt_sha))
    identity_sha = check_pair(comp, frozen, p, contract, t.records["pair/models_frozen.json"])
    subset(coll, {"complete": True})
    for name in ("completion.json", "models_frozen.json"):
        need(coll["files"][name] == t.records["pair/" + name])
    # Parity proof and final per-arm receipt schema are checked below against the
    # actual producer writer; no score payload may be decoded in this binding.
    check_protected_parity(args, t, comp, frozen, p, identity_sha)
    need(coll["files"]["parent_dev_parity.json"] == t.records["pair/parent_dev_parity.json"])
    exports = {}
    core = SimpleNamespace(MODEL="intfloat/e5-large-v2", REVISION="f169b11e22de13617baa190a028a32f3493550b6",
        WARM_SHA=p["base_warm_sha256"], ANCHORS_SHA=p["anchors_sha256"])
    cfg_args = SimpleNamespace(plan_sha=comp["identity"]["inputs"]["plan"]["sha256"])
    for arm in ("c", "f"):
        receipt_name, scores_name = arm + "_dev_receipt.json", arm + "_dev_scores.npz"
        receipt = read(t.add("pair/" + receipt_name, directory / receipt_name, comp["files"][receipt_name]["sha256"]))
        path = t.add("pair/" + scores_name, directory / scores_name, comp["files"][scores_name]["sha256"])
        for name in (receipt_name, scores_name):
            need(t.records["pair/" + name] == comp["files"][name] == coll["files"][name])
        terminal = frozen["models"][arm]
        cfg = contract["scoring_config"](PRODUCER[1], cfg_args, arm, terminal["sha256"], core)
        check_receipt(receipt, arm, comp, t.records["pair/models_frozen.json"], t.records["pair/" + scores_name], cfg, identity_sha)
        exports[arm] = path, receipt, cfg
    return exports, {"parent_adapter": comp["identity"]["inputs"]["protected_adapter"],
        "anchors": comp["identity"]["inputs"]["anchors"], "models": frozen["models"], "models_frozen": comp["models_frozen"],
        "matched_query_draw_trace": True, "both_terminals_before_original_dev": True}


def check_protected_parity(args, t, comp, frozen, p, identity_sha):
    rec = comp["parent_dev_parity"]; old.check_record(rec)
    path = t.add("pair/parent_dev_parity.json", Path(args.pair_dir) / "parent_dev_parity.json", rec["sha256"])
    need(t.records["pair/parent_dev_parity.json"] == rec == comp["files"]["parent_dev_parity.json"])
    check_parity(read(path), comp, identity_sha)


def check_parity(proof, comp, identity_sha):
    subset(proof, {"identity_sha256": identity_sha, "rows": 2000, "tolerance": 0.0001, "all_rows_verified": True,
        "models_frozen": comp["models_frozen"], "protected_dev_scores": comp["identity"]["inputs"]["protected_dev_scores"],
        "candidate_scores_exported": False, "dev_gold_read": False})
    error = proof["max_abs_score"]
    need(type(error) is float and math.isfinite(error) and 0 <= error <= 0.0001, 6)


def check_receipt(receipt, arm, comp, frozen_record, file_record, cfg, identity_sha):
    model = hashlib.sha256(canon(cfg)).hexdigest()
    subset(receipt, {"kind": "protected_warm_objective_dev_export_v1", "version": 1, "arm": arm,
        "source_sha256": PRODUCER[1], "scoring_config_sha256": model, "identity_sha256": identity_sha,
        "models_frozen": frozen_record, "checkpoint_sha256": comp["files"][arm + "_adapter_terminal.pt"]["sha256"],
        "model_sha256": model, "file": file_record, "rows": 2000, "pool_width": 600,
        "parent_dev_parity": comp["parent_dev_parity"], "dev_gold_read": False, "metrics_computed": False,
        "selection_biased_dev": True, "internal_holdout_claim": False, "test_used": False, "complete": True})
    need("metrics" not in receipt)
    subset(cfg, {"kind": "protected_warm_objective_scoring_v1", "version": 1, "source_sha256": PRODUCER[1],
        "arm": arm, "adapter_sha256": receipt["checkpoint_sha256"], "parent_adapter_sha256": comp["protected_adapter_sha256"],
        "continuation_updates": 250, "bank_positions": 256 if arm == "c" else 50000})
    need(not ({"split", "query_ids", "dev_pool", "gold"} & set(cfg)))


def execute(args):
    need(hex64(PRODUCER[1]), 3)
    need(type(args.max_seconds) in (int, float) and math.isfinite(args.max_seconds) and 0 < args.max_seconds <= 1800, 2)
    deadline = time.monotonic() + args.max_seconds
    def clock(): need(time.monotonic() < deadline, 4)
    out, root = Path(args.output_dir).absolute(), Path(args.root).resolve()
    need(not out.exists() and not any(x.is_symlink() for x in (out, *out.parents)), 4)
    need(out.resolve().is_relative_to(root / "output") and out.resolve() != root / "output", 2)
    t = ap.Inputs(); own = sha(__file__)
    for key, path, digest in (("self", Path(__file__), own), ("parent", ROOT / PARENT[0], PARENT[1]),
            ("producer", ROOT / PRODUCER[0], PRODUCER[1]), ("math_base", ROOT / old.BASE[0], old.BASE[1]),
            ("sibling", ROOT / old.base.SIBLING[0], old.base.SIBLING[1]),
            ("parent_adapter", ROOT / sib.PARENT_ADAPTER[0], sib.PARENT_ADAPTER[1]), ("lambda", ROOT / sib.LAMBDA[0], sib.LAMBDA[1])):
        t.add("source/" + key, path, digest)
    p = read(t.add("predeclaration", args.predeclaration, PREDECLARATION_SHA)); check_predeclaration(p)
    d = read(t.add("decision", args.decision, args.decision_sha))
    check_decision(d, p, own, args.pair_completion_sha, args.collection_receipt_sha)
    exports, provenance = bind_pair(args, t, p, d)  # metadata/raw bytes only, no candidate score decode
    # Historical wave verifies ONLY the comparison incumbent; not new experiment authority.
    wave = read(t.add("incumbent/wave", args.wave, sib.WAVE_SHA)); sib.check_wave(wave)
    sib.check_selection(read(t.add("incumbent/selection", args.incumbent_selection, wave["incumbent_selection_sha256"])), sib.INCUMBENT_RESULT_SHA)
    inc = read(t.add("incumbent/result", args.incumbent_result, sib.INCUMBENT_RESULT_SHA))
    t.add("incumbent/top10", args.incumbent_top10, sib.INCUMBENT_TOP10["sha256"])
    need(t.records["incumbent/top10"] == sib.INCUMBENT_TOP10)
    sib.check_incumbent(inc, t.records["incumbent/top10"], args.lambda_decision_sha)
    qf = sib.load_pinned(sib.LAMBDA, "protected_pair_replay_only_lambda")
    math_fns, inputs, loader, native = ap.load_parent(args, t)
    need(t.records["native_pool"]["sha256"] == p["native_dev_pool_sha256"])
    gate = sib.bind_lambda(t, args, qf, inputs, inc)
    identity = {"source_sha256": own, "producer_source_sha256": PRODUCER[1], "predeclaration_sha256": PREDECLARATION_SHA,
        "decision_sha256": args.decision_sha, "pair_completion_sha256": args.pair_completion_sha,
        "collection_receipt_sha256": args.collection_receipt_sha, "candidate_recipe": "original_public_tree_only_large_replaced"}
    out.mkdir(parents=True)
    ap.write_new(out / "attempt.json", {"identity": identity, "new_scores_decoded": False})
    cache = {}
    def large():
        if "v" not in cache: cache["v"] = loader()
        return cache["v"]
    def proof_writer():
        clock(); t.rehash()
        ap.write_new(out / "parents_reproduced.json", {"version": 1, "identity": identity, "public_parent_hits": 1500,
            "incumbent_hits": 1502, "public_top10_bit_equal": True, "incumbent_top10_bit_equal": True,
            "stored_top10": t.records["incumbent/top10"], "new_scores_decoded": False})
    def decoder(arm):
        def load():
            clock(); path, receipt, cfg = exports[arm]
            with np.load(path, allow_pickle=False) as z:
                return check_export({k: z[k] for k in z.files}, receipt, native, inputs["ids"], cfg)
        return load
    public, incumbent, tops = replay_then_decode(math_fns, inputs, large, gate, t.paths["incumbent/top10"], proof_writer,
        {m: decoder(m) for m in ("c", "f")})
    diagnostics = {m: old.base.compare(incumbent, tops[m], inputs["gold"]) for m in ("c", "f")}
    reference = {m: old.base.compare(public, tops[m], inputs["gold"]) for m in ("c", "f")}
    need(all(diagnostics[m]["incumbent_hits"] == 1502 and reference[m]["incumbent_hits"] == 1500 for m in ("c", "f")))
    selection = select({"parent": 1500, **{m: diagnostics[m]["new_hits"] for m in ("c", "f")}})
    clock(); t.rehash()
    target = out / "replacement_dev_top10.npz"
    with target.open("xb") as stream:
        np.savez_compressed(stream, public_parent_1500=public, incumbent_1502=incumbent, c=tops["c"], f=tops["f"])
        stream.flush(); os.fsync(stream.fileno())
    result = {"version": 1, "kind": "protected_warm_pair_replacement_dev_v1", "complete": True, "identity": identity,
        "inputs": t.records, "provenance": provenance, "diagnostics": diagnostics, "public_parent_diagnostics": reference,
        "selection": selection, "strict_gain": selection["strict_gain"], "winner": selection["winner"],
        "parents_reproduced": verify(out / "parents_reproduced.json", sha(out / "parents_reproduced.json")),
        "term_order": list(lt.ORDER), "weights": lt.WEIGHTS, "tree": "original_public_tree", "lambda_tree_used_in_candidates": False,
        "replacement_weight": 2.0, "slot_index": 10, "offset": 30, "sum_dtype": "float32", "configurations": 2,
        "candidate_combinations": False, "weight_grid": False, "selection_biased_dev": True,
        "test_used": False, "audit_used": False, "public_tuning": False, "csv_created": False, "automatic_submission": False,
        "files": {target.name: verify(target, sha(target))}}
    ap.write_new(out / "result.json", result)
    return {"complete": 1, "public_parent_hits": 1500, "incumbent_hits": 1502,
        "c_hits": diagnostics["c"]["new_hits"], "f_hits": diagnostics["f"]["new_hits"],
        "selected_arm": ORDER.index(selection["selected_arm"]), "strict_gain": int(selection["strict_gain"])}


def self_test():
    """Tiny fabricated arrays/JSON and frozen arithmetic; no actual artifact/model/API."""
    count = 0
    def ok(v):
        nonlocal count
        need(v, 99); count += 1
    def fail(fn, code=None):
        nonlocal count
        try: fn()
        except Exception as e: need(type(getattr(e, "code", None)) is int and (code is None or e.code == code), 99)
        else: need(False, 99)
        count += 1
    for c, f, arm, strict in ((1499, 1498, "parent", False), (1500, 1500, "parent", False), (1501, 1500, "c", False),
            (1502, 1502, "c", False), (1503, 1503, "c", True), (1503, 1504, "f", True)):
        got = select({"parent": 1500, "c": c, "f": f})
        ok(got["selected_arm"] == arm and got["strict_gain"] is strict and got["kept_existing_global_incumbent"] is (not strict))
    fail(lambda: select({"parent": 1500, "c": 1503.0, "f": 1504}), 7)
    fail(lambda: select({"parent": 1500, "c": True, "f": 1504}), 7)
    p = read(ROOT / "PM_PROTECTED_WARM_OBJECTIVE_PAIR_PREDECLARATION_20261201.json")  # source predeclaration metadata only
    check_predeclaration(p); ok(True)
    d = {"version": 1, "kind": "protected_warm_pair_evaluation_decision_v1", "signed_by": "PM",
        "consumer_source_sha256": "a" * 64, "predeclaration_sha256": PREDECLARATION_SHA, "producer_source_sha256": PRODUCER[1],
        "completion_sha256": "b" * 64, "models_frozen_sha256": "c" * 64, "collection_receipt_sha256": "d" * 64,
        "allow_quality_release": True, "candidate_configurations": 2, "order": list(ORDER), "public_parent_hits": 1500,
        "incumbent_hits": 1502, "slot": "large", "index": 10, "weight": 2.0, "offset": 30, "tree": "original_public_tree", "rule": RULE,
        "new_candidate_dev_metrics_seen_before_declaration": False, "test_used": False, "audit_used": False, "public_tuning": False}
    check_decision(d, p, "a" * 64, "b" * 64, "d" * 64); ok(True)
    for k, v in (("weight", 2), ("weight", 1.0), ("order", ["parent", "f", "c"]), ("candidate_configurations", 3),
            ("tree", "lambda"), ("index", 9), ("incumbent_hits", 1500), ("rule", "ge1502"),
            ("new_candidate_dev_metrics_seen_before_declaration", True), ("allow_quality_release", False),
            ("public_tuning", True), ("producer_source_sha256", "0" * 64)):
        fail(lambda k=k, v=v: check_decision({**d, k: v}, p, "a" * 64, "b" * 64, "d" * 64), 7)
    contract = producer_contract()
    ok(contract["CONFIG"]["dev_gold_read"] is False and contract["CONFIG"]["dev_metrics_computed"] is False)
    rec = lambda digest, size=123: {"sha256": digest, "size": size}
    ir = {"protected_adapter": rec(p["parent_adapter_sha256"]), "protected_completion": rec(p["parent_completion_sha256"]),
        "warm_state": rec(p["base_warm_sha256"], 1336496589), "anchors": rec(p["anchors_sha256"], 204800128),
        "mined_fit": rec(p["mined_fit_sha256"]), "source": rec(PRODUCER[1]), "plan": rec("1" * 64),
        "protected_dev_scores": rec(contract["PROTECTED_DEV_SCORES_SHA"]), "mining_proof": rec(contract["MINING_PROOF_SHA"])}
    identity = {"source_sha256": PRODUCER[1], "core_sha256": contract["CORE"][1], "preparer_sha256": contract["PREPARER"][1],
        "protocol": contract["CONFIG"], "prepared_manifest_sha256": p["prepared_sha256"], "anchors_frozen": True,
        "protected_terminal500_start": True, "internal_holdout_claim": False, "gpus": 2, "inputs": ir,
        "parent_identity": {"code_sha256": contract["CORE"][1], "prepared_sha256": p["prepared_sha256"],
            "preparer_sha256": contract["PREPARER"][1], "warm_sha256": p["base_warm_sha256"], "anchors_sha256": p["anchors_sha256"]}}
    ident_sha = hashlib.sha256(canon(identity)).hexdigest()
    stats = {m: {"applied": 250, "bank_positions": bank, "unique_train_rows": 8000, "attempted": 251, "skipped": 1,
        "batch_sequence_sha256": "2" * 64} for m, bank in (("c", 256), ("f", 50000))}
    terminals = {"c": rec("3" * 64), "f": rec("4" * 64)}
    frozen = {"identity_sha256": ident_sha, "models": terminals, "stats": stats, "dev_decoded": False, "protected_adapter": ir["protected_adapter"]}
    comp = {"kind": "protected_warm_objective_pair_complete_v1", "version": 1, "complete": True,
        "source_sha256": PRODUCER[1], "protected_adapter_sha256": p["parent_adapter_sha256"], "both_terminals_frozen_before_dev": True,
        "plan_sha256": ir["plan"]["sha256"], "matched_query_draw_trace": True, "equal_compute_claim": False,
        "internal_holdout_claim": False, "parent_saw_all_fit": True, "selection_biased_dev": True,
        "fixed_fusion_computed": False, "dev_gold_read": False, "dev_metrics_computed": False,
        "dev_checkpoint_selection": False, "test_used": False, "audit_used": False, "automatic_test": False, "automatic_public_submission": False,
        "identity": identity, "stats": stats, "recipe_export": {"recipe": "original_public_full12_replace_only_large", "slot_index": 10,
            "large_weight": 2.0, "rrf_offset": 30, "sum_dtype": "float32", "lambda_tree_used": False}}
    core = SimpleNamespace(MODEL="intfloat/e5-large-v2", REVISION="f169b11e22de13617baa190a028a32f3493550b6",
        WARM_SHA=p["base_warm_sha256"], ANCHORS_SHA=p["anchors_sha256"])
    configs = {m: contract["scoring_config"](PRODUCER[1], SimpleNamespace(plan_sha=ir["plan"]["sha256"]), m, terminals[m]["sha256"], core) for m in ("c", "f")}
    ok(configs["c"]["bank_positions"] == 256 and configs["f"]["bank_positions"] == 50000 and configs["c"]["warm_sha256"] == p["base_warm_sha256"])
    with tempfile.TemporaryDirectory(prefix="protected_pair_metadata_fake_") as td:
        directory = Path(td)
        def put(name, value):
            path = directory / name; path.write_bytes(canon(value)); return verify(path, sha(path))
        frz = put("models_frozen.json", frozen)
        parity = {"identity_sha256": ident_sha, "rows": 2000, "tolerance": 0.0001, "all_rows_verified": True,
            "models_frozen": frz, "protected_dev_scores": ir["protected_dev_scores"], "candidate_scores_exported": False,
            "dev_gold_read": False, "max_abs_score": 0.0}
        parity_rec = put("parent_dev_parity.json", parity)
        files = {"models_frozen.json": frz, "parent_dev_parity.json": parity_rec,
            **{m + "_adapter_terminal.pt": terminals[m] for m in ("c", "f")}}
        comp.update(models_frozen=frz, parent_dev_parity=parity_rec)
        receipts = {}
        for m in ("c", "f"):
            # Opaque deliberately-invalid NPZ bytes: metadata binding must NEVER decode these.
            path = directory / (m + "_dev_scores.npz"); path.write_bytes(("opaque-fabricated-" + m).encode())
            file_rec = verify(path, sha(path)); files[path.name] = file_rec
            model = hashlib.sha256(canon(configs[m])).hexdigest()
            receipt = {"kind": "protected_warm_objective_dev_export_v1", "version": 1, "arm": m,
                "source_sha256": PRODUCER[1], "scoring_config_sha256": model, "identity_sha256": ident_sha,
                "models_frozen": frz, "checkpoint_sha256": terminals[m]["sha256"], "model_sha256": model,
                "file": file_rec, "rows": 2000, "pool_width": 600, "parent_dev_parity": parity_rec,
                "dev_gold_read": False, "metrics_computed": False, "selection_biased_dev": True,
                "internal_holdout_claim": False, "test_used": False, "complete": True}
            receipts[m] = receipt; files[m + "_dev_receipt.json"] = put(m + "_dev_receipt.json", receipt)
        comp["files"] = files
        completion_rec = put("completion.json", comp)
        coll = {"complete": True, "files": {"completion.json": completion_rec, **{k: v for k, v in files.items() if not k.endswith(".pt")}}}
        coll_rec = put("collection_receipt.json", coll)
        a = SimpleNamespace(pair_dir=str(directory), pair_completion_sha=completion_rec["sha256"],
            collection_receipt=str(directory / "collection_receipt.json"), collection_receipt_sha=coll_rec["sha256"])
        tracker = ap.Inputs(); exports, prov = bind_pair(a, tracker, p, {"models_frozen_sha256": frz["sha256"]})
        ok(set(exports) == {"c", "f"} and prov["both_terminals_before_original_dev"])
        ok(all(exports[m][0].read_bytes().startswith(b"opaque-") for m in ("c", "f")))
        for mutate in (lambda v: v["stats"]["f"].update(applied=249), lambda v: v["stats"]["f"].update(batch_sequence_sha256="0" * 64),
                lambda v: v.update(dev_metrics_computed=True), lambda v: v.update(metrics={"c": 1})): 
            bad = copy.deepcopy(comp); mutate(bad)
            fail(lambda: check_pair(bad, frozen, p, contract, frz), 7)
        fail(lambda: check_pair(comp, {**frozen, "dev_decoded": True}, p, contract, frz), 7)
        for patch in ({"max_abs_score": float("nan")}, {"max_abs_score": .00011}, {"candidate_scores_exported": True}, {"rows": 1999}):
            fail(lambda patch=patch: check_parity({**parity, **patch}, comp, ident_sha))
        for patch in ({"arm": "f"}, {"checkpoint_sha256": terminals["f"]["sha256"]}, {"metrics_computed": True}, {"metrics": {"hits": 1}}):
            fail(lambda patch=patch: check_receipt({**receipts["c"], **patch}, "c", comp, frz, files["c_dev_scores.npz"], configs["c"], ident_sha), 7)
        path = directory / "f_dev_scores.npz"; path.write_bytes(b"tamper")
        fail(lambda: tracker.rehash(), 7)
    math_fn = fr.pure_math(ROOT / "gpu_late_fusion.py", lt.PINS["math"])
    rng = np.random.default_rng(20261201); n, width = 4, 19
    pool = np.tile(np.arange(width, dtype=np.int32), (n, 1)); gold = np.arange(n, dtype=np.int32)
    ranks = {m: np.tile(np.arange(width, dtype=np.int32), (n, 1)) for m in lt.ORDER[:3]}
    sources = {m: (pool, rng.normal(size=pool.shape).astype(np.float32)) for m in lt.ORDER[3:]}
    terms = lt.component_terms(math_fn, pool, ranks, sources)
    cached = lt.top_k(math_fn, pool, lt.frozen_sum(terms))
    parent_scores = rng.normal(size=pool.shape).astype(np.float32); gate_scores = rng.normal(size=pool.shape).astype(np.float32)
    terms["large"] = math_fn["source_rrf"](pool, parent_scores)
    public = lt.top_k(math_fn, pool, lt.frozen_sum(terms)); terms["tree"] = math_fn["source_rrf"](pool, gate_scores)
    incumbent = lt.top_k(math_fn, pool, lt.frozen_sum(terms))
    inputs = {"pool": pool, "ranks": ranks, "sources": sources, "gold": gold, "cached_top": cached, "parent_top": public}
    c_scores, f_scores = (rng.normal(size=pool.shape).astype(np.float32) for _ in range(2))
    expected = {}
    for m, scores in (("c", c_scores), ("f", f_scores)):
        ts = lt.component_terms(math_fn, pool, ranks, sources); tree = ts["tree"]
        ts["large"] = math_fn["source_rrf"](pool, scores)
        expected[m] = lt.top_k(math_fn, pool, lt.frozen_sum(ts)); ok(ts["tree"] is tree)
    ids = np.array(["fabricated_%d" % i for i in range(n)])
    for m, scores in (("c", c_scores), ("f", f_scores)):
        cfg = configs[m]; receipt = receipts[m]
        z = {"pool": pool, "scores": scores, "query_ids": ids,
            "checkpoint_sha256": np.array(receipt["checkpoint_sha256"]), "model_sha256": np.array(receipt["model_sha256"]),
            "scoring_config_json": np.array(canon(cfg).decode()), "data_hashes_json": np.array(canon(DATA_HASHES).decode())}
        check_export(z, receipt, pool, ids, cfg); ok(True)
        fail(lambda: check_export({**z, "data_hashes_json": np.array(canon(fr.DATA_HASHES).decode())}, receipt, pool, ids, cfg), 7)
        fail(lambda: check_export(z, receipt, pool, ids, configs["f" if m == "c" else "c"]), 7)
    oh, ph, ih = (lt.hits(x, gold) for x in (cached, public, incumbent))
    events = []
    def large(): events.append("large"); return pool, parent_scores
    def gate(): events.append("gate"); return pool, gate_scores
    def proof(): events.append("proof")
    def c_decode(): events.append("c"); need("proof" in events, 99); return pool, c_scores
    def f_decode(): events.append("f"); need("proof" in events, 99); return pool, f_scores
    with tempfile.TemporaryDirectory(prefix="protected_pair_fake_") as td:
        path = Path(td) / "top10.npz"
        def store(a, b):
            with path.open("wb") as stream: np.savez(stream, parent=a, query_family_lambdarank=b)
        store(public, incumbent)
        a, b, tops = replay_then_decode(math_fn, inputs, large, gate, path, proof, {"c": c_decode, "f": f_decode}, ih, (oh, ph))
        ok(np.array_equal(a, public) and np.array_equal(b, incumbent) and all(np.array_equal(tops[m], expected[m]) for m in ("c", "f")))
        ok(events == ["large", "gate", "proof", "c", "f"])
        for a, b in ((public[:, ::-1].copy(), incumbent), (public, incumbent[:, ::-1].copy())):
            store(a, b); events.clear()
            fail(lambda: replay_then_decode(math_fn, inputs, large, gate, path, proof, {"c": c_decode, "f": f_decode}, ih, (oh, ph)), 7)
            ok(not any(m in events for m in ("proof", "c", "f")))
        store(public, incumbent); events.clear()
        def bad_proof(): raise Error(4)
        fail(lambda: replay_then_decode(math_fn, inputs, large, gate, path, bad_proof, {"c": c_decode, "f": f_decode}, ih, (oh, ph)), 4)
        ok("c" not in events and "f" not in events)
        events.clear()
        def bad_c(): events.append("c"); raise Error(6)
        fail(lambda: replay_then_decode(math_fn, inputs, large, gate, path, proof, {"c": bad_c, "f": f_decode}, ih, (oh, ph)), 6)
        ok("f" not in events)  # failed arm never becomes a zero/negative fallback
    return {"self_test_passed": 1, "checks": count, "actual_data": 0, "model_loads": 0, "api_calls": 0}


def main(argv=None):
    class Parser(argparse.ArgumentParser):
        def error(self, message): raise Error(2)
    parser = Parser(description=__doc__); sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("self-test"); run = sub.add_parser("evaluate")
    for k in ("root", "large-run", "large-completion-sha", "large-decision", "large-decision-sha", "large-result", "global-result",
            "lambda-run", "lambda-completion-sha", "lambda-plan", "lambda-plan-sha", "lambda-decision", "lambda-decision-sha",
            "incumbent-result", "incumbent-top10", "incumbent-selection", "wave", "pair-dir", "pair-completion-sha",
            "collection-receipt", "collection-receipt-sha", "predeclaration", "decision", "decision-sha", "output-dir"):
        run.add_argument("--" + k, required=True)
    run.add_argument("--max-seconds", type=float, default=1800.0)
    try:
        a = parser.parse_args(argv); result = self_test() if a.command == "self-test" else execute(a)
        print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True); return 0
    except BaseException as e:
        code = getattr(e, "code", 8); code = code if type(code) is int and 1 <= code <= 99 else 8
        print(json.dumps({"error": code}), flush=True); return code


if __name__ == "__main__": raise SystemExit(main())
