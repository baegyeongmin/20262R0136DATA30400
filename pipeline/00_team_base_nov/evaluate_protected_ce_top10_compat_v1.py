"""Two predeclared CE/smooth replacements in the ORIGINAL public TREE recipe.

SOURCE ONLY. Future producer pin/schema remain fail-closed until owner freeze.
evaluate: historical c53 CLI plus --pair-dir/--pair-completion-sha,
 --collection-receipt/--collection-receipt-sha --predeclaration
 --decision/--decision-sha --output-dir NEW [--max-seconds 1800].
Public1500 AND global1502 byte-top10 replays precede EITHER candidate NPZ.
Earliest maximum(original_parent,ce,smooth), promotion strictly >1502 only.
"""
from __future__ import annotations
import argparse, ast, hashlib, importlib.util, json, math, os, sys, tempfile, time
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
PARENT = ("evaluate_protected_warm_pair_v1.py", "c53d1398a61fcfa36d284c7d482a50e8eb7d942723accbd92e6d9e0d7fd96dd4")
PRODUCER = ("gpu_protected_ce_top10_colab_compat_v1.py", "f8f8db68f33e6e13b124d1c4bbcf8e8d01b25120ec8da61c01ad0269207f20d5")
PREDECLARATION_SHA = "8bcf8143d9a73bc0506697ef0cc8af0d478c52517eb553b3b32731e6179e0a93"
DELEGATION_SHA = "c504aa4c76fad8d63fba1185a0d692efa8b8d54f0c5e1117ba61391ad3a6ec2f"
PARENT_PREDECLARATION_SHA = "78c93a0dbd44db4b7d0136906642a3be9dc3097d036429c92b217d72148d6075"
ANCESTOR_SOURCE_SHA = "b31e376cef746c31359d89952212d7d06071977e41c559a3865f883ee6a9b2a9"
REQUIRED_RUNTIME = {"torch": "2.11.0+cu130", "cuda": "13.0", "transformers": "4.57.3"}
ORDER = ("original_parent", "ce", "smooth")
RULE = "earliest_max_original_parent_ce_smooth_promote_strictly_above_1502"


def load_parent():
    path = ROOT / PARENT[0]
    if hashlib.sha256(path.read_bytes()).hexdigest() != PARENT[1]: raise SystemExit('{"error":7}')
    spec = importlib.util.spec_from_file_location("_ce_top10_parent_math", path); m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m; spec.loader.exec_module(m)
    if hashlib.sha256(path.read_bytes()).hexdigest() != PARENT[1]: raise SystemExit('{"error":7}')
    return m


parent = load_parent(); old, sib, ap, lt = parent.old, parent.sib, parent.ap, parent.lt
need, Error, sha, verify, read, subset, typed_equal, hex64, canon = (parent.need, parent.Error, parent.sha, parent.verify,
    parent.read, parent.subset, parent.typed_equal, parent.hex64, parent.canon)
DATA_HASHES = parent.DATA_HASHES  # Actual757 catalog/train ONLY; no fabricated TEST hash.


def check_predeclaration(p):
    subset(p, {"version": 1, "kind": "protected_ce_top10_colab_compat_predeclaration_v1", "signed_by": "PM", "delegated_by_sha256": DELEGATION_SHA})
    subset(p["training"], {"global_batch": 32, "updates_per_arm": 250, "warmup": 25, "train_rows": 16000,
        "query_packing": "original_1203_505", "original_dev_labels_used_for_training": False, "audit_used": False, "test_used": False,
        "initial_checkpoint_both_arms": "same_protected_terminal500_f777", "both_terminals_frozen_before_new_candidate_dev_scores_or_gold": True,
        "same_query_and_negative_draw_trace_required": True, "query_microbatch": 4, "eval_encode_batch": 4})
    subset(p["engineering_and_resources"], {"required_torch_version": "2.11.0+cu130", "required_cuda_version": "13.0",
        "required_transformers_version": "4.57.3", "parent_score_tolerance": 0.0001})
    need(p["parent_predeclaration_sha256"] == PARENT_PREDECLARATION_SHA)
    subset(p["math"], {"arms": ["ce", "smooth"], "catalog_columns": 50000, "anchor_unique_rows_required": 50000,
        "alias_collapse": False, "sampled_catalog_loss": False, "single_literal_target": True,
        "ce": {"k": 1, "tau": 1.0, "margin": 0.0, "divide_returned_loss_by_tau": True, "exact_cross_entropy_equivalent": True},
        "smooth": {"k": 10, "tau": 0.1, "margin": 0.0, "divide_returned_loss_by_tau": True}})
    subset(p["validation"], {"candidate_order": list(ORDER), "earliest_max": True, "promote_strictly_greater_than": 1502,
        "cpu_replay_original1500_and_incumbent1502_before_either_candidate_decode": True, "large_weight": 2.0,
        "rrf_offset": 30, "tree": "original_public_tree", "lambda_tree_in_candidate": False, "sum_dtype": "float32",
        "all20k_public_best_used_as_validation_parent": False, "parallel_candidates_not_ensembled_or_reweighted": True})


def check_decision(d, own, completion_sha, collection_sha):
    need(hex64(PRODUCER[1]))
    subset(d, {"version": 1, "kind": "protected_ce_top10_evaluation_decision_v1", "signed_by": "PM",
        "delegated_by_sha256": DELEGATION_SHA, "created_by": "/root/night_package_finalizer", "consumer_source_sha256": own,
        "producer_source_sha256": PRODUCER[1], "predeclaration_sha256": PREDECLARATION_SHA,
        "completion_sha256": completion_sha, "collection_receipt_sha256": collection_sha, "allow_quality_release": True,
        "candidate_configurations": 2, "order": list(ORDER), "public_parent_hits": 1500, "incumbent_hits": 1502,
        "slot": "large", "index": 10, "weight": 2.0, "offset": 30, "tree": "original_public_tree", "rule": RULE,
        "original_dev_candidate_metrics_seen_before_declaration": False, "test_used": False, "audit_used": False, "public_tuning": False})
    need(all(hex64(d.get(k)) for k in ("completion_sha256", "collection_receipt_sha256", "models_frozen_sha256")))


def select(hits):
    need(set(hits) == set(ORDER) and all(type(hits[m]) is int and 0 <= hits[m] <= 2000 for m in ORDER))
    selected = max(ORDER, key=lambda arm: hits[arm]); strict = hits[selected] > 1502
    return {"selected_arm": selected, "selected_hits": hits[selected], "strict_gain": strict,
        "winner": selected if strict else None, "kept_existing_global_incumbent": not strict, "tie_order": list(ORDER)}


def replay_then_decode(math_fns, inputs, large, gate, stored, proof_writer, decoders):
    need(set(decoders) == {"ce", "smooth"})
    public, incumbent, tops = parent.replay_then_decode(math_fns, inputs, large, gate, stored, proof_writer,
        {"c": decoders["ce"], "f": decoders["smooth"]})
    return public, incumbent, {"ce": tops["c"], "smooth": tops["f"]}


def producer_contract():
    need(hex64(PRODUCER[1]), 3); path = ROOT / PRODUCER[0]; verify(path, PRODUCER[1])
    names = {"PAIR", "CORE", "PREPARER", "COMPANION", "LOSS", "PREPARED_SHA", "PROTECTED_ADAPTER_SHA", "PROTECTED_COMPLETION_SHA",
        "PROTECTED_DEV_SCORES_SHA", "MINED_FIT_SHA", "MINING_PROOF_SHA", "NATIVE_DEV_POOL_SHA", "PREDECLARATION_SHA", "AUTHORITY_SHA", "CONFIG",
        "PARENT_PREDECLARATION_SHA", "ANCESTOR_SOURCE_SHA", "REQUIRED_RUNTIME"}
    nodes = []
    for n in ast.parse(path.read_text(encoding="utf-8-sig")).body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) and n.targets[0].id in names: nodes.append(n)
        elif isinstance(n, ast.FunctionDef) and n.name in ("scoring_config", "forecast", "write"): nodes.append(n)
    scope = {"__builtins__": {"type": type, "int": int, "float": float, "len": len, "all": all, "max": max}, "math": math, "need": need,
        "canonical": canon, "os": os, "Path": Path, "record": lambda p: {"sha256": sha(p), "size": Path(p).stat().st_size}}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "pinned_ce_top10_literal_contract", "exec"), scope)
    need(names <= set(scope) and callable(scope.get("scoring_config")) and callable(scope.get("forecast")))
    need(scope["PARENT_PREDECLARATION_SHA"] == PARENT_PREDECLARATION_SHA and scope["ANCESTOR_SOURCE_SHA"] == ANCESTOR_SOURCE_SHA
        and typed_equal(scope["REQUIRED_RUNTIME"], REQUIRED_RUNTIME))
    verify(path, PRODUCER[1]); return scope


def check_pair(comp, frozen, declaration, contract, frozen_record):
    p = declaration["parents"]
    subset(comp, {"kind": "protected_ce_top10_colab_compat_complete_v1", "version": 1, "complete": True, "source_sha256": PRODUCER[1],
        "predeclaration_sha256": PREDECLARATION_SHA, "models_frozen": frozen_record, "matched_query_draw_trace": True,
        "both_terminals_before_candidate_dev_scores": True, "parent_parity_before_retained_fit": True, "equal_compute_claim": False,
        "dev_gold_read": False, "dev_metrics_computed": False, "dev_checkpoint_selection": False, "internal_holdout_claim": False,
        "validation_selection_biased": True, "fixed_fusion_computed": False, "test_used": False, "audit_used": False,
        "automatic_test": False, "automatic_public_submission": False})
    need("metrics" not in comp)
    ident = comp["identity"]
    subset(ident, {"version": 1, "source_sha256": PRODUCER[1], "core_sha256": contract["CORE"][1], "pair_helpers_sha256": contract["PAIR"][1],
        "preparer_sha256": contract["PREPARER"][1], "loss_source_sha256": contract["LOSS"][1], "predeclaration_sha256": PREDECLARATION_SHA,
        "protocol": contract["CONFIG"], "prepared_manifest_sha256": p["prepared_sha256"], "unique_anchor_rows": 50000,
        "runtime": REQUIRED_RUNTIME, "parent_predeclaration_sha256": PARENT_PREDECLARATION_SHA, "ancestor_source_sha256": ANCESTOR_SOURCE_SHA,
        "anchors_frozen": True, "protected_terminal500_start": True, "internal_holdout_claim": False, "gpus": 1})
    ins = ident["inputs"]
    for key, h in (("source", PRODUCER[1]), ("protected_adapter", p["protected_adapter_sha256"]), ("protected_completion", p["protected_completion_sha256"]),
        ("protected_dev_scores", p["protected_dev_scores_sha256"]), ("warm_state", p["warm_sha256"]), ("anchors", p["anchors_sha256"]),
        ("mined_fit", p["mined_fit_sha256"]), ("mining_proof", p["mining_proof_sha256"]), ("prepared_manifest", p["prepared_sha256"]),
        ("predeclaration", PREDECLARATION_SHA)):
        old.check_record(ins[key]); need(ins[key]["sha256"] == h)
    old.check_record(ins["plan"]); old.check_record(ins["setup_receipt"])
    need(ident["plan_sha256"] == comp["plan_sha256"] == ins["plan"]["sha256"])
    need(ins["warm_state"]["size"] == 1336496589 and ins["anchors"]["size"] == 204800128)
    subset(ident["parent_identity"], {"code_sha256": contract["CORE"][1], "prepared_sha256": p["prepared_sha256"],
        "preparer_sha256": contract["PREPARER"][1], "warm_sha256": p["warm_sha256"], "anchors_sha256": p["anchors_sha256"]})
    sig = hashlib.sha256(canon(ident)).hexdigest()
    need(frozen_record == comp["files"]["models_frozen.json"])
    subset(frozen, {"kind": "protected_ce_top10_colab_compat_models_frozen_v1", "identity_sha256": sig, "source_sha256": PRODUCER[1],
        "parent_dev_parity": comp["parent_dev_parity"], "candidate_dev_scores_created": False, "dev_gold_read": False, "protected_adapter": ins["protected_adapter"]})
    need(frozen["models"] == {m: comp["files"][m + "_adapter_terminal.pt"] for m in ("ce", "smooth")} and typed_equal(frozen["stats"], comp["stats"]))
    for m in ("ce", "smooth"):
        old.check_record(frozen["models"][m]); stats = comp["stats"][m]
        subset(stats, {"applied": 250, "cursor": 8000, "bank_positions": 50000, "objective": contract["CONFIG"][m], "divide_returned_loss_by_tau": True})
        need(type(stats["attempted"]) is int and type(stats["skipped"]) is int and 0 <= stats["skipped"] <= 1750
            and stats["attempted"] == 250 + stats["skipped"] and hex64(stats["batch_sequence_sha256"]))
    need(comp["stats"]["ce"]["batch_sequence_sha256"] == comp["stats"]["smooth"]["batch_sequence_sha256"])
    subset(comp["recipe_export"], {"recipe": "original_public_full12_replace_only_large", "slot_index": 10, "large_weight": 2.0,
        "rrf_offset": 30, "sum_dtype": "float32", "lambda_tree_used": False, "candidate_order": list(ORDER), "strict_promotion_over": 1502})
    return sig


def check_receipt(r, arm, comp, frozen_record, file_record, cfg, sig):
    digest = hashlib.sha256(canon(cfg)).hexdigest()
    subset(r, {"kind": "protected_ce_top10_colab_compat_dev_export_v1", "version": 1, "arm": arm, "source_sha256": PRODUCER[1], "identity_sha256": sig,
        "file": file_record, "checkpoint_sha256": comp["files"][arm + "_adapter_terminal.pt"]["sha256"], "model_sha256": digest,
        "scoring_config_sha256": digest, "models_frozen": frozen_record, "parent_dev_parity": comp["parent_dev_parity"],
        "rows": 2000, "pool_width": 600, "dev_gold_read": False, "metrics_computed": False, "selection_biased_dev": True,
        "internal_holdout_claim": False, "test_used": False, "complete": True})
    need("metrics" not in r)
    subset(cfg, {"kind": "protected_ce_top10_colab_compat_scoring_v1", "version": 1, "source_sha256": PRODUCER[1], "arm": arm,
        "adapter_sha256": r["checkpoint_sha256"], "parent_adapter_sha256": comp["identity"]["inputs"]["protected_adapter"]["sha256"],
        "continuation_updates": 250, "catalog": 50000, "literal_single_target": True, "divide_returned_loss_by_tau": True,
        "gpu_count": 1, "micro": 4, "eval_batch": 4, "query_packing": "1203_pack_505", "anchor_dtype": "float32_no_renormalization",
        "parent_predeclaration_sha256": PARENT_PREDECLARATION_SHA, "ancestor_source_sha256": ANCESTOR_SOURCE_SHA, "required_runtime": REQUIRED_RUNTIME})
    need(not ({"split", "query_ids", "dev_pool", "gold"} & set(cfg)))


def bind_pair(args, tracker, declaration, decision):
    contract = producer_contract(); directory = Path(args.pair_dir); t = tracker
    comp = read(t.add("pair/completion.json", directory / "completion.json", args.pair_completion_sha))
    frozen = read(t.add("pair/models_frozen.json", directory / "models_frozen.json", decision["models_frozen_sha256"]))
    coll = read(t.add("pair/collection_receipt.json", args.collection_receipt, args.collection_receipt_sha))
    sig = check_pair(comp, frozen, declaration, contract, t.records["pair/models_frozen.json"]); subset(coll, {"complete": True})
    for n in ("completion.json", "models_frozen.json"): need(coll["files"][n] == t.records["pair/" + n])
    for n, field in (("parent_dev_parity.json", "parent_dev_parity"), ("profile.json", "profile")):
        rec = comp[field]; old.check_record(rec); path = t.add("pair/" + n, directory / n, rec["sha256"])
        need(t.records["pair/" + n] == rec == comp["files"][n] == coll["files"][n]); obj = read(path)
        if field == "parent_dev_parity":
            subset(obj, {"identity_sha256": sig, "rows": 2000, "tolerance": 0.0001, "all_rows_verified": True,
                "before_retained_fit": True, "retained_updates": 0, "protected_dev_scores": comp["identity"]["inputs"]["protected_dev_scores"], "dev_gold_read": False})
            need(type(obj["max_abs_score"]) is float and math.isfinite(obj["max_abs_score"]) and 0 <= obj["max_abs_score"] <= 0.0001)
        else:
            subset(obj, {"identity_sha256": sig, "admitted": True, "retained_updates": 0, "dev_gold_read": False, "candidate_dev_scores_created": False})
            subset(obj["profile"], {"discarded_updates_each": 3, "exact_adapter_optimizer_scheduler_scaler_cursor_rng_reset": True,
                "dev_gold_read": False, "candidate_dev_scores_created": False})
            need(type(obj["remaining_seconds"]) in (int, float) and math.isfinite(obj["remaining_seconds"]) and obj["remaining_seconds"] > 0)
            forecast = contract["forecast"](obj["profile"], obj["external_setup_seconds"], obj["startup_seconds"])
            need(forecast == obj["estimated_seconds"] and forecast <= obj["remaining_seconds"])
            need(obj["external_setup_seconds"] == comp["external_setup_seconds"] == comp["identity"]["external_setup_seconds"])
    core = NS(MODEL="intfloat/e5-large-v2", REVISION="f169b11e22de13617baa190a028a32f3493550b6",
        WARM_SHA=declaration["parents"]["warm_sha256"], ANCHORS_SHA=declaration["parents"]["anchors_sha256"])
    cfg_args = NS(plan_sha=comp["plan_sha256"]); exports = {}
    for arm in ("ce", "smooth"):
        receipt_name, score_name = arm + "_dev_receipt.json", arm + "_dev_scores.npz"
        receipt = read(t.add("pair/" + receipt_name, directory / receipt_name, comp["files"][receipt_name]["sha256"]))
        path = t.add("pair/" + score_name, directory / score_name, comp["files"][score_name]["sha256"])
        for n in (receipt_name, score_name): need(t.records["pair/" + n] == comp["files"][n] == coll["files"][n])
        cfg = contract["scoring_config"](PRODUCER[1], cfg_args, arm, frozen["models"][arm]["sha256"], core)
        check_receipt(receipt, arm, comp, t.records["pair/models_frozen.json"], t.records["pair/" + score_name], cfg, sig)
        exports[arm] = path, receipt, cfg
    return exports, {"parent_adapter": comp["identity"]["inputs"]["protected_adapter"], "anchors": comp["identity"]["inputs"]["anchors"],
        "models": frozen["models"], "models_frozen": comp["models_frozen"], "both_terminals_before_candidate_dev_scores": True,
        "parent_parity_before_retained_fit": True, "matched_query_draw_trace": True, "provider": "Ubuntu_Colab_free"}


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
    d = read(t.add("decision", args.decision, args.decision_sha)); check_decision(d, own, args.pair_completion_sha, args.collection_receipt_sha)
    exports, provenance = bind_pair(args, t, p, d)  # Metadata/raw bytes only; never decode candidate scores here.
    wave = read(t.add("incumbent/wave", args.wave, sib.WAVE_SHA)); sib.check_wave(wave)
    sib.check_selection(read(t.add("incumbent/selection", args.incumbent_selection, wave["incumbent_selection_sha256"])), sib.INCUMBENT_RESULT_SHA)
    inc = read(t.add("incumbent/result", args.incumbent_result, sib.INCUMBENT_RESULT_SHA))
    t.add("incumbent/top10", args.incumbent_top10, sib.INCUMBENT_TOP10["sha256"]); need(t.records["incumbent/top10"] == sib.INCUMBENT_TOP10)
    sib.check_incumbent(inc, t.records["incumbent/top10"], args.lambda_decision_sha)
    qf = sib.load_pinned(sib.LAMBDA, "_ce_top10_replay_only_lambda")
    math_fns, inputs, loader, native = ap.load_parent(args, t)
    need(t.records["native_pool"]["sha256"] == p["parents"]["native_dev_pool_sha256"])
    gate = sib.bind_lambda(t, args, qf, inputs, inc)
    identity = {"source_sha256": own, "producer_source_sha256": PRODUCER[1], "predeclaration_sha256": PREDECLARATION_SHA,
        "decision_sha256": args.decision_sha, "pair_completion_sha256": args.pair_completion_sha,
        "collection_receipt_sha256": args.collection_receipt_sha, "candidate_recipe": "original_public_tree_only_large_replaced"}
    out.mkdir(parents=True); ap.write_new(out / "attempt.json", {"identity": identity, "new_scores_decoded": False})
    cache = {}
    def large():
        if "v" not in cache: cache["v"] = loader()
        return cache["v"]
    def proof_writer():
        clock(); t.rehash(); ap.write_new(out / "parents_reproduced.json", {"version": 1, "identity": identity,
            "public_parent_hits": 1500, "incumbent_hits": 1502, "public_top10_bit_equal": True, "incumbent_top10_bit_equal": True,
            "stored_top10": t.records["incumbent/top10"], "new_scores_decoded": False})
    def decoder(arm):
        def load():
            clock(); path, receipt, cfg = exports[arm]
            with np.load(path, allow_pickle=False) as z:
                return parent.check_export({k: z[k] for k in z.files}, receipt, native, inputs["ids"], cfg)
        return load
    public, incumbent, tops = replay_then_decode(math_fns, inputs, large, gate, t.paths["incumbent/top10"], proof_writer,
        {m: decoder(m) for m in ("ce", "smooth")})
    diagnostics = {m: old.base.compare(incumbent, tops[m], inputs["gold"]) for m in ("ce", "smooth")}
    references = {m: old.base.compare(public, tops[m], inputs["gold"]) for m in ("ce", "smooth")}
    need(all(diagnostics[m]["incumbent_hits"] == 1502 and references[m]["incumbent_hits"] == 1500 for m in ("ce", "smooth")))
    selection = select({"original_parent": 1500, **{m: diagnostics[m]["new_hits"] for m in ("ce", "smooth")}})
    clock(); t.rehash(); target = out / "replacement_dev_top10.npz"
    with target.open("xb") as f:
        np.savez_compressed(f, public_parent_1500=public, incumbent_1502=incumbent, ce=tops["ce"], smooth=tops["smooth"]); f.flush(); os.fsync(f.fileno())
    result = {"version": 1, "kind": "protected_ce_top10_replacement_dev_v1", "complete": True, "identity": identity, "inputs": t.records,
        "provenance": provenance, "diagnostics": diagnostics, "public_parent_diagnostics": references, "selection": selection,
        "strict_gain": selection["strict_gain"], "winner": selection["winner"],
        "parents_reproduced": verify(out / "parents_reproduced.json", sha(out / "parents_reproduced.json")),
        "term_order": list(lt.ORDER), "weights": lt.WEIGHTS, "tree": "original_public_tree", "lambda_tree_used_in_candidates": False,
        "replacement_weight": 2.0, "slot_index": 10, "offset": 30, "sum_dtype": "float32", "configurations": 2,
        "candidate_combinations": False, "weight_grid": False, "selection_biased_dev": True, "clean_independent_validation_claim": False,
        "all20k_public_best_used_as_validation_parent": False, "test_used": False, "audit_used": False, "public_tuning": False,
        "csv_created": False, "automatic_submission": False, "files": {target.name: verify(target, sha(target))}}
    ap.write_new(out / "result.json", result)
    return {"complete": 1, "public_parent_hits": 1500, "incumbent_hits": 1502, "ce_hits": diagnostics["ce"]["new_hits"],
        "smooth_hits": diagnostics["smooth"]["new_hits"], "selected_arm": ORDER.index(selection["selected_arm"]), "strict_gain": int(selection["strict_gain"])}


def self_test():
    """Tiny fabricated writer/ordering tests; no actual artifacts/model/API."""
    import copy
    from unittest import mock
    n = 0
    def ok(v):
        nonlocal n
        need(v, 99); n += 1
    def fail(fn):
        nonlocal n
        try: fn()
        except Exception: n += 1
        else: raise Error(99)
    ok(select({"original_parent": 1500, "ce": 1500, "smooth": 1500})["selected_arm"] == "original_parent")
    ok(select({"original_parent": 1500, "ce": 1502, "smooth": 1502})["kept_existing_global_incumbent"])
    ok(select({"original_parent": 1500, "ce": 1503, "smooth": 1503})["winner"] == "ce")
    ok(select({"original_parent": 1500, "ce": 1503, "smooth": 1504})["winner"] == "smooth")
    fail(lambda: select({"original_parent": 1500, "ce": True, "smooth": 1504}))
    trace = []; original = np.array([[0, 1]], np.int32); incumbent = np.array([[1, 0]], np.int32)
    def replay(*args, **kwargs): trace.append("both_parents"); return None, incumbent
    def replace(*args, **kwargs): trace.append("replace"); return np.array([[2, 3]], np.int32)
    def proof(): trace.append("proof")
    def decode(name):
        def load(): trace.append(name); return np.array([[0, 1]], np.int32), np.array([[1., 0.]], np.float32)
        return load
    with mock.patch.object(sib, "replay_incumbent", side_effect=replay), mock.patch.object(old, "replace_public_large", side_effect=replace):
        public, inc, tops = replay_then_decode({}, {"parent_top": original}, lambda: None, {}, None, proof,
            {"ce": decode("decode_ce"), "smooth": decode("decode_smooth")})
        ok(trace == ["both_parents", "proof", "decode_ce", "replace", "decode_smooth", "replace"])
        ok(np.array_equal(public, original) and np.array_equal(inc, incumbent) and set(tops) == {"ce", "smooth"})
        trace.clear()
        def no_proof(): trace.append("proof_failed"); raise Error(7)
        fail(lambda: replay_then_decode({}, {"parent_top": original}, lambda: None, {}, None, no_proof,
            {"ce": decode("decode_ce"), "smooth": decode("decode_smooth")}))
        ok(trace == ["both_parents", "proof_failed"])
    with mock.patch.object(sib, "replay_incumbent", side_effect=Error(7)):
        trace.clear(); fail(lambda: replay_then_decode({}, {"parent_top": original}, lambda: None, {}, None, proof,
            {"ce": decode("decode_ce"), "smooth": decode("decode_smooth")})); ok(not trace)
    p = read(ROOT / "PM_PROTECTED_CE_TOP10_COLAB_COMPAT_PREDECLARATION_20261201.json"); check_predeclaration(p); ok(True)
    contract = producer_contract(); ok(contract["LOSS"][1] == p["math"]["source_sha256"])
    parents = p["parents"]; rec = lambda h, size=123: {"sha256": h, "size": size}
    ir = {key: rec(parents[parent_key]) for key, parent_key in (("protected_adapter", "protected_adapter_sha256"),
        ("protected_completion", "protected_completion_sha256"), ("protected_dev_scores", "protected_dev_scores_sha256"),
        ("warm_state", "warm_sha256"), ("anchors", "anchors_sha256"), ("mined_fit", "mined_fit_sha256"),
        ("mining_proof", "mining_proof_sha256"), ("prepared_manifest", "prepared_sha256"))}
    ir["warm_state"]["size"] = 1336496589; ir["anchors"]["size"] = 204800128
    ir.update(source=rec(PRODUCER[1]), plan=rec("a" * 64), setup_receipt=rec("b" * 64), predeclaration=rec(PREDECLARATION_SHA))
    ident = {"version": 1, "source_sha256": PRODUCER[1], "core_sha256": contract["CORE"][1], "pair_helpers_sha256": contract["PAIR"][1],
        "preparer_sha256": contract["PREPARER"][1], "loss_source_sha256": contract["LOSS"][1], "predeclaration_sha256": PREDECLARATION_SHA,
        "plan_sha256": ir["plan"]["sha256"], "protocol": contract["CONFIG"], "prepared_manifest_sha256": parents["prepared_sha256"],
        "unique_anchor_rows": 50000, "anchors_frozen": True, "protected_terminal500_start": True, "internal_holdout_claim": False, "gpus": 1,
        "runtime": REQUIRED_RUNTIME, "parent_predeclaration_sha256": PARENT_PREDECLARATION_SHA, "ancestor_source_sha256": ANCESTOR_SOURCE_SHA,
        "external_setup_seconds": 1., "inputs": ir, "parent_identity": {"code_sha256": contract["CORE"][1], "prepared_sha256": parents["prepared_sha256"],
            "preparer_sha256": contract["PREPARER"][1], "warm_sha256": parents["warm_sha256"], "anchors_sha256": parents["anchors_sha256"]}}
    sig = hashlib.sha256(canon(ident)).hexdigest(); models = {"ce": rec("c" * 64), "smooth": rec("d" * 64)}
    stats = {m: {"applied": 250, "attempted": 250, "skipped": 0, "cursor": 8000, "bank_positions": 50000,
        "batch_sequence_sha256": "e" * 64, "objective": contract["CONFIG"][m], "divide_returned_loss_by_tau": True} for m in ("ce", "smooth")}
    comp = {"kind": "protected_ce_top10_colab_compat_complete_v1", "version": 1, "complete": True, "source_sha256": PRODUCER[1],
        "predeclaration_sha256": PREDECLARATION_SHA, "plan_sha256": ir["plan"]["sha256"], "matched_query_draw_trace": True,
        "both_terminals_before_candidate_dev_scores": True, "parent_parity_before_retained_fit": True, "equal_compute_claim": False,
        "dev_gold_read": False, "dev_metrics_computed": False, "dev_checkpoint_selection": False, "internal_holdout_claim": False,
        "validation_selection_biased": True, "fixed_fusion_computed": False, "test_used": False, "audit_used": False,
        "automatic_test": False, "automatic_public_submission": False, "identity": ident, "stats": stats, "external_setup_seconds": 1.,
        "recipe_export": {k: contract["CONFIG"][k] for k in ("recipe", "slot_index", "large_weight", "rrf_offset", "sum_dtype", "lambda_tree_used", "candidate_order", "strict_promotion_over")}}
    core = NS(MODEL="intfloat/e5-large-v2", REVISION="f169b11e22de13617baa190a028a32f3493550b6", WARM_SHA=parents["warm_sha256"], ANCHORS_SHA=parents["anchors_sha256"])
    configs = {m: contract["scoring_config"](PRODUCER[1], NS(plan_sha=comp["plan_sha256"]), m, models[m]["sha256"], core) for m in ("ce", "smooth")}
    with tempfile.TemporaryDirectory(prefix="ce_top10_writer_fake_") as td:
        directory = Path(td)
        def put(name, obj): return contract["write"](directory / name, obj)  # REAL producer JSON writer.
        parity = {"identity_sha256": sig, "rows": 2000, "tolerance": 0.0001, "all_rows_verified": True, "before_retained_fit": True,
            "retained_updates": 0, "protected_dev_scores": ir["protected_dev_scores"], "dev_gold_read": False, "max_abs_score": 0.0}
        parity_record = put("parent_dev_parity.json", parity)
        frozen = {"kind": "protected_ce_top10_colab_compat_models_frozen_v1", "identity_sha256": sig, "source_sha256": PRODUCER[1], "models": models,
            "stats": stats, "parent_dev_parity": parity_record, "candidate_dev_scores_created": False, "dev_gold_read": False, "protected_adapter": ir["protected_adapter"]}
        frz = put("models_frozen.json", frozen); comp.update(models_frozen=frz, parent_dev_parity=parity_record)
        prof = {"ce_seconds": [.01] * 3, "smooth_seconds": [.02] * 3, "dev_seconds_per_row": [.001] * 6, "checkpoint_seconds": .1,
            "discarded_updates_each": 3, "exact_adapter_optimizer_scheduler_scaler_cursor_rng_reset": True, "dev_gold_read": False, "candidate_dev_scores_created": False}
        profile = {"identity_sha256": sig, "profile": prof, "external_setup_seconds": 1., "startup_seconds": 1.,
            "estimated_seconds": contract["forecast"](prof, 1., 1.), "remaining_seconds": 12000., "admitted": True,
            "retained_updates": 0, "dev_gold_read": False, "candidate_dev_scores_created": False}
        comp["profile"] = put("profile.json", profile)
        files = {"models_frozen.json": frz, "profile.json": comp["profile"], "parent_dev_parity.json": parity_record,
            **{m + "_adapter_terminal.pt": models[m] for m in ("ce", "smooth")}}
        receipts = {}
        for arm in ("ce", "smooth"):
            # Deliberately invalid NPZ bytes: bind_pair MUST never decode these.
            file = directory / (arm + "_dev_scores.npz"); file.write_bytes(("opaque-fabricated-" + arm).encode())
            files[file.name] = verify(file, sha(file)); model_sha = hashlib.sha256(canon(configs[arm])).hexdigest()
            receipts[arm] = {"kind": "protected_ce_top10_colab_compat_dev_export_v1", "version": 1, "arm": arm, "source_sha256": PRODUCER[1], "identity_sha256": sig,
                "file": files[file.name], "checkpoint_sha256": models[arm]["sha256"], "model_sha256": model_sha, "scoring_config_sha256": model_sha,
                "models_frozen": frz, "parent_dev_parity": parity_record, "rows": 2000, "pool_width": 600, "dev_gold_read": False,
                "metrics_computed": False, "selection_biased_dev": True, "internal_holdout_claim": False, "test_used": False, "complete": True}
            files[arm + "_dev_receipt.json"] = put(arm + "_dev_receipt.json", receipts[arm])
        comp["files"] = files; completion = put("completion.json", comp)
        collection = put("collection_receipt.json", {"complete": True, "files": {**files, "completion.json": completion}})
        args = NS(pair_dir=str(directory), pair_completion_sha=completion["sha256"], collection_receipt=str(directory / "collection_receipt.json"), collection_receipt_sha=collection["sha256"])
        tracker = ap.Inputs(); exports, proof = bind_pair(args, tracker, p, {"models_frozen_sha256": frz["sha256"]})
        ok(set(exports) == {"ce", "smooth"} and proof["parent_parity_before_retained_fit"] is True)
        for field, value in (("both_terminals_before_candidate_dev_scores", False), ("parent_parity_before_retained_fit", False), ("metrics", {"hits": 1})):
            bad = copy.deepcopy(comp); bad[field] = value; fail(lambda: check_pair(bad, frozen, p, contract, frz))
        bad = copy.deepcopy(comp); bad["stats"]["smooth"]["batch_sequence_sha256"] = "f" * 64; fail(lambda: check_pair(bad, frozen, p, contract, frz))
        bad = copy.deepcopy(comp); bad["identity"]["runtime"] = {**REQUIRED_RUNTIME, "torch": "2.14.1+cu130"}
        runtime_frozen = copy.deepcopy(frozen); runtime_frozen["identity_sha256"] = hashlib.sha256(canon(bad["identity"])).hexdigest()
        fail(lambda: check_pair(bad, runtime_frozen, p, contract, frz))
        bad = copy.deepcopy(frozen); bad["candidate_dev_scores_created"] = True; fail(lambda: check_pair(comp, bad, p, contract, frz))
        fail(lambda: check_receipt({**receipts["ce"], "arm": "smooth"}, "ce", comp, frz, files["ce_dev_scores.npz"], configs["ce"], sig))
        fail(lambda: check_receipt({**receipts["ce"], "metrics_computed": True}, "ce", comp, frz, files["ce_dev_scores.npz"], configs["ce"], sig))
        wrong_cfg = {**configs["ce"], "eval_batch": 32}; wrong_digest = hashlib.sha256(canon(wrong_cfg)).hexdigest()
        wrong_receipt = {**receipts["ce"], "model_sha256": wrong_digest, "scoring_config_sha256": wrong_digest}
        fail(lambda: check_receipt(wrong_receipt, "ce", comp, frz, files["ce_dev_scores.npz"], wrong_cfg, sig))
        decision = {"version": 1, "kind": "protected_ce_top10_evaluation_decision_v1", "signed_by": "PM", "delegated_by_sha256": DELEGATION_SHA,
            "created_by": "/root/night_package_finalizer", "consumer_source_sha256": "a" * 64, "producer_source_sha256": PRODUCER[1],
            "predeclaration_sha256": PREDECLARATION_SHA, "completion_sha256": completion["sha256"], "models_frozen_sha256": frz["sha256"],
            "collection_receipt_sha256": collection["sha256"], "allow_quality_release": True, "candidate_configurations": 2, "order": list(ORDER),
            "public_parent_hits": 1500, "incumbent_hits": 1502, "slot": "large", "index": 10, "weight": 2.0, "offset": 30, "tree": "original_public_tree", "rule": RULE,
            "original_dev_candidate_metrics_seen_before_declaration": False, "test_used": False, "audit_used": False, "public_tuning": False}
        check_decision(decision, "a" * 64, completion["sha256"], collection["sha256"]); ok(True)
        for field, value in (("weight", 2), ("tree", "lambda"), ("allow_quality_release", False), ("order", ["original_parent", "smooth", "ce"]),
            ("incumbent_hits", 1500), ("public_tuning", True), ("candidate_configurations", 3)):
            fail(lambda: check_decision({**decision, field: value}, "a" * 64, completion["sha256"], collection["sha256"]))
        path = directory / "smooth_dev_scores.npz"; path.write_bytes(b"tampered"); fail(tracker.rehash)
        # REAL core1203 NPZ writer, then the unchanged c53 seven-key validator.
        corepath = ROOT / contract["CORE"][0]; verify(corepath, contract["CORE"][1]); tree = ast.parse(corepath.read_text(encoding="utf-8-sig"))
        node = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == "atomic_npz")
        scope = {"np": np, "os": os, "Path": Path}; exec(compile(ast.Module(body=[node], type_ignores=[]), "pinned_atomic_npz", "exec"), scope)
        pool = np.tile(np.arange(12, dtype=np.int32), (2, 1)); scores = np.arange(24, dtype=np.float32).reshape(2, 12); ids = np.array(["fabricated_q0", "fabricated_q1"])
        z = {"pool": pool, "scores": scores, "query_ids": ids, "checkpoint_sha256": np.array(receipts["ce"]["checkpoint_sha256"]),
            "model_sha256": np.array(receipts["ce"]["model_sha256"]), "scoring_config_json": np.array(canon(configs["ce"]).decode()), "data_hashes_json": np.array(canon(DATA_HASHES).decode())}
        small = directory / "synthetic.npz"; scope["atomic_npz"](small, **z)
        with np.load(small, allow_pickle=False) as f: parent.check_export({k: f[k] for k in f.files}, receipts["ce"], pool, ids, configs["ce"])
        ok(True)
        fail(lambda: parent.check_export({**z, "data_hashes_json": np.array(canon({**DATA_HASHES, "test_queries.json": "0" * 64}).decode())}, receipts["ce"], pool, ids, configs["ce"]))
        fail(lambda: parent.check_export(z, receipts["ce"], pool, ids, configs["smooth"]))
    return {"self_test": 1, "checks": n, "actual_data": 0, "api_calls": 0, "model_loads": 0}


def main(argv=None):
    class Parser(argparse.ArgumentParser):
        def error(self, message): raise Error(2)
    p = Parser(description=__doc__); sub = p.add_subparsers(dest="command", required=True); sub.add_parser("self-test"); q = sub.add_parser("evaluate")
    for k in ("root", "large-run", "large-completion-sha", "large-decision", "large-decision-sha", "large-result", "global-result",
        "lambda-run", "lambda-completion-sha", "lambda-plan", "lambda-plan-sha", "lambda-decision", "lambda-decision-sha", "incumbent-result",
        "incumbent-top10", "incumbent-selection", "wave", "pair-dir", "pair-completion-sha", "collection-receipt", "collection-receipt-sha",
        "predeclaration", "decision", "decision-sha", "output-dir"): q.add_argument("--" + k, required=True)
    q.add_argument("--max-seconds", type=float, default=1800.)
    try:
        a = p.parse_args(argv); result = self_test() if a.command == "self-test" else execute(a)
        print(json.dumps(result, sort_keys=True, allow_nan=False)); return 0
    except BaseException as e:
        code = getattr(e, "code", 8); code = code if type(code) is int else 8; print(json.dumps({"error": code})); return code


if __name__ == "__main__": raise SystemExit(main())
