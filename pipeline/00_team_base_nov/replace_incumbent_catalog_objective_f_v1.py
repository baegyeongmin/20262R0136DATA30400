"""ONE predeclared DEV comparison, never TEST/CSV: original public TREE + selected F.

evaluate: the historical parent/Lambda arguments match replace_large_b_v1.py.
Additional flags: --pair-dir D --collection-receipt J --predeclaration J
 --export D --export-receipt-sha H --decision J --decision-sha H
 --output-dir ROOT/output/NEW [--max-seconds 1800].

The Lambda checkpoint is used ONLY to reproduce the 1502 comparison incumbent.
The candidate preserves the ORIGINAL public tree, replaces ONLY Large at its
existing slot10/weight2/offset30, and fully re-sums the twelve FP32 terms.
Both parent top10 byte comparisons precede the first F score decode. Promotion
requires >1502, rather than >the candidate recipe's public parent1500.
No new DEV checkpoint/weight selection, model loading, API or submission.
"""
from __future__ import annotations
import argparse, ast, copy, hashlib, importlib.util, json, math, os, sys, tempfile, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
BASE = ("replace_large_b_v1.py", "d89879687a97b87ffa78988363f8462f43c937aeda2666e7a7ebefc4d4f79079")
PREDECLARATION_SHA = "56a5c25c34c2eff25effee26bf6c73d18a1907ee39876ae03ab05d1ea5e50b2a"
PAIR = ("gpu_catalog_large_objective_pair_v1.py", "cacd4b8673a39c728a01bfce1bb6a452ac62e9cc9dac603c7f7ba5bcdaf0bf91")
EXPORT = ("gpu_catalog_objective_f_dev_export_v1.py", "80b5e41a56ebc434abc0806e5c8efaa9842f34be4542fe8ad5cc6659e613eb39")
RULE = "strictly_greater_than_1502"
RECIPE = "original_public_full12_with_only_large_replaced"
NAME = "catalog_objective_f_original_public_tree"


def load_base():
    p = ROOT / BASE[0]
    if hashlib.sha256(p.read_bytes()).hexdigest() != BASE[1]: raise SystemExit('{"error":7}')
    spec = importlib.util.spec_from_file_location("objective_f_frozen_base", p)
    mod = importlib.util.module_from_spec(spec); sys.modules[spec.name] = mod; spec.loader.exec_module(mod)
    if hashlib.sha256(p.read_bytes()).hexdigest() != BASE[1]: raise SystemExit('{"error":7}')
    return mod


base = load_base()
sib, ap, lt, fr = base.sib, base.ap, base.lt, base.fr
need, Error, sha, verify, read = base.need, base.Error, base.sha, base.verify, base.read
subset, typed_equal, hex64, canon = base.subset, base.typed_equal, base.hex64, base.canon
need(list(lt.ORDER).index("large") == 10 and lt.WEIGHTS["large"] == 2.0)


def check_predeclaration(p):
    subset(p, {"version": 1, "kind": "catalog_objective_f_dev_comparison_predeclaration_v1", "signed_by": "PM",
        "pair_core_sha256": PAIR[1], "selected_arm": "f", "internal_selection_biased": True,
        "original_dev_candidate_metrics_seen": False, "test_candidate_metrics_seen": False,
        "candidate_configurations": 1, "automatic_test": False, "automatic_public_submission": False})
    subset(p["comparison"], {"candidate_recipe": RECIPE, "tree": "original_public_tree", "lambda_tree_used": False,
        "global_incumbent_dev_hits": 1502, "global_incumbent_result_sha256": sib.INCUMBENT_RESULT_SHA,
        "global_incumbent_top10": sib.INCUMBENT_TOP10, "public_parent_dev_hits": 1500,
        "large_slot_index": 10, "large_weight": 2.0, "rrf_offset": 30, "sum_dtype": "float32",
        "rule": RULE, "ties_keep_incumbent": True, "replay_both_parents_before_candidate_decode": True,
        "term_order_frozen": True, "weight_grid": False, "candidate_combinations": False})
    for k in ("completion_sha256", "models_frozen_sha256", "collection_receipt_sha256", "pair_plan_sha256"):
        need(hex64(p[k]))
    for k in ("f_terminal", "f_internal_top200", "b_anchors"): check_record(p[k], extra=(k == "b_anchors"))


def check_record(r, extra=False):
    need(type(r) is dict and (extra or set(r) == {"sha256", "size"}) and hex64(r.get("sha256")))
    need(type(r.get("size")) is int and r["size"] > 0)


def check_decision(d, p, receipt_sha, export_sha, source_sha):
    subset(d, {"version": 1, "kind": "catalog_objective_f_replacement_decision_v1", "signed_by": "PM",
        "consumer_source_sha256": source_sha, "predeclaration_sha256": PREDECLARATION_SHA,
        "export_source_sha256": export_sha, "export_receipt_sha256": receipt_sha,
        "pair_completion_sha256": p["completion_sha256"], "models_frozen_sha256": p["models_frozen_sha256"],
        "selected_arm": "f", "candidate_recipe": RECIPE, "tree": "original_public_tree", "lambda_tree_used": False,
        "replaced_slot": "large", "slot_index": 10, "weight": 2.0, "offset": 30, "sum_dtype": "float32",
        "configurations": 1, "rule": RULE, "incumbent_hits": 1502, "public_parent_hits": 1500,
        "original_dev_candidate_metrics_seen_before_declaration": False, "internal_metrics_seen": True, "allow_quality_release": True,
        "test_used": False, "audit_used": False, "automatic_submission": False})


def check_pair(c, f, collection, p, records):
    subset(c, {"version": 1, "kind": "catalog_large_objective_pair_complete_v1", "complete": True,
        "internal_selection_biased": True, "matched_updates_and_query_trace": True,
        "dev_used": False, "test_used": False, "audit_used": False, "automatic_dev_or_test": False})
    subset(c["identity"], {"source_sha256": PAIR[1], "anchors_frozen": True})
    need(c["identity"]["inputs"]["plan"]["sha256"] == p["pair_plan_sha256"])
    need(c["identity"]["inputs"]["b_anchors"] == {k: p["b_anchors"][k] for k in ("sha256", "size")})
    need(c["files"]["f_terminal.pt"] == p["f_terminal"] and c["files"]["f_internal_top200.npz"] == p["f_internal_top200"])
    need(c["files"]["models_frozen.json"] == records["models_frozen.json"])
    subset(f, {"identity": c["identity"], "validation_used": False, "parent_b": c["identity"]["inputs"]["b_terminal"]})
    need(f["models"] == {m: c["files"][m + "_terminal.pt"] for m in ("c", "f")})
    hits = {"b": p["internal_parent_hits"]}
    for m, bank in (("c", 512), ("f", 50000)):
        h = c["metrics"][m]["hits10"]; need(type(h) is int and 0 <= h <= 1600); hits[m] = h
        s = c["stats"][m]; subset(s, {"applied": 250, "bank_positions": bank})
        need(type(s["skipped"]) is int and s["skipped"] >= 0 and type(s["attempted"]) is int and s["attempted"] == 250 + s["skipped"])
    need(hits["c"] == p["internal_c_hits"] and hits["f"] == p["internal_f_hits"])
    need(max(("b", "c", "f"), key=lambda x: hits[x]) == "f" and hits["f"] >= p["internal_threshold"])
    subset(c["selection"], {"selected_arm": "f", "selected_hits10": hits["f"], "promote_internal_only": True,
        "tie_order": ["b", "c", "f"], "parent_hits10": hits["b"], "c_hits10": hits["c"], "f_hits10": hits["f"]})
    need(c["stats"]["c"]["batch_sequence_sha256"] == c["stats"]["f"]["batch_sequence_sha256"])
    need(c["stats"]["c"]["eligibility"] == c["stats"]["f"]["eligibility"])
    subset(collection, {"version": 1, "kind": "catalog_large_objective_pair_collection_v1", "complete": True,
        "reference": p["pair_kernel"], "plan_sha256": p["pair_plan_sha256"]})
    need(collection["files"]["completion.json"] == records["completion.json"])
    need(collection["files"]["models_frozen.json"] == records["models_frozen.json"])
    need(collection["files"]["f_terminal.pt"] == p["f_terminal"])


def replace_public_large(math_fns, inputs, new_pool, new_scores):
    """Original tree remains untouched: no Lambda export is passed to this function."""
    terms = lt.component_terms(math_fns, inputs["pool"], inputs["ranks"], inputs["sources"])
    terms["large"] = math_fns["align"](inputs["pool"], new_pool, math_fns["source_rrf"](new_pool, new_scores))
    running = lt.frozen_sum(terms)
    need(running.dtype == np.float32 and bool(np.isfinite(running).all()), 6)
    return lt.top_k(math_fns, inputs["pool"], running)


def replay_then_decode(math_fns, inputs, large, gate, stored, proof_writer, decoder, hits=1502, pstar=(1493, 1500)):
    """The only candidate decoder callback is invoked AFTER both top10 byte gates and durable proof."""
    _, incumbent = sib.replay_incumbent(math_fns, inputs, large, gate, stored, hits, pstar)
    # replay_incumbent already compares BOTH stored arrays bytewise, including the public parent.
    public = inputs["parent_top"]
    proof_writer()
    pool, scores = decoder()
    top = replace_public_large(math_fns, inputs, pool, scores)
    return public, incumbent, top


def check_export(z, receipt, native, ids, cfg):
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
    need(typed_equal(json.loads(str(z["data_hashes_json"])), fr.DATA_HASHES))
    return pool, scores


def execute(args):
    need(hex64(EXPORT[1]), 3)  # no draft source accepted
    need(type(args.max_seconds) in (int, float) and math.isfinite(args.max_seconds) and 0 < args.max_seconds <= 1800, 2)
    deadline = time.monotonic() + args.max_seconds
    def clock(): need(time.monotonic() < deadline, 4)
    out, root = Path(args.output_dir).absolute(), Path(args.root).resolve()
    need(not out.exists() and not any(x.is_symlink() for x in (out, *out.parents)), 4)
    need(out.resolve().is_relative_to(root / "output") and out.resolve() != root / "output", 2)
    t = ap.Inputs(); self_sha = sha(__file__)
    for key, path, digest in (("self", Path(__file__), self_sha), ("base", ROOT / BASE[0], BASE[1]),
            ("pair", ROOT / PAIR[0], PAIR[1]), ("export", ROOT / EXPORT[0], EXPORT[1]),
            ("sibling", ROOT / base.SIBLING[0], base.SIBLING[1]),
            ("parent_adapter", ROOT / sib.PARENT_ADAPTER[0], sib.PARENT_ADAPTER[1]), ("lambda", ROOT / sib.LAMBDA[0], sib.LAMBDA[1])):
        t.add("source/" + key, path, digest)
    p = read(t.add("predeclaration", args.predeclaration, PREDECLARATION_SHA)); check_predeclaration(p)
    d = read(t.add("decision", args.decision, args.decision_sha)); check_decision(d, p, args.export_receipt_sha, EXPORT[1], self_sha)
    pair = Path(args.pair_dir)
    c = read(t.add("pair/completion.json", pair / "completion.json", p["completion_sha256"]))
    f = read(t.add("pair/models_frozen.json", pair / "models_frozen.json", p["models_frozen_sha256"]))
    coll = read(t.add("pair/collection_receipt.json", args.collection_receipt, p["collection_receipt_sha256"]))
    check_pair(c, f, coll, p, {n: t.records["pair/" + n] for n in ("completion.json", "models_frozen.json")})
    ex = Path(args.export)
    receipt = read(t.add("export/dev_receipt.json", ex / "dev_receipt.json", args.export_receipt_sha))
    proof = read(t.add("export/replay_proof.json", ex / "replay_proof.json", receipt["replay_proof_sha256"]))
    t.add("export/dev_scores.npz", ex / "dev_scores.npz", receipt["file"]["sha256"])
    cfg = check_receipt(receipt, proof, p, c, t.records)
    # Old-wave metadata validates the unchanged historical incumbent only; it grants NO new-F authority.
    wave = read(t.add("incumbent/wave", args.wave, sib.WAVE_SHA)); sib.check_wave(wave)
    sib.check_selection(read(t.add("incumbent/selection", args.incumbent_selection, wave["incumbent_selection_sha256"])), sib.INCUMBENT_RESULT_SHA)
    inc = read(t.add("incumbent/result", args.incumbent_result, sib.INCUMBENT_RESULT_SHA))
    t.add("incumbent/top10", args.incumbent_top10, sib.INCUMBENT_TOP10["sha256"])
    need(t.records["incumbent/top10"] == sib.INCUMBENT_TOP10)
    sib.check_incumbent(inc, t.records["incumbent/top10"], args.lambda_decision_sha)
    qf = sib.load_pinned(sib.LAMBDA, "objective_f_replay_only_lambda")
    math_fns, inputs, loader, native = ap.load_parent(args, t)
    need(t.records["native_pool"]["sha256"] == sib.NATIVE_DEV_POOL_SHA)
    gate = sib.bind_lambda(t, args, qf, inputs, inc)
    identity = {"source_sha256": self_sha, "predeclaration_sha256": PREDECLARATION_SHA, "decision_sha256": args.decision_sha,
        "export_source_sha256": EXPORT[1], "export_receipt_sha256": args.export_receipt_sha,
        "pair_completion_sha256": p["completion_sha256"], "f_terminal_sha256": p["f_terminal"]["sha256"],
        "incumbent_result_sha256": sib.INCUMBENT_RESULT_SHA, "candidate_recipe": RECIPE}
    out.mkdir(parents=True)
    ap.write_new(out / "attempt.json", {"identity": identity, "new_score_decoded": False})
    cache = {}
    def large():
        if "v" not in cache: cache["v"] = loader()
        return cache["v"]
    def proof_writer():
        clock(); t.rehash()
        ap.write_new(out / "parents_reproduced.json", {"version": 1, "identity": identity, "public_parent_hits": 1500,
            "incumbent_hits": 1502, "public_top10_bit_equal": True, "incumbent_top10_bit_equal": True,
            "stored_top10": t.records["incumbent/top10"], "new_score_decoded": False})
    def decode():
        clock()
        with np.load(t.paths["export/dev_scores.npz"], allow_pickle=False) as z:
            return check_export({k: z[k] for k in z.files}, receipt, native, inputs["ids"], cfg)
    public, incumbent, top = replay_then_decode(math_fns, inputs, large, gate, t.paths["incumbent/top10"], proof_writer, decode)
    diag = base.compare(incumbent, top, inputs["gold"]); need(diag["incumbent_hits"] == 1502)
    ref = base.compare(public, top, inputs["gold"]); need(ref["incumbent_hits"] == 1500)
    strict = diag["new_hits"] > 1502
    clock(); t.rehash()
    target = out / "replacement_dev_top10.npz"
    with target.open("xb") as stream:
        np.savez_compressed(stream, public_parent_1500=public, incumbent_1502=incumbent, objective_f=top)
        stream.flush(); os.fsync(stream.fileno())
    result = {"version": 1, "kind": "catalog_objective_f_replacement_dev_v1", "complete": True, "identity": identity,
        "inputs": t.records, "parents_reproduced": verify(out / "parents_reproduced.json", sha(out / "parents_reproduced.json")),
        "diagnostics": {**diag, "strict_gain": strict}, "public_parent_diagnostics": ref, "strict_gain": strict,
        "winner": NAME if strict else None, "term_order": list(lt.ORDER), "weights": lt.WEIGHTS,
        "candidate_recipe": RECIPE, "tree": "original_public_tree", "lambda_tree_used_in_candidate": False,
        "replacement_weight": 2.0, "slot_index": 10, "offset": 30, "sum_dtype": "float32", "configurations": 1,
        "earliest_incumbent_on_ties": True, "selection_biased_dev": True, "weight_grid": False, "candidate_combinations": False,
        "test_used": False, "csv_created": False, "automatic_submission": False,
        "files": {target.name: verify(target, sha(target))}}
    ap.write_new(out / "result.json", result)
    return {"complete": 1, "public_parent_hits": 1500, "incumbent_hits": 1502, "candidate_hits": diag["new_hits"],
        "wins": diag["wins"], "losses": diag["losses"], "strict_gain": int(strict)}


def check_receipt(receipt, proof, p, completion, records):
    contract = export_contract()
    cfg = contract["scoring_config"](EXPORT[1], SimpleNamespace(completion_sha=p["completion_sha256"],
        prepared_sha=contract["PREPARED_SHA"], f_terminal_sha=p["f_terminal"]["sha256"],
        b_anchors_sha=p["b_anchors"]["sha256"]), completion["identity"]["assets"])
    model = hashlib.sha256(canon(cfg)).hexdigest()
    subset(receipt, {"kind": "catalog_objective_f_dev_export_receipt_v1", "version": 1, "complete": True,
        "source_sha256": EXPORT[1], "split": "dev", "protocol": contract["CONFIG"],
        "checkpoint_sha256": p["f_terminal"]["sha256"], "model_sha256": model, "scoring_config_sha256": model,
        "file": records["export/dev_scores.npz"], "replay_proof_sha256": records["export/replay_proof.json"]["sha256"],
        "rows": 2000, "pool_width": 600, "internal_metrics_seen": True, "original_dev_candidate_metrics_seen": False,
        "dev_gold_read": False, "training": False, "test_used": False, "csv_created": False, "quality_seen": False,
        "model_proof": completion["identity"]["inputs"]["model_proof"], "assets": completion["identity"]["assets"]})
    inputs = receipt["inputs"]
    for short, name in (("completion", "completion.json"), ("collection_receipt", "collection_receipt.json"), ("models_frozen", "models_frozen.json")):
        need(inputs[short] == records["pair/" + name])
    for short, name in (("f_terminal", "f_terminal"), ("f_top200", "f_internal_top200")):
        need(inputs[short] == p[name])
    need(inputs["b_anchors"] == {k: p["b_anchors"][k] for k in ("sha256", "size")})
    check_record(inputs["decision"])
    subset(receipt["parent_inputs"], {
        "manifest": {"sha256": "b5e8a5b91bac66f56b0a6870d85c9ef5076caaa81c6dbd972b545fa7e9295be9", "size": 8115},
        "dev_npz": {"sha256": "72c70fdeeaf415a2abda2cd14adbf7dac2d16d034785d0ceb36b395511f4255b", "size": 12579770},
        "native_pool": {"sha256": sib.NATIVE_DEV_POOL_SHA, "size": 4856512}})
    subset(proof, {"kind": "catalog_objective_f_internal_replay_v1", "arm": "f", "rows": 1600, "top": 200,
        "top200_bit_equal": True, "f_top200": p["f_internal_top200"], "f_terminal": p["f_terminal"],
        "b_anchors": inputs["b_anchors"], "dev_opened": False})
    need(not ({"split", "query_ids", "dev_pool", "gold"} & set(cfg)))
    return cfg


def export_contract():
    """Extract only frozen constant assignments + the producer's pure config writer.

    No import/execution of the model producer, torch, preparer or model assets.
    Its raw SHA is checked both sides; the same writer builds the expected cfg.
    """
    need(hex64(EXPORT[1]), 3); path = ROOT / EXPORT[0]; verify(path, EXPORT[1])
    names = {"DEV_HELPER", "CORE", "PREPARER", "PAIR_SOURCE_SHA", "PAIR_PLAN_SHA", "PREDECLARATION_SHA",
        "MODEL_PROOF_SHA", "PREPARED_SHA", "MODEL", "REVISION", "WEIGHTS_SHA", "CONFIG"}
    nodes = []
    for node in ast.parse(path.read_text(encoding="utf-8-sig")).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id in names:
            nodes.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name == "scoring_config": nodes.append(node)
    scope = {"__builtins__": {}}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), scope)
    need(names <= set(scope) and callable(scope.get("scoring_config")), 3)
    verify(path, EXPORT[1]); return scope


def self_test():
    """Fabricated arrays/JSON only; no model/data/artifact loads or API."""
    count = 0
    def ok(v):
        nonlocal count
        need(v, 99); count += 1
    def fails(fn, code=None):
        nonlocal count
        try: fn()
        except Exception as e: need(type(getattr(e, "code", None)) is int and (code is None or e.code == code), 99)
        else: need(False, 99)
        count += 1
    p = read(ROOT / "PM_CATALOG_OBJECTIVE_F_DEV_PREDECLARATION_20261130.json")  # declared source metadata, no private artifact
    check_predeclaration(p); ok(True)
    decision = {"version": 1, "kind": "catalog_objective_f_replacement_decision_v1", "signed_by": "PM",
        "consumer_source_sha256": "a" * 64, "predeclaration_sha256": PREDECLARATION_SHA,
        "export_source_sha256": "b" * 64, "export_receipt_sha256": "c" * 64,
        "pair_completion_sha256": p["completion_sha256"], "models_frozen_sha256": p["models_frozen_sha256"],
        "selected_arm": "f", "candidate_recipe": RECIPE, "tree": "original_public_tree", "lambda_tree_used": False,
        "replaced_slot": "large", "slot_index": 10, "weight": 2.0, "offset": 30, "sum_dtype": "float32",
        "configurations": 1, "rule": RULE, "incumbent_hits": 1502, "public_parent_hits": 1500,
        "original_dev_candidate_metrics_seen_before_declaration": False, "internal_metrics_seen": True,
        "allow_quality_release": True, "test_used": False, "audit_used": False, "automatic_submission": False}
    check_decision(decision, p, "c" * 64, "b" * 64, "a" * 64); ok(True)
    for key, value in (("weight", 2), ("weight", 1.0), ("slot_index", 9), ("offset", 31), ("tree", "lambda"),
            ("lambda_tree_used", True), ("candidate_recipe", "lambda_parent"), ("rule", "greater_or_equal"),
            ("selected_arm", "c"), ("configurations", 2), ("allow_quality_release", False),
            ("original_dev_candidate_metrics_seen_before_declaration", True), ("internal_metrics_seen", False),
            ("consumer_source_sha256", "0" * 64), ("export_source_sha256", "0" * 64)):
        fails(lambda k=key, v=value: check_decision({**decision, k: v}, p, "c" * 64, "b" * 64, "a" * 64), 7)
    for key, value in (("tree", "lambda"), ("large_weight", 1.0), ("global_incumbent_dev_hits", 1500)):
        bad = copy.deepcopy(p); bad["comparison"][key] = value
        fails(lambda: check_predeclaration(bad), 7)
    frozen_rec = {"sha256": p["models_frozen_sha256"], "size": 123}
    completion_rec = {"sha256": p["completion_sha256"], "size": 456}
    collect_rec = {"sha256": p["collection_receipt_sha256"], "size": 789}
    anchor = {k: p["b_anchors"][k] for k in ("sha256", "size")}
    identity = {"source_sha256": PAIR[1], "anchors_frozen": True,
        "assets": {"model.safetensors": {"sha256": "d741c1a688a6169af0ecb5a047c44645cd992c31e1bf431269f98bba9ae2911a", "size": 1340616616}},
        "inputs": {"plan": {"sha256": p["pair_plan_sha256"], "size": 123}, "b_anchors": anchor,
            "b_terminal": {"sha256": "1" * 64, "size": 234}, "model_proof": {"sha256": "2" * 64, "size": 345}}}
    stats = {m: {"applied": 250, "skipped": 1, "attempted": 251, "bank_positions": bank,
        "batch_sequence_sha256": "3" * 64, "eligibility": {"fabricated": True}} for m, bank in (("c", 512), ("f", 50000))}
    c = {"version": 1, "kind": "catalog_large_objective_pair_complete_v1", "complete": True, "identity": identity,
        "internal_selection_biased": True, "matched_updates_and_query_trace": True,
        "dev_used": False, "test_used": False, "audit_used": False, "automatic_dev_or_test": False,
        "files": {"f_terminal.pt": p["f_terminal"], "c_terminal.pt": {"sha256": "4" * 64, "size": 567},
            "f_internal_top200.npz": p["f_internal_top200"], "models_frozen.json": frozen_rec},
        "metrics": {"c": {"hits10": p["internal_c_hits"]}, "f": {"hits10": p["internal_f_hits"]}}, "stats": stats,
        "selection": {"selected_arm": "f", "selected_hits10": p["internal_f_hits"], "promote_internal_only": True,
            "tie_order": ["b", "c", "f"], "parent_hits10": p["internal_parent_hits"],
            "c_hits10": p["internal_c_hits"], "f_hits10": p["internal_f_hits"]}}
    frozen = {"identity": identity, "validation_used": False, "parent_b": identity["inputs"]["b_terminal"],
        "models": {m: c["files"][m + "_terminal.pt"] for m in ("c", "f")}}
    collection = {"version": 1, "kind": "catalog_large_objective_pair_collection_v1", "complete": True,
        "reference": p["pair_kernel"], "plan_sha256": p["pair_plan_sha256"], "files": {
            "completion.json": completion_rec, "models_frozen.json": frozen_rec, "f_terminal.pt": p["f_terminal"]}}
    records = {"completion.json": completion_rec, "models_frozen.json": frozen_rec}
    check_pair(c, frozen, collection, p, records); ok(True)
    for mutate in (lambda v: v["selection"].update(selected_arm="c"), lambda v: v["stats"]["f"].update(applied=249),
            lambda v: v["stats"]["f"].update(batch_sequence_sha256="0" * 64),
            lambda v: v["identity"]["inputs"]["b_anchors"].update(sha256="0" * 64)):
        bad = copy.deepcopy(c); mutate(bad)
        fails(lambda: check_pair(bad, frozen, collection, p, records), 7)
    fails(lambda: check_pair(c, {**frozen, "validation_used": True}, collection, p, records), 7)
    fails(lambda: check_pair(c, frozen, {**collection, "complete": False}, p, records), 7)
    # Writer-shaped JSON fixture: the expected cfg is produced by the real frozen pure writer.
    contract = export_contract()
    cfg_f = contract["scoring_config"](EXPORT[1], SimpleNamespace(completion_sha=p["completion_sha256"],
        prepared_sha=contract["PREPARED_SHA"], f_terminal_sha=p["f_terminal"]["sha256"], b_anchors_sha=anchor["sha256"]), identity["assets"])
    model_f = hashlib.sha256(canon(cfg_f)).hexdigest()
    tracker = {"pair/completion.json": completion_rec, "pair/models_frozen.json": frozen_rec,
        "pair/collection_receipt.json": collect_rec, "export/dev_scores.npz": {"sha256": "5" * 64, "size": 1234},
        "export/replay_proof.json": {"sha256": "6" * 64, "size": 2345}}
    r = {"kind": "catalog_objective_f_dev_export_receipt_v1", "version": 1, "complete": True,
        "source_sha256": EXPORT[1], "split": "dev", "protocol": contract["CONFIG"], "checkpoint_sha256": p["f_terminal"]["sha256"],
        "model_sha256": model_f, "scoring_config_sha256": model_f, "file": tracker["export/dev_scores.npz"],
        "replay_proof_sha256": tracker["export/replay_proof.json"]["sha256"], "rows": 2000, "pool_width": 600,
        "internal_metrics_seen": True, "original_dev_candidate_metrics_seen": False, "dev_gold_read": False,
        "training": False, "test_used": False, "csv_created": False, "quality_seen": False,
        "model_proof": identity["inputs"]["model_proof"], "assets": identity["assets"],
        "inputs": {"completion": completion_rec, "models_frozen": frozen_rec, "collection_receipt": collect_rec,
            "f_terminal": p["f_terminal"], "f_top200": p["f_internal_top200"], "b_anchors": anchor,
            "decision": {"sha256": "7" * 64, "size": 321}},
        "parent_inputs": {"manifest": {"sha256": "b5e8a5b91bac66f56b0a6870d85c9ef5076caaa81c6dbd972b545fa7e9295be9", "size": 8115},
            "dev_npz": {"sha256": "72c70fdeeaf415a2abda2cd14adbf7dac2d16d034785d0ceb36b395511f4255b", "size": 12579770},
            "native_pool": {"sha256": sib.NATIVE_DEV_POOL_SHA, "size": 4856512}, "archive": None}}
    proof_f = {"kind": "catalog_objective_f_internal_replay_v1", "arm": "f", "rows": 1600, "top": 200,
        "top200_bit_equal": True, "f_top200": p["f_internal_top200"], "f_terminal": p["f_terminal"], "b_anchors": anchor, "dev_opened": False}
    ok(typed_equal(check_receipt(r, proof_f, p, c, tracker), cfg_f))
    for key, value in (("source_sha256", "0" * 64), ("checkpoint_sha256", "0" * 64), ("quality_seen", True),
            ("rows", 1600), ("pool_width", 50), ("scoring_config_sha256", "0" * 64)):
        fails(lambda k=key, v=value: check_receipt({**r, k: v}, proof_f, p, c, tracker), 7)
    for key, value in (("dev_opened", True), ("top200_bit_equal", False), ("arm", "c"), ("rows", 512)):
        fails(lambda k=key, v=value: check_receipt(r, {**proof_f, k: v}, p, c, tracker), 7)
    math_fns = fr.pure_math(ROOT / "gpu_late_fusion.py", lt.PINS["math"])
    rng = np.random.default_rng(152); n, width = 5, 18
    pool = np.tile(np.arange(width, dtype=np.int32), (n, 1))
    ranks = {k: np.tile(np.arange(width, dtype=np.int32), (n, 1)) for k in lt.ORDER[:3]}
    sources = {k: (pool, rng.normal(size=pool.shape).astype(np.float32)) for k in lt.ORDER[3:]}
    gold = np.arange(n, dtype=np.int32); ids = np.array(["fabricated_%d" % i for i in range(n)])
    terms = lt.component_terms(math_fns, pool, ranks, sources)
    cached = lt.top_k(math_fns, pool, lt.frozen_sum(terms)); large_scores = rng.normal(size=pool.shape).astype(np.float32)
    public_terms = dict(terms); public_terms["large"] = math_fns["source_rrf"](pool, large_scores)
    public = lt.top_k(math_fns, pool, lt.frozen_sum(public_terms))
    gate_scores = rng.normal(size=pool.shape).astype(np.float32)
    lambda_terms = dict(public_terms); lambda_terms["tree"] = math_fns["source_rrf"](pool, gate_scores)
    incumbent = lt.top_k(math_fns, pool, lt.frozen_sum(lambda_terms))
    candidate_scores = rng.normal(size=pool.shape).astype(np.float32)
    expected_terms = dict(terms); expected_terms["large"] = math_fns["source_rrf"](pool, candidate_scores)
    expected = lt.top_k(math_fns, pool, lt.frozen_sum(expected_terms))
    inputs = {"pool": pool, "ranks": ranks, "sources": sources, "gold": gold, "ids": ids,
        "cached_top": cached, "parent_top": public}
    ok(np.array_equal(replace_public_large(math_fns, inputs, pool, candidate_scores), expected))
    ok(expected_terms["tree"] is terms["tree"] and list(lt.ORDER).index("large") == 10 and lt.WEIGHTS["large"] == 2.0)
    ok(not np.array_equal(expected, base.replace_large(math_fns, inputs, lambda: (pool, gate_scores), pool, candidate_scores)))
    with tempfile.TemporaryDirectory(prefix="objective_f_fake_") as td:
        path = Path(td) / "top10.npz"
        def store(a, b):
            with path.open("wb") as stream: np.savez(stream, parent=a, query_family_lambdarank=b)
        store(public, incumbent); calls = []
        def old_large(): calls.append("large"); return pool, large_scores
        def gate(): calls.append("gate"); return pool, gate_scores
        def proof(): calls.append("proof")
        def decoder(): calls.append("decode"); need(calls[-2] == "proof", 99); return pool, candidate_scores
        oh, ph, ih = (lt.hits(a, gold) for a in (cached, public, incumbent))
        got = replay_then_decode(math_fns, inputs, old_large, gate, path, proof, decoder, ih, (oh, ph))
        ok(all(np.array_equal(a, b) for a, b in zip(got, (public, incumbent, expected))))
        ok(calls == ["large", "gate", "proof", "decode"])
        for bad_public, bad_inc in ((public[:, ::-1].copy(), incumbent), (public, incumbent[:, ::-1].copy())):
            store(bad_public, bad_inc); calls.clear()
            fails(lambda: replay_then_decode(math_fns, inputs, old_large, gate, path, proof, decoder, ih, (oh, ph)), 7)
            ok("decode" not in calls and "proof" not in calls)
        store(public, incumbent); calls.clear()
        def bad_proof(): raise Error(4)
        fails(lambda: replay_then_decode(math_fns, inputs, old_large, gate, path, bad_proof, decoder, ih, (oh, ph)), 4)
        ok("decode" not in calls)
        sha_before = sha(path); path.write_bytes(path.read_bytes() + b"tamper")
        fails(lambda: verify(path, sha_before), 7)
    cfg = {"kind": "catalog_objective_f_scoring_v1", "version": 1}; model = hashlib.sha256(canon(cfg)).hexdigest()
    receipt = {"model_sha256": model, "checkpoint_sha256": "d" * 64}
    z = {"pool": pool, "scores": candidate_scores, "query_ids": ids, "model_sha256": np.array(model),
        "checkpoint_sha256": np.array("d" * 64), "scoring_config_json": np.array(canon(cfg).decode()),
        "data_hashes_json": np.array(canon(fr.DATA_HASHES).decode())}
    check_export(z, receipt, pool, ids, cfg); ok(True)
    for k, v in (("pool", pool.astype(np.int64)), ("query_ids", ids[::-1]), ("scores", candidate_scores.astype(np.float64)),
            ("checkpoint_sha256", np.array("0" * 64)), ("model_sha256", np.array("0" * 64)),
            ("scoring_config_json", np.array(json.dumps(cfg, indent=2)))):
        fails(lambda k=k, v=v: check_export({**z, k: v}, receipt, pool, ids, cfg))
    bad_scores = candidate_scores.copy(); bad_scores[0, 0] = np.nan
    fails(lambda: check_export({**z, "scores": bad_scores}, receipt, pool, ids, cfg), 6)
    padded = pool.copy(); padded[:, -1] = -1; padded_scores = candidate_scores.copy(); padded_scores[:, -1] = -np.inf
    check_export({**z, "pool": padded, "scores": padded_scores}, receipt, padded, ids, cfg); ok(True)
    for bad_pad in (0.0, np.nan):
        bad_scores = padded_scores.copy(); bad_scores[:, -1] = bad_pad
        fails(lambda: check_export({**z, "pool": padded, "scores": bad_scores}, receipt, padded, ids, cfg), 6)
    tied = base.compare(incumbent, incumbent, gold)
    ok(tied["wins"] == tied["losses"] == 0 and not (tied["new_hits"] > tied["incumbent_hits"]))
    return {"self_test_passed": 1, "checks": count, "actual_data": 0, "model_loads": 0, "api_calls": 0}


def main(argv=None):
    class Parser(argparse.ArgumentParser):
        def error(self, message): raise Error(2)
    parser = Parser(description=__doc__); sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("self-test"); run = sub.add_parser("evaluate")
    for k in ("root", "large-run", "large-completion-sha", "large-decision", "large-decision-sha", "large-result", "global-result",
            "lambda-run", "lambda-completion-sha", "lambda-plan", "lambda-plan-sha", "lambda-decision", "lambda-decision-sha",
            "incumbent-result", "incumbent-top10", "incumbent-selection", "wave", "pair-dir", "collection-receipt", "predeclaration",
            "export", "export-receipt-sha", "decision", "decision-sha", "output-dir"):
        run.add_argument("--" + k, required=True)
    run.add_argument("--max-seconds", type=float, default=1800.0)
    try:
        a = parser.parse_args(argv); result = self_test() if a.command == "self-test" else execute(a)
        print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True); return 0
    except BaseException as e:
        code = getattr(e, "code", 8); code = code if type(code) is int and 1 <= code <= 99 else 8
        print(json.dumps({"error": code}), flush=True); return code


if __name__ == "__main__": raise SystemExit(main())
