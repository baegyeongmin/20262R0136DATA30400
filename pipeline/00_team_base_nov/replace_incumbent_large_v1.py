"""Fixed-recipe DEV adapter: replace ONLY the incumbent's Large term by the own-warm LoRA Large DEV export.

    python replace_incumbent_large_v1.py run --root R --run-dir <large run dir> --completion-sha SHA \
        --decision DECISION.json --decision-sha SHA --output-dir R/output/NEW
    python replace_incumbent_large_v1.py self-test     (fabricated arrays + real plan/recipe/source METADATA only)

PM_LARGE_WARM_LORA_PLAN_20261125.json (3e079dbf) fusion: ONE configuration. Replace only the original Large score
component, weight 2, offset 30; the other 11 weights, ties and missing rules are unchanged; accept only integer
hits strictly greater than 1493 over 2000 queries. The parent replay, its 12-term float32 sum order, the pinned
gpu_late_fusion helpers and the input pins are REUSED from the frozen replace_incumbent_ltr_v1.py (4c4c9387), which
in turn reuses replay_incumbent_test_v1.py (7629c54a). Neither is modified.
Export ABI (gpu_large_warm_lora_v1.py 1203c044, finish_dev, read as source only):
 - <run>/completion.json: identity, adapter_sha256, dev_receipt_sha256, updates 500, dev_selected false, test_used false;
 - <run>/dev_receipt.json: signature(identity), adapter, file record of dev_scores.npz, metrics_sha256;
 - <run>/dev_scores.npz: pool int32[2000,600] (the native DEV600 pool), scores float32 (pads -inf), query_embeddings,
   checkpoint_sha256 (= adapter), model_sha256 (= signature{warm, adapter, CONFIG}), scoring_config_json
   (= identity + adapter/model/terminal flags);
 - <run>/adapter_terminal.pt (hashed only).
 dev_metrics.json is ONLY hashed, never read (no new metric is seen before the replay and decision).
Order: hash every input, plus completion (--completion-sha) and decision (--decision-sha), BEFORE decoding any new
score; fresh output with attempt.json; the parent replay must equal the cached pack top-10 and 1493 hits; only then
the new Large term; strict > 1493; re-hash; publish result.json LAST. No grid, TEST, CSV, training, API or model.
Errors: 2 CLI/path, 3 missing, 4 exists, 6 non-finite, 7 integrity/lineage.
"""
from __future__ import annotations
import argparse, ast, hashlib, importlib.util, json, os, sys, tempfile
from pathlib import Path
import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
LTR_ADAPTER = ("replace_incumbent_ltr_v1.py", "4c4c938725718376fc6db99f023722b19bd492700ca164e748d784d3f50c0060")
CORE = ("gpu_large_warm_lora_v1.py", "1203c0440bc9c8c36861c37ee96e906817aff4a903ed13851d41e1601d179d6c")
PLAN = ("PM_LARGE_WARM_LORA_PLAN_20261125.json", "3e079dbf0d0ee5b599581bcfbe092e9057691c2afe69f55c56e22b0355fe79f8")
SLOT, NAME = "large", "large_warm_lora"
NATIVE_POOL_REL = "gpu_runs/e5_seal_v1/pool_dev.npz"
CORE_PINS = ("WARM_SHA", "ANCHORS_SHA", "PREPARER_SHA", "PARENT_KERNEL", "PARENT_PROOFS", "SMALL", "CONFIG", "MODEL", "REVISION")


def load_ltr():
    path = ROOT / LTR_ADAPTER[0]; data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != LTR_ADAPTER[1]: raise SystemExit(json.dumps({"error_code": 7}))
    spec = importlib.util.spec_from_file_location("frozen_ltr_replacement", path); m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m; spec.loader.exec_module(m)
    if hashlib.sha256(path.read_bytes()).hexdigest() != LTR_ADAPTER[1]: raise SystemExit(json.dumps({"error_code": 7}))
    return m


lt = load_ltr(); fr = lt.fr
Error, need, sha, verify, read, canonical = lt.Error, lt.need, lt.sha, lt.verify, fr.read, fr.canonical
signature = fr.legacy_signature  # == core signature(): json.dumps(sort_keys=True) default separators
ORDER, WEIGHTS = fr.ORDER, fr.WEIGHTS
need(WEIGHTS[SLOT] == 2. and ORDER.index(SLOT) == 10 and fr.SOURCE_WIDTHS[SLOT] == 600)


def literal(node):
    """ast.literal_eval plus the one non-literal form the core uses: [list] * int (e.g. review_caps)."""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        left, right = literal(node.left), literal(node.right); need(type(left) is list and type(right) is int, 3); return left * right
    if isinstance(node, ast.Dict): return {literal(k): literal(v) for k, v in zip(node.keys, node.values)}
    if isinstance(node, ast.List): return [literal(e) for e in node.elts]
    if isinstance(node, ast.Tuple): return tuple(literal(e) for e in node.elts)
    return ast.literal_eval(node)


def core_constants(path):
    """Literal constants of the pinned core, parsed by AST (never executed; it imports torch)."""
    verify(path, CORE[1]); tree = ast.parse(Path(path).read_text(encoding="utf-8")); out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                names = [t.id] if isinstance(t, ast.Name) else [e.id for e in t.elts] if isinstance(t, ast.Tuple) else []
                values = [node.value] if isinstance(t, ast.Name) else list(node.value.elts) if isinstance(node.value, ast.Tuple) else []
                for n, v in zip(names, values):
                    if n in CORE_PINS: out[n] = literal(v)
    need(set(out) == set(CORE_PINS), 3); return out


def check_plan(plan, core):
    f = plan["fusion"]
    need(plan["source_sha256"] == CORE[1] and plan["protocol"] == core["CONFIG"] and plan["test_used"] is False and plan["audit_used"] is False)
    need(f["configurations"] == 1 and f["parent_hits_at10"] == lt.PARENT_HITS and f["accept_only_integer_hits_strictly_greater_than"] == lt.PARENT_HITS)
    need(f["queries"] == lt.NDEV and f["recipe_sha256"] == lt.RECIPE_SHA and f["recipe_fingerprint"] == fr.RECIPE_FP)
    need(plan["parent"]["weights_sha256"] == core["WARM_SHA"] and plan["parent"]["anchors_sha256"] == core["ANCHORS_SHA"] and plan["parent"]["kernel"] == core["PARENT_KERNEL"])
    return plan["native_dev_pool_sha256"], plan["prepared_sha256"]


def check_identity(identity, core, dev_pool_sha, prepared_sha):
    need(identity["code_sha256"] == CORE[1] and identity["config"] == core["CONFIG"] and identity["plan_sha256"] == PLAN[1])
    need(identity["kind"] == core["CONFIG"]["kind"] and identity["model"] == core["MODEL"] and identity["revision"] == core["REVISION"])
    need(identity["prepared_sha256"] == prepared_sha and identity["preparer_sha256"] == core["PREPARER_SHA"] and identity["dev_pool_sha256"] == dev_pool_sha)
    need(identity["warm_sha256"] == core["WARM_SHA"] and identity["anchors_sha256"] == core["ANCHORS_SHA"] and identity["public_assets_sha256"] == core["SMALL"])
    need(identity["parent_kernel"] == core["PARENT_KERNEL"] and identity["parent_metadata"] == core["PARENT_PROOFS"])  # all 3 proofs supplied


def check_run(run, completion_sha, core, dev_pool_sha, prepared_sha):
    """Completion/receipt/adapter provenance by hash; dev_metrics.json hashed only. Returns verified records."""
    run = Path(run); records = {"completion.json": verify(run / "completion.json", completion_sha)}
    c = read(run / "completion.json")
    need(set(c) == {"identity", "adapter_sha256", "dev_receipt_sha256", "updates", "dev_selected", "test_used"})
    need(c["updates"] == 500 and c["dev_selected"] is False and c["test_used"] is False)
    check_identity(c["identity"], core, dev_pool_sha, prepared_sha)
    records["dev_receipt.json"] = verify(run / "dev_receipt.json", c["dev_receipt_sha256"]); r = read(run / "dev_receipt.json")
    need(r["identity"] == signature(c["identity"]) and r["adapter_sha256"] == c["adapter_sha256"] and r["test_used"] is False)
    records["dev_scores.npz"] = verify(run / "dev_scores.npz", r["file"]["sha256"]); need(records["dev_scores.npz"]["size"] == r["file"]["size"])
    records["dev_metrics.json"] = verify(run / "dev_metrics.json", r["metrics_sha256"])  # never opened
    records["adapter_terminal.pt"] = verify(run / "adapter_terminal.pt", c["adapter_sha256"])
    return records, c


def check_export(z, completion, core, large_pool):
    """dev_scores.npz exact ABI and provenance; new native600 pool == the original Large DEV pool bitwise."""
    need(set(z) == {"pool", "scores", "query_embeddings", "checkpoint_sha256", "model_sha256", "scoring_config_json"}, 3)
    pool, scores, adapter = z["pool"], z["scores"], completion["adapter_sha256"]
    need(pool.dtype == np.int32); valid = lt.validate_pool(pool, lt.NDEV, 600, at_least=lt.K); need(np.array_equal(pool, large_pool))
    need(scores.dtype == np.float32 and scores.shape == pool.shape)
    need(bool(np.isfinite(scores[valid]).all()), 6); need(bool(np.isneginf(scores[~valid]).all()), 6)
    q = z["query_embeddings"]; need(q.ndim == 2 and q.shape[0] == lt.NDEV and q.dtype == np.float32 and bool(np.isfinite(q).all()), 6)
    model = signature({"warm": core["WARM_SHA"], "adapter": adapter, "config": core["CONFIG"]})
    need(str(z["checkpoint_sha256"]) == adapter and str(z["model_sha256"]) == model)
    need(json.loads(str(z["scoring_config_json"])) == {**completion["identity"], "adapter_sha256": adapter, "model_sha256": model,
        "applied_updates": 500, "terminal_only": True, "selection_biased_dev": True, "parent_dev_selected": True, "anonymous_rows": True})
    return pool, scores


KERNEL = "pure30101/data304-large-warm-lora-20261125"


def check_decision(decision, completion_sha):
    """Shared PM decision ABI (same file the final-next collector uses): required subset exact, extra keys allowed.
    Returns the bound kernel version and collector launch-binding SHA for the result receipt."""
    required = {"version": 1, "kind": "large_fixed_replacement_decision_v1", "signed_by": "PM", "slot": SLOT, "replacement_weight": 2,
        "candidate": "terminal500", "rule": "strictly_greater_than_parent", "parent_hits": lt.PARENT_HITS, "recipe_sha256": lt.RECIPE_SHA,
        "plan_sha256": PLAN[1], "source_sha256": CORE[1], "completion_sha256": completion_sha, "metrics_seen_before_declaration": False,
        "test_used": False, "allow_quality_release": True}
    need(isinstance(decision, dict) and all(k in decision and type(decision[k]) is type(v) and decision[k] == v for k, v in required.items()))
    kernel = decision.get("kernel"); need(type(kernel) is str and kernel.rsplit("/", 1)[0] == KERNEL)
    version = kernel.rsplit("/", 1)[1]; need(version.isdigit() and not version.startswith("0"))
    binding = decision.get("launch_binding_sha256"); need(type(binding) is str and len(binding) == 64 and all(c in "0123456789abcdef" for c in binding))
    return {"kernel": kernel, "kernel_version": int(version), "launch_binding_sha256": binding}


def decide(parent_hits, new_hits):
    return {"winner": NAME if new_hits > parent_hits else None, "hits": new_hits, "parent_hits": parent_hits, "strict_gain": new_hits > parent_hits}


def evaluate(math, inputs, load_export, decision_sha, output, records, rehash, bound=None):
    out = Path(output); need(not out.exists(), 4); out.mkdir(parents=True)
    (out / "attempt.json").write_bytes(canonical({"version": 1, "kind": "large_fixed_replacement_attempt_v1", "source_sha256": sha(__file__),
        "inputs": records, "decision_sha256": decision_sha, "metrics_computed": False}) + b"\n")
    pool = inputs["pool"]; terms = lt.component_terms(math, pool, inputs["ranks"], inputs["sources"])
    parent_top = lt.top_k(math, pool, lt.frozen_sum(terms)); need(np.array_equal(parent_top, inputs["cached_top"]))
    parent = lt.hits(parent_top, inputs["gold"]); need(parent == lt.PARENT_HITS)  # exact parent BEFORE any new score is decoded
    native, scores = load_export()
    swapped = dict(terms); swapped[SLOT] = math["align"](pool, native, math["source_rrf"](native, scores))
    top = lt.top_k(math, pool, lt.frozen_sum(swapped)); new = lt.hits(top, inputs["gold"]); result = decide(parent, new)
    rehash()
    with tempfile.TemporaryDirectory(prefix=".large_replace_", dir=out.parent) as td:
        tmp = Path(td)
        with (tmp / "replacement_dev_top10.npz").open("xb") as f: np.savez_compressed(f, parent=parent_top, **{NAME: top}); f.flush(); os.fsync(f.fileno())
        receipt = {"version": 1, "kind": "large_fixed_replacement_dev_v1", "source_sha256": sha(__file__), "recipe_sha256": lt.RECIPE_SHA,
            "plan_sha256": PLAN[1], "slot": SLOT, "slot_weight": 2., "offset": 30, "term_order": list(ORDER), "sum_dtype": "float32",
            "full_recompute": True, "configurations": 1, "parent_hits": parent, "parent_top10_equals_cached_pack": True, "new_hits": new,
            "decision": result, "decision_sha256": decision_sha, "decision_binding": bound, "single_shared_decision": True, "inputs": records,
            "files": {"replacement_dev_top10.npz": {"size": (tmp / "replacement_dev_top10.npz").stat().st_size, "sha256": sha(tmp / "replacement_dev_top10.npz")}},
            "dev_metrics_read": False, "standalone_dev_metrics_gate_used": False,
            "decision_inputs": ["parent_hits", "fused_new_hits"], "selection_biased_dev": True, "test_used": False, "audit_used": False, "weight_grid": False, "training": False, "csv_created": False}
        (tmp / "result.json").write_bytes(canonical(receipt) + b"\n")
        for n in ("replacement_dev_top10.npz", "result.json"): os.link(tmp / n, out / n)
    return {"parent_hits": parent, "new_hits": new, "strict_gain": int(result["strict_gain"]), "result_sha256": sha(out / "result.json")}


def run(args):
    root = Path(args.root).resolve(); output = Path(args.output_dir).absolute(); runp = Path(args.run_dir).resolve()
    need(root.is_dir() and not output.exists() and not any(p.is_symlink() for p in (output, *output.parents)), 4)
    need(output.resolve().is_relative_to(root / "output") and output.resolve() != root / "output", 2)
    # 1. Every hash, including completion and the predeclared decision, BEFORE any new score is decoded.
    paths = {k: root / v for k, v in lt.REL.items()}; scores = {k: root / v for k, v in lt.DEV_SCORE_REL.items()}
    records = {lt.REL[k]: verify(p, lt.PINS[k]) for k, p in paths.items()}
    records.update({lt.DEV_SCORE_REL[k]: verify(p, fr.DEV_PINS[k]) for k, p in scores.items()})
    for n, h in (LTR_ADAPTER, CORE, lt.FROZEN, PLAN): records[n] = verify(ROOT / n, h)
    core = core_constants(ROOT / CORE[0]); dev_pool_sha, prepared_sha = check_plan(read(ROOT / PLAN[0]), core)
    run_records, completion = check_run(runp, args.completion_sha, core, dev_pool_sha, prepared_sha)
    records.update({"run/" + k: v for k, v in run_records.items()})
    records[NATIVE_POOL_REL] = verify(root / NATIVE_POOL_REL, dev_pool_sha)  # plan native_dev_pool_sha256 cbb1c1ac
    records["decision.json"] = verify(args.decision, args.decision_sha)
    bound = check_decision(read(args.decision), args.completion_sha)
    # 2. Parent inputs, decoded exactly as the frozen LTR adapter (same checks, same order).
    metadata = fr.validate_recipe(read(paths["recipe"]), read(paths["prediction"]), read(paths["pm"]))
    math = fr.pure_math(paths["math"], lt.PINS["math"])
    with np.load(paths["order"], allow_pickle=False) as z: products, ids = z["products_ids"].astype(str), z["dev_ids"].astype(str)
    need(products.shape == (lt.CATALOG,) and ids.shape == (lt.NDEV,) and fr.legacy_signature(ids.tolist()) == lt.DEV_QUERY_LEGACY_SHA)
    need(fr.fingerprint(products.tolist()) == lt.CANONICAL_CATALOG_SHA)
    with np.load(paths["sparse_pack"], allow_pickle=False) as z:
        need(set(z.files) == {"pool", "query_ids", "sparse_rank", "word_rank", "category_rank", "first100"}, 3)
        pool = z["pool"]; valid = lt.validate_pool(pool, lt.NDEV, lt.WIDTH, at_least=lt.K)
        need(z["query_ids"].astype(str).tolist() == ids.tolist() and fr.legacy_pool_hash(pool) == lt.DEV_POOL_LEGACY_SHA)
        ranks = {n: z[n + "_rank"] for n in ORDER[:3]}
    for r in ranks.values(): need(r.dtype == np.int32 and r.shape == pool.shape and bool((r[~valid] == -1).all()))
    sources = {}
    for n in ORDER[3:]:
        with np.load(scores[n], allow_pickle=False) as z:
            need({"pool", "scores", "query_ids", "checkpoint_sha256", "scoring_config_json", "data_hashes_json"} <= set(z.files), 3)
            native, s = z["pool"], z["scores"].astype(np.float32)
            meta = {"checkpoint_sha256": str(z["checkpoint_sha256"]), "scoring_config_json": str(z["scoring_config_json"]), "data_hashes": json.loads(str(z["data_hashes_json"]))}
            need(z["query_ids"].astype(str).tolist() == ids.tolist())
        v = lt.validate_pool(native, lt.NDEV, fr.SOURCE_WIDTHS[n]); need(s.shape == native.shape and bool(np.isfinite(s[v]).all()), 6)
        need(meta == metadata[n]); sources[n] = (native, s)
    with np.load(root / NATIVE_POOL_REL, allow_pickle=False) as z:
        need("pool" in z.files and "query_ids" in z.files, 3); native600 = z["pool"]
        need(z["query_ids"].astype(str).tolist() == ids.tolist())  # native pool rows in order.npz dev order
    need(np.array_equal(native600.astype(np.int64), sources[SLOT][0].astype(np.int64)))  # original large DEV pool == native DEV600 file
    with np.load(paths["cached"], allow_pickle=False) as z:
        need(set(z.files) == {"pool", "scores", "query_ids"} and np.array_equal(z["pool"], pool) and z["query_ids"].astype(str).tolist() == ids.tolist())
        cached_top = lt.top_k(math, pool, z["scores"].astype(np.float32))
    with np.load(paths["labels"], allow_pickle=False) as z: need("dev_labels" in z.files, 3); gold = z["dev_labels"]
    need(gold.shape == (lt.NDEV,) and gold.dtype.kind in "iu" and bool(((gold >= 0) & (gold < lt.CATALOG)).all()))
    def load_export():  # decoded only after the exact parent replay
        with np.load(runp / "dev_scores.npz", allow_pickle=False) as z: arrays = {k: z[k] for k in z.files}
        return check_export(arrays, completion, core, sources[SLOT][0])
    def rehash():
        for rel, rec in records.items():
            p = (runp / rel[4:] if rel.startswith("run/") else Path(args.decision) if rel == "decision.json" else
                 ROOT / rel if rel in (LTR_ADAPTER[0], CORE[0], lt.FROZEN[0], PLAN[0]) else root / rel)
            need(verify(p, rec["sha256"]) == rec)
    out = evaluate(math, {"pool": pool, "ranks": ranks, "sources": sources, "gold": gold, "cached_top": cached_top}, load_export,
        args.decision_sha, output, records, rehash, bound)
    return out


def self_test():
    checks = 0
    def check(v):
        nonlocal checks
        need(v, 99); checks += 1
    def fails(fn, code):
        nonlocal checks
        try: fn()
        except Error as e: need(e.code == code, 99)
        else: need(False, 99)
        checks += 1
    # REAL metadata: core constants (AST), plan fusion/protocol, recipe weight/slot lineage
    core = core_constants(ROOT / CORE[0]); plan = read(ROOT / PLAN[0]); verify(ROOT / PLAN[0], PLAN[1])
    dev_pool_sha, prepared_sha = check_plan(plan, core)
    check(dev_pool_sha == "cbb1c1ac845b2765af83cdd0ba612bba9f38cf0bffdd09e83217ea7fa1a19632" and prepared_sha.startswith("b5e8a5b9"))
    check(set(core["PARENT_PROOFS"]) == {"parent_manifest", "parent_selection", "anchor_derivation"} and core["CONFIG"]["updates"] == 500)
    if (ROOT / lt.REL["recipe"]).is_file():
        recipe = read(ROOT / lt.REL["recipe"]); check(recipe["weights"]["large"] == 2. and recipe["offset"] == 30 and fr.input_hashes(recipe["dev_inputs"]) == fr.DEV_PINS)
    math = fr.pure_math(ROOT / lt.REL["math"], lt.PINS["math"])
    saved = dict(NDEV=lt.NDEV, CATALOG=lt.CATALOG, WIDTH=lt.WIDTH, PARENT_HITS=lt.PARENT_HITS)
    try:
        lt.NDEV, lt.CATALOG, lt.WIDTH = 40, 500, 600
        rng = np.random.default_rng(11)
        pool = np.stack([np.concatenate([rng.choice(500, 30, replace=False), np.full(570, -1)]) for _ in range(40)]).astype(np.int32)
        pool[0, 25:30] = -1; valid = pool >= 0
        ranks = {n: np.where(valid, np.argsort(np.argsort(np.where(valid, rng.random(pool.shape), 9.), 1), 1), -1).astype(np.int32) for n in ORDER[:3]}
        def source(width):
            native = np.full((40, width), -1, np.int32)
            for i, row in enumerate(pool):
                items = np.concatenate([rng.permutation(row[row >= 0])[:min(width, 30) - 3], rng.choice(np.setdiff1d(np.arange(500), row), 3, replace=False)])
                native[i, :len(items)] = items
            s = rng.standard_normal(native.shape).astype(np.float32); s[:, :2] = s[:, :1]; return native, s
        sources = {n: source(200 if n == "ce" else 400 if n in ("ltr", "tree") else 600) for n in ORDER[3:]}
        sources["large"] = (pool.copy(), np.where(valid, rng.standard_normal(pool.shape), -np.inf).astype(np.float32))  # native600 == parent pool
        terms = lt.component_terms(math, pool, ranks, sources); parent_sum = lt.frozen_sum(terms)
        running = 0  # literal transcription of the frozen replay loop
        for n in ORDER[:3]: running = running + WEIGHTS[n] * math["rank_term"](ranks[n])
        for n in ORDER[3:]:
            t = math["align"](pool, sources[n][0], math["source_rrf"](*sources[n]))
            if WEIGHTS[n]: running = running + WEIGHTS[n] * t
        check(np.array_equal(parent_sum.view(np.uint32), running.view(np.uint32)))
        parent_top = lt.top_k(math, pool, parent_sum); gold = parent_top[:, 0].copy(); gold[:12] = pool[:12, 20]; lt.PARENT_HITS = lt.hits(parent_top, gold)
        better = sources["large"][1].copy()
        for i in range(40): better[i, pool[i] == gold[i]] = 99.
        swapped = dict(terms); swapped[SLOT] = math["align"](pool, pool, math["source_rrf"](pool, better)); full = lt.frozen_sum(swapped)
        short = parent_sum - 2. * terms[SLOT] + 2. * swapped[SLOT]
        check(not np.array_equal(full.view(np.uint32), short.view(np.uint32)))  # recompute, never parent - old + new
        check(lt.frozen_sum({**terms}).tobytes() == parent_sum.tobytes())
        good_decision = {"kind": "large_fixed_replacement_decision_v1", "version": 1, "signed_by": "PM", "kernel": KERNEL + "/6", "slot": SLOT,
            "replacement_weight": 2, "candidate": "terminal500", "rule": "strictly_greater_than_parent", "parent_hits": lt.PARENT_HITS,
            "recipe_sha256": lt.RECIPE_SHA, "plan_sha256": PLAN[1], "source_sha256": CORE[1], "completion_sha256": "c" * 64,
            "launch_binding_sha256": "b" * 64, "metrics_seen_before_declaration": False, "test_used": False, "allow_quality_release": True}
        check(check_decision(good_decision, "c" * 64) == {"kernel": KERNEL + "/6", "kernel_version": 6, "launch_binding_sha256": "b" * 64})
        check(check_decision({**good_decision, "collector_note": "extra keys allowed"}, "c" * 64)["kernel_version"] == 6)
        for k, v in (("slot", "tree"), ("replacement_weight", 1), ("replacement_weight", 2.0), ("candidate", "best"), ("rule", "ge"), ("parent_hits", 1492),
                ("completion_sha256", "0" * 64), ("source_sha256", "2ddaa880" + "0" * 56), ("plan_sha256", "0" * 64), ("signed_by", "x"),
                ("metrics_seen_before_declaration", True), ("test_used", True), ("allow_quality_release", False), ("version", True),
                ("kernel", "pure30101/other/6"), ("kernel", KERNEL), ("kernel", KERNEL + "/0"), ("kernel", KERNEL + "/x"),
                ("launch_binding_sha256", "short"), ("launch_binding_sha256", None)):
            fails(lambda k=k, v=v: check_decision({**good_decision, k: v}, "c" * 64), 7)
        for k in ("kernel", "launch_binding_sha256", "allow_quality_release", "completion_sha256"):
            fails(lambda k=k: check_decision({x: y for x, y in good_decision.items() if x != k}, "c" * 64), 7)
        # ties: equal new scores rank by native position; pads contribute exactly 0
        tied = math["source_rrf"](pool, np.where(valid, np.float32(1.), -np.inf).astype(np.float32))
        check(np.allclose(tied[1, :30], 1. / (31. + np.arange(30))) and not tied[~valid].any())
        check(not math["align"](pool, pool, tied)[~valid].any() and np.array_equal(math["align"](pool, pool, tied), tied))
        check(decide(5, 6)["winner"] == NAME and decide(5, 5)["winner"] is None and decide(5, 4)["strict_gain"] is False)
        # provenance fixtures (fabricated identity in the exact core shape)
        identity = {"version": 1, "kind": core["CONFIG"]["kind"], "model": core["MODEL"], "revision": core["REVISION"], "public_assets_sha256": core["SMALL"],
            "code_sha256": CORE[1], "config": core["CONFIG"], "plan_sha256": PLAN[1], "prepared_sha256": prepared_sha, "preparer_sha256": core["PREPARER_SHA"],
            "warm_sha256": core["WARM_SHA"], "anchors_sha256": core["ANCHORS_SHA"], "parent_kernel": core["PARENT_KERNEL"], "parent_metadata": core["PARENT_PROOFS"],
            "dev_pool_sha256": dev_pool_sha, "prefix_ids": [23032, 1024], "group_sha256": "a" * 64, "gpus": 2, "visible_cuda_devices": 2, "precision": "fp16",
            "attention": "eager", "torch": "x", "cuda": "y", "pins": {}, "max_seconds": 10200}
        adapter = "e" * 64; model = signature({"warm": core["WARM_SHA"], "adapter": adapter, "config": core["CONFIG"]})
        cfg = {**identity, "adapter_sha256": adapter, "model_sha256": model, "applied_updates": 500, "terminal_only": True,
            "selection_biased_dev": True, "parent_dev_selected": True, "anonymous_rows": True}
        completion = {"identity": identity, "adapter_sha256": adapter, "dev_receipt_sha256": "f" * 64, "updates": 500, "dev_selected": False, "test_used": False}
        def export(**o):
            z = {"pool": pool.copy(), "scores": better, "query_embeddings": np.ones((40, 8), np.float32), "checkpoint_sha256": np.array(adapter),
                "model_sha256": np.array(model), "scoring_config_json": np.array(json.dumps(cfg, sort_keys=True))}
            z.update(o); return z
        ok = lambda z: check_export(z, completion, core, sources["large"][0])
        ok(export()); check(True)
        rows = pool.copy(); rows[[0, 1]] = rows[[1, 0]]
        cols = pool.copy(); cols[2, [0, 1]] = cols[2, [1, 0]]
        for z, code in ((export(pool=rows), 7), (export(pool=cols), 7), (export(pool=pool.astype(np.int64)), 7),
                (export(checkpoint_sha256=np.array("0" * 64)), 7), (export(model_sha256=np.array(signature({"warm": "x", "adapter": adapter, "config": core["CONFIG"]}))), 7),
                (export(scoring_config_json=np.array(json.dumps({**cfg, "applied_updates": 499}, sort_keys=True))), 7),
                (export(scoring_config_json=np.array(json.dumps({**cfg, "code_sha256": "0" * 64}, sort_keys=True))), 7),
                (export(scores=better.astype(np.float64)), 7), (export(extra=np.zeros(1)), 3)):
            fails(lambda z=z: ok(z), code)
        nan = better.copy(); nan[3, 0] = np.nan; fails(lambda: ok(export(scores=nan)), 6)
        pad = better.copy(); pad[0, 29] = 0.; fails(lambda: ok(export(scores=pad)), 6)  # pads must stay -inf
        for key, value in (("code_sha256", "0" * 64), ("dev_pool_sha256", "0" * 64), ("plan_sha256", "0" * 64), ("warm_sha256", "0" * 64),
                ("parent_metadata", {k: v for k, v in core["PARENT_PROOFS"].items() if k != "anchor_derivation"}), ("config", {**core["CONFIG"], "lr": 1e-3})):
            fails(lambda key=key, value=value: check_identity({**identity, key: value}, core, dev_pool_sha, prepared_sha), 7)
        check_identity(identity, core, dev_pool_sha, prepared_sha); check(True)
        with tempfile.TemporaryDirectory() as td:
            td = Path(td); run_dir = td / "run"; run_dir.mkdir()
            (run_dir / "adapter_terminal.pt").write_bytes(b"adapter"); adapter2 = sha(run_dir / "adapter_terminal.pt")
            with (run_dir / "dev_scores.npz").open("wb") as f: np.savez(f, **export())
            (run_dir / "dev_metrics.json").write_text('{"secret_metric": 1}')
            receipt = {"identity": signature(identity), "adapter_sha256": adapter2, "file": {"size": (run_dir / "dev_scores.npz").stat().st_size, "sha256": sha(run_dir / "dev_scores.npz")},
                "metrics_sha256": sha(run_dir / "dev_metrics.json"), "test_used": False}
            (run_dir / "dev_receipt.json").write_bytes(canonical(receipt))
            comp = {**completion, "adapter_sha256": adapter2, "dev_receipt_sha256": sha(run_dir / "dev_receipt.json")}
            (run_dir / "completion.json").write_bytes(canonical(comp))
            recs, c = check_run(run_dir, sha(run_dir / "completion.json"), core, dev_pool_sha, prepared_sha)
            check(set(recs) == {"completion.json", "dev_receipt.json", "dev_scores.npz", "dev_metrics.json", "adapter_terminal.pt"} and c == comp)
            fails(lambda: check_run(run_dir, "0" * 64, core, dev_pool_sha, prepared_sha), 7)
            (run_dir / "dev_metrics.json").write_text('{"secret_metric": 2}'); fails(lambda: check_run(run_dir, sha(run_dir / "completion.json"), core, dev_pool_sha, prepared_sha), 7)
            # end to end: parent first, export decoded only afterwards
            inputs = {"pool": pool, "ranks": ranks, "sources": sources, "gold": gold, "cached_top": parent_top}
            seen = []
            def loader(z=None):
                seen.append(1); return check_export(z or export(), completion, core, sources["large"][0])
            r = evaluate(math, inputs, loader, "d" * 64, td / "out", {}, lambda: None)
            res = json.loads((td / "out/result.json").read_bytes())
            check(r["new_hits"] > r["parent_hits"] == lt.PARENT_HITS and res["decision"]["winner"] == NAME and res["dev_metrics_read"] is False and seen == [1])
            same = lambda: check_export(export(scores=sources["large"][1]), completion, core, sources["large"][0])
            check(evaluate(math, inputs, same, "d" * 64, td / "same", {}, lambda: None)["new_hits"] == lt.PARENT_HITS)  # original source == parent
            check(json.loads((td / "same/result.json").read_bytes())["decision"]["winner"] is None)
            fails(lambda: evaluate(math, inputs, loader, "d" * 64, td / "out", {}, lambda: None), 4)
            seen.clear(); fails(lambda: evaluate(math, {**inputs, "cached_top": np.roll(parent_top, 1, 1)}, loader, "d" * 64, td / "o2", {}, lambda: None), 7)
            check(seen == [] and not (td / "o2/result.json").exists())  # export never decoded when the parent replay fails
            lt.PARENT_HITS += 1; fails(lambda: evaluate(math, inputs, loader, "d" * 64, td / "o3", {}, lambda: None), 7); lt.PARENT_HITS -= 1
            check(seen == [])
            def bad(): raise Error(7)
            fails(lambda: evaluate(math, inputs, loader, "d" * 64, td / "o4", {}, bad), 7); check(not (td / "o4/result.json").exists())
    finally:
        for k, v in saved.items(): setattr(lt, k, v)
    return {"self_test_passed": True, "checks": checks, "actual_arrays_used": False, "network_used": False, "gpu_used": False}


class Parser(argparse.ArgumentParser):
    def error(self, message): raise Error(2)


def main(argv=None):
    try:
        p = Parser(description=__doc__); sub = p.add_subparsers(dest="command", required=True, parser_class=Parser)
        sub.add_parser("self-test"); r = sub.add_parser("run")
        for f in ("--root", "--run-dir", "--completion-sha", "--decision", "--decision-sha", "--output-dir"): r.add_argument(f, required=True)
        a = p.parse_args(argv)
        print(json.dumps(self_test() if a.command == "self-test" else run(a), sort_keys=True, allow_nan=False)); return 0
    except BaseException as e:
        code = getattr(e, "code", 7); code = code if type(code) is int and 0 < code < 256 else 7
        print(json.dumps({"error_code": code, "error_type": type(e).__name__})); return code


if __name__ == "__main__": sys.exit(main())
