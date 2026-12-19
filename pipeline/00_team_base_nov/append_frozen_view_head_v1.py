"""One fixed DEV-only append to the full12 terminal500 parent.

Run ``python -B append_frozen_view_head_v1.py self-test`` for fabricated tests.
``run --help`` lists the explicit local proof paths. No model loading, fitting,
TEST, CSV, API, grid, or automatic deployment. Parent replay precedes head NPZ
decoding. All twelve parent terms keep their float32 addition order; head RRF
is appended LAST, weight 1, offset 30. Strict integer hits >1500 only.
"""
from __future__ import annotations
import argparse
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
LARGE = ("replace_incumbent_large_v1.py", "dd731aed27848267e1c3a307226dc7b3fd92d7949914fdd330d8f7ffd9e478f5")
HEAD = ("gpu_frozen_view_metric_head_v1.py", "025b842c0cab1e3bdfa2429c92d7826e58c455d037f4d87d3a8c342f84eb27bf")
PARENT_RESULT_SHA = "5dee340f3b69507ef52932c9be95155eb834e7c6a40c517ea95211c7deb12ba0"
GLOBAL_RESULT_SHA = "bfe834abe31499fdc33ca8b53cf2532cbe2c55d08f797d80460e6153571d0150"
SELECTION_SHA = "637b3ff407e2ad782eed2bdf59ebceecf78eeb629f643396db5b1ebbc33960e5"
PARENT_HITS, NAME, OFFSET, WEIGHT = 1500, "frozen_view_head", 30, 1.0


def load_pinned(pair, alias):
    p = ROOT / pair[0]
    if hashlib.sha256(p.read_bytes()).hexdigest() != pair[1]: raise SystemExit('{"error_code":7}')
    spec = importlib.util.spec_from_file_location(alias, p)
    mod = importlib.util.module_from_spec(spec); sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    if hashlib.sha256(p.read_bytes()).hexdigest() != pair[1]: raise SystemExit('{"error_code":7}')
    return mod


lg = load_pinned(LARGE, "head_append_frozen_large")
lt, fr = lg.lt, lg.fr
need, Error, sha, verify, read = lg.need, lg.Error, lg.sha, lg.verify, lg.read
canonical, signature = lg.canonical, lg.signature


def valid_sha(s): return type(s) is str and len(s) == 64 and all(c in "0123456789abcdef" for c in s)


def typed_equal(a, b):
    if type(a) is not type(b): return False
    if isinstance(a, dict): return set(a) == set(b) and all(typed_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)): return len(a) == len(b) and all(typed_equal(x, y) for x, y in zip(a, b))
    return a == b


def subset(obj, expected):
    need(isinstance(obj, dict) and all(k in obj and typed_equal(obj[k], v) for k, v in expected.items()))


class Inputs:
    def __init__(self): self.paths, self.records = {}, {}
    def add(self, key, path, digest):
        need(key not in self.paths)
        self.paths[key] = Path(path); self.records[key] = verify(path, digest)
        return self.paths[key]
    def rehash(self):
        for k, p in self.paths.items(): need(verify(p, self.records[k]["sha256"]) == self.records[k])


def write_new(path, obj):
    """Durable, atomic visibility, exclusive publication (never replace an old receipt)."""
    path = Path(path)
    with tempfile.TemporaryDirectory(prefix=".append_receipt_", dir=path.parent) as td:
        staged = Path(td) / "receipt.json"
        with staged.open("xb") as f:
            f.write(canonical(obj) + b"\n"); f.flush(); os.fsync(f.fileno())
        os.link(staged, path)


def head_constants(path):
    """Resolve only literal assignments and references, without importing torch/core."""
    verify(path, HEAD[1]); env = {}
    def value(n):
        if isinstance(n, ast.Name): return env[n.id]
        if isinstance(n, (ast.Tuple, ast.List, ast.Set)):
            v = [value(e) for e in n.elts]
            return tuple(v) if isinstance(n, ast.Tuple) else set(v) if isinstance(n, ast.Set) else v
        if isinstance(n, ast.Dict): return {value(k): value(v) for k, v in zip(n.keys, n.values)}
        return ast.literal_eval(n)
    for n in ast.parse(Path(path).read_text(encoding="utf-8")).body:
        if not isinstance(n, ast.Assign): continue
        try: v = value(n.value)
        except (ValueError, TypeError, KeyError): continue
        for t in n.targets:
            if isinstance(t, ast.Name): env[t.id] = v
            elif isinstance(t, ast.Tuple):
                for k, x in zip(t.elts, v): env[k.id] = x
    for k in ("CONFIG", "DATA_HASHES", "VIEWS_FILES", "PREPARED_FILES", "VIEWS_MANIFEST_SHA", "PREPARED_SHA",
              "PREPARER_SHA", "ENCODER_SHA", "VIEWS_KERNEL", "NATIVE_DEV_POOL_SHA"):
        need(k in env, 3)
    return env


def check_head_plan(plan, c):
    subset(plan, {"version": 1, "kind": "frozen_view_metric_head_plan_v1", "signed_by": "PM",
        "source_sha256": HEAD[1], "protocol": c["CONFIG"], "views_kernel": c["VIEWS_KERNEL"],
        "views_manifest_sha256": c["VIEWS_MANIFEST_SHA"], "prepared_sha256": c["PREPARED_SHA"],
        "native_dev_pool_sha256": c["NATIVE_DEV_POOL_SHA"], "test_used": False, "audit_used": False,
        "dev_gold_read": False, "no_child_csv_or_public_submission": True})
    expected_parent = {"parent_name": "large_warm_lora", "parent_adapter_sha256": LARGE[1],
        "large_result_sha256": PARENT_RESULT_SHA, "global_selection_sha256": GLOBAL_RESULT_SHA,
        "selection_policy_sha256": SELECTION_SHA, "parent_hits": PARENT_HITS,
        "accept_only_strict_gain_over": PARENT_HITS, "append_weight": WEIGHT, "rrf_offset": OFFSET,
        "configurations": 1, "no_current_selection_edits": True}
    subset(plan.get("future_parent"), expected_parent)
    subset(plan.get("resource"), {"gpu_count": 2, "child_seconds": 3000, "outer_seconds": 3600,
        "forecast_factor": 1.5, "reserve_seconds": 300, "paid": False, "no_fallback": True})


def check_head_run(t, run, completion_sha, plan_sha, c, plan):
    run = Path(run)
    comp = read(t.add("head/completion.json", run / "completion.json", completion_sha))
    subset(comp, {"version": 1, "kind": "frozen_view_metric_head_completion_v1", "updates": 900,
        "dev_selected": False, "dev_gold_read": False, "test_used": False, "audit_used": False})
    i = comp.get("identity")
    subset(i, {"version": 1, "kind": c["CONFIG"]["kind"], "code_sha256": HEAD[1], "plan_sha256": plan_sha,
        "config": c["CONFIG"], "views_kernel": c["VIEWS_KERNEL"], "views_manifest_sha256": c["VIEWS_MANIFEST_SHA"],
        "prepared_sha256": c["PREPARED_SHA"], "preparer_sha256": c["PREPARER_SHA"],
        "encoder_sha256": c["ENCODER_SHA"], "native_dev_pool_sha256": c["NATIVE_DEV_POOL_SHA"],
        "future_parent": plan["future_parent"], "gpus": 2, "active_gpu_count": 1,
        "projection_device": "cuda:0", "data_parallel": False, "precision": "fp32"})
    need(valid_sha(i.get("views_identity_sha256")))
    need(type(i.get("max_seconds")) is int and 0 < i["max_seconds"] <= 3000)
    need(type(i.get("devices")) is list and len(i["devices"]) == 2 and all(type(x) is str and "T4" in x for x in i["devices"]))
    need(all(type(i.get(k)) is str and i[k] for k in ("torch", "cuda")))
    t.add("head/head_terminal.pt", run / "head_terminal.pt", comp["adapter_sha256"])
    model = signature({"views_manifest_sha256": i["views_manifest_sha256"], "adapter_sha256": comp["adapter_sha256"],
        "config": {**c["CONFIG"], "ndev": lt.NDEV, "dev_pool_w": lt.WIDTH}})
    need(comp["model_sha256"] == model)
    receipt_path = run / "dev_receipt.json"
    # Receipt is hash-recorded before parsing; its binding to completion + NPZ is checked below.
    r = read(t.add("head/dev_receipt.json", receipt_path, sha(receipt_path)))
    subset(r, {"version": 1, "kind": "frozen_view_metric_head_dev_receipt_v1", "identity": signature(i),
        "adapter_sha256": comp["adapter_sha256"], "model_sha256": model, "completion_sha256": completion_sha,
        "rows": lt.NDEV, "pool_width": lt.WIDTH, "dev_gold_read": False, "test_used": False,
        "audit_used": False, "csv_created": False, "public_submission": False, "complete": True})
    t.add("head/dev_scores.npz", run / "dev_scores.npz", r["file"]["sha256"])
    need(t.records["head/dev_scores.npz"] == r["file"])
    return comp


def check_decision(d, completion_sha, receipt_sha, plan_sha):
    """Required typed subset; PM may add timestamps/evidence but no alternative math."""
    subset(d, {"version": 1, "kind": "frozen_view_head_append_decision_v1", "signed_by": "PM",
        "adapter_source_sha256": sha(__file__),
        "source_sha256": HEAD[1], "plan_sha256": plan_sha, "completion_sha256": completion_sha,
        "dev_receipt_sha256": receipt_sha, "parent_large_result_sha256": PARENT_RESULT_SHA,
        "global_selection_sha256": GLOBAL_RESULT_SHA, "parent_hits": PARENT_HITS,
        "append_weight": WEIGHT, "rrf_offset": OFFSET, "append_last": True, "configurations": 1,
        "rule": "strictly_greater_than_parent", "metrics_seen_before_declaration": False,
        "allow_quality_release": True, "test_used": False, "audit_used": False})


def check_head_export(z, comp, c, native, ids):
    need(set(z) == {"pool", "scores", "query_ids", "checkpoint_sha256", "model_sha256", "scoring_config_json", "data_hashes_json"}, 3)
    p, s = z["pool"], z["scores"]
    need(p.dtype == np.int32 and np.array_equal(p, native))
    valid = lt.validate_pool(p, len(ids), native.shape[1], at_least=lt.K)
    need(s.dtype == np.float32 and s.shape == p.shape and bool(np.isfinite(s[valid]).all()), 6)
    need(bool(np.isneginf(s[~valid]).all()), 6)
    need(z["query_ids"].dtype.kind in "US" and z["query_ids"].tolist() == ids.tolist())
    need(str(z["checkpoint_sha256"]) == comp["adapter_sha256"] and str(z["model_sha256"]) == comp["model_sha256"])
    expected = {**comp["identity"], "adapter_sha256": comp["adapter_sha256"], "model_sha256": comp["model_sha256"],
        "applied_updates": 900, "terminal_only": True, "dev_gold_read": False, "selection_biased_dev": True, "split": "dev"}
    need(typed_equal(json.loads(str(z["scoring_config_json"])), expected))
    need(typed_equal(json.loads(str(z["data_hashes_json"])), c["DATA_HASHES"]))
    return p, s


def replay_parent(math, inputs, load_large, original_hits=1493, expected_hits=PARENT_HITS):
    terms = lt.component_terms(math, inputs["pool"], inputs["ranks"], inputs["sources"])
    original = lt.top_k(math, inputs["pool"], lt.frozen_sum(terms))
    need(np.array_equal(original, inputs["cached_top"]) and lt.hits(original, inputs["gold"]) == original_hits)
    native, scores = load_large()
    terms["large"] = math["align"](inputs["pool"], native, math["source_rrf"](native, scores))
    running = lt.frozen_sum(terms)
    top = lt.top_k(math, inputs["pool"], running)
    need(np.array_equal(top, inputs["parent_top"]) and lt.hits(top, inputs["gold"]) == expected_hits)
    return running, top


def append_once(math, pool, running, parent_top, gold, head_pool, head_scores):
    need(running.dtype == np.float32)
    term = math["align"](pool, head_pool, math["source_rrf"](head_pool, head_scores))
    final = running + WEIGHT * term  # LAST addition, never a sum-of-reordered-terms shortcut.
    need(final.dtype == np.float32 and bool(np.isfinite(final).all()), 6)
    top = lt.top_k(math, pool, final)
    before, after = (parent_top == gold[:, None]).any(1), (top == gold[:, None]).any(1)
    wins, losses = int((~before & after).sum()), int((before & ~after).sum())
    old, new = int(before.sum()), int(after.sum())
    need(new - old == wins - losses)
    return top, {"parent_hits": old, "new_hits": new, "wins": wins, "losses": losses,
        "both_hit": int((before & after).sum()), "both_miss": int((~before & ~after).sum()),
        "strict_gain": new > old}


def evaluate_numeric(math, inputs, load_large, load_head, original_hits=1493, expected_hits=PARENT_HITS):
    running, parent_top = replay_parent(math, inputs, load_large, original_hits, expected_hits)
    hp, hs = load_head()  # must remain strictly after both parent gates.
    top, diagnostics = append_once(math, inputs["pool"], running, parent_top, inputs["gold"], hp, hs)
    return parent_top, top, diagnostics


def load_parent(args, t):
    root, run = Path(args.root).resolve(), Path(args.large_run).resolve()
    paths = {k: t.add("parent/" + k, root / rel, lt.PINS[k]) for k, rel in lt.REL.items()}
    scores = {k: t.add("scores/" + k, root / rel, fr.DEV_PINS[k]) for k, rel in lt.DEV_SCORE_REL.items()}
    for pair in (LARGE, lg.LTR_ADAPTER, lg.CORE, lg.PLAN, lt.FROZEN): t.add("source/" + pair[0], ROOT / pair[0], pair[1])
    core = lg.core_constants(ROOT / lg.CORE[0])
    pool_sha, prep_sha = lg.check_plan(read(ROOT / lg.PLAN[0]), core)
    recs, comp = lg.check_run(run, args.large_completion_sha, core, pool_sha, prep_sha)
    for name, r in recs.items(): t.add("large/" + name, run / name, r["sha256"])
    native_path = t.add("native_pool", root / lg.NATIVE_POOL_REL, pool_sha)
    dec = read(t.add("large/decision", args.large_decision, args.large_decision_sha))
    lg.check_decision(dec, args.large_completion_sha)
    result = read(t.add("large/result", args.large_result, PARENT_RESULT_SHA))
    t.add("global/result", args.global_result, GLOBAL_RESULT_SHA)  # hash binds the exact completed global decision.
    subset(result, {"source_sha256": LARGE[1], "new_hits": PARENT_HITS, "parent_hits": lt.PARENT_HITS,
        "decision_sha256": args.large_decision_sha, "recipe_sha256": lt.RECIPE_SHA,
        "weight_grid": False, "test_used": False, "audit_used": False})
    for name, r in recs.items(): need(result["inputs"]["run/" + name] == r)
    top_rec = result["files"]["replacement_dev_top10.npz"]
    top_path = t.add("large/top10", Path(args.large_result).parent / "replacement_dev_top10.npz", top_rec["sha256"])
    need(t.records["large/top10"] == top_rec)
    metadata = fr.validate_recipe(read(paths["recipe"]), read(paths["prediction"]), read(paths["pm"]))
    math = fr.pure_math(paths["math"], lt.PINS["math"])
    with np.load(paths["order"], allow_pickle=False) as z: products, ids = z["products_ids"].astype(str), z["dev_ids"].astype(str)
    need(products.shape == (lt.CATALOG,) and ids.shape == (lt.NDEV,))
    need(fr.legacy_signature(ids.tolist()) == lt.DEV_QUERY_LEGACY_SHA and fr.fingerprint(products.tolist()) == lt.CANONICAL_CATALOG_SHA)
    with np.load(paths["sparse_pack"], allow_pickle=False) as z:
        need(set(z.files) == {"pool", "query_ids", "sparse_rank", "word_rank", "category_rank", "first100"}, 3)
        pool = z["pool"]; valid = lt.validate_pool(pool, lt.NDEV, lt.WIDTH, at_least=lt.K)
        need(z["query_ids"].astype(str).tolist() == ids.tolist() and fr.legacy_pool_hash(pool) == lt.DEV_POOL_LEGACY_SHA)
        ranks = {n: z[n + "_rank"] for n in lt.ORDER[:3]}
    for r in ranks.values(): need(r.dtype == np.int32 and r.shape == pool.shape and bool((r[~valid] == -1).all()))
    sources = {}
    for n in lt.ORDER[3:]:
        with np.load(scores[n], allow_pickle=False) as z:
            need({"pool", "scores", "query_ids", "checkpoint_sha256", "scoring_config_json", "data_hashes_json"} <= set(z.files), 3)
            native, s = z["pool"], z["scores"].astype(np.float32)
            meta = {"checkpoint_sha256": str(z["checkpoint_sha256"]), "scoring_config_json": str(z["scoring_config_json"]),
                "data_hashes": json.loads(str(z["data_hashes_json"]))}
            need(z["query_ids"].astype(str).tolist() == ids.tolist())
        v = lt.validate_pool(native, lt.NDEV, fr.SOURCE_WIDTHS[n]); need(s.shape == native.shape and bool(np.isfinite(s[v]).all()), 6)
        need(meta == metadata[n]); sources[n] = native, s
    with np.load(native_path, allow_pickle=False) as z:
        native = z["pool"]; need(z["query_ids"].astype(str).tolist() == ids.tolist())
        need(np.array_equal(native, sources["large"][0]))
    with np.load(paths["cached"], allow_pickle=False) as z:
        need(set(z.files) == {"pool", "scores", "query_ids"} and np.array_equal(z["pool"], pool) and z["query_ids"].astype(str).tolist() == ids.tolist())
        cached_top = lt.top_k(math, pool, z["scores"].astype(np.float32))
    with np.load(top_path, allow_pickle=False) as z:
        need(set(z.files) == {"parent", "large_warm_lora"} and np.array_equal(z["parent"], cached_top))
        parent_top = z["large_warm_lora"]
    with np.load(paths["labels"], allow_pickle=False) as z: gold = z["dev_labels"]
    need(gold.shape == (lt.NDEV,) and gold.dtype.kind in "iu" and bool(((gold >= 0) & (gold < lt.CATALOG)).all()))
    def load_large():
        with np.load(run / "dev_scores.npz", allow_pickle=False) as z: a = {k: z[k] for k in z.files}
        return lg.check_export(a, comp, core, native)
    return math, {"pool": pool, "ranks": ranks, "sources": sources, "gold": gold, "ids": ids,
        "cached_top": cached_top, "parent_top": parent_top}, load_large, native


def run(args):
    output = Path(args.output_dir).absolute(); root = Path(args.root).resolve()
    need(not output.exists() and not any(p.is_symlink() for p in (output, *output.parents)), 4)
    need(output.resolve().is_relative_to(root / "output") and output.resolve() != root / "output", 2)
    t = Inputs(); t.add("source/self", __file__, sha(__file__))
    c = head_constants(t.add("source/head", ROOT / HEAD[0], HEAD[1]))
    plan = read(t.add("head/plan", args.head_plan, args.head_plan_sha)); check_head_plan(plan, c)
    comp = check_head_run(t, args.head_run, args.head_completion_sha, args.head_plan_sha, c, plan)
    d = read(t.add("head/decision", args.decision, args.decision_sha))
    check_decision(d, args.head_completion_sha, t.records["head/dev_receipt.json"]["sha256"], args.head_plan_sha)
    math, inputs, load_large, native = load_parent(args, t)
    output.mkdir(parents=True)
    write_new(output / "attempt.json", {"kind": "frozen_view_head_append_attempt_v1", "source_sha256": sha(__file__),
        "inputs": t.records, "metrics_computed": False})
    def load_head():
        # FIRST access to head score arrays; evaluate_numeric has already passed both parent gates.
        with np.load(t.paths["head/dev_scores.npz"], allow_pickle=False) as z:
            return check_head_export({k: z[k] for k in z.files}, comp, c, native, inputs["ids"])
    parent_top, top, diag = evaluate_numeric(math, inputs, load_large, load_head)
    t.rehash()
    top_path = output / "append_dev_top10.npz"
    with top_path.open("xb") as f:
        np.savez_compressed(f, parent=parent_top, frozen_view_head=top); f.flush(); os.fsync(f.fileno())
    receipt = {"version": 1, "kind": "frozen_view_head_append_dev_v1", "source_sha256": sha(__file__),
        "head_source_sha256": HEAD[1], "head_plan_sha256": args.head_plan_sha,
        "decision_sha256": args.decision_sha, "inputs": t.records, "diagnostics": diag,
        "parent_large_result_sha256": PARENT_RESULT_SHA, "global_selection_sha256": GLOBAL_RESULT_SHA,
        "parent_reproduced": True, "parent_top10_bit_equal": True, "configurations": 1,
        "term_order": [*lt.ORDER, NAME], "parent_weights": lt.WEIGHTS, "append_weight": WEIGHT,
        "offset": OFFSET, "sum_dtype": "float32", "strict_gain": diag["strict_gain"],
        "winner": NAME if diag["strict_gain"] else None, "selection_biased_dev": True,
        "weight_grid": False, "test_used": False, "audit_used": False, "csv_created": False,
        "files": {top_path.name: {"size": top_path.stat().st_size, "sha256": sha(top_path)}}, "complete": True}
    write_new(output / "result.json", receipt)  # completion seal LAST; partial output is never reusable.
    return {**diag, "result_sha256": sha(output / "result.json")}


def self_test():
    """Fabricated arrays/files only; imports no model and opens no private artifacts."""
    import copy
    count = 0
    def ok(v):
        nonlocal count
        need(v, 99); count += 1
    def fail(fn, code=7):
        nonlocal count
        try: fn()
        except Error as e: need(e.code == code, 99)
        else: need(False, 99)
        count += 1
    math = fr.pure_math(ROOT / "gpu_late_fusion.py", lt.PINS["math"])
    rng = np.random.default_rng(42)
    pool = np.tile(np.r_[np.arange(14), -1, -1].astype(np.int32), (4, 1))
    ranks = {n: np.tile(np.r_[np.arange(14), -1, -1].astype(np.int32), (4, 1)) for n in lt.ORDER[:3]}
    sources = {n: (pool.copy(), rng.normal(size=pool.shape).astype(np.float32)) for n in lt.ORDER[3:]}
    terms = lt.component_terms(math, pool, ranks, sources)
    original_sum = lt.frozen_sum(terms); original_top = lt.top_k(math, pool, original_sum)
    replacement = rng.normal(size=pool.shape).astype(np.float32)
    replaced = dict(terms); replaced["large"] = math["source_rrf"](pool, replacement)
    parent_sum = lt.frozen_sum(replaced); parent_top = lt.top_k(math, pool, parent_sum)
    gold = np.array([0, 4, 10, 13], np.int32)
    old_hits, parent_hits = lt.hits(original_top, gold), lt.hits(parent_top, gold)
    inp = dict(pool=pool, ranks=ranks, sources=sources, gold=gold, cached_top=original_top, parent_top=parent_top)
    calls = []
    def large(): calls.append("large"); return pool, replacement
    def head(): calls.append("head"); return pool, rng.normal(size=pool.shape).astype(np.float32)
    pt, top, diag = evaluate_numeric(math, inp, large, head, old_hits, parent_hits)
    ok(calls == ["large", "head"] and np.array_equal(pt, parent_top))
    ok(diag["new_hits"] - diag["parent_hits"] == diag["wins"] - diag["losses"])
    ok(diag["both_hit"] + diag["both_miss"] + diag["wins"] + diag["losses"] == len(pool))
    calls.clear(); bad = dict(inp, cached_top=np.flip(original_top, 1))
    fail(lambda: evaluate_numeric(math, bad, large, head, old_hits, parent_hits)); ok(not calls)
    fail(lambda: evaluate_numeric(math, inp, large, head, old_hits + 1, parent_hits)); ok(not calls)
    bad = dict(inp, parent_top=np.flip(parent_top, 1)); calls.clear()
    fail(lambda: evaluate_numeric(math, bad, large, head, old_hits, parent_hits)); ok(calls == ["large"])
    calls.clear(); fail(lambda: evaluate_numeric(math, inp, large, head, old_hits, parent_hits + 1)); ok(calls == ["large"])
    raw = np.zeros(pool.shape, np.float32)
    for name in lt.ORDER:
        if lt.WEIGHTS[name]: raw = raw + lt.WEIGHTS[name] * replaced[name]
    ok(np.array_equal(raw, parent_sum) and raw.dtype == np.float32)
    hs = rng.normal(size=pool.shape).astype(np.float32)
    got, d = append_once(math, pool, raw, parent_top, gold, pool, hs)
    ref = lt.top_k(math, pool, raw + math["source_rrf"](pool, hs))
    ok(np.array_equal(got, ref))
    reversed_pool, reversed_scores = pool[:, ::-1].copy(), hs[:, ::-1].copy()
    got2, _ = append_once(math, pool, raw, parent_top, gold, reversed_pool, reversed_scores)
    ok(np.array_equal(got, got2))  # native ranks before catalog-id alignment.
    # Stable ties use target pool order; padded ids are never returned.
    ties = np.zeros(pool.shape, np.float32)
    ok(np.array_equal(lt.top_k(math, pool, ties), pool[:, :10]))
    ok(bool((got >= 0).all()))
    shifted = dict(replaced); shifted["query_full"] = np.full(pool.shape, 1e20, np.float32)
    ok(np.array_equal(lt.frozen_sum(shifted), raw))  # original zero weight retained.
    fake_comp = {"adapter_sha256": "a" * 64, "model_sha256": "b" * 64, "identity": {"fixture": 1}}
    c = {"DATA_HASHES": {"fabricated": "c" * 64}}
    ids = np.array(["synthetic0", "synthetic1", "synthetic2", "synthetic3"])
    cfg = {**fake_comp["identity"], "adapter_sha256": "a" * 64, "model_sha256": "b" * 64,
        "applied_updates": 900, "terminal_only": True, "dev_gold_read": False, "selection_biased_dev": True, "split": "dev"}
    hs[pool < 0] = -np.inf
    z = {"pool": pool.copy(), "scores": hs.copy(), "query_ids": ids.copy(), "checkpoint_sha256": np.array("a" * 64),
        "model_sha256": np.array("b" * 64), "scoring_config_json": np.array(json.dumps(cfg)),
        "data_hashes_json": np.array(json.dumps(c["DATA_HASHES"]))}
    ok(check_head_export(z, fake_comp, c, pool, ids)[0].dtype == np.int32)
    for key, val, code in (("query_ids", ids[::-1], 7), ("checkpoint_sha256", np.array("d" * 64), 7),
            ("model_sha256", np.array("d" * 64), 7), ("pool", pool.astype(np.int64), 7),
            ("scores", hs.astype(np.float64), 6), ("data_hashes_json", np.array('{}'), 7)):
        fail(lambda key=key, val=val: check_head_export({**z, key: val}, fake_comp, c, pool, ids), code)
    for v in (np.nan, np.inf, -np.inf):
        x = hs.copy(); x[0, 0] = v
        fail(lambda x=x: check_head_export({**z, "scores": x}, fake_comp, c, pool, ids), 6)
    x = hs.copy(); x[0, -1] = 0
    fail(lambda: check_head_export({**z, "scores": x}, fake_comp, c, pool, ids), 6)
    fail(lambda: check_head_export({**z, "extra": np.array(1)}, fake_comp, c, pool, ids), 3)
    for key, value in (("applied_updates", 899), ("dev_gold_read", True), ("split", "test"), ("terminal_only", 1)):
        q = np.array(json.dumps({**cfg, key: value}))
        fail(lambda q=q: check_head_export({**z, "scoring_config_json": q}, fake_comp, c, pool, ids))
    ok(not typed_equal({"weight": 1}, {"weight": 1.0}))
    # Artifact roundtrip + tampering + no clobber: tiny fake bytes, no actual checkpoint/arrays.
    with tempfile.TemporaryDirectory(prefix="head_append_synthetic_") as td:
        td = Path(td); p = td / "fake.bin"; p.write_bytes(b"fabricated")
        tracker = Inputs(); tracker.add("fake", p, sha(p)); tracker.rehash(); ok(True)
        p.write_bytes(b"tampered"); fail(tracker.rehash)
        fail(lambda: tracker.add("again", p, "0" * 64))
        npz = td / "fabricated.npz"
        with npz.open("xb") as f: np.savez(f, **z)
        with np.load(npz, allow_pickle=False) as a:
            ok(np.array_equal(check_head_export({k: a[k] for k in a.files}, fake_comp, c, pool, ids)[1], hs))
        try:
            with npz.open("xb"): pass
        except FileExistsError: ok(True)
        else: need(False, 99)
        sealed = td / "sealed.json"; write_new(sealed, {"complete": True}); ok(read(sealed) == {"complete": True})
        before = sealed.read_bytes()
        try: write_new(sealed, {"complete": False})
        except FileExistsError: ok(sealed.read_bytes() == before)
        else: need(False, 99)
    # One fixed decision, no tie acceptance or loss acceptance.
    for target, expected in ((parent_hits, False), (max(0, parent_hits - 1), False), (parent_hits + 1, True)):
        ok((target > parent_hits) is expected)
    # Actual scoring produces two wins/one loss; dropping one win gives a rejected tie.
    pp = np.tile(np.arange(14, dtype=np.int32), (3, 1)); rr = np.zeros(pp.shape, np.float32)
    pt = pp[:, :10]; gg = np.array([10, 0, 10], np.int32)
    ss = np.tile(np.arange(14, dtype=np.float32), (3, 1))
    _, dd = append_once(math, pp, rr, pt, gg, pp, ss)
    ok(dd["wins"] == 2 and dd["losses"] == 1 and dd["parent_hits"] == 1 and dd["new_hits"] == 2 and dd["strict_gain"])
    _, dd = append_once(math, pp[:2], rr[:2], pt[:2], gg[:2], pp[:2], ss[:2])
    ok(dd["wins"] == dd["losses"] == 1 and dd["strict_gain"] is False)
    # Native producer JSON/NPZ writers, exact production metadata and 2000x600 fabricated scores.
    hc = head_constants(ROOT / HEAD[0])
    ok(hc["CONFIG"]["future_parent_hits"] == PARENT_HITS and hc["CONFIG"]["future_append_weight"] == WEIGHT)
    hp = {"version": 1, "kind": "frozen_view_metric_head_plan_v1", "signed_by": "PM", "source_sha256": HEAD[1],
        "protocol": hc["CONFIG"], "views_kernel": hc["VIEWS_KERNEL"], "views_manifest_sha256": hc["VIEWS_MANIFEST_SHA"],
        "prepared_sha256": hc["PREPARED_SHA"], "native_dev_pool_sha256": hc["NATIVE_DEV_POOL_SHA"],
        "test_used": False, "audit_used": False, "dev_gold_read": False, "no_child_csv_or_public_submission": True,
        "future_parent": {"parent_name": "large_warm_lora", "parent_adapter_sha256": LARGE[1],
            "large_result_sha256": PARENT_RESULT_SHA, "global_selection_sha256": GLOBAL_RESULT_SHA,
            "selection_policy_sha256": SELECTION_SHA, "parent_hits": 1500, "accept_only_strict_gain_over": 1500,
            "append_weight": 1.0, "rrf_offset": 30, "configurations": 1, "no_current_selection_edits": True},
        "resource": {"gpu_count": 2, "child_seconds": 3000, "outer_seconds": 3600,
            "forecast_factor": 1.5, "reserve_seconds": 300, "paid": False, "no_fallback": True}}
    check_head_plan(hp, hc); ok(True)
    for key, value in (("source_sha256", "0" * 64), ("test_used", True), ("dev_gold_read", True)):
        fail(lambda key=key, value=value: check_head_plan({**hp, key: value}, hc))
    q = copy.deepcopy(hp); q["future_parent"]["append_weight"] = 2.0
    fail(lambda: check_head_plan(q, hc))
    # Compile ONLY the two public writer functions, not the core/model or its training code.
    parsed = ast.parse((ROOT / HEAD[0]).read_text(encoding="utf-8"))
    writer_nodes = [n for n in parsed.body if isinstance(n, ast.FunctionDef) and n.name in ("atomic_json", "atomic_npz")]
    writer_env = {"Path": Path, "np": np, "json": json, "os": os}
    exec(compile(ast.Module(body=writer_nodes, type_ignores=[]), HEAD[0], "exec"), writer_env)
    with tempfile.TemporaryDirectory(prefix="head_producer_interop_") as td:
        td = Path(td); save = writer_env["atomic_json"]; save_npz = writer_env["atomic_npz"]
        head_file = td / "head_terminal.pt"; head_file.write_bytes(b"synthetic checkpoint, never torch.load")
        adapter = sha(head_file); plan_sha = signature(hp)
        identity = {"version": 1, "kind": hc["CONFIG"]["kind"], "code_sha256": HEAD[1], "plan_sha256": plan_sha,
            "config": hc["CONFIG"], "views_kernel": hc["VIEWS_KERNEL"], "views_manifest_sha256": hc["VIEWS_MANIFEST_SHA"],
            "views_identity_sha256": "e" * 64, "prepared_sha256": hc["PREPARED_SHA"], "preparer_sha256": hc["PREPARER_SHA"],
            "encoder_sha256": hc["ENCODER_SHA"], "native_dev_pool_sha256": hc["NATIVE_DEV_POOL_SHA"],
            "future_parent": hp["future_parent"], "gpus": 2, "devices": ["synthetic T4", "synthetic T4"],
            "active_gpu_count": 1, "projection_device": "cuda:0", "data_parallel": False,
            "torch": "synthetic", "cuda": "synthetic", "precision": "fp32", "max_seconds": 3000}
        model = signature({"views_manifest_sha256": identity["views_manifest_sha256"], "adapter_sha256": adapter,
            "config": {**hc["CONFIG"], "ndev": 2000, "dev_pool_w": 600}})
        comp = {"version": 1, "kind": "frozen_view_metric_head_completion_v1", "identity": identity,
            "adapter_sha256": adapter, "model_sha256": model, "updates": 900,
            "dev_selected": False, "dev_gold_read": False, "test_used": False, "audit_used": False}
        save(td / "completion.json", comp); comp_sha = sha(td / "completion.json")
        pp = np.tile(np.arange(600, dtype=np.int32), (2000, 1))
        ss = np.broadcast_to(np.linspace(-1, 1, 600, dtype=np.float32), pp.shape).copy()
        ii = np.asarray(["fabricated_" + str(i) for i in range(2000)])
        scfg = {**identity, "adapter_sha256": adapter, "model_sha256": model, "applied_updates": 900,
            "terminal_only": True, "dev_gold_read": False, "selection_biased_dev": True, "split": "dev"}
        save_npz(td / "dev_scores.npz", pool=pp, scores=ss, query_ids=ii, checkpoint_sha256=np.array(adapter),
            model_sha256=np.array(model), scoring_config_json=np.array(json.dumps(scfg, sort_keys=True)),
            data_hashes_json=np.array(json.dumps(hc["DATA_HASHES"], sort_keys=True)))
        r = {"version": 1, "kind": "frozen_view_metric_head_dev_receipt_v1", "identity": signature(identity),
            "adapter_sha256": adapter, "model_sha256": model, "completion_sha256": comp_sha,
            "file": {"size": (td / "dev_scores.npz").stat().st_size, "sha256": sha(td / "dev_scores.npz")},
            "rows": 2000, "pool_width": 600, "dev_gold_read": False, "test_used": False, "audit_used": False,
            "csv_created": False, "public_submission": False, "complete": True}
        save(td / "dev_receipt.json", r)
        got_comp = check_head_run(Inputs(), td, comp_sha, plan_sha, hc, hp)
        ok(got_comp == comp)
        with np.load(td / "dev_scores.npz", allow_pickle=False) as zz:
            ok(np.array_equal(check_head_export({k: zz[k] for k in zz.files}, got_comp, hc, pp, ii)[1], ss))
        decision = {"version": 1, "kind": "frozen_view_head_append_decision_v1", "signed_by": "PM",
            "adapter_source_sha256": sha(__file__), "source_sha256": HEAD[1], "plan_sha256": plan_sha,
            "completion_sha256": comp_sha, "dev_receipt_sha256": sha(td / "dev_receipt.json"),
            "parent_large_result_sha256": PARENT_RESULT_SHA, "global_selection_sha256": GLOBAL_RESULT_SHA,
            "parent_hits": 1500, "append_weight": 1.0, "rrf_offset": 30, "append_last": True, "configurations": 1,
            "rule": "strictly_greater_than_parent", "metrics_seen_before_declaration": False,
            "allow_quality_release": True, "test_used": False, "audit_used": False}
        check_decision(decision, comp_sha, sha(td / "dev_receipt.json"), plan_sha); ok(True)
        for key, value in (("source_sha256", "0" * 64), ("adapter_source_sha256", "0" * 64),
                ("append_weight", 1), ("configurations", 2), ("append_last", False), ("metrics_seen_before_declaration", True)):
            fail(lambda key=key, value=value: check_decision({**decision, key: value}, comp_sha, sha(td / "dev_receipt.json"), plan_sha))
        for key, value in (("updates", 899), ("dev_selected", True), ("dev_gold_read", True), ("model_sha256", "0" * 64)):
            bad = {**comp, key: value}; save(td / "completion.json", bad)
            fail(lambda: check_head_run(Inputs(), td, sha(td / "completion.json"), plan_sha, hc, hp))
        save(td / "completion.json", comp)
        bad = copy.deepcopy(comp); bad["identity"]["code_sha256"] = "0" * 64
        save(td / "completion.json", bad)
        fail(lambda: check_head_run(Inputs(), td, sha(td / "completion.json"), plan_sha, hc, hp))
        save(td / "completion.json", comp)
        head_file.write_bytes(b"tampered synthetic checkpoint")
        fail(lambda: check_head_run(Inputs(), td, comp_sha, plan_sha, hc, hp))
    return {"self_test_passed": True, "checks": count, "actual_data_accessed": False, "api_calls": 0}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True); sub.add_parser("self-test")
    r = sub.add_parser("run")
    for flag in ("root", "large-run", "large-completion-sha", "large-decision", "large-decision-sha",
                 "large-result", "global-result", "head-run", "head-completion-sha", "head-plan", "head-plan-sha",
                 "decision", "decision-sha", "output-dir"):
        r.add_argument("--" + flag, required=True)
    a = p.parse_args(argv)
    try: result = self_test() if a.command == "self-test" else run(a)
    except Error as e: result = {"error_code": e.code}; print(json.dumps(result), flush=True); return e.code
    except Exception as e:
        print(json.dumps({"error_code": 7, "error_type": type(e).__name__}), flush=True); return 7
    print(json.dumps(result, sort_keys=True), flush=True); return 0


if __name__ == "__main__": raise SystemExit(main())
