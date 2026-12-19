"""Fixed-recipe DEV adapter: replace ONLY the incumbent's original-LTR slot by two predeclared exports.

    python replace_incumbent_ltr_v1.py run --root R --completion C/completion.json --completion-sha SHA \
        --decision DECISION.json --decision-sha SHA --output-dir R/output/NEW
    python replace_incumbent_ltr_v1.py self-test      (fabricated arrays + real recipe METADATA only)

Recipe 724eadcb / FP daf319ab: 12 RRF terms, offset 30, ORDER and WEIGHTS from the frozen, hash-pinned
replay_incumbent_test_v1.py (7629c54a). The math is the four pinned gpu_late_fusion.py helpers (62393a88), compiled
alone. The original LTR slot is the recipe term whose provenance candidate is "original_ltr", i.e. "tree"
(weight 1, native 400 pool). Its export must declare exactly that slot. The "ltr" term (the neural rerank NN) is
untouched.
Replacement = the FULL 12-term float32 sum recomputed in the original insertion order, with the tree term swapped
at its own slot (never parent - old + new). Then the pinned fuse(k=10): pads masked, stable parent-pool ties.
A pool product the new source never scored gets 0, exactly as the original align().
Order of operations:
 1. Hash-verify every input (sources, recipe/prediction/pm, order, labels, sparse pack, 12 DEV component files ==
    the recipe's DEV pins, cached fused pack, augment completion, both exports and models_frozen, the Root
    decision).
 2. Create the fresh output directory with attempt.json BEFORE any metric.
 3. Reproduce the incumbent exactly: top-10 == the cached fused pack's stable ranking, and hits == 1493/2000.
 4. Only then score baseline312 and candidate354 (the paired, predeclared exports from ltr_augment_remote_v1.py
    d93e7b8a): new native 400 pool == the original tree DEV pool, and query/catalog alignment == order.npz.
 5. Apply the fixed decision: max hits wins, earliest (baseline312) on a tie, adopted only if strictly > 1493.
 6. Re-hash all inputs, then publish result.json LAST.
No grid, weight tuning, TEST, CSV, training, API or model. Outputs are numeric only (no IDs/arrays printed).
Errors: 2 CLI/path, 3 missing, 4 exists/order, 6 non-finite, 7 integrity/lineage.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, os, sys, tempfile
from pathlib import Path
import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
FROZEN = ("replay_incumbent_test_v1.py", "7629c54a668252736c43cdc79c08a492be54ed08fc1a07e521bb7dc75761aa44")
AUGMENT = ("ltr_augment_remote_v1.py", "d93e7b8a1f1e6cebf4d9306135c264b1850f92eba9457b0498fa5d109c30e0c7")
RECIPE_SHA = "724eadcb46fa99fa2767a29fff5fa5199ac8c4cddd01001bccada7ad974b6009"
PARENT_HITS, NDEV, CATALOG, WIDTH, NATIVE, K = 1493, 2000, 50000, 600, 400, 10
SLOT, CANDIDATES = "tree", ("baseline312", "candidate354")
DEV_POOL_LEGACY_SHA = "1af834a5167cd4b9d7a3e46b25f99cd95681dd5e81c4dfc8a91a35d5ff1b6183"
DEV_QUERY_LEGACY_SHA = "3547803978fc48748779dcfdd15e8b571be9aafb78514822caa9ac3a03fcf2a6"
CANONICAL_CATALOG_SHA = "459ccd01263a4c495b765bd0968e172255e3b6e4e811a242f79f838544c32758"
REL = {"recipe": "gpu_runs/continue_e5_kaggle_v1/recipe.json", "prediction": "gpu_runs/continue_e5_kaggle_v1/prediction_receipt.json",
    "pm": "gpu_runs/continue_e5_kaggle_v1/pm_receipt.json", "order": "output/kaggle_20261123/split_proof/order.npz",
    "labels": "output/kaggle_20261123/split_proof/labels.npz", "sparse_manifest": "output/kaggle_20261123/swc_rank_pack/rank_pack.json",
    "sparse_pack": "output/kaggle_20261123/swc_rank_pack/dev.npz", "math": "gpu_late_fusion.py",
    "cached": "output/kaggle_20261123/meta_constituents/cont_fused_dev.npz", "cached_receipt": "output/kaggle_20261123/meta_constituents/cont_fused_dev_receipt.json"}
PINS = {"recipe": RECIPE_SHA, "prediction": "12bcc5ab538003c57448d3ad25e67afb8c1c6b5f9c2e56e0c5e3a9279a4e6a7f",
    "pm": "bbb51604af04631aebf08f15daf574eb4877e823d61dfc6644684edaf44068b6", "order": "ea184bafcecd6e712cf7df1adeafdd455c72724793ffe703d5157e069f2061a4",
    "labels": "6a0e9a79ae8f3999ad068f67a5089ded639cbb6f870a43f2572f434ef2c11b2a", "sparse_manifest": "f1a1e2526e803c19a233c7ab3b8ba9141249668e9bfa3db3060325757a9f967f",
    "sparse_pack": "410b8413692445f7338f7b0c55f02b1a24696e25d003869767c8696714a1a2ed", "math": "62393a8868efca056436eef1ceb29a2e7820b1ce7ce9fa4848850c386b99f113",
    "cached": "4936b0766bc57327fffa1ee1ddd44798702f8d08a275dd7a4c4df30943afeb5c", "cached_receipt": "6891f27bf3008e882cf904ad14d78209917df28fc17774f2063bdcd95abd55a3"}
DEV_SCORE_REL = {"ce": "output/swc200_resume2_backup/dev_scores.npz", "ltr": "output/finalize_resume2/cpu/nn/dev_scores.npz",
    "e5": "output/gpu_colab/e5_dev_pool_scores.npz", "tree": "output/finalize_resume2/cpu/ltr/dev_scores.npz",
    "lora": "output/e5_query_lora_resume2_backup/dev_e5_lora_pool_scores.npz", "dual": "output/kaggle_20261123/collected/e5_dual/dev_pool_scores.npz",
    "query_full": "output/kaggle_20261123/query_completed/e5_query_full/dev_pool_scores.npz",
    "large": "output/kaggle_20261123/collected/e5_large_query/dev_pool_scores.npz",
    "continuation": "output/kaggle_20261123/collected/e5_dual_continue/dev_pool_scores.npz"}


class Error(Exception):
    def __init__(self, code=7): self.code = code


def need(v, code=7):
    if not v: raise Error(code)


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""): h.update(b)
    return h.hexdigest()


def load_frozen():
    path = ROOT / FROZEN[0]; need(path.is_file(), 3); need(sha(path) == FROZEN[1])
    spec = importlib.util.spec_from_file_location("frozen_incumbent_replay", path); m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m; spec.loader.exec_module(m); need(sha(path) == FROZEN[1]); return m


fr = load_frozen()
ORDER, WEIGHTS = fr.ORDER, fr.WEIGHTS
canonical, fingerprint, read = fr.canonical, fr.fingerprint, fr.read
need(ORDER.index(SLOT) == 6 and WEIGHTS[SLOT] == 1. and fr.SOURCE_WIDTHS[SLOT] == NATIVE and set(DEV_SCORE_REL) == set(fr.DEV_PINS))


def verify(path, expected):
    p = Path(path); need(p.is_file() and not any(q.is_symlink() for q in (p, *p.parents)), 3); need(sha(p) == expected)
    return {"size": p.stat().st_size, "sha256": expected}


# ---------------------------------------------------------------- pure numeric core (frozen operation order)
def validate_pool(pool, rows, width, at_least=1):
    need(isinstance(pool, np.ndarray) and pool.shape == (rows, width) and pool.dtype.kind in "iu")
    need(bool(((pool >= -1) & (pool < CATALOG)).all())); valid = pool >= 0; need(bool((valid.sum(1) >= at_least).all()))
    need(all(len(set(r[m].tolist())) == int(m.sum()) for r, m in zip(pool, valid)))
    return valid


def component_terms(math, pool, ranks, sources):
    """Every term in ORDER as the frozen replay computes it: rank_term for sparse/word/category, then
    align(pool, native, source_rrf(native, scores)) for the score sources (native ranks before alignment)."""
    terms = {n: math["rank_term"](ranks[n]) for n in ORDER[:3]}
    for n in ORDER[3:]:
        native, scores = sources[n]; terms[n] = math["align"](pool, native, math["source_rrf"](native, scores))
    return terms


def frozen_sum(terms):
    """The original sum rule: running = running + w*term in ORDER, zero-weight terms skipped (float32 throughout)."""
    running = 0
    for n in ORDER:
        if WEIGHTS[n]: running = running + WEIGHTS[n] * terms[n]
        need(isinstance(running, np.ndarray) and running.dtype == np.float32 and bool(np.isfinite(running).all()), 6)
    return running


def top_k(math, pool, running): return math["fuse"](pool, {"frozen_sum": running}, {"frozen_sum": 1.}, k=K).astype(np.int32)
def hits(top, gold): return int((top == np.asarray(gold)[:, None]).any(1).sum())


def decide(parent_hits, candidate_hits):
    """Fixed rule: max hits, earliest predeclared candidate on a tie, adopted only if STRICTLY > parent."""
    need(tuple(candidate_hits) == CANDIDATES)
    best = max(CANDIDATES, key=lambda n: (candidate_hits[n], -CANDIDATES.index(n)))
    return {"winner": best if candidate_hits[best] > parent_hits else None, "best_candidate": best,
        "best_hits": candidate_hits[best], "parent_hits": parent_hits, "strict_gain": candidate_hits[best] > parent_hits}


def check_export(z, name, completion, models, plan_sha, frame_sha, alignment, tree_pool):
    """One augment export: exact keys/shape/dtype, its declared slot/weight/recipe, model/frame bindings, alignment."""
    need(set(z) == {"pool", "scores", "query_rows", "model_sha256", "checkpoint_sha256", "data_hashes_json", "scoring_config_json"}, 3)
    pool, scores = z["pool"], z["scores"]
    validate_pool(pool, NDEV, NATIVE); need(np.array_equal(pool, tree_pool))  # new native 400 == original tree DEV pool
    need(scores.dtype == np.float32 and scores.shape == pool.shape); need(bool(np.isfinite(scores[pool >= 0]).all()), 6)
    need(np.array_equal(z["query_rows"], np.arange(NDEV, dtype=np.int32)))
    model = models[name]["sha256"]; need(str(z["model_sha256"]) == str(z["checkpoint_sha256"]) == model)
    config = json.loads(str(z["scoring_config_json"]))
    need(config == {"version": 1, "kind": "ltr_augment_" + name, "frame_sha256": frame_sha, "plan_sha256": plan_sha, "trees": 400,
        "legacy_width": 312, "new_width": 0 if name == "baseline312" else 42, "alignment": alignment, "recipe_sha256": RECIPE_SHA,
        "original_ltr_slot": SLOT, "replacement_weight": 1, "selection_biased_dev": True})
    return pool, scores


def evaluate(math, inputs, exports, decision, output, records, rehash):
    """Steps 2-6. inputs: pool/ranks/sources/gold/cached_top/ids; exports: name -> (pool, scores)."""
    out = Path(output); need(not out.exists(), 4); out.mkdir(parents=True)
    attempt = {"version": 1, "kind": "ltr_fixed_replacement_attempt_v1", "source_sha256": sha(__file__), "inputs": records,
        "decision_sha256": decision["sha256"], "metrics_computed": False}
    (out / "attempt.json").write_bytes(canonical(attempt) + b"\n")  # fresh output exists before ANY metric
    pool = inputs["pool"]; terms = component_terms(math, pool, inputs["ranks"], inputs["sources"])
    parent_top = top_k(math, pool, frozen_sum(terms))
    need(np.array_equal(parent_top, inputs["cached_top"]))  # bit-identical incumbent order
    parent = hits(parent_top, inputs["gold"]); need(parent == PARENT_HITS)  # exact baseline BEFORE any new quality
    candidate_hits, tops = {}, {}
    for name in CANDIDATES:
        native, scores = exports[name]
        swapped = dict(terms); swapped[SLOT] = math["align"](pool, native, math["source_rrf"](native, scores))
        tops[name] = top_k(math, pool, frozen_sum(swapped)); candidate_hits[name] = hits(tops[name], inputs["gold"])
    result = decide(parent, candidate_hits)
    rehash()  # every input re-hashed before commit
    with tempfile.TemporaryDirectory(prefix=".ltr_replace_", dir=out.parent) as td:
        tmp = Path(td)
        with (tmp / "replacement_dev_top10.npz").open("xb") as f:
            np.savez_compressed(f, parent=parent_top, **tops); f.flush(); os.fsync(f.fileno())
        receipt = {"version": 1, "kind": "ltr_fixed_replacement_dev_v1", "source_sha256": sha(__file__), "recipe_sha256": RECIPE_SHA,
            "slot": SLOT, "slot_weight": 1., "offset": 30, "term_order": list(ORDER), "sum_dtype": "float32", "full_recompute": True,
            "parent_hits": parent, "parent_recall_at_10": parent / NDEV, "parent_top10_equals_cached_pack": True,
            "candidate_hits": candidate_hits, "decision": result, "decision_sha256": decision["sha256"], "inputs": records,
            "files": {"replacement_dev_top10.npz": {"size": (tmp / "replacement_dev_top10.npz").stat().st_size, "sha256": sha(tmp / "replacement_dev_top10.npz")}},
            "selection_biased_dev": True, "test_used": False, "audit_used": False, "weight_grid": False, "training": False, "csv_created": False}
        (tmp / "result.json").write_bytes(canonical(receipt) + b"\n")
        for n in ("replacement_dev_top10.npz", "result.json"): os.link(tmp / n, out / n)
    return {"parent_hits": parent, "candidate_hits": candidate_hits, "winner_index": -1 if result["winner"] is None else CANDIDATES.index(result["winner"]),
        "result_sha256": sha(out / "result.json")}


# ---------------------------------------------------------------- actual-input loading (hash first, then decode)
def run(args):
    root = Path(args.root).resolve(); output = Path(args.output_dir).absolute()
    need(root.is_dir() and not output.exists() and not any(p.is_symlink() for p in (output, *output.parents)), 4)
    need(output.resolve().is_relative_to(root / "output") and output.resolve() != root / "output", 2)
    paths = {k: root / v for k, v in REL.items()}; scores = {k: root / v for k, v in DEV_SCORE_REL.items()}
    completion_path = Path(args.completion); decision_path = Path(args.decision); exports_dir = completion_path.parent
    records = {REL[k]: verify(p, PINS[k]) for k, p in paths.items()}
    records.update({DEV_SCORE_REL[k]: verify(p, fr.DEV_PINS[k]) for k, p in scores.items()})
    records[AUGMENT[0]] = verify(ROOT / AUGMENT[0], AUGMENT[1]); records[FROZEN[0]] = verify(ROOT / FROZEN[0], FROZEN[1])
    records["completion.json"] = verify(completion_path, args.completion_sha); records["decision.json"] = verify(decision_path, args.decision_sha)
    completion = read(completion_path)
    need(completion["kind"] == "ltr_augment_paired_completion_v1" and completion["complete"] is True and completion["source_sha256"] == AUGMENT[1])
    need(all(completion[k] is False for k in ("dev_used_in_training", "internal_validation_used", "test_used", "new_audit_access", "recipe_fusion_executed", "csv_created")))
    need(completion["dev_evaluation_phases"] == 1 and set(completion["models"]) == set(CANDIDATES))
    need(set(completion["files"]) == {"models_frozen.json", "baseline312_dev_scores.npz", "candidate354_dev_scores.npz"})
    for n, r in completion["files"].items(): records[n] = verify(exports_dir / n, r["sha256"]); need(records[n] == r)
    models = read(exports_dir / "models_frozen.json")["models"]; need(models == completion["models"])
    decision = read(decision_path)
    need(decision == {"version": 1, "kind": "ltr_fixed_replacement_decision_v1", "signed_by": "PM", "recipe_sha256": RECIPE_SHA, "slot": SLOT,
        "replacement_weight": 1, "candidates": list(CANDIDATES), "rule": "max_hits_earliest_tie_strictly_greater_than_parent",
        "parent_hits": PARENT_HITS, "completion_sha256": args.completion_sha, "augment_source_sha256": AUGMENT[1],
        "metrics_seen_before_declaration": False, "test_used": False})
    # Recipe/metadata lineage through the FROZEN validators (12 DEV pins == the recipe's own DEV inputs).
    metadata = fr.validate_recipe(read(paths["recipe"]), read(paths["prediction"]), read(paths["pm"]))
    need(read(paths["recipe"])["provenance"]["incumbent"]["provenance"]["incumbent"]["cohort_provenance"]["eight"]["provenance"]["seven"]["provenance"]["tree"]["candidate"] == "original_ltr")
    math = fr.pure_math(paths["math"], PINS["math"])
    with np.load(paths["order"], allow_pickle=False) as z: products, ids = z["products_ids"].astype(str), z["dev_ids"].astype(str)
    need(products.shape == (CATALOG,) and ids.shape == (NDEV,) and fr.legacy_signature(ids.tolist()) == DEV_QUERY_LEGACY_SHA)
    need(fingerprint(products.tolist()) == CANONICAL_CATALOG_SHA)
    alignment = {"dev_order_sha256": fingerprint(ids.tolist()), "fit_order_sha256": None, "catalog_order_sha256": CANONICAL_CATALOG_SHA}
    sm = read(paths["sparse_manifest"]); need(sm["files"]["dev.npz"]["sha256"] == PINS["sparse_pack"] and sm["split_proof"]["order_sha256"]["dev"] == DEV_QUERY_LEGACY_SHA)
    with np.load(paths["sparse_pack"], allow_pickle=False) as z:
        need(set(z.files) == {"pool", "query_ids", "sparse_rank", "word_rank", "category_rank", "first100"}, 3)
        pool = z["pool"]; valid = validate_pool(pool, NDEV, WIDTH, at_least=K)
        need(z["query_ids"].astype(str).tolist() == ids.tolist() and fr.legacy_pool_hash(pool) == DEV_POOL_LEGACY_SHA)
        ranks = {n: z[n + "_rank"] for n in ORDER[:3]}
    for n, r in ranks.items():
        need(r.dtype == np.int32 and r.shape == pool.shape and bool((r[~valid] == -1).all()))
    sources = {}
    for n in ORDER[3:]:
        with np.load(scores[n], allow_pickle=False) as z:
            need({"pool", "scores", "query_ids", "checkpoint_sha256", "scoring_config_json", "data_hashes_json"} <= set(z.files), 3)
            native, s = z["pool"], z["scores"].astype(np.float32)
            meta = {"checkpoint_sha256": str(z["checkpoint_sha256"]), "scoring_config_json": str(z["scoring_config_json"]), "data_hashes": json.loads(str(z["data_hashes_json"]))}
            need(z["query_ids"].astype(str).tolist() == ids.tolist())
        v = validate_pool(native, NDEV, fr.SOURCE_WIDTHS[n]); need(s.shape == native.shape and bool(np.isfinite(s[v]).all()), 6)
        need(meta == metadata[n]); sources[n] = (native, s)
    # The augment alignment carries a fit order too; require only its dev/catalog entries to equal order.npz.
    exports = {}
    for name in CANDIDATES:
        with np.load(exports_dir / (name + "_dev_scores.npz"), allow_pickle=False) as z: arrays = {k: z[k] for k in z.files}
        declared = json.loads(str(arrays["scoring_config_json"]))["alignment"]
        need(declared["dev_order_sha256"] == alignment["dev_order_sha256"] and declared["catalog_order_sha256"] == CANONICAL_CATALOG_SHA)
        exports[name] = check_export(arrays, name, completion, models, completion["plan_sha256"], completion["frame_sha256"], declared, sources[SLOT][0])
    with np.load(paths["cached"], allow_pickle=False) as z:
        need(set(z.files) == {"pool", "scores", "query_ids"} and np.array_equal(z["pool"], pool) and z["query_ids"].astype(str).tolist() == ids.tolist())
        cached_top = top_k(math, pool, z["scores"].astype(np.float32))
    with np.load(paths["labels"], allow_pickle=False) as z:
        need("dev_labels" in z.files, 3); gold = z["dev_labels"]
    need(gold.shape == (NDEV,) and gold.dtype.kind in "iu" and bool(((gold >= 0) & (gold < CATALOG)).all()))
    def rehash():
        for rel, rec in records.items():
            p = root / rel if rel in REL.values() or rel in DEV_SCORE_REL.values() else (ROOT / rel if rel in (AUGMENT[0], FROZEN[0]) else
                completion_path if rel == "completion.json" else decision_path if rel == "decision.json" else exports_dir / rel)
            need(verify(p, rec["sha256"]) == rec)
    return evaluate(math, {"pool": pool, "ranks": ranks, "sources": sources, "gold": gold, "cached_top": cached_top}, exports,
        {"sha256": args.decision_sha}, output, records, rehash)


# ---------------------------------------------------------------- self-test (fabricated arrays; real recipe metadata)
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
    real = {k: ROOT / REL[k] for k in ("recipe", "prediction", "pm")}
    if all(p.is_file() for p in real.values()):  # metadata JSON only: frozen lineage validator + slot identity
        recipe = read(real["recipe"]); metadata = fr.validate_recipe(recipe, read(real["prediction"]), read(real["pm"]))
        tree = recipe["provenance"]["incumbent"]["provenance"]["incumbent"]["cohort_provenance"]["eight"]["provenance"]["seven"]["provenance"]["tree"]
        check(tree["candidate"] == "original_ltr" and metadata["tree"] == tree["metadata"] and fr.input_hashes(recipe["dev_inputs"]) == fr.DEV_PINS)
        check(sha(real["recipe"]) == RECIPE_SHA and recipe["dev_inputs"]["pool_sha256"] == DEV_POOL_LEGACY_SHA and recipe["dev_inputs"]["query_order_sha256"] == DEV_QUERY_LEGACY_SHA)
    math = fr.pure_math(ROOT / REL["math"], PINS["math"])
    g = sys.modules[__name__]; saved = dict(NDEV=g.NDEV, CATALOG=g.CATALOG, WIDTH=g.WIDTH, NATIVE=g.NATIVE, PARENT_HITS=g.PARENT_HITS)
    try:
        g.NDEV, g.CATALOG, g.WIDTH, g.NATIVE = 40, 500, 30, 20
        rng = np.random.default_rng(7)
        pool = np.stack([rng.choice(500, 30, replace=False) for _ in range(40)]).astype(np.int32); pool[0, -5:] = -1
        valid = pool >= 0
        ranks = {n: np.where(valid, np.argsort(np.argsort(rng.random(pool.shape), 1), 1), -1).astype(np.int32) for n in ORDER[:3]}
        ranks["sparse"][1, 3] = -1  # sparse may lack a rank
        def source(width):
            native = np.full((40, width), -1, np.int32)
            for i, row in enumerate(pool):  # mostly parent products, 3 outside the parent pool, -1 padded
                items = np.concatenate([rng.permutation(row[row >= 0])[:width - 3], rng.choice(np.setdiff1d(np.arange(500), row), 3, replace=False)])
                native[i, :len(items)] = items
            if width >= 20: native[2, -1] = -1
            s = rng.standard_normal(native.shape).astype(np.float32); s[:, :2] = s[:, :1]  # exact score ties
            return native, s
        sources = {n: source(10 if n == "ce" else 20 if n in ("ltr", "tree") else 30) for n in ORDER[3:]}
        terms = component_terms(math, pool, ranks, sources); parent_sum = frozen_sum(terms)
        # parity with an independent literal transcription of the frozen replay loop
        running = 0
        for n in ORDER[:3]: running = running + WEIGHTS[n] * math["rank_term"](ranks[n])
        for n in ORDER[3:]:
            t = math["align"](pool, sources[n][0], math["source_rrf"](*sources[n]))
            if WEIGHTS[n]: running = running + WEIGHTS[n] * t
        check(parent_sum.dtype == np.float32 and np.array_equal(parent_sum.view(np.uint32), running.view(np.uint32)))
        row_missing = [d for d in pool[0] if d >= 0 and d not in set(sources["tree"][0][0].tolist())]
        col = int(np.flatnonzero(pool[0] == row_missing[0])[0]); check(terms["tree"][0, col] == 0.)  # unscored pool product -> 0
        check(terms["query_full"].any() and WEIGHTS["query_full"] == 0.)  # computed but skipped by the sum rule
        parent_top = top_k(math, pool, parent_sum); gold = parent_top[:, 0].copy(); gold[:9] = pool[:9, -6]
        g.PARENT_HITS = hits(parent_top, gold)
        new_native = sources["tree"][0].copy()
        good = rng.standard_normal(new_native.shape).astype(np.float32)
        for i in range(40):  # candidate354 pushes the held-out gold to the top in its own list where present
            m = new_native[i] == gold[i]; good[i, m] = 50.
        base = sources["tree"][1].copy()
        # full recompute differs from "parent - old + new" in float32 bits on at least one entry (why we recompute)
        swapped = dict(terms); swapped[SLOT] = math["align"](pool, new_native, math["source_rrf"](new_native, good))
        full = frozen_sum(swapped); shortcut = parent_sum - WEIGHTS[SLOT] * terms[SLOT] + WEIGHTS[SLOT] * swapped[SLOT]
        check(not np.array_equal(full.view(np.uint32), shortcut.view(np.uint32)))
        check(frozen_sum({**terms, SLOT: terms[SLOT]}).tobytes() == parent_sum.tobytes())  # identity swap == parent exactly
        # decision rule
        check(decide(5, {"baseline312": 6, "candidate354": 6})["winner"] == "baseline312")
        check(decide(5, {"baseline312": 5, "candidate354": 5})["winner"] is None)
        check(decide(5, {"baseline312": 4, "candidate354": 6})["winner"] == "candidate354")
        check(decide(5, {"baseline312": 9, "candidate354": 5})["winner"] == "baseline312")
        fails(lambda: decide(5, {"candidate354": 6, "baseline312": 6}), 7)
        # end-to-end evaluate on fabricated arrays
        with tempfile.TemporaryDirectory() as td:
            td = Path(td); inputs = {"pool": pool, "ranks": ranks, "sources": sources, "gold": gold, "cached_top": parent_top}
            exports = {"baseline312": (new_native, base), "candidate354": (new_native, good)}
            calls = []
            r = evaluate(math, inputs, exports, {"sha256": "d" * 64}, td / "out", {"x": {"size": 1, "sha256": "e" * 64}}, lambda: calls.append(1))
            res = json.loads((td / "out/result.json").read_bytes())
            check(r["parent_hits"] == g.PARENT_HITS and res["candidate_hits"]["baseline312"] == g.PARENT_HITS and calls == [1])  # identical source == parent
            check(res["decision"]["winner"] == "candidate354" and r["winner_index"] == 1 and res["candidate_hits"]["candidate354"] > g.PARENT_HITS)
            with np.load(td / "out/replacement_dev_top10.npz") as z: check(np.array_equal(z["parent"], parent_top) and set(z.files) == {"parent", *CANDIDATES})
            check(json.loads((td / "out/attempt.json").read_bytes())["metrics_computed"] is False)
            fails(lambda: evaluate(math, inputs, exports, {"sha256": "d" * 64}, td / "out", {}, lambda: None), 4)  # not fresh
            bad = dict(inputs, cached_top=np.roll(parent_top, 1, axis=1))
            fails(lambda: evaluate(math, bad, exports, {"sha256": "d" * 64}, td / "o2", {}, lambda: None), 7)
            check((td / "o2/attempt.json").exists() and not (td / "o2/result.json").exists())
            g.PARENT_HITS += 1; fails(lambda: evaluate(math, inputs, exports, {"sha256": "d" * 64}, td / "o3", {}, lambda: None), 7); g.PARENT_HITS -= 1
            def changed(): raise Error(7)
            fails(lambda: evaluate(math, inputs, exports, {"sha256": "d" * 64}, td / "o4", {}, changed), 7)
            check(not (td / "o4/result.json").exists())
        # export metadata checks
        alignment = {"dev_order_sha256": "a" * 64, "fit_order_sha256": "b" * 64, "catalog_order_sha256": CANONICAL_CATALOG_SHA}
        models = {n: {"size": 1, "sha256": c * 64} for n, c in zip(CANDIDATES, "12")}
        def export(name, **over):
            cfg = {"version": 1, "kind": "ltr_augment_" + name, "frame_sha256": "f" * 64, "plan_sha256": "9" * 64, "trees": 400,
                "legacy_width": 312, "new_width": 0 if name == "baseline312" else 42, "alignment": alignment, "recipe_sha256": RECIPE_SHA,
                "original_ltr_slot": SLOT, "replacement_weight": 1, "selection_biased_dev": True}
            cfg.update(over.pop("cfg", {}))
            z = {"pool": new_native, "scores": good, "query_rows": np.arange(40, dtype=np.int32), "model_sha256": np.array(models[name]["sha256"]),
                "checkpoint_sha256": np.array(models[name]["sha256"]), "data_hashes_json": np.array("{}"), "scoring_config_json": np.array(json.dumps(cfg))}
            z.update(over); return z
        ok = lambda z, n="candidate354": check_export(z, n, {}, models, "9" * 64, "f" * 64, alignment, sources["tree"][0])
        ok(export("candidate354")); ok(export("baseline312"), "baseline312"); check(True)
        for z in (export("candidate354", cfg={"original_ltr_slot": "ltr"}), export("candidate354", cfg={"replacement_weight": 2}),
                  export("candidate354", cfg={"recipe_sha256": "0" * 64}), export("candidate354", cfg={"new_width": 0}),
                  export("candidate354", model_sha256=np.array("3" * 64)), export("candidate354", query_rows=np.arange(40)[::-1].astype(np.int32)),
                  export("candidate354", pool=np.roll(new_native, 1, axis=1))):
            fails(lambda z=z: ok(z), 7)
        z = export("candidate354"); z["scores"] = good.copy(); z["scores"][0, 0] = np.nan; fails(lambda: ok(z), 6)
        z = export("candidate354"); z["scores"] = good.astype(np.float64); fails(lambda: ok(z), 7)
        z = export("candidate354"); z["extra"] = np.zeros(1); fails(lambda: ok(z), 3)
    finally:
        for k, v in saved.items(): setattr(g, k, v)
    return {"self_test_passed": True, "checks": checks, "actual_arrays_used": False, "network_used": False, "gpu_used": False}


class Parser(argparse.ArgumentParser):
    def error(self, message): raise Error(2)


def main(argv=None):
    try:
        p = Parser(description=__doc__); sub = p.add_subparsers(dest="command", required=True, parser_class=Parser)
        sub.add_parser("self-test"); r = sub.add_parser("run")
        for f in ("--root", "--completion", "--completion-sha", "--decision", "--decision-sha", "--output-dir"): r.add_argument(f, required=True)
        a = p.parse_args(argv)
        print(json.dumps(self_test() if a.command == "self-test" else run(a), sort_keys=True, allow_nan=False)); return 0
    except BaseException as e:
        code = getattr(e, "code", 7); code = code if type(code) is int and 0 < code < 256 else 7
        print(json.dumps({"error_code": code, "error_type": type(e).__name__})); return code


if __name__ == "__main__": sys.exit(main())
