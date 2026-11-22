"""PM-only, read-only frozen-parent CPU inference; no training or grid search.

Generate is intentionally explicit: a raw-SHA-pinned private request names all
inputs and approved source hashes. Self-test uses fabricated numeric arrays only.
"""
import argparse
import contextlib
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parent
RANK_NAMES = ("sparse_rank", "word_rank", "category_rank")
SELECTOR_SHA = "175aa1eee0ebdef1f58a1aeca94b7df884f2352b39b93570f47ed186cf793624"
PARALLEL_SHA = "42d07afcf103f9f20870e36ffbe4cfb573bf369a523feb3f08da79c261cf4d3d"


class Error(Exception):
    def __init__(self, code=7): self.code = code


class Silent:
    def write(self, value): return len(value)
    def flush(self): pass


def need(value, code=7):
    if not value: raise Error(code)


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""): result.update(chunk)
    return result.hexdigest()


def read(path): return json.loads(Path(path).read_text(encoding="utf-8"))
def record(path): return {"size": Path(path).stat().st_size, "sha256": sha(path)}
def valid_sha(v): return type(v) is str and len(v) == 64 and all(c in "0123456789abcdef" for c in v)


def bound(path, digest):
    need(valid_sha(digest) and sha(path) == digest)
    return read(path)


def safe_file(root, name):
    root = Path(root).resolve(); path = (root / name.replace("\\", "/")).resolve()
    need(path.is_relative_to(root) and path.is_file() and not path.is_symlink())
    return path


def snapshots(paths):
    return {str(Path(p).resolve()): record(p) for p in sorted(set(map(Path, paths)))}


def unchanged(before):
    need(all(record(p) == expected for p, expected in before.items()))


def atomic_json(path, value):
    path = Path(path); need(not path.exists(), 4)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("x", encoding="utf-8") as handle: json.dump(value, handle, sort_keys=True, indent=2)
    need(not path.exists(), 4); temp.rename(path)


def atomic_npz(path, value):
    path = Path(path); need(not path.exists(), 4)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("xb") as handle: np.savez(handle, **value)
    need(not path.exists(), 4); temp.rename(path)


def empty_output(path, inputs):
    path = Path(path).resolve()
    need(not path.exists(), 4)
    need(path.is_relative_to(ROOT / "output") and path != ROOT / "output", 4)
    need(all(not Path(p).resolve().is_relative_to(path) and not path.is_relative_to(Path(p).resolve()) for p in inputs), 4)
    return path


def validate_value(value, count, consumer, catalog=50000):
    expected = {"pool", "query_ids", *RANK_NAMES, "first100"}
    if "top32" in value: expected.add("top32")
    need(set(value) == expected and value["query_ids"].shape == (count,))
    pool = value["pool"]; consumer.validate_pool(pool, count, 600, catalog=catalog, padding=True)
    valid = pool >= 0
    for key in RANK_NAMES:
        rank = value[key]
        need(rank.shape == pool.shape and np.issubdtype(rank.dtype, np.integer)
             and rank.min() >= -1 and rank.max() < (800 if key == "sparse_rank" else 600)
             and bool((rank[~valid] == -1).all()))
        for row, mask in zip(rank, valid):
            real = row[mask]; real = real[real >= 0]
            need(len(np.unique(real)) == len(real))
            if key != "sparse_rank": need(np.array_equal(np.sort(real), np.arange(int(mask.sum()))))
    actual = consumer.swc_first100(pool, {n: value[n] for n in RANK_NAMES})
    need(np.array_equal(actual, value["first100"]))
    consumer.validate_pool(actual, count, 100, catalog=catalog)
    if "top32" in value: need(np.array_equal(value["top32"], actual[:, :32]))


def assemble(pool, ids, ranks, consumer, fit=False):
    value = {"pool": np.asarray(pool, dtype=np.int32), "query_ids": np.asarray(ids),
             **{n: np.asarray(r, dtype=np.int32) for n, r in zip(RANK_NAMES, ranks)}}
    value["first100"] = consumer.swc_first100(value["pool"], {n: value[n] for n in RANK_NAMES})
    if fit: value["top32"] = value["first100"][:, :32].copy()
    validate_value(value, len(ids), consumer)
    return value


def matching(actual, expected):
    need(set(actual) == set(expected))
    need(all(np.array_equal(actual[n], expected[n]) for n in actual))


def required_sources(consumer):
    """Include dynamic legacy imports and each frozen parent's declared sources."""
    import gpu_words as gw
    import gpu_category as gc
    import gpu_expand as gx
    import gpu_postrank as gp
    import gpu_retrieval_fusion as grf
    import gpu_parallel_dense_fusion as parallel
    required = {}
    entries = (Path(__file__).name, "gpu_ce_l12_rank.py", "gpu_retrieval_fusion.py", "gpu_words.py", "gpu_category.py", "gpu_parallel_dense_fusion.py", "gpu_postrank_subset.py", "common.py", "next_words.py", *gw.SOURCES)
    for entry in entries:
        required.update(consumer.source_closure(ROOT, entry))
    for module in (gw, gc, gx, gp, grf, parallel): required.update(module.code_hashes())
    consumer.verify_plan()
    required["GPU_CE_L12_PLAN.json"] = sha(ROOT / "GPU_CE_L12_PLAN.json")
    return required


def source_check(expected, consumer):
    need(expected and all(Path(n).name == n and valid_sha(h) for n, h in expected.items()))
    for n, h in expected.items(): need(sha(ROOT / n) == h)
    required = required_sources(consumer)
    need(all(expected.get(n) == h for n, h in required.items()))
    need(expected.get("gpu_postrank_subset.py") == SELECTOR_SHA)
    return required


def parent_file_plan(request):
    """Metadata-only path plan; PM can seal snapshots of this exact collection."""
    args = argparse.Namespace(**{n: Path(request[n]).resolve() for n in
        ("data_dir", "words_run", "category_run", "pool_run", "sparse_run")}, chunk=64)
    wm = read(args.words_run / "fit_manifest.json"); cm = read(args.category_run / "manifest.json")
    sm = read(args.sparse_run / "sparse.json"); pm = read(args.pool_run / "pool.json")
    files = {
        "word": [args.words_run / n for n in ("fit_manifest.json", "prediction_manifest.json")]
             + [safe_file(args.words_run, n) for n in wm["artifacts"]]
             + [args.words_run / n for n in ("test_vectors.npy", "test_retrieval.npz")],
        "category": [args.category_run / "manifest.json"] + [safe_file(args.category_run, n) for n in cm["artifacts"]],
        "sparse": [args.sparse_run / "sparse.json", args.words_run / "cache/index.joblib"]
             + [safe_file(args.sparse_run / "sparse", n) for n in sm["artifacts"]]
             + [args.pool_run / "pool.json"] + [safe_file(args.pool_run, n) for n in pm["artifacts"]],
    }
    return args, files


def load_parents(request, consumer, proof):
    import gpu_words as gw
    import gpu_category as gc
    import gpu_expand as gx
    import gpu_postrank as gp
    import gpu_retrieval_fusion as grf
    args, files = parent_file_plan(request)
    # Capture each source before its loader can deserialize any verified model.
    before = snapshots(p for group in files.values() for p in group)
    need(before == request["parent_files"])
    word_manifest, selected = gw.load_run(argparse.Namespace(run_dir=args.words_run, data_dir=args.data_dir))
    category = gc.load_category_run(args.category_run, data_dir=args.data_dir)
    sparse = gx.load_sparse(args, proof["split_hash"])
    pool_meta, _ = gp.load_pool(argparse.Namespace(run_dir=args.pool_run, data_dir=args.data_dir), "dev")
    need(selected["split_hash"] == category["manifest"]["split_hash"] == pool_meta["split_hash"] == proof["split_hash"])
    need(selected["source_hashes"] == sparse["source_hashes"] == category["manifest"]["source_hashes"] == proof["data_hashes"])
    need(sparse["fingerprint"] == pool_meta["sparse_fingerprint"] and sparse["k"] == 400
         and pool_meta["base"] == 400 and pool_meta["budget"] == 600 and pool_meta["offset"] == 30
         and pool_meta["category"]["top"] == 200 and pool_meta["gold_injected"] is False and pool_meta["audit_used"] is False
         and selected["fit_only"] is True and selected["audit_evaluated"] is False
         and selected["model_sha256"] == pool_meta["word_model_sha256"]
         and sha(args.category_run / "manifest.json") == pool_meta["category"]["manifest_sha256"])
    identities = {"sparse": sparse["fingerprint"], "word": selected["model_sha256"], "category": sha(args.category_run / "manifest.json")}
    parents = {n: {"identity_sha256": identities[n], "files": [{"path": str(p.resolve()), **before[str(p.resolve())]} for p in sorted(set(files[n]))]} for n in files}
    return args, word_manifest, selected, category, pool_meta, parents, before, (gw, gc, gx, gp, grf)


def generate(request_path, request_sha, output):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["TRANSFORMERS_OFFLINE"] = "1"
    request = bound(request_path, request_sha)
    need(set(request) == {"version", "consumer_sha256", "source_hashes", "parent_files", "data_dir", "split_dir", "sparse_run", "words_run", "category_run", "pool_run", "incumbent"} and request["version"] == 1)
    need(sha(ROOT / "gpu_ce_l12_rank.py") == request["consumer_sha256"])
    consumer = importlib.import_module("gpu_ce_l12_rank")
    need(consumer.SELECTOR["source_sha256"] == SELECTOR_SHA and consumer.SELECTOR["k"] == 100
         and consumer.SELECTOR["fit_top32"] == 32 and consumer.SELECTOR["weights"] == {"sparse": 1., "word": 1., "category": .25})
    source_hashes = source_check(request["source_hashes"], consumer)
    spec = request["incumbent"]
    need(Path(spec["source_dir"]).resolve() == ROOT and all(spec["source_hashes"].get(n) == h for n, h in source_hashes.items()))
    parallel = consumer.frozen_parallel(spec)
    for n, h in parallel.code_hashes().items():
        need(request["source_hashes"].get(n) == h); source_hashes[n] = h
    need(sha(ROOT / "gpu_parallel_dense_fusion.py") == PARALLEL_SHA)
    recipe = bound(spec["recipe"]["path"], spec["recipe"]["sha256"])
    receipt = bound(spec["dev_receipt"]["path"], spec["dev_receipt"]["sha256"])
    parallel.validate_recipe(recipe); need(receipt == parallel.receipt_for(recipe))
    order, labels, proof = consumer.load_split_proof(request["split_dir"])
    del labels  # hashes only; no retrieval/filtering/scoring may receive gold.
    input_paths = [Path(request[n]).resolve() for n in ("data_dir", "split_dir", "sparse_run", "words_run", "category_run", "pool_run")]
    out = empty_output(output, [*input_paths, request_path])
    data_before = snapshots([Path(request["data_dir"]) / n for n in proof["data_hashes"]])
    need(all(data_before[str((Path(request["data_dir"]) / n).resolve())]["sha256"] == h for n, h in proof["data_hashes"].items()))
    split_before = snapshots(Path(request["split_dir"]) / n for n in ("input_manifest.json", "order.npz", "labels.npz"))
    args, wm, selected, category, pool_meta, parents, before, modules = load_parents(request, consumer, proof)
    gw, gc, gx, gp, grf = modules
    # Explicit already-selected nested provenance, never run a fusion grid.
    fusion = recipe["provenance"]["eight"]["provenance"]["seven"]["provenance"]["base"]["provenance"]["fusion"]
    need(fusion == grf.provenance(args, pool_meta, selected, wm))
    import joblib
    import torch
    from scipy import sparse as scipy_sparse
    from scipy.special import softmax
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(4)
    index = joblib.load(args.words_run / "cache/index.joblib")
    need(set(index) == {"vectorizer", "idf", "documents"})
    need(index["documents"].shape[0] == 50000)
    vectorizer, idf, doc_t = index["vectorizer"], index["idf"], index["documents"].T.tocsr()
    # This exact saved index came from gpu_words.fit -> gpu_expand.build_sparse.
    # Its ability to reproduce BOTH frozen sparse retrievals is required below.
    checkpoint = torch.load(args.words_run / "best.pt", map_location="cpu", weights_only=False)
    need(checkpoint["code_hashes"] == wm["code_hashes"] and checkpoint["data_hashes"] == proof["data_hashes"])
    with tempfile.TemporaryDirectory(prefix="swc_legacy_") as legacy_context:
        common, words, learned, view, _ = gw.recipe(Path(legacy_context), args.data_dir)
    model = words.Encoder(np.zeros((checkpoint["vocabulary"], checkpoint["dimension"]), np.float32))
    model.load_state_dict(checkpoint["state_dict"], strict=True); model.eval(); del checkpoint
    products = np.load(args.words_run / "products.npy", mmap_mode="r", allow_pickle=False)
    cv = joblib.load(args.category_run / "models/query_vectorizer.joblib")
    support = scipy_sparse.load_npz(args.category_run / "models/query_support.npz")
    dual = np.load(args.category_run / "models/query_dual.npy", mmap_mode="r", allow_pickle=False)
    config = category["manifest"]["config"]
    train = read(args.data_dir / "train_gold.json")
    # Only split query identities choose rows; no item/category/label field is used.
    by_id = {str(row["query_id"]): row for row in train}; del train
    rows_by_split = {s: [by_id[str(q)] for q in order[s]] for s in ("fit", "dev")}; del by_id
    rows_by_split["test"] = read(args.data_dir / "test_queries.json")
    need([str(r["query_id"]) for r in rows_by_split["test"]] == order["test"].astype(str).tolist())
    values = {}; parity = {}
    with threadpool_limits(limits=4):
        for split in ("dev", "test", "fit"):
            rows = rows_by_split.pop(split)
            lists = [[review["text"] for review in row["reviews"]] for row in rows]
            need(all(len(x) == 5 for x in lists))
            retrieved = [gx.sparse_retrieve(vectorizer, idf, doc_t, lists, variant, 400, 0)[0] for variant in gx.VARIANTS]
            if split != "fit":
                saved = gx.sparse_lists(args, split)
                need(all(np.array_equal(a, b) for a, b in zip(retrieved, saved)))
            if split == "test":
                p, ids, r, identity, meta = grf.inputs(args, split)
                need(identity == fusion and meta == pool_meta)
                values[split] = assemble(p, np.asarray(ids), r, consumer)
                need(np.array_equal(values[split]["query_ids"].astype(str), order[split].astype(str)))
                parity[split] = {"sparse_indices_equal": True, "legacy_pool_and_all_three_ranks_reused": True,
                                 "fresh_word_category_regeneration": False}
                del rows, lists, retrieved
                continue
            texts = [" ".join(x) for x in lists]
            q = view.transform(vectorizer.transform(texts), idf)
            vectors = learned.encode(model, q, "query")
            word_top = learned.retrieve(products, vectors)
            category_q = np.empty((len(texts), dual.shape[1]), np.float32)
            for start in range(0, len(texts), config["kernel_batch"]):
                features = cv.transform(texts[start:start + config["kernel_batch"]]).astype(np.float32)
                scores = gc.kernel_scores(features, support, dual, config["kernel_batch"])
                category_q[start:start + len(scores)] = softmax(scores / config["temperature"], axis=1).astype(np.float32)
            category_top = gp.category_top(category_q, category["products"], 200)
            pool, initial_ranks, _, _ = gp.build_pool(*retrieved, word_top, category_top, 400, 600)
            ranks = (initial_ranks["sparse_rank"], grf.within_rank(grf.pool_cosine(vectors, products, pool, 64), pool),
                     grf.within_rank(gc.score_pairs(category_q, category["products"], np.where(pool >= 0, pool, 0)), pool))
            generated = assemble(pool, order[split], ranks, consumer, fit=split == "fit")
            if split != "fit":
                p, ids, r, identity, meta = grf.inputs(args, split)
                need(identity == fusion and meta == pool_meta)
                legacy = assemble(p, np.asarray(ids), r, consumer)
                matching(generated, legacy)
                values[split] = legacy  # Reuse accepted legacy matrices, not approximate regeneration.
                parity[split] = {"sparse_indices_equal": True, "pool_equal": True, "all_three_ranks_equal": True,
                                 "fresh_word_category_regeneration": True}
            else: values[split] = generated
            del rows, lists, texts, q, vectors, category_q, word_top, category_top, retrieved
    unchanged(before); unchanged(data_before); unchanged(split_before)
    need(bound(request_path, request_sha) == request)
    source_check(request["source_hashes"], consumer)
    need(all(sha(ROOT / n) == h for n, h in source_hashes.items()))
    need(bound(spec["recipe"]["path"], spec["recipe"]["sha256"]) == recipe and bound(spec["dev_receipt"]["path"], spec["dev_receipt"]["sha256"]) == receipt)
    out.mkdir(parents=True)
    for split, value in values.items(): atomic_npz(out / (split + ".npz"), value)
    manifest = {"version": 1, "kind": "frozen_swc_rank_pack_v1", "selector": consumer.SELECTOR,
        "candidate_selector_sha256": consumer.signature(consumer.SELECTOR), "gold_used_for_generation": False,
        "heldout_labels_used": False, "audit_used": False, "split_proof": proof,
        "files": {s + ".npz": record(out / (s + ".npz")) for s in ("fit", "dev", "test")},
        "source_hashes": source_hashes, "parent_models": parents,
        "generation_receipt": {"request_sha256": request_sha, "incumbent_recipe_sha256": spec["recipe"]["sha256"],
            "incumbent_dev_receipt_sha256": spec["dev_receipt"]["sha256"], "dev_test_exact_parity": parity,
            "sparse_index_origin": "selected_word_index_same_frozen_build_sparse_verified_both_splits",
            "fit_model": "selected_parent_checkpoints_no_refit_no_gold_injection", "sparse_union_rank_bound": 800}}
    unchanged(before); unchanged(data_before); unchanged(split_before)
    pending = out / "rank_pack.pending.json"
    atomic_json(pending, manifest)
    consumer.load_rank_pack(pending, sha(pending), order, proof)
    unchanged(before); unchanged(data_before); unchanged(split_before)
    need(all(sha(ROOT / n) == h for n, h in source_hashes.items()))
    need(not (out / "rank_pack.json").exists(), 4)
    pending.rename(out / "rank_pack.json")
    return {"prepared": True, "fit": 16000, "dev": 2000, "test": 19858,
            "rank_pack_sha256": sha(out / "rank_pack.json"), "audit_used": False, "gold_used_for_generation": False}


def self_test():
    import gpu_ce_l12_rank as consumer
    checks = 0
    def check(v):
        nonlocal checks
        need(v); checks += 1
    def rejects(fn):
        try: fn()
        except Exception: check(True); return
        raise Error()
    pool = np.tile(np.arange(600, dtype=np.int32), (2, 1))
    ranks = tuple(np.tile(np.arange(600, dtype=np.int32), (2, 1)) for _ in range(3))
    ids = np.array(["fabricated_a", "fabricated_b"])
    value = assemble(pool, ids, ranks, consumer, fit=True)
    check(set(value) == {"pool", "query_ids", *RANK_NAMES, "first100", "top32"})
    check(np.array_equal(value["first100"], pool[:, :100]))
    check(np.array_equal(value["top32"], pool[:, :32]))
    before = {n: a.copy() for n, a in value.items()}; matching(before, value); check(True)
    for name in ("pool", *RANK_NAMES, "first100", "top32", "query_ids"):
        broken = {n: a.copy() for n, a in value.items()}
        if name == "query_ids": broken[name][0] = "mutated"
        else: broken[name][0, 0] = 999
        rejects(lambda: matching(broken, value))
    broken = {n: a.copy() for n, a in value.items()}; broken["word_rank"][0, 1] = 0
    rejects(lambda: validate_value(broken, 2, consumer))
    broken = {n: a.copy() for n, a in value.items()}; broken["top32"][0, 0] = 400
    rejects(lambda: validate_value(broken, 2, consumer))
    # Parent ranks are not renumbered, clipped or label-filtered.
    altered = tuple(a.copy() for a in ranks); altered[0][:, 599] = 799
    high = assemble(pool, ids, altered, consumer, fit=True)
    check(high["sparse_rank"][0, 599] == 799)
    altered[0][:, 599] = 627
    check(assemble(pool, ids, altered, consumer)["sparse_rank"][0, 599] == 627)
    bad = list(ranks); bad[0] = bad[0].copy(); bad[0][0, 599] = 800
    rejects(lambda: assemble(pool, ids, tuple(bad), consumer))
    padding_pool = pool.copy(); padding_pool[:, 500:] = -1
    padding_ranks = tuple(a.copy() for a in ranks)
    for a in padding_ranks: a[:, 500:] = -1
    padded = assemble(padding_pool, ids, padding_ranks, consumer, fit=True)
    check(np.array_equal(padded["first100"], pool[:, :100]))
    padding_ranks[1][0, 550] = 4
    rejects(lambda: assemble(padding_pool, ids, padding_ranks, consumer))
    duplicates = pool.copy(); duplicates[:, 400] = 0
    rejects(lambda: assemble(duplicates, ids, ranks, consumer))
    tie_ranks = tuple(np.full_like(a, -1) for a in ranks)
    # Selector tie behavior is checked directly; full word/category exports must
    # still satisfy their stronger permutation contract.
    check(np.array_equal(consumer.swc_first100(pool, dict(zip(RANK_NAMES, tie_ranks))), pool[:, :100]))
    rejects(lambda: assemble(pool, ids, tie_ranks, consumer))
    with tempfile.TemporaryDirectory() as name:
        root = Path(name); parent = root / "parent"; parent.write_bytes(b"frozen\n")
        snap = snapshots([parent]); unchanged(snap); check(True)
        parent.write_bytes(b"mutation\n"); rejects(lambda: unchanged(snap))
        parent.write_bytes(b"frozen\n"); unchanged(snap); check(True)
        atomic_npz(root / "fit.npz", value)
        with np.load(root / "fit.npz", allow_pickle=False) as z: matching(dict(z), value)
        check(True); rejects(lambda: atomic_npz(root / "fit.npz", value))
        atomic_json(root / "receipt.json", {"version": 1})
        check(bound(root / "receipt.json", sha(root / "receipt.json")) == {"version": 1})
        rejects(lambda: bound(root / "receipt.json", "0" * 64))
        rejects(lambda: safe_file(root, "../outside"))
        rejects(lambda: atomic_json(root / "receipt.json", {}))
        rejects(lambda: empty_output(ROOT / "gpu_runs" / "forbidden", []))
        rejects(lambda: empty_output(root, []))
        # SHA pin must reject before JSON parsing or model/data access.
        rejects(lambda: generate(root / "receipt.json", "0" * 64, ROOT / "output" / "not-created-swc-test"))
        check(not (ROOT / "output" / "not-created-swc-test").exists())
        request = {n: str(root / n) for n in ("data_dir", "words_run", "category_run", "pool_run", "sparse_run")}
        for directory in request.values(): Path(directory).mkdir()
        fixtures = {"words_run": {"fit_manifest.json": {"artifacts": {"best.pt": "0" * 64}},
                                   "prediction_manifest.json": {}},
                    "category_run": {"manifest.json": {"artifacts": {"models\\query_dual.npy": "0" * 64}}},
                    "sparse_run": {"sparse.json": {"artifacts": {"rare_dev.npz": "0" * 64}}},
                    "pool_run": {"pool.json": {"artifacts": {"pool_dev.npz": "0" * 64}}}}
        for key, entries in fixtures.items():
            for name, payload in entries.items(): atomic_json(Path(request[key]) / name, payload)
        for key, names in {"words_run": ("best.pt", "cache/index.joblib", "test_vectors.npy", "test_retrieval.npz"),
                           "category_run": ("models/query_dual.npy",), "sparse_run": ("sparse/rare_dev.npz",),
                           "pool_run": ("pool_dev.npz",)}.items():
            for name in names:
                f = Path(request[key]) / name; f.parent.mkdir(parents=True, exist_ok=True); f.write_bytes(b"not-a-model")
        _, plan = parent_file_plan(request)
        check(set(plan) == {"sparse", "word", "category"})
        check(Path(request["words_run"]) / "cache/index.joblib" in plan["sparse"])
        sealed = snapshots(p for paths in plan.values() for p in paths)
        request["parent_files"] = dict(sealed); request["parent_files"].pop(next(iter(sealed)))
        import gpu_words as gw
        from unittest.mock import patch
        with patch.object(gw, "load_run", side_effect=AssertionError) as loader:
            rejects(lambda: load_parents(request, consumer, {})); check(loader.call_count == 0)
        unchanged(sealed); check(True)
        pack = root / "pack"; pack.mkdir()
        original = {"fit": value, "dev": assemble(pool, ids, ranks, consumer),
                    "test": assemble(pool, ids, ranks, consumer)}
        for split, arrays in original.items(): atomic_npz(pack / (split + ".npz"), arrays)
        proof = {"fabricated": True}
        manifest = {"version": 1, "kind": "frozen_swc_rank_pack_v1", "selector": consumer.SELECTOR,
            "candidate_selector_sha256": consumer.signature(consumer.SELECTOR), "gold_used_for_generation": False,
            "heldout_labels_used": False, "audit_used": False, "split_proof": proof,
            "files": {s + ".npz": record(pack / (s + ".npz")) for s in original},
            "source_hashes": {"fabricated.py": sha(parent)},
            "parent_models": {n: {"identity_sha256": sha(parent), "files": [{"path": str(parent.resolve()), **record(parent)}]}
                              for n in ("sparse", "word", "category")}}
        atomic_json(pack / "rank_pack.json", manifest)
        order = {s: ids for s in original}
        with patch.object(consumer, "COUNTS", {"products": 600, "fit": 2, "dev": 2, "test": 2}):
            loaded, _ = consumer.load_rank_pack(pack / "rank_pack.json", sha(pack / "rank_pack.json"), order, proof)
            for s in original: matching(loaded[s], original[s]); check(True)
            parent.write_bytes(b"changed-after-seal")
            rejects(lambda: consumer.load_rank_pack(pack / "rank_pack.json", sha(pack / "rank_pack.json"), order, proof))
            parent.write_bytes(b"frozen\n")
            rejects(lambda: consumer.load_rank_pack(pack / "rank_pack.json", "0" * 64, order, proof))
            mutated = {s: a.copy() for s, a in value.items()}; mutated["top32"][0, 0] = 400
            (pack / "fit.npz").unlink(); atomic_npz(pack / "fit.npz", mutated)
            manifest["files"]["fit.npz"] = record(pack / "fit.npz")
            (pack / "rank_pack.json").unlink(); atomic_json(pack / "rank_pack.json", manifest)
            rejects(lambda: consumer.load_rank_pack(pack / "rank_pack.json", sha(pack / "rank_pack.json"), order, proof))
    # No labels argument exists in assembly; arbitrary labels cannot affect it.
    check("labels" not in __import__("inspect").signature(assemble).parameters)
    import ast
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    called = {node.func.attr for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)}
    check(not called.intersection({"fit", "fit_transform", "train_model", "gold_indices", "grid_search", "search", "download", "from_pretrained"}))
    # Exercise the ACTUAL local code bindings, not only fabricated hashes.
    code = required_sources(consumer)
    check(source_check(code, consumer)["gpu_postrank_subset.py"] == SELECTOR_SHA)
    swapped = dict(code)
    swapped["gpu_retrieval_fusion.py"], swapped["gpu_postrank_subset.py"] = swapped["gpu_postrank_subset.py"], swapped["gpu_retrieval_fusion.py"]
    rejects(lambda: source_check(swapped, consumer))
    check(all(n in code for n in ("common.py", "next_words.py", "learned_words.py", "lexical.py", "reviewaware.py")))
    missing = dict(code); missing.pop("next_words.py")
    rejects(lambda: source_check(missing, consumer))
    return {"self_test_checks": checks, "real_inference": False, "network": False}


def main(argv=None):
    class Parser(argparse.ArgumentParser):
        def error(self, message): raise Error(2)
    try:
        parser = Parser(); sub = parser.add_subparsers(dest="command", required=True, parser_class=Parser)
        sub.add_parser("self-test")
        p = sub.add_parser("generate"); p.add_argument("--request", type=Path, required=True)
        p.add_argument("--request-sha", required=True); p.add_argument("--output", type=Path, required=True)
        args = parser.parse_args(argv)
        with contextlib.redirect_stdout(Silent()), contextlib.redirect_stderr(Silent()):
            result = self_test() if args.command == "self-test" else generate(args.request, args.request_sha, args.output)
        print(json.dumps(result, sort_keys=True), flush=True); return 0
    except Exception as error:
        print(json.dumps({"error_code": getattr(error, "code", 1), "error_type": type(error).__name__,
            "frames": [{"source": Path(f.filename).name, "line": f.lineno} for f in traceback.extract_tb(error.__traceback__)]}), flush=True)
        return getattr(error, "code", 1)


if __name__ == "__main__": sys.exit(main())
