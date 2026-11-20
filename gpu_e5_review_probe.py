"""Independent frozen-E5 five-review probe; four predeclared pool-only policies.

    python gpu_e5_review_probe.py self-test
    python gpu_e5_review_probe.py --data-dir D --e5-run E --seal-dir S --run-dir NEW dev
    python gpu_e5_review_probe.py --data-dir D --e5-run E --seal-dir S --run-dir NEW test

Requires the unchanged E5 run, its pinned LOCAL HF cache, and original completed
adapter seal (parent600 dev/test pools). No download/fit/LoRA; no product encoding.
Every review gets its own query: prefix, CLS/SEP and independent head-tail512
budget. Four policies aggregate the five review/product cosines. Dev selects
strict improvement over the verified original .5105 pool baseline; ties use
declared order. Rejected experiments cannot encode test. No audit/full-catalog
diagnostic/test labels. Test uses the frozen policy and identical scoring config.

Run-owned resumable review-vector shards contain query IDs and source/key stamp;
each completed shard has an atomic SHA/size receipt. Interrupted unreceipted
shards are recomputed, never reused. Completed mismatches are refused. Default
GPU fp16, review microbatch32, shard16 queries, score chunk16, CPU4. Newrun only;
resume the same command with identical flags/code/input bytes. Numeric logs only.
Exports dev_scores.npz/test_scores.npz follow gpu_late_fusion's standard schema;
checkpoint_sha256 is the actual PUBLIC E5 weights SHA, not a fitted checkpoint.
Different review policy is identified by the split-independent scoring config.
Real runtime/VRAM is unmeasured. Self-test uses fabricated text and a tiny mock
encoder only. Errors 2 CLI,3 missing,4 stale/overwrite/rejected,5 CUDA,6 numeric,
7 source/model/order/hash mismatch; no raw strings/tokens/paths are logged.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile

sys.dont_write_bytecode = True
import numpy as np
import gpu_experiment as ge
import gpu_e5_probe as e5
import gpu_e5_adapter as adapter
from gpu_experiment import atomic_json, digest, emit, read_json, require, save_arrays, signature

ROOT = Path(__file__).resolve().parent
PLAN_FILE = ROOT/"GPU_E5_REVIEW_PROBE_PLAN.json"
POLICIES = ("mean", "max", "mean_top3", "median")
VERSION = 1


def plan():
    p = read_json(PLAN_FILE)
    require(p["version"] == VERSION and p["experiment"] == "gpu_e5_review_probe"
        and p["model"] == e5.MODEL and p["revision"] == e5.REVISION
        and p["weights_sha256"] == e5.WEIGHTS_SHA and p["policies"] == list(POLICIES)
        and p["encoding"]["reviews"] == 5 and p["encoding"]["max_length"] == 512
        and p["encoding"]["prefix"] == "query: " and p["encoding"]["training"] is False
        and p["selection"]["expected_baseline"] == .5105
        and p["selection"]["pool_width"] == 600 and p["selection"]["audit_used"] is False, 7)
    return p


def code_hashes():
    return {n: digest(ROOT/n) for n in (Path(__file__).name, "gpu_e5_probe.py",
        "gpu_e5_adapter.py", "gpu_experiment.py", "common.py")}


def review_tokens(tokenizer, rows):
    prefix = e5.ordinary(tokenizer, ["query: "])[0]
    budget = 512 - 2 - len(prefix); require(budget > 0, 3)
    sequences = []
    for row in rows:
        require(len(row["reviews"]) == 5 and all(isinstance(r["text"], str) for r in row["reviews"]), 3)
        for ids in e5.ordinary(tokenizer, [r["text"] for r in row["reviews"]]):
            sequences.append([tokenizer.cls_token_id] + prefix
                + ge.shorten(ids, budget, "head-tail") + [tokenizer.sep_token_id])
    require(len(sequences) == len(rows)*5, 7)
    return e5.pack(sequences, tokenizer.pad_token_id)


def validate_vectors(values, rows, dimension):
    require(values.shape == (rows, 5, dimension) and values.dtype == np.float32
        and np.isfinite(values).all()
        and np.allclose(np.linalg.norm(values, axis=2), 1., atol=1e-3), 6)


def review_scores(pool, queries, products, policy, chunk=16):
    require(policy in POLICIES and pool.ndim == 2 and len(pool) == len(queries)
        and queries.shape[1:] == (5, products.shape[1]) and chunk > 0, 7)
    out = np.full(pool.shape, -np.inf, np.float32)
    for start in range(0, len(pool), chunk):
        part = pool[start:start+chunk]
        docs = np.asarray(products[np.where(part >= 0, part, 0)], np.float32)
        values = np.einsum("brd,bkd->bkr", np.asarray(queries[start:start+chunk]), docs, optimize=True)
        if policy == "mean": reduced = values.mean(2)
        elif policy == "max": reduced = values.max(2)
        elif policy == "mean_top3": reduced = np.sort(values, axis=2)[:, :, -3:].mean(2)
        else: reduced = np.median(values, axis=2)
        out[start:start+len(part)] = np.where(part >= 0, reduced, -np.inf)
    require(np.isfinite(out[pool >= 0]).all(), 6)
    return out


def pool_recall(pool, scores, labels):
    order = np.argsort(-scores, axis=1, kind="stable")[:, :10]
    top = np.take_along_axis(pool, order, 1)
    require((top >= 0).all() and labels.shape == (len(pool),), 7)
    return float(np.any(top == labels[:, None], axis=1).mean())


def select_policy(pool, queries, products, labels, baseline, chunk):
    trials = [{"policy": p, "pool_recall_at_10": pool_recall(pool,
        review_scores(pool, queries, products, p, chunk), labels)} for p in POLICIES]
    best = max(trials, key=lambda t: t["pool_recall_at_10"])
    return trials, best, best["pool_recall_at_10"] > baseline


def inputs(args, split):
    plan()
    ea = argparse.Namespace(run_dir=args.e5_run, data_dir=args.data_dir)
    products = e5.load_encoded(args.e5_run, "products", data_dir=args.data_dir)
    seal, vectors, order, labels, pools = adapter.load_seal(args.seal_dir)
    require(seal["audit_sealed"] is False and seal["e5_meta"] == products["meta"]
        and order["products"] == products["order_ids"] and len(order["products"]) == 50000
        and seal["splits"]["products"]["vector_sha256"] == products["vector_sha256"]
        and seal["data_hashes"] == e5.data_hashes(args)
        and seal["pool_fingerprint"] is not None and split in pools, 7)
    for name, sha in seal["sealing_code"].items():
        require(Path(name).name == name and digest(ROOT/name) == sha, 7)
    receipt = e5.verify_model(ea)
    require(seal["e5_meta"]["weights_sha256"] == e5.WEIGHTS_SHA
        and seal["e5_meta"]["code_hashes"] == e5.code_hashes(), 7)
    for s in ("dev", "test"):
        if s not in pools: continue
        pool = pools[s]
        require(pool.shape == (2000 if s == "dev" else 19858, 600)
            and np.issubdtype(pool.dtype, np.integer) and ((pool >= 0).sum(1) >= 10).all()
            and all(len(np.unique(r[r >= 0])) == int((r >= 0).sum()) for r in pool), 7)
    with contextlib.redirect_stdout(io.StringIO()):
        common, catalog, train, test, splits = ge.common_data(args, test=split == "test")
    require([str(r["item_id"]) for r in catalog] == order["products"], 7)
    rows = [train[int(i)] for i in splits[1]] if split == "dev" else test
    require([str(r["query_id"]) for r in rows] == order[split]
        and signature([s.tolist() for s in splits]) == seal["e5_meta"]["split_hash"], 7)
    if split == "dev":
        require(np.array_equal(common.gold_indices(catalog, rows), labels["dev"]), 7)
    key = {"version": VERSION, "plan_sha256": digest(PLAN_FILE), "code_hashes": code_hashes(),
        "seal_fingerprint": seal["fingerprint"], "e5_fingerprint": products["meta"]["fingerprint"],
        "public_checkpoint_sha256": e5.WEIGHTS_SHA, "model_files": receipt["files"],
        "products_vector_sha256": products["vector_sha256"], "pool_fingerprint": seal["pool_fingerprint"],
        "data_hashes": seal["data_hashes"], "precision": args.precision,
        "device": args.device, "batch_reviews": args.batch_size, "shard_queries": args.shard_queries,
        "score_chunk": args.score_chunk, "seed": 42}
    # Only data/model identities, never review strings/tokens, enter a receipt.
    del catalog, train, test, common
    for name, value in vectors.items():
        if name not in ("dev", "products"): value._mmap.close()
    products["vectors"]._mmap.close()
    return {"key": key, "seal": seal, "rows": rows, "ids": order[split], "pool": pools[split],
        "products": vectors["products"], "old_dev": vectors["dev"], "labels": labels["dev"]}


def initialize(args, key):
    path = args.run_dir/"prepared.json"
    prepared = {"key": key, "fingerprint": signature(key), "audit_used": False, "fit_performed": False}
    if path.exists(): require(read_json(path) == prepared, 7)
    else:
        # ge.common_data may already have created run-owned cache/output dirs.
        allowed = {"cache", "output"}
        require(not any(p.name not in allowed for p in args.run_dir.iterdir()), 4)
        atomic_json(path, prepared)
    return prepared


def shard_load(path, record, stamp, ids, start, dimension):
    require(path.is_file() and e5.file_record(path) == record, 7)
    with np.load(path, allow_pickle=False) as z:
        require(set(z.files) == {"vectors", "query_ids", "stamp", "start", "end"}
            and str(z["stamp"]) == stamp and z["query_ids"].tolist() == ids
            and int(z["start"]) == start and int(z["end"]) == start+len(ids), 7)
        values = z["vectors"]
    validate_vectors(values, len(ids), dimension)
    return values


def encode_reviews(args, bundle, device, model_factory=None, tokenizer_factory=None):
    split = args.command; ids = bundle["ids"]; rows = bundle["rows"]
    key = {"run": signature(bundle["key"]), "split": split, "order_sha256": signature(ids),
        "pool_sha256": digest(args.seal_dir/f"pool_{split}.npz")}
    stamp = signature(key); directory = args.run_dir/"shards"/split
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory/"manifest.json"
    if manifest.exists(): require(read_json(manifest) == {**key, "stamp": stamp}, 7)
    else: atomic_json(manifest, {**key, "stamp": stamp})
    dimension = bundle["products"].shape[1]
    result = np.empty((len(ids), 5, dimension), np.float32)
    model = tokenizer = None
    for start in range(0, len(ids), args.shard_queries):
        end = min(len(ids), start+args.shard_queries)
        path = directory/f"{start:06d}_{end:06d}.npz"; proof = path.with_suffix(".json")
        if proof.exists():
            receipt = read_json(proof)
            require(receipt["stamp"] == stamp and receipt["start"] == start and receipt["end"] == end, 7)
            values = shard_load(path, receipt["file"], stamp, ids[start:end], start, dimension)
        else:
            if path.exists():
                # Crash after atomic vector save, before receipt: prove identity,
                # but NEVER reuse unreceipted contents; recompute with frozen model.
                shard_load(path, e5.file_record(path), stamp, ids[start:end], start, dimension)
            if model is None:
                ea = argparse.Namespace(run_dir=args.e5_run)
                model = model_factory() if model_factory else e5.load_model(ea, device)
                tokenizer = tokenizer_factory() if tokenizer_factory else e5.tokenizer_for(ea)
                model.eval()
            tokens = review_tokens(tokenizer, rows[start:end])
            values = ge.encode(model, tokens, device, args.batch_size, args.precision).reshape(end-start, 5, dimension)
            validate_vectors(values, end-start, dimension)
            save_arrays(path, vectors=values, query_ids=np.asarray(ids[start:end], dtype=str),
                stamp=np.array(stamp), start=np.array(start), end=np.array(end))
            atomic_json(proof, {"stamp": stamp, "start": start, "end": end, "file": e5.file_record(path)})
        result[start:end] = values
        atomic_json(args.run_dir/"progress.json", {"split": split, "completed_queries": end,
            "total_queries": len(ids), "reviews_per_query": 5, "key_fingerprint": stamp})
        emit(split=int(split == "test"), completed_queries=end, total_queries=len(ids))
    if model is not None:
        del model
        if device.type == "cuda": ge.torch.cuda.empty_cache()
    return result


def scoring_config(key, policy):
    require(policy in POLICIES, 7)
    return {"experiment": "gpu_e5_review_probe", "model": e5.MODEL, "revision": e5.REVISION,
        "weights_sha256": e5.WEIGHTS_SHA, "policy": policy, "reviews": 5, "max_length": 512,
        "prefix": "query: ", "truncation": "head-tail independently per review",
        "pooling": "attention-mask mean then L2", "products_unchanged": True,
        "prepared_fingerprint": signature(key), "plan_sha256": key["plan_sha256"],
        "code_hashes": key["code_hashes"], "seal_fingerprint": key["seal_fingerprint"],
        "e5_fingerprint": key["e5_fingerprint"], "pool_fingerprint": key["pool_fingerprint"],
        "products_vector_sha256": key["products_vector_sha256"], "precision": key["precision"],
        "data_hashes": key["data_hashes"],
        "selection_biased_dev": True, "fit_performed": False}


def export(path, pool, scores, ids, key, policy):
    require(pool.shape == scores.shape and len(ids) == len(pool) and len(set(ids)) == len(ids)
        and np.isfinite(scores[pool >= 0]).all() and np.isneginf(scores[pool < 0]).all(), 6)
    adapter.export(path, pool, scores, ids, e5.WEIGHTS_SHA, key["data_hashes"], scoring_config(key, policy))


def load_selection(args, key=None):
    value = read_json(args.run_dir/"selection.json"); body = dict(value)
    fingerprint = body.pop("fingerprint", None)
    require(signature(body) == fingerprint and value["code_hashes"] == code_hashes()
        and value["plan_sha256"] == digest(PLAN_FILE) and value["policy"] in POLICIES
        and value["selection_biased_dev"] is True and value["audit_used"] is False
        and value["accepted"] == (value["best_pool_recall_at_10"] > value["baseline_pool_recall_at_10"])
        and value["rejected"] is (not value["accepted"])
        and value["dev_scores_sha256"] == digest(args.run_dir/"dev_scores.npz"), 7)
    trials = value["trials"]
    require([t["policy"] for t in trials] == list(POLICIES)
        and all(0 <= t["pool_recall_at_10"] <= 1 for t in trials)
        and max(trials, key=lambda t: t["pool_recall_at_10"]) == {
            "policy": value["policy"], "pool_recall_at_10": value["best_pool_recall_at_10"]}
        and value["baseline_pool_recall_at_10"] == plan()["selection"]["expected_baseline"], 7)
    prepared = read_json(args.run_dir/"prepared.json")
    require(prepared["fingerprint"] == signature(prepared["key"]) == value["prepared_fingerprint"]
        and value["scoring_config"] == scoring_config(prepared["key"], value["policy"]), 7)
    if key is not None: require(prepared["key"] == key, 7)
    return value


def run(args):
    if args.command == "test": require(load_selection(args)["accepted"], 4)
    bundle = inputs(args, args.command); prepared = initialize(args, bundle["key"])
    if args.command == "dev" and (args.run_dir/"selection.json").exists():
        selection = load_selection(args, bundle["key"])
        emit(dev_complete=1, accepted=int(selection["accepted"])); return
    if args.command == "test":
        selection = load_selection(args, bundle["key"])
        if (args.run_dir/"prediction_receipt.json").exists():
            proof = read_json(args.run_dir/"prediction_receipt.json")
            require(proof["selection_fingerprint"] == selection["fingerprint"]
                and proof["test_scores_sha256"] == digest(args.run_dir/"test_scores.npz"), 7)
            emit(test_complete=1, queries=len(bundle["ids"])); return
    device = ge.torch.device(args.device)
    require(device.type != "cuda" or ge.torch.cuda.is_available(), 5)
    require(device.type != "cpu" or args.precision == "fp32", 2)
    ge.seed_all()
    atomic_json(args.run_dir/"environment.json", {"torch": ge.torch.__version__, "numpy": np.__version__,
        "cuda": ge.torch.version.cuda, "device": device.type, "precision": args.precision,
        "gpu": ge.torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "code_hashes": code_hashes()})
    if args.command == "dev":
        old = adapter.pool_scores(bundle["pool"], bundle["old_dev"], bundle["products"], args.score_chunk)
        baseline = pool_recall(bundle["pool"], old, bundle["labels"])
        require(abs(baseline-plan()["selection"]["expected_baseline"]) < 1e-12, 7)
        del old
    queries = encode_reviews(args, bundle, device)
    if args.command == "dev":
        trials, best, accepted = select_policy(bundle["pool"], queries, bundle["products"], bundle["labels"], baseline, args.score_chunk)
        policy = best["policy"]
    else: policy = selection["policy"]
    scores = review_scores(bundle["pool"], queries, bundle["products"], policy, args.score_chunk)
    path = args.run_dir/f"{args.command}_scores.npz"
    export(path, bundle["pool"], scores, bundle["ids"], bundle["key"], policy)
    if args.command == "dev":
        selection = {"version": VERSION, "prepared_fingerprint": prepared["fingerprint"],
            "policy": policy, "trials": trials, "baseline_pool_recall_at_10": baseline,
            "best_pool_recall_at_10": best["pool_recall_at_10"], "accepted": accepted, "rejected": not accepted,
            "queries": len(queries), "pool_width": 600,
            "pool_coverage": float(np.any(bundle["pool"] == bundle["labels"][:, None], axis=1).mean()),
            "plan_sha256": digest(PLAN_FILE), "code_hashes": code_hashes(),
            "dev_scores_sha256": digest(path), "query_order_sha256": signature(bundle["ids"]),
            "scoring_config": scoring_config(bundle["key"], policy), "selection_biased_dev": True,
            "audit_used": False, "fit_performed": False}
        selection["fingerprint"] = signature(selection); atomic_json(args.run_dir/"selection.json", selection)
        emit(dev_complete=1, trials=4, accepted=int(accepted), baseline_pool_recall_at_10=baseline,
            best_pool_recall_at_10=best["pool_recall_at_10"])
    else:
        atomic_json(args.run_dir/"prediction_receipt.json", {"selection_fingerprint": selection["fingerprint"],
            "prepared_fingerprint": prepared["fingerprint"], "test_scores_sha256": digest(path),
            "queries": len(queries), "query_order_sha256": signature(bundle["ids"]),
            "scoring_config": selection["scoring_config"], "checkpoint_sha256": e5.WEIGHTS_SHA,
            "data_hashes": bundle["key"]["data_hashes"], "gold_used": False, "audit_used": False,
            "test_tuning": False})
        emit(test_complete=1, queries=len(queries))


def parser_for():
    p = ge.NumericParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("dev", "test", "self-test"))
    for name in ("data-dir", "e5-run", "seal-dir", "run-dir"): p.add_argument("--"+name, type=Path)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    p.add_argument("--batch-size", type=int, default=32, help="individual reviews per encoder microbatch")
    p.add_argument("--shard-queries", type=int, default=16)
    p.add_argument("--score-chunk", type=int, default=16)
    return p


def main(argv=None):
    try:
        args = parser_for().parse_args(argv)
        ge.libs(); ge.offline()
        if args.command == "self-test": return self_test()
        from prepare_nov20_replay import clean
        for name in ("data_dir", "e5_run", "seal_dir", "run_dir"):
            require(getattr(args, name) is not None, 2); setattr(args, name, clean(getattr(args, name)))
        require(min(args.batch_size, args.shard_queries, args.score_chunk) > 0, 2)
        for source in (args.data_dir, args.e5_run, args.seal_dir):
            require(args.run_dir != source and source not in args.run_dir.parents
                and args.run_dir not in source.parents, 2)
        if args.run_dir.exists() and not (args.run_dir/"prepared.json").exists():
            require(not any(args.run_dir.iterdir()), 4)
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=4): run(args)
        return 0
    except KeyboardInterrupt: emit(interrupted=1); return 130
    except Exception as e:
        code = getattr(e, "code", 1); emit(error_code=code); return code


def self_test():
    import copy
    import types
    from unittest.mock import patch
    from gpu_late_fusion import load_extra, source_rrf
    checks = 0
    def fails(fn, code=7):
        try: fn()
        except Exception as e: require(getattr(e, "code", None) == code, 7)
        else: require(False, 7)
    class Tokenizer:
        cls_token_id = 101; sep_token_id = 102; pad_token_id = 0
        def __call__(self, texts, **kwargs):
            return {"input_ids": [[11, 12] if t == "query: " else [int(v)+200 for v in t.split()] for t in texts]}
    rows = [{"query_id": f"synthetic_{i}", "reviews": [{"text": " ".join(str(k) for k in range(j*1000, j*1000+600))}
        for j in range(5)]} for i in range(3)]
    tok = Tokenizer(); tokens = review_tokens(tok, rows)
    require(tokens["ids"].shape == (15, 512) and tokens["mask"].sum() == 15*512
        and (tokens["ids"][:, 0] == 101).all() and (tokens["ids"][:, -1] == 102).all()
        and tokens["ids"][0, 3] == 200 and tokens["ids"][0, -2] == 799
        and [int(v) for v in tokens["ids"][:5, 3]] == [200, 1200, 2200, 3200, 4200]); checks += 1
    short = [{"reviews": [{"text": "1 2"} for _ in range(5)]}]
    t = review_tokens(tok, short); require((t["mask"].sum(1) == 6).all()
        and (t["ids"][:, 6:] == 0).all() and (t["mask"][:, 6:] == 0).all()); checks += 1
    fails(lambda: review_tokens(tok, [{"reviews": short[0]["reviews"][:4]}]), 3); checks += 1
    class Model(ge.torch.nn.Module):
        def __init__(self): super().__init__(); self.config = types.SimpleNamespace(hidden_size=3)
        def forward(self, input_ids, attention_mask):
            x = input_ids.float()
            return types.SimpleNamespace(last_hidden_state=ge.torch.stack((ge.torch.ones_like(x), x/10000, (x % 13)/13), -1))
    model = Model(); device = ge.torch.device("cpu")
    encoded = ge.encode(model, t, device, 2, "fp32")
    require(np.isfinite(encoded).all() and np.allclose(np.linalg.norm(encoded, axis=1), 1)); checks += 1
    # Padding must not change the masked pooling result.
    t2 = {k: v.copy() for k, v in t.items()}; t2["ids"][:, 6:] = 9999
    require(np.array_equal(encoded, ge.encode(model, t2, device, 2, "fp32"))); checks += 1
    rng = np.random.default_rng(42)
    products = adapter.unit(rng.normal(size=(24, 3)).astype(np.float32))
    queries = adapter.unit(rng.normal(size=(2, 5, 3)).astype(np.float32))
    pool = np.tile(np.arange(12, dtype=np.int32), (2, 1)); pool[:, -1] = -1
    cos = np.einsum("brd,bkd->bkr", queries, products[np.where(pool >= 0, pool, 0)])
    expected = {"mean": cos.mean(2), "max": cos.max(2), "mean_top3": np.sort(cos, axis=2)[:, :, -3:].mean(2), "median": np.median(cos, axis=2)}
    for policy in POLICIES:
        s = review_scores(pool, queries, products, policy, 1)
        require(np.allclose(s[pool >= 0], expected[policy][pool >= 0]) and np.isneginf(s[pool < 0]).all())
    mean_cos = adapter.pool_scores(pool, queries.mean(1), products, 1)
    require(np.allclose(review_scores(pool, queries, products, "mean")[pool >= 0], mean_cos[pool >= 0])); checks += 1
    trials, best, accepted = select_policy(pool, queries, products, np.array([0, 0]), 1., 1)
    require(len(trials) == 4 and not accepted and best in trials); checks += 1
    identical = np.repeat(queries[:, :1], 5, axis=1)
    trials, best, _ = select_policy(pool, identical, products, np.array([0, 0]), -1., 1)
    require(best["policy"] == "mean"); checks += 1
    with tempfile.TemporaryDirectory(prefix="e5_review_synthetic_") as temporary:
        root = Path(temporary); seal = root/"seal"; seal.mkdir(); run_dir = root/"run"; run_dir.mkdir()
        for split in ("dev", "test"): save_arrays(seal/f"pool_{split}.npz", pool=pool)
        key = {"plan_sha256": digest(PLAN_FILE), "code_hashes": code_hashes(), "seal_fingerprint": "synthetic-seal",
            "e5_fingerprint": "synthetic-e5", "pool_fingerprint": "synthetic-pool", "products_vector_sha256": "synthetic-products",
            "data_hashes": {"catalog.json": "c", "train_gold.json": "g", "test_queries.json": "t"}, "precision": "fp32"}
        opts = argparse.Namespace(command="dev", run_dir=run_dir, seal_dir=seal, e5_run=root/"unused_model",
            shard_queries=2, batch_size=3, precision="fp32")
        initialize(opts, key)
        bundle = {"key": key, "ids": [r["query_id"] for r in rows], "rows": rows, "products": products}
        with contextlib.redirect_stdout(io.StringIO()):
            v = encode_reviews(opts, bundle, device, Model, Tokenizer)
            # Complete resume must neither tokenize nor load a model.
            resumed = encode_reviews(opts, bundle, device, lambda: require(False), lambda: require(False))
        require(np.array_equal(v, resumed)); checks += 1
        path = run_dir/"shards/dev/000000_000002.npz"; proof = path.with_suffix(".json")
        old = path.read_bytes(); path.write_bytes(old+b"tamper")
        fails(lambda: encode_reviews(opts, bundle, device, Model, Tokenizer)); path.write_bytes(old); checks += 1
        bad = {**bundle, "ids": list(reversed(bundle["ids"]))}
        fails(lambda: encode_reviews(opts, bad, device, Model, Tokenizer)); checks += 1
        # Simulate preemption in the write/receipt gap: re-encode only that orphan.
        proof.unlink()
        with contextlib.redirect_stdout(io.StringIO()): recovered = encode_reviews(opts, bundle, device, Model, Tokenizer)
        require(np.array_equal(v, recovered)); checks += 1
        scores = review_scores(pool, queries, products, "median")
        for split in ("dev", "test"):
            export(root/f"{split}_scores.npz", pool, scores, ["synthetic_a", "synthetic_b"], key, "median")
        metas = [load_extra(root/f"{split}_scores.npz", ["synthetic_a", "synthetic_b"], key["data_hashes"])[2] for split in ("dev", "test")]
        require(metas[0] == metas[1] and metas[0]["checkpoint_sha256"] == e5.WEIGHTS_SHA
            and json.loads(metas[0]["scoring_config_json"]) == scoring_config(key, "median")); checks += 1
        require(np.isfinite(source_rrf(pool, scores)).all() and (source_rrf(pool, scores)[pool < 0] == 0).all()); checks += 1
        fails(lambda: load_extra(root/"dev_scores.npz", ["wrong", "synthetic_b"], key["data_hashes"])); checks += 1
        # Stale run key and changed code/plan cannot reuse prepared artifacts.
        initialize(opts, key)
        fails(lambda: initialize(opts, {**key, "precision": "fp16"})); checks += 1
        # Entire dev->accepted test path, with ONLY fabricated data/mock encoder.
        stage = root/"stages"; stage.mkdir()
        stage_args = argparse.Namespace(**{**vars(opts), "run_dir": stage, "device": "cpu", "score_chunk": 1})
        fake_bundle = {"key": key, "ids": bundle["ids"][:2], "rows": rows[:2], "pool": pool,
            "products": products, "old_dev": queries.mean(1), "labels": np.array([0, 1])}
        with patch(__name__+".inputs", return_value=fake_bundle), \
             patch.object(e5, "load_model", return_value=Model()), \
             patch.object(e5, "tokenizer_for", return_value=Tokenizer()), \
             patch(__name__+".pool_recall", side_effect=[.5105, 1., .5, .5, .5]), \
             contextlib.redirect_stdout(io.StringIO()):
            run(stage_args)
        chosen = load_selection(stage_args, key)
        require(chosen["accepted"] is True and chosen["policy"] == "mean"); checks += 1
        stage_args.command = "test"
        with patch(__name__+".inputs", return_value=fake_bundle), \
             patch.object(e5, "load_model", return_value=Model()), \
             patch.object(e5, "tokenizer_for", return_value=Tokenizer()), contextlib.redirect_stdout(io.StringIO()):
            run(stage_args)
        with np.load(stage/"dev_scores.npz", allow_pickle=False) as d, np.load(stage/"test_scores.npz", allow_pickle=False) as t:
            require(str(d["scoring_config_json"]) == str(t["scoring_config_json"])
                and str(t["checkpoint_sha256"]) == e5.WEIGHTS_SHA)
        checks += 1
        # Rejected experiments stop before input loading or model construction.
        rejected = copy.deepcopy(chosen)
        rejected.update(accepted=False, rejected=True, best_pool_recall_at_10=.5105,
            trials=[{"policy": p, "pool_recall_at_10": .5105} for p in POLICIES])
        rejected.pop("fingerprint"); rejected["fingerprint"] = signature(rejected)
        atomic_json(stage/"selection.json", rejected)
        with patch(__name__+".inputs", side_effect=lambda *_: require(False)):
            fails(lambda: run(stage_args), 4)
        checks += 1
    plan(); emit(self_test_passed=1, checks=checks)
    return 0


if __name__ == "__main__": sys.exit(main())
