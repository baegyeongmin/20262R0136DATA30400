"""Conditional TEST inference for the accepted own-warm Large LoRA (slot "large"). No training, no new tokenization.

    python gpu_large_warm_lora_test_v1.py run --private-inputs D --prepared-dir P --prepared-sha SHA --preparer CODE \
        --preparer-sha SHA --warm-state W --warm-sha SHA --anchors A --anchors-sha SHA --public-dir PUB \
        --parent-manifest J --parent-selection J --anchor-derivation J --large-run RUN --completion-sha SHA \
        --replacement-result R --replacement-result-sha SHA --decision D --decision-sha SHA \
        --selection S --selection-sha SHA [--ltr-result L --ltr-result-sha SHA] --run-dir OUT [--max-seconds 7200] [--gpus 2]
    python -B gpu_large_warm_lora_test_v1.py self-test     (CPU, tiny fabricated BERT/arrays; no data/assets/GPU)

Model assembly is the pinned core gpu_large_warm_lora_v1.py 1203c044 (imported by path after a SHA check):
load_warm (meta BertModel, strict mmap warm 4a57, eager), DataParallel(gpus), inject_lora, load_adapter(strict, the
accepted adapter_terminal.pt), encode_rows (micro 8, fp16 autocast, FP32 masked mean, L2), pack_505.
Warm 4a57 / anchors 9ff9 come from the OLD private kernel source pure30101/data304-large-query-20261123/2 mount (paths
passed in, read-only; never copied). No fallback dataset.
Gates, all before ANY TEST array is opened:
 1. Hashes: sources, warm/anchors/5 public assets/3 parent proofs, the accepted run (completion == --completion-sha,
    dev_receipt, dev_scores, adapter), the replace_incumbent_large_v1 dd731aed result (winner large_warm_lora,
    strict gain > 1493, bound to this completion/adapter and decision), the shared PM decision, the PM global
    selection 637b3ff4 (and, if supplied, the LTR result: terminal500 must win the earliest-tie global rule), the
    historical private inputs manifest 56d7ba8b and its tokens_dev/tokens_test/pool_test/order records.
 2. ALL 2000 historical DEV 505 tokens (tokens_dev.npz ids/mask) == pack_505(current prepared DEV) bit for bit.
 3. DEV re-encoding parity with the accepted export: query embeddings and native-600 scores max |diff| <= 1e-4
    (predeclared, same T4 eager fp16), pads -inf in both. Any drift refuses.
Then TEST: tokens_test.npz (int32 ids/uint8 mask [19858,512]) and pool_test.npz [19858,600] with query_ids ==
order.npz test_ids; resumable 256-row shards (npz + receipt with identity SHA, rows, record; EOF = all shards);
scores = q @ anchors gathered on the native pool, pads -inf, the same 32-row chunks as the DEV export. Final
test_pool_scores.npz (standard extra schema) + test_receipt.json LAST. Bounded --max-seconds <= 7200.
Errors: 2 CLI, 3 missing, 4 budget/overwrite, 5 resources, 6 non-finite/parity drift, 7 integrity/gate.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, math, os, sys, time
from pathlib import Path
import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
CORE = ("gpu_large_warm_lora_v1.py", "1203c0440bc9c8c36861c37ee96e906817aff4a903ed13851d41e1601d179d6c")
ADAPTER_SOURCE = "dd731aed27848267e1c3a307226dc7b3fd92d7949914fdd330d8f7ffd9e478f5"
SELECTION_SHA = "637b3ff407e2ad782eed2bdf59ebceecf78eeb629f643396db5b1ebbc33960e5"
PLAN_SHA = "3e079dbf0d0ee5b599581bcfbe092e9057691c2afe69f55c56e22b0355fe79f8"
RECIPE_SHA = "724eadcb46fa99fa2767a29fff5fa5199ac8c4cddd01001bccada7ad974b6009"
INPUT_MANIFEST_SHA = "56d7ba8bad7f88a61b785dc4349f5d6cd487d26a7147c750f47eba698ace3d65"
TEST_ORDER_LEGACY_SHA = "4928c4b1b8f612ed5adbe796791225faf82cbc9f4b5caa599c40274ae0bfe437"
TEST_POOL_LEGACY_SHA = "074d226a64094f788853b7f9f7bba9b69404264cd2012b09475ab9baf4ff92b1"
PARENT_HITS, NDEV, NTEST, WIDTH, LENGTH, DIM = 1493, 2000, 19858, 600, 512, 1024
SHARD, CHUNK, TOL, MAX_SECONDS = 256, 32, 1e-4, 7200
NAME, CANDIDATE, KERNEL = "large_warm_lora", "terminal500", "pure30101/data304-large-warm-lora-20261125"
INPUT_FILES = ("tokens_dev.npz", "tokens_test.npz", "pool_test.npz", "order.npz")


def load_core():
    path = ROOT / CORE[0]; data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != CORE[1]: raise SystemExit(json.dumps({"error_code": 7}))
    spec = importlib.util.spec_from_file_location("frozen_large_core", path); m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m; spec.loader.exec_module(m)
    if hashlib.sha256(path.read_bytes()).hexdigest() != CORE[1]: raise SystemExit(json.dumps({"error_code": 7}))
    return m


core = load_core()
Error, need, sha, record, read, signature, emit = core.Error, core.need, core.sha, core.record, core.read, core.signature, core.emit
torch = core.torch


def valid_sha(v): return type(v) is str and len(v) == 64 and all(c in "0123456789abcdef" for c in v)


def verify(path, expected, size=None):
    p = Path(path); need(p.is_file(), 3); r = record(p); need(r["sha256"] == expected and (size is None or r["size"] == size)); return r


def legacy_pool_hash(pool):  # == replay_incumbent_test_v1.legacy_pool_hash (row-streamed json.dumps(pool.tolist(), sort_keys=True))
    h = hashlib.sha256(); h.update(b"[")
    for i, row in enumerate(pool):
        if i: h.update(b", ")
        h.update(json.dumps(row.tolist(), sort_keys=True).encode())
    h.update(b"]"); return h.hexdigest()


# ---------------------------------------------------------------- gates (pure, testable)
def check_gate(result, result_sha, decision, decision_sha, completion, completion_sha, adapter_sha, selection, ltr=None):
    """Accepted DEV fixed replacement + the shared decision + the PM global single-slot rule."""
    need(result["kind"] == "large_fixed_replacement_dev_v1" and result["source_sha256"] == ADAPTER_SOURCE and result["slot"] == "large")
    need(result["recipe_sha256"] == RECIPE_SHA and result["plan_sha256"] == PLAN_SHA and result["parent_hits"] == PARENT_HITS)
    d = result["decision"]; need(d["winner"] == NAME and d["strict_gain"] is True and type(result["new_hits"]) is int and result["new_hits"] > PARENT_HITS)
    need(result["decision_sha256"] == decision_sha and result["test_used"] is False and result["dev_metrics_read"] is False)
    need(result["inputs"]["run/completion.json"]["sha256"] == completion_sha and result["inputs"]["run/adapter_terminal.pt"]["sha256"] == adapter_sha)
    need(decision.get("kind") == "large_fixed_replacement_decision_v1" and decision.get("signed_by") == "PM" and decision.get("slot") == "large")
    need(decision.get("candidate") == CANDIDATE and decision.get("completion_sha256") == completion_sha and decision.get("allow_quality_release") is True)
    need(decision.get("source_sha256") == CORE[1] and decision.get("plan_sha256") == PLAN_SHA and decision.get("test_used") is False)
    need(type(decision.get("kernel")) is str and decision["kernel"].rsplit("/", 1)[0] == KERNEL)
    need(completion["adapter_sha256"] == adapter_sha and completion["updates"] == 500 and completion["test_used"] is False)
    need(selection["kind"] == "nov25_predeclared_final_candidate_selection_v1" and selection["signed_by"] == "PM" and selection["parent_hits"] == PARENT_HITS)
    need(selection["candidates_in_tie_order"] == ["parent", CANDIDATE, "baseline312", "candidate354"] and selection["no_automatic_two_slot_combination"] is True)
    need(selection["new_final_quality_seen"] is False and selection["test_used"] is False and selection["parent_recipe_sha256"] == RECIPE_SHA)
    compared = False
    if ltr is not None:  # earliest-tie order: terminal500 precedes both LTR candidates, so LTR must be strictly lower to lose
        need(ltr["kind"] == "ltr_fixed_replacement_dev_v1" and ltr["parent_hits"] == PARENT_HITS)
        need(max(ltr["candidate_hits"].values()) <= result["new_hits"]); compared = True
    return {"new_hits": result["new_hits"], "ltr_compared": compared, "global_rule": selection["rule"]}


def token_parity(historical, packed):
    """Historical tokens_dev (ids/mask) == pack_505(current prepared DEV): every row, bit for bit."""
    ids, mask = historical["ids"], historical["mask"]
    need(ids.shape == mask.shape == packed["ids"].shape == (len(packed["ids"]), LENGTH))
    need(np.array_equal(ids.astype(np.int64), packed["ids"].astype(np.int64)) and np.array_equal(mask.astype(np.int64), packed["mask"].astype(np.int64)), 6)
    return {"rows": int(len(ids)), "bit_equal": True}


def score_pool(q, anchors, pool):
    """The DEV export arithmetic: 32-row chunks, q.float() @ anchors.float().T, gather on the native pool, pads -inf."""
    out = []
    for start in range(0, len(q), CHUNK):
        part = q[start:start + CHUNK]; scores = part.float() @ anchors.float().T
        ids = torch.as_tensor(pool[start:start + len(part)], device=q.device).long()
        values = scores.gather(1, ids.clamp_min(0)); values.masked_fill_(ids < 0, -torch.inf); out.append(values.cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def dev_parity(q, scores, export, pool):
    """Re-encoded DEV vs the accepted export: |embedding diff| and |score diff| <= TOL, identical pads."""
    ref_q, ref_s = export["query_embeddings"], export["scores"]; need(np.array_equal(export["pool"], pool))
    need(ref_q.shape == q.shape and ref_s.shape == scores.shape)
    valid = pool >= 0; need(bool(np.isneginf(scores[~valid]).all() and np.isneginf(ref_s[~valid]).all()), 6)
    dq = float(np.abs(q.astype(np.float64) - ref_q.astype(np.float64)).max()); ds = float(np.abs(scores[valid].astype(np.float64) - ref_s[valid].astype(np.float64)).max())
    need(math.isfinite(dq) and math.isfinite(ds) and dq <= TOL and ds <= TOL, 6)
    return {"max_abs_embedding": dq, "max_abs_score": ds, "tolerance": TOL}


def run_shards(encode, ids, mask, pool, anchors, out, identity_sha, clock):
    """Resumable 256-row shards: shard_XXX.npz then shard_XXX.json (identity, rows, record). Verified on resume."""
    out = Path(out); shards = out / "shards"; shards.mkdir(parents=True, exist_ok=True); n = len(ids); total = -(-n // SHARD)
    done = 0
    for i in range(total):
        a, b = i * SHARD, min(n, (i + 1) * SHARD); npz, proof = shards / ("shard_%03d.npz" % i), shards / ("shard_%03d.json" % i)
        if proof.exists():
            p = read(proof); need(p["identity_sha256"] == identity_sha and p["rows"] == [a, b] and p["file"] == record(npz)); done += 1; continue
        if npz.exists(): npz.unlink()  # partial shard without receipt: recompute
        clock.check()
        q = encode(ids[a:b], mask[a:b]); need(q.shape == (b - a, anchors.shape[1]) and bool(torch.isfinite(q).all()), 6)
        s = score_pool(q, anchors, pool[a:b]); valid = pool[a:b] >= 0
        need(bool(np.isfinite(s[valid]).all() and np.isneginf(s[~valid]).all()), 6)
        core.atomic_npz(npz, query_embeddings=q.cpu().numpy().astype(np.float32), scores=s)
        core.atomic_json(proof, {"identity_sha256": identity_sha, "rows": [a, b], "file": record(npz)}); done += 1
        emit(test_shards_done=done, test_shards_total=total, elapsed=round(clock.elapsed(), 1))
    return total


def assemble(out, n, identity_sha):
    shards = Path(out) / "shards"; total = -(-n // SHARD); qs, ss = [], []
    for i in range(total):
        p = read(shards / ("shard_%03d.json" % i)); need(p["identity_sha256"] == identity_sha and p["file"] == record(shards / ("shard_%03d.npz" % i)))
        with np.load(shards / ("shard_%03d.npz" % i), allow_pickle=False) as z: qs.append(z["query_embeddings"]); ss.append(z["scores"])
    need(not (shards / ("shard_%03d.json" % total)).exists())  # EOF: no extra shard
    q, s = np.concatenate(qs), np.concatenate(ss); need(len(q) == len(s) == n); return q, s


# ---------------------------------------------------------------- actual run (Kaggle)
def run(args):
    need(0 < args.max_seconds <= MAX_SECONDS and torch.cuda.is_available() and torch.cuda.device_count() >= args.gpus, 5)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    torch.set_num_threads(4); torch.backends.cuda.matmul.allow_tf32 = False; core.seed_all()
    clock = core.Deadline(args.max_seconds); device = torch.device("cuda:0")
    for v in (args.prepared_sha, args.preparer_sha, args.completion_sha, args.replacement_result_sha, args.decision_sha, args.selection_sha): need(valid_sha(v), 2)
    need((args.ltr_result is None) == (args.ltr_result_sha is None), 2)
    # 1. hashes and gates
    records = {"core": verify(ROOT / CORE[0], CORE[1]), "selection": verify(args.selection, SELECTION_SHA)}
    need(args.selection_sha == SELECTION_SHA, 7)
    run_dir = Path(args.large_run)
    records["completion.json"] = verify(run_dir / "completion.json", args.completion_sha); completion = read(run_dir / "completion.json")
    records["dev_receipt.json"] = verify(run_dir / "dev_receipt.json", completion["dev_receipt_sha256"]); receipt = read(run_dir / "dev_receipt.json")
    need(receipt["identity"] == signature(completion["identity"]) and receipt["adapter_sha256"] == completion["adapter_sha256"])
    records["dev_scores.npz"] = verify(run_dir / "dev_scores.npz", receipt["file"]["sha256"], receipt["file"]["size"])
    records["adapter_terminal.pt"] = verify(run_dir / "adapter_terminal.pt", completion["adapter_sha256"])
    records["result.json"] = verify(args.replacement_result, args.replacement_result_sha)
    records["decision.json"] = verify(args.decision, args.decision_sha)
    ltr = None
    if args.ltr_result: records["ltr_result.json"] = verify(args.ltr_result, args.ltr_result_sha); ltr = read(args.ltr_result)
    gate = check_gate(read(args.replacement_result), args.replacement_result_sha, read(args.decision), args.decision_sha, completion,
        args.completion_sha, completion["adapter_sha256"], read(args.selection), ltr)
    identity = completion["identity"]
    need(identity["code_sha256"] == CORE[1] and identity["plan_sha256"] == PLAN_SHA and identity["prepared_sha256"] == args.prepared_sha
        and identity["preparer_sha256"] == args.preparer_sha and identity["warm_sha256"] == args.warm_sha and identity["anchors_sha256"] == args.anchors_sha)
    need(identity["gpus"] == args.gpus and identity["precision"] == "fp16" and identity["attention"] == "eager")
    parent = core.check_parent_proofs(args); need(parent == core.PARENT_PROOFS)  # all 3 proofs, old /2 origin
    pi = Path(args.private_inputs); records["input_manifest.json"] = verify(pi / "input_manifest.json", INPUT_MANIFEST_SHA)
    manifest = read(pi / "input_manifest.json")
    for n in INPUT_FILES: records[n] = verify(pi / n, manifest["files"][n]["sha256"], manifest["files"][n]["size"])
    # 2. model (old kernel mount paths, read-only) + accepted adapter
    model, prefix = core.load_warm(args, device)
    model = core.nn.DataParallel(model, device_ids=list(range(args.gpus))) if args.gpus > 1 else model
    core.inject_lora(core.base_model(model)); core.load_adapter(model, torch.load(run_dir / "adapter_terminal.pt", map_location="cpu", weights_only=True))
    model.eval(); need(identity["prefix_ids"] == prefix)
    anchors_np = np.load(args.anchors, mmap_mode="r", allow_pickle=False); need(anchors_np.shape == (50000, DIM) and anchors_np.dtype == np.float32, 6)
    anchors = torch.tensor(np.asarray(anchors_np), device=device); del anchors_np
    def encode(ids, mask):
        packed = {"ids": np.asarray(ids), "mask": np.asarray(mask)}
        return core.encode_rows(model, packed, np.arange(len(ids)), device, clock)
    # 3. DEV token + embedding/score parity
    preparer = core.import_preparer(args.preparer, args.preparer_sha)
    dev = preparer.load_prepared(args.prepared_dir, args.prepared_sha, sections=("dev",))["dev"]
    packed = core.pack_505(dev["input_ids"], dev["attention_mask"], prefix)
    with np.load(pi / "tokens_dev.npz", allow_pickle=False) as z: need(set(z.files) == {"ids", "mask", "query_ids"}, 3); hist = {"ids": z["ids"], "mask": z["mask"]}
    tokens = token_parity(hist, packed); del hist
    with np.load(run_dir / "dev_scores.npz", allow_pickle=False) as z: export = {k: z[k] for k in ("pool", "scores", "query_embeddings", "checkpoint_sha256", "model_sha256", "scoring_config_json")}
    need(str(export["checkpoint_sha256"]) == completion["adapter_sha256"])
    dq = torch.cat([encode(packed["ids"][a:a + 64], packed["mask"][a:a + 64]) for a in range(0, NDEV, 64)])
    parity = dev_parity(dq.cpu().numpy(), score_pool(dq, anchors, export["pool"]), export, export["pool"]); del dq
    emit(dev_token_parity=1, dev_max_abs_embedding=parity["max_abs_embedding"], dev_max_abs_score=parity["max_abs_score"])
    # 4. TEST (opened only now)
    with np.load(pi / "order.npz", allow_pickle=False) as z: test_ids = z["test_ids"].astype(str)
    need(test_ids.shape == (NTEST,) and signature(test_ids.tolist()) == TEST_ORDER_LEGACY_SHA)
    with np.load(pi / "tokens_test.npz", allow_pickle=False) as z:
        need(set(z.files) == {"ids", "mask", "query_ids"}, 3); ids, mask = z["ids"], z["mask"]; need(z["query_ids"].astype(str).tolist() == test_ids.tolist())
    need(ids.shape == mask.shape == (NTEST, LENGTH) and np.isin(mask, [0, 1]).all() and bool((mask.sum(1) >= 4).all()))
    need(bool((ids[:, 0] == 101).all() and (ids[:, 1:3] == prefix).all()))  # [CLS] + "query: " as pack_505
    with np.load(pi / "pool_test.npz", allow_pickle=False) as z:
        need(set(z.files) == {"pool", "query_ids"}, 3); pool = z["pool"].astype(np.int32); need(z["query_ids"].astype(str).tolist() == test_ids.tolist())
    need(pool.shape == (NTEST, WIDTH) and legacy_pool_hash(pool) == TEST_POOL_LEGACY_SHA and bool(((pool >= -1) & (pool < 50000)).all()))
    out = Path(args.run_dir); state = {"version": 1, "kind": "large_warm_lora_test_v1", "source_sha256": sha(__file__), "inputs": records,
        "gate": gate, "dev_token_parity": tokens, "dev_parity": parity, "gpus": args.gpus, "devices": [torch.cuda.get_device_name(i) for i in range(args.gpus)],
        "torch": torch.__version__, "cuda": torch.version.cuda, "shard_rows": SHARD, "chunk_rows": CHUNK, "tolerance": TOL}
    identity_sha = signature({k: v for k, v in state.items() if k != "dev_parity"})
    out.mkdir(parents=True, exist_ok=True)
    if (out / "identity.json").exists(): need(read(out / "identity.json")["identity_sha256"] == identity_sha)
    else: need(not any(out.iterdir()), 4); core.atomic_json(out / "identity.json", {"identity_sha256": identity_sha, **state})
    need(not (out / "test_receipt.json").exists(), 4)
    try: run_shards(encode, ids, mask, pool, anchors, out, identity_sha, clock)
    except core.BudgetStop: emit(budget_stop=1); raise Error(4)
    q, scores = assemble(out, NTEST, identity_sha)
    publish(out, pool, scores, test_ids, export, manifest["data_hashes"], state, identity_sha, records, lambda: [verify(p, r["sha256"]) for p, r in
        ((ROOT / CORE[0], records["core"]), (run_dir / "adapter_terminal.pt", records["adapter_terminal.pt"]), (pi / "tokens_test.npz", records["tokens_test.npz"]),
         (pi / "pool_test.npz", records["pool_test.npz"]), (args.replacement_result, records["result.json"]), (args.decision, records["decision.json"]))])


def publish(out, pool, scores, test_ids, export, data_hashes, state, identity_sha, records, rehash):
    """Standard extra-score schema (pool/scores/query_ids/checkpoint/model/config/data hashes) + receipt LAST."""
    out = Path(out); need(not (out / "test_pool_scores.npz").exists() and not (out / "test_receipt.json").exists(), 4)
    model_sha = str(export["model_sha256"]); config = {**json.loads(str(export["scoring_config_json"])), "split": "test", "test_tokens": "historical_tokens_test_505"}
    rehash()
    core.atomic_npz(out / "test_pool_scores.npz", pool=pool.astype(np.int32), scores=scores.astype(np.float32), query_ids=np.asarray(test_ids),
        checkpoint_sha256=np.array(model_sha), model_sha256=np.array(model_sha), adapter_sha256=np.array(str(export["checkpoint_sha256"])),
        scoring_config_json=np.array(json.dumps(config, sort_keys=True)), data_hashes_json=np.array(json.dumps(data_hashes, sort_keys=True)))
    core.atomic_json(out / "test_receipt.json", {**state, "identity_sha256": identity_sha, "file": record(out / "test_pool_scores.npz"),
        "rows": int(len(pool)), "model_sha256": model_sha, "adapter_sha256": str(export["checkpoint_sha256"]), "complete": True,
        "csv_created": False, "public_submission": False, "test_labels_used": False, "training": False})
    emit(test_complete=1, rows=int(len(pool)))


# ---------------------------------------------------------------- self-test (fabricated only)
def self_test():
    import tempfile
    from unittest import mock
    from transformers import BertConfig, BertModel
    torch.set_num_threads(1); core.seed_all(); checks = 0
    def check(ok):
        nonlocal checks
        need(ok, 99); checks += 1
    def fails(fn, code):
        nonlocal checks
        try: fn()
        except Error as e: need(e.code == code, 99)
        else: need(False, 99)
        checks += 1
    # tiny warm BERT + LoRA through the REAL core helpers; strict adapter load reproduces the export path
    cfg = BertConfig(vocab_size=200, hidden_size=16, num_hidden_layers=2, num_attention_heads=2, intermediate_size=32, max_position_embeddings=520, attn_implementation="eager")
    model = core.inject_lora(BertModel(cfg, add_pooling_layer=False).eval(), production=False)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n.endswith("lora_b"): p.normal_(0, .05)
    adapter = core.adapter_state(model)
    other = core.inject_lora(BertModel(cfg, add_pooling_layer=False).eval(), production=False); other.load_state_dict(model.state_dict()); core.load_adapter(other, adapter)
    fails(lambda: core.load_adapter(other, {k: v for k, v in adapter.items() if not k.endswith("lora_a")}), 7)
    rng = np.random.default_rng(3); prefix = [23032, 1024]
    content = rng.integers(110, 200, (6, 5, 192)).astype(np.int32); lengths = rng.integers(1, 192, (6, 5)); att = (np.arange(192) < lengths[..., None]).astype(np.uint8)
    content = np.where(att == 1, content, 0).astype(np.int32); content[0, 3:] = 0; att[0, 3:] = 0  # empty views
    packed = core.pack_505(content, att, [110, 111])  # vocab 200 stand-in for the real prefix
    check(token_parity({"ids": packed["ids"].copy(), "mask": packed["mask"].copy()}, packed)["bit_equal"])
    bad = packed["ids"].copy(); bad[2, 7] += 1; fails(lambda: token_parity({"ids": bad, "mask": packed["mask"]}, packed), 6)
    badm = packed["mask"].copy(); badm[1, -1] = 1; fails(lambda: token_parity({"ids": packed["ids"], "mask": badm}, packed), 6)
    cpu = torch.device("cpu"); anchors = torch.nn.functional.normalize(torch.randn(50, 16), dim=1)
    enc = lambda i, m: core.encode_rows(model, {"ids": np.asarray(i), "mask": np.asarray(m)}, np.arange(len(i)), cpu)
    q = enc(packed["ids"], packed["mask"]); q2 = core.encode_rows(other, packed, np.arange(6), cpu)
    check(torch.equal(q, q2))  # strict adapter load == source model
    pool = np.stack([rng.permutation(50)[:20] for _ in range(6)]).astype(np.int32); pool[0, -4:] = -1
    s = score_pool(q, anchors, pool); full = (q.float() @ anchors.float().T).numpy()
    check(np.isneginf(s[pool < 0]).all() and np.allclose(s[pool >= 0], np.take_along_axis(full, np.maximum(pool, 0), 1)[pool >= 0]))
    export = {"pool": pool, "scores": s.copy(), "query_embeddings": q.numpy().copy()}
    p = dev_parity(q.numpy(), s, export, pool); check(p["max_abs_score"] == 0. and p["tolerance"] == 1e-4)
    drift = q.numpy().copy(); drift[1, 0] += 2e-4; fails(lambda: dev_parity(drift, s, export, pool), 6)
    ds = s.copy(); ds[2, 0] += 2e-4; fails(lambda: dev_parity(q.numpy(), ds, export, pool), 6)
    dp = s.copy(); dp[0, -1] = 0.; fails(lambda: dev_parity(q.numpy(), dp, export, pool), 6)  # pad must stay -inf
    fails(lambda: dev_parity(q.numpy(), s, export, np.roll(pool, 1, 0)), 7)
    # gate
    comp_sha, adp, dec_sha, res_sha = "c" * 64, "a" * 64, "d" * 64, "r" * 64
    result = {"kind": "large_fixed_replacement_dev_v1", "source_sha256": ADAPTER_SOURCE, "slot": "large", "recipe_sha256": RECIPE_SHA, "plan_sha256": PLAN_SHA,
        "parent_hits": PARENT_HITS, "new_hits": 1501, "decision": {"winner": NAME, "strict_gain": True}, "decision_sha256": dec_sha, "test_used": False,
        "dev_metrics_read": False, "inputs": {"run/completion.json": {"sha256": comp_sha}, "run/adapter_terminal.pt": {"sha256": adp}}}
    decision = {"kind": "large_fixed_replacement_decision_v1", "signed_by": "PM", "slot": "large", "candidate": CANDIDATE, "completion_sha256": comp_sha,
        "allow_quality_release": True, "source_sha256": CORE[1], "plan_sha256": PLAN_SHA, "test_used": False, "kernel": KERNEL + "/6"}
    completion = {"adapter_sha256": adp, "updates": 500, "test_used": False}
    selection = read(ROOT / "PM_FINAL_CANDIDATE_SELECTION_20261125.json") if (ROOT / "PM_FINAL_CANDIDATE_SELECTION_20261125.json").is_file() else None
    check(selection is not None and sha(ROOT / "PM_FINAL_CANDIDATE_SELECTION_20261125.json") == SELECTION_SHA)  # real PM rule file (metadata)
    g = lambda **o: check_gate(o.get("result", result), res_sha, o.get("decision", decision), dec_sha, o.get("completion", completion), comp_sha, adp, o.get("selection", selection), o.get("ltr"))
    check(g()["new_hits"] == 1501 and g()["ltr_compared"] is False)
    ltr = {"kind": "ltr_fixed_replacement_dev_v1", "parent_hits": PARENT_HITS, "candidate_hits": {"baseline312": 1501, "candidate354": 1499}}
    check(g(ltr=ltr)["ltr_compared"] is True)  # tie at 1501: terminal500 is earlier in the PM order
    fails(lambda: g(ltr={**ltr, "candidate_hits": {"baseline312": 1490, "candidate354": 1502}}), 7)
    for bad in ({**result, "new_hits": 1493, "decision": {"winner": None, "strict_gain": False}}, {**result, "source_sha256": "0" * 64},
            {**result, "decision_sha256": "0" * 64}, {**result, "inputs": {**result["inputs"], "run/completion.json": {"sha256": "0" * 64}}},
            {**result, "inputs": {**result["inputs"], "run/adapter_terminal.pt": {"sha256": "0" * 64}}}, {**result, "test_used": True}):
        fails(lambda bad=bad: g(result=bad), 7)
    for k, v in (("candidate", "baseline312"), ("completion_sha256", "0" * 64), ("allow_quality_release", False), ("kernel", "x/6"), ("source_sha256", "0" * 64)):
        fails(lambda k=k, v=v: g(decision={**decision, k: v}), 7)
    fails(lambda: g(selection={**selection, "new_final_quality_seen": True}), 7)
    fails(lambda: g(completion={**completion, "adapter_sha256": "0" * 64}), 7)
    # resumable shards, budget stop, corruption, identity change, EOF, publish
    ids = np.tile(packed["ids"], (100, 1))[:600]; mask = np.tile(packed["mask"], (100, 1))[:600]
    tpool = np.stack([rng.permutation(50)[:20] for _ in range(600)]).astype(np.int32); tpool[5, -3:] = -1
    with mock.patch.object(sys.modules[__name__], "SHARD", 128), tempfile.TemporaryDirectory() as t:
        t = Path(t); calls = {"n": 0}
        class Stop(core.Deadline):
            def check(self):
                calls["n"] += 1
                if calls["n"] > 2: raise core.BudgetStop
        try: run_shards(enc, ids, mask, tpool, anchors, t / "a", "i" * 64, Stop(1e9))
        except core.BudgetStop: pass
        check(sorted(p.name for p in (t / "a/shards").iterdir()) == ["shard_000.json", "shard_000.npz", "shard_001.json", "shard_001.npz"])
        (t / "a/shards/shard_002.npz").write_bytes(b"partial")  # crash before its receipt
        check(run_shards(enc, ids, mask, tpool, anchors, t / "a", "i" * 64, core.Deadline(1e9)) == 5)
        qa, sa = assemble(t / "a", 600, "i" * 64)
        check(np.allclose(sa, score_pool(enc(ids, mask), anchors, tpool)) and np.isneginf(sa[5, -3:]).all())
        fails(lambda: run_shards(enc, ids, mask, tpool, anchors, t / "a", "j" * 64, core.Deadline(1e9)), 7)  # changed identity
        z = dict(np.load(t / "a/shards/shard_001.npz")); z["scores"][0, 0] += 1; core.atomic_npz(t / "a/shards/shard_001.npz", **z)
        fails(lambda: assemble(t / "a", 600, "i" * 64), 7)
        fails(lambda: run_shards(enc, ids, mask, tpool, anchors, t / "a", "i" * 64, core.Deadline(1e9)), 7)
        run_shards(enc, ids, mask, tpool, anchors, t / "b", "i" * 64, core.Deadline(1e9)); qb, sb = assemble(t / "b", 600, "i" * 64)
        (t / "b/shards/shard_005.json").write_text("{}"); fails(lambda: assemble(t / "b", 600, "i" * 64), 7); (t / "b/shards/shard_005.json").unlink()
        nanenc = lambda i, m: enc(i, m) * float("nan")
        fails(lambda: run_shards(nanenc, ids, mask, tpool, anchors, t / "c", "i" * 64, core.Deadline(1e9)), 6)
        exp = {"model_sha256": np.array("m" * 64), "checkpoint_sha256": np.array(adp), "scoring_config_json": np.array(json.dumps({"applied_updates": 500}))}
        rehashed = []
        publish(t / "b", tpool, sb, np.array(["q%d" % i for i in range(600)]), exp, {"test_queries.json": "x"}, {"version": 1}, "i" * 64, {}, lambda: rehashed.append(1))
        with np.load(t / "b/test_pool_scores.npz") as z:
            check(set(z.files) == {"pool", "scores", "query_ids", "checkpoint_sha256", "model_sha256", "adapter_sha256", "scoring_config_json", "data_hashes_json"})
            check(str(z["model_sha256"]) == str(z["checkpoint_sha256"]) == "m" * 64 and z["scores"].dtype == np.float32 and json.loads(str(z["scoring_config_json"]))["split"] == "test")
        check(read(t / "b/test_receipt.json")["complete"] is True and rehashed == [1])
        fails(lambda: publish(t / "b", tpool, sb, np.array([]), exp, {}, {}, "i" * 64, {}, lambda: None), 4)
    # run() ordering: DEV token parity and DEV re-encoding parity precede the FIRST decode of any TEST array
    import inspect
    body = inspect.getsource(run); first_test = min(body.index('pi / "order.npz", allow_pickle'), body.index('pi / "tokens_test.npz", allow_pickle'),
        body.index('pi / "pool_test.npz", allow_pickle'))
    check(body.index("token_parity(hist, packed)") < body.index("dev_parity(dq.cpu()") < first_test and body.index("check_gate(") < body.index("core.load_warm("))
    check(legacy_pool_hash(np.array([[1, -1], [2, 3]])) == hashlib.sha256(json.dumps([[1, -1], [2, 3]], sort_keys=True).encode()).hexdigest())
    emit(self_test_passed=1, checks=checks, provided_data_used=0, model_assets_used=0, gpu_used=0, network_used=0)
    return checks


class Parser(argparse.ArgumentParser):
    def error(self, message): raise Error(2)


def main(argv=None):
    try:
        p = Parser(description=__doc__); sub = p.add_subparsers(dest="command", required=True, parser_class=Parser); sub.add_parser("self-test")
        r = sub.add_parser("run")
        for f in ("private-inputs", "prepared-dir", "prepared-sha", "preparer", "preparer-sha", "warm-state", "warm-sha", "anchors", "anchors-sha", "public-dir",
                  "parent-manifest", "parent-selection", "anchor-derivation", "large-run", "completion-sha", "replacement-result", "replacement-result-sha",
                  "decision", "decision-sha", "selection", "selection-sha", "run-dir"):
            r.add_argument("--" + f, required=True)
        r.add_argument("--ltr-result"); r.add_argument("--ltr-result-sha")
        r.add_argument("--max-seconds", type=float, default=float(MAX_SECONDS)); r.add_argument("--gpus", type=int, choices=(1, 2), default=2)
        a = p.parse_args(argv)
        self_test() if a.command == "self-test" else run(a); return 0
    except KeyboardInterrupt: emit(error_code=130); return 130
    except Exception as e: emit(error_code=getattr(e, "code", 1) if type(getattr(e, "code", 1)) is int else 1); return getattr(e, "code", 1) if type(getattr(e, "code", 1)) is int else 1


if __name__ == "__main__": sys.exit(main())
