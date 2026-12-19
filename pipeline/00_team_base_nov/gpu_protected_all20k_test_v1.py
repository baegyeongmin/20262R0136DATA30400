"""Final all20k TEST inference, eligibility is fixed refit, NOT held-out DEV gain.

run --train-dir D --train-completion-sha H --terminal PT --terminal-sha H
 --reference-receipt-sha H --private-inputs HIST --warm-state PT --warm-sha H
 --anchors NPY --anchors-sha H --public-dir D --parent-manifest J
 --parent-selection J --anchor-derivation J --authorization J --authorization-sha H
 --predeclaration J --predeclaration-sha H --decision J --decision-sha H
 --run-dir NEW --max-seconds 3000 --gpus 2

Full2000 former-DEV engineering score parity after terminal625 and BEFORE any
TEST hash/decode. Same native505 historical760e tokens; original9ff9 F32 anchors,
F32 full catalog dot in query32 chunks. No training, .generate, TEST labels or
quality metrics. Seven output config/scalar/data values copied from the final
refit's reference unchanged. No fallback if parity/resources/provenance fail.
"""
from __future__ import annotations
import argparse, ast, hashlib, importlib.util, json, math, os, sys, tempfile, time
from pathlib import Path
from types import SimpleNamespace
PROCESS_START = time.monotonic()
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
TRAIN = ("gpu_protected_all20k_final_v1.py", "d8e284478e56dd755167dd6daefa06cb572ea8b1639b63980351365b63d62410")
CORE = ("gpu_large_warm_lora_v1.py", "1203c0440bc9c8c36861c37ee96e906817aff4a903ed13851d41e1601d179d6c")
PAIR_MATH = ("gpu_protected_warm_objective_pair_v1.py", "b426980e1ccbb0533996c343cc217e9f74cf1d3828a08a97160a9fd3d6c0aabb")
LEGACY = ("gpu_catalog_large_b_test_export_v1.py", "9112ceed2945cf7ed7d1e84d8174c626bc1b3bc293f9763c11a2ce8b66529712")
DELEGATION_SHA = "b202f0be14b07726ef1c384cb027d089c677456817ec854f702e385b2a4569a4"
PREDECLARATION_SHA = "9795c8f52d70bdb815538a6cbe564d179d52ec7bb7886e6789a4186e7657b069"
ELIGIBILITY = "fixed_final_refit_no_heldout_selection"
CHILD_MAX_CAP, OUTER_CAP = 3000, 3600
NDEV, NTEST, WIDTH, DIM, CATALOG = 2000, 19858, 600, 1024, 50000
SCHEMA = {"pool", "scores", "query_ids", "checkpoint_sha256", "model_sha256", "scoring_config_json", "data_hashes_json"}
DATA_HASHES = {"catalog.json": "8862de3da0ad211eae04beff4dfeecabbc4ba68a346e014b63670bb9362f440d",
    "train_gold.json": "8802f520f524f430ab796fc15ab14bb6acc6f6d0c414573faf5258798df4c80c"}
CONFIG = {"kind": "protected_all20k_test_v1", "version": 1, "eligibility": ELIGIBILITY,
    "train_rows": 20000, "updates": 625, "former_dev_labels_used_in_training": True,
    "former_audit_labels_used_in_training": True, "heldout_dev_available": False, "selected_by_dev": False,
    "core_sha256": CORE[1], "pair_math_sha256": PAIR_MATH[1], "legacy_helpers_sha256": LEGACY[1],
    "delegated_by_sha256": DELEGATION_SHA, "predeclaration_sha256": PREDECLARATION_SHA,
    "query_packing": "original_1203_505", "gpu_count": 2, "encode_batch": 64, "score_rows": 32,
    "anchor_dtype": "float32_no_renormalization", "precision": "fp16_autocast_fp32_pool_and_score",
    "engineering_reference_rows": 2000, "parity_tolerance": 0.0001, "test_rows": 19858, "pool_width": 600,
    "profile_steps": 3, "forecast_factor": 1.5, "reserve_seconds": 900, "child_seconds": 3000, "outer_seconds": 3600,
    "training": False, "test_labels_used": False, "quality_metrics_computed": False, "csv_created": False, "public_submission": False}


class Error(Exception):
    def __init__(self, code=7): self.code = code
def need(v, code=7):
    if not v: raise Error(code)
def canonical(v): return json.dumps(v, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
def signature(v): return hashlib.sha256(canonical(v)).hexdigest()
def valid_sha(v): return type(v) is str and len(v) == 64 and all(c in "0123456789abcdef" for c in v)
def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""): h.update(block)
    return h.hexdigest()
def record(path):
    p = Path(path); need(p.is_file() and not any(x.is_symlink() for x in (p, *p.parents)), 3)
    return {"sha256": sha(p), "size": p.stat().st_size}
def verify(path, digest):
    need(valid_sha(digest), 2); r = record(path); need(r["sha256"] == digest); return r
def read(path):
    need(Path(path).stat().st_size <= 8 << 20, 3)
    return json.loads(Path(path).read_text(encoding="utf-8-sig"), parse_constant=lambda _: need(False, 6))
def subset(body, expected):
    need(type(body) is type(expected))
    if type(expected) is dict:
        for k, v in expected.items(): need(k in body); subset(body[k], v)
    elif type(expected) is list:
        need(len(body) == len(expected))
        for a, b in zip(body, expected): subset(a, b)
    else: need(body == expected)
def emit(**v):
    need(all(type(x) in (int, float) and math.isfinite(x) for x in v.values()), 6)
    print(json.dumps(v, sort_keys=True, allow_nan=False), flush=True)
def write_json(path, value):
    with Path(path).open("xb") as f: f.write(canonical(value) + b"\n"); f.flush(); os.fsync(f.fileno())
    return record(path)
def load_module(pair, alias):
    path = ROOT / pair[0]; verify(path, pair[1]); spec = importlib.util.spec_from_file_location(alias, path)
    mod = importlib.util.module_from_spec(spec); sys.modules[alias] = mod; spec.loader.exec_module(mod); verify(path, pair[1]); return mod
class Clock:
    def __init__(self, cap=CHILD_MAX_CAP):
        need(type(cap) in (int, float) and cap == CHILD_MAX_CAP, 2); self.cap = cap; self.start = PROCESS_START
    def remaining(self): return self.cap - (time.monotonic() - self.start)
    def check(self): need(self.remaining() > 0, 4)


def check_release(d, inputs, own):
    subset(d, {"version": 1, "kind": "protected_all20k_test_release_v1", "signed_by": "PM",
        "created_by": "/root/night_package_finalizer", "delegated_by_sha256": DELEGATION_SHA,
        "eligibility": ELIGIBILITY, "source_sha256": own, "train_source_sha256": TRAIN[1], "predeclaration_sha256": PREDECLARATION_SHA,
        "train_rows": 20000, "updates": 625, "former_dev_labels_used_in_training": True,
        "former_audit_labels_used_in_training": True, "heldout_dev_available": False, "selected_by_dev": False,
        "slot": "large", "index": 10, "weight": 2.0, "offset": 30, "tree": "original_public_tree", "configurations": 1,
        "allow_test_inference": True, "allow_one_public_submission": True, "test_labels_used": False, "training": False})
    for key in ("completion", "terminal", "reference_receipt", "reference_scores"):
        need(d[key + "_sha256"] == inputs[key]["sha256"])


def check_training(comp, frozen, reference_receipt, inputs, train):
    subset(comp, {"kind": "protected_all20k_final_complete_v1", "version": 1, "complete": True, "source_sha256": TRAIN[1],
        "predeclaration_sha256": PREDECLARATION_SHA, "delegated_by_sha256": DELEGATION_SHA,
        "dev_labels_used_for_training": True, "audit_labels_used_for_training": True, "heldout_validation": False,
        "quality_computed": False, "dev_or_audit_metric_selection": False, "test_labels_used": False, "test_data_read": False, "terminal_only": True})
    identity = comp["identity"]; subset(identity, {"source_sha256": TRAIN[1], "protocol": train.CONFIG,
        "dev_labels_used_for_training": True, "audit_labels_used_for_training": True, "heldout_validation": False, "test_labels_used": False})
    for key, digest in (("warm_state", "4a57d5327132021533fc3cb80d70c5e2ebf4105595ed4a844873ee46b933bb12"),
        ("anchors", "9ff9d9f555c8d74ed11b27fef235d4de79578a8c3c749ee7604e13425f6b15c7"),
        ("protected_adapter", "f7771b448d120a1135db03d0e88b8bf8d4d121b3f78cb9f9d5bbbe2755d5a5a4"),
        ("protected_completion", "7f549c85f595dd21856ec2752d42a25f075f7329c21582b4d1fc923d1f5fe76e"),
        ("authorization", DELEGATION_SHA), ("predeclaration", PREDECLARATION_SHA)):
        need(identity["inputs"][key]["sha256"] == digest)
    need(identity["inputs"]["plan"]["sha256"] == comp["plan_sha256"])
    need(comp["terminal_adapter"] == inputs["terminal"] == comp["files"]["terminal_adapter.pt"])
    need(comp["model_frozen"] == inputs["model_frozen"] == comp["files"]["model_frozen.json"])
    need(comp["reference_receipt"] == inputs["reference_receipt"] == comp["files"]["reference_receipt.json"])
    stats = comp["stats"]; subset(stats, {"applied": 625, "unique_train_rows": 20000, "bank_positions": 256})
    need(type(stats["attempted"]) is int and type(stats["skipped"]) is int and stats["skipped"] >= 0 and stats["attempted"] == 625 + stats["skipped"])
    subset(frozen, {"identity_sha256": signature(identity), "terminal_adapter": inputs["terminal"], "stats": stats,
        "engineering_reference_created": False, "test_used": False, "terminal_only": True, "dev_or_audit_metric_selection": False})
    subset(reference_receipt, {"kind": "protected_all20k_engineering_reference_v1", "version": 1,
        "source_sha256": TRAIN[1], "identity_sha256": signature(identity), "model_frozen": inputs["model_frozen"],
        "file": inputs["reference_scores"], "checkpoint_sha256": inputs["terminal"]["sha256"],
        "model_sha256": comp["model_sha256"], "scoring_config_sha256": comp["model_sha256"], "rows": NDEV, "pool_width": WIDTH,
        "engineering_only": True, "quality_computed": False, "heldout_validation": False,
        "dev_labels_used_for_training": True, "audit_labels_used_for_training": True, "test_labels_used": False, "complete": True})
    need(comp["files"]["engineering_dev_scores.npz"] == inputs["reference_scores"])
    need(comp["checkpoint_sha256"] == inputs["terminal"]["sha256"])


def training_contract():
    need(valid_sha(TRAIN[1]), 3); path = ROOT / TRAIN[0]; verify(path, TRAIN[1])
    names = {"HELPER", "CORE", "PREPARER", "COMPANION", "SUPPLEMENT_PREPARER", "PREDECLARATION_SHA", "DELEGATION_SHA",
        "PREPARED_SHA", "PROTECTED_ADAPTER_SHA", "PROTECTED_COMPLETION_SHA", "MINED_FIT_SHA", "MINING_PROOF_SHA",
        "PROTECTED_DEV_SCORES_SHA", "NATIVE_DEV_POOL_SHA", "CONFIG"}
    nodes = []
    for n in ast.parse(path.read_text(encoding="utf-8-sig")).body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) and n.targets[0].id in names: nodes.append(n)
        elif isinstance(n, ast.FunctionDef) and n.name == "scoring_config": nodes.append(n)
    scope = {"__builtins__": {}}; exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), scope)
    need(names <= set(scope) and callable(scope.get("scoring_config")), 3); verify(path, TRAIN[1])
    return SimpleNamespace(**{k: v for k, v in scope.items() if k != "__builtins__"})


def validate_tokens(np, ids, mask, rows):
    need(ids.dtype == np.int32 and mask.dtype == np.uint8 and ids.shape == mask.shape == (rows, 512), 6)
    need(np.isin(mask, [0, 1]).all() and (mask[:, 1:] <= mask[:, :-1]).all(), 6)
    lengths = mask.sum(1).astype(np.int64); need(((lengths >= 4) & (lengths <= 509)).all(), 6)
    need((ids[:, 0] == 101).all() and (ids[:, 1:3] == np.array([23032, 1024])).all(), 6)
    need((ids[np.arange(rows), lengths - 1] == 102).all() and (ids[mask == 0] == 0).all(), 6)


def test_after_parity(legacy, proof, root, manifest, inputs, np):
    check_parity(proof)
    def load():
        for name in ("tokens_test.npz", "pool_test.npz", "order.npz"):
            r = manifest["files"][name]; inputs[name] = verify(root / name, r["sha256"]); need(inputs[name] == r)
        adapter = SimpleNamespace(validate_native=lambda ids, mask, shape, prefix: validate_tokens(np, ids, mask, shape[0]))
        return legacy.load_test(root, manifest, adapter)
    return legacy.after_parity(proof, load)


def check_parity(proof):
    subset(proof, {"rows": 2000, "tolerance": 0.0001, "all_rows_verified": True, "test_opened": False})
    value = proof["max_abs_score"]
    need(type(value) is float and math.isfinite(value) and 0 <= value <= 0.0001, 6)


def run(a):
    need(valid_sha(TRAIN[1]), 3); need(a.gpus == 2 and a.max_seconds == CHILD_MAX_CAP, 2)
    clock = Clock(a.max_seconds); own = sha(__file__); start = time.perf_counter()
    train = training_contract(); c = load_module(CORE, "_all20k_test_warm_core")
    math_core = load_module(PAIR_MATH, "_all20k_fixed_score_math"); legacy = load_module(LEGACY, "_all20k_historical_test_helpers")
    np, torch = c.np, c.torch; root = Path(a.private_inputs); out = Path(a.run_dir); need(not out.exists(), 4)
    paths = {"completion": Path(a.train_dir) / "completion.json", "model_frozen": Path(a.train_dir) / "model_frozen.json",
        "terminal": Path(a.terminal), "reference_receipt": Path(a.train_dir) / "reference_receipt.json",
        "reference_scores": Path(a.train_dir) / "engineering_dev_scores.npz", "decision": Path(a.decision),
        "authorization": Path(a.authorization), "predeclaration": Path(a.predeclaration)}
    inputs = {k: verify(paths[k], digest) for k, digest in (("completion", a.train_completion_sha), ("terminal", a.terminal_sha),
        ("reference_receipt", a.reference_receipt_sha), ("decision", a.decision_sha), ("authorization", DELEGATION_SHA), ("predeclaration", PREDECLARATION_SHA))}
    need(a.authorization_sha == DELEGATION_SHA and a.predeclaration_sha == PREDECLARATION_SHA)
    declaration = read(paths["predeclaration"]); subset(declaration, {"kind": "protected_all20k_final_predeclaration_v1",
        "signed_by": "PM", "created_by": "/root/night_package_finalizer", "delegated_by_sha256": DELEGATION_SHA})
    comp, rr = read(paths["completion"]), read(paths["reference_receipt"])
    inputs["model_frozen"] = verify(paths["model_frozen"], comp["model_frozen"]["sha256"])
    inputs["reference_scores"] = verify(paths["reference_scores"], rr["file"]["sha256"]); need(inputs["reference_scores"] == rr["file"])
    check_release(read(paths["decision"]), inputs, own)
    check_training(comp, read(paths["model_frozen"]), rr, inputs, train)
    inputs["warm_state"] = verify(a.warm_state, c.WARM_SHA); inputs["anchors"] = verify(a.anchors, c.ANCHORS_SHA)
    need(inputs["warm_state"]["size"] == c.WARM_SIZE and inputs["anchors"]["size"] == c.ANCHORS_SIZE)
    c.check_parent_proofs(a)
    inputs["parent_proofs"] = {name: verify(getattr(a, name), digest) for name, digest in c.PARENT_PROOFS.items()}
    inputs["public_assets"] = {name: verify(Path(a.public_dir) / name, digest) for name, digest in c.SMALL.items()}
    inputs["input_manifest"] = verify(root / "input_manifest.json", legacy.INPUT_MANIFEST_SHA)
    manifest = read(root / "input_manifest.json"); need(manifest["audit_included"] is False and manifest["provided_data_only"] is True)
    # TEST bytes deliberately excluded until durable former-DEV engineering parity.
    for name in ("tokens_dev.npz", "pool_dev.npz"):
        r = manifest["files"][name]; inputs[name] = verify(root / name, r["sha256"]); need(inputs[name] == r)
    with np.load(paths["reference_scores"], allow_pickle=False) as z:
        need(set(z.files) == SCHEMA); reference = {k: z[k].copy() for k in z.files}
    check_reference(reference, rr, comp, train, c, np, legacy)
    with np.load(root / "pool_dev.npz", allow_pickle=False) as z:
        need(np.array_equal(z["pool"], reference["pool"]) and np.array_equal(z["query_ids"].astype(str), reference["query_ids"].astype(str)))
    with np.load(root / "tokens_dev.npz", allow_pickle=False) as z:
        ids, mask = z["ids"].copy(), z["mask"].copy(); need(np.array_equal(z["query_ids"].astype(str), reference["query_ids"].astype(str)))
    validate_tokens(np, ids, mask, NDEV)
    need(torch.cuda.is_available() and torch.cuda.device_count() == 2 and all("T4" in torch.cuda.get_device_name(i) for i in range(2)), 5)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False; torch.use_deterministic_algorithms(True); c.seed_all()
    device = torch.device("cuda:0"); model, prefix = c.load_warm(a, device); need(prefix == [23032, 1024]); c.inject_lora(model)
    model = torch.nn.DataParallel(model, device_ids=[0, 1]); adapter = torch.load(a.terminal, map_location="cpu", weights_only=True)
    need(type(adapter) is dict and len(adapter) == 96 and all(bool(torch.isfinite(v).all()) for v in adapter.values()), 6)
    c.load_adapter(model, adapter); model.requires_grad_(False); model.eval()
    anchors = np.load(a.anchors, mmap_mode="r", allow_pickle=False)
    need(anchors.dtype == np.float32 and anchors.shape == (CATALOG, DIM), 6)
    anchors = torch.as_tensor(np.asarray(anchors), device=device).clone().detach()
    def encode(x, m):
        clock.check()
        with torch.no_grad(): return c.encode_rows(model, {"ids": x, "mask": m}, np.arange(len(x)), device, clock)
    def score(q, pool): return math_core.score_pool(c, q, anchors, pool, clock)
    out.mkdir(parents=True); hash_seconds = float(time.perf_counter() - start)
    identity = {"source_sha256": own, "train_source_sha256": TRAIN[1], "protocol": CONFIG, "inputs": dict(inputs),
        "eligibility": ELIGIBILITY, "heldout_dev_available": False, "former_dev_labels_used_in_training": True,
        "model_sha256": str(reference["model_sha256"]), "checkpoint_sha256": a.terminal_sha,
        "test_records_metadata_only": {k: manifest["files"][k] for k in ("tokens_test.npz", "pool_test.npz", "order.npz")}}
    ident = signature(identity); write_json(out / "identity.json", identity)
    profile = {"encode64": [], "score64": []}
    for _ in range(3):
        torch.cuda.synchronize(); began = time.perf_counter(); q = encode(ids[:64], mask[:64]); torch.cuda.synchronize(); profile["encode64"].append(float(time.perf_counter() - began))
        began = time.perf_counter(); score(q, reference["pool"][:64]); torch.cuda.synchronize(); profile["score64"].append(float(time.perf_counter() - began))
    tmp = out / ".io_profile.npz"; began = time.perf_counter(); legacy.write_npz(tmp, scores=np.zeros((256, 600), np.float32)); record(tmp); tmp.unlink()
    budget = legacy.forecast(profile, hash_seconds, float(time.perf_counter() - began), clock.remaining())
    write_json(out / "profile.json", {**budget, "identity_sha256": ident, "engineering_profile_only": True}); emit(stage=1, admitted=int(budget["admitted"])); need(budget["admitted"], 4)
    parity = legacy.dev_parity(score(encode(ids, mask), reference["pool"]), reference["scores"], reference["pool"])
    parity_rec = write_json(out / "engineering_parity.json", {**parity, "identity_sha256": ident,
        "reference_scores": inputs["reference_scores"], "heldout_dev_available": False, "quality_metrics_computed": False})
    emit(stage=2, engineering_parity_passed=1, max_abs_score=parity["max_abs_score"])
    ids, mask, pool, qids = test_after_parity(legacy, parity, root, manifest, inputs, np)
    values, shards = legacy.run_shards(encode, score, ids, mask, pool, out, ident, clock)
    for k, path in paths.items(): need(record(path) == inputs[k])
    for name in ("tokens_dev.npz", "pool_dev.npz", "tokens_test.npz", "pool_test.npz", "order.npz"):
        need(record(root / name) == inputs[name])
    need(record(root / "input_manifest.json") == inputs["input_manifest"])
    need(record(a.warm_state) == inputs["warm_state"] and record(a.anchors) == inputs["anchors"])
    for name, r in inputs["public_assets"].items(): need(record(Path(a.public_dir) / name) == r)
    for name, r in inputs["parent_proofs"].items(): need(record(getattr(a, name)) == r)
    for pair in (TRAIN, CORE, PAIR_MATH, LEGACY): verify(ROOT / pair[0], pair[1])
    current = c.adapter_state(model); need(set(current) == set(adapter) and all(torch.equal(current[k], v) for k, v in adapter.items()))
    need(sha(__file__) == own); clock.check()
    file_rec = legacy.write_npz(out / "test_pool_scores.npz", pool=pool, scores=values, query_ids=qids,
        **{k: reference[k] for k in ("checkpoint_sha256", "model_sha256", "scoring_config_json", "data_hashes_json")})
    write_json(out / "test_receipt.json", {"version": 1, "kind": "protected_all20k_test_receipt_v1", "complete": True,
        "source_sha256": own, "split": "test", "identity": identity, "identity_sha256": ident, "inputs": inputs,
        "protocol": CONFIG, "file": file_rec, "engineering_parity": parity_rec, "shards": shards,
        "model_sha256": str(reference["model_sha256"]), "checkpoint_sha256": a.terminal_sha,
        "scoring_config_byte_identical_to_reference": True, "rows": NTEST, "pool_width": WIDTH,
        "eligibility": ELIGIBILITY, "heldout_dev_available": False, "quality_metrics_computed": False,
        "training": False, "test_labels_used": False, "csv_created": False, "public_submission": False})
    emit(stage=4, complete=1, rows=NTEST)


def check_reference(reference, receipt, completion, train, core, np, legacy):
    need(set(reference) == SCHEMA)
    args = SimpleNamespace(plan_sha=completion["plan_sha256"], supplement_sha=completion["identity"]["inputs"]["supplement_manifest"]["sha256"])
    expected = train.scoring_config(TRAIN[1], args, completion["terminal_adapter"]["sha256"], core)
    need(str(reference["scoring_config_json"]).encode() == canonical(expected))
    need(str(reference["model_sha256"]) == signature(expected) == receipt["model_sha256"])
    need(str(reference["checkpoint_sha256"]) == completion["terminal_adapter"]["sha256"] == receipt["checkpoint_sha256"])
    need(str(reference["data_hashes_json"]).encode() == canonical(DATA_HASHES))
    pool, scores, ids = reference["pool"], reference["scores"], reference["query_ids"]
    legacy.validate_pool(pool, NDEV, WIDTH, CATALOG)
    need(scores.dtype == np.float32 and scores.shape == pool.shape and np.isfinite(scores[pool >= 0]).all() and np.isneginf(scores[pool < 0]).all(), 6)
    need(ids.shape == (NDEV,) and legacy.legacy_signature(ids.astype(str).tolist()) == "3547803978fc48748779dcfdd15e8b571be9aafb78514822caa9ac3a03fcf2a6")


def self_test():
    import numpy as np
    legacy = load_module(LEGACY, "_all20k_test_fake_legacy")
    count = 0
    def ok(v):
        nonlocal count
        need(v, 99); count += 1
    def fail(fn):
        nonlocal count
        try: fn()
        except Exception as e: need(type(getattr(e, "code", None)) is int, 99)
        else: need(False, 99)
        count += 1
    inputs = {k: {"sha256": hashlib.sha256(k.encode()).hexdigest(), "size": 123} for k in ("completion", "terminal", "reference_receipt", "reference_scores")}
    d = {"version": 1, "kind": "protected_all20k_test_release_v1", "signed_by": "PM", "created_by": "/root/night_package_finalizer",
        "delegated_by_sha256": DELEGATION_SHA, "eligibility": ELIGIBILITY, "source_sha256": "a" * 64,
        "train_source_sha256": TRAIN[1], "predeclaration_sha256": PREDECLARATION_SHA, "train_rows": 20000, "updates": 625,
        "former_dev_labels_used_in_training": True, "former_audit_labels_used_in_training": True,
        "heldout_dev_available": False, "selected_by_dev": False, "slot": "large", "index": 10, "weight": 2.0,
        "offset": 30, "tree": "original_public_tree", "configurations": 1, "allow_test_inference": True,
        "allow_one_public_submission": True, "test_labels_used": False, "training": False,
        **{k + "_sha256": r["sha256"] for k, r in inputs.items()}}
    check_release(d, inputs, "a" * 64); ok(True)
    for k, v in (("heldout_dev_available", True), ("former_audit_labels_used_in_training", False), ("updates", 624),
        ("selected_by_dev", True), ("weight", 2), ("tree", "lambda"), ("allow_test_inference", False)):
        fail(lambda k=k, v=v: check_release({**d, k: v}, inputs, "a" * 64))
    train = training_contract(); core = SimpleNamespace(MODEL="intfloat/e5-large-v2", REVISION="f169b11e22de13617baa190a028a32f3493550b6",
        WARM_SHA="4a57d5327132021533fc3cb80d70c5e2ebf4105595ed4a844873ee46b933bb12",
        ANCHORS_SHA="9ff9d9f555c8d74ed11b27fef235d4de79578a8c3c749ee7604e13425f6b15c7")
    r = lambda h: {"sha256": h, "size": 123}
    inputs.update(model_frozen=r("1" * 64))
    original = {"warm_state": r(core.WARM_SHA), "anchors": r(core.ANCHORS_SHA), "protected_adapter": r(train.PROTECTED_ADAPTER_SHA),
        "protected_completion": r(train.PROTECTED_COMPLETION_SHA), "authorization": r(DELEGATION_SHA), "predeclaration": r(PREDECLARATION_SHA),
        "plan": r("2" * 64), "supplement_manifest": r("3" * 64)}
    identity = {"source_sha256": TRAIN[1], "protocol": train.CONFIG, "inputs": original,
        "dev_labels_used_for_training": True, "audit_labels_used_for_training": True, "heldout_validation": False, "test_labels_used": False}
    stats = {"applied": 625, "unique_train_rows": 20000, "bank_positions": 256, "attempted": 627, "skipped": 2}
    cfg = train.scoring_config(TRAIN[1], SimpleNamespace(plan_sha="2" * 64, supplement_sha="3" * 64), inputs["terminal"]["sha256"], core)
    frozen = {"identity_sha256": signature(identity), "terminal_adapter": inputs["terminal"], "stats": stats,
        "engineering_reference_created": False, "test_used": False, "terminal_only": True, "dev_or_audit_metric_selection": False}
    comp = {"kind": "protected_all20k_final_complete_v1", "version": 1, "complete": True, "source_sha256": TRAIN[1],
        "predeclaration_sha256": PREDECLARATION_SHA, "delegated_by_sha256": DELEGATION_SHA,
        "dev_labels_used_for_training": True, "audit_labels_used_for_training": True, "heldout_validation": False,
        "quality_computed": False, "dev_or_audit_metric_selection": False, "test_labels_used": False, "test_data_read": False,
        "terminal_only": True, "identity": identity, "plan_sha256": "2" * 64, "stats": stats,
        "terminal_adapter": inputs["terminal"], "model_frozen": inputs["model_frozen"], "reference_receipt": inputs["reference_receipt"],
        "model_sha256": signature(cfg), "checkpoint_sha256": inputs["terminal"]["sha256"],
        "files": {"terminal_adapter.pt": inputs["terminal"], "model_frozen.json": inputs["model_frozen"],
            "reference_receipt.json": inputs["reference_receipt"], "engineering_dev_scores.npz": inputs["reference_scores"]}}
    rr = {"kind": "protected_all20k_engineering_reference_v1", "version": 1, "source_sha256": TRAIN[1],
        "identity_sha256": signature(identity), "model_frozen": inputs["model_frozen"], "file": inputs["reference_scores"],
        "checkpoint_sha256": inputs["terminal"]["sha256"], "model_sha256": signature(cfg), "scoring_config_sha256": signature(cfg),
        "rows": NDEV, "pool_width": WIDTH, "engineering_only": True, "quality_computed": False, "heldout_validation": False,
        "dev_labels_used_for_training": True, "audit_labels_used_for_training": True, "test_labels_used": False, "complete": True}
    check_training(comp, frozen, rr, inputs, train); ok(True)
    for patch in ({"heldout_validation": True}, {"quality_computed": True}, {"dev_or_audit_metric_selection": True}):
        fail(lambda patch=patch: check_training({**comp, **patch}, frozen, rr, inputs, train))
    fail(lambda: check_training(comp, {**frozen, "engineering_reference_created": True}, rr, inputs, train))
    ok(cfg["training_rows"] == 20000 and cfg["updates"] == 625 and cfg["heldout_validation"] is False)
    ids = np.zeros((2, 512), np.int32); mask = np.zeros((2, 512), np.uint8)
    ids[:, :5] = [101, 23032, 1024, 100, 102]; mask[:, :5] = 1
    validate_tokens(np, ids, mask, 2); ok(True)
    bad = mask.copy(); bad[0, 2] = 0; fail(lambda: validate_tokens(np, ids, bad, 2))
    bad_ids = ids.copy(); bad_ids[:, 1] = 100; fail(lambda: validate_tokens(np, bad_ids, mask, 2))
    proof = {"rows": 2000, "tolerance": 0.0001, "all_rows_verified": True, "test_opened": False, "max_abs_score": 0.0}
    check_parity(proof); ok(True)
    calls = []; fake = SimpleNamespace(after_parity=lambda p, fn: calls.append("passed") or fn(), load_test=lambda *a: calls.append("decoded") or 42)
    for patch in ({"max_abs_score": float("nan")}, {"max_abs_score": .001}, {"max_abs_score": -1.}, {"test_opened": True}):
        fail(lambda patch=patch: test_after_parity(fake, {**proof, **patch}, Path("nonexistent_fake"), {}, {}, np))
    ok(calls == [])
    with tempfile.TemporaryDirectory(prefix="all20k_parity_fake_") as td:
        root = Path(td); files = {}
        for n in ("tokens_test.npz", "pool_test.npz", "order.npz"):
            (root / n).write_bytes(b"opaque-fake"); files[n] = record(root / n)
        recs = {}; ok(test_after_parity(fake, proof, root, {"files": files}, recs, np) == 42)
        ok(calls == ["passed", "decoded"] and recs == files)
    profile = {"encode64": [10., 1., 2.], "score64": [10., 1., 2.]}
    ok(legacy.forecast(profile, 1., .01, 3000, dev=2, test=4)["admitted"])
    ok(not legacy.forecast(profile, 1., .01, 1, dev=2, test=4)["admitted"])
    value = np.array([[.1, .2, -np.inf], [.3, .4, .5]], np.float32); pool = np.array([[0, 1, -1], [2, 3, 4]], np.int32)
    ok(legacy.dev_parity(value.copy(), value, pool, rows=2)["max_abs_score"] == 0.0)
    bad = value.copy(); bad[0, 0] += .001; fail(lambda: legacy.dev_parity(bad, value, pool, rows=2))
    emit(self_test=1, checks=count, actual_data=0, model_assets=0, network=0, gpu=0)


def main(argv=None):
    class Parser(argparse.ArgumentParser):
        def error(self, message): raise Error(2)
    try:
        p = Parser(description=__doc__); sub = p.add_subparsers(dest="command", required=True); sub.add_parser("self-test")
        r = sub.add_parser("run")
        for k in ("train-dir", "train-completion-sha", "terminal", "terminal-sha", "reference-receipt-sha", "private-inputs",
            "warm-state", "warm-sha", "anchors", "anchors-sha", "public-dir", "parent-manifest", "parent-selection", "anchor-derivation",
            "authorization", "authorization-sha", "predeclaration", "predeclaration-sha", "decision", "decision-sha", "run-dir"):
            r.add_argument("--" + k, required=True)
        r.add_argument("--max-seconds", type=float, default=3000.); r.add_argument("--gpus", type=int, choices=(2,), default=2)
        a = p.parse_args(argv); self_test() if a.command == "self-test" else run(a); return 0
    except Exception as e:
        code = getattr(e, "code", 8); code = code if type(code) is int and 0 < code <= 99 else 8; emit(error=code); return code


if __name__ == "__main__": raise SystemExit(main())
