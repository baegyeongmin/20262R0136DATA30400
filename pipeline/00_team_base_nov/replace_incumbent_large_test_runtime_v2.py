"""Fixed-recipe conditional TEST publisher: replace ONLY the incumbent's Large term (weight 2).

    python -B replace_incumbent_large_test_v1.py self-test
    python -B replace_incumbent_large_test_v1.py run --root R \
        --dev-result DEV_OUT/result.json --dev-result-sha SHA \
        --test-dir TEST_EXPORT_DIR --test-receipt-sha SHA --test-child-sha SHA \
        --decision SHARED_PM_DECISION.json --decision-sha SHA \
        [--ltr-result LTR_OUT/result.json --ltr-result-sha SHA] --output-dir R/output/NEW

NumPy/stdlib only. No training, weight grid, model/weights/torch loading, API/network, or auto
submission. Reuses frozen replay_incumbent_test_v1.py (7629c54a) by path, the 4 AST-compiled
gpu_late_fusion.py (62393a88) pure math helpers (OFFSET=30), and the frozen common.submit CSV
writer dialect (UTF-8, standard csv.writer CRLF).
Coordinated directly with gpu_large_warm_lora_test_v1.py (760e6596) export/receipt ABI.

Strict fail-closed execution order:
 1. Hash-verify all frozen sources, Large plan (3e079dbf), PM_FINAL_CANDIDATE_SELECTION (637b3ff4),
    accepted fixed-DEV result (replace_incumbent_large_v1.py dd731aed, strict new_hits > 1493),
    optional LTR DEV result (global earliest-tie rule), the SAME shared PM decision JSON
    (kind large_fixed_replacement_decision_v1, SHA == dev_result.decision_sha256), child
    test_receipt.json + opaque test_pool_scores.npz record, and all 17 parent full12 TEST replay
    inputs BEFORE any array or new TEST score file is decoded.
 2. Create fresh output dir with attempt.json (complete=false, csv_written=false).
 3. Replay unmodified 12-term float32 ORDER parent ranking on TEST and verify 100% 19858x10 row
    AND exact byte-level SHA-256 parity against preserved CSV 6c08e34e BEFORE decoding
    test_pool_scores.npz.
 4. Decode and validate test_pool_scores.npz (exact 8 keys, query_ids == order.npz test_ids, native
    600 pool bitwise equal to original large TEST pool, finite float32 scores, -inf pads,
    checkpoint/model/adapter/data_hashes/scoring_config provenance), swap ONLY slot "large"
    (weight 2), and recompute the exact float32 ORDER sum (never parent - old + new).
 5. Re-hash every input and source, then atomically publish byte-identical 2025320605_final.csv and
    predictions.csv, anonymous replacement_test_top10.npz, and prediction_receipt.json LAST.

Errors: 2 CLI/path, 3 missing/schema, 4 exists, 6 non-finite/bounds, 7 integrity/gate/parity.
"""
from __future__ import annotations
import argparse
import ast
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
REPLAY = ("replay_incumbent_test_v1.py", "7629c54a668252736c43cdc79c08a492be54ed08fc1a07e521bb7dc75761aa44")
DEV_ADAPTER = ("replace_incumbent_large_v1.py", "dd731aed27848267e1c3a307226dc7b3fd92d7949914fdd330d8f7ffd9e478f5")
CORE = ("gpu_large_warm_lora_v1.py", "1203c0440bc9c8c36861c37ee96e906817aff4a903ed13851d41e1601d179d6c")
TEST_CORE = ("gpu_large_warm_lora_test_v1.py", "760e6596fb38a0ed6bb4ac9b1fe1e17a1a4156fd62b68585a6932902eb7e816c")
PLAN = ("PM_LARGE_WARM_LORA_PLAN_20261125.json", "3e079dbf0d0ee5b599581bcfbe092e9057691c2afe69f55c56e22b0355fe79f8")
SELECTION = ("PM_FINAL_CANDIDATE_SELECTION_20261125.json", "637b3ff407e2ad782eed2bdf59ebceecf78eeb629f643396db5b1ebbc33960e5")
INPUT_MANIFEST_SHA = "56d7ba8bad7f88a61b785dc4349f5d6cd487d26a7147c750f47eba698ace3d65"
KERNEL = "pure30101/data304-large-warm-lora-20261125"
SLOT, NAME, CANDIDATE, K, PARENT_HITS = "large", "large_warm_lora", "terminal500", 10, 1493
CSV_OFFICIAL, CSV_ALIAS, TOP10_FILE = "2025320605_final.csv", "predictions.csv", "replacement_test_top10.npz"
TEST_RECEIPT_NAME, TEST_SCORES_NAME = "test_receipt.json", "test_pool_scores.npz"
CORE_PINS = ("WARM_SHA", "ANCHORS_SHA", "PREPARER_SHA", "PARENT_KERNEL", "PARENT_PROOFS", "SMALL", "CONFIG", "MODEL", "REVISION")
EXPORT_KEYS = frozenset({
    "pool", "scores", "query_ids", "checkpoint_sha256", "model_sha256",
    "adapter_sha256", "scoring_config_json", "data_hashes_json",
})
STATE_IDENTITY_KEYS = (
    "version", "kind", "source_sha256", "inputs", "gate", "dev_token_parity",
    "gpus", "devices", "torch", "cuda", "shard_rows", "chunk_rows", "tolerance",
)


class _BootError(Exception):
    def __init__(self, code=7):
        self.code = code


def _boot_need(v, code=7):
    if not v:
        raise _BootError(code)


def valid_sha(v):
    return type(v) is str and len(v) == 64 and all(c in "0123456789abcdef" for c in v)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_replay():
    path = ROOT / REPLAY[0]
    _boot_need(path.is_file() and sha(path) == REPLAY[1], 7)
    spec = importlib.util.spec_from_file_location("frozen_incumbent_test_replay", path)
    _boot_need(spec is not None and spec.loader is not None, 7)
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    _boot_need(sha(path) == REPLAY[1], 7)
    return m


fr = load_replay()
Error, need = fr.Error, fr.need
ORDER, WEIGHTS = fr.ORDER, fr.WEIGHTS
canonical, fingerprint, signature = fr.canonical, fr.fingerprint, fr.legacy_signature
PARENT_REL = {k: v for k, v in fr.REL.items() if k != "plan"}
PARENT_PINS = {k: fr.PINS[k] for k in PARENT_REL}
RECIPE_SHA = PARENT_PINS["recipe"][0]
need(ORDER.index(SLOT) == 10 and ORDER[-1] == "continuation" and WEIGHTS[SLOT] == 2.0 and fr.SOURCE_WIDTHS[SLOT] == 600)


def verify(path, expected, size=None):
    p = Path(path)
    need(valid_sha(expected), 2)
    need(p.is_file() and not any(q.is_symlink() for q in (p, *p.parents)), 3)
    st = p.stat()
    need(sha(p) == expected and (size is None or st.st_size == size), 7)
    return {"name": p.name, "size": st.st_size, "sha256": expected}


def parse_json_str(raw):
    def bad_const(_):
        raise Error(6)
    try:
        obj = json.loads(raw, parse_constant=bad_const)
    except Error:
        raise
    except ValueError:
        raise Error(3)
    need(isinstance(obj, dict), 3)
    return obj


def read_json(path):
    try:
        raw = Path(path).read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError):
        raise Error(3)
    return parse_json_str(raw)


# ---------------------------------------------------------------- AST core/plan/selection/gate checks
def _literal(node):
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        left, right = _literal(node.left), _literal(node.right)
        need(type(left) is list and type(right) is int, 3)
        return left * right
    if isinstance(node, ast.Dict):
        return {_literal(k): _literal(v) for k, v in zip(node.keys, node.values)}
    if isinstance(node, ast.List):
        return [_literal(e) for e in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(_literal(e) for e in node.elts)
    return ast.literal_eval(node)


def core_constants(path):
    """Parse pinned gpu_large_warm_lora_v1.py constants via AST without importing torch."""
    verify(path, CORE[1])
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                names = [t.id] if isinstance(t, ast.Name) else [e.id for e in t.elts] if isinstance(t, ast.Tuple) else []
                vals = [node.value] if isinstance(t, ast.Name) else list(node.value.elts) if isinstance(node.value, ast.Tuple) else []
                for n, v in zip(names, vals):
                    if n in CORE_PINS:
                        out[n] = _literal(v)
    need(set(out) == set(CORE_PINS), 3)
    return out


def check_exact_types(obj, required):
    need(isinstance(obj, dict), 7)
    for k, v in required.items():
        need(k in obj and type(obj[k]) is type(v) and obj[k] == v, 7)


def check_plan(plan, core):
    f = plan.get("fusion")
    p = plan.get("parent")
    need(isinstance(f, dict) and isinstance(p, dict), 7)
    check_exact_types(plan, {
        "version": 1, "source_sha256": CORE[1], "protocol": core["CONFIG"],
        "test_used": False, "audit_used": False,
        "conditional_TEST_requires_completed_fixedfusion_gain_and_separate_reviewed_source": True,
    })
    check_exact_types(f, {
        "configurations": 1, "parent_hits_at10": PARENT_HITS,
        "accept_only_integer_hits_strictly_greater_than": PARENT_HITS,
        "queries": 2000, "recipe_sha256": RECIPE_SHA, "recipe_fingerprint": fr.RECIPE_FP,
    })
    check_exact_types(p, {
        "weights_sha256": core["WARM_SHA"], "anchors_sha256": core["ANCHORS_SHA"],
        "kernel": core["PARENT_KERNEL"],
    })
    need(valid_sha(plan.get("prepared_sha256")) and valid_sha(plan.get("native_dev_pool_sha256")), 7)
    return {"prepared_sha256": plan["prepared_sha256"], "native_dev_pool_sha256": plan["native_dev_pool_sha256"]}


def check_selection(sel):
    check_exact_types(sel, {
        "version": 1, "kind": "nov25_predeclared_final_candidate_selection_v1", "signed_by": "PM",
        "parent_recipe_sha256": RECIPE_SHA, "parent_hits": PARENT_HITS, "queries": 2000,
        "large_change": "single_large_slot_weight2",
        "candidates_in_tie_order": ["parent", CANDIDATE, "baseline312", "candidate354"],
        "all_other_terms_weights_and_float32_order_frozen": True,
        "no_automatic_two_slot_combination": True,
        "conditional_test_requires_selected_strict_gain_and_reviewed_source": True,
        "rule": "max_fixed_recipe_integer_hits_earliest_tie; adopt_only_strict_gain_over_parent",
        "public_score_used_to_tune": False, "test_used": False, "new_final_quality_seen": False,
    })


def check_dev_result(dev_res, core, ltr=None):
    """Gate accepted fixed-DEV result from replace_incumbent_large_v1.py (dd731aed) with strict >1493."""
    check_exact_types(dev_res, {
        "version": 1, "kind": "large_fixed_replacement_dev_v1",
        "source_sha256": DEV_ADAPTER[1], "recipe_sha256": RECIPE_SHA, "plan_sha256": PLAN[1],
        "slot": SLOT, "slot_weight": 2.0, "offset": 30, "term_order": list(ORDER),
        "sum_dtype": "float32", "full_recompute": True, "configurations": 1,
        "parent_hits": PARENT_HITS, "parent_top10_equals_cached_pack": True,
        "single_shared_decision": True, "dev_metrics_read": False,
        "standalone_dev_metrics_gate_used": False, "decision_inputs": ["parent_hits", "fused_new_hits"],
        "selection_biased_dev": True, "test_used": False, "audit_used": False,
        "weight_grid": False, "training": False, "csv_created": False,
    })
    new_hits = dev_res.get("new_hits")
    need(type(new_hits) is int and PARENT_HITS < new_hits <= 2000, 7)
    check_exact_types(dev_res.get("decision"), {
        "winner": NAME, "hits": new_hits, "parent_hits": PARENT_HITS, "strict_gain": True,
    })
    dev_decision_sha = dev_res.get("decision_sha256")
    need(valid_sha(dev_decision_sha), 7)
    inputs = dev_res.get("inputs")
    need(isinstance(inputs, dict), 7)
    extracted = {}
    for key in ("run/completion.json", "run/dev_receipt.json", "run/dev_scores.npz", "run/adapter_terminal.pt"):
        rec = inputs.get(key)
        need(isinstance(rec, dict) and valid_sha(rec.get("sha256")) and type(rec.get("size")) is int and rec["size"] > 0, 7)
        extracted[key] = rec["sha256"]
    ltr_compared = False
    if ltr is not None:
        check_exact_types(ltr, {
            "kind": "ltr_fixed_replacement_dev_v1", "parent_hits": PARENT_HITS,
            "recipe_sha256": RECIPE_SHA, "test_used": False,
        })
        ch = ltr.get("candidate_hits")
        need(isinstance(ch, dict) and set(ch) == {"baseline312", "candidate354"} and all(type(v) is int and 0 <= v <= 2000 for v in ch.values()), 7)
        # Earliest-tie order: terminal500 precedes baseline312/candidate354, so LTR must be <= new_hits.
        need(max(ch.values()) <= new_hits, 7)
        ltr_compared = True
    adapter_sha = extracted["run/adapter_terminal.pt"]
    model_sha = signature({"warm": core["WARM_SHA"], "adapter": adapter_sha, "config": core["CONFIG"]})
    return {
        "dev_hits": new_hits,
        "dev_decision_sha256": dev_decision_sha,
        "dev_completion_sha256": extracted["run/completion.json"],
        "dev_receipt_sha256": extracted["run/dev_receipt.json"],
        "dev_scores_sha256": extracted["run/dev_scores.npz"],
        "adapter_sha256": adapter_sha,
        "model_sha256": model_sha,
        "ltr_compared": ltr_compared,
    }


def check_decision(decision, decision_sha, lineage):
    """Shared PM decision ABI (EXACT same file/SHA as replace_incumbent_large_v1 dd731aed & gpu_large_warm_lora_test_v1)."""
    need(decision_sha == lineage["dev_decision_sha256"], 7)
    check_exact_types(decision, {
        "version": 1, "kind": "large_fixed_replacement_decision_v1", "signed_by": "PM",
        "slot": SLOT, "replacement_weight": 2, "candidate": CANDIDATE,
        "rule": "strictly_greater_than_parent", "parent_hits": PARENT_HITS,
        "recipe_sha256": RECIPE_SHA, "plan_sha256": PLAN[1], "source_sha256": CORE[1],
        "completion_sha256": lineage["dev_completion_sha256"],
        "metrics_seen_before_declaration": False, "test_used": False, "allow_quality_release": True,
    })
    kernel = decision.get("kernel")
    need(type(kernel) is str and "/" in kernel and kernel.rsplit("/", 1)[0] == KERNEL, 7)
    version = kernel.rsplit("/", 1)[1]
    need(version.isdigit() and not version.startswith("0"), 7)
    binding = decision.get("launch_binding_sha256")
    need(valid_sha(binding), 7)
    return {"kernel": kernel, "kernel_version": int(version), "launch_binding_sha256": binding}


def check_test_receipt(receipt, test_dir, dev_result_sha, lineage, test_child_sha, selection_rule, ltr_sha=None):
    """Pre-decode validation of gpu_large_warm_lora_test_v1.py test_receipt.json + opaque NPZ hash."""
    check_exact_types(receipt, {
        "version": 1, "kind": "large_warm_lora_test_v1",
        "source_sha256": test_child_sha, "rows": fr.ROWS,
        "model_sha256": lineage["model_sha256"], "adapter_sha256": lineage["adapter_sha256"],
        "shard_rows": 256, "chunk_rows": 32, "tolerance": 1e-4,
        "complete": True, "csv_created": False, "public_submission": False,
        "test_labels_used": False, "training": False,
    })
    check_exact_types(receipt.get("dev_token_parity"), {"rows": 2000, "bit_equal": True})
    dp = receipt.get("dev_parity")
    need(isinstance(dp, dict) and set(dp) == {"max_abs_embedding", "max_abs_score", "tolerance"}, 7)
    need(type(dp["tolerance"]) is float and dp["tolerance"] == 1e-4, 7)
    for k in ("max_abs_embedding", "max_abs_score"):
        need(type(dp[k]) in (int, float) and math.isfinite(dp[k]) and 0.0 <= float(dp[k]) <= 1e-4, 6)
    gate = receipt.get("gate")
    need(isinstance(gate, dict) and set(gate) == {"new_hits", "ltr_compared", "global_rule"}, 7)
    need(type(gate["new_hits"]) is int and gate["new_hits"] == lineage["dev_hits"], 7)
    need(type(gate["ltr_compared"]) is bool and gate["global_rule"] == selection_rule, 7)
    inputs = receipt.get("inputs")
    need(isinstance(inputs, dict), 7)
    expected_input_shas = {
        "core": CORE[1], "selection": SELECTION[1],
        "completion.json": lineage["dev_completion_sha256"],
        "dev_receipt.json": lineage["dev_receipt_sha256"],
        "dev_scores.npz": lineage["dev_scores_sha256"],
        "adapter_terminal.pt": lineage["adapter_sha256"],
        "result.json": dev_result_sha,
        "decision.json": lineage["dev_decision_sha256"],
        "input_manifest.json": INPUT_MANIFEST_SHA,
    }
    for key, exp_sha in expected_input_shas.items():
        rec = inputs.get(key)
        need(isinstance(rec, dict) and rec.get("sha256") == exp_sha and type(rec.get("size")) is int and rec["size"] > 0, 7)
    for key in ("tokens_dev.npz", "tokens_test.npz", "pool_test.npz", "order.npz"):
        rec = inputs.get(key)
        need(isinstance(rec, dict) and valid_sha(rec.get("sha256")) and type(rec.get("size")) is int and rec["size"] > 0, 7)
    if gate["ltr_compared"]:
        rec = inputs.get("ltr_result.json")
        need(isinstance(rec, dict) and valid_sha(rec.get("sha256")) and type(rec.get("size")) is int and rec["size"] > 0, 7)
        if ltr_sha is not None:
            need(rec["sha256"] == ltr_sha, 7)
    need(all(k in receipt for k in STATE_IDENTITY_KEYS), 3)
    state_for_id = {k: receipt[k] for k in STATE_IDENTITY_KEYS}
    need(valid_sha(receipt.get("identity_sha256")) and receipt["identity_sha256"] == signature(state_for_id), 7)
    frec = receipt.get("file")
    need(isinstance(frec, dict) and set(frec) == {"size", "sha256"}, 3)
    need(type(frec["size"]) is int and frec["size"] > 0 and valid_sha(frec["sha256"]), 3)
    npz_path = Path(test_dir) / TEST_SCORES_NAME
    verified = verify(npz_path, frec["sha256"], frec["size"])
    return npz_path, verified


# ---------------------------------------------------------------- pure math + export validation
def check_export(arrays, core, plan_pins, lineage, expected_ids, orig_large_pool):
    """Validate decoded test_pool_scores.npz (exact 8 keys, query/pool alignment, model/config lineage)."""
    need(set(arrays) == EXPORT_KEYS, 3)
    pool, scores, qids = arrays["pool"], arrays["scores"], arrays["query_ids"]
    need(isinstance(pool, np.ndarray) and pool.dtype == np.int32 and pool.shape == (fr.ROWS, fr.WIDTH), 7)
    valid = fr.validate_pool(pool, fr.WIDTH, at_least=K)
    need(np.array_equal(pool, orig_large_pool), 7)
    need(isinstance(scores, np.ndarray) and scores.dtype == np.float32 and scores.shape == pool.shape, 7)
    need(bool(np.isfinite(scores[valid]).all()), 6)
    need(bool(np.isneginf(scores[~valid]).all()), 6)
    need(isinstance(qids, np.ndarray) and qids.shape == (fr.ROWS,) and qids.dtype.kind in "USiu", 7)
    need(qids.astype(str).tolist() == expected_ids.tolist(), 7)
    need(str(arrays["checkpoint_sha256"]) == lineage["model_sha256"], 7)
    need(str(arrays["model_sha256"]) == lineage["model_sha256"], 7)
    need(str(arrays["adapter_sha256"]) == lineage["adapter_sha256"], 7)
    dhashes = parse_json_str(str(arrays["data_hashes_json"]))
    need(dhashes == fr.DATA_HASHES, 7)
    cfg = parse_json_str(str(arrays["scoring_config_json"]))
    check_exact_types(cfg, {
        "version": 1, "kind": core["CONFIG"]["kind"], "model": core["MODEL"], "revision": core["REVISION"],
        "public_assets_sha256": core["SMALL"], "code_sha256": CORE[1], "config": core["CONFIG"],
        "plan_sha256": PLAN[1], "prepared_sha256": plan_pins["prepared_sha256"],
        "preparer_sha256": core["PREPARER_SHA"], "warm_sha256": core["WARM_SHA"],
        "anchors_sha256": core["ANCHORS_SHA"], "parent_kernel": core["PARENT_KERNEL"],
        "parent_metadata": core["PARENT_PROOFS"], "dev_pool_sha256": plan_pins["native_dev_pool_sha256"],
        "adapter_sha256": lineage["adapter_sha256"], "model_sha256": lineage["model_sha256"],
        "applied_updates": 500, "terminal_only": True, "selection_biased_dev": True,
        "parent_dev_selected": True, "anonymous_rows": True,
        "precision": "fp16", "attention": "eager", "max_seconds": 10200.0,
        "split": "test", "test_tokens": "historical_tokens_test_505",
    })
    need(valid_sha(cfg.get("group_sha256")), 7)
    prefix_ids = cfg.get("prefix_ids")
    need(type(prefix_ids) is list and len(prefix_ids) == 2 and all(type(x) is int for x in prefix_ids), 7)
    return pool, scores


def split_sum(prefix, large_term, cont_term):
    """Bit-identical to full 12-term float32 ORDER loop: (prefix + 2*large) + 2*continuation."""
    s = prefix + WEIGHTS[SLOT] * large_term
    need(isinstance(s, np.ndarray) and s.dtype == np.float32 and bool(np.isfinite(s).all()), 6)
    s = s + WEIGHTS["continuation"] * cont_term
    need(isinstance(s, np.ndarray) and s.dtype == np.float32 and bool(np.isfinite(s).all()), 6)
    return s


def top_k(math_fn, pool, running, k=K):
    top = math_fn["fuse"](pool, {"frozen_sum": running}, {"frozen_sum": 1.0}, k=k).astype(np.int32)
    need(top.shape == (fr.ROWS, k) and bool(((top >= 0) & (top < fr.CATALOG)).all()), 6)
    need(all(len(set(row.tolist())) == k for row in top), 6)
    return top


def write_csv(path, products, ids, top10):
    """Exact frozen common.submit CSV writer (UTF-8, standard csv.writer CRLF dialect)."""
    header = ["query_id"] + ["item_id_" + str(i) for i in range(1, K + 1)]
    with Path(path).open("x", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for qid, row in zip(ids, top10):
            w.writerow([qid] + products[row].tolist())
        f.flush()
        os.fsync(f.fileno())


def csv_bytes_sha(products, ids, top10):
    """Stream exact common.submit CSV bytes into SHA-256 without creating a file."""
    class _Sink:
        def __init__(self):
            self.h = hashlib.sha256()
        def write(self, s):
            self.h.update(s.encode("utf-8"))
            return len(s)
    sink = _Sink()
    w = csv.writer(sink)
    w.writerow(["query_id"] + ["item_id_" + str(i) for i in range(1, K + 1)])
    for qid, row in zip(ids, top10):
        w.writerow([qid] + products[row].tolist())
    return sink.h.hexdigest()


def copy_fsync(src, dst):
    with Path(src).open("rb") as rf, Path(dst).open("xb") as wf:
        shutil.copyfileobj(rf, wf, 4 << 20)
        wf.flush()
        os.fsync(wf.fileno())


def validate_csv(path, products, ids, top10):
    need(top10.dtype == np.int32 and top10.shape == (fr.ROWS, K), 7)
    header = ["query_id"] + ["item_id_" + str(i) for i in range(1, K + 1)]
    valid_items = set(products.tolist())
    count = 0
    with Path(path).open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        need(next(reader, None) == header, 7)
        for i, row in enumerate(reader):
            need(i < fr.ROWS and len(row) == K + 1 and row[0] == ids[i], 7)
            items = row[1:]
            need(len(set(items)) == K and all(x in valid_items for x in items), 7)
            need(items == products[top10[i]].tolist(), 7)
            count += 1
    need(count == fr.ROWS, 7)
    return count


def diff_summary(parent_top10, new_top10):
    top1 = int((parent_top10[:, 0] != new_top10[:, 0]).sum())
    order = int((parent_top10 != new_top10).any(axis=1).sum())
    sets = int(sum(set(a.tolist()) != set(b.tolist()) for a, b in zip(parent_top10, new_top10)))
    cells = int((parent_top10 != new_top10).sum())
    return {
        "rows_changed_top1": top1, "rows_changed_top10_order": order,
        "rows_changed_top10_set": sets, "items_changed_total": cells,
    }


def publish(math_fn, parent_state, load_export, output_dir, meta, records, rehash):
    """Fail-closed pipeline: attempt -> parent parity -> export decode -> swap -> rehash -> atomic publish."""
    out = Path(output_dir)
    need(not out.exists(), 4)
    out.mkdir(parents=True)
    attempt = {
        "version": 1, "kind": "large_test_replacement_attempt_v1",
        "source_sha256": sha(__file__), "dev_result_sha256": meta["dev_result_sha256"],
        "decision_sha256": meta["decision_sha256"], "test_receipt_sha256": meta["test_receipt_sha256"],
        "inputs": records, "csv_written": False, "complete": False,
    }
    (out / "attempt.json").write_bytes(canonical(attempt) + b"\n")
    pool = parent_state["pool"]
    parent_sum = split_sum(parent_state["prefix"], parent_state["old_large_term"], parent_state["cont_term"])
    parent_top50 = top_k(math_fn, pool, parent_sum, k=fr.DEPTH)
    parent_top10 = parent_top50[:, :K].copy()
    need(np.array_equal(parent_top10, top_k(math_fn, pool, parent_sum, k=K)), 7)
    # Mandatory preserved CSV row AND exact byte-level SHA-256 parity BEFORE decoding new TEST scores.
    matched = fr.compare_preserved_csv(parent_state["csv_path"], parent_state["products"], parent_state["ids"], parent_top50)
    need(matched == fr.ROWS, 7)
    need(csv_bytes_sha(parent_state["products"], parent_state["ids"], parent_top10) == sha(parent_state["csv_path"]), 7)
    new_pool, new_scores = load_export()
    new_large_term = math_fn["align"](pool, new_pool, math_fn["source_rrf"](new_pool, new_scores))
    new_sum = split_sum(parent_state["prefix"], new_large_term, parent_state["cont_term"])
    new_top10 = top_k(math_fn, pool, new_sum, k=K)
    rehash()
    diff = diff_summary(parent_top10, new_top10)
    with tempfile.TemporaryDirectory(prefix=".large_test_replace_", dir=out.parent) as td:
        tmp = Path(td)
        c1, c2, top_path = tmp / CSV_OFFICIAL, tmp / CSV_ALIAS, tmp / TOP10_FILE
        write_csv(c1, parent_state["products"], parent_state["ids"], new_top10)
        copy_fsync(c1, c2)
        need(validate_csv(c1, parent_state["products"], parent_state["ids"], new_top10) == fr.ROWS, 7)
        need(validate_csv(c2, parent_state["products"], parent_state["ids"], new_top10) == fr.ROWS, 7)
        csv_sha = sha(c1)
        need(csv_sha == sha(c2) and c1.stat().st_size == c2.stat().st_size, 7)
        with top_path.open("xb") as f:
            np.savez_compressed(f, parent=parent_top10, **{NAME: new_top10})
            f.flush()
            os.fsync(f.fileno())
        files = {
            CSV_OFFICIAL: {"size": c1.stat().st_size, "sha256": csv_sha},
            CSV_ALIAS: {"size": c2.stat().st_size, "sha256": csv_sha},
            TOP10_FILE: {"size": top_path.stat().st_size, "sha256": sha(top_path)},
        }
        receipt = {
            "version": 1, "kind": "large_test_replacement_prediction_v1",
            "source_sha256": sha(__file__),
            "recipe_sha256": RECIPE_SHA, "recipe_fingerprint": fr.RECIPE_FP,
            "plan_sha256": PLAN[1], "selection_sha256": SELECTION[1],
            "dev_adapter_sha256": DEV_ADAPTER[1], "dev_result_sha256": meta["dev_result_sha256"],
            "decision_sha256": meta["decision_sha256"], "same_shared_pm_decision_sha": True,
            "decision_bound": meta["decision_bound"],
            "test_child_source_sha256": meta["test_child_sha256"],
            "test_receipt_sha256": meta["test_receipt_sha256"],
            "adapter_sha256": meta["lineage"]["adapter_sha256"],
            "model_sha256": meta["lineage"]["model_sha256"],
            "dev_receipt_sha256": meta["lineage"]["dev_receipt_sha256"],
            "dev_scores_sha256": meta["lineage"]["dev_scores_sha256"],
            "dev_parent_hits": PARENT_HITS, "dev_new_hits": meta["lineage"]["dev_hits"],
            "ltr_compared_by_publisher": meta["lineage"]["ltr_compared"],
            "slot": SLOT, "slot_weight": 2.0, "offset": 30, "term_order": list(ORDER),
            "sum_dtype": "float32", "full_recompute": True, "source_native_ranks_before_alignment": True,
            "parent_tie_policy": "stable_parent_position",
            "parent_top10_matches_preserved_csv": True, "parent_csv_byte_parity": True,
            "preserved_csv_sha256": PARENT_PINS["csv"][0],
            "csv_writer_dialect": "common.submit_rfc4180_crlf",
            "parity_queries": matched, "parity_items": matched * K,
            "rows": fr.ROWS, "items_per_row": K,
            "query_order_sha256": meta["query_sha"], "catalog_order_sha256": fr.CANONICAL_CATALOG_SHA,
            "legacy_query_order_sha256": fr.LEGACY_QUERY_SHA, "legacy_catalog_order_sha256": fr.LEGACY_CATALOG_SHA,
            "legacy_pool_sha256": fr.LEGACY_POOL_SHA,
            "csv_sha256": csv_sha, "csv_files": {CSV_OFFICIAL: csv_sha, CSV_ALIAS: csv_sha},
            "files": files, "diff_summary": diff, "inputs": records,
            "selection_biased_dev": True, "single_slot_only": True, "weight_grid": False,
            "training": False, "audit_used": False, "gold_used": False,
            "test_tuning": False, "public_tuning": False, "public_submission": False,
            "kaggle_claim": False, "complete": True,
        }
        rpath = tmp / "prediction_receipt.json"
        with rpath.open("xb") as f:
            f.write(canonical(receipt) + b"\n")
            f.flush()
            os.fsync(f.fileno())
        # Atomic move into fresh output_dir; receipt moved LAST so presence proves full commit.
        for name in (CSV_OFFICIAL, CSV_ALIAS, TOP10_FILE, "prediction_receipt.json"):
            os.replace(tmp / name, out / name)
    return {
        "published": True, "rows": fr.ROWS, "items_per_row": K, "parity_queries": matched,
        "csv_sha256": csv_sha, "top10_sha256": files[TOP10_FILE]["sha256"],
        "receipt_sha256": sha(out / "prediction_receipt.json"),
        **diff, "public_submission": False,
    }


def run(args):
    root = Path(args.root).resolve()
    output = Path(args.output_dir).absolute()
    test_dir = Path(args.test_dir).resolve()
    dev_result_path = Path(args.dev_result).resolve()
    decision_path = Path(args.decision).resolve()
    need(root.is_dir() and test_dir.is_dir(), 2)
    need(not output.exists() and not any(p.is_symlink() for p in (output, *output.parents)), 4)
    output = output.resolve()
    need(output.is_relative_to(root / "output") and output != root / "output", 2)
    need((args.ltr_result is None) == (args.ltr_result_sha is None), 2)
    for arg_sha in (args.dev_result_sha, args.test_receipt_sha, args.test_child_sha, args.decision_sha):
        need(valid_sha(arg_sha), 2)
    need(args.test_child_sha == TEST_CORE[1], 7)
    if args.ltr_result_sha is not None:
        need(valid_sha(args.ltr_result_sha), 2)
    parent_paths = {k: root / v for k, v in PARENT_REL.items()}
    score_paths = {k: root / v for k, v in fr.SCORE_REL.items()}
    protected = [
        *parent_paths.values(), *score_paths.values(), dev_result_path, test_dir, decision_path,
        root / "output/submission_20261123_continue",
    ]
    if args.ltr_result is not None:
        protected.append(Path(args.ltr_result).resolve())
    need(not any(output.is_relative_to(p) or p.is_relative_to(output) for p in protected), 4)
    # 1. Pre-hash every source, plan, selection, parent input, DEV gate, decision, and child export BEFORE decode.
    records = {}
    source_paths = {}
    for fname, expected in (REPLAY, DEV_ADAPTER, CORE, PLAN, SELECTION):
        p = ROOT / fname
        records["source/" + fname] = verify(p, expected)
        source_paths["source/" + fname] = p
    child_src = ROOT / TEST_CORE[0]
    records["source/" + TEST_CORE[0]] = verify(child_src, args.test_child_sha)
    source_paths["source/" + TEST_CORE[0]] = child_src
    for k, p in parent_paths.items():
        records[PARENT_REL[k]] = verify(p, *PARENT_PINS[k])
        source_paths[PARENT_REL[k]] = p
    for k, p in score_paths.items():
        records[fr.SCORE_REL[k]] = verify(p, fr.TEST_PINS[k], fr.SIZES[k])
        source_paths[fr.SCORE_REL[k]] = p
    core = core_constants(ROOT / CORE[0])
    plan_pins = check_plan(read_json(ROOT / PLAN[0]), core)
    sel = read_json(ROOT / SELECTION[0])
    check_selection(sel)
    records["gate/dev_result.json"] = verify(dev_result_path, args.dev_result_sha)
    source_paths["gate/dev_result.json"] = dev_result_path
    ltr = None
    if args.ltr_result is not None:
        ltr_path = Path(args.ltr_result).resolve()
        records["gate/ltr_result.json"] = verify(ltr_path, args.ltr_result_sha)
        source_paths["gate/ltr_result.json"] = ltr_path
        ltr = read_json(ltr_path)
    lineage = check_dev_result(read_json(dev_result_path), core, ltr=ltr)
    records["gate/decision.json"] = verify(decision_path, args.decision_sha)
    source_paths["gate/decision.json"] = decision_path
    dec_bound = check_decision(read_json(decision_path), args.decision_sha, lineage)
    test_receipt_path = test_dir / TEST_RECEIPT_NAME
    records["test/" + TEST_RECEIPT_NAME] = verify(test_receipt_path, args.test_receipt_sha)
    source_paths["test/" + TEST_RECEIPT_NAME] = test_receipt_path
    npz_path, npz_rec = check_test_receipt(
        read_json(test_receipt_path), test_dir, args.dev_result_sha, lineage,
        args.test_child_sha, sel["rule"], ltr_sha=args.ltr_result_sha,
    )
    records["test/" + npz_path.name] = npz_rec
    source_paths["test/" + npz_path.name] = npz_path
    # 2. Validate parent recipe, pure math, sealed TEST order, and SWC pack.
    metadata = fr.validate_recipe(read_json(parent_paths["recipe"]), read_json(parent_paths["prediction"]), read_json(parent_paths["pm"]))
    math_fn = fr.pure_math(parent_paths["math"], PARENT_PINS["math"][0])
    with np.load(parent_paths["order"], allow_pickle=False) as z:
        products, ids = z["products_ids"].copy(), z["test_ids"].copy()
    need(products.shape == (fr.CATALOG,) and ids.shape == (fr.ROWS,), 7)
    need(products.dtype.kind in "USiu" and ids.dtype.kind in "USiu", 7)
    products, ids = products.astype(str), ids.astype(str)
    need(len(set(products.tolist())) == fr.CATALOG and len(set(ids.tolist())) == fr.ROWS, 7)
    need(signature(products.tolist()) == fr.LEGACY_CATALOG_SHA and signature(ids.tolist()) == fr.LEGACY_QUERY_SHA, 7)
    need(fingerprint(products.tolist()) == fr.CANONICAL_CATALOG_SHA, 7)
    query_sha = fingerprint(ids.tolist())
    sm = read_json(parent_paths["sparse_manifest"])
    need(sm["kind"] == "frozen_swc_rank_pack_v1" and all(sm[k] is False for k in ("audit_used", "heldout_labels_used", "gold_used_for_generation")), 7)
    need(sm["files"]["test.npz"] == {k: records[PARENT_REL["sparse_pack"]][k] for k in ("size", "sha256")}, 7)
    need(sm["split_proof"]["order_sha256"]["products"] == fr.LEGACY_CATALOG_SHA and sm["split_proof"]["order_sha256"]["test"] == fr.LEGACY_QUERY_SHA, 7)
    with np.load(parent_paths["sparse_pack"], allow_pickle=False) as z:
        need(set(z.files) == {"pool", "query_ids", "sparse_rank", "word_rank", "category_rank", "first100"}, 3)
        pool = z["pool"].copy()
        valid = fr.validate_pool(pool, fr.WIDTH, at_least=fr.DEPTH)
        need(z["query_ids"].astype(str).tolist() == ids.tolist() and fr.legacy_pool_hash(pool) == fr.LEGACY_POOL_SHA, 7)
        prefix = 0
        for name in ORDER[:3]:
            rank = z[name + "_rank"]
            need(rank.dtype == np.int32 and rank.shape == pool.shape and ((rank >= -1) & (rank < (800 if name == "sparse" else fr.WIDTH))).all(), 6)
            need(bool((rank[~valid] == -1).all()), 6)
            for row, mask in zip(rank, valid):
                real = row[mask]
                pos = real[real >= 0]
                need(len(set(pos.tolist())) == len(pos), 6)
                if name != "sparse":
                    need(np.array_equal(np.sort(real), np.arange(int(mask.sum()))), 6)
            term = math_fn["rank_term"](rank)
            prefix = prefix + WEIGHTS[name] * term
            need(prefix.dtype == np.float32 and bool(np.isfinite(prefix).all()), 6)
            del rank, term
    old_large_pool = old_large_term = cont_term = None
    for name in ORDER[3:]:
        source, scores = fr.read_source(score_paths[name], name, ids, metadata[name], pool)
        rrf = math_fn["source_rrf"](source, scores)
        del scores
        term = math_fn["align"](pool, source, rrf)
        del rrf
        if name == SLOT:
            old_large_pool = source
            old_large_term = term
        elif name == "continuation":
            cont_term = term
            del source
        else:
            del source
            if WEIGHTS[name]:
                prefix = prefix + WEIGHTS[name] * term
                need(prefix.dtype == np.float32 and prefix.shape == pool.shape and bool(np.isfinite(prefix).all()), 6)
            del term
    need(old_large_pool is not None and old_large_term is not None and cont_term is not None, 7)

    def load_export():
        with np.load(npz_path, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        return check_export(arrays, core, plan_pins, lineage, ids, old_large_pool)

    def rehash():
        for rel, rec in records.items():
            need(verify(source_paths[rel], rec["sha256"], rec["size"]) == rec, 7)

    parent_state = {
        "pool": pool, "prefix": prefix, "old_large_term": old_large_term, "cont_term": cont_term,
        "csv_path": parent_paths["csv"], "products": products, "ids": ids,
    }
    meta = {
        "dev_result_sha256": args.dev_result_sha, "decision_sha256": args.decision_sha,
        "decision_bound": dec_bound,
        "test_child_sha256": args.test_child_sha, "test_receipt_sha256": args.test_receipt_sha,
        "lineage": lineage, "query_sha": query_sha,
    }
    return publish(math_fn, parent_state, load_export, output, meta, records, rehash)


# ---------------------------------------------------------------- fabricated self-test
def self_test():
    checks = 0
    def check(v):
        nonlocal checks
        need(v, 99)
        checks += 1
    def fails(fn, code):
        nonlocal checks
        try:
            fn()
        except Error as e:
            need(e.code == code, 99)
        else:
            need(False, 99)
        checks += 1

    # 1. Real metadata-only pins (NO arrays/data/weights/CSV opened).
    core = core_constants(ROOT / CORE[0])
    plan_pins = check_plan(read_json(ROOT / PLAN[0]), core)
    check(plan_pins["native_dev_pool_sha256"].startswith("cbb1c1ac") and plan_pins["prepared_sha256"].startswith("b5e8a5b9"))
    sel = read_json(ROOT / SELECTION[0])
    check_selection(sel)
    check(True)
    if (ROOT / TEST_CORE[0]).is_file():
        check(valid_sha(sha(ROOT / TEST_CORE[0])))
    if (ROOT / PARENT_REL["recipe"]).is_file():
        rec = read_json(ROOT / PARENT_REL["recipe"])
        check(rec["weights"][SLOT] == 2.0 and rec["offset"] == 30 and fr.input_hashes(rec["dev_inputs"]) == fr.DEV_PINS)
    math_fn = fr.pure_math(ROOT / PARENT_REL["math"], PARENT_PINS["math"][0])

    # 2. Fabricated arithmetic, gate, schema, parity, and atomic-publish regressions.
    saved = {k: getattr(fr, k) for k in ("ROWS", "CATALOG", "WIDTH", "DEPTH", "LEGACY_QUERY_SHA", "LEGACY_CATALOG_SHA", "LEGACY_POOL_SHA", "CANONICAL_CATALOG_SHA")}
    try:
        fr.ROWS, fr.CATALOG, fr.WIDTH, fr.DEPTH = 24, 700, 600, 50
        rng = np.random.default_rng(77)
        products = np.array([f"syn_item_{i:04d}" for i in range(fr.CATALOG)])
        ids = np.array([f"syn_query_{i:03d}" for i in range(fr.ROWS)])
        fr.LEGACY_CATALOG_SHA = signature(products.tolist())
        fr.CANONICAL_CATALOG_SHA = fingerprint(products.tolist())
        fr.LEGACY_QUERY_SHA = signature(ids.tolist())
        query_sha = fingerprint(ids.tolist())
        pool = np.stack([np.concatenate([rng.choice(fr.CATALOG, 80, replace=False), np.full(fr.WIDTH - 80, -1)]) for _ in range(fr.ROWS)]).astype(np.int32)
        pool[0, 60:] = -1
        valid = pool >= 0
        fr.LEGACY_POOL_SHA = fr.legacy_pool_hash(pool)
        ranks = {n: np.where(valid, np.argsort(np.argsort(np.where(valid, rng.random(pool.shape), 9.0), 1), 1), -1).astype(np.int32) for n in ORDER[:3]}

        def make_source(width):
            native = np.full((fr.ROWS, width), -1, np.int32)
            for i, row in enumerate(pool):
                real = row[row >= 0]
                outside = rng.choice(np.setdiff1d(np.arange(fr.CATALOG), real), 3, replace=False)
                items = np.concatenate([rng.permutation(real)[:min(width, len(real)) - 3], outside])
                native[i, :len(items)] = items
            s = rng.standard_normal(native.shape).astype(np.float32)
            s[:, :2] = s[:, :1]
            return native, s

        sources = {}
        for n in ORDER[3:]:
            if n in ("lora", "dual", "query_full", "large", "continuation"):
                s = np.where(valid, rng.standard_normal(pool.shape), -np.inf).astype(np.float32)
                s[:, :2] = s[:, :1]
                sources[n] = (pool.copy(), s)
            else:
                sources[n] = make_source(fr.SOURCE_WIDTHS[n])
        all_terms = {n: math_fn["rank_term"](ranks[n]) for n in ORDER[:3]}
        for n in ORDER[3:]:
            all_terms[n] = math_fn["align"](pool, sources[n][0], math_fn["source_rrf"](*sources[n]))

        def full_order_sum(tmap):
            run_s = 0
            for n in ORDER:
                if WEIGHTS[n]:
                    run_s = run_s + WEIGHTS[n] * tmap[n]
            return run_s

        prefix = 0
        for n in ORDER[:10]:
            if WEIGHTS[n]:
                prefix = prefix + WEIGHTS[n] * all_terms[n]
        parent_split = split_sum(prefix, all_terms[SLOT], all_terms["continuation"])
        parent_full = full_order_sum(all_terms)
        check(np.array_equal(parent_split.view(np.uint32), parent_full.view(np.uint32)))

        new_scores = sources[SLOT][1].copy()
        for i in range(fr.ROWS):
            real_idx = np.flatnonzero(valid[i])
            new_scores[i, real_idx[-1]] = 99.0
        new_large_term = math_fn["align"](pool, pool, math_fn["source_rrf"](pool, new_scores))
        swapped_split = split_sum(prefix, new_large_term, all_terms["continuation"])
        swapped_full = full_order_sum({**all_terms, SLOT: new_large_term})
        check(np.array_equal(swapped_split.view(np.uint32), swapped_full.view(np.uint32)))
        shortcut = parent_split - np.float32(2.0) * all_terms[SLOT] + np.float32(2.0) * new_large_term
        check(not np.array_equal(swapped_split.view(np.uint32), shortcut.view(np.uint32)))
        # Identity swap reproduces parent byte-for-byte.
        check(split_sum(prefix, all_terms[SLOT], all_terms["continuation"]).tobytes() == parent_full.tobytes())
        # Stable ties & pads: equal scores keep native position; pads contribute exact 0 and never enter top-k.
        tied_rrf = math_fn["source_rrf"](pool, np.where(valid, np.float32(1.0), -np.inf).astype(np.float32))
        check(np.allclose(tied_rrf[1, :80], 1.0 / (31.0 + np.arange(80))) and not tied_rrf[~valid].any())
        check(np.array_equal(math_fn["align"](pool, pool, tied_rrf), tied_rrf))
        zero_ties = top_k(math_fn, pool, np.zeros(pool.shape, np.float32), k=K)
        check(np.array_equal(zero_ties, pool[:, :K]))
        # Missing/outside item in native source aligns to 0 while preserving native rank of present items.
        t_tgt = np.array([[5, 6, 7, 8, -1]], np.int32)
        t_src = np.array([[8, 9, 6, 5]], np.int32)
        t_sc = np.array([[0.1, 0.9, 0.5, 0.7]], np.float32)
        check(np.allclose(math_fn["align"](t_tgt, t_src, math_fn["source_rrf"](t_src, t_sc)), [[1 / 32, 1 / 33, 0.0, 1 / 34, 0.0]]))

        # Selection refusals.
        for k, v in (("version", True), ("parent_hits", 1492), ("large_change", "two_slots"),
                     ("no_automatic_two_slot_combination", False), ("public_score_used_to_tune", True),
                     ("test_used", True), ("candidates_in_tie_order", ["terminal500", "parent", "baseline312", "candidate354"])):
            fails(lambda k=k, v=v: check_selection({**sel, k: v}), 7)

        # DEV result gate refusals (dd731aed strict >1493 + optional LTR global winner check).
        adapter_sha = "a" * 64
        dev_comp_sha, dev_rec_sha, dev_sc_sha, dev_dec_sha = "b" * 64, "c" * 64, "d" * 64, "9" * 64
        test_child_sha, test_rec_sha, dev_res_sha = TEST_CORE[1], "f" * 64, "1" * 64
        model_sha = signature({"warm": core["WARM_SHA"], "adapter": adapter_sha, "config": core["CONFIG"]})
        good_dev = {
            "version": 1, "kind": "large_fixed_replacement_dev_v1", "source_sha256": DEV_ADAPTER[1],
            "recipe_sha256": RECIPE_SHA, "plan_sha256": PLAN[1], "slot": SLOT, "slot_weight": 2.0,
            "offset": 30, "term_order": list(ORDER), "sum_dtype": "float32", "full_recompute": True,
            "configurations": 1, "parent_hits": PARENT_HITS, "parent_top10_equals_cached_pack": True,
            "new_hits": 1500, "decision": {"winner": NAME, "hits": 1500, "parent_hits": PARENT_HITS, "strict_gain": True},
            "decision_sha256": dev_dec_sha, "single_shared_decision": True, "dev_metrics_read": False,
            "standalone_dev_metrics_gate_used": False, "decision_inputs": ["parent_hits", "fused_new_hits"],
            "selection_biased_dev": True, "test_used": False, "audit_used": False,
            "weight_grid": False, "training": False, "csv_created": False,
            "inputs": {
                "run/completion.json": {"size": 100, "sha256": dev_comp_sha},
                "run/dev_receipt.json": {"size": 100, "sha256": dev_rec_sha},
                "run/dev_scores.npz": {"size": 1000, "sha256": dev_sc_sha},
                "run/adapter_terminal.pt": {"size": 3000, "sha256": adapter_sha},
            },
        }
        lineage = check_dev_result(good_dev, core)
        check(lineage["adapter_sha256"] == adapter_sha and lineage["model_sha256"] == model_sha and lineage["dev_hits"] == 1500)
        ltr_tie = {"kind": "ltr_fixed_replacement_dev_v1", "parent_hits": PARENT_HITS, "recipe_sha256": RECIPE_SHA,
                   "test_used": False, "candidate_hits": {"baseline312": 1500, "candidate354": 1499}}
        check(check_dev_result(good_dev, core, ltr=ltr_tie)["ltr_compared"] is True)
        fails(lambda: check_dev_result(good_dev, core, ltr={**ltr_tie, "candidate_hits": {"baseline312": 1490, "candidate354": 1501}}), 7)
        for bad in (
            {**good_dev, "new_hits": 1493, "decision": {"winner": NAME, "hits": 1493, "parent_hits": 1493, "strict_gain": True}},
            {**good_dev, "new_hits": 1492, "decision": {"winner": None, "hits": 1492, "parent_hits": 1493, "strict_gain": False}},
            {**good_dev, "new_hits": 1500.0},
            {**good_dev, "new_hits": True},
            {**good_dev, "source_sha256": "ba5b67fe" + "0" * 56},
            {**good_dev, "slot": "tree"},
            {**good_dev, "dev_metrics_read": True},
            {**good_dev, "weight_grid": True},
            {**good_dev, "inputs": {k: v for k, v in good_dev["inputs"].items() if k != "run/dev_receipt.json"}},
        ):
            fails(lambda b=bad: check_dev_result(b, core), 7)

        # Shared PM decision refusals (EXACT same file/SHA as replace_incumbent_large_v1 & gpu_large_warm_lora_test_v1).
        good_dec = {
            "version": 1, "kind": "large_fixed_replacement_decision_v1", "signed_by": "PM",
            "slot": SLOT, "replacement_weight": 2, "candidate": CANDIDATE,
            "rule": "strictly_greater_than_parent", "parent_hits": PARENT_HITS,
            "recipe_sha256": RECIPE_SHA, "plan_sha256": PLAN[1], "source_sha256": CORE[1],
            "completion_sha256": dev_comp_sha, "metrics_seen_before_declaration": False,
            "test_used": False, "allow_quality_release": True,
            "kernel": KERNEL + "/6", "launch_binding_sha256": "8" * 64,
        }
        bound = check_decision({**good_dec, "note": "extra key allowed"}, dev_dec_sha, lineage)
        check(bound == {"kernel": KERNEL + "/6", "kernel_version": 6, "launch_binding_sha256": "8" * 64})
        fails(lambda: check_decision(good_dec, "0" * 64, lineage), 7)  # different decision SHA refused
        for k, v in (("kind", "large_test_replacement_decision_v1"), ("slot", "tree"),
                     ("replacement_weight", 2.0), ("replacement_weight", 1), ("version", True),
                     ("candidate", "checkpoint250"), ("completion_sha256", "0" * 64),
                     ("allow_quality_release", False), ("test_used", True),
                     ("metrics_seen_before_declaration", True), ("kernel", KERNEL + "/06"),
                     ("kernel", "other/kernel/1"), ("launch_binding_sha256", "bad")):
            fails(lambda k=k, v=v: check_decision({**good_dec, k: v}, dev_dec_sha, lineage), 7)

        # Export schema / tuple / dtype / model / order / foreign pool / NaN / inf / pad regressions (exact 760e6596 ABI).
        cfg = {
            "version": 1, "kind": core["CONFIG"]["kind"], "model": core["MODEL"], "revision": core["REVISION"],
            "public_assets_sha256": core["SMALL"], "code_sha256": CORE[1], "config": core["CONFIG"],
            "plan_sha256": PLAN[1], "prepared_sha256": plan_pins["prepared_sha256"],
            "preparer_sha256": core["PREPARER_SHA"], "warm_sha256": core["WARM_SHA"],
            "anchors_sha256": core["ANCHORS_SHA"], "parent_kernel": core["PARENT_KERNEL"],
            "parent_metadata": core["PARENT_PROOFS"], "dev_pool_sha256": plan_pins["native_dev_pool_sha256"],
            "prefix_ids": [23032, 1024], "group_sha256": "7" * 64, "gpus": 2, "visible_cuda_devices": 2,
            "precision": "fp16", "attention": "eager", "torch": "2.11", "cuda": "13", "pins": {}, "max_seconds": 10200.0,
            "adapter_sha256": adapter_sha, "model_sha256": model_sha, "applied_updates": 500, "terminal_only": True,
            "selection_biased_dev": True, "parent_dev_selected": True, "anonymous_rows": True,
            "split": "test", "test_tokens": "historical_tokens_test_505",
        }
        def mk_export(**o):
            z = {
                "pool": pool.copy(), "scores": new_scores.copy(), "query_ids": ids.copy(),
                "checkpoint_sha256": np.array(model_sha), "model_sha256": np.array(model_sha),
                "adapter_sha256": np.array(adapter_sha),
                "scoring_config_json": np.array(json.dumps(cfg, sort_keys=True)),
                "data_hashes_json": np.array(json.dumps(fr.DATA_HASHES, sort_keys=True)),
            }
            z.update(o)
            return z
        check_export(mk_export(), core, plan_pins, lineage, ids, pool)
        check(True)
        # Actual1203 CLI parses runtime as builtin float;760e inherits DEV config.
        # The nested scientific CONFIG retains its original builtin-int cap.
        check(type(core["CONFIG"]["max_seconds"]) is int and core["CONFIG"]["max_seconds"] == 10200)
        producer = ROOT / CORE[0]; check(sha(producer) == CORE[1])
        runtime_arg = next(n for n in ast.walk(ast.parse(producer.read_bytes()))
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "add_argument"
            and n.args and isinstance(n.args[0], ast.Constant) and n.args[0].value == "--max-seconds")
        runtime_parser = argparse.ArgumentParser(add_help=False)
        eval(compile(ast.Expression(runtime_arg), "pinned_runtime_argument", "eval"), {"r": runtime_parser, "float": float})
        runtime_value = runtime_parser.parse_args(["--max-seconds", "10200"]).max_seconds
        check(type(runtime_value) is float and runtime_value == 10200.0)
        inherited_cfg = {**json.loads(json.dumps({**cfg, "max_seconds": runtime_value})),
                         "split": "test", "test_tokens": "historical_tokens_test_505"}
        check_export(mk_export(scoring_config_json=np.array(json.dumps(inherited_cfg))), core, plan_pins, lineage, ids, pool)
        check(True)
        child = ROOT / TEST_CORE[0]; check(sha(child) == TEST_CORE[1])
        publisher = next(n for n in ast.parse(child.read_bytes()).body if isinstance(n, ast.FunctionDef) and n.name == "publish")
        inherited = next(n.value for n in publisher.body if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "config" for t in n.targets))
        check(isinstance(inherited, ast.Dict) and inherited.keys[0] is None
              and [k.value for k in inherited.keys[1:]] == ["split", "test_tokens"])
        for wrong_runtime in (10200, True, 10200.5, 7200.0):
            wrong_cfg = {**cfg, "max_seconds": wrong_runtime}
            fails(lambda wrong_cfg=wrong_cfg: check_export(mk_export(scoring_config_json=np.array(json.dumps(wrong_cfg))), core, plan_pins, lineage, ids, pool), 7)
        for nonfinite_runtime in (float("nan"), float("inf"), -float("inf")):
            wrong_cfg = {**cfg, "max_seconds": nonfinite_runtime}
            fails(lambda wrong_cfg=wrong_cfg: check_export(mk_export(scoring_config_json=np.array(json.dumps(wrong_cfg))), core, plan_pins, lineage, ids, pool), 6)
        row_swap = pool.copy(); row_swap[[0, 1]] = row_swap[[1, 0]]
        col_swap = pool.copy(); col_swap[1, [0, 1]] = col_swap[1, [1, 0]]
        foreign_pool = pool.copy()
        foreign_id = int(np.setdiff1d(np.arange(fr.CATALOG), pool[1][pool[1] >= 0])[0])
        foreign_pool[1, 0] = foreign_id
        oob_pool = pool.copy(); oob_pool[1, 0] = fr.CATALOG
        dup_pool = pool.copy(); dup_pool[1, 1] = dup_pool[1, 0]
        nan_sc = new_scores.copy(); nan_sc[1, 0] = np.nan
        posinf_sc = new_scores.copy(); posinf_sc[1, 0] = np.inf
        neginf_sc = new_scores.copy(); neginf_sc[1, 0] = -np.inf
        pad_sc = new_scores.copy(); pad_sc[0, 65] = 0.0
        pad_nan = new_scores.copy(); pad_nan[0, 65] = np.nan
        for z, code in (
            (mk_export(extra=np.zeros(1)), 3),
            ({k: v for k, v in mk_export().items() if k != "adapter_sha256"}, 3),
            (mk_export(pool=row_swap), 7),
            (mk_export(pool=col_swap), 7),
            (mk_export(pool=foreign_pool), 7),
            (mk_export(pool=oob_pool), 7),
            (mk_export(pool=dup_pool), 7),
            (mk_export(pool=pool.astype(np.int64)), 7),
            (mk_export(scores=new_scores.astype(np.float64)), 7),
            (mk_export(query_ids=ids[::-1]), 7),
            (mk_export(scores=nan_sc), 6),
            (mk_export(scores=posinf_sc), 6),
            (mk_export(scores=neginf_sc), 6),
            (mk_export(scores=pad_sc), 6),
            (mk_export(scores=pad_nan), 6),
            (mk_export(checkpoint_sha256=np.array("0" * 64)), 7),
            (mk_export(model_sha256=np.array("0" * 64)), 7),
            (mk_export(adapter_sha256=np.array("0" * 64)), 7),
            (mk_export(data_hashes_json=np.array(json.dumps({**fr.DATA_HASHES, "catalog.json": "0" * 64}))), 7),
            (mk_export(scoring_config_json=np.array(json.dumps({**cfg, "split": "dev"}))), 7),
            (mk_export(scoring_config_json=np.array(json.dumps({**cfg, "applied_updates": 499}))), 7),
            (mk_export(scoring_config_json=np.array(json.dumps({**cfg, "code_sha256": "0" * 64}))), 7),
        ):
            fails(lambda z=z: check_export(z, core, plan_pins, lineage, ids, pool), code)

        # Child test_receipt.json (exact 760e6596 schema) + end-to-end atomic publish & parity gate!
        with tempfile.TemporaryDirectory(prefix="large_test_fusion_syn_") as td:
            td = Path(td)
            tdir = td / "test_export"; tdir.mkdir()
            npz_file = tdir / TEST_SCORES_NAME
            with npz_file.open("wb") as f:
                np.savez(f, **mk_export())
            tr_inputs = {
                "core": {"size": 1, "sha256": CORE[1]}, "selection": {"size": 1, "sha256": SELECTION[1]},
                "completion.json": {"size": 1, "sha256": dev_comp_sha},
                "dev_receipt.json": {"size": 1, "sha256": dev_rec_sha},
                "dev_scores.npz": {"size": 1, "sha256": dev_sc_sha},
                "adapter_terminal.pt": {"size": 1, "sha256": adapter_sha},
                "result.json": {"size": 1, "sha256": dev_res_sha},
                "decision.json": {"size": 1, "sha256": dev_dec_sha},
                "input_manifest.json": {"size": 1, "sha256": INPUT_MANIFEST_SHA},
                "tokens_dev.npz": {"size": 1, "sha256": "2" * 64},
                "tokens_test.npz": {"size": 1, "sha256": "3" * 64},
                "pool_test.npz": {"size": 1, "sha256": "4" * 64},
                "order.npz": {"size": 1, "sha256": "5" * 64},
            }
            tr_state = {
                "version": 1, "kind": "large_warm_lora_test_v1", "source_sha256": test_child_sha,
                "inputs": tr_inputs, "gate": {"new_hits": 1500, "ltr_compared": False, "global_rule": sel["rule"]},
                "dev_token_parity": {"rows": 2000, "bit_equal": True},
                "gpus": 2, "devices": ["Tesla T4", "Tesla T4"], "torch": "2.11", "cuda": "13",
                "shard_rows": 256, "chunk_rows": 32, "tolerance": 1e-4,
            }
            good_tr = {
                **tr_state, "dev_parity": {"max_abs_embedding": 1e-5, "max_abs_score": 2e-5, "tolerance": 1e-4},
                "identity_sha256": signature(tr_state),
                "file": {"size": npz_file.stat().st_size, "sha256": sha(npz_file)},
                "rows": fr.ROWS, "model_sha256": model_sha, "adapter_sha256": adapter_sha,
                "complete": True, "csv_created": False, "public_submission": False,
                "test_labels_used": False, "training": False,
            }
            p_npz, r_npz = check_test_receipt(good_tr, tdir, dev_res_sha, lineage, test_child_sha, sel["rule"])
            check(p_npz == npz_file and r_npz["sha256"] == sha(npz_file))
            fails(lambda: check_test_receipt({**good_tr, "dev_token_parity": {"rows": 2000, "bit_equal": False}}, tdir, dev_res_sha, lineage, test_child_sha, sel["rule"]), 7)
            fails(lambda: check_test_receipt({**good_tr, "dev_parity": {"max_abs_embedding": 2e-4, "max_abs_score": 0.0, "tolerance": 1e-4}}, tdir, dev_res_sha, lineage, test_child_sha, sel["rule"]), 6)
            fails(lambda: check_test_receipt({**good_tr, "identity_sha256": "0" * 64}, tdir, dev_res_sha, lineage, test_child_sha, sel["rule"]), 7)
            fails(lambda: check_test_receipt({**good_tr, "inputs": {**tr_inputs, "dev_receipt.json": {"size": 1, "sha256": "0" * 64}}}, tdir, dev_res_sha, lineage, test_child_sha, sel["rule"]), 7)
            fails(lambda: check_test_receipt({**good_tr, "file": {**good_tr["file"], "sha256": "0" * 64}}, tdir, dev_res_sha, lineage, test_child_sha, sel["rule"]), 7)

            parent_top10 = top_k(math_fn, pool, parent_split, k=K)
            csv_ok = td / "preserved_ok.csv"
            write_csv(csv_ok, products, ids, parent_top10)
            check(b"\r\n" in csv_ok.read_bytes() and csv_bytes_sha(products, ids, parent_top10) == sha(csv_ok))
            pstate = {"pool": pool, "prefix": prefix, "old_large_term": all_terms[SLOT],
                      "cont_term": all_terms["continuation"], "csv_path": csv_ok, "products": products, "ids": ids}
            meta = {"dev_result_sha256": dev_res_sha, "decision_sha256": dev_dec_sha,
                    "decision_bound": bound,
                    "test_child_sha256": test_child_sha, "test_receipt_sha256": test_rec_sha,
                    "lineage": lineage, "query_sha": query_sha}
            opened = []
            def spy_loader():
                opened.append(1)
                with np.load(npz_file, allow_pickle=False) as z:
                    return check_export({k: z[k] for k in z.files}, core, plan_pins, lineage, ids, pool)

            out_ok = td / "out_ok"
            res = publish(math_fn, pstate, spy_loader, out_ok, meta, {}, lambda: None)
            check(res["published"] and res["parity_queries"] == fr.ROWS and res["public_submission"] is False and opened == [1])
            check(res["rows_changed_top10_order"] > 0 and sha(out_ok / CSV_OFFICIAL) == sha(out_ok / CSV_ALIAS) == res["csv_sha256"])
            with np.load(out_ok / TOP10_FILE, allow_pickle=False) as tz:
                check(set(tz.files) == {"parent", NAME} and tz["parent"].dtype == np.int32 and tz[NAME].dtype == np.int32)
                check(np.array_equal(tz["parent"], parent_top10))
            rec_out = read_json(out_ok / "prediction_receipt.json")
            check(rec_out["complete"] is True and rec_out["parent_top10_matches_preserved_csv"] is True
                  and rec_out["parent_csv_byte_parity"] is True and rec_out["same_shared_pm_decision_sha"] is True
                  and rec_out["public_submission"] is False)
            # Non-fresh output refused.
            fails(lambda: publish(math_fn, pstate, spy_loader, out_ok, meta, {}, lambda: None), 4)
            # Parent CSV row parity failure prevents new export decode!
            bad_top = parent_top10.copy(); bad_top[0, 0], bad_top[0, 1] = bad_top[0, 1], bad_top[0, 0]
            csv_bad = td / "preserved_bad.csv"
            write_csv(csv_bad, products, ids, bad_top)
            opened.clear()
            out_bad = td / "out_bad_parity"
            fails(lambda: publish(math_fn, {**pstate, "csv_path": csv_bad}, spy_loader, out_bad, meta, {}, lambda: None), 7)
            check(opened == [] and (out_bad / "attempt.json").is_file() and not (out_bad / CSV_OFFICIAL).exists() and not (out_bad / "prediction_receipt.json").exists())
            # Parent CSV byte-level parity failure (LF instead of CRLF) ALSO prevents new export decode!
            csv_lf = td / "preserved_lf.csv"
            csv_lf.write_bytes(csv_ok.read_bytes().replace(b"\r\n", b"\n"))
            opened.clear()
            out_lf = td / "out_bad_lf"
            fails(lambda: publish(math_fn, {**pstate, "csv_path": csv_lf}, spy_loader, out_lf, meta, {}, lambda: None), 7)
            check(opened == [] and not (out_lf / CSV_OFFICIAL).exists() and not (out_lf / "prediction_receipt.json").exists())
            # Rehash failure prevents publication!
            out_rehash = td / "out_bad_rehash"
            def fail_rehash():
                raise Error(7)
            fails(lambda: publish(math_fn, pstate, spy_loader, out_rehash, meta, {}, fail_rehash), 7)
            check(not (out_rehash / CSV_OFFICIAL).exists() and not (out_rehash / "prediction_receipt.json").exists())

            # Full end-to-end run() on a fabricated project tree (real frozen source bytes only, ZERO real data).
            from types import SimpleNamespace
            syn_root = td / "syn_project"
            syn_paths = {k: syn_root / v for k, v in PARENT_REL.items()}
            syn_scores = {k: syn_root / v for k, v in fr.SCORE_REL.items()}
            for p in (*syn_paths.values(), *syn_scores.values()):
                p.parent.mkdir(parents=True, exist_ok=True)
            syn_paths["math"].write_bytes((ROOT / PARENT_REL["math"]).read_bytes())
            with syn_paths["order"].open("xb") as f:
                np.savez(f, products_ids=products, test_ids=ids,
                         fit_ids=np.array([{"FORBIDDEN": "FIT"}], dtype=object),
                         dev_ids=np.array([{"FORBIDDEN": "DEV"}], dtype=object),
                         audit_ids=np.array([{"FORBIDDEN": "AUDIT"}], dtype=object))
            with syn_paths["sparse_pack"].open("xb") as f:
                np.savez(f, pool=pool, query_ids=ids, **{n + "_rank": ranks[n] for n in ORDER[:3]},
                         first100=np.array([{"FORBIDDEN": True}], dtype=object))
            syn_meta = {}
            for name in ORDER[3:]:
                sp, sc = sources[name]
                sc_w = sc.copy()
                sc_w[sp < 0] = np.nan
                m = {"checkpoint_sha256": fingerprint("syn_" + name),
                     "scoring_config_json": json.dumps({"syn": name}, sort_keys=True),
                     "data_hashes": dict(fr.DATA_HASHES)}
                syn_meta[name] = m
                fields = {"pool": sp, "scores": sc_w, "query_ids": ids,
                          "checkpoint_sha256": np.array(m["checkpoint_sha256"]),
                          "scoring_config_json": np.array(m["scoring_config_json"]),
                          "data_hashes_json": np.array(json.dumps(fr.DATA_HASHES, sort_keys=True))}
                if name in ("dual", "query_full", "large", "continuation"):
                    fields["model_sha256"] = np.array(m["checkpoint_sha256"])
                with syn_scores[name].open("xb") as f:
                    np.savez(f, **fields)
            write_csv(syn_paths["csv"], products, ids, parent_top10)
            syn_test_pins = {n: sha(p) for n, p in syn_scores.items()}
            syn_sizes = {n: p.stat().st_size for n, p in syn_scores.items()}
            syn_dev_pins = {n: fingerprint("syn_dev_" + n) for n in fr.SCORE_REL}
            def itree(anc):
                return {"continuation_file_sha256": anc["continuation"], "query_order_sha256": fr.LEGACY_QUERY_SHA, "pool_sha256": fr.LEGACY_POOL_SHA,
                        "incumbent": {"large_file_sha256": anc["large"], "incumbent": {"cohort": {
                            "files_sha256": {n: anc[n] for n in ("dual", "query_full")},
                            "eight": {"addition_file_sha256": anc["lora"], "seven": {"tree_file_sha256": anc["tree"],
                                "base": {"extra_files_sha256": {n: anc[n] for n in ("ce", "ltr", "e5")}}}}}}}}
            seven = {"provenance": {"base": {"provenance": {"extras": {n: syn_meta[n] for n in ("ce", "ltr", "e5")}}},
                                    "tree": {"metadata": syn_meta["tree"]}}}
            cohort = {"eight": {"provenance": {"seven": seven, "addition": {"metadata": syn_meta["lora"]}}},
                      "sources": {n: {"metadata": syn_meta[n]} for n in ("dual", "query_full")}}
            prov = {"continuation": {"metadata": syn_meta["continuation"]},
                    "incumbent": {"provenance": {"large": {"metadata": syn_meta["large"]}, "incumbent": {"cohort_provenance": cohort}}}}
            syn_recipe = {"version": 1, "offset": 30, "weights": dict(WEIGHTS), "accepted": True, "dev_recall_at_10": 0.7465,
                          "incumbent_weights_frozen": True, "selection_biased_dev": True, "audit_used": False, "test_tuning": False,
                          "public_tuning": False, "provenance": prov, "dev_inputs": itree(syn_dev_pins)}
            syn_fp = signature(syn_recipe); syn_recipe["fingerprint"] = syn_fp
            syn_paths["recipe"].write_bytes(canonical(syn_recipe))
            syn_pred = {"recipe_fingerprint": syn_fp, "weights": dict(WEIGHTS), "provenance": prov,
                        "csv_sha256": sha(syn_paths["csv"]), "rows": fr.ROWS, "items_per_row": 10, "inputs": itree(syn_test_pins),
                        **{n: False for n in ("audit_used", "gold_used", "test_tuning", "public_tuning", "kaggle_claim")}}
            syn_paths["prediction"].write_bytes(canonical(syn_pred))
            syn_pm = {"recipe_fingerprint": syn_fp, "weights": dict(WEIGHTS), "csv_sha256": sha(syn_paths["csv"]),
                      "rows": fr.ROWS, "items_per_row": 10, "recipe_sha256": sha(syn_paths["recipe"]),
                      "prediction_receipt_sha256": sha(syn_paths["prediction"])}
            syn_paths["pm"].write_bytes(canonical(syn_pm))
            syn_sm = {"kind": "frozen_swc_rank_pack_v1", "audit_used": False, "heldout_labels_used": False, "gold_used_for_generation": False,
                      "files": {"test.npz": {"size": syn_paths["sparse_pack"].stat().st_size, "sha256": sha(syn_paths["sparse_pack"])}},
                      "split_proof": {"order_sha256": {"products": fr.LEGACY_CATALOG_SHA, "test": fr.LEGACY_QUERY_SHA}}}
            syn_paths["sparse_manifest"].write_bytes(canonical(syn_sm))
            # Stage a synthetic code/plan/selection root copying ONLY the 4 real .py files.
            syn_src = td / "syn_src"; syn_src.mkdir()
            for fname, _ in (REPLAY, DEV_ADAPTER, CORE, TEST_CORE):
                shutil.copyfile(ROOT / fname, syn_src / fname)
            syn_recipe_sha = sha(syn_paths["recipe"])
            syn_plan_obj = read_json(ROOT / PLAN[0])
            syn_plan_obj["fusion"]["recipe_sha256"] = syn_recipe_sha
            syn_plan_obj["fusion"]["recipe_fingerprint"] = syn_fp
            (syn_src / PLAN[0]).write_bytes(canonical(syn_plan_obj))
            syn_plan_sha = sha(syn_src / PLAN[0])
            syn_sel_obj = {**sel, "parent_recipe_sha256": syn_recipe_sha}
            (syn_src / SELECTION[0]).write_bytes(canonical(syn_sel_obj))
            syn_sel_sha = sha(syn_src / SELECTION[0])
            # Shared PM decision JSON (exact same file/SHA pinned in dev_result and test_receipt).
            syn_dec_obj = {**good_dec, "recipe_sha256": syn_recipe_sha, "plan_sha256": syn_plan_sha}
            syn_dec_path = td / "syn_decision.json"; syn_dec_path.write_bytes(canonical(syn_dec_obj))
            syn_dec_sha = sha(syn_dec_path)
            syn_dev_res_obj = {**good_dev, "recipe_sha256": syn_recipe_sha, "plan_sha256": syn_plan_sha,
                               "decision_sha256": syn_dec_sha}
            syn_dev_res_path = td / "syn_dev_result.json"; syn_dev_res_path.write_bytes(canonical(syn_dev_res_obj))
            syn_dev_res_sha = sha(syn_dev_res_path)
            syn_tdir = td / "syn_test_dir"; syn_tdir.mkdir()
            syn_cfg = {**cfg, "plan_sha256": syn_plan_sha}
            syn_npz = syn_tdir / TEST_SCORES_NAME
            with syn_npz.open("wb") as f:
                np.savez(f, **mk_export(scoring_config_json=np.array(json.dumps(syn_cfg, sort_keys=True))))
            syn_child_sha = sha(syn_src / TEST_CORE[0])
            syn_tr_inputs = {**tr_inputs, "selection": {"size": 1, "sha256": syn_sel_sha},
                             "result.json": {"size": 1, "sha256": syn_dev_res_sha},
                             "decision.json": {"size": 1, "sha256": syn_dec_sha}}
            syn_tr_state = {**tr_state, "source_sha256": syn_child_sha, "inputs": syn_tr_inputs}
            syn_tr_obj = {**good_tr, **syn_tr_state, "identity_sha256": signature(syn_tr_state),
                          "file": {"size": syn_npz.stat().st_size, "sha256": sha(syn_npz)}}
            syn_tr_path = syn_tdir / TEST_RECEIPT_NAME; syn_tr_path.write_bytes(canonical(syn_tr_obj))
            syn_tr_sha = sha(syn_tr_path)

            g = globals()
            saved_g = {k: g[k] for k in ("ROOT", "PLAN", "SELECTION", "RECIPE_SHA", "PARENT_PINS")}
            saved_fr2 = {k: getattr(fr, k) for k in ("RECIPE_FP", "PINS", "TEST_PINS", "DEV_PINS", "SIZES")}
            try:
                g["ROOT"] = syn_src
                g["PLAN"] = (PLAN[0], syn_plan_sha)
                g["SELECTION"] = (SELECTION[0], syn_sel_sha)
                g["RECIPE_SHA"] = syn_recipe_sha
                syn_ppins = {k: (sha(p), p.stat().st_size) for k, p in syn_paths.items()}
                g["PARENT_PINS"] = syn_ppins
                fr.RECIPE_FP = syn_fp
                fr.PINS = {**fr.PINS, **syn_ppins}
                fr.TEST_PINS = syn_test_pins
                fr.DEV_PINS = syn_dev_pins
                fr.SIZES = syn_sizes

                def mk_args(out_dir, **ov):
                    d = dict(
                        root=str(syn_root), dev_result=str(syn_dev_res_path), dev_result_sha=syn_dev_res_sha,
                        test_dir=str(syn_tdir), test_receipt_sha=syn_tr_sha, test_child_sha=syn_child_sha,
                        decision=str(syn_dec_path), decision_sha=syn_dec_sha,
                        ltr_result=None, ltr_result_sha=None, output_dir=str(out_dir),
                    )
                    d.update(ov)
                    return SimpleNamespace(**d)
                # Outside output/ refused (code 2).
                fails(lambda: run(mk_args(syn_root / "not_output")), 2)
                # Wrong self-consistent unreviewed TEST child SHA (on-disk file + receipt + CLI all agree, != TEST_CORE[1]) refused (code 7) before ANY array decode!
                orig_load = np.load
                loaded_paths = []
                def spy_np_load(path, *a, **kw):
                    loaded_paths.append(Path(path).resolve())
                    return orig_load(path, *a, **kw)
                orig_child_bytes = (syn_src / TEST_CORE[0]).read_bytes()
                alt_child_bytes = orig_child_bytes + b"\n# unreviewed_edit\n"
                alt_child_sha = hashlib.sha256(alt_child_bytes).hexdigest()
                alt_tdir = td / "alt_child_tdir"; alt_tdir.mkdir()
                shutil.copyfile(syn_npz, alt_tdir / TEST_SCORES_NAME)
                alt_tr_state = {**syn_tr_state, "source_sha256": alt_child_sha}
                alt_tr_obj = {**syn_tr_obj, **alt_tr_state, "identity_sha256": signature(alt_tr_state)}
                alt_tr_path = alt_tdir / TEST_RECEIPT_NAME; alt_tr_path.write_bytes(canonical(alt_tr_obj))
                (syn_src / TEST_CORE[0]).write_bytes(alt_child_bytes)
                loaded_paths.clear()
                np.load = spy_np_load
                try:
                    fails(lambda: run(mk_args(syn_root / "output/e2e_bad_child", test_dir=str(alt_tdir),
                                              test_receipt_sha=sha(alt_tr_path), test_child_sha=alt_child_sha)), 7)
                finally:
                    np.load = orig_load
                    (syn_src / TEST_CORE[0]).write_bytes(orig_child_bytes)
                check(loaded_paths == [])
                # Mismatched decision SHA (valid file, different from dev_result.decision_sha256) blocks ALL array reads!
                other_dec_path = td / "other_decision.json"
                other_dec_path.write_bytes(canonical({**syn_dec_obj, "note": "different_sha"}))
                loaded_paths.clear()
                np.load = spy_np_load
                try:
                    fails(lambda: run(mk_args(syn_root / "output/e2e_bad_dec", decision=str(other_dec_path), decision_sha=sha(other_dec_path))), 7)
                finally:
                    np.load = orig_load
                check(loaded_paths == [])
                # DEV-parity failure in test_receipt.json blocks ALL array reads including test_pool_scores.npz!
                bad_dp_tdir = td / "bad_dp_tdir"; bad_dp_tdir.mkdir()
                shutil.copyfile(syn_npz, bad_dp_tdir / TEST_SCORES_NAME)
                bad_dp_tr = {**syn_tr_obj, "dev_parity": {"max_abs_embedding": 5e-4, "max_abs_score": 0.0, "tolerance": 1e-4}}
                bad_dp_path = bad_dp_tdir / TEST_RECEIPT_NAME; bad_dp_path.write_bytes(canonical(bad_dp_tr))
                loaded_paths.clear()
                np.load = spy_np_load
                try:
                    fails(lambda: run(mk_args(syn_root / "output/e2e_bad_dp", test_dir=str(bad_dp_tdir), test_receipt_sha=sha(bad_dp_path))), 6)
                finally:
                    np.load = orig_load
                check(loaded_paths == [])
                # Full run succeeds and writes byte-identical official + alias CSVs + anonymous top10 + receipt.
                e2e_out = syn_root / "output/e2e_ok"
                r_e2e = run(mk_args(e2e_out))
                check(r_e2e["published"] and r_e2e["parity_queries"] == fr.ROWS and sha(e2e_out / CSV_OFFICIAL) == sha(e2e_out / CSV_ALIAS))
                # Repeat to existing dir refused (code 4).
                fails(lambda: run(mk_args(e2e_out)), 4)
                # Re-pinned swapped preserved CSV: raw SHA passes, parity fails -> test_pool_scores.npz NEVER loaded!
                syn_paths["csv"].unlink()
                write_csv(syn_paths["csv"], products, ids, bad_top)
                syn_pred["csv_sha256"] = sha(syn_paths["csv"]); syn_paths["prediction"].write_bytes(canonical(syn_pred))
                syn_pm["csv_sha256"] = sha(syn_paths["csv"]); syn_pm["prediction_receipt_sha256"] = sha(syn_paths["prediction"])
                syn_paths["pm"].write_bytes(canonical(syn_pm))
                for k in ("csv", "prediction", "pm"):
                    syn_ppins[k] = (sha(syn_paths[k]), syn_paths[k].stat().st_size)
                fr.PINS = {**fr.PINS, **syn_ppins}
                loaded_paths.clear()
                np.load = spy_np_load
                e2e_bad = syn_root / "output/e2e_bad_parity"
                try:
                    fails(lambda: run(mk_args(e2e_bad)), 7)
                finally:
                    np.load = orig_load
                check(syn_npz.resolve() not in loaded_paths and not (e2e_bad / CSV_OFFICIAL).exists() and not (e2e_bad / "prediction_receipt.json").exists())
            finally:
                g.update(saved_g)
                for k, v in saved_fr2.items():
                    setattr(fr, k, v)
    finally:
        for k, v in saved.items():
            setattr(fr, k, v)
    return {"self_test_passed": True, "checks": checks, "actual_arrays_used": False, "network_used": False, "gpu_used": False}


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise Error(2)


def main(argv=None):
    try:
        p = Parser(description=__doc__)
        sub = p.add_subparsers(dest="command", required=True, parser_class=Parser)
        sub.add_parser("self-test")
        r = sub.add_parser("run")
        for flag in ("--root", "--dev-result", "--dev-result-sha", "--test-dir", "--test-receipt-sha",
                     "--test-child-sha", "--decision", "--decision-sha", "--output-dir"):
            r.add_argument(flag, required=True)
        r.add_argument("--ltr-result", default=None)
        r.add_argument("--ltr-result-sha", default=None)
        a = p.parse_args(argv)
        out = self_test() if a.command == "self-test" else run(a)
        print(json.dumps(out, sort_keys=True, allow_nan=False))
        return 0
    except BaseException as e:
        code = getattr(e, "code", 7)
        code = code if type(code) is int and 0 < code < 256 else 7
        print(json.dumps({"error_code": code}, sort_keys=True))
        return code


if __name__ == "__main__":
    raise SystemExit(main())
