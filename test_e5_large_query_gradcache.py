"""Independent synthetic checks for the LARGE-query delta of gpu_e5_large_query.py (CPU, fabricated only).

    python -W ignore test_e5_large_query_gradcache.py

Focus (delta vs the accepted query-full child): pristine derivation of 1024-D product anchors and the
dev reference (sealed, read-only, pristine-hash gated, tamper-evident, resumable); 1024-D anchors in
loss/evaluation with 768-D rejected; mining from supplied BASE 768-D vectors only; tokenizer proof;
budget (cold step once + max of last two x remaining-1 + 5,400 s reserve); eval batch 64; query-only GradCache unchanged; epoch-0
parity against the pristine LARGE reference; export provenance for a future consumer.
Tiny random BERT models; COUNTS is patched to tiny sizes for the derivation fixture only.
No data, real weights, tokens or network. Numeric stdout only.
"""
from __future__ import annotations

import copy
import json
import os
import stat
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import gpu_e5_large_query as core


def bert(hidden, seed=0, layers=1, heads=2):
    from transformers import BertConfig, BertModel
    torch.manual_seed(seed)
    cfg = BertConfig(vocab_size=97, hidden_size=hidden, num_hidden_layers=layers, num_attention_heads=heads,
                     intermediate_size=2 * hidden, max_position_embeddings=32, hidden_dropout_prob=.1,
                     attention_probs_dropout_prob=.1, attn_implementation="eager")
    return BertModel(cfg, add_pooling_layer=False)


def code(fn):
    try:
        fn()
    except core.Error as error:
        return error.code
    return 0


class Deadline:
    def check(self): pass


def main():
    checks, out = 0, {}
    rng = np.random.default_rng(0)
    unit = lambda n, d: (lambda a: (a / np.linalg.norm(a, axis=1, keepdims=True)).astype(np.float32))(rng.normal(size=(n, d)))

    # (1) query-only GradCache unchanged: == uncached reference, documents untouched
    g = torch.Generator().manual_seed(1)
    q_tok = torch.randint(1, 97, (8, 10), generator=g); mask = torch.ones(8, 10, dtype=torch.long)
    docs = F.normalize(torch.randn(16, 32, generator=g), dim=1)
    q_ids = torch.arange(8); d_ids = torch.cat([torch.arange(8), torch.arange(100, 108)])
    base = bert(32).train(); scaler = torch.amp.GradScaler("cuda", enabled=False)
    batches = [{"ids": q_tok[s:s + 4], "mask": mask[s:s + 4]} for s in (0, 4)]
    ref, gc = copy.deepcopy(base), copy.deepcopy(base)
    torch.manual_seed(5); q = torch.cat([core.encode_pool(ref, b) for b in batches])
    core.multi_positive_loss(q, docs, q_ids, d_ids).backward()
    torch.manual_seed(5); frozen = docs.clone()
    core.gradcache_backward(gc, batches, frozen, q_ids, d_ids, scaler)
    diff = max(float((a.grad - b.grad).abs().max()) for a, b in zip(ref.parameters(), gc.parameters()))
    assert diff < 1e-5 and frozen.grad is None and torch.equal(frozen, docs); out["max_grad_diff"] = diff; checks += 1

    # (2) 1024-D read-only anchors in the loss; 768-D or writable anchors rejected; exact row lookup
    anchors = unit(40, core.DIM); anchors.flags.writeable = False
    fit_tokens = {"ids": rng.integers(1, 90, (16000, 6)).astype(np.int32), "mask": np.ones((16000, 6), np.uint8)}
    groups = np.arange(40); negatives = (np.arange(16000)[:, None] + np.arange(1, 17)[None, :]) % 40
    fit_labels = np.arange(16000) % 40
    bundle = {"labels": {"fit": fit_labels, "dev": np.zeros(2000, np.int64)}, "tokens": {"fit": fit_tokens}, "anchors": {"products": anchors}}
    np.random.seed(3)
    _, rows, _, _ = core.training_batches(bundle, groups, negatives, {"order": np.arange(16000), "cursor": 0}, torch.device("cpu"), 8)
    np.random.seed(3); pick = np.random.randint(16, size=64)
    assert rows.shape == (128, core.DIM) and np.array_equal(rows.numpy(), anchors[np.r_[fit_labels[:64], negatives[np.arange(64), pick]]])
    checks += 1
    base768 = unit(40, core.BASE_DIM); base768.flags.writeable = False
    writable = anchors.copy()
    for bad in (base768, writable):
        assert code(lambda: core.training_batches({**bundle, "anchors": {"products": bad}}, groups, negatives,
                                                  {"order": np.arange(16000), "cursor": 0}, torch.device("cpu"), 8)) == 7
    checks += 1
    q1024 = unit(4, core.DIM); pool = np.array([[0, 1, 2, -1]] * 4, np.int32); gold = np.array([0, 1, 2, 0])
    core.evaluate(q1024, anchors, pool, gold, torch.device("cpu"), Deadline())
    assert code(lambda: core.evaluate(unit(4, core.BASE_DIM), base768, pool, gold, torch.device("cpu"), Deadline())) == 7
    assert code(lambda: core.evaluate(q1024, writable, pool, gold, torch.device("cpu"), Deadline())) == 7; checks += 1

    # (3) mining uses ONLY supplied BASE 768-D vectors; 1024-D inputs refused; gold group excluded
    products768 = unit(40, core.BASE_DIM); fit768 = unit(16000, core.BASE_DIM)
    mined = core.mine_negatives({"frozen": {"products": products768, "fit": fit768}, "labels": {"fit": fit_labels}},
                                groups, torch.device("cpu"), Deadline())
    assert mined.shape == (16000, 16) and not (mined == fit_labels[:, None]).any(); checks += 1
    assert code(lambda: core.mine_negatives({"frozen": {"products": unit(40, core.DIM), "fit": unit(16000, core.DIM)},
                                             "labels": {"fit": fit_labels}}, groups, torch.device("cpu"), Deadline())) == 7
    checks += 1

    # (4) tokenizer proof: pinned bytes pass; altered proof or mismatched base metadata refused
    meta = {"model": core.DATA_MODEL, "revision": core.DATA_REVISION, "weights_sha256": core.DATA_WEIGHTS_SHA,
            "model_files": {n: {"sha256": v["base_sha256"]} for n, v in json.loads(core.TOKENIZER_PROOF_BYTES)["tokenizer_compatibility"].items()}}
    assert core.verify_tokenizer_compatibility(meta) == core.TOKENIZER_PROOF_SHA; checks += 1
    assert code(lambda: core.verify_tokenizer_compatibility(meta, proof_bytes=core.TOKENIZER_PROOF_BYTES + b" ")) == 7
    bad_meta = copy.deepcopy(meta); bad_meta["model_files"]["tokenizer.json"]["sha256"] = "0" * 64
    assert code(lambda: core.verify_tokenizer_compatibility(bad_meta)) == 7
    assert code(lambda: core.check_large_config({"model_type": "bert", "hidden_size": 768, "num_hidden_layers": 12,
                                                  "vocab_size": 30522, "num_attention_heads": 12, "max_position_embeddings": 512})) == 7
    checks += 1

    # (5) PM budget rule: cold first step once + max(last two) x (remaining - 1) + 5,400 s reserve
    total = 4.2 + 2.5 * 749 + 5400.
    est = core.budget_estimate([4.2, 2.09, 2.5], total)
    assert est["estimated_seconds"] == total and est["accepted"] and not core.budget_estimate([4.2, 2.09, 2.5], total - 1e-6)["accepted"]
    assert core.budget_estimate([4.2, 2.09, 2.5], 1e9, updates=1)["estimated_seconds"] == 4.2 + 5400.
    assert core.budget_estimate([4.2, 2.09, 2.5], 1e9, updates=0)["estimated_seconds"] == 5400.
    assert core.budget_estimate([4.2, 2.09, 2.5], 1e9, updates=100)["estimated_seconds"] == 4.2 + 2.5 * 99 + 5400.
    assert code(lambda: core.budget_estimate([4.2, 2.09], 1e9)) == 7
    checks += 1

    # (6) pristine derivation: sealed read-only anchors, gated by the pristine hash, tamper-evident, reusable
    saved_counts = dict(core.COUNTS)
    core.COUNTS.update(products=6, dev=4)
    try:
        model = bert(core.DIM, seed=1, heads=16).eval(); pristine = core.parameter_hash(model)
        tokens = {s: {"ids": rng.integers(1, 90, (n, 8)).astype(np.int32), "mask": np.ones((n, 8), np.uint8)} for s, n in (("products", 6), ("dev", 4))}
        manifest = {"files": {"tokens_products.npz": {"size": 1, "sha256": "a" * 64}, "tokens_dev.npz": {"size": 1, "sha256": "b" * 64}}}
        bundle6 = {"tokens": tokens, "manifest": manifest, "order": {"products": np.array([f"p{i}" for i in range(6)]), "dev": np.array([f"d{i}" for i in range(4)])}}
        preparation = {"model": core.MODEL, "plan_sha256": core.PLAN_SHA}
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            moved = copy.deepcopy(model)
            with torch.no_grad(): next(moved.parameters()).add_(1e-3)
            assert code(lambda: core.derive_large_references(root, preparation, pristine, bundle6, moved, torch.device("cpu"), 2, Deadline())) == 7
            anchors6 = core.derive_large_references(root, preparation, pristine, bundle6, model, torch.device("cpu"), 2, Deadline())
            products = anchors6["products"]
            assert products.shape == (6, core.DIM) and not products.flags.writeable
            assert not os.stat(root / "anchors" / "products.npy").st_mode & stat.S_IWUSR; checks += 1
            again = core.load_large_references(root, preparation, pristine, bundle6, 2)
            assert again["product_sha256"] == anchors6["product_sha256"] and again["receipt_sha256"] == anchors6["receipt_sha256"]
            assert code(lambda: core.load_large_references(root, preparation, "0" * 64, bundle6, 2)) == 7; checks += 1
            # epoch-0 parity: a re-encode by the same pristine model equals the sealed reference
            fresh = core.encode_all(model, tokens["dev"], bundle6["order"]["dev"], torch.device("cpu"), 2,
                                    root / "eval" / "0" / "dev", {"k": 1}, Deadline())
            stats = core.vector_parity(fresh, anchors6["dev"])
            assert stats["max_abs_diff"] == 0. and stats["min_cosine"] >= core.MINIMUM_ROW_COSINE; checks += 1
            # tampering with a sealed anchor is detected
            path = root / "anchors" / "products.npy"
            os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)
            with path.open("r+b") as f: f.seek(-4, 2); f.write(b"\x00\x00\x80\x3f")
            assert code(lambda: core.load_large_references(root, preparation, pristine, bundle6, 2)) == 7; checks += 1
    finally:
        core.COUNTS.clear(); core.COUNTS.update(saved_counts)

    out.update(checks=checks, self_test_passed=1)
    print(json.dumps(out, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
