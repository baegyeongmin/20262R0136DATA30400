"""Independent synthetic checks for gpu_e5_query_full.py (fabricated tensors only, CPU, FP32).

    python -W ignore test_e5_query_full_gradcache.py

Tiny random BERT as the query encoder; fixed random unit vectors stand in for the supplied frozen
product vectors. Checks the query-only delta against the approved dual engine: gradients reach only
the query encoder, document vectors are constants (never require grad, never change), GradCache equals
an uncached same-micro-batch reference, dropout replay / abort, scheduler-on-applied-only, exact
resume, fit-only training stream, frozen-row lookup, the v2 portability policy (strict .9999 / .005,
row min .99999, exact 4-of-2000 boundary), product-identity parity, selection validation and export
provenance (identical dev/test config, plan/original-plan/frozen-product SHAs) with tampering.
No data, models, tokens or network. Numeric stdout only.
"""
from __future__ import annotations

import copy
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import gpu_e5_query_full as core


def tiny_bert(seed=0):
    from transformers import BertConfig, BertModel
    torch.manual_seed(seed)
    config = BertConfig(vocab_size=97, hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                        intermediate_size=64, max_position_embeddings=64, hidden_dropout_prob=.1,
                        attention_probs_dropout_prob=.1, attn_implementation="eager")
    return BertModel(config, add_pooling_layer=False).train()


def code(fn):
    try:
        fn()
    except core.Error as error:
        return error.code
    return 0


def main():
    checks, out = 0, {}
    g = torch.Generator().manual_seed(1)
    q_tok = torch.randint(1, 97, (8, 12), generator=g)
    mask = torch.ones(8, 12, dtype=torch.long); mask[:, -3:] = torch.randint(0, 2, (8, 3), generator=g).cummin(1).values
    docs = F.normalize(torch.randn(16, 32, generator=g), dim=1)       # 8 golds then 8 hard negatives
    q_ids = torch.arange(8); d_ids = torch.cat([torch.arange(8), torch.arange(100, 108)])
    d_ids[10] = 5                                                      # hard negative of query 2 == gold group of 5
    batches = lambda micro: [{"ids": q_tok[s:s + micro], "mask": mask[s:s + micro]} for s in range(0, 8, micro)]
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    base = tiny_bert()

    # (1) GradCache == uncached reference with the SAME micro-batches; documents receive nothing
    for micro in (1, 3, 4):
        ref, gc = copy.deepcopy(base), copy.deepcopy(base)
        torch.manual_seed(123)
        q = torch.cat([core.encode_pool(ref, b) for b in batches(micro)])
        ref.zero_grad(set_to_none=True); core.multi_positive_loss(q, docs, q_ids, d_ids).backward()
        after = torch.get_rng_state()
        frozen = docs.clone()
        torch.manual_seed(123)
        got = core.gradcache_backward(gc, batches(micro), frozen, q_ids, d_ids, scaler)
        diff = max(float((a.grad - b.grad).abs().max()) for a, b in zip(ref.parameters(), gc.parameters()))
        assert diff < 1e-5 and got["replay_max_abs"] <= 1e-6, (micro, diff)
        assert torch.equal(torch.get_rng_state(), after)                 # RNG stream continues as uncached
        assert frozen.grad is None and not frozen.requires_grad and torch.equal(frozen, docs)
        out["max_grad_diff_micro%d" % micro] = diff; checks += 1
    # documents that require grad are refused; dropout really is active (different RNG -> different grads)
    needs_grad = docs.clone().requires_grad_(True)
    assert code(lambda: core.gradcache_backward(copy.deepcopy(base), batches(4), needs_grad, q_ids, d_ids, scaler)) == 7
    checks += 1
    a, b = copy.deepcopy(base), copy.deepcopy(base)
    torch.manual_seed(1); core.gradcache_backward(a, batches(4), docs, q_ids, d_ids, scaler)
    torch.manual_seed(2); core.gradcache_backward(b, batches(4), docs, q_ids, d_ids, scaler)
    assert any(not torch.allclose(x.grad, y.grad) for x, y in zip(a.parameters(), b.parameters())); checks += 1

    # (2) replay that cannot reproduce aborts with code 8
    class Noisy(torch.nn.Module):
        def __init__(self, m):
            super().__init__(); self.m = m; self.calls = 0
        def forward(self, input_ids, attention_mask):
            h = self.m(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state; self.calls += 1
            return type("O", (), {"last_hidden_state": h + 1e-3 * self.calls})()
    assert code(lambda: core.gradcache_backward(Noisy(copy.deepcopy(base)).train(), batches(4), docs, q_ids, d_ids, scaler)) == 8
    checks += 1

    # (3) skipped fp16 step leaves the scheduler; applied step advances it
    m = copy.deepcopy(base); opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: 1.)
    class Skip:
        scale = 4.
        def unscale_(self, o): pass
        def step(self, o): pass
        def update(self): self.scale /= 2
        def get_scale(self): return self.scale
    for p in m.parameters(): p.grad = torch.zeros_like(p)
    assert core.optimizer_update(m, opt, Skip(), sched)[0] == 0 and sched.last_epoch == 0
    assert core.optimizer_update(m, opt, scaler, sched)[0] == 1 and sched.last_epoch == 1; checks += 1

    # (4) exact resume through the core checkpoint API with numpy negative sampling
    def steps(model, opt, sched, n):
        for _ in range(n):
            opt.zero_grad(set_to_none=True)
            pick = torch.as_tensor(np.random.randint(8, size=8))
            d = torch.cat([docs[:8], docs[8 + pick]])
            core.gradcache_backward(model, batches(4), d, q_ids, d_ids, scaler)
            core.optimizer_update(model, opt, scaler, sched)
    def fresh(seed):
        m = tiny_bert(seed); o = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=.01)
        return m, o, torch.optim.lr_scheduler.LambdaLR(o, lambda k: 1. - k / 10)
    core.seed_all(42); m1, o1, s1 = fresh(0); steps(m1, o1, s1, 4); expected = core.parameter_hash(m1)
    core.seed_all(42); m2, o2, s2 = fresh(0); steps(m2, o2, s2, 2)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "last.pt"
        core.save_checkpoint(path, m2, o2, scaler, s2, {"cursor": 16}, {"synthetic": 1})
        core.seed_all(7); m3, o3, s3 = fresh(99)
        assert core.load_checkpoint(path, m3, o3, scaler, s3, {"synthetic": 1}) == {"cursor": 16}
        steps(m3, o3, s3, 2)
        assert core.parameter_hash(m3) == expected; checks += 1
        assert code(lambda: core.load_checkpoint(path, m3, o3, scaler, s3, {"synthetic": 2})) == 7; checks += 1

    # (5) training stream: fit-only, frozen product rows looked up exactly, dev labels irrelevant
    rng = np.random.default_rng(0)
    products = rng.normal(size=(40, 32)).astype(np.float32)
    fit_tokens = {"ids": rng.integers(1, 90, (16000, 6)).astype(np.int32), "mask": np.ones((16000, 6), np.uint8)}
    groups = np.arange(40); negatives = (np.arange(16000)[:, None] + np.arange(1, 17)[None, :]) % 40
    fit_labels = np.arange(16000) % 40
    runs = []
    for dev_labels in (np.zeros(2000, np.int64), rng.integers(0, 40, 2000)):
        bundle = {"labels": {"fit": fit_labels, "dev": dev_labels}, "tokens": {"fit": fit_tokens},
                  "frozen": {"products": products}}
        np.random.seed(5)
        qb, frozen, qi, di = core.training_batches(bundle, groups, negatives, {"order": np.arange(16000), "cursor": 64},
                                                   torch.device("cpu"), 16)
        np.random.seed(5); pick = np.random.randint(16, size=64)
        rows = np.concatenate([fit_labels[64:128], negatives[np.arange(64, 128), pick]])
        assert not frozen.requires_grad and np.array_equal(frozen.numpy(), products[rows])
        runs.append([b["ids"].numpy().tobytes() for b in qb] + [frozen.numpy().tobytes(), np.asarray(qi).tobytes(), np.asarray(di).tobytes()])
    assert runs[0] == runs[1]; checks += 1
    bad_groups = groups.copy(); bad_groups[negatives[64:128].ravel()] = bad_groups[fit_labels[64:128]].repeat(16)
    np.random.seed(5)
    assert code(lambda: core.training_batches(bundle, bad_groups, negatives, {"order": np.arange(16000), "cursor": 64},
                                              torch.device("cpu"), 16)) == 7; checks += 1   # duplicate negative refused

    # (6) v2 portability policy with product identity parity
    ident = {"mean_cosine": 1., "min_cosine": 1., "max_abs_diff": 0.}
    good = {"mean_cosine": .99999988, "min_cosine": .99999, "max_abs_diff": .000245}
    met = lambda p: {"full_r1": .2285, "full_r10": .5, "full_r200": .909, "pool_r10": p}
    gate = lambda q=good, frozen=.5105, fresh=.511: core.portability_gate(q, ident, met(frozen), met(fresh), met(fresh))
    gate(); gate(fresh=.5125); checks += 1                                 # observed values; exact 4-of-2000 gap
    assert code(lambda: gate(fresh=.513)) == 9; checks += 1                # 5 queries
    for bad in ({"max_abs_diff": .005}, {"mean_cosine": .9999}, {"min_cosine": .999989}):
        assert code(lambda: gate(q={**good, **bad})) == 9
    checks += 1
    assert code(lambda: core.portability_gate(good, {**ident, "max_abs_diff": .005}, met(.5105), met(.511), met(.511))) == 9
    checks += 1

    # (7) selection validation + export provenance; tampering refused
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        identity = {"code_sha256": core.sha(Path(core.__file__)), "plan_sha256": core.PLAN_SHA,
                    "base_weights_sha256": core.WEIGHTS_SHA, "original_dataset_plan_sha256": core.ORIGINAL_DATASET_PLAN_SHA,
                    "input_fingerprint": core.INPUT_FINGERPRINT, "amendment_fingerprint": "a" * 64,
                    "input_manifest_sha256": core.INPUT_MANIFEST_SHA, "frozen_products_sha256": "f" * 64}
        h = [met(.511), met(.52), met(.519)]
        parity_sha = core.parity_receipt(root, identity, met(.5105), h[0], h[0], good, ident)
        (root / "best_encoder.pt").write_bytes(b"synthetic weights")
        best = {"epoch": 1, **h[1], "checkpoint_sha256": core.sha(root / "best_encoder.pt")}
        selection = {"selected_epoch": 1, "checkpoint_sha256": best["checkpoint_sha256"], "accepted": True, "best": best,
                     "history": h, "identity": identity, "selection_biased_dev": True, "audit_used": False,
                     "fixed_schedule_updates": 750, "epoch0_parity_sha256": parity_sha,
                     "parity_amendment_sha256": core.PARITY_AMENDMENT_SHA}
        core.atomic_json(root / "selection.json", selection)
        core.validate_selection(root, selection, identity); checks += 1
        files = {n: {"size": 0, "sha256": core.signature(n)} for n in ("tokens_dev.npz", "tokens_test.npz", "pool_dev.npz", "pool_test.npz")}
        files["frozen_products.npy"] = {"size": 0, "sha256": "f" * 64}
        bundle = {"manifest": {"pool_fingerprint": "p" * 64, "data_hashes": {"synthetic": "x"}, "files": files},
                  "order": {"products": np.array(["p0", "p1", "p2"]), "dev": np.array(["d0", "d1"]), "test": np.array(["t0", "t1"])},
                  "pools": {s: np.array([[0, 1, -1], [0, 2, -1]], np.int32) for s in ("dev", "test")}}
        unit = F.normalize(torch.arange(1., 25.).reshape(3, 8), dim=1).numpy()
        unit.flags.writeable = False                                     # supplied products are read-only
        bundle["frozen"] = {"products": unit}
        for split in ("dev", "test"):
            core.export_scores(root, split, bundle, unit[:2], unit, selection, identity)
        with np.load(root / "dev_pool_scores.npz") as d, np.load(root / "test_pool_scores.npz") as t:
            cfg = json.loads(str(d["scoring_config_json"]))
            assert str(d["scoring_config_json"]) == str(t["scoring_config_json"])
            assert cfg["kind"] == "e5_query_full_gradcache" and cfg["plan_sha256"] == core.PLAN_SHA
            assert cfg["original_dataset_plan_sha256"] == core.ORIGINAL_DATASET_PLAN_SHA != cfg["plan_sha256"]
            assert cfg["frozen_products_sha256"] == "f" * 64 and cfg["epoch0_parity_sha256"] == parity_sha
            assert cfg["selection_receipt_sha256"] == core.sha(root / "selection.json")
            assert np.isneginf(d["scores"][:, -1]).all() and str(d["model_sha256"]) == best["checkpoint_sha256"]
        checks += 1
        bad = {**bundle, "manifest": {**bundle["manifest"], "files": {**files, "frozen_products.npy": {"size": 0, "sha256": "e" * 64}}}}
        writable = unit.copy()
        assert code(lambda: core.export_scores(root, "dev", {**bundle, "frozen": {"products": writable}}, unit[:2], writable,
                                               selection, identity)) == 7; checks += 1   # writable docs refused
        assert code(lambda: core.export_scores(root, "dev", bad, unit[:2], unit, selection, identity)) == 7; checks += 1
        for change in ({"history": [h[0], met(.505), met(.506)]}, {"selected_epoch": 0}, {"accepted": False}):
            tampered = {**selection, **change}
            core.atomic_json(root / "selection.json", tampered)
            assert code(lambda: core.validate_selection(root, tampered, identity)) != 0
        checks += 1
        core.atomic_json(root / "selection.json", selection)
        receipt = core.read(root / "epoch0_comparison.json"); receipt["product_parity"] = good
        core.atomic_json(root / "epoch0_comparison.json", receipt)
        assert code(lambda: core.validate_selection(root, selection, identity)) == 7; checks += 1   # products must be identity

    out.update(checks=checks, self_test_passed=1)
    print(json.dumps(out, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
