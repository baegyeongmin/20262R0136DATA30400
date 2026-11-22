"""Independent synthetic GradCache check for gpu_e5_dual.py (fabricated tensors only, CPU, FP32).

    python test_e5_dual_gradcache.py

A tiny random BERT with dropout > 0 is trained for one update two ways from identical weights and
RNG: (1) the uncached reference -- one forward over the whole batch with grad, loss.backward();
(2) GradCache -- no-grad embedding pass per micro-batch with RNG capture, loss on detached
representations, then per micro-batch RNG-restored recomputation and surrogate backward.
Parameter gradients must be allclose. Negative controls prove the test is sensitive: replay
without RNG restore, and dividing the surrogate by the micro-batch count, must both FAIL.
The loss is the plan's: multi-positive query->document in-batch softmax plus 0.25 x
positive-document->query, cosine / 0.03, positives decided by product identity (an ID that is
query i's hard negative and query j's gold is a positive for j).

If gpu_e5_dual is importable and exposes the core functions named in CORE_API, the same
comparison is run against them (adapter section); otherwise that part is reported as skipped.
No data, tokens, vocabulary or artifacts are opened. Numeric stdout only.
"""
from __future__ import annotations

import copy
import importlib
import json
import sys

import torch
import torch.nn.functional as F

TEMPERATURE, D2Q = .03, .25
CORE_API = ("encode_pool", "multi_positive_loss", "gradcache_backward", "optimizer_update",
            "rng_state", "restore_rng", "save_checkpoint", "load_checkpoint", "training_batches",
            "content_groups", "epoch3_allowed", "baseline_gate", "parameter_hash", "seed_all",
            "portability_gate", "vector_parity", "parity_receipt", "PORTABILITY_POLICY", "MINIMUM_ROW_COSINE")


def tiny_bert(seed=0):
    from transformers import BertConfig, BertModel
    torch.manual_seed(seed)
    config = BertConfig(vocab_size=97, hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                        intermediate_size=64, max_position_embeddings=64, hidden_dropout_prob=.1,
                        attention_probs_dropout_prob=.1, attn_implementation="eager")
    model = BertModel(config, add_pooling_layer=False)
    model.train()
    return model


def encode(model, ids, mask):
    hidden = model(input_ids=ids, attention_mask=mask).last_hidden_state
    m = mask.unsqueeze(-1).to(hidden.dtype)
    return F.normalize((hidden * m).sum(1) / m.sum(1).clamp_min(1e-9), dim=-1).float()


def contrastive(q, d, q_ids, d_ids):
    """q: [B,H] queries; d: [N,H] documents (positives first, then negatives); ids are product IDs."""
    logits = q @ d.T / TEMPERATURE
    pos = q_ids[:, None] == d_ids[None, :]
    assert bool(pos.any(1).all())
    q2d = (torch.logsumexp(logits, 1) - torch.logsumexp(logits.masked_fill(~pos, -1e9), 1)).mean()
    b = len(q_ids)
    d2q_logits = d[:b] @ q.T / TEMPERATURE                           # positive documents -> queries
    pos_t = d_ids[:b, None] == q_ids[None, :]
    d2q = (torch.logsumexp(d2q_logits, 1) - torch.logsumexp(d2q_logits.masked_fill(~pos_t, -1e9), 1)).mean()
    return q2d + D2Q * d2q


def fabricated(seed=1, b=8, length=12):
    g = torch.Generator().manual_seed(seed)
    q_tok = torch.randint(1, 97, (b, length), generator=g)
    d_tok = torch.randint(1, 97, (2 * b, length), generator=g)
    mask_q = torch.ones(b, length, dtype=torch.long); mask_q[:, -3:] = torch.randint(0, 2, (b, 3), generator=g)
    mask_d = torch.ones(2 * b, length, dtype=torch.long); mask_d[:, -4:] = torch.randint(0, 2, (2 * b, 4), generator=g)
    q_ids = torch.arange(b)                                          # query i's gold product = i
    d_ids = torch.cat([torch.arange(b), torch.arange(100, 100 + b)])  # positives then hard negatives
    d_ids[b + 2] = 5                                                 # query 2's hard negative == query 5's gold
    d_tok[b + 2] = d_tok[5]
    return q_tok, mask_q, d_tok, mask_d, q_ids, d_ids


def reference_grads(model, data, micro=4):
    """Uncached reference: the SAME micro-batch forwards (so dropout draws the same RNG stream), but
    every graph is kept and one ordinary loss.backward() runs over the whole batch."""
    q_tok, mq, d_tok, md, q_ids, d_ids = data
    torch.manual_seed(123)
    seqs = torch.cat([q_tok, d_tok]); masks = torch.cat([mq, md])
    reps = torch.cat([encode(model, seqs[s:s + micro], masks[s:s + micro]) for s in range(0, len(seqs), micro)])
    loss = contrastive(reps[:len(q_tok)], reps[len(q_tok):], q_ids, d_ids)
    model.zero_grad(set_to_none=True)
    loss.backward()
    return float(loss.detach()), {n: p.grad.clone() for n, p in model.named_parameters()}


def gradcache_grads(model, data, micro=4, restore_rng=True, divide=False):
    """Reference GradCache with the SAME RNG stream as reference_grads (one forward per micro-batch
    over the concatenated sequence list, in the same order)."""
    q_tok, mq, d_tok, md, q_ids, d_ids = data
    seqs = torch.cat([q_tok, d_tok]); masks = torch.cat([mq, md])
    torch.manual_seed(123)
    chunks, states, cached = [], [], []
    with torch.no_grad():
        for start in range(0, len(seqs), micro):
            states.append(torch.get_rng_state())
            chunks.append((seqs[start:start + micro], masks[start:start + micro]))
            cached.append(encode(model, *chunks[-1]))
    reps = torch.cat(cached).detach().requires_grad_(True)
    loss = contrastive(reps[:len(q_tok)], reps[len(q_tok):], q_ids, d_ids)
    loss.backward()
    grads = reps.grad.split([len(c[0]) for c in chunks])
    model.zero_grad(set_to_none=True)
    replay = 0.
    for state, (ids, mask), rep_cached, grad in zip(states, chunks, cached, grads):
        if restore_rng:
            torch.set_rng_state(state)
        rep = encode(model, ids, mask)
        replay = max(replay, float((rep - rep_cached).abs().max()))
        surrogate = (rep * grad).sum() / (len(chunks) if divide else 1)
        surrogate.backward()
    return float(loss.detach()), {n: p.grad.clone() for n, p in model.named_parameters()}, replay


def batch_for(generator, b=8, length=12):
    q = torch.randint(1, 97, (b, length), generator=generator)
    d = torch.randint(1, 97, (2 * b, length), generator=generator)
    ones_q, ones_d = torch.ones(b, length, dtype=torch.long), torch.ones(2 * b, length, dtype=torch.long)
    return q, ones_q, d, ones_d, torch.arange(b), torch.cat([torch.arange(b), torch.arange(100, 100 + b)])


def train(model, total=6, stop_after=None, state=None, micro=4):
    """Reference resumable GradCache trainer: AdamW + warm-up/cosine LambdaLR over a FIXED total,
    data generator and global (dropout) RNG carried in the state. Returns (model, state|None)."""
    import io, math
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=.01)
    warm = max(1, round(.05 * total))
    schedule = lambda k: (k + 1) / warm if k < warm else .5 * (1 + math.cos(math.pi * (k - warm) / max(1, total - warm)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    data, step = torch.Generator().manual_seed(7), 0
    if state is not None:
        value = torch.load(io.BytesIO(state), weights_only=False)
        model.load_state_dict(value["model"]); optimizer.load_state_dict(value["optimizer"])
        scheduler.load_state_dict(value["scheduler"]); data.set_state(value["data_rng"])
        torch.set_rng_state(value["torch_rng"]); step = value["step"]
    else:
        torch.manual_seed(123)
    while step < total:
        batch = batch_for(data)
        q_tok, mq, d_tok, md, q_ids, d_ids = batch
        seqs, masks = torch.cat([q_tok, d_tok]), torch.cat([mq, md])
        states, cached = [], []
        with torch.no_grad():
            for s in range(0, len(seqs), micro):
                states.append(torch.get_rng_state()); cached.append(encode(model, seqs[s:s + micro], masks[s:s + micro]))
        after = torch.get_rng_state()
        reps = torch.cat(cached).requires_grad_(True)
        contrastive(reps[:len(q_tok)], reps[len(q_tok):], q_ids, d_ids).backward()
        optimizer.zero_grad(set_to_none=True)
        for k, (st, g) in enumerate(zip(states, reps.grad.split(micro))):
            torch.set_rng_state(st)
            (encode(model, seqs[k * micro:(k + 1) * micro], masks[k * micro:(k + 1) * micro]) * g).sum().backward()
        torch.set_rng_state(after)          # continue the stream as if each micro-batch ran once
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step(); scheduler.step(); step += 1
        if stop_after is not None and step == stop_after:
            buf = io.BytesIO()
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(), "data_rng": data.get_state(),
                        "torch_rng": torch.get_rng_state(), "step": step}, buf)
            return model, buf.getvalue()
    return model, None


def max_diff(a, b):
    return max(float((a[n] - b[n]).abs().max()) for n in a)


def allclose(a, b):
    return all(torch.allclose(a[n], b[n], rtol=1e-4, atol=1e-6) for n in a)


def core_api_checks():
    """Independent checks of gpu_e5_dual's real functions (fabricated tensors, CPU, FP32)."""
    import tempfile
    from pathlib import Path
    import numpy as np
    core = importlib.import_module("gpu_e5_dual")
    missing = [n for n in CORE_API if not hasattr(core, n)]
    assert not missing, missing
    checks, out = 0, {}

    def code(fn):
        try:
            fn()
        except core.Error as error:
            return error.code
        return 0

    def batches(tok, mask, micro):
        return [{"ids": tok[s:s + micro], "mask": mask[s:s + micro]} for s in range(0, len(tok), micro)]

    q_tok, mq, d_tok, md, q_ids, d_ids = fabricated()
    # (1) core loss == independent formula, incl. a doc that is i's hard negative and j's gold
    g = torch.Generator().manual_seed(3)
    q = F.normalize(torch.randn(8, 16, generator=g), dim=-1)
    d = F.normalize(torch.randn(16, 16, generator=g), dim=-1)
    assert abs(float(core.multi_positive_loss(q, d, q_ids, d_ids)) - float(contrastive(q, d, q_ids, d_ids))) < 1e-5
    checks += 1
    # (2) gradcache_backward == uncached same-micro-batch reference; RNG stream continues as uncached
    base = tiny_bert()
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    for micro in (1, 3, 4):
        ref, gc_model = copy.deepcopy(base), copy.deepcopy(base)
        torch.manual_seed(123)
        qs = torch.cat([core.encode_pool(ref, b) for b in batches(q_tok, mq, micro)])
        ds = torch.cat([core.encode_pool(ref, b) for b in batches(d_tok, md, micro)])
        ref.zero_grad(set_to_none=True)
        core.multi_positive_loss(qs, ds, q_ids, d_ids).backward()
        after_reference = torch.get_rng_state()
        torch.manual_seed(123)
        got = core.gradcache_backward(gc_model, batches(q_tok, mq, micro), batches(d_tok, md, micro),
                                      q_ids, d_ids, scaler)
        diff = max(float((a.grad - b.grad).abs().max()) for a, b in zip(ref.parameters(), gc_model.parameters()))
        assert got["replay_max_abs"] <= 1e-6 and diff < 1e-5, (micro, diff)
        assert torch.equal(torch.get_rng_state(), after_reference)
        checks += 1
        out["core_max_grad_diff_micro%d" % micro] = diff

    # (3) a forward that is not reproducible under RNG restore must abort with code 8
    class Noisy(torch.nn.Module):
        def __init__(self, model):
            super().__init__(); self.model = model; self.calls = 0
        def forward(self, input_ids, attention_mask):
            hidden = self.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            self.calls += 1
            return type("O", (), {"last_hidden_state": hidden + 1e-3 * self.calls})()
    noisy = Noisy(copy.deepcopy(base)).train()
    assert code(lambda: core.gradcache_backward(noisy, batches(q_tok, mq, 4), batches(d_tok, md, 4),
                                                q_ids, d_ids, scaler)) == 8
    checks += 1

    # (4) optimizer_update: a skipped fp16 step (scale drop) must not advance the scheduler
    model = copy.deepcopy(base); opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: 1.)
    class Skipping:
        def __init__(self): self.scale = 4.
        def unscale_(self, o): pass
        def step(self, o): pass
        def update(self): self.scale /= 2
        def get_scale(self): return self.scale
    for p_ in model.parameters():
        p_.grad = torch.zeros_like(p_)
    applied, _ = core.optimizer_update(model, opt, Skipping(), sched)
    assert applied == 0 and sched.last_epoch == 0; checks += 1
    applied, _ = core.optimizer_update(model, opt, scaler, sched)
    assert applied == 1 and sched.last_epoch == 1; checks += 1

    # (5) deterministic resume through the core checkpoint API, incl. numpy negative sampling
    def run_steps(model, opt, sched, n):
        for _ in range(n):
            opt.zero_grad(set_to_none=True)
            pick = torch.as_tensor(np.random.randint(16, size=8)) % 8   # stands in for hard-negative sampling
            docs = d_tok.clone(); docs[8:] = d_tok[8 + pick]
            core.gradcache_backward(model, batches(q_tok, mq, 4), batches(docs, md, 4), q_ids, d_ids, scaler)
            core.optimizer_update(model, opt, scaler, sched)
    def fresh(seed):
        m = tiny_bert(seed); o = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=.01)
        return m, o, torch.optim.lr_scheduler.LambdaLR(o, lambda k: 1. - k / 10)
    core.seed_all(42); m1, o1, s1 = fresh(0); run_steps(m1, o1, s1, 4); expected = core.parameter_hash(m1)
    core.seed_all(42); m2, o2, s2 = fresh(0); run_steps(m2, o2, s2, 2)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "last.pt"
        core.save_checkpoint(path, m2, o2, scaler, s2, {"cursor": 16}, {"synthetic": 1})
        core.seed_all(7); m3, o3, s3 = fresh(99)                      # different init and RNG, then load
        state = core.load_checkpoint(path, m3, o3, scaler, s3, {"synthetic": 1})
        run_steps(m3, o3, s3, 2)
        assert state == {"cursor": 16} and core.parameter_hash(m3) == expected; checks += 1
        assert code(lambda: core.load_checkpoint(path, m3, o3, scaler, s3, {"synthetic": 2})) == 7; checks += 1

    # (6) dev labels cannot change the training stream
    rng = np.random.default_rng(0)
    products = {"ids": rng.integers(1, 90, (40, 6)).astype(np.int32), "mask": np.ones((40, 6), np.uint8)}
    fit_tokens = {"ids": rng.integers(1, 90, (16000, 6)).astype(np.int32), "mask": np.ones((16000, 6), np.uint8)}
    groups = np.arange(40)
    negatives = (np.arange(16000)[:, None] + np.arange(1, 17)[None, :]) % 40
    fit_labels = np.arange(16000) % 40
    streams = []
    for dev_labels in (np.zeros(2000, np.int64), rng.integers(0, 40, 2000)):
        bundle = {"labels": {"fit": fit_labels, "dev": dev_labels}, "tokens": {"fit": fit_tokens, "products": products}}
        np.random.seed(5)
        qb, db, qi, di = core.training_batches(bundle, groups, negatives, {"order": np.arange(16000), "cursor": 64},
                                               torch.device("cpu"), 16)
        streams.append([b["ids"].numpy().tobytes() for b in qb + db] + [np.asarray(qi).tobytes(), np.asarray(di).tobytes()])
    assert streams[0] == streams[1]; checks += 1

    # (7) content duplicates share a group; epoch-3 rule; strict epoch-0 gate
    dup = {"ids": np.array([[1, 2, 0], [1, 2, 0], [3, 4, 0]], np.int32), "mask": np.array([[1, 1, 0]] * 3, np.uint8)}
    gr = core.content_groups(dup)
    assert gr[0] == gr[1] != gr[2]; checks += 1
    assert core.epoch3_allowed([{}, {"pool_r10": .5}, {"pool_r10": .5005}])
    assert not core.epoch3_allowed([{}, {"pool_r10": .5}, {"pool_r10": .5}]); checks += 1
    # (8) amendment v2 portability policy (historical REFERENCE is schema-only, never a gate)
    core.baseline_gate({**core.REFERENCE, "full_r10": .4990}); checks += 1          # historical value not gated
    assert code(lambda: core.baseline_gate({"full_r1": .2})) == 9; checks += 1         # schema still enforced
    assert core.PORTABILITY_POLICY == {"min_mean_cosine": .9999, "max_abs_diff": .005, "max_pool_recall_gap": .002}
    assert core.MINIMUM_ROW_COSINE == .99999; checks += 1
    good = {"mean_cosine": .99999988, "min_cosine": .99999, "max_abs_diff": .000245}
    m = lambda pool: {"full_r1": .2285, "full_r10": .5, "full_r200": .909, "pool_r10": pool}
    gate = lambda q=good, p=good, frozen=.5105, mixed=.511, fresh=.511: core.portability_gate(q, p, m(frozen), m(mixed), m(fresh))
    gate(); checks += 1                                                          # observed run-2 values pass
    for bad in ({"max_abs_diff": .005}, {"mean_cosine": .9999}, {"min_cosine": .999989}):
        assert code(lambda: gate(q={**good, **bad})) == 9 and code(lambda: gate(p={**good, **bad})) == 9
        checks += 1                                                              # strict .005 / .9999; row min
    assert code(lambda: gate(fresh=.508)) == 9 and code(lambda: gate(mixed=.5130)) == 9; checks += 1   # 5-query gap
    gate(fresh=.5120, mixed=.5090); checks += 1                                  # 3-query gaps pass
    # (9) vector_parity cosines must stay <= 1 (fusion requires 0..1), at the real dimension 768
    rng = np.random.default_rng(1)
    frozen = rng.normal(size=(2000, 768)).astype(np.float32)
    frozen /= np.linalg.norm(frozen, axis=1, keepdims=True)
    stats = core.vector_parity(frozen.copy(), frozen)
    out["identical_vector_mean_cosine_minus_1"] = stats["mean_cosine"] - 1.
    assert stats["max_abs_diff"] == 0. and stats["min_cosine"] <= 1. and stats["mean_cosine"] <= 1., stats
    checks += 1
    # (10) parity_receipt: written only on pass; rerun is idempotent; changed content refused
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        identity = {"synthetic": 1}
        assert code(lambda: core.parity_receipt(root, identity, m(.5105), m(.511), m(.508), good, good)) == 9
        assert not (root / "epoch0_comparison.json").exists(); checks += 1
        first = core.parity_receipt(root, identity, m(.5105), m(.511), m(.511), good, good)
        assert core.parity_receipt(root, identity, m(.5105), m(.511), m(.511), good, good) == first
        assert code(lambda: core.parity_receipt(root, identity, m(.5105), m(.511), m(.5115), good, good)) == 7
        checks += 1
    # (11) LAST: an exact .002 gap (4 of 2,000 queries) must be accepted by the declared "<= .002" rule.
    # Float abs(.5125 - .5105) == 0.0020000000000000018 > .002, so a float comparison rejects it.
    four = code(lambda: gate(fresh=.5125))
    out["exact_gap_002_accepted"] = int(four == 0)
    assert four == 0, "exact 4-query gap rejected: compare gaps in query counts (<= 4 of 2000)"
    checks += 1
    return checks, out


def main():
    checks, out = 0, {}
    base = tiny_bert()
    data = fabricated()
    loss_ref, g_ref = reference_grads(copy.deepcopy(base), data)
    # positive mask sanity: query 5 has two positive columns (its gold + query 2's hard negative)
    q_ids, d_ids = data[4], data[5]
    pos = q_ids[:, None] == d_ids[None, :]
    assert int(pos[5].sum()) == 2 and int(pos[2].sum()) == 1; checks += 1
    loss_gc, g_gc, replay = gradcache_grads(copy.deepcopy(base), data)
    assert abs(loss_gc - loss_ref) < 1e-6 and replay < 1e-6 and allclose(g_ref, g_gc); checks += 1
    out["reference_max_grad_diff"] = max_diff(g_ref, g_gc)
    _, g_norng, replay_norng = gradcache_grads(copy.deepcopy(base), data, restore_rng=False)
    assert replay_norng > 1e-4 and not allclose(g_ref, g_norng); checks += 1   # control: RNG restore matters
    _, g_div, _ = gradcache_grads(copy.deepcopy(base), data, divide=True)
    assert not allclose(g_ref, g_div); checks += 1                              # control: no /n_micro
    for micro in (1, 3, 24):                                                    # any micro-batch size
        _, g_r = reference_grads(copy.deepcopy(base), data, micro=micro)
        _, g_m, r_m = gradcache_grads(copy.deepcopy(base), data, micro=micro)
        assert r_m < 1e-6 and allclose(g_r, g_m); checks += 1
    full, _ = train(copy.deepcopy(base))
    _, saved = train(copy.deepcopy(base), stop_after=3)
    resumed, _ = train(tiny_bert(seed=99), state=saved)                       # different init, then load
    assert all(torch.equal(a, b) for a, b in zip(full.state_dict().values(), resumed.state_dict().values())); checks += 1
    _, saved_bad = train(copy.deepcopy(base), stop_after=3)
    import io
    value = torch.load(io.BytesIO(saved_bad), weights_only=False); value.pop("torch_rng")
    buf = io.BytesIO(); torch.save({**value, "torch_rng": torch.manual_seed(5).get_state()}, buf)
    broken, _ = train(tiny_bert(seed=99), state=buf.getvalue())              # control: lost dropout RNG
    assert not all(torch.equal(a, b) for a, b in zip(full.state_dict().values(), broken.state_dict().values())); checks += 1
    core_checks, core_out = core_api_checks()
    checks += core_checks; out.update(core_out)
    out.update(checks=checks, self_test_passed=1)
    print(json.dumps({k: v for k, v in out.items() if isinstance(v, (int, float))}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
