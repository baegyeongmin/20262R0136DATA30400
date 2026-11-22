"""Independent synthetic checks for gpu_ce_bge_large_rank.py (CPU, fabricated tensors only, threads 1).

    OMP_NUM_THREADS=1 python -B -W ignore test_ce_bge_large_independent.py

(1) Large train_update: two simulated ranks x 32 one-query micro-batches, averaged == one 64-query grouped
    loss; repeated on a SECOND update of the same model to prove zero_grad(set_to_none=False) leaves no
    stale gradient. (2) score_pairs position -> (query, product) mapping == direct per-pair logits.
(3) fused_scores weight 0 identity, outside-100 untouched, select100 stable ties. (4) budget formula.
Tiny random XLM-R with dropout 0. No data, tokenizer, real model, GPU or network.
"""
from __future__ import annotations
import copy, json, os, sys
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np
import torch
torch.set_num_threads(1)
import gpu_ce_bge_large_rank as L


def main():
    b = L.companion(); checks = 0; cpu = torch.device("cpu")
    from transformers import XLMRobertaConfig, XLMRobertaForSequenceClassification
    torch.manual_seed(0)
    cfg = XLMRobertaConfig(vocab_size=100, hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=64,
        max_position_embeddings=514, type_vocab_size=1, num_labels=1, hidden_dropout_prob=0., attention_probs_dropout_prob=0.,
        pad_token_id=1, bos_token_id=0, eos_token_id=2)
    model = XLMRobertaForSequenceClassification(cfg)
    rng = np.random.default_rng(1)
    fit = {"q_ids": rng.integers(5, 100, (64, 344)).astype(np.int32), "q_len": rng.integers(4, 20, 64).astype(np.int32),
        "labels": np.arange(64, dtype=np.int64), "negatives": rng.integers(64, 120, (64, 7)).astype(np.int32)}
    docs = {"ids": rng.integers(5, 100, (120, 160)).astype(np.int32), "len": rng.integers(1, 12, 120).astype(np.int32)}
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    captured = []
    real = b.optimizer_update
    b.optimizer_update = lambda m, o, sc, sch: (captured.append([p.grad.clone() for p in m.parameters()]),
        {"applied": 1, "gradient_norm": 0., "gradient_nonfinite": 0})[1]
    def reference(m, idx):
        ref = copy.deepcopy(m); ref.train(); ref.zero_grad(set_to_none=True); logits = []
        for q in idx:
            di = np.r_[fit["labels"][q], fit["negatives"][q]]
            logits.append(b.logits_for(ref, b.pair_inputs(fit, docs, np.repeat(q, 8), di, cpu, pad_to512=True)))
        b.grouped_loss(torch.cat(logits)).backward(); return [p.grad for p in ref.parameters()]
    diffs = []
    try:
        ranks = [copy.deepcopy(model), copy.deepcopy(model)]
        opts = [L.optimizer_for(m, cpu)[0] for m in ranks]
        for step in range(2):  # second step reuses the same models/optimizers: stale grads would show here
            idx = rng.permutation(64); captured.clear()
            for rank in (0, 1):
                L.train_update(b, ranks[rank], opts[rank], None, scaler, fit, docs, idx, cpu, rank=rank, world=2)
            averaged = [(x + y) / 2 for x, y in zip(*captured)]
            diffs.append(max(float((a - r).abs().max()) for a, r in zip(averaged, reference(ranks[0], idx))))
    finally:
        b.optimizer_update = real
    assert max(diffs) < 1e-6, diffs; checks += 2
    # (2) score_pairs mapping on one process (world 1) vs direct logits for every (query, candidate) pair.
    queries = {k: fit[k][:5] for k in ("q_ids", "q_len")}; candidates = rng.integers(0, 120, (5, 100)).astype(np.int32)
    scored = L.score_pairs(b, model, queries, docs, candidates, cpu)
    model.eval()
    with torch.inference_mode():
        qi = np.repeat(np.arange(5), 100); di = candidates.reshape(-1)
        direct = b.logits_for(model, b.pair_inputs(queries, docs, qi, di, cpu, pad_to512=True)).numpy().reshape(5, 100)
    assert scored.shape == (5, 100) and np.allclose(scored, direct, atol=1e-5); checks += 1
    # (3) fusion identity / outside-100 untouched / stable ties in select100.
    pool = np.tile(np.arange(600, dtype=np.int64), (2, 1)); pool[:, -3:] = -1
    inc = {"pool": pool, "scores": np.where(pool >= 0, np.round(rng.normal(size=pool.shape), 1), -np.inf).astype(np.float32)}
    top = L.select100(inc)
    order = np.argsort(-inc["scores"], axis=1, kind="stable")[:, :100]
    assert np.array_equal(top, np.take_along_axis(pool, order, 1)); checks += 1
    s = rng.normal(size=(2, 100)).astype(np.float32)
    assert np.array_equal(L.fused_scores(inc, top, s, 0.), inc["scores"]); checks += 1
    fused = L.fused_scores(inc, top, s, 2.); inside = np.zeros_like(pool, bool)
    for i in range(2): inside[i, np.isin(pool[i], top[i])] = True
    assert np.array_equal(fused[~inside], inc["scores"][~inside]) and not np.array_equal(fused[inside], inc["scores"][inside]); checks += 1
    # (4) budget: cold + 249*max(last2) + 2385800/min(rate) + 16*max(write,restore) + 3600.
    prof = {"training_seconds": [30., 10., 12.], "inference_pairs_per_second": [150., 140., 145.],
        "checkpoint_write_seconds": 40., "checkpoint_restore_seconds": 55.}
    est = L.budget_estimate(prof, 25200.)
    assert est["estimated_seconds"] == 30. + 249 * 12. + 2385800 / 140. + 16 * 55. + 3600.; checks += 1
    print(json.dumps({"checks": checks, "ddp_grad_diff_step1": diffs[0], "ddp_grad_diff_step2": diffs[1], "self_test_passed": 1}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
