"""Independent synthetic checks for gpu_ce_bge_rank.py (CPU, fabricated tensors only, threads 1).

    OMP_NUM_THREADS=1 python -B -W ignore test_ce_bge_independent.py

Native XLM-R pair packing at the 344 + 160 + 4 = 508 boundary (pad 512, no token_type_ids), query
packing (68-token head/tail per review, 4 internal SEP, empty reviews), DDP gradient normalization
(two simulated ranks x 32 one-query micro-batches averaged == one 64-query grouped-softmax loss),
fusion weight 0 identity and RRF offset, 8-trial selection order/ties/baseline, budget formula.
Tiny random XLM-R, dropout 0. No data, tokenizer, vocabulary, real model or network.
"""
from __future__ import annotations

import copy
import json
import sys

import numpy as np
import torch

torch.set_num_threads(1)
import gpu_ce_bge_rank as bge


def code(fn):
    try:
        fn()
    except bge.Error as error:
        return error.code
    return 0


class FakeTokenizer:
    """Maps each whitespace token to a fixed id; enough to test packing arithmetic."""
    def __call__(self, texts, add_special_tokens=False, truncation=False, verbose=False, max_length=None):
        ids = [[5 + (len(w) % 90) for w in t.split()] for t in texts]
        if truncation and max_length: ids = [x[:max_length] for x in ids]
        return {"input_ids": ids}


def main():
    checks = 0
    # (1) query packing: 5 x 68 head/tail + 4 SEP = 344 max; empty review keeps a boundary
    long_review = {"text": " ".join(["w" * (i % 7 + 1) for i in range(200)])}
    rows = [{"reviews": [long_review] * 5}, {"reviews": [{"text": ""}, long_review, {"text": "a b"}, {"text": ""}, long_review]}]
    packed = bge.pack_queries(rows, FakeTokenizer())
    bge.validate_tokens(packed)
    assert packed["q_len"][0] == 344 and packed["q_boundaries"][0].tolist() == [68, 137, 206, 275, 344]
    assert packed["q_boundaries"][1].tolist() == [0, 69, 72, 73, 142] and packed["q_len"][1] == 142; checks += 1
    full = [5 + (len("w" * (i % 7 + 1)) % 90) for i in range(200)]
    assert packed["q_ids"][0, :68].tolist() == full[:34] + full[-34:]; checks += 1          # head/tail split
    # (2) native pair at the 508 boundary: <s> Q </s></s> D </s>, padded to 512, no segment ids
    docs = {"ids": np.full((1, 160), 7, np.int32), "len": np.array([160], np.int32)}
    inputs = bge.pair_inputs(packed, docs, [0], [0], torch.device("cpu"))
    ids, mask = inputs["input_ids"][0].tolist(), inputs["attention_mask"][0].tolist()
    assert set(inputs) == {"input_ids", "attention_mask"} and len(ids) == 512 and sum(mask) == 508
    assert ids[0] == 0 and ids[345:347] == [2, 2] and ids[347:507] == [7] * 160 and ids[507] == 2 and ids[508:] == [1] * 4
    assert ids[1:345] == packed["q_ids"][0].tolist(); checks += 1
    # (3) DDP normalization: mean of two ranks' accumulated grads == one 64-query grouped loss
    from transformers import XLMRobertaConfig, XLMRobertaForSequenceClassification
    torch.manual_seed(0)
    cfg = XLMRobertaConfig(vocab_size=100, hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=64,
                           max_position_embeddings=514, type_vocab_size=1, num_labels=1, hidden_dropout_prob=0.,
                           attention_probs_dropout_prob=0., pad_token_id=1, bos_token_id=0, eos_token_id=2)
    model = XLMRobertaForSequenceClassification(cfg)
    rng = np.random.default_rng(1)
    fit = {"q_ids": rng.integers(5, 100, (64, 344)).astype(np.int32), "q_len": rng.integers(4, 20, 64).astype(np.int32),
           "labels": np.arange(64, dtype=np.int32), "negatives": rng.integers(64, 120, (64, 7)).astype(np.int32)}
    dd = {"ids": rng.integers(5, 100, (120, 160)).astype(np.int32), "len": rng.integers(1, 12, 120).astype(np.int32)}
    indices = rng.permutation(64)
    captured = []
    real_update = bge.optimizer_update
    bge.optimizer_update = lambda m, o, s, sch: (captured.append([p.grad.clone() for p in m.parameters()]),
                                                 {"applied": 1, "gradient_norm": 0., "gradient_nonfinite": 0})[1]
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    try:
        for rank in (0, 1):
            m = copy.deepcopy(model); opt = torch.optim.SGD(m.parameters(), lr=0.)
            bge.train_update(m, opt, None, scaler, fit, dd, indices, torch.device("cpu"), rank=rank, world=2)
    finally:
        bge.optimizer_update = real_update
    averaged = [(a + b) / 2 for a, b in zip(*captured)]
    ref = copy.deepcopy(model); ref.train()
    logits = []
    for q in indices:
        di = np.r_[fit["labels"][q], fit["negatives"][q]]
        logits.append(bge.logits_for(ref, bge.pair_inputs(fit, dd, np.repeat(q, 8), di, torch.device("cpu"))))
    bge.grouped_loss(torch.cat(logits)).backward()
    diff = max(float((a - p.grad).abs().max()) for a, p in zip(averaged, ref.parameters()))
    assert diff < 1e-6, diff; checks += 1
    # (4) fusion: weight 0 is the incumbent unchanged; RRF 1/(31+rank) on the 50 shortlist
    parent = np.tile(np.arange(60), (2, 1)).astype(np.int64); parent[:, -2:] = -1
    inc = np.where(parent >= 0, rng.normal(size=parent.shape), -np.inf).astype(np.float32)
    short = np.tile(np.arange(50), (2, 1)); scores = rng.normal(size=(2, 50)).astype(np.float32)
    assert np.array_equal(bge.fused_scores(parent, inc, short, scores, 0.), inc); checks += 1
    terms = bge.source_rrf(scores)
    assert np.isclose(terms[0, int(np.argmax(scores[0]))], 1 / 31) and np.isclose(terms[0].min(), 1 / 80); checks += 1
    fused = bge.fused_scores(parent, inc, short, scores, 2.)
    assert np.allclose(fused[:, :50], inc[:, :50] + 2 * terms) and np.array_equal(fused[:, 50:], inc[:, 50:]); checks += 1
    # (5) 8 trials: epoch outer / weight inner, earliest tie, every weight 0 == baseline, strict gain
    hist = [{"epoch": e, "new_rrf_weight": w, "fused_r10": v} for e, row in ((0, [.7395, .74, .7405, .7405]), (1, [.7395, .7405, .73, .72])) for w, v in zip(bge.GRID, row)]
    best, accepted = bge.choose_trial(hist, .7395)
    assert (best["epoch"], best["new_rrf_weight"], accepted) == (0, 2., True); checks += 1
    flat = [{**h, "fused_r10": .7395} for h in hist]
    assert bge.choose_trial(flat, .7395)[1] is False; checks += 1
    bad = copy.deepcopy(hist); bad[4]["fused_r10"] = .74
    assert code(lambda: bge.choose_trial(bad, .7395)) == 7; checks += 1
    # (6) budget: cold once + max(last two) x (attempts-1) + pairs / min rate + reserve
    est = bge.budget_estimate([30., 10., 12.], [500., 400., 450.], 1e9)
    assert est["estimated_seconds"] == 30. + 12. * 249 + 1192900 / 400. + 900.; checks += 1
    assert bge.budget_estimate([30., 10., 12.], [500., 400., 450.], 1e9, attempts=0, inference_pairs=0)["estimated_seconds"] == 900.
    checks += 1
    print(json.dumps({"checks": checks, "ddp_grad_diff": diff, "self_test_passed": 1}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
