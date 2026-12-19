"""v8 plus a Qwen3-Embedding-8B expert in the linear fusion (public 0.85074, 2026-12-10).

The expert: qwen_embed_expert_v1.py on SageMaker (L4), frozen catalog embeddings + query-side LoRA r16,
trained on 17101 train queries with the team's 2000-query dev held out (--team_dev), stopped at step
1000/2137 for budget. Its pool-aligned scores for the team dev and for test are stored in
output/qwen3_8b_query_lora_20261210 (see provenance.json). It adds 4 features to v8's 44 (within-query
z-score, gap to the query's top, RRF term, presence); the linear fusion is refit on the team dev and
the rest of the pipeline is v8/v6 unchanged.
Dev, 4-fold query CV, after the team balancer: v8 1537 / 1538 / 1535 -> 1600 / 1602 / 1583 hits.
"""
import numpy as np
import review_memory_fusion_v1 as v1
import review_memory_fusion_v4 as v4
import review_memory_fusion_v6 as v6
import review_memory_fusion_v7 as v7
import review_memory_fusion_v8 as v8

OUT = v1.ROOT / "output/submission_20261210_review_memory_fusion_v9/2025320605_final.csv"
Q8 = v1.ROOT / "output/qwen3_8b_query_lora_20261210"
Q8_SCALE = 1.0  # multiplier on the fitted Qwen-8B feature weights (v10 uses 1.5)


def q8_features(pool, q):
    p = (pool >= 0) & np.isfinite(q); a = np.where(p, q, np.nan)
    z = (a - np.nanmean(a, 1, keepdims=True)) / (np.nanstd(a, 1, keepdims=True) + 1e-6)
    rk = np.argsort(np.argsort(-np.where(p, a, -np.inf), 1, kind="stable"), 1, kind="stable")
    g = a - np.nanmax(a, 1, keepdims=True)
    f = np.stack([np.where(p, z, -3), np.where(p, g, np.nanpercentile(g, 1)), np.where(p, 1. / (31 + rk), 0), p.astype(float)], -1)
    return np.nan_to_num(f)


def linear_score(pool, raw):
    dpool, gold, draw, src, ranks = v7.dev_inputs()
    team = np.load(Q8 / "team_dev.npz"); assert np.array_equal(team["pool"], dpool)  # same 2000 queries, same order
    dq = np.load(Q8 / "team_dev_pool_scores.npz")["pool_scores"].astype(np.float64)
    X = np.concatenate([v8.lin_features(dpool, draw, {s: v7.align(dpool, *src[s]) for s in v7.SRC}, ranks), q8_features(dpool, dq)], -1)
    w, mu, sd = v8.softmax_fit(X, dpool >= 0, dpool == gold[:, None]); del X
    w[-4:] *= Q8_SCALE
    tq = np.load(Q8 / "test_pool_scores.npz")["pool_scores"].astype(np.float64)
    assert np.array_equal(np.isnan(tq), pool < 0)
    sp = np.load(v1.ROOT / "output/kaggle_20261123/swc_rank_pack/test.npz"); assert np.array_equal(sp["pool"], pool)
    A = {s: (lambda z: v7.align(pool, z["pool"], z["scores"]))(np.load(v1.ROOT / v7.TEST_SCORES[s])) for s in v7.SRC}
    score = np.zeros(pool.shape); C = v8.CHUNK
    for a in range(0, len(pool), C):
        X = np.concatenate([v8.lin_features(pool[a:a + C], raw[a:a + C], {s: A[s][a:a + C] for s in v7.SRC},
                                            {s: sp[s + "_rank"][a:a + C] for s in v7.RANKS}), q8_features(pool[a:a + C], tq[a:a + C])], -1)
        score[a:a + C] = ((X - mu) / sd) @ w
    return score


if __name__ == "__main__":
    v4.build(OUT, v6.target_weights, lambda pool, raw: v8.linear_transform(pool, raw, linear_score))
