"""v7 with a linear listwise expert fusion instead of LightGBM (public 0.83462, 2026-12-10).

Per (query, candidate) in the parent 600 pool: for each of 9 scored experts its within-query z-score,
gap to the query's top score, RRF term 1/(31+rank) and presence; for the 3 rank-only experts the RRF
term and presence; plus the RRF sum and its z-score (44 features, standardized on dev). A linear score
is fit with a softmax over each dev query's pool (L2 1.0), on the team's 2000-query held-out dev.
A per-query softmax of sum_s w_s*score_s/T_s is a product of experts, so this also covers calibrated
probability fusion. The test order is the linear score alone; RRF's per-row values are reassigned in
that order and the v6 memory boost, gold-likeness targets and balancer run unchanged.
Dev, 4-fold query CV, after the team balancer: 1511 -> 1537 / 1538 / 1535 (v7 LightGBM blend: 1520 / 1517 / 1537).
"""
import numpy as np
from scipy.optimize import minimize
import review_memory_fusion_v1 as v1
import review_memory_fusion_v4 as v4
import review_memory_fusion_v6 as v6
import review_memory_fusion_v7 as v7

OUT = v1.ROOT / "output/submission_20261210_review_memory_fusion_v8/2025320605_final.csv"
CHUNK = 2000  # rows per feature block; the absent-gap fill is a per-block 1st percentile, so keep it fixed


def lin_features(pool, raw, A, R):
    v = pool >= 0; f = []
    zq = lambda x: (x - np.nanmean(x, 1, keepdims=True)) / (np.nanstd(x, 1, keepdims=True) + 1e-6)
    for s in v7.SRC:
        a = A[s]; p = np.isfinite(a)
        rk = np.argsort(np.argsort(-np.where(p, a, -np.inf), 1, kind="stable"), 1, kind="stable")
        g = a - np.nanmax(a, 1, keepdims=True)
        f += [np.where(p, zq(a), -3), np.where(p, g, np.nanpercentile(g, 1)), np.where(p, 1. / (31 + rk), 0), p.astype(float)]
    for s in v7.RANKS:
        r = R[s]; f += [np.where(r >= 0, 1. / (31 + r), 0), (r >= 0).astype(float)]
    raw = raw.astype(np.float64); f += [raw, zq(np.where(v, raw, np.nan))]
    return np.nan_to_num(np.stack(f, -1), nan=0.0)


def fit_linear():
    pool, gold, raw, src, ranks = v7.dev_inputs()
    X = lin_features(pool, raw, {s: v7.align(pool, *src[s]) for s in v7.SRC}, ranks)
    v = pool >= 0; y = pool == gold[:, None]
    return softmax_fit(X, v, y)


def softmax_fit(X, v, y):
    """Standardize on real candidates, then fit w with a softmax over each query's pool (L2 1.0). Returns w, mu, sd."""
    mu, sd = X[v].mean(0), X[v].std(0) + 1e-9; X = (X - mu) / sd
    idx = np.where(y.any(1))[0]; Xi, vi, yi = X[idx], v[idx], y[idx]
    def obj(w):
        s = np.where(vi, Xi @ w, -np.inf); m = s.max(1, keepdims=True); e = np.exp(s - m); Z = e.sum(1, keepdims=True)
        ll = np.where(yi, s, 0).sum(1) - (m[:, 0] + np.log(Z[:, 0]))
        return -ll.sum() + w @ w, np.einsum("nw,nwf->f", e / Z - yi, Xi) + 2 * w
    return minimize(obj, np.zeros(X.shape[-1]), jac=True, method="L-BFGS-B").x, mu, sd


def linear_score(pool, raw):
    w, mu, sd = fit_linear()
    sp = np.load(v1.ROOT / "output/kaggle_20261123/swc_rank_pack/test.npz")
    assert np.array_equal(sp["pool"], pool)
    A = {s: (lambda z: v7.align(pool, z["pool"], z["scores"]))(np.load(v1.ROOT / v7.TEST_SCORES[s])) for s in v7.SRC}
    v = pool >= 0; score = np.zeros(pool.shape)
    for a in range(0, len(pool), CHUNK):
        X = lin_features(pool[a:a + CHUNK], raw[a:a + CHUNK], {s: A[s][a:a + CHUNK] for s in v7.SRC},
                         {s: sp[s + "_rank"][a:a + CHUNK] for s in v7.RANKS})
        score[a:a + CHUNK] = ((X - mu) / sd) @ w
    return score


def linear_transform(pool, raw, score_fn=linear_score):
    # a child process keeps the >2 GB fitting peak out of the balancer's peak-working-set guard (2 GiB cap)
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(1) as ex:
        score = ex.submit(score_fn, pool, raw).result()
    v = pool >= 0
    order = np.argsort(-np.where(v, score, -np.inf), 1, kind="stable")
    out = raw.copy(); np.put_along_axis(out, order, -np.sort(-np.where(v, raw, -np.inf), 1), 1)
    return np.where(v, out, raw).astype(np.float32)


if __name__ == "__main__":
    v4.build(OUT, v6.target_weights, linear_transform)
