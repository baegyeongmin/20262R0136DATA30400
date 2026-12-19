"""v6 with a learned expert fusion in place of the fixed-weight RRF ordering (public 0.83140, 2026-12-10).

The 12-expert RRF ranks each query's 600-item pool with fixed weights and throws away score gaps.
Here a LightGBM lambdarank model is trained on the team's 2000-query held-out dev (experts fit
without those queries), on ALL 600 candidates per query, with per-expert within-query z-score,
rank and gap-to-top plus the RRF score itself. On test, the per-row order becomes
z(RRF) + z(meta), and RRF's own per-row values are reassigned in that order (same score scale,
so memory boost, gold-likeness targets and the catalog balancer run unchanged from v6).
Dev, 4-fold query CV, after the team balancer: 1511 -> 1520 / 1517 / 1537 hits for split seeds 42 / 7 / 99.
"""
import importlib.util, json, os, sys, time
import numpy as np
import lightgbm as lgb
import review_memory_fusion_v1 as v1
import review_memory_fusion_v4 as v4
import review_memory_fusion_v6 as v6

OUT = v1.ROOT / "output/submission_20261210_review_memory_fusion_v7/2025320605_final.csv"
SRC = ["ce", "ltr", "e5", "tree", "lora", "dual", "query_full", "large", "continuation"]
RANKS = ["sparse", "word", "category"]
TEST_SCORES = {  # replay_incumbent_test_v1.SCORE_REL, with the deployed all20k large export
    "ce": "output/swc200_resume2_backup/test_scores.npz", "ltr": "output/finalize_resume2/cpu/nn/test_scores.npz",
    "e5": "output/gpu_colab/e5_test_pool_scores.npz", "tree": "output/finalize_resume2/cpu/ltr/test_scores.npz",
    "lora": "output/e5_query_lora_resume2_backup/test_e5_lora_pool_scores.npz",
    "dual": "output/kaggle_20261123/collected/e5_dual/test_pool_scores.npz",
    "query_full": "output/kaggle_20261123/query_completed/e5_query_full/test_pool_scores.npz",
    "large": "output/overnight_20261201/protected_all20k_test_collect_v1/test_pool_scores.npz",
    "continuation": "output/kaggle_20261123/collected/e5_dual_continue/test_pool_scores.npz"}
PARAMS = dict(objective="lambdarank", lambdarank_truncation_level=20, learning_rate=0.05, num_leaves=31,
              min_data_in_leaf=50, feature_fraction=0.8, verbose=-1)


def dev_inputs():
    """Team dev replay (raw 1500 hits): pool, gold, RRF, per-expert exported pools/scores, rank-only ranks."""
    spec = importlib.util.spec_from_file_location("_dev_eval", v1.ROOT / "evaluate_global_catalog_balance_v1.py")
    h = importlib.util.module_from_spec(spec); sys.modules[spec.name] = h; spec.loader.exec_module(h)
    os.chdir(v1.ROOT); h.Phase(1200., start=time.monotonic()); h.authority()
    parent = h.load(h.REPLAY, "_dev_parent")
    args = h.parent_namespace(v1.ROOT / "output/continuous_20261201/global_catalog_balance_input_metadata_v1.json",
                              "2040c39e12dcfc6d20e3edde824dd4c885ef167f3d0d7b846a25386cdde45092", h.DEV_ARGS)
    math_fn, inputs, load_large, _ = parent.ap.load_parent(args, parent.ap.Inputs())
    large = []
    running, top = parent.ap.replay_parent(math_fn, inputs, lambda: large[0] if large else (large.append(load_large()) or large[0]))
    pool, gold = inputs["pool"], inputs["gold"]
    assert int((top == gold[:, None]).any(1).sum()) == 1500
    src = dict(inputs["sources"]); src["large"] = large[0]
    return pool, gold, running, src, inputs["ranks"]


def align(pool, sp, sc):
    out = np.full(pool.shape, np.nan, np.float32)
    for i in range(len(pool)):
        o = np.argsort(sp[i], kind="stable"); s, v = sp[i][o], sc[i][o]
        j = np.searchsorted(s, pool[i]).clip(0, len(s) - 1)
        ok = (s[j] == pool[i]) & (pool[i] >= 0) & np.isfinite(v[j]); out[i, ok] = v[j][ok]
    return out


def features(raw, A, R):
    zq = lambda x: (x - np.nanmean(x, 1, keepdims=True)) / (np.nanstd(x, 1, keepdims=True) + 1e-6)
    def rankq(x):
        r = np.argsort(np.argsort(-np.nan_to_num(x, nan=-1e9), 1, kind="stable"), 1, kind="stable").astype(np.float32)
        r[np.isnan(x)] = 999; return r
    f = []
    for s in SRC:
        a = A[s]; f += [zq(a), rankq(a), a - np.nanmax(a, 1, keepdims=True)]
    for s in RANKS:
        r = R[s].astype(np.float32); r[r < 0] = 999; f.append(r)
    raw = raw.astype(np.float64); f += [raw, rankq(raw), zq(raw)]
    return np.stack([np.nan_to_num(x, nan=-99) for x in f], -1).astype(np.float32)


def zrow(x, valid):
    x = np.where(valid, x, np.nan)
    return np.nan_to_num((x - np.nanmean(x, 1, keepdims=True)) / np.nanstd(x, 1, keepdims=True), nan=-9)


def train_meta():
    pool, gold, raw, src, ranks = dev_inputs()
    X = features(raw, {s: align(pool, *src[s]) for s in SRC}, ranks)
    v = pool >= 0; y = (pool == gold[:, None]).astype(int); tr = y.any(1)
    Xt, yt, mt = X[tr].reshape(-1, X.shape[-1]), y[tr].ravel(), v[tr].ravel()
    return [lgb.train(dict(PARAMS, seed=sd), lgb.Dataset(Xt[mt], yt[mt], group=v[tr].sum(1)), 300) for sd in (0, 1, 2)]


def meta_transform(pool, raw):
    models = train_meta()
    sp = np.load(v1.ROOT / "output/kaggle_20261123/swc_rank_pack/test.npz")
    assert np.array_equal(sp["pool"], pool)
    A = {}
    for s in SRC:
        z = np.load(v1.ROOT / TEST_SCORES[s]); A[s] = align(pool, z["pool"], z["scores"])
    v = pool >= 0; meta = np.zeros(pool.shape)
    for a in range(0, len(pool), 2000):
        X = features(raw[a:a + 2000], {s: A[s][a:a + 2000] for s in SRC}, {s: sp[s + "_rank"][a:a + 2000] for s in RANKS})
        meta[a:a + 2000] = np.mean([m.predict(X.reshape(-1, X.shape[-1])).reshape(X.shape[:2]) for m in models], 0)
    order = np.argsort(-np.where(v, zrow(raw, v) + zrow(meta, v), -np.inf), 1, kind="stable")
    out = raw.copy(); np.put_along_axis(out, order, -np.sort(-np.where(v, raw, -np.inf), 1), 1)
    return np.where(v, out, raw).astype(np.float32)


if __name__ == "__main__":
    v4.build(OUT, v6.target_weights, meta_transform)
