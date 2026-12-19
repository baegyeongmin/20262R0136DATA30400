"""v3 + full review-metadata memory (public 0.82797, 2026-12-10).

Product-level traits visible in the 5 reviews: when they were written, how they were rated, how
many are verified purchases and how many helpful votes they get. Memory score =
TF-IDF z - 3*time-interval gap + 0.25*sum_test_reviews log mean Gaussian(h=0.5y) kernel to the train
review dates - 0.3*|rating diff| - 2*|verified-rate diff| - 2*|log1p helpful diff|.
Train halves (3 vs 2 reviews): same-product top1 14.7% (text) -> 22.9% (v3) -> 27.4% (this).
The score is quantile-mapped onto v3's memory distribution over the same (query, train item) pool
pairs, so the boost dose (tau=6, lam=0.2) is unchanged and only its targeting improves.
"""
import csv, importlib.util, json, re, sys
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import review_memory_fusion_v1 as v1
import review_memory_fusion_v2 as v2
import review_memory_fusion_v3 as v3

OUT = v1.ROOT / "output/submission_20261210_review_memory_fusion_v4/2025320605_final.csv"


def memory_meta(train, test, pool):
    clean = lambda s: re.sub(r"<[^>]+>|\[\[VIDEOID:[^\]]*\]\]", " ", s)
    doc = lambda r: " ".join(clean(x["text"]) for x in r["reviews"])
    F = lambda R, k: np.array([[x[k] for x in r["reviews"]] for r in R], dtype=np.float64)
    Ty, Qy = F(train, "timestamp") / 3.15576e10 + 1970, F(test, "timestamp") / 3.15576e10 + 1970
    Tr, Qr = F(train, "rating").mean(1), F(test, "rating").mean(1)
    Tv, Qv = F(train, "verified_purchase").mean(1), F(test, "verified_purchase").mean(1)
    Th, Qh = np.log1p(F(train, "helpful_vote").mean(1)), np.log1p(F(test, "helpful_vote").mean(1))
    A, Q = [doc(r) for r in train], [doc(r) for r in test]
    v = TfidfVectorizer(sublinear_tf=True, min_df=2, stop_words="english", dtype=np.float32).fit(A + Q)
    XA, XQ = v.transform(A), v.transform(Q)
    Tyf = Ty.astype(np.float32)
    g = np.array([int(r["item_id"][1:]) for r in train]); tpos = np.full(50000, -1); tpos[g] = np.arange(len(g))
    pp = np.where(pool >= 0, tpos[np.maximum(pool, 0)], -1)
    MP = np.zeros(pool.shape, np.float32); EI = np.empty((len(Q), 5), np.int64); EZ = np.empty((len(Q), 5), np.float32)
    for s in range(0, len(Q), 250):
        e = min(s + 250, len(Q))
        M = (XQ[s:e] @ XA.T).toarray(); Zt = (M - M.mean(1, keepdims=True)) / M.std(1, keepdims=True)
        gap = np.maximum(0, np.maximum(Ty.min(1)[None, :], Qy[s:e].min(1)[:, None]) - np.minimum(Ty.max(1)[None, :], Qy[s:e].max(1)[:, None]))
        kde = np.zeros((e - s, len(A)), np.float32)
        for a in range(5):
            d = (Qy[s:e, a].astype(np.float32)[:, None, None] - Tyf[None, :, :]) / 0.5
            kde += np.log(np.exp(-0.5 * d * d).mean(2) + 1e-4)
        Z = (Zt - 3 * gap + 0.25 * kde - 0.3 * np.abs(Qr[s:e, None] - Tr[None, :])
             - 2 * np.abs(Qv[s:e, None] - Tv[None, :]) - 2 * np.abs(Qh[s:e, None] - Th[None, :]))
        p = pp[s:e]; MP[s:e] = np.where(p >= 0, np.take_along_axis(Z, np.maximum(p, 0), 1), 0)
        i = np.argpartition(-Z, 5, 1)[:, :5]; zz = np.take_along_axis(Z, i, 1); o = np.argsort(-zz, 1)
        EI[s:e] = g[np.take_along_axis(i, o, 1)]; EZ[s:e] = np.take_along_axis(zz, o, 1)
    return MP, EI, EZ


def build(out, target_weights=None, raw_transform=None):
    """Write the submission CSV to `out`. target_weights(known) -> per-item multiplier on balancer targets.
    raw_transform(pool, raw) -> replacement parent RRF score matrix (same shape)."""
    train = json.load(open(v1.DATA / "train_gold.json", encoding="utf-8"))
    test = json.load(open(v1.DATA / "test_queries.json", encoding="utf-8"))
    out.parent.mkdir(parents=True, exist_ok=False)  # never overwrite an earlier run
    pool, _, raw = v1.parent_scores(out.parent / "solver_profile.json")
    if raw_transform is not None:
        raw = raw_transform(pool, raw)
    known = np.zeros(50000, bool); known[[int(r["item_id"][1:]) for r in train]] = True
    isT = (pool >= 0) & known[np.maximum(pool, 0)]
    old_MP, _, _ = v3.memory_time(train, test, pool)
    MP, EI, EZ = memory_meta(train, test, pool)
    # quantile-map the new score onto v3's distribution over the same pool pairs (same boost dose)
    qs = np.concatenate([np.linspace(0, 0.99, 991), 1 - np.logspace(-2, -7, 500)])
    qa, qb = np.quantile(np.sort(old_MP[isT]), qs), np.quantile(np.sort(MP[isT]), qs)
    cmap = lambda x: np.where(x <= qb[-1], np.interp(x, qb, qa), qa[-1] + (x - qb[-1]))
    MP = np.where(isT, cmap(MP), 0).astype(np.float32); EZ = cmap(EZ).astype(np.float32)
    boosted = (raw + v2.SCALE * v1.LAM * np.maximum(MP - v1.TAU, 0)).astype(np.float32)
    boosted[pool < 0] = -np.inf
    spec = importlib.util.spec_from_file_location("kp", v1.ROOT / "global_catalog_known_prior_v1.py")
    kp = importlib.util.module_from_spec(spec); sys.modules["kp"] = kp; spec.loader.exec_module(kp)
    kp.CONFIG["known_prior_factor"] = v2.KNOWN_FACTOR
    if target_weights is not None:
        tw, orig = target_weights(known), kp.targets
        kp.targets = lambda rows, k, d=50000: (lambda tg, info: (tg * tw, info))(*orig(rows, k, d))
    adj, _ = kp.balance(pool, boosted, known)
    top = v1.fuse(pool, adj, np.zeros_like(MP), EI, EZ)
    assert top.shape == (19858, 10) and all(len(set(r)) == 10 for r in top) and top.min() >= 0
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["query_id"] + [f"item_id_{k}" for k in range(1, 11)])
        for r, row in zip(test, top): w.writerow([r["query_id"]] + [f"I{x:05d}" for x in row])
    print("wrote", out)


if __name__ == "__main__":
    build(OUT)
