"""v2 + time/rating-aware review memory (public 0.81458, 2026-12-10).

Reviews of the same product were written in the same period (median |year gap| 0.45 vs 2.63
for different products). Memory score = TF-IDF z - 6 * (years between the test query's and the
train query's review-time intervals, 0 if they overlap) - 0.3 * |mean rating difference|.
On labeled train halves this raised same-product top1 from 14.7% to 23%.
Everything else equals v2: boost before the frozen balancer, train-item target factor 1.25.
"""
import csv, importlib.util, json, re, sys
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import review_memory_fusion_v1 as v1
import review_memory_fusion_v2 as v2

OUT = v1.ROOT / "output/submission_20261210_review_memory_fusion_v3/2025320605_final.csv"
GAM, RHO = 6.0, 0.3


def memory_time(train, test, pool):
    clean = lambda s: re.sub(r"<[^>]+>|\[\[VIDEOID:[^\]]*\]\]", " ", s)
    doc = lambda r: " ".join(clean(x["text"]) for x in r["reviews"])
    years = lambda R: np.array([[x["timestamp"] for x in r["reviews"]] for r in R]) / 1000 / 86400 / 365.25 + 1970
    rating = lambda R: np.array([[x["rating"] for x in r["reviews"]] for r in R]).mean(1)
    Ty, Qy, Tr, Qr = years(train), years(test), rating(train), rating(test)
    A, Q = [doc(r) for r in train], [doc(r) for r in test]
    v = TfidfVectorizer(sublinear_tf=True, min_df=2, stop_words="english", dtype=np.float32).fit(A + Q)
    XA, XQ = v.transform(A), v.transform(Q)
    g = np.array([int(r["item_id"][1:]) for r in train]); tpos = np.full(50000, -1); tpos[g] = np.arange(len(g))
    pp = np.where(pool >= 0, tpos[np.maximum(pool, 0)], -1)
    MP = np.zeros(pool.shape, np.float32); EI = np.empty((len(Q), 5), np.int64); EZ = np.empty((len(Q), 5), np.float32)
    for s in range(0, len(Q), 1000):
        e = min(s + 1000, len(Q))
        M = (XQ[s:e] @ XA.T).toarray(); Z = (M - M.mean(1, keepdims=True)) / M.std(1, keepdims=True)
        gap = np.maximum(0, np.maximum(Ty.min(1)[None, :], Qy[s:e].min(1)[:, None]) - np.minimum(Ty.max(1)[None, :], Qy[s:e].max(1)[:, None]))
        Z = Z - GAM * gap - RHO * np.abs(Qr[s:e, None] - Tr[None, :])
        p = pp[s:e]; MP[s:e] = np.where(p >= 0, np.take_along_axis(Z, np.maximum(p, 0), 1), 0)
        i = np.argpartition(-Z, 5, 1)[:, :5]; zz = np.take_along_axis(Z, i, 1); o = np.argsort(-zz, 1)
        EI[s:e] = g[np.take_along_axis(i, o, 1)]; EZ[s:e] = np.take_along_axis(zz, o, 1)
    return MP, EI, EZ


if __name__ == "__main__":
    train = json.load(open(v1.DATA / "train_gold.json", encoding="utf-8"))
    test = json.load(open(v1.DATA / "test_queries.json", encoding="utf-8"))
    OUT.parent.mkdir(parents=True, exist_ok=False)  # never overwrite an earlier run
    pool, _, raw = v1.parent_scores(OUT.parent / "solver_profile.json")
    MP, EI, EZ = memory_time(train, test, pool)
    boosted = (raw + v2.SCALE * v1.LAM * np.maximum(MP - v1.TAU, 0)).astype(np.float32)
    boosted[pool < 0] = -np.inf
    spec = importlib.util.spec_from_file_location("kp", v1.ROOT / "global_catalog_known_prior_v1.py")
    kp = importlib.util.module_from_spec(spec); sys.modules["kp"] = kp; spec.loader.exec_module(kp)
    kp.CONFIG["known_prior_factor"] = v2.KNOWN_FACTOR
    known = np.zeros(50000, bool); known[[int(r["item_id"][1:]) for r in train]] = True
    adj, _ = kp.balance(pool, boosted, known)
    top = v1.fuse(pool, adj, np.zeros_like(MP), EI, EZ)
    assert top.shape == (19858, 10) and all(len(set(r)) == 10 for r in top) and top.min() >= 0
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["query_id"] + [f"item_id_{k}" for k in range(1, 11)])
        for r, row in zip(test, top): w.writerow([r["query_id"]] + [f"I{x:05d}" for x in row])
    print("wrote", OUT)
