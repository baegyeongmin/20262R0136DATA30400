"""v4 + gold-likeness prior on balancer targets (public 0.82948, 2026-12-10).

Catalog text alone separates train-gold items from the rest (5-fold logistic AUC 0.66), so some
catalog items are never anyone's answer. A TF-IDF+meta logistic model (out-of-fold) gives p(item
looks like a train gold). For non-train items the PU odds r=clip(p/(1-p),0,1) reshape the balancer's
column targets: weight = 0.5 + 0.5*r/mean(r), mean 1 over non-train items (their total mass is
unchanged); train items keep weight 1 (factor 1.25 as in v2-v4).
"""
import json
import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
import review_memory_fusion_v1 as v1
import review_memory_fusion_v4 as v4

OUT = v1.ROOT / "output/submission_20261210_review_memory_fusion_v5/2025320605_final.csv"
ALPHA = 0.5


def gold_likeness():
    c = json.load(open(v1.DATA / "catalog.json", encoding="utf-8"))
    t = json.load(open(v1.DATA / "train_gold.json", encoding="utf-8"))
    y = np.zeros(len(c), int); y[[int(r["item_id"][1:]) for r in t]] = 1
    L = lambda s: np.log1p(len(s or ""))
    meta = np.array([[L(x["title"]), L(x["store"]), L(x["features"]), L(x["description"]), not x["description"],
                      not x["features"], not x["store"], (x["features"] or "").count("  ")] for x in c], dtype=float)
    meta = (meta - meta.mean(0)) / np.maximum(meta.std(0), 1e-9)
    txt = [" ".join([x["title"], x["store"] or "", x["features"] or "", x["description"] or ""]) for x in c]
    X = TfidfVectorizer(sublinear_tf=True, min_df=3, max_features=200000, dtype=np.float32).fit_transform(txt)
    M = sp.hstack([X, sp.csr_matrix(meta)]).tocsr()
    return cross_val_predict(LogisticRegression(C=2, max_iter=2000), M, y, cv=5, method="predict_proba")[:, 1]


def target_weights(known):
    p = gold_likeness(); r = np.clip(p / (1 - p), 0, 1)
    return np.where(known, 1.0, (1 - ALPHA) + ALPHA * r / r[~known].mean())


if __name__ == "__main__":
    v4.build(OUT, target_weights)
