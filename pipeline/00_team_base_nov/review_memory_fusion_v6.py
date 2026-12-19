"""v5 with a stronger gold-likeness classifier (public 0.82989, 2026-12-10).

Same as v5 except the catalog gold-likeness model: word uni+bigram TF-IDF (400k features) plus metadata
(field lengths, empty fields, log store size), logistic C=0.5, 5-fold out-of-fold. AUC for
"train gold vs rest" rises 0.661 -> 0.681. Target weights are formed exactly as in v5.
"""
import collections, json
import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
import review_memory_fusion_v1 as v1
import review_memory_fusion_v4 as v4
import review_memory_fusion_v5 as v5

OUT = v1.ROOT / "output/submission_20261210_review_memory_fusion_v6/2025320605_final.csv"


def gold_likeness():
    c = json.load(open(v1.DATA / "catalog.json", encoding="utf-8"))
    t = json.load(open(v1.DATA / "train_gold.json", encoding="utf-8"))
    y = np.zeros(len(c), int); y[[int(r["item_id"][1:]) for r in t]] = 1
    L = lambda s: np.log1p(len(s or ""))
    sc = collections.Counter((x["store"] or "").lower() for x in c)
    meta = np.array([[L(x["title"]), L(x["store"]), L(x["features"]), L(x["description"]), not x["description"],
                      not x["features"], not x["store"], np.log1p(sc[(x["store"] or "").lower()])] for x in c], dtype=float)
    meta = (meta - meta.mean(0)) / np.maximum(meta.std(0), 1e-9)
    txt = [" ".join([x["title"], x["store"] or "", x["features"] or "", x["description"] or ""]) for x in c]
    X = TfidfVectorizer(sublinear_tf=True, min_df=3, ngram_range=(1, 2), max_features=400000, dtype=np.float32).fit_transform(txt)
    M = sp.hstack([X, sp.csr_matrix(meta)]).tocsr()
    return cross_val_predict(LogisticRegression(C=0.5, max_iter=3000), M, y, cv=5, method="predict_proba")[:, 1]


def target_weights(known):
    p = gold_likeness(); r = np.clip(p / (1 - p), 0, 1)
    return np.where(known, 1.0, (1 - v5.ALPHA) + v5.ALPHA * r / r[~known].mean())


if __name__ == "__main__":
    v4.build(OUT, target_weights)
