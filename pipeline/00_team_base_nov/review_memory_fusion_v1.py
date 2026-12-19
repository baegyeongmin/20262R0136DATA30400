"""Review-memory fusion on the 0.78567 parent's deep scores (public 0.80199, 2026-12-10).

About half of TEST golds are TRAIN items, so every train item's 5 labeled reviews act
as a memory. For each test query: TF-IDF similarity to all 20,000 train queries,
z-scored per row. Fused score = parent balanced score + LAM * max(0, z - TAU) on the
parent's 600-candidate pool; top-5 memory items outside the pool enter at the row minimum.
The parent scores are rebuilt with the team's frozen replay (publish_global_catalog_balance_v1).
"""
import csv, importlib.util, json, os, re, sys
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "project_release" / "project_release"
OUT = ROOT / "output/submission_20261210_review_memory_fusion_v1/2025320605_final.csv"
TAU, LAM = 6.0, 0.2


def parent_scores(profile_path):
    """Exact 0.78567 parent: 19858x600 candidate pool and its balanced scores."""
    spec = importlib.util.spec_from_file_location("pb", ROOT / "publish_global_catalog_balance_v1.py")
    pb = importlib.util.module_from_spec(spec); sys.modules["pb"] = pb; spec.loader.exec_module(pb)
    os.chdir(ROOT)
    h = pb.load_evaluator(); phase = h.Phase(1200., start=pb.PROCESS_START); decl = h.authority()
    parent = h.load(pb.PARENT, "_exact_c890_current_parent")
    a = NS(parent_args="output/continuous_20261201/global_catalog_balance_input_metadata_v1.json",
           parent_args_sha="2040c39e12dcfc6d20e3edde824dd4c885ef167f3d0d7b846a25386cdde45092")
    args = pb.parent_namespace(h, a, ROOT / "output/replay_capture_never_created")  # capture callback writes nothing
    pd = ROOT / "output/submission_20261201_protected_all20k_final"
    state = pb.capture_current(h, parent, args, pd / "2025320605_final.csv", h.read(pd / "prediction_receipt.json"), phase)
    adjusted, _ = h.balanced(state["pool"], state["scores"], phase, decl, profile_path)
    ref = np.load(ROOT / "output/submission_20261201_global_catalog_balance_v2/global_catalog_balance_top10.npz")["balanced"]
    assert np.array_equal(h.top10(state["pool"], adjusted), ref)  # reproduces the 0.78567 CSV
    return state["pool"], adjusted, state["scores"]


def memory(train, test, pool):
    clean = lambda s: re.sub(r"<[^>]+>|\[\[VIDEOID:[^\]]*\]\]", " ", s)
    doc = lambda r: " ".join(clean(x["text"]) for x in r["reviews"])
    A, Q = [doc(r) for r in train], [doc(r) for r in test]
    v = TfidfVectorizer(sublinear_tf=True, min_df=2, stop_words="english", dtype=np.float32).fit(A + Q)
    XA, XQ = v.transform(A), v.transform(Q)
    g = np.array([int(r["item_id"][1:]) for r in train]); tpos = np.full(50000, -1); tpos[g] = np.arange(len(g))
    pp = np.where(pool >= 0, tpos[np.maximum(pool, 0)], -1)
    MP = np.zeros(pool.shape, np.float32); EI = np.empty((len(Q), 5), np.int64); EZ = np.empty((len(Q), 5), np.float32)
    for s in range(0, len(Q), 1000):
        M = (XQ[s:s + 1000] @ XA.T).toarray(); Z = (M - M.mean(1, keepdims=True)) / M.std(1, keepdims=True)
        p = pp[s:s + 1000]; MP[s:s + 1000] = np.where(p >= 0, np.take_along_axis(Z, np.maximum(p, 0), 1), 0)
        i = np.argpartition(-Z, 5, 1)[:, :5]; zz = np.take_along_axis(Z, i, 1); o = np.argsort(-zz, 1)
        EI[s:s + 1000] = g[np.take_along_axis(i, o, 1)]; EZ[s:s + 1000] = np.take_along_axis(zz, o, 1)
    return MP, EI, EZ


def fuse(pool, adj, MP, EI, EZ):
    valid = pool >= 0
    base = np.where(valid, adj, -np.inf); rowmin = np.where(valid, adj, np.inf).min(1)
    ext = np.array([[e not in set(pool[r]) for e in EI[r]] for r in range(len(pool))])
    F = base + LAM * np.maximum(MP - TAU, 0)
    FE = np.where(ext, rowmin[:, None] + LAM * np.maximum(EZ - TAU, 0), -np.inf)
    allI, allF = np.hstack([pool, EI]), np.hstack([F, FE])
    return np.take_along_axis(allI, np.argsort(-allF, 1, kind="stable")[:, :10], 1)


if __name__ == "__main__":
    train = json.load(open(DATA / "train_gold.json", encoding="utf-8"))
    test = json.load(open(DATA / "test_queries.json", encoding="utf-8"))
    OUT.parent.mkdir(parents=True, exist_ok=False)  # never overwrite an earlier run
    pool, adj, _ = parent_scores(OUT.parent / "solver_profile.json")
    top = fuse(pool, adj, *memory(train, test, pool))
    assert top.shape == (19858, 10) and all(len(set(r)) == 10 for r in top) and top.min() >= 0
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["query_id"] + [f"item_id_{k}" for k in range(1, 11)])
        for r, row in zip(test, top): w.writerow([r["query_id"]] + [f"I{x:05d}" for x in row])
    print("wrote", OUT)
