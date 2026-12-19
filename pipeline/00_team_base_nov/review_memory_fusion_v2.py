"""Review memory BEFORE global catalog balancing + train-item target factor 1.25 (public 0.80461, 2026-12-10).

Same TF-IDF review memory as v1 (tau=6, lam=0.2), but the boost is added to the parent's RAW
scores (scaled by the balancer's global within-row std) and then the team's frozen balancing
core is run, so one train item boosted for many test queries cannot win them all. The balancer's
column targets give train items 1.25x mass (~50% of TEST golds are train items vs 40% of catalog);
only CONFIG["known_prior_factor"] is changed in memory, the core file is untouched.
"""
import csv, importlib.util, json, sys
from pathlib import Path
import numpy as np
import review_memory_fusion_v1 as v1

ROOT = v1.ROOT
OUT = ROOT / "output/submission_20261210_review_memory_fusion_v2/2025320605_final.csv"
TAU, LAM, KNOWN_FACTOR = v1.TAU, v1.LAM, 1.25
SCALE = 0.05704486371930204  # global_scale of the parent balance (solver_profile.json)

if __name__ == "__main__":
    train = json.load(open(v1.DATA / "train_gold.json", encoding="utf-8"))
    test = json.load(open(v1.DATA / "test_queries.json", encoding="utf-8"))
    OUT.parent.mkdir(parents=True, exist_ok=False)  # never overwrite an earlier run
    pool, _, raw = v1.parent_scores(OUT.parent / "solver_profile.json")
    MP, EI, EZ = v1.memory(train, test, pool)
    boosted = (raw + SCALE * LAM * np.maximum(MP - TAU, 0)).astype(np.float32)
    boosted[pool < 0] = -np.inf
    spec = importlib.util.spec_from_file_location("kp", ROOT / "global_catalog_known_prior_v1.py")
    kp = importlib.util.module_from_spec(spec); sys.modules["kp"] = kp; spec.loader.exec_module(kp)
    kp.CONFIG["known_prior_factor"] = KNOWN_FACTOR
    known = np.zeros(50000, bool); known[[int(r["item_id"][1:]) for r in train]] = True
    adj, _ = kp.balance(pool, boosted, known)
    # fuse() adds LAM*relu(MP-TAU) again on pool items; pass MP=0 so pool boost is only the pre-balance one
    top = v1.fuse(pool, adj, np.zeros_like(MP), EI, EZ)
    assert top.shape == (19858, 10) and all(len(set(r)) == 10 for r in top) and top.min() >= 0
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["query_id"] + [f"item_id_{k}" for k in range(1, 11)])
        for r, row in zip(test, top): w.writerow([r["query_id"]] + [f"I{x:05d}" for x in row])
    print("wrote", OUT)
