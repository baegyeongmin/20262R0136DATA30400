# Second-round pseudo labels (pseudo_v2.npz, 6,473 test queries, 2,944 of them new items), used by the e5L expert
# (04/e5L_job.py) and the era prior v8 (07/kaggle_timeprior7). Reconstructed from the two inline steps that built it on 2026-12-18.
#   F     = top-1 product of the v64 submission (public 0.90371) for every test query
#   agree = how many of the four expert scores (e5l2ar5cm, rbl1pfrcm, col2d512mix, splft) have the same top-1 in the test pool
#   keep a first-round pseudo label (pseudo_v1.npz) if it still equals F; add a new query if agree >= 3; drop items claimed twice.
# Usage: python make_pseudo_v2.py V64_SUBMISSION.csv PARENT_DEEP.npz PSEUDO_V1.npz TRAIN_GOLD.json EXPERT_DIR OUT.npz
import random, sys, csv, json
import numpy as np
random.seed(42); np.random.seed(42)  # course rule: fixed seeds (this step is deterministic)
sub_f, pool_f, v1_f, train_f, exp_dir, out_f = sys.argv[1:7]
sub = list(csv.reader(open(sub_f, encoding='utf-8')))[1:]; F = np.array([int(r[1][1:]) for r in sub])
P = np.load(pool_f)['pool']; v = P >= 0
ag = np.zeros(len(P), int)
for e in ('e5l2ar5cm', 'rbl1pfrcm', 'col2d512mix', 'splft'):
    s = np.load(f'{exp_dir}/q8{e}_test_pool_scores.npz')['pool_scores'].astype(np.float32)
    s = np.where(v & np.isfinite(s), s, -np.inf); ag += P[np.arange(len(P)), s.argmax(1)] == F
tr = json.load(open(train_f, encoding='utf-8')); kn = np.zeros(50000, bool); kn[[int(r['item_id'][1:]) for r in tr]] = True; isT = kn[F]
p1 = np.load(v1_f); r1, i1 = p1['rows'], p1['item']
inv1 = np.zeros(len(F), bool); inv1[r1] = True
keep1 = np.zeros(len(F), bool); keep1[r1[F[r1] == i1]] = True
sel = keep1 | (~inv1 & (ag >= 3))
rows = np.where(sel)[0].astype(np.int32); item = F[rows].astype(np.int32)
u, cnt = np.unique(item, return_counts=True); dup = np.isin(item, u[cnt > 1])
rows, item = rows[~dup], item[~dup]; isnew = ~isT[rows]
print('pseudo_v2 rows', len(rows), '| train items', int((~isnew).sum()), '| new items', int(isnew.sum()))
np.savez(out_f, rows=rows, item=item, isnew=isnew)
