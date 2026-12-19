# TIMEPRIOR7 (2026-12-18) = TIMEPRIOR5 + pseudo round 2 for the era model: confident NEW-item pseudo pairs (pseudo_v2.npz, isnew) add
# (item text -> its test query's mean review time) rows to every era fit (ridge / kNN bank / store TE / LightGBM stacker). Not banked
# (train items only keep their exact time). Holdout + dev corr printed with and without the pseudo rows. Outputs timetm8 / tz8.
# TIMEPRIOR5 (2026-12-17) = TIMEPRIOR4 + the RELATIVE (same-leaf) DeBERTa-base era file era_folds_R.npz; outputs timetm6/tz6.
# TIMEPRIOR4 (2026-12-17) = TIMEPRIOR2 + a fine-tuned DeBERTa-v3-base era regressor (Colab, 4-fold over train rows minus team dev)
# as one more stacker feature: OOF prediction for train rows in its folds, 4-fold mean for every other item. Outputs timetm5/timetz5 (timetm4 = old BM25 variant).
# TIMEPRIOR2 (2026-12-15): v40 (public 0.89384, +0.0070) proved the item-era signal. Better era model for NON-train items:
# base 1 ridge on word TF-IDF (all text) + char TF-IDF (title); base 2 TF-IDF kNN-20 (self excluded);
# stacker LightGBM on [base OOF preds, store target encoding + count, years written in the text (max/min/count), lengths, empties].
# Uncertainty: LightGBM on |OOF residual| -> sigma per item. Bank train items keep their actual mean review time (as v1's
# in-sample fit did). Protocol as v1: model A fit on train rows minus the 2000 team-dev rows (dev), model B on all rows (test).
# Outputs: timetm2 = -|q - P|, timetz2 = -|q - P| / sigma.
import random as _rnd, numpy as _np  # course rule: fixed seeds (this step uses no PyTorch)
_rnd.seed(42); _np.random.seed(42)
import glob, json, re, time, numpy as np, scipy.sparse as sp, lightgbm as lgb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
t00 = time.time()
F = lambda f: sorted(glob.glob(f'/kaggle/input/**/{f}', recursive=True))[0]
J = lambda f: json.load(open(F(f), encoding='utf-8'))
train, test, cat = J('train_gold.json'), J('test_queries.json'), J('catalog.json')
clean = lambda s: re.sub(r'<[^>]+>|\[\[VIDEOID:[^\]]*\]\]', ' ', s or '')
assert all(int(x['item_id'][1:]) == i for i, x in enumerate(cat))
store = [re.sub(r'\W+', '_', (x['store'] or 'none').lower()) for x in cat]
docs = [' '.join([x['title'] or '', 'STORE_' + store[i], clean(x['features']), clean(x['description'])]) for i, x in enumerate(cat)]
gold = np.array([int(r['item_id'][1:]) for r in train]); tpos = np.full(50000, -1); tpos[gold] = np.arange(len(train))
dd = np.load(F('dev_dump.npz')); dpool, team = dd['pool'], tpos[dd['gold']]; assert (team >= 0).all()
tpool = np.load(F('parent_deep.npz'))['pool']
yr = lambda r: np.array([v['timestamp'] for v in r['reviews']], np.float64) / 1000 / 86400 / 365.25 + 1970
Ttr = np.array([yr(r).mean() for r in train])
Xw = TfidfVectorizer(sublinear_tf=True, min_df=3, ngram_range=(1, 2), max_features=300000, dtype=np.float32).fit_transform(docs)
Xc = TfidfVectorizer(sublinear_tf=True, min_df=3, analyzer='char_wb', ngram_range=(2, 5), max_features=200000, dtype=np.float32).fit_transform([x['title'] or '' for x in cat])
X = sp.hstack([Xw, Xc, sp.csr_matrix(np.ones((50000, 1), np.float32))]).tocsr()
Xn = sp.diags(1 / np.sqrt(np.maximum(Xw.multiply(Xw).sum(1).A1, 1e-12))) @ Xw.tocsr()
def years(s):
    ys = [int(y) for y in re.findall(r'(?<!\d)(19[89]\d|20[012]\d)(?!\d)', s)]; ys = [y for y in ys if 1985 <= y <= 2024]
    return (max(ys), min(ys), len(ys)) if ys else (np.nan, np.nan, 0)
YR = np.array([years(d) for d in docs], np.float64)
LEN = np.array([[len(x['title'] or ''), len(clean(x['features'])), len(clean(x['description'])), not x['description'], not x['features']] for x in cat], np.float64)
ERAS = []  # one stacker feature per era regressor file (base / large / xxlarge): OOF for train rows in its folds, fold mean (nan-aware) elsewhere
for _f in sorted(glob.glob('/kaggle/input/**/era_folds*.npz', recursive=True)):
    EF = np.load(_f); _P = EF['P'].astype(np.float64); assert _P.shape[0] == 4, _f; _E = np.nanmean(_P, 0); _fr = EF['fold_of_row']; _a = EF['A_rows']
    _E[gold[_a]] = _P[_fr[_a], gold[_a]]; assert np.isfinite(_E).all(), _f; ERAS.append(_E)
    print('era regressor', _f.split('/')[-1], 'OOF corr on A rows', round(float(np.corrcoef(_E[gold[_a]], Ttr[_a])[0, 1]), 4), flush=True)
ERA = np.column_stack(ERAS); print('era features', ERA.shape, flush=True)
NTR = len(train); _ps = np.load(F('pseudo_v2.npz')); _pn = _ps['isnew']; PR, PI = _ps['rows'][_pn], _ps['item'][_pn]
assert not np.isin(PI, gold).any() and len(np.unique(PI)) == len(PI)
gold = np.concatenate([gold, PI]); Ttr = np.concatenate([Ttr, [yr(test[r]).mean() for r in PR]]); PS = np.arange(NTR, NTR + len(PI))
print('pseudo new-item era rows', len(PS), '| their mean time', round(float(Ttr[PS].mean()), 3), 'vs train', round(float(Ttr[:NTR].mean()), 3), flush=True)
print('items with a year in text', round(float((YR[:, 2] > 0).mean()), 3), flush=True)
def knn(items, bank_items, bank_t, k=20, self_ex=False):
    out = np.zeros((len(items), 4)); B = Xn[bank_items].T.tocsc()  # + near-duplicate features: top-1 sim, top-1 era, top-3 mean era
    for s in range(0, len(items), 2000):
        M = (Xn[items[s:s + 2000]] @ B).toarray()
        if self_ex: M[M > 0.9999] = -1
        idx = np.argpartition(-M, k, 1)[:, :k]; w = np.clip(np.take_along_axis(M, idx, 1), 0, None) ** 2 + 1e-6
        out[s:s + 2000, 0] = (w * bank_t[idx]).sum(1) / w.sum(1)
        o3 = np.argsort(-np.take_along_axis(M, idx, 1), 1)[:, :3]; i3 = np.take_along_axis(idx, o3, 1)
        out[s:s + 2000, 1] = np.take_along_axis(M, i3[:, :1], 1)[:, 0]; out[s:s + 2000, 2] = bank_t[i3[:, 0]]; out[s:s + 2000, 3] = bank_t[i3].mean(1)
    return out
def store_te(rows, items):  # smoothed mean time of the bank rows' items from the same store
    s_ = {}; m = Ttr[rows].mean()
    for r in rows: s_.setdefault(store[gold[r]], []).append(Ttr[r])
    te = np.array([(np.sum(s_.get(store[i], [])) + 5 * m) / (len(s_.get(store[i], [])) + 5) for i in items]); n = np.array([len(s_.get(store[i], [])) for i in items])
    return te, n
def base(rows, items):  # base predictions for `items` from models fit on train `rows`
    mu = Ttr[rows].mean(); r = Ridge(alpha=1.0, solver='sparse_cg', max_iter=300, tol=1e-4).fit(X[gold[rows]], Ttr[rows] - mu).predict(X[items]) + mu
    K4 = knn(items, gold[rows], Ttr[rows]); return np.column_stack([r, K4[:, 0]] + list(store_te(rows, items)) + [K4[:, 1], K4[:, 2], K4[:, 3]])
def feats(B, items): return np.column_stack([B, YR[items], LEN[items], ERA[items]])
def fit_era(rows):  # returns predictor(items) -> (P, sigma)
    oof = np.zeros((len(rows), 7))
    for tr, va in KFold(5, shuffle=True, random_state=0).split(rows):
        oof[va] = base(rows[tr], gold[rows[va]])
    Fo = feats(oof, gold[rows]); prm = dict(objective='regression', learning_rate=0.03, num_leaves=31, min_data_in_leaf=40, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, verbose=-1)
    m1 = lgb.train(prm, lgb.Dataset(Fo, Ttr[rows]), 600)
    res = np.zeros(len(rows))
    for tr, va in KFold(5, shuffle=True, random_state=1).split(rows):
        res[va] = Ttr[rows[va]] - lgb.train(prm, lgb.Dataset(Fo[tr], Ttr[rows[tr]]), 600).predict(Fo[va])
    m2 = lgb.train({**prm, 'objective': 'regression_l1'}, lgb.Dataset(Fo, np.abs(res)), 300)
    def pred(items):
        Fi = feats(base(rows, items), items); return m1.predict(Fi), np.maximum(m2.predict(Fi), 0.2), Fi
    return pred, oof
isteam = np.zeros(NTR, bool); isteam[team] = True
A_rows = np.where(~isteam)[0]; rng = np.random.default_rng(0); hold = rng.choice(A_rows, 2000, replace=False); fit = np.setdiff1d(A_rows, hold)
pred_0, _ = fit_era(fit); P0, _, _ = pred_0(gold[hold])
pred_h, oof_h = fit_era(np.concatenate([fit, PS])); P, sig, Fi = pred_h(gold[hold]); T = Ttr[hold]
print(f'##### HOLDOUT stack corr without pseudo {np.corrcoef(P0, T)[0,1]:.4f} MAE {np.abs(P0 - T).mean():.3f} | WITH pseudo {np.corrcoef(P, T)[0,1]:.4f} MAE {np.abs(P - T).mean():.3f}', flush=True)
v1 = 0.7 * Fi[:, 0] + 0.3 * Fi[:, 1]
for _j in range(ERA.shape[1]): print(f'era regressor {_j} alone on holdout: corr {np.corrcoef(ERA[gold[hold], _j], T)[0,1]:.4f} MAE {np.abs(ERA[gold[hold], _j] - T).mean():.3f}', flush=True)
print(f'holdout: v1-style ridge.7+knn.3 corr {np.corrcoef(v1, T)[0,1]:.4f} MAE {np.abs(v1 - T).mean():.3f} | stack corr {np.corrcoef(P, T)[0,1]:.4f} MAE {np.abs(P - T).mean():.3f} | {round(time.time() - t00)} s', flush=True)
print(f'holdout |err| vs predicted sigma corr {np.corrcoef(np.abs(P - T), sig)[0,1]:.3f} | with year in text: n {int((Fi[:,7]>0).sum())} MAE {np.abs(P - T)[Fi[:,7]>0].mean():.3f} vs without {np.abs(P - T)[Fi[:,7]==0].mean():.3f}', flush=True)
def all_items(rows):
    pr, _ = fit_era(rows); P, s, _ = pr(np.arange(50000)); b_ = rows[rows < NTR]; P[gold[b_]] = Ttr[b_]; s[gold[b_]] = 0.2; return P, s
PA, SA = all_items(np.concatenate([A_rows, PS])); print('##### model A done', round(time.time() - t00), 's | dev gold corr (tm6 reference 0.7903)', round(np.corrcoef(PA[gold[team]], Ttr[team])[0, 1], 4), flush=True)
PB, SB = all_items(np.concatenate([np.arange(NTR), PS])); print('model B done', round(time.time() - t00), 's', flush=True)
qm = lambda R: np.array([yr(r).mean() for r in R])
def scores(pool, q, P, S):
    it, s = P[np.maximum(pool, 0)], S[np.maximum(pool, 0)]; d = np.abs(it - q[:, None]); bad = pool < 0
    return np.where(bad, np.nan, -d), np.where(bad, np.nan, -d / np.sqrt(s ** 2 + 0.5 ** 2))
dm, dz = scores(dpool, qm([train[i] for i in team]), PA, SA); tm, tz = scores(tpool, qm(test), PB, SB)
kn = np.zeros(50000, bool); kn[gold[:NTR]] = True; dg = gold[team]; y = dpool == dg[:, None]; mU = (dpool >= 0) & ~(kn[np.maximum(dpool, 0)] & ~y)
for nm, d_, t_ in (('tm8', dm, tm), ('tz8', dz, tz)):
    s_ = np.where(mU, np.nan_to_num(d_, nan=-1e9) + 1e-6 * np.random.default_rng(1).random(d_.shape), -1e9)
    gin = y.any(1); gs = np.where(y, s_, -np.inf).max(1); rk = (s_ > gs[:, None]).sum(1); n = mU.sum(1)
    print(f'{nm}: unseen-only rank pct of dev gold by time alone: median {np.median(rk[gin] / n[gin]):.3f} (v1 tm 0.262)', flush=True)
    np.savez(f'q8time{nm}_team_dev_pool_scores.npz', pool_scores=d_.astype(np.float16), rows=team)
    np.savez(f'q8time{nm}_test_pool_scores.npz', pool_scores=t_.astype(np.float16))
np.savez('item_time8.npz', PA=PA, SA=SA, PB=PB, SB=SB)
print('done', round(time.time() - t00), 's', flush=True)
