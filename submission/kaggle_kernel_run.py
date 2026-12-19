# BATCHED SIM-N (2026-12-17 22:20): dev appended in 4 disjoint batches of 500 (one post-processing run each) so the appended rows disturb the test capacity problem less; GLA0.75 variant dropped.
# SIMN (2026-12-17): SIM-N dev-as-new-item post-processing bed for expert sets v52 / v59 / v60 / r2add at the v53 knobs (L2.0 K0.9 T6).
# v60 (2026-12-17): v59 with rbl2afrcm = all-roberta-large-v1 ROUND 2 (self-mined negatives + aug, e5l2a recipe; unseen 1675 vs rbl1pfrcm 1650).
# v59 (2026-12-17): v53 best knobs (LAMX 2.0, KPF 0.9, TAU 6) with all-roberta-large-v1 dual expert rbl1pfrcm in the e5-base slot.
# v55 (2026-12-16): memory-boost threshold TAU grid (4/5/6/7/8) at LAMX 2.0 / KPF 0.9; MTAU env patched into mf.py.
# v54 (2026-12-16): LAMX 1.6 / 1.2 grid after v53 round 1.
# v53 (2026-12-16): v52 post-processing knob grid (LAMX 2.0/2.4/2.8 x KPF 0.75/0.9/1.05); user allowed up to 4 LB probes.
# v46 (2026-12-15): v42 t1 (public 0.90069) + MEMORY PARTNER RE-INSERTION after the capacity step (INSZ/INSM): if a query's
# hand-memory rank-1 train partner (mem_hand EZ[:,0] > INSZ and margin over rank-2 > INSM) is not in its top-10, it replaces slot 10.
# Reason: the capacity Sinkhorn hands a shared train item to the higher-z claimant and drops it from the other claimant's list
# (z>10: 366 queries, 304 of them double claims); the dropped claimant's chance (>> dev slot-10 hit rate 1.15%) deserves a slot.
# v35 (2026-12-14): v34 kernel with the four dense experts replaced by review-order TTA scores (data304-tta-20261214).
# v34 (2026-12-14): N-side-only re-ranking. v33 (lin+LGB trained on full dev pools) lost on public: full-pool dev hits reward demoting
# non-gold train items (always negatives on dev, half the golds on test). Correct dev metric = unseen-only hits (gbdt2 kernel):
#   current linear 1736.0 | linear refit on unseen-only pools 1750.7 | + 0.25 * lambdarank(unseen-only, 300 rounds) 1757.3.
# Test: TRAIN items keep their v32 linear values; only the UNSEEN items' value slots are re-assigned in the new order (per query,
# same multiset of unseen values). Penalty / memory boost / train-slot count see the same train-item scores as v32.
# v32 (2026-12-14): v11 (public 0.88135) with only the memory boost strength LAMX changed (2.8 -> 2.4 / 3.2); 'base' must reproduce v11.
# v29 (2026-12-14): RANK-AWARE memory boost. Each test query has at most one true train match, and on the real test the memory's
# 2nd/3rd/5th-best train scores match the null (team dev) distribution, so boosts on memory rank >= 2 are almost all false. On team dev
# (non-train-gold simulation) the full boost costs 113/2000 hits vs penalty-only; boosting only memory rank 1 costs 10.
# MEMRW = weights for memory ranks 1..5 (EI order, global over all 20000 train bundles); unset = v11 (every pair boosted).
# E5-free pipeline (2026-12-12): the TA ruled intfloat e5-*-v2 out. Same as the 0.87894 kernel (data304-col-refuse) but
# (1) the six E5 experts (e5, lora, dual, query_full, large, continuation) are dropped from the linear fusion (SRC = ce, ltr, tree),
# (2) 'raw' (fusion feature + the per-row values meta_fuse reuses) is rebuilt from its six E5-free RRF terms,
# (2b) raw rescaled by 13/6 so the memory/balancer doses keep their calibration (v1 without it: public 0.84812),
# (v5) memory = data304-halves5 mem_best: rz(tfidf + 2*SPLADE-FT + 4*e5-large v1 zero-shot) + 1.0*meta (halves det@5% 0.0828 vs 0.0707,
# both folds up); v1-v4 used the E5-free rz(tfidf + SPLADE-FT) memory below.
# (3) the review memory is the E5-free rz(tfidf + SPLADE-FT rmax) one (data304-splmem mem_tfidf_rmax, public 0.86967 memory).
# Pools, swc ranks, ce/ltr/tree, SPLADE-FT, ColBERT, goldlike_p2, the balancer are E5-free (provenance audit 2026-12-12).
# (base: data304-col-refuse <- data304-splft-refuse)
# RUNS: 'no8b' = linear fusion without the Qwen-8B features (lin_test.py); any other name X = with the score set
# q8{X}_team_dev_pool_scores.npz + q8{X}_test_pool_scores.npz (dev pre-balance check, then lin_test8k.py).
import glob, os, subprocess, sys, shutil, csv, time, json
BSEL, DOTEST = [0, 1], True  # split SIM-N batches across parallel kernels (2026-12-19)
import numpy as np
RUNS = {'v59e5Lrep': ['e5Lr5', 'rbl1pfrcm', 'col2d512mix', 'splft', 'timetm8']}  # v73: v69 with the AWS leaf-puzzle e5-large expert e5L (r5 TTA), rep  # 2026-12-19 v71 candidate: v69 + unified-item expert uni1t
_RUNS_V69 = 0  # 2026-12-18 v69 = v65 with timetm8 (timeprior7: + pseudo-v2 new-item era rows)
_RUNS_OLD = {'v59t6': ['e5l2ar5cm', 'rbl1pfrcm', 'col2d512mix', 'splft', 'timetm6']}  # 2026-12-17 v65 = v59 with timetm6 (timeprior5: + relative era)
find = lambda f: os.path.dirname(glob.glob(f'/kaggle/input/**/{f}', recursive=True)[0]) + '/'
A, B = find('parent_deep.npz'), find('dev_dump.npz')
T = '/kaggle/tmp/'
os.makedirs(T + 'fp', exist_ok=True); os.makedirs(T + 'project_release/project_release', exist_ok=True)
shutil.copy(A + 'global_catalog_known_prior_v1.py', T + 'fp/')
for f in ['train_gold.json', 'test_queries.json']:
    if not os.path.exists(T + 'project_release/project_release/' + f): os.symlink(A + f, T + 'project_release/project_release/' + f)
rd = lambda f: [r[1:] for r in list(csv.reader(open(f, encoding='utf-8')))[1:]]
ref = rd(find('sub_colsplft_k1.0_e5mem_pen3.0_r-4_0.csv') + 'sub_colsplft_k1.0_e5mem_pen3.0_r-4_0.csv')  # public 0.87894 (with E5)
MB = find('halves6_metrics.json'); MEMF = 'mem_best.npz'; assert 'halves6' in MB, MB  # v7 (2026-12-13): memory = data304-halves6 mem_best (trained e5-large v1 bundle matcher; det@5% 0.0907 vs 0.0828, cfg (2,16,0.5,3))
PRE = """_t=json.load(open(ROOT.parent/'project_release/project_release/train_gold.json',encoding='utf-8')); _kn=np.zeros(50000,bool); _kn[[int(r['item_id'][1:]) for r in _t]]=True; del _t
_z=np.load(S+'mem_meta.npz')['MP']; _D=float(os.environ.get('PDELTA','0')); _lo=float(os.environ.get('PLO','-2')); _hi=float(os.environ.get('PHI','2'))
_iT=(pool>=0)&_kn[np.maximum(pool,0)]; PEN=(_D*np.clip((_hi-_z)/(_hi-_lo),0,1)*_iT).astype(np.float32)
print('train-item penalty',_D,'ramp',_lo,_hi,'| mean over train pairs',round(float(PEN[_iT].mean()),3))
"""

SRC = ['ce', 'ltr', 'tree']
LIN_DEV5 = r'''# Linear fusion + Qwen3-8B expert (team dev excluded from its LoRA training). 4-fold CV x seeds 42/7/99.
import numpy as np, os
from meta_test import align, SRC, RANKS, S
from lin_dev import lin_features
from lin_dev4 import fit
TAG = os.environ.get('TAG', 'q8')
def q8_features(pool, q):
    v = pool >= 0; p = v & np.isfinite(q); a = np.where(p, q, np.nan)
    z = (a - np.nanmean(a, 1, keepdims=True)) / (np.nanstd(a, 1, keepdims=True) + 1e-6)
    rk = np.argsort(np.argsort(-np.where(p, a, -np.inf), 1, kind='stable'), 1, kind='stable')
    g = a - np.nanmax(a, 1, keepdims=True)
    return np.stack([np.where(p, z, -3), np.where(p, g, np.nanpercentile(g, 1)), np.where(p, 1. / (31 + rk), 0), p.astype(float)], -1)
if __name__ == '__main__':
    d = np.load(S + 'dev_dump.npz'); pool, gold, raw = d['pool'], d['gold'], d['raw'].astype(np.float64)
    N = len(pool); v = pool >= 0; y = pool == gold[:, None]
    X = lin_features(pool, raw, {s: align(pool, d[f'src_{s}_pool'], d[f'src_{s}_scores']) for s in SRC}, {s: d[f'rank_{s}'] for s in RANKS})
    X = np.concatenate([X, np.nan_to_num(q8_features(pool, np.load(S + 'q8/team_dev_pool_scores.npz')['pool_scores'].astype(np.float64)))], -1)
    X = (X - X[v].mean(0)) / (X[v].std(0) + 1e-9)
    hits = lambda sc: int(y[np.arange(N)[:, None], np.argsort(-np.where(v, sc, -np.inf), 1)[:, :10]].any(1).sum())
    res = []
    for seed in (42, 7, 99):
        fold = np.random.default_rng(seed).permutation(N) % 4; oof = np.zeros(pool.shape)
        for f in range(4):
            tr = np.where((fold != f) & y.any(1))[0]; w = fit(X[tr], v[tr], y[tr]); va = fold == f; oof[va] = X[va] @ w
        res.append(hits(oof)); np.save(S + f'dev_L{TAG}_{seed}.npy', np.where(v, oof, -1e9))
    print('with 8B: features', X.shape[-1], 'pre-balance', res, 'mean', round(np.mean(res), 1), flush=True)
'''
LIN_TEST = r'''# Fit the linear listwise fusion on all dev, apply to test -> meta_lin_test.npz (blend = linear score).
import numpy as np, json
from pathlib import Path
from scipy.optimize import minimize
from meta_test import align, SRC, RANKS, S, FP
from lin_dev import lin_features, pool, gold, raw, v, y, d
X = lin_features(pool, raw, {s: align(pool, d[f'src_{s}_pool'], d[f'src_{s}_scores']) for s in SRC}, {s: d[f'rank_{s}'] for s in RANKS})
mu, sd = X[v].mean(0), X[v].std(0) + 1e-9; X = (X - mu) / sd; idx = np.where(y.any(1))[0]
Xi, vi, yi = X[idx], v[idx], y[idx]
def obj(w):
    s = np.where(vi, Xi @ w, -np.inf); m = s.max(1, keepdims=True); e = np.exp(s - m); Z = e.sum(1, keepdims=True)
    ll = np.where(yi, s, 0).sum(1) - (m[:, 0] + np.log(Z[:, 0]))
    return -ll.sum() + w @ w, np.einsum('nw,nwf->f', e / Z - yi, Xi) + 2 * w
w = minimize(obj, np.zeros(X.shape[-1]), jac=True, method='L-BFGS-B').x; del X, Xi
t = np.load(S + 'parent_deep.npz'); tp, tr = t['pool'], t['raw'].astype(np.float64); tv = tp >= 0
rel = json.load(open(S + 'score_rel.json')); sp = np.load(FP / 'output/kaggle_20261123/swc_rank_pack/test.npz'); assert np.array_equal(sp['pool'], tp)
A = {s: (lambda z: align(tp, z['pool'], z['scores']))(np.load(FP / rel[s])) for s in SRC}
out = np.zeros(tp.shape)
for a in range(0, len(tp), 2000):
    Xc = lin_features(tp[a:a+2000], tr[a:a+2000], {s: A[s][a:a+2000] for s in SRC}, {s: sp[s + '_rank'][a:a+2000] for s in RANKS})
    out[a:a+2000] = ((Xc - mu) / sd) @ w
np.savez(S + 'meta_lin_test.npz', blend=np.where(tv, out, -1e9).astype(np.float32))
print('test linear top1 == raw top1', round(float((np.argmax(np.where(tv, out, -1e9), 1) == np.argmax(np.where(tv, tr, -1e9), 1)).mean()), 4))
'''

def patch(src, dst, subs):
    code = open(src, encoding='utf-8').read()
    for a, b in subs:
        assert code.count(a) == 1, (src, a)
        code = code.replace(a, b)
    open(dst, 'w', encoding='utf-8').write(code)


def run(cmd, cwd, env=None):
    t0 = time.time(); p = subprocess.run(cmd, cwd=cwd, env={**os.environ, **(env or {})}, capture_output=True, text=True)
    print(f'--- {" ".join(cmd[1:])} exit {p.returncode} {time.time() - t0:.0f}s', flush=True)
    print('\n'.join(l for l in (p.stdout + p.stderr).splitlines() if 'arn' not in l)[-2500:], flush=True)
    assert p.returncode == 0


SWC = ("FP / 'output/kaggle_20261123/swc_rank_pack/test.npz'", "FP / 'swc_test.npz'")
print('cpus', os.cpu_count(), flush=True)

# ---------- E5-free 'raw': the parent 12-term weighted RRF (replay_incumbent_test_v1.py ORDER/WEIGHTS, gpu_late_fusion.py
# rank_term / source_rrf / align) without the six E5 terms. Check: all 12 terms must reproduce the stored dev and test raw. ----------
OFFSET = 30
rank_term = lambda r: np.where(r >= 0, 1. / (OFFSET + 1. + np.maximum(r, 0)), 0.).astype(np.float32)
def source_rrf(pool, scores):
    valid = pool >= 0; order = np.argsort(-np.where(valid, scores, -np.inf), axis=1, kind='stable'); rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.broadcast_to(np.arange(pool.shape[1]), pool.shape), 1)
    return np.where(valid, 1. / (OFFSET + 1. + rank), 0.).astype(np.float32)
def align_(target, sp, sv):
    out = np.zeros(target.shape, np.float32)
    for i in range(len(target)):
        lk = {int(a): float(b) for a, b in zip(sp[i], sv[i]) if a >= 0}; out[i] = [lk.get(int(a), 0.) if a >= 0 else 0. for a in target[i]]
    return out
ORDER = ('sparse', 'word', 'category', 'ce', 'ltr', 'e5', 'tree', 'lora', 'dual', 'query_full', 'large', 'continuation')
W12 = dict(zip(ORDER, (1., 1., .5, 1.5, 1., .5, 1., .5, 2., 0., 2., 2.))); FREE = ('sparse', 'word', 'category', 'ce', 'ltr', 'tree')
def raws(pool, ranks, srcs):  # ranks: name -> rank array; srcs: name -> (source pool, scores)
    terms = {n: rank_term(ranks[n]) for n in ORDER[:3]}
    for n in ORDER[3:]: terms[n] = align_(pool, srcs[n][0], source_rrf(srcs[n][0], srcs[n][1].astype(np.float32)))
    full = np.zeros(pool.shape, np.float32); free = np.zeros(pool.shape, np.float32)
    for n in ORDER:
        if W12[n]: full = full + W12[n] * terms[n]
        if n in FREE: free = free + W12[n] * terms[n]
    return full, free
t0r = time.time(); DD = np.load(B + 'dev_dump.npz')
full_d, raw_dev = raws(DD['pool'], {n: DD[f'rank_{n}'] for n in ORDER[:3]}, {n: (DD[f'src_{n}_pool'], DD[f'src_{n}_scores']) for n in ORDER[3:]})
v_ = DD['pool'] >= 0; print('dev raw check: max |12-term - stored|', float(np.abs(full_d - DD['raw'])[v_].max()), round(time.time() - t0r), 's', flush=True)
PD = np.load(A + 'parent_deep.npz'); SW = np.load(find('swc_test.npz') + 'swc_test.npz'); assert np.array_equal(SW['pool'], PD['pool'])
rel = {n: find(f'ts_{n}.npz') + f'ts_{n}.npz' for n in ORDER[3:]}
full_t, raw_test = raws(PD['pool'], {n: SW[n + '_rank'] for n in ORDER[:3]}, {n: (lambda z: (z['pool'], z['scores']))(np.load(rel[n])) for n in ORDER[3:]})
v_ = PD['pool'] >= 0; print('test raw check: max |12-term - stored|', float(np.abs(full_t - PD['raw'])[v_].max()), round(time.time() - t0r), 's', flush=True)
# v2 fix: meta_fuse's memory dose (SCALE 0.057), the external insertion and the balancer were tuned on the 12-term raw (weight sum 13);
# the 6-term raw (weight sum 6) made the memory ~2.2x stronger (top-10 train share 0.28 -> 0.35, public 0.84812). Rescale by 13/6.
RS = float(os.environ.get('RAWSCALE', str(sum(W12.values()) / sum(W12[n] for n in FREE)))); raw_dev, raw_test = raw_dev * RS, raw_test * RS
print('raw scale', round(RS, 4), '| median row max raw: stored', round(float(np.median(PD['raw'].max(1))), 4), 'E5-free scaled', round(float(np.median(raw_test.max(1))), 4), flush=True)

# (uniqueness check: see data304-v11cap)
OLD_TOP = "top=np.take_along_axis(np.hstack([pool,EI]),np.argsort(-np.hstack([base,FE]),1,kind='stable')[:,:10],1)"
CAP = "SC=np.hstack([base,FE]).astype(np.float64); ID=np.hstack([pool,EI]); top=np.take_along_axis(ID,np.argsort(-SC,1,kind='stable')[:,:10],1)\n# 2026-12-13 capacity: train has exactly one query per item, so assume each catalog item is the gold of at most ONE test query.\n# Row softmax of the final scores, temperature set so the mean top-10 mass = 0.88 (public R@10), then Sinkhorn with column mass <= 1.\n_v=np.isfinite(SC); _id=np.where(_v,ID,0); _S=np.where(_v,SC-SC.max(1,keepdims=True),-np.inf)\ndef _sm(L):\n    Q=np.exp(L); return Q/Q.sum(1,keepdims=True)\n_m10=lambda b: float(np.partition(_sm(b*_S),-10,1)[:,-10:].sum(1).mean())\nlo,hi=1e-3,1e3\nfor _ in range(40):\n    mid=(lo*hi)**0.5; lo,hi=(mid,hi) if _m10(mid)<0.88 else (lo,mid)\nB0=(lo*hi)**0.5; _q0=_sm(B0*_S); _ms0=np.bincount(_id[_v],_q0[_v],minlength=50000)\nprint('capacity: beta',round(B0,4),'top10 mass',round(_m10(B0),4),'mean top1 prob',round(float(_q0.max(1).mean()),4),'| columns with mass>1:',int((_ms0>1).sum()),'excess mass',round(float(np.maximum(_ms0-1,0).sum()),1),flush=True)\n_qid=[r['query_id'] for r in qids_]; _t1=lambda T: (lambda c: (int((c>1).sum()), int(c[c>1].sum())))(np.bincount(T[:,0],minlength=50000))\nprint('top-1 shared items/queries before:',_t1(top),flush=True)\nfor _mm in [float(x) for x in os.environ.get('CAPM','1').split(',')]:\n    _L=_mm*B0*_S; _lv=np.zeros(50000)\n    for _it in range(500):\n        _Q=_sm(_L+np.where(_v,_lv[_id],0.0)); _ms=np.bincount(_id[_v],_Q[_v],minlength=50000)\n        _new=np.minimum(0.0,_lv-np.log(np.maximum(_ms,1e-300))); _d=float(np.abs(_new-_lv).max()); _lv=_new\n        if _d<1e-5: break\n    _F=np.where(_v,_L+_lv[_id],-np.inf); _tc=np.take_along_axis(ID,np.argsort(-_F,1,kind='stable')[:,:10],1)\n    print(f'cap x{_mm}: iters {_it+1} last change {_d:.1e} max col mass {_ms.max():.3f} | capped items {int((_lv<-1e-6).sum())} | rows top10 changed {sum(set(a)!=set(b) for a,b in zip(_tc,top))} top1 changed {int((_tc[:,0]!=top[:,0]).sum())} | top-1 shared after {_t1(_tc)} | top10 train share {known[_tc].mean():.4f}',flush=True)\n    assert all(len(set(r))==10 for r in _tc) and _tc.min()>=0\n    with open(S+OUTNAME.replace('.csv',f'_cap{_mm}.csv'),'w',newline='',encoding='utf-8') as f:\n        w=csv.writer(f); w.writerow(['query_id']+[f'item_id_{k}' for k in range(1,11)])\n        for qid,r in zip(_qid,_tc): w.writerow([qid]+[f'I{x:05d}' for x in r])\n    if os.environ.get('INSZ'):\n        _hm=np.load(os.environ['MEMHAND']); _EI,_EZ=_hm['EI'],_hm['EZ']; _z,_m=float(os.environ['INSZ']),float(os.environ['INSM'])\n        _sel=(_EZ[:,0]>_z)&(_EZ[:,0]-_EZ[:,1]>_m)&~(_tc==_EI[:,0][:,None]).any(1); _ti=_tc.copy(); _ti[_sel,9]=_EI[_sel,0]\n        assert all(len(set(r))==10 for r in _ti)\n        print(f'INSERT memory rank-1 (z>{_z}, margin>{_m}) at slot 10: {int(_sel.sum())} rows | replaced slot-10 train share {known[_tc[_sel,9]].mean():.3f} | top10 train share {known[_ti].mean():.4f}',flush=True)\n        with open(S+OUTNAME.replace('.csv',f'_cap{_mm}_ins{_z:g}.csv'),'w',newline='',encoding='utf-8') as f:\n            w=csv.writer(f); w.writerow(['query_id']+[f'item_id_{k}' for k in range(1,11)])\n            for qid,r in zip(_qid,_ti): w.writerow([qid]+[f'I{x:05d}' for x in r])\n    if os.environ.get('NFB'):   # 2026-12-17 T-SAFE NEW-ITEM REFILL: keep every train item of the final top-10, refill the new-item slots by z(fusion) + b*z(final)\n        _fin=_ti if os.environ.get('INSZ') else _tc; _P=pool.shape[1]; _isN=(pool>=0)&~known[np.maximum(pool,0)]\n        _zs=lambda A: (A-np.nanmean(A,1,keepdims=True))/(np.nanstd(A,1,keepdims=True)+1e-9)\n        _zb=_zs(np.where(_isN,bl,np.nan)); _zf=_zs(np.where(_isN&np.isfinite(_F[:,:_P]),_F[:,:_P],np.nan))\n        for _b in [float(x) for x in os.environ['NFB'].split(',')]:\n            _sc=_zb+_b*np.nan_to_num(_zf,nan=-50.0); _sc=np.where(_isN&np.isfinite(_sc),_sc,-np.inf); _cand=np.take_along_axis(pool,np.argsort(-_sc,1,kind='stable')[:,:10],1)\n            _out=np.zeros_like(_fin)\n            for _r in range(len(_fin)):\n                _tr=[int(x) for x in _fin[_r] if known[x]]; _nw=[int(x) for x in _cand[_r] if x not in _tr][:10-len(_tr)]; _out[_r]=_tr+_nw\n            assert all(len(set(r))==10 for r in _out) and all(set(x for x in a if known[x])==set(x for x in b if known[x]) for a,b in zip(_out,_fin)), 'train items changed'\n            print(f'NEWFILL b={_b:g}: rows with a different top-10 set {sum(set(a)!=set(b) for a,b in zip(_out,_fin))} | new items swapped {sum(len(set(a)-set(b)) for a,b in zip(_out,_fin))} | top10 train share {known[_out].mean():.4f}',flush=True)\n            with open(S+OUTNAME.replace('.csv',f'_cap{_mm}_nf{_b:g}.csv'),'w',newline='',encoding='utf-8') as f:\n                w=csv.writer(f); w.writerow(['query_id']+[f'item_id_{k}' for k in range(1,11)])\n                for qid,r in zip(_qid,_out): w.writerow([qid]+[f'I{x:05d}' for x in r])"
for X in RUNS:
    W = T + f's_{X}/'; os.makedirs(W)
    for d in (A, B):
        for f in os.listdir(d):
            if not (f.endswith('.py') or f.startswith('meta_lin8k') or f.startswith('q8')) and not os.path.exists(W + f): os.symlink(d + f, W + f)
    for f, z, r in (('dev_dump.npz', DD, raw_dev), ('parent_deep.npz', PD, raw_test)):
        os.remove(W + f); np.savez(W + f, **{k: z[k] for k in z.files if k != 'raw'}, raw=r.astype(z['raw'].dtype))
    json.dump({s: f'ts_{s}.npz' for s in SRC}, open(W + 'score_rel.json', 'w'))
    patch(B + 'meta_test.py', W + 'meta_test.py', [("S = 'C:/Users/pure3/AppData/Local/Temp/claude/s/888738691530/scratchpad/'", f"S = '{W}'"),
                                                  ("FP = Path(r'C:/Users/pure3/Documents/2026수업/2026-2 빅데분/final_project')", f"FP = Path('{W}')"),
                                                  ("SRC = ['ce', 'ltr', 'e5', 'tree', 'lora', 'dual', 'query_full', 'large', 'continuation']", "SRC = ['ce', 'ltr', 'tree']")])
    for f in ('lin_dev.py', 'lin_dev4.py'): shutil.copy(B + f, W + f)
    patch(B + 'lin_dev6.py', W + 'lin_dev6.py', [("TAG = os.environ.get('TAG', 'q8');", "QD = os.environ['QDIRS'].split(','); TAG = os.environ.get('TAG', 'q8');"),
        ("    X = np.concatenate([X, np.nan_to_num(q8_features(pool, np.load(S + 'q8/team_dev_pool_scores.npz')['pool_scores'].astype(np.float64)))], -1)", "    for _q in QD: X = np.concatenate([X, np.nan_to_num(q8_features(pool, np.load(S + _q + '/team_dev_pool_scores.npz')['pool_scores'].astype(np.float64)))], -1)"),
        ('wk[-4:] *= k', 'wk[-4 * len(QD):] *= k')])
    open(W + 'lin_dev5.py', 'w', encoding='utf-8').write(LIN_DEV5)
    open(W + 'lin_test_src.py', 'w', encoding='utf-8').write(LIN_TEST); patch(W + 'lin_test_src.py', W + 'lin_test.py', [SWC])
    patch(B + 'lin_test8k.py', W + 'lin_test8k.py', [SWC, ('KS = (1.5, 2.0)', 'KS = (1.0, 1.5)'), ('out = outs[2.0]', 'out = outs[1.0]'),
        ("X = np.concatenate([X, np.nan_to_num(q8_features(pool, np.load(S + 'q8/team_dev_pool_scores.npz')['pool_scores'].astype(np.float64)))], -1)", "QD = __import__('os').environ['QDIRS'].split(',')\nfor _q in QD: X = np.concatenate([X, np.nan_to_num(q8_features(pool, np.load(S + _q + '/team_dev_pool_scores.npz')['pool_scores'].astype(np.float64)))], -1)"),
        ("Q8 = np.load(S + 'q8/test_pool_scores.npz')['pool_scores'].astype(np.float64)\nassert np.array_equal(np.isnan(Q8), tp < 0), 'q8 test pool alignment'", "Q8s = [np.load(S + _q + '/test_pool_scores.npz')['pool_scores'].astype(np.float64) for _q in QD]\nassert all(np.array_equal(np.isnan(q), tp < 0) for q in Q8s), 'q8 test pool alignment'"),
        ('    Xc = np.concatenate([Xc, np.nan_to_num(q8_features(tp[a:a+2000], Q8[a:a+2000]))], -1)', '    for q in Q8s: Xc = np.concatenate([Xc, np.nan_to_num(q8_features(tp[a:a+2000], q[a:a+2000]))], -1)'),
        ('wk[-4:] *= k', 'wk[-4 * len(QD):] *= k'),
        ("w = minimize(obj, np.zeros(X.shape[-1]), jac=True, method='L-BFGS-B').x; del X, Xi", "w = minimize(obj, np.zeros(X.shape[-1]), jac=True, method='L-BFGS-B').x\nimport lightgbm as lgb, os as _os, json as _js\n_kn = np.zeros(50000, bool); _kn[[int(r['item_id'][1:]) for r in _js.load(open(S + 'train_gold.json', encoding='utf-8'))]] = True\nvU = v & ~(_kn[np.maximum(pool, 0)] & ~y); XiU, viU = X[idx], vU[idx]\ndef objU(w_):\n    s_ = np.where(viU, XiU @ w_, -np.inf); m_ = s_.max(1, keepdims=True); e_ = np.exp(s_ - m_); Z_ = e_.sum(1, keepdims=True)\n    ll_ = np.where(yi, s_, 0).sum(1) - (m_[:, 0] + np.log(Z_[:, 0])); return -ll_.sum() + w_ @ w_, np.einsum('nw,nwf->f', e_ / Z_ - yi, XiU) + 2 * w_\nwU = minimize(objU, np.zeros(X.shape[-1]), jac=True, method='L-BFGS-B').x\n_GB = lgb.train(dict(objective='lambdarank', learning_rate=0.05, num_leaves=31, min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, lambdarank_truncation_level=30, verbose=-1, num_threads=_os.cpu_count(), seed=0), lgb.Dataset(X[idx][vU[idx]], y[idx][vU[idx]].astype(int), group=vU[idx].sum(1)), 300)\nprint('unseen-only fits on dev rows', len(idx), '| mean unseen per row', round(float(vU.sum(1).mean()), 1), flush=True); del X, Xi, XiU"),
        ('outs = {k: np.zeros(tp.shape) for k in KS}', 'outs = {k: np.zeros(tp.shape) for k in KS}; LU = np.full(tp.shape, np.nan); GU = np.full(tp.shape, np.nan)'),
        ('    for k in KS:\n        wk = w.copy();', '    _n = (Xc - mu) / sd; _vv = tp[a:a+2000] >= 0; LU[a:a+2000] = _n @ wU; GU[a:a+2000][_vv] = _GB.predict(_n[_vv])\n    for k in KS:\n        wk = w.copy();'),
        ('out = outs[1.0]', "out = outs[1.0]\ntU = tv & ~_kn[np.maximum(tp, 0)]\ndef _zq(s_):\n    a_ = np.where(tU, s_, np.nan); return (a_ - np.nanmean(a_, 1, keepdims=True)) / (np.nanstd(a_, 1, keepdims=True) + 1e-9)\n_vals = -np.sort(-np.where(tU, out, -np.inf), 1)\nfor _tag, _sc in (('U0', _zq(LU)), ('U0.25', _zq(LU) + 0.25 * _zq(GU))):\n    _o = np.argsort(-np.where(tU, _sc, -np.inf), 1, kind='stable'); _mU = np.full(tp.shape, -np.inf); np.put_along_axis(_mU, _o, _vals, 1)\n    _m = np.where(tU, _mU, out); _m = np.where(tv, _m, -1e9)\n    assert np.array_equal(_m[tv & ~tU], np.where(tv, out, -1e9)[tv & ~tU]), 'train-item values must be unchanged'\n    assert np.allclose(np.sort(np.where(tU, _m, 0), 1), np.sort(np.where(tU, out, 0), 1)), 'unseen value multiset per row must be unchanged'\n    np.savez(S + f'meta_lin8k{_tag}_test.npz', blend=_m.astype(np.float32))\n    _t10 = lambda b: np.sort(np.argsort(-b, 1, kind='stable')[:, :10], 1)\n    print(_tag, '| top10 set same as linear', round(float((_t10(_m) == _t10(np.where(tv, out, -1e9))).all(1).mean()), 4), '| train items in top10 same', bool((tU[np.arange(len(tp))[:, None], _t10(_m)].sum(1) == tU[np.arange(len(tp))[:, None], _t10(np.where(tv, out, -1e9))].sum(1)).all()), flush=True)")])
    shutil.copy(W + 'lin_dev4.py', W + 'lin_dev4_base.py')
    patch(A + 'meta_fuse.py', W + 'mf.py', [("ALPHA=0.5", "ALPHA=float(os.environ.get('GLA','0.5'))"), ("TAU,LAM,SCALE=6.0,0.2,", "TAU,LAM,SCALE=float(os.environ.get('MTAU','6.0')),0.2,"), (OLD_TOP, CAP), (next(l for l in open(A + 'meta_fuse.py', encoding='utf-8').read().split('\n') if l.startswith('ROOT=Path(')),
                                              f"ROOT=Path('/kaggle/tmp/fp'); S='{W}'"),
                                             ("kp.CONFIG['known_prior_factor']=1.25", "kp.CONFIG['known_prior_factor']=float(os.environ.get('KPF','1.25'))"),("    tg,info=orig(rows,known_,catalog_size); tg=tg*w                   # non-train total mass unchanged", "    tg,info=orig(rows,known_,catalog_size); tg=tg*w*TIERW             # non-train total mass unchanged; TIERW (v42) redistributes the known mass by leaf tier"), ("kp.targets=gold_targets", "# v42 (2026-12-15): train leaves are designed (350 x 20, 100 x 35, 50 x 190 rows) and test takes ~20 train items per leaf\n# (memory partner rates by tier 1 : 0.59 : 0.09 vs 20/20 : 20/35 : 20/190 = 1 : 0.571 : 0.105). Known-item target x f_tier^TIERA, mean 1 over known items.\nimport collections as _cl\n_nl=_cl.Counter(r['category_path'] for r in t); TIERW=np.ones(50000); _ta=float(os.environ.get('TIERA','0'))\nif _ta>0:\n    _ids=np.array([int(r['item_id'][1:]) for r in t]); _fv=np.array([20.0/_nl[r['category_path']] for r in t])**_ta; TIERW[_ids]=_fv/_fv.mean()\n    print('TIERA',_ta,'known target weight by tier 20/35/190:',[round(float(TIERW[_ids][np.array([_nl[r['category_path']]==c for r in t])].mean()),3) for c in (20,35,190)],flush=True)\nkp.targets=gold_targets"),
                                             ("if os.environ.get('META'):", PRE + "if os.environ.get('META'):"),
                                             ("raw2=(raw+SCALE*LAM*np.maximum(MP-TAU,0)).astype(np.float32); raw2[pool<0]=-np.inf", "_rw=os.environ.get('MEMRW')\nif _rw:\n    _w=np.array(([float(x) for x in _rw.split(',')]+[0.0]*5)[:5],np.float32); WMP=np.zeros(pool.shape,np.float32)\n    for _k in range(5): WMP=np.where(pool==EI[:,_k:_k+1],np.maximum(WMP,_w[_k]),WMP)\n    print('rank-aware memory boost',_w.tolist(),'| boosted pool pairs (z>TAU) before',int(((MP>TAU)&isT).sum()),'after',int(((MP>TAU)&isT&(WMP>0)).sum()),flush=True)\nelse: _w=np.ones(5,np.float32); WMP=np.ones(pool.shape,np.float32)\nraw2=(raw+SCALE*LAM*WMP*np.maximum(MP-TAU,0)).astype(np.float32); raw2[pool<0]=-np.inf"),
                                             ("FE=np.where(ext,rowmin[:,None]+LAM*np.maximum(EZ-TAU,0),-np.inf)", "FE=np.where(ext&(_w[None,:]>0),rowmin[:,None]+LAM*_w[None,:]*np.maximum(EZ-TAU,0),-np.inf)"),
                                             ("['blend']; v_=pool>=0", "['blend']; v_=pool>=0; bl=np.where(v_,bl-PEN,bl)"),
                                             ("    raw=raw.copy(); np.put_along_axis(raw,od,rs,1); raw=np.where(v_,raw,z['raw']).astype(np.float32)", "    raw=raw.copy(); np.put_along_axis(raw,od,rs,1)\n    if os.environ.get('META_MODE')=='gap':   # 2026-12-13: blend (listwise log-prob) x one global scale (median rank-10/11 gap = raw's), anchored at the row's raw max; no clipping\n        bs=np.take_along_axis(np.where(v_,bl,-np.inf),od,1); a_=float(np.median(rs[:,9]-rs[:,10])/np.median(bs[:,9]-bs[:,10])); \n        raw=rs[:,:1]+a_*(np.where(v_,bl,0)-bs[:,:1]); print('META_MODE gap: scale',round(a_,5),'| median top1-top10 spread',round(float(np.median(-np.sort(-np.where(v_,raw,-np.inf),1)[:,9]-rs[:,0])),4),'vs rank-reassigned',round(float(np.median(rs[:,9]-rs[:,0])),4),flush=True)\n    raw=np.where(v_,raw,z['raw']).astype(np.float32)")])
    os.remove(W + 'mem_meta.npz'); os.symlink(MB + MEMF, W + 'mem_meta.npz')
    ENV = {'LAMX': '2.8', 'KPF': '0.7', 'PDELTA': '3.0', 'PLO': '-4', 'PHI': '0'}
    print(f'===== run {X}', flush=True)
    if X == 'no8b':
        run([sys.executable, 'lin_test.py'], W); meta = 'meta_lin_test.npz'
    else:
        for e in RUNS[X]:
            Q = find(f'q8{e}_test_pool_scores.npz'); os.makedirs(W + 'x_' + e)
            for k in ('team_dev_pool_scores.npz', 'test_pool_scores.npz'): os.symlink(Q + f'q8{e}_{k}', W + f'x_{e}/' + k)
        qd = ','.join('x_' + e for e in RUNS[X]); print('experts', qd, flush=True)
        pass  # v34: dev CV not needed (gbdt2 has it)  # no extra expert = 1532.7; +e5L 1539.3; +spl 1539.3 (x1)
        run([sys.executable, 'lin_test8k.py'], W, {'QDIRS': qd})
    # 2026-12-13 v11var: public-LB probes of the post-processing knobs around v11 (LAMX 2.8, KPF 0.7, PDELTA 3.0, capacity x1 = 0.88135)
    VARS = [('L2.0_K0.9_T6.0', {'LAMX': '2.0', 'KPF': '0.9', 'MTAU': '6.0', 'TIERA': '1', 'INSZ': '10', 'INSM': '1', 'MEMHAND': MB + 'mem_hand.npz'}), ]
    k, mode = '1.0', 'rank'; meta = f'meta_lin8k{k}_test.npz'
    for vn, ve in (VARS if DOTEST else []):
        out = f'sub_v46_{X}_{vn}.csv'; print('===== variant', vn, ve, flush=True)
        run([sys.executable, 'mf.py', '0', W + 'q_dummy.npz', out, '0', 'goldlike_p2.npy'], W, {**ENV, 'META': meta, 'META_MODE': mode, 'CAPM': '1', **ve})
        for _f in os.listdir(W):
            if _f.startswith(out[:-4] + '_cap'): shutil.copy(W + _f, '/kaggle/working/' + _f)

# ===== SIM-N on Kaggle CPU (2026-12-17; port of the SageMaker aws_sim/ bed): the 2000 team-dev rows are appended to test with their
# golds treated as NEW items (removed from every train-item set), own-row-excluded memory z (halves6 dev_memz_*), this set's dev OOF
# linear fusion as META blend, KPF rescaled; the deployed post-processing runs on test+dev; dev hits = labelled N-side recall
# after post-processing, reweighted to the test N tier mix (20/35/190 -> 0.7/0.2/0.1). Unseen-only dev cannot see train intrusion.
import re as _re, collections as _cl
_t = json.load(open(A + 'train_gold.json', encoding='utf-8')); _nl = _cl.Counter(r['category_path'] for r in _t)
for X in RUNS:
    W = T + f's_{X}/'; qd = ','.join('x_' + e for e in RUNS[X]); print(f'===== SIM-N {X}', flush=True)
    run([sys.executable, 'lin_dev6.py'], W, {'KS': '1', 'QDIRS': qd})
    OOF = np.mean([np.load(W + f'dev_Lq8k1.0_{sd}.npy') for sd in (42, 7, 99)], 0)
    OOF_all = OOF; NB = 4; _HH, _TT = [], []
    for BI in BSEL:
        R = T + f'sim_{X}_b{BI}/'; P = R + 's/'; os.makedirs(P); os.makedirs(R + 'fp'); os.makedirs(R + 'project_release/project_release')
        REW = ('parent_deep.npz', 'meta_lin8k1.0_test.npz', 'mem_meta.npz', 'mem_hand.npz', 'q_dummy.npz', 'goldlike_p2.npy', 'mf.py')
        for f in os.listdir(W):
            if f not in REW and not os.path.isdir(W + f): os.symlink(os.path.realpath(W + f), P + f)
        PD_, DD_ = np.load(W + 'parent_deep.npz'), np.load(W + 'dev_dump.npz'); NT, ND = len(PD_['pool']), len(DD_['pool'])
        _sel = np.array_split(np.random.default_rng(1).permutation(ND), NB)[BI]; DD_ = {k: (DD_[k][_sel] if DD_[k].ndim and len(DD_[k]) == ND else DD_[k]) for k in DD_.files}; ND = len(_sel); OOF = OOF_all[_sel]
        gold = DD_['gold'].astype(int); np.save(P + 'devgold.npy', gold); rows = np.load(W + 'x_' + RUNS[X][0] + '/team_dev_pool_scores.npz')['rows'][_sel]
        assert all(int(_t[i]['item_id'][1:]) == g for i, g in zip(rows, gold)) and OOF.shape == DD_['pool'].shape
        cat_ = lambda a, b: np.concatenate([a, b.astype(a.dtype)])
        np.savez(P + 'parent_deep.npz', pool=cat_(PD_['pool'], DD_['pool']), raw=cat_(PD_['raw'], DD_['raw']), adjusted=cat_(PD_['adjusted'], DD_['adjusted']), products=PD_['products'])
        np.savez(P + 'meta_lin8k1.0_test.npz', blend=cat_(np.load(W + 'meta_lin8k1.0_test.npz')['blend'], np.where(DD_['pool'] >= 0, OOF, -1e9)))
        for f, src, dz in (('mem_meta.npz', MB + MEMF, 'dev_memz_best.npy'), ('mem_hand.npz', MB + 'mem_hand.npz', 'dev_memz_hand.npy')):
            m = np.load(src); dzv = np.load(MB + dz)[_sel]; assert dzv.shape == DD_['pool'].shape
            np.savez(P + f, MP=cat_(m['MP'], dzv), EI=cat_(m['EI'], DD_['pool'][:, :5]), EZ=cat_(m['EZ'], np.full((ND, 5), -99.0)))
        q = np.load(W + 'q_dummy.npz'); np.savez(P + 'q_dummy.npz', **{k: (cat_(q[k], np.full((ND,) + q[k].shape[1:], np.nan if q[k].dtype.kind == 'f' else 0)) if q[k].ndim and len(q[k]) == NT else q[k]) for k in q.files})
        known = np.zeros(50000, bool); known[[int(r['item_id'][1:]) for r in _t]] = True; known[gold] = False
        gl = np.load(W + 'goldlike_p2.npy').copy(); _rng = np.random.default_rng(0); gl[gold] = _rng.choice(gl[~known & ~np.isin(np.arange(50000), gold)], ND); np.save(P + 'goldlike_p2.npy', gl)
        shutil.copy(A + 'train_gold.json', R + 'project_release/project_release/')
        tq = json.load(open(A + 'test_queries.json', encoding='utf-8')) + [{**{k: v for k, v in _t[i].items() if k not in ('item_id', 'category_path')}, 'query_id': f'DEV{j:04d}'} for j, i in enumerate(rows)]
        json.dump(tq, open(R + 'project_release/project_release/test_queries.json', 'w', encoding='utf-8'))
        kp = open(T + 'fp/global_catalog_known_prior_v1.py', encoding='utf-8').read(); assert kp.count('need(count in (16000,20000),3)') == 1
        open(R + 'fp/global_catalog_known_prior_v1.py', 'w', encoding='utf-8').write(kp.replace('need(count in (16000,20000),3)', 'pass'))
        ms = open(W + 'mf.py', encoding='utf-8').read(); a_ = f"ROOT=Path('/kaggle/tmp/fp'); S='{W}'"; assert ms.count(a_) == 1; ms = ms.replace(a_, f"ROOT=Path('{R}fp'); S='{P}'")
        DG = f"np.load('{P}devgold.npy')"
        for a_, b_ in ((r"(known\[\[int\(r\['item_id'\]\[1:\]\) for r in t\]\]=True)", r"\1; known[" + DG + "]=False"),
                       (r"(_kn\[\[int\(r\['item_id'\]\[1:\]\) for r in _t\]\]=True)", r"\1; _kn[" + DG + "]=False"),
                       (r"(TIERW\[_ids\]=_fv/_fv\.mean\(\))", r"\1; TIERW[" + DG + "]=1.0")):
            ms, n_ = _re.subn(a_, b_, ms); assert n_ == 1, a_
        a_ = "a,b=np.sort(old['MP'][isT]),np.sort(new['MP'][isT])"; assert ms.count(a_) == 1
        ms = ms.replace(a_, "_nt=len(old['MP']); a,b=np.sort(old['MP'][isT[:_nt]]),np.sort(new['MP'][:_nt][isT[:_nt]])")
        a_ = "int((old['MP'][isT]>6).sum())"; assert ms.count(a_) == 1; ms = ms.replace(a_, "int((old['MP'][isT[:_nt]]>6).sum())"); open(P + 'mf.py', 'w', encoding='utf-8').write(ms)
        vn, ve = VARS[0]; ve = {**ve, 'MEMHAND': P + 'mem_hand.npz', 'KPF': str(float(ve['KPF']) * NT / (NT + ND))}
        run([sys.executable, 'mf.py', '0', P + 'q_dummy.npz', f'sub_sim_{X}.csv', '0', 'goldlike_p2.npy'], P, {**ENV, 'META': 'meta_lin8k1.0_test.npz', 'META_MODE': 'rank', 'CAPM': '1', **ve})
        top = np.array([[int(x[1:]) for x in r[1:]] for r in list(csv.reader(open(P + f'sub_sim_{X}_cap1.0_ins10.csv', encoding='utf-8')))[1:]])
        real = np.array([[int(x[1:]) for x in r[1:]] for r in list(csv.reader(open(W + f'sub_v46_{X}_{vn}_cap1.0_ins10.csv', encoding='utf-8')))[1:]])
        d = top[NT:]; h = (d == gold[:, None]).any(1); h1 = d[:, 0] == gold; tier = np.array([_nl[_t[i]['category_path']] for i in rows]); Wt = {20: .7, 35: .2, 190: .1}
        wr = lambda v: sum(Wt[k] * v[tier == k].mean() for k in Wt); kn0 = np.zeros(50000, bool); kn0[[int(r['item_id'][1:]) for r in _t]] = True; kn0[gold] = False
        pool_ = DD_['pool']; y_ = pool_ == gold[:, None]; v_ = pool_ >= 0; isT_ = v_ & kn0[np.maximum(pool_, 0)]
        hit_ = lambda m: y_[np.arange(ND)[:, None], np.argsort(-np.where(m, OOF, -np.inf), 1, kind='stable')[:, :10]].any(1)
        np.savez_compressed(f'/kaggle/working/simn_{X}_b{BI}_dev.npz', top_final=d, top_cap=np.array([[int(x[1:]) for x in r[1:]] for r in list(csv.reader(open(P + f'sub_sim_{X}_cap1.0.csv', encoding='utf-8')))[1:]])[NT:],
                            top_pre=np.array([[int(x[1:]) for x in r[1:]] for r in list(csv.reader(open(P + f'sub_sim_{X}.csv', encoding='utf-8')))[1:]])[NT:], oof=OOF.astype(np.float32), pool=DD_['pool'], gold=gold, rows=rows,
                            memz=np.load(MB + 'dev_memz_best.npy')[_sel].astype(np.float32), sel=_sel)
        for _b in ve.get('NFB', '').split(',') if ve.get('NFB') else []:
            dn = np.array([[int(x[1:]) for x in r[1:]] for r in list(csv.reader(open(P + f'sub_sim_{X}_cap1.0_nf{float(_b):g}.csv', encoding='utf-8')))[1:]])[NT:]; hn = (dn == gold[:, None]).any(1)
            print(f'##### NEWFILL {X} b={_b}: N-R@10 weighted {wr(hn):.4f} | by tier 20/35/190 {hn[tier == 20].mean():.4f} {hn[tier == 35].mean():.4f} {hn[tier == 190].mean():.4f} | raw {int(hn.sum())} | vs final gained {int((hn & ~h).sum())} lost {int((~hn & h).sum())} | train share {kn0[dn].mean():.4f}', flush=True)
        print(f'##### SIMN {X} b{BI}: N-R@10 weighted {wr(h):.4f} | by tier 20/35/190 {h[tier == 20].mean():.4f} {h[tier == 35].mean():.4f} {h[tier == 190].mean():.4f} | weighted R@1 {wr(h1):.4f} | raw hits {int(h.sum())} '
              f'| dev top10 train share {kn0[d].mean():.4f} | fusion masked {wr(hit_(v_ & ~isT_)):.4f} full {wr(hit_(v_)):.4f} | test rows equal to real run {int(sum(set(a) == set(b) for a, b in zip(top[:NT], real)))}/{NT}', flush=True)
        _HH.append(h); _TT.append(tier)
    _h, _tt = np.concatenate(_HH), np.concatenate(_TT)
    print(f'##### BSIMN {X}: batched N-R@10 weighted {sum(Wt[k] * _h[_tt == k].mean() for k in Wt):.4f} | raw hits {int(_h.sum())} | per batch {[int(x.sum()) for x in _HH]}', flush=True)
