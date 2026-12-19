# Split-bundle memory lab v6 (2026-12-13): the dense channel is now a TRAINED bundle matcher. e5-large v1 is fine-tuned so that two
# disjoint review subsets of one train item embed close (symmetric InfoNCE, in-batch negatives; batches = 4 seeds + their 7 nearest
# SPLADE-FT bundles, so negatives look alike). Training rows never include U (team dev + last 1000), so the halves-lab queries stay
# unseen. Same embedding as inference: per-review 'query: ' mean-pool -> unit -> mean per bundle -> unit. Grid c widened.
# Split-bundle memory lab v5 (2026-12-12): the TA ruled e5-*-v2 out, so the dense channel is intfloat/e5-large (v1, data in
# arXiv 2212.03533) instead; grid widened on c (e5 weight). Otherwise = v2 (data304-halves2).
# v2 header: v1 (data304-halves) + a zero-shot dense channel (intfloat/e5-large-v2, per-review
# embeddings mean-pooled per bundle) + a grid over the text mix and the metadata strength, picked on detection.
# Halves: every train bundle split 2/3 at random; queries = A halves of the 3000 rows SPLADE-FT never saw; bank = B halves of
# all 20000 rows; positive = own row. Score family (current memory = b1 c0 m1 g3):
#   rz(z_tfidf + b*z_splade + c*z_e5) + m*(-g*gap + 1.25*kde_mean - 0.3*d_rating - 2*d_verified - 2*d_loghelp)
# The best config is then applied to the real test -> train memory and saved like the splmem files (quantile-mapped onto
# the TF-IDF full-meta scale) for the fusion kernel.
import random as _rnd, numpy as _np, torch as _torch  # course rule: fixed seeds for Python, NumPy and PyTorch
_rnd.seed(42); _np.random.seed(42); _torch.manual_seed(42); _torch.cuda.manual_seed_all(42)
import glob, json, os, re, time
import numpy as np, torch
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoModel, AutoModelForMaskedLM, AutoTokenizer

find = lambda f: os.path.dirname(glob.glob(f'/kaggle/input/**/{f}', recursive=True)[0]) + '/'
A_, B_, SP, MF = (find(f) for f in ('parent_deep.npz', 'dev_dump.npz', 'splft_model.pt', 'mem_tfidf_rmax.npz'))
O = '/kaggle/working/'; cu = 'cuda'; t0 = time.time(); log = {}
print(torch.cuda.get_device_name(0), flush=True)
t = json.load(open(A_ + 'train_gold.json', encoding='utf-8')); q = json.load(open(A_ + 'test_queries.json', encoding='utf-8'))
clean = lambda s: re.sub(r'<[^>]+>|\[\[VIDEOID:[^\]]*\]\]', ' ', s or '')
F_ = lambda R, k: np.array([[x[k] for x in r['reviews']] for r in R], dtype=np.float64)
Ty, Qy = F_(t, 'timestamp') / 3.15576e10 + 1970, F_(q, 'timestamp') / 3.15576e10 + 1970
Tr, Qr, Tv, Qv, Th, Qh = F_(t, 'rating'), F_(q, 'rating'), F_(t, 'verified_purchase'), F_(q, 'verified_purchase'), F_(t, 'helpful_vote'), F_(q, 'helpful_vote')
g = np.array([int(r['item_id'][1:]) for r in t]); tpos = np.full(50000, -1); tpos[g] = np.arange(20000)
dd = np.load(B_ + 'dev_dump.npz'); dpool, team = dd['pool'], tpos[dd['gold']]; assert (team >= 0).all()
U = np.union1d(team, np.arange(19000, 20000)); N = 20000
perm = np.argsort(np.random.default_rng(0).random((N, 5)), 1); IA, IB = perm[:, :2], perm[:, 2:]   # same split as v1
sub = lambda X, I: np.take_along_axis(X, I, 1)
doc = lambda r, idx=range(5): ' '.join(clean(r['reviews'][k]['text']) for k in idx)
vec = TfidfVectorizer(sublinear_tf=True, min_df=2, stop_words='english', dtype=np.float32).fit([doc(r) for r in t] + [doc(r) for r in q])
XA, XQ = vec.transform([doc(r) for r in t]), vec.transform([doc(r) for r in q])
XhA, XhB = vec.transform([doc(t[i], IA[i]) for i in U]), vec.transform([doc(t[i], IB[i]) for i in range(N)])
print('tfidf ready', round(time.time() - t0), 's', flush=True)
TT, TQ = [clean(v['text']) for r in t for v in r['reviews']], [clean(v['text']) for r in q for v in r['reviews']]

# ---------- SPLADE-FT per-review vectors, max-pooled per (half) bundle ----------
MN = 'naver/splade-cocondenser-ensembledistil'; tok = AutoTokenizer.from_pretrained(MN); model = AutoModelForMaskedLM.from_pretrained(MN)
r_ = model.load_state_dict(torch.load(SP + 'splft_model.pt', map_location='cpu'), strict=False)
assert all('position_ids' in k or 'decoder' in k for k in r_.missing_keys + r_.unexpected_keys); model = model.to(cu).eval()
VS = model.config.vocab_size


@torch.no_grad()
def encode(texts, maxlen=256, bs=32):  # = splade_expert_v1.encode
    order = np.argsort([-len(x) for x in texts], kind='stable'); out = torch.zeros((len(texts), VS), dtype=torch.float16, device=cu)
    for s in range(0, len(texts), bs):
        idx = order[s:s + bs]; b = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=maxlen, return_tensors='pt').to(cu)
        with torch.autocast('cuda', dtype=torch.float16): lg = model(**b).logits
        out[torch.from_numpy(idx).to(cu)] = (torch.log1p(torch.relu(lg.float())) * b['attention_mask'].unsqueeze(-1)).amax(1).half()
    return out


def unit(X):
    for s in range(0, len(X), 2000): X[s:s + 2000] /= X[s:s + 2000].float().norm(dim=1, keepdim=True).clamp(min=1e-6).half()
    return X


ST, SB, SQ = (torch.zeros((n, VS), dtype=torch.float16, device=cu) for n in (N, N, len(q))); SA = torch.zeros((len(U), VS), dtype=torch.float16, device=cu)
upos = np.full(N, -1); upos[U] = np.arange(len(U))
for R, TX, out in ((t, TT, ST), (q, TQ, SQ)):
    for s in range(0, len(R), 4000):
        V = encode(TX[5 * s:5 * (s + 4000)]).view(-1, 5, VS); n = len(V); out[s:s + n] = V.amax(1)
        if R is t:
            ar = torch.arange(n, device=cu)[:, None]; SB[s:s + n] = V[ar, torch.from_numpy(IB[s:s + n]).to(cu)].amax(1)
            m = upos[s:s + n] >= 0
            if m.any(): SA[torch.from_numpy(upos[s:s + n][m]).to(cu)] = V[torch.from_numpy(np.where(m)[0]).to(cu)[:, None], torch.from_numpy(IA[s:s + n][m]).to(cu)].amax(1)
        del V
for X in (ST, SB, SQ, SA): unit(X)
del model; torch.cuda.empty_cache(); print('splade encoded', round(time.time() - t0), 's', flush=True)

# ---------- e5-large (v1) zero-shot: per-review embeddings ("query: " on both sides, symmetric task), mean per bundle ----------
EN = 'intfloat/e5-large'; etok = AutoTokenizer.from_pretrained(EN); emod = AutoModel.from_pretrained(EN).to(cu)
NB, TAU, LR, EP, ML = 32, 0.02, 1e-5, 2, 192
trows = np.setdiff1d(np.arange(N), U); tset = torch.from_numpy(trows).to(cu); NN = np.zeros((len(trows), 7), np.int64)
for s in range(0, len(trows), 1000):  # 7 nearest training bundles by SPLADE-FT (own row excluded)
    sim = (ST[tset[s:s + 1000]] @ ST[tset].T).float(); sim[torch.arange(len(sim), device=cu), torch.arange(s, s + len(sim), device=cu)] = -1
    NN[s:s + 1000] = trows[sim.topk(7, 1).indices.cpu().numpy()]
for name in ('ST', 'SB', 'SQ', 'SA'): globals()[name] = globals()[name].cpu()  # free the T4 for training
torch.cuda.empty_cache(); rng = np.random.default_rng(0); emod.gradient_checkpointing_enable(); emod.train()
opt = torch.optim.AdamW(emod.parameters(), lr=LR, weight_decay=0.01); spe = len(trows) // NB; steps = spe * EP
sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda x: min(1.0, (x + 1) / 50) * max(0.0, 1 - x / steps)); scaler = torch.amp.GradScaler()
nnpos = {int(r): k for k, r in enumerate(trows)}; run = 0.0; t1 = time.time()


def emb_train(texts):  # unit per-review embeddings with grad; length-sorted chunks to cut padding
    order = np.argsort([len(x) for x in texts]); out = [None] * len(texts)
    for ch in np.array_split(order, 4):
        b = etok(['query: ' + texts[i] for i in ch], padding=True, truncation=True, max_length=ML, return_tensors='pt').to(cu)
        with torch.autocast('cuda', dtype=torch.float16): h = emod(**b).last_hidden_state
        m = b['attention_mask'].unsqueeze(-1).float(); e = F.normalize((h.float() * m).sum(1) / m.sum(1), dim=-1)
        for j, i in enumerate(ch): out[i] = e[j]
    return torch.stack(out)


for st in range(steps):
    if st % spe == 0: seeds = rng.permutation(trows); sp = 0
    rows = []
    while len(rows) < NB:
        r = int(seeds[sp % len(seeds)]); sp += 1
        rows += [x for x in [r] + NN[nnpos[r]].tolist() if x not in rows]
    rows = rows[:NB]; texts, seg = [], []
    for r in rows:
        p = rng.permutation(5); k = int(rng.integers(2, 4)); texts += [clean(t[r]['reviews'][j]['text']) for j in p]; seg.append(k)
    E = emb_train(texts).view(NB, 5, -1); mA = torch.zeros(NB, 5, 1, device=cu)
    for i, k in enumerate(seg): mA[i, :k] = 1
    A = F.normalize((E * mA).sum(1) / mA.sum(1), dim=-1); B = F.normalize((E * (1 - mA)).sum(1) / (1 - mA).sum(1), dim=-1)
    lg = A @ B.T / TAU; y = torch.arange(NB, device=cu); loss = (F.cross_entropy(lg, y) + F.cross_entropy(lg.T, y)) / 2
    opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(emod.parameters(), 1.0)
    scaler.step(opt); scaler.update(); sch.step(); run = 0.98 * run + 0.02 * loss.item() if st else loss.item()
    if st % 50 == 0 or st == steps - 1: print(f'matcher step {st}/{steps} loss {run:.4f} {time.time() - t1:.0f}s mem {torch.cuda.max_memory_allocated() / 1e9:.1f}G', flush=True)
log['matcher'] = dict(model=EN, nb=NB, tau=TAU, lr=LR, epochs=EP, maxlen=ML, steps=steps, seconds=round(time.time() - t1), train_rows=int(len(trows)))
emod.gradient_checkpointing_disable(); emod.eval(); del opt, sch; torch.cuda.empty_cache()
for name in ('ST', 'SB', 'SQ', 'SA'): globals()[name] = globals()[name].to(cu)


@torch.no_grad()
def e5enc(texts, maxlen=256, bs=64):
    order = np.argsort([-len(x) for x in texts], kind='stable'); out = torch.zeros((len(texts), emod.config.hidden_size), dtype=torch.float16, device=cu)
    for s in range(0, len(texts), bs):
        idx = order[s:s + bs]; b = etok(['query: ' + texts[i] for i in idx], padding=True, truncation=True, max_length=maxlen, return_tensors='pt').to(cu)
        with torch.autocast('cuda', dtype=torch.float16): h = emod(**b).last_hidden_state
        m = b['attention_mask'].unsqueeze(-1).float(); out[torch.from_numpy(idx).to(cu)] = F.normalize((h.float() * m).sum(1) / m.sum(1), dim=-1).half()
    return out


RT, RQ = e5enc(TT).view(N, 5, -1), e5enc(TQ).view(len(q), 5, -1)
nrm = lambda X: F.normalize(X.float(), dim=-1).half()
ET, EQ = nrm(RT.float().mean(1)), nrm(RQ.float().mean(1))
EB = nrm(RT[torch.arange(N, device=cu)[:, None], torch.from_numpy(IB).to(cu)].float().mean(1))
EA = nrm(RT[torch.from_numpy(U).to(cu)[:, None], torch.from_numpy(IA[U]).to(cu)].float().mean(1))
del RT, RQ, emod; torch.cuda.empty_cache(); print('e5 encoded', round(time.time() - t0), 's', flush=True)

# ---------- features ----------
Tt = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=cu)
rz = lambda S_: (S_ - S_.nanmean(1, keepdim=True)) / ((S_ - S_.nanmean(1, keepdim=True)) ** 2).nanmean(1, keepdim=True).sqrt()
NAMES = ['z_tfidf', 'z_splade', 'z_e5', 'gap', 'kde_mean', 'd_rating', 'd_verified', 'd_loghelp']


def bankmeta(Y, R, V_, H):
    return dict(y=Tt(Y), lo=Tt(Y.min(1)), hi=Tt(Y.max(1)), r=Tt(R.mean(1)), v=Tt(V_.mean(1)), h=Tt(np.log1p(H.mean(1))))


def feats(sims, Y, R, V_, H, bk, own=None):
    """b x N x 8 features from the 3 raw similarity matrices (own bank row -> NaN, excluded from the row stats)."""
    if own is not None:
        ar = torch.arange(len(own), device=cu); o = torch.from_numpy(own).to(cu)
        for x in sims: x[ar, o] = float('nan')
    Y = Tt(Y); gap = (torch.maximum(bk['lo'][None], Y.min(1).values[:, None]) - torch.minimum(bk['hi'][None], Y.max(1).values[:, None])).clamp(min=0)
    kde = sum(torch.log(torch.exp(-0.5 * ((Y[:, a, None, None] - bk['y'][None]) / 0.5) ** 2).mean(2) + 1e-4) for a in range(Y.shape[1])) / Y.shape[1]
    d = lambda a, b: (Tt(a)[:, None] - b[None]).abs()
    return torch.stack([rz(x) for x in sims] + [gap, kde, d(R.mean(1), bk['r']), d(V_.mean(1), bk['v']), d(np.log1p(H.mean(1)), bk['h'])], -1)


def combo(Fq, b, c, m, gw):  # (1, 0, 1, 3) is the 0.86967 memory; kde_mean x 1.25 = the 5-review sum x 0.25
    meta = -gw * Fq[..., 3] + 1.25 * Fq[..., 4] - 0.3 * Fq[..., 5] - 2 * Fq[..., 6] - 2 * Fq[..., 7]
    return rz(Fq[..., 0] + b * Fq[..., 1] + c * Fq[..., 2]) + m * meta


bkB = bankmeta(sub(Ty, IB), sub(Tr, IB), sub(Tv, IB), sub(Th, IB)); bkT = bankmeta(Ty, Tr, Tv, Th)
FU = torch.zeros((len(U), N, 8), dtype=torch.float16, device=cu)
for s in range(0, len(U), 250):
    i = U[s:s + 250]; j = slice(s, s + len(i))
    FU[j] = feats([torch.from_numpy((XhA[j] @ XhB.T).toarray()).to(cu), (SA[j] @ SB.T).float(), (EA[j] @ EB.T).float()],
                  sub(Ty[i], IA[i]), sub(Tr[i], IA[i]), sub(Tv[i], IA[i]), sub(Th[i], IA[i]), bkB).half()
assert torch.isfinite(FU).all(); pos = torch.from_numpy(U).to(cu); print('half features', tuple(FU.shape), round(time.time() - t0), 's', flush=True)


def metrics(S_, rows):  # S_: len(rows) x N scores; own half is the positive
    p = pos[rows]; ar = torch.arange(len(rows), device=cu); sp_ = S_[ar, p]; Sx = S_.clone(); Sx[ar, p] = -1e9; other = Sx.max(1).values
    rank1 = sp_ > other; r5 = (Sx > sp_[:, None]).sum(1) < 5; out = {'top1': rank1.float().mean().item(), 'r5': r5.float().mean().item()}
    for fpr in (0.01, 0.05, 0.1):
        thr = torch.quantile(other.float(), 1 - fpr); out[f'det@{fpr}'] = (rank1 & (sp_ >= thr)).float().mean().item()
    return {k: round(v, 4) for k, v in out.items()}


F32 = FU.float(); del FU; allr = torch.arange(len(U), device=cu)
fold = torch.from_numpy(np.random.default_rng(1).permutation(len(U)) % 2).to(cu); f0, f1 = torch.where(fold == 0)[0], torch.where(fold == 1)[0]
res = {f'only_{NAMES[k]}': metrics(F32[..., k], allr) for k in range(3)}
grid = []
for b in (0, 1, 2):
    for c in (0, 1, 2, 3, 4, 6, 8, 12, 16):
        for m in (0.5, 0.75, 1.0):
            for gw in (2.0, 3.0):
                S_ = combo(F32, b, c, m, gw)
                grid.append({'cfg': (b, c, m, gw), 'all': metrics(S_, allr), 'f0': metrics(S_[f0], f0), 'f1': metrics(S_[f1], f1)})
cur = next(x for x in grid if x['cfg'] == (1, 0, 1.0, 3.0)); res['current (b1 c0 m1 g3)'] = cur['all']
grid.sort(key=lambda x: -x['all']['det@0.05']); bestcfg = grid[0]['cfg']; res[f'best {bestcfg}'] = grid[0]['all']
nos = [x for x in grid if x['cfg'][1] == 0]; res[f'best without e5 {nos[0]["cfg"]}'] = nos[0]['all']
print('\nsplit-bundle results on 3000 unseen queries (bank = 20000 B halves)')
print(f'{"score":34s} top1    r5      det@1%  det@5%  det@10%')
for k, v in res.items(): print(f'{k:34s} ' + '  '.join(f'{v[x]:.4f}' for x in ('top1', 'r5', 'det@0.01', 'det@0.05', 'det@0.1')), flush=True)
print('\ntop 12 configs by det@5% (b splade, c e5, m meta, g gap): all | fold0 | fold1')
for x in grid[:12]: print(x['cfg'], x['all']['top1'], x['all']['det@0.05'], '|', x['f0']['det@0.05'], '|', x['f1']['det@0.05'], flush=True)
log['split_results'] = res; log['grid'] = grid; del F32; torch.cuda.empty_cache()

# ---------- real memory: test full bundles -> train full bundles ----------
tpool = np.load(A_ + 'parent_deep.npz')['pool']; pp = np.where(tpool >= 0, tpos[np.maximum(tpool, 0)], -1); isT = pp >= 0
CF = {'hand': (1, 0, 1.0, 3.0), 'best': bestcfg}; KS = list(CF)
MP = {k: np.zeros(tpool.shape, np.float32) for k in KS}; EI = {k: np.zeros((len(q), 5), np.int64) for k in KS}
EZ = {k: np.zeros((len(q), 5), np.float32) for k in KS}; best = {k: [] for k in KS}
for s in range(0, len(q), 500):
    rows = np.arange(s, min(s + 500, len(q))); p = torch.from_numpy(pp[rows]).to(cu)
    Fq = feats([torch.from_numpy((XQ[rows] @ XA.T).toarray()).to(cu), (SQ[rows] @ ST.T).float(), (EQ[rows] @ ET.T).float()], Qy[rows], Qr[rows], Qv[rows], Qh[rows], bkT)
    for k in KS:
        z = combo(Fq, *CF[k]); MP[k][rows] = torch.where(p >= 0, z.gather(1, p.clamp(min=0)), torch.zeros_like(p, dtype=z.dtype)).cpu().numpy()
        v_, i_ = z.topk(5, 1); EI[k][rows] = g[i_.cpu().numpy()]; EZ[k][rows] = v_.cpu().numpy(); best[k].append(v_[:, 0].cpu().numpy())
    del Fq
null = {k: [] for k in KS}; Zd = {k: np.zeros(dpool.shape, np.float32) for k in KS}; dp = np.where(dpool >= 0, tpos[np.maximum(dpool, 0)], -1)
for rows_, store in ((U, None), (team, Zd)):
    for s in range(0, len(rows_), 250):
        i = rows_[s:s + 250]
        Fq = feats([torch.from_numpy((XA[i] @ XA.T).toarray()).to(cu), (ST[i] @ ST.T).float(), (ET[i] @ ET.T).float()], Ty[i], Tr[i], Tv[i], Th[i], bkT, own=i)
        for k in KS:
            z = torch.nan_to_num(combo(Fq, *CF[k]), nan=-1e9)
            if store is None: null[k].append(z.max(1).values.cpu().numpy())
            else:
                p = torch.from_numpy(dp[s:s + 250]).to(cu)
                Zd[k][s:s + 250] = torch.where(p >= 0, z.gather(1, p.clamp(min=0)), torch.zeros_like(p, dtype=z.dtype)).cpu().numpy()
        del Fq
best = {k: np.concatenate(v) for k, v in best.items()}; null = {k: np.concatenate(v) for k, v in null.items()}
ref = np.load(MF + 'mem_tfidf_rmax.npz'); log['hand_vs_splmem_EI_top1_agreement'] = round(float((EI['hand'][:, 0] == ref['EI'][:, 0]).mean()), 4)
log['best_vs_hand_EI_top1_agreement'] = round(float((EI['best'][:, 0] == EI['hand'][:, 0]).mean()), 4)
est = {k: [int((best[k] >= np.quantile(null[k], 1 - fp)).sum() - fp * len(q)) for fp in (0.1, 0.05, 0.02, 0.01)] for k in KS}
log['real_label_free_est'] = est
print('\nhand on real data vs the 0.86967 memory file: EI top-1 agreement', log['hand_vs_splmem_EI_top1_agreement'], '| best vs hand', log['best_vs_hand_EI_top1_agreement'])
print('real test label-free est. true matches (FP .1/.05/.02/.01):', est, flush=True)

old = np.load(A_ + 'mem_meta.npz')['MP'][isT]; qs = np.concatenate([np.linspace(0, 0.99, 991), 1 - np.logspace(-2, -7, 500)]); qb = np.quantile(old, qs)
for k in KS:
    qa = np.quantile(MP[k][isT], qs); cm = lambda x: np.where(x <= qa[-1], np.interp(x, qa, qb), qb[-1] + (x - qa[-1]))
    np.savez(O + f'mem_{k}.npz', MP=np.where(isT, cm(MP[k]), 0).astype(np.float32), EI=EI[k], EZ=cm(EZ[k]).astype(np.float32))
    np.save(O + f'dev_memz_{k}.npy', cm(Zd[k]).astype(np.float32))
json.dump(log, open(O + 'halves6_metrics.json', 'w'), indent=1); print('done', round(time.time() - t0), 's', flush=True)
