# uni1 (2026-12-18): UNIFIED ITEM REPRESENTATION. One e5-large bi-encoder scores train items and new items on ONE scale:
# a train item's doc = catalog text + its own train reviews ("reviewed doc"); a new item's doc = catalog text only. Training mixes
#   N-type: train query -> its gold as a catalog-only doc (its reviews ARE the query), negatives incl. reviewed train items;
#   T-type: confident pseudo test query -> reviewed train-item doc (pseudo_v2 rows whose item is a train item, x2 upsampled);
#   pseudo-N: pseudo_v2 new-item rows -> catalog-only doc.
# So the model itself learns the train-vs-new routing that the hand post-processing (memory boost, KPF, TIERA) does now.
# Team-dev gold items are ALWAYS catalog-only (in training negatives and in the dev eval) = SIM-N view, no dev leakage.
# Eval: dev full-pool hits@10 (all pool items, train items reviewed) + unseen-only hits; T holdout (500 pseudo T rows never
# trained) hits@10 in the test pool. Init e5l1p. SMOKE=1 -> CPU, tiny subsets, a few steps (Kaggle CPU code check).
# (repo note) The FINAL e5L expert was trained with this script on AWS SageMaker ml.g6.2xlarge (L4), launched by e5L_job.sh with
# NOREV=1 (catalog-only docs: the 'reviewed doc' part of the uni1 design above is switched off), LEAFB=1 (same-leaf batches), LD=384, TLIM=9000.
import random as _rnd, numpy as _np, torch as _torch  # course rule: fixed seeds for Python, NumPy and PyTorch
_rnd.seed(42); _np.random.seed(42); _torch.manual_seed(42); _torch.cuda.manual_seed_all(42)
import glob, json, os, re, time
import numpy as np, torch, torch.nn.functional as F
import transformers
from transformers import AutoModel, AutoTokenizer

SMOKE = os.environ.get('SMOKE') == '1'
E_ = lambda k, d: type(d)(os.environ.get(k, d))
MN, LQ, LD, NNEG, BS, LR, TAU = 'intfloat/e5-large', 512, E_('LD', 384), 7, E_('BS', 8), 1e-5, 0.02; TUP = E_('TUP', 2)
TAG = os.environ.get('TAG', 'uni1'); SEED = int(os.environ.get('SEED', '42')); MAXSTEPS = int(os.environ.get('MAXSTEPS', '0')); TLIM = float(os.environ.get('TLIM', '12600'))  # hard wall-clock cap (s since start) for the training loop
RCH = E_('RCH', 200)  # chars kept per train review in a reviewed doc
O = os.environ.get('OUT', '/kaggle/working') + f'/{TAG}out/'; os.makedirs(O, exist_ok=True); cu = 'cpu' if SMOKE else 'cuda'; t00 = time.time()
torch.manual_seed(SEED); np.random.seed(SEED)
print(transformers.__version__, torch.__version__, 'SMOKE' if SMOKE else torch.cuda.get_device_name(0), flush=True)
find = lambda f: sorted(glob.glob(os.environ.get('INP', '/kaggle/input') + f'/**/{f}', recursive=True))[0]
J = lambda f: json.load(open(find(f), encoding='utf-8'))
train, test, cat = J('train_gold.json'), J('test_queries.json'), J('catalog.json')
clean = lambda s: re.sub(r'<[^>]+>|\[\[VIDEOID:[^\]]*\]\]', ' ', s or '')
DATES = os.environ.get('DATES') == '1'  # prefix every review (query side and reviewed docs) with its [YYYY-MM]
import datetime as _dt
rv_ = lambda v: (f"[{_dt.datetime.utcfromtimestamp(v['timestamp'] / 1000):%Y-%m}] " if DATES else '') + clean(v['text'])
assert all(int(x['item_id'][1:]) == i for i, x in enumerate(cat))
gold = np.array([int(r['item_id'][1:]) for r in train]); tpos = np.full(50000, -1); tpos[gold] = np.arange(len(train))
dd = np.load(find('pr_in.npz')); dpool, team, tpool = dd['dpool'], dd['team'], dd['tpool']; dg = gold[team]
kn = np.zeros(50000, bool); kn[gold] = True; teamitem = np.zeros(50000, bool); teamitem[dg] = True
tr_idx = np.setdiff1d(np.arange(len(train) - 1000), team); top30 = np.load(find('train_top30.npy'))


def doc(j, rev):  # reviews go right after title/store so they survive truncation
    x = cat[j]; p = [x['title'] or '', f"Store: {x['store']}" if x['store'] else '']
    if rev: p.append('Reviews: ' + ' | '.join(rv_(v)[:RCH + (10 if DATES else 0)] for v in train[tpos[j]]['reviews']))
    p += [clean(x['features']), clean(x['description'])]
    return 'passage: ' + '\n'.join(s for s in p if s.strip())
NOREV = os.environ.get('NOREV') == '1'  # 2026-12-19: plain catalog-only expert (no reviewed docs) = new-item ranker, leaf-puzzle batches
REV = (kn & ~teamitem) & (not NOREV)  # items whose doc carries reviews (train items except team-dev golds)
qtext = lambda r, o=range(5): 'query: ' + '\n'.join(rv_(r['reviews'][k]) for k in o)

ps = np.load(find('pseudo_v2.npz')); prow, pitem = ps['rows'], ps['item']; isT = kn[pitem] & ~teamitem[pitem]
rng0 = np.random.default_rng(7); tix = np.where(isT)[0]; hold = rng0.choice(tix, 500, replace=False); fitT = np.setdiff1d(tix, hold)
fitN = np.where(~kn[pitem])[0]
if SMOKE: tr_idx, team, dpool, dg, hold, fitT, fitN = tr_idx[:24], team[:16], dpool[:16, :30], dg[:16], hold[:16], fitT[:16], fitN[:16]
print(f'train N {len(tr_idx)} | pseudo T fit {len(fitT)} hold {len(hold)} | pseudo N {len(fitN)} | team {len(team)}', flush=True)

tok = AutoTokenizer.from_pretrained(MN); model = AutoModel.from_pretrained(MN)
INIT = os.environ.get('INIT', 'e5l1p_model.pt'); SKIP = int(os.environ.get('SKIP', '0'))  # resume: INIT = a saved uni*_model.pt, SKIP = steps already trained
_sd = torch.load(find(INIT), map_location='cpu'); print('load', INIT, model.load_state_dict({k: v.float() for k, v in _sd.items()}), flush=True); del _sd
model = model.to(cu)
if not SMOKE: model.gradient_checkpointing_enable()
ASYM = os.environ.get('ASYM') == '1'  # asymmetric dual encoder: separate query tower (model) and doc tower (dmodel), both init e5l1p
import copy; dmodel = copy.deepcopy(model) if ASYM else model


def embed(texts, L, m=None):
    m = m or model
    b = tok(texts, padding='longest', truncation=True, max_length=L, return_tensors='pt').to(cu)
    with torch.autocast(cu, dtype=torch.float16 if cu == 'cuda' else torch.bfloat16):
        h = m(**b).last_hidden_state
    m = b['attention_mask'].unsqueeze(-1).float()
    return F.normalize((h.float() * m).sum(1) / m.sum(1), dim=-1)


@torch.no_grad()
def encode(texts, L, bs=96, m=None):
    m = m or model
    m.eval(); order = np.argsort([-len(t) for t in texts]); out = torch.zeros((len(texts), model.config.hidden_size), dtype=torch.float16, device=cu)
    for s in range(0, len(texts), bs):
        i = order[s:s + bs]; out[torch.from_numpy(i).to(cu)] = embed([texts[j] for j in i], L, m).half()
    return out


def doc_emb(ids):  # embeddings for item ids (reviewed where REV), returned as a 50000-row table (only ids filled)
    DE = torch.zeros((50000, model.config.hidden_size), dtype=torch.float16, device=cu); ids = np.unique(ids[ids >= 0])
    DE[torch.from_numpy(ids).to(cu)] = encode([doc(j, REV[j]) for j in ids], LD, m=dmodel); return DE


@torch.no_grad()
def pool_scores(Q, pool, DE):
    out = np.full(pool.shape, np.nan, np.float32)
    for s in range(0, len(Q), 256):
        p = torch.from_numpy(pool[s:s + 256]).to(cu).long()
        sc = torch.einsum('bd,bnd->bn', Q[s:s + 256].float(), DE[p.clamp(min=0)].float())
        out[s:s + 256] = sc.masked_fill(p < 0, float('nan')).cpu().numpy()
    return out


def h10(S_, pool, g, mask=None):
    s_ = np.nan_to_num(S_, nan=-1e9)
    if mask is not None: s_ = np.where(mask, s_, -1e9)
    top = np.take_along_axis(pool, np.argsort(-s_, 1)[:, :10], 1); return int((top == g[:, None]).any(1).sum()), top


log = {'norev': NOREV, 'init': INIT, 'skip': SKIP, 'asym': ASYM, 'dates': DATES, 'leafb': os.environ.get('LEAFB') == '1', 'tup': TUP, 'model': MN, 'ld': LD, 'rch': RCH, 'bs': BS, 'lr': LR, 'tau': TAU, 'seed': SEED}
dump = lambda: json.dump(log, open(O + 'metrics.json', 'w'), indent=1)
yD = dpool == dg[:, None]; mU = (dpool >= 0) & ~(kn[np.maximum(dpool, 0)] & ~yD)
hp = tpool[prow[hold]] if not SMOKE else tpool[prow[hold]][:, :30]


def evaluate(tag, export=False):
    t = time.time(); need = np.arange(50000) if export else np.concatenate([dpool.ravel(), hp.ravel()])
    DE = doc_emb(need); Qd = encode([qtext(train[i]) for i in team], LQ); sd = pool_scores(Qd, dpool, DE)
    fh, top = h10(sd, dpool, dg); uh, _ = h10(sd, dpool, dg, mU); tsh = float(kn[np.maximum(top, 0)].mean())
    Qh = encode([qtext(test[r]) for r in prow[hold]], LQ); sh = pool_scores(Qh, hp, DE); th, _ = h10(sh, hp, pitem[hold])
    log[tag] = {'dev_full': fh, 'dev_unseen': uh, 'dev_top10_train_share': round(tsh, 4), 'T_hold': th, 'n_dev': len(team), 'n_hold': len(hold), 's': round(time.time() - t)}
    print('#####', tag, log[tag], flush=True); dump()
    if export:  # FULL-CATALOG search (no 600 pool): top-100 over all 50k items for dev and test
        def gtop(Q, K=100):
            I, V = [], []
            with torch.no_grad():
                for s0 in range(0, len(Q), 512):
                    v_, i_ = (Q[s0:s0 + 512].float() @ DE.float().T).topk(K, 1); I.append(i_.cpu().numpy()); V.append(v_.cpu().numpy())
            return np.concatenate(I).astype(np.int32), np.concatenate(V).astype(np.float16)
        gid, gv = gtop(Qd); inpool = (dpool == dg[:, None]).any(1); g10 = (gid[:, :10] == dg[:, None]).any(1); g100 = (gid == dg[:, None]).any(1)
        log[tag]['global_dev_top10'] = int(g10.sum()); log[tag]['global_dev_top100'] = int(g100.sum()); log[tag]['gold_outside_pool'] = int((~inpool).sum()); log[tag]['outside_pool_found_top100'] = int((~inpool & g100).sum())
        print('##### global search', {k: log[tag][k] for k in ('global_dev_top10', 'global_dev_top100', 'gold_outside_pool', 'outside_pool_found_top100')}, flush=True); dump()
        Qt_ = encode([qtext(r) for r in test], LQ); tid, tv = gtop(Qt_); np.savez(O + f'global_top100_{TAG}.npz', dev_id=gid, dev_v=gv, test_id=tid, test_v=tv, team=team)
        St = pool_scores(Qt_, tpool, DE)
        rot = lambda recs: sum(encode([qtext(r, [(k + s) % 5 for k in range(5)]) for r in recs], LQ).float() for s in range(5))  # 5-rotation TTA
        Qd5 = F.normalize(rot([train[i] for i in team]), dim=-1); Qt5 = F.normalize(rot(test), dim=-1); sd5 = pool_scores(Qd5, dpool, DE)
        log[tag]['r5_dev_full'] = h10(sd5, dpool, dg)[0]; log[tag]['r5_dev_unseen'] = h10(sd5, dpool, dg, mU)[0]; print('##### r5', log[tag]['r5_dev_full'], log[tag]['r5_dev_unseen'], flush=True); dump()
        np.savez(O + f'q8{TAG}r5_team_dev_pool_scores.npz', pool_scores=sd5.astype(np.float16), rows=team); np.savez(O + f'q8{TAG}r5_test_pool_scores.npz', pool_scores=pool_scores(Qt5, tpool, DE).astype(np.float16))
        np.savez(O + f'q8{TAG}_team_dev_pool_scores.npz', pool_scores=sd.astype(np.float16), rows=team); np.savez(O + f'q8{TAG}_test_pool_scores.npz', pool_scores=St.astype(np.float16))
    del DE; torch.cuda.empty_cache() if cu == 'cuda' else None


if not SKIP and os.environ.get('NOSTEP0') != '1': evaluate('step0_e5l1p')
# ---------- training examples: (query record, gold item, gold reviewed?, negative candidate list) ----------
ct = np.nan_to_num(np.load(find('q8col_test_pool_scores.npz'))['pool_scores'].astype(np.float32), nan=-1e9)
tneg = lambda r, it: [int(x) for x in tpool[r][np.argsort(-ct[r])[:40]] if x >= 0 and x != it][:30]
EX = [(train[i], gold[i], False, [int(x) for x in top30[i] if x != gold[i]]) for i in tr_idx]
EX += [(test[prow[k]], pitem[k], False, tneg(prow[k], pitem[k])) for k in fitN]
EX += [(test[prow[k]], pitem[k], not NOREV, tneg(prow[k], pitem[k])) for k in fitT] * (1 if NOREV else TUP)
print('examples', len(EX), flush=True)
rng = np.random.default_rng(SEED + 1); LEAFB = os.environ.get('LEAFB') == '1'
if LEAFB:  # leaf-puzzle batches: BS examples whose gold shares a leaf (train items carry category_path); unknown-leaf examples fill mixed batches
    leaf = {int(r['item_id'][1:]): r['category_path'] for r in train}; grp = {}
    for i in rng.permutation(len(EX)): grp.setdefault(leaf.get(int(EX[i][1]), None), []).append(i)
    rest = grp.pop(None, []); bl = []
    for g in grp.values(): bl += [g[k:k + BS] for k in range(0, len(g), BS)]
    rest += [i for b_ in bl if len(b_) < BS for i in b_]; bl = [b_ for b_ in bl if len(b_) == BS] + [rest[k:k + BS] for k in range(0, len(rest) - BS + 1, BS)]
    bl = [bl[k] for k in rng.permutation(len(bl))]; order = np.concatenate(bl); print('leaf batches', len(bl), flush=True)
else: order = rng.permutation(len(EX))
steps = len(order) // BS
if MAXSTEPS: steps = min(steps, MAXSTEPS)
if SMOKE: steps, BS = 3, 2
params = list(model.parameters()) + (list(dmodel.parameters()) if ASYM else []); opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.01)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + SKIP + 1) / 100) * max(0.0, 1 - (s + SKIP) / steps))
scaler = torch.amp.GradScaler(enabled=cu == 'cuda'); model.train(); dmodel.train(); t0 = time.time(); run = 0.0
print('resume from step', SKIP, 'of', steps, flush=True) if SKIP else None
for s in range(SKIP, steps):
    b = order[s * BS:(s + 1) * BS]; dl = []; di = []
    for i in b:
        q, g, rv, cand = EX[i]; trn = [x for x in cand if REV[x]]; oth = [x for x in cand if not REV[x]]
        ns = list(rng.permutation(trn)[:3]); ns += [x for x in rng.permutation(oth) if x not in ns][:NNEG - len(ns)]
        ns += [x for x in rng.permutation(cand) if x not in ns][:NNEG - len(ns)]
        while len(ns) < NNEG: ns.append(int(rng.integers(50000)))
        dl += [doc(g, rv)] + [doc(x, REV[x]) for x in ns]; di += [int(g)] + [int(x) for x in ns]
    q = embed([qtext(EX[i][0], rng.permutation(5) if rng.random() < .5 else range(5)) for i in b], LQ); d = embed(dl, LD, dmodel)
    lg = q @ d.T / TAU; tgt = torch.arange(len(b), device=cu) * (1 + NNEG); di_ = torch.tensor(di, device=cu); gi = di_[tgt]
    dup = (di_[None, :] == gi[:, None]); dup[torch.arange(len(b), device=cu), tgt] = False  # same item as the gold elsewhere in the batch -> not a negative
    loss = F.cross_entropy(lg.masked_fill(dup, -1e4), tgt)
    opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(params, 1.0); scaler.step(opt); scaler.update(); sched.step()
    run = 0.98 * run + 0.02 * loss.item() if s else loss.item()
    if time.time() - t00 > TLIM: print(f'TLIM hit at step {s}/{steps} -> stop training, export', flush=True); log['tlim_stop'] = s; break
    if s and s % 400 == 0 and not SMOKE: torch.save({k: v.half() for k, v in model.state_dict().items()}, O + 'ckpt.pt'); open(O + 'ckpt_step.txt', 'w').write(str(s + 1))  # resume: INIT=ckpt.pt SKIP=<that step>
    if s % 200 == 0 or s == steps - 1: print(f'step {s}/{steps} loss {run:.4f} {time.time() - t0:.0f}s', (f'mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G' if cu == 'cuda' else ''), flush=True)
log['train_steps'], log['train_seconds'] = steps, round(time.time() - t0)
opt.zero_grad(set_to_none=True); del opt, scaler, sched
if not SMOKE: torch.save({k: v.half() for k, v in model.state_dict().items()}, O + f'{TAG}_model.pt')
if not SMOKE and ASYM: torch.save({k: v.half() for k, v in dmodel.state_dict().items()}, O + f'{TAG}_dmodel.pt')
evaluate('final', export=not SMOKE)
open(O + 'DONE', 'w').write('1'); print('done', round(time.time() - t00), 's', flush=True)
