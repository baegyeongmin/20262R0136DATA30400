# e5l2a (2026-12-16, Colab T4): the e5l2 recipe (continue from e5l1p, 1 epoch, 4 self-mined + 3 old negatives) PLUS training-time
# augmentation, because training only ever saw the first 512 query tokens and the first 256 doc tokens (sample: 32% of train
# queries truncated = 24% of query tokens never trained; 93% of catalog docs truncated = 76% of doc tokens never trained), while
# inference already reads them (rot5 query rotations, doc chunks). Query: with prob PQ the 5 reviews are randomly permuted.
# Doc (gold and every negative): with prob PD (if the doc has later chunks) one random later chunk in the export's chunk format
# ('passage: ' + title + [SEP] + window). Everything else = e5l2. Header of e5l2 follows.
# e5l2 (2026-12-15): e5-large v1 expert round 2 = continue from the e5l1p weights for 1 epoch with SELF-MINED hard negatives
# (ANCE-style): for every training query (train rows minus team dev + 4655 pseudo test rows) the e5l1p model's own top-40
# over all 50k items (gold removed). Each step draws 4 self-mined + 3 old negatives (SPLADE-FT top-30 / ColBERT top-30).
# Motivation: 80% of the fused misses sit at ranks 11-50 among unseen items -> train against the model's own confusers.
# Export = the e5l1pr5cm recipe: fwd, doc chunks (cm = c0 + .5(max - c0)), rot5 on long queries, r5cm = rot5 + (cm - fwd).
# PHASE=export reuses /vol/e5l2out/e5l2_model.pt (skips mining/training).
# Modal copy for intfloat/e5-large v1 + 4655 pseudo-labelled TEST queries (tag e5l1p; pseudo rule = E5-free ColBERT top-1 ==
# SPLADE-FT top-1 == the E5-free 0.86212 file top-1, dev precision 0.844; test negatives = round-1 ColBERT pool top-30 minus the
# pseudo item). Data on the data304-q8 volume. Original header:
# e5-base v1 "dual" expert (2026-12-12): intfloat/e5-base (v1; fine-tuning data documented in arXiv 2212.03533: NLI, MS MARCO,
# NQ) with the shared encoder fully fine-tuned on train reviews -> product (both the query and the product side learn), the
# role the e5-base-v2 dual(+continuation) experts had before the TA ruled e5-*-v2 out. No separate continuation: one longer
# run; pool scores are exported after epoch 1 (e5b1ep1) and at the end (e5b1) so the fusion can use either.
# Train rows = first 19000 minus the team-dev rows (same split as SPLADE-FT / ColBERT), so team-dev scores are out-of-sample.
# Loss: softmax over the batch's docs (gold + 7 SPLADE-FT hard negatives per query, all in-batch), mean pooling, cosine / tau.
import random as _rnd, numpy as _np, torch as _torch  # course rule: fixed seeds for Python, NumPy and PyTorch
_rnd.seed(42); _np.random.seed(42); _torch.manual_seed(42); _torch.cuda.manual_seed_all(42)
import glob, json, os, re, time
import numpy as np, torch, torch.nn.functional as F
import transformers
from transformers import AutoModel, AutoTokenizer

MN, LQ, LD, NNEG, BS, LR, EPOCHS, TAU = 'intfloat/e5-large', 512, 256, 7, 8, 1e-5, 1, 0.02; NSELF, MINEK = 4, 40
O = '/content/e5l2aout/'; PHASE = os.environ.get('PHASE', 'all'); os.makedirs(O, exist_ok=True); cu = 'cuda'; t00 = time.time()
torch.manual_seed(42); np.random.seed(42)
print(transformers.__version__, torch.__version__, torch.cuda.get_device_name(0), flush=True)
find = lambda f: glob.glob(f'/content/{f}')[0]
J = lambda f: json.load(open(find(f), encoding='utf-8'))
train, test, cat = J('train_gold.json'), J('test_queries.json'), J('catalog.json')
clean = lambda s: re.sub(r'<[^>]+>|\[\[VIDEOID:[^\]]*\]\]', ' ', s or '')
assert all(int(x['item_id'][1:]) == i for i, x in enumerate(cat))
docs = ['passage: ' + '\n'.join(p for p in [x['title'] or '', f"Store: {x['store']}" if x['store'] else '', clean(x['features']), clean(x['description'])] if p.strip()) for x in cat]
qtext = lambda r: 'query: ' + '\n'.join(clean(v['text']) for v in r['reviews'])
gold = np.array([int(r['item_id'][1:]) for r in train]); tpos = np.full(50000, -1); tpos[gold] = np.arange(len(train))
dd = np.load(find('pr_in.npz')); dpool, team = dd['dpool'], tpos[dd['gold']]; assert (team >= 0).all() and np.array_equal(team, dd['team'])
tr_idx = np.setdiff1d(np.arange(len(train) - 1000), team); top30 = np.load(find('train_top30.npy'))
tpool = dd['tpool']; dg = gold[team]
print(f'train rows {len(tr_idx)}, team dev {len(team)}, test {len(test)}', flush=True)

tok = AutoTokenizer.from_pretrained(MN); model = AutoModel.from_pretrained(MN)
WF = O + 'e5l2_model.pt' if PHASE == 'export' else '/content/e5l1p_model.pt'
_sd = torch.load(WF, map_location='cpu'); print('load', WF, model.load_state_dict({k: v.float() for k, v in _sd.items()}), flush=True); del _sd
model = model.to(cu); model.gradient_checkpointing_enable()


def embed(texts, L):  # E5: masked mean pooling, L2-normalised
    b = tok(texts, padding='longest', truncation=True, max_length=L, return_tensors='pt').to(cu)
    with torch.autocast('cuda', dtype=torch.float16):
        h = model(**b).last_hidden_state
    m = b['attention_mask'].unsqueeze(-1).float()
    return F.normalize((h.float() * m).sum(1) / m.sum(1), dim=-1)


@torch.no_grad()
def encode(texts, L, bs=128):
    model.eval(); order = np.argsort([-len(t) for t in texts]); out = torch.zeros((len(texts), model.config.hidden_size), dtype=torch.float16, device=cu)
    for s in range(0, len(texts), bs):
        i = order[s:s + bs]; out[torch.from_numpy(i).to(cu)] = embed([texts[j] for j in i], L).half()
    return out


@torch.no_grad()
def pool_scores(Q, pool, DE):
    out = np.full(pool.shape, np.nan, np.float16)
    for s in range(0, len(Q), 256):
        p = torch.from_numpy(pool[s:s + 256]).to(cu).long()
        sc = torch.einsum('bd,bnd->bn', Q[s:s + 256].float(), DE[p.clamp(min=0)].float())
        out[s:s + 256] = sc.masked_fill(p < 0, float('nan')).cpu().numpy()
    return out


def r10(S_, pool, g):  # recall@10 inside the candidate pool
    top = np.argsort(-np.nan_to_num(S_.astype(np.float32), nan=-1e9), 1)[:, :10]
    return round(float((np.take_along_axis(pool, top, 1) == g[:, None]).any(1).mean()), 4)


PQ, PD = 0.5, 0.5
log = {'model': MN, 'init': 'e5l1p', 'aug_pq': PQ, 'aug_pd': PD, 'lq': LQ, 'ld': LD, 'tau': TAU, 'lr': LR, 'bs': BS, 'nneg': NNEG, 'nself': NSELF, 'minek': MINEK, 'epochs': EPOCHS}


kn = np.zeros(50000, bool); kn[gold] = True; y = dpool == dg[:, None]; mU = (dpool >= 0) & ~(kn[np.maximum(dpool, 0)] & ~y)
def hits(S_):  # unseen-only dev hits@10 (other train items masked), same as the fusion kernels
    s_ = np.where(mU, np.nan_to_num(np.asarray(S_, np.float32), nan=-1e9), -1e9); top = np.argsort(-s_, 1)[:, :10]
    return int(np.take_along_axis(y, top, 1).any(1).sum())
def save(nm, d_, t_):
    os.makedirs(O + nm, exist_ok=True); np.savez(O + f'{nm}/q8{nm}_team_dev_pool_scores.npz', pool_scores=d_.astype(np.float16), rows=team)
    np.savez(O + f'{nm}/q8{nm}_test_pool_scores.npz', pool_scores=t_.astype(np.float16))
def dump(): json.dump(log, open(O + 'e5l2a_metrics.json', 'w'), indent=1)

KMAX, TT = 8, 48
def chunk_scores(Qd, Qt):  # e5lpc export_chunks: chunk 0 = first LD tokens, chunks 1.. = 'passage: ' + title + [SEP] + next window
    model.eval(); wrap = lambda ids: [tok.cls_token_id] + list(ids) + [tok.sep_token_id]; B0 = LD - 2
    full = tok(docs, add_special_tokens=False).input_ids; pre = tok(['passage: ' + (x['title'] or '') for x in cat], add_special_tokens=False).input_ids
    seqs, owner = [], []
    for i, ids in enumerate(full):
        seqs.append(wrap(ids[:B0])); owner.append(i); tt = pre[i][:TT]; w = B0 - len(tt) - 1; p, k = B0, 1
        while p < len(ids) and k < KMAX: seqs.append(wrap(tt + [tok.sep_token_id] + ids[p:p + w])); owner.append(i); p += w; k += 1
    owner = np.array(owner); first = np.searchsorted(owner, np.arange(50000)); slot = np.arange(len(owner)) - first[owner]
    CE = torch.zeros((len(seqs), model.config.hidden_size), dtype=torch.float16, device=cu); od = np.argsort([-len(x) for x in seqs])
    with torch.no_grad():
        for s0 in range(0, len(seqs), 128):
            i = od[s0:s0 + 128]; m = max(len(seqs[j]) for j in i); x = np.zeros((len(i), m), np.int64); am = np.zeros((len(i), m), np.int64)
            for r, j in enumerate(i): x[r, :len(seqs[j])] = seqs[j]; am[r, :len(seqs[j])] = 1
            x, am = torch.from_numpy(x).to(cu), torch.from_numpy(am).to(cu)
            with torch.autocast('cuda', dtype=torch.float16): h = model(input_ids=x, attention_mask=am).last_hidden_state
            mf = am.unsqueeze(-1).float(); CE[torch.from_numpy(i).to(cu)] = F.normalize((h.float() * mf).sum(1) / mf.sum(1), dim=-1).half()
    Dc = torch.zeros((50000, KMAX, CE.shape[1]), dtype=torch.float16, device=cu); Mc = torch.zeros((50000, KMAX), dtype=torch.bool, device=cu)
    oi, si = torch.from_numpy(owner).to(cu), torch.from_numpy(slot).to(cu); Dc[oi, si] = CE; Mc[oi, si] = True; del CE
    def sc(Q, pool):
        s0_ = np.full(pool.shape, np.nan, np.float32); sm = s0_.copy()
        with torch.no_grad():
            for s in range(0, len(Q), 32):
                p_ = torch.from_numpy(pool[s:s + 32]).to(cu).long(); pc = p_.clamp(min=0)
                z = torch.einsum('bd,bnkd->bnk', Q[s:s + 32].float(), Dc[pc].float()).masked_fill(~Mc[pc], -1e4)
                s0_[s:s + 32] = z[..., 0].masked_fill(p_ < 0, float('nan')).cpu().numpy(); sm[s:s + 32] = z.max(-1).values.masked_fill(p_ < 0, float('nan')).cpu().numpy()
        return s0_, sm
    (d0, dm), (t0_, tm) = sc(Qd, dpool), sc(Qt, tpool); del Dc, Mc; torch.cuda.empty_cache()
    return d0 + .5 * (dm - d0), t0_ + .5 * (tm - t0_)

txt = lambda r, order: 'query: ' + '\n'.join(clean(r['reviews'][k]['text']) for k in order)
ROTS = [[1, 2, 3, 4, 0], [2, 3, 4, 0, 1], [3, 4, 0, 1, 2], [4, 0, 1, 2, 3]]
def export_all(tag):
    t = time.time(); model.eval(); TR = [train[i] for i in team]
    DE = encode(docs, LD); Qd = encode([qtext(r) for r in TR], LQ); Qt = encode([qtext(r) for r in test], LQ)
    fd = pool_scores(Qd, dpool, DE).astype(np.float32); ft = pool_scores(Qt, tpool, DE).astype(np.float32); save(tag, fd, ft)
    log[tag + '_fwd_unseen'] = hits(fd); print(tag, 'fwd unseen-only hits', log[tag + '_fwd_unseen'], f'{time.time() - t:.0f}s', flush=True); dump()
    ntok = lambda R: np.array([len(x) for x in tok([txt(r, range(5)) for r in R], add_special_tokens=True).input_ids])
    ld, lt = np.where(ntok(TR) > LQ - 2)[0], np.where(ntok(test) > LQ - 2)[0]; print('long queries dev', len(ld), 'test', len(lt), flush=True)
    rd, rt = [fd], [ft]
    for o in ROTS:
        a_, b_ = fd.copy(), ft.copy()
        a_[ld] = pool_scores(encode([txt(TR[i], o) for i in ld], LQ), dpool[ld], DE).astype(np.float32)
        b_[lt] = pool_scores(encode([txt(test[i], o) for i in lt], LQ), tpool[lt], DE).astype(np.float32); rd.append(a_); rt.append(b_)
    r5d, r5t = np.mean(rd, 0), np.mean(rt, 0); del DE; torch.cuda.empty_cache()
    log[tag + '_rot5_unseen'] = hits(r5d); print(tag, 'rot5 unseen-only hits', log[tag + '_rot5_unseen'], f'{time.time() - t:.0f}s', flush=True); dump()
    cmd, cmt = chunk_scores(Qd, Qt); save(tag + 'cm', cmd, cmt)
    r5cd, r5ct = r5d + (cmd - fd), r5t + (cmt - ft); save(tag + 'r5cm', r5cd, r5ct)
    log[tag + '_cm_unseen'], log[tag + '_r5cm_unseen'] = hits(cmd), hits(r5cd); log[tag + '_export_s'] = round(time.time() - t); dump()
    print(tag, 'cm unseen-only hits', log[tag + '_cm_unseen'], '| r5cm', log[tag + '_r5cm_unseen'], '(e5l1p reference: fwd 1613, r5cm 1656)', f'{time.time() - t:.0f}s', flush=True)


# ---------- e5l2a augmentation helpers (token-level doc views in the export's chunk format) ----------
_full = tok(docs, add_special_tokens=False).input_ids; _pre = tok(['passage: ' + (x['title'] or '') for x in cat], add_special_tokens=False).input_ids
_B0, _TT = LD - 2, 48; _wrap = lambda ids: [tok.cls_token_id] + list(ids) + [tok.sep_token_id]
def dview(j, rng):
    ids = _full[j]
    if len(ids) <= _B0 or rng.random() >= PD: return _wrap(ids[:_B0])
    tt = _pre[j][:_TT]; w = _B0 - len(tt) - 1; starts = list(range(_B0, len(ids), w))[:7]; p = starts[rng.integers(len(starts))]
    return _wrap(tt + [tok.sep_token_id] + ids[p:p + w])
def embed_ids(seqs):
    m = max(len(x) for x in seqs); x = np.zeros((len(seqs), m), np.int64); am = np.zeros((len(seqs), m), np.int64)
    for r, q_ in enumerate(seqs): x[r, :len(q_)] = q_; am[r, :len(q_)] = 1
    x, am = torch.from_numpy(x).to(cu), torch.from_numpy(am).to(cu)
    with torch.autocast('cuda', dtype=torch.float16):
        h = model(input_ids=x, attention_mask=am).last_hidden_state
    mf = am.unsqueeze(-1).float(); return F.normalize((h.float() * mf).sum(1) / mf.sum(1), dim=-1)
print('doc views: docs with later chunks', int(sum(len(i) > _B0 for i in _full)), flush=True)

if PHASE != 'export':
    # ---------- self-mined hard negatives with the e5l1p weights ----------
    ps = np.load(find('pseudo_v1.npz')); prow, pitem = ps['rows'], ps['item']
    ct = np.nan_to_num(np.load(find('q8col_test_pool_scores.npz'))['pool_scores'].astype(np.float32), nan=-1e9)
    UQ = [train[i] for i in tr_idx] + [test[r] for r in prow]; UG = np.concatenate([gold[tr_idx], pitem])
    UO = [[x for x in top30[i] if x != gold[i]] for i in tr_idx] + [[int(x) for x in tpool[r][np.argsort(-ct[r])[:32]] if x >= 0 and x != it][:30] for r, it in zip(prow, pitem)]
    t = time.time(); DE0 = encode(docs, LD); QU = encode([qtext(r) for r in UQ], LQ)
    Qd0 = encode([qtext(train[i]) for i in team], LQ); log['e5l1p_fwd_unseen_check'] = hits(pool_scores(Qd0, dpool, DE0)); print('e5l1p fwd unseen-only check', log['e5l1p_fwd_unseen_check'], '(expect ~1613)', f'{time.time() - t:.0f}s', flush=True)
    US, rk1 = [], []
    with torch.no_grad():
        for s in range(0, len(QU), 1024):
            sc_ = QU[s:s + 1024].float() @ DE0.float().T; g_ = torch.from_numpy(UG[s:s + 1024]).to(cu).long()
            rk1 += (sc_ > sc_.gather(1, g_[:, None])).sum(1).cpu().tolist()
            sc_.scatter_(1, g_[:, None], -1e9); US += sc_.topk(MINEK, 1).indices.cpu().numpy().tolist()
    rk1 = np.array(rk1); log['mine_gold_rank_quantiles'] = np.quantile(rk1, [.5, .9, .99]).tolist(); log['mine_train_r10'] = round(float((rk1 < 10).mean()), 4)
    log['mine_overlap_old'] = round(float(np.mean([len(set(a) & set(b)) / len(b) for a, b in zip(US, UO)])), 3)
    print('mined', len(US), 'rows', f'{time.time() - t:.0f}s', {k: log[k] for k in ('mine_gold_rank_quantiles', 'mine_train_r10', 'mine_overlap_old')}, flush=True)
    del DE0, QU, Qd0; torch.cuda.empty_cache(); dump()
    # ---------- continue training 1 epoch ----------
    params = list(model.parameters()); rng = np.random.default_rng(1); spe = len(UQ) // BS; steps = spe * EPOCHS
    order = np.concatenate([rng.permutation(len(UQ)) for _ in range(EPOCHS)])
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100) * max(0.0, 1 - s / steps))
    scaler = torch.amp.GradScaler(); model.train(); t0 = time.time(); run = 0.0
    for s in range(steps):
        b = order[s * BS:(s + 1) * BS]; dl = []
        for i in b:
            ns = list(rng.choice(US[i], NSELF, replace=False)); no = [x for x in rng.permutation(UO[i]) if x not in ns][:NNEG - NSELF]
            dl += [UG[i]] + ns + no
        q = embed([txt(UQ[i], rng.permutation(5) if rng.random() < PQ else range(5)) for i in b], LQ); d = embed_ids([dview(j, rng) for j in dl])
        loss = F.cross_entropy(q @ d.T / TAU, torch.arange(len(b), device=cu) * (1 + NNEG))
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0); scaler.step(opt); scaler.update(); sched.step()
        run = 0.98 * run + 0.02 * loss.item() if s else loss.item()
        if s % 200 == 0 or s == steps - 1: print(f'step {s}/{steps} loss {run:.4f} {time.time() - t0:.0f}s mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G', flush=True)
    log['train_steps'], log['train_seconds'] = steps, round(time.time() - t0)
    opt.zero_grad(set_to_none=True); del opt, scaler, sched; torch.cuda.empty_cache()
    torch.save({k: v.half() for k, v in model.state_dict().items()}, O + 'e5l2_model.pt'); dump(); print('model saved', flush=True)
export_all('e5l2a'); open(O + 'DONE', 'w').write('1'); print('done', round(time.time() - t00), 's', flush=True)
