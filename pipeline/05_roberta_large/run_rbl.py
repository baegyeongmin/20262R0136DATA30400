# MPNet dual expert (2026-12-13): this file = the e5-base v1 dual kernel below with the model swapped to sentence-transformers/all-mpnet-base-v2
# 2026-12-17: all-roberta-large-v1 (roberta-large base, 355M; data_config.json = 123 public sets, NO amazon). Zero-shot unseen 1124 vs e5-large 1140; zs z-sum with e5 +105. 1 epoch (Colab T4 time), LR 2e-5.
# (no query:/passage: prefixes; mean pooling + L2 as in its model card). Tags mpd1ep1 / mpd1.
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

MN, LQ, LD, NNEG, BS, LR, EPOCHS, TAU = 'sentence-transformers/all-roberta-large-v1', 512, 256, 7, 8, 2e-5, 1, 0.02  # 2026-12-15: raw MPNet MLM checkpoint (pretraining data = Wikipedia, BooksCorpus, OpenWebText, CC-News, Stories; arXiv 2004.09297), replacing all-mpnet-base-v2 whose data_config.json has amazon-qa  # 2026-12-13: MPNet dual FT (training data listed in its model card), same recipe as e5-base v1 dual
O = '/vol/rblout/'; os.makedirs(O, exist_ok=True); cu = 'cuda'; t00 = time.time()
torch.manual_seed(42); np.random.seed(42)
print(transformers.__version__, torch.__version__, torch.cuda.get_device_name(0), flush=True)
find = lambda f: '/vol/rbl' + f if f.startswith('out/') else (glob.glob(f'/vol/c2in/{f}') + glob.glob(f'/vol/data/{f}'))[0]
J = lambda f: json.load(open(find(f), encoding='utf-8'))
train, test, cat = J('train_gold.json'), J('test_queries.json'), J('catalog.json')
clean = lambda s: re.sub(r'<[^>]+>|\[\[VIDEOID:[^\]]*\]\]', ' ', s or '')
assert all(int(x['item_id'][1:]) == i for i, x in enumerate(cat))
docs = ['' + '\n'.join(p for p in [x['title'] or '', f"Store: {x['store']}" if x['store'] else '', clean(x['features']), clean(x['description'])] if p.strip()) for x in cat]
qtext = lambda r: '' + '\n'.join(clean(v['text']) for v in r['reviews'])
gold = np.array([int(r['item_id'][1:]) for r in train]); tpos = np.full(50000, -1); tpos[gold] = np.arange(len(train))
dd = np.load(find('dev_dump.npz')); dpool, team = dd['pool'], tpos[dd['gold']]; assert (team >= 0).all()
tr_idx = np.setdiff1d(np.arange(len(train) - 1000), team); top30 = np.load(find('train_top30.npy'))
tpool = np.load(find('parent_deep.npz'))['pool']; dg = gold[team]
print(f'train rows {len(tr_idx)}, team dev {len(team)}, test {len(test)}', flush=True)

tok = AutoTokenizer.from_pretrained(MN); model = AutoModel.from_pretrained(MN).to(cu)  # MPNetModel has no built-in gradient checkpointing (v1 crashed, v2 ran out of memory): wrap each layer by hand
import torch.utils.checkpoint as _cp
for _l in model.encoder.layer: _l.forward = (lambda f: lambda *a, **k: _cp.checkpoint(f, *a, use_reentrant=False, **k) if torch.is_grad_enabled() else f(*a, **k))(_l.forward)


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


log = {'model': MN, 'lq': LQ, 'ld': LD, 'tau': TAU, 'lr': LR, 'bs': BS, 'nneg': NNEG, 'epochs': EPOCHS,
       'zeroshot': 'not measured for MPNet'}


def export(tag):
    t = time.time(); DE = encode(docs, LD); Qd = encode([qtext(train[i]) for i in team], LQ)
    S_dev = pool_scores(Qd, dpool, DE); log[f'{tag}_team_dev_pool_r10'] = r10(S_dev, dpool, dg)
    top = (Qd.float() @ DE.float().T).topk(10, 1).indices.cpu().numpy(); log[f'{tag}_team_dev_full_r10'] = round(float((top == dg[:, None]).any(1).mean()), 4)
    os.makedirs(O + tag, exist_ok=True)
    np.savez(O + f'{tag}/q8{tag}_team_dev_pool_scores.npz', pool_scores=S_dev, rows=team)
    np.savez(O + f'{tag}/q8{tag}_test_pool_scores.npz', pool_scores=pool_scores(encode([qtext(r) for r in test], LQ), tpool, DE))
    json.dump(log, open(O + 'rbl_metrics.json', 'w'), indent=1); print(tag, f'export {time.time() - t:.0f}s', log, flush=True); model.train()


# ---------- fine-tune ----------
ps = np.load(find('pseudo_v1.npz')); prow, pitem = ps['rows'], ps['item']  # 2026-12-13 mpd1p: + 4655 pseudo-labelled TEST queries, same recipe as e5l1p
ct = np.nan_to_num(np.load(find('q8col_test_pool_scores.npz'))['pool_scores'].astype(np.float32), nan=-1e9)
UQ = [train[i] for i in tr_idx] + [test[r] for r in prow]; UG = np.concatenate([gold[tr_idx], pitem])
UN = [[x for x in top30[i] if x != gold[i]] for i in tr_idx] + [[int(x) for x in tpool[r][np.argsort(-ct[r])[:32]] if x >= 0 and x != it][:30] for r, it in zip(prow, pitem)]
assert min(len(x) for x in UN) >= NNEG; log['pseudo_rows'] = int(len(prow)); print('train', len(tr_idx), '+ pseudo test', len(prow), flush=True)
params = list(model.parameters()); rng = np.random.default_rng(0); spe = len(UQ) // BS; steps = spe * EPOCHS
order = np.concatenate([rng.permutation(len(UQ)) for _ in range(EPOCHS)])
opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.01)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100) * max(0.0, 1 - s / steps))
scaler = torch.amp.GradScaler(); model.train(); t0 = time.time(); run = 0.0
for s in range(steps):
    b = order[s * BS:(s + 1) * BS]; dl = []
    for i in b:
        dl += [UG[i]] + list(rng.choice(UN[i], NNEG, replace=False))
    q = embed([qtext(UQ[i]) for i in b], LQ); d = embed([docs[j] for j in dl], LD)
    loss = F.cross_entropy(q @ d.T / TAU, torch.arange(len(b), device=cu) * (1 + NNEG))
    opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(params, 1.0); scaler.step(opt); scaler.update(); sched.step()
    run = 0.98 * run + 0.02 * loss.item() if s else loss.item()
    if s % 200 == 0 or s == steps - 1: print(f'step {s}/{steps} loss {run:.4f} {time.time() - t0:.0f}s mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G', flush=True)
    if s + 1 == spe and EPOCHS > 1: export('rbl1pep1')
log['train_steps'], log['train_seconds'] = steps, round(time.time() - t0)
opt.zero_grad(set_to_none=True); del opt, scaler, sched; torch.cuda.empty_cache()
torch.save({k: v.half() for k, v in model.state_dict().items()}, O + 'rbl_model.pt'); print('model saved', flush=True)
export('rbl1p'); print('done', round(time.time() - t00), 's', flush=True)
