# Colab port for the contriever dual expert ctr1p (2026-12-15). TTA round 3 (2026-12-14): doc-side chunks + query-side reversed view for the e5-base v1 dual (e5b1) and MPNet dual (mpd1) experts.
# Docs longer than 256 tokens are cut; each item gets up to KMAX chunks (chunk 0 = the usual doc, chunks 1.. = prefix + title + [SEP] +
# next window, as in the e5l1p export_chunks). Item score = s0 + A*(max over chunks - s0). Query views: forward, and reversed review
# order for queries over 512 tokens. Outputs q8{tag}{combo}_*_pool_scores.npz; dev unseen-only hits printed for each combo.
import random as _rnd, numpy as _np, torch as _torch  # course rule: fixed seeds for Python, NumPy and PyTorch
_rnd.seed(42); _np.random.seed(42); _torch.manual_seed(42); _torch.cuda.manual_seed_all(42)
import glob, json, os, re, time
import numpy as np, torch, torch.nn.functional as F
import transformers
from transformers import AutoModel, AutoTokenizer
O = '/vol/rblout/'; os.makedirs(O, exist_ok=True); cu = 'cuda'; t00 = time.time(); LQ, LD, KMAX, TT = 512, 256, 8, 48
print(transformers.__version__, torch.__version__, torch.cuda.get_device_name(0), flush=True)
find = lambda f: '/vol/rbl' + f if f.startswith('out/') else (glob.glob(f'/vol/c2in/{f}') + glob.glob(f'/vol/data/{f}'))[0]
J = lambda f: json.load(open(find(f), encoding='utf-8'))
train, test, cat = J('train_gold.json'), J('test_queries.json'), J('catalog.json')
clean = lambda s: re.sub(r'<[^>]+>|\[\[VIDEOID:[^\]]*\]\]', ' ', s or '')
assert all(int(x['item_id'][1:]) == i for i, x in enumerate(cat))
gold = np.array([int(r['item_id'][1:]) for r in train]); tpos = np.full(50000, -1); tpos[gold] = np.arange(len(train))
dd = np.load(find('dev_dump.npz')); dpool, team = dd['pool'], tpos[dd['gold']]; assert (team >= 0).all()
tpool = np.load(find('parent_deep.npz'))['pool']; dg = gold[team]; TR = [train[i] for i in team]
kn = np.zeros(50000, bool); kn[gold] = True; y = dpool == dg[:, None]; mU = (dpool >= 0) & ~(kn[np.maximum(dpool, 0)] & ~y)
def hits(S_, m):
    s_ = np.where(m, np.nan_to_num(S_, nan=-1e9), -1e9); return int(np.take_along_axis(y, np.argsort(-s_, 1)[:, :10], 1).any(1).sum())
REV = [4, 3, 2, 1, 0]

for TAG, MN, WF, QP, DP in (('rbl1p', 'sentence-transformers/all-roberta-large-v1', 'out/rbl_model.pt', '', ''),):  # 2026-12-15: raw mpnet-base dual (Amazon-free) replaces all-mpnet
    t0 = time.time(); tok = AutoTokenizer.from_pretrained(MN); model = AutoModel.from_pretrained(MN)
    sd = torch.load(find(WF), map_location='cpu'); print(TAG, 'load', model.load_state_dict({k: v.float() for k, v in sd.items()}), flush=True); model = model.to(cu).eval(); del sd
    H = model.config.hidden_size; txt = lambda r, order: QP + '\n'.join(clean(r['reviews'][k]['text']) for k in order)

    @torch.no_grad()
    def emb_ids(seqs, bs=128):  # list of token-id lists (already wrapped) -> unit mean-pooled embeddings, fp16
        out = torch.zeros((len(seqs), H), dtype=torch.float16, device=cu); od = np.argsort([-len(x) for x in seqs])
        for s in range(0, len(seqs), bs):
            i = od[s:s + bs]; m = max(len(seqs[j]) for j in i); x = np.full((len(i), m), tok.pad_token_id, np.int64); am = np.zeros((len(i), m), np.int64)
            for r, j in enumerate(i): x[r, :len(seqs[j])] = seqs[j]; am[r, :len(seqs[j])] = 1
            x, am = torch.from_numpy(x).to(cu), torch.from_numpy(am).to(cu)
            with torch.autocast('cuda', dtype=torch.float16): h = model(input_ids=x, attention_mask=am).last_hidden_state
            mf = am.unsqueeze(-1).float(); out[torch.from_numpy(i).to(cu)] = F.normalize((h.float() * mf).sum(1) / mf.sum(1), dim=-1).half()
        return out
    qemb = lambda texts: emb_ids(tok(texts, truncation=True, max_length=LQ).input_ids)

    # ---- doc chunks ----
    docs = [DP + '\n'.join(p for p in [x['title'] or '', f"Store: {x['store']}" if x['store'] else '', clean(x['features']), clean(x['description'])] if p.strip()) for x in cat]
    wrap = lambda ids: [tok.cls_token_id] + list(ids) + [tok.sep_token_id]; B0 = LD - 2
    full = tok(docs, add_special_tokens=False).input_ids; pre = tok([DP + (x['title'] or '') for x in cat], add_special_tokens=False).input_ids
    seqs, owner = [], []
    for i, ids in enumerate(full):
        seqs.append(wrap(ids[:B0])); owner.append(i); tt = pre[i][:TT]; w = B0 - len(tt) - 1; p, k = B0, 1
        while p < len(ids) and k < KMAX: seqs.append(wrap(tt + [tok.sep_token_id] + ids[p:p + w])); owner.append(i); p += w; k += 1
    owner = np.array(owner); first = np.searchsorted(owner, np.arange(50000)); slot = np.arange(len(owner)) - first[owner]
    CE = emb_ids(seqs); Dc = torch.zeros((50000, KMAX, H), dtype=torch.float16, device=cu); Mc = torch.zeros((50000, KMAX), dtype=torch.bool, device=cu)
    oi, si = torch.from_numpy(owner).to(cu), torch.from_numpy(slot).to(cu); Dc[oi, si] = CE; Mc[oi, si] = True; del CE
    print(TAG, f'chunks {len(seqs)} (items with >1 chunk {(np.bincount(owner) > 1).mean():.3f}) {time.time() - t0:.0f}s', flush=True)

    @torch.no_grad()
    def sc(Q, pool):  # -> s0 (chunk 0 = usual doc), sm (max over chunks), float32 with nan pads
        s0, sm = np.full(pool.shape, np.nan, np.float32), np.full(pool.shape, np.nan, np.float32)
        for s in range(0, len(Q), 32):
            p_ = torch.from_numpy(pool[s:s + 32]).to(cu).long(); pc = p_.clamp(min=0)
            z = torch.einsum('bd,bnkd->bnk', Q[s:s + 32].float(), Dc[pc].float()).masked_fill(~Mc[pc], -1e4)
            s0[s:s + 32] = z[..., 0].masked_fill(p_ < 0, float('nan')).cpu().numpy(); sm[s:s + 32] = z.max(-1).values.masked_fill(p_ < 0, float('nan')).cpu().numpy()
        return s0, sm

    def views(R, pool):
        n = np.array([len(x) for x in tok([txt(r, range(5)) for r in R], add_special_tokens=True).input_ids]); lg = np.where(n > LQ - 2)[0]
        f0, fm = sc(qemb([txt(r, range(5)) for r in R]), pool); r0, rm = f0.copy(), fm.copy()
        if len(lg): a, b = sc(qemb([txt(R[i], REV) for i in lg]), pool[lg]); r0[lg], rm[lg] = a, b
        return lg, f0, fm, r0, rm
    def combos(f0, fm, r0, rm):
        cmb = lambda A: ((f0 + A * (fm - f0)) + (r0 + A * (rm - r0))) / 2
        return {'fwd': f0, 'fr': (f0 + r0) / 2, 'cm': f0 + .5 * (fm - f0), 'frc25': cmb(.25), 'frcm': cmb(.5), 'frc75': cmb(.75), 'frcx': cmb(1.0)}
    t = time.time(); lg, *V = views(TR, dpool)
    fd = np.load(find(f'out/{TAG}/q8{TAG}_team_dev_pool_scores.npz')); assert np.array_equal(fd['rows'], team)
    err = np.nanmax(np.abs(V[0] - fd['pool_scores'].astype(np.float32))); print(TAG, 'dev long', len(lg), 'forward reproduction max abs err', float(err), f'{time.time() - t:.0f}s', flush=True); assert err < 0.02
    CD = combos(*V)
    for nm, d_ in CD.items(): print(f'{TAG} {nm:6s} full-pool hits {hits(d_, dpool >= 0)} | unseen-only {hits(d_, mU)}', flush=True)
    t = time.time(); lgt, *W = views(test, tpool); CT = combos(*W); print(TAG, 'test long', len(lgt), f'{time.time() - t:.0f}s', flush=True)
    for nm in ('frc25', 'frcm', 'frc75', 'frcx'):
        os.makedirs(O + TAG + nm, exist_ok=True)
        np.savez(O + f'{TAG}{nm}/q8{TAG}{nm}_team_dev_pool_scores.npz', pool_scores=CD[nm].astype(np.float16), rows=team)
        np.savez(O + f'{TAG}{nm}/q8{TAG}{nm}_test_pool_scores.npz', pool_scores=CT[nm].astype(np.float16))
    del model, Dc, Mc; torch.cuda.empty_cache()
print('done', round(time.time() - t00), 's', flush=True)
