# TTA for col2 (2026-12-14)
import random as _rnd, numpy as _np, torch as _torch  # course rule: fixed seeds for Python, NumPy and PyTorch
_rnd.seed(42); _np.random.seed(42); _torch.manual_seed(42); _torch.cuda.manual_seed_all(42)
import glob, json, os, re, string, time
import numpy as np, torch, torch.nn.functional as F
import transformers
from transformers import AutoConfig, AutoModel, AutoTokenizer
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

MN, LQ, LD, DIM, NNEG, BS, LR, EPOCHS, TAU = 'jinaai/jina-colbert-v1-en', 512, 256, 128, 7, 6, 1e-5, 1.0, 0.02
O = '/vol/ttaout/'; os.makedirs(O, exist_ok=True); cu = 'cuda'; t00 = time.time()
torch.manual_seed(42); np.random.seed(42)
print(transformers.__version__, torch.__version__, torch.cuda.get_device_name(0), flush=True)
find = lambda f: (glob.glob(f'/vol/c2in/{f}') + glob.glob(f'/vol/data/{f}'))[0]
J = lambda f: json.load(open(find(f), encoding='utf-8'))
train, test, cat = J('train_gold.json'), J('test_queries.json'), J('catalog.json')
clean = lambda s: re.sub(r'<[^>]+>|\[\[VIDEOID:[^\]]*\]\]', ' ', s or '')
assert all(int(x['item_id'][1:]) == i for i, x in enumerate(cat))
docs = ['\n'.join(p for p in [x['title'] or '', f"Store: {x['store']}" if x['store'] else '', clean(x['features']), clean(x['description'])] if p.strip()) for x in cat]
qtext = lambda r: '\n'.join(clean(v['text']) for v in r['reviews'])
gold = np.array([int(r['item_id'][1:]) for r in train]); tpos = np.full(50000, -1); tpos[gold] = np.arange(len(train))
dd = np.load(find('dev_dump.npz')); dpool, team = dd['pool'], tpos[dd['gold']]; assert (team >= 0).all()
tr_idx = np.setdiff1d(np.arange(len(train) - 1000), team); top30 = np.load(find('train_top30.npy'))
tpool = np.load(find('parent_deep.npz'))['pool']
print(f'train rows {len(tr_idx)}, team dev {len(team)}, test {len(test)}', flush=True)

# ---------- model: JinaBERT + 128-d projection ----------
tok = AutoTokenizer.from_pretrained(MN)
QM, DM = tok.convert_tokens_to_ids('[unused0]'), tok.convert_tokens_to_ids('[unused1]'); assert tok.unk_token_id not in (QM, DM)
cfg = AutoConfig.from_pretrained(MN, trust_remote_code=True); cfg.max_position_embeddings = 1024; cfg.attn_implementation = 'torch'  # alibi buffer 8192^2 would take 3 GB
bert = AutoModel.from_pretrained(MN, config=cfg, trust_remote_code=True)
sd = load_file(hf_hub_download(MN, 'model.safetensors'))
assert torch.equal(bert.embeddings.word_embeddings.weight, sd['bert.embeddings.word_embeddings.weight'])
assert torch.equal(bert.encoder.layer[11].mlp.wo.weight, sd['bert.encoder.layer.11.mlp.wo.weight']), 'encoder weights not loaded'
lin = torch.nn.Linear(768, DIM, bias=False); lin.weight.data.copy_(sd['linear.weight']); del sd
ck = torch.load('/vol/c2out/col2_model.pt', map_location='cpu'); bert.load_state_dict({k: v.float() for k, v in ck['bert'].items()}); lin.weight.data.copy_(ck['linear'].float()); del ck
bert, lin = bert.to(cu), lin.to(cu); print('attn impl', bert.encoder.layer[0].attention.self.attn_implementation, flush=True)
punct = torch.zeros(len(tok), dtype=torch.bool, device=cu)
for c in string.punctuation: punct[tok.encode(c, add_special_tokens=False)[0]] = True


def batch(texts, marker, L):  # [CLS] marker tokens... [SEP], as in ColBERT
    b = tok(texts, padding='longest', truncation=True, max_length=L - 1, return_tensors='pt')
    ids, am = b['input_ids'], b['attention_mask']; one = torch.ones((len(texts), 1), dtype=ids.dtype)
    return torch.cat([ids[:, :1], one * marker, ids[:, 1:]], 1).to(cu), torch.cat([am[:, :1], one, am[:, 1:]], 1).to(cu)


def embed(ids, am, is_doc):
    with torch.autocast('cuda', dtype=torch.float16):
        h = bert(input_ids=ids, attention_mask=am).last_hidden_state
    m = am.bool() & ~punct[ids] if is_doc else am.bool()
    return F.normalize(lin(h.float()), dim=-1) * m.unsqueeze(-1), m


def maxsim(Q, qm, D):  # Q b x lq x d, D n x ld x d (masked tokens are zero) -> b x n
    return (torch.einsum('bqd,nkd->bnqk', Q, D).amax(-1) * qm[:, None]).sum(-1) / qm.sum(-1, keepdim=True)


@torch.no_grad()
def encode_docs():
    bert.eval(); out = torch.zeros((50000, LD, DIM), dtype=torch.float16, device=cu); order = np.argsort([-len(d) for d in docs])
    for s in range(0, 50000, 64):
        i = order[s:s + 64]; e, _ = embed(*batch([docs[j] for j in i], DM, LD), True); assert torch.isfinite(e).all()
        out[torch.from_numpy(i).to(cu), :e.shape[1]] = e.half()
    return out


@torch.no_grad()
def pool_scores(R, pool, DE):  # R: list of review bundles aligned with pool rows
    bert.eval(); out = np.full(pool.shape, np.nan, np.float16)
    for s in range(0, len(R), 64):
        Q, qm = embed(*batch(R[s:s + 64], QM, LQ), False); Q = Q.half()
        for a in range(0, len(Q), 4):
            p = torch.from_numpy(pool[s + a:s + a + 4]).to(cu).long(); Dd = DE[p.clamp(min=0)]
            sc = (torch.einsum('bqd,bnkd->bnqk', Q[a:a + 4], Dd).amax(-1).float() * qm[a:a + 4, None]).sum(-1) / qm[a:a + 4].sum(-1, keepdim=True)
            out[s + a:s + a + 4] = sc.masked_fill(p < 0, float('nan')).cpu().numpy()
    return out


def r10(S_, pool, g):  # recall@10 inside the candidate pool
    top = np.argsort(-np.nan_to_num(S_.astype(np.float32), nan=-1e9), 1)[:, :10]
    return round(float((np.take_along_axis(pool, top, 1) == g[:, None]).any(1).mean()), 4)



TAG, FWD = 'col2', '/vol/c2out/col2/q8col2_'
qrev = lambda r: '\n'.join(clean(v['text']) for v in r['reviews'][::-1])
def scores(R, pool, DE, idx):
    out = np.full(pool.shape, np.nan, np.float16)
    if len(idx): out[idx] = pool_scores([qrev(R[i]) for i in idx], pool[idx], DE)
    return out
t = time.time(); DE = encode_docs(); print('docs', round(time.time() - t), 's', flush=True)

# ---------- review-order TTA (2026-12-14): reversed review order, only for queries longer than LQ tokens (the rest are not truncated,
# so their reversed view ~ the forward one and they keep the forward score). Output q8{TAG}fr = mean(forward, reversed).
dg = gold[team]; kn = np.zeros(50000, bool); kn[gold] = True
ntok = lambda R: np.array([len(x) for x in tok([qtext(r) for r in R], add_special_tokens=True).input_ids])
TR = [train[i] for i in team]; ld, lt = np.where(ntok(TR) > LQ - 2)[0], np.where(ntok(test) > LQ - 2)[0]
print(f'long queries: dev {len(ld)}/{len(TR)}, test {len(lt)}/{len(test)}', flush=True)
fd = np.load(FWD + 'team_dev_pool_scores.npz'); assert np.array_equal(fd['rows'], team); fd = fd['pool_scores']
y = dpool == dg[:, None]; mU = (dpool >= 0) & ~(kn[np.maximum(dpool, 0)] & ~y)
def hits(S_, m):
    s_ = np.where(m, np.nan_to_num(S_.astype(np.float32), nan=-1e9), -1e9); top = np.argsort(-s_, 1)[:, :10]
    return int(np.take_along_axis(y, top, 1).any(1).sum())
t = time.time(); rd = scores(TR, dpool, DE, ld); print('dev rev', round(time.time() - t), 's', flush=True)
# sanity: forward recomputed on 200 long dev rows must match the stored forward scores (same weights)
chk = ld[:200]; Rf = [qtext(TR[i]) for i in chk]
ff = pool_scores(Rf, dpool[chk], DE) if TAG == 'col2' else pool_scores(encode(Rf, LQ), dpool[chk], DE)
err = np.nanmax(np.abs(ff.astype(np.float32) - fd[chk].astype(np.float32))); print('forward reproduction max abs err', float(err), flush=True); assert err < 0.02
rd = np.where(np.isnan(rd) & (dpool >= 0), fd, rd); frd = ((fd.astype(np.float32) + rd.astype(np.float32)) / 2).astype(np.float16)
for k, S_ in (('fwd', fd), ('rev', rd), ('fr', frd)): print(f'{TAG} {k:3s} full-pool hits {hits(S_, dpool >= 0)} | unseen-only {hits(S_, mU)}', flush=True)
os.makedirs(O + TAG + 'fr', exist_ok=True); np.savez(O + f'{TAG}fr/q8{TAG}fr_team_dev_pool_scores.npz', pool_scores=frd, rows=team)
ft = np.load(FWD + 'test_pool_scores.npz')['pool_scores']
t = time.time(); rt = scores(test, tpool, DE, lt); print('test rev', round(time.time() - t), 's', flush=True)
rt = np.where(np.isnan(rt) & (tpool >= 0), ft, rt)
np.savez(O + f'{TAG}fr/q8{TAG}fr_test_pool_scores.npz', pool_scores=((ft.astype(np.float32) + rt.astype(np.float32)) / 2).astype(np.float16))
open(O + TAG + 'fr/DONE', 'w').write('1'); print('done', round(time.time() - t00), 's', flush=True)
