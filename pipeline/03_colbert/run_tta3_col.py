# TTA round 3 for col2 (2026-12-14): docs at 512 tokens
# TTA round 2 for col2 (2026-12-14)
# TTA for col2 (2026-12-14)
import random as _rnd, numpy as _np, torch as _torch  # course rule: fixed seeds for Python, NumPy and PyTorch
_rnd.seed(42); _np.random.seed(42); _torch.manual_seed(42); _torch.cuda.manual_seed_all(42)
import glob, json, os, re, string, time
import numpy as np, torch, torch.nn.functional as F
import transformers
from transformers import AutoConfig, AutoModel, AutoTokenizer
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

MN, LQ, LD, DIM, NNEG, BS, LR, EPOCHS, TAU = 'jinaai/jina-colbert-v1-en', 512, 512, 128, 7, 6, 1e-5, 1.0, 0.02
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
cfg = AutoConfig.from_pretrained(MN, trust_remote_code=True); cfg.max_position_embeddings = 2048; cfg.attn_implementation = 'torch'  # alibi buffer 8192^2 would take 3 GB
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
    for s in range(0, len(R), QB):
        Q, qm = embed(*batch(R[s:s + QB], QM, QL), False); Q = Q.half()
        for a in range(0, len(Q), 4):
            p = torch.from_numpy(pool[s + a:s + a + 4]).to(cu).long(); Dd = DE[p.clamp(min=0)]
            sc = (torch.einsum('bqd,bnkd->bnqk', Q[a:a + 4], Dd).amax(-1).float() * qm[a:a + 4, None]).sum(-1) / qm[a:a + 4].sum(-1, keepdim=True)
            out[s + a:s + a + 4] = sc.masked_fill(p < 0, float('nan')).cpu().numpy()
    return out


def r10(S_, pool, g):  # recall@10 inside the candidate pool
    top = np.argsort(-np.nan_to_num(S_.astype(np.float32), nan=-1e9), 1)[:, :10]
    return round(float((np.take_along_axis(pool, top, 1) == g[:, None]).any(1).mean()), 4)



TAG, PFX = 'col2', ''
QB, QL = 64, LQ
t = time.time(); DE = encode_docs(); print('docs (LD 512)', round(time.time() - t), 's', flush=True)
# ---------- TTA round 3 (2026-12-14): ColBERT reads the docs up to 512 tokens (was 256); query views forward + reversed (long queries).
dg = gold[team]; kn = np.zeros(50000, bool); kn[gold] = True; REV = [4, 3, 2, 1, 0]
txt = lambda r, order: PFX + '\n'.join(clean(r['reviews'][k]['text']) for k in order)
ntok = lambda R: np.array([len(x) for x in tok([txt(r, range(5)) for r in R], add_special_tokens=True).input_ids])
TR = [train[i] for i in team]; ld, lt = np.where(ntok(TR) > LQ - 2)[0], np.where(ntok(test) > LQ - 2)[0]
def fr(R, pool, lg):
    f = pool_scores([txt(r, range(5)) for r in R], pool, DE).astype(np.float32); r_ = f.copy()
    r_[lg] = pool_scores([txt(R[i], REV) for i in lg], pool[lg], DE).astype(np.float32); return f, (f + r_) / 2
y = dpool == dg[:, None]; mU = (dpool >= 0) & ~(kn[np.maximum(dpool, 0)] & ~y)
def hits(S_, m):
    s_ = np.where(m, np.nan_to_num(S_, nan=-1e9), -1e9); return int(np.take_along_axis(y, np.argsort(-s_, 1)[:, :10], 1).any(1).sum())
t = time.time(); f5, fr5 = fr(TR, dpool, ld); print('dev', round(time.time() - t), 's', flush=True)
f2 = np.load('/vol/c2out/col2/q8col2_team_dev_pool_scores.npz')['pool_scores'].astype(np.float32); fr2 = np.load('/vol/ttaout/col2fr/q8col2fr_team_dev_pool_scores.npz')['pool_scores'].astype(np.float32)
C = {'fwd256': f2, 'fr256': fr2, 'fwd512': f5, 'fr512': fr5, 'frmix': (fr2 + fr5) / 2}
for nm, d_ in C.items(): print(f'{TAG} {nm:7s} full-pool hits {hits(d_, dpool >= 0)} | unseen-only {hits(d_, mU)}', flush=True)
t = time.time(); _, tr5 = fr(test, tpool, lt); print('test', round(time.time() - t), 's', flush=True)
tr2 = np.load('/vol/ttaout/col2fr/q8col2fr_test_pool_scores.npz')['pool_scores'].astype(np.float32)
for nm, d_, t_ in (('d512fr', fr5, tr5), ('d512mix', (fr2 + fr5) / 2, (tr2 + tr5) / 2)):
    os.makedirs(O + TAG + nm, exist_ok=True)
    np.savez(O + f'{TAG}{nm}/q8{TAG}{nm}_team_dev_pool_scores.npz', pool_scores=d_.astype(np.float16), rows=team)
    np.savez(O + f'{TAG}{nm}/q8{TAG}{nm}_test_pool_scores.npz', pool_scores=t_.astype(np.float16))
open(O + 'col2_r3_DONE', 'w').write('1'); print('done', round(time.time() - t00), 's', flush=True)
