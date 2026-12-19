# ColBERT round 2 (2026-12-12): continue from the round-1 fine-tuned model (data304-colbert col_model.pt, team-dev pool R@10 0.6915)
# for one more epoch at lr 1e-5 on train rows + 4655 pseudo-labelled TEST queries (unlabelled test training is allowed by the
# course rules). Pseudo labels = test rows where E5-free ColBERT top-1 == SPLADE-FT top-1 == the E5-free 0.86212 submission top-1
# (dev precision of the same agreement rule 0.844). Test hard negatives = round-1 ColBERT pool top-30 minus the pseudo item.
# Round-1 header follows.
# jina-colbert-v1-en expert (2026-12-12): fine-tune on train reviews -> product, then MaxSim scores on the team-dev and test
# candidate pools, in the q8{X}_*_pool_scores.npz format the linear-fusion kernel reads (X = col).
# Model chain: JinaBERT (C4 MLM) -> ColBERTv2-style training on MS MARCO only (HF card, arXiv 2310.19923).
# Train rows = train minus the last 1000 minus the team-dev rows (same split as SPLADE-FT), so team-dev scores are out-of-sample.
# Loss: softmax over the batch's docs (gold + 7 SPLADE-FT hard negatives per query, all in-batch), score = mean over query
# tokens of the max cosine to the doc tokens (ColBERT MaxSim, averaged instead of summed so long queries keep a fixed scale).
import random as _rnd, numpy as _np, torch as _torch  # course rule: fixed seeds for Python, NumPy and PyTorch
_rnd.seed(42); _np.random.seed(42); _torch.manual_seed(42); _torch.cuda.manual_seed_all(42)
import subprocess, sys
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'transformers==4.48.3'], check=True)  # jina-bert remote code predates transformers 5
import glob, json, os, re, string, time
import numpy as np, torch, torch.nn.functional as F
import transformers
from transformers import AutoConfig, AutoModel, AutoTokenizer
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

MN, LQ, LD, DIM, NNEG, BS, LR, EPOCHS, TAU = 'jinaai/jina-colbert-v1-en', 512, 256, 128, 7, 6, 1e-5, 1.0, 0.02
O = '/vol/c2out/'; os.makedirs(O, exist_ok=True); cu = 'cuda'; t00 = time.time()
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
ck = torch.load(find('col_model.pt'), map_location='cpu'); bert.load_state_dict({k: v.float() for k, v in ck['bert'].items()}); lin.weight.data.copy_(ck['linear'].float()); del ck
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
        Q, qm = embed(*batch([qtext(r) for r in R[s:s + 64]], QM, LQ), False); Q = Q.half()
        for a in range(0, len(Q), 4):
            p = torch.from_numpy(pool[s + a:s + a + 4]).to(cu).long(); Dd = DE[p.clamp(min=0)]
            sc = (torch.einsum('bqd,bnkd->bnqk', Q[a:a + 4], Dd).amax(-1).float() * qm[a:a + 4, None]).sum(-1) / qm[a:a + 4].sum(-1, keepdim=True)
            out[s + a:s + a + 4] = sc.masked_fill(p < 0, float('nan')).cpu().numpy()
    return out


def r10(S_, pool, g):  # recall@10 inside the candidate pool
    top = np.argsort(-np.nan_to_num(S_.astype(np.float32), nan=-1e9), 1)[:, :10]
    return round(float((np.take_along_axis(pool, top, 1) == g[:, None]).any(1).mean()), 4)


dg = gold[team]; log = {'model': MN, 'lq': LQ, 'ld': LD, 'tau': TAU, 'lr': LR, 'bs': BS, 'nneg': NNEG, 'epochs': EPOCHS}
log['pool_hit_rate_team_dev'] = round(float((dpool == dg[:, None]).any(1).mean()), 4)
try:
    sp = np.load(find('q8splft_team_dev_pool_scores.npz'))['pool_scores']; log['team_dev_pool_r10_splft'] = r10(sp, dpool, dg)
except Exception as e: print('splft reference skipped:', e)
log['round1_team_dev_pool_r10'] = 0.6915
print(log, flush=True)

# ---------- fine-tune ----------
ps = np.load(find('pseudo_v1.npz')); prow, pitem = ps['rows'], ps['item']
ct = np.nan_to_num(np.load(find('q8col_test_pool_scores.npz'))['pool_scores'].astype(np.float32), nan=-1e9)
UQ = [train[i] for i in tr_idx] + [test[r] for r in prow]; UG = np.concatenate([gold[tr_idx], pitem])
UN = [[x for x in top30[i] if x != gold[i]] for i in tr_idx] + [[int(x) for x in tpool[r][np.argsort(-ct[r])[:32]] if x >= 0 and x != it][:30] for r, it in zip(prow, pitem)]
assert min(len(x) for x in UN) >= NNEG; log['pseudo_rows'] = int(len(prow)); print('train', len(tr_idx), '+ pseudo test', len(prow), flush=True)
params = list(bert.parameters()) + list(lin.parameters()); rng = np.random.default_rng(0)
order = np.concatenate([rng.permutation(len(UQ)) for _ in range(int(np.ceil(EPOCHS)))]); steps = int(len(UQ) * EPOCHS) // BS
opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.01)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100) * max(0.0, 1 - s / steps))
scaler = torch.amp.GradScaler(); bert.train(); t0 = time.time(); run = 0.0
for s in range(steps):
    b = order[s * BS:(s + 1) * BS]; dl = []
    for i in b:
        dl += [UG[i]] + list(rng.choice(UN[i], NNEG, replace=False))
    Q, qm = embed(*batch([qtext(UQ[i]) for i in b], QM, LQ), False); D, _ = embed(*batch([docs[j] for j in dl], DM, LD), True)
    loss = F.cross_entropy(maxsim(Q, qm, D) / TAU, torch.arange(len(b), device=cu) * (1 + NNEG))
    opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(params, 1.0); scaler.step(opt); scaler.update(); sched.step()
    run = 0.98 * run + 0.02 * loss.item() if s else loss.item()
    if s % 200 == 0 or s == steps - 1: print(f'step {s}/{steps} loss {run:.4f} {time.time() - t0:.0f}s mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G', flush=True)
log['train_steps'], log['train_seconds'] = steps, round(time.time() - t0)
opt.zero_grad(set_to_none=True); del opt, scaler, sched; torch.cuda.empty_cache()  # v1 OOMed here: AdamW state + cached training memory
torch.save({'bert': {k: v.half() for k, v in bert.state_dict().items()}, 'linear': lin.weight.data.half()}, O + 'col2_model.pt'); print('model saved', flush=True)

# ---------- scores ----------
DE = encode_docs(); print('docs encoded (fine-tuned)', flush=True)
S_dev = pool_scores([train[i] for i in team], dpool, DE); log['team_dev_pool_r10_ft'] = r10(S_dev, dpool, dg); print(log, flush=True)
os.makedirs(O + 'col2', exist_ok=True)
np.savez(O + 'col2/q8col2_team_dev_pool_scores.npz', pool_scores=S_dev, rows=team)
np.savez(O + 'col2/q8col2_test_pool_scores.npz', pool_scores=pool_scores(test, tpool, DE))
json.dump(log, open(O + 'col2/q8col2_metrics.json', 'w'), indent=1)
print('done', round(time.time() - t00), 's', log, flush=True)
