# Era regressor (2026-12-17): microsoft/deberta-v3-base (MLM on general corpora, no Amazon fine-tuning) fine-tuned to predict an
# item's mean review time (years) from its catalog text. 4-fold CV over the train rows MINUS the 2000 team-dev rows (model-A protocol
# of timeprior2), so team-dev items and all non-train items are never trained on. Each fold predicts all 50000 items.
# Output out/era_folds.npz: P[fold, item] (years), fold_of_row (-1 for team-dev rows), A_rows.
import random as _rnd, numpy as _np, torch as _torch  # course rule: fixed seeds for Python, NumPy and PyTorch
_rnd.seed(42); _np.random.seed(42); _torch.manual_seed(42); _torch.cuda.manual_seed_all(42)
import json, os, re, time, numpy as np, torch, torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification
O = '/content/out/'; os.makedirs(O, exist_ok=True); t00 = time.time(); torch.manual_seed(0)
MN, LEN, BS, LR, EP, K = 'microsoft/deberta-v3-base', 256, 16, 3e-5, 2, 4
cat = json.load(open('/content/catalog.json', encoding='utf-8')); L = np.load('/content/era_lab.npz')
gold, T, team = L['gold'], L['T'], L['team']
clean = lambda s: re.sub(r'<[^>]+>|\[\[VIDEOID:[^\]]*\]\]', ' ', s or '')
docs = ['\n'.join(p for p in [x['title'] or '', f"Store: {x['store']}" if x['store'] else '', clean(x['features']), clean(x['description'])] if p.strip()) for x in cat]
tok = AutoTokenizer.from_pretrained(MN, use_fast=False);  # slow spm tokenizer: the fast conversion needs protobuf (version clash on Colab)
ids = tok(docs, truncation=True, max_length=LEN).input_ids; print('tokenized', round(time.time() - t00), 's', torch.cuda.get_device_name(0), flush=True)
def batch(ix):
    m = max(len(ids[i]) for i in ix); x = np.full((len(ix), m), tok.pad_token_id, np.int64)
    for j, i in enumerate(ix): x[j, :len(ids[i])] = ids[i]
    x = torch.from_numpy(x).cuda(); return x, (x != tok.pad_token_id).long()
A = np.setdiff1d(np.arange(len(gold)), team); rng = np.random.default_rng(0); fold = np.full(len(gold), -1); fold[A] = rng.permutation(len(A)) % K
mu, sd = T[A].mean(), T[A].std(); order_all = np.argsort([len(i) for i in ids])
P = np.zeros((K, 50000), np.float32)
for k in range(K):
    tr = A[fold[A] != k]; va = A[fold[A] == k]
    model = AutoModelForSequenceClassification.from_pretrained(MN, num_labels=1).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01); scaler = torch.cuda.amp.GradScaler(); steps = EP * (len(tr) // BS)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100) * max(0.0, 1 - s / steps)); s = 0; t0 = time.time(); run = None; model.train()
    for ep in range(EP):
        perm = rng.permutation(tr)
        for b in range(len(tr) // BS):
            r = perm[b * BS:(b + 1) * BS]; x, am = batch(gold[r]); y = torch.tensor((T[r] - mu) / sd, dtype=torch.float32, device='cuda')
            with torch.autocast('cuda', dtype=torch.float16):
                out = model(input_ids=x, attention_mask=am).logits.float().view(-1)
            loss = F.smooth_l1_loss(out, y, beta=0.5); opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sched.step(); s += 1
            run = loss.item() if run is None else 0.98 * run + 0.02 * loss.item(); assert np.isfinite(run), 'non-finite loss'
            if s % 200 == 0: print(f'step fold {k} {s}/{steps} loss {run:.4f} {time.time() - t0:.0f}s', flush=True)
    model.eval(); pr = np.zeros(50000, np.float32)
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
        for b in range(0, 50000, 128):
            ix = order_all[b:b + 128]; x, am = batch(ix); pr[ix] = model(input_ids=x, attention_mask=am).logits.float().view(-1).cpu().numpy() * sd + mu
    P[k] = pr; v = pr[gold[va]]; d = pr[gold[team]]
    print(f'hits fold {k}: OOF corr {np.corrcoef(v, T[va])[0,1]:.4f} MAE {np.abs(v - T[va]).mean():.3f} | team-dev corr {np.corrcoef(d, T[team])[0,1]:.4f} MAE {np.abs(d - T[team]).mean():.3f} | {time.time() - t00:.0f}s', flush=True)
    np.savez(O + 'era_folds.npz', P=P[:k + 1], fold_of_row=fold, A_rows=A); del model, opt; torch.cuda.empty_cache()
d = P.mean(0)[gold[team]]; print(f'hits final: team-dev corr (4-fold mean) {np.corrcoef(d, T[team])[0,1]:.4f} MAE {np.abs(d - T[team]).mean():.3f}', flush=True)
