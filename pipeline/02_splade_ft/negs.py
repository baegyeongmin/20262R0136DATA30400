# Hard negatives for monoT5 training: fine-tuned SPLADE top-30 for every train query (2026-12-11)
import random as _rnd, numpy as _np, torch as _torch  # course rule: fixed seeds for Python, NumPy and PyTorch
_rnd.seed(42); _np.random.seed(42); _torch.manual_seed(42); _torch.cuda.manual_seed_all(42)
import sys, json, numpy as np, torch
sys.path.insert(0, '/content')
from transformers import AutoModelForMaskedLM, AutoTokenizer
from splade_expert_v1 import encode, query_text
M = 'naver/splade-cocondenser-ensembledistil'
tok = AutoTokenizer.from_pretrained(M); model = AutoModelForMaskedLM.from_pretrained(M)
model.load_state_dict(torch.load('/content/splft/model.pt')); model = model.cuda().eval()
train = json.load(open('/content/data/train_gold.json', encoding='utf-8'))
D = torch.load('/content/spl/docs.pt').cuda()
Q = encode(model, tok, [query_text(r) for r in train], 512, 16)
top = np.concatenate([torch.topk(Q[s:s + 256] @ D.T, 30, dim=1).indices.cpu().numpy() for s in range(0, len(Q), 256)]).astype(np.int32)
gold = np.array([int(r['item_id'][1:]) for r in train])
np.save('/content/splft/train_top30.npy', top); print('done', top.shape, 'gold in top30', (top == gold[:, None]).any(1).mean(), flush=True)
