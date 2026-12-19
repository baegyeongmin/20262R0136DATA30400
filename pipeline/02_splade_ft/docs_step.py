# Zero-shot SPLADE++ catalog vectors, exactly as splade_expert_v1.py builds docs.pt (fp16 model, len 512, batch 16).
import random as _rnd, numpy as _np, torch as _torch  # course rule: fixed seeds for Python, NumPy and PyTorch
_rnd.seed(42); _np.random.seed(42); _torch.manual_seed(42); _torch.cuda.manual_seed_all(42)
import json, os, sys, time, torch
sys.path.insert(0, '/content')
from transformers import AutoModelForMaskedLM, AutoTokenizer
from splade_expert_v1 import encode
from qwen_embed_expert_v1 import doc_text
M = 'naver/splade-cocondenser-ensembledistil'; t0 = time.time()
tok = AutoTokenizer.from_pretrained(M); model = AutoModelForMaskedLM.from_pretrained(M, torch_dtype=torch.float16).cuda().eval()
cat = json.load(open('/content/data/catalog.json', encoding='utf-8')); os.makedirs('/content/spl', exist_ok=True)
torch.save(encode(model, tok, [doc_text(x) for x in cat], 512, 16).cpu(), '/content/spl/docs.pt'); print(f'docs done {time.time() - t0:.0f}s', flush=True)
