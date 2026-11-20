"""Prefetch only the pinned public model; never process project reviews here."""
from pathlib import Path
import hashlib
import json
import os
from huggingface_hub import snapshot_download

os.environ.pop('HF_HUB_OFFLINE', None)
os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
try:
    root = Path(snapshot_download('intfloat/e5-base-v2',
        revision='f52bf8ec8c7124536f0efb74aca902b2995e5bcd',
        allow_patterns=['model.safetensors', 'config.json', 'tokenizer.json',
                        'tokenizer_config.json', 'special_tokens_map.json', 'vocab.txt', 'LICENSE']))
    h = hashlib.sha256()
    with (root / 'model.safetensors').open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''): h.update(block)
    assert h.hexdigest() == 'd0d559c47d5f71b1d280b13b62a2657f3e3bc70c0786f9ab91a36545e6a8f693'
    print(json.dumps({'e5_public_model_cached': 1}), flush=True)
except Exception:
    print(json.dumps({'e5_cache_error': 1}), flush=True)
    raise SystemExit(1)
