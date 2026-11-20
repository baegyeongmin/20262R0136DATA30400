from pathlib import Path
import hashlib
import json
import os
import tarfile
os.environ['USE_TF'] = '0'
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
os.environ['HF_HUB_DISABLE_XET'] = '1'
from huggingface_hub import snapshot_download
root = Path('/content/final_gpu_20261120/models/msmarco_ce')
revision = '233902d25c440f23af6f7d6e94d2946bac0bee0a'
model = 'cross-encoder/ms-marco-MiniLM-L6-v2'
snapshot_download(model, revision=revision, local_dir=root, max_workers=2,
    allow_patterns=['config.json','model.safetensors','tokenizer.json','tokenizer_config.json',
                    'special_tokens_map.json','vocab.txt','README.md'])
files = {p.name:hashlib.sha256(p.read_bytes()).hexdigest()
         for p in root.iterdir() if p.is_file()}
(root/'download.json').write_text(json.dumps({'model':model,'revision':revision,'files':files,
    'documented_training':'MS MARCO Passage Ranking',
    'source':'https://huggingface.co/'+model},indent=2))
with tarfile.open('/content/ce_base_model.tar.gz','w:gz',compresslevel=1) as archive:
    archive.add(root,arcname='model')
print(json.dumps({'pretrained_relevance_downloaded':1,'files':len(files)}),flush=True)
