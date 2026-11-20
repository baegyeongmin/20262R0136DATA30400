"""Restore only the publicly released, hash-pinned E5 snapshot."""
from pathlib import Path
import hashlib,json,os,sys
os.environ['HF_HUB_DISABLE_PROGRESS_BARS']='1'
for key in ['HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE']:os.environ.pop(key,None)
base=Path('/content/final_gpu_20261120')
record=json.loads((base/'runs/e5_probe_v1/model/download.json').read_text())
assert record['model']=='intfloat/e5-base-v2' and record['revision']=='f52bf8ec8c7124536f0efb74aca902b2995e5bcd'
from huggingface_hub import snapshot_download
from huggingface_hub.utils import disable_progress_bars
disable_progress_bars()
snapshot=Path(record['snapshot_path'])
found=Path(snapshot_download(repo_id=record['model'],revision=record['revision'],
    cache_dir=str(snapshot.parents[2]),allow_patterns=list(record['files']),max_workers=2))
assert found.resolve()==snapshot.resolve()
for name,r in record['files'].items():
    p=snapshot/name
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    assert p.stat().st_size==r['size'] and h.hexdigest()==r['sha256']
print(json.dumps({'e5_public_cache_restored':1,'files':len(record['files'])}),flush=True)
