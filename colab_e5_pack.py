"""Archive verified frozen E5 tokens/vectors, excluding replaceable public weights."""
from pathlib import Path
import hashlib
import json
import tarfile
import sys
base=Path('/content/final_gpu_20261120')
sys.path.insert(0,str(base/'source'))
import gpu_e5_probe as e5
run=base/'runs/e5_probe_v1'
for split in ['products','fit','dev','test']:
    e5.load_encoded(run,split,data_dir=base/'data')
target=base/'e5_transfer.tar.gz'
if not target.exists():
    paths=[run/'prepared.json',run/'model/download.json']+list((run/'prepared').glob('*.npz'))+[p for p in (run/'vectors').glob('*') if p.is_file()]
    assert all(p.is_file() for p in paths)
    tmp=target.with_suffix('.tmp')
    with tarfile.open(tmp,'w:gz',compresslevel=1) as out:
        for p in paths:out.add(p,arcname=str(p.relative_to(base)))
    tmp.replace(target)
h=hashlib.sha256()
with target.open('rb') as f:
    for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
receipt={'size':target.stat().st_size,'sha256':h.hexdigest()}
(base/'e5_transfer.json').write_text(json.dumps(receipt))
print(json.dumps({'e5_transfer_ready':1,'bytes':receipt['size']}),flush=True)
