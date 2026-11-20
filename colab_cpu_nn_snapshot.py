"""Take a consistent immutable checkpoint snapshot; never alter live training files."""
from pathlib import Path
import hashlib
import json
import tarfile
import torch
base=Path('/content/final_cpu_20261120')
run=base/'runs/neural_rerank_v1'
dest=base/'nn_backup'
dest.mkdir(exist_ok=True)
source=run/'best.pt'
if source.exists():
    raw=source.read_bytes()
    digest=hashlib.sha256(raw).hexdigest()
    checkpoint=dest/('best_'+digest+'.pt')
    if not checkpoint.exists():checkpoint.write_bytes(raw)
    raw=(run/'last.pt').read_bytes()
    last_sha=hashlib.sha256(raw).hexdigest()
    last=dest/('last_'+last_sha+'.pt')
    if not last.exists():last.write_bytes(raw)
    meta={'best_sha256':digest,'last_sha256':last_sha}
    (dest/'snapshot.json').write_text(json.dumps(meta))
    print(json.dumps({'nn_snapshot_ready':1,'best_bytes':checkpoint.stat().st_size,'last_bytes':last.stat().st_size}),flush=True)
for name in ['selection.json','dev_scores.npz','normalization.npz','history.json']:
    path=run/name
    if path.exists():
        (dest/name).write_bytes(path.read_bytes())
print(json.dumps({'nn_training_finished':int((run/'selection.json').exists())}),flush=True)
