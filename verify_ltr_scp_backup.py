"""Verify transferred immutable archives without decoding their contents."""
from pathlib import Path
import hashlib
import json
root=Path(__file__).resolve().parent/'output/ltr_recovery_scp'
for manifest,name,key in [('feature_manifest.json','training_features.tar.gz','training_features.tar.gz'),
                          ('ranker_manifest.json','ranker.tar.gz','archives/ranker.tar.gz')]:
    expected=json.loads((root/manifest).read_text())['files'][key]
    path=root/name
    assert path.stat().st_size==expected['size']
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    assert h.hexdigest()==expected['sha256']
print('{"ltr_scp_archives_verified":2}',flush=True)
