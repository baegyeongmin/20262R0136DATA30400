"""Reconstruct a verified numeric seal from already transferred E5 bytes."""
from pathlib import Path
import hashlib
import json
import shutil
import tarfile
import gpu_e5_adapter as adapter
root=Path(__file__).resolve().parent
archive=root/'output/gpu_colab/e5_seal_meta.tar.gz'
receipt=json.loads((root/'output/gpu_colab/e5_seal_meta.json').read_text())
assert archive.stat().st_size==receipt['size'] and hashlib.sha256(archive.read_bytes()).hexdigest()==receipt['sha256']
seal=root/'gpu_runs/e5_seal_v1'
with tarfile.open(archive) as bundle:
    for member in bundle.getmembers():
        assert member.isfile() and (seal/member.name).resolve().is_relative_to(seal.resolve())
    bundle.extractall(seal,filter='data')
for split in ['products','fit','dev','test']:
    source=root/'gpu_runs/e5_transfer_v1/runs/e5_probe_v1/vectors'/(split+'.npy')
    target=seal/('vectors_'+split+'.npy')
    if not target.exists():shutil.copyfile(source,target)
adapter.load_seal(seal)
print('{"local_e5_seal_verified":1}',flush=True)
