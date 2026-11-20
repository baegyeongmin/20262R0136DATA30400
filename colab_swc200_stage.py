from pathlib import Path
import hashlib
import json
import tarfile

BASE = Path('/content/final_gpu_20261120')
archive = Path('/content/swc200_stage.tar.gz')
receipt = json.loads(Path('/content/swc200_stage.json').read_text())
assert archive.stat().st_size == receipt['size']
assert hashlib.sha256(archive.read_bytes()).hexdigest() == receipt['sha256']
with tarfile.open(archive) as bundle:
    for member in bundle.getmembers():
        assert member.isfile() and (BASE / member.name).resolve().is_relative_to(BASE.resolve())
    bundle.extractall(BASE, filter='data')
print(json.dumps({'swc200_gpu_staged': 1}), flush=True)
