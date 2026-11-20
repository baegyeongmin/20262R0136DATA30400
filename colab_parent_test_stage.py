from pathlib import Path
import hashlib
import json
import tarfile

BASE = Path('/content/final_gpu_20261120')
archive = Path('/content/parent_test_pool.tar.gz')
receipt = json.loads(Path('/content/parent_test_pool.json').read_text())
assert archive.stat().st_size == receipt['size']
assert hashlib.sha256(archive.read_bytes()).hexdigest() == receipt['sha256']
with tarfile.open(archive) as bundle:
    assert [m.name for m in bundle.getmembers()] == ['runs/postrank_nov20_v1/pool_test.npz']
    bundle.extractall(BASE, filter='data')
target = BASE / 'runs' / 'postrank_nov20_v1' / 'pool_test.npz'
assert hashlib.sha256(target.read_bytes()).hexdigest() == receipt['pool_sha256']
print(json.dumps({'parent_test_pool_verified': 1}), flush=True)
