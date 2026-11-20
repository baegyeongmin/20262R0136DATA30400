"""Compress the verified 239MB parent test pool below the CLI upload limit."""
from pathlib import Path
import hashlib
import json
import tarfile

ROOT = Path(__file__).resolve().parent
source = ROOT / 'gpu_runs' / 'postrank_nov20_v1' / 'pool_test.npz'
out = ROOT / 'output' / 'gpu_colab' / 'parent_test_pool.tar.gz'
assert not out.exists()
with tarfile.open(out, 'w:gz', compresslevel=1) as bundle:
    bundle.add(source, arcname='runs/postrank_nov20_v1/pool_test.npz')
manifest = json.loads(source.with_name('pool.json').read_text())
receipt = {'sha256': hashlib.sha256(out.read_bytes()).hexdigest(), 'size': out.stat().st_size,
           'pool_sha256': manifest['artifacts']['pool_test.npz']}
(out.parent / 'parent_test_pool.json').write_text(json.dumps(receipt, indent=2))
print(json.dumps({'parent_test_pool_staged': 1, 'compressed_bytes': receipt['size']}), flush=True)
