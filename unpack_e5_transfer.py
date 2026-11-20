"""Verify and unpack only the private numeric E5 artifact transfer."""
from pathlib import Path
import hashlib
import json
import tarfile
root=Path(__file__).resolve().parent
archive=root/'output/gpu_colab/e5_transfer_cli.tar.gz'
receipt=json.loads((root/'output/gpu_colab/e5_transfer.json').read_text())
assert archive.stat().st_size==receipt['size']
h=hashlib.sha256()
with archive.open('rb') as f:
    for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
assert h.hexdigest()==receipt['sha256']
dest=root/'gpu_runs/e5_transfer_v1'
with tarfile.open(archive) as bundle:
    for member in bundle.getmembers():
        assert member.isfile() and (dest/member.name).resolve().is_relative_to(dest.resolve())
    bundle.extractall(dest,filter='data')
(dest/'transfer_receipt.json').write_text(json.dumps(receipt,indent=2))
print(json.dumps({'e5_transfer_verified':1,'files':len(list(dest.rglob('*')))}))
