"""Reassemble and verify the private word-run transfer on the CPU VM."""
from pathlib import Path
import hashlib
import json
import tarfile

BASE = Path('/content/final_cpu_20261120')
receipt = json.loads(Path('/content/words3_transfer.json').read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


archive = BASE / 'words3_private.tar.gz'
with archive.open('wb') as output:
    for part in receipt['parts']:
        assert Path(part['name']).name == part['name']
        path = Path('/content') / part['name']
        assert path.stat().st_size == part['size'] and sha(path) == part['sha256']
        with path.open('rb') as source:
            for chunk in iter(lambda: source.read(4 * 1024 * 1024), b''):
                output.write(chunk)
assert archive.stat().st_size == receipt['archive_size'] and sha(archive) == receipt['archive_sha256']
with tarfile.open(archive) as bundle:
    for member in bundle.getmembers():
        assert member.isfile() and (BASE / member.name).resolve().is_relative_to(BASE.resolve())
    bundle.extractall(BASE, filter='data')
run = BASE / 'runs' / 'words_nov20_v1'
for name, expected in receipt['files'].items():
    assert (run / name).resolve().is_relative_to(run.resolve()) and sha(run / name) == expected
print(json.dumps({'words_staged': 1, 'verified_files': len(receipt['files'])}), flush=True)
