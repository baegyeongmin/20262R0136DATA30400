"""Package exact LTR source dependencies for the isolated CPU VM."""
from pathlib import Path
import hashlib
import json
import tarfile
import gpu_ltr_rebuild as ltr

ROOT = Path(__file__).resolve().parent
archive = ROOT / 'output' / 'cpu_nov20_transfer' / 'ltr_source.tar.gz'
assert not archive.exists()
files = {}
with tarfile.open(archive, 'w:gz', compresslevel=1) as out:
    for name in ltr.FILES:
        path = ROOT / name
        assert path.is_file() and path.parent == ROOT
        files[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        out.add(path, arcname='source/' + name)
receipt = {'sha256': hashlib.sha256(archive.read_bytes()).hexdigest(),
           'size': archive.stat().st_size, 'files': files}
archive.with_suffix('.receipt.json').write_text(json.dumps(receipt, indent=2))
print(json.dumps({'source_transfer_ready': 1, 'source_files': len(files), 'bytes': receipt['size']}), flush=True)
