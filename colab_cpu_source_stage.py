"""Verify exact source and word-run provenance before launching real CPU work."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys
import tarfile

BASE = Path('/content/final_cpu_20261120')
archive = Path('/content/ltr_source.tar.gz')
receipt = json.loads(Path('/content/ltr_source.tar.receipt.json').read_text())
assert archive.stat().st_size == receipt['size']
assert hashlib.sha256(archive.read_bytes()).hexdigest() == receipt['sha256']
with tarfile.open(archive) as bundle:
    for member in bundle.getmembers():
        assert member.isfile() and (BASE / member.name).resolve().is_relative_to((BASE / 'source').resolve())
    bundle.extractall(BASE, filter='data')
for name, expected in receipt['files'].items():
    assert hashlib.sha256((BASE / 'source' / name).read_bytes()).hexdigest() == expected
os.environ['USE_TF'] = '0'
os.chdir(BASE / 'source')
sys.path.insert(0, str(BASE / 'source'))
import gpu_words as words
_, selected = words.load_run(argparse.Namespace(data_dir=BASE / 'data',
                                                run_dir=BASE / 'runs' / 'words_nov20_v1'))
assert selected['best_epoch'] == 3 and selected['dimension'] == 512
print(json.dumps({'cpu_source_verified': 1, 'source_files': len(receipt['files']),
                  'word_best_epoch': selected['best_epoch']}), flush=True)
