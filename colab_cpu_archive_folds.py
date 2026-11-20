"""Repair live CPU fold archiving without interrupting the active training child."""
from pathlib import Path
import hashlib
import json
import tarfile
import time
import uuid

BASE = Path('/content/final_cpu_20261120')
RUN = BASE / 'runs' / 'ltr_rebuild_v1'
BACKUPS = BASE / 'ltr_logs' / 'archives'
BACKUPS.mkdir(exist_ok=True)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


while True:
    completed = 0
    for fold in range(4):
        directory = RUN / 'contexts' / ('fold_%d' % fold)
        target = BACKUPS / ('fold_%d.tar.gz' % fold)
        if target.exists():
            completed += 1
            continue
        if not all((directory / name).exists() for name in ['word.json', 'category.json']):
            continue
        try:
            for stamp in ['word.json', 'category.json']:
                for name, expected in json.loads((directory / stamp).read_text())['artifacts'].items():
                    artifact = directory / name
                    assert artifact.resolve().is_relative_to(directory.resolve()) and sha(artifact) == expected
            tmp = target.with_name(target.name + '.' + uuid.uuid4().hex + '.tmp')
            names = ['word.pt', 'word.json', 'initial.npy', 'initial.json', 'category.joblib', 'category.json', 'fold.json']
            with tarfile.open(tmp, 'w:gz', compresslevel=1) as out:
                for name in names:
                    path = directory / name
                    out.add(path, arcname=str(path.relative_to(BASE)))
            tmp.replace(target)
            completed += 1
            print(json.dumps({'fold_archive_repaired': fold + 1, 'bytes': target.stat().st_size}), flush=True)
        except Exception:
            print(json.dumps({'fold_archive_retry': fold + 1}), flush=True)
    if completed == 4:
        break
    time.sleep(30)
