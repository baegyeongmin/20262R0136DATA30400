"""Retain sealed fit/dev features so a reclaimed CPU VM does not lose its replay."""
from pathlib import Path
import hashlib
import json
import os
import tarfile
import time

BASE = Path('/content/final_cpu_20261120')
RUN = BASE / 'runs' / 'ltr_rebuild_v1'
DEST = BASE / 'ltr_feature_backup'
DEST.mkdir(exist_ok=True)
archive = DEST / 'training_features.tar.gz'
if archive.exists() and (DEST / 'checkpoint_manifest.json').exists():
    print(json.dumps({'training_feature_archive_already_ready': 1}), flush=True)
    raise SystemExit(0)
try:
    lease = os.open(DEST / 'archive.lock', os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
except FileExistsError:
    print(json.dumps({'training_feature_archiver_already_started': 1}), flush=True)
    raise SystemExit(0)
with os.fdopen(lease, 'w') as f: f.write(str(os.getpid()))
while not (RUN / 'prepare.json').exists(): time.sleep(10)
prepared = json.loads((RUN / 'prepare.json').read_text())


class HashReader:
    def __init__(self, handle):
        self.handle, self.hasher = handle, hashlib.sha256()

    def read(self, size=-1):
        value = self.handle.read(size)
        self.hasher.update(value)
        return value


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''): h.update(block)
    return h.hexdigest()


try:
    temporary = archive.with_name(archive.name + '.tmp')
    artifacts = prepared['artifacts']
    names = list(artifacts) + ['run.json', 'prepare.json', 'environment.json']
    with tarfile.open(temporary, 'w:gz', compresslevel=1) as bundle:
        for name in names:
            path = RUN / name
            assert path.resolve().is_relative_to(RUN.resolve()) and path.is_file()
            info = bundle.gettarinfo(str(path), arcname='runs/ltr_rebuild_v1/' + name)
            with path.open('rb') as f:
                reader = HashReader(f)
                bundle.addfile(info, reader)
                if name in artifacts: assert reader.hasher.hexdigest() == artifacts[name]
    temporary.replace(archive)
    for name in ['run.json', 'prepare.json', 'environment.json']:
        (DEST / name).write_bytes((RUN / name).read_bytes())
    entry = {'sha256': sha(archive), 'size': archive.stat().st_size}
    manifest = {'files': {archive.name: entry}, 'epoch': 0, 'step': 1}
    target = DEST / 'checkpoint_manifest.json'
    temporary = target.with_name(target.name + '.tmp')
    temporary.write_text(json.dumps(manifest, indent=2)); temporary.replace(target)
    print(json.dumps({'training_features_archived': 1, 'bytes': entry['size']}), flush=True)
except Exception:
    print(json.dumps({'training_feature_archive_failed': 1}), flush=True)
    raise SystemExit(1)
