"""Publish small immutable score-shard bundles during the owned GPU inference."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import tarfile
import time
import uuid

BASE = Path('/content/final_gpu_20261120')
p = argparse.ArgumentParser()
p.add_argument('--pool-run', type=Path, required=True)
a = p.parse_args()
pool = a.pool_run.resolve()
assert pool.is_relative_to(BASE / 'runs')
dest = pool / 'score_archive'
dest.mkdir(exist_ok=True)
lease = dest / 'archiver.pid'
if lease.exists():
    try:
        pid = int(lease.read_text())
        cmdline = Path('/proc') / str(pid) / 'cmdline'
        if cmdline.exists() and b'colab_score_archiver.py' in cmdline.read_bytes():
            raise SystemExit(0)
    except ValueError: pass
lease.write_text(str(os.getpid()))


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    tmp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True)); tmp.replace(path)


files = {}
while True:
    try:
        for split, total in [('dev', 2000), ('test', 19858)]:
            source = pool / ('scores_' + split)
            manifest = source / 'manifest.json'
            if manifest.exists():
                meta = json.loads(manifest.read_text())
                chunk = meta['chunk']
                assert chunk == 64
                for bucket, start in enumerate(range(0, total, 512)):
                    end = min(total, start + 512)
                    parts = [source / ('%07d.npz' % row) for row in range(start, end, chunk)]
                    name = '%s_%03d.tar.gz' % (split, bucket)
                    target = dest / name
                    if not target.exists() and all(part.exists() for part in parts):
                        tmp = target.with_name(name + '.tmp')
                        with tarfile.open(tmp, 'w:gz', compresslevel=1) as out:
                            for path in [manifest] + parts:
                                out.add(path, arcname=str(path.relative_to(BASE)))
                        tmp.replace(target)
                    if target.exists() and name not in files:
                        files[name] = {'sha256': sha(target), 'size': target.stat().st_size}
                        print(json.dumps({'score_bundle_ready': len(files)}), flush=True)
            export = pool / (split + '_scores.npz')
            if export.exists() and export.name not in files:
                files[export.name] = {'sha256': sha(export), 'size': export.stat().st_size}
                # A hardlink keeps the immutable final export in the transfer folder.
                linked = dest / export.name
                if not linked.exists(): os.link(export, linked)
            report = pool / (split + '_scores.json')
            if report.exists():
                atomic_json(dest / report.name, json.loads(report.read_text()))
        atomic_json(dest / 'checkpoint_manifest.json', {'files': files, 'step': len(files), 'epoch': 0})
        if all((pool / (split + '_scores.npz')).exists() for split in ['dev', 'test']):
            break
    except Exception:
        print(json.dumps({'score_archiver_retry': 1}), flush=True)
    time.sleep(10)
