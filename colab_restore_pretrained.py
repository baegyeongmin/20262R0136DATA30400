"""Restore exact source/prepared/model state, then validate pending epoch2 eval."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys
import tarfile

BASE = Path('/content/final_gpu_20261120')
RUN = BASE / 'runs' / 'pretrained_ce_v1'
receipt = json.loads(Path('/content/gpu_recovery.json').read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def assemble(name, target):
    expected = receipt['files'][name]
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + '.restore_tmp')
    with tmp.open('wb') as out:
        for part in expected['parts']:
            assert Path(part['name']).name == part['name']
            source = Path('/content') / part['name']
            assert source.stat().st_size == part['size'] and sha(source) == part['sha256']
            with source.open('rb') as f:
                for block in iter(lambda: f.read(4 * 1024 * 1024), b''): out.write(block)
    assert tmp.stat().st_size == expected['size'] and sha(tmp) == expected['sha256']
    tmp.replace(target)


archive = BASE / 'initial_replay_restore.tar.gz'
assemble('initial_replay.tar.gz', archive)
with tarfile.open(archive) as bundle:
    for member in bundle.getmembers():
        assert (BASE / member.name).resolve().is_relative_to(BASE.resolve())
    bundle.extractall(BASE, filter='data')
for name in ['checkpoints/last.pt', 'checkpoints/best.pt']:
    assemble(name, RUN / name)
(RUN / 'history.json').write_text(json.dumps(receipt['history'], indent=2))
(RUN / 'checkpoint_manifest.json').write_text(json.dumps(receipt['manifest'], indent=2))
os.environ['USE_TF'] = '0'
os.chdir(BASE / 'source'); sys.path.insert(0, str(BASE / 'source'))
import gpu_ce_pretrained as model
model.ge.libs()
args = argparse.Namespace(data_dir=BASE / 'data', run_dir=RUN)
meta = model.load_prepared(args)
state = model.load_state(RUN / 'checkpoints' / 'last.pt', meta['fingerprint'])
assert state['step'] == 2000 and state['epoch'] == 2 and state['evaluated'] == 1
print(json.dumps({'gpu_restore_verified': 1, 'training_step': state['step'],
                  'pending_evaluation_epoch': state['epoch']}), flush=True)
