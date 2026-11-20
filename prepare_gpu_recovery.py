"""Split only verified replay/checkpoint bytes for restoring the owned GPU VM."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parent
BACKUP = ROOT / 'output' / 'pretrained_ce_v1_backup'
DEST = ROOT / 'output' / 'gpu_recovery_20261120'
DEST.mkdir(parents=True, exist_ok=True)
state = json.loads((BACKUP / 'mirror_state.json').read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


files = {}
for label, name in [('initial', 'initial_replay.tar.gz'), ('last', 'checkpoints/last.pt'), ('best', 'checkpoints/best.pt')]:
    path = BACKUP / name
    expected = state['files'][name]
    assert expected['remote_verified'] == 1 and sha(path) == expected['sha256']
    parts = []
    with path.open('rb') as f:
        while block := f.read(32 * 1024 * 1024):
            target = DEST / ('recover_%s.part%03d' % (label, len(parts)))
            assert not target.exists()
            target.write_bytes(block)
            parts.append({'name': target.name, 'size': len(block), 'sha256': sha(target)})
    files[name] = {'sha256': expected['sha256'], 'size': expected['size'], 'parts': parts}
receipt = {'files': files, 'history': json.loads((BACKUP / 'history.json').read_text()),
           'manifest': json.loads((BACKUP / 'checkpoint_manifest.remote.json').read_text()),
           'last_step_verified': state['files']['checkpoints/last.pt']['step'],
           'initial_replay_sha256': files['initial_replay.tar.gz']['sha256']}
(DEST / 'gpu_recovery.json').write_text(json.dumps(receipt, indent=2))
print(json.dumps({'gpu_recovery_ready': 1, 'parts': sum(len(x['parts']) for x in files.values()),
                  'verified_training_step': receipt['last_step_verified']}), flush=True)
