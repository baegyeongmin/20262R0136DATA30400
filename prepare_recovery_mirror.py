"""Seed a new-session mirror with locally verified restored bytes, not new claims."""
from pathlib import Path
import hashlib
import json
import os
import shutil

ROOT = Path(__file__).resolve().parent
OLD = ROOT / 'output' / 'pretrained_ce_v1_backup'
NEW = ROOT / 'output' / 'pretrained_ce_v1_recovery_backup'
NEW.mkdir(exist_ok=True)
assert not any(NEW.iterdir())
original = json.loads((OLD / 'mirror_state.json').read_text())
for name in ['checkpoints/best.pt', 'checkpoints/last.pt']:
    source, target = OLD / name, NEW / name
    assert hashlib.sha256(source.read_bytes()).hexdigest() == original['files'][name]['sha256']
    target.parent.mkdir(exist_ok=True)
    try: os.link(source, target)
    except OSError: shutil.copy2(source, target)
state = {'version': 1, 'source': {**original['source'], 'session': 'final-gpu-recover-20261120'},
         'files': {}, 'last_checked': 0., 'seeded_from': str(OLD),
         'seeded_files_not_yet_verified_against_new_session': True}
(NEW / 'mirror_state.json').write_text(json.dumps(state, indent=2))
print(json.dumps({'recovery_mirror_seeded': 1, 'files': 2}), flush=True)
