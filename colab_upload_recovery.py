"""Transfer verified restore parts to the newly allocated owned T4, sequentially."""
from pathlib import Path
import json
import subprocess
import sys
from colab_transport import redact, wsl_path

ROOT = Path(__file__).resolve().parent
TRANSFER = ROOT / 'output' / 'gpu_recovery_20261120'
receipt = json.loads((TRANSFER / 'gpu_recovery.json').read_text())
parts = [part for file in receipt['files'].values() for part in file['parts']] + [{'name': 'gpu_recovery.json'}]
for index, part in enumerate(parts):
    name = part['name']
    assert Path(name).name == name
    command = ['wsl', '-d', 'Ubuntu', '--', '/home/pure3/.local/bin/colab', 'upload',
               wsl_path(TRANSFER / name), '/content/' + name, '--session', 'final-gpu-recover-20261120']
    r = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True, encoding='utf-8', errors='replace', timeout=900)
    if r.returncode:
        print(redact(r.stdout), flush=True); sys.exit(r.returncode)
    print(json.dumps({'recovery_uploaded_part': index + 1, 'parts_total': len(parts)}), flush=True)
