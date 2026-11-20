"""Sequential private word-run transfer through the authenticated WSL Colab CLI."""
from pathlib import Path
import json
import subprocess
import sys
from colab_transport import redact, wsl_path

ROOT = Path(__file__).resolve().parent
TRANSFER = ROOT / 'output' / 'cpu_nov20_transfer'
receipt = json.loads((TRANSFER / 'words3_transfer.json').read_text())
for index, part in enumerate(receipt['parts'] + [{'name': 'words3_transfer.json'}]):
    name = part['name']
    assert Path(name).name == name
    command = ['wsl', '-d', 'Ubuntu', '--', '/home/pure3/.local/bin/colab', 'upload',
               wsl_path(TRANSFER / name), '/content/' + name, '--session', 'final-cpu-20261120']
    r = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True, encoding='utf-8', errors='replace', timeout=900)
    if r.returncode:
        print(redact(r.stdout), flush=True)
        sys.exit(r.returncode)
    print(json.dumps({'uploaded_part': index + 1, 'parts_total': len(receipt['parts']) + 1}), flush=True)
