"""Download two independent immutable NN recovery checkpoints; validate each SHA."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
from colab_scp import transfer
root=Path(__file__).resolve().parent
dest=root/'output/nn312_recovery_backup'
dest.mkdir(exist_ok=True)
subprocess.run([sys.executable,str(root/'colab_ssh_task.py'),'cpu',str(root/'colab_cpu_nn_snapshot.py')],check=True)
transfer('cpu','download',dest/'snapshot.json','/content/final_cpu_20261120/nn_backup/snapshot.json')
meta=json.loads((dest/'snapshot.json').read_text())
for kind in ['best','last']:
    expected=meta[kind+'_sha256']
    assert len(expected)==64 and all(x in '0123456789abcdef' for x in expected)
    name=kind+'_'+expected+'.pt'
    target=dest/name
    if not target.exists():transfer('cpu','download',target,'/content/final_cpu_20261120/nn_backup/'+name)
    assert hashlib.sha256(target.read_bytes()).hexdigest()==expected
print('{"nn_checkpoints_locally_verified":2}',flush=True)
