"""Verify new isolated sources and start test features alongside read-only NN fit."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import tarfile
base=Path('/content/final_cpu_20261120')
source=base/'source'
archive=Path('/content/cpu_next_source.tar.gz')
receipt=json.loads(Path('/content/cpu_next_source.json').read_text())
assert archive.stat().st_size==receipt['size'] and hashlib.sha256(archive.read_bytes()).hexdigest()==receipt['sha256']
with tarfile.open(archive) as bundle:
    for member in bundle.getmembers():
        assert member.isfile() and member.name in receipt['files']
        target=source/member.name
        data=bundle.extractfile(member).read()
        assert hashlib.sha256(data).hexdigest()==receipt['files'][member.name]
        if target.exists():assert hashlib.sha256(target.read_bytes()).hexdigest()==receipt['files'][member.name]
        else:target.write_bytes(data)
print(json.dumps({'cpu_next_sources_verified':1,'files':len(receipt['files'])}),flush=True)
os.chdir(source)
run=base/'runs/ltr_rebuild_v1'
if not (run/'predictions.csv').exists():
    import psutil
    existing=[p.pid for p in psutil.process_iter(['cmdline']) if 'gpu_ltr_rebuild.py' in ' '.join(p.info['cmdline'] or [])
              and 'predict' in (p.info['cmdline'] or [])]
    if not existing:
        assert psutil.virtual_memory().available>7*1024**3
        with (base/'ltr_logs/predict.log').open('a') as log:
            p=subprocess.Popen([sys.executable,'-u','gpu_ltr_rebuild.py','--data-dir',str(base/'data'),
                '--words-run',str(base/'runs/words_nov20_v1'),'--run-dir',str(run),'--memory-gb','9','predict'],
                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        print(json.dumps({'cpu_test_features_started':1,'pid':p.pid}),flush=True)
    else:print(json.dumps({'cpu_test_features_already_running':1}),flush=True)
