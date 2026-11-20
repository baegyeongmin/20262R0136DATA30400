"""Run the predeclared mixed-hard-negative LGBM in its own directory."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import psutil
base=Path('/content/final_cpu_20261120')
source=base/'source'
run=base/'runs/ltr_hardmix_v1'
logs=base/'hardmix_logs';logs.mkdir(exist_ok=True)
assert psutil.virtual_memory().available>7*1024**3
receipt=json.loads(Path('/content/cpu_next_source.json').read_text())
assert hashlib.sha256((source/'gpu_ltr_hardmix.py').read_bytes()).hexdigest()==receipt['files']['gpu_ltr_hardmix.py']
assert not run.exists()
command=[sys.executable,'-u','gpu_ltr_hardmix.py','--base-run',str(base/'runs/ltr_rebuild_v1'),
    '--data-dir',str(base/'data'),'--words-run',str(base/'runs/words_nov20_v1'),
    '--run-dir',str(run),'--memory-gb','9','train']
with (logs/'train.log').open('a') as log:
    child=subprocess.Popen(command,cwd=source,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(logs/'launch.json').write_text(json.dumps({'pid':child.pid,'source_sha256':receipt['files']['gpu_ltr_hardmix.py']}))
print(json.dumps({'hardmix_training_started':1,'pid':child.pid}),flush=True)
