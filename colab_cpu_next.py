"""Launch the predeclared original NN recipe and cache a pinned public model."""
from pathlib import Path
import json
import os
import subprocess
import sys

base=Path('/content/final_cpu_20261120')
source=base/'source'
os.chdir(source)
assert (base/'runs/ltr_rebuild_v1/selection.json').exists()
for name in ['gpu_neural_rerank.py','next_neural.py','refined_neural.py']:
    assert (source/name).is_file()
with (base/'ltr_logs/e5_cache.log').open('a') as log:
    cache=subprocess.Popen([sys.executable,'-u',str(source/'colab_e5_cache.py')],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps({'cpu_e5_public_cache_started':1}),flush=True)
command=[sys.executable,'-u','gpu_neural_rerank.py','--data-dir',str(base/'data'),'--ltr-run',str(base/'runs/ltr_rebuild_v1'),
         '--run-dir',str(base/'runs/neural_rerank_v1'),'train','--batch-size','64']
with (base/'ltr_logs/neural_train.log').open('a') as log:
    child=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    for line in child.stdout:
        log.write(line);log.flush();print(line,end='',flush=True)
    if child.wait(): raise RuntimeError('NN failed; inspect numeric log')
print(json.dumps({'cpu_neural_complete':1}),flush=True)
