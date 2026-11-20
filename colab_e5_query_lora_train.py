"""One predeclared query-only E5 LoRA experiment after the first final export."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys

base=Path('/content/final_gpu_20261120')
source=base/'source'
run=base/'runs/e5_query_lora_v1'
stage=json.loads((source/'e5_lora_stage.json').read_text())
for name,expected in stage['sources'].items():
    assert hashlib.sha256((source/name).read_bytes()).hexdigest()==expected
assert (base/'runs/postrank_swc200_nov20_v1/test_scores.npz').exists()
os.environ['USE_TF']='0'
os.environ['HF_HUB_DISABLE_PROGRESS_BARS']='1'
os.chdir(source)
logs=base/'e5_lora_logs'
logs.mkdir(exist_ok=True)
command=[sys.executable,'-u','gpu_e5_query_lora.py','--e5-run',str(base/'runs/e5_probe_v1'),
         '--seal-dir',str(base/'runs/e5_seal_v1'),'--run-dir',str(run),'--device','cuda','--precision','fp16']
for phase in ['train','test']:
    selected=run/'selection.json'
    if phase=='train' and selected.exists():continue
    if phase=='test':
        assert selected.exists()
        if not json.loads(selected.read_text())['accepted']:
            print('{"e5_lora_rejected":1}',flush=True);break
        if (run/'test_e5_lora_pool_scores.npz').exists():continue
    args=command+[phase]
    if phase=='train' and run.exists() and any(run.iterdir()):args.append('--resume')
    with (logs/(phase+'.log')).open('a',encoding='utf-8') as log:
        child=subprocess.Popen(args,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        for line in child.stdout:
            log.write(line);log.flush();print(line,end='',flush=True)
        if child.wait():raise RuntimeError('E5 query experiment failed; inspect numeric events')
print('{"e5_lora_pipeline_complete":1}',flush=True)
