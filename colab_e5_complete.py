"""Complete frozen fit/test encodings after the predeclared probe threshold passed."""
from pathlib import Path
import json
import os
import subprocess
import sys

BASE = Path('/content/final_gpu_20261120')
RUN = BASE / 'runs' / 'e5_probe_v1'
os.environ['USE_TF'] = '0'
os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
os.chdir(BASE / 'source')
base = [sys.executable, '-u', 'gpu_e5_probe.py', '--data-dir', str(BASE / 'data'), '--run-dir', str(RUN)]
for index, stage in enumerate([['encode', '--split', 'fit'], ['encode', '--split', 'test'],
    ['evaluate', '--split', 'test', '--pool-run', str(BASE / 'runs' / 'postrank_nov20_v1')]]):
    print(json.dumps({'e5_followup_stage': index + 1}), flush=True)
    with (RUN / 'followup.log').open('a', encoding='utf-8') as log:
        child = subprocess.Popen(base + stage, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in child.stdout:
            log.write(line); log.flush(); print(line, end='', flush=True)
        if child.wait(): raise RuntimeError('Frozen E5 followup failed; inspect numeric logs')
print(json.dumps({'e5_all_encodings_complete': 1}), flush=True)
