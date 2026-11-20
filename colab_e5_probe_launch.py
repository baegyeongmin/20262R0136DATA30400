"""Run the frozen E5 products/dev probe; do not encode fit/test before review."""
from pathlib import Path
import json
import os
import subprocess
import sys
import tarfile
import hashlib

BASE = Path('/content/final_gpu_20261120')
RUN = BASE / 'runs' / 'e5_probe_v1'
os.environ['USE_TF'] = '0'
os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
os.chdir(BASE / 'source')
# Reuse the existing verified parent pool and its exact, frozen scorer sources.
archive = Path('/content/postrank_dev_stage.tar.gz')
receipt = json.loads(Path('/content/postrank_dev_stage.tar.receipt.json').read_text())
assert hashlib.sha256(archive.read_bytes()).hexdigest() == receipt['sha256']
with tarfile.open(archive) as bundle:
    for member in bundle.getmembers():
        assert member.isfile() and (BASE / member.name).resolve().is_relative_to(BASE.resolve())
    bundle.extractall(BASE, filter='data')
RUN.mkdir(parents=True, exist_ok=True)
base = [sys.executable, '-u', 'gpu_e5_probe.py', '--data-dir', str(BASE / 'data'), '--run-dir', str(RUN)]
stages = [(['download-model'], RUN / 'model' / 'download.json'),
          (['prepare'], RUN / 'prepared.json'),
          (['encode', '--split', 'products'], None),
          (['encode', '--split', 'dev'], None),
          (['evaluate', '--split', 'dev', '--pool-run', str(BASE / 'runs' / 'postrank_nov20_v1')], None)]
for index, (stage, existing) in enumerate(stages):
    if existing is not None and existing.exists(): continue
    print(json.dumps({'e5_stage_started': index + 1}), flush=True)
    with (RUN / 'probe.log').open('a', encoding='utf-8') as log:
        child = subprocess.Popen(base + stage, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in child.stdout:
            log.write(line); log.flush()
            print(line, end='', flush=True)
        if child.wait(): raise RuntimeError('E5 stage failed; inspect numeric logs')
print(json.dumps({'e5_dev_probe_complete': 1}), flush=True)
