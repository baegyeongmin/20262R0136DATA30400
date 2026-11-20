"""Score the verified expanded dev pool only after the CE run finishes selection."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tarfile

BASE = Path('/content/final_gpu_20261120')
os.environ['USE_TF'] = '0'
os.chdir(BASE / 'source')
sys.path.insert(0, str(BASE / 'source'))
import gpu_ce_pretrained as ce
args = argparse.Namespace(data_dir=BASE / 'data', run_dir=BASE / 'runs' / 'pretrained_ce_v1')
meta = ce.load_prepared(args)
_, selection = ce.selected(args, meta)  # requires completed selection; no unfinished-model fallback
archive = Path('/content/postrank_dev_stage.tar.gz')
receipt = json.loads(Path('/content/postrank_dev_stage.tar.receipt.json').read_text())
assert archive.stat().st_size == receipt['size']
assert hashlib.sha256(archive.read_bytes()).hexdigest() == receipt['sha256']
with tarfile.open(archive) as bundle:
    for member in bundle.getmembers():
        assert member.isfile() and (BASE / member.name).resolve().is_relative_to(BASE.resolve())
    bundle.extractall(BASE, filter='data')
RUN = BASE / 'runs' / 'postrank_nov20_v1'
command = [sys.executable, '-u', 'gpu_postrank.py', '--data-dir', str(BASE / 'data'),
           '--run-dir', str(RUN), '--ce-run', str(args.run_dir), 'score-dev',
           '--checkpoint', 'best', '--eval-batch-size', '64', '--score-chunk', '64']
with (RUN / 'score_dev.log').open('a', encoding='utf-8') as log:
    child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in child.stdout:
        log.write(line); log.flush()
        print(line, end='', flush=True)
    if child.wait(): raise RuntimeError('Postrank scoring failed; inspect numeric log')
print(json.dumps({'expanded_dev_scoring_complete': 1}), flush=True)
