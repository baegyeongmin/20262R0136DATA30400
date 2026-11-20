"""Shared score launcher: immutable model, fixed64-query shards, live backup."""
from pathlib import Path
import json
import os
import subprocess
import sys


def run(split):
    assert split in ('dev', 'test')
    base = Path('/content/final_gpu_20261120')
    pool = base / 'runs' / 'postrank_swc200_nov20_v1'
    os.chdir(base / 'source')
    os.environ['USE_TF'] = '0'
    # The archiver's PID check makes this idempotent across separate stage launches.
    with (pool / 'score_archiver.log').open('a') as log:
        subprocess.Popen([sys.executable, '-u', 'colab_score_archiver.py', '--pool-run', str(pool)],
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    command = [sys.executable, '-u', 'gpu_postrank.py', '--data-dir', str(base / 'data'),
        '--run-dir', str(pool), '--ce-run', str(base / 'runs' / 'pretrained_ce_v1'),
        'score-' + split, '--checkpoint', 'best', '--eval-batch-size', '64', '--score-chunk', '64']
    with (pool / ('score_' + split + '.log')).open('a') as log:
        child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in child.stdout:
            log.write(line); log.flush(); print(line, end='', flush=True)
        if child.wait(): raise RuntimeError('Shortlist scoring failed; inspect numeric logs')
    print(json.dumps({'shortlist_scoring_complete': 1, 'test_split': int(split == 'test')}), flush=True)
