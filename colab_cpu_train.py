"""Run isolated OOF preparation/training and publish immutable per-fold backups."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import threading
import time

BASE = Path('/content/final_cpu_20261120')
RUN = BASE / 'runs' / 'ltr_rebuild_v1'
RUN.mkdir(parents=True, exist_ok=True)
# gpu_ltr_rebuild requires an empty new run. Logs/archives therefore live outside it.
LOGS = BASE / 'ltr_logs'
LOGS.mkdir(exist_ok=True)
os.chdir(BASE / 'source')
os.environ['USE_TF'] = '0'
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
done = threading.Event()


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True))
    tmp.replace(path)


def publish():
    files = {}
    backups = LOGS / 'archives'
    backups.mkdir(exist_ok=True)
    while True:
        try:
            for fold in range(4):
                directory = RUN / 'contexts' / ('fold_%d' % fold)
                name = 'fold_%d.tar.gz' % fold
                target = backups / name
                if not target.exists() and (directory / 'word.json').exists() and (directory / 'category.json').exists():
                    paths = [directory / n for n in ['word.pt', 'word.json', 'initial.npy', 'category.joblib', 'category.json', 'fold.json']]
                    if (directory / 'initial.json').exists(): paths.append(directory / 'initial.json')
                    for stamp in ['word.json', 'category.json']:
                        for path, expected in json.loads((directory / stamp).read_text())['artifacts'].items():
                            artifact = Path(path)
                            if not artifact.is_absolute(): artifact = directory / artifact
                            assert artifact.resolve().is_relative_to(directory.resolve()) and sha(artifact) == expected
                    tmp = target.with_name(name + '.tmp')
                    with tarfile.open(tmp, 'w:gz', compresslevel=1) as out:
                        for path in paths:
                            out.add(path, arcname=str(path.relative_to(BASE)))
                    tmp.replace(target)
                if target.exists():
                    key = 'archives/' + name
                    previous = files.get(key)
                    if previous is None:
                        files[key] = {'sha256': sha(target), 'size': target.stat().st_size}
                        print(json.dumps({'cpu_fold_backup_ready': fold + 1}), flush=True)
            for name in ['run.json', 'environment.json', 'prepare.json', 'selection.json', 'prediction_receipt.json']:
                path = RUN / name
                if path.exists():
                    atomic_json(LOGS / name, json.loads(path.read_text()))
            if (RUN / 'selection.json').exists() and not (backups / 'ranker.tar.gz').exists():
                target = backups / 'ranker.tar.gz'
                tmp = target.with_name(target.name + '.tmp')
                with tarfile.open(tmp, 'w:gz', compresslevel=1) as out:
                    for name in ['run.json', 'environment.json', 'prepare.json', 'selection.json', 'train_history.json', 'ranker.txt', 'dev_scores.npz', 'alignment.npz']:
                        path = RUN / name
                        if path.exists(): out.add(path, arcname=str(path.relative_to(BASE)))
                tmp.replace(target)
                files['archives/ranker.tar.gz'] = {'sha256': sha(target), 'size': target.stat().st_size}
            if (backups / 'ranker.tar.gz').exists() and 'archives/ranker.tar.gz' not in files:
                target = backups / 'ranker.tar.gz'
                files['archives/ranker.tar.gz'] = {'sha256': sha(target), 'size': target.stat().st_size}
            atomic_json(LOGS / 'checkpoint_manifest.json', {'files': files, 'step': len(files), 'epoch': len(files)})
        except Exception:
            print(json.dumps({'cpu_backup_retry': 1}), flush=True)
        if done.wait(30):
            break


worker = threading.Thread(target=publish, daemon=True)
worker.start()
try:
    base = [sys.executable, '-u', 'gpu_ltr_rebuild.py', '--data-dir', str(BASE / 'data'),
            '--words-run', str(BASE / 'runs' / 'words_nov20_v1'), '--run-dir', str(RUN), '--memory-gb', '9']
    for stage in ['prepare', 'train']:
        if (RUN / ('prepare.json' if stage == 'prepare' else 'selection.json')).exists():
            continue
        command = base + [stage]
        if stage == 'prepare' and (RUN / 'run.json').exists(): command.append('--resume')
        print(json.dumps({'cpu_stage_started': 1 if stage == 'prepare' else 2}), flush=True)
        with (LOGS / (stage + '.log')).open('a', encoding='utf-8') as log:
            child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in child.stdout:
                log.write(line); log.flush()
                print(line, end='', flush=True)
            if child.wait(): raise RuntimeError('CPU stage failed; inspect numeric stage log')
    # Allow one complete final archive pass before the daemon thread exits.
    deadline = time.monotonic() + 300
    while not (LOGS / 'archives' / 'ranker.tar.gz').exists() and time.monotonic() < deadline:
        time.sleep(5)
    print(json.dumps({'cpu_training_complete': 1}), flush=True)
finally:
    done.set()
    worker.join(timeout=60)
