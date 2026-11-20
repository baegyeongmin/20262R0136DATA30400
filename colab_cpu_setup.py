"""Verify private supplied inputs and initialize the isolated CPU reranker VM."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import zipfile

BASE = Path('/content/final_cpu_20261120')
BASE.mkdir(exist_ok=True)
os.environ['USE_TF'] = '0'
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '2'
with zipfile.ZipFile('/content/final_gpu_input.zip') as bundle:
    for member in bundle.infolist():
        assert (BASE / member.filename).resolve().is_relative_to(BASE.resolve())
    bundle.extractall(BASE)
manifest = json.loads((BASE / 'bundle_manifest.json').read_text())
for name, expected in manifest['sha256'].items():
    assert hashlib.sha256((BASE / name).read_bytes()).hexdigest() == expected
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q',
                'transformers==4.57.3', 'huggingface-hub==0.36.2',
                'tokenizers==0.22.2', 'scikit-learn>=1.4,<2',
                'scipy>=1.12,<2', 'joblib>=1.3,<2', 'lightgbm==4.6.0'], check=True)
import torch
print(json.dumps({'cpu_setup_complete': 1, 'verified_inputs': len(manifest['sha256']),
                  'cpu_threads': os.cpu_count(), 'cuda_available': int(torch.cuda.is_available())}), flush=True)
