from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import zipfile

os.environ['USE_TF'] = '0'
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
BASE = Path('/content/final_gpu_20261120')
BASE.mkdir(exist_ok=True)
with zipfile.ZipFile('/content/final_gpu_input.zip') as z:
    for member in z.infolist():
        assert (BASE/member.filename).resolve().is_relative_to(BASE.resolve())
    z.extractall(BASE)
manifest = json.loads((BASE/'bundle_manifest.json').read_text())
for name, expected in manifest['sha256'].items():
    assert hashlib.sha256((BASE/name).read_bytes()).hexdigest() == expected
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'transformers==4.57.3',
                'huggingface-hub==0.36.2', 'tokenizers==0.22.2',
                'scikit-learn>=1.4,<2', 'scipy>=1.12,<2', 'joblib>=1.3,<2'], check=True)
import torch
print(json.dumps({'setup_complete':1,'verified_inputs':len(manifest['sha256']),
    'gpu':torch.cuda.get_device_name(0),'cuda_available':torch.cuda.is_available()}),flush=True)
