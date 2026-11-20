"""Seal verified E5 numeric vectors/fit labels for the local ridge experiment."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import tarfile
base=Path('/content/final_gpu_20261120')
source=base/'source'
seal=base/'runs/e5_seal_v1'
os.chdir(source)
if not (seal/'seal.json').exists():
    subprocess.run([sys.executable,'-u','gpu_e5_adapter.py','--data-dir',str(base/'data'),
        '--e5-run',str(base/'runs/e5_probe_v1'),'--pool-run',str(base/'runs/postrank_nov20_v1'),
        '--seal-dir',str(seal),'seal'],check=True)
target=base/'e5_seal_meta.tar.gz'
if not target.exists():
    with tarfile.open(target,'w:gz',compresslevel=1) as out:
        for p in seal.iterdir():
            if p.is_file() and p.suffix!='.npy':out.add(p,arcname=p.name)
h=hashlib.sha256(target.read_bytes()).hexdigest()
(base/'e5_seal_meta.json').write_text(json.dumps({'sha256':h,'size':target.stat().st_size}))
print(json.dumps({'e5_seal_metadata_ready':1,'bytes':target.stat().st_size}),flush=True)
