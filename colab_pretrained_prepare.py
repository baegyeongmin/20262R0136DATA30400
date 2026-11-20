from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import tarfile

BASE = Path('/content/final_gpu_20261120')
RUN = BASE/'runs'/'pretrained_ce_v1'
os.environ['USE_TF'] = '0'
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
os.chdir(BASE/'source')
command = [sys.executable,'-u','gpu_ce_pretrained.py','--data-dir',str(BASE/'data'),
    '--run-dir',str(RUN),'--reuse-sparse',str(BASE/'runs'/'sparse_nov19_v1'),'prepare']
with (RUN/'prepare.log').open('a',encoding='utf-8') as log:
    child = subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    for line in child.stdout:
        log.write(line); log.flush()
        print(line,end='',flush=True)
    if child.wait():
        raise RuntimeError('Preparation failed; inspect numeric logs')
archive = RUN/'initial_replay.tar.gz'
with tarfile.open(archive,'w:gz',compresslevel=1) as out:
    for name in ['common.py','gpu_experiment.py','gpu_crossencoder.py','gpu_expand.py','gpu_ce_pretrained.py']:
        out.add(BASE/'source'/name,arcname='source/'+name)
    for path in sorted(RUN.rglob('*')):
        if path.is_file() and '.cache' not in path.parts and path != archive:
            out.add(path,arcname='runs/pretrained_ce_v1/'+str(path.relative_to(RUN)))
h=hashlib.sha256()
with archive.open('rb') as handle:
    for block in iter(lambda:handle.read(4*1024*1024),b''):
        h.update(block)
receipt={'sha256':h.hexdigest(),'size':archive.stat().st_size,'archive':archive.name,
         'private_derived_tokens':True,'raw_datasets_included':False}
(RUN/'initial_replay_receipt.json').write_text(json.dumps(receipt,indent=2))
print(json.dumps({'initial_replay_ready':1,**receipt}),flush=True)
