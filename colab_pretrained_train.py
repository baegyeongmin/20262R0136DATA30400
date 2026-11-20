from pathlib import Path
import json
import os
import subprocess
import sys

BASE=Path('/content/final_gpu_20261120')
RUN=BASE/'runs'/'pretrained_ce_v1'
os.environ['USE_TF']='0'
os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
os.chdir(BASE/'source')
command=[sys.executable,'-u','gpu_ce_pretrained.py','--data-dir',str(BASE/'data'),
         '--run-dir',str(RUN),'train','--epochs','2','--batch-size','2','--grad-accum','8',
         '--eval-batch-size','64','--save-every','100','--log-every','20']
if (RUN/'checkpoints'/'last.pt').exists():
    command.append('--resume')
(RUN/'launch_plan.json').write_text(json.dumps({'command':command,'audit_evaluated':False,
    'backup':'Prepared/model archive verified locally before training; checkpoint mirror active'},indent=2))
print(json.dumps({'pretrained_training_started':1}),flush=True)
with (RUN/'train.log').open('a',encoding='utf-8') as log:
    child=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    for line in child.stdout:
        log.write(line);log.flush()
        print(line,end='',flush=True)
    code=child.wait()
    if code:
        raise subprocess.CalledProcessError(code,command)
print(json.dumps({'pretrained_training_complete':1}),flush=True)
