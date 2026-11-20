"""Run the frozen review-view dev protocol, then its accepted test policy."""
from pathlib import Path
import json,os,subprocess,sys
base=Path('/content/final_gpu_20261120')
source=base/'source';run=base/'runs/e5_review_resume2_v1'
os.chdir(source)
os.environ.update(USE_TF='0',HF_HUB_DISABLE_PROGRESS_BARS='1',TOKENIZERS_PARALLELISM='false')
command=[sys.executable,'-u','gpu_e5_review_probe.py','--data-dir',str(base/'data'),
    '--e5-run',str(base/'runs/e5_probe_v1'),'--seal-dir',str(base/'runs/e5_seal_v1'),
    '--run-dir',str(run),'--device','cuda','--precision','fp16']
for phase in ['dev','test']:
    if phase=='test' and not json.loads((run/'selection.json').read_text())['accepted']:
        print(json.dumps({'review_probe_rejected':1}),flush=True);break
    result=subprocess.run(command+[phase])
    if result.returncode:sys.exit(result.returncode)
print(json.dumps({'review_probe_pipeline_complete':1}),flush=True)
