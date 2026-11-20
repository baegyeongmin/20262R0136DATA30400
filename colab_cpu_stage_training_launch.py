from pathlib import Path
import json,os,subprocess,sys
base=Path('/content/final_cpu_20261120')
state=base/'cpu_resume'
runtime=json.loads((state/'cpu_runtime.json').read_text())
assert runtime['reference']['close'] and runtime['reference']['max_abs_diff']==0
assert not (state/'training_stage_launch.json').exists()
command=[runtime['interpreter'],'-u','/content/cpu_resume_inbox/restore_cpu_resume.py','stage-training']
with (state/'stage_training.log').open('ab') as log:
    child=subprocess.Popen(command,env=dict(os.environ,**runtime['environment_flags']),
        stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(state/'training_stage_launch.json').write_text(json.dumps({'pid':child.pid}))
print(json.dumps({'cpu_training_stage_launched':1,'pid':child.pid}),flush=True)
