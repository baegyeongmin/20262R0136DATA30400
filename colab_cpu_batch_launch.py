from pathlib import Path
import json,subprocess,sys
state=Path('/content/final_cpu_20261120/cpu_resume')
assert not (state/'batch_launch.json').exists()
with (state/'batch_run.log').open('ab') as log:
    child=subprocess.Popen([sys.executable,'-u','/content/cpu_resume_inbox/colab_cpu_batch_probe.py','run'],
        stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(state/'batch_launch.json').write_text(json.dumps({'pid':child.pid}))
print(json.dumps({'cpu_batch_probe_launched':1,'pid':child.pid}),flush=True)
