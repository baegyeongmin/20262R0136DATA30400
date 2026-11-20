from pathlib import Path
import json,subprocess,sys
state=Path('/content/final_cpu_20261120/cpu_resume')
assert not (state/'state_backup_launch.json').exists()
with (state/'state_backup.log').open('ab') as log:
    child=subprocess.Popen(['nice','-n','10',sys.executable,'-u','/content/cpu_resume_inbox/colab_cpu_state_backup.py','run'],
        stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(state/'state_backup_launch.json').write_text(json.dumps({'pid':child.pid}))
print(json.dumps({'cpu_state_backup_launched':1,'pid':child.pid}),flush=True)
