from pathlib import Path
import json,os,subprocess,sys,psutil
base=Path('/content/final_cpu_20261120')
state=base/'cpu_resume';state.mkdir(parents=True,exist_ok=True)
Path('/content/cpu_resume_inbox').mkdir(exist_ok=True)
code='''from pathlib import Path
import subprocess,sys,json
base=Path('/content/final_cpu_20261120');state=base/'cpu_resume'
env=base/'exact_cpu_venv'
subprocess.run([sys.executable,'-m','venv','--without-pip','--system-site-packages',str(env)],check=True)
python=env/'bin/python'
for args in [
    ['--no-deps','--index-url','https://download.pytorch.org/whl/cpu','torch==2.14.1+cpu'],
    ['numpy==2.4.6','scipy==1.16.3','scikit-learn==1.6.1','joblib==1.5.2','lightgbm==4.6.0']]:
    subprocess.run([sys.executable,'-m','pip','--python',str(python),'install','--no-cache-dir',*args],check=True)
(state/'environment_ready.json').write_text(json.dumps({'python':str(python)}))
'''
script=state/'install_environment.py';script.write_text(code)
with (state/'install_environment.log').open('w') as log:
    p=subprocess.Popen([sys.executable,'-u',str(script)],stdout=log,stderr=subprocess.STDOUT,
                       stdin=subprocess.DEVNULL,start_new_session=True)
print(json.dumps({'ram_total_mb':psutil.virtual_memory().total//(1<<20),
                  'cpu_count':os.cpu_count(),'installer_pid':p.pid}),flush=True)
