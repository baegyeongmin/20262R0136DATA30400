from pathlib import Path
import json,os,subprocess,sys,psutil,time
sys.path.insert(0,'/content/cpu_resume_inbox')
import colab_submit_bootstrap as job
for process in psutil.process_iter(['cmdline']):
    args=process.info['cmdline'] or []
    assert not ('phase' in args and any(Path(a).name=='colab_submit_bootstrap.py' for a in args))
error=job.STATE/'submit_error.json'
if error.exists():error.rename(job.STATE/('submit_error_before_retry_'+str(int(time.time()))+'.json'))
with (job.STATE/'submit_probe.log').open('a') as log:
    child=subprocess.Popen([str(job.PYTHON),'-u',str(job.INBOX/'colab_submit_bootstrap.py'),'phase'],
        stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,
        env=dict(os.environ,**job.FLAGS))
(job.STATE/'submit_host.json').write_text(json.dumps({'pid':child.pid}))
print(json.dumps({'detached_inference_started':1,'pid':child.pid}),flush=True)
