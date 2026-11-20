from pathlib import Path
import json,subprocess,sys
import psutil
base=Path('/content/final_gpu_20261120')
for p in psutil.process_iter(['cmdline']):
    args=p.info['cmdline'] or []
    assert not any(Path(a).name in ['gpu_e5_review_probe.py','gpu_e5_query_lora.py','gpu_postrank.py'] for a in args)
state=base/'e5_review_logs';state.mkdir(exist_ok=True)
assert not (state/'launch.json').exists()
with (state/'run.log').open('ab') as log:
    child=subprocess.Popen([sys.executable,'-u',str(base/'source/colab_e5_review_worker.py')],
        stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(state/'launch.json').write_text(json.dumps({'pid':child.pid}))
print(json.dumps({'gpu_review_probe_launched':1,'pid':child.pid}),flush=True)
