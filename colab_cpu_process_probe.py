from pathlib import Path
import json
import psutil
base=Path('/content/final_cpu_20261120')
for process in psutil.process_iter(['pid','cmdline']):
    args=process.info['cmdline'] or []
    kind=1 if 'gpu_ltr_rebuild.py' in args and 'predict' in args else 2 if 'gpu_neural_rerank.py' in args and 'train' in args else 0
    if kind:
        print(json.dumps({'process_kind':kind,'pid':process.pid,'rss_mb':int(process.memory_info().rss/1048576),
            'cpu_seconds':int(sum(process.cpu_times()[:2])),'cpu_percent':process.cpu_percent(.3)}))
log=base/'ltr_logs/predict.log'
if log.exists():
    print(json.dumps({'test_log_bytes':log.stat().st_size}))
    for line in log.read_text(errors='replace').splitlines()[-4:]:
        try:
            event=json.loads(line)
            if isinstance(event,dict) and all(isinstance(v,(int,float)) for v in event.values()):print(line)
        except ValueError:pass
print(json.dumps({'test_feature_chunks':len(list((base/'runs/ltr_rebuild_v1/contexts/test').rglob('*.json'))),
    'available_mb':int(psutil.virtual_memory().available/1048576)}))
