from pathlib import Path
import json
import psutil
base=Path('/content/final_cpu_20261120')
for directory in ['ltr_logs','ltr_feature_backup','runs/ltr_rebuild_v1']:
    root=base/directory
    print(json.dumps({'directory':directory,'files':{p.name:p.stat().st_size for p in root.iterdir() if p.is_file()}}))
for name in ['ltr_logs/archive_features.log','ltr_logs/e5_cache.log','ltr_logs/neural_train.log']:
    path=base/name
    if path.exists():
        # Only numeric JSON event lines produced by our own runners.
        lines=path.read_text(errors='replace').splitlines()
        for line in lines[-8:]:
            try:
                value=json.loads(line)
                if isinstance(value,dict) and all(isinstance(v,(int,float)) for v in value.values()):print(line)
            except ValueError:pass
print(json.dumps({'available_mb':int(psutil.virtual_memory().available/1048576)}))
