"""Seal the reviewed source bundle before staging it to the existing T4."""
from pathlib import Path
import hashlib
import json
root=Path(__file__).resolve().parent
names=['gpu_e5_query_lora.py','GPU_E5_QUERY_LORA_PLAN.json','gpu_e5_adapter.py',
       'gpu_e5_probe.py','gpu_experiment.py','common.py']
value={'sources':{n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in names},
       'launcher_sha256':hashlib.sha256((root/'colab_e5_query_lora_train.py').read_bytes()).hexdigest()}
path=root/'output/gpu_colab/e5_lora_stage.json'
assert not path.exists()
path.write_text(json.dumps(value,indent=2)+'\n')
print('{"e5_lora_sources_sealed":6}',flush=True)
