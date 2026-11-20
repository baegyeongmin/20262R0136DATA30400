"""Stage only source; preserve bytes of every active dependency."""
from pathlib import Path
import hashlib
import json
import tarfile
root=Path(__file__).resolve().parent
names=['gpu_ltr_hardmix.py','gpu_ltr_memory_runner.py','gpu_extra_features.py','gpu_neural_extra.py',
       'gpu_neural_rerank.py','next_neural.py','refined_neural.py','next_word_features.py','phrase_features.py',
       'next_category_features.py','next_category.py','category.py','gpu_e5_probe.py']
out=root/'output/gpu_colab/cpu_next_source.tar.gz'
assert not out.exists()
with tarfile.open(out,'w:gz',compresslevel=1) as bundle:
    for name in names:bundle.add(root/name,arcname=name)
receipt={'sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'size':out.stat().st_size,
         'files':{name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in names}}
out.with_name('cpu_next_source.json').write_text(json.dumps(receipt,indent=2))
print(json.dumps({'cpu_next_source_packed':1,'files':len(names)}))
