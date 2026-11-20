from pathlib import Path
import hashlib
import json
import shutil
import zipfile

BASE = Path('/content/final_gpu_20261120')
archive = Path('/content/pretrained_inputs.zip')
parts = sorted(Path('/content').glob('pretrained.part[0-9][0-9]'))
if parts:
    with archive.open('wb') as target:
        for part in parts:
            with part.open('rb') as incoming:
                shutil.copyfileobj(incoming,target,8*1024*1024)
assert hashlib.sha256(archive.read_bytes()).hexdigest() == '613020764ee2386e09f4c55d96a7e9e5b0db7bae0870e3f6a2df35fe42bd0564'
with zipfile.ZipFile(archive) as z:
    for member in z.infolist():
        assert (BASE/member.filename).resolve().is_relative_to(BASE.resolve())
    z.extractall(BASE)
source = BASE/'models'/'msmarco_ce'
receipt = json.loads((source/'download.json').read_text())
for name, expected in receipt['files'].items():
    assert hashlib.sha256((source/name).read_bytes()).hexdigest() == expected
RUN = BASE/'runs'/'pretrained_ce_v1'
RUN.mkdir(exist_ok=True)
destination = RUN/'model'
if not destination.exists():
    shutil.copytree(source,destination)
names = ['config.json','model.safetensors','tokenizer.json','tokenizer_config.json',
         'special_tokens_map.json','vocab.txt']
files = {n:{'sha256':hashlib.sha256((destination/n).read_bytes()).hexdigest(),
            'size':(destination/n).stat().st_size} for n in names if (destination/n).is_file()}
(destination/'download.json').write_text(json.dumps({'model':receipt['model'],
    'revision':receipt['revision'],'url':'https://huggingface.co/'+receipt['model'],
    'card_training_data':'sentence-transformers/msmarco','files':files},indent=2))
print(json.dumps({'model_staged':1,'verified_model_files':len(files),'sparse_reuse_staged':1}),flush=True)
