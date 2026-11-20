"""Restore original verified E5 transfers without changing any frozen receipt."""
from pathlib import Path,PurePosixPath
import hashlib
import json
import os
import shutil
import sys
import tarfile

base=Path('/content/final_gpu_20261120')
inbox=Path('/content')

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()

def assemble(receipt,name,expected):
    value=json.loads((inbox/receipt).read_text())
    assert value['sha256']==expected
    path=inbox/name
    with path.open('wb') as out:
        for part in value['parts']:
            assert Path(part['name']).name==part['name']
            src=inbox/part['name']
            assert src.stat().st_size==part['size'] and sha(src)==part['sha256']
            with src.open('rb') as f:shutil.copyfileobj(f,out,4<<20)
    assert path.stat().st_size==value['size'] and sha(path)==value['sha256']
    return path

def extract(path,dest,prefix=None):
    with tarfile.open(path) as bundle:
        for m in bundle:
            name=PurePosixPath(m.name)
            assert m.isfile() and not name.is_absolute() and '..' not in name.parts and '\\' not in m.name
            if prefix:assert m.name.startswith(prefix)
            target=dest/m.name
            assert target.resolve().is_relative_to(dest.resolve())
            if target.exists():
                h=hashlib.sha256()
                f=bundle.extractfile(m)
                for b in iter(lambda:f.read(4<<20),b''):h.update(b)
                assert h.hexdigest()==sha(target)
            else:
                target.parent.mkdir(parents=True,exist_ok=True)
                with bundle.extractfile(m) as f,target.open('xb') as out:shutil.copyfileobj(f,out,4<<20)

p=assemble('e5_transfer.json','e5_transfer_cli.tar.gz','d513787ecad71eb90e4cc9e22ad7e8b9415b93b347934ea41f4f642ca4d83560')
extract(p,base,'runs/e5_probe_v1/')
p=assemble('e5_seal_meta.json','e5_seal_meta.tar.gz','cbf6553214762dc69737626e9d385661511ec34297894ab4050cfc81d6a1141c')
seal=base/'runs/e5_seal_v1'
extract(p,seal)
for split in ['products','fit','dev','test']:
    source=base/'runs/e5_probe_v1/vectors'/(split+'.npy')
    target=seal/('vectors_'+split+'.npy')
    if target.exists():assert sha(target)==sha(source)
    else:
        try:os.link(source,target)
        except OSError:shutil.copyfile(source,target)
sys.path.insert(0,str(base/'source'))
os.environ['USE_TF']='0'
import gpu_e5_adapter as adapter
adapter.load_seal(seal)
print(json.dumps({'original_e5_assets_restored':1}),flush=True)
