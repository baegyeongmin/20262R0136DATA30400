"""REST-stage previously verified numeric E5 assets, without opening their contents."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'output/e5_resume2_assets'

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    uploads=[]
    for filename,receipt in [('e5_transfer_cli.tar.gz','e5_transfer.json'),('e5_seal_meta.tar.gz','e5_seal_meta.json')]:
        archive=ROOT/'output/gpu_colab'/filename
        record=json.loads((archive.parent/receipt).read_text())
        assert archive.stat().st_size==record['size'] and digest(archive)==record['sha256']
        parts=[]
        with archive.open('rb') as f:
            i=0
            for b in iter(lambda:f.read(32<<20),b''):
                p=OUT/(filename+f'.part{i:03d}');i+=1
                if p.exists():assert p.read_bytes()==b
                else:p.write_bytes(b)
                parts.append({'name':p.name,'sha256':hashlib.sha256(b).hexdigest(),'size':len(b)})
                uploads.append(p)
        record['parts']=parts
        target=OUT/receipt
        target.write_text(json.dumps(record,indent=2))
        uploads.append(target)
    for i,p in enumerate(uploads):
        r=subprocess.run([sys.executable,str(ROOT/'colab_transport.py'),'--session','final-gpu-resume2-20261120',
                          'upload',str(p),'/content/'+p.name],capture_output=True,text=True,encoding='utf-8',errors='replace')
        if r.returncode:
            print(json.dumps({'e5_asset_upload_error':i+1}),flush=True);return 1
        print(json.dumps({'e5_asset_uploaded':i+1,'total':len(uploads)}),flush=True)
    return 0

if __name__=='__main__':sys.exit(main())
