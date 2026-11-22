"""Stream verified numeric provided-data inputs into a PRIVATE Kaggle upload."""
from pathlib import Path
import hashlib,json,shutil,tarfile,zipfile
import numpy as np

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'output/kaggle_20261123'
DATA=OUT/'data';DATA.mkdir(parents=True,exist_ok=True)
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()

archive=ROOT/'output/gpu_colab/e5_transfer_cli.tar.gz'
receipt=json.loads((archive.parent/'e5_transfer.json').read_text())
assert sha(archive)==receipt['sha256'] and archive.stat().st_size==receipt['size']
seal=ROOT/'gpu_runs/e5_seal_v1';meta=json.loads((seal/'seal.json').read_text())
assert meta['audit_sealed'] is False
files={};bundle=DATA/'provided_inputs.zip'
with zipfile.ZipFile(bundle,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=2,allowZip64=True) as z:
    with tarfile.open(archive,'r|gz') as t:
        prepared=None
        for m in t:
            if m.name=='runs/e5_probe_v1/prepared.json':prepared=json.load(t.extractfile(m))
            if not m.isfile() or not m.name.startswith('runs/e5_probe_v1/prepared/'):continue
            name=Path(m.name).name
            if name not in {'products.npz','fit.npz','dev.npz','test.npz'}:continue
            assert prepared is not None
            h=hashlib.sha256();target='tokens_'+name
            with t.extractfile(m) as src,z.open(target,'w',force_zip64=True) as dst:
                for b in iter(lambda:src.read(8<<20),b''):h.update(b);dst.write(b)
            assert h.hexdigest()==prepared['artifacts'][name]
            files[target]={'size':m.size,'sha256':h.hexdigest()}
    assert len(files)==4
    for name in ['labels.npz','order.npz','pool_dev.npz','pool_test.npz','vectors_products.npy','vectors_fit.npy','vectors_dev.npy']:
        p=seal/name;expected=meta['files'][name]
        assert p.stat().st_size==expected['size'] and sha(p)==expected['sha256']
        target=name.replace('vectors_','frozen_')
        z.write(p,target);files[target]={'size':p.stat().st_size,'sha256':expected['sha256']}
    manifest={'files':files,'data_hashes':meta['data_hashes'],'e5_meta':meta['e5_meta'],
        'pool_fingerprint':meta['pool_fingerprint'],'audit_included':False,
        'prepared_tokens_fingerprint':prepared['fingerprint'],'provided_data_only':True}
    z.writestr('input_manifest.json',json.dumps(manifest,indent=2))
    plan=ROOT/'GPU_E5_DUAL_PLAN.json'
    assert sha(plan)=='b718d280b6992862aa095cd0514d0ae8edfdcfda38f5ecd3f7168ef161f06079'
    z.write(plan,'experiment_plan.json')
with np.load(seal/'labels.npz',allow_pickle=False) as q:
    assert len(q['fit_labels'])==len(np.unique(q['fit_labels']))==16000 and len(q['dev_labels'])==2000
    assert not np.intersect1d(q['fit_labels'],q['dev_labels']).size
metadata={'title':'DATA30400 private provided numeric inputs 20261123',
    'id':'pure30101/data304-e5-private-inputs-20261123',
    'licenses':[{'name':'unknown'}],
    'description':'Private numeric preprocessing of provided course data only. Original authors retain rights. Do not redistribute.',
    'isPrivate':True}
(DATA/'dataset-metadata.json').write_text(json.dumps(metadata,indent=2))
(OUT/'input_upload_receipt.json').write_text(json.dumps({'size':bundle.stat().st_size,'sha256':sha(bundle),
    'files':files,'experiment_plan_sha256':sha(plan),
    'raw_review_text_in_logs':False,'private_required':True},indent=2))
print(json.dumps({'private_input_files':len(files),'upload_bytes':bundle.stat().st_size,'fit':16000,'dev':2000,'test':19858}))
