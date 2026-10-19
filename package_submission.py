"""Package source and prediction files, excluding all review data and large caches."""
import hashlib
import json
import shutil
import subprocess
from zipfile import ZipFile,ZIP_DEFLATED
from common import ROOT,OUT,save_json

SOURCES=['.gitignore','README.md','RESULTS.md','requirements.txt','environment.json',
    'model_provenance.json','final_config.json','common.py','lexical.py','reviewaware.py',
    'download_model.py','dense.py','adapter.py','category.py','rerank.py','rare.py',
    'finalize.py','verify_submission.py','check_invariants.py','audit_delivery.py',
    'package_submission.py','run_experiments.sh','run_experiments.ps1']

def main():
    audit=json.loads((OUT/'delivery_audit.json').read_text())
    assert audit['all_predictions_replayed']==19858
    files={f'20262R0136DATA30400/{name}':ROOT/name for name in SOURCES}
    for method,suffix in [('bm25','bm25'),('dense','dense'),('fine_tuning','finetuned'),('final','final')]:
        original=OUT/f'2025320605_{suffix}.csv'
        destination=OUT/'kaggle_comparisons'/method/'2025320605_final.csv'
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(original,destination)
        files[f'kaggle/{method}/2025320605_final.csv']=destination
    manifest={'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'files':{name:hashlib.sha256(path.read_bytes()).hexdigest() for name,path in files.items()},
        'excluded':['project datasets/reviews','virtual environment','trained-model caches','credentials'],
        'final_csv_rows':19858,'all_final_predictions_replayed':True,'official_kaggle_score':None}
    path=OUT/'2025320605_project_bundle.zip'
    with ZipFile(path,'w',compression=ZIP_DEFLATED,compresslevel=6) as z:
        for name,source in files.items():z.write(source,name)
        z.writestr('MANIFEST.json',json.dumps(manifest,indent=2))
    with ZipFile(path) as z:
        assert z.testzip() is None
        assert set(z.namelist())==set(files)|{'MANIFEST.json'}
        for name,digest in manifest['files'].items():assert hashlib.sha256(z.read(name)).hexdigest()==digest
    manifest['archive_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    save_json(OUT/'package_manifest.json',manifest)
    print('Verified package:',path.name,'source files',len(SOURCES),'prediction files',4,'bytes',path.stat().st_size)

if __name__=='__main__':main()
