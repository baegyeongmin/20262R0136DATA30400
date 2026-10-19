"""Package the improved candidate and reproducible source, never review data."""
import hashlib
import json
import subprocess
from zipfile import ZipFile,ZIP_DEFLATED
from common import ROOT,OUT,save_json
from package_submission import SOURCES


def main():
    audit=json.loads((OUT/'improvements_audit.json').read_text())
    assert audit['versions']['improved']['all_predictions_replayed']==19858
    additions=['improve.py','consensus.py','ensemble.py','audit_improvements.py',
               'package_improvements.py','run_improvements.sh','run_improvements.ps1','kaggle_results.json']
    files={f'20262R0136DATA30400/{name}':ROOT/name for name in SOURCES+additions}
    for name in ['v2_dev_metrics.json','v2_sparse_category_ablation.json','v2_selection.json',
                 'ensemble_dev_metrics.json','ensemble_selection.json','ensemble_previous_holdout.json',
                 'improvements_audit.json','improved_delivery.json']:
        files['experiments/'+name]=OUT/name
    files['kaggle/improved/2025320605_final.csv']=OUT/'improved'/'2025320605_final.csv'
    files['kaggle/original_0.58747/2025320605_final.csv']=OUT/'2025320605_final.csv'
    manifest={'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
              'files':{name:hashlib.sha256(path.read_bytes()).hexdigest() for name,path in files.items()},
              'excluded':['raw data and reviews','review summaries','trained models and feature caches','credentials'],
              'improved_public_score':None,'original_public_score_user_reported':.58747}
    target=OUT/'improved'/'2025320605_project_bundle.zip'
    with ZipFile(target,'w',ZIP_DEFLATED,compresslevel=6) as z:
        for name,path in files.items():z.write(path,name)
        z.writestr('MANIFEST.json',json.dumps(manifest,indent=2))
    with ZipFile(target) as z:
        assert z.testzip() is None
        assert set(z.namelist())==set(files)|{'MANIFEST.json'}
        for name,digest in manifest['files'].items():assert hashlib.sha256(z.read(name)).hexdigest()==digest
    manifest['archive_sha256']=hashlib.sha256(target.read_bytes()).hexdigest()
    save_json(OUT/'improved_package_manifest.json',manifest)
    print('Improved package verified:',target.name,'members',len(files),'bytes',target.stat().st_size,flush=True)


if __name__=='__main__':main()
