"""Deliver reproducible sources, numeric receipts and the selected strong CSV."""
import hashlib
import json
import subprocess
from zipfile import ZipFile,ZIP_DEFLATED
from common import ROOT,OUT,save_json
from package_submission import SOURCES


def main():
    audit=json.loads((OUT/'strong_audit.json').read_text());assert audit['all_predictions_replayed']==19858
    additions=['improve.py','consensus.py','ensemble.py','audit_improvements.py','package_improvements.py',
        'run_improvements.sh','run_improvements.ps1','kaggle_results.json','learned_words.py','word_crossfit.py',
        'crossfit_rank.py','expanded_rank.py','strong_select.py','strong_validate.py','package_strong.py','run_strong.sh','run_strong.ps1']
    files={f'20262R0136DATA30400/{name}':ROOT/name for name in SOURCES+additions}
    for name in ['learned_words_dev_metrics.json','word_crossfit_manifest.json','crossfit_dev_metrics.json',
                 'expanded_dev_metrics.json','strong_dev_metrics.json','strong_selection.json','strong_previous_holdout.json',
                 'strong_audit.json','strong_delivery.json']:
        files['experiments/'+name]=OUT/name
    files['kaggle/strong/2025320605_final.csv']=OUT/'strong'/'2025320605_final.csv'
    csv_hash=hashlib.sha256(files['kaggle/strong/2025320605_final.csv'].read_bytes()).hexdigest()
    submissions=json.loads((ROOT/'kaggle_results.json').read_text())['submissions']
    reported=next((row for row in reversed(submissions) if row['sha256']==csv_hash),{})
    manifest={'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
              'files':{name:hashlib.sha256(path.read_bytes()).hexdigest() for name,path in files.items()},
              'excluded':['review text or summaries','datasets','models','feature caches','credentials'],
              'public_kaggle_score':reported.get('public_recall_at_10'),
              'public_score_source':reported.get('source'),'prior_public_score_user_reported':.58747}
    destination=OUT/'strong'/'2025320605_project_bundle.zip'
    with ZipFile(destination,'w',ZIP_DEFLATED,compresslevel=6) as z:
        for name,path in files.items():z.write(path,name)
        z.writestr('MANIFEST.json',json.dumps(manifest,indent=2))
    with ZipFile(destination) as z:
        assert z.testzip() is None
        assert set(z.namelist())==set(files)|{'MANIFEST.json'}
        for name,digest in manifest['files'].items():assert hashlib.sha256(z.read(name)).hexdigest()==digest
    manifest['archive_sha256']=hashlib.sha256(destination.read_bytes()).hexdigest()
    save_json(OUT/'strong_package_manifest.json',manifest)
    print('Strong submission package verified',len(files),'members',destination.stat().st_size,'bytes',flush=True)


if __name__=='__main__':main()
