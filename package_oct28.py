"""Hash-verified allowlisted source/numeric-record/submission archive."""
import hashlib
import json
import subprocess
from zipfile import ZipFile,ZIP_DEFLATED
from common import ROOT,OUT,save_json
from package_submission import SOURCES

ADDITIONS=[
    'improve.py','consensus.py','ensemble.py','audit_improvements.py','package_improvements.py',
    'run_improvements.sh','run_improvements.ps1','kaggle_results.json','learned_words.py','word_crossfit.py',
    'crossfit_rank.py','expanded_rank.py','strong_select.py','strong_validate.py','package_strong.py',
    'run_strong.sh','run_strong.ps1','next_words.py','next_word_features.py','next_category.py',
    'next_category_features.py','next_category_rank.py','next_rank.py','next_neural.py','fixed_words.py',
    'phrase_features.py','context_features.py','context_rank.py','refined_neural.py','density_probe.py',
    'oct28_ensemble.py','oct28_select.py','oct28_finish.py','check_next.py','run_oct28.py',
    'package_oct28.py','OCT28_EXPERIMENTS.md','compact_cache.py','reproduce_submission.py','manage_cache.ps1']
RECEIPTS=[
    'next_words_dev_metrics.json','next_category_dev_metrics.json','next_category_fold_manifest.json',
    'next_word_fold_manifest.json','next_rank_dev_metrics.json','next_category_rank_dev_metrics.json',
    'next_neural_dev_metrics.json','fixed_words_dev_metrics.json','context_rank_dev_metrics.json',
    'refined_neural_dev_metrics.json','density_probe_dev_metrics.json','oct28_sources.json',
    'oct28_dev_metrics.json','oct28_meta_folds.json','oct28_score_blend_trials.json',
    'oct28_frozen_config.json','oct28_previous_holdout.json','oct28_verification.json',
    'oct28_delivery.json','oct28_audit.json','compact_cache_build.json','compact_reproduction.json','cache_cleanup_receipt.json','cache_purge_receipt.json']


def main():
    audit=json.loads((OUT/'oct28_audit.json').read_text());assert audit['all_predictions_replayed']==19858
    files={f'20262R0136DATA30400/{name}':ROOT/name for name in SOURCES+ADDITIONS}
    # Optional development-only ablations need not be rerun for reproduction.
    files.update({f'experiments/{name}':OUT/name for name in RECEIPTS if (OUT/name).exists()})
    path=OUT/'oct28'/'2025320605_final.csv';files['kaggle/oct28/2025320605_final.csv']=path
    assert hashlib.sha256(path.read_bytes()).hexdigest()==audit['sha256']
    submissions=json.loads((ROOT/'kaggle_results.json').read_text())['submissions']
    reported=next((row for row in reversed(submissions) if row['sha256']==audit['sha256']),{})
    manifest={'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'files':{name:hashlib.sha256(p.read_bytes()).hexdigest() for name,p in files.items()},
        'excluded':['review text and summaries','datasets','vocabulary','models','feature caches','credentials'],
        'public_kaggle_score':reported.get('public_recall_at_10'),'public_score_source':reported.get('source'),
        'previous_public_score_user_reported':.63128,'target_public_score':.7,
        'new_csv_sha256':audit['sha256'],'all_predictions_replayed':19858}
    destination=OUT/'oct28'/'2025320605_project_bundle.zip'
    with ZipFile(destination,'w',ZIP_DEFLATED,compresslevel=6) as z:
        for name,p in files.items():z.write(p,name)
        z.writestr('MANIFEST.json',json.dumps(manifest,indent=2))
    with ZipFile(destination) as z:
        assert z.testzip() is None and set(z.namelist())==set(files)|{'MANIFEST.json'}
        for name,digest in manifest['files'].items():assert hashlib.sha256(z.read(name)).hexdigest()==digest
    manifest['archive_sha256']=hashlib.sha256(destination.read_bytes()).hexdigest()
    save_json(OUT/'oct28_package_manifest.json',manifest)
    print('Verified October 28 package',len(files),'members',destination.stat().st_size,'bytes',flush=True)


if __name__=='__main__':main()
