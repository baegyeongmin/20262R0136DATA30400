"""Sequential local workflow; first complete the earlier run_strong pipeline.

An existing frozen selection is preserved. Output/cache must belong to the same
source version and dataset. This script never uploads data or submissions.
"""
import json
import argparse
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def run(*args):
    subprocess.run([sys.executable,*args],cwd=ROOT,check=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--reproduce',action='store_true')
    if parser.parse_args().reproduce:
        if not (ROOT/'cache/active_submission.zip').is_file():
            raise SystemExit('The active cache was deleted by request. Use the existing delivered CSV, or rebuild the full pipeline in a fresh experiment directory.')
        run('reproduce_submission.py');return
    cache=ROOT/'cache';out=ROOT/'output'
    if (out/'cache_purge_receipt.json').exists() and not (cache/'features_expanded_train.npy').exists():
        raise SystemExit('Training and inference caches were explicitly purged. Rebuild the full pipeline in a fresh experiment directory; preserved submission files and evaluation records remain available.')
    if (cache/'active_submission.zip').exists() and not (cache/'features_expanded_train.npy').exists():
        raise SystemExit('Cache is in compact inference-only mode. Use python run_oct28.py --reproduce. '
                         'Further training requires rebuilding intermediates in a fresh experiment directory; preserve frozen output receipts.')
    assert (cache/'features_expanded_train.npy').exists(), 'Complete run_strong first.'
    if not (out/'oct28_frozen_config.json').exists():
        for args in [
            ['next_words.py','--stage','dev'],['next_category.py'],
            ['next_category_features.py','--tag','train'],['next_word_features.py','--tag','train'],
            ['next_rank.py','--stage','dev'],['next_neural.py','--stage','dev'],
            ['phrase_features.py','--tag','train'],['context_rank.py','--stage','dev'],
            ['refined_neural.py','--stage','dev'],['oct28_ensemble.py'],['oct28_select.py']]:run(*args)
    if not (out/'oct28_previous_holdout.json').exists():run('oct28_finish.py','--stage','audit')
    run('next_category_features.py','--tag','test');run('next_word_features.py','--tag','test')
    run('-c',"from next_rank import features; features('test')")
    run('phrase_features.py','--tag','test')
    selected=json.loads((out/'oct28_frozen_config.json').read_text())
    for role,variant in selected['sources'].items():
        if selected['kind']!='meta_cv' and not selected['weights'].get(role,0):continue
        if variant=='expanded':continue  # Original final model was produced by run_strong.
        extension='pt' if 'neural' in variant else 'joblib'
        if (cache/f'ranker_{variant}_final.{extension}').exists():continue
        script={'context':'context_rank.py','next':'next_rank.py',
                'next_neural':'next_neural.py','refined_neural':'refined_neural.py'}[variant]
        run(script,'--stage','refit')
    run('check_next.py')
    run('oct28_finish.py','--stage','finish');run('oct28_finish.py','--stage','replay')
    run('package_oct28.py')


if __name__=='__main__':main()
