"""Stage verified postrank dev pool and exact source for the existing GPU VM."""
from pathlib import Path
import argparse
import json
import tarfile
import gpu_postrank as gp

ROOT = Path(__file__).resolve().parent
args = argparse.Namespace(data_dir=ROOT.parent / 'project_release' / 'project_release',
                          run_dir=ROOT / 'gpu_runs' / 'postrank_nov20_v1')
meta, arrays = gp.load_pool(args, 'dev')
target = ROOT / 'output' / 'gpu_colab' / 'postrank_dev_stage.tar.gz'
assert not target.exists()
with tarfile.open(target, 'w:gz', compresslevel=1) as out:
    for name in ['gpu_postrank.py', 'gpu_words.py', 'gpu_category.py']:
        out.add(ROOT / name, arcname='source/' + name)
    for name in ['pool.json', 'pool_dev.npz']:
        out.add(args.run_dir / name, arcname='runs/postrank_nov20_v1/' + name)
receipt = {'sha256': gp.digest(target), 'size': target.stat().st_size,
           'pool_fingerprint': meta['fingerprint'], 'private_derived_artifacts': True,
           'raw_datasets_included': False}
target.with_suffix('.receipt.json').write_text(json.dumps(receipt, indent=2))
print(json.dumps({'postrank_stage_ready': 1, 'bytes': receipt['size']}), flush=True)
