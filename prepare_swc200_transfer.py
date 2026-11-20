"""Package the already verified two-split shortlist and frozen scorer sources."""
from pathlib import Path
import argparse
import hashlib
import json
import tarfile
import gpu_postrank as gp

ROOT = Path(__file__).resolve().parent
run = ROOT / 'gpu_runs' / 'postrank_swc200_nov20_v1'
args = argparse.Namespace(data_dir=ROOT.parent / 'project_release' / 'project_release', run_dir=run)
for split in ('dev', 'test'): gp.load_pool(args, split)
out = ROOT / 'output' / 'gpu_colab' / 'swc200_stage.tar.gz'
assert not out.exists()
with tarfile.open(out, 'w:gz', compresslevel=1) as bundle:
    for name in ['pool.json', 'pool_dev.npz', 'pool_test.npz']:
        bundle.add(run / name, arcname='runs/postrank_swc200_nov20_v1/' + name)
    for name in ['gpu_postrank.py', 'gpu_words.py', 'gpu_category.py', 'colab_score_archiver.py']:
        bundle.add(ROOT / name, arcname='source/' + name)
receipt = {'sha256': hashlib.sha256(out.read_bytes()).hexdigest(), 'size': out.stat().st_size}
(out.parent / 'swc200_stage.json').write_text(json.dumps(receipt, indent=2))
print(json.dumps({'swc200_transfer_ready': 1, 'bytes': receipt['size']}), flush=True)
