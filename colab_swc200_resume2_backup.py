"""Mirror score progress so GPU recovery resumes completed shards."""
import argparse
from pathlib import Path
import colab_checkpoint_sync as sync

sync.CHECKPOINTS = tuple('%s_%03d.tar.gz' % (s, i)
    for s, count in [('dev', 4), ('test', 39)] for i in range(count)) + ('dev_scores.npz', 'test_scores.npz')
sync.METADATA = ('dev_scores.json', 'test_scores.json')
args = argparse.Namespace(session='final-gpu-resume2-20261120',
    remote_run='/content/final_gpu_20261120/runs/postrank_swc200_nov20_v1/score_archive',
    local_dir=Path(__file__).resolve().parent / 'output' / 'swc200_resume2_backup',
    wsl_distro='Ubuntu', colab_bin='/home/pure3/.local/bin/colab', timeout=900,
    interval=60, last_interval=300, once=False)
if __name__ == '__main__': sync.watch(args)
