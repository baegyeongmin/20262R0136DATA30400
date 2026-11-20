"""Use verified streaming transfer for the sealed multi-gigabyte feature archive."""
import argparse
from pathlib import Path
import colab_checkpoint_sync as sync

sync.CHECKPOINTS = ('training_features.tar.gz',)
sync.METADATA = ('run.json', 'prepare.json', 'environment.json')
args = argparse.Namespace(session='final-cpu-20261120',
    remote_run='/content/final_cpu_20261120/ltr_feature_backup',
    local_dir=Path(__file__).resolve().parent / 'output' / 'ltr_features_nov20_backup',
    wsl_distro='Ubuntu', colab_bin='/home/pure3/.local/bin/colab', timeout=3600,
    interval=60, last_interval=300, once=False)
if __name__ == '__main__': sync.watch(args)
