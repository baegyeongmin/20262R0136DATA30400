"""Mirror immutable CPU fold/ranker archives using the tested verified transport."""
import argparse
from pathlib import Path
import colab_checkpoint_sync as sync

sync.CHECKPOINTS = tuple('archives/fold_%d.tar.gz' % i for i in range(4)) + ('archives/ranker.tar.gz',)
sync.METADATA = ('run.json', 'environment.json', 'prepare.json', 'selection.json', 'prediction_receipt.json')
args = argparse.Namespace(session='final-cpu-20261120',
    remote_run='/content/final_cpu_20261120/ltr_logs',
    local_dir=Path(__file__).resolve().parent / 'output' / 'ltr_cpu_nov20_backup',
    wsl_distro='Ubuntu', colab_bin='/home/pure3/.local/bin/colab', timeout=900,
    interval=60, last_interval=300, once=False)
if __name__ == '__main__':
    sync.watch(args)
