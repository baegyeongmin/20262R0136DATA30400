"""Mirror small query-LoRA checkpoints and accepted exports through the CLI."""
import argparse
from pathlib import Path
import colab_checkpoint_sync as sync
sync.CHECKPOINTS=('checkpoints/best.pt','checkpoints/last.pt','adapter_best.pt',
                 'dev_e5_lora_pool_scores.npz','test_e5_lora_pool_scores.npz')
sync.METADATA=('selection.json','preflight.json')
args=argparse.Namespace(session='final-gpu-recover-20261120',
    remote_run='/content/final_gpu_20261120/runs/e5_query_lora_v1',
    local_dir=Path(__file__).resolve().parent/'output/e5_query_lora_backup',
    wsl_distro='Ubuntu',colab_bin='/home/pure3/.local/bin/colab',timeout=900,interval=60,last_interval=300,once=False)
if __name__=='__main__':sync.watch(args)
