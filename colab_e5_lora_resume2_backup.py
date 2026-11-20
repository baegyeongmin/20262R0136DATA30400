"""NEW guarded resume2 query-LoRA backup; old wrappers/runs remain untouched.

    python colab_e5_lora_resume2_backup.py [--once]
    python colab_e5_lora_resume2_backup.py self-test

Every file operation checks active_gpu.json and actual current assignment+T4.
File ls/download work while kernel busy; never execs, allocates or stops a VM.
The unchanged streaming mirror validates manifest SHA/size and atomically replaces
local files; best every60s, last at most300s only when changed. Missing entries
are skipped. No raw service output or model contents are printed.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import sys

sys.dont_write_bytecode=True
import colab_checkpoint_sync as sync
import colab_e5_lora_resume2_queue as queue

CHECKPOINTS=("checkpoints/best.pt","checkpoints/last.pt","adapter_best.pt",
             "dev_e5_lora_pool_scores.npz","test_e5_lora_pool_scores.npz")
METADATA=("selection.json","preflight.json")


def watch(args,runner=None):
    active=queue.runtime(args.active_gpu)
    previous_constants=sync.CHECKPOINTS,sync.METADATA
    sync.CHECKPOINTS=CHECKPOINTS; sync.METADATA=METADATA
    original=sync.Transport
    class Guarded(original):
        def call(self,command,*arguments):
            try: queue.Transport(args,runner).guard()  # busy is allowed for file backups
            except queue.Error as e:
                if e.code==3: raise sync.SyncError(3)
                raise
            return super().call(command,*arguments)
    sync.Transport=Guarded
    values=argparse.Namespace(session=active["session"],remote_run=queue.BASE+"/runs/e5_query_lora_resume2_v1",
        local_dir=args.local_dir,wsl_distro="Ubuntu",colab_bin="/home/pure3/.local/bin/colab",
        timeout=900.,interval=60.,last_interval=300.,once=args.once)
    try: return sync.watch(values)
    finally:
        sync.Transport=original
        sync.CHECKPOINTS,sync.METADATA=previous_constants


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",nargs="?",choices=("watch","self-test"),default="watch")
    p.add_argument("--active-gpu",type=Path,default=queue.ROOT/"output/gpu_colab/active_gpu.json")
    p.add_argument("--local-dir",type=Path,default=queue.ROOT/"output/e5_query_lora_resume2_backup")
    p.add_argument("--once",action="store_true")
    try:
        args=p.parse_args(argv)
        if args.command=="self-test": return queue.self_test()
        args.active_gpu=args.active_gpu.resolve(); args.local_dir=args.local_dir.resolve()
        return watch(args)
    except queue.Error as e: code=e.code
    except sync.SessionGone: queue.emit(session_gone=1); return 0
    except KeyboardInterrupt: queue.emit(interrupted=1); return 130
    except Exception: code=1
    queue.emit(error_code=code); return code


if __name__=="__main__": sys.exit(main())
