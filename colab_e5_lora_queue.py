"""Start a reviewed experiment only after the authorized final CSV is committed."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import time
from colab_final_pipeline import lease
from colab_ssh_task import ASSIGNMENTS

root=Path(__file__).resolve().parent
state=root/'output/e5_query_lora_queue'
state.mkdir(parents=True,exist_ok=True)
name,assignment,hardware,_=ASSIGNMENTS['gpu']

def emit(**value):print(json.dumps(value),flush=True)

def main():
    expected=json.loads((root/'output/gpu_colab/e5_lora_stage.json').read_text())
    for filename,digest in expected['sources'].items():
        assert hashlib.sha256((root/filename).read_bytes()).hexdigest()==digest
    marker=state/'launched.json'
    assert not marker.exists()
    with lease(state/'queue.lock'):
        emit(e5_lora_queued=1)
        while True:
            status=subprocess.run([sys.executable,str(root/'colab_transport.py'),'--session',name,'status'],
                                  capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=45)
            assert status.returncode==0 and assignment in status.stdout and 'Hardware: '+hardware in status.stdout
            final=root/'output/nov20_final/receipt.json'
            if final.exists() and 'Status: IDLE' in status.stdout:
                receipt=json.loads(final.read_text())
                csv=root/'output/nov20_final/2025320605_final.csv'
                assert receipt['csv_sha256']==hashlib.sha256(csv.read_bytes()).hexdigest()
                break
            time.sleep(45)
        marker.write_text(json.dumps({'sources':expected['sources'],'initial_csv_sha256':receipt['csv_sha256']}))
        with (state/'backup.log').open('a') as log:
            subprocess.Popen([sys.executable,'-u',str(root/'colab_e5_lora_backup.py')],stdin=subprocess.DEVNULL,
                stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        emit(e5_lora_job_starting=1)
        result=subprocess.run([sys.executable,str(root/'colab_transport.py'),'--session',name,'exec',
            '--timeout','14400','-f',str(root/'colab_e5_query_lora_train.py')],cwd=root)
        emit(e5_lora_cli_exit=int(result.returncode))
        return result.returncode

if __name__=='__main__':
    try:sys.exit(main())
    except Exception:
        emit(e5_lora_queue_error=1)
        sys.exit(1)
