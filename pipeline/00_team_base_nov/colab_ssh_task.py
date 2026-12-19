"""Run a helper through SSH only on a verified existing Colab assignment."""
import argparse
from pathlib import Path
import subprocess
import sys
from colab_transport import redact

ASSIGNMENTS = {
    'cpu': ('final-cpu-20261120', 'm-s-use1b8-1hzxcd575i9u5', 'CPU', '/tmp/final_cpu_20261120_known_hosts'),
    'gpu': ('final-gpu-recover-20261120', 'gpu-t4-s-ass1c0-2hq24qfu9jw0k', 'T4', '/tmp/final_gpu_recover_20261120_known_hosts'),
}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('surface', choices=ASSIGNMENTS)
    p.add_argument('script', type=Path)
    a=p.parse_args()
    name, assignment, hardware, hosts=ASSIGNMENTS[a.surface]
    cli=['wsl','-d','Ubuntu','--','/home/pure3/.local/bin/colab']
    check=subprocess.run(cli+['status','--session',name],capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=40)
    if check.returncode or assignment not in check.stdout or ('Hardware: '+hardware) not in check.stdout:
        print('{"assignment_guard_rejected":1}',flush=True)
        return 8
    key='/home/pure3/.ssh/mm_colab'
    proxy='/home/pure3/.local/bin/colab ssh --proxy-mode --session '+name+' --identity '+key
    argv=['wsl','-d','Ubuntu','--','ssh','-T','-i',key,'-o','BatchMode=yes','-o','IdentitiesOnly=yes',
          '-o','ConnectTimeout=20','-o','StrictHostKeyChecking=accept-new','-o','UserKnownHostsFile='+hosts,
          '-o','ProxyCommand='+proxy,'root@colab-runtime','python3','-']
    result=subprocess.run(argv,input=a.script.read_text(encoding='utf-8'),capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=3600)
    print(redact(result.stdout),end='',flush=True)
    if result.returncode:
        print(redact(result.stderr)[-1800:],end='',flush=True)
    return result.returncode

if __name__=='__main__': sys.exit(main())
