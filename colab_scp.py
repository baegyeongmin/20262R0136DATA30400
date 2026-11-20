"""Streaming SCP through the Colab CLI proxy; require an existing assignment."""
import argparse
from pathlib import Path
import subprocess
import sys
from colab_transport import redact, wsl_path
from colab_ssh_task import ASSIGNMENTS

def transfer(surface, direction, local, remote):
    name, assignment, hardware, hosts=ASSIGNMENTS[surface]
    check=subprocess.run(['wsl','-d','Ubuntu','--','/home/pure3/.local/bin/colab','status','--session',name],capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=40)
    if check.returncode or assignment not in check.stdout or ('Hardware: '+hardware) not in check.stdout:
        raise RuntimeError('Existing assignment guard rejected transfer')
    key='/home/pure3/.ssh/mm_colab'
    proxy='/home/pure3/.local/bin/colab ssh --proxy-mode --session '+name+' --identity '+key
    argv=['wsl','-d','Ubuntu','--','scp','-q','-i',key,'-o','BatchMode=yes','-o','IdentitiesOnly=yes',
          '-o','ConnectTimeout=20','-o','StrictHostKeyChecking=accept-new','-o','UserKnownHostsFile='+hosts,
          '-o','ProxyCommand='+proxy]
    local=Path(local).resolve()
    if direction=='download':local.parent.mkdir(parents=True,exist_ok=True)
    pair=[wsl_path(local),'root@colab-runtime:'+remote]
    if direction=='download':pair.reverse()
    result=subprocess.run(argv+pair,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=7200)
    if result.returncode:raise RuntimeError(redact(result.stderr)[-1200:])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('surface',choices=ASSIGNMENTS);p.add_argument('direction',choices=['upload','download'])
    p.add_argument('local',type=Path);p.add_argument('remote')
    a=p.parse_args()
    transfer(a.surface,a.direction,a.local,a.remote)
    print('{"scp_complete":1}',flush=True)

if __name__=='__main__':main()
