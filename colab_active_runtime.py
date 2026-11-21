"""Guarded SSH/SCP for the explicitly recorded replacement T4; no allocation."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from colab_transport import wsl_path,redact

ROOT=Path(__file__).resolve().parent

def runtime():
    value=json.loads((ROOT/'output/gpu_colab/active_gpu.json').read_text())
    cli=['wsl','-d','Ubuntu','--','/home/pure3/.local/bin/colab']
    r=subprocess.run(cli+['status','--session',value['session']],capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=40)
    assert r.returncode==0 and value['assignment_id'] in r.stdout and 'Hardware: '+value['hardware'] in r.stdout
    key='/home/pure3/.ssh/mm_colab'
    proxy='/home/pure3/.local/bin/colab ssh --proxy-mode --session '+value['session']+' --identity '+key
    control='/tmp/colab_owned_'+hashlib.sha256(value['assignment_id'].encode()).hexdigest()[:12]+'_%r_%h_%p'
    options=['-i',key,'-o','BatchMode=yes','-o','IdentitiesOnly=yes','-o','ConnectTimeout=20',
             '-o','ControlMaster=auto','-o','ControlPersist=120','-o','ControlPath='+control,
             '-o','StrictHostKeyChecking=accept-new','-o','UserKnownHostsFile=/tmp/colab_known_'+hashlib.sha256(value['assignment_id'].encode()).hexdigest()[:12],
             '-o','ProxyCommand='+proxy]
    return options

def ssh(script):
    r=subprocess.run(['wsl','-d','Ubuntu','--','ssh','-T',*runtime(),'root@colab-runtime','python3','-'],
        input=Path(script).read_text(encoding='utf-8'),capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=7200)
    print(redact(r.stdout),end='',flush=True)
    if r.returncode:print(redact(r.stderr)[-1800:],end='',flush=True)
    return r.returncode

def scp(direction,local,remote):
    local=Path(local).resolve()
    if direction=='download':local.parent.mkdir(parents=True,exist_ok=True)
    pair=[wsl_path(local),'root@colab-runtime:'+remote]
    if direction=='download':pair.reverse()
    r=subprocess.run(['wsl','-d','Ubuntu','--','scp','-q',*runtime(),*pair],capture_output=True,text=True,
        encoding='utf-8',errors='replace',timeout=7200)
    if r.returncode:print(redact(r.stderr)[-1800:],end='',flush=True)
    else:print('{"active_runtime_transfer_complete":1}',flush=True)
    return r.returncode

def resume_upload(local,remote):
    """Resume the same immutable source; callers must verify the full remote SHA."""
    local=Path(local).resolve()
    assert local.is_file() and remote.startswith('/content/') and not any(c in remote for c in '\r\n"')
    source=wsl_path(local)
    assert not any(c in source for c in '\r\n"')
    with tempfile.TemporaryDirectory(prefix='colab_sftp_resume_') as temp:
        batch=Path(temp)/'batch.txt'
        batch.write_text('reput -a "'+source+'" "'+remote+'"\n',encoding='utf-8',newline='\n')
        r=subprocess.run(['wsl','-d','Ubuntu','--','sftp','-q','-b',wsl_path(batch),*runtime(),
            'root@colab-runtime'],capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=7200)
    if r.returncode:print(redact(r.stderr)[-1800:],end='',flush=True)
    else:print('{"resumable_transfer_complete":1}',flush=True)
    return r.returncode

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['ssh','upload','download','resume-upload']);p.add_argument('local',type=Path);p.add_argument('remote',nargs='?')
    a=p.parse_args()
    if a.command=='ssh':return ssh(a.local)
    if a.command=='resume-upload':return resume_upload(a.local,a.remote)
    return scp(a.command,a.local,a.remote)

if __name__=='__main__':
    try:sys.exit(main())
    except Exception:
        print('{"active_runtime_error":1}',flush=True);sys.exit(1)
