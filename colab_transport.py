"""WSL Colab command transport with native argv and redacted service errors."""
import argparse
import os
from pathlib import Path
import re
import subprocess
import sys


def wsl_path(value):
    p = Path(value).resolve()
    if os.name != 'nt':
        return str(p)
    return '/mnt/' + p.drive[0].lower() + '/' + '/'.join(p.parts[1:])


def redact(text):
    text = re.sub(r'((?:colab-runtime-proxy-token|access_token|refresh_token|token|key)=)[^&\s\"\']+',
                  r'\1[REDACTED]', text, flags=re.I)
    return re.sub(r'(Bearer\s+)\S+', r'\1[REDACTED]', text, flags=re.I)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--session', default='final-gpu-20261120')
    p.add_argument('command', choices=['upload','download','exec','ls','status','sessions','stop'])
    p.add_argument('arguments', nargs=argparse.REMAINDER)
    args = p.parse_args()
    values = args.arguments
    if args.command == 'upload':
        values[0] = wsl_path(values[0])
    elif args.command == 'download':
        Path(values[1]).resolve().parent.mkdir(parents=True, exist_ok=True)
        values[1] = wsl_path(values[1])
    elif args.command == 'exec':
        for flag in ('-f','--file'):
            if flag in values:
                i = values.index(flag) + 1
                values[i] = wsl_path(values[i])
    command = ['wsl','-d','Ubuntu','--','/home/pure3/.local/bin/colab',args.command,*values]
    if args.command != 'sessions':
        command.extend(['--session',args.session])
    child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
    for line in child.stdout:
        print(redact(line), end='', flush=True)
    return child.wait()


if __name__ == '__main__':
    sys.exit(main())
