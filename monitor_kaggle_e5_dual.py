"""PM-owned read-only numeric monitoring of the declared private Kaggle kernel."""
from pathlib import Path
import argparse
import json
import re
import subprocess
import time

ROOT = Path(__file__).resolve().parent
KERNEL = 'pure30101/data304-private-e5-dual-20261123'
OUT = ROOT / 'output/kaggle_20261123'


def poll():
    OUT.mkdir(parents=True, exist_ok=True)
    status = subprocess.run(['kaggle', 'kernels', 'status', KERNEL],
                            capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=35)
    logs = subprocess.run(['kaggle', 'kernels', 'logs', KERNEL],
                          capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=35)
    (OUT / 'kernel_status.txt').write_text(status.stdout, encoding='utf-8')
    (OUT / 'kernel_logs.txt').write_text(logs.stdout, encoding='utf-8')
    records = []
    for match in re.finditer(r'\{[^{}\r\n]+\}', logs.stdout):
        try:
            value = json.loads(match.group())
        except json.JSONDecodeError:
            continue
        if value and all(type(x) in (int, float) for x in value.values()):
            records.append(value)
    normalized = status.stdout.upper()
    state = next((s for s in ['COMPLETE', 'ERROR', 'CANCELLED', 'RUNNING', 'QUEUED']
                  if re.search(r'\b' + s + r'\b', normalized)), 'UNKNOWN')
    result = {'time_unix': time.time(), 'state': state,
              'status_command_ok': status.returncode == 0,
              'logs_command_ok': logs.returncode == 0, 'numeric_events': len(records),
              'latest': records[-3:]}
    (OUT / 'monitor.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result), flush=True)
    return state


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--follow', action='store_true')
    args = parser.parse_args()
    while True:
        state = poll()
        if not args.follow or state in ('COMPLETE', 'ERROR', 'CANCELLED'):
            break
        time.sleep(30)
