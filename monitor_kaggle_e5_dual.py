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


def stream():
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    OUT.mkdir(parents=True, exist_ok=True)
    seen = 0
    failures_without_progress = 0
    while failures_without_progress < 5:
        seen_before = seen
        try:
            buffer = ''
            for index, event in enumerate(api.kernels_logs_stream(KERNEL)):
                if index < seen:
                    continue
                seen = index + 1
                buffer += event.get('data') or ''
                while '\n' in buffer:
                    line, buffer = buffer.split('\n', 1)
                    for match in re.finditer(r'\{[^{}]+\}', line):
                        try:
                            value = json.loads(match.group())
                        except json.JSONDecodeError:
                            continue
                        if value and all(type(x) in (int, float) for x in value.values()):
                            item = {'kernel': KERNEL, 'time_unix': time.time(), 'event': value}
                            text = json.dumps(item)
                            with (OUT / 'live_numeric.jsonl').open('a', encoding='utf-8') as f:
                                f.write(text + '\n')
                            (OUT / 'live_latest.json').write_text(text, encoding='utf-8')
                            attempted = value.get('attempted')
                            if attempted is None or attempted == 1 or attempted % 10 == 0:
                                print(text, flush=True)
                buffer = buffer[-16384:]
            print('{"stream_finished":1}', flush=True)
            return
        except Exception:
            failures_without_progress = failures_without_progress + 1 if seen == seen_before else 0
            print(json.dumps({'stream_retry': 1,
                              'consecutive_failures_without_progress': failures_without_progress}), flush=True)
            time.sleep(1)
    raise RuntimeError('Numeric stream unavailable')


def poll():
    OUT.mkdir(parents=True, exist_ok=True)
    status = subprocess.run(['kaggle', 'kernels', 'status', KERNEL],
                            capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=35)
    logs = subprocess.run(['kaggle', 'kernels', 'logs', KERNEL],
                          capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=35)
    (OUT / 'kernel_status.txt').write_text(status.stdout, encoding='utf-8')
    (OUT / 'kernel_logs.txt').write_text(logs.stdout, encoding='utf-8')
    records = []
    try:
        blob = json.loads(logs.stdout)
    except json.JSONDecodeError:
        blob = None
    payloads = [str(e.get('data') or '') for e in blob if isinstance(e, dict)] if isinstance(blob, list) else [logs.stdout]
    for payload in payloads:
        for match in re.finditer(r'\{[^{}\r\n]+\}', payload):
            try:
                value = json.loads(match.group())
            except json.JSONDecodeError:
                continue
            if value and all(type(x) in (int, float) for x in value.values()):
                records.append(value)
    normalized = status.stdout.upper()
    state = next((s for s in ['COMPLETE', 'ERROR', 'CANCELLED', 'RUNNING', 'QUEUED']
                  if re.search(r'\b' + s + r'\b', normalized)), 'UNKNOWN')
    result = {'kernel': KERNEL, 'time_unix': time.time(), 'state': state,
              'status_command_ok': status.returncode == 0,
              'logs_command_ok': logs.returncode == 0, 'numeric_events': len(records),
              'latest': records[-3:]}
    if (OUT / 'live_latest.json').exists():
        result['live_latest'] = json.loads((OUT / 'live_latest.json').read_text())
    (OUT / 'monitor.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result), flush=True)
    return state


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--follow', action='store_true')
    parser.add_argument('--stream', action='store_true')
    parser.add_argument('--version', type=int)
    parser.add_argument('--experiment', choices=('dual', 'query', 'large', 'continue'), default='dual')
    args = parser.parse_args()
    if args.experiment == 'query':
        KERNEL = 'pure30101/data304-query-full-20261123'
        OUT = OUT / 'query'
    elif args.experiment == 'large':
        KERNEL = 'pure30101/data304-large-query-20261123'
        OUT = OUT / 'large_query'
    elif args.experiment == 'continue':
        KERNEL = 'pure30101/data304-dual-continue-20261123'
        OUT = OUT / 'dual_continue'
    if args.version is not None:
        if args.version < 1:
            parser.error('version must be positive')
        KERNEL += '/' + str(args.version)
        OUT = OUT / ('version' + str(args.version) + '_monitor')
    if args.stream:
        stream()
        raise SystemExit(0)
    while True:
        state = poll()
        if not args.follow or state in ('COMPLETE', 'ERROR', 'CANCELLED'):
            break
        time.sleep(30)
