"""Check source-history delivery without ever printing secret-looking bytes."""
from pathlib import Path
import json
import re
import subprocess
root=Path(__file__).resolve().parent
tracked=subprocess.check_output(['git','ls-files','-z'],cwd=root).decode('utf-8').split('\0')
blocked={'catalog.json','train_gold.json','test_queries.json','.env','id_rsa','id_ed25519'}
patterns=[re.compile(rb'gh[pousr]_[A-Za-z0-9]{30,}'),re.compile(rb'hf_[A-Za-z0-9]{30,}'),
          re.compile(rb'sk-[A-Za-z0-9_-]{30,}'),re.compile(rb'-----BEGIN (?:RSA |OPENSSH )?PRIVATE KEY-----')]
violations=[]
for name in filter(None,tracked):
    p=root/name
    if p.name in blocked or p.suffix.lower() in {'.pem','.key','.pt','.joblib','.safetensors'}:
        violations.append(name);continue
    if p.is_file() and p.stat().st_size<10*1024**2:
        data=p.read_bytes()
        if any(pattern.search(data) for pattern in patterns):violations.append(name)
raw=subprocess.check_output(['git','cat-file','--batch-all-objects','--batch-check=%(objecttype) %(objectsize)'],cwd=root).decode()
large=[int(line.split()[1]) for line in raw.splitlines() if line.startswith('blob ') and int(line.split()[1])>5*1024**2]
print(json.dumps({'tracked_files':len([n for n in tracked if n]),'blocked_files':len(violations),
                  'history_blobs_over_5mb':len(large),'commits':int(subprocess.check_output(['git','rev-list','--count','HEAD'],cwd=root))}))
if violations:print(json.dumps({'blocked_paths':violations}))
assert not violations and not large
