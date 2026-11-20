"""Seal completed CPU exports with streaming hashes; never inspect review content."""
from pathlib import Path
import hashlib,json
base=Path('/content/final_cpu_20261120')
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4<<20),b''):h.update(block)
    return h.hexdigest()
runtime=json.loads((base/'cpu_resume/cpu_runtime.json').read_text())
assert runtime['reference']['close'] and runtime['reference']['max_abs_diff']==0
assert (base/'cpu_resume/training_ready.json').is_file()
files={}
for key,name in [('ltr','ltr_rebuild_v1'),('nn','neural_rerank_v1')]:
    run=base/'runs'/name
    proof=json.loads((run/'prediction_receipt.json').read_text())
    assert sha(run/'predictions.csv')==proof['csv_sha256']
    if key=='nn':assert sha(run/'test_scores.npz')==proof['scores_sha256']
    else:assert proof['queries']==19858 and sha(run/'test_scores.npy')==proof['scores_sha256']
    for filename in ['test_scores.npz','prediction_receipt.json']:
        p=run/filename
        files[key+'/'+filename]={'remote':str(p),'size':p.stat().st_size,'sha256':sha(p)}
value={'files':files,'cpu_runtime_sha256':sha(base/'cpu_resume/cpu_runtime.json'),
    'training_ready_sha256':sha(base/'cpu_resume/training_ready.json')}
Path('/content/resume2_cpu_exports.json').write_text(json.dumps(value,indent=2))
print(json.dumps({'completed_cpu_exports_sealed':4}),flush=True)
