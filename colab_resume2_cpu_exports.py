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
training_ready=base/'cpu_resume/training_ready.json'
deployment=base/'runs/neural_rerank_v1/deployment_ready.json'
attestation=base/'runs/neural_rerank_v1/inference_attestation.json'
if not training_ready.is_file():
    ready=json.loads(deployment.read_text());attested=json.loads(attestation.read_text())
    assert ready['model_forward_probe_rows']==64 and ready['score_max_abs_diff']==0
    assert ready['training_array_bytes_verified'] is False and ready['refit'] is False
    assert attested['model_forward_on_test_features'] is True
    assert attested['training_array_bytes_verified'] is False and attested['normalization_refitted'] is False
files={}
for key,name in [('ltr','ltr_rebuild_v1'),('nn','neural_rerank_v1')]:
    run=base/'runs'/name
    proof=json.loads((run/'prediction_receipt.json').read_text())
    assert sha(run/'predictions.csv')==proof['csv_sha256']
    if key=='nn':assert sha(run/'test_scores.npz')==proof['scores_sha256']
    else:assert proof['queries']==19858 and sha(run/'test_scores.npy')==proof['scores_sha256']
    extra=(['run.json','prepare.json','selection.json','ranker.txt','alignment.npz','dev_scores.npz']
        if key=='ltr' else ['run.json','selection.json','best.pt','normalization.npz','dev_scores.npz'])
    if key=='nn' and not training_ready.is_file():extra+=['deployment_ready.json','inference_attestation.json']
    for filename in ['test_scores.npz','prediction_receipt.json',*extra]:
        p=run/filename
        files[key+'/'+filename]={'remote':str(p),'size':p.stat().st_size,'sha256':sha(p)}
value={'files':files,'cpu_runtime_sha256':sha(base/'cpu_resume/cpu_runtime.json')}
if training_ready.is_file():value['training_ready_sha256']=sha(training_ready)
else:value.update(training_array_bytes_verified=False,deployment_ready_sha256=sha(deployment),
    nn_inference_attestation_sha256=sha(attestation),model_forward_probe_rows=64,score_max_abs_diff=0)
Path('/content/resume2_cpu_exports.json').write_text(json.dumps(value,indent=2))
print(json.dumps({'completed_cpu_exports_sealed':len(files)}),flush=True)
