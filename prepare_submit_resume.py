"""Pack only recovery inputs for the explicitly resumed final inference."""
from pathlib import Path
import hashlib,json,tarfile
import restore_cpu_resume as r

root=Path(__file__).resolve().parent
out=root/'output/submit_20261121';out.mkdir(exist_ok=True)
with tarfile.open(root/'output/ltr_recovery_scp/ranker.tar.gz') as t:
    member=next(m for m in t if m.name.endswith('/run.json'))
    run=json.load(t.extractfile(member))
sources=dict(run['code'],**r.NN_SOURCES)
for name in ['restore_cpu_resume.py','colab_cpu_batch_probe.py','gpu_neural_inference.py']:
    sources[name]=r.sha256(root/name)
files={f'inbox/{n}':root/n for n in sources}
for name,source in {
    'ranker.tar.gz':'output/ltr_recovery_scp/ranker.tar.gz',
    'pause_recovery.tar.gz':'output/pause_20261120/pause_recovery.tar.gz',
    'fold_proofs.tar':'output/cpu_resume_20261120/fold_proofs.tar',
    'fold_proofs.json':'output/cpu_resume_20261120/fold_proofs.json',
    'words3_transfer.json':'output/cpu_nov20_transfer/words3_transfer.json',
    'cpu_state.tar.gz':'output/cpu_resume_20261120/cpu_state.tar.gz',
    'cpu_state.json':'output/cpu_resume_20261120/cpu_state.json',
    'reference_dev32.npy':'output/cpu_resume_20261120/reference_dev32.npy',
    'final_gpu_input.zip':'output/gpu_colab/final_gpu_input.zip'}.items():
    files['inbox/'+name]=root/source
for p in sorted((root/'output/cpu_nov20_transfer').glob('words3_private.part*')):
    files['inbox/'+p.name]=p
for name,digest in sources.items():assert r.sha256(root/name)==digest
manifest={n:{'size':p.stat().st_size,'sha256':r.sha256(p)} for n,p in files.items()}
archive=out/'resume_inputs.tar'
with tarfile.open(archive,'w') as t:
    for name,p in files.items():t.add(p,arcname=name,recursive=False)
receipt={'files':manifest,'archive_size':archive.stat().st_size,'archive_sha256':r.sha256(archive)}
(out/'resume_inputs.json').write_text(json.dumps(receipt,indent=2))
print(json.dumps({'resume_files':len(files),'resume_bytes':receipt['archive_size'],'source_files':len(sources)}))
