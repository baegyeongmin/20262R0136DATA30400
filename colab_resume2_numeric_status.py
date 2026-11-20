"""Read only numeric process/progress metadata for the owned resume2 jobs."""
from pathlib import Path
import json,subprocess
import psutil

cpu=Path('/content/final_cpu_20261120')
gpu=Path('/content/final_gpu_20261120')
def read(p):return json.loads(p.read_text()) if p.is_file() else {}
out={'cpu_category_gate':int((cpu/'cpu_resume/category.json').exists()),
     'cpu_full_feature_gate':int(read(cpu/'cpu_resume/cpu_runtime.json').get('reference',{}).get('close',False)),
     'cpu_training_ready':int((cpu/'cpu_resume/training_ready.json').exists()),
     'ltr_complete':int((cpu/'runs/ltr_rebuild_v1/prediction_receipt.json').exists()),
     'nn_complete':int((cpu/'runs/neural_rerank_v1/prediction_receipt.json').exists()),
     'available_ram_mb':psutil.virtual_memory().available//(1<<20)}
transfer=Path('/content/cpu_resume_inbox/training_features.tar.gz')
if transfer.exists():out['training_archive_bytes']=transfer.stat().st_size
review=read(gpu/'runs/e5_review_resume2_v1/progress.json')
if review:
    out['review_completed_queries']=review['completed_queries']
    out['review_test_split']=int(review['split']=='test')
selection=read(gpu/'runs/e5_review_resume2_v1/selection.json')
if selection:
    out['review_accepted']=int(selection['accepted'])
    out['review_best_pool_recall_at_10']=selection['best_pool_recall_at_10']
for log,key in [('ltr_predict.log','ltr_test_feature_rows'),('nn_predict.log','nn_test_scored_rows')]:
    path=cpu/'cpu_resume'/log
    if path.exists():
        for line in path.read_text(errors='replace').splitlines():
            try:v=json.loads(line)
            except ValueError:continue
            if 'context_rows' in v:out[key]=v['context_rows']
            if 'scored_queries' in v:out[key]=v['scored_queries']
manifest=read(gpu/'runs/e5_query_lora_resume2_v1/checkpoint_manifest.json')
for key in ['step','epoch']:
    if type(manifest.get(key)) in (int,float):out['lora_'+key]=manifest[key]
pre=read(gpu/'runs/e5_query_lora_resume2_v1/preflight.json')
for key,value in pre.items():
    if type(value) in (int,float):out['lora_preflight_'+key]=value
r=subprocess.run(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True)
if r.returncode==0:
    fields=r.stdout.strip().split(',')
    out['gpu_used_mb'],out['gpu_utilization_percent']=[int(s.strip()) for s in fields]
print(json.dumps(out,sort_keys=True),flush=True)
