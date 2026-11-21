from pathlib import Path
import json,psutil
base=Path('/content/final_cpu_20261120');state=base/'cpu_resume'
inbox=Path('/content/cpu_resume_inbox')
target=inbox/'resume_inputs.tar'
if not target.exists():target.touch()
value={'environment_ready':int((state/'environment_ready.json').exists()),'upload_bytes':target.stat().st_size,
       'ram_available_mb':psutil.virtual_memory().available//(1<<20)}
for name in ['submit_bootstrap','ltr_predict','nn_predict','submit_probe','submit_stage']:
    p=state/(name+'.log')
    if p.exists():
        for line in p.read_text(errors='replace').splitlines():
            try:event=json.loads(line)
            except ValueError:continue
            if isinstance(event,dict):
                value[name]={k:v for k,v in event.items() if isinstance(v,(int,float,bool))}
value['ltr_complete']=int((base/'runs/ltr_rebuild_v1/prediction_receipt.json').exists())
value['nn_complete']=int((base/'runs/neural_rerank_v1/prediction_receipt.json').exists())
error=state/'submit_error.json'
if error.exists():value['bootstrap_error']=json.loads(error.read_text())
value['stage_receipt']=int((state/'stage.json').exists())
value['cache_bytes']=sum(p.stat().st_size for p in (base/'runs/ltr_rebuild_v1/cache').glob('*') if p.is_file())
value['stage_log_bytes']=(state/'submit_stage.log').stat().st_size if (state/'submit_stage.log').exists() else 0
value['install_pins_log_bytes']=(state/'install_final_pins.log').stat().st_size if (state/'install_final_pins.log').exists() else 0
value['processes']=[]
for p in psutil.process_iter(['cmdline']):
    args=p.info['cmdline'] or []
    if any(Path(a).name in {'restore_cpu_resume.py','colab_submit_bootstrap.py','gpu_ltr_rebuild.py','gpu_neural_inference.py'} for a in args):
        try:value['processes'].append({'pid':p.pid,'cpu_seconds':sum(p.cpu_times()[:2]),'rss_mb':p.memory_info().rss//(1<<20)})
        except psutil.Error:pass
print(json.dumps(value,sort_keys=True),flush=True)
