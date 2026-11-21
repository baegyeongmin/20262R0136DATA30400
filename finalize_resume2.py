"""Guarded background completion: verified CPU exports -> selected 7/8 fusion CSVs."""
from pathlib import Path
import argparse,csv,hashlib,json,os,shutil,subprocess,sys,tempfile,time
from colab_final_pipeline import lease
from colab_active_runtime import runtime

ROOT=Path(__file__).resolve().parent
STATE=ROOT/'output/finalize_resume2'
ACTIVE={'session':'final-submit-20261121','assignment_id':'m-s-usw1b9-36f1a9ct64lm1','hardware':'CPU'}
N=19858

def emit(**v):print(json.dumps(v,sort_keys=True),flush=True)
def read(p):return json.loads(p.read_text())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()
def atomic(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(v,indent=2)+'\n');os.replace(tmp,p)
def guard():
    assert read(ROOT/'output/gpu_colab/active_gpu.json')==ACTIVE
    runtime() # actual assignment+T4 check; never creates or allocates
def remote(command,args,timeout=180):
    return subprocess.run([sys.executable,str(ROOT/'colab_transport.py'),'--session',ACTIVE['session'],command,*args],
        cwd=ROOT,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=timeout)
def fetch(source,target,record=None):
    target.parent.mkdir(parents=True,exist_ok=True)
    if record and target.exists() and target.stat().st_size==record['size'] and sha(target)==record['sha256']:return True
    tmp=target.with_name(target.name+'.incoming')
    result=remote('download',[source,str(tmp)],900)
    if result.returncode:return False
    if record:assert tmp.stat().st_size==record['size'] and sha(tmp)==record['sha256']
    else:read(tmp)
    os.replace(tmp,target);return True
def score(engine,run,addition=False):
    if (run/'prediction_receipt.json').exists():return
    scores=STATE/'cpu'
    args=[sys.executable,str(ROOT/engine),'--data-dir',str(ROOT.parent/'project_release/project_release'),
        '--pool-run',str(ROOT/'gpu_runs/postrank_nov20_v1'),'--words-run',str(ROOT/'gpu_runs/words_nov20_v1'),
        '--category-run',str(ROOT/'gpu_runs/category_nov19_v1'),'--run-dir',str(run),
        '--ce-scores',str(ROOT/'output/swc200_resume2_backup/test_scores.npz'),
        '--ltr-scores',str(scores/'nn/test_scores.npz'),'--tree-scores',str(scores/'ltr/test_scores.npz'),
        '--e5-scores',str(ROOT/'output/gpu_colab/e5_test_pool_scores.npz')]
    if addition:args+=['--addition-scores',str(ROOT/'output/e5_query_lora_resume2_backup/test_e5_lora_pool_scores.npz')]
    result=subprocess.run(args+['test'],cwd=ROOT,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=1800)
    (STATE/(engine+'.log')).write_text(result.stdout+'\n'+result.stderr)
    assert result.returncode==0
def validate_contract(path,catalog,rows):
    valid={str(r['item_id']) for r in catalog}
    with path.open(encoding='utf-8',newline='') as f:
        reader=csv.reader(f);assert next(reader)==['query_id']+[f'item_id_{i}' for i in range(1,11)]
        count=0
        for count,row in enumerate(reader,1):
            assert count<=len(rows) and len(row)==11 and row[0]==str(rows[count-1]['query_id'])
            assert len(set(row[1:]))==10 and all(p in valid for p in row[1:])
        assert count==len(rows)
def publish(run,exports):
    recipe=read(run/'recipe.json');proof=read(run/'prediction_receipt.json')
    source=run/'2025320605_final.csv'
    assert recipe['accepted'] and recipe['dev_recall_at_10']==.711
    assert proof['csv_sha256']==sha(source) and proof['gold_used'] is False and proof['audit_used'] is False
    data=ROOT.parent/'project_release/project_release'
    catalog=read(data/'catalog.json');queries=read(data/'test_queries.json')
    assert len(catalog)==50000 and len(queries)==N
    validate_contract(source,catalog,queries)
    out=ROOT/'output/nov20_final_resume2';out.mkdir(exist_ok=True)
    dest=out/source.name
    if dest.exists():assert sha(dest)==proof['csv_sha256']
    else:
        tmp=dest.with_name(dest.name+'.tmp');shutil.copyfile(source,tmp)
        assert sha(tmp)==proof['csv_sha256'];os.replace(tmp,dest)
    atomic(out/'receipt.json',{'csv_sha256':sha(dest),'rows':N,'items_per_row':10,
        'dev_recall_at_10':.711,'selection_biased_dev':True,'kaggle_measured':False,
        'recipe_sha256':sha(run/'recipe.json'),'prediction_receipt_sha256':sha(run/'prediction_receipt.json'),
        'recipe_fingerprint':recipe['fingerprint'],'cpu_exports':exports,'gold_used':False,'audit_used':False})
    atomic(STATE/'completed.json',{'csv_sha256':sha(dest),'rows':N,'completed_at':time.time()})
    emit(final_csv_published=1,rows=N,dev_recall_at_10=.711)
def main():
    STATE.mkdir(parents=True,exist_ok=True)
    with lease(STATE/'driver.lock'):
        atomic(STATE/'host_pid.json',{'pid':os.getpid()})
        if (STATE/'completed.json').exists():emit(already_complete=1);return
        while not (STATE/'STOP').exists():
            guard()
            ready=[]
            for key,name in [('ltr','ltr_rebuild_v1'),('nn','neural_rerank_v1')]:
                target=STATE/'ready'/(key+'.json')
                ready.append(fetch('/content/final_cpu_20261120/runs/'+name+'/prediction_receipt.json',target))
            emit(waiting_ltr=int(not ready[0]),waiting_nn=int(not ready[1]))
            if all(ready):break
            time.sleep(120)
        if (STATE/'STOP').exists():emit(stop_requested=1);return
        guard()
        result=subprocess.run([sys.executable,str(ROOT/'colab_active_runtime.py'),'ssh',
            str(ROOT/'colab_resume2_cpu_exports.py')],cwd=ROOT,capture_output=True,text=True,
            encoding='utf-8',errors='replace',timeout=180)
        assert result.returncode==0
        manifest=STATE/'cpu_exports.json'
        assert fetch('/content/resume2_cpu_exports.json',manifest)
        exports=read(manifest)
        for name,record in exports['files'].items():
            assert Path(name).parts[0] in ['ltr','nn'] and '..' not in Path(name).parts
            assert fetch(record['remote'],STATE/'cpu'/name,record)
        score('gpu_seven_fusion.py',ROOT/'gpu_runs/seven_nn_original_tree_v1')
        score('gpu_eight_lora_fusion.py',ROOT/'gpu_runs/eight_lora_resume2_v1',True)
        publish(ROOT/'gpu_runs/eight_lora_resume2_v1',exports)
def self_test():
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'a.csv';rows=[{'query_id':'q'}];catalog=[{'item_id':str(i)} for i in range(10)]
        p.write_text('query_id,'+','.join(f'item_id_{i}' for i in range(1,11))+'\nq,'+','.join(str(i) for i in range(10))+'\n')
        validate_contract(p,catalog,rows)
        p.write_text(p.read_text().replace(',9\n',',8\n'))
        try:validate_contract(p,catalog,rows)
        except AssertionError:pass
        else:raise AssertionError('Duplicate accepted')
    emit(self_test_passed=1,checks=2)
if __name__=='__main__':
    try:
        if '--self-test' in sys.argv:self_test()
        else:main()
    except Exception as error:
        atomic(STATE/'error.json',{'type':type(error).__name__,'time':time.time()})
        emit(finalizer_error=1);sys.exit(1)
