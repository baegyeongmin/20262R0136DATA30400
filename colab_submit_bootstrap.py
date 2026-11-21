"""Restore pinned inference state, verify exact probes, run original test math."""
from pathlib import Path
import argparse,hashlib,json,os,shutil,subprocess,sys,tarfile,time,zipfile

BASE=Path('/content/final_cpu_20261120')
INBOX=Path('/content/cpu_resume_inbox')
STATE=BASE/'cpu_resume'
PYTHON=BASE/'exact_cpu_venv/bin/python'
FLAGS={'NPY_DISABLE_CPU_FEATURES':'X86_V4','OPENBLAS_CORETYPE':'Haswell','MKL_CBWR':'AVX2',
       'ATEN_CPU_CAPABILITY':'avx2','DNNL_MAX_CPU_ISA':'AVX2','CUDA_VISIBLE_DEVICES':'',
       'OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2','MKL_NUM_THREADS':'2',
       'PYTHONDONTWRITEBYTECODE':'1','USE_TF':'0','TOKENIZERS_PARALLELISM':'false'}

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(p.read_text())
def save(p,v):p.write_text(json.dumps(v,indent=2,sort_keys=True))
def emit(**v):print(json.dumps(v,sort_keys=True),flush=True)
def call(args,log=None):
    if log:
        with log.open('w') as f:subprocess.run(args,env=dict(os.environ,**FLAGS),stdout=f,stderr=subprocess.STDOUT,check=True)
    else:subprocess.run(args,env=dict(os.environ,**FLAGS),check=True)

def phase():
    sys.path.insert(0,str(INBOX));sys.path.insert(0,str(BASE/'source'))
    import colab_cpu_batch_probe as bp
    import restore_cpu_resume as recovery
    args=argparse.Namespace(base=BASE,inbox=INBOX,gpu_base=Path('/content/final_gpu_20261120'),
                           helper=INBOX/'restore_cpu_resume.py')
    runtime=STATE/'submit_runtime.json'
    call([str(PYTHON),'-c',bp.RUNTIME,str(runtime)])
    assert bp.runtime_ok(read(runtime))
    cache_before=bp.index_receipt(BASE)
    if not ((STATE/'cpu_runtime.json').is_file() and (STATE/'probe/dev/features.npy').is_file()):
        bp.child(args)
    comparison=bp.compare_reference(STATE/'probe/dev/features.npy',INBOX/'reference_dev32.npy')
    assert comparison['close'] and comparison['max_abs_diff']==0 and bp.index_receipt(BASE)==cache_before
    save(STATE/'cpu_runtime.json',{'reference':comparison,'runtime':read(runtime),
        'interpreter':str(PYTHON),'environment_flags':FLAGS,'probe_batch_queries':256,
        'restored_state_sha256':sha(INBOX/'cpu_state.tar.gz'),'category_gate':read(STATE/'category.json')})
    emit(exact_feature_gate=1,probe_rows=32,feature_columns=312)

    import numpy as np
    import gpu_neural_inference as deployment
    gn=deployment.gn
    opts=argparse.Namespace(ltr_run=BASE/'runs/ltr_rebuild_v1',data_dir=(BASE/'data').resolve())
    bundle,ltr_selected,folds=deployment.metadata(opts)
    nn=BASE/'runs/neural_rerank_v1';selected=read(nn/'selection.json')
    gn.atomic_json(nn/'run.json',{'source':bundle['source'],'config':selected['config']})
    best=gn.load_checkpoint(nn/'best.pt',bundle['source'],selected['config'])
    assert gn.digest(nn/'best.pt')==selected['best_sha256']
    reference=INBOX/'reference_dev64.npy'
    assert sha(reference)=='bdfa3d5b4593e135b099a416826e91b7103cb156cdd1d3c696b03e6ecddfb2dc'
    gn.seed_all();model=gn.Ranker(gn.WIDTH);model.load_state_dict(best['chosen_state_dict'],strict=True)
    features=np.load(reference,allow_pickle=False)
    raw=gn.network_scores(model,features,best['mean'],best['std'],selected['config']['eval_batch_size'])
    with np.load(opts.ltr_run/'dev_scores.npz',allow_pickle=False) as z:base=z['scores'][:64]
    actual=gn.combine(base,raw,best['state']['best'])
    with np.load(nn/'dev_scores.npz',allow_pickle=False) as z:expected=z['scores'][:64]
    diff=float(np.max(np.abs(actual-expected)))
    assert diff==0 and np.array_equal(gn.ranks(actual),gn.ranks(expected))
    gn.atomic_json(nn/'deployment_ready.json',{'model_forward_probe_rows':64,'score_max_abs_diff':diff,
        'reference_features_sha256':sha(reference),'selected_model_sha256':sha(nn/'best.pt'),
        'normalization_sha256':sha(nn/'normalization.npz'),'training_array_bytes_verified':False,
        'training_array_expected_hashes':bundle['source']['artifacts'],
        'training_provenance_attested_by_pinned_checkpoint':True,'refit':False,'audit_scored':False})
    emit(nn_forward_parity=1,probe_rows=64,score_max_abs_diff=diff)
    del model,features,raw,base,actual,expected,best,bundle
    import gc;gc.collect()

    source=BASE/'source'
    call([str(PYTHON),'-u',str(source/'gpu_ltr_rebuild.py'),'--data-dir',str(BASE/'data'),
          '--words-run',str(BASE/'runs/words_nov20_v1'),'--run-dir',str(BASE/'runs/ltr_rebuild_v1'),
          '--memory-gb','9','predict'],STATE/'ltr_predict.log')
    emit(ltr_prediction_complete=1)
    call([str(PYTHON),'-u',str(source/'gpu_neural_inference.py'),'--data-dir',str((BASE/'data').resolve()),
          '--ltr-run',str(BASE/'runs/ltr_rebuild_v1'),'--run-dir',str(nn),'--memory-gb','9','predict'],
         STATE/'nn_predict.log')
    emit(nn_prediction_complete=1)

def worker():
    manifest=read(INBOX/'resume_inputs.json');archive=INBOX/'resume_inputs.tar'
    while not ((STATE/'environment_ready.json').exists() and archive.exists()
               and archive.stat().st_size==manifest['archive_size']):time.sleep(3)
    assert sha(archive)==manifest['archive_sha256']
    with tarfile.open(archive) as a:
        names={m.name for m in a.getmembers() if m.isfile()}
        assert names==set(manifest['files'])
        for member in a.getmembers():
            assert member.isfile() and member.name.startswith('inbox/') and '..' not in Path(member.name).parts
            target=INBOX/Path(member.name).name
            record=manifest['files'][member.name]
            assert member.size==record['size']
            with a.extractfile(member) as src,target.open('wb') as dst:shutil.copyfileobj(src,dst,8<<20)
            assert sha(target)==record['sha256']
    emit(recovery_inputs_verified=len(manifest['files']))
    call([sys.executable,'-m','pip','--python',str(PYTHON),'install','--no-cache-dir',
          'joblib==1.6.0','threadpoolctl==3.7.0'],STATE/'install_final_pins.log')
    gpu=Path('/content/final_gpu_20261120');gpu.mkdir(exist_ok=True)
    with zipfile.ZipFile(INBOX/'final_gpu_input.zip') as z:
        for name in ['data/catalog.json','data/train_gold.json','data/test_queries.json']:
            target=gpu/name;target.parent.mkdir(parents=True,exist_ok=True)
            with z.open(name) as src,target.open('wb') as dst:shutil.copyfileobj(src,dst,8<<20)
    call([str(PYTHON),str(INBOX/'restore_cpu_resume.py'),'stage'],STATE/'submit_stage.log')
    state_manifest=read(INBOX/'cpu_state.json')
    assert sha(INBOX/'cpu_state.tar.gz')==state_manifest['files']['cpu_state.tar.gz']['sha256']
    wanted={'runs/ltr_rebuild_v1/cache/indexes.joblib','runs/ltr_rebuild_v1/cache/indexes.json',
            'runs/ltr_rebuild_v1/cache/reviewaware.joblib','runs/ltr_rebuild_v1/models/category.joblib',
            'runs/ltr_rebuild_v1/models/category.json'}
    with tarfile.open(INBOX/'cpu_state.tar.gz') as a:
        for member in a:
            if member.name not in wanted:continue
            assert member.isfile() and '..' not in Path(member.name).parts
            target=BASE/member.name;target.parent.mkdir(parents=True,exist_ok=True)
            with a.extractfile(member) as src,target.open('wb') as dst:shutil.copyfileobj(src,dst,8<<20)
            assert sha(target)==state_manifest['members'][member.name]['sha256']
    shutil.copyfile(INBOX/'gpu_neural_inference.py',BASE/'source/gpu_neural_inference.py')
    emit(restored_exact_cache_files=5)
    while not (INBOX/'reference_dev64.npy').is_file():time.sleep(2)
    call([str(PYTHON),'-u',str(INBOX/'colab_submit_bootstrap.py'),'phase'],STATE/'submit_probe.log')
    save(STATE/'submit_completed.json',{'completed':True,'at':time.time()})

if __name__=='__main__':
    mode=next((arg for arg in sys.argv[1:] if arg in {'worker','phase'}),'launch')
    if mode=='launch':
        with (STATE/'submit_bootstrap.log').open('w') as log:
            p=subprocess.Popen([sys.executable,'-u',str(INBOX/'colab_submit_bootstrap.py'),'worker'],
                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        save(STATE/'submit_host.json',{'pid':p.pid});emit(submit_worker_launched=1,pid=p.pid)
    else:
        try:phase() if mode=='phase' else worker()
        except Exception as error:
            save(STATE/'submit_error.json',{'mode':mode,'type':type(error).__name__,
                'exit_code':getattr(error,'returncode',getattr(error,'code',1))})
            raise
