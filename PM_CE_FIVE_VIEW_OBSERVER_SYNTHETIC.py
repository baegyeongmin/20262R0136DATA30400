"""Fabricated-only independent observer checks; no SDK/auth/API/private inputs."""
import copy
import importlib.util
import json
import tempfile
import types
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('five_view_observer', ROOT/'watch_ce_five_view_kaggle_v1.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
checks = 0


def check(value):
    global checks
    assert value
    checks += 1


def reject(fn):
    try:
        fn()
    except (AssertionError, KeyError, ValueError):
        check(True)
        return
    raise AssertionError('accepted malformed fabricated input')


binding = {'kernel': m.KERNEL, 'kernel_version': 2, 'no_run': False,
    'gpu_jobs_launched': 1, 'server_source_and_private_inputs_verified': True,
    'paid': False, 'source_sha256': {'gpu_ce_five_view_v1.py': '1'*64,
    'prepare_ce_five_view_v1.py': '2'*64}, 'prepared_sha256': '3'*64}


def metric(n, hits):
    return {'queries': n, 'hits_at_1': 100, 'hits_at_10': hits,
        'candidate_hits_at_50': n, 'recall_at_1': 100/n,
        'recall_at_10': hits/n, 'candidate_recall_at_50': 1.0}


v = {'version': 1, 'kind': 'ce_five_view_run_v1', 'plan_sha256': m.PLAN_SHA,
    'trainer_sha256': '1'*64, 'preparer_sha256': '2'*64, 'prepared_sha256': '3'*64,
    'audit_used': False, 'test_used': False, 'selection_biased_dev': True,
    'teacher_used': False, 'five_view_joint_crossattention': True,
    'complete': True, 'accepted': False, 'original_dev_passes': 1,
    'parent_dev_recall_at_10': .7465, 'conditional_test_consumer_implemented': False,
    'csv_created': False, 'public_submission': False,
    'training': {'attempted': 900, 'applied': 899, 'skipped': 1, 'consecutive_skips': 0},
    'internal_history': [dict(epoch=i, **metric(1600, h)) for i,h in enumerate([800,1000,1000])],
    'selected_epoch': 1, 'original_dev': metric(2000,1493), 'elapsed_seconds': 20000.,
    'selected_state_sha256': '4'*64, 'exports': {}}
v['resource_profile'] = {'feasible': True, 'weights_rng_optimizer_scaler_reset': True,
    'quality_evaluated': False, 'isolated_discarded_attempts': 6,
    'isolated_applied': 5, 'isolated_skipped': 1, 'cold_step_seconds': [2., .6, .5],
    'steady_step_seconds': [.1, .2, .15], 'maximum_steady_train_seconds': .2,
    'minimum_two_gpu_pairs_per_second': 1000., 'training_attempts_budgeted': 900,
    'inference_pairs_budgeted': 6664500, 'factor': 1.5, 'reserve_seconds': 900,
    'child_seconds': 31800, 'elapsed_seconds': 100.,
    'projected_total_seconds': 100+1.5*(900*.2+6664500/1000)+900,
    'inference': {'ranks': [{'rank': r, 'cycles': [{'pairs': 4000,'seconds': 8.,
        'scores_sha256': '6'*64, 'serialized_bytes': 3328} for _ in range(3)]} for r in range(2)],
        'aggregate_pairs_per_second': [1000.]*3, 'minimum_pairs_per_second': 1000.,
        'fit_train_only': True, 'quality_evaluated': False,
        'packing_transfers_serialization_included': True}}

m.verify_complete(v,binding); check(True)
for hits in [1492,1493,1494]:
    x=copy.deepcopy(v); x['original_dev']=metric(2000,hits); x['accepted']=hits>1493
    if x['accepted']:
        x['exports']={n:{'size':100,'sha256':'5'*64} for n in ['dev_top10.npy','selected_encoder.pt']}
    m.verify_complete(x,binding); check(True)
for mutate in [
    lambda x:x.update(selected_epoch=2), lambda x:x.update(original_dev_passes=2),
    lambda x:x.update(accepted=True), lambda x:x['training'].update(attempted=899),
    lambda x:x['training'].update(consecutive_skips=8),
    lambda x:x['resource_profile'].update(cold_step_seconds=[2.,.6],steady_step_seconds=[.5,.1,.2,.15]),
    lambda x:x['resource_profile'].update(minimum_two_gpu_pairs_per_second=float('inf')),
    lambda x:x['resource_profile']['inference']['ranks'][0]['cycles'][0].update(pairs=3999),
    lambda x:x['resource_profile']['inference']['ranks'][1].update(rank=0),
    lambda x:x['resource_profile']['inference']['aggregate_pairs_per_second'].__setitem__(0,999.),
    lambda x:x['resource_profile'].update(weights_rng_optimizer_scaler_reset=False),
    lambda x:x.update(test_used=True), lambda x:x.update(prepared_sha256='7'*64),
    lambda x:x['resource_profile'].update(inference_pairs_budgeted=6664499),
    lambda x:x['resource_profile'].update(projected_total_seconds=1.),
    lambda x:x['resource_profile']['inference'].update(fit_train_only=False),
]:
    x=copy.deepcopy(v);mutate(x);reject(lambda:m.verify_complete(x,binding))


class FakeBackend:
    def __init__(self, completion, bootstrap=None):
        self.payload={m.PREFIX+'completion.json':json.dumps(completion).encode()}
        if bootstrap is not None:self.payload['bootstrap.json']=json.dumps(bootstrap).encode()
        self.downloads=[];self.references=[]
    def status(self,ref):self.references.append(ref);return 'COMPLETE'
    def list_outputs(self,ref):self.references.append(ref);return {n:n for n in self.payload}
    def download(self,item,path):self.downloads.append(item);Path(path).write_bytes(self.payload[item])


with tempfile.TemporaryDirectory(prefix='fabricated_fiveview_observer_') as folder:
    base=Path(folder); bp=base/'fake_binding.json';bp.write_text(json.dumps(binding))
    def args(name):return SimpleNamespace(binding=str(bp),binding_sha=m.c.sha(bp),output=str(base/name),resume=False)
    fake=FakeBackend(v)
    result=m.observe(args('negative'),fake)
    check(result['classification']=='completed_negative' and not result['model_blob_verified'])
    check(fake.downloads==[m.PREFIX+'completion.json'])
    check(set(fake.references)=={m.KERNEL+'/2'})
    bad=FakeBackend(v);bad.payload[m.PREFIX+'completion.json']=b'{malformed'
    result=m.observe(args('bad_json'),bad)
    check(result['classification']=='validation_or_nontransient_failure')
    check((base/'bad_json'/'validation_failure_receipt.json').exists())
    badboot={'gpu_count':1,'paid':False,'plan_sha256':m.PLAN_SHA,'prepared_sha256':'3'*64,
        'sources':binding['source_sha256'],'setup_seconds':100.}
    result=m.observe(args('bad_gpu'),FakeBackend(v,badboot))
    check(result['classification']=='validation_failed')
    a=args('durable')
    with patch.object(m.time,'time',return_value=1000.):start=m.initialize(a)
    check(start['deadline_unix']==34600.)
    a.resume=True
    with patch.object(m.time,'time',return_value=2000.):resumed=m.initialize(a)
    check(resumed['started_unix']==1000. and resumed['deadline_unix']==34600.)
    with patch.object(m.time,'time',return_value=999.):reject(lambda:m.initialize(a))
    m.write(base/'durable'/'watch_checkpoint.json',{'last_observed_unix':2000.})
    with patch.object(m.time,'time',return_value=1999.):reject(lambda:m.initialize(a))
    with patch.object(m.time,'time',return_value=2000.):check(m.initialize(a)['deadline_unix']==34600.)
    a.resume=False;reject(lambda:m.initialize(a))
    # No live SDK constructed on expired resume when an injected fake is used.
    a.resume=True
    with patch.object(m.time,'time',return_value=34601.):result=m.observe(a,FakeBackend(v))
    check(result is None and (base/'durable'/'observer_deadline.json').exists())

# Exercise the new typed listing without importing/authenticating a live SDK.
request_module=types.ModuleType('kagglesdk.kernels.types.kernels_api_service')
request_module.ApiListKernelSessionOutputRequest=SimpleNamespace
requests=[]
class Client:
    def __enter__(self):return self
    def __exit__(self,*a):return False
    @property
    def kernels(self):return SimpleNamespace(kernels_api_client=self)
    def list_kernel_session_output(self,request):
        requests.append(request)
        return SimpleNamespace(files=[SimpleNamespace(file_name='bootstrap.json' if len(requests)==1 else m.PREFIX+'completion.json')],next_page_token='opaque' if len(requests)==1 else None)
sdk=object.__new__(m.ExactSDK);sdk.api=SimpleNamespace(build_kaggle_client=lambda:Client())
with patch.dict(sys.modules,{request_module.__name__:request_module}):
    listed=sdk.list_outputs(m.KERNEL+'/2')
    check(set(listed)=={'bootstrap.json',m.PREFIX+'completion.json'})
    check(all((r.user_name,r.kernel_slug,r.version_label,r.page_size)==('pure30101','data304-five-view-l12-20261123','v2',20) for r in requests))
    check(requests[1].page_token=='opaque')
    reject(lambda:sdk.list_outputs(m.KERNEL+'/1'))

# Verify download bounds using an entirely fabricated requests module.
class Response:
    headers={}
    def __enter__(self):return self
    def __exit__(self,*a):return False
    def raise_for_status(self):pass
    def iter_content(self,n):return iter([b'x'*500001,b'x'*500000])
request_args=[]
fake_requests=types.ModuleType('requests')
fake_requests.get=lambda *a,**kw:(request_args.append((a,kw)) or Response())
with tempfile.TemporaryDirectory(prefix='fabricated_observer_stream_') as folder:
    with patch.dict(sys.modules,{'requests':fake_requests}):
        reject(lambda:sdk.download(SimpleNamespace(url='synthetic://never-network'),Path(folder)/'bounded'))
    check((Path(folder)/'bounded').stat().st_size<=1000000)
    check(request_args[0][1]=={'stream':True,'timeout':(10,45)})

print(json.dumps({'fabricated_checks_passed':checks,'observer_sha256':m.c.sha(m.__file__),
    'actual_inputs_opened':False,'api_auth_network_gpu_used':False},sort_keys=True))
