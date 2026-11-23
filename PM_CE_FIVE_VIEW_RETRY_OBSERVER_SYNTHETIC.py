"""Fabricated retry-observer delta checks; no API/auth/network/private data."""
from pathlib import Path
import hashlib
import json
import tempfile
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parent
old=(ROOT/'watch_ce_five_view_kaggle_v1.py').read_bytes()
new=(ROOT/'watch_ce_five_view_retry_v1.py').read_bytes()
assert hashlib.sha256(old).hexdigest()=='efe7262fcc7e0e82498e4753a965f34980daa04355fc34f238c89d896890063f'
addition=(b'    if status in ("CANCEL_REQUESTED","CANCEL_ACKNOWLEDGED"):\r\n'
 b'     result["classification"]="cancellation_requested" if status=="CANCEL_REQUESTED" else "cancellation_acknowledged"\r\n'
 b'     assert c.sha(binding)==args.binding_sha\r\n'
 b'     write(out/"collection_receipt.json",result);print(json.dumps({k:result[k] for k in ("status","classification","quality_complete","accepted")}),flush=True);return result\r\n')
assert new.count(addition)==1
reverse=new.replace(addition,b'')
reverse=reverse.replace(b'status=backend.status(ref);entries={} if status in ("CANCEL_REQUESTED","CANCEL_ACKNOWLEDGED") else backend.list_outputs(ref)',b'status=backend.status(ref);entries=backend.list_outputs(ref)')
reverse=reverse.replace(b'if status in ("COMPLETE","ERROR","CANCELLED","CANCELED","CANCEL_REQUESTED","CANCEL_ACKNOWLEDGED"):',b'if status in ("COMPLETE","ERROR","CANCELLED","CANCELED"):')
reverse=reverse.replace(b'"/3"',b'"/2"').replace(b'"v3"',b'"v2"').replace(b'b["kernel_version"]==3',b'b["kernel_version"]==2')
assert reverse==old

# Replay the independently published 40 fabricated checks against the v3 target.
fixture=(ROOT/'PM_CE_FIVE_VIEW_OBSERVER_SYNTHETIC.py').read_text(encoding='utf8')
fixture=fixture.replace("watch_ce_five_view_kaggle_v1.py","watch_ce_five_view_retry_v1.py")
fixture=fixture.replace("'kernel_version': 2","'kernel_version': 3").replace("'/2'","'/3'").replace("'v2'","'v3'")
namespace={'__file__':str(__file__)}
exec(compile(fixture,'fabricated_original_observer_checks_against_retry','exec'),namespace)
m=namespace['m'];binding=namespace['binding'];checks=namespace['checks']+1


def check(value):
    global checks
    assert value;checks+=1


class CancelOnly:
    def __init__(self,status):self.state=status;self.calls=[]
    def status(self,ref):self.calls.append(ref);return self.state
    def list_outputs(self,*args):raise AssertionError('cancellation must not list outputs')
    def download(self,*args):raise AssertionError('cancellation must not download outputs')


with tempfile.TemporaryDirectory(prefix='fabricated_retry_cancel_') as folder:
    base=Path(folder);bp=base/'fake_binding.json';bp.write_text(json.dumps(binding))
    for status,label in [('CANCEL_REQUESTED','cancellation_requested'),('CANCEL_ACKNOWLEDGED','cancellation_acknowledged')]:
        out=base/status;fake=CancelOnly(status)
        args=SimpleNamespace(binding=str(bp),binding_sha=m.c.sha(bp),output=str(out),resume=False)
        result=m.observe(args,fake)
        check(result['classification']==label and result['status']==status)
        check(result['quality_complete'] is False and result['accepted'] is None and result['model_blob_verified'] is False)
        check(fake.calls==[m.KERNEL+'/3'])
        check((out/'collection_receipt.json').exists() and not (out/'completion.json').exists())
    wrong=dict(binding,kernel_version=2);bp.write_text(json.dumps(wrong))
    args=SimpleNamespace(binding=str(bp),binding_sha=m.c.sha(bp),output=str(base/'wrong_version'),resume=False)
    try:m.observe(args,CancelOnly('CANCEL_ACKNOWLEDGED'))
    except AssertionError:check(True)
    else:raise AssertionError('v2 binding accepted by v3 observer')
check(hashlib.sha256((ROOT/'watch_ce_five_view_kaggle_v1.py').read_bytes()).hexdigest()=='efe7262fcc7e0e82498e4753a965f34980daa04355fc34f238c89d896890063f')
print(json.dumps({'synthetic_checks_passed':checks,'retry_source_sha256':hashlib.sha256(new).hexdigest(),
    'parent_sha256':hashlib.sha256(old).hexdigest(),'reverse_byte_delta_proof':True,
    'actual_inputs_opened':False,'api_auth_network_gpu_used':False},sort_keys=True))
