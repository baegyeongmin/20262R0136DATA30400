"""PM one-shot fixed DEV comparison. Private arrays stay inside Python."""
from pathlib import Path
import hashlib,importlib.util,json,os,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'output/kaggle_20261123'
PLAN_SHA='64189c2c7a55bbc3e8efe1de79d3ed26cf1d5ef4a880c84c843df0ba25df8a8f'
PREP_SHA='52aedcfa0f1a9e46dc8dcfce5cfd147ac7d5be0f91d9b44376048a533ac4562f'
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(4<<20),b''):h.update(b)
 return h.hexdigest()
def read(path):return json.loads(Path(path).read_bytes())
def write(path,obj):
 with Path(path).open('x',encoding='utf8') as f:json.dump(obj,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
def fuse(parent,count,new):
 assert parent.dtype==new.dtype==np.int32 and count.dtype==np.uint16
 assert parent.shape==(len(count),600) and new.shape==(len(count),200)
 result=np.empty((len(count),10),np.int32)
 for i,n in enumerate(count):
  n=int(n);assert 10<=n<=600
  old=parent[i,:n];fresh=new[i]
  assert np.all(parent[i,n:]==-1) and np.all((old>=0)&(old<50000)) and np.all((fresh>=0)&(fresh<50000))
  assert len(np.unique(old))==n and len(np.unique(fresh))==200
  ids=np.union1d(old,fresh);scores=np.zeros(len(ids),np.float64)
  scores[np.searchsorted(ids,old)]+=1./(60.+np.arange(1,n+1,dtype=np.float64))
  scores[np.searchsorted(ids,fresh)]+=.5/(60.+np.arange(1,201,dtype=np.float64))
  result[i]=ids[np.argsort(-scores,kind='stable')[:10]]
 return result
def self_test():
 rng=np.random.default_rng(7);p=np.full((12,600),-1,np.int32);n=np.asarray([10,20,50,100,300,600]*2,np.uint16)
 new=[]
 for i,c in enumerate(n):p[i,:c]=rng.choice(1000,int(c),False);new.append(rng.choice(1200,200,False))
 new=np.asarray(new,np.int32);out=fuse(p,n,new)
 for i,c in enumerate(n):
  score={int(d):1./(60+r) for r,d in enumerate(p[i,:c],1)}
  for r,d in enumerate(new[i],1):score[int(d)]=score.get(int(d),0.)+.5/(60+r)
  ref=sorted(score,key=lambda d:(-score[d],d))[:10];assert out[i].tolist()==ref
 p=np.arange(600,dtype=np.int32)[None];n=np.array([600],np.uint16)
 a=np.arange(1000,1200,dtype=np.int32)[None];assert fuse(p,n,a).tolist()==[list(range(10))]
 a[0,0]=19;assert 19 in fuse(p,n,a)[0]
 for bad in ('duplicate','padding','dtype'):
  q=p.copy();b=a.copy();c=n.copy()
  if bad=='duplicate':b[0,1]=b[0,0]
  elif bad=='padding':c[0]=20
  else:b=b.astype(np.int64)
  try:fuse(q,c,b)
  except AssertionError:pass
  else:raise AssertionError('invalid synthetic input accepted')
 print(json.dumps({'self_test_passed':True,'independent_scalar_rows':12,'edge_cases':5,'private_data_used':False}))
def run(expected_declaration):
 declaration=ROOT/'PM_FIXED_RRF_DEV_EXECUTION_DECLARATION.json';assert sha(declaration)==expected_declaration
 decl=read(declaration);assert decl['signed_by']=='PM' and decl['execute_one_dev_only'] is True
 assert decl['source_sha256']==sha(__file__) and sha(ROOT/'COLBERT_FIXED_RRF_PLAN.json')==PLAN_SHA
 for name,pin in decl['reviews'].items():assert sha(ROOT/name)==pin
 plan=read(ROOT/'COLBERT_FIXED_RRF_PLAN.json');assert plan['fusion']['configuration_count']==1
 assert plan['fusion']['incumbent_weight']==1. and plan['fusion']['colbert_weight']==.5 and plan['fusion']['reciprocal_rank_offset']==60
 parent=OUT/'meta_constituents/cont_fused_dev.npz';parent_receipt=OUT/'meta_constituents/cont_fused_dev_receipt.json'
 producer=OUT/'colbert_hard2_watch_v3';binding=OUT/'colbert_hard2_run_receipt.json';order=OUT/'split_proof/order.npz'
 paths={ROOT/'COLBERT_FIXED_RRF_PLAN.json':PLAN_SHA,parent:plan['incumbent']['dev_cached_scores_sha256'],parent_receipt:plan['incumbent']['dev_replay_receipt_sha256'],ROOT/'gpu_runs/continue_e5_kaggle_v1/recipe.json':plan['incumbent']['recipe_sha256'],producer/'collection_receipt.json':plan['producer']['collection_receipt_sha256'],binding:plan['producer']['run_binding_sha256'],producer/'colbert_hard_run/dev_top200.npy':plan['producer']['dev_ranks']['sha256'],order:plan['evaluation']['order_sha256'],ROOT/'prepare_colbert_train_v1.py':PREP_SHA}
 for path,pin in paths.items():assert sha(path)==pin,path.name
 pr=read(parent_receipt);assert pr['recipe_sha256']==plan['incumbent']['recipe_sha256'] and pr['dev_recall_at_10']==.7465
 for name,pin in pr['source_hashes'].items():assert sha(ROOT/name)==pin
 coll=read(producer/'collection_receipt.json');bind=read(binding)
 assert coll['classification']=='completed_negative' and coll['remote_status']=='COMPLETE' and coll['accepted'] is False
 assert coll['collector_sha256']=='cea07615ed5c2008b987007d79c67c00929022a029329a83b7b55f1de7f6df28'
 assert coll['binding_sha256']==sha(binding) and bind['kernel']+'/2'==plan['producer']['kernel'] and bind['kernel_version']==2
 for name,rec in coll['files'].items():assert sha(producer/name)==rec['sha256'] and (producer/name).stat().st_size==rec['size']
 complete=read(producer/'colbert_hard_run/completion.json')
 assert complete['quality_complete'] is True and complete['accepted'] is False and complete['selected_checkpoint']=='hard2'
 assert complete['test_opened'] is False and complete['test_encoded_passes']==0 and complete['dev']['recall_at_10']==.6215
 assert complete['trainer_sha256']==plan['producer']['trainer_sha256'] and complete['plan_sha256']==plan['producer']['science_plan_sha256']
 assert complete['prepared_sha256']==plan['evaluation']['prepared_manifest_sha256'] and complete['data_plan_sha256']==plan['evaluation']['data_parent_plan_sha256']
 assert complete['exports']['dev_top200.npy']=={k:plan['producer']['dev_ranks'][k] for k in ('sha256','size')}
 spec=importlib.util.spec_from_file_location('fixed_dev_frozen_preparer',ROOT/'prepare_colbert_train_v1.py');prep=importlib.util.module_from_spec(spec);spec.loader.exec_module(prep)
 dest=OUT/'fixed_rrf_dev_v1';dest.mkdir(exist_ok=False)
 write(dest/'attempt.json',{'plan_sha256':PLAN_SHA,'source_sha256':sha(__file__),'declaration_sha256':sha(declaration),'configuration_count':1,'audit_used':False,'test_used':False,'new_model_fit':False})
 with np.load(parent,allow_pickle=False) as z:
  assert set(z.files)=={'pool','scores','query_ids'};pool=z['pool'];scores=z['scores'];ids=z['query_ids'].astype(str)
 assert pool.shape==scores.shape==(2000,600) and pool.dtype.kind in 'iu' and scores.dtype==np.float32
 valid=pool>=0;assert np.all(np.isfinite(scores[valid])) and np.all(np.isneginf(scores[~valid]))
 with np.load(order,allow_pickle=False) as z:sealed_dev=z['dev_ids'].astype(str)
 assert np.array_equal(ids,sealed_dev)
 data=prep.load_prepared(OUT/'colbert_train_prepared_v1',plan['evaluation']['prepared_manifest_sha256'],prep.CORE_SHA,prep.PLAN_SHA,sections=('dev',))
 assert prep.fingerprint(ids.tolist())==data['manifest']['alignment']['dev_order_sha256']
 ranked=np.take_along_axis(pool,np.argsort(-np.where(valid,scores,-np.inf),axis=1,kind='stable'),axis=1).astype(np.int32)
 count=valid.sum(1).astype(np.uint16);fresh=np.load(producer/'colbert_hard_run/dev_top200.npy',allow_pickle=False)
 gold=data['dev']['gold_catalog_index'];r10=lambda top:float(np.mean(np.any(top[:,:10]==gold[:,None],axis=1)))
 assert r10(ranked)==.7465 and r10(fresh)==.6215
 fused=fuse(ranked,count,fresh);score=r10(fused)
 old_hit=np.any(ranked[:,:10]==gold[:,None],1);new_hit=np.any(fresh[:,:10]==gold[:,None],1)
 result={'plan_sha256':PLAN_SHA,'source_sha256':sha(__file__),'configuration_count':1,'queries':2000,'incumbent_recall_at_10':.7465,'colbert_recall_at_10':.6215,'fused_recall_at_1':float(np.mean(fused[:,0]==gold)),'fused_recall_at_10':score,'accepted':score>.7465,'both_top10_hits':int((old_hit&new_hit).sum()),'union_top10_hits':int((old_hit|new_hit).sum()),'selection_biased_dev':True,'audit_used':False,'test_used':False,'csv_created':False,'public_submission':False,'model_blob_verified':False,'input_sha256':{str(p.relative_to(ROOT)):h for p,h in paths.items()}}
 for path,pin in paths.items():assert sha(path)==pin
 write(dest/'dev_decision.json',result);print(json.dumps({k:result[k] for k in ('incumbent_recall_at_10','colbert_recall_at_10','fused_recall_at_10','accepted','configuration_count','selection_biased_dev')}))
if __name__=='__main__':
 sys.excepthook=lambda kind,value,tb:print(json.dumps({'error_type':kind.__name__}))
 if sys.argv[1:]==['self-test']:self_test()
 else:assert len(sys.argv)==3 and sys.argv[1]=='run';run(sys.argv[2])
