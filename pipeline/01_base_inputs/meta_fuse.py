# Candidate 3: full-metadata memory, quantile-mapped onto the time-only memory's score distribution (same boost dose), then v3 pipeline.
import sys,importlib.util,json,csv,numpy as np
from pathlib import Path
ROOT=Path(r'C:/Users/pure3/Documents/2026수업/2026-2 빅데분/final_project'); S='C:/Users/pure3/AppData/Local/Temp/claude/s/888738691530/scratchpad/'
spec=importlib.util.spec_from_file_location('kp',ROOT/'global_catalog_known_prior_v1.py'); kp=importlib.util.module_from_spec(spec); sys.modules['kp']=kp; spec.loader.exec_module(kp)
z=np.load(S+'parent_deep.npz'); pool,raw=z['pool'],z['raw']
import os
if os.environ.get('META'):                                            # learned fusion: put raw's per-row values in blend order
    bl=np.load(S+os.environ['META'])['blend']; v_=pool>=0
    rs=-np.sort(-np.where(v_,raw,-np.inf),1); od=np.argsort(-np.where(v_,bl,-np.inf),1,kind='stable')
    raw=raw.copy(); np.put_along_axis(raw,od,rs,1); raw=np.where(v_,raw,z['raw']).astype(np.float32)
    print('META applied: top1 changed share',round(float((raw.argmax(1)!=z['raw'].argmax(1)).mean()),4))
QW=float(sys.argv[1]); QF=sys.argv[2]; OUTNAME=sys.argv[3]          # qwen expert weight, pool-score npz, output csv
qs_=np.load(QF)['pool_scores'].astype(np.float32); qv=(pool>=0)&np.isfinite(qs_)
order=np.argsort(-np.where(qv,qs_,-np.inf),1,kind='stable'); rk=np.empty_like(order)
np.put_along_axis(rk,order,np.broadcast_to(np.arange(pool.shape[1]),pool.shape),1)
qterm=np.where(qv,1./(30+1.+rk),0.).astype(np.float32)                 # team source_rrf (OFFSET 30) on the parent pool
raw=(raw+QW*qterm).astype(np.float32)
print('qwen weight',QW,'| qwen top1 == parent top1 share',round(float((np.argmax(np.where(qv,qs_,-np.inf),1)==np.argmax(np.where(pool>=0,z['raw'],-np.inf),1)).mean()),4))
t=json.load(open(ROOT.parent/'project_release/project_release/train_gold.json',encoding='utf-8'))
known=np.zeros(50000,bool); known[[int(r['item_id'][1:]) for r in t]]=True
isT=(pool>=0)&known[np.maximum(pool,0)]
old,new=np.load(S+'mem_time.npz'),np.load(S+(sys.argv[6] if len(sys.argv)>6 else 'mem_meta.npz'))
a,b=np.sort(old['MP'][isT]),np.sort(new['MP'][isT])                       # same (row,item) pairs, two scorings
qs=np.concatenate([np.linspace(0,0.99,991),1-np.logspace(-2,-7,500)]); qa,qb=np.quantile(a,qs),np.quantile(b,qs)
cmap=lambda x:np.where(x<=qb[-1],np.interp(x,qb,qa),qa[-1]+(x-qb[-1]))  # beyond the top quantile: shift, keep spacing
MP=np.where(isT,cmap(new['MP']),0).astype(np.float32); EI,EZ=new['EI'],cmap(new['EZ']).astype(np.float32)
TAU,LAM,SCALE=6.0,0.2,0.05704486371930204
LAM*=float(os.environ.get('LAMX','1'))                              # memory dose multiplier (both pool boost and external insertion)
print('memory LAM',LAM)
print('pairs boosted (z>6): time-only',int((old['MP'][isT]>6).sum()),' mapped full-meta',int((MP[isT]>6).sum()))
raw2=(raw+SCALE*LAM*np.maximum(MP-TAU,0)).astype(np.float32); raw2[pool<0]=-np.inf
kp.CONFIG['known_prior_factor']=1.25
p=np.load(S+(sys.argv[5] if len(sys.argv)>5 else 'goldlike_p.npy')); r=np.clip(p/(1-p),0,1); ALPHA=0.5
w=np.where(known,1.0,(1-ALPHA)+ALPHA*r/r[~known].mean())          # mean 1 over non-train items
orig=kp.targets
EV=float(sys.argv[4]) if len(sys.argv)>4 else 0.0                    # 0 = flat known prior (v5); 1 = per-item evidence posterior
if EV>0:
    sys.path.insert(0,S); from evidence_prior import posterior
    ev=np.load(S+'item_evidence.npz'); pk,pi,_,_=posterior(ev['best_test'],ev['best_null'],fixed_one_minus_pi=0.5)
    gidx=np.array([int(r['item_id'][1:]) for r in t])
def gold_targets(rows,known_,catalog_size=50000):
    tg,info=orig(rows,known_,catalog_size); tg=tg*w                   # non-train total mass unchanged
    if EV>0:
        kt=tg[gidx].copy(); new=kt*((1-EV)+EV*pk/pk.mean())             # same known total as v5, redistributed by evidence
        tg[gidx]=new; un=~known_; tg[un]*= (rows-new.sum())/tg[un].sum()
        print('evidence prior: known mass',round(float(kt.sum())),'->',round(float(new.sum())),'| known target range',np.round(np.quantile(new,[.05,.5,.95]),3))
    return tg,info
kp.targets=gold_targets
print('non-train target weight quantiles 5/50/95%:',np.quantile(w[~known],[.05,.5,.95]).round(2))
qids_=json.load(open(ROOT.parent/'project_release/project_release/test_queries.json',encoding='utf-8'))
adj,_=kp.balance(pool,raw2,known)
valid=pool>=0; base=np.where(valid,adj,-np.inf); rowmin=np.where(valid,adj,np.inf).min(1)
ext=np.array([[e not in set(pool[r]) for e in EI[r]] for r in range(len(pool))])
FE=np.where(ext,rowmin[:,None]+LAM*np.maximum(EZ-TAU,0),-np.inf)
top=np.take_along_axis(np.hstack([pool,EI]),np.argsort(-np.hstack([base,FE]),1,kind='stable')[:,:10],1)
assert all(len(set(r))==10 for r in top) and top.min()>=0
best=np.array([[int(x[1:]) for x in r[1:]] for r in list(csv.reader(open(S+'sub_goldlike2.csv',encoding='utf-8')))[1:]])
print('rows differing from 0.82989 file (goldlike2):',sum(set(x)!=set(y) for x,y in zip(top,best)),' top10 train share',round(known[top].mean(),4),'vs',round(known[best].mean(),4))
qids=[r['query_id'] for r in json.load(open(ROOT.parent/'project_release/project_release/test_queries.json',encoding='utf-8'))]
with open(S+OUTNAME,'w',newline='',encoding='utf-8') as f:
    w=csv.writer(f); w.writerow(['query_id']+[f'item_id_{k}' for k in range(1,11)])
    for qid,r in zip(qids,top): w.writerow([qid]+[f'I{x:05d}' for x in r])
