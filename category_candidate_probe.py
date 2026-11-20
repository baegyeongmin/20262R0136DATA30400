"""Numeric-only development candidate coverage probe; never prints review data."""
from pathlib import Path
import json
import numpy as np
from threadpoolctl import threadpool_limits
import gpu_category as category

ROOT = Path(__file__).resolve().parent
run = category.load_category_run(ROOT/'gpu_runs/category_nov19_v1')
with np.load(ROOT/'gpu_runs/category_blend_nov20_v1/dev_features.npz') as z:
    base = z['pool']
with np.load(ROOT/'output/gpu_colab/ce_dev_prepared.npz') as z:
    labels = z['labels']
q = np.array(run['query_dev'],copy=True)
d = np.array(run['products'],copy=True)
q /= np.maximum(np.linalg.norm(q,axis=1,keepdims=True),1e-20)
d /= np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-20)
ranked = []
with threadpool_limits(limits=4):
    for start in range(0,len(q),64):
        scores = q[start:start+64] @ d.T
        idx = np.argpartition(-scores,199,axis=1)[:,:200]
        order = np.argsort(-np.take_along_axis(scores,idx,1),axis=1,kind='stable')
        ranked.append(np.take_along_axis(idx,order,1).astype(np.int32))
ranked = np.concatenate(ranked)
result = {'baseline_400':float(np.any(base==labels[:,None],axis=1).mean())}
pools = {}
for budget in (400,500,600):
    rows = []
    for a,b in zip(base,ranked):
        values = a[:350].tolist() if budget == 400 else a.tolist()
        seen = set(values)
        for doc in [*b.tolist(),*a.tolist()]:
            if len(values) >= budget:
                break
            if doc not in seen:
                values.append(doc);seen.add(doc)
        if len(values)<budget:
            values += [-1]*(budget-len(values))
        rows.append(values)
    pool = np.array(rows,np.int32)
    pools[str(budget)] = pool
    result['category_augmented_'+str(budget)] = float(np.any(pool==labels[:,None],axis=1).mean())
out=ROOT/'output/gpu_colab'
np.savez(out/'category_candidate_probe.npz',category_ranks=ranked,**pools)
(out/'category_candidate_probe.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result),flush=True)
