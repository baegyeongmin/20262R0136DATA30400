"""Small meaningful checks for leakage, ranking metrics and training sampling."""
import numpy as np
from common import load_data,split_indices,topk,gold_indices
from rerank import sample_training,recall_metric,K

def main():
    catalog,train,_=load_data();fit,dev,audit=split_indices(train)
    groups=[{train[i]['item_id'] for i in ids} for ids in [fit,dev,audit]]
    assert [len(g) for g in groups]==[16000,2000,2000]
    assert not groups[0]&groups[1] and not groups[0]&groups[2] and not groups[1]&groups[2]
    assert len(set(fit)|set(dev)|set(audit))==len(train)
    scores=np.array([[1.,8.,3.,2.],[0.,3.,5.,7.]])
    idx,val=topk(scores,2)
    assert np.array_equal(idx,np.array([[1,2],[3,2]]))
    assert np.all(val[:,0]>=val[:,1])
    x=np.arange(3*K*2,dtype=np.float32).reshape(3,K,2)
    y=np.zeros((3,K),np.int32);y[[0,1,2],[0,88,199]]=1
    tx,ty,group=sample_training(x,y,np.arange(3))
    assert group==[64]*3 and np.all(ty.reshape(3,64).sum(1)==1)
    assert np.array_equal(tx.reshape(3,64,2)[:,0],x[[0,1,2],[0,88,199]])
    test_scores=np.zeros((3,K));test_scores[[0,1],[0,88]]=10
    test_scores[2,:20]=10
    name,value,higher=recall_metric(y.ravel(),test_scores.ravel())
    assert name=='recall_at_10' and higher and abs(value-2/3)<1e-12
    print('PASS: whole-product split, full catalog, sorted top-k, positive-preserving negative sampling, Recall@10')

if __name__=='__main__':main()
