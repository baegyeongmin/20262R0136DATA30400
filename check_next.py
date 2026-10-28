"""Small independent checks for the new regression and semantic pair features."""
import numpy as np
import torch
from scipy import sparse
from threadpoolctl import threadpool_limits
from next_category import ridge
from next_category_features import hierarchy
from next_words import Encoder
from next_word_features import fill,packed_titles
from context_features import contextualize
from next_neural import transform


class Buffer(np.ndarray):
    def flush(self):pass


def main():
    rng=np.random.default_rng(123);torch.set_num_threads(2)
    base=rng.normal(size=(3,17,181)).astype(np.float32);phrase=rng.normal(size=(3,17,30)).astype(np.float32)
    permutation=rng.permutation(17);full=contextualize(base,phrase)
    assert full.shape==(3,17,275) and np.isfinite(full).all()
    assert np.allclose(contextualize(base[:,permutation],phrase[:,permutation]),full[:,permutation],atol=2e-6)
    joined=np.concatenate([base,phrase],axis=-1);mean=np.zeros(211,np.float32);std=np.ones(211,np.float32)
    assert torch.allclose(transform(joined[:,permutation],mean,std),transform(joined,mean,std)[:,permutation],atol=2e-6)
    x=rng.normal(size=(13,7)).astype(np.float32);y=rng.normal(size=(13,4)).astype(np.float32)
    coefficient=ridge(sparse.csr_matrix(x),y,.7)
    expected=np.linalg.solve(x.T@x+.7*np.eye(7),x.T@y)
    assert np.allclose(coefficient,expected,atol=3e-6)
    maps=hierarchy(['A > X > Z > 1','A > X > Z > 2','A > Y > W > 3','B > Y > W > 4'])
    assert all(np.array_equal(np.asarray(m.sum(1)).ravel(),np.ones(4)) for m in maps)
    initial=rng.normal(size=(13,16)).astype(np.float32);model=Encoder(initial)
    d=sparse.csr_matrix(rng.random((8,13),dtype=np.float32));title=d.copy()
    q=sparse.csr_matrix(np.vstack([rng.random(13,dtype=np.float32),np.zeros(13,np.float32)]))
    reviews=sparse.csr_matrix(rng.integers(0,4,size=(10,13)).astype(np.float32))
    ids,weights=packed_titles(title);cand=np.array([[0,1,2,3,4],[4,3,2,1,0]],np.int32)
    with threadpool_limits(limits=2):
        out=np.empty((2,5,23),np.float32).view(Buffer)
        fill(out,np.arange(2),model,q,reviews,d,title,ids,weights,np.ones(13,np.float32),cand)
        assert np.isfinite(out).all() and np.array_equal(out[1,:,15:],np.zeros((5,8)))
        vectors=initial/np.maximum(np.linalg.norm(initial,axis=1,keepdims=True),1e-12)
        qids=q.indices[:q.indptr[1]];qw=q.data[:q.indptr[1]]
        terms=title.indices[:title.indptr[1]]
        scalar=sum(float(w)*max(0.,max(float(vectors[i]@vectors[t]) for t in terms)) for i,w in zip(qids,qw))/qw.sum()
        assert abs(float(out[0,0,15])-scalar)<1e-6
        perm=np.array([4,0,2,1,3]);other=np.empty((2,5,23),np.float32).view(Buffer)
        fill(other,np.arange(2),model,q,reviews,d,title,ids,weights,np.ones(13,np.float32),cand[:,perm])
        assert np.allclose(other,out[:,perm],atol=1e-6)
        del out,other
    print('PASS: ridge primal/dual agreement, hierarchy partitions, token matching, empty-query finiteness, context/neural normalization and candidate permutation')


if __name__=='__main__':main()
