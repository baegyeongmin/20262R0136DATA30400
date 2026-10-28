"""Feature views preserve all 400 candidates when computing relative evidence."""
import numpy as np
from scipy.stats import rankdata
from common import CACHE,json

RELATIVE=np.array([0,8,16,24,32,41,44,46,54,62,70,78,84,85,89,90,103,106,107,
                   114,115,119,120,151,152,158,161,173,176,181,191,201])


def contextualize(base,phrase):
    raw=np.concatenate([base,phrase],axis=-1);values=raw[...,RELATIVE]
    z=(values-values.mean(axis=-2,keepdims=True))/np.maximum(values.std(axis=-2,keepdims=True),1e-7)
    ranks=(rankdata(values,axis=-2,method='average')-1)/max(values.shape[-2]-1,1)
    return np.concatenate([raw,np.clip(z,-20,20),ranks.astype(np.float32)],axis=-1).astype(np.float32)


class Features:
    def __init__(self,tag,relative=True):
        self.relative=relative
        self.base=np.load(CACHE/f'features_next_{tag}.npy',mmap_mode='r')
        self.phrase=np.load(CACHE/f'next_phrase_features_{tag}.npy',mmap_mode='r')
        assert json.loads((CACHE/f'next_phrase_features_{tag}.json').read_text())['completed']==len(self.base)
        self.shape=self.base.shape[:2]+(self.base.shape[-1]+30+(2*len(RELATIVE) if relative else 0),)
    def __getitem__(self,key):
        rows=key[0] if isinstance(key,tuple) else key
        base=np.asarray(self.base[rows]);phrase=np.asarray(self.phrase[rows])
        result=contextualize(base,phrase) if self.relative else np.concatenate([base,phrase],axis=-1)
        if isinstance(key,tuple) and len(key)>1:
            rest=key[1:]
            return result[rest if result.ndim==2 else (slice(None),)+rest]
        return result
