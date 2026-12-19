"""Fit category support features using only the 16k fitting products' labels."""
import gc
import numpy as np
from threadpoolctl import threadpool_limits
from common import *

def representation(kind):
    x=np.concatenate([np.load(CACHE/f'dense_{kind}.npy'),np.load(CACHE/f'adapter_{kind}.npy')],axis=1)
    return x/np.sqrt(2.)

def fit_ridge(x,y,n_classes,alpha):
    mean=x.mean(0);z=x-mean
    priors=np.bincount(y,minlength=n_classes).astype(np.float32)/len(y)
    cross=np.zeros((n_classes,x.shape[1]),np.float32)
    np.add.at(cross,y,z)
    gram=z.T@z;gram.flat[::gram.shape[0]+1]+=alpha
    weight=np.linalg.solve(gram,cross.T).astype(np.float32)
    return weight,priors-mean@weight

def support(x,w,b):
    scores=np.maximum(x@w+b,0)
    return scores/np.maximum(np.linalg.norm(scores,axis=1,keepdims=True),1e-8)

def main():
    catalog,train,_=load_data(include_test=False);fit,dev,audit=split_indices(train)
    classes=sorted({row['category_path'] for row in train});mapping={c:i for i,c in enumerate(classes)}
    y=np.array([mapping[row['category_path']] for row in train]);gold=gold_indices(catalog,train)
    q=representation('train');d=representation('products')
    fitted={};metrics={}
    with threadpool_limits(limits=3):
        for name,x,idx in [('query',q,np.arange(len(train))),('product',d,gold)]:
            best=-1
            for alpha in [1.,10.,100.]:
                w,b=fit_ridge(x[idx[fit]],y[fit],len(classes),alpha)
                accuracy=float(np.mean((x[idx[dev]]@w+b).argmax(1)==y[dev]))
                metrics[name+'_'+str(alpha)]=accuracy
                if accuracy>best:best=accuracy;fitted[name]=(w,b,alpha)
            print('Category classifier',name,'dev_accuracy',best,'alpha',fitted[name][2],flush=True)
        for name,(w,b,alpha) in fitted.items():np.savez(CACHE/f'category_{name}_model.npz',weight=w,bias=b,alpha=alpha)
        np.save(CACHE/'category_products.npy',support(d,*fitted['product'][:2]));del d;gc.collect()
        np.save(CACHE/'category_train.npy',support(q,*fitted['query'][:2]));del q;gc.collect()
        q=representation('test');np.save(CACHE/'category_test.npy',support(q,*fitted['query'][:2]))
    save_json(OUT/'category_dev_metrics.json',{'classification_accuracy':metrics,'classes':len(classes),
        'fit_queries':len(fit),'development_queries':len(dev),'audit_used':False,
        'note':'Category classification accuracy is not product retrieval Recall@10.'})

if __name__=='__main__':main()
