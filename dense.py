"""Local, resumable transformer embeddings with equal space for all five reviews."""
import argparse
import time
import os
import gc
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
import numpy as np
import torch
from transformers import AutoTokenizer,AutoModel
from common import *

MODEL_DIR=ROOT/'models'/'msmarco-MiniLM-L6-cos-v5'

def encode(rows,kind,model,tokenizer,batch_size=32,max_length=192,precision='int8'):
    path=CACHE/f'dense_{kind}.npy'
    progress=CACHE/f'dense_{kind}_progress.json'
    n=len(rows)
    done=json.loads(progress.read_text())['completed'] if progress.exists() else 0
    if progress.exists():
        saved=json.loads(progress.read_text())
        assert saved['total']==n and saved['max_length']==max_length, 'Cache configuration mismatch'
        assert saved.get('precision','fp32')==precision,'Embedding precision mismatch: use a separate cache'
    if done==n: return np.load(path,mmap_mode='r')
    embeddings=np.lib.format.open_memmap(path,mode='r+' if done else 'w+',dtype=np.float32,shape=(n,384))
    start=time.time(); initial=done
    for a in range(done,n,batch_size):
        subset=rows[a:a+batch_size]
        if kind=='products':
            inputs=tokenizer([product_text(r) for r in subset],padding=True,truncation=True,
                             max_length=max_length,return_tensors='pt')
        else:
            # Equal token allocation prevents the first long review from hiding the other four.
            tokenized=tokenizer([rv['text'] for row in subset for rv in row['reviews']],
                               add_special_tokens=False,truncation=True,max_length=(max_length-6)//5)['input_ids']
            packed=[]
            for j in range(len(subset)):
                ids=[tokenizer.cls_token_id]
                for tokens in tokenized[j*5:j*5+5]: ids+=tokens+[tokenizer.sep_token_id]
                packed.append({'input_ids':ids,'attention_mask':[1]*len(ids)})
            inputs=tokenizer.pad(packed,padding=True,return_tensors='pt')
        with torch.inference_mode():
            hidden=model(**inputs).last_hidden_state
            mask=inputs['attention_mask'].unsqueeze(-1)
            pooled=(hidden*mask).sum(1)/mask.sum(1).clamp(min=1)
            values=torch.nn.functional.normalize(pooled,dim=1).numpy()
        embeddings[a:a+len(subset)]=values
        completed=a+len(subset)
        if completed%512==0 or completed==n:
            embeddings.flush()
            save_json(progress,{'completed':completed,'total':n,'max_length':max_length,'dimension':384,'precision':precision})
            elapsed=time.time()-start
            speed=(completed-initial)/max(elapsed,.01)
            print(kind,completed,'/',n,'rows/sec',round(speed,2),'remaining_min',round((n-completed)/speed/60,1),flush=True)
    return embeddings

def retrieve_dense(products,query,tag,k=150):
    path=CACHE/f'dense_retrieval_{tag}.npz'
    if path.exists(): return dict(np.load(path))
    indices=[];scores=[]
    d=torch.from_numpy(np.array(products))
    with torch.inference_mode():
        for a in range(0,len(query),128):
            s=torch.from_numpy(np.array(query[a:a+128]))@d.T
            vals,ids=torch.topk(s,k,dim=1)
            indices.append(ids.numpy().astype(np.int32));scores.append(vals.numpy())
    result={'idx':np.concatenate(indices),'score':np.concatenate(scores)}
    np.savez_compressed(path,**result)
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['encode','dev','all'],default='all')
    p.add_argument('--batch-size',type=int,default=32);p.add_argument('--threads',type=int,default=4)
    p.add_argument('--precision',choices=['fp32','int8'],default='int8')
    args=p.parse_args();seed_all();torch.set_num_threads(args.threads)
    if args.mode in ('encode','all'):
        tok=AutoTokenizer.from_pretrained(MODEL_DIR,local_files_only=True)
        model=AutoModel.from_pretrained(MODEL_DIR,local_files_only=True).eval()
        if args.precision=='int8':
            # CPU-only dynamic quantization; outputs remain float32 normalized vectors.
            model=torch.ao.quantization.quantize_dynamic(model,{torch.nn.Linear},dtype=torch.qint8).eval()
        for kind,filename,count in [('products','catalog.json',50000),('train','train_gold.json',20000),('test','test_queries.json',19858)]:
            rows=json.loads((DATA/filename).read_text(encoding='utf-8'))
            assert len(rows)==count
            encode(rows,kind,model,tok,args.batch_size,precision=args.precision)
            del rows
            gc.collect()
        del model,tok
        gc.collect()
    if args.mode in ('dev','all'):
        catalog,train,test=load_data()
        for kind,expected in [('products',len(catalog)),('train',len(train))]:
            status=json.loads((CACHE/f'dense_{kind}_progress.json').read_text())
            assert status['completed']==expected,'Cannot evaluate incomplete embeddings'
        products=np.load(CACHE/'dense_products.npy',mmap_mode='r')
        queries=np.load(CACHE/'dense_train.npy',mmap_mode='r')
        _,dev,_=split_indices(train)
        result=retrieve_dense(products,queries[dev],'dev')
        labels=gold_indices(catalog,[train[i] for i in dev])
        metrics={f'recall@{k}':recall(result['idx'],labels,k) for k in [1,10,50,150]}
        save_json(OUT/'dense_dev_metrics.json',metrics);print(metrics,flush=True)
        if args.mode=='all':
            retrieve_dense(products,queries,'train')
            result=retrieve_dense(products,np.load(CACHE/'dense_test.npy',mmap_mode='r'),'test')
            submit(catalog,test,result['idx'][:,:10],OUT/'2025320605_dense.csv')

if __name__=='__main__':main()
