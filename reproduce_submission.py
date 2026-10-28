"""Replay the existing submission from one lossless cache, without expanding it."""
import argparse
import csv
import gc
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile
import joblib
import numpy as np
import torch
from common import DATA,OUT,load_data,save_json
from compact_cache import ARCHIVE,digest
from context_features import contextualize
from next_neural import Ranker,transform
from audit_improvements import independent_fusion


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path)
    args=parser.parse_args();torch.set_num_threads(3)
    if not ARCHIVE.is_file():
        raise SystemExit('The active cache was deleted by request. The delivered CSV remains usable; '
                         'recomputing predictions requires rebuilding features and models from the preserved source/data.')
    with ZipFile(ARCHIVE) as z:
        manifest=json.loads(z.read('manifest.json'));assert manifest['format_version']==1
        for name,expected in manifest['source_data_sha256'].items():assert digest(DATA/name)==expected
        catalog,train,test=load_data();item_ids=[r['item_id'] for r in catalog];query_ids=[r['query_id'] for r in test]
        del catalog,train,test;gc.collect()
        assert len(query_ids)==manifest['rows']==19858
        def read_member(name):
            data=z.read(name);assert hashlib.sha256(data).hexdigest()==manifest['members'][name];return io.BytesIO(data)
        tree=joblib.load(read_member('models/context.joblib'))
        checkpoint=torch.load(read_member('models/neural.pt'),map_location='cpu',weights_only=False)
        neural=Ranker(211);neural.load_state_dict(checkpoint['state_dict']);neural.eval()
        candidates=np.load(read_member('candidates.npy'),allow_pickle=False)
        with np.load(read_member('presence.npz'),allow_pickle=False) as p:presence=p['idx']
        assert candidates.shape==(19858,400) and presence.shape==(19858,200)
        assert tree.n_features_in_==275
        predictions=[];completed=0
        with torch.inference_mode():
            for block in manifest['blocks']:
                start,end=block['start'],block['end'];assert start==completed and 0<end-start<=64
                data=z.read(block['member']);assert hashlib.sha256(data).hexdigest()==block['sha256']
                raw=np.load(io.BytesIO(data),allow_pickle=False)
                assert raw.shape==(end-start,400,211) and raw.dtype==np.float32 and np.isfinite(raw).all()
                x=contextualize(raw[:,:,:181],raw[:,:,181:])
                ts=tree.booster_.predict(x.reshape(-1,275),num_threads=4).reshape(-1,400)
                ns=neural(transform(raw,checkpoint['mean'],checkpoint['std'])).numpy()
                ranked=[np.take_along_axis(candidates[start:end],np.argsort(-v,axis=1,kind='stable'),axis=1) for v in [ts,ns]]
                weights=[manifest['weights'][n] for n in ['tree','neural','presence']]
                pred=independent_fusion(ranked+[presence[start:end]],weights,manifest['offset'])
                assert all(len(set(row))==10 for row in pred) and pred.min()>=0 and pred.max()<len(item_ids)
                predictions.append(pred);completed=end
                if end%2048==0 or end==19858:print('Compact replay',end,'/ 19858',flush=True)
        assert completed==19858;pred=np.concatenate(predictions)
    text=io.StringIO(newline='');writer=csv.writer(text)
    writer.writerow(['query_id']+[f'item_id_{i}' for i in range(1,11)])
    for query,row in zip(query_ids,pred):writer.writerow([query]+[item_ids[i] for i in row])
    data=text.getvalue().encode('utf-8');csv_hash=hashlib.sha256(data).hexdigest()
    assert csv_hash==manifest['csv_sha256']==digest(OUT/'oct28/2025320605_final.csv')
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        if args.output.exists():assert args.output.read_bytes()==data,'Refusing to overwrite a different file'
        else:args.output.write_bytes(data)
    receipt={'archive_sha256':digest(ARCHIVE),'archive_bytes':ARCHIVE.stat().st_size,
        'csv_sha256':csv_hash,'csv_exactly_matches':True,'all_predictions_replayed':19858,
        'all_feature_blocks_hash_verified':True,'source_data_hashes_match':True,
        'method':'Saved models scored every candidate from losslessly compressed float32 features; no cached scores used.',
        'public_score_not_remeasured':True}
    save_json(OUT/'compact_reproduction.json',receipt);print('COMPACT REPRODUCTION PASSED',csv_hash,flush=True)


if __name__=='__main__':main()
