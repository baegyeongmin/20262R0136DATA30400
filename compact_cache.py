"""Build a lossless submission cache and a bounded cleanup plan; never delete."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np
from common import ROOT,CACHE,OUT,save_json

ARCHIVE=CACHE/'active_submission.zip'


def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def inventory():
    root=CACHE.resolve()
    assert root.parent==ROOT.resolve() and root.name=='cache'
    files=[];directories=[]
    for current,dirs,names in os.walk(root,followlinks=False):
        for name in dirs+names:
            p=Path(current)/name
            assert not p.is_symlink() and not p.is_junction(), 'Linked cache paths are not eligible for cleanup'
            assert p.resolve().is_relative_to(root)
        directories.extend(str(Path(current)/name) for name in dirs)
        for name in names:
            p=Path(current)/name;s=p.stat()
            files.append({'path':str(p),'bytes':s.st_size,'mtime_unix_ms':s.st_mtime_ns//1_000_000})
    return files,sorted(directories,key=len,reverse=True)


def build():
    assert not ARCHIVE.exists(), 'Compact archive already exists; verify it instead of overwriting it.'
    assert (CACHE/'features_next_test.npy').exists() and (CACHE/'next_phrase_features_test.npy').exists(), (
        'Full test features are unavailable. Restore/rebuild the full pipeline before creating a new compact archive.')
    files,_=inventory()
    save_json(OUT/'cache_cleanup_candidates.json',{'files':[r for r in files if not Path(r['path']).name.startswith('active_submission.zip')]})
    audit=json.loads((OUT/'oct28_audit.json').read_text())
    config=json.loads((OUT/'oct28_frozen_config.json').read_text())
    assert config['kind']=='rrf' and config['weights']=={'tree':.5,'neural':1.,'presence':.25}
    assert config['sources']['tree']=='context' and config['sources']['neural']=='refined_neural'
    assert digest(OUT/'oct28/2025320605_final.csv')==audit['sha256']
    base=np.load(CACHE/'features_next_test.npy',mmap_mode='r')
    phrase=np.load(CACHE/'next_phrase_features_test.npy',mmap_mode='r')
    assert base.shape==(19858,400,181) and phrase.shape==(19858,400,30)
    assert base.dtype==phrase.dtype==np.float32
    for name in ['features_next_test','next_phrase_features_test']:
        assert json.loads((CACHE/f'{name}.json').read_text())['completed']==19858
    members={'models/context.joblib':'ranker_context_final.joblib',
             'models/neural.pt':'ranker_refined_neural_final.pt',
             'candidates.npy':'expanded_candidates_test.npy','presence.npz':'consensus_presence_test.npz'}
    for role,name in [('tree','ranker_context_final.joblib'),('neural','ranker_refined_neural_final.pt')]:
        assert digest(CACHE/name)==audit['final_model_sha256'][role]
    manifest={'format_version':1,'rows':19858,'candidates':400,'base_width':181,'phrase_width':30,'batch_size':64,
        'dtype':'float32','compression':'lossless ZIP_DEFLATED level 1','offset':30,'weights':config['weights'],
        'csv_sha256':audit['sha256'],'members':{},'blocks':[],
        'source_data_sha256':json.loads((OUT/'data_manifest.json').read_text())['sha256'],
        'scope':'Reproduce the existing test submission; not training caches or feature generation for new queries.'}
    temporary=ARCHIVE.with_suffix('.zip.building')
    with ZipFile(temporary,'w',ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
        for member,name in members.items():
            z.write(CACHE/name,member);manifest['members'][member]=digest(CACHE/name)
        for start in range(0,len(base),64):
            end=min(start+64,len(base));values=np.concatenate([base[start:end],phrase[start:end]],axis=-1)
            assert np.isfinite(values).all()
            buffer=io.BytesIO();np.save(buffer,values,allow_pickle=False);data=buffer.getvalue()
            member=f'features/{start:05d}.npy';z.writestr(member,data)
            manifest['blocks'].append({'member':member,'start':start,'end':end,'sha256':hashlib.sha256(data).hexdigest()})
            if end%2048==0 or end==len(base):print('Lossless cache packed',end,'/',len(base),flush=True)
        z.writestr('manifest.json',json.dumps(manifest,indent=2))
    temporary.replace(ARCHIVE)
    save_json(OUT/'compact_cache_build.json',{'archive':str(ARCHIVE),'archive_sha256':digest(ARCHIVE),
        'archive_bytes':ARCHIVE.stat().st_size,'uncompressed_feature_bytes':base.nbytes+phrase.nbytes,
        'csv_sha256':audit['sha256'],'lossless':True,'blocks':len(manifest['blocks'])})
    print('Compact cache built',ARCHIVE.stat().st_size,'bytes; verify before cleaning.',flush=True)


def plan():
    assert ARCHIVE.is_file(), 'Active cache was purged. No automatic cleanup plan is available without a newly verified archive.'
    receipt=json.loads((OUT/'compact_reproduction.json').read_text())
    assert receipt['all_predictions_replayed']==19858 and receipt['csv_exactly_matches']
    assert digest(ARCHIVE)==receipt['archive_sha256']
    assert digest(OUT/'oct28/2025320605_final.csv')==receipt['csv_sha256']
    files,dirs=inventory();keep=str(ARCHIVE.resolve())
    snapshot=json.loads((OUT/'cache_cleanup_candidates.json').read_text())['files']
    known={r['path']:r for r in snapshot}
    remove=[r for r in files if r['path']!=keep and known.get(r['path'])==r]
    preserved=[r for r in files if r['path']!=keep and known.get(r['path'])!=r]
    result={'cache_root':str(CACHE.resolve()),'retained_archive':keep,'retained_sha256':receipt['archive_sha256'],
        'retained_bytes':ARCHIVE.stat().st_size,'files':remove,'empty_directory_candidates':dirs,
        'delete_bytes':sum(r['bytes'] for r in remove),'delete_files':len(remove),
        'preserved_new_or_changed_files':preserved,
        'verified_csv_sha256':receipt['csv_sha256'],'mode':'inference_only'}
    save_json(OUT/'cache_cleanup_plan.json',result)
    print('CACHE CLEANUP PLAN',json.dumps({k:result[k] for k in ['delete_bytes','delete_files','retained_bytes','mode']}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['build','plan','status'])
    stage=parser.parse_args().stage
    if stage=='build':build()
    elif stage=='plan':plan()
    else:
        files,_=inventory();print(json.dumps({'files':len(files),'bytes':sum(r['bytes'] for r in files),'compact_archive':ARCHIVE.exists()}))
