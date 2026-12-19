"""Bounded, read-only two-pass legacy LTR compactor. PM activation only.

audit --archive A --output-dir NEW --plan P --plan-sha SHA
compact --archive A --audit-dir D --audit-sha SHA --acceptance P --acceptance-sha SHA --sink-fd FD
self-test: tiny fabricated archives only. No APIs or imports of old ML code.
Binary data ONLY through an explicitly supplied BinaryIO / inherited fd>=3;
stdout is numeric JSON. Never creates a local large extracted/compact feature file.
"""
from __future__ import annotations
import argparse
import ast
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import struct
import sys
import tarfile
import tempfile
import zipfile
from dataclasses import dataclass
import numpy as np

sys.dont_write_bytecode=True
MAGIC=b'LTRAUG1\n'
PREFIX='runs/ltr_rebuild_v1/'
BLOCK=4<<20
SMALL=32<<20
META_MAX=64<<20
EXTENSION_MAX=64<<10
EXTENSION_TOTAL=512<<10
EXTENSION_COUNT=32
JSON_MAX=1<<20
FP='61f157f065f4f013fc7caf823febb91db054d7a0478d5ff69578a861d25fbbcd'
ARTIFACTS={'alignment.npz':'9d0b880ee4f226f8e47984703f34862d7355c92174a540b56d9621db349787de',
 'candidates_dev.npy':'6b5b6044a0ef0ad585a8f35dfa44f98c44e6409cb8e5c6371c995d8f75fe56dd',
 'candidates_fit.npy':'1dbade8295f5d49eaca6897b4f0589d92664987358b32b1850e00d9ee0accc18',
 'features_dev.npy':'cd459c3de82ea8a1912e592c751358f281a9b9eac6f9c780a4a77075225ff9d2',
 'features_fit.npy':'c0e422fb8bde87f5e0e12a4a4336ee24872b0f39de38994e94f3cf922bdee13a'}
RECEIPTS={'run.json':'524ca41505220b9d67188cc29d1a03a2f02efcd1f1698c13e5d236283ec647b2',
 'prepare.json':'5f8534acc0a618482fa6783f9ff34555fdca2c54574b6a85e9f30975557cca6b',
 'environment.json':'b592d41a2a789ef4e8cd5fb84dc67e7ab4c0eecc6fb33daa1c79cef246c2157e'}
PROTOCOL={'version':1,'kind':'ltr_augment_312_42_v1','fit':16000,'dev':2000,'catalog':50000,
 'pool':400,'legacy_width':312,'new_width':42,'group':64,'covered':15708,'seed':42,
 'trees':400,'num_leaves':63,'learning_rate':.035,'min_child_samples':30,
 'colsample_bytree':.9,'reg_lambda':1.,'threads':4,'dev_early_stopping':False,
 'internal_validation_used':False,'test_used':False,'new_audit_access':False}


class Error(Exception):
    def __init__(self,code=7):self.code=code


def need(v,code=7):
    if not v:raise Error(code)


def canonical(v):return json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def digest(b):return hashlib.sha256(b).hexdigest()
def valid_sha(s):return type(s)is str and len(s)==64 and all(c in '0123456789abcdef' for c in s)


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(BLOCK),b''):h.update(b)
    return h.hexdigest()


def record(p):return {'size':Path(p).stat().st_size,'sha256':sha(p)}
def read_json(p):return json.loads(Path(p).read_bytes())


def atomic_json(p,v):
    p=Path(p);need(not p.exists(),4);tmp=p.with_name(p.name+'.tmp')
    with tmp.open('xb') as f:f.write(canonical(v)+b'\n');f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)


def memory_guard():
    """Production compactor runs in a dedicated small process, not a notebook."""
    import psutil
    need(psutil.Process().memory_info().rss<=256*1024**2,9)


@dataclass(frozen=True)
class Spec:
    fit:int=16000
    dev:int=2000
    catalog:int=50000
    pool:int=400
    width:int=312
    group:int=64
    hard:int=32
    covered:int=15708
    archive_sha:str='1578c058921762a66c0630ed440fc083ceeb801d83dd627dd2a641f8a5d7348b'
    archive_size:int=6290644823
    fingerprint:str=FP
    hashes:dict|None=None
    def member_hashes(self):return dict(self.hashes) if self.hashes is not None else {**ARTIFACTS,**RECEIPTS}


PRODUCTION=Spec()


def exact(f,n):
    need(0<=n<=META_MAX)
    chunks=[];remaining=n
    while remaining:
        b=f.read(min(remaining,BLOCK));need(bool(b),3);chunks.append(b);remaining-=len(b)
    return b''.join(chunks)


class HashReader:
    def __init__(self,f):self.f=f;self.h=hashlib.sha256();self.count=0
    def read(self,n=-1):
        need(0<=n<=META_MAX);b=self.f.read(n);self.h.update(b);self.count+=len(b);return b


def decompressed_budget(spec):
    """Fixed NPY payloads/headers, bounded metadata/extensions and TAR padding."""
    numeric=(spec.fit+spec.dev)*spec.pool*(spec.width+1)*4
    return numeric+4*4096+SMALL+3*JSON_MAX+EXTENSION_TOTAL+(8+EXTENSION_COUNT)*1024+2*tarfile.RECORDSIZE


class InflatedReader:
    """GzipFile uses size-limited decompression; never ask it for read-all.

    One extra byte distinguishes EOF at the limit from excess decompressed data.
    All other requests, including drain/trailing members, stay <=4MiB.
    """
    def __init__(self,f,limit):self.f=f;self.limit=limit;self.count=0
    def read(self,n):
        need(type(n)is int and 0<=n<=BLOCK)
        if not n:return b''
        requested=min(n,self.limit-self.count+1);need(requested>0)
        b=self.f.read(requested);need(len(b)<=requested)
        self.count+=len(b);need(self.count<=self.limit)
        return b


class ExtensionReplay:
    """Replay one validated <=64KiB extension for the stdlib parser, no seekback."""
    def __init__(self,f,payload):self.f=f;self.payload=payload;self.pos=0
    def read(self,n):
        need(type(n)is int and 0<=n<=BLOCK)
        take=min(n,len(self.payload)-self.pos);b=self.payload[self.pos:self.pos+take];self.pos+=take
        return b+self.f.read(n-take) if take<n else b
    def tell(self):return self.f.tell()-(len(self.payload)-self.pos)
    def seek(self,offset):
        need(self.pos==len(self.payload));return self.f.seek(offset)


def validate_pax(body):
    allowed={b'path',b'size',b'mtime',b'atime',b'ctime',b'uid',b'gid',b'uname',b'gname',b'hdrcharset'}
    pos=0;seen=set()
    while pos<len(body):
        space=body.find(b' ',pos,min(pos+21,len(body)))
        need(space>pos and body[pos:space].isdigit())
        size=int(body[pos:space]);need(5<=size<=len(body)-pos)
        record=body[space+1:pos+size];need(record.endswith(b'\n'))
        key,equals,value=record[:-1].partition(b'=')
        need(equals==b'=' and key in allowed and key not in seen and b'\0' not in value)
        value.decode('utf-8',errors='strict');seen.add(key)
        if key in (b'size',b'uid',b'gid'):need(0<len(value)<=20 and value.isdigit())
        if key==b'hdrcharset':need(value==b'ISO-IR 10646 2000 UTF-8')
        pos+=size
    need(pos==len(body) and bool(seen))


class BoundedTarInfo(tarfile.TarInfo):
    """Gate extensions BEFORE TarInfo dispatch/reads, including recursive headers."""
    def _proc_member(self,tar):
        need(self.type!=tarfile.GNUTYPE_SPARSE)
        extension=self.type in (tarfile.XHDTYPE,tarfile.XGLTYPE,tarfile.SOLARIS_XHDTYPE,
                               tarfile.GNUTYPE_LONGNAME,tarfile.GNUTYPE_LONGLINK)
        if extension:
            need(type(self.size)is int and 0<self.size<=EXTENSION_MAX)
            count=getattr(tar,'_ltr_extension_count',0)+1
            total=getattr(tar,'_ltr_extension_total',0)+self.size
            need(count<=EXTENSION_COUNT and total<=EXTENSION_TOTAL)
            tar._ltr_extension_count=count;tar._ltr_extension_total=total
        return super()._proc_member(tar)
    def _extension_payload(self,tar):
        size=self._block(self.size);need(size<=EXTENSION_MAX)
        payload=tar.fileobj.read(size)
        need(len(payload)==size and not any(payload[self.size:]))
        return payload
    def _proc_pax(self,tar):
        payload=self._extension_payload(tar);validate_pax(payload[:self.size])
        original=tar.fileobj;tar.fileobj=ExtensionReplay(original,payload)
        try:return super()._proc_pax(tar)
        finally:tar.fileobj=original
    def _proc_gnulong(self,tar):
        payload=self._extension_payload(tar);body=payload[:self.size]
        need(body.endswith(b'\0') and b'\0' not in body[:-1])
        body[:-1].decode('utf-8',errors='strict')
        original=tar.fileobj;tar.fileobj=ExtensionReplay(original,payload)
        try:return super()._proc_gnulong(tar)
        finally:tar.fileobj=original


def npy_details(reader):
    """Validate the literal header before NumPy can allocate from its dimensions."""
    pre=exact(reader,8);need(pre[:6]==b'\x93NUMPY' and pre[6:8] in (b'\x01\x00',b'\x02\x00'))
    n=int.from_bytes(exact(reader,2 if pre[6]==1 else 4),'little');need(0<n<=4096)
    d=ast.literal_eval(exact(reader,n).decode('latin1'))
    need(type(d)is dict and set(d)=={'descr','fortran_order','shape'} and d['fortran_order']is False)
    need(type(d['shape'])is tuple and all(type(v)is int and v>=0 for v in d['shape']))
    need(type(d['descr'])is str)
    dtype=np.dtype(d['descr']);need(not dtype.hasobject and dtype.fields is None and dtype.byteorder!='>')
    return {'shape':list(d['shape']),'dtype':dtype.str,'header_bytes':reader.count},dtype


def npy_header(reader,shape,dtype):
    need(type(shape)is tuple and all(type(v)is int and v>=0 for v in shape))
    info,actual=npy_details(reader)
    need(tuple(info['shape'])==shape and actual==np.dtype(dtype))
    return info


def alignment_header(reader,name,size,spec):
    """Bound each exact alignment member's dimensions/type/bytes before np.load."""
    rows={'fit_indices.npy':spec.fit,'dev_indices.npy':spec.dev,'fit_labels.npy':spec.fit,
          'dev_labels.npy':spec.dev,'fit_query_ids.npy':spec.fit,'dev_query_ids.npy':spec.dev,
          'catalog_item_ids.npy':spec.catalog}
    need(name in rows or name=='classes.npy')
    info,dtype=npy_details(reader);shape=info['shape'];need(len(shape)==1)
    if name=='classes.npy':need(shape[0]<=spec.fit)
    else:need(shape[0]==rows[name])
    if name.endswith('_labels.npy'):need(dtype==np.dtype('<i4'))
    elif name.endswith('_indices.npy'):need(dtype.kind in 'iu' and dtype.itemsize in (4,8))
    else:need(dtype.kind in 'US' and dtype.itemsize>0)
    payload=math.prod(shape)*dtype.itemsize
    need(payload<=SMALL and info['header_bytes']+payload==size)
    return info


def walk_archive(path,spec,callback):
    """Forward-only, all member bytes hashed. Never extracts TAR paths to disk."""
    path=Path(path);need(path.is_file() and not path.is_symlink(),3)
    before=path.stat();need(before.st_size==spec.archive_size)
    expected=spec.member_hashes();seen={}
    with path.open('rb') as source:
        if spec is PRODUCTION:memory_guard()
        raw=HashReader(source)
        with gzip.GzipFile(fileobj=raw,mode='rb') as compressed:
            inflated=InflatedReader(compressed,decompressed_budget(spec))
            with tarfile.open(fileobj=inflated,mode='r|',bufsize=1<<20,tarinfo=BoundedTarInfo) as tar:
                for m in tar:
                    if spec is PRODUCTION:memory_guard()
                    need(m.isfile() and not m.issym() and not m.islnk() and not m.linkname)
                    name=m.name;need(name.startswith(PREFIX) and '\\' not in name and '..' not in PurePosixPath(name).parts)
                    short=name[len(PREFIX):];need(short in expected and short not in seen and '/' not in short)
                    stream=tar.extractfile(m);need(stream is not None);r=HashReader(stream)
                    info=callback(short,m,r)
                    while r.count<m.size:
                        b=r.read(min(BLOCK,m.size-r.count));need(bool(b),3)
                    need(r.count==m.size and r.h.hexdigest()==expected[short])
                    seen[short]={'size':m.size,'sha256':r.h.hexdigest(),**(info or {})}
                    if spec is PRODUCTION:memory_guard()
            # Also bound discarded padding/trailing gzip members and validate CRC/EOF.
            while inflated.read(BLOCK):pass
        # tar end markers can precede gzip trailer/padding. Finish the RAW hash.
        while raw.read(BLOCK):pass
        need(raw.count==spec.archive_size and raw.h.hexdigest()==spec.archive_sha)
    need(set(seen)==set(expected))
    after=path.stat();need((before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns))
    return seen


def select_positions(pool,labels,spec):
    need(pool.shape==(spec.fit,spec.pool) and pool.dtype==np.int32 and labels.shape==(spec.fit,) and labels.dtype==np.int32)
    covered=np.flatnonzero(np.any(pool==labels[:,None],axis=1)).astype(np.int32)
    need(len(covered)==spec.covered)
    selected=np.empty((len(covered),spec.group),np.int32);rng=np.random.default_rng(42)
    for n,row in enumerate(covered):
        positive=np.flatnonzero(pool[row]==labels[row]);need(len(positive)==1)
        negative=np.flatnonzero(pool[row]!=labels[row]);hard=negative[:spec.hard]
        tail=rng.choice(negative[spec.hard:],spec.group-1-len(hard),replace=False)
        selected[n]=np.r_[positive,hard,tail]
    return covered,selected


def audit_archive(archive,output_dir,plan_sha,*,spec=PRODUCTION):
    """Pass1. Internal spec argument exists for fabricated tests, never a CLI flag."""
    need(valid_sha(plan_sha));out=Path(output_dir);need(not out.exists(),4)
    blobs={};headers={}
    def inspect(name,m,r):
        if name.startswith('features_'):
            split=name[9:-4];rows=spec.fit if split=='fit' else spec.dev
            info=npy_header(r,(rows,spec.pool,spec.width),'<f4');need(m.size==r.count+rows*spec.pool*spec.width*4)
            headers[name]=info;return info
        need(m.size<=(JSON_MAX if name.endswith('.json') else SMALL))
        if name.startswith('candidates_'):
            split=name[11:-4];rows=spec.fit if split=='fit' else spec.dev
            before=r.count;header=npy_header(r,(rows,spec.pool),'<i4')
            need(m.size==r.count+rows*spec.pool*4)
            # Reconstruct only this small numeric file from a bounded second in-memory header.
            buf=io.BytesIO();np.lib.format.write_array_header_1_0(buf,{'descr':'<i4','fortran_order':False,'shape':(rows,spec.pool)})
            payload=exact(r,m.size-r.count)
            blobs[name]=buf.getvalue()+payload
            return None
        blobs[name]=exact(r,m.size);return None
    members=walk_archive(archive,spec,inspect)
    run=json.loads(blobs['run.json']);prepared=json.loads(blobs['prepare.json'])
    need(run['fingerprint']==prepared['fingerprint']==spec.fingerprint)
    need(run['width']==spec.width and run['candidates']==spec.pool and run['folds']==4 and run['seed']==42)
    need(prepared['features']==spec.width and prepared['fit_in_sample_features']is False and prepared['audit_scored']is False)
    need(prepared['artifacts']=={k:spec.member_hashes()[k] for k in ARTIFACTS})
    arrays={}
    for split,rows in (('fit',spec.fit),('dev',spec.dev)):
        v=np.load(io.BytesIO(blobs['candidates_'+split+'.npy']),allow_pickle=False)
        need(v.dtype==np.int32 and v.shape==(rows,spec.pool))
        need(bool(((v>=0)&(v<spec.catalog)).all()) and bool((np.diff(np.sort(v,axis=1),axis=1)>0).all()))
        arrays[split+'_pool']=v
    with zipfile.ZipFile(io.BytesIO(blobs['alignment.npz'])) as zipdata:
        entries=zipdata.infolist();need(len(entries)==8 and len({e.filename for e in entries})==8)
        need({e.filename for e in entries}=={'fit_indices.npy','dev_indices.npy','fit_labels.npy','dev_labels.npy',
            'fit_query_ids.npy','dev_query_ids.npy','classes.npy','catalog_item_ids.npy'})
        need(sum(e.file_size for e in entries)<=SMALL and all(e.file_size<=SMALL for e in entries))
        for entry in entries:
            need(entry.filename.endswith('.npy') and '/' not in entry.filename and '\\' not in entry.filename and not entry.flag_bits&1)
            # No pickle/object arrays; restrict the payload bound before numpy allocation.
            with zipdata.open(entry) as f:
                alignment_header(HashReader(f),entry.filename,entry.file_size,spec)
    with np.load(io.BytesIO(blobs['alignment.npz']),allow_pickle=False) as z:
        need(set(z.files)=={'fit_indices','dev_indices','fit_labels','dev_labels','fit_query_ids','dev_query_ids','classes','catalog_item_ids'})
        orders={}
        for split,rows in (('fit',spec.fit),('dev',spec.dev)):
            gold=z[split+'_labels'];need(gold.dtype==np.int32 and gold.shape==(rows,) and bool(((gold>=0)&(gold<spec.catalog)).all()))
            arrays[split+'_gold']=gold.copy();ids=z[split+'_query_ids'];indices=z[split+'_indices']
            need(ids.shape==(rows,) and ids.dtype.kind in 'US' and len(set(ids.tolist()))==rows)
            need(indices.shape==(rows,) and indices.dtype.kind in 'iu' and len(np.unique(indices))==rows)
            orders[split+'_order_sha256']=digest(canonical(ids.astype(str).tolist()))
        ids=z['catalog_item_ids'];need(ids.shape==(spec.catalog,) and ids.dtype.kind in 'US' and len(set(ids.tolist()))==spec.catalog)
        orders['catalog_order_sha256']=digest(canonical(ids.astype(str).tolist()))
    arrays['fit_rows'],arrays['fit_positions']=select_positions(arrays['fit_pool'],arrays['fit_gold'],spec)
    if spec is PRODUCTION:memory_guard()
    out.mkdir(parents=True)
    with (out/'audit_metadata.npz').open('xb') as f:np.savez(f,**arrays)
    receipt={'version':1,'kind':'ltr_augment_audit_v1','source_sha256':sha(__file__),'plan_sha256':plan_sha,
        'archive':{'size':spec.archive_size,'sha256':spec.archive_sha},'members':members,'legacy_fingerprint':spec.fingerprint,
        'spec':{k:getattr(spec,k) for k in ('fit','dev','catalog','pool','width','group','hard','covered')},
        'alignment':orders,'metadata':record(out/'audit_metadata.npz'),'sampler':'ownpositive+leading32+seed42tail31',
        'root_order_label_verified':False,'root_fold_proofs_verified':False,'historical_negative_blocking':True,
        'training_performed':False,'audit_quality_used':False,'test_used':False}
    atomic_json(out/'audit.json',receipt);return receipt


def load_audit(directory,expected,spec=PRODUCTION):
    root=Path(directory);need(valid_sha(expected) and sha(root/'audit.json')==expected)
    m=read_json(root/'audit.json');need(m['kind']=='ltr_augment_audit_v1' and m['version']==1)
    need(m['source_sha256']==sha(__file__) and m['archive']=={'size':spec.archive_size,'sha256':spec.archive_sha})
    need(m['spec']=={k:getattr(spec,k) for k in ('fit','dev','catalog','pool','width','group','hard','covered')})
    need(record(root/'audit_metadata.npz')==m['metadata'] and m['metadata']['size']<=META_MAX)
    with np.load(root/'audit_metadata.npz',allow_pickle=False) as z:arrays={k:z[k].copy() for k in z.files}
    need(set(arrays)=={'fit_pool','dev_pool','fit_gold','dev_gold','fit_rows','fit_positions'})
    rows,pos=select_positions(arrays['fit_pool'],arrays['fit_gold'],spec)
    need(np.array_equal(rows,arrays['fit_rows']) and np.array_equal(pos,arrays['fit_positions']))
    return m,arrays


def check_acceptance(value,audit,audit_sha):
    need(value['version']==1 and value['kind']=='ltr_augment_input_acceptance_v1' and value['signed_by']=='PM')
    need(value['audit_sha256']==audit_sha and value['metadata_sha256']==audit['metadata']['sha256'])
    need(value['plan_sha256']==audit['plan_sha256'] and value['alignment']==audit['alignment'])
    need(all(value[k]is True for k in ('order_label_verified','fold_proofs_verified','historical_negative_blocking_acknowledged')))
    need(valid_sha(value['recipe_sha256']) and type(value['original_ltr_slot'])is str and bool(value['original_ltr_slot']) and value['new_ltr_weight']==1)


class StreamWriter:
    def __init__(self,sink):self.sink=sink;self.h=hashlib.sha256();self.bytes=0;self.write(MAGIC)
    def write(self,b):
        view=memoryview(b)
        while view:
            n=self.sink.write(view);need(type(n)is int and 0<n<=len(view),3);view=view[n:]
        self.h.update(b);self.bytes+=len(b)
    def frame(self,header,payload=b'',final=False):
        need(len(payload)<=META_MAX);head={**header,'payload_bytes':len(payload),'payload_sha256':digest(payload)}
        b=canonical(head);need(len(b)<=1<<20)
        if final:
            # The final seal authenticates all preceding frames; no circular hash.
            for value in (struct.pack('<I',len(b)),b,payload):
                view=memoryview(value)
                while view:
                    n=self.sink.write(view);need(type(n)is int and 0<n<=len(view),3);view=view[n:]
        else:self.write(struct.pack('<I',len(b)));self.write(b);self.write(payload)


def compact_archive(archive,audit_dir,audit_sha,acceptance,sink,*,spec=PRODUCTION):
    """Pass2 -> caller-owned private BinaryIO, no destination path/network logic."""
    audit,arrays=load_audit(audit_dir,audit_sha,spec);check_acceptance(acceptance,audit,audit_sha)
    writer=StreamWriter(sink);metadata=(Path(audit_dir)/'audit_metadata.npz').read_bytes()
    writer.frame({'kind':'metadata','version':1,'audit_sha256':audit_sha,'audit':audit,'acceptance':acceptance},metadata)
    row_lookup={int(row):i for i,row in enumerate(arrays['fit_rows'])};counts={'fit':0,'dev':0};legacy={s:hashlib.sha256() for s in counts}
    def compact(name,m,r):
        if not name.startswith('features_'):return None
        split=name[9:-4];n=spec.fit if split=='fit' else spec.dev
        info=npy_header(r,(n,spec.pool,spec.width),'<f4');need(all(info[k]==audit['members'][name][k] for k in info))
        need(info['header_bytes']+n*spec.pool*spec.width*4==m.size)
        for row in range(n):
            raw=exact(r,spec.pool*spec.width*4)
            if split=='fit' and row not in row_lookup:continue
            values=np.frombuffer(raw,dtype='<f4').reshape(spec.pool,spec.width);need(bool(np.isfinite(values).all()),6)
            chosen=arrays['fit_positions'][row_lookup[row]] if split=='fit' else np.arange(spec.pool)
            payload=np.ascontiguousarray(values[chosen]).tobytes();legacy[split].update(payload)
            writer.frame({'kind':'rows','split':split,'query_row':row,'rows':len(chosen),'columns':spec.width,'dtype':'<f4'},payload)
            counts[split]+=1
            if spec is PRODUCTION and row%64==0:memory_guard()
        return info
    members=walk_archive(archive,spec,compact);need(members==audit['members'])
    need(counts=={'fit':spec.covered,'dev':spec.dev})
    result={'kind':'end','complete':True,'stream_sha256':writer.h.hexdigest(),'preceding_bytes':writer.bytes,
        'queries':counts,'legacy_slice_sha256':{s:h.hexdigest() for s,h in legacy.items()},'source_verified':True}
    writer.frame(result,final=True)
    if hasattr(sink,'flush'):sink.flush()
    return {'queries':sum(counts.values()),'complete':1,'stream_bytes':writer.bytes}


def synthetic_fixture(root):
    """Fabricated source archive; never opens a provided path."""
    spec=Spec(fit=6,dev=2,catalog=16,pool=8,width=3,group=4,hard=2,covered=5,fingerprint='1'*64)
    files={};arrays={}
    def npy(a):
        b=io.BytesIO();np.save(b,a,allow_pickle=False);return b.getvalue()
    for split,n in (('fit',6),('dev',2)):
        arrays[split+'_pool']=np.tile(np.arange(8,dtype=np.int32),(n,1))
        arrays[split+'_features']=np.arange(n*8*3,dtype=np.float32).reshape(n,8,3)+(.5 if split=='dev' else 0)
        files['candidates_'+split+'.npy']=npy(arrays[split+'_pool']);files['features_'+split+'.npy']=npy(arrays[split+'_features'])
    arrays['fit_gold']=np.array([0,1,2,3,4,15],np.int32);arrays['dev_gold']=np.array([12,13],np.int32)
    z=io.BytesIO();np.savez(z,fit_indices=np.arange(6),dev_indices=np.arange(6,8),
        fit_labels=arrays['fit_gold'],dev_labels=arrays['dev_gold'],fit_query_ids=np.array(['f'+str(i) for i in range(6)]),
        dev_query_ids=np.array(['d0','d1']),classes=np.array(['synthetic']),catalog_item_ids=np.array(['p'+str(i) for i in range(16)]))
    files['alignment.npz']=z.getvalue()
    files['run.json']=canonical({'fingerprint':spec.fingerprint,'width':3,'candidates':8,'folds':4,'seed':42})
    files['prepare.json']=canonical({'fingerprint':spec.fingerprint,'features':3,'fit_in_sample_features':False,'audit_scored':False,
        'artifacts':{n:digest(files[n]) for n in ARTIFACTS}})
    files['environment.json']=b'{}'
    archive=Path(root)/'fabricated.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        # Deliberately adverse order: huge features conceptually before metadata.
        for name in ['features_fit.npy','features_dev.npy',*sorted(set(files)-{'features_fit.npy','features_dev.npy'})]:
            info=tarfile.TarInfo(PREFIX+name);info.size=len(files[name]);tar.addfile(info,io.BytesIO(files[name]))
    from dataclasses import replace
    spec=replace(spec,archive_sha=sha(archive),archive_size=archive.stat().st_size,hashes={n:digest(b) for n,b in files.items()})
    return archive,spec,arrays


def synthetic_acceptance(audit,audit_sha):
    return {'version':1,'kind':'ltr_augment_input_acceptance_v1','signed_by':'PM','audit_sha256':audit_sha,
        'metadata_sha256':audit['metadata']['sha256'],'plan_sha256':audit['plan_sha256'],'alignment':audit['alignment'],
        'order_label_verified':True,'fold_proofs_verified':True,'historical_negative_blocking_acknowledged':True,
        'recipe_sha256':'a'*64,'original_ltr_slot':'synthetic','new_ltr_weight':1}


def self_test():
    from dataclasses import replace
    checks=0
    def check(v):
        nonlocal checks
        assert v;checks+=1
    def reject(fn):
        try:fn()
        except (Error,ValueError,EOFError,tarfile.TarError):check(True)
        else:check(False)
    def literal_header(shape,descr='<i4',fortran=False,extra=None,version=1):
        fields={'descr':descr,'fortran_order':fortran,'shape':shape}
        if extra:fields.update(extra)
        body=(repr(fields)+'\n').encode('latin1')
        prefix=b'\x93NUMPY'+bytes((version,0))
        return prefix+len(body).to_bytes(2 if version==1 else 4,'little')+body
    for version in (1,2):
        raw=literal_header((1,),version=version)
        check(npy_header(HashReader(io.BytesIO(raw)),(1,),'<i4')['shape']==[1])
        for shape in ((True,),(1.0,),[1],(-1,),(1.5,)):
            raw=literal_header(shape,version=version)
            reject(lambda raw=raw:npy_header(HashReader(io.BytesIO(raw)),(1,),'<i4'))
    shape_spec=Spec(fit=6,dev=2,catalog=16)
    for name,shape,descr in (('fit_labels.npy',(6,),'<i4'),('fit_indices.npy',(6,),'<i8'),
        ('fit_query_ids.npy',(6,),'<U2'),('classes.npy',(2,),'|S2'),('catalog_item_ids.npy',(16,),'<U2')):
        raw=literal_header(shape,descr)
        check(alignment_header(HashReader(io.BytesIO(raw)),name,len(raw)+math.prod(shape)*np.dtype(descr).itemsize,shape_spec)['shape']==list(shape))
    for shape,descr,fortran,extra in (((6.0,),'<i4',False,None),((True,),'<i4',False,None),
        ([6],'<i4',False,None),((-1,),'<i4',False,None),((2,3),'<i4',False,None),
        ((7,),'<i4',False,None),((6,),'<f4',False,None),((6,),'>i4',False,None),
        ((6,),'<i4',True,None),((6,),'<i4',False,{'unexpected':1}),((6,),'|O',False,None)):
        raw=literal_header(shape,descr,fortran,extra)
        reject(lambda raw=raw:alignment_header(HashReader(io.BytesIO(raw)),'fit_labels.npy',len(raw)+24,shape_spec))
    for name,shape,descr in (('classes.npy',(7,),'|S1'),('fit_query_ids.npy',(6,),'|S16777216'),('fit_indices.npy',(6,),'|b1')):
        raw=literal_header(shape,descr)
        reject(lambda raw=raw,name=name:alignment_header(HashReader(io.BytesIO(raw)),name,len(raw)+24,shape_spec))
    raw=literal_header((6,))
    reject(lambda:alignment_header(HashReader(io.BytesIO(raw)),'fit_labels.npy',len(raw)+25,shape_spec))
    with tempfile.TemporaryDirectory(prefix='ltr_stream_synthetic_') as td:
        root=Path(td);archive,spec,original=synthetic_fixture(root);before=record(archive)
        audit=audit_archive(archive,root/'audit','f'*64,spec=spec);h=sha(root/'audit/audit.json')
        loaded,a=load_audit(root/'audit',h,spec);check(loaded==audit)
        check(a['fit_rows'].tolist()==[0,1,2,3,4] and a['fit_positions'].shape==(5,4))
        check(bool((np.take_along_axis(a['fit_pool'][a['fit_rows']],a['fit_positions'][:,0:1],axis=1).ravel()==a['fit_gold'][a['fit_rows']]).all()))
        check({p.name for p in (root/'audit').iterdir()}=={'audit.json','audit_metadata.npz'})
        acceptance=synthetic_acceptance(audit,h);sink=io.BytesIO()
        result=compact_archive(archive,root/'audit',h,acceptance,sink,spec=spec);check(result['complete']==1)
        raw=sink.getvalue();check(raw.startswith(MAGIC))
        f=io.BytesIO(raw);check(exact(f,len(MAGIC))==MAGIC);chunks={'fit':[],'dev':[]};end=None;hasher=hashlib.sha256(MAGIC)
        while True:
            length=exact(f,4);header_raw=exact(f,int.from_bytes(length,'little'));head=json.loads(header_raw);payload=exact(f,head['payload_bytes'])
            check(digest(payload)==head['payload_sha256'])
            if head['kind']=='end':end=head;break
            hasher.update(length+header_raw+payload)
            if head['kind']=='rows':chunks[head['split']].append(np.frombuffer(payload,'<f4').reshape(head['rows'],3).copy())
        check(end['stream_sha256']==hasher.hexdigest() and f.read()==b'')
        expected=np.stack([original['fit_features'][r,p] for r,p in zip(a['fit_rows'],a['fit_positions'])])
        check(np.array_equal(np.stack(chunks['fit']),expected))
        check(np.array_equal(np.stack(chunks['dev']),original['dev_features']))
        check(record(archive)==before)
        sink2=io.BytesIO();compact_archive(archive,root/'audit',h,acceptance,sink2,spec=spec);check(raw==sink2.getvalue())
        reject(lambda:load_audit(root/'audit','0'*64,spec))
        reject(lambda:audit_archive(archive,root/'bad','f'*64,spec=replace(spec,archive_sha='0'*64)))
        reject(lambda:compact_archive(archive,root/'audit',h,{**acceptance,'order_label_verified':False},io.BytesIO(),spec=spec))
        reject(lambda:select_positions(a['fit_pool'],a['fit_gold'],replace(spec,covered=6)))
        reject(lambda:parser().parse_args(['compact','--sink-fd','1']))
        reject(lambda:npy_header(HashReader(io.BytesIO(b'notnpy00')),(2,),'<i4'))
        class Partial(io.BytesIO):
            def write(self,b):return super().write(bytes(b[:7]))
        partial=Partial();compact_archive(archive,root/'audit',h,acceptance,partial,spec=spec);check(partial.getvalue()==raw)
        # Crafted tiny alignment member must be refused BEFORE NumPy receives
        # the NPZ and can allocate from a float-valued shape. No real archive.
        with tarfile.open(archive,'r:gz') as tar:
            files={m.name[len(PREFIX):]:tar.extractfile(m).read() for m in tar}
        alignment=io.BytesIO()
        with zipfile.ZipFile(io.BytesIO(files['alignment.npz'])) as old,zipfile.ZipFile(alignment,'w') as new:
            for name in old.namelist():
                value=old.read(name)
                if name=='fit_labels.npy':value=literal_header((6.0,))+original['fit_gold'].tobytes()
                new.writestr(name,value)
        files['alignment.npz']=alignment.getvalue()
        prepared=json.loads(files['prepare.json']);prepared['artifacts']['alignment.npz']=digest(files['alignment.npz'])
        files['prepare.json']=canonical(prepared);bad_archive=root/'bad_header_synthetic.tar.gz'
        with tarfile.open(bad_archive,'w:gz') as tar:
            for name,value in files.items():
                info=tarfile.TarInfo(PREFIX+name);info.size=len(value);tar.addfile(info,io.BytesIO(value))
        bad_spec=replace(spec,archive_sha=sha(bad_archive),archive_size=bad_archive.stat().st_size,hashes={n:digest(v) for n,v in files.items()})
        original_load=np.load;alignment_loads=[]
        def guarded_load(file,*args,**kwargs):
            if isinstance(file,io.BytesIO) and file.getvalue().startswith(b'PK'):
                alignment_loads.append(1);raise AssertionError('allocation path reached')
            return original_load(file,*args,**kwargs)
        try:
            np.load=guarded_load
            reject(lambda:audit_archive(bad_archive,root/'bad_header_audit','f'*64,spec=bad_spec))
        finally:np.load=original_load
        check(not alignment_loads and not(root/'bad_header_audit').exists())
        # B1: extension dispatch precedes normal callbacks. Every archive below
        # is fabricated here; the 1GiB size is HEADER ONLY, never allocated.
        base_files=files.copy()
        with tarfile.open(archive,'r:gz') as tar:
            base_files={m.name[len(PREFIX):]:tar.extractfile(m).read() for m in tar}
        def member(kind,name,size,body=b'',pad=True):
            info=tarfile.TarInfo(name);info.type=kind;info.size=size
            return info.tobuf(format=tarfile.GNU_FORMAT)+body+(b'\0'*((-len(body))%512) if pad else b'')
        def pax_record(key,value):
            body=key+b'='+value+b'\n';length=len(body)+2
            while True:
                raw=str(length).encode()+b' '+body
                if len(raw)==length:return raw
                length=len(raw)
        def fabricated_case(name,data):
            p=root/(name+'.tar.gz');p.write_bytes(gzip.compress(data,compresslevel=1,mtime=0))
            return p,replace(spec,archive_sha=sha(p),archive_size=p.stat().st_size)
        observed=[];original_stream_read=tarfile._Stream.read
        def guarded_stream_read(stream,size):
            observed.append(size)
            if size>BLOCK:raise AssertionError('unbounded extension read requested')
            return original_stream_read(stream,size)
        try:
            tarfile._Stream.read=guarded_stream_read
            for i,kind in enumerate((tarfile.XHDTYPE,tarfile.XGLTYPE,tarfile.SOLARIS_XHDTYPE,
                                     tarfile.GNUTYPE_LONGNAME,tarfile.GNUTYPE_LONGLINK)):
                bad,bs=fabricated_case('oversized_'+str(i),member(kind,'extension',1<<30,pad=False))
                observed.clear();out=root/('oversized_audit_'+str(i))
                reject(lambda bad=bad,bs=bs,out=out:audit_archive(bad,out,'f'*64,spec=bs))
                check(bool(observed) and max(observed)<=512 and not out.exists())
            for i,kind in enumerate((tarfile.XHDTYPE,tarfile.GNUTYPE_LONGNAME,tarfile.GNUTYPE_LONGLINK)):
                corrupt=b'999 mtime=1\n' if kind==tarfile.XHDTYPE else b'unterminated'
                bad,bs=fabricated_case('corrupt_extension_'+str(i),member(kind,'extension',len(corrupt),corrupt))
                out=root/('corrupt_extension_audit_'+str(i))
                reject(lambda bad=bad,bs=bs,out=out:audit_archive(bad,out,'f'*64,spec=bs));check(not out.exists())
                bad,bs=fabricated_case('truncated_extension_'+str(i),member(kind,'extension',64,b'x',pad=False))
                out=root/('truncated_extension_audit_'+str(i))
                reject(lambda bad=bad,bs=bs,out=out:audit_archive(bad,out,'f'*64,spec=bs));check(not out.exists())
            sparse=pax_record(b'GNU.sparse.map',b'0,1')
            bad,bs=fabricated_case('pax_sparse',member(tarfile.XHDTYPE,'extension',len(sparse),sparse))
            reject(lambda:audit_archive(bad,root/'pax_sparse_audit','f'*64,spec=bs))
            sparse_header=member(tarfile.GNUTYPE_SPARSE,'sparse',1<<30,pad=False)
            bad,bs=fabricated_case('gnu_sparse',sparse_header)
            reject(lambda:audit_archive(bad,root/'gnu_sparse_audit','f'*64,spec=bs))
            small=pax_record(b'mtime',b'1.5')
            nested=member(tarfile.XHDTYPE,'extension',len(small),small)*(EXTENSION_COUNT+1)
            bad,bs=fabricated_case('too_many_extensions',nested)
            reject(lambda:audit_archive(bad,root/'too_many_audit','f'*64,spec=bs))
            large=pax_record(b'uname',b'x'*(EXTENSION_MAX-40));check(len(large)<=EXTENSION_MAX)
            nested=member(tarfile.XHDTYPE,'extension',len(large),large)*(EXTENSION_TOTAL//len(large)+1)
            bad,bs=fabricated_case('extension_total',nested)
            reject(lambda:audit_archive(bad,root/'extension_total_audit','f'*64,spec=bs))
        finally:tarfile._Stream.read=original_stream_read
        # Preserve ordinary short global/local PAX metadata from Python writers.
        pax_archive=root/'valid_pax.tar.gz'
        with tarfile.open(pax_archive,'w:gz',format=tarfile.PAX_FORMAT,pax_headers={'mtime':'1.5'}) as tar:
            for name,value in base_files.items():
                info=tarfile.TarInfo(PREFIX+name);info.size=len(value);info.mtime=2.25
                tar.addfile(info,io.BytesIO(value))
        ps=replace(spec,archive_sha=sha(pax_archive),archive_size=pax_archive.stat().st_size)
        pa=audit_archive(pax_archive,root/'pax_audit','f'*64,spec=ps)
        check(pa['members']==audit['members'] and pa['alignment']==audit['alignment'])
        ph=sha(root/'pax_audit/audit.json');pstream=io.BytesIO()
        check(compact_archive(pax_archive,root/'pax_audit',ph,synthetic_acceptance(pa,ph),pstream,spec=ps)['complete']==1)
        # Valid bounded GNU longname resolves to the exact whitelisted member.
        first='features_fit.npy';name=(PREFIX+first).encode()+b'\0'
        body=member(tarfile.GNUTYPE_LONGNAME,'././@LongLink',len(name),name)
        body+=member(tarfile.REGTYPE,'placeholder',len(base_files[first]),base_files[first])
        for short,value in base_files.items():
            if short!=first:body+=member(tarfile.REGTYPE,PREFIX+short,len(value),value)
        body+=b'\0'*1024
        gn,gs=fabricated_case('valid_gnu_name',body)
        ga=audit_archive(gn,root/'gnu_audit','f'*64,spec=gs);check(ga['members']==audit['members'])
        # Budget counts decompressed trailing padding, not just yielded members.
        budget_archive=root/'decompressed_over_budget.tar.gz';limit=decompressed_budget(spec)
        with gzip.GzipFile(filename=str(budget_archive),mode='wb',compresslevel=1,mtime=0) as out:
            out.write(body);remaining=limit+1-len(body)
            while remaining:
                size=min(BLOCK,remaining);out.write(b'\0'*size);remaining-=size
        bs=replace(spec,archive_sha=sha(budget_archive),archive_size=budget_archive.stat().st_size)
        reject(lambda:audit_archive(budget_archive,root/'budget_audit','f'*64,spec=bs))
        check(not(root/'budget_audit').exists())
        bounded_source=io.BytesIO(b'x'*16);bounded=InflatedReader(bounded_source,8)
        reject(lambda:bounded.read(16));check(bounded_source.tell()==9)
        reject(lambda:InflatedReader(io.BytesIO(b''),8).read(BLOCK+1))
        # In a simulated bad second pass, no final wire seal may be emitted.
        bad,bs=fabricated_case('second_pass_extension',member(tarfile.XHDTYPE,'extension',1<<30,pad=False))
        forged=root/'second_pass_audit';forged.mkdir()
        (forged/'audit_metadata.npz').write_bytes((root/'audit/audit_metadata.npz').read_bytes())
        fa={**audit,'archive':{'size':bs.archive_size,'sha256':bs.archive_sha}};atomic_json(forged/'audit.json',fa)
        fh=sha(forged/'audit.json');output=io.BytesIO()
        reject(lambda:compact_archive(bad,forged,fh,synthetic_acceptance(fa,fh),output,spec=bs))
        check(b'"kind":"end"' not in output.getvalue())
    return {'checks':checks,'actual_archive':0,'provided_data':0,'network':0}


class Parser(argparse.ArgumentParser):
    def error(self,message):raise Error(2)


def parser():
    p=Parser(description=__doc__);sub=p.add_subparsers(dest='command',required=True,parser_class=Parser);sub.add_parser('self-test')
    a=sub.add_parser('audit');a.add_argument('--archive',required=True);a.add_argument('--output-dir',required=True)
    a.add_argument('--plan',required=True);a.add_argument('--plan-sha',required=True)
    a=sub.add_parser('compact')
    for n in ('archive','audit-dir','audit-sha','acceptance','acceptance-sha'):a.add_argument('--'+n,required=True)
    a.add_argument('--sink-fd',type=int,required=True)
    return p


def main(argv=None):
    try:
        a=parser().parse_args(argv)
        if a.command=='self-test':v=self_test()
        elif a.command=='audit':
            need(valid_sha(a.plan_sha) and sha(a.plan)==a.plan_sha and read_json(a.plan)['protocol']==PROTOCOL)
            audit_archive(a.archive,a.output_dir,a.plan_sha);v={'audited':1,'fit':16000,'dev':2000,'covered':15708}
        else:
            need(a.sink_fd>=3,2);need(valid_sha(a.acceptance_sha) and sha(a.acceptance)==a.acceptance_sha)
            with os.fdopen(os.dup(a.sink_fd),'wb') as sink:v=compact_archive(a.archive,a.audit_dir,a.audit_sha,read_json(a.acceptance),sink)
        print(json.dumps(v,sort_keys=True));return 0
    except BaseException as e:
        code=getattr(e,'code',1);code=code if type(code)is int and 0<code<256 else 1
        print(json.dumps({'error_code':code},sort_keys=True));return code


if __name__=='__main__':raise SystemExit(main())
