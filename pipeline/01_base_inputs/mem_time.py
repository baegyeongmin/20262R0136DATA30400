# Test memory: TF-IDF z with time-interval-gap and rating penalties (5 vs 5 reviews); label-free check vs null.
import random as _rnd, numpy as _np  # course rule: fixed seeds (this step uses no PyTorch)
_rnd.seed(42); _np.random.seed(42)
import json,re,numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
S='C:/Users/pure3/AppData/Local/Temp/claude/s/888738691530/scratchpad/'; P='C:/Users/pure3/Documents/2026수업/2026-2 빅데분/project_release/project_release/'
t=json.load(open(P+'train_gold.json',encoding='utf-8')); q=json.load(open(P+'test_queries.json',encoding='utf-8'))
clean=lambda s:re.sub(r'<[^>]+>|\[\[VIDEOID:[^\]]*\]\]',' ',s); doc=lambda r:' '.join(clean(x['text']) for x in r['reviews'])
yr=lambda r:np.array([x['timestamp'] for x in r['reviews']])/1000/86400/365.25+1970
Ty,Qy=np.array([yr(r) for r in t]),np.array([yr(r) for r in q])
Tr,Qr=[np.array([[x['rating'] for x in r['reviews']] for r in R]).mean(1) for R in (t,q)]
A=[doc(r) for r in t]; Q=[doc(r) for r in q]
v=TfidfVectorizer(sublinear_tf=True,min_df=2,stop_words='english',dtype=np.float32).fit(A+Q); XA,XQ=v.transform(A),v.transform(Q)
rz=lambda M:(M-M.mean(1,keepdims=True))/M.std(1,keepdims=True)
GAM,RHO=6.0,0.3
def scores(X,Y,R,s,e,excl=False):
    Zt=rz((X[s:e]@XA.T).toarray())
    gap=np.maximum(0,np.maximum(Ty.min(1)[None,:],Y[s:e].min(1)[:,None])-np.minimum(Ty.max(1)[None,:],Y[s:e].max(1)[:,None]))
    Z=Zt-GAM*gap-RHO*np.abs(R[s:e,None]-Tr[None,:])
    if excl: Zt[np.arange(e-s),np.arange(s,e)]=-99; Z[np.arange(e-s),np.arange(s,e)]=-99
    return Zt,Z
pool=np.load(S+'parent_deep.npz')['pool']; g=np.array([int(r['item_id'][1:]) for r in t]); tpos=np.full(50000,-1); tpos[g]=np.arange(20000)
pp=np.where(pool>=0,tpos[np.maximum(pool,0)],-1)
MP=np.zeros(pool.shape,np.float32); EI=np.empty((len(Q),5),np.int64); EZ=np.empty((len(Q),5),np.float32); top0,top1=[],[]
for s in range(0,len(Q),1000):
    e=min(s+1000,len(Q)); Zt,Z=scores(XQ,Qy,Qr,s,e); p=pp[s:e]
    MP[s:e]=np.where(p>=0,np.take_along_axis(Z,np.maximum(p,0),1),0)
    i=np.argpartition(-Z,5,1)[:,:5]; zz=np.take_along_axis(Z,i,1); o=np.argsort(-zz,1)
    EI[s:e]=g[np.take_along_axis(i,o,1)]; EZ[s:e]=np.take_along_axis(zz,o,1); top0.append(Zt.max(1)); top1.append(Z.max(1))
np.savez(S+'mem_time.npz',MP=MP,EI=EI,EZ=EZ)
n0,n1=[],[]
for s in range(0,20000,1000):
    e=min(s+1000,20000); Zt,Z=scores(XA,Ty,Tr,s,e,excl=True); n0.append(Zt.max(1)); n1.append(Z.max(1))
top0,top1,n0,n1=map(np.concatenate,(top0,top1,n0,n1))
print('label-free estimated TRUE memory matches among test top1, at equal null false-positive rate:')
for fp in [0.25,0.1,0.05,0.02,0.01]:
    a,b=np.quantile(n0,1-fp),np.quantile(n1,1-fp)
    print(f' FP {fp:4.2f}: tfidf {int((top0>=a).sum()-fp*len(Q)):5d}   tfidf+time {int((top1>=b).sum()-fp*len(Q)):5d}')
for th in [6,10,16]: print(f' pairs above z={th} (boosted) per query: tfidf-only n/a, time-penalized top1>={th}: {(top1>=th).mean():.3f} vs tfidf {(top0>=th).mean():.3f}')
