# Test memory with full metadata (time gap + time KDE + rating + verified + helpful); label-free compare vs current time-only memory.
import random as _rnd, numpy as _np  # course rule: fixed seeds (this step uses no PyTorch)
_rnd.seed(42); _np.random.seed(42)
import json,re,numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
S='C:/Users/pure3/AppData/Local/Temp/claude/s/888738691530/scratchpad/'; P='C:/Users/pure3/Documents/2026수업/2026-2 빅데분/project_release/project_release/'
t=json.load(open(P+'train_gold.json',encoding='utf-8')); q=json.load(open(P+'test_queries.json',encoding='utf-8'))
clean=lambda s:re.sub(r'<[^>]+>|\[\[VIDEOID:[^\]]*\]\]',' ',s); doc=lambda r:' '.join(clean(x['text']) for x in r['reviews'])
F=lambda R,k:np.array([[x[k] for x in r['reviews']] for r in R],dtype=np.float64)
Ty,Qy=F(t,'timestamp')/3.15576e10+1970,F(q,'timestamp')/3.15576e10+1970
Tr,Qr=F(t,'rating').mean(1),F(q,'rating').mean(1); Tv,Qv=F(t,'verified_purchase').mean(1),F(q,'verified_purchase').mean(1)
Th,Qh=np.log1p(F(t,'helpful_vote').mean(1)),np.log1p(F(q,'helpful_vote').mean(1))
A=[doc(r) for r in t]; Q=[doc(r) for r in q]
v=TfidfVectorizer(sublinear_tf=True,min_df=2,stop_words='english',dtype=np.float32).fit(A+Q); XA,XQ=v.transform(A),v.transform(Q)
rz=lambda M:(M-M.mean(1,keepdims=True))/M.std(1,keepdims=True)
Tyf=Ty.astype(np.float32)
def scores(X,Y,R,Vv,H,s,e,excl=False):
    Zt=rz((X[s:e]@XA.T).toarray())
    gap=np.maximum(0,np.maximum(Ty.min(1)[None,:],Y[s:e].min(1)[:,None])-np.minimum(Ty.max(1)[None,:],Y[s:e].max(1)[:,None]))
    old=Zt-6*gap-0.3*np.abs(R[s:e,None]-Tr[None,:])
    kde=np.zeros((e-s,20000),np.float32)
    for a in range(5):                                   # sum over query reviews of log mean Gaussian kernel (h=0.5y) to bank reviews
        d=(Y[s:e,a].astype(np.float32)[:,None,None]-Tyf[None,:,:])/0.5
        kde+=np.log(np.exp(-0.5*d*d).mean(2)+1e-4)
    new=Zt-3*gap+0.25*kde-0.3*np.abs(R[s:e,None]-Tr[None,:])-2*np.abs(Vv[s:e,None]-Tv[None,:])-2*np.abs(H[s:e,None]-Th[None,:])
    if excl: old[np.arange(e-s),np.arange(s,e)]=-1e9; new[np.arange(e-s),np.arange(s,e)]=-1e9
    return old,new
pool=np.load(S+'parent_deep.npz')['pool']; g=np.array([int(r['item_id'][1:]) for r in t]); tpos=np.full(50000,-1); tpos[g]=np.arange(20000)
pp=np.where(pool>=0,tpos[np.maximum(pool,0)],-1)
MP=np.zeros(pool.shape,np.float32); EI=np.empty((len(Q),5),np.int64); EZ=np.empty((len(Q),5),np.float32); to,tn=[],[]
B=250
for s in range(0,len(Q),B):
    e=min(s+B,len(Q)); old,new=scores(XQ,Qy,Qr,Qv,Qh,s,e); p=pp[s:e]
    MP[s:e]=np.where(p>=0,np.take_along_axis(new,np.maximum(p,0),1),0)
    i=np.argpartition(-new,5,1)[:,:5]; zz=np.take_along_axis(new,i,1); o=np.argsort(-zz,1)
    EI[s:e]=g[np.take_along_axis(i,o,1)]; EZ[s:e]=np.take_along_axis(zz,o,1); to.append(old.max(1)); tn.append(new.max(1))
np.savez(S+'mem_meta.npz',MP=MP,EI=EI,EZ=EZ)
no,nn=[],[]
for s in range(0,20000,B):
    e=min(s+B,20000); old,new=scores(XA,Ty,Tr,Tv,Th,s,e,excl=True); no.append(old.max(1)); nn.append(new.max(1))
to,tn,no,nn=map(np.concatenate,(to,tn,no,nn))
print('label-free estimated TRUE memory matches among test top1, at equal null false-positive rate:')
for fp in [0.25,0.1,0.05,0.02,0.01]:
    a,b=np.quantile(no,1-fp),np.quantile(nn,1-fp)
    print(f' FP {fp:4.2f}: time-only(0.81458) {int((to>=a).sum()-fp*len(Q)):5d}   full-meta {int((tn>=b).sum()-fp*len(Q)):5d}')
print('fraction of test rows with best memory z>=6: time-only',round((to>=6).mean(),3),' full-meta',round((tn>=6).mean(),3))
print('null quantiles 50/90/99: time-only',np.quantile(no,[.5,.9,.99]).round(2),' full-meta',np.quantile(nn,[.5,.9,.99]).round(2))
