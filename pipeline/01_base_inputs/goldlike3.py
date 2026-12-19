import random as _rnd, numpy as _np  # course rule: fixed seeds (this step uses no PyTorch)
_rnd.seed(42); _np.random.seed(42)
import json,numpy as np,scipy.sparse as sp,collections
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score
P='C:/Users/pure3/Documents/2026수업/2026-2 빅데분/project_release/project_release/'
S='C:/Users/pure3/AppData/Local/Temp/claude/s/888738691530/scratchpad/'
c=json.load(open(P+'catalog.json',encoding='utf-8')); t=json.load(open(P+'train_gold.json',encoding='utf-8'))
y=np.zeros(50000,int); y[[int(r['item_id'][1:]) for r in t]]=1
L=lambda s:np.log1p(len(s or ''))
sc=collections.Counter((x['store'] or '').lower() for x in c)
meta=np.array([[L(x['title']),L(x['store']),L(x['features']),L(x['description']),not x['description'],not x['features'],not x['store'],
                np.log1p(sc[(x['store'] or '').lower()])] for x in c],dtype=float)
meta=(meta-meta.mean(0))/np.maximum(meta.std(0),1e-9)
txt=[' '.join([x['title'],x['store'] or '',x['features'] or '',x['description'] or '']) for x in c]
W=TfidfVectorizer(sublinear_tf=True,min_df=3,max_features=200000,dtype=np.float32).fit_transform(txt)
W2=TfidfVectorizer(sublinear_tf=True,min_df=3,ngram_range=(1,2),max_features=400000,dtype=np.float32).fit_transform(txt)
T=TfidfVectorizer(sublinear_tf=True,min_df=2,dtype=np.float32).fit_transform([x['title'] for x in c])
ST=TfidfVectorizer(min_df=2,token_pattern=r'.+',lowercase=True,dtype=np.float32).fit_transform([(x['store'] or 'NONE') for x in c])
M=sp.csr_matrix(meta)
cfg={'bigrams C=1':(sp.hstack([W2,M]),1),'bigrams C=0.5':(sp.hstack([W2,M]),0.5),'bigrams C=0.25':(sp.hstack([W2,M]),0.25)}
best=None
for k,(X,C) in cfg.items():
    p=cross_val_predict(LogisticRegression(C=C,max_iter=3000),X.tocsr(),y,cv=5,method='predict_proba')[:,1]
    a=roc_auc_score(y,p); print(f'{k:22s} AUC {a:.4f}',flush=True)
    if best is None or a>best[0]: best=(a,k,p)
np.save(S+'goldlike_p2.npy',best[2]); print('saved best',best[1],round(best[0],4))
