"""Paired contrast: RankC under sum vs mean scoring; token-count coupling between conditions. usage: extra.py PREFIX"""
import sys,numpy as np,pathlib,json
R=pathlib.Path(__file__).resolve().parents[1]; pre=sys.argv[1]; rng=np.random.default_rng(5316)
def load(n):
    o={}
    for x in np.load(R/'results'/f'{pre}{n}.npz')['res']: o.setdefault(int(x[0]),[]).append(x[2:])
    return {k:np.array(v) for k,v in o.items()}
w=lambda N:(lambda e:e/e.sum())(np.exp(N-np.arange(1,N+1.)))
cs=lambda a,b:sum(w(len(a))[j-1]*len(set(a[:j])&set(b[:j]))/j for j in range(1,len(a)+1))
T=[l.rstrip('\n').split('\t') for l in open(R/'data/BMLAMA53/en.tsv',encoding='utf8')][1:]
D={c:load(c) for c in ('en','ur','ur_deva','ur_roman','ur_roman_p','hi')}; ids=[i for i in D['en'] if len(D['en'][i])>1]
rel=np.array([T[i][0].replace(T[i][3],'X') for i in ids]); 
def ci(x):
    x=np.array(x); f=x[rng.integers(0,len(x),(5000,len(x)))].mean(1); u=sorted(set(rel)); s=np.array([x[rel==k].sum() for k in u]); n=np.array([(rel==k).sum() for k in u]); i=rng.integers(0,len(u),(5000,len(u))); g=s[i].sum(1)/n[i].sum(1)
    return f'{100*x.mean():.1f} fact{np.percentile(100*f,[2.5,97.5]).round(1)} rel{np.percentile(100*g,[2.5,97.5]).round(1)}'
print('relations',len(set(rel)))
for a,b in (('ur','ur_deva'),('ur','ur_roman'),('ur','ur_roman_p'),('ur_deva','ur_roman'),('ur','en'),('ur','hi'),('ur_deva','hi')):
    d=lambda k:[cs(np.argsort(D[a][i][:,k],kind='stable'),np.argsort(D[b][i][:,k],kind='stable')) for i in ids]
    tl=[cs(np.argsort(-D[a][i][:,1],kind='stable'),np.argsort(-D[b][i][:,1],kind='stable')) for i in ids]
    fl=[(w(len(D['en'][i]))*np.arange(1,len(D['en'][i])+1)/len(D['en'][i])).sum() for i in ids]
    m,s=np.array(d(4)),np.array(d(0)); print(a,b,'mean-floor',ci(m-fl),'| sum-mean',ci(s-m),'| length-only ranking RankC',round(100*np.mean(tl),1))
