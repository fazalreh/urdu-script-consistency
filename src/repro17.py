"""BMLAMA-17 en/fr reproduction; metric identical to main.py (corr/tot over gold answers) and RankC.py. usage: repro17.py EN.npz FR.npz"""
import sys,numpy as np,pathlib
R=pathlib.Path(__file__).resolve().parents[1]; rng=np.random.default_rng(5316)
L=lambda l:[x.strip('\n').split('\t') for x in open(R/'data/BMLAMA17'/(l+'.tsv'),encoding='utf8')][1:]
def rk(p):
    r=np.load(p)['res']; o={}
    for x in r: o.setdefault(int(x[0]),[]).append(x[6])
    return {i:np.argsort(v,kind='stable') for i,v in o.items()}
K={'en':rk(sys.argv[1]),'fr':rk(sys.argv[2])}; ids=sorted(K['en']); assert ids==sorted(K['fr'])
for l in K:
    T=L(l); c=[];t=[]
    for i in ids:
        cs=T[i][2].split(', '); g=T[i][1].split(', '); top=[cs[k] for k in K[l][i][:len(g)]]
        c.append(sum(x in top for x in g)); t.append(len(g))
    c,t=np.array(c),np.array(t); b=rng.integers(0,len(ids),(5000,len(ids))); z=c[b].sum(1)/t[b].sum(1)
    print(l,len(ids),'acc',round(100*c.sum()/t.sum(),1),np.percentile(100*z,[2.5,97.5]).round(1),'paper',{'en':42.2,'fr':25.9}[l])
w=lambda N:(lambda e:e/e.sum())(np.exp(N-np.arange(1,N+1.)))
v=[];dup=0;mm=0
E,F=L('en'),L('fr')
for i in ids:
    a,b=K['en'][i],K['fr'][i]
    dup+=len(set(E[i][2].split(', ')))<len(a) or len(set(F[i][2].split(', ')))<len(b)
    if len(a)!=len(b): mm+=1; continue
    v.append(sum(w(len(a))[j-1]*len(set(a[:j])&set(b[:j]))/j for j in range(1,len(a)+1)))
v=np.array(v); z=v[rng.integers(0,len(v),(5000,len(v)))].mean(1)
print('RankC en-fr',round(100*v.mean(),1),np.percentile(100*z,[2.5,97.5]).round(1),'n',len(v),'dup rows',dup,'count mismatch',mm,'chance',round(100*np.mean([(w(len(K['en'][i]))*np.arange(1,len(K['en'][i])+1)/len(K['en'][i])).sum() for i in ids]),1))
