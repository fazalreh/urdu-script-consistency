"""usage: analyze.py PREFIX(e.g. s300_)  -> results/<PREFIX>analysis.json"""
import sys,json,pathlib,collections,numpy as np
R=pathlib.Path(__file__).resolve().parents[1]; pre=sys.argv[1]; rng=np.random.default_rng(5316)
L=lambda f:[l.rstrip('\n').split('\t') for l in open(R/'data'/(f+'.tsv'),encoding='utf8')][1:]
w=lambda N:(lambda e:e/e.sum())(np.exp(N-np.arange(1,N+1.)))
def load(n):
    r=np.load(R/'results'/f'{pre}{n}.npz')['res']; o=collections.OrderedDict()
    for x in r: o.setdefault(int(x[0]),[]).append(x[2:])
    return {k:np.array(v) for k,v in o.items()}       # cols: sum,T,candsum,candn,mean
S={'mean':lambda v:v[:,4],'sum':lambda v:v[:,0],'candmean':lambda v:v[:,2]/v[:,3]}
def rank(d,s): return {k:np.argsort(S[s](v),kind='stable') for k,v in d.items()}
def consist(a,b):
    n=len(a); return float((w(n)*[len(set(a[:j])&set(b[:j]))/j for j in range(1,n+1)]).sum())
def boot(x,cl,B=5000):
    x=np.asarray(x,float); n=len(x); f=x[rng.integers(0,n,(B,n))].mean(1)
    u=sorted(set(cl)); sm=np.array([x[[c==k for c in cl]].sum() for k in u]); ct=np.array([sum(c==k for c in cl) for k in u])
    i=rng.integers(0,len(u),(B,len(u))); g=sm[i].sum(1)/ct[i].sum(1); q=lambda z:[float(v) for v in np.percentile(z,[2.5,97.5])]
    return dict(mean=float(x.mean()),n=n,fact_ci=q(f),rel_ci=q(g),nrel=len(u))
out={}
def block(conds,files,pairs,tag):
    D={c:load(c) for c in conds}; T=L(files['en']); ids=list(D['en'])
    multi=[i for i in ids if len(D['en'][i])>1]
    rel={i:T[i][0].replace(T[i][3],'[X]').replace('<mask>','[Y]') for i in ids}
    G={c:L(files[c]) for c in conds}
    o=dict(n=len(ids),n_multi=len(multi)); cl=[rel[i] for i in multi]
    chance=[(w(n)*np.arange(1,n+1)/n).sum() for n in (len(D['en'][i]) for i in multi)]; o['chance_rankc']=float(np.mean(chance)); o['chance_acc']=float(np.mean([1/len(D['en'][i]) for i in multi])); o['chance_rankc_all']=float(np.mean([(w(len(D['en'][i]))*np.arange(1,len(D['en'][i])+1)/len(D['en'][i])).sum() for i in ids]))
    for s in S:
        K={c:rank(D[c],s) for c in conds}; a={}
        ac={}
        for c in conds:
            gi={i:[G[c][i][2].split(', ').index(g) for g in G[c][i][1].split(', ')] for i in ids}
            a1=[np.mean([g in K[c][i][:len(gi[i])] for g in gi[i]]) for i in ids]
            a[c+'_acc_all']=float(np.mean(a1)); ac[c]={i:v for i,v in zip(ids,a1)}
            a[c+'_acc']=boot([ac[c][i] for i in multi],cl)
        P={}
        for x,y in pairs:
            v={i:consist(K[x][i],K[y][i]) for i in ids}; P[(x,y)]=v
            a[f'rc_{x}-{y}_all']=float(np.mean(list(v.values()))); a[f'rc_{x}-{y}']=boot([v[i] for i in multi],cl)
            a[f'top1_{x}-{y}']=float(np.mean([K[x][i][0]==K[y][i][0] for i in multi]))
        if tag=='x':
            for x,y in (('ur_roman','ur'),('ur_deva','ur'),('ur_roman_p','ur_roman'),('ur_roman_p','ur'),('hi','ur_deva')):
                if x not in conds or y not in conds: continue
                a[f'dacc_{x}-{y}']=boot([ac[x][i]-ac[y][i] for i in multi],cl)
                if ('en',x) in P and ('en',y) in P: a[f'drc_en_{x}-{y}']=boot([P[('en',x)][i]-P[('en',y)][i] for i in multi],cl)
            bad=set(json.load(open(R/'results/alignment.json',encoding='utf8'))['row_ids'])
            for x,y in pairs:
                if 'en' in (x,y): a[f'rcclean_{x}-{y}']=float(np.mean([P[(x,y)][i] for i in multi if i not in bad]))
            a['relwise']={k:dict(n=sum(rel[i]==k for i in multi),**{f'{x}-{y}':round(float(np.mean([P[(x,y)][i] for i in multi if rel[i]==k])),3) for x,y in pairs if 'ur' in (x,y) or 'ur_deva' in (x,y)}) for k,_ in collections.Counter(cl).most_common(6)}
            # within-condition: candidate length vs rank (length-bias diagnostic)
            from itertools import chain
            for c in conds:
                r=[]; 
                for i in multi:
                    n=D[c][i][:,3]
                    if len(set(n))>1: r.append(np.corrcoef(n,S[s](D[c][i]))[0,1])
                a['lencorr_'+c]=float(np.mean(r))
        o[s]=a
    out[tag]=o
X={'en':'BMLAMA53/en','ur':'BMLAMA53/ur','hi':'BMLAMA53/hi','ur_deva':'transliterated/ur_deva','ur_roman':'transliterated/ur_roman','ur_roman_p':'transliterated/ur_roman_p'}
have=[c for c in X if (R/'results'/f'{pre}{c}.npz').exists()]
block(have,X,[(a,b) for i,a in enumerate(have) for b in have[i+1:]],'x')
json.dump(out,open(R/'results'/f'{pre}analysis.json','w'),indent=1)
def f(d): return f"{100*d['mean']:.1f} F[{100*d['fact_ci'][0]:.1f},{100*d['fact_ci'][1]:.1f}] R[{100*d['rel_ci'][0]:.1f},{100*d['rel_ci'][1]:.1f}]"
o=out['x']; print('n',o['n'],o['n_multi'],'chance',o['chance_rankc'],o['chance_acc'],o['chance_rankc_all'])
for s in S:
    print('==',s)
    for k,v in o[s].items(): print('  ',k,f(v) if isinstance(v,dict) and 'mean' in v else v)
