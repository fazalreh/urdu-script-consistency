"""Model-free analysis: alignment, chance floors, fertility, overlap, transliteration QA. usage: static_analysis.py TOKENIZER_DIR"""
import sys,json,collections,re,unicodedata as U,numpy as np,pathlib
from tokenizers import Tokenizer
R=pathlib.Path(__file__).resolve().parents[1]; tk=Tokenizer.from_file(sys.argv[1]+'/tokenizer.json')
F={'en':'BMLAMA53/en','ur':'BMLAMA53/ur','hi':'BMLAMA53/hi','ur_deva':'transliterated/ur_deva','ur_roman':'transliterated/ur_roman','ur_roman_p':'transliterated/ur_roman_p'}
L=lambda f:[l.rstrip('\n').split('\t') for l in open(R/'data'/(f+'.tsv'),encoding='utf8')][1:]
D={k:L(v) for k,v in F.items()}; out={}
enc=lambda s:tk.encode(s,add_special_tokens=False).ids
w=lambda N:(lambda e:e/e.sum())(np.exp(N-np.arange(1,N+1.)))
N=[len(r[2].split(', ')) for r in D['ur']]
out['rankc_chance']=float(np.mean([(w(n)*np.arange(1,n+1)/n).sum() for n in N])); out['acc_chance']=float(np.mean([1/n for n in N])); out['rankc_same_top1_min']=None
out['N_hist']=dict(collections.Counter(N))
rel=collections.Counter(r[0].replace(r[3],'[X]').replace('<mask>','[Y]') for r in D['en']); out['templates']=len(rel); out['top3_share']=sum(v for _,v in rel.most_common(3))/3070
g0=[r[2].split(', ').index(r[1]) for r in D['en']]
out['gold_aligned']={k:sum(a[2].split(', ').index(a[1])==g for a,g in zip(D[k],g0)) for k in D}
out['gold_last_share']=float(np.mean([g==n-1 for g,n in zip(g0,N)]))
V={}
for k,rows in D.items():
    words=toks=0; v=set(); cw=ct=0
    for p,a,c,s in rows:
        t=p.replace('<mask>',a); i=enc(t); words+=len(t.split()); toks+=len(i); v|=set(i)
        for x in c.split(', '): v|=set(enc(x))
    ce={x for r in rows for x in r[2].split(', ')}; 
    for x in ce: cw+=1; ct+=len(enc(' '+x))
    V[k]=v; out.setdefault('fert',{})[k]=dict(tok_per_word=toks/words,tok_per_fact=toks/len(rows),tok_per_cand=ct/cw,vocab=len(v))
ks=list(D); out['jaccard']={f'{a}-{b}':len(V[a]&V[b])/len(V[a]|V[b]) for i,a in enumerate(ks) for b in ks[i+1:]}
# QA of ur_deva against aligned Hindi entities (independent pseudo-reference; lexical differences inflate CER)
def ed(a,b):
    p=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        q=[i]
        for j,y in enumerate(b,1): q.append(min(p[j]+1,q[-1]+1,p[j-1]+(x!=y)))
        p=q
    return p[-1]
nm=lambda s:U.normalize('NFD',s).replace('़','').replace('ँ','ं').replace('‍','').replace('ॉ','ा')
def qa(k,ref):
    m=collections.OrderedDict()
    for a,b,u in zip(D[k],D[ref],D['ur']):
        for x,y,z in zip(a[2].split(', '),b[2].split(', '),u[2].split(', ')): m.setdefault(z,collections.Counter())[(x,y)]+=1
    r=[(z,)+c.most_common(1)[0][0] for z,c in m.items()]
    f=nm if ref=='hi' else lambda s:s.lower()
    d=[(ed(f(x),f(y))/max(len(f(x)),len(f(y))),z,x,y) for z,x,y in r]
    return d
for k,ref in (('ur_deva','hi'),('ur_roman','en'),('ur_roman_p','en')):
    d=qa(k,ref); v=np.array([x[0] for x in d]); out['qa_'+k]=dict(ref=ref,n=len(d),exact=float((v==0).mean()),median=float(np.median(v)),mean=float(v.mean()),within02=float((v<=.2).mean()),far=sorted([x for x in d if x[0]>.5],reverse=True)[:40])
# URDU-side source noise: one Urdu string <-> several English strings
m={};me={}
for a,b in zip(D['ur'],D['en']):
    for x,y in zip(a[2].split(', '),b[2].split(', ')): m.setdefault(x,set()).add(y); me.setdefault(y,set()).add(x)
out['ur_many_en']={k:sorted(v) for k,v in m.items() if len(v)>1}; out['en_many_ur']={k:sorted(v) for k,v in me.items() if len(v)>1}
out['residual_hi_ident']=None
json.dump(out,open(R/'results/static.json','w',encoding='utf8'),ensure_ascii=False,indent=1); print(json.dumps(out,ensure_ascii=False))
