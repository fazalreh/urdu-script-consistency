"""Entity-link audit: an (English, target) candidate pair is conflicting if each side has a different majority partner.
Only finds INCONSISTENT links; a link wrong in every row is invisible to it."""
import collections,sys,pathlib,json,re,numpy as np
R=pathlib.Path(__file__).resolve().parents[1]; B=pathlib.Path(sys.argv[1])
L=lambda l:[x.rstrip('\n').split('\t') for x in open(B/(l+'.tsv'),encoding='utf8')][1:]
E=L('en'); S=set(np.random.default_rng(5316).choice(len(E),300,replace=False).tolist()); res={}
for l in sorted(p.stem for p in B.glob('*.tsv')):
    if l=='en': continue
    X=L(l); co=collections.defaultdict(collections.Counter); inv=collections.defaultdict(collections.Counter)
    for a,b in zip(E,X):
        for x,y in zip(a[2].split(', '),b[2].split(', ')): co[x][y]+=1; inv[y][x]+=1
    mj={x:c.most_common(1)[0][0] for x,c in co.items()}; mi={y:c.most_common(1)[0][0] for y,c in inv.items()}
    rows=[];cells=0;gold=[];rel=collections.Counter();pairs=collections.Counter()
    for i,(a,b) in enumerate(zip(E,X)):
        bad=[(x,y) for x,y in zip(a[2].split(', '),b[2].split(', ')) if mj[x]!=y and mi[y]!=x]
        if bad:
            rows.append(i);cells+=len(bad);pairs.update(bad);rel[re.sub('<mask>','[Y]',a[0].replace(a[3],'[X]'))]+=1
            if (a[1],b[1]) in bad: gold.append(i)
    res[l]=dict(rows=len(rows),cells=cells,gold=len(gold),rel=dict(rel),in_sample=len(S&set(rows)),gold_in_sample=len(S&set(gold)),row_ids=rows,gold_ids=gold,pairs=[[*k,v] for k,v in pairs.most_common()])
print({l:(v['rows'],v['gold']) for l,v in res.items() if v['rows']})
u=res['ur']; print({k:u[k] for k in('rows','cells','gold','rel','in_sample','gold_in_sample')}); print(u['pairs'])
for i in u['gold_ids'][:8]: print(E[i][0],E[i][1],'|',L('ur')[i][0],L('ur')[i][1])
nb=[i for i,a in enumerate(E) if 'shares border' in a[0]]; print('border rows',len(nb))
json.dump(u,open(R/'results/alignment.json','w',encoding='utf8'),ensure_ascii=False,indent=0)
