"""100 random candidate entities + all 27 templates for native-speaker audit."""
import csv,pathlib,random
R=pathlib.Path(__file__).resolve().parents[1]; L=lambda f:[l.rstrip('\n').split('\t') for l in open(R/'data'/(f+'.tsv'),encoding='utf8')][1:]
D={k:L(v) for k,v in dict(ur='BMLAMA53/ur',deva='transliterated/ur_deva',roman='transliterated/ur_roman',ph='transliterated/ur_roman_p',en='BMLAMA53/en').items()}
e={};t={}
for rs in zip(*D.values()):
    for q in zip(*(r[2].split(', ') for r in rs)): e.setdefault(q[0],q[1:])
    k=rs[0][0].replace(rs[0][3],'[X]'); t.setdefault(k,[rs[0][0]]+[r[0] for r in rs[1:]])
random.seed(5316); s=random.sample(sorted(e),100)
with open(R/'docs/native_review_sheet.csv','w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f); w.writerow(['type','urdu','devanagari','roman_conventional','roman_phonetic','english_ref','devanagari_ok(1/0)','roman_ok(1/0)','correction','reviewer'])
    for v in t.values(): w.writerow(['prompt']+v+['']*4)
    for k in s: w.writerow(['entity',k,*e[k]]+['']*4)
print(len(t),len(s))
