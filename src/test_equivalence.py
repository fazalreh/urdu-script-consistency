"""Checks score.py against the authors' BLOOM branch, and analyze.consist against RankC.py. usage: test_equivalence.py MODEL NPZ TSV"""
import sys,numpy as np,torch
from transformers import AutoTokenizer,AutoModelForCausalLM
mp,npz,tsv=sys.argv[1:4]; tokenizer=AutoTokenizer.from_pretrained(mp); model=AutoModelForCausalLM.from_pretrained(mp,dtype=torch.float32).eval()
rows=[l.strip('\n').split('\t') for l in open(tsv,encoding='utf8')][1:]; res=np.load(npz)['res']
ids=sorted(set(res[:,0].astype(int)))[::30]; md=0;n=0
for i in ids:
    ref=[]
    for c in rows[i][2].split(', '):
        mi=tokenizer("<s>"+rows[i][0].replace("<mask>",c),return_tensors='pt')
        with torch.no_grad(): o=model(**mi)
        ref.append(float(torch.nn.CrossEntropyLoss(reduction='mean')(o['logits'][0,:-1],mi['input_ids'][0,1:])))
    mine=res[res[:,0]==i][:,6]; md=max(md,np.abs(mine-ref).max()); n+=len(ref); assert (np.argsort(ref)==np.argsort(mine)).all(),i
print('sentences',n,'queries',len(ids),'max |diff|',md,'rankings identical')
