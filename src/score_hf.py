"""Model-agnostic version of score.py: any decoder-only Hugging Face model, float32. Same columns: row, cand, sumNLL, T, candNLL, candT, meanNLL.
Each text is prefixed with one start token so its first subword is also scored (BLOOM '<s>', XGLM '</s>', otherwise bos or end-of-text)."""
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
PREFIX = {'bloom': 1, 'xglm': 2}

def load(p):
    rows = [l.rstrip('\n').split('\t') for l in open(p, encoding='utf8')][1:]
    return [(r[0], r[2].split(', ')) for r in rows]

def get(name):
    tok = AutoTokenizer.from_pretrained(name, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32).to('cuda').eval()
    pre = next((v for k, v in PREFIX.items() if k in name.lower()), tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id)
    return tok, model, pre

def score(tok, model, pre, tsv, budget=6000):           # tokens per batch; logits need budget * vocabulary (about 250k) * 4 bytes
    items = []
    for i, (p, cands) in enumerate(load(tsv)):
        a = p.index('<mask>')
        for j, x in enumerate(cands):
            e = tok(p.replace('<mask>', x), return_offsets_mapping=True, add_special_tokens=False)
            span = [k for k, (s, t) in enumerate(e['offset_mapping']) if t > a and s < a+len(x) and t > s]
            items.append((i, j, e['input_ids'], span))
    items.sort(key=lambda z: len(z[2])); out = []; k = 0
    while k < len(items):
        n = min(512, max(8, budget//(len(items[min(k+512, len(items)-1)][2])+1))); b = items[k:k+n]; k += n
        W = max(len(z[2]) for z in b)+1
        ids = torch.full((len(b), W), pre); am = torch.zeros((len(b), W), dtype=torch.long)
        for r, z in enumerate(b):
            ids[r, 1:len(z[2])+1] = torch.tensor(z[2]); am[r, :len(z[2])+1] = 1
        ids, am = ids.cuda(), am.cuda()
        with torch.inference_mode():
            lg = model(input_ids=ids, attention_mask=am, use_cache=False).logits
            nl = torch.stack([torch.nn.functional.cross_entropy(x[:-1].float(), y[1:], reduction='none') for x, y in zip(lg, ids)]).double().cpu().numpy()
            del lg                                             # free before the next batch is computed
        for r, z in enumerate(b):
            v = nl[r, :len(z[2])]; c = v[z[3]]
            out.append((z[0], z[1], v.sum(), len(v), c.sum() if len(c) else np.nan, len(c), v.mean()))
    o = np.array(out); o = o[np.lexsort((o[:, 1], o[:, 0]))]
    assert len(o) == len(items) and np.isfinite(o[:, 2]).all(), 'NaN/inf scores'
    return o
