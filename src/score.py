"""Batched re-implementation of the BLOOM branch of Qi et al. main.py (predict_mask).
Same score: mean token NLL of '<s>'+filled prompt. Differences (documented): batching,
right padding, per-INDEX scores (the original dict is keyed by candidate string).
Also stores sum NLL, token count, and candidate-span NLL/token count for ablations.
Result columns: row, cand, sumNLL, T, candNLL, candT, meanNLL
usage: score.py MODEL TSV OUT.npz [max_rows_random seed]
"""
import sys, os, time, gc, numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

def load(p):
    rows = [l.strip('\n').split('\t') for l in open(p, encoding='utf8')][1:]
    return [(r[0], r[1].split(', '), r[2].split(', ')) for r in rows if len(r) > 1]

def load_model(mp, dt):
    try:
        m = AutoModelForCausalLM.from_pretrained(mp, dtype=dt)
    except TypeError:                                   # older transformers
        m = AutoModelForCausalLM.from_pretrained(mp, torch_dtype=dt)
    return m.to(dt).eval()

def score_batch(model, b, dev):
    L = max(len(z[2]) for z in b)
    ids = torch.full((len(b), L), 3); am = torch.zeros((len(b), L), dtype=torch.long)
    for r, z in enumerate(b):
        ids[r, :len(z[2])] = torch.tensor(z[2]); am[r, :len(z[2])] = 1
    ids, am = ids.to(dev), am.to(dev)
    with torch.inference_mode():
        h = model.transformer(input_ids=ids, attention_mask=am, use_cache=False).last_hidden_state
        m = am[:, 1:].bool(); hf = h[:, :-1][m]; tg = ids[:, 1:][m]
        nl = torch.cat([torch.nn.functional.cross_entropy(model.lm_head(hf[q:q+256]).float(), tg[q:q+256], reduction='none')
                        for q in range(0, len(tg), 256)])
    full = torch.zeros(m.shape); full[m.cpu()] = nl.cpu()
    out = []
    for r, z in enumerate(b):
        T = len(z[2]) - 1; v = full[r, :T]; sp = [s-1 for s in z[3] if s > 0]
        out.append((z[0], z[1], float(v.sum()), T, float(v[sp].sum()) if sp else np.nan, len(sp), float(v.mean())))
    return out

def main():
    mp, tsv, out = sys.argv[1:4]
    torch.set_num_threads(min(8, os.cpu_count() or 8))
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    # authors use default float32; only the 3B model needs half precision to fit a 16 GB GPU
    dt = torch.float16 if (dev == 'cuda' and any(k in mp for k in ('3b', '7b1'))) else torch.float32
    tok = AutoTokenizer.from_pretrained(mp); model = load_model(mp, dt).to(dev)
    data = load(tsv); ridx = np.arange(len(data))
    if len(sys.argv) > 4:
        ridx = np.sort(np.random.default_rng(int(sys.argv[5])).choice(len(data), int(sys.argv[4]), replace=False))
    items = []
    for i in ridx:
        p, g, c = data[i]; a = p.index('<mask>') + 3
        for j, x in enumerate(c):
            e = tok('<s>' + p.replace('<mask>', x), return_offsets_mapping=True)
            span = [k for k, (s0, s1) in enumerate(e['offset_mapping']) if s1 > a and s0 < a + len(x) and s1 > s0]
            items.append((i, j, e['input_ids'], span))
    items.sort(key=lambda z: len(z[2]))
    n = len(items); res = []; t0 = time.time(); last = t0
    budget = 1800 if dev == 'cpu' else 4000
    k = 0
    while k < n:
        L = len(items[min(k+8, n-1)][2]); b = items[k:k+max(8, budget//L)]
        try:
            r = score_batch(model, b, dev)
        except torch.cuda.OutOfMemoryError:
            gc.collect(); torch.cuda.empty_cache()
            if budget < 200: raise
            budget //= 2; print('out of memory: token budget now', budget, flush=True); continue
        res += r; k += len(b)
        if time.time() - last > 60:
            last = time.time(); print(f'{k}/{n} {last-t0:.0f}s', flush=True)
    res = np.array(res); res = res[np.lexsort((res[:, 1], res[:, 0]))]
    assert len(res) == n and np.isfinite(res[:, 2]).all(), 'NaN/inf scores'
    np.savez_compressed(out, res=res, dtype=str(dt), model=mp)
    print('saved', out, f'{time.time()-t0:.0f}s', str(dt))

if __name__ == '__main__':
    main()
