"""Same-script paraphrase ceiling: how similar are rankings when only the wording changes, against when only the script changes?
usage: ceiling.py PREFIX (e.g. modal/b7b_). Uses the rows in results/para_rows.json. Output: results/<PREFIX>ceiling.json"""
import sys, json, pathlib, numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; RES = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else R/'results'; pre = sys.argv[1]; B = 5000
E = [l.rstrip('\n').split('\t') for l in open(R/'data/BMLAMA53/en.tsv', encoding='utf8')][1:]
C = ['en', 'ur', 'ur_deva', 'ur_roman', 'en_para', 'ur_para', 'ur_roman_para']; ok = set(json.load(open(R/'results/para_rows.json')))
def load(n):
    o = {}
    for x in np.load(RES/f'{pre}{n}.npz')['res']: o.setdefault(int(x[0]), []).append(x[2:])
    return {k: np.array(v) for k, v in o.items()}
D = {c: load(c) for c in C}; ids = [i for i in D['en'] if i in ok and len(D['en'][i]) > 1]; rel = np.array([E[i][0].replace(E[i][3], 'X') for i in ids])
def rankc(a, b):
    N = len(a); w = np.exp(N-np.arange(1, N+1.)); w /= w.sum(); p = np.empty(N, int); q = np.empty(N, int); p[a] = np.arange(N); q[b] = np.arange(N)
    return float(w @ (np.bincount(np.maximum(p, q), minlength=N).cumsum()/np.arange(1, N+1)))
def ci(x):
    u = sorted(set(rel)); s = np.array([x[rel == k].sum() for k in u]); n = np.array([(rel == k).sum() for k in u]); j = np.random.default_rng(5316).integers(0, len(u), (B, len(u)))
    return dict(mean=round(100*float(x.mean()), 1), rel=[round(100*float(v), 1) for v in np.percentile(s[j].sum(1)/n[j].sum(1), [2.5, 97.5])])
def order(c, rule):
    d = D[c]
    if rule == 'cal':
        z = [d[i][:, :2]-d[i][:, :2].mean(0) for i in ids]; be = sum((v[:, 0]*v[:, 1]).sum() for v in z)/sum((v[:, 1]**2).sum() for v in z)
        return [np.argsort(d[i][:, 0]-be*d[i][:, 1], kind='stable') for i in ids]
    return [np.argsort(d[i][:, 4 if rule == 'mean' else 0], kind='stable') for i in ids]
out = dict(n=len(ids), nrel=len(set(rel)))
for r in ('mean', 'sum', 'cal'):
    K = {c: order(c, r) for c in C}; f = lambda a, b: np.array([rankc(x, y) for x, y in zip(K[a], K[b])])
    par = {'ur': f('ur', 'ur_para'), 'ur_roman': f('ur_roman', 'ur_roman_para'), 'en': f('en', 'en_para')}
    scr = {f'{a}|{b}': f(a, b) for a, b in (('ur', 'ur_deva'), ('ur', 'ur_roman'), ('ur_deva', 'ur_roman'))}
    out[r] = dict(paraphrase={k: ci(v) for k, v in par.items()}, script={k: ci(v) for k, v in scr.items()},
                  ur_paraphrase_minus_script={k: ci(par['ur']-v) for k, v in scr.items()})
json.dump(out, open(RES/f'{pre}ceiling.json', 'w'), indent=1); print(pre, json.dumps(out, indent=1))
