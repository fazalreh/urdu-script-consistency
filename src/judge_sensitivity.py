"""Do the findings survive without every fact that contains an item an LLM judge flagged and we did not correct? usage: judge_sensitivity.py TAG
Also drops the relation "plays", whose Urdu template was flagged. Calibrated rule. Output: results/modal/TAG_judge.json"""
import sys, json, pathlib, numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; tag = sys.argv[1]; B = 5000
L = lambda f: [l.rstrip('\n').split('\t') for l in open(R/'data'/(f+'.tsv'), encoding='utf8')][1:]
E, U = L('BMLAMA53/en'), L('BMLAMA53/ur'); bad = [l.strip() for l in open(R/'data/v2/judge_flags_open.txt', encoding='utf8') if l.strip() and l[0] != '#']
def load(n):
    o = {}
    for x in np.load(R/'results/modal'/f'{tag}_{n}.npz')['res']: o.setdefault(int(x[0]), []).append(x[2:4])
    return {k: np.array(v) for k, v in o.items()}
C = ['en', 'ur', 'ur_deva', 'ur_roman', 'ur_roman_p', 'ur_para']; D = {c: load(c) for c in C}; ids = [i for i in D['en'] if len(D['en'][i]) > 1]
rel = np.array([E[i][0].replace(E[i][3], 'X') for i in ids]); keep = np.array([not any(b in U[i][0]+', '+U[i][2] for b in bad) and ' plays ' not in E[i][0] for i in ids])
para = np.isin(ids, json.load(open(R/'results/para_rows.json')))
def rankc(a, b):
    N = len(a); w = np.exp(N-np.arange(1, N+1.)); w /= w.sum(); p = np.empty(N, int); q = np.empty(N, int); p[a] = np.arange(N); q[b] = np.arange(N)
    return float(w @ (np.bincount(np.maximum(p, q), minlength=N).cumsum()/np.arange(1, N+1)))
def order(c):
    z = [D[c][i]-D[c][i].mean(0) for i in ids]; be = sum((v[:, 0]*v[:, 1]).sum() for v in z)/sum((v[:, 1]**2).sum() for v in z); return [np.argsort(D[c][i][:, 0]-be*D[c][i][:, 1], kind='stable') for i in ids]
K = {c: order(c) for c in C}; f = lambda a, b: np.array([rankc(x, y) for x, y in zip(K[a], K[b])]); en = {c: f('en', c) for c in C[1:5]}; pu = f('ur', 'ur_para')
def ci(x, m):
    x, r = x[m], rel[m]; u = sorted(set(r)); s = np.array([x[r == k].sum() for k in u]); n = np.array([(r == k).sum() for k in u]); j = np.random.default_rng(5316).integers(0, len(u), (B, len(u)))
    return [round(100*float(x.mean()), 1)]+[round(100*float(v), 1) for v in np.percentile(s[j].sum(1)/n[j].sum(1), [2.5, 97.5])]
T = {'H1 reworded - Devanagari': (pu-f('ur', 'ur_deva'), para), 'H1 reworded - Roman': (pu-f('ur', 'ur_roman'), para), 'H1 reworded - Deva/Roman': (pu-f('ur_deva', 'ur_roman'), para),
     'H2 Roman - original': (en['ur_roman']-en['ur'], para | True), 'H3 phonetic - Roman': (en['ur_roman_p']-en['ur_roman'], para | True)}
out = dict(n_all=len(ids), n_kept=int(keep.sum()), n_rel=len(set(rel[keep])), **{k: dict(all=ci(x, m), kept=ci(x, m & keep)) for k, (x, m) in T.items()})
json.dump(out, open(R/'results/modal'/f'{tag}_judge.json', 'w'), indent=1); print(json.dumps({tag: out}))
