"""Paired BLOOM-3B minus BLOOM-560M differences, top-1 agreement, per-relation sign counts. usage: compare_models.py PRE_SMALL PRE_LARGE
Same seed, same bootstrap units as report_numbers.py. Output: results/model_comparison.json"""
import sys, json, pathlib, numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; B = 5000
L = lambda f: [l.rstrip('\n').split('\t') for l in open(R/'data'/(f+'.tsv'), encoding='utf8')][1:]
C = ['en', 'ur', 'hi', 'ur_deva', 'ur_roman', 'ur_roman_p']; E = L('BMLAMA53/en')
w = lambda N: (lambda e: e/e.sum())(np.exp(N - np.arange(1, N+1.)))
def consist(a, b):
    n = len(a); return float((w(n)*[len(set(a[:j]) & set(b[:j]))/j for j in range(1, n+1)]).sum())
def load(p):
    o = {}
    for x in np.load(R/'results'/p)['res']: o.setdefault(int(x[0]), []).append(x[2:])
    return {k: np.array(v) for k, v in o.items()}
S = {'mean': lambda v: v[:, 4], 'sum': lambda v: v[:, 0], 'candmean': lambda v: v[:, 2]/v[:, 3]}
PA = [('ur', 'ur_deva'), ('ur', 'ur_roman'), ('ur', 'ur_roman_p'), ('ur_deva', 'ur_roman'), ('ur_deva', 'hi'), ('en', 'ur'), ('en', 'ur_deva'), ('en', 'ur_roman'), ('en', 'ur_roman_p')]
D = {m: {c: load(f'{m}{c}.npz') for c in C} for m in sys.argv[1:3]}
ids = [i for i in D[sys.argv[1]]['en'] if len(D[sys.argv[1]]['en'][i]) > 1]
rel = np.array([E[i][0].replace(E[i][3], 'X') for i in ids]); u = sorted(set(rel)); gi = [E[i][2].split(', ').index(E[i][1]) for i in ids]
def ci(x):
    x = np.asarray(x, float); rng = np.random.default_rng(5316); f = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    s = np.array([x[rel == k].sum() for k in u]); n = np.array([(rel == k).sum() for k in u]); j = rng.integers(0, len(u), (B, len(u))); g = s[j].sum(1)/n[j].sum(1)
    p = lambda z: [round(100*float(v), 1) for v in np.percentile(z, [2.5, 97.5])]
    return dict(mean=round(100*float(x.mean()), 1), fact=p(f), rel=p(g))
K = {(m, s, c): [np.argsort(S[s](D[m][c][i]), kind='stable') for i in ids] for m in D for s in S for c in C}
a, b = sys.argv[1:3]; out = {'diff_acc': {}, 'diff_rc': {}, 'top1_agree': {}, 'relation_signs': {}}; RC = {}
for s in S:
    for c in C:
        f = lambda m: np.array([k[0] == g for k, g in zip(K[m, s, c], gi)], float)
        out['diff_acc'][f'{s}|{c}'] = ci(f(b)-f(a))
    for x, y in PA:
        for m in D:
            RC[m, s, x, y] = np.array([consist(p, q) for p, q in zip(K[m, s, x], K[m, s, y])])
            out['top1_agree'][f'{m}{s}|{x}|{y}'] = round(100*float(np.mean([p[0] == q[0] for p, q in zip(K[m, s, x], K[m, s, y])])), 1)
        out['diff_rc'][f'{s}|{x}|{y}'] = ci(RC[b, s, x, y]-RC[a, s, x, y])
    for m in D:
        for x, y in (('ur_roman', 'ur'), ('ur_roman_p', 'ur_roman')):
            d = RC[m, s, 'en', x]-RC[m, s, 'en', y]; z = [(d[rel == k].mean(), (rel == k).sum()) for k in u if (rel == k).sum() >= 20]
            out['relation_signs'][f'{m}{s}|{x}-{y}'] = dict(relations_n20=len(z), positive=int(sum(v > 0 for v, _ in z)), negative=int(sum(v < 0 for v, _ in z)))
json.dump(out, open(R/'results/model_comparison.json', 'w', encoding='utf8'), indent=1)
for k in out:
    print('##', k)
    for q, v in out[k].items(): print(' ', q, v)
