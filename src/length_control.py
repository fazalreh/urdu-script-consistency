"""Length controls computed from saved scores (no GPU). usage: length_control.py PREFIX [DATA_DIR_FOR_ROMAN]  e.g. full3b_  or  modal/b7b_ v2
1) calibrated rule: s = sumNLL - beta_c * T, beta_c = pooled within-query slope of sumNLL on T in condition c (uses no gold labels)
2) length-matched pairs: candidate pairs whose filled prompts have equal token counts in every compared condition. For these the mean, sum
   and calibrated rules give the same order, so agreement with English (chance 50%) does not depend on the length rule
3) facts answered correctly in some / all scripts. Output: results/<PREFIX>length_control.json"""
import sys, json, pathlib, itertools, numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; pre = sys.argv[1]; rd = sys.argv[2] if len(sys.argv) > 2 else 'transliterated'; B = 5000
L = lambda f: [l.rstrip('\n').split('\t') for l in open(R/'data'/(f+'.tsv'), encoding='utf8')][1:]
E = L('BMLAMA53/en'); RO = L(f'{rd}/ur_roman'); C = ['en', 'ur', 'ur_deva', 'ur_roman', 'ur_roman_p', 'hi']
def load(n):
    o = {}
    for x in np.load(R/'results'/f'{pre}{n}.npz')['res']: o.setdefault(int(x[0]), []).append(x[2:])
    return {k: np.array(v) for k, v in o.items()}                     # sum, T, candsum, candn, mean
D = {c: load(c) for c in C}; ids = [i for i in D['en'] if len(D['en'][i]) > 1]
REL = {i: E[i][0].replace(E[i][3], 'X') for i in ids}
def ci(v):                                                            # v: {fact: value}
    k = list(v); x = np.array([v[i] for i in k], float); r = np.array([REL[i] for i in k]); rng = np.random.default_rng(5316)
    f = np.concatenate([x[rng.integers(0, len(x), (500, len(x)))].mean(1) for _ in range(B//500)])
    u = sorted(set(r)); s = np.array([x[r == q].sum() for q in u]); n = np.array([(r == q).sum() for q in u]); j = rng.integers(0, len(u), (B, len(u)))
    p = lambda z: [round(100*float(q), 1) for q in np.percentile(z, [2.5, 97.5])]
    return dict(mean=round(100*float(x.mean()), 1), fact=p(f), rel=p(s[j].sum(1)/n[j].sum(1)), n=len(k), nrel=len(u))
def rankc(a, b):
    N = len(a); w = np.exp(N-np.arange(1, N+1.)); w /= w.sum(); pa = np.empty(N, int); pb = np.empty(N, int); pa[a] = np.arange(N); pb[b] = np.arange(N)
    return float(w @ (np.bincount(np.maximum(pa, pb), minlength=N).cumsum()/np.arange(1, N+1)))
out = {'beta': {}, 'lencorr': {}, 'acc': {}, 'rc': {}, 'd_rc_en': {}, 'd_acc': {}, 'pairs': {}, 'coverage': {}}
K = {}
for c in C:
    num = sum(((v[:, 1]-v[:, 1].mean())*(v[:, 0]-v[:, 0].mean())).sum() for v in (D[c][i] for i in ids)); den = sum(((v[:, 1]-v[:, 1].mean())**2).sum() for v in (D[c][i] for i in ids))
    be = num/den; out['beta'][c] = round(float(be), 3); S = {i: D[c][i][:, 0]-be*D[c][i][:, 1] for i in ids}
    out['lencorr'][c] = round(float(np.mean([np.corrcoef(D[c][i][:, 1], S[i])[0, 1] for i in ids if len(set(D[c][i][:, 1])) > 1])), 2)
    for s, f in (('mean', lambda i: D[c][i][:, 4]), ('sum', lambda i: D[c][i][:, 0]), ('cal', S.get)): K[s, c] = {i: np.argsort(f(i), kind='stable') for i in ids}
gi = {i: E[i][2].split(', ').index(E[i][1]) for i in ids}; A = {k: {i: float(v[i][0] == gi[i]) for i in ids} for k, v in K.items()}
PA = [('ur', 'ur_deva'), ('ur', 'ur_roman'), ('ur_deva', 'ur_roman'), ('ur', 'ur_roman_p'), ('ur_deva', 'hi'), ('en', 'ur'), ('en', 'ur_deva'), ('en', 'ur_roman'), ('en', 'ur_roman_p'), ('en', 'hi')]
RC = {(s, a, b): {i: rankc(K[s, a][i], K[s, b][i]) for i in ids} for s in ('mean', 'cal') for a, b in PA}
out['check_mean_rc'] = {f'{a}|{b}': round(100*np.mean(list(RC['mean', a, b].values())), 1) for a, b in PA}   # must equal report_numbers.py
for c in C: out['acc'][c] = ci(A['cal', c])
for a, b in PA: out['rc'][f'{a}|{b}'] = ci(RC['cal', a, b])
CMP = [('ur_roman', 'ur'), ('ur_deva', 'ur'), ('ur_roman_p', 'ur_roman'), ('ur_roman_p', 'ur')]
for a, b in CMP:
    out['d_rc_en'][f'{a}-{b}'] = ci({i: RC['cal', 'en', a][i]-RC['cal', 'en', b][i] for i in ids}); out['d_acc'][f'{a}-{b}'] = ci({i: A['cal', a][i]-A['cal', b][i] for i in ids})
def matched(a, b, keep=None):                                          # agreement with English on pairs equal in length in en, a and b
    X = {a: {}, b: {}, 'd': {}}; n = 0
    for i in ids:
        q = [(x, y) for x, y in itertools.combinations(range(len(D['en'][i])), 2) if all(D[c][i][x, 1] == D[c][i][y, 1] for c in ('en', a, b)) and (keep is None or keep(i, x, y))]
        if not q: continue
        n += len(q); g = {c: np.array([D[c][i][x, 0] < D[c][i][y, 0] for x, y in q]) for c in ('en', a, b)}
        for c in (a, b): X[c][i] = float((g[c] == g['en']).mean())
        X['d'][i] = X[a][i]-X[b][i]
    return dict(npairs=n, **{k: ci(v) for k, v in X.items()}) if n else dict(npairs=0)
same = {i: [x.lower() == y.lower() for x, y in zip(E[i][2].split(', '), RO[i][2].split(', '))] for i in ids}
for a, b in CMP: out['pairs'][f'{a}-{b}'] = matched(a, b)
for a, b in (('ur_roman', 'ur'), ('ur_roman_p', 'ur_roman')):
    out['pairs'][f'{a}-{b}|both identical to English'] = matched(a, b, lambda i, x, y: same[i][x] and same[i][y])
    out['pairs'][f'{a}-{b}|neither identical'] = matched(a, b, lambda i, x, y: not same[i][x] and not same[i][y])
for s in ('mean', 'sum', 'cal'):
    h = np.array([[A[s, c][i] for c in ('ur', 'ur_deva', 'ur_roman')] for i in ids]); out['coverage'][s] = dict(any=round(100*h.max(1).mean(), 1), all=round(100*h.min(1).mean(), 1), best=round(100*h.mean(0).max(), 1), top1_same_all=round(100*np.mean([len({int(K[s, c][i][0]) for c in ('ur', 'ur_deva', 'ur_roman')}) == 1 for i in ids]), 1))
json.dump(out, open(R/'results'/f'{pre}length_control.json', 'w', encoding='utf8'), indent=1)
def show(d, p=''):
    for k, v in d.items():
        if isinstance(v, dict) and 'fact' in v: print(p+k, v['mean'], v['fact'], 'rel', v['rel'], 'n', v['n'], v['nrel'])
        elif isinstance(v, dict) and any(isinstance(z, dict) for z in v.values()): print(p+k); show(v, p+'  ')
        else: print(p+k, v)
show(out)
