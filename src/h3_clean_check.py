"""H3 robustness: Ur-RomP minus Ur-Rom RankC with English, split by whether the Ur-RomP prompt contains a known template spelling error. Output: results/h3_clean_check.json"""
import json, pathlib, re, numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; B = 5000
L = lambda f: [l.rstrip('\n').split('\t') for l in open(R/'data'/(f+'.tsv'), encoding='utf8')][1:]
P = L('transliterated/ur_roman_p'); E = L('BMLAMA53/en')
bad = {i for i, x in enumerate(P) if re.search(r'\b(sarahad|barqraar|daarulahukoomat|menbar|mazahab)\b', x[0])}
w = lambda N: (lambda e: e/e.sum())(np.exp(N-np.arange(1, N+1.)))
cs = lambda a, b: float((w(len(a))*[len(set(a[:j]) & set(b[:j]))/j for j in range(1, len(a)+1)]).sum())
S = {'mean': lambda v: v[:, 4], 'sum': lambda v: v[:, 0], 'candmean': lambda v: v[:, 2]/v[:, 3]}; out = {'bad_prompts': len(bad)}
for m in ('560m', '3b'):
    D = {}
    for c in ('en', 'ur_roman', 'ur_roman_p'):
        o = {}
        for x in np.load(R/f'results/full{m}_{c}.npz')['res']: o.setdefault(int(x[0]), []).append(x[2:])
        D[c] = {k: np.array(v) for k, v in o.items()}
    ids = [i for i in D['en'] if len(D['en'][i]) > 1]
    for s, f in S.items():
        K = {c: {i: np.argsort(f(D[c][i]), kind='stable') for i in ids} for c in D}
        d = {i: cs(K['en'][i], K['ur_roman_p'][i])-cs(K['en'][i], K['ur_roman'][i]) for i in ids}
        for g, sel in (('clean', [i for i in ids if i not in bad]), ('error', [i for i in ids if i in bad])):
            x = np.array([d[i] for i in sel]); rel = np.array([E[i][0].replace(E[i][3], 'X') for i in sel]); u = sorted(set(rel)); rng = np.random.default_rng(5316)
            fct = x[rng.integers(0, len(x), (B, len(x)))].mean(1); a = np.array([x[rel == k].sum() for k in u]); n = np.array([(rel == k).sum() for k in u]); j = rng.integers(0, len(u), (B, len(u)))
            p = lambda z: [round(100*float(q), 1) for q in np.percentile(z, [2.5, 97.5])]
            out[f'{m}|{s}|{g}'] = dict(n=len(x), nrel=len(u), mean=round(100*float(x.mean()), 1), fact=p(fct), rel=p(a[j].sum(1)/n[j].sum(1)))
json.dump(out, open(R/'results/h3_clean_check.json', 'w'), indent=1)
for k, v in out.items(): print(k, v)
