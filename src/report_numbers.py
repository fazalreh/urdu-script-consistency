"""Single source for every number in report/main.tex.  usage: report_numbers.py PREFIX [EN17.npz FR17.npz]
Seeds are reset per statistic, so intervals are stable. Output: results/<PREFIX>report_numbers.json + stdout."""
import sys, json, pathlib, collections, numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; pre = sys.argv[1]; B = 5000
L = lambda f: [l.rstrip('\n').split('\t') for l in open(R/'data'/(f+'.tsv'), encoding='utf8')][1:]
F = {'en': 'BMLAMA53/en', 'ur': 'BMLAMA53/ur', 'hi': 'BMLAMA53/hi', 'ur_deva': 'transliterated/ur_deva',
     'ur_roman': 'transliterated/ur_roman', 'ur_roman_p': 'transliterated/ur_roman_p'}
T = {c: L(f) for c, f in F.items()}
w = lambda N: (lambda e: e/e.sum())(np.exp(N - np.arange(1, N+1.)))
def consist(a, b):
    n = len(a); return float((w(n)*[len(set(a[:j]) & set(b[:j]))/j for j in range(1, n+1)]).sum())
def load(n):
    o = {}
    for x in np.load(R/'results'/f'{pre}{n}.npz')['res']: o.setdefault(int(x[0]), []).append(x[2:])
    return {k: np.array(v) for k, v in o.items()}      # sum, T, candsum, candn, mean
D = {c: load(c) for c in F}
ids = [i for i in D['en'] if len(D['en'][i]) > 1]
rel = np.array([T['en'][i][0].replace(T['en'][i][3], 'X') for i in ids])
# ---- entity links: suspected wrong (English, Urdu) pairs, not yet independently verified
WR = {tuple(l.rstrip('\n').split('\t')[:2]) for l in open(R/'data'/'wrong_links_en_ur.tsv', encoding='utf8') if l.strip() and not l.startswith('#')}
bad = set(); cells = 0; goldbad = 0; relb = collections.Counter()
for i, (a, b) in enumerate(zip(T['en'], T['ur'])):
    k = [(x, y) for x, y in zip(a[2].split(', '), b[2].split(', ')) if (x, y) in WR]
    if k: bad.add(i); cells += len(k); relb[a[0].replace(a[3], '[X]')] += 1
    goldbad += (a[1], b[1]) in WR
out = dict(n=len(ids), n_all=len(D['en']), nrel=len(set(rel)), rel_top=collections.Counter(rel.tolist()).most_common(3),
           wrong=dict(pairs=len(WR), rows=len(bad), cells=cells, gold=goldbad, rel=dict(relb), in_sample=len(bad & set(ids))))
out['floor'] = float(np.mean([(w(len(D['en'][i]))*np.arange(1, len(D['en'][i])+1)/len(D['en'][i])).sum() for i in ids]))
out['acc_chance'] = float(np.mean([1/len(D['en'][i]) for i in ids]))
floor = np.array([(w(len(D['en'][i]))*np.arange(1, len(D['en'][i])+1)/len(D['en'][i])).sum() for i in ids])
def ci(x):
    rng = np.random.default_rng(5316); x = np.asarray(x, float); n = len(x)
    f = x[rng.integers(0, n, (B, n))].mean(1)
    u = sorted(set(rel)); s = np.array([x[rel == k].sum() for k in u]); c = np.array([(rel == k).sum() for k in u])
    j = rng.integers(0, len(u), (B, len(u))); g = s[j].sum(1)/c[j].sum(1)
    p = lambda z: [round(float(v)*100, 1) for v in np.percentile(z, [2.5, 97.5])]
    return dict(mean=round(100*float(x.mean()), 1), fact=p(f), rel=p(g))
S = {'mean': lambda v: v[:, 4], 'sum': lambda v: v[:, 0], 'candmean': lambda v: v[:, 2]/v[:, 3]}
gi = [T['en'][i][2].split(', ').index(T['en'][i][1]) for i in ids]
keep = np.array([i not in bad for i in ids])
PA = [('ur', 'ur_deva'), ('ur', 'ur_roman'), ('ur', 'ur_roman_p'), ('ur_deva', 'ur_roman'), ('ur_deva', 'hi'), ('ur', 'hi'), ('en', 'ur'), ('en', 'ur_deva'), ('en', 'ur_roman'), ('en', 'ur_roman_p'), ('en', 'hi'), ('ur_deva', 'ur_roman_p')]
acc, rc = {}, {}
for s in S:
    K = {c: [np.argsort(S[s](D[c][i]), kind='stable') for i in ids] for c in F}
    for c in F: acc[s, c] = np.array([k[0] == g for k, g in zip(K[c], gi)], float)
    for a, b in PA: rc[s, a, b] = np.array([consist(x, y) for x, y in zip(K[a], K[b])])
out['acc'] = {f'{s}|{c}': ci(v) for (s, c), v in acc.items()}
out['rc'] = {'|'.join(k): ci(v) for k, v in rc.items()}
out['rc_clean'] = {'|'.join(k): round(100*float(v[keep].mean()), 1) for k, v in rc.items()}
out['rc_minus_floor'] = {'|'.join(k): ci(v-floor) for k, v in rc.items()}
out['d_rc_en'] = {f'{s}|{a}-{b}': ci(rc[s, 'en', a]-rc[s, 'en', b]) for s in S for a, b in (('ur_roman', 'ur'), ('ur_roman_p', 'ur_roman'), ('ur_roman_p', 'ur'), ('ur_deva', 'ur'), ('ur_deva', 'ur_roman'))}
out['d_acc'] = {f'{s}|{a}-{b}': ci(acc[s, a]-acc[s, b]) for s in S for a, b in (('ur_roman', 'ur'), ('ur_deva', 'ur'), ('ur_roman_p', 'ur_roman'))}
out['sum_minus_mean'] = {f'{a}|{b}': ci(rc['sum', a, b]-rc['mean', a, b]) for a, b in PA}
out['acc_sum_minus_mean'] = {c: ci(acc['sum', c]-acc['mean', c]) for c in F}
# length diagnostics: rank by token count only, random tie-breaking (200 draws), both directions
def lenrc(a, b, sign):
    rng = np.random.default_rng(5316); z = []
    for _ in range(200):
        z.append(np.mean([consist(np.lexsort((rng.random(len(D[a][i])), sign*D[a][i][:, 1])), np.lexsort((rng.random(len(D[b][i])), sign*D[b][i][:, 1]))) for i in ids]))
    return round(100*float(np.mean(z)), 1)
out['length_only'] = {f'{a}|{b}': dict(longer_first=lenrc(a, b, -1), shorter_first=lenrc(a, b, 1)) for a, b in PA[:6]}
out['lencorr'] = {}
for s in ('mean', 'sum'):
    for c in F:
        r = [np.corrcoef(D[c][i][:, 1], S[s](D[c][i]))[0, 1] for i in ids if len(set(D[c][i][:, 1])) > 1]
        out['lencorr'][f'{s}|{c}'] = [round(float(np.mean(r)), 2), len(r)]
# confounder facts (full data)
eq = tot = 0
for a, b in zip(T['en'], T['ur_roman']):
    for x, y in zip(a[2].split(', '), b[2].split(', ')): tot += 1; eq += x.lower() == y.lower()
out['ur_roman_cand_equal_en'] = round(100*eq/tot, 1)
sp = [[x.replace(' ', '').lower() == y.replace(' ', '').lower() and x.lower() != y.lower() for x, y in zip(a[2].split(', '), b[2].split(', '))] for a, b in zip(T['en'], T['ur_roman'])]
out['split_names'] = dict(cells=sum(map(sum, sp)), pct=round(100*sum(map(sum, sp))/tot, 1), rows=sum(any(x) for x in sp), gold=sum(x[-1] for x in sp), pilot=sum(any(sp[i]) for i in D['en']))
fin = lambda c, e: round(100*np.mean([r[0].replace(' ', '').endswith('<mask>'+e) or r[0].endswith('<mask>') for r in T[c]]), 1)
out['mask_final'] = dict(en=fin('en', '.'), ur=fin('ur', '۔'))
if len(sys.argv) > 3:
    def rk(p):
        o = {}
        for x in np.load(p)['res']: o.setdefault(int(x[0]), []).append(x[6])
        return {i: np.argsort(v, kind='stable') for i, v in o.items()}
    K = {'en': rk(sys.argv[2]), 'fr': rk(sys.argv[3])}; q = sorted(K['en']); T17 = {l: L('BMLAMA17/'+l) for l in K}; o = {'n': len(q)}
    for l in K:
        c = []; t = []
        for i in q:
            cs = T17[l][i][2].split(', '); g = T17[l][i][1].split(', '); top = [cs[k] for k in K[l][i][:len(g)]]
            c.append(sum(x in top for x in g)); t.append(len(g))
        c, t = np.array(c), np.array(t); j = np.random.default_rng(5316).integers(0, len(q), (B, len(q))); z = c[j].sum(1)/t[j].sum(1)
        o[l] = [round(100*c.sum()/t.sum(), 1), np.percentile(100*z, [2.5, 97.5]).round(1).tolist()]
    v = np.array([consist(K['en'][i], K['fr'][i]) for i in q]); z = v[np.random.default_rng(5316).integers(0, len(v), (B, len(v)))].mean(1)
    o['rankc'] = [round(100*v.mean(), 1), np.percentile(100*z, [2.5, 97.5]).round(1).tolist()]
    o['floor'] = round(100*float(np.mean([(w(len(K['en'][i]))*np.arange(1, len(K['en'][i])+1)/len(K['en'][i])).sum() for i in q])), 1)
    out['repro17'] = o
json.dump(out, open(R/'results'/f'{pre}report_numbers.json', 'w', encoding='utf8'), ensure_ascii=False, indent=1)
def show(d, p=''):
    for k, v in d.items():
        if isinstance(v, dict) and 'fact' in v: print(p+k, v['mean'], v['fact'], 'rel', v['rel'])
        elif isinstance(v, dict): print(p+k); show(v, p+'  ')
        else: print(p+k, v)
show(out)
