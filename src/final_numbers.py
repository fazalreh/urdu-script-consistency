"""Numbers for the final report that length_control.py and ceiling.py do not give, on corrected (v2) data. usage: final_numbers.py TAG -> results/modal/TAG_final.json
All four scoring rules: accuracy, RankC, paired differences with relation-level intervals; the same without facts that contain a wrong English-Urdu link;
length-only baseline; tokens per word; BMLAMA-17 reproduction."""
import sys, os, json, pathlib, collections, numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; tag = sys.argv[1]; B = 5000
L = lambda f: [l.rstrip('\n').split('\t') for l in open(R/'data'/(f+'.tsv'), encoding='utf8')][1:]
F = {'en': 'BMLAMA53/en', 'ur': 'BMLAMA53/ur', 'ur_deva': 'transliterated/ur_deva', 'ur_roman': 'v2/ur_roman', 'ur_roman_p': 'v2/ur_roman_p', 'hi': 'BMLAMA53/hi'}
T = {c: L(f) for c, f in F.items()}; E = T['en']
def load(n):
    o = {}
    for x in np.load(R/'results/modal'/f'{tag}_{n}.npz')['res']: o.setdefault(int(x[0]), []).append(x[2:])
    return {k: np.array(v) for k, v in o.items()}
D = {c: load(c) for c in F}; ids = [i for i in D['en'] if len(D['en'][i]) > 1]; rel = np.array([E[i][0].replace(E[i][3], 'X') for i in ids])
WR = {tuple(l.rstrip('\n').split('\t')[:2]) for l in open(R/'data/wrong_links_en_ur.tsv', encoding='utf8') if l.strip() and not l.startswith('#')}
keep = np.array([not any(p in WR for p in zip(E[i][2].split(', '), T['ur'][i][2].split(', '))) for i in ids])
W = {N: (lambda w: w/w.sum())(np.exp(N-np.arange(1, N+1.))) for N in range(1, 40)}
def rankc(a, b):
    N = len(a); p = np.empty(N, int); q = np.empty(N, int); p[a] = np.arange(N); q[b] = np.arange(N)
    return float(W[N] @ (np.bincount(np.maximum(p, q), minlength=N).cumsum()/np.arange(1, N+1)))
def ci(x, m=None):
    x, r = (x, rel) if m is None else (x[m], rel[m]); u = sorted(set(r)); s = np.array([x[r == k].sum() for k in u]); n = np.array([(r == k).sum() for k in u])
    j = np.random.default_rng(5316).integers(0, len(u), (B, len(u))); return dict(mean=round(100*float(x.mean()), 1), rel=[round(100*float(v), 1) for v in np.percentile(s[j].sum(1)/n[j].sum(1), [2.5, 97.5])])
def scores(c, r):
    d = D[c]
    if r == 'mean': return [d[i][:, 4] for i in ids]
    if r == 'sum': return [d[i][:, 0] for i in ids]
    if r == 'candmean': return [d[i][:, 2]/d[i][:, 3] for i in ids]
    z = [d[i][:, :2]-d[i][:, :2].mean(0) for i in ids]; be = sum((v[:, 0]*v[:, 1]).sum() for v in z)/sum((v[:, 1]**2).sum() for v in z)
    return [d[i][:, 0]-be*d[i][:, 1] for i in ids]
gi = [E[i][2].split(', ').index(E[i][1]) for i in ids]; out = dict(n=len(ids), n_clean=int(keep.sum()))
PA = [('ur', 'ur_deva'), ('ur', 'ur_roman'), ('ur_deva', 'ur_roman'), ('ur', 'ur_roman_p'), ('ur_deva', 'hi'), ('ur', 'hi'), ('en', 'ur'), ('en', 'ur_deva'), ('en', 'ur_roman'), ('en', 'ur_roman_p'), ('en', 'hi')]
CMP = [('ur_roman', 'ur'), ('ur_roman_p', 'ur_roman'), ('ur_deva', 'ur'), ('ur_roman_p', 'ur')]
for r in ('mean', 'sum', 'candmean', 'cal'):
    K = {c: [np.argsort(v, kind='stable') for v in scores(c, r)] for c in F}; A = {c: np.array([float(k[0] == g) for k, g in zip(K[c], gi)]) for c in F}
    Q = {(a, b): np.array([rankc(x, y) for x, y in zip(K[a], K[b])]) for a, b in PA}; h = np.array([A['ur'], A['ur_deva'], A['ur_roman']])
    out[r] = dict(acc={c: ci(v) for c, v in A.items()}, rc={f'{a}|{b}': ci(v) for (a, b), v in Q.items()}, d_rc_en={f'{a}-{b}': ci(Q['en', a]-Q['en', b]) for a, b in CMP},
                  d_acc={f'{a}-{b}': ci(A[a]-A[b]) for a, b in CMP}, d_rc_en_clean={f'{a}-{b}': ci(Q['en', a]-Q['en', b], keep) for a, b in CMP},
                  clean_shift=round(max(abs(100*(Q['en', c].mean()-Q['en', c][keep].mean())) for c in F if c != 'en'), 1),
                  any=round(100*float(h.max(0).mean()), 1), all=round(100*float(h.min(0).mean()), 1), top1_same=round(100*float(np.mean([K['ur'][i][0] == K['ur_deva'][i][0] == K['ur_roman'][i][0] for i in range(len(ids))])), 1))
    if r != 'candmean': out[r]['lencorr'] = {c: round(float(np.mean([np.corrcoef(D[c][i][:, 1], s)[0, 1] for i, s in zip(ids, scores(c, r)) if len(set(D[c][i][:, 1])) > 1])), 2) for c in F}
    if r == 'cal': out['examples'] = [[E[i][0], E[i][1]]+[E[i][2].split(', ')[K[c][n][0]] for c in ('en', 'ur', 'ur_deva', 'ur_roman', 'ur_roman_p')] for n, i in enumerate(ids) if ' is the capital of ' in E[i][0]]
out['length_only'] = {}
for a, b in PA[:3]:
    for nm, sg in (('longer_first', -1), ('shorter_first', 1)):
        g = np.random.default_rng(5316); out['length_only'][f'{a}|{b}|{nm}'] = round(100*float(np.mean([rankc(np.lexsort((g.random(len(D[a][i])), sg*D[a][i][:, 1])), np.lexsort((g.random(len(D[b][i])), sg*D[b][i][:, 1]))) for _ in range(20) for i in ids])), 1)
out['tok_per_word'] = {c: round(float(sum(D[c][i][r[2].split(', ').index(r[1]), 1] for i, r in enumerate(T[c]))/sum(len(r[0].replace('<mask>', r[1]).split()) for r in T[c])), 2) for c in F}
if os.path.exists(R/'results/modal'/f'{tag}_17en.npz'):
    out['bmlama17'] = {}
    for l in ('en', 'fr'):
        X = L('BMLAMA17/'+l); d = load('17'+l); n = h = 0
        for i, v in d.items():
            c = X[i][2].split(', '); g = X[i][1].split(', '); t = [c[j] for j in np.argsort(v[:, 4], kind='stable')[:len(g)]]; n += len(g); h += sum(x in t for x in g)
        out['bmlama17'][l] = round(100*h/n, 1)
json.dump(out, open(R/'results/modal'/f'{tag}_final.json', 'w', encoding='utf8'), ensure_ascii=False, indent=1); print(tag, 'done')
