"""Checks report/final/main.tex: LaTeX structure, citations, and every table and figure value against results/modal/*.json."""
import re, json, pathlib
R = pathlib.Path(__file__).resolve().parents[1]; s = (R/'report/final/main.tex').read_text(encoding='utf8'); body = re.sub(r'(?<!\\)%.*', '', s)
print('braces', len(re.findall(r'(?<!\\)\{', body)), len(re.findall(r'(?<!\\)\}', body))); st = []
for m in re.finditer(r'\\(begin|end)\{([\w*]+)\}', body):
    if m[1] == 'begin': st.append(m[2])
    else: assert st.pop() == m[2], m
print('open environments', st, '| $ even', len(re.findall(r'(?<!\\)\$', body)) % 2 == 0)
cite = [x.strip() for m in re.findall(r'\\cite\{([^}]*)\}', body) for x in m.split(',')]; bib = re.findall(r'\\bibitem\{(\w+)\}', body)
print('cited xor listed', set(cite) ^ set(bib), '| citation order ok', list(dict.fromkeys(cite)) == bib)
print('refs without label', set(re.findall(r'\\(?:eq)?ref\{([^}]*)\}', body))-set(re.findall(r'\\label\{([^}]*)\}', body)), '| non-ASCII', set(re.findall(r'[^\x00-\x7f]', s)))
for t in re.findall(r'\\begin\{tabular\}.*?\\end\{tabular\}', body, re.S):
    rows = re.sub(r'\\hline|\\cline\{[^}]*\}', '', t.split('\n', 1)[1]).split('\\\\'); print('columns', sorted({r.count('&')+1+sum(int(x)-1 for x in re.findall(r'\\multicolumn\{(\d+)\}', r)) for r in rows[:-1]}))
M = ('b560m', 'b3b', 'b7b', 'xglm', 'qwen'); J = lambda k: {m: json.loads((R/'results/modal'/f'{m}_{k}.json').read_text(encoding='utf8')) for m in M}
X, Y, Z = J('final'), J('length_control'), J('ceiling'); num = lambda r: [float(x) for x in re.findall(r'-?\d+\.\d+', r)]; bad = []; n = 0
def line(k, tab): return next(l for l in s.split('\\label{'+tab+'}')[1].split('\\end{tabular}')[0].split('\n') if l.startswith(k))
def cmp(k, v, e):
    global n; n += len(e)
    if v != e: bad.append((k, v, e))
for k, c in {'\\arab &': 'ur', '\\deva &': 'ur_deva', '\\rom &': 'ur_roman', '\\romp &': 'ur_roman_p', 'Hindi &': 'hi', 'English &': 'en'}.items():
    cmp(k, num(line(k, 'tab:res')), [X[m]['cal']['acc'][c]['mean'] for m in M]+([X[m][r]['rc'][f'en|{c}']['mean'] for r in ('mean', 'cal') for m in M] if c != 'en' else []))
for k, (g, c) in {'\\arab, reworded': ('paraphrase', 'ur'), '\\rom, reworded': ('paraphrase', 'ur_roman'), 'English, reworded': ('paraphrase', 'en'), '\\arab\\ / \\deva': ('script', 'ur|ur_deva'), '\\arab\\ / \\rom': ('script', 'ur|ur_roman'), '\\deva\\ / \\rom': ('script', 'ur_deva|ur_roman')}.items():
    cmp(k, num(line(k, 'tab:pairs')), [Z[m]['cal'][g][c]['mean'] for m in M])
P = re.findall(r'^(?:All|Both same|Neither same) &.*', s.split('\\label{tab:match}')[1].split('\\end{tabular}')[0], re.M); assert len(P) == 6
for k, r in zip([a+z for a in ('ur_roman-ur', 'ur_roman_p-ur_roman') for z in ('', '|both identical to English', '|neither identical')], P):
    cmp(k, num(r), [v for m in M for v in (Y[m]['pairs'][k]['d']['mean'], *Y[m]['pairs'][k]['d']['rel'])])
F = [list(map(float, x)) for x in re.findall(r'^(-?[\d.]+) ([\d.]+) ([\d.]+) ([\d.]+)$', s, re.M)]; assert len(F) == 20; it = iter(F)
for k in ('ur_roman-ur', 'ur_roman_p-ur_roman'):
    for r in ('mean', 'cal'):
        for m in M:
            d = X[m][r]['d_rc_en'][k]; x, _, lo, hi = next(it); cmp((k, r, m), [x, round(x-lo, 1), round(x+hi, 1)], [d['mean'], *d['rel']])
print('values checked', n, '| mismatches', bad or 'none')
rng = lambda f: (min(f), max(f)); T = lambda f: [f(m) for m in M]; C = ('ur_roman-ur', 'ur_roman_p-ur_roman')
print('--- ranges quoted in the text')
for r in ('mean', 'sum', 'candmean', 'cal'):
    print(r, [(c, T(lambda m: X[m][r]['d_rc_en'][c]['mean']), 'interval excludes 0:', T(lambda m: X[m][r]['d_rc_en'][c]['rel'][0]*X[m][r]['d_rc_en'][c]['rel'][1] > 0)) for c in C], 'clean shift', max(T(lambda m: X[m][r]['clean_shift'])), 'lencorr', rng([v for m in M for v in X[m][r].get('lencorr', {'x': 0}).values()]))
print('calibrated accuracy roman-arab', T(lambda m: X[m]['cal']['d_acc'][C[0]])); print('roman/romp equal-length agreement', T(lambda m: (Y[m]['pairs'][C[1]]['ur_roman']['mean'], Y[m]['pairs'][C[1]]['ur_roman_p']['mean'])))
print('reword minus script, calibrated', rng([v['mean'] for m in M for v in Z[m]['cal']['ur_paraphrase_minus_script'].values()]), 'lowest bound any rule', min(v['rel'][0] for m in M for r in ('mean', 'sum', 'cal') for v in Z[m][r]['ur_paraphrase_minus_script'].values()))
print('same top answer', T(lambda m: X[m]['cal']['top1_same']), 'any/all', T(lambda m: (X[m]['cal']['any'], X[m]['cal']['all'])), 'pairs', T(lambda m: Y[m]['pairs'][C[0]]['npairs']), 'neither', T(lambda m: Y[m]['pairs'][C[1]+'|neither identical']['npairs']), '1 pct = 1298')
print('deva-hindi cal', T(lambda m: X[m]['cal']['rc']['ur_deva|hi']['mean']), 'arab-deva cal', T(lambda m: X[m]['cal']['rc']['ur|ur_deva']['mean']), 'sum', T(lambda m: X[m]['sum']['rc']['ur|ur_deva']['mean']), 'arab-rom cal', T(lambda m: X[m]['cal']['rc']['ur|ur_roman']['mean']), 'len-only', T(lambda m: X[m]['length_only']['ur|ur_deva|shorter_first']))
print('english acc mean', T(lambda m: X[m]['mean']['acc']['en']['mean']), 'bmlama17', T(lambda m: X[m].get('bmlama17')), 'tok/word', T(lambda m: X[m]['tok_per_word']))
def plain(p):
    t = re.sub(r'(?<!\\)%.*', '', p).split('\\maketitle')[1]; t = re.sub(r'\\begin\{(tikzpicture|tabular|equation)\}.*?\\end\{\1\}', '', t, flags=re.S); return len(re.sub(r'\s+', ' ', re.sub(r'\\[a-zA-Z]+\*?|[{}$\\~]', '', t)))
print('running text characters', plain(s), '| two-model version', plain((R/'report/final/backup_two_models.tex').read_text(encoding='utf8')))
