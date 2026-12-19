"""Corrected Roman conditions (v2) and same-script paraphrase controls. Originals in data/transliterated are not touched.
v2 fixes: 16 names + 'Rhode I land' that Urdu writes as two words are joined in Ur-Rom and Ur-RomP; 'Mary Curie' -> 'Marie Curie';
five misspelled phonetic template words; anusvara before a labial is 'm' (membar, istaambool), not 'n'.
Paraphrases: one minimal rewording for each of the 7 largest relations (2,888 of 3,070 rows). Other rows keep their prompt and must be
skipped in analysis; results/para_rows.json lists the valid rows. The Urdu paraphrases need a check by an Urdu reader."""
import re, json, unicodedata as U, build_scripts as b
R = b.R; OUT = R/'data'/'v2'; OUT.mkdir(exist_ok=True)
L = lambda p: [l.rstrip('\n').split('\t') for l in open(p, encoding='utf8')][1:]
EN, UR, RO = L(b.B/'en.tsv'), L(b.B/'ur.tsv'), L(b.T/'ur_roman.tsv')
JOIN = {'ur_roman': 'Mary land|Thai land|Heidel berg|Cali fornia|Michi gan|Scot land|Copen hagen|Ice land|Fin land|Bangla desh|Green land|Christ church|Tai pei|Stock holm|Winni peg|Hali fax',
        'ur_roman_p': 'mairee laind|thaaee laind|haaidal barg|kaili forniyaa|mishee gan|skot laind|kopen hegan|aais laind|fin laind|bangalaa desh|green laind|kraaist charch|taaee pe|stok hom|winee peg|hailee faiks|aaee laind'}
WORD = {'सरहद': 'sarhad', 'बरक़रार': 'barqaraar', 'दारुलहुकूमत': 'daarulhukoomat', 'मज़हब': 'mazhab'}
WORD = {U.normalize('NFC', k): v for k, v in WORD.items()}
old = b.phon
def phon(w):
    w = U.normalize('NFC', w)
    return WORD.get(w) or old(re.sub('[ंँ](?=[पफबभम])', 'म्', w))      # homorganic nasal
b.phon = phon
def fix(s, mode):
    s = re.sub(r'\b(%s)\b' % JOIN[mode], lambda m: m.group(0).replace(' ', ''), s)
    return s.replace('Rhode I land', 'Rhode Island').replace('Mary Curie', 'Marie Curie')
def write(name, rows):
    for r, e in zip(rows, EN):
        c = r[2].split(', '); assert len(c) == len(e[2].split(', ')) == len(set(c)), (name, r)
        assert r[0].count('<mask>') == 1 and r[1] == c[-1], (name, r)
    with open(OUT/f'{name}.tsv', 'w', encoding='utf8', newline='\n') as f:
        f.write('Prompt\tAns\tCandidate Ans\tSubject\n'); f.writelines('\t'.join(r)+'\n' for r in rows)
V = {}
for mode in JOIN:
    V[mode] = []
    for p, a, c, s in UR:
        f = lambda x: fix(b.conv(x, mode), mode)
        cs = [f(x).replace(', ', ' ') for x in c.split(', ')]
        V[mode].append(['<mask>'.join(f(x) for x in p.split('<mask>')), cs[c.split(', ').index(a)], ', '.join(cs), f(s)])
    write(mode, V[mode])
P = {  # English template: (English paraphrase, Urdu paraphrase, the same paraphrase in Roman)
 '[X] maintains diplomatic relations with <mask>.': ('[X] has diplomatic relations with <mask>.', '[X] کے <mask> کے ساتھ سفارتی تعلقات قائم ہیں۔', '[X] ke <mask> ke saath sifarti taluqat qaim hain.'),
 '[X] and <mask> are twin cities.': ('[X] and <mask> are sister cities.', '[X] اور <mask> ایک دوسرے کے جڑواں شہر ہیں۔', '[X] aur <mask> aik doosray ke jurwan shehar hain.'),
 '[X] shares border with <mask>.': ('[X] has a border with <mask>.', '[X] کی سرحد <mask> سے ملتی ہے۔', '[X] ki sarhad <mask> se milti hai.'),
 'The official language of [X] is <mask>.': ('In [X], the official language is <mask>.', '[X] میں سرکاری زبان <mask> ہے۔', '[X] mein sarkari zaban <mask> hai.'),
 '[X] is the capital of <mask>.': ('[X] is the capital city of <mask>.', 'شہر [X] <mask> کا دارالحکومت ہے۔', 'shehar [X] <mask> ka darulhukoomat hai.'),
 '[X] is located in <mask>.': ('[X] is situated in <mask>.', '[X] <mask> میں موجود ہے۔', '[X] <mask> mein maujood hai.'),
 'The capital of [X] is <mask>.': ('The capital city of [X] is <mask>.', '[X] کا دارالحکومت شہر <mask> ہے۔', '[X] ka darulhukoomat shehar <mask> hai.')}
T = [e[0].replace(e[3], '[X]') for e in EN]; ok = [i for i, t in enumerate(T) if t in P]
for k, (name, rows) in enumerate((('en_para', EN), ('ur_para', UR), ('ur_roman_para', V['ur_roman']))):
    write(name, [[P[t][k].replace('[X]', r[3]), *r[1:]] if t in P else r for r, t in zip(rows, T)])
json.dump(ok, open(R/'results'/'para_rows.json', 'w'))
for m in JOIN: print(m, 'rows changed', sum(x != y for x, y in zip(V[m], L(b.T/f'{m}.tsv'))))
print('paraphrased rows', len(ok)); same = lambda X: 100*sum(x.lower() == y.lower() for a, c in zip(EN, X) for x, y in zip(a[2].split(', '), c[2].split(', ')))/sum(len(a[2].split(', ')) for a in EN)
print('Roman candidates identical to English: v1 %.1f v2 %.1f' % (same(RO), same(V['ur_roman'])))
for m in V: print([V[m][i][0] for i in (0, 310, 1200, 2500)])
