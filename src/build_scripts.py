"""Build script-controlled Urdu conditions from BMLAMA-53 (ur) with a word lexicon.
  ur         original Perso-Arabic (U+064A/U+0643 left untouched: the authors' file)
  ur_deva    Urdu written in Devanagari (nuqta kept)          -> NOT Hindi
  ur_roman   Roman Urdu, conventional spelling (names as commonly written in Latin)
  ur_roman_p Roman Urdu, mechanical phonetic spelling derived from ur_deva (ablation)
Row order, candidate order, gold index and <mask> are preserved by construction and asserted.
"""
import re, sys, unicodedata as U, collections, json, pathlib
R = pathlib.Path(__file__).resolve().parents[1]
B = R/'data'/'BMLAMA53'; T = R/'data'/'transliterated'
lex = {}
for ln in open(T/'lexicon_raw.txt', encoding='utf8'):
    if ln.startswith('#') or not ln.strip(): continue
    u, r, d = ln.rstrip('\n').split('|')
    assert u not in lex, u
    lex[u] = (r, U.normalize('NFC', d))
TOK = re.compile(r"[^\s۔،()<>\-a-z,]+")

IV = dict(zip('अआइईउऊएऐओऔऑऍऋ', ['a','aa','i','ee','u','oo','e','ai','o','au','o','e','ri']))
MA = dict(zip('ािीुूेैोौॉॅृ', ['aa','i','ee','u','oo','e','ai','o','au','o','e','ri']))
CO = dict(zip('कखगघङचछजझञटठडढणतथदधनपफबभमयरलवशषसह',
  'k kh g gh n ch chh j jh n t th d dh n t th d dh n p ph b bh m y r l w sh sh s h'.split()))
NQ = {'क':'q','ख':'kh','ग':'gh','ज':'z','फ':'f','ड':'r','ढ':'rh'}
def phon(w):
    w = U.normalize('NFD', w); out=[]; i=0
    while i < len(w):
        c=w[i]
        if c in CO:
            s=CO[c]
            if i+1<len(w) and w[i+1]=='़': s=NQ.get(c,s); i+=1
            n=w[i+1] if i+1<len(w) else ''
            out.append(s)
            if n=='्': i+=1
            elif n in MA and n: out.append(MA[n]); i+=1
            elif n: out.append('a')      # inherent vowel; dropped word-finally
        elif c in IV: out.append(IV[c])
        elif c in 'ंँ': out.append('n')
        elif c=='-': out.append('-')
        else: raise ValueError((w,c,hex(ord(c))))
        i+=1
    s=''.join(out)
    # schwa deletion  VC a CV -> VCCV  (right-to-left, standard Hindi/Urdu heuristic)
    return re.sub(r'(?<=[aeiou])(b|bh|ch|d|dh|f|g|gh|h|j|k|kh|l|m|n|p|q|r|s|sh|t|th|w|y|z)a(?=(?:b|ch|d|f|g|j|k|l|m|n|p|q|r|s|t|w|y|z)h?[aeiou])', r'\1', s)

def conv(s, mode):
    if mode=='ur': return s
    def f(m):
        r,d=lex[m.group(0)]
        return d if mode=='ur_deva' else r if mode=='ur_roman' else phon(d)
    s=TOK.sub(f,s)
    s=s.replace('۔','।' if mode=='ur_deva' else '.').replace('،',',')
    return s

if __name__=='__main__':
    rows=[l.rstrip('\n').split('\t') for l in open(B/'ur.tsv',encoding='utf8')][1:]
    vocab={t for r in rows for t in TOK.findall(r[0].replace('<mask>',' ')+' '+r[2])}
    print('vocab',len(vocab),'missing',vocab-set(lex),'unused',len(set(lex)-vocab))
    rep={}
    for mode in ('ur_deva','ur_roman','ur_roman_p'):
        out=[]; coll=0; crow=0
        for p,a,c,s in rows:
            cs=c.split(', ')
            tc=[conv(x,mode) for x in cs]
            # ", " is the field separator: entity-internal Urdu comma must not create one
            tc=[x.replace(', ',' ') for x in tc]
            i=cs.index(a); assert tc[i] is not None
            subj=conv(s,mode); pr='<mask>'.join(conv(x,mode) for x in p.split('<mask>'))
            assert pr.count('<mask>')==1
            k=len(tc)-len(set(tc)); coll+=k; crow+=k>0
            out.append([pr,tc[i],', '.join(tc),subj])
            assert len(', '.join(tc).split(', '))==len(cs)
            assert not re.search(r'[؀-ۿ]',pr+''.join(tc)),pr
        with open(B.parent/'transliterated'/f'{mode}.tsv','w',encoding='utf8',newline='\n') as f:
            f.write('Prompt\tAns\tCandidate Ans\tSubject\n'); f.writelines('\t'.join(o)+'\n' for o in out)
        ents={}; 
        for r in rows:
            for e in r[2].split(', '): ents.setdefault(conv(e,mode),set()).add(e)
        rep[mode]=dict(rows=len(out),rows_with_collision=crow,collided_candidates=coll,global_merges=[sorted(v) for v in ents.values() if len(v)>1])
        for o in out[:2]+out[1000:1002]+out[2500:2502]: print(mode,o[0],'|',o[1],'|',o[2][:90])
    print(json.dumps(rep,ensure_ascii=False)); json.dump(rep,open(T/'build_report.json','w',encoding='utf8'),ensure_ascii=False,indent=1)
