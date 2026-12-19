"""Tokens per word and subword Jaccard overlap with English on the corrected (v2) data. usage: token_stats.py TAG TOKENIZER_JSON  -> results/token_stats_TAG.json
Same definitions as static_analysis.py: tokens per word on prompts filled with the correct answer; overlap over all prompts and candidates."""
import sys, json, pathlib
from tokenizers import Tokenizer
R = pathlib.Path(__file__).resolve().parents[1]; tag, path = sys.argv[1:3]; tk = Tokenizer.from_file(path)
F = {'en': 'BMLAMA53/en', 'ur': 'BMLAMA53/ur', 'ur_deva': 'transliterated/ur_deva', 'ur_roman': 'v2/ur_roman', 'ur_roman_p': 'v2/ur_roman_p', 'hi': 'BMLAMA53/hi', 'ur_roman_v1': 'transliterated/ur_roman'}
V, out = {}, {}
for k, f in F.items():
    rows = [l.rstrip('\n').split('\t') for l in open(R/'data'/(f+'.tsv'), encoding='utf8')][1:]
    t = [p.replace('<mask>', a) for p, a, c, s in rows]; e = [x.ids for x in tk.encode_batch(t, add_special_tokens=False)]
    cand = sorted({x for r in rows for x in r[2].split(', ')}); V[k] = {i for x in e for i in x} | {i for x in tk.encode_batch(cand, add_special_tokens=False) for i in x.ids}
    out[k] = dict(tok_per_word=round(sum(map(len, e))/sum(len(x.split()) for x in t), 2), overlap_en=round(len(V[k] & V['en'])/len(V[k] | V['en']), 3))
json.dump(out, open(R/'results'/f'token_stats_{tag}.json', 'w'), indent=1); print(tag, out)
