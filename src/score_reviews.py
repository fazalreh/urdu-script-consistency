"""Integrity check, counts, key comparison and agreement for blind_review_completed.xlsx vs ai_review.xlsx (non-blind). Output: results/review_comparison.json"""
import csv, json, pathlib, collections
from openpyxl import load_workbook
R = pathlib.Path(__file__).resolve().parents[1]; D = R/'docs'
A, B, N = (load_workbook(D/f) for f in ('blind_review_input.xlsx', 'blind_review_completed.xlsx', 'ai_review.xlsx'))
S = {'1 Prompts': (27, 6, [(7, 'devanagari'), (8, 'roman'), (9, 'phonetic'), (10, 'urdu_matches_english')], 11),
     '2 Entities': (100, 6, [(7, 'devanagari'), (8, 'roman'), (9, 'phonetic')], 10), '3 Links': (62, 3, [(4, 'same')], 5)}
key = {int(r['link_no']): r['group'] for r in csv.DictReader(open(D/'human_review_KEY_do_not_show_reviewer.csv', encoding='utf-8-sig'))}
norm = lambda v: str(v).strip().lower() if v is not None else None
out = {'sheets': B.sheetnames, 'changed_source_cells': [], 'bad_answers': [], 'no_without_comment': []}
def kappa(x, y):
    n = len(x); po = sum(a == b for a, b in zip(x, y))/n; cx, cy = collections.Counter(x), collections.Counter(y)
    pe = sum(cx[k]*cy[k] for k in cx)/n/n; return round(po, 3), round((po-pe)/(1-pe), 3) if pe < 1 else None
for s, (n, k, cols, com) in S.items():
    for r in range(1, n+3):
        for c in range(1, k+1):
            if A[s].cell(r, c).value != B[s].cell(r, c).value: out['changed_source_cells'].append([s, r, c, str(A[s].cell(r, c).value), str(B[s].cell(r, c).value)])
    for c, h in cols:
        b = [norm(B[s].cell(i+2, c).value) for i in range(1, n+1)]; a = [norm(N[s].cell(i+2, c).value) for i in range(1, n+1)]
        out['bad_answers'] += [[s, i+1, h, v] for i, v in enumerate(b) if v not in ('yes', 'no', 'unsure')]
        out[f'{s}|{h}'] = dict(blind=dict(collections.Counter(map(str, b))), nonblind=dict(collections.Counter(map(str, a))), agreement_kappa=kappa(a, b),
            both_no=[i+1 for i in range(n) if a[i] == b[i] == 'no'], only_blind_no=[i+1 for i in range(n) if b[i] == 'no' != a[i]], only_nonblind_no=[i+1 for i in range(n) if a[i] == 'no' != b[i]])
        out['no_without_comment'] += [[s, i+1, h] for i, v in enumerate(b) if v == 'no' and not B[s].cell(i+3, com).value]
out['links_vs_key'] = {g: dict(collections.Counter(norm(B['3 Links'].cell(i+2, 4).value) for i in key if key[i] == g)) for g in ('suspected_wrong', 'control')}
json.dump(out, open(R/'results/review_comparison.json', 'w', encoding='utf8'), ensure_ascii=False, indent=1)
for k, v in out.items(): print(k, ':', v)
for s, (n, k, cols, com) in S.items():
    print('##', s, 'blind no/unsure rows and comments')
    for i in range(3, n+3):
        v = [norm(B[s].cell(i, c).value) for c, _ in cols]
        if set(v) != {'yes'} or B[s].cell(i, com).value: print(i-2, B[s].cell(i, 2).value, '|', B[s].cell(i, 3).value, '|', v, '|', B[s].cell(i, com).value)
print([c.value for r in B['Instructions'].iter_rows() for c in r if c.value][:20], B.properties.creator, B.properties.lastModifiedBy, B.properties.created, B.properties.modified)
