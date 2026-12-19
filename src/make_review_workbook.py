"""Human-review workbook: same 27 templates + 100 entities as make_review_sheet.py, plus the 31 suspected wrong links mixed with 31 other
pairs (shuffled, unlabelled, key saved separately). Output: docs/human_review.xlsx, docs/human_review_KEY_do_not_show_reviewer.csv"""
import csv, pathlib, random, collections
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.worksheet.datavalidation import DataValidation
R = pathlib.Path(__file__).resolve().parents[1]
L = lambda f: [l.rstrip('\n').split('\t') for l in open(R/'data'/(f+'.tsv'), encoding='utf8')][1:]
rows = list(csv.DictReader(open(R/'docs/native_review_sheet.csv', encoding='utf-8-sig')))
wrong = [tuple(l.rstrip('\n').split('\t')[:2]) for l in open(R/'data/wrong_links_en_ur.tsv', encoding='utf8') if l.strip() and l[0] != '#']
E, U = L('BMLAMA53/en'), L('BMLAMA53/ur'); link = collections.defaultdict(collections.Counter); border = set()
for a, b in zip(E, U):
    for x, y in zip(a[2].split(', '), b[2].split(', ')):
        link[y][x] += 1
        if 'shares border' in a[0]: border.add((x, y))
W = set(wrong); rnd = random.Random(5316)
ctrl = rnd.sample(sorted(border - W), 31)                  # from the same relation, so the two groups look alike
pairs = [(x, y, 'suspected_wrong') for x, y in wrong] + [(x, y, 'control') for x, y in ctrl]; rnd.shuffle(pairs)

wb = Workbook(); F = lambda **k: Font(name='Arial', size=k.pop('size', 11), **k)
th = Side(style='thin', color='BFBFBF'); BD = Border(th, th, th, th); YEL = PatternFill('solid', fgColor='FFF9C4'); HD = PatternFill('solid', fgColor='1F3864'); EXF = PatternFill('solid', fgColor='EDEDED')
def sheet(ws, heads, widths, data, inputs, rtl, yn, example):
    ws.append(heads)
    for r in [example] + data: ws.append(r)
    for j, wd in enumerate(widths, 1): ws.column_dimensions[ws.cell(1, j).column_letter].width = wd
    for i, row in enumerate(ws.iter_rows(min_row=1, max_row=ws.max_row, max_col=len(heads)), 1):
        for j, c in enumerate(row, 1):
            c.border = BD; c.font = F(bold=True, color='FFFFFF') if i == 1 else F(italic=True, color='595959') if i == 2 else F(size=13) if j in rtl else F()
            c.alignment = Alignment(wrap_text=True, vertical='center', horizontal='right' if j in rtl and i > 1 else None, readingOrder=2 if j in rtl and i > 1 else 0)
            if i == 1: c.fill = HD
            elif i == 2: c.fill = EXF
            elif j in inputs: c.fill = YEL
    dv = DataValidation(type='list', formula1='"yes,no,unsure"', allow_blank=True, showErrorMessage=True, error='Choose yes, no or unsure'); ws.add_data_validation(dv)
    for j in yn: col = ws.cell(1, j).column_letter; dv.add(f'{col}3:{col}{ws.max_row}')
    ws.freeze_panes = 'C2'; ws.page_setup.orientation = 'landscape'; ws.page_setup.fitToWidth = 1; ws.page_setup.fitToHeight = 0; ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.print_title_rows = '1:1'

ws = wb.active; ws.title = 'Instructions'; ws.column_dimensions['A'].width = 110
text = ['Human review: Urdu script conversions and entity links', '',
 'Reviewer name:', 'Can read Urdu script (yes/no):', 'Can read Devanagari (yes/no):', 'Date:', '',
 'How to fill this in',
 'Fill only the yellow cells, choosing yes, no or unsure. The grey row at the top of each sheet is an example.',
 'If you answer no, write the correct form in the Correction column. Leave a cell empty if you cannot read that script.',
 'Work alone: do not use AI or translation tools, and do not discuss answers with the other reviewer until both have finished.', '',
 '1. Prompts (27 rows). Judge whether each version reads as the same sentence as the Urdu. <mask> is the missing answer; leave it in place. "Urdu matches English" asks whether the Urdu and English sentences mean the same thing.',
 '2. Entities (100 rows). Judge each version against the URDU word, not against the English. English is only a hint and is sometimes wrong in the dataset.',
 '3. Links (62 rows). Decide whether the English and Urdu names refer to the same thing. A dictionary, atlas or encyclopedia may be used.', '',
 'What counts as correct',
 'Devanagari: correct Urdu pronunciation in Devanagari. Keep Urdu vocabulary; do not replace it with Hindi words.',
 'Roman: understandable Roman Urdu as people commonly write it. Minor spelling variants (hai / hay) are fine. A name wrongly split in two (Thai land) is no.',
 'Phonetic: an intentionally rule-based spelling that looks unusual. Mark no only if it gives the wrong sound.']
for i, t in enumerate(text, 1):
    c = ws.cell(i, 1, t); c.alignment = Alignment(wrap_text=True, vertical='top'); c.font = F(bold=True, size=15) if i == 1 else F(bold=t in ('How to fill this in', 'What counts as correct'))
    if 3 <= i <= 6: c.fill = YEL; c.border = BD
V = lambda t: [r for r in rows if r['type'] == t]; C = ('urdu', 'devanagari', 'roman_conventional', 'roman_phonetic')
ws = wb.create_sheet('1 Prompts')
sheet(ws, ['No.', 'Urdu', 'Devanagari', 'Roman', 'Phonetic', 'English', 'Devanagari correct?', 'Roman correct?', 'Phonetic sound correct?', 'Urdu matches English?', 'Correction / comment'], [8, 36, 36, 36, 36, 32, 13, 11, 13, 13, 34],
      [[i] + [r[c] for c in C] + [r['english_ref']] + [None]*5 for i, r in enumerate(V('prompt'), 1)], {7, 8, 9, 10, 11}, {2}, {7, 8, 9, 10},
      ['Example', 'لاہور <mask> میں ہے۔', 'लाहौर <mask> में है।', 'Lahor <mask> mein hai.', 'laahaur <mask> men hai.', 'Lahore is in <mask>.', 'yes', 'no', 'yes', 'yes', 'Roman: Lahore <mask> mein hai.'])
ws = wb.create_sheet('2 Entities')
sheet(ws, ['No.', 'Urdu', 'Devanagari', 'Roman', 'Phonetic', 'English hint (may be wrong)', 'Devanagari correct?', 'Roman correct?', 'Phonetic sound correct?', 'Correction / comment'], [8, 24, 24, 24, 24, 24, 13, 11, 13, 34],
      [[i] + [r[c] for c in C] + [link[r['urdu']].most_common(1)[0][0]] + [None]*4 for i, r in enumerate(V('entity'), 1)], {7, 8, 9, 10}, {2}, {7, 8, 9},
      ['Example', 'لاہور', 'लाहौर', 'La hore', 'laahaur', 'Lahore', 'yes', 'no', 'yes', 'Roman: Lahore'])
ws = wb.create_sheet('3 Links')
sheet(ws, ['No.', 'Urdu', 'English', 'Same entity?', 'What the Urdu name means, if not the same'], [8, 30, 30, 15, 44],
      [[i, y, x, None, None] for i, (x, y, _) in enumerate(pairs, 1)], {4, 5}, {2}, {4}, ['Example', 'لاہور', 'Karachi', 'no', 'Lahore'])
wb.save(R/'docs/human_review.xlsx')
with open(R/'docs/human_review_KEY_do_not_show_reviewer.csv', 'w', encoding='utf-8-sig', newline='') as f:
    w = csv.writer(f); w.writerow(['link_no', 'english', 'urdu', 'group']); w.writerows([i, *p] for i, p in enumerate(pairs, 1))
print(len(V('prompt')), len(V('entity')), len(pairs), 'controls:', ctrl)
