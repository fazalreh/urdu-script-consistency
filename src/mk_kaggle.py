"""Bundle code+data into one self-contained Kaggle notebook (GPU T4, Internet ON)."""
import base64, io, zipfile, json, pathlib
R = pathlib.Path(__file__).resolve().parents[1]
FILES = ['data/BMLAMA53/en.tsv', 'data/BMLAMA53/ur.tsv', 'data/BMLAMA53/hi.tsv', 'data/transliterated/ur_deva.tsv',
         'data/transliterated/ur_roman.tsv', 'data/transliterated/ur_roman_p.tsv', 'data/BMLAMA17/en.tsv',
         'data/BMLAMA17/fr.tsv', 'src/score.py']
b = io.BytesIO()
with zipfile.ZipFile(b, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    for f in FILES:
        z.write(R/f, f)
s = base64.b64encode(b.getvalue()).decode()
C1 = "# Cell 1: unpack code and data\nimport base64, io, zipfile, os, sys, subprocess\nB = '" + s + "'\n" \
     "W = '/kaggle/working'\nzipfile.ZipFile(io.BytesIO(base64.b64decode(B))).extractall(W + '/p')\nos.makedirs(W + '/res', exist_ok=True)\nprint(sorted(os.listdir(W + '/p/data')))"
C2 = '''# Cell 2: check the environment
import torch, transformers
assert torch.cuda.is_available(), 'Turn on GPU: Settings > Accelerator > GPU T4 x2'
print(torch.cuda.get_device_name(0), '| torch', torch.__version__, '| transformers', transformers.__version__)'''
C3 = '''# Cell 3: score everything. Safe to re-run: finished files are skipped, results.zip is refreshed after every file.
F = ['BMLAMA53/ur', 'transliterated/ur_deva', 'transliterated/ur_roman', 'transliterated/ur_roman_p',
     'BMLAMA53/en', 'BMLAMA53/hi', 'BMLAMA17/en', 'BMLAMA17/fr']
MODELS = ['bigscience/bloom-560m', 'bigscience/bloom-3b']
def zip_results():
    with zipfile.ZipFile(W + '/results.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(os.listdir(W + '/res')):
            z.write(W + '/res/' + f, 'res/' + f)
env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
failed = []
for m in MODELS:
    for f in F:
        o = W + '/res/' + m.split('/')[1] + '_' + f.replace('/', '-') + '.npz'
        if os.path.exists(o):
            print('skip (done)', m, f); continue
        r = subprocess.run([sys.executable, W + '/p/src/score.py', m, W + '/p/data/' + f + '.tsv', o], capture_output=True, text=True, env=env)
        print(m, f, 'OK' if r.returncode == 0 else 'FAILED', (r.stdout[-400:] if r.returncode == 0 else r.stdout[-400:] + r.stderr[-2500:]), flush=True)
        zip_results()
        if r.returncode:
            failed.append((m, f)); break          # same model would fail again; move on, keep what is done
print('FAILED:', failed or 'none')
print('Files:', sorted(os.listdir(W + '/res')))
print('DOWNLOAD:', W + '/results.zip', os.path.getsize(W + '/results.zip'), 'bytes')'''
mk = lambda i, c: dict(cell_type='code', id=f'c{i}', metadata={}, execution_count=None, outputs=[], source=c)
nb = dict(nbformat=4, nbformat_minor=5, metadata=dict(kernelspec=dict(name='python3', display_name='Python 3', language='python')),
          cells=[mk(i, c) for i, c in enumerate((C1, C2, C3))])
(R/'kaggle_full_run.ipynb').write_text(json.dumps(nb), encoding='utf8')
print('bundle chars', len(s))
