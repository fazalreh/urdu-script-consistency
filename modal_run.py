"""Final GPU run on Modal (one H100). From this folder:
    pip install modal
    modal setup
    modal run modal_run.py
Results appear in results/modal/. Re-running skips files that are already there. Nothing is trained."""
import io, pathlib, modal
HERE = pathlib.Path(__file__).resolve().parent
MODELS = {'b560m': 'bigscience/bloom-560m', 'b3b': 'bigscience/bloom-3b', 'b7b': 'bigscience/bloom-7b1',
          'xglm': 'facebook/xglm-7.5B', 'qwen': 'Qwen/Qwen2.5-7B'}
FILES = {'en': 'BMLAMA53/en', 'ur': 'BMLAMA53/ur', 'hi': 'BMLAMA53/hi', 'ur_deva': 'transliterated/ur_deva', 'ur_roman': 'v2/ur_roman',
         'ur_roman_p': 'v2/ur_roman_p', 'en_para': 'v2/en_para', 'ur_para': 'v2/ur_para', 'ur_roman_para': 'v2/ur_roman_para',
         '17en': 'BMLAMA17/en', '17fr': 'BMLAMA17/fr'}
app = modal.App('script-consistency')
cache = modal.Volume.from_name('script-hf-cache', create_if_missing=True)
image = (modal.Image.debian_slim(python_version='3.11')
         .pip_install('torch==2.6.0', 'transformers==4.49.0', 'numpy<2.3', 'sentencepiece', 'protobuf', 'accelerate')
         .env({'HF_HOME': '/cache'})
         .add_local_dir(str(HERE/'data'), '/root/data')
         .add_local_dir(str(HERE/'src'), '/root/src', ignore=['__pycache__']))

@app.function(image=image, gpu='H100', volumes={'/cache': cache}, timeout=3600)
def run(tag, todo):
    import sys, time, numpy as np
    sys.path.insert(0, '/root/src'); import score_hf as S
    t = time.time(); m = S.get(MODELS[tag]); cache.commit(); print(tag, 'loaded', round(time.time()-t), 's', flush=True)
    for c in todo:
        t = time.time(); r = S.score(*m, f'/root/data/{FILES[c]}.tsv'); b = io.BytesIO()
        np.savez_compressed(b, res=r, dtype='float32', model=MODELS[tag]); print(tag, c, len(r), round(time.time()-t), 's', flush=True)
        yield c, b.getvalue()

@app.local_entrypoint()
def main():
    import numpy as np
    out = HERE/'results'/'modal'; out.mkdir(exist_ok=True)
    for tag in MODELS:
        todo = [c for c in FILES if not (out/f'{tag}_{c}.npz').exists() and (tag[0] == 'b' or not c.startswith('17'))]
        if not todo: continue
        for c, b in run.remote_gen(tag, todo):
            if (tag, c) == ('b560m', 'ur'):           # must agree with the Kaggle scores before paying for larger models
                new = np.load(io.BytesIO(b))['res']; old = np.load(HERE/'results'/'full560m_ur.npz')['res']
                d = np.abs(new[:, 6]-old[:, 6]).max(); print('check against Kaggle: max mean-NLL difference', d)
                assert (new[:, 3] == old[:, 3]).all() and d < 0.005, 'scorer disagrees with the earlier run; stop and report this'
            (out/f'{tag}_{c}.npz').write_bytes(b); print('saved', tag, c)
    print('DONE', len(list(out.glob('*.npz'))), 'files')
