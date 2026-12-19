"""Tokenizer statistics for the corrected data (CPU only, no GPU). Run after modal_run.py has finished:  python -m modal run modal_tokens.py
Writes results/token_stats_{bloom,xglm,qwen}.json"""
import pathlib, modal
HERE = pathlib.Path(__file__).resolve().parent
TOK = {'bloom': 'bigscience/bloom-560m', 'xglm': 'facebook/xglm-7.5B', 'qwen': 'Qwen/Qwen2.5-7B'}
app = modal.App('script-token-stats')
image = (modal.Image.debian_slim(python_version='3.11').pip_install('tokenizers==0.21.4', 'huggingface-hub==0.36.2')
         .add_local_dir(str(HERE/'data'), '/root/data').add_local_file(str(HERE/'src'/'token_stats.py'), '/root/src/token_stats.py'))

@app.function(image=image, cpu=2, timeout=900)
def stats(tag):
    import subprocess, sys, os
    from huggingface_hub import hf_hub_download
    os.makedirs('/root/results', exist_ok=True)
    subprocess.run([sys.executable, '/root/src/token_stats.py', tag, hf_hub_download(TOK[tag], 'tokenizer.json')], check=True)
    return tag, open(f'/root/results/token_stats_{tag}.json').read()

@app.local_entrypoint()
def main():
    for tag, s in stats.map(list(TOK)):
        (HERE/'results'/f'token_stats_{tag}.json').write_text(s); print('saved', tag, s)
