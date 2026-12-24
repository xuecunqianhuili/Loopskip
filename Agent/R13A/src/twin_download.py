"""Precache large manylinux wheels for server Python 3.10 with PyPI SHA verification."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json, hashlib, subprocess

out=Path(__file__).resolve().parents[1]
wheels=out / 'cache/twin/wheels'
wheels.mkdir(exist_ok=True,parents=True)

def wheel(line):
    pkg, version = line.split('==')
    meta = out / f'review/twin_{pkg}.json'
    if not meta.exists() or json.loads(meta.read_text())['info']['version'] != version:
        raw=subprocess.check_output(['curl','-fsSL','--retry','3','--max-time','45',f'https://pypi.org/pypi/{pkg}/{version}/json'])
        meta.write_bytes(raw)
    urls=json.loads(meta.read_text())['urls']
    possible=[i for i in urls if ('manylinux' in i['filename'] and 'x86_64' in i['filename'] and ('cp310-' in i['filename'] or 'py3-' in i['filename'])) or 'py3-none-any.whl' in i['filename']]
    if not possible:
        return
    info=possible[0]
    f=wheels / info['filename']
    digest=info['digests']['sha256']
    if not f.exists():
        print('fetching',f.name,info['size'],flush=True)
        tmp=f.with_suffix('.part')
        subprocess.run(['curl','-fLsS','--retry','3','--connect-timeout','15','--max-time','300','-C','-','-o',str(tmp),info['url'].replace('https://files.pythonhosted.org/', 'https://mirrors.aliyun.com/pypi/')],check=True)
        if hashlib.sha256(tmp.read_bytes()).hexdigest() != digest:
            raise RuntimeError(f'bad SHA for {tmp}')
        tmp.rename(f)
    if hashlib.sha256(f.read_bytes()).hexdigest() != digest:
        raise RuntimeError(f'bad SHA for {f}')
    print('verified',f.name,digest,flush=True)
if __name__=='__main__':
    lines=(out/'src/twin_requirements.txt').read_text().splitlines()
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(wheel,[s for s in lines if '==' in s and not s.startswith(('numpy==','setuptools','wheel','toppra'))]))
