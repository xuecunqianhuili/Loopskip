"""Acquire only the six archives selected by upstream download_tabletop_assets.py."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib, json, os, subprocess, zipfile, fcntl, time, threading, urllib.parse

OUT = Path(__file__).resolve().parents[1]
CACHE = OUT/'cache/gr1/assets'
ROOT = OUT/'vendor/gr1/robocasa-gr1-tabletop-tasks/robocasa/models/assets'
hf = 'https://huggingface.co/datasets/nvidia/PhysicalAI-DigitalCousin-Assets/resolve/1b018839a6da865dffecd3185fe054211bc71270/'
box = 'https://utexas.box.com/shared/static/'
# Box SHA256 values are measured pins from the first complete CRC-checked transfer.
ARCHIVES = [
    ('sketchfab', hf+'sketchfab.zip', 56844370, '12af71e68a5c748f8531ce20c9db0ae9ed71ab1d46265388e05155a5b5352b5d'),
    ('lightwheel', hf+'lightwheel.zip', 213480699, '8e42a0c835a205d7a0e7c33b5c33ab160b220fa9343b50c16526b7c712a2b6e2'),
    ('fixtures', box+'pobhbsjyacahg2mx8x4rm5fkz3wlmyzp.zip', 472441720, '27905b494e7bf12826a8d67c167c73d95eade467841f5d2ddbdd87efc15b4c5a'),
    ('textures', box+'otdsyfjontk17jdp24bkhy2hgalofbh4.zip', 538397915, 'd36bf23cec4ce33c83eb59dfd34faeb13d8f45f9844866a654569659fc9be23d'),
    ('generative_textures', box+'gf9nkadvfrowkb9lmkcx58jwt4d6c1g3.zip', 593204309, 'a90d8ce74511120b19c859b326e3263e86be0a32eab10d6877e8a002d1b98c3d'),
    ('objaverse', box+'ejt1kc2v5vhae1rl4k5697i4xvpbjcox.zip', 2115607481, '519f989588c7e67f818ee823e1abeb7e08a34d9ec4977395a712dc8ce80c284c'),
]
CHUNK = 8*2**20

def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(2**20), b''):
            digest.update(chunk)
    return digest.hexdigest()

links = {}
locks = {r[1]: threading.Lock() for r in ARCHIVES}
def request_url(url):
    if not url.startswith(box):
        return url
    with locks[url]:
        if links.get(url,(0,))[0] < time.monotonic():
            response = subprocess.run(['curl','-fsSL','--noproxy','public.boxcloud.com','--max-time','30','--retry','2',
                        '-r','0-0',url,'-o',os.devnull,'-w','%{url_effective}'],capture_output=True)
            final = response.stdout.decode().strip()
            if response.returncode or urllib.parse.urlsplit(final).hostname != 'public.boxcloud.com':
                return url
            links[url] = time.monotonic()+210, final
        return links[url][1]

def fetch(spec):
    (name,url,size,sha),i = spec
    start, stop = i, min(i+CHUNK, size)
    path = CACHE/f'{name}.{i}.part'
    if path.exists() and path.stat().st_size == stop-start: return
    for attempt in range(12):
        offset = path.stat().st_size if path.exists() else 0
        if offset == stop-start: break
        if offset > stop-start: raise RuntimeError(f'{path}: wrong length')
        sub = path.with_suffix('.tmp')
        result = subprocess.run(['curl','-fsSL','--noproxy','public.boxcloud.com','--connect-timeout','15','--max-time','125','--speed-time','28','--speed-limit','49152',
                                 '-r',f'{start+offset}-{stop-1}',request_url(url),'-o',str(sub),'-w','%{http_code}'],capture_output=True)
        if result.stdout==b'206' and sub.exists() and sub.stat().st_size<=stop-start-offset:
            with path.open('ab') as fp: fp.write(sub.read_bytes())
            sub.unlink()
        if path.exists() and path.stat().st_size==stop-start: break
        print(name, i, 'retry', attempt, result.returncode, result.stdout, result.stderr[:100], flush=True)
        if result.stdout in {b'401',b'403',b'404'}:
            links.pop(url,None)
        time.sleep(min(2**attempt,12))
    else: raise RuntimeError(f'Failed to fetch {name} bytes {start}-{stop-1}')
    print(name, i, 'done', flush=True)

def deploy(spec):
    name,url,size,sha = spec
    archive = CACHE/f'{name}.zip'
    if not archive.exists():
        staging = archive.with_suffix('.building')
        with staging.open('wb') as fp:
            for i in range(0,size,CHUNK): fp.write((CACHE/f'{name}.{i}.part').read_bytes())
        staging.replace(archive)
    actual = sha256(archive)
    receipt = CACHE/f'{name}.json'
    if receipt.exists() and json.loads(receipt.read_text())['sha256']!=actual:
        raise ValueError(f'{archive} changed')
    if archive.stat().st_size!=size or (sha and sha!=actual):
        raise ValueError(f'{archive} integrity error')
    dest = ROOT/'objects' if name in {'objaverse','lightwheel','sketchfab'} else ROOT
    with zipfile.ZipFile(archive) as z:
        manifest = dict(url=url, bytes=size, sha256=actual, entries=len(z.infolist()))
        for member in z.infolist():
            if member.is_dir() or member.filename.startswith('__MACOSX/'): continue
            target = (dest/member.filename).resolve()
            if not target.is_relative_to(dest.resolve()): raise ValueError(member.filename)
            data = z.read(member)
            if target.exists():
                if target.read_bytes()!=data: raise ValueError(f'asset collision: {target}')
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(target.suffix+'.extracting')
            tmp.write_bytes(data)
            tmp.replace(target)
    if not (dest/name).is_dir(): raise ValueError(f'Unexpected archive format for {name}')
    tmp = receipt.with_suffix('.new')
    tmp.write_text(json.dumps(manifest, indent=2))
    tmp.replace(receipt)
    print(name, manifest, flush=True)

def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    lock = (CACHE/'assets.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    tasks = [s for s in ARCHIVES if not (CACHE/f'{s[0]}.zip').exists()]
    with ThreadPoolExecutor(max_workers=int(os.getenv('GR1_DOWNLOAD_THREADS', '32'))) as pool:
        futures = [pool.submit(fetch,(s,i)) for i in range(0,max(x[2] for x in ARCHIVES),CHUNK) for s in tasks if i<s[2]]
        failed = []
        for f in as_completed(futures):
            if f.exception() is not None: failed.append(str(f.exception()))
        if failed: raise RuntimeError(failed)
    for s in ARCHIVES: deploy(s)
if __name__=='__main__': main()
