"""Verify and extract pinned simulator-only assets under OUT. Never mutate shared paths."""
from pathlib import Path
import hashlib, zipfile, os, tempfile
OUT=Path(__file__).resolve().parents[1]
ROOT=Path('/home/shared/RoboSIM/RoboTwin/simulator/assets')
DEST=OUT/'vendor/twin/assets-3dc3b798668feb99ac61cc9086d84cbcc3d79186'

def hashfile(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):
            h.update(b)
    return h.hexdigest()

def apply(name,digest):
    source=ROOT/(name+'.zip')
    assert source.is_file()
    assert hashfile(source)==digest, f'bad SHA256: {source}'
    target=DEST/name
    manifest=DEST/(name+'.sha256')
    if target.exists():
        if not manifest.exists():
            raise RuntimeError('missing asset manifest: '+name)
        for line in manifest.read_text().splitlines():
            want,rel=line.split('  ',1)
            if hashfile(DEST/rel)!=want:
                raise RuntimeError('altered extracted file: '+rel)
        print('verified',name,flush=True)
        return
    with tempfile.TemporaryDirectory(dir=DEST,prefix='extract-') as work, zipfile.ZipFile(source) as z:
        hashes=[]
        for info in z.infolist():
            if info.is_dir() or not info.filename.startswith(name+'/'):
                continue
            if '..' in Path(info.filename).parts:
                raise ValueError(info.filename)
            path=Path(z.extract(info,work))
            hashes.append(f'{hashfile(path)}  {info.filename}\n')
        if not hashes:
            raise RuntimeError('empty archive: '+name)
        (Path(work)/manifest.name).write_text(''.join(hashes))
        os.replace(Path(work)/manifest.name,manifest)
        os.rename(Path(work)/name,target)
        print('verified + extracted',name,len(hashes),flush=True)
if __name__=='__main__':
    DEST.mkdir(exist_ok=True,parents=True)
    for line in (OUT/'review/twin_assets.sha256').read_text().splitlines():
        digest,source=line.split()
        apply(Path(source).stem,digest)
