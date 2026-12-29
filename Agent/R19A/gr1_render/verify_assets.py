"""Read-only byte comparison against the pinned renderer archives."""
from pathlib import Path
import hashlib, json, zipfile, os

A = Path(os.environ['A'])
BASE = A / 'vendor/gr1/robocasa-gr1-tabletop-tasks/robocasa/models/assets'
CACHE = A / 'cache/gr1/assets'
runtime = (A/'checks/gr1_runtime.json').read_bytes()
if hashlib.sha256(runtime).hexdigest() != 'a99c3ac3fba3df216cac3f420095bd78c313d3919c44735db3127b6bf72b09ef':
    raise ValueError('runtime changed')
out = {}
for name, pin in json.loads(runtime)['assets'].items():
    zpath = CACHE / (name+'.zip')
    h = hashlib.sha256()
    with zpath.open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    if h.hexdigest()!=pin['sha256'] or zpath.stat().st_size!=pin['bytes']:
        raise ValueError(zpath)
    dest = BASE / 'objects' if name in ('objaverse','lightwheel','sketchfab') else BASE
    h = hashlib.sha256()
    n = size = 0
    with zipfile.ZipFile(zpath) as archive:
        if len(archive.infolist())!=pin['entries']:
            raise ValueError('zip entries')
        for item in archive.infolist():
            if item.is_dir() or item.filename.startswith('__MACOSX/'):
                continue
            target = dest / item.filename
            data = target.read_bytes()
            if data!=archive.read(item):
                raise ValueError('changed asset '+str(target))
            h.update(str(target.relative_to(BASE)).encode()+b'\0'+hashlib.sha256(data).digest())
            n += 1
            size += len(data)
    out[name]=dict(archive_sha256=pin['sha256'],extracted_files=n,extracted_bytes=size,extracted_digest=h.hexdigest())
    print(name, out[name], flush=True)
path=Path('v1/verified_assets.json')
if path.exists():
    if json.loads(path.read_bytes())!=out:
        raise ValueError('verification changed')
else:
    tmp=Path('tmp')/('assets-'+str(os.getpid()))
    tmp.write_text(json.dumps(out, sort_keys=True, indent=2)+'\n')
    os.link(tmp,path)
    tmp.unlink()
