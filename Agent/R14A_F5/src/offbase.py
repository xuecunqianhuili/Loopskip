"""File formats for train-only F5 inference. All writes confined to this experiment."""
import os, time, hashlib, datetime, json, io, fcntl, uuid, itertools
from contextlib import contextmanager
from pathlib import Path
import numpy as np
if not __debug__: raise RuntimeError('assertions required')
OUT=Path(__file__).resolve().parents[1]
ROOT=OUT.parents[1]
BASE=OUT.parent/'R12A'
PLAN=BASE/'plans'
IMGS=BASE/'cache/views'
RAW=ROOT/'data/libero/lerobot_v30'
FWEIGHT=OUT.parent/'R10F/weights/F5_ep5_merged.pt'
F5SHA='4ac36efa7eeaf9484de37222da48a8df58b44e43911896ab2f6c84eb78feb696'
IDX='8fbeee705c4834382db4b3b47157a507013d63289d971abb470ef71f9d751e3d'
VIEW='d9a81076f8a80408712d35999ddc100fc74238d1a1c82e4d4db87e4d1ed1dab0'
SUITES=['libero_spatial','libero_object','libero_goal','libero_10']
J='123456'
MASKS=[''.join(x) for x in itertools.combinations(J,3)]
def comp(u):return ''.join(b for b in J if b not in u)
def now():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds')
def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(4<<20),b''):h.update(chunk)
    return h.hexdigest()
def sha(x):return hashlib.sha256(x).hexdigest()
def sig(key):return sha(json.dumps(key,separators=(',',':'),ensure_ascii=False,sort_keys=True,allow_nan=False).encode())
def read(path):return json.loads(Path(path).read_bytes())
def arrays(path):
    with np.load(path,allow_pickle=False) as z:return dict(z)
def local(path):
    p=(OUT/path).resolve();assert p.is_relative_to(OUT)
    p.parent.mkdir(parents=True,exist_ok=True)
    return p
def put(path,b,replace=False):
    p=local(path)
    tmp=p.parent/f'.{p.name}.{uuid.uuid4().hex}.tmp'
    with tmp.open('xb') as f:
        f.write(b);f.flush();os.fsync(f.fileno())
    assert tmp.read_bytes()==b
    if replace:os.replace(tmp,p)
    else:
        tmp.chmod(0o400)
        try:os.link(tmp,p)
        except FileExistsError:assert p.read_bytes()==b,f'Incompatible existing signature {p}'
        tmp.unlink()
    d=os.open(p.parent,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(d)
    finally:os.close(d)
    return sha(b)
def save(path,obj,replace=False):
    return put(path,(json.dumps(obj,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+'\n').encode(),replace)
def pack(path,**data):
    assert not any(np.asarray(x).dtype.hasobject for x in data.values())
    b=io.BytesIO();np.savez(b,**data)
    return put(path,b.getvalue())
def seal(path,obj):
    sha256=save(path,obj)
    put(Path(path).with_suffix('.sha256'),f'{sha256}  {path}\n'.encode())
    return sha256
def sealed(path):
    assert digest(path)==Path(path).with_suffix('.sha256').read_text().split()[0]
    return read(path)
@contextmanager
def mutex(path,wait=False):
    with local(path).open('a+') as f:
        fcntl.flock(f,fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        f.seek(0);f.truncate();f.write(str(os.getpid()));f.flush()
        yield
def event(kind,**data):
    with local('logs/offline.jsonl').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        print(json.dumps(dict(beijing=now(),pid=os.getpid(),kind=kind,**data),ensure_ascii=False,allow_nan=False),file=f,flush=True)
def families(n):return ('X30','R30') if n==2 else ('X138','R138')
def routes(n):
    base=['F36','E30','L30','K11','B30'] if n==2 else ['F150']
    return base+[f'{family}_{mask}' for mask in MASKS for family in families(n)]
