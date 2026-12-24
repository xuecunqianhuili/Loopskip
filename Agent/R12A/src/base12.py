"""Paths, signatures and durable local writes."""
import datetime as dt, fcntl, hashlib, io, json, os, time, uuid
from contextlib import contextmanager
from pathlib import Path
OUT=Path(__file__).resolve().parents[1]
ROOT=OUT.parents[1]
RAW=ROOT/'data/libero/lerobot_v30'
DATA=ROOT/'data/prepared/libero'
R11=ROOT/'Agent/R11'
R08=ROOT/'Agent/R08'
C3=ROOT/'Agent/R09/weights/C_ep3_merged.pt'
C3_SHA='97b565b38afac3a67136cd635339ec099e2e3945b3ed4ecd577d933e28d0875d'
STATS=ROOT/'checkpoints/LoopedWAM/libero/LoopedWAM-E/dataset_stats.json'
STAT_SHA='d5ad351eb3272f416d34082e8af5483ba1118ceca355a37d9f268fdb269fb3e4'
WAN=ROOT/'checkpoints/Wan2.1-T2V-1.3B'
VAE=WAN/'Wan2.1_VAE.pth'
SUITES=('libero_spatial','libero_object','libero_goal','libero_10')
VIEWS=('observation.images.image','observation.images.wrist_image')
ZONE=dt.timezone(dt.timedelta(hours=8))
if not __debug__:raise RuntimeError('enable assertions')
def now(t=None):
    return dt.datetime.fromtimestamp(t if t is not None else time.time(),ZONE).isoformat(timespec='seconds')
def key(a):
    assert isinstance(a,(list,tuple))
    return json.dumps(a,ensure_ascii=False,separators=(',',':'),allow_nan=False)
def sha(x):return hashlib.sha256(x if isinstance(x,bytes) else x.encode('utf8')).hexdigest()
def sig(a):return sha(key(a))
def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()
def read(p,default=None):
    if default is not None and not Path(p).exists():return default
    return json.loads(Path(p).read_bytes())
def fsdir(d):
    fd=os.open(d,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)
def local(p):
    p=Path(p).resolve()
    assert p.is_relative_to(OUT)
    p.parent.mkdir(parents=True,exist_ok=True)
    return p
def scratch(p):
    p=local(p)
    return p.with_name('.'+p.name+'.'+str(os.getpid())+'.'+uuid.uuid4().hex+'.tmp')
def finish(tmp,p,expected=None,replace=False):
    p=local(p)
    with open(tmp,'rb') as f:os.fsync(f.fileno())
    h=digest(tmp)
    if expected:assert h==expected,(h,expected)
    if p.exists() and not replace:
        if digest(p)!=h:raise FileExistsError(f'Signature conflict {p}')
        tmp.unlink()
    else:
        os.replace(tmp,p)
        fsdir(p.parent)
    return h
def put(p,b,replace=False):
    tmp=scratch(p)
    tmp.write_bytes(b)
    return finish(tmp,p,sha(b),replace)
def save(p,obj,replace=False):
    return put(p,(json.dumps(obj,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n').encode(),replace)
def log(p,obj):
    with local(p).open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        print(json.dumps(dict(beijing=now(),**obj),ensure_ascii=False,allow_nan=False),file=f,flush=True)
def status(**kw):
    p=OUT/'STATUS.json'
    v=read(p,{})
    v.update(kw,beijing=now())
    save(p,v,True)
    log('logs/status.jsonl',{k:x for k,x in v.items() if k!='beijing'})
@contextmanager
def lock(p):
    with local(p).open('a+') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        f.seek(0);f.truncate();f.write(f'{os.getpid()}\n');f.flush()
        yield
def samples(n):return range(0,n-7,8)
def seed_for(wkey):return int(sig(['R12A-v1/main',*json.loads(wkey)])[:16],16)&((1<<63)-1)
def asset(suite):return RAW/(suite+'_no_noops_lerobot')
def video_id(suite,v,c,i):return f'{suite}-{v}-{c:03d}-{i:03d}'
def video_file(d,v,c,i):
    return d/'videos'/VIEWS[v]/f'chunk-{c:03d}/file-{i:03d}.mp4'
def raw_eps(suite):
    import pyarrow.parquet as pq
    return sorted(pq.read_table(asset(suite)/'meta/episodes',use_threads=False).to_pylist(),key=lambda r:r['episode_index'])
def framepos(suite,e,v):
    pref='videos/'+VIEWS[v]+'/'
    c,i=(e[pref+x+'_index'] for x in ('chunk','file'))
    a,b=[e[pref+x+'_timestamp']*20 for x in ('from','to')]
    assert abs(a-round(a))<1e-5 and abs(b-round(b))<1e-5 and round(b)-round(a)==e['length']
    return video_id(suite,v,c,i),video_file(asset(suite),v,c,i),round(a),round(b)
def pack(p,replace=False,**arrays):
    import numpy as np
    f=io.BytesIO()
    assert not any(np.asarray(a).dtype.hasobject for a in arrays.values())
    np.savez(f,**arrays)
    return put(p,f.getvalue(),replace)
def unpack(p):
    import numpy as np
    with np.load(p,allow_pickle=False) as z:return dict(z)
def canon_r11(obj):
    # The external R11 manifest uses sorted dictionaries.
    return sha(json.dumps(obj,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False))
def locked(p):
    assert p.with_suffix('.sha256').read_text().split()[0]==digest(p),str(p)
    return read(p)
def plan_hashes():
    v=read(OUT/'plans/index.json')
    for name,h in v['files'].items():assert digest(OUT/name)==h,name
    return v
