"""R17 learning artifacts. Serialized fits run with a per-stage lock."""
from contextlib import contextmanager
from hashlib import sha256
import csv,fcntl,io,json,os
from pathlib import Path
from uuid import uuid4
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
assert __debug__ and ROOT.name=='R17' and Path.cwd()==ROOT
BASE=ROOT.parent/'R16'
SHA16={
    '../R16/src/model16.py':'d61e752580790e25da1a92e0bee7bf30c832b880aa9c5897dc59d7f5a081f23e',
    '../R16/plans/deployment.json':'4e4a4bcc474337887289caaf933206fdee2ae5b4f5d23c70b9d658bf83a7bfd1',
    '../R16/weights/router.pt':'cc5651a998282b05a33106ab4e7798aac88555bd2ca1b9b9da22f6afce8de342',
    '../R16/weights/router.json':'b836d0d24b7a0c76085c52b06f01f49cbcc6df66dca1ac9ab056169a7384cdbb',
}
SUITES=('libero_spatial','libero_object','libero_goal','libero_10')
NROOTS=dict(train=48,dev=16)
LAMBDAS=(.01,.1,1.)
SCALE_FLOOR=1e-6
TOL=1e-12
NEAR=1e-6


def encode(obj):
    return json.dumps(obj,allow_nan=False,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()


def sha(b):return sha256(b).hexdigest()
def hashobj(obj):return sha(encode(obj))
def read(path):return json.loads(Path(path).read_bytes())
def digest(path):
    h=sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def verify(source):
    for k,v in source.items():
        assert digest(k)==v,('source signature mismatch',k)


def hashes(files):return {str(k):digest(k) for k in files}


def weights():
    verify(SHA16)
    old=read(BASE/'plans/deployment.json')
    assert old['signature']==hashobj({k:v for k,v in old.items() if k not in ('signature','router_sha256')})
    assert old['router_sha256']==SHA16['../R16/weights/router.pt']
    assert old['pair'] and old['protocol']['case']=='R16' and not old['protocol']['smoke']
    return old


@contextmanager
def locked(tag):
    with (ROOT/'run'/(tag+'.lock')).open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def sync(folder):
    d=os.open(folder,os.O_DIRECTORY|os.O_RDONLY)
    try:os.fsync(d)
    finally:os.close(d)


def hardlink(source,dest):
    p=Path(dest)
    if p.exists() and os.path.samefile(source,p):return
    tmp=p.with_name('.'+p.name+'.'+uuid4().hex)
    os.link(source,tmp)
    os.replace(tmp,p)
    sync(p.parent)


def atomic(file,data,*,immutable=True,check=None,previous=None):
    p=Path(file).resolve()
    assert p.is_relative_to(ROOT)
    p.parent.mkdir(parents=True,exist_ok=True)
    if immutable and p.exists():
        assert p.read_bytes()==data,('locked output differs, preserve and review',str(p))
        if check:check(p)
        return
    t=p.with_name('.'+p.name+'.'+uuid4().hex+'.tmp')
    with t.open('xb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    assert digest(t)==sha(data),t
    if check:check(t)
    if previous is not None and p.exists():hardlink(p,previous)
    os.replace(t,p)
    sync(p.parent)


def save(file,obj,**kw):
    def check(p):assert encode(read(p))==encode(obj)
    atomic(file,encode(obj)+b'\n',check=check,**kw)


def npbytes(d):
    with io.BytesIO() as stream:
        np.savez(stream,**d)
        return stream.getvalue()


def save_npz(file,d,**kw):
    def check(p):
        with np.load(p,allow_pickle=False) as z:
            assert set(z.files)==set(d)
            for k,a in d.items():
                x=z[k]
                assert x.dtype==np.asarray(a).dtype and np.array_equal(x,a),k
    atomic(file,npbytes(d),check=check,**kw)


def arrays(file):
    with np.load(file,allow_pickle=False) as z:return {k:z[k] for k in z.files}


def csv_bytes(rows):
    out=io.StringIO(newline='')
    w=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return out.getvalue().encode()


def rule():
    old=weights()
    return dict(task='R17',source=SHA16,source_deployment=old['signature'],
        response='proposal terminal success minus P42 terminal success, one intervention, P42 continuation',
        input='post-SiLU h of frozen R16 Gate, 64 dimensions, before final linear',
        fit='FP64 weighted ridge, train-only means and population variance, bias not penalized',
        train_roots_per_task=48,dev_roots_per_task=16,tasks=40,max_anchors=3,
        sample_mass='1/(40 * roots within task * valid anchors within root)',
        scale_floor=SCALE_FLOOR,regularization=list(LAMBDAS),near_zero_abs=NEAR,
        decision='FP32 CUDA B4 torch.nn.Linear(64,1) in original slot, accept strictly positive',
        selection='maximize root-weighted dev proposal gain, then minimize accepted mass, then largest lambda',
        gain_tie_tolerance=TOL,threshold=0.,diagnostic_only='dev 123 outcomes excluded from fitting and selection',
        schema=1)


def read_rule():
    r=read('plans/fit_rule.json')
    spec=rule()
    assert r==dict(status='PASS',spec=spec,signature=hashobj(spec))
    return r
