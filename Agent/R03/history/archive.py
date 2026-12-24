"""Read metadata and numeric arrays in specific, local 05 ZIP archives with no torch imports."""
from collections import OrderedDict, namedtuple
from hashlib import sha256
from pathlib import Path
import io
import json
import pickle
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FIVE = ROOT / 'experiments/2026-12-15/05-ten-hour'
EMA = FIVE / 'checkpoints/ema_4340.pt'
RESUME = FIVE / 'checkpoints/resume_4340.pt'
ROUTER = FIVE / 'outputs/router/joint.pt'
REF = ROOT / 'checkpoints/LoopedWAM/libero/LoopedWAM-E/policy.pt'
DATA = ROOT / 'data/prepared/libero'
LOOP = ROOT / 'third_git/LoopedWAM/src/loopedwam'
SUITES = ('libero_spatial','libero_object','libero_goal','libero_10')
SHORT = dict(zip(SUITES+('all',), ('Spatial','Object','Goal','Long','全部')))
DEPTH = [4,6,9,12,18,24,30]
Tensor = namedtuple('Tensor', ['storage','offset','size','stride'])


def filehash(p):
    h=sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(8<<20), b''):
            h.update(chunk)
    return h.hexdigest()


def read_json(p):
    return json.loads(p.read_text())


def rel(p):
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


class Unpickler(pickle.Unpickler):
    def find_class(self,module,name):
        allowed = {
            ('collections','OrderedDict'):OrderedDict,
            ('torch','FloatStorage'):'<f4',
            ('torch','LongStorage'):'<i8',
            ('torch._utils','_rebuild_tensor_v2'):lambda s,o,sz,st,*a:Tensor(s,o,sz,st),
        }
        if (module,name) not in allowed:
            raise ValueError((module,name))
        return allowed[module,name]

    def persistent_load(self, obj):
        kind, dtype, key, device, count = obj
        assert kind=='storage' and dtype in ('<f4','<i8') and key.isdecimal()
        return dtype,key,device,count


class Archive:
    def __init__(self, p):
        self.zip=zipfile.ZipFile(p)
        name,=(k for k in self.zip.namelist() if k.endswith('/data.pkl'))
        self.prefix=name.removesuffix('data.pkl')
        self.meta=Unpickler(io.BytesIO(self.zip.read(name))).load()

    def arr(self,t):
        t=self.meta[t] if isinstance(t,str) else t
        dtype,key,device,count=t.storage
        a=np.frombuffer(self.zip.read(self.prefix+'data/'+key), dtype=dtype)
        assert len(a)==count and t.offset==0
        a=a.reshape(t.size)
        if a.size>1:
            assert tuple(d // a.itemsize for d in a.strides)==t.stride
        return a

    def __enter__(self):
        return self

    def __exit__(self,*_):
        self.zip.close()
