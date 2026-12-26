"""Signed publications. Pointer commits follow validation of immutable data, on the same mount."""
from common13 import *
import torch,numpy as np
def tensor_hash(t):
    t=t.detach().contiguous().cpu()
    return hashlib.sha256(t.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()
def hashstate(o):
    h=hashlib.sha256()
    def add(z):h.update(str(z).encode());h.update(b'\0')
    def visit(x):
        add(type(x).__name__)
        if torch.is_tensor(x):
            add(x.dtype);add(tuple(x.shape));add(tensor_hash(x))
        elif isinstance(x,np.ndarray):add(x.dtype);add(x.shape);h.update(x.tobytes())
        elif isinstance(x,dict):
            for k in sorted(x,key=str):add(k);visit(x[k])
        elif isinstance(x,(list,tuple)):
            add(len(x))
            for v in x:visit(v)
        else:add(x)
    visit(o);return h.hexdigest()
def loadpt(path):
    return torch.load(path,map_location='cpu',weights_only=False,mmap=True)
def publish(path,data,*,verify=True):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name('.'+path.name+f'.{os.getpid()}.{time.time_ns()}')
    with temp.open('xb') as f:
        torch.save(data,f);f.flush();os.fsync(f.fileno())
    rec=dict(sha256=sha(temp),nbytes=temp.stat().st_size)
    if verify:
        rec['state']=hashstate(data)
        require(hashstate(loadpt(temp))==rec['state'],'temporary checkpoint failed readback')
    if path.with_suffix('.ok').exists():
        old=checked(path)
        require(hashstate(old)==hashstate(data),'refusing changed signed data '+str(path))
        temp.unlink();return read(path.with_suffix('.ok'))
    os.replace(temp,path);flushdir(path.parent)
    write(path.with_suffix('.ok'),rec,True)
    return rec
def checked(path,deep=False):
    meta=read(path.with_suffix('.ok'))
    require(path.stat().st_size==meta['nbytes'] and sha(path)==meta['sha256'],'damaged file '+str(path))
    obj=loadpt(path)
    if deep:require(hashstate(obj)==meta['state'],'readback hash '+str(path))
    return obj
def configure():
    torch.set_num_threads(1)
    torch.manual_seed(42);np.random.seed(42)
    import random
    random.seed(42)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)
    dev=int(os.getenv('LOCAL_RANK',0))
    torch.cuda.set_device(dev)
    if os.getenv('R13B_LIMIT'):
        torch.cuda.set_per_process_memory_fraction(min(.97,int(os.environ['R13B_LIMIT'])*2**20/torch.cuda.get_device_properties(dev).total_memory),dev)
    return torch.device('cuda',dev)
def gpu_meta():
    i=torch.cuda.current_device()
    return dict(pid=os.getpid(),uuid='GPU-'+str(torch.cuda.get_device_properties(i).uuid),alloc_mib=torch.cuda.max_memory_allocated(i)>>20,reserved_mib=torch.cuda.max_memory_reserved(i)>>20)
