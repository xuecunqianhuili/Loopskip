"""Private R22 durable writes, signed data boundaries and frozen dependencies."""
import contextlib, fcntl, hashlib, json, os, sys, tempfile, time
from pathlib import Path
from base19 import read, check, sha, sig, canon, signed
from common20 import D as OLD, E, DEV, WAN, F as FRESH, A, PATHS

D = Path(__file__).resolve().parents[1]
ROUTER = '55571bc36b030386e55745cbf3ba689398249b3ac1bf208ee98ae96894817d48'
E_SHA = '1269f152bf669beabc6967073be0403a22666653e73611d26fdf5bfdcc0f3932'
STATS = '4c5e6d8b68c947665b0729cb7de3eaf7472f815e83428bc86ede5eeb7474c544'
check(D == Path('/home/jmguo/code/LooSkip/Agent/R22') and D == Path.cwd(), 'source R22/env.sh')
def where(p):
    path = Path(p).resolve()
    check(path.is_relative_to(D), ('R22 boundary',path))
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    return path

def put(p, obj, seal=False):
    target = where(p)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as f:
        try:
            if callable(obj): obj(f)
            else:
                if not isinstance(obj,(bytes,str)):
                    obj = json.dumps(obj,ensure_ascii=False,sort_keys=True,allow_nan=False,indent=1)+'\n'
                f.write(obj if isinstance(obj,bytes) else obj.encode())
            f.flush()
            os.fsync(f.fileno())
            if seal:
                try: os.link(f.name,target)
                except FileExistsError: check(sha(f.name)==sha(target),'signature conflict '+str(p))
            else: os.replace(f.name,target)
            fd = os.open(target.parent,os.O_DIRECTORY)
            try: os.fsync(fd)
            finally: os.close(fd)
        finally: Path(f.name).unlink(missing_ok=True)

def save(p, obj):
    put(p, canon(dict(data=obj,sha256=sig(obj)))+'\n', True)

def log(p, **obj):
    with where(p).open('a') as out:
        fcntl.flock(out,fcntl.LOCK_EX)
        out.write(canon(dict(ts=time.time(),**obj))+'\n')

def get(p):
    try: return read(p)
    except FileNotFoundError: return {}

@contextlib.contextmanager
def lock(name):
    with where('state/'+name+'.lock').open('a') as f:
        try: fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        yield True

def birth(pid):
    try:
        s=Path('/proc',str(pid),'stat').read_text().rsplit(')',1)[-1].split()
        if s[0] not in ('Z','X','x'):return s[19]
    except (OSError, IndexError):pass

def fingerprint(files):
    return {str(p):sha(p) for p in files}

def sources(full=False):
    old=read(OLD/'checks/seal.json')
    protocol=read(OLD/'plans/protocol.json')
    deploy=read(OLD/'plans/deployment.json')
    verify=read(OLD/'weights/router.json')
    check(sha(OLD/'weights/router.pt')==old['weight']==verify['sha256']==deploy['router_sha256']==ROUTER,'router SHA')
    check(old['status']=='PASS' and not deploy['test'] and deploy['signature']==verify['signature']
          and deploy['protocol']==protocol and deploy['threshold']==0,'final deployment')
    check(E==protocol['weight'] and E['checkpoint_sha256']==E_SHA and E['stats_sha256']==STATS,'GR1 E')
    checks={OLD/'src'/(k+'.py'):v for k,v in old['sources'].items()}
    checks.update({Path(k):v for k,v in protocol['sources'].items()})
    checks.update({OLD/p:old[k] for k,p in [('deployment','plans/deployment.json'),('protocol','plans/protocol.json'),
                   ('reload','checks/reload_ref.json'),('packed','checks/packed.json')]})
    checks[OLD/'checks/sim_pack.json']=read(OLD/'checks/packed.json')['pack_sha']
    for f,v in read(FRESH/'signatures/weights.json')['code'].items():
        if 'LoopedWAM/src/loopedwam/' in f:checks[Path(f)]=v
    for f,h in checks.items(): check(sha(f)==h,'source drift '+str(f))
    deps={E['checkpoint']:E_SHA,E['stats']:STATS}
    for line in (A/'review/wan.sha256').read_text().splitlines():
        h,f=line.split()
        deps[str(WAN/f)]=h
    for f,h in deps.items():
        if full:check(sha(f)==h,f)
    import sim20 as s
    p=s.protocol()
    check([p[k] for k in ('B','H','E','N','d','action_dim','noise_seed','max_steps')]==[1,32,12,2,.5,29,42,720],'ABI')
    check('4xMSAA RGBA32F' in p['renderer'] and 'BF16' in p['precision']['model'],'renderer')
    return dict(router=ROUTER,assets=deps,source={str(k):v for k,v in checks.items()},
        extra=fingerprint([OLD/f for f in ('weights/router.json','checks/seal.json','src/simfinger20.py',
               'src/simroots20.py','src/common20.py','checks/engineering_ref.json','plans/sim_roots.json')]+
               [FRESH/'robocasa_gr1/protocol.json',A/'src/gr1_sim.py',A/'src/worker.py']),
        renderer=p['renderer'],devices=p['approved_devices'],B=1,H=32,execute=12,N=2,d=.5,noise=42,
        budgets=[39,42,45],train=1152,dev=384,anchors_per_root=3,tasks=24,formal_default=False,
        ridge=1,training_targets=['F-A','S-A'],shuffle_seed=21042,deck_size=10000)

def protocol():
    return sha('plans/protocol.json')

def ident():
    return sha('plans/collection.json')

def freeze():
    check(sources()==read('plans/protocol.json'),'upstream signature')
    a=read('checks/audit.json')
    check(a['status']=='PASS' and a['anchors_sha256']==sha('collection/anchors.jsonl')
          and a['queue_sha256']==sha('collection/queue.jsonl'),'audit receipt')
    files=['src/'+name+'22.py' for name in ('common','audit','model','checkmodel','budget','sim','bridge','render','text','fleet','journal')]+[
        'env.sh','plans/preflight.json','plans/r21_reference.json','plans/protocol.json','checks/audit.json',
        'collection/anchors.jsonl','collection/queue.jsonl']
    put('plans/collection.json',fingerprint(files),True)
    return ident()

def phase_check():
    for f,h in read('plans/collection.json').items():check(sha(f)==h,'frozen input '+str(f))

if __name__=='__main__':
    if sys.argv[1]=='verify':
        put('plans/protocol.json',sources(True),True)
        print('PASS assets',protocol())
    elif sys.argv[1]=='freeze':print('collection',freeze())
