"""Private R24 durable writes, signed data boundaries and frozen dependencies."""
import contextlib, fcntl, hashlib, json, os, sys, tempfile, time
from pathlib import Path
from base19 import read, check, sha, sig, canon, signed
from common20 import D as OLD, E, DEV, WAN, F as FRESH, A, PATHS

D = Path(__file__).resolve().parents[1]
E_SHA = '1269f152bf669beabc6967073be0403a22666653e73611d26fdf5bfdcc0f3932'
STATS = '4c5e6d8b68c947665b0729cb7de3eaf7472f815e83428bc86ede5eeb7474c544'
check(D == Path('/home/jmguo/code/LooSkip/Agent/R24') and D == Path.cwd(), 'source R24/env.sh')
def where(p):
    path = Path(p).resolve()
    check(path.is_relative_to(D), ('R24 boundary',path))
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

from base19 import now
RUNID='R24-gr1-20261229-1424'
def protocol():
    return sha('plans/protocol.json')
def ident():
    return protocol()
def phase_check():
    check(read('plans/protocol.json')['run_id']==RUNID,'signature')
