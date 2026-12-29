"""One shared UUID inode. Account for peaks of all current actors before adding another."""
from base19 import *
from pressure19 import required,cooled
from sharing19 import _holders,LOCKS
import sharing19
def role(j):
    return j['stage'] if j['stage']!='timing' else None

def budget(j,dev):
    # Published admission amounts include a guard for an otherwise empty card.
    # The shared job group retains the largest guard once rather than per worker.
    return required(j,dev)-3000

def live_budget(r,dev):
    """Only retire a simulator reservation after its last commit and subprocess exit."""
    j=r['job'];items=j.get('items',())
    peak=r.get('peak_mib',0)
    initial=max(budget(j,dev),peak)
    if (j['stage']!='score' or not j.get('remote') or len(items)<2 or
            not r.get('worker_pid') or not peak or initial-peak<=1024):return initial
    try:
        # Immutable ranges in engine19 cannot spawn a replacement after completion.
        old=time.time()-20
        ended=[]
        for a in items:
            f=A/'results'/j['domain']/a['case']/'rows'/f"{a['cell']:03}-{a['stop']-1:03}.json"
            if f.is_file() and r['started']<=f.stat().st_mtime<=old:ended.append(a)
        left=len(items)-len(ended)
        if not ended or not left:return initial
        threads=Path('/proc',str(r['worker_pid']),'task')
        children={c for p in threads.glob('*/children') for c in p.read_text().split()}
        if len(children)!=left:return initial
        # Always retain the whole observed peak plus scratch (up to the existing
        # reservation), and the full startup allowance for all surviving streams.
        return min(initial,max(peak+1024,budget(dict(j,items=items[:left]),dev)))
    except (OSError,ValueError,TypeError,KeyError):return initial

def joinable(dev,j,holding=False):
    if not role(j) or dev.get('reserved') not in (None,'R19B') or not cooled(dev) or dev.get('mode')!='Default':return False
    if j['domain']=='robocasa_gr1' and dev['id']==2:return False
    if any(x['owner'] not in ('R19A','R19B','external') for x in dev['jobs']):return False
    uid=dev['uuid'];lock=LOCKS/(uid+'.lock')
    if not lock.is_file():return False
    try:
        owners=_holders(lock,Path('/proc/locks').read_text().splitlines())
        if holding:owners.remove((os.getpid(),'READ'))
        if not owners or any(q!='READ' for p,q in owners):return False
        peers={p for p,q in owners}
        if any(Path(q.split(maxsplit=1)[1].strip())!=lock or int(q.split()[0]) not in peers|{os.getpid()} for q in dev['locks']):return False
        records={r['pid']:r for r in (read(p) for p in SHARED_RUN.glob('*.json')) if r['device']['uuid']==uid}
        if set(records)!=peers or not all(role(r['job']) for r in records.values()):return False
        if any(Path('/proc',str(peer),'stat').read_text().rsplit(')',1)[1].split()[19]!=records[peer]['birth'] for peer in peers):return False
        mem={p:0 for p in peers}
        for x in dev['jobs']:
            if x['owner']!='R19A':continue
            pid=x['pid']
            for _ in range(32):
                if pid in peers:break
                pid=int(Path('/proc',str(pid),'stat').read_text().rsplit(')',1)[1].split()[1])
            if pid not in peers:return False
            mem[pid]+=int(x['memory'].split()[0])
        extra=sum(max(0,live_budget(r,dev)-mem[p]) for p,r in records.items())
        if hasattr(sharing19,'peer_headroom'):extra+=sharing19.peer_headroom(dev)
        elif dev['reserved'] or any(x['owner']=='R19B' for x in dev['jobs']):return False
        return dev['free_mib']>=required(j,dev)+extra
    except (OSError,KeyError,ValueError,StopIteration,IndexError):return False
