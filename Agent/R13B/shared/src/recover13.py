"""Run once under the domain lease with no formal process. Preserve damaged files for diagnosis."""
from storage13 import *
def state_at(root,ptr):
    n=ptr['step'];p=root/f'update_{n:05}.pt'
    require(0<n<=END and p.name==ptr['file'],'invalid pointer')
    rec=read(p.with_suffix('.ok'))
    require(rec['sha256']==ptr['sha256'] and rec['state']==ptr['state'],'inconsistent pointer')
    x=checked(p,True)
    require(x['step']==n and x['next_step']==n+1 and x['cursor']==GB*n,'bad step')
    return x
def repair(root,expected):
    if not (root/'latest.json').exists():return
    bad=None
    try:
        ptr=read(root/'latest.json')
        x=state_at(root,ptr)
    except (OSError,ValueError,KeyError,RuntimeError,EOFError,TypeError) as e:
        bad=repr(e)
        ptr=read(root/'previous.json')
        x=state_at(root,ptr)
    n=ptr['step']
    require(x['contract']==expected,'refuse altered trajectory')
    q=root/'recovery'/str(time.time_ns())
    def move(item):
        if item.exists():
            q.mkdir(parents=True,exist_ok=True)
            os.rename(item,q/item.name)
            flushdir(q);flushdir(root)
    if bad:
        q.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(root/'latest.json',q/'invalid_latest.json')
        write(q/'diagnostic.json',dict(reason=bad,fallback=n,time=stamp()))
        write(root/'latest.json',ptr)
        print('rolled back to',n,'audit',q)
    for path in list(root.glob('update_*.pt'))+list(root.glob('ema_*.pt')):
        if int(path.stem.split('_')[-1])>n:
            move(path);move(path.with_suffix('.ok'))
    if n in MILESTONES:
        p=root/f'ema_{n:05}.pt'
        try:
            old=checked(p,True)
            require(old['step']==n and old['sha256']==ptr['sha256'] and hashstate(old['ema'])==hashstate(x['ema']),'damaged EMA')
        except (OSError,ValueError,KeyError,RuntimeError,EOFError):
            move(p);move(p.with_suffix('.ok'))
            publish(p,dict(step=n,ema=x['ema'],signature=sig(x['contract']),sha256=ptr['sha256']))
    print('validated trajectory',n)
if __name__=='__main__':
    with locked(R/'formal.lock',False):
        from engine13 import signature
        expected=read(C/'G4.json')['identity']
        require(expected['contract']==signature(),'altered source or data')
        repair(CK,expected)
