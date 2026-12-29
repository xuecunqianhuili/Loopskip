"""Real GR1 only. Replay the old commands strictly before t, then plan from this branch."""
from common24 import *
import socket,subprocess
from multiprocessing.connection import Connection
import numpy as np
import sim20 as r
import simroots20
from types import FunctionType

# Same private adapter, redirected without writing to R20 or changing its module globals.
private=FunctionType(simroots20.private.__code__,dict(vars(simroots20),ROOT=D),'private',(None,))
PHYSICAL=[0,1,2]+list(range(3,9))*4+[9,10,11]
FORK=('F','S','null','U')
ONLINE=('Adaptive','Shuffle')

@contextlib.contextmanager
def stream(dev,rows):
    check(dev in r.protocol()['approved_devices'],'renderer')
    row=rows[0]
    start=row['ordinal']
    stop=rows[-1]['ordinal']+1
    ids=[v['ordinal'] for v in rows]
    sparse=ids!=list(range(start,stop))
    check(ids==sorted(set(ids)) and (not sparse or row['split'] in ('train','dev')) and
          all(v['task']==row['task'] and v['seed']==row['seed'] for v in rows),'reset order')
    with tempfile.TemporaryDirectory(dir=D/'tmp',prefix='gr1-') as temp:
        env=private(temp,dev)
        env.update(SIM_SPARSE=str(int(sparse)),SIM_ARCHIVE='0',SIM_CELL=str(row['cell']),SIM_SEED=str(row['seed']))
        scratch=Path(temp)
        put(scratch/'expected.json',{v['ordinal']:v for v in rows})
        x,y=socket.socketpair()
        args=['bash','-c',r.SCRIPT,'r24sim',str(D/'src/bridge24.py'),str(scratch/'src/bridge.py'),
              str(y.fileno()),'gr1',row['task'],'tabletop',str(stop),str(start),'full']
        proc=subprocess.Popen(args,env=env,cwd=temp,pass_fds=[y.fileno()])
        y.close()
        link=Connection(x.detach())
        try:yield link,scratch
        finally:
            link.close()
            try:rc=proc.wait(timeout=65)
            except subprocess.TimeoutExpired:
                proc.terminate()
                rc=proc.wait(timeout=30)
            if not sys.exc_info()[0]:check(rc==0,('simulator exit',rc))

def probe(dev):
    from worker import describe
    row=r.roots(0,'engineering')[0]
    ref=signed(r.out(row,'mother'))
    with stream(dev,[row]) as (link,_):
        tag,n,cmd,obs,text,info=r.recv(link)
        check(tag=='plan' and not cmd and n==row['ordinal'],'probe')
        w=info.pop('witness')
        scene=r.scene(row,obs,text,info)
        check(sig(scene)==ref['scene_digest'] and w==ref['plans'][0]['witness'] and
              describe('gr1',obs)==ref['plans'][0]['raw_sha256'],'GR1 render/observation')
        link.send(None)
        check(r.recv(link)==('done',),'drain')
    return obs,text,scene

def tracefile(h):return D/"results/traces"/(h+".json")
