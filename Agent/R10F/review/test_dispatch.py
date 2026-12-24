"""Exercise actual dispatcher against isolated event mocks. Never emits genuine wave files."""
import tempfile,contextlib,io
from pathlib import Path
from types import SimpleNamespace
import dynpool as ds
from common import OUT,C,read,save,digest
plan=read(OUT/'plans/waves.json')
class Clock:
    stamp=100.
    def monotonic(self):return self.stamp
    def sleep(self,seconds):self.stamp+=2
clock=Clock()
ds.time=clock
def devices():
    capacities=[22000,19000,12200,14100,12300,21500,13000,0]
    if clock.stamp<151:capacities[4]=3312
    if 120<clock.stamp<170:capacities[3]=1500
    return [dict(gpu=g,free_MiB=v) for g,v in enumerate(capacities)]
def run(directory):
    name='F5_42';stage='formal'
    ds.LOG=directory;ds.C=directory
    ds.dy.RESULTS=directory
    ds.dy.wave_path=lambda c,s,w:directory/f'mock-{w:03d}'
    ds.resources=devices
    ds.good=lambda g:True
    ds.previous=lambda c,s,ids,pl,meta:{}
    ds.ef.span=lambda *args:0
    ds.log=lambda *args:None
    ds.stamp=lambda c,s:(directory,dict(processes={},planned={},transfer_sha256={}))
    for i in range(8):save(directory/f'transfer_gpu{i}.json',{})
    save(directory/name/'spec.json',{})
    for mode in ['repeat','restart']:save(directory/f'{mode}_{name}.json',dict(status='PASS'))
    done=[];faulted=[]
    class Client:
        def __init__(self,k,g):
            self.k=k;self.g=g;self.end=None;self.event=('ready',g)
        def send(self,w):
            if w==-1:self.end=0;return
            if self.g==2 and not faulted:
                faulted.append(w);self.end=75
                (directory/f'gpu{self.k}.log').write_text('fake pipe failure')
                return
            assert w not in done
            self.event=('completed',w)
        def recv(self):
            a,w=self.event
            if a=='completed':
                assert w not in done;save(ds.dy.wave_path(name,stage,w),[w]);done.append(w)
            return self.event
        def poll(self,*args):
            if not args:return self.end
            return True
        @property
        def returncode(self):return self.end
        def close(self):pass
        def wait(self,*args):pass
    def spawn(g,k,j,*args):
        j['processes'][k]=dict(gpu=g);j['planned'][k]=[]
        x=Client(k,g)
        return x,x
    ds.spawn=spawn
    def progress(*args):
        save(directory/'eval_live.json',dict(episodes_per_hour=123.4))
        return len(done)
    ds.ef.progress=progress
    with contextlib.redirect_stdout(io.StringIO()):
        ds.assign(name,stage,range(500),plan,4)
    z=read(directory/'execution.json')
    assert sorted(done)==list(range(500)) and len(faulted)==1 and len(z['assignments'])==501
    assert z['status']=='COMPLETE' and z['drains'] and z['added'] and z['infrastructure_failure']
    assert any(q['gpu']==4 for q in z['added']) and z['uncommitted']==[]
    return dict(status='PASS',mock=True,events=len(z['assignments']),committed=len(done),replayed=faulted,drains=z['drains'],late=len(z['added']),code=digest(OUT/'src/dynpool.py'))
with tempfile.TemporaryDirectory(dir=OUT/'runtime') as d:evidence=run(Path(d))
print(evidence);save(C/'dynamic_dispatch_mock.json',evidence)
