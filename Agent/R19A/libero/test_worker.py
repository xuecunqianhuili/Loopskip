"""Synthetic CPU checks. No simulator, model, real wave files or CUDA device."""
from contextlib import redirect_stdout
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from unittest.mock import patch
import io
import worker as w
import torch


class DummyPolicy:
    def __init__(self):
        self.received=[]

    def plan(self,case,args):
        assert case=='P42'
        self.received.append([bool(x.count_nonzero()) for x in args[0]])
        assert w.sha(args[-1][0].numpy().tobytes())==w.NOISE_SHA
        return args[-1]


class Slot:
    process=SimpleNamespace(pid=-1)

    def __init__(self,first,idx):
        self.first=first
        self.state={'test':idx}
        self.idx=idx

    def reset_async(self,entry):
        assert entry['slot']==self.idx
        self.step=0

    def reset_result(self):
        return self.state,self.first

    def step_async(self,cmd):
        self.step+=1
        assert cmd.shape==(7,)

    def step_result(self):
        if self.idx==1 and self.step==4 and fault[0]:
            raise ConnectionResetError('synthetic loss')
        return self.first if self.step%10==0 else None,self.step==[1,11,21,401][self.idx]


fault=[True]
if __name__=='__main__':
    assert not torch.cuda.is_initialized()
    w.configure()
    slots=[Slot(x,i) for i,x in enumerate(w.reuse_inputs())]
    plan=[dict(suite='spatial',task_id=i,init_state=0,wave=0,slot=i,
              stabilized_state_hash=w.bit_hash(s.state),first_frame_hash=w.bit_hash(s.first),
              task_name='test',instruction=s.first['task_description']) for i,s in enumerate(slots)]
    sig={'id':'P42','protocol':'dummy','trace_hash':'dummy'}
    dev=dict(uuid='SYNTHETIC')
    with TemporaryDirectory(dir=w.D/'checks') as tmp,patch.object(w,'D',w.Path(tmp)):
        try:
            w.run_one('P42',plan,sig,0,DummyPolicy(),dev,slots)
            raise AssertionError('fault expected')
        except ConnectionResetError:
            pass
        assert not w.target('P42',0).exists()
        seen=w.partial('P42',0,0).read_bytes()
        fault[0]=False
        pol=DummyPolicy()
        with redirect_stdout(io.StringIO()):
            w.run_one('P42',plan,sig,0,pol,dev,slots)
        assert seen==w.partial('P42',0,0).read_bytes()
        assert pol.received==[[True]*4,[False,True,True,True],[False,False,True,True]]+[[False]*3+[True]]*37
        obj=w.read(w.target('P42',0))
        assert [x['steps'] for x in obj['body']['results']]==[1,11,21,400]
        assert obj['body']['results'][-1]['terminal']=='timeout'
        w.run_one('P42',plan,sig,0,pol,dev,slots)
        assert len(pol.received)==40
        obj['body']['results'][1]['steps']=12
        try:w.validate('P42',plan,sig,0,obj)
        except AssertionError:pass
        else:raise AssertionError('modified commit was accepted')
    assert not torch.cuda.is_initialized()
    print('PASS synthetic interruption, immutable terminal, fixed B4, no refill, timeout, de-dup, tamper detection')
