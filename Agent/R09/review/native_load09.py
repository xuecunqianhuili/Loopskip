"""Strict CPU loading test of the unmodified R08 serving entry."""
from common import *
from native08 import Resident
from deploy09 import INPUT
import torch
assert not os.environ['CUDA_VISIBLE_DEVICES'] and digest(BASE)==BASE_SHA
p=Resident('CPU',BASE,8,8,5,device='cpu')
assert type(p.net).__name__=='LoopedWAME' and len(p.net.student_action.state_dict())==338
assert not torch.cuda.is_initialized()
save(C/'cpu_native.json',dict(status='PASS',device='cpu',weights=digest(BASE),source=digest(OUT/'src/native08.py'),torch=str(torch.__version__),
        horizon=p.action_horizon,exec_prefix=p.exec_prefix,n=p.n,model=type(p.net).__name__,action=type(p.net.student_action).__name__))
