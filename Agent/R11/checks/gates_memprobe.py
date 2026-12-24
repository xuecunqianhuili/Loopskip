from common import *
from devices import require
import torch, subprocess
from paths11 import Resident
require(0)
def memory():
    torch.cuda.synchronize()
    raw=subprocess.check_output(['nvidia-smi','-i','0','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True)
    return dict(allocated=torch.cuda.memory_allocated()/2**20,reserved=torch.cuda.memory_reserved()/2**20,peak=torch.cuda.max_memory_allocated()/2**20,peak_reserved=torch.cuda.max_memory_reserved()/2**20,nvidia_mib=[int(s.split(',')[1]) for s in raw.splitlines() if s.startswith(str(os.getpid())+',')])
def module_mib(m):
    return sum({a.untyped_storage().data_ptr():a.untyped_storage().nbytes() for a in [*m.parameters(),*m.buffers()]}.values())/2**20
res=dict(start=memory())
p=Resident('C3',OUT.parent/'R09/weights/C_ep3_merged.pt')
res.update(loaded=memory(),modules={n:module_mib(m) for n,m in p.net.named_modules() if n.count('.')<=3})
res['vae']={n:module_mib(m) for n,m in p.vae.named_modules() if n.count('.')<=2}
a=p.net.parent.action_expert
b=p.net.student_action
res['aliases']=(a is p.net.parent.mot.mixtures['action'],b is p.net.student.mixtures['action'])
res['module_equal']=all(torch.equal(a.state_dict()[k].view(torch.int32),t.view(torch.int32)) for k,t in b.state_dict().items())
print(res)
obs=torch.load(OUT.parent/'R09/checks/four_suites.pt',weights_only=True)
with torch.inference_mode():
    args=p.inputs(obs['images'],obs['states'],obs['prompts'])
    ref=p.plan(args).cpu()
    res['forward']=memory()
    assert res['module_equal']
    del a
    p.net.parent.mot.mixtures['action']=b
    p.net.parent.action_expert=b
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    res['dedup_loaded']=memory()
    assert torch.equal(p.plan(args).cpu().view(torch.int32),ref.view(torch.int32))
    res['dedup_forward']=memory()
    dec=getattr(getattr(p.vae,'model',p.vae),'decoder',None)
    if dec is not None:
        dec.cpu()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        res['cpu_decoder_loaded']=memory()
        assert torch.equal(p.plan(args).cpu().view(torch.int32),ref.view(torch.int32))
        res['cpu_decoder_forward']=memory()
save(C/'gates_memprobe.json',res)
print(res)
