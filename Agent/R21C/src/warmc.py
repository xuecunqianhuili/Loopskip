"""B4 load and allocator measurements prior to pool expansion."""
import sys,os,torch
from enginec import Dynamic
from evalproto import atomic,D,digest,require,read
from step0c import INPUT,inputs,hext
from blockc import EXAMPLE,slots
from trackc import scope
from time import perf_counter
n='--native' in sys.argv;g=int(os.environ['R08_GPU']);require(g)
t0=perf_counter()
with torch.inference_mode():
 if n:torch.set_num_threads(1);torch.set_num_interop_threads(1)
 p=Dynamic(native=n);torch.cuda.synchronize()
 t1=perf_counter()
 p.force=[EXAMPLE]*4
 args=inputs(p,torch.load(INPUT,map_location='cpu',weights_only=True),4)
 details=[];out=p.plan(args,details=details);torch.cuda.synchronize()
 t2=perf_counter()
 assert p.batch_slots==slots(EXAMPLE) and len(p.calls)==41 and p.features.shape==(4,7176) and p.features.isfinite().all() and out.isfinite().all()
 result=dict(policy=p.assets,pid=os.getpid(),load_s=t1-t0,plan_s=t2-t1,load=p.load_peak_mib,reserved=torch.cuda.max_memory_reserved()/2**20,device=g,sha=digest(INPUT),
          mask=EXAMPLE,slots=p.batch_slots,shape=list(out.shape),output=hext(out),v=[hext(x[-2]) for x in details],z=[hext(x[-1]) for x in details],features=hext(p.features))
 print(result)
 atomic(scope(n)/f'checks/warm_{g}_{os.getpid()}.json',result)
