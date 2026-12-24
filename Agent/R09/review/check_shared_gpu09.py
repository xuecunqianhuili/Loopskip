"""Additional CUDA checks on a shared A800, without changing any training states."""
from devices import env_for,require,now,occupancy
from common import *
import subprocess
if __name__=='__main__':
    if len(sys.argv)==1:
        gpu=0
        assert occupancy(gpu)['available_mib']>25*1024
        env=env_for([gpu])
        env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
        subprocess.run([sys.executable,str(Path(__file__).resolve()),'worker'],check=True,env=env,start_new_session=True)
    else:
        from gates09 import *
        from sampling09 import Sampler
        require(int(os.environ['R08_GPU']))
        dev=torch.device('cuda',0)
        torch.backends.cuda.matmul.allow_tf32=True
        torch.backends.cudnn.allow_tf32=True
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        torch.use_deterministic_algorithms(True)
        torch.manual_seed(SEED)
        model=Experiment().to(dev).train()
        model.check()
        s=Sampler(dev)
        result=dict(begin=now(),status='supplemental',source=digest(Path(__file__)),world=1,updates=0)
        result['main']=reference(model,s,dev)
        print(now(),result['main'])
        result['isolated']=isolation(model,s,dev)
        result.update(end=now(),peak=torch.cuda.max_memory_reserved()/2**30)
        print(now(),result['isolated']['status'],result['peak'])
        save(OUT/'review'/f'check_shared_{os.getpid()}.json',result)
