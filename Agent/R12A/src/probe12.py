from base12 import *
from resources12 import chosen,check
dev=chosen()
i=dev['i']
os.environ['CUDA_VISIBLE_DEVICES']=dev['uuid']
status(stage='B4_PROBE_AND_G0',devices=[dev],R11=read(R11/'STATUS.json')['stage'])
import torch, av, numpy as np
import paths11
from adapter.eval_libero import format_views
from loopedwam.data.text import DEFAULT_PROMPT
def run():
    check(i,True)
    torch.cuda.set_per_process_memory_fraction(6600/81920)
    e=raw_eps(SUITES[0])[0]
    views=[]
    for v in range(2):
        vid,f,l,b=framepos(SUITES[0],e,v)
        imgs={}
        with av.open(str(f)) as c:
            c.streams.video[0].thread_count=2
            for j,fr in enumerate(c.decode(video=0)):
                if j in (0,8,16,24):imgs[j]=fr.to_rgb().to_ndarray()
                if j==24:break
        views.append(imgs)
    images=torch.stack([format_views([v[t] for v in views]) for t in (0,8,16,24)])
    assert torch.equal(images[0],torch.load(R08/'checks/bench_images.pt',weights_only=True,map_location='cpu')[0])
    obs=unpack('plans/observation.npz')
    assert np.array_equal(unpack('plans/batches.npz')['train'][0],np.arange(4))
    policy=paths11.Resident('C3',C3)
    st=obs['state'][:4];prompts=[DEFAULT_PROMPT.format(task=e['tasks'][0])]*4
    args=policy.inputs(images,torch.from_numpy(st),prompts)
    import pyarrow.parquet as pq
    keys=pq.read_table('plans/windows.parquet',columns=['window_key']).slice(0,4)['window_key'].to_pylist()
    z=torch.cat([torch.randn((1,8,7),generator=torch.Generator().manual_seed(seed_for(k))) for k in keys])
    times=[];records=[]
    with torch.inference_mode():
        for j in range(8):
            check(i)
            torch.cuda.synchronize()
            start=time.perf_counter()
            frame=policy.prefill((*args[:-1],z.cuda()),features=True)
            f=frame.features
            a,b=f['video_loop_4'].float(),f['video_loop_3'].float()
            x=(a.mean(1),(a-b).mean(1),(args[2]*args[3][:,:,None]).sum(1)/args[3].sum(1,keepdim=True),policy.state.forward(args[1]))
            out=[policy.act(frame._replace(z=frame.z.clone()),r).cpu() for r in 'SAB']
            torch.cuda.synchronize()
            times.append(time.perf_counter()-start)
            records.append(sha(b''.join(v.cpu().numpy().tobytes() for v in (*out,*x))))
            del frame,f,a,b,x,out
            print(j,times[-1],records[-1])
    assert len(set(records))==1
    import subprocess
    mem=subprocess.check_output(['nvidia-smi','-i',dev['uuid'],'--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True)
    observed=next(int(l.split(',')[1]) for l in mem.splitlines() if l.split(',')[0]==str(os.getpid()))
    result=dict(gpu=i,uuid=dev['uuid'],pid=os.getpid(),batch=4,wall_s=times,samples_s=28/sum(times[1:]),first_s=times[0],
                allocated_MiB=torch.cuda.max_memory_allocated()/2**20,reserved_MiB=torch.cuda.max_memory_reserved()/2**20,
                observed_MiB=observed,diagnostic_only=True,bitwise=records[0],admission_MiB=max(observed+1024,6656))
    save('checks/probe.json',result)
    print(result)
    status(stage='G0_DECODE',devices=[],samples_s=result['samples_s'],peak_MiB=observed,ETA={'main_one_gpu_s_from_probe':33970/result['samples_s']},probe=result)
if __name__=='__main__':run()
