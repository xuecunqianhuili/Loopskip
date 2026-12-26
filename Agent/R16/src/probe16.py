"""R15 profiling on a small deterministic sample. Not part of the paired benchmark."""
import copy,csv,os,time,types,traceback
import numpy as np
from evalproto import D,MAP,digest,read,atomic,occupancy,require,raw_sha,canonical,now

R15=D.parent/'R15'

def main(g):
    load=occupancy(g)
    if load.get('available_mib',0)<11000: raise SystemExit(75)
    require(g)
    import torch,benchio
    from dynamic15 import Dynamic,as_static,WEIGHT,SHA
    from benchprofile import Timeline,instrument
    from paths14b import DEFAULT_PROMPT
    from adapter.eval_libero import format_views,to_libero_actions
    pkg=R15/'weights/router.pt'
    deployment=read(R15/'plans/deployment.json')['spec']
    assert digest(pkg)==deployment['router_sha256'] and not deployment['smoke']
    assert digest(WEIGHT)==SHA==deployment['model_sha256']
    manifest,examples=benchio.dataset()
    print(now(),'F5 and sealed B1 inputs verified',load,flush=True)
    p=Dynamic(pkg)
    p.trace_calls=False
    timer=Timeline()
    static=instrument(timer)(as_static(p,'BS2-42'))
    p.inputs=types.MethodType(static.inputs.__func__,p)
    p.timer=timer
    router=p.router
    clock=time.perf_counter_ns
    class Result:
        def __init__(self,ids):self.ids=ids
        def tolist(self):
            a=clock()
            ids=self.ids.tolist()
            timer.host('path_host_wait',a,clock())
            return ids
    p.router=lambda x:Result(router(x))
    samples=[]
    @torch.inference_mode()
    def run(j,k):
        policy=p if k=='R15' else static
        (a,w,s,t),=examples['b1'][j]
        timer.reset()
        torch.cuda.synchronize()
        start=clock()
        args=policy.inputs(torch.stack([format_views((a,w))]),torch.as_tensor(np.stack([s])),[DEFAULT_PROMPT.format(task=t)])
        raw=policy.plan(args).cpu().numpy()
        timer.mark('return_cpu')
        cmd=to_libero_actions(raw[0])
        torch.cuda.synchronize()
        ms=(clock()-start)*1e-6
        assert raw_sha(args[-1][0].cpu().numpy())==manifest['noise_sha256']
        marks=timer.done()
        durations={}
        previous=0
        for name,v in marks['cuda_ms']:
            durations[name]=v-previous
            previous=v
        host={name:(v-u)*1e-6 for name,u,v in marks['cpu_ns']}
        return dict(case=k,j=j,wall_ms=ms,stream=durations,host=host,route=p.ids[0] if k=='R15' else 1,
                    input=manifest['b1'][j]['input_sha256'],command=raw_sha(cmd))
    for i in range(12):
        if i%4==0 and occupancy(g).get('available_mib',0)<3000:raise SystemExit(75)
        for k in ('R15','BS2-42')[::1-2*(i%2)]:
            sample=run((i*13)%120,k)
            if i>=4:samples.append(sample)
    prior=list(csv.DictReader((R15/'results/module_latency.csv').open()))
    table={}
    for k in ('R15','BS2-42'):
        values=[r for r in samples if r['case']==k]
        def avg(fn):return float(np.mean([fn(r) for r in values]))
        table[k]=dict(wall=avg(lambda r:r['wall_ms']),host_wait=avg(lambda r:r['host'].get('path_host_wait',0)),
            route=avg(lambda r:sum(r['stream'][t] for t in ('pool','normalize_mlp_select','dispatch') if t in r['stream'])),
            scheduler=avg(lambda r:r['stream']['scheduler']),
            actions=avg(lambda r:sum(v for t,v in r['stream'].items() if t.startswith(('1.','2.')))),
            historical={r['module']:float(r['mean_ms']) for r in prior if r['case']==k and r['source']=='aggregate'})
    result=dict(status='PASS',gpu=g,uuid=MAP[g]['visible'],pid=os.getpid(),load=load,utc=now(),script=digest(__file__),
                F5=SHA,package=digest(pkg),router_device=str(router.mean.device),summary_ms=table,samples=samples,
                peak_MiB=torch.cuda.max_memory_allocated()/2**20,free_MiB=torch.cuda.mem_get_info()[0]/2**20)
    atomic(D/'checks/probe16.json',result)
    print(now(),'probe verified',table,flush=True)
if __name__=='__main__':
    try:main(int(os.environ['R08_GPU']))
    except RuntimeError as e:
        if 'out of memory' in str(e).lower():
            traceback.print_exc()
            raise SystemExit(75)
        raise
