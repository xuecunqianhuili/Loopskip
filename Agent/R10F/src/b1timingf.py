"""Timing only. Use a verified committed self-check wave as input, independently of score publication."""
from evalf import *
import resource
def run():
    assert Path(sys.executable).resolve()==Path(os.environ['EASY']).resolve()
    assert 'CUBLAS_WORKSPACE_CONFIG' not in os.environ
    path=RESULTS/'b1.json'
    assert not path.exists()
    for tag in ('train','engineering','merge_F3','merge_F5','merge_C5','deploy_C3_matrices'):
        assert read(C/(tag+'.json'))['status']=='PASS'
    pl=verified()
    meta=spec('F3_42',pl)
    rows=committed('F3_42','repeatA',meta,pl,0)
    assert len(rows)==4
    src=(OUT/'src/evalf.py').read_text()
    body=src[src.index("    snapshot=resources()",src.index('def b1():')):src.index('def main():')].rstrip()
    assert Path(__file__).read_text().count(body)==1
    status=resources()
    if max(r['free_MiB'] for r in status['devices'])<22000 or len(status['eligible'])==8:raise SystemExit(75)
    save(C/'b1_start.json',dict(utc=now(),status=status,sha256=digest(__file__),body_sha256=hashlib.sha256(body.encode()).hexdigest(),
        G4_score_publication=False,reference=digest(wave_path('F3_42','repeatA',0)),protocol=pl['protocol_sha256']))
    snapshot=resources()
    # Hold a pair of FP32 policies at once, allow an extra resident model on top of the B4 budget.
    candidates=[i for i in snapshot['eligible'] if snapshot['devices'][i]['free_MiB']>=15360]
    candidates=[g for g in candidates if g in snapshot['exclusive']] or candidates
    if not candidates:
        log(LOG/'eval_admission.jsonl',dict(label='B1',rule='pair 15360 MiB',resources=snapshot))
        raise SystemExit(75)
    g=max(candidates,key=lambda idx:snapshot['devices'][idx]['free_MiB'])
    log(LOG/'eval_admission.jsonl',dict(label='B1',rule='pair 15360 MiB, exclusive preferred, shared flagged',requested=[g],resources=snapshot))
    os.environ.update(env_for([g]))
    pl=verified()
    import torch
    import numpy as np
    assert not torch.cuda.is_initialized()
    require(g)
    from inference import Resident, DEFAULT_PROMPT
    from adapter.eval_libero import to_libero_actions,format_views
    inputs=C/'b1_inputs.npz'
    with np.load(inputs,allow_pickle=False) as arr:
        data=[(a,w,s,str(t)) for a,w,s,t in zip(*(arr[k] for k in ('agentview','wrist','states','tasks')),strict=True)]
    assert len(data)==4
    for (a,w,s,t),r in zip(data,read(wave_path('F3_42','repeatA',0))['rows'],strict=True):
        assert hashlib.sha256(a.tobytes()+w.tobytes()).hexdigest()==r['first_frame_sha256']
    config=read(EVAL_PLAN)
    pairs=config['b1_pairs']
    result=dict(gpu=g,uuid=MAP[g]['visible'],observations_sha256=digest(inputs),models={},
               protocol_sha256=pl['protocol_sha256'],topology_sha256=pl['topology_sha256'],
               seed=42,device=torch.cuda.get_device_name(),start=now(),pairs=pairs,blocks=[],
               units='ms',sequence='F3_42 repeatA wave 0 slots 0..3 cyclic',cuda_graph=False,
               exclusive=g in snapshot['exclusive'],process=os.getpid(),occupancy_samples=[],
               model_timing='synchronous wall time from input ready through policy.plan, including denormalization',
               segment_timing='CUDA event VAE, video plus text conditioning, action denoising plus denormalization. Synchronous wall for preprocessing, model, postprocessing and end to end.')
    def sample(label):
        cur=resources()
        gpu=cur['devices'][g]
        pids=gpu['pids']
        alone=set(pids)=={os.getpid()} and g not in cur['queued']
        result['exclusive']=result['exclusive'] and alone
        clocks=subprocess.check_output(['nvidia-smi','-i',gpu['uuid'],
            '--query-gpu=clocks.current.sm,clocks.current.memory,pstate,power.draw',
            '--format=csv,noheader,nounits'],text=True,timeout=15).strip().split(', ')
        usage=resource.getrusage(resource.RUSAGE_SELF)
        result['occupancy_samples'].append(dict(utc=cur['utc'],label=label,pids=pids,exclusive=alone,
            gpu_util=gpu['util'],used_MiB=gpu['used_MiB'],sm_MHz=clocks[0],memory_MHz=clocks[1],
            pstate=clocks[2],watts=clocks[3],loadavg=list(os.getloadavg()),n_cpu=len(os.sched_getaffinity(0)),
            cpu_ticks=[int(x) for x in Path('/proc/stat').read_text().splitlines()[0].split()[1:]],
            ctx_switches=usage.ru_nvcsw,involuntary_switches=usage.ru_nivcsw,
            cpu_psi=Path('/proc/pressure/cpu').read_text() if Path('/proc/pressure/cpu').exists() else None))
    fields=('total','preprocess','model','vae','vision','action','postprocess')
    stamps=[torch.cuda.Event(enable_timing=True) for _ in range(5)]
    def measure(policy,j,part):
        a,w,s,t=data[j%len(data)]
        torch.cuda.synchronize()
        tick=time.perf_counter_ns()
        x=format_views((a,w))
        args=policy.inputs(x[None],torch.as_tensor(s)[None],[DEFAULT_PROMPT.format(task=t)])
        torch.cuda.synchronize()
        t1=time.perf_counter_ns()
        pred=policy.plan(args,stamps)
        torch.cuda.synchronize()
        t2=time.perf_counter_ns()
        cmd=to_libero_actions(pred[0].cpu().numpy())
        torch.cuda.synchronize()
        end=time.perf_counter_ns()
        assert cmd.shape==(8,7) and np.isfinite(cmd).all()
        if part is not None:
            values=((end-tick)*1.e-6,(t1-tick)*1.e-6,(t2-t1)*1.e-6,stamps[0].elapsed_time(stamps[1]),
                     stamps[1].elapsed_time(stamps[2]),stamps[2].elapsed_time(stamps[4]),(end-t2)*1.e-6)
            for field,val in zip(fields,values,strict=True):part[field+'_ms'].append(val)
            part['command_sha256'].append(raw_sha(cmd))
        return raw_sha(cmd)

    for pair,order in enumerate(pairs):
        models=order[:2]
        assert order==models+models[::-1]
        policy={}
        expected={}
        for model in models:
            meta=spec(model+'_42',pl)
            policy[model]=Resident(model,model_path(model),8,8,5,noise_seed=42)
            result['models'][model]=dict({k+'_ms':[] for k in fields},model_sha256=meta['model_sha256'],
                        warmup=config['b1_warmup'],iterations=100,command_sha256=[])
        for model in models:
            sample('prewarm_'+model)
            for j in range(config['b1_warmup']):
                cmd=measure(policy[model],j,None)
                assert expected.setdefault((model,j%4),cmd)==cmd
        for cycle in range(config['b1_cycles']):
            for b,model in enumerate(order):
                sample(f'pair_{pair}_cycle_{cycle}_block_{b}')
                torch.cuda.reset_peak_memory_stats()
                part=result['models'][model]
                first=len(part['total_ms'])
                slots=[]
                for j in range(first,first+config['b1_block']):
                    cmd=measure(policy[model],j,part)
                    assert expected[model,j%4]==cmd
                    slots.append(j%4)
                part['peak_GiB']=max(part.get('peak_GiB',0.),torch.cuda.max_memory_allocated()/2**30)
                result['blocks'].append(dict(pair=pair,cycle=cycle,block=b,model=model,first_index=first,
                             iterations=len(slots),slots=slots))
        assert all(len(result['models'][m]['total_ms'])==100 for m in models)
        sample('post_pair_'+str(pair))
        del policy
        torch.cuda.empty_cache()
    result.update(end=now(),status='PASS')
    atomic(path,result)
    print(now(),'B1 complete','exclusive' if result['exclusive'] else 'shared',flush=True)

if __name__=='__main__':run()
