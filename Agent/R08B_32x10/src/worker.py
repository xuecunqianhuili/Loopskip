"""All GPU work lives in a pinned child of the permitted run group."""
import sys,os,time,traceback
from pathlib import Path
from guard import read,atomic,digest
from runner import permit
from paths import specs,need
from journal import decode,hashobj,encode,Journal
def rows():
    return [decode(l) for l in Path('plans/episodes.jsonl').read_bytes().splitlines()]
def reset(workers,entries):
    for w,r in zip(workers,entries,strict=True):w.reset_async(r)
    return [w.reset_result() for w in workers]
def subset(plan,worker):
    return [next(r['wave'] for r in plan if r['suite']==s and r['slot']==0 and r['worker']==worker)
            for s in ('spatial','object','goal','long')]
def main(job):
    permit()
    d=read('plans/topology.json')[job['worker']]
    need(d['uuid']==os.environ['CUDA_VISIBLE_DEVICES'],'device mismatch')
    os.sched_setaffinity(0,{d['cores'][0]})
    t=time.monotonic()
    plan=rows();spec=specs()[job['id']];stage=job['stage']
    from policy import Policy,setup,pad,torch
    import simulation,waves
    env=setup(d)
    if Path('plans/protocol.json').is_file():
        expected=read('plans/protocol.json')['numeric']
        need({k:v for k,v in env.items() if k not in ('free_at_start','uuid')}==expected,'numeric environment changed')
    print('GPU ready',env)
    target=Path(job['output']);base=target.parent
    manifest=read('weights/'+spec['id']+'.json') if stage!='smoke' else dict(shared_condition='audit pending',proprio='E')
    if stage!='smoke':
        need(hashobj(manifest)==job['signature']['weights'],'stale manifest')
    policy=Policy(spec,manifest)
    print('loaded',spec['id'],torch.cuda.memory_allocated())
    info=dict(environment=env,stage=stage,worker=d['worker'],id=spec['id'])
    def finish():
        info.update(duration=time.monotonic()-t,peak_bytes=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved())
        atomic(target,info)
    permit()
    if stage in ('benchmark','structure'):
        if stage=='benchmark':need(permit()['exclusive'],'no shared B1')
        import numpy as np
        with np.load('checks/b1_inputs.npz',allow_pickle=False) as src:
            frames=[dict(images=dict(agentview=a,wrist=b),states=c,task_description=str(e)) for a,b,c,e in zip(src['a'],src['b'],src['c'],src['e'])]
        if stage=='structure':
            from proof import exercise
            info.update(examples=exercise(policy,frames),shared_condition=policy.shared)
            finish();return
        info.update(waves.benchmark(policy,[frames[j%len(frames)] for j in range(120)],torch.cuda.synchronize))
        finish();return
    with simulation.Four(d) as workers:
        print('harness ready')
        ids=subset(plan,d['worker'])
        if stage=='inputs':
            import numpy as np,io
            from journal import locked_asset
            entries=[plan[w*4+i] for i,w in enumerate(ids)]
            batch=reset(workers,entries)
            obs=[o for s,o in batch]
            args=dict(a=np.stack([o['images']['agentview'] for o in obs]),b=np.stack([o['images']['wrist'] for o in obs]),
                      c=np.stack([o['states'] for o in obs]),e=np.array([o['task_description'] for o in obs]))
            buf=io.BytesIO()
            np.savez(buf,**args)
            locked_asset('checks/b1_inputs.npz',buf.getvalue())
            info.update(source=entries,input_hash=waves.bit_hash(obs),archive=digest('checks/b1_inputs.npz'))
            finish();return
        if stage=='smoke':
            w=ids[0]
            data=reset(workers,plan[4*w:4*w+4])
            print('stabilized',list(map(waves.bit_hash,data)))
            obs=[o for s,o in data]
            raw,cmd,actual,tr=policy(obs,debug=True)
            info.update(hashes=list(map(waves.bit_hash,data)),output=waves.bit_hash(raw),measured=actual,path=policy.trace)
            print('first output',info['output'])
            for j,env in enumerate(workers):env.step_async(cmd[j,0])
            print('step', [w.step_result()[1] for w in workers])
            finish();return
        from stages import evaluate
        evaluate(job,policy,workers,plan,ids,info)
    finish()
if __name__=='__main__':main(read(sys.argv[1]))
