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
    plan=rows();spec=job['spec'];stage=job['stage']
    need(spec['id']==job['id'] and hashobj(spec)==job['signature']['config'],'config')
    from policy import Policy,setup,pad,torch
    import simulation,waves
    env=setup(d)
    if Path('plans/protocol.json').is_file():
        expected=read('plans/protocol.json')['numeric']
        need({k:v for k,v in env.items() if k not in ('free_at_start','uuid')}==expected,'numeric environment changed')
    print('GPU ready',env)
    target=Path(job['output']);base=target.parent
    manifest=read('weights/'+spec['base']+'.json')
    if stage!='smoke':
        need(hashobj(manifest)==job['signature']['weights'],'stale manifest')
    policy=Policy(spec,manifest)
    print('loaded',spec['id'],torch.cuda.memory_allocated())
    info=dict(environment=env,stage=stage,worker=d['worker'],id=spec['id'])
    def finish():
        info.update(duration=time.monotonic()-t,peak_bytes=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved())
        atomic(target,info)
    permit()

    if stage=='structure':
        import numpy as np
        with np.load('checks/b1_inputs.npz',allow_pickle=False) as src:
            frames=[dict(images=dict(agentview=a,wrist=b),states=c,task_description=str(e)) for a,b,c,e in zip(src['a'],src['b'],src['c'],src['e'])]
        from proof import exercise
        info.update(examples=exercise(policy,frames),shared_condition=policy.shared)
        finish();return
    with simulation.Four(d) as workers:
        print('harness ready')
        ids=subset(plan,d['worker'])
        from stages import evaluate
        evaluate(job,policy,workers,plan,ids,info)
    finish()
if __name__=='__main__':main(read(sys.argv[1]))
