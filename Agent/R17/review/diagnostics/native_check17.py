"""Compare R17 optimized native resets with fresh hard resets in all 40 tasks.

Distinct smoke_reset seeds never enter the training/dev manifests. Both paths
invoke LIBERO's own BDDL initializer and exactly 30 no-op controls on CPU.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
import numpy as np
from rootutil17 import (BASE,SUITES,NOOP,SETTLING_STEPS,filed,sig,sha,read,locked,save,
                        make_env,reseed,key)
from env17 import Sim,IllegalReset
OUT=BASE/'checks/native_reset.json'
TASKS=[(s,i) for s in SUITES for i in range(10)]

def source():
    return {p:filed(BASE/'src'/p) for p in ['rootutil17.py','env17.py','native_check17.py']}

def compare(seed,sim,env):
    # BDDLBaseDomain.__init__ creates an empty initializer list. On a hard
    # reset robosuite reuses the Python task and calls _load_model again, which
    # appends new samplers instead of replacing the old list. Discard only the
    # constructor copies before the reload, assert an identical fresh sequence.
    def properties():
        return [(type(x).__name__,x.name) for x in env.env.object_property_initializers]
    expected=properties()
    env.env.object_property_initializers.clear()
    env.env.hard_reset=True
    reseed(seed);env.seed(seed)
    obs=env.env.reset()
    assert properties()==expected
    assert not env.check_success()
    diffs={}
    def check(name,a,b):
        a=np.ascontiguousarray(a);b=np.ascontiguousarray(b)
        assert a.shape==b.shape and a.dtype==b.dtype
        delta=float(np.max(np.abs(a-b)))
        assert a.tobytes()==b.tobytes(),(name,seed,delta,sha(a.tobytes()),sha(b.tobytes()))
        diffs[name]=dict(max_abs_error=delta,sha256=sha(a.tobytes()))
    check('raw',sim.raw,env.get_sim_state())
    for i in range(SETTLING_STEPS):
        obs,_,done,_=env.step(NOOP)
        assert not done
    check('stable',sim.stable,env.get_sim_state())
    for n in ['body_pos','body_quat']:
        check(n,getattr(sim.env.sim.model,n),getattr(env.sim.model,n))
    for n in ['robot0_eef_pos','robot0_eef_quat','robot0_gripper_qpos']:
        check(n,sim.obs[n],obs[n])
    return diffs

def one(pair):
    from robosuite.utils.errors import RandomizationError
    s,t=pair
    sim=Sim(render=False)
    errors=[]
    try:
        for attempt in range(64):
            k=key('smoke_reset',s,t,0,attempt)
            try:
                obs=sim._init(k)
            except (IllegalReset,RandomizationError) as exc:
                errors.append({'attempt':attempt,'reason':str(exc)})
                continue
            break
        else:raise RuntimeError((pair,errors))
        env,lang,bddl=make_env(s,t,False)
        try:
            assert sim.bddl==bddl and lang==sim.language
            result=compare(k['seed'],sim,env)
        finally:env.close()
        assert result['raw']['sha256']==obs['raw_sha256']
        assert result['stable']['sha256']==obs['stable_sha256']
        print('hard/soft reset PASS',s,t,k['seed'],obs['stable_sha256'],flush=True)
        return dict(root=k,bddl_sha256=bddl,rejected=errors,evidence=result)
    finally:sim.close()

def audit():
    x=read(OUT)
    assert x['signature']==sig({k:v for k,v in x.items() if k!='signature'})
    assert x['status']=='PASS' and x['source']==source() and x['tasks']==len(TASKS)
    for row,(s,i) in zip(x['records'],TASKS,strict=True):
        assert row['root']==key('smoke_reset',s,i,0,len(row['rejected']))
        assert set(row['evidence'])=={'raw','stable','body_pos','body_quat','robot0_eef_pos',
                                     'robot0_eef_quat','robot0_gripper_qpos'}
        for v in row['evidence'].values():
            assert v['max_abs_error']==0 and len(bytes.fromhex(v['sha256']))==32
    return x

def main(workers):
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    if OUT.exists() and read(OUT).get('source')==source():
        return audit()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows=list(pool.map(one,TASKS))
    out=dict(status='PASS',tasks=len(rows),source=source(),records=rows,
             method='Same derived seed, hard reset reload with one fresh property sampler list versus MJCF fixture restoration before native soft reset. Compare FP64 raw and stabilized state, model body poses and final proprioception byte-for-byte.',
             settling=SETTLING_STEPS,namespace='smoke_reset')
    out['signature']=sig(out)
    save(OUT,out)
    return audit()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--audit',action='store_true')
    args=p.parse_args()
    if args.audit:res=audit()
    else:
        with locked("native_check"):res=main(args.workers)
    print(res['status'],res['tasks'],res['signature'],flush=True)
