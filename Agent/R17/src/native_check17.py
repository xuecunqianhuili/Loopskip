"""Check native sampling and exact same-path replay independently.

The real rollout uses one reset path exclusively. Fresh MJCF recompilation is
a placement reference. robosuite's hard _initialize_sim() also executes one
mj_forward before _reset_internal. When the recompiled trajectory differs,
an isolated soft simulator with exactly that extra forward must reproduce the
hard result bit-for-bit; never relax the production replay comparison.
"""
import argparse, os
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from unittest.mock import patch
from pathlib import Path
import numpy as np
from rootutil17 import (BASE,SUITES,NOOP,SETTLING_STEPS,filed,sig,sha,read,locked,save,
                        make_env,reseed,key)
from env17 import Sim,IllegalReset
OUT=BASE/'checks/native_reset.json'
TASKS=[(s,i) for s in SUITES for i in range(10)]
FIELDS=('raw','stable','body_pos','body_quat','initial_warmstart','robot0_eef_pos','robot0_eef_quat','robot0_gripper_qpos')

def source():
    return {p:filed(BASE/'src'/p) for p in ['rootutil17.py','env17.py',Path(__file__).name]}

def capture(env,obs,raw,warm):
    values=dict(raw=raw,stable=env.get_sim_state(),initial_warmstart=warm)
    for n in ('body_pos','body_quat'):values[n]=getattr(env.sim.model,n)
    for n in FIELDS[5:]:values[n]=obs[n]
    return {n:np.ascontiguousarray(x).copy() for n,x in values.items()}

def soft(k,forward=False):
    sim=Sim(render=False)
    try:
        sim.bind(k['suite'],k['task_id'])
        env=sim.env
        start=env.env.reset
        warm=[]
        def take():
            o=start()
            warm.append(env.sim.data._data.qacc_warmstart.copy())
            return o
        with ExitStack() as stack:
            stack.enter_context(patch.object(env.env,'reset',take))
            if forward:
                reset=env.sim.reset
                def diagnostic_reset():
                    reset()
                    env.sim.forward()
                stack.enter_context(patch.object(env.sim,'reset',diagnostic_reset))
            stamp=sim._init(k)
        assert len(warm)==1
        return capture(env,sim.obs,sim.raw,warm[0]),stamp,sim.state()
    finally:sim.close()

def hard(k):
    env,_,bddl=make_env(k['suite'],k['task_id'],False)
    try:
        # The hard reload appends to a persistent list even though it reloads
        # the BDDL task. Ensure every native property sampler runs once.
        def properties():
            return [(type(x).__name__,x.name) for x in env.env.object_property_initializers]
        expected=properties()
        env.env.object_property_initializers.clear()
        env.env.hard_reset=True
        reseed(k['seed']);env.seed(k['seed'])
        env.env.reset()
        assert properties()==expected
        warm=env.sim.data._data.qacc_warmstart.copy()
        raw=env.get_sim_state().copy()
        assert not env.check_success()
        for _ in range(SETTLING_STEPS):
            obs,_,done,_=env.step(NOOP)
            assert not done
        return capture(env,obs,raw,warm),bddl
    finally:env.close()

def comparison(a,b):
    d={}
    for n in FIELDS:
        x,y=a[n],b[n]
        assert x.shape==y.shape and x.dtype==y.dtype and np.isfinite(x).all() and np.isfinite(y).all()
        d[n]=dict(exact=x.tobytes()==y.tobytes(),max_abs_error=float(np.max(np.abs(x-y))),
                  first=sha(x.tobytes()),second=sha(y.tobytes()))
    return d

def require(d,seed,fields=FIELDS):
    for name in fields:
        v=d[name]
        assert v['exact'] and v['first']==v['second'] and v['max_abs_error']==0,(seed,name,v)

def one(pair):
    from robosuite.utils.errors import RandomizationError
    s,t=pair
    errors=[]
    for attempt in range(64):
        k=key('smoke_reset',s,t,0,attempt)
        try:
            first,stamp,state=soft(k)
        except (IllegalReset,RandomizationError) as exc:
            errors.append({'attempt':attempt,'reason':str(exc)})
            continue
        break
    else:raise RuntimeError((pair,errors))
    second,stamp2,state2=soft(k)
    replay=comparison(first,second)
    require(replay,k['seed'])
    assert stamp==stamp2 and state==state2,(s,t,state,state2)
    fresh,bddl=hard(k)
    assert stamp['bddl_sha256']==bddl
    diagnostic=comparison(first,fresh)
    require(diagnostic,k['seed'],('raw','body_pos','body_quat'))
    bridge=None
    if not all(v['exact'] for v in diagnostic.values()):
        assert not diagnostic['initial_warmstart']['exact'],(k,diagnostic)
        with_forward,_,_=soft(k,forward=True)
        bridge=comparison(with_forward,fresh)
        require(bridge,k['seed'])
    print('native sampling and cold soft replay PASS',s,t,k['seed'],
          'hard stable max_abs',diagnostic['stable']['max_abs_error'],'forward control',bridge is not None,flush=True)
    return dict(root=k,bddl_sha256=bddl,rejected=errors,soft_replay=replay,
                soft_state=[state,state2],hard_reference=diagnostic,forward_control=bridge)

def audit():
    x=read(OUT)
    assert x['signature']==sig({k:v for k,v in x.items() if k!='signature'})
    assert x['status']=='PASS' and x['source']==source() and x['tasks']==len(TASKS)
    for row,(s,i) in zip(x['records'],TASKS,strict=True):
        assert row['root']==key('smoke_reset',s,i,0,len(row['rejected']))
        assert row['soft_state'][0]==row['soft_state'][1]
        seed=row['root']['seed']
        require(row['soft_replay'],seed)
        d=row['hard_reference']
        require(d,seed,('raw','body_pos','body_quat'))
        if row['forward_control'] is not None:
            assert not d['initial_warmstart']['exact']
            require(row['forward_control'],seed)
        else:require(d,seed)
    return x

def main(workers):
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    if OUT.exists() and read(OUT).get('source')==source():
        return audit()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows=list(pool.map(one,TASKS))
    out=dict(status='PASS',tasks=len(rows),source=source(),records=rows,
             method='Two fresh native soft resets, identical full state and all fields byte-for-byte. Fresh hard BDDL reload with one sampler list must agree exactly on raw and fixture poses. Report any hard settling difference and require a separate forward-only diagnostic to reproduce it exactly. Zero added steps. Production uses soft resets exclusively.',
             settling=SETTLING_STEPS,namespace='smoke_reset',soft_exact=len(rows),raw_exact=len(rows),
             hard_stable_differences=sum(not r['hard_reference']['stable']['exact'] for r in rows),
             hard_stable_max_abs=max(r['hard_reference']['stable']['max_abs_error'] for r in rows),
             forward_controls=sum(r['forward_control'] is not None for r in rows))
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
    print(res['status'],res['tasks'],res['signature'],res['hard_stable_differences'],res['hard_stable_max_abs'],flush=True)
