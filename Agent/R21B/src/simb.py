"""Isolated R17 native development roots, replay checks, and one private simulator per slot."""
from contextlib import contextmanager
from functools import lru_cache
import json
import multiprocessing as mp
import os
import signal
import sys
import time
import traceback
import numpy as np

from evalproto import D,P,SUITES,MAX_STEPS,atomic,read,digest,canonical,raw_sha,rendering
from eval17 import follow_parent,classify_slot_error

OLD=D.parent/'R17'
NOISE='4003f7dd8a18b6232d37d926d88271271de8468ef5b0a15fd1fca19101fdf394'
REPEATS=[20*i for i in range(8)]
NATIVE=('dev','independent','repeatA','repeatB')

def prepare(readonly=False):
    from recheck_roots17 import recheck
    # This verifier reads historical checkpoint arrays and hash-only matching
    # data. No official state array enters the native development simulator.
    manifest={x[66:]:x[:64] for x in (OLD/'DONE').read_text().splitlines()}
    files=['plans/roots.jsonl','checks/disjoint.json','checks/official_fingerprints.json',
           'plans/root_protocol.json','checks/labels.json','src/env17.py','src/rootutil17.py',
           'src/recheck_roots17.py','src/collect17.py']
    assert all(manifest[k]==digest(OLD/k) for k in files)
    verified=recheck()
    assert verified['collisions']==0 and verified['counts']['dev']==640 and verified['counts']['train']==1920
    arch=read(OLD/'checks/labels.json')
    rows=[json.loads(x) for x in (OLD/'plans/roots.jsonl').read_bytes().splitlines()]
    waves=[];mothers={}
    for native in range(640):
        block=rows[4*native:4*native+4]
        assert len(set((s['suite'],s['task_id'],s['split']) for s in block))==1
        if block[0]['split']!='dev': continue
        w=len(waves)
        assert native==16*(w//4)+12+w%4
        path=f'collection/mother/{native:04d}.json'
        mothers[path]=digest(OLD/path)
        assert mothers[path]==manifest[path]==arch['raw'][path]
        data=read(OLD/path)
        assert data['kind']=='mother' and data['signature']==arch['collection_signature'] and data['wave']==native
        assert data['sha256']==canonical(data['rows'])
        slots=[]
        for i,(r,m) in enumerate(zip(block,data['rows'],strict=True)):
            assert r['slot']==i==m['slot'] and m['start']==0 and m['root_key']==r['root_key']
            assert r['root_index']==(w%4)*4+i and r['suite']==SUITES[w//40] and r['task_id']==(w//4)%10
            h=m['plans'][0]
            assert h['step']==0 and h['slot']==i and h['id']==0 and h['noise_sha256']==NOISE
            assert h['remaining']==r['limit']==MAX_STEPS[r['suite']]
            first={k:h[k] for k in ('state','input_sha256','rgb_sha256','proprio_sha256','cameras','noise_sha256')}
            slots.append(dict(suite=r['suite'],task_id=r['task_id'],episode=r['root_index'],slot=i,
                split='dev',root_key=r['root_key'],root_index=r['root_index'],source_wave=native,
                initial_seed=r['seed'],native_root=r,first_reference=first))
        logical=P['topology'][w%8]
        waves.append(dict(wave=w,source_wave=native,slots=slots,worker=logical['worker'],gpu=logical['gpu']))
    assert len(waves)==160 and len(set(r['root_key'] for w in waves for r in w['slots']))==640
    payload=dict(waves=waves,repeat=REPEATS,roots=640,noise_sha256=NOISE,source={k:manifest[k] for k in files},
        indexing='R17 source wave = 16*(w//4)+12+w%4. Episode in this native split is the native root index, never an official initial state.',
        native_signature=arch['collection_signature'],mothers=mothers)
    payload['signature']=canonical(payload)
    path=D/'plans/dev.json'
    if readonly:assert read(path)==payload
    else:atomic(path,payload)
    evidence=dict(**verified,dev_roots=640,dev_waves=len(waves),hashes=640,plan_sha256=digest(path),
        source_signature=payload['signature'],runtime_checks='Native reset, canonical physics and RNG, camera, state and input checks before first dispatch')
    if readonly:assert read(D/'checks/dev_roots.json')==evidence
    else:atomic(D/'checks/dev_roots.json',evidence)
    print('PASS dev manifest and native layout exclusion',evidence,flush=True)

@lru_cache(None)
def native_plan(stage):
    assert stage in NATIVE
    name='independent' if stage=='independent' else 'dev'
    path=D/f'plans/{name}.json'
    p=read(path)
    assert p['signature']==canonical({k:v for k,v in p.items() if k!='signature'})
    assert p['noise_sha256']==NOISE
    assert p['roots']==4*len(p['waves']) and all(w['wave']==k for k,w in enumerate(p['waves']))
    if name=='dev':
        ev=read(D/'checks/dev_roots.json')
        assert ev['status']=='PASS' and ev['plan_sha256']==digest(path) and ev['collisions']==0
        assert p['repeat']==REPEATS and len(p['waves'])==160
    return p

def independent_key(split,suite,tid,index,attempt):
    from rootutil17 import ctor,sig
    assert split=='independent'
    k=sig([21272,split,suite,tid,index,attempt])
    return dict(root_key=k,split=split,suite=suite,task_id=tid,root_index=index,attempt=attempt,
                seed=int(k[:8],16),constructor_seed=ctor(suite,tid),slot=index%4,limit=MAX_STEPS[suite])

def simulate(pipe,i,parent):
    follow_parent(parent)
    rendering()
    from env17 import Sim
    from collect17 import hashes
    sim=Sim()
    try:
        while True:
            slot=pipe.recv()
            if slot is None:return
            root=slot['native_root']
            assert slot['slot']==i==root['slot']
            assert root['root_key']==slot['root_key'] and slot['split']==root['split'] in ('dev','independent')
            t0=time.perf_counter_ns()
            if slot['split']=='independent':
                from unittest.mock import patch
                with patch('env17.key',independent_key):
                    obs=sim.reset(root)
            else:obs=sim.reset(root)
            start=time.perf_counter_ns()
            full=sim.state()
            initial=sim.stable.tolist()
            assert root['stable_sha256']==raw_sha(initial,'<f8')
            seen=dict(**hashes(obs),state=full,noise_sha256=NOISE)
            if 'first_reference' in slot:
                assert seen==slot['first_reference'],('initial native observation drift',slot['root_key'])
            commands=[];a=[];b=[]
            while True:
                assert sim.steps==obs['physical_step']==8*len(a)
                a.append(time.perf_counter_ns())
                pipe.send(('obs',obs))
                actions=pipe.recv()
                b.append(time.perf_counter_ns())
                assert actions.shape==(8,7) and actions.dtype==np.float32 and np.isfinite(actions).all()
                for cmd in actions:
                    obs,success=sim.step(cmd)
                    commands.append(cmd.tolist())
                    if success or sim.steps==sim.limit:break
                if success or sim.steps==sim.limit:
                    end=time.perf_counter_ns()
                    assert len(commands)==sim.steps
                    pipe.send(('end',dict(initial_state=initial,initial_state_sha256=root['stable_sha256'],
                        initial_canonical_sha256=full,initial_camera_sha256=seen['cameras'],end_state=sim.state(),
                        commands=commands,steps=sim.steps,action_sha256=raw_sha(commands),success=bool(success),
                        terminal='success' if success else 'timeout',request_ms=[(v-u)*1e-6 for u,v in zip(a,b,strict=True)],
                        wall_s=(end-t0)*1e-9,reset_start_ns=t0,start_ns=start,end_ns=end,
                        request_start_ns=a,request_end_ns=b,episode_s=(end-start)*1e-9,planning_s=(sum(b)-sum(a))*1e-9)))
                    break
    except BaseException:
        try:pipe.send(('error',traceback.format_exc()))
        finally:raise
    finally:
        sim.close()
        pipe.close()

def render_gpus(default):
    value=os.environ.get('R21B_EGL_GPUS','')
    ids=[int(v) for v in value.split(',')] if value else [default]*4
    assert len(ids)==4 and all(g in range(8) for g in ids)
    return ids

def start_slot(pipe,i,parent,g,native):
    # One process owns exactly one GL context for the life of this worker.
    # No GPU tensors cross this pipe. Both backends check the active GL UUID.
    follow_parent(parent)
    from devices import env_for
    env=env_for([g])
    for k in ('CUDA_VISIBLE_DEVICES','R08_GPU','MUJOCO_EGL_DEVICE_ID'):
        os.environ[k]=env[k]
    if native:
        simulate(pipe,i,parent)
    else:
        from eval17 import simulate as official
        official(pipe,i,parent)

@contextmanager
def clients(journal,native=True,gpus=None):
    ctx=mp.get_context('spawn')
    pipes=[];procs=[]
    if gpus is None:gpus=render_gpus(int(os.environ['R08_GPU']))
    try:
        for i in range(4):
            a,b=ctx.Pipe()
            p=ctx.Process(target=start_slot,args=(b,i,os.getpid(),gpus[i],native))
            p.start();b.close()
            pipes.append(a);procs.append(p)
            journal.event('client_spawn',slot=i,child_pid=p.pid,egl_gpu=gpus[i])
        yield pipes,procs
        for pipe in pipes:pipe.send(None)
        for p in procs:
            p.join(120)
            if p.exitcode is not None and p.exitcode<0:raise EOFError('native slot terminated')
            assert p.exitcode==0
    except BaseException as exc:
        if classify_slot_error(exc,procs,journal):raise SystemExit(75) from exc
        raise
    finally:
        for pipe in pipes:pipe.close()
        for p in procs:
            if p.is_alive():
                p.terminate();p.join(20)
                if p.is_alive():p.kill()
            p.join()
        journal.event('clients_closed',exit_codes=[p.exitcode for p in procs])

if __name__=='__main__':prepare('--readonly' in sys.argv)
