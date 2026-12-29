"""R21B fixed-slot native development, disjoint cold checks, and official LIBERO evaluation."""
import hashlib
import json
import math
import os
import signal
import sys
import time
import traceback
from types import SimpleNamespace

import numpy as np

from evalproto import (D, P, W, MAX_STEPS, PHYS, PATHS, LOGS, OFFICIAL_STATS_SHA, STATS,
                       atomic, digest, read, canonical, raw_sha, validate, key, require, rendering,
                       occupancy, now, noise_hash)
from eval17 import follow_parent, controlled_exit, Journal, make_server
from paths21 import LOGICAL21

from simb import REPEATS, NATIVE, NOISE, native_plan, clients, render_gpus
import re
CASES=('Adaptive','Shuffle')
STAGES=(*NATIVE,'formal')

def wave_at(stage,w):
    assert stage in STAGES
    waves=P['waves'] if stage=='formal' else native_plan(stage)['waves']
    assert w in range(len(waves)) and waves[w]['wave']==w
    if stage.startswith('repeat'):assert w in REPEATS
    return waves[w]

def target(stage,case,w):
    assert re.fullmatch(r'[A-Za-z0-9_+.-]+',case) and case not in ('.','..')
    assert stage in STAGES and (stage in ('dev','independent') or case in CASES)
    wave_at(stage,w)
    root=D/'recordings' if stage=='formal' else D/stage if stage in ('dev','independent') else D/'checks/repeat'/stage
    return root/case/f'wave_{w:03d}.json'

def signature(case,stage='formal'):
    from bundle import spec
    assert stage in STAGES and (stage in ('dev','independent') or case in CASES)
    bundle=spec(case)
    prior=read(D.parent/'R17/plans/eval.json')
    assert prior['stats_sha256']==OFFICIAL_STATS_SHA and prior['protocol_sha256']==W['protocol_sha256']
    assert prior['noise_sha256']==NOISE
    assert prior['router_sha256']==digest(D.parent/'R17/weights/router.pt')=='2730346011507da938bdc8f0371e5ee36c2c1e2346267a61284f465332eeed77'
    counts=list(bundle['counts'])
    assert len(counts)==3 and sum(counts)==10000 and min(counts)>=0
    files={f:digest(D.parent/f) for f in (
        'R21B/src/evalb.py','R21B/src/simb.py','R21B/src/evalproto.py','R21B/src/paths21.py',
        'R21B/src/dynamicb.py','R21B/src/budget21.py','R21B/src/dynamic21.py','R21B/env.sh',
        'R17/src/eval17.py','R17/src/env17.py','R17/src/rootutil17.py','R17/src/collect17.py',
        'R17/src/dynamic17.py','R16/src/model16.py','R16/src/dynamic16.py','R15/src/labels_features.py',
        'R14A_F5/src/paths14.py','R14C/src/paths14b.py','R10F/src/inference.py','R10F/src/protocol09.py',
        'R10F/src/fullbench.py','R10F/src/adapter/harness.py','R10F/src/adapter/eval_libero.py',
        'R10F/src/adapter/rendering.py')}
    native=stage in NATIVE
    schedule=native_plan(stage)['signature'] if native else W['protocol_sha256']
    result=dict(prior,case=case,action_blocks=[39,42,45],code_sha256=canonical(files),
              router_sha256=bundle['router_sha256'],parent_router_sha256=prior['router_sha256'],
              slots_sha256=canonical(LOGICAL21),eta=float(bundle['eta']),counts=counts,
              deployment=bundle['signature'],deployment_sha256=canonical(bundle),
              schedule_sha256=schedule,split_name=('dev' if stage.startswith('repeat') else stage),
              env_seed='native_root.seed' if native else 42)
    del result['signature_sha256']
    return dict(result,signature_sha256=canonical(result))

def stream_key(row):
    return row['root_key'] if 'root_key' in row else '/'.join(map(str,key(row)))

def shuffled(row,counts):
    # Independent construction, including the stable byte representation of the episode key.
    payload=json.dumps([21042,stream_key(row)],separators=(',',':')).encode()
    rng=np.random.Generator(np.random.PCG64(int(hashlib.sha256(payload).hexdigest(),16)))
    return rng.permutation(np.repeat([39,42,45],counts))

def validate_dynamic(rows,meta,wave,top):
    validate(rows,meta,wave,top)
    eta=np.float32(meta['eta'])
    assert math.isfinite(eta) and float(eta)==meta['eta']
    for i,r in enumerate(rows):
        if 'native_root' in r:
            root=r['native_root']
            assert root['slot']==i and root['seed']==r['initial_seed'] and root['split']==meta['split_name']==r['split']
            assert root['root_key']==r['root_key'] and root['stable_sha256']==r['initial_state_sha256']
            assert r['episode']==root['root_index']==r['root_index']
            seen=dict(state=r['initial_canonical_sha256'],cameras=r['initial_camera_sha256'],noise_sha256=r['noise_sha256'],
                      input_sha256=r['input_sha256'][0],rgb_sha256=r['first_frame_sha256'],proprio_sha256=r['proprio_sha256'][0])
            if r['split']=='dev':assert seen==r['first_reference']
            assert len(r['end_state'])==64
        n=r['requests']
        for k in ('input_sha256','normalized_sha256','proprio_sha256','raw_plan_sha256'):
            assert len(r[k])==n and all(len(h)==64 for h in r[k])
        assert len(r['call_trace'])==n and len(r['request_start_ns'])==n
        assert 0<r['reset_start_ns']<r['start_ns']<r['end_ns']
        assert r['episode_s']==(r['end_ns']-r['start_ns'])*1.e-9
        assert math.isclose(r['planning_s'],sum(r['request_ms'])*.001,abs_tol=1.e-10)
        assert r['wall_s']+1.e-6>=r['episode_s']>=r['planning_s']>0
        choices=shuffled(r,r['counts']) if r['case']=='Shuffle' else None
        prev=r['start_ns']
        for j,(a,b,c,e,ms) in enumerate(zip(*(r[k] for k in
                ('request_start_ns','service_start_ns','service_end_ns','request_end_ns','batch_ms')),strict=True)):
            assert prev<=a<=b<c<=e<=r['end_ns'] and (c-b)*1.e-6==ms and (e-a)*1.e-6==r['request_ms'][j]
            prev=e
            t=r['call_trace'][j]
            g=t['gate']
            assert 1<=t['proposal']<=20 and t['accepted']==(g>0)
            assert all(math.isfinite(t[k]) for k in ('score','gap','gate','q39','q42','q45'))
            if r['case']=='R21':assert t['q42']==max(0,g)
            if r['case']=='R17':assert t['budget']==42 and t['q42']==0 and t['q39']==t['q45']==-1
            scores=[t['q42'],np.float32(t['q39'])+eta,np.float32(t['q45'])-eta]
            assert np.isfinite(scores).all()
            adaptive=[42,39,45][int(np.argmax(scores))]
            budget=adaptive if choices is None else int(choices[j])
            assert t['adaptive']==adaptive and t['budget']==t['logical_calls']==budget
            u=list(PATHS[t['proposal']])
            v=[k for k in range(1,7) if k not in u]
            assert t['U']==u
            A=u if budget==45 or (budget==42 and g>0) else []
            B=v if budget==39 or (budget==42 and g>0) else list(range(1,7))
            idx=(t['proposal'] if g>0 else 0) if budget==42 else t['proposal']+(20 if budget==39 else 40)
            ref=[[0,1,2]+[k+2 for k in A]+list(range(21,30)), [0,1,2]+[k+2 for k in B]+list(range(9,30))]
            assert t['id']==idx and t['steps_slots']==ref==LOGICAL21[idx]
            assert t['last_depth']==len(ref[1]) and 36+len(A)+len(B)==budget
            active=r['active_slots'][j]
            batch=[sorted(set().union(*(rows[z]['call_trace'][j]['steps_slots'][k] for z in active))) for k in range(2)]
            union=36+sum(3<=s<=8 for step in batch for s in step)
            assert t['batch_slots']==batch and 39<=t['physical_calls']==sum(map(len,batch))==union<=48
            assert all(b==rows[z]['service_start_ns'][j] and c==rows[z]['service_end_ns'][j] for z in active)

def checked(stage,case,w,meta=None):
    x=read(target(stage,case,w))
    rows=x['rows']
    assert x['sha256']==canonical(rows)
    wave=wave_at(stage,w)
    top=P['topology'][wave['worker']]
    a=x['execution']
    phys=a['physical']
    m=signature(case,stage) if meta is None else meta
    assert m['case']==case and a['signature']==m and a['stage']==stage and a['topology']==top
    assert phys==P['topology'][phys['gpu']]
    assert len(a['render_cards'])==4 and all(g==P['topology'][g['gpu']] for g in a['render_cards'])
    card=D/f"checks/{case}/gpu{phys['gpu']}.json"
    cert=read(card)
    assert a['cross_sha256']==digest(card) and cert['status']=='PASS' and cert['device']==phys
    assert cert['signature']==m['deployment'] and cert['anchor_sha256']==digest(D/f'checks/{case}/anchor.json') and cert['case']==case
    assert all(row['physical']==phys for row in rows)
    assert x['wave_s']==(x['end_unix_ns']-x['start_unix_ns'])*1.e-9>0
    validate_dynamic(rows,m,wave,top)
    return x

def comparable(rows):
    ignore={'physical','reset_start_ns','service_start_ns','service_end_ns','request_ms','batch_ms',
            'wall_s','start_ns','end_ns','episode_s','planning_s','request_start_ns','request_end_ns'}
    return canonical([{k:v for k,v in r.items() if k not in ignore} for r in rows])

def audit_repeat(readonly=False):
    records=[]; pids=[set(),set()]
    for case in CASES:
        m=signature(case,'repeatA')
        assert m==signature(case,'repeatB')
        for w in REPEATS:
            x,y=[checked(st,case,w,m) for st in ('repeatA','repeatB')]
            assert comparable(x['rows'])==comparable(y['rows']),('cold restart divergence',case,w)
            for j,v in enumerate((x,y)):
                a=v['execution']; pids[j].add(a['worker_pid']);pids[j].update(a['clients'])
            records.append(dict(case=case,wave=w,sha256=comparable(x['rows']),
                files=[digest(target(st,case,w)) for st in ('repeatA','repeatB')],
                gpu=[v['execution']['physical']['gpu'] for v in (x,y)],
                early=any(z['success'] and z['steps']<MAX_STEPS[z['suite']] for z in x['rows']),
                padding=any(len(v)<4 for z in x['rows'] for v in z['active_slots'])))
    assert not pids[0]&pids[1]
    assert all(any(x[k] and x['case']==case for x in records) for k in ('early','padding') for case in CASES)
    report=dict(status='PASS',differences=0,excluded=8*len(records),deployment={k:signature(k,'repeatA')['deployment'] for k in CASES},
           independent_pids=[sorted(x) for x in pids],waves=records,anchor={k:digest(D/f'checks/{k}/anchor.json') for k in CASES})
    if readonly:assert read(D/'checks/repeat.json')==report
    else:atomic(D/'checks/repeat.json',report)
    print('R21B native cold repeats verified',len(records),report['excluded'],flush=True)
    return report

def execute(server,meta,top,wave,pipes,on_first=None,sync=None,journal=None):
    from budget21 import deck
    slots=wave['slots']
    policy=server.policy
    assert policy.case==meta['case']
    assert policy.force is policy.active is policy.timer is None
    shuffles=None
    if policy.case=='Shuffle':
        shuffles=[deck(stream_key(s),meta['counts']) for s in slots]
    rows=[dict(**meta,**top,**s,wave=wave['wave'],plans=[],batch_ms=[],call_trace=[],service_start_ns=[],service_end_ns=[]) for s in slots]
    server.sessions={i:key(s) for i,s in enumerate(slots)}
    server.policy.slots={k:i for i,k in server.sessions.items()}
    server.traces={k:[] for k in server.sessions.values()}
    for pipe,s in zip(pipes,slots,strict=True): pipe.send(s)
    pending=list(range(4))
    j=0
    while pending:
        live,inputs=[],[]
        if journal: journal.event('waiting',plan=j,pending=pending)
        for i in pending:
            if not pipes[i].poll(1500): raise TimeoutError(f"slot {i} timed out at plan {j}")
            event,data=pipes[i].recv()
            if event=='end':
                assert j>0
                rows[i].update(data)
                if journal: journal.event('slot_end',slot=i,steps=data['steps'],terminal=data['terminal'],
                                          action_sha256=data['action_sha256'])
                continue
            if event=='error': raise RuntimeError(data)
            assert event=='obs' and data['physical_step']==j*8
            inputs.append(data)
            live.append(i)
        if not live: break
        if j==0:
            assert live==[0,1,2,3]
            if on_first: on_first(inputs)
        if sync: sync()

        t0=time.perf_counter_ns()
        policy.override=None if shuffles is None else [int(shuffles[i][j]) if i in live else 42 for i in range(4)]
        outputs=server.predict_batch(inputs,[SimpleNamespace(session_id=i) for i in live])
        policy.override=None
        if sync: sync()
        t1=time.perf_counter_ns()
        ms=(t1-t0)*1.e-6
        # The executed initial tensor, including padding, must match the historical draw.
        noise=policy.noise.detach().cpu().numpy()
        assert noise.shape==(4,8,7) and noise.dtype==np.float32
        assert all(raw_sha(z)==meta['noise_sha256'] for z in noise)
        # No module hooks in scoring. Use executed slot receipts returned by the policy.
        record=server.policy.receipts
        assert sorted(record)==live
        assert server.policy.calls==[(k,PHYS[k]) for k in sum(server.policy.batch_slots,[])]
        for i,out in zip(live,outputs,strict=True):
            event=server.traces[server.sessions[i]][-1]
            assert event['active_slots']==live and event['slot']==i and event['inference_batch']==4
            assert (event['K'],event['H'],event['E'],event['N'])==(meta['K'],8,8,meta['N'])
            assert (event['video_depth'],event['action_blocks'])==(30,record[i]['logical_calls'])
            assert all(event[k]==v for k,v in record[i].items())
            rows[i]['service_start_ns'].append(t0)
            rows[i]['service_end_ns'].append(t1)
            rows[i]['plans'].append(out['actions'].tolist())
            rows[i]['batch_ms'].append(ms)
            rows[i]['call_trace'].append(record[i])
            pipes[i].send(out['actions'])
        if journal: journal.event('dispatched',plan=j,active=live,call_trace=record,batch_ms=ms,
                         hashes=[raw_sha(x['actions']) for x in outputs])
        pending=live
        j+=1
    for i,row in enumerate(rows):
        trace=server.traces[server.sessions[i]]
        for field in ('input_sha256','proprio_sha256','normalized_sha256','raw_plan_sha256','rgb_sha256','active_slots'):
            row[field]=[r[field] for r in trace]
        row['first_frame_sha256']=row['rgb_sha256'][0]
        row['requests']=len(trace)
        row['plan_sha256']=[raw_sha(p) for p in row['plans']]
    validate_dynamic(rows,meta,wave,top)

    return rows


def run(stage,attempt,parent,fd,initial_case=None):
    from multiprocessing.connection import Connection
    assert stage in STAGES
    signal.signal(signal.SIGTERM,controlled_exit)
    follow_parent(int(parent))
    g=int(os.environ['R08_GPU'])
    control=Connection(int(fd))
    journal=Journal(LOGS/'R21B'/stage/attempt/str(os.getpid()),g)
    physical=P['topology'][g]
    before=occupancy(g)
    gpus=render_gpus(g)
    placements=[P['topology'][i] for i in gpus]
    journal.event('admission',placement=physical,before=before,render_cards=placements)
    if before.get('available_mib',0)<(10600 if g in gpus else 9500):raise SystemExit(75)
    import torch
    require(g)
    rendering()
    from dynamicb import Dynamic
    from checkb import certify
    from paths14b import WEIGHT
    from vla_eval.protocol.numpy_codec import set_image_format
    set_image_format('raw')
    initial_case=initial_case or ('R17' if stage in ('dev','independent') else 'Adaptive')
    ref=signature(initial_case,stage)
    if stage=='formal':
        repeat=read(D/'checks/repeat.json')
        assert repeat['status']=='PASS' and repeat['deployment']=={k:signature(k,'formal')['deployment'] for k in CASES}
        assert all(item['files']==[digest(target(st,item['case'],item['wave'])) for st in ('repeatA','repeatB')] for item in repeat['waves'])
    assert digest(WEIGHT)==ref['model_sha256'] and digest(STATS)==ref['stats_sha256']
    assert noise_hash(42)==ref['noise_sha256'] and torch.cuda.device_count()==1
    assert not torch.backends.cuda.matmul.allow_tf32
    policy=Dynamic(initial_case)
    signatures={};certs={}
    def activate(case):
        if policy.case!=case:policy.switch(case)
        assert policy.case==case
        m=signature(case,stage)
        if case not in signatures:
            card=certify(policy,stage,g)
            assert read(card)['signature']==m['deployment']
            certs[case]=digest(card)
            signatures[case]=m
        assert signatures[case]==m and policy.force is None and policy.override is None
        return m
    activate(initial_case)
    server=make_server(policy)
    with clients(journal,stage in NATIVE,gpus) as (pipes,procs):
        info=dict(worker_pid=os.getpid(),attempt=attempt,stage=stage,physical=physical,
                  clients=[proc.pid for proc in procs],render_cards=placements,device=torch.cuda.get_device_name(),torch=str(torch.__version__),
                  started=now(),before=before)
        control.send(-2)
        while True:
            job=control.recv()
            if job==-1:break
            case,w=job
            path=target(stage,case,w)
            assert not path.exists()
            meta=activate(case)
            wave=wave_at(stage,w)
            top=P['topology'][wave['worker']]
            journal.state.update(case=case)
            journal.event('wave_start',wave=w,logical=top,physical=physical)
            start=time.time_ns()
            rows=execute(server,meta,top,wave,pipes,None,torch.cuda.synchronize,journal)
            for row in rows:row['physical']=physical
            finish=time.time_ns()
            x=dict(rows=rows,sha256=canonical(rows),execution=dict(info,topology=top,signature=meta,cross_sha256=certs[case]),end=now(),
              start_unix_ns=start,end_unix_ns=finish,wave_s=(finish-start)*1.e-9,
              peak_GiB=torch.cuda.max_memory_allocated()/2**30,reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
              memory_free_MiB=torch.cuda.mem_get_info()[0]//2**20)
            atomic(path,x)
            checked(stage,case,w,meta)
            print(now(),'committed',stage,case,w,x['sha256'],x['wave_s'],'seconds',flush=True)
            journal.event('committed',wave=w,sha256=x['sha256'],free=x['memory_free_MiB'])
            control.send((case,w))
    control.close()

if __name__=='__main__':
    if sys.argv[1]=='audit_repeat':
        audit_repeat('--readonly' in sys.argv)
        sys.exit(0)
    try:run(*sys.argv[1:])
    except (BlockingIOError,TimeoutError):
        traceback.print_exc()
        raise SystemExit(75)
    except RuntimeError as e:
        if any(k in str(e).lower() for k in ('out of memory','egl_bad_alloc','egl_not_initialized')):
            traceback.print_exc()
            raise SystemExit(75)
        raise
