"""CPU-only regression on generated arrays. No LIBERO input, simulator, model or published file."""
import csv
import io
import time
from collections import Counter
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch, mock_open

import numpy as np
import torch

import aggregate21 as ag
import eval21 as ev
import report21 as rep

RESULTS={}
NOISE=torch.zeros(4,8,7)
MOCK_SHA=ev.raw_sha(NOISE[0].numpy())
CASES=ev.CASES
COUNTS=[3333,3334,3333]
POLICY_IDS=set()
NOW=time.perf_counter_ns

def signature(case):
    return dict(case=case,K=4,N=2,counts=COUNTS,eta=0.,deployment_sha256='1'*64,
        signature_sha256=case,noise_sha256=MOCK_SHA,env_seed=42,noise_seed=42)

class Pipe:
    """Synchronous stand-in. Each slot runs a different number of requests, with no refill."""
    def send(self,payload):
        if isinstance(payload,dict):
            self.slot=payload['slot']
            self.n=(3,1,4,2)[self.slot]
            self.actions=[]; self.a=[]; self.b=[]; self.t=NOW()
        else:
            self.actions.extend(payload.tolist()); self.b.append(NOW())
    def poll(self,timeout):return True
    def recv(self):
        if len(self.b)<self.n:
            self.a.append(NOW())
            return 'obs',dict(physical_step=8*len(self.b))
        stop=NOW()
        return 'end',dict(initial_state=[.0],initial_state_sha256=ev.raw_sha([.0],'<f8'),
            commands=self.actions,steps=len(self.actions),action_sha256=ev.raw_sha(self.actions),
            success=True,terminal='success',request_ms=[(b-a)*1.e-6 for a,b in zip(self.a,self.b)],
            wall_s=(stop-self.t)*1.e-9,reset_start_ns=self.t-1,start_ns=self.t,end_ns=stop,
            request_start_ns=self.a,request_end_ns=self.b,episode_s=(stop-self.t)*1.e-9,
            planning_s=(sum(self.b)-sum(self.a))*1.e-9)

class Server:
    def __init__(self,w):
        self.policy=SimpleNamespace(force=None,active=None,timer=None,noise=NOISE,budget=SimpleNamespace(counts=COUNTS,eta=0.))
        self.w=w
    def predict_batch(self,inputs,clients):
        live=[c.session_id for c in clients]
        p=self.policy; p.receipts={}
        out=[]
        for obs,i in zip(inputs,live):
            j=obs['physical_step']//8
            u=(self.w+i+j)%20+1
            g=1. if (self.w//20+i+j)%2 else -1.
            # Include all-way and Fast/Slow ties, strict positive checks, and partially active waves.
            scene=(self.w//40+i+j)%4
            f,t,q=((1.,1.,42),(2.,2.,39),(1.,2.,45),(0.,0.,42))[scene]
            if scene==0:g=1.
            tier=q if p.override is None else p.override[i]
            idx={39:u+20,42:u if g>0 else 0,45:u+40}[tier]
            if p.case=='Adaptive' and tier==42 and idx==0:assert g<0
            POLICY_IDS.add(idx)
            path=ev.LOGICAL21[idx]
            p.receipts[i]=dict(gate=g,accepted=g>0,proposal=u,U=list(ev.PATHS[u]),score=1.,gap=0.,
                q39=f,q42=max(g,0.),q45=t,adaptive=q,budget=tier,id=idx,logical_calls=tier,
                steps_slots=path,last_depth=len(path[1]))
        p.batch_slots=[sorted(set().union(*(r['steps_slots'][n] for r in p.receipts.values()))) for n in (0,1)]
        p.calls=[(s,ev.PHYS[s]) for s in sum(p.batch_slots,[])]
        for i,r in p.receipts.items():
            r.update(batch_slots=p.batch_slots,physical_calls=len(p.calls))
            self.traces[self.sessions[i]].append(dict(**r,active_slots=live,slot=i,inference_batch=4,
                K=4,H=8,E=8,N=2,video_depth=30,action_blocks=r['budget'],input_sha256='3'*64,
                proprio_sha256='4'*64,normalized_sha256='5'*64,raw_plan_sha256='6'*64,rgb_sha256='7'*64))
            out.append(dict(actions=np.zeros((8,7),np.float32)))
        return out

def wave(stage,case,w,meta):
    b=ev.P['waves'][w];top=ev.P['topology'][b['worker']]
    rows=ev.execute(Server(w),meta,top,b,[Pipe() for _ in range(4)])
    return dict(rows=rows,execution=dict(physical=top),reserved_GiB=1.,wave_s=1.)

def test():
    # Test the failure path, too.
    r=wave('formal','Adaptive',0,signature('Adaptive'))['rows']
    r[0]['call_trace'][0]['physical_calls']+=1
    try:ev.validate_dynamic(r,signature('Adaptive'),ev.P['waves'][0],ev.P['topology'][0])
    except AssertionError:pass
    else:raise AssertionError('corrupted B4 count passed')
    class Folder:
        def glob(self,pat):return [target('formal','Adaptive',w) for w in range(500)]
    def target(st,k,w):
        return SimpleNamespace(name=f'wave_{w:03d}.json',parent=Folder(),relative_to=lambda d: f'{k}/{w}.json')
    fake=[]
    for w,b in enumerate(ev.P['waves']):
        for row in b['slots']:
            fake.append(dict(**row,wave=w,success=True,env_seed=42,noise_seed=42,noise_sha256=MOCK_SHA,
                first_frame_sha256='7'*64,initial_state_sha256=ev.raw_sha([.0],'<f8'),
                input_sha256='3'*64,proprio_sha256='4'*64))
    h={k:dict(verified=2000,cost=(60 if k=='F60' else 42),success=2000,long=500,
        batches=2000,physical=84000,requests=5000,rows_sha256='mock') for k in ag.EXPECTED}
    def read(path):
        if path.name=='eval_tasks.json':
            return dict(status='PASS',tasks=[dict(suite=s,task=t,language='mock') for s in ag.SUITES for t in range(10)])
        if path.name=='history.json':return h
        return fake
    def write(path,data,readonly):
        assert path.name not in RESULTS
        RESULTS[path.name]=data
    def digest(path):return ev.P['tasks_sha256'] if path.name=='eval_tasks.json' else 'mock'
    with patch.object(ag,'target',target),patch.multiple(ag,signature=signature,checked=wave,read=read,digest=digest,
                write=write,audit_repeat=lambda a:dict(excluded=128)):
        with redirect_stdout(io.StringIO()):result=ag.build()
    assert not result['pair_gaps'] and len(result['pairs'])==10
    assert len(RESULTS)==9 and RESULTS['waves_audit.json']['episodes']==4000
    assert len(RESULTS['tasks.csv'].splitlines())==41
    assert len(RESULTS['episodes.csv'].splitlines())==4001
    assert len(RESULTS['requests.csv'].splitlines())==10001
    assert len(RESULTS['batches.csv'].splitlines())==4001
    assert {z['net'] for z in result['pairs']}=={0}
    assert all(result[k]['slot_utilization']==.625 for k in CASES)
    assert set(range(61))==POLICY_IDS
    fk=dict(nonzero=1,positive=1,negative=0,ties=1,nonzero_roots=1,positive_roots=1,negative_roots=0)
    ss=dict(anchors=2,roots=1,branches=4,**{k:fk for k in ('B_A','F_A','S_A','F_42','S_42')},
            **{k:dict(anchors=1,roots=1) for k in ('any_new_vs_A','any_new_vs_42','new_only','disagreement','all_fail','all_success')})
    labels=dict(train=ss,dev=ss,anchors=4,quality=dict(smoke_null=0,smoke_B=0,reviewed_suffix=0,suffix_tasks=0,mismatches=0))
    fit=dict(diagnostics={'train':dict(max_abs=[0.,0.],fp64_vs_fp32_flips=0,fp32_ties=0)})
    dep=dict(eta=0.,dev_mean=42.,proportions=[.3,.4,.3],counts=COUNTS,dev_constant=False,signature='mock',router_sha256='mock')
    data={k:dict(gain_A=0.,gain_42=0.) for k in ('P42','Proposal','Fast39','R17','Slow45','Adaptive','ShuffleExpected',
                                               'ShuffleDeckExpected','Oracle3','Oracle4')}
    offline={k:dict(root=data,request=data) for k in ('train','dev')}
    names=rep.NAMES+rep.FORCED
    perf=dict(n=120,mean_ms=1.,p50_ms=1.,p95_ms=2.,mean_ci95_ms=[0.,2.],ratio=1.,ratio_ci95=[1.,1.])
    tier={'39':{'n':0},'42':dict(perf,extra_F60=perf,extra_R17=perf),'45':{'n':0}}
    lat=dict(status='PASS',uuid='mock',cases={k:perf for k in names},extra={k:{r:perf for r in names} for k in names},
            by_tier={k:tier for k in CASES})
    with patch('pathlib.Path.open',mock_open(read_data='case,source,module,mean_ms\nAdaptive,aggregate,route_ms,0.1\n')):
        for v in (None,lat):
            text=rep.render(result,v,dict(total=0.,by_stage=dict(mock=0.)),dep,labels,fit,offline).decode()
            assert ('B1_PENDING' in text)==(v is None)
            assert all(x in text for x in ('Adaptive','Shuffle','R17','BS2-42','F60','P42','mock'))
    print('PASS in-memory synthetic wave execution, B4 masking checks, Shuffle reconstruction,',
          'paired statistics, task/episode/request/batch tables, both report states.')

if __name__=='__main__':
    assert __debug__
    test()
