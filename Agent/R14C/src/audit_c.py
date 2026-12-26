"""Independent CPU audit, outside the policy, server, queue and publication code.

Usage after a group is published: python src/audit_c.py BS5-90
Omit the argument to verify both groups and their shared initial conditions.
An interrupted job is never resumed by this command.
"""
import argparse, datetime, fcntl, hashlib, itertools, json, math, os, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from common import read, canonical, digest, STATS, VAE
import step0c

ROOT=Path(__file__).resolve().parents[1]
B=ROOT.parent/'R14B'
F=ROOT.parent/'R10F'
C=ROOT/'checks'
PL=ROOT/'plans'
RES=ROOT/'results'
DEST=C/'audit_c.json'
assert __debug__ and ROOT.name=='R14C' and Path.cwd()==ROOT
sys.path.append(str(B/'src'))
import rev_raw as old
assert old.OUT==B
from rev_raw import check_fields as fields, identity, sigrows
POLICY='4ac36efa7eeaf9484de37222da48a8df58b44e43911896ab2f6c84eb78feb696'
NOISE='4003f7dd8a18b6232d37d926d88271271de8468ef5b0a15fd1fca19101fdf394'
CASES=('BS5-90','BS2-42')
STAGES=('repeatA','repeatB','formal')
REPEAT=list(range(0,496,62))
SUITES=('libero_spatial','libero_object','libero_goal','libero_10')
P=read(PL/'waves.json')['protocol']
FROZEN=read(PL/'frozen.json')
STATS_SHA='d5ad351eb3272f416d34082e8af5483ba1118ceca355a37d9f268fdb269fb3e4'
FULL=set(itertools.product(SUITES,range(10),range(50)))
ATTEST=read(C/'protocol.json')
PHYS=list(range(3))+list(range(3,9))*4+[9,10,11]
PRE=[0,1,2]
TAIL=list(range(21,30))
PATHS={'BS5-90':[PRE+TAIL,PRE+TAIL,PRE+[9,10,11]+TAIL,PRE+list(range(12,30)),list(range(30))],
       'BS2-42':[PRE+[3,4,5]+TAIL,PRE+list(range(6,30))]}
MASKS={'BS5-90':['D12','D12','R2A','R2B','D30'],'BS2-42':['R1A','R1B']}


def manifest():
    for name in ('paths','comparisons','frozen'):
        assert digest(PL/f'{name}.json')==(PL/f'{name}.sha256').read_text().split()[0]
    for rel,h in FROZEN['versions'].items(): assert digest(ROOT/rel)==h,rel
    fields(FROZEN,status='FROZEN',task='R14C',formal=list(CASES),step=10850,stats_sha256=STATS_SHA)
    assert read(PL/'comparisons.json')['formal']==list(CASES)
    assert read(C/'step0.json')['status']=='PASS'
    assert ATTEST==read(B/'checks/protocol.json') and ATTEST['status']=='PASS'
    assert P==old.P and canonical(P)==ATTEST['spec']['protocol_sha256']==FROZEN['protocol_sha256']
    assert canonical(P['topology'])==ATTEST['spec']['topology_sha256']
    assert digest(PL/'waves.json')==ATTEST['waves_sha256']==digest(B/'plans/waves.json')
    fields(P,H=8,E=8,batch=4,visual=30,trials=50,action_dim=7,env_seed=42,settling=30,
           weights='fp32',amp='bf16',normalization='min/max',stats=STATS_SHA,gpu_graph=False,
           repeat=REPEAT,horizon_limits=dict(zip(SUITES,[400,400,400,700])),
           commit='a7d3f9d7f2beee0e834ed713ed0496be55cc6fd8')
    assert len(P['waves'])==500
    assert [w['wave'] for w in P['waves']]==list(range(500))
    assert all([s['slot'] for s in w['slots']]==list(range(4)) for w in P['waves'])
    assert {identity(s) for w in P['waves'] for s in w['slots']}==FULL
    assert {s['suite'] for i in REPEAT for s in P['waves'][i]['slots']}==set(SUITES)
    assert digest(STATS)==STATS_SHA==ATTEST['stats_sha256'] and digest(VAE)==P['vae']
    assert digest(F/'weights/F5_ep5_merged.pt')==POLICY==ATTEST['spec']['model_sha256']
    fields(read(F/'weights/F5_ep5_merged.json'),step=10850,sha256=POLICY)
    assert not {f.parent.name for f in (ROOT/'recordings').glob('*/wave_*.json')}-set(CASES)
    return dict(protocol=canonical(P),frozen=digest(PL/'frozen.json'),audit=digest(__file__),
                r14b_auditor=digest(B/'src/rev_raw.py'),weight=POLICY,stats=STATS_SHA,noise=NOISE)


def specification(case):
    spec=read(RES/case/'spec.json')
    assert spec['signature_sha256']==FROZEN['signatures'][case]==canonical({k:v for k,v in spec.items() if k!='signature_sha256'})
    assert {'src/step0c.py','src/worker14.py','src/paths14b.py','src/proto14.py','env.sh'}<=set(spec['code'])
    for name,h in spec['code'].items():
        assert h==digest((ROOT.parent if name.startswith('R10F/') else ROOT)/name)
    fields(spec,case=case,route=case,model='F5',noise_seed=42,env_seed=42,model_sha256=POLICY,noise_sha256=NOISE,
           lock_sha256=digest(PL/'paths.json'),comparisons_sha256=digest(PL/'comparisons.json'),
           code_sha256=canonical(spec['code']),protocol_sha256=canonical(P),topology_sha256=canonical(P['topology']))
    slots=PATHS[case]
    n=len(slots)
    masks=[[''.join(str(s-i+1) for s in step if i<=s<i+6) for i in (3,9,15,21)] for step in slots]
    grid=np.asarray([(n-i)/n for i in range(n+1)],dtype=np.float32)
    schedule=[dict(t=1000-i*1000/n,d=1/n,dt=float(grid[i+1]-grid[i])) for i in range(n)]
    calls=90 if n==5 else 42
    design=dict(steps_slots=slots,depths=list(map(len,slots)),modes=MASKS[case],masks=masks,schedule=schedule,
                K=[sum(map(bool,step)) for step in masks],N=n,d=1/n,action_blocks=calls)
    assert design==read(PL/'paths.json')[case]
    fields(spec,**design)
    refs=read(B/'plans/paths.json')['P90-B' if n==5 else 'P42']['steps_slots']
    assert Counter(sum(slots,[]))==Counter(sum(refs,[]))
    trace=dict(Kv=4,N=n,d=1/n,H=8,E=8,batch=4,video_depth=30,action_blocks=calls,video_prefills=1,
               velocity_calls=n,video_order=PHYS,action_order=[[PHYS[i] for i in st] for st in slots],steps_slots=slots)
    return spec,trace


def certificates(case):
    step0c.verify(case)
    certs={}
    for f in C.glob(f'path_gpu*_{case}.json'):
        data=read(f)
        g=data['gpu']
        assert f.name==f'path_gpu{g}_{case}.json' and g not in certs
        top=P['topology'][g]
        fields(data['device'],visible=top['uuid'],egl=top['egl'],pci=top['pci'])
        assert data['fixture']==digest(F/'checks/four_suites.pt')
        cross=C/f'gpu{g}.json'
        assert read(cross)['source_sha256']==old.cross_gate(g)
        fields(read(cross),**read(B/'checks'/cross.name))
        for occ in '1234':
            trace=data['traces'][occ][case]
            assert trace['video_ffn']==trace['video_attn']==PHYS and trace['prefills']==1
            for rec,slots in zip(trace['steps'],PATHS[case],strict=True):
                assert slots==rec['slot']==rec['read_k']==rec['read_v']
                assert rec['physical']==rec['ffn']==rec['attn']==[PHYS[i] for i in slots]
                assert rec['round']==['pre' if i<3 else 'coda' if i>=27 else (i-3)//6+1 for i in slots]
        certs[g]=dict(cross_sha256=digest(cross),path_check_file=f.name,path_check_sha256=digest(f))
    return certs


def stage_folder(case,stage):
    return ROOT/'recordings'/case if stage=='formal' else C/'repeat'/case/stage


class Journal:
    """Check starts, assignments, terminal events and all commits, including earlier attempts."""
    def __init__(self,case,stage,spec):
        root=ROOT/'logs'/case/stage
        self.events=defaultdict(list)
        self.assignments=Counter()
        self.starts=defaultdict(list)
        self.commits=defaultdict(list)
        self.sessions={}
        self.workers={}
        self.clients=defaultdict(dict)
        self.failed=[]
        self.hashes={}
        self.missing_acks=[]
        self.missing_assignment_snapshots=[]
        self.allowed=set(range(500) if stage=='formal' else REPEAT)
        for f in sorted(root.glob('*/session.json')):
            rec=read(f)
            fields(rec,case=case,stage=stage,signature=spec)
            assert rec['last']>=rec['start'] and min(rec['net_s'],rec['wait_s'])>=0
            attempt=f.parent.name
            self.sessions[attempt]=rec
            assert set(rec['saved'])<=self.allowed
            for k,worker in rec['workers'].items():self.workers[attempt,int(k)]=worker
            for a in rec['assignments']:
                key=(attempt,a['worker'],a['device'],a['wave'])
                assert key[3] in self.allowed and key[3] not in rec['saved']
                assert self.workers[key[:2]]['gpu']==key[2]
                self.assignments[key]+=1
                assert self.assignments[key]==1,key
            for e in rec['errors']:
                self.failed.append({k:e[k] for k in ('gpu','wave','rc','attempt','time')})
        assert self.sessions
        for f in sorted(root.glob('*/gpu*_events.jsonl')):
            attempt=f.parent.name
            assert attempt in self.sessions
            self.hashes[str(f.relative_to(ROOT))]=digest(f)
            with f.open() as fp:
                for line in fp:
                    if not line.endswith('\n'):break
                    event=json.loads(line)
                    g,pid,w=event['gpu'],event['pid'],event['wave']
                    assert f.name==f'gpu{g}_events.jsonl'
                    key=(attempt,pid,g,w)
                    phase=event['phase']
                    if phase=='client_spawn':
                        self.clients[key[:3]][event['slot']]=event['child_pid']
                    if phase not in ('dispatched','wave_start','committed','slot_end'):continue
                    assert w in self.allowed and w not in self.sessions[attempt]['saved']
                    if phase=='wave_start':self.starts[w].append((event['stamp_ns'],key))
                    if phase=='committed':self.commits[w].append(key)
                    self.events[key].append(event)
        self.records={str(f.relative_to(ROOT)):digest(f) for f in sorted(root.glob('*/session.json'))}

    def check(self,w,x):
        e=x['execution']
        key=(e['attempt'],e['worker_pid'],e['physical']['gpu'],w)
        rows=x['rows']
        events=self.events[key]
        assert events and events[0]['phase']=='wave_start'
        fields(events[0],logical=e['topology'],physical=e['physical'])
        assert [self.clients[key[:3]][i] for i in range(4)]==e['clients']
        assert self.workers[key[:2]]['gpu']==key[2]
        if not self.assignments[key]:self.missing_assignment_snapshots.append(w)
        starts=sorted(self.starts[w])
        assert starts[-1][1]==key and sum(k==key for t,k in starts)==1
        assert starts[-1][0]<=x['start_unix_ns']<x['end_unix_ns']
        assert self.commits[w] in ([],[key]),(w,self.commits[w])
        if not self.commits[w]:self.missing_acks.append(w)
        for t,other in starts[:-1]:
            assert all(z['phase']!='committed' and z['stamp_ns']<starts[-1][0] for z in self.events[other])
        sent=[v for v in events if v['phase']=='dispatched']
        assert len(sent)==max(r['requests'] for r in rows)
        for j,z in enumerate(sent):
            live=[r for r in rows if r['requests']>j]
            fields(z,active=[r['slot'] for r in live],plan=j,hashes=[r['plan_sha256'][j] for r in live],
                   call_trace=live[0]['call_trace'][j],batch_ms=live[0]['batch_ms'][j])
        ended=[z for z in events if z['phase']=='slot_end']
        assert sorted(z['slot'] for z in ended)==[0,1,2,3]
        for z in ended:
            r=rows[z['slot']]
            fields(z,terminal=r['terminal'],steps=r['steps'],action_sha256=r['action_sha256'])
        if self.commits[w]:
            fields(events[-1],phase='committed',sha256=x['sha256'])
            assert events[-1]['stamp_ns']>=x['end_unix_ns']

    def summary(self,run=None):
        assert set(self.starts)==self.allowed
        sessions=list(self.sessions.values())
        if run is not None:
            assert self.records==run['sessions']
            net=sum(s['net_s'] for s in sessions)
            wait=sum(s['wait_s'] for s in sessions)
            wall=sessions[-1]['last']-sessions[0]['start']
            assert wall>=net>0
            for name,v in dict(net_execution_s=net,full_elapsed_s=wall,wait_s=wait,
                               interruption_s=wall-net,episodes_per_hour=7200000/net).items():
                assert math.isclose(run[name],v,rel_tol=1e-12)
        return dict(attempts=len(sessions),assignments=sum(self.assignments.values()),starts=sum(map(len,self.starts.values())),
                    accepted=len(self.allowed),committed_journal_entries=sum(map(len,self.commits.values())),
                    uncommitted_retries={str(w):len(a)-1 for w,a in self.starts.items() if len(a)>1},
                    missing_commit_acks=self.missing_acks,missing_assignment_snapshots=self.missing_assignment_snapshots,
                    infrastructure_events=self.failed,session_files_sha256=canonical(self.records),journal_files_sha256=canonical(self.hashes))


def inspect(case,stage,w,spec,trace,certs,journal):
    f=stage_folder(case,stage)/f'wave_{w:03d}.json'
    x=read(f)
    rows=x['rows']
    assert len(rows)==4 and canonical(rows)==x['sha256'],f
    e=x['execution']
    wave=P['waves'][w]
    logical=P['topology'][wave['worker']]
    g=e['physical']['gpu']
    phys=P['topology'][g]
    fields(e,stage=stage,topology=logical,physical=phys,signature=spec,torch=P['version']['torch'],**certs[g])
    assert e['before']['visible']==phys['uuid'] and e['before']['available_mib']>=10600
    assert len(set(e['clients']+[e['worker_pid']]))==5
    assert x['wave_s']==(x['end_unix_ns']-x['start_unix_ns'])*1.e-9>0
    assert x['reserved_GiB']>=x['peak_GiB']>0
    journal.check(w,x)
    for r,s in zip(rows,wave['slots'],strict=True):
        fields(r,**s,**logical,wave=w,physical=phys)
        # The R14B reviewer recomputes stable state / plan / command hashes,
        # limits, gripper signs and per-client timers from raw arrays.
        old.extract(r,case,spec,trace)
        assert r['call_trace']==[trace]*r['requests']
        assert r['reset_start_ns']<r['start_ns']<r['end_ns']
        assert r['episode_s']==(r['end_ns']-r['start_ns'])*1.e-9
        assert r['planning_s']==(sum(r['request_end_ns'])-sum(r['request_start_ns']))*1.e-9
    prev=0
    for j in range(max(r['requests'] for r in rows)):
        live=[r for r in rows if r['requests']>j]
        ids=[r['slot'] for r in live]
        interval={(r['service_start_ns'][j],r['service_end_ns'][j]) for r in live}
        assert len(interval)==1
        start,end=interval.pop()
        assert prev<=start<end
        prev=end
        for r in live:
            assert r['active_slots'][j]==ids and r['batch_ms'][j]==(end-start)*1.e-6
        # A terminal client exits before any subsequent planning service starts.
        assert all(r['end_ns']<=start for r in rows if r['requests']<=j)
    return x,digest(f)


def repeats(case,spec,trace,certs):
    gate=C/f'repeat_{case}.json'
    mark=read(gate)
    fields(mark,status='PASS',spec=spec,differences=0,excluded=64,restart_after=REPEAT)
    assert [r['wave'] for r in mark['waves']]==REPEAT
    summary={}
    signatures={}
    pids=[set(),set()]
    ranges=[]
    for i,stage in enumerate(STAGES[:2]):
        journal=Journal(case,stage,spec)
        assert sorted(p.name for p in stage_folder(case,stage).glob('*.json'))==[f'wave_{w:03d}.json' for w in REPEAT]
        spans=[]
        for proof in mark['waves']:
            w=proof['wave']
            x,h=inspect(case,stage,w,spec,trace,certs,journal)
            assert proof['files'][i]==h and len(proof['files'])==2
            observed=sigrows(x['rows'])
            assert proof['sha256']==observed==signatures.setdefault(w,observed)
            e=x['execution']
            pids[i].update(e['clients']+[e['worker_pid']])
            spans.append((x['start_unix_ns'],x['end_unix_ns']))
            fields(proof,early=any(r['success'] and r['steps']<P['horizon_limits'][r['suite']] for r in x['rows']),
                   padding=any(len(a)<4 for r in x['rows'] for a in r['active_slots']))
        assert all(any(v[k] for v in mark['waves']) for k in ('padding','early'))
        ranges.append((min(a for a,b in spans),max(b for a,b in spans)))
        summary[stage]=journal.summary()
    assert pids[0].isdisjoint(pids[1]) and mark['independent_pids']==list(map(sorted,pids))
    assert ranges[0][1]<ranges[1][0]
    return signatures,ranges[1][1],dict(status='PASS',gate_sha256=digest(gate),differences=0,excluded=64,
                                      waves=REPEAT,independent_pids=list(map(sorted,pids)),journals=summary)


def group(case):
    folder=RES/case
    run=read(folder/'run.json')
    spec,trace=specification(case)
    fields(run,**spec,waves=500,episodes=2000)
    certs=certificates(case)
    signatures,last_repeat,selftest=repeats(case,spec,trace,certs)
    journal=Journal(case,'formal',spec)
    episodes=folder/'episodes.jsonl'
    assert digest(episodes)==run['episodes_sha256']
    assert sorted(p.name for p in stage_folder(case,'formal').glob('*.json'))==[f'wave_{w:03d}.json' for w in range(500)]
    totals=Counter()
    wins=Counter()
    tasks=Counter()
    successes=Counter()
    devices=Counter()
    fingerprints={}
    hashes={}
    durations=[]
    planning=[]
    peak=0
    slots=live=controls=0
    spans=defaultdict(list)
    with episodes.open('rb') as fp:
        for w in range(500):
            x,h=inspect(case,'formal',w,spec,trace,certs,journal)
            assert x['start_unix_ns']>last_repeat
            hashes[f'wave_{w:03d}.json']=h
            rows=x['rows']
            if w in signatures:assert sigrows(rows)==signatures[w]
            peak=max(peak,x['reserved_GiB'])
            device=x['execution']['physical']['uuid']
            devices[device]+=1
            spans[device].append((x['start_unix_ns'],x['end_unix_ns']))
            slots+=4*max(r['requests'] for r in rows)
            for r in rows:
                line=next(fp)
                assert line==(json.dumps(r,separators=(',',':'),ensure_ascii=False,allow_nan=False)+'\n').encode()
                k=identity(r)
                assert k not in fingerprints
                fingerprints[k]=[r['wave'],r['slot'],r['initial_state_sha256'],r['first_frame_sha256'],
                                 r['proprio_sha256'][0],r['input_sha256'][0],r['noise_sha256']]
                totals[k[0]]+=1
                wins[k[0]]+=int(r['success'])
                tasks[k[:2]]+=1
                successes[k[:2]]+=int(r['success'])
                durations.append(r['episode_s'])
                planning.append(r['planning_s'])
                live+=r['requests']
                controls+=r['steps']
        assert not fp.read()
    assert set(fingerprints)==FULL and len(fingerprints)==2000
    assert totals==Counter({s:500 for s in SUITES})
    assert tasks==Counter({(s,t):50 for s in SUITES for t in range(10)})
    assert run['peak_reserved_GiB']==peak
    for events in spans.values():
        ordered=sorted(events)
        assert all(a[1]<=b[0] for a,b in zip(ordered,ordered[1:]))
    report=dict(case=case,status='PASS',signature=spec['signature_sha256'],spec_sha256=digest(folder/'spec.json'),
                run_sha256=digest(folder/'run.json'),wave_files_sha256=canonical(hashes),episodes_sha256=run['episodes_sha256'],
                waves=500,episodes=2000,unique_keys=len(fingerprints),tasks=len(tasks),trials=50,suite_counts=dict(totals),
                success=sum(wins.values()),timeouts=2000-sum(wins.values()),suite_success=dict(wins),
                task_success={s:[successes[s,i] for i in range(10)] for s in SUITES},
                fingerprints_sha256=canonical([[list(k),v] for k,v in sorted(fingerprints.items())]),
                selftest=selftest,formal_journal=journal.summary(run),physical_waves=dict(devices),
                per_device_gate=certs,observed=read(C/'actual_trace.json')[case]['observed'],
                timing=dict(episode_mean_s=math.fsum(durations)/2000,episode_p95_s=float(np.percentile(durations,95)),
                            planning_mean_s=math.fsum(planning)/2000,request_mean_ms=math.fsum(planning)*1000/live,
                            controls=controls,batches=slots//4,requests=live,padding_slots=slots-live,padding_fraction=1-live/slots,
                            peak_reserved_GiB=peak))
    return report


def main():
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('case',nargs='?',choices=CASES)
    opt=args.parse_args()
    selected=(opt.case,) if opt.case else CASES
    for case in selected:
        if not (RES/case/'run.json').exists():raise SystemExit(f'{case} is awaiting full publication')
    with (ROOT/'runtime/audit_c.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        sealed=manifest()
        groups={}
        if opt.case and DEST.exists() and read(DEST).get('manifest')==sealed:
            groups=read(DEST)['groups']
        for case in selected:
            groups[case]=group(case)
            print(case,'PASS 500 waves + 16 excluded self-test waves',flush=True)
        complete=set(groups)==set(CASES)
        assert len({item['fingerprints_sha256'] for item in groups.values()})==1
        result=dict(status='PASS' if complete else 'PARTIAL',manifest=sealed,groups=groups,
                    episodes=sum(g['episodes'] for g in groups.values()),waves=sum(g['waves'] for g in groups.values()),
                    excluded=sum(g['selftest']['excluded'] for g in groups.values()),
                    utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        step0c.write(DEST,result,immutable=False)
        print(DEST,result['status'],digest(DEST))


if __name__=='__main__':main()
