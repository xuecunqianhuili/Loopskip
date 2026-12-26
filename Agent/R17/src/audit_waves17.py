"""Independent CPU-only verification. Reconstruct R17 evidence from raw waves and worker journals."""
import argparse, hashlib, json, os, re, time
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import numpy as np

if not __debug__:raise RuntimeError('R17 audit requires enabled assertions')
R=Path(__file__).resolve().parents[1]
LIMITS=dict(libero_spatial=400,libero_object=400,libero_goal=400,libero_10=700)
REPEATS=[0,62,124,186,248,310,372,434]
HEX=re.compile('[0-9a-f]{64}')
PATHS=[()]+list(combinations(range(1,7),3))
MASKS=['P42']+[''.join(map(str,p)) for p in PATHS[1:]]
# Derive admissible original-slot paths independently as set operations.
SLOTS={}
for u in PATHS:
    transfer={b+2 for b in u}
    first=sorted(set(range(30)).difference(range(3,21))|transfer)
    last=sorted(set(range(30)).difference(transfer))
    assert len(first)+len(last)==42 and len(last) in (27,30)
    assert Counter(1+(s-3)%6 for s in first+last if 3<=s<27)==Counter({i:5 for i in range(1,7)})
    assert set(range(9,30)).issubset(last)
    SLOTS[u]=[first,last]

def sha(data):return hashlib.sha256(data).hexdigest()
def digest(path):return sha(path.read_bytes())
def read(path):return json.loads(path.read_bytes())
def canonical(obj):
    return sha(json.dumps(obj,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode())
def save(path,data):
    raw=(json.dumps(data,sort_keys=True,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode()
    tmp=path.with_name(f'.{path.name}.{time.time_ns()}.tmp')
    with tmp.open('xb') as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    assert tmp.read_bytes()==raw
    os.replace(tmp,path)
    fd=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)

def checked_protocol():
    src=R/'plans/waves.json'
    assert digest(src)=='d24349c51fe5147d3f980bee0077eeb7b59a5ce0be5d92b850a8c141be3e46a3'
    doc=read(src);p=doc['protocol']
    assert canonical(p)==doc['protocol_sha256'] and canonical(p['topology'])==doc['topology_sha256']
    assert len(p['waves'])==500 and p['repeat']==REPEATS and p['horizon_limits']==LIMITS
    assert p['commit']=='a7d3f9d7f2beee0e834ed713ed0496be55cc6fd8'
    assert p['settling']==30 and p['batch']==4 and p['env_seed']==42 and p['normalization']=='min/max'
    assert p['K']==4 and p['visual']==30 and p['H']==p['E']==8
    return p

def signature(root,smoke):
    source=R.parent/'R14C/checks/protocol.json'
    assert digest(source)=='d130e7cbbc3e24b6f581eba17aeb8e14b298cc382e1d05e199d661f2fa547ae3'
    old=read(source)
    weights=root/'weights/router.pt'
    assert not smoke and read(root/'plans/deployment.json')['router_sha256']==digest(weights)
    files={'labels_features':digest(R.parent/'R15/src/labels_features.py'),'deploy':digest(root/'plans/deployment.json')}
    files['model16']=digest(R.parent/'R16/src/model16.py')
    for key in ('check17','dynamic17','eval17','evalproto'):
        files[key+'.py']=digest(R/'src'/f'{key}.py')
    for key in ('paths14b.py','step0c.py'):
        files['R14C/'+key]=digest(R.parent/'R14C/src'/key)
    for key in ('inference','protocol09','fullbench','adapter/harness','adapter/eval_libero','adapter/rendering'):
        files['R10F/'+key]=digest(R.parent/'R10F/src'/f'{key}.py')
    files['feature_source']=digest(R.parent/'R14A_F5/src/paths14.py')
    m=dict(old['spec'],case='R17',K=4,N=2,H=8,E=8,d=.5,batch=4,action_blocks=42,smoke=smoke,
           code_sha256=canonical(files),router_sha256=digest(weights),stats_sha256=old['stats_sha256'],
           slots_sha256=canonical(list(SLOTS.values())))
    m['signature_sha256']=canonical(m)
    assert m['env_seed']==m['noise_seed']==42
    assert m['noise_sha256']=='4003f7dd8a18b6232d37d926d88271271de8468ef5b0a15fd1fca19101fdf394'
    assert m['model_sha256']=='4ac36efa7eeaf9484de37222da48a8df58b44e43911896ab2f6c84eb78feb696'
    return m

def routing_id(tr):
    u=tr['proposal']
    assert type(u)==int and 1<=u<=20 and tr['gap']>=0
    for k in ('score','gap','gate'):
        a=tr[k]
        assert type(a)==float and np.isfinite(a) and float(np.float32(a))==a
    return u if tr['gate']>0 else 0

def check_trace(x,table):
    ids=x['ids']
    active=x['active']
    assert len(ids)==4 and len(active) in range(1,5) and active==list(range(len(active)))
    assert sorted(z['slot'] for z in x['comparisons'])==active
    for z in x['comparisons']:
        i=z['slot']
        assert z==table[str(ids[i])]['comparisons'][i]
        assert tuple(z['U'])==PATHS[ids[i]] and z['path']==SLOTS[tuple(z['U'])]
    trace=x['trace']
    phys=[0,1,2]+list(range(3,9))*4+[9,10,11]
    assert trace['prefills']==1 and trace['video_attn']==trace['video_ffn']==phys
    steps=trace['steps']
    assert len(steps)==2 and [t['t'] for t in steps]==[1000.,500.]
    assert steps[0]['z']==steps[1]['input']
    paths=[SLOTS[PATHS[ids[i]]] for i in active]
    for j,t in enumerate(steps):
        visits=sorted(set(s for pair in paths for s in pair[j]))
        assert t['slot']==t['read_k']==t['read_v']==visits
        assert t['physical']==t['ffn']==t['attn']==[phys[s] for s in visits]
        assert t['d']==.5 and t['dt']==-.5

def check_anchor(root,spec):
    evidence=read(root/'checks/anchor.json')
    step0=read(root/'checks/model_step0.json')
    assert evidence['signature']==spec
    assert evidence['step0']==digest(root/'checks/model_step0.json') and step0['status']=='PASS'
    assert evidence['reference']==digest(root.parent/'R14C/checks/actual_trace.json')
    assert evidence['tensors']['package']==spec['router_sha256']
    assert evidence['tensors']['base']==digest(root.parent/'R16/weights/router.pt')
    assert evidence['tensors']['fitted']==['gate.2.bias','gate.2.weight']
    assert len(evidence['tensors']['fixed'])==14
    assert set(evidence['R17'])==set(step0['fixtures'])=={'B4','B4_pad','B1_0','B1_1','B1_2','B1_3'}
    for name,new in evidence['R17'].items():
        old=step0['fixtures'][name]
        assert old['feature']==new['feature']
        assert old['actual']['inputs']==new['actual']['inputs']
        h=new['head']
        assert h['scores']==old['head']['scores'] and h['h']==old['head']['h']
        assert new['old_ids']==old['head']['decision']
        assert new['old_gate']==[t['gate'] for t in old['head']['rows']]
        for a,b in zip(h['rows'],old['head']['rows'],strict=True):
            assert all(a[k]==b[k] for k in ('proposal','score','gap'))
        assert new['actual']['ids']==h['decision']==[routing_id(t) for t in h['rows']]
        if name.startswith('B1_'):
            assert new['static']==old['static']
            assert new['actual']['slots']==SLOTS[PATHS[h['decision'][0]]]
    table=evidence['all_paths']
    assert set(table)=={str(i) for i in range(21)}
    for k,x in table.items():
        assert x['active']==list(range(4)) and x['ids']==[int(k)]*4
        check_trace(x,table)
    old=read(root.parent/'R14C/checks/actual_trace.json')['BS2-42']['traces']['4']
    for j,name in enumerate(('P42','BS2-42')):
        assert table[str(j)]['trace']==old[name]
    cols=[0,1,PATHS.index((1,3,5)),PATHS.index((2,4,6))]
    assert len(evidence['mixed'])==len(evidence['learned'])==4 and len(evidence['padded'])==3
    for i,x in enumerate(evidence['mixed']):
        assert x['ids']==cols[i:]+cols[:i] and len(x['active'])==4
        check_trace(x,table)
    for n,x in enumerate(evidence['padded'],1):
        assert x['ids']==cols[-n:]+cols[:-n] and len(x['active'])==n
        check_trace(x,table)
    for i,x in enumerate(evidence['learned']):
        assert len(x['active'])==4-i
        check_trace(x,table)
    for i,name in ((0,'B4'),(2,'B4_pad')):
        assert evidence['learned'][i]['ids']==evidence['R17'][name]['actual']['ids']

def journal(stage):
    # Index digests of messages actually sent. An interrupted trailing record is never counted.
    sent={};ended={};clients={};starts={};commits={};files={}
    for path in sorted((R/'logs/R17'/stage).glob('*/gpu*_events.jsonl')):
        files[str(path.relative_to(R))]=digest(path)
        with path.open('rb') as f:
            for line in f:
                if not line.endswith(b'\n'):break
                e=json.loads(line);pid=e['pid'];g=e['gpu'];w=e['wave'];phase=e['phase']
                k=(path.parent.name,pid,g,w)
                assert path.name==f'gpu{g}_events.jsonl'
                if phase=='wave_start':
                    assert k not in starts
                    starts[k]=(e['logical'],e['physical'])
                elif phase=='client_spawn':
                    clients[k[:3]+(e['slot'],)]=e['child_pid']
                elif phase=='slot_end':
                    assert (k,e['slot']) not in ended
                    ended[k,e['slot']]=(e['action_sha256'],e['terminal'],e['steps'])
                elif phase=='dispatched':
                    j=e['plan']
                    assert (k,j) not in sent
                    sent[k,j]=canonical([e['active'],e['hashes'],e['call_trace'],e['batch_ms']])
                elif phase=='committed':
                    if w in commits:
                        evidence=[z for z in (json.loads(x) for x in (R/'logs/failures.jsonl').read_bytes().splitlines())
                                  if z.get('stage')==stage and z.get('wave')==w and 'quarantined' in z]
                        assert evidence and all(digest(R/z['quarantined'])==z['digest'] for z in evidence),('duplicate commit',w)
                        old=R/evidence[-1]['quarantined']
                        try:bad=read(old)
                        except ValueError:bad={}
                        assert 'rows' not in bad or canonical(bad['rows'])!=commits[w][1] or bad.get('sha256')!=commits[w][1],('normal wave repeated',w)
                    commits[w]=(k,e['sha256'])
    return dict(sent=sent,ended=ended,clients=clients,starts=starts,commits=commits,files=files)

def check_row(r):
    n=r['steps'];q=r['requests'];cap=LIMITS[r['suite']]
    assert type(n)==type(q)==int and 0<n<=cap and q==(n+7)//8
    assert type(r['success'])==bool and r['terminal']==('success' if r['success'] else 'timeout')
    assert r['success'] or n==cap
    state=np.asarray(r['initial_state'],dtype='<f8')
    assert state.ndim==1 and state.size>0 and np.isfinite(state).all()
    assert sha(state.tobytes())==r['initial_state_sha256']
    for key in ('input','proprio','rgb','raw_plan','normalized','plan'):
        hs=r[key+'_sha256']
        assert len(hs)==q and all(HEX.fullmatch(x) for x in hs)
    assert r['rgb_sha256'][0]==r['first_frame_sha256']
    plans=np.asarray(r['plans'],dtype='<f4')
    commands=np.asarray(r['commands'],dtype='<f4')
    assert plans.shape==(q,8,7) and commands.shape==(n,7) and np.isfinite(plans).all()
    assert np.isin(plans[:,:,6],[-1.,0.,1.]).all()
    assert [sha(block.tobytes()) for block in plans]==r['plan_sha256']
    assert plans.reshape(-1,7)[:n].tobytes()==commands.tobytes() and sha(commands.tobytes())==r['action_sha256']
    assert 0<r['reset_start_ns']<r['start_ns']<r['end_ns']
    assert 0<r['episode_s']==(r['end_ns']-r['start_ns'])*1.e-9<=r['wall_s']+1e-6
    for name in ('request_start_ns','request_end_ns','service_start_ns','service_end_ns',
                 'request_ms','batch_ms','active_slots','call_trace'):
        assert len(r[name])==q,(name,q)
    total_ns=0
    prev=r['start_ns']
    for j in range(q):
        a,b,c,d=(r[k][j] for k in ('request_start_ns','service_start_ns','service_end_ns','request_end_ns'))
        assert prev<=a<=b<c<=d<=r['end_ns']
        assert (d-a)*1.e-6==r['request_ms'][j] and (c-b)*1.e-6==r['batch_ms'][j]
        prev=d
        total_ns+=d-a
        tr=r['call_trace'][j]
        assert isinstance(tr['U'],list) and all(type(i)==int for i in tr['U'])
        key=tuple(tr['U'])
        chosen=routing_id(tr)
        assert type(tr['accepted'])==bool and tr['accepted']==bool(chosen)
        assert key==PATHS[chosen]
        assert key in SLOTS and tr['steps_slots']==SLOTS[key]
        assert tr['last_depth']==len(SLOTS[key][-1])>=27 and tr['logical_calls']==42
    assert 0<r['planning_s']==total_ns*1.e-9<=r['episode_s']

def check_batches(rows,events,k):
    prev=0
    for j in range(max(r['requests'] for r in rows)):
        active=[i for i,r in enumerate(rows) if j<r['requests']]
        refs={str(i):rows[i]['call_trace'][j] for i in active}
        sets=[set(v['U']) for v in refs.values()]
        union=set.union(*sets)
        common=set.intersection(*sets)
        count=42+len(union)-len(common)
        physical=[sorted(set().union(*(v['steps_slots'][i] for v in refs.values()))) for i in range(2)]
        assert 42<=count<=48 and count==sum(map(len,physical))
        times={(rows[i]['service_start_ns'][j],rows[i]['service_end_ns'][j]) for i in active}
        assert len(times)==1
        start,end=times.pop()
        assert prev<=start<end
        prev=end
        ms=(end-start)*1.e-6
        for i,r in enumerate(rows):
            if i in active:
                assert r['active_slots'][j]==active and r['batch_ms'][j]==ms
                tr=r['call_trace'][j]
                assert tr['batch_slots']==physical and tr['physical_calls']==count
            else:assert r['end_ns']<=start
        hashes=[rows[i]['plan_sha256'][j] for i in active]
        assert events['sent'][k,j]==canonical([active,hashes,refs,ms]),(k,j)
        yield len(active),count,ms
    assert (k,j+1) not in events['sent']

def stable(rows):
    skip={'physical','reset_start_ns','service_start_ns','service_end_ns','request_ms','batch_ms',
          'wall_s','start_ns','end_ns','episode_s','planning_s','request_start_ns','request_end_ns'}
    return canonical([{k:v for k,v in row.items() if k not in skip} for row in rows])

def bucket():
    return dict(requests=0,steps=0,success=0,episodes=0,timeout=0,switches=0,planning_s=0.,episode_s=0.,
                long_success=0,mask_counts=dict.fromkeys(MASKS,0),proposal_counts=dict.fromkeys(MASKS[1:],0))
def update(stats,r):
    stats['episodes']+=1
    for name in ('steps','requests','planning_s','episode_s'):stats[name]+=r[name]
    stats['success']+=int(r['success'])
    stats['long_success']+=int(r['success'] and r['suite']=='libero_10')
    stats['timeout']+=int(not r['success'])
    route=[MASKS[PATHS.index(tuple(t['U']))] for t in r['call_trace']]
    stats['switches']+=sum(a!=b for a,b in zip(route,route[1:]))
    for key in route:stats['mask_counts'][key]+=1
    for t in r['call_trace']:stats['proposal_counts'][MASKS[t['proposal']]]+=1

def group(root,p,spec,stage,indices,repeat=None,not_before=0):
    folder=root/'recordings' if stage=='formal' else root/'checks/repeat'/stage
    expected={f'wave_{w:03d}.json' for w in indices}
    assert {f.name for f in folder.glob('wave_*.json')}==expected,('wave coverage',folder)
    events=journal(stage)
    checks=root/'checks'
    anchor=checks/'anchor.json'
    assert read(anchor)['signature']==spec
    anchor_sha=digest(anchor)
    certs={}
    hashes={};matched={};unique=set();processes=set();devices=Counter()
    summary=bucket()
    tasks=defaultdict(bucket)
    depths=Counter();physical=Counter();batches=Counter();service_ms=0.;padding=0;logical=0
    starts=[];ends=[];spans=defaultdict(list);no_ack=[]
    for w in indices:
        if w%50==0:print('auditing',stage,w,flush=True)
        try:
            path=folder/f'wave_{w:03d}.json'
            data=path.read_bytes()
            x=json.loads(data)
            hashes[path.name]=sha(data)
            rows=x['rows'];e=x['execution']
            assert len(rows)==4 and x['sha256']==canonical(rows)
            wave=p['waves'][w];top=p['topology'][wave['worker']]
            phys=e['physical'];g=phys['gpu']
            assert wave['wave']==w and top==e['topology'] and phys==p['topology'][g]
            assert e['signature']==spec and e['stage']==stage and e['torch']==p['version']['torch']
            assert e['before']['visible']==phys['uuid']
            if g not in certs:
                card=checks/f'gpu{g}.json'
                cert=read(card)
                assert cert['status']=='PASS' and cert['device']==phys and cert['signature']==spec
                assert cert['anchor_sha256']==anchor_sha
                certs[g]=digest(card)
            assert e['cross_sha256']==certs[g]
            assert len(set(e['clients']+[e['worker_pid']]))==5
            processes.update(e['clients']+[e['worker_pid']])
            k=(str(e['attempt']),e['worker_pid'],g,w)
            assert events['starts'][k]==(top,phys)
            assert [events['clients'][k[:3]+(i,)] for i in range(4)]==e['clients']
            if w in events['commits']:assert events['commits'][w]==(k,x['sha256'])
            else:no_ack.append(w)
            start=x['start_unix_ns'];end=x['end_unix_ns']
            assert not_before<start<end and x['wave_s']==(end-start)*1.e-9
            assert x['reserved_GiB']>=x['peak_GiB']>0
            starts.append(start);ends.append(end)
            spans[phys['uuid']].append((start,end))
            devices[phys['uuid']]+=1
            for i,(s,r) in enumerate(zip(wave['slots'],rows,strict=True)):
                assert s['slot']==i
                for name,v in {**spec,**s,**top,'wave':w,'physical':phys}.items():
                    assert r[name]==v,(i,name,r[name],v)
                key=(r['suite'],r['task_id'],r['episode'])
                assert key not in unique,key
                unique.add(key)
                check_row(r)
                assert events['ended'][k,i]==(r['action_sha256'],r['terminal'],r['steps'])
                depths.update(len(t["steps_slots"][1]) for t in r["call_trace"])
                update(summary,r)
                update(tasks[f"{r['suite']}/{r['task_id']}"],r)
            for active,calls,ms in check_batches(rows,events,k):
                batches[active]+=1;physical[calls]+=1
                service_ms+=ms;padding+=4-active;logical+=42*active
            if w in REPEATS:
                matched[w]=stable(rows)
                if repeat is not None:assert matched[w]==repeat[w],('cold restart mismatch',w)
        except Exception as exc:raise RuntimeError(f'R17 {stage} wave {w:03d} failed independent audit: {exc!r}') from exc
    for intervals in spans.values():
        intervals.sort()
        assert all(stop<=start for (_,stop),(start,_) in zip(intervals,intervals[1:]))
    if stage=='formal':
        assert unique=={(s,t,e) for s in LIMITS for t in range(10) for e in range(50)}
        assert len(tasks)==40 and all(a['episodes']==50 for a in tasks.values())
    full,split=depths[30],depths[27]
    violations=sum(v for k,v in depths.items() if k<27)
    assert full==summary['mask_counts']['P42'] and not violations and full+split==summary['requests']
    n=summary['requests']
    assert logical==42*n and sum(summary['mask_counts'].values())==n
    assert sum(summary['proposal_counts'].values())==n
    assert all(summary['mask_counts'][k]<=summary['proposal_counts'][k] for k in MASKS[1:])
    num=sum(batches.values());count=sum(a*b for a,b in physical.items())
    assert 4*num==n+padding and 42*num<=count<=48*num
    assert summary['success']+summary['timeout']==len(unique)==len(indices)*4
    summary.update(waves=len(indices),batches=num,physical_calls=count,logical_calls=logical,
                   full_last=full,split_last=split,violations=violations,full_last_ratio=full/n,split_last_ratio=split/n,
                   padding=padding,padding_ratio=padding/(num*4),extra_calls=count-42*num,
                   batch_service_s=service_ms/1000,active_slots_histogram=dict(batches),calls_histogram=dict(physical),
                   per_task=dict(tasks),per_wave_sha256=hashes,devices=dict(devices),
                   start_unix_ns=min(starts),end_unix_ns=max(ends),elapsed_s=(max(ends)-min(starts))*1.e-9,
                   journal_sha256=canonical(events['files']),missing_commit_acks=no_ack,certificates=certs)
    return summary,matched,processes

def audit(smoke=False,readonly=False):
    p=checked_protocol()
    root=R/'run/smoke' if smoke else R
    spec=signature(root,smoke)
    check_anchor(root,spec)
    if smoke:
        result,_,_=group(root,p,spec,'smoke',[0])
    else:
        gate=read(root/'checks/repeat.json')
        assert gate['status']=='PASS' and gate['differences']==0 and gate['excluded']==64
        assert gate['spec']==spec and gate['anchor']==digest(root/'checks/anchor.json')
        deploy=read(root/'plans/deployment.json')
        assert read(root/'plans/eval.json')==spec and deploy['router_sha256']==digest(root/'weights/router.pt')
        a,ref,pa=group(root,p,spec,'repeatA',REPEATS)
        b,again,pb=group(root,p,spec,'repeatB',REPEATS,ref)
        assert again==ref and pa.isdisjoint(pb) and a['end_unix_ns']<b['start_unix_ns']
        assert gate['independent_pids']==[sorted(pa),sorted(pb)]
        assert [v['wave'] for v in gate['waves']]==REPEATS
        for proof in gate['waves']:
            w=proof['wave'];name=f'wave_{w:03d}.json'
            assert proof['sha256']==ref[w]
            assert proof['files']==[v['per_wave_sha256'][name] for v in (a,b)]
        result,matches,_=group(root,p,spec,'formal',list(range(500)),ref,b['end_unix_ns'])
        assert matches==ref
        result['cold_start']=dict(waves=REPEATS,matched_sha256=ref,excluded=64,
                                  repeatA=a['per_wave_sha256'],repeatB=b['per_wave_sha256'])
    result.update(status='PASS',smoke=smoke,signature=spec,auditor=digest(Path(__file__)))
    receipt=root/'checks/waves_audit.json'
    if readonly or receipt.exists():
        assert read(receipt)==json.loads(json.dumps(result,allow_nan=False))
    else:save(receipt,result)
    print('independent audit PASS', {k:result[k] for k in ('smoke','waves','episodes','requests','batches','violations')})
    return result
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--readonly',action='store_true')
    options=parser.parse_args()
    audit(options.smoke,options.readonly)
