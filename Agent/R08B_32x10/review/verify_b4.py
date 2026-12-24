"""Independent re-aggregation. Read only raw data, wave evidence and manifests, never report.py."""
import csv,hashlib,json,os,math,time
from pathlib import Path
from itertools import product
from collections import Counter
import numpy as np
from scipy.stats import binomtest
from guard import atomic
IDS='A4 M1 A0 A1 A2 A3 VC V2 M2 M3 A5 A6 A7 A8 V1 V3 V4'.split()
SUITES=('spatial','object','goal','long')
KEYS=list(product(SUITES,range(10),range(50)))
PRIMARY=('A2-A3','A5-A6','V2-VC','M2-A4')

def test(ok,what):
    if not ok:raise ValueError(str(what))

def unique(pairs):
    d=dict(pairs)
    test(len(d)==len(pairs),'duplicate json key')
    return d

def parse(s):return json.loads(s,object_pairs_hook=unique)
def read(p):return parse(Path(p).read_bytes())
def h(x):return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def lines(p):
    with Path(p).open('rb') as f:return [parse(line) for line in f]

def confirm(path,rows):
    with Path(path).open(encoding='utf-8',newline='') as file:
        reader=csv.DictReader(file);got=list(reader)
    test(len(got)==len(rows),(path,len(rows),len(got)))
    if rows:
        fields=set().union(*(r.keys() for r in rows))
        test(set(reader.fieldnames)==fields and len(reader.fieldnames)==len(fields),('header',path))
    for i,(source,expected) in enumerate(zip(got,rows)):
        for k,val in source.items():
            want=expected.get(k)
            if isinstance(want,float):
                test(math.isfinite(want) and float(val)==want,(path,i,k,want,val))
            else:test(val==('' if want is None else str(want)),(path,i,k,want,val))
    return dict(rows=len(rows),sha256=digest(path))

def distribution(row,field,values):
    values=np.array(values,dtype='float64')
    test(np.isfinite(values).all() and (values>=0).all(),field)
    out=[float(np.average(values)),float(np.quantile(values,.5)),float(np.quantile(values,.95))] if values.size else [None]*3
    row.update(dict(zip((field+'_mean',field+'_p50',field+'_p95'),out)))

def reconstruction(x,plan,protocol,topology,code,paths):
    i=x['id']
    ck=Path('checks')/i
    gate=read(ck/'gates.json')
    test([gate['G'+str(n)] for n in range(4)]==['PASS']*4,(i,'gate'))
    repeat=read(ck/'determinism.json')
    test(repeat['episodes']>=max(16,4*len(topology)) and repeat['mismatches']==0 and not repeat.get('differences'),(i,'determinism'))
    test(bool(read(ck/'structure.json')),(i,'missing hooks'))
    timer=read(ck/'b4.json')
    test(timer['devices']==[d['uuid'] for d in topology] and timer['peak_bytes']>0,(i,'B4'))
    test(repeat['episodes']==112 and repeat['workers']==7 and repeat['first']==repeat['second'],(i,'G3 comparison'))
    test(len(repeat['keys'])==112 and len(set(map(tuple,repeat['keys'])))==112,(i,'G3 samples'))
    test(set((plan[4*w+j]['suite'],plan[4*w+j]['worker'],j) for w,j in repeat['keys'])==set(product(SUITES,range(7),range(4))),(i,'G3 slots'))
    checkpoint=Path('checkpoints')/i
    sig=read(checkpoint/'signature.json')
    check={'id':i,'protocol':h(protocol),'plan':h(plan),'weights':h(read('weights/'+i+'.json')),'topology':h(topology),'config':h(x),'code':code}
    test(all(sig[k]==v for k,v in check.items()),(i,'signature'))
    test(sig==repeat['signature']==gate['signature']==read(ck/'structure.json')['signature'],(i,'gate signature'))
    fp=Path('results')/i/'episodes.jsonl'
    rows=lines(fp)
    test(len(rows)==2000 and len(list(checkpoint.glob('wave-*.json')))==500,(i,'counts'))
    times=[];request_times=[];pad=0
    for w in range(500):
        commit=read(checkpoint/f'wave-{w:04d}.json')
        body=commit['body']
        test(h(body)==commit['sha256'] and body['signature']==sig and body['wave']==w,(i,w,'commit'))
        wave=body['results']
        test(len(wave)==4 and [h(r) for r in wave]==body['slot_hashes'],(i,w,'slots'))
        test(len(body['batches'])==max(r['requests'] for r in wave),(i,w,'batches'))
        for slot,local in enumerate(wave):
            j=4*w+slot
            r=rows[j]
            test(h(r)==h(dict(local,signature=sig,commit_hash=commit['sha256'])),(i,j,'raw'))
            test(r['id']==i and r['protocol_hash']==sig['protocol'] and all(r[k]==v for k,v in plan[j].items()),(i,j,'plan'))
            test(type(r['success']) is bool and r['terminal']==('success' if r['success'] else 'timeout'),(i,j,'termination'))
            limit=700 if j>=1500 else 400
            test(1<=r['steps']<=limit and (r['success'] or r['steps']==limit),(i,j,'steps'))
            q=math.ceil(r['steps']/10)
            test(q==r['requests']==len(r['planning_hashes']) and r['batches']==[4]*q and len(r['boundary'])==q-1,(i,j,'requests'))
            for k in ('first_frame_hash','actions_hash','stabilized_state_hash'):
                test(len(bytes.fromhex(r[k]))==32,(i,j,k))
            test(all(len(bytes.fromhex(s))==32 for s in r['planning_hashes']),(i,j,'planning'))
        for t,b in enumerate(body['batches']):
            active=[r['requests']>t for r in wave]
            test(b['size']==4 and b['active']==active and b['padding']==active.count(False),(i,w,'padding'))
            test(b['measured_shapes']['vision']==4 and b['measured_shapes']['action']==[4]*x['n'],(i,w,'shape'))
            test(b['trace_hash']==h(paths[i]),(i,w,'hooks'))
            test([ms is not None for ms in b['requests_ms']]==active,(i,w,'latency samples'))
            pad+=b['padding'];times.append(b['latency_ms'])
            request_times.extend(ms for ms in b['requests_ms'] if ms is not None)
    n=len(times)
    test(len(request_times)+pad==4*n and len(request_times)==sum(r['requests'] for r in rows),(i,'padding sum'))
    cost=dict(id=i,episodes=2000,batches=n,requests=len(request_times),padding=pad,padding_pct=100*pad/(4*n),
        devices=json.dumps(timer['devices'],sort_keys=True,ensure_ascii=False),steps=sum(r['steps'] for r in rows),
        vision_calls=(6+6*x['kv'])*n,action_calls=sum(6*a+6 for a in x['ka'])*n,
        episodes_h=7200000/timer['active_s'],requests_s=len(request_times)/timer['active_s'],
        b1_status='PENDING_EXCLUSIVE')
    for k in ['peak_bytes','active_s','startup_s','replay_s','wall_s','wait_s']:
        test(timer[k]>=0 and math.isfinite(timer[k]),(i,k));cost[k]=timer[k]
    for key,values in [('b4_ms',times),('request_ms',request_times)]:
        distribution(cost,key,values)
    for key in ('wall_s','requests','steps'):distribution(cost,'episode_'+key,[r[key] for r in rows])
    jump=[z for r in rows for z in r['boundary']]
    nflip=sum(z[2] for z in jump)
    test(all(z[2] in (0,1) for z in jump),(i,'gripper'))
    cost.update(boundaries=len(jump),grip_flips=nflip,grip_flip_rate=nflip/len(jump) if jump else None)
    distribution(cost,'translation',[z[0] for z in jump])
    distribution(cost,'rotation',[z[1] for z in jump])
    elig=[r['r06_first100']['boundary_mse'] for r in rows[1500:] if r['steps']>=100]
    cost.update(r06_n=len(elig),r06_boundary_mse=float(np.mean(elig)) if elig else None)
    return rows,cost,digest(fp)

def ci(d):
    v=np.zeros(10000,dtype=np.int64)
    rng=np.random.default_rng(42)
    for start in range(0,len(d),50):
        counts=Counter(d[start:start+50])
        outcomes=sorted(counts)
        samples=rng.multinomial(50,[counts[o]/50 for o in outcomes],size=10000)
        for j,o in enumerate(outcomes):v+=int(o)*samples[:,j]
    limits=np.percentile(v*(100/len(d)),[2.5,97.5])
    return dict(ci95_lo_pp=float(limits[0]),ci95_hi_pp=float(limits[1]))

def paired_outputs(data,ok):
    labels='A1-A0 A2-A0 A2-A1 A3-A0 A3-A1 A2-A3 A5-A6 A5-A4 A6-A4 A7-A4 A8-A4 VC-A4 V1-A4 V2-A4 V3-A4 V4-A4 V1-VC V2-VC V3-VC M1-A4 M2-A4 M3-A4 M2-M1 M3-M1'.split()
    scopes={'all':list(range(2000))}
    for j,s in enumerate(SUITES):
        scopes[s]=list(range(500*j,500*j+500))
        for t in range(10):scopes[f'{s}/{t}']=scopes[s][50*t:50*t+50]
    scopes['long/468']=[j for j in scopes['long'] if KEYS[j][1] in (4,6,8)]
    scopes['long/other']=[j for j in scopes['long'] if KEYS[j][1] not in (4,6,8)]
    changes=[];stats=[];family=[];interaction=[]
    for i,b in product(IDS,('A4','M1')):
        if i==b:continue
        if b+'-'+i not in labels and i+'-'+b not in labels:labels.append(i+'-'+b)
        for j,r in enumerate(data[i]):
            if ok[i][j]==ok[b][j]:continue
            changes.append(dict(pair=i+'-'+b,suite=KEYS[j][0],task_id=KEYS[j][1],init_state=KEYS[j][2],
                task_name=r['task_name'],wave=j//4,slot=j%4,change='W' if ok[i][j] else 'L',
                stabilized_state_hash=r['stabilized_state_hash'],candidate_actions=r['actions_hash'],control_actions=data[b][j]['actions_hash']))
    for pair in labels:
        i,b=pair.split('-')
        for scope,keys in scopes.items():
            n=len(keys)
            diff=[ok[i][j]-ok[b][j] for j in keys]
            u=sum(ok[i][j] for j in keys);v=sum(ok[b][j] for j in keys)
            w=diff.count(1);l=diff.count(-1)
            test(u-v==w-l,(pair,scope,'sign'))
            r=dict(pair=pair,scope=scope,n=n,candidate=u,control=v,W=w,L=l,net=u-v,delta_pp=100*(u-v)/n,
                   task_name=data[i][keys[0]]['task_name'] if n==50 else '',candidate_pct=100*u/n,control_pct=100*v/n,
                   both_success=u-w,both_failure=n-u-l,holm_p=None,
                   p=float(binomtest(w,w+l,p=.5,alternative='two-sided').pvalue) if w+l else 1.)
            if scope in ('all','long'):
                r.update(ci(diff))
                if pair in PRIMARY:family.append(r)
            stats.append(r)
    test(len(family)==8,'Holm')
    family.sort(key=lambda r:r['p'])
    for j,row in enumerate(family):
        row['holm_p']=min(1.,max((8-k)*family[k]['p'] for k in range(j+1)))
    for scope in ('all','long'):
        diff=[ok['A4'][j]+ok['M1'][j]-ok['M2'][j]-ok['M3'][j] for j in scopes[scope]]
        interaction.append(dict(scope=scope,n=len(diff),mean=sum(diff)/len(diff),delta_pp=100*sum(diff)/len(diff),**ci(diff)))
    return stats,interaction,changes

def validate():
    out=Path('checks/b4_validation.json')
    atomic(out,dict(status='RUNNING',passed=False))
    try:
        plans=Path('plans')
        plan=lines(plans/'episodes.jsonl')
        protocol=read(plans/'protocol.json')
        topology=read(plans/'topology.json')
        matrix=read(plans/'matrix.json')
        paths=read(plans/'expected_paths.json')
        test(matrix['aliases']==dict(M0='A4',V0='A4') and matrix['H']==32 and matrix['E']==10,'aliases')
        test([x['id'] for x in matrix['queue']]==IDS and len(plan)==2000,'coverage')
        names={}
        for j,r in enumerate(plan):
            test((r['suite'],r['task_id'],r['init_state'])==KEYS[j] and divmod(j,4)==(r['wave'],r['slot']),('key',j))
            worker=(j//4)%len(topology)
            test(r['worker']==worker and r['uuid']==topology[worker]['uuid']==r['egl'],('binding',j))
            names.setdefault(KEYS[j][:2],r['task_name'])
            test(names[KEYS[j][:2]]==r['task_name'] and r['task_name'],('name',j))
        code=read('checkpoints/A4/signature.json')['code']
        test(code and len(names)==40 and len(set(names.values()))==40,'manifest')
        code_files=read('plans/code.json')
        test(h(code_files)==code and all(digest(k)==v for k,v in code_files.items()),'frozen sources')
        raw={};data={};cost=[];ok={};expected=None;frames=None
        for x in matrix['queue']:
            i=x['id']
            rows,t,raw[i]=reconstruction(x,plan,protocol,topology,code,paths)
            state=[r['stabilized_state_hash'] for r in rows]
            if expected is None:expected=state
            test(state==expected,(i,'paired state'))
            current_frames=[r['first_frame_hash'] for r in rows]
            if frames is None:frames=current_frames
            test(frames==current_frames,(i,'paired first frame'))
            print('B4 checked',i,len(rows),flush=True)
            ok[i]=[int(r['success']) for r in rows]
            cost.append(t)
            data[i]=[{k:r[k] for k in ('stabilized_state_hash','task_name','actions_hash','wall_s')} for r in rows]
        test(len(cost)==17,'B4 cost inputs')
        def counts(i,start,n):
            total=lambda label:sum(ok[label][start:start+n])
            win=total(i)
            return dict(id=i,n=n,success=win,pct=100*win/n,net_A4=win-total('A4'),net_M1=win-total('M1'))
        summary=[];suite=[];tasks=[]
        for x in matrix['queue']:
            i=x['id'];row=counts(i,0,2000)
            for j,s in enumerate(SUITES):
                g=counts(i,500*j,500)
                suite.append(dict(suite=s,**g));row[s]=g['success']
                for t in range(10):
                    a=j*500+t*50
                    r=dict(suite=s,task_id=t,task_name=names[s,t],**counts(i,a,50))
                    distribution(r,'wall_s',[z['wall_s'] for z in data[i][a:a+50]])
                    tasks.append(r)
            row.update(vision=x['vision'],action=x['action'],kv=x['kv'],ka=','.join(map(str,x['ka'])),N=x['n'],
                       d=1/x['n'],read='/'.join(''.join(map(str,s)) for s in x['read']),
                       vision_blocks=6*(1+x['kv']),action_blocks=sum(6*(k+1) for k in x['ka']),
                       gap_1950=1950-row['success'],gap_1970=1970-row['success'])
            summary.append(row)
        stats,inter,changes=paired_outputs(data,ok)
        files={'summary':summary,'per_task':tasks,'per_suite':suite,'latency':cost,'paired':stats,'interaction':inter}
        tables={k:confirm('results/'+k+'.csv',v) for k,v in files.items()}
        tables['changes']=confirm('recordings/changes.csv',changes)
        result=dict(status='PASS',passed=True,configs=len(IDS),episodes=sum(map(len,ok.values())),
            episodes_per_group=2000,long_per_group=500,per_task=50,waves=8500,duplicates=0,omissions=0,
            stabilized_state_mismatches=0,protocol=h(protocol),plan=h(plan),topology=h(topology),code=code,
            raw_sha256=raw,tables=tables,first_frame_mismatches=0,g3_compared=112*17,g3_mismatches=0,b1='PENDING_EXCLUSIVE',
            scope='B4 only. Checks raw episodes against wave commits and recomputes CSVs. Does not check B1 or declare COMPLETE. Gate and resource claims require archived evidence. Does not infer absence of external writes.')
    except Exception as exc:
        atomic(out,dict(status='FAIL',passed=False,error=str(exc)))
        raise
    atomic(out,result)
    return result

if __name__=='__main__':
    print(validate()['status'])
