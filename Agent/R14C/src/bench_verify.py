"""Independent CPU reconstruction from original frame inputs, wave receipts and clocks.
This module does not import the production timer, profiler, or summarizer.
"""
import argparse, csv, hashlib, json, math, os
from pathlib import Path
import numpy as np
from benchio import store
D=Path(__file__).resolve().parents[1]
R=D/'results/bench'
HIST=D.parent/'R14B'
RAW=R/'bench_raw'
MAN=D/'checks/bench/b1_inputs.json'
ORDER='BS5-90 P90-B F150 BS2-42 P42 F60'.split()
GROUPS='input text vae vision conditioning action solver_dispatch postprocess other'.split()
def read(f):return json.loads(Path(f).read_bytes())
def dig(b):return hashlib.sha256(b).hexdigest()
def sha(f):return dig(Path(f).read_bytes())
def sign(obj):return dig(json.dumps(obj,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode())
def sealed(f):
    assert sha(f)==f.with_suffix('.sha256').read_text().split()[0]
    return read(f)
def csvrows(file):
    with (R/file).open() as f:return list(csv.DictReader(f))
def close(a,b):
    if not math.isclose(float(a),float(b),rel_tol=1.e-10,abs_tol=5.e-9):
        raise AssertionError((a,b))
def same_stats(row,data):
    data=np.array(data)
    vals=np.quantile(data,[.5,.9,.95])
    for k,x in zip(('n','mean_ms','p50_ms','p90_ms','p95_ms','std_ms'),[len(data),np.mean(data),*vals,np.std(data,ddof=1)]):
        close(row[k],x)
def order(j):
    seq=[ORDER[(j//2+i)%6] for i in range(6)]
    return seq if j%2==0 else seq[::-1]
def fixtures():
    m=sealed(MAN)
    prior=sealed(D/'checks/bench/observations.json')
    assert all(m[k]==v for k,v in prior.items())
    assert m['archive_manifest']==sha(HIST/'plans/b1_inputs.json')==read(HIST/'checks/bench.json')['manifest_sha256']
    assert m['waves_sha256']==sha(D/'plans/waves.json')
    p=read(D/'plans/waves.json')['protocol']
    assert sign(p)==read(D/'checks/protocol.json')['spec']['protocol_sha256']
    assert len(m['b1'])==120 and len(m['b4'])==48
    assert m['model_sha256']==read(D/'checks/protocol.json')['spec']['model_sha256']
    assert m['noise_sha256']==read(D/'checks/protocol.json')['spec']['noise_sha256']
    assert m['paths']==sha(D/'plans/paths.json') and m['step0']==sha(D/'checks/step0.json')
    for f,h in m['code'].items():assert h==sha(D/'src'/f)
    tasks=D.parent/'R10F/checks/eval_tasks.json'
    assert sha(tasks)==p['tasks_sha256']==m['tasks_sha256']
    names={(x['suite'],x['task']):x['language'] for x in read(tasks)['tasks']}
    selected={}
    allwaves={w['wave'] for w in p['waves'] if {s['episode'] for s in w['slots']}&{0,17,34}}
    assert sorted(allwaves)==[b['wave'] for b in m['b4']]
    for j,b in enumerate(m['b4']):
        w=b['wave']
        assert b['round']==j and b['order']==order(j)
        frame=HIST/f'checks/first/wave_{w:03}.npz';source=HIST/f'recordings/F60/wave_{w:03}.json'
        assert b['inputs']==sha(frame) and b['formal']==sha(source)
        wave=read(source);rows=wave['rows']
        assert wave['sha256']==sign(rows) and wave['execution']['stage']=='formal'
        assert len(rows)==len(b['samples'])==4
        with np.load(frame,allow_pickle=False) as z:
            for i,x in enumerate(b['samples']):
                slot=p['waves'][w]['slots'][i]
                assert x['slot']==i and x['wave']==w
                for k,v in slot.items():assert v==x[k]==rows[i][k]
                rgb=dig(z['agentview'][i].tobytes()+z['wrist'][i].tobytes())
                state=dig(z['states'][i].astype('<f4').tobytes())
                t=str(z['tasks'][i]);r=rows[i]
                assert t==names[x['suite'],x['task_id']]
                assert r['model_sha256']==m['model_sha256'] and r['noise_sha256']==m['noise_sha256']
                assert r['first_frame_sha256']==rgb==x['first_frame'] and r['proprio_sha256'][0]==state
                assert x['input_sha256']==sign([rgb,state,t,0,0.0])==r['input_sha256'][0]
                assert x['command']==r['plan_sha256'][0] and x['normalized']==r['normalized_sha256'][0]
                assert x['raw_plan']==r['raw_plan_sha256'][0]
                if x['episode'] in (0,17,34):
                    selected[x['suite'],x['task_id'],x['episode']]=dict(x,task=t)
    assert len(selected)==120
    for j,((suite,tid),ep) in enumerate((task,ep) for ep in (0,17,34) for task in names):
        assert dict(selected[suite,tid,ep],round=j,order=order(j))==m['b1'][j]
    return m
def duration(s):return (s['end_ns']-s['start_ns'])/1e6
def validate_phase(name,manifest,used,limit=120):
    raw=[];files=[];h=sha(MAN)
    N=48 if name=='profile4' else limit
    expected=4 if N==48 else 1
    if limit==120:assert len(list((RAW/name).glob('round_*.json')))==N
    checks=set();last={}
    for j in range(N):
        file=RAW/name/f'round_{j:03}.json'
        x=read(file);r=x['record'];files.append(sha(file))
        assert sign(r)==x['sha256'] and r['round']==j and r['phase']==name and r['manifest']==h
        session=r['session'];gpu=r['gpu'];folder=RAW/'sessions'/session
        if session not in checks:
            setup=read(folder/'setup.json')
            assert setup['manifest']==h and setup['session']==session
            assert setup['gpu']==gpu and setup['uuid']==r['uuid'] and 'A800' in setup['device']
            cert=D/'checks'/setup['cert']['name']
            assert cert.name in (f'path_gpu{gpu}_BS5-90.json',f'path_gpu{gpu}_BS2-42.json')
            auth=sealed(cert)
            assert auth['gpu']==gpu and auth['plans']==manifest['paths']
            assert auth['model']==manifest['model_sha256'] and auth['noise']==manifest['noise_sha256']
            assert all(sha(f)==h for f,h in auth['code'].items())
            assert sha(cert)==setup['cert']['sha256'] and auth['status']=='PASS'
            assert auth['device']['visible']==setup['uuid'] and auth['device']==read(D.parent/'R05/raw/devices.json')[str(gpu)]

            assert set(setup['static_preparation_ns'])==set(ORDER)
            assert len({t['task'] for t in setup['texts']})==40
            warm=read(folder/f'{name}_warmup.json')
            assert len(warm)==20
            for ix,b in enumerate(warm):
                assert b['round']==ix and [s['case'] for s in b['samples']]==order(ix)
                assert all(duration(s)>0 and s['batch']==expected for s in b['samples'])
            last[session]=max(max(s['end_ns'],s.get('control',s)['end_ns']) for s in warm[-1]['samples'])
            checks.add(session)
            used[session]=setup
        assert r['gpu']==used[session]['gpu'] and r['uuid']==used[session]['uuid']
        assert r['warmup']==sha(folder/f'{name}_warmup.json')
        assert r['probe']['sample']['visible']==r['uuid'] and r['probe']['gpu']==gpu
        assert 'telemetry' in r['probe'] or 'sensor_error' in r['probe']
        assert [s['case'] for s in r['samples']]==order(j)
        for s in r['samples']:
            assert s['batch']==expected
            calls=[s] if expected==1 else ([s['control'],s] if j%2==0 else [s,s['control']])
            for v in calls:
                assert last[session]<v['start_ns']<v['end_ns']
                last[session]=v['end_ns']
                for hashes in v['hashes'].values():assert len(hashes)==expected and all(len(q)==64 for q in hashes)
            if name=='b1':
                assert set(s)=={'case','batch','start_ns','end_ns','hashes'}
            if name=='profile4':
                assert s['control']['case']==s['case'] and s['control']['hashes']==s['hashes']
                if s['case']=='F60':
                    for a,b in [('physical','raw_plan'),('commands','command'),('normalized','normalized')]:
                        assert s['hashes'][a]==[q[b] for q in manifest['b4'][j]['samples']]
        raw.append(r)
    return raw,sign(files)
def check_plain(plain,m):
    n=len(plain)
    assert n in (40,120)
    prefix='first40/' if n==40 else ''
    dt=np.empty((n,6))
    flat=csvrows(prefix+'b1_rounds.csv');assert len(flat)==n*6
    for j,r in enumerate(plain):
        for i,s in enumerate(r['samples']):
            k=s['case'];v=duration(s)
            dt[j,ORDER.index(k)]=v
            line=flat[j*6+i]
            assert int(line['round'])==j and int(line['position'])==i and line['case']==k
            assert line['input_sha256']==m['b1'][j]['input_sha256'] and line['uuid']==r['uuid']
            assert line['command_sha256']==s['hashes']['commands'][0]
            close(line['elapsed_ms'],v)
    boot=np.random.Generator(np.random.PCG64(14071224)).integers(0,n,size=(10000,n))
    freq=np.stack([np.bincount(row,minlength=n) for row in boot]).astype(float)
    means=(freq@dt)/n
    summary=csvrows(prefix+'b1.csv');assert [r['case'] for r in summary]==ORDER
    for j,row in enumerate(summary):same_stats(row,dt[:,j])
    pairs=csvrows(prefix+'b1_paired.csv')
    assert len(set((v['case'],v['reference']) for v in pairs))==36==len(pairs)
    for p in pairs:
        i,j=ORDER.index(p['reference']),ORDER.index(p['case'])
        x,y=dt[:,i],dt[:,j];v=summary[j]
        lo,hi=np.percentile(means[:,i]/means[:,j],[2.5,97.5])
        a,b=np.percentile(means[:,i]-means[:,j],[2.5,97.5])
        checks=dict(speed=x.mean()/y.mean(),speed_lo=lo,speed_hi=hi,saved_ms=(x-y).mean(),
             saved_lo_ms=a,saved_hi_ms=b,median_ratio=np.median(x)/np.median(y),
             median_of_ratios=np.median(x/y),faster_rounds=np.count_nonzero(x>y),ties=np.count_nonzero(x==y),
             forward_speed=x[::2].mean()/y[::2].mean(),reverse_speed=x[1::2].mean()/y[1::2].mean(),
             forward_saved_ms=np.mean(x[::2]-y[::2]),reverse_saved_ms=np.mean(x[1::2]-y[1::2]))
        for k,value in checks.items():
            close(p[k],value)
            if i in (1,2,4,5):
                col='speed_vs_'+ORDER[i]+k[5:] if k.startswith('speed') else k+'_vs_'+ORDER[i]
                close(v[col],value)
    return dt
def reconstruct(s,spec):
    h=s['cpu_ns'];g=s['cuda_ms']
    assert all(s['start_ns']<=a<=b<=s['end_ns'] for _,a,b in h)
    host={name:(b-a)/1e6 for name,a,b in h}
    stamps=np.array([v for k,v in g],float)
    durations=np.diff(stamps,prepend=0.)
    assert np.isfinite(stamps).all() and durations.min()>=0 and stamps[-1]>0
    val={name:dt for (name,_),dt in zip(g,durations)}
    assert len(g)==len(val)
    expected=['image_state_transfer','context_transfer','noise','vae','state_minmax','proprio','vision_prepare','attention_mask','vision_prefill','action_context','scheduler']
    result=dict(total=duration(s),input=host['images_state']+val['image_state_transfer']+val['context_transfer']+val['state_minmax'],
        text=host['prompt']+host['lookup']+val['action_context'],vae=val['vae'],
        vision=val['vision_prepare']+val['attention_mask']+val['vision_prefill'],
        conditioning=val['proprio']+val['noise'],solver_dispatch=val['scheduler']+host['dispatch'],
        action=0.,postprocess=val['inverse_minmax']+val['return_cpu']+host['gripper'])
    for j,slots in enumerate(spec['steps_slots'],1):
        p=f'{j}.'
        groups=['prelude']+['core'+str(i+1) for i in range(4) if any(3+i*6<=slot<=8+i*6 for slot in slots)]+['coda']
        expected.extend(p+name for name in ['time_step_condition','input_projection','indices',*groups,'output_projection','update'])
        act=sum(val[p+name] for name in [*groups,'input_projection','output_projection'])
        conditions=val[p+'time_step_condition']
        update=val[p+'indices']+val[p+'update']
        result['action']+=act
        result['conditioning']+=conditions
        result['solver_dispatch']+=update
        result[p+'action']=act;result[p+'step']=act+conditions+update
    assert expected+['inverse_minmax','return_cpu']==[k for k,v in g]
    result['other']=result['total']-stamps[-1]-sum(host[k] for k in ('dispatch','images_state','prompt','lookup','gripper'))
    result['vision_with_vae']=result['vae']+result['vision'];result['non_action']=result['total']-result['action']
    result['other_excluding_action_vision_vae']=result['non_action']-result['vision_with_vae']
    result['other_excluding_action_vision']=result['non_action']-result['vision']
    result['solver']=val['scheduler']+sum(val[f'{j}.update'] for j in range(1,spec['N']+1))
    result['dispatch']=result['solver_dispatch']-result['solver']
    result['input_transfer']=result['input']-host['images_state']-val['state_minmax']
    result.update({'leaf.'+k:v for k,v in val.items()})
    for k,v in host.items():result[('leaf.' if k in ('dispatch','images_state','prompt','lookup','gripper') else 'overlay.')+k]=v
    return result
def check_profile(dataset,plain,m,plans):
    table=csvrows('module_rounds.csv')
    assert len(table)==(120+48)*6
    lookup={(int(r['batch']),int(r['round']),r['case']):r for r in table}
    calc={};controls={}
    for sz,group in dataset.items():
        for j,record in enumerate(group):
            for pos,s in enumerate(record['samples']):
                k=s['case'];key=(sz,k)
                base=plain[j]['samples'][pos] if sz==1 else s['control']
                assert s['hashes']==base['hashes'] and k==base['case']
                controls.setdefault(key,[]).append(duration(base))
                d=reconstruct(s,plans[k])
                for field,val in d.items():calc.setdefault((sz,k,field),[]).append(val)
                line=lookup[sz,j,k]
                close(line['profile_ms'],d['total']);close(line['control_ms'],duration(base))
                for field in GROUPS+['solver','dispatch','input_transfer']:close(line[field+'_ms'],d[field])
    found=set()
    for rec in csvrows('module_latency.csv'):
        sz,k,name=int(rec['batch']),rec['case'],rec['module']
        idx=(sz,k,name)
        if rec['status']!='online':
            assert int(rec['n'])==0 and rec['mean_ms']=='' and idx not in calc
            continue
        assert idx not in found
        found.add(idx)
        a=calc[idx];same_stats(rec,a)
        close(rec['share_pct'],100*np.mean(a)/np.mean(calc[sz,k,'total']))
        for ref,col in [(rec['reference'],'saved_vs_ref_ms'),('F150','saved_vs_F150_ms')]:
            if (sz,ref,name) in calc:close(rec[col],np.mean(calc[sz,ref,name])-np.mean(a))
    assert found==set(calc)
    n=0
    for rec in csvrows('action_steps.csv'):
        sz,k,j,part=int(rec['batch']),rec['case'],int(rec['step']),rec['module']
        name=('' if part in ('step','action') else 'leaf.')+f'{j}.{part}'
        idx=(sz,k,name)
        slots=plans[k]['steps_slots'][j-1]
        assert int(rec['depth'])==len(slots) and list(map(int,rec['slots'].split()))==slots
        if part.startswith('core'):
            r=int(part[-1])
            assert int(rec['blocks'])==len(set(slots)&set(range(3+(r-1)*6,3+r*6)))
        if idx in calc:same_stats(rec,calc[idx])
        else:assert part.startswith('core') and int(rec['n'])==int(rec['blocks'])==0
        n+=1
    assert n==2*sum(p['N'] for p in plans.values())*13
    for rec in csvrows('profile_overhead.csv'):
        sz,k=int(rec['batch']),rec['case']
        x=np.array(calc[sz,k,'total']);y=np.array(controls[sz,k])
        close(rec['instrumented_mean_ms'],x.mean());close(rec['control_mean_ms'],y.mean())
        close(rec['delta_mean_ms'],np.mean(x-y));close(rec['delta_pct'],100*np.mean(x-y)/np.mean(y))
    dec=csvrows('latency_decomposition.csv')
    assert len(dec)==6
    for rec in dec:
        k=rec['case'];ref='F60' if plans[k]['N']==2 else 'F150'
        assert rec['reference']==ref
        for action in (False,True):
            a,b,c=(np.mean(calc[1,i,'action'] if action else controls[1,i]) for i in ['F150',ref,k])
            q='action_' if action else ''
            for prefix,x,y in [('step_budget_',a,b),('skip_',b,c),('total_',a,c)]:
                close(rec[prefix+q+'saved_ms'],x-y);close(rec[prefix+q+'speed'],x/y)
            close(rec['action_ms' if action else 'total_ms'],c)
def verify(b1_only=False,limit=120):
    assert limit==120 or (limit==40 and b1_only)
    m=fixtures()
    plans=sealed(D/'plans/paths.json')
    assert set(plans)==set(ORDER)
    sessions={};signs={}
    plain,signs['b1']=validate_phase('b1',m,sessions,limit)
    check_plain(plain,m)
    outputs=['b1.csv','b1_rounds.csv','b1_paired.csv']
    if limit==40:outputs=['first40/'+name for name in outputs]
    if not b1_only:
        groups={}
        for sz in (1,4):
            phase='profile'+str(sz)
            groups[sz],signs[phase]=validate_phase(phase,m,sessions)
        check_profile(groups,plain,m,plans)
        outputs+=['module_latency.csv','action_steps.csv','module_rounds.csv','profile_overhead.csv','latency_decomposition.csv','timing.md']
    uuids={s['uuid'] for s in sessions.values()}
    shared=any(set(r['probe']['sample'].get('pids',[]))-{sessions[r['session']]['pid']} for r in plain)
    summary=dict(status='PASS',b1_rounds=len(plain),requests=sum(len(x['samples']) for x in plain),cases=len(ORDER),
        model=m['model_sha256'],noise=m['noise_sha256'],manifest_sha256=sha(MAN),warmup_minimum=20,raw=signs,
        sessions=sorted(sessions),device=next(iter(sessions.values()))['device'],uuid=sorted(uuids),shared=shared,
        files={k:sha(R/k) for k in outputs},review_sha256=sha(__file__),draws=10000,seed=14071224)
    if not b1_only:summary.update(profile_B1_rounds=len(groups[1]),profile_B4_rounds=len(groups[4]),instrumentation_agreement=True)
    name='first40.json' if limit==40 else 'b1.json' if b1_only else 'all.json'
    store(D/'checks/bench'/name,summary,replace=True)
    print('Verified',summary,flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--b1-only',action='store_true')
    ap.add_argument('--first40',action='store_true')
    args=ap.parse_args()
    verify(args.first40 or args.b1_only,40 if args.first40 else 120)
