"""Build B1 paired summaries and separate, non-overlapping module accounts from raw clocks."""
from benchio import *

SEED=14071224
DRAWS=10000
def elapsed(s):return (s['end_ns']-s['start_ns'])*1.e-6
def summary(a):
    x=np.array(a,float)
    q=np.percentile(x,[50,90,95])
    return dict(n=len(x),mean_ms=x.mean(),p50_ms=q[0],p90_ms=q[1],p95_ms=q[2],std_ms=x.std(ddof=1))
def pair(x,y,ix):
    # reference x, candidate y; positive milliseconds denote a saving.
    a=x[ix].mean(1);b=y[ix].mean(1)
    lo,hi=np.quantile(a/b,[.025,.975])
    dl,dh=np.quantile(a-b,[.025,.975])
    order=lambda k:x[k::2].mean()/y[k::2].mean()
    return dict(faster_rounds=int((x>y).sum()),ties=int((x==y).sum()),saved_ms=(x-y).mean(),
        saved_lo_ms=dl,saved_hi_ms=dh,speed=x.mean()/y.mean(),speed_lo=lo,speed_hi=hi,
        median_ratio=np.median(x)/np.median(y),median_of_ratios=np.median(x/y),
        forward_speed=order(0),reverse_speed=order(1),reverse_minus_forward=order(1)-order(0),
        forward_saved_ms=(x[::2]-y[::2]).mean(),reverse_saved_ms=(x[1::2]-y[1::2]).mean())
def allrounds(phase):
    h=digest(MANIFEST)
    return [verified_round(phase,j,h) for j in range(nr(phase))]
def localpath(name):return RES/name
def write(name,rows):
    return store(localpath(name),rows,replace=True)
def b1(limit=120):
    assert limit in (40,120)
    prefix="first40/" if limit==40 else ""
    plan=sealed(MANIFEST)
    z=[verified_round('b1',j,digest(MANIFEST)) for j in range(limit)]
    timed={k:np.empty(limit) for k in CASES}
    raw=[]
    for r in z:
        j=r['round'];w=plan['b1'][j]
        for s in r['samples']:timed[s['case']][j]=elapsed(s)
    for r in z:
        j=r['round'];w=plan['b1'][j]
        for index,s in enumerate(r['samples']):
            case=s['case'];dt=elapsed(s)
            raw.append(dict(round=j,case=case,position=index,direction='reverse' if j%2 else 'forward',suite=w['suite'],
                     task_id=w['task_id'],episode=w['episode'],wave=w['wave'],slot=w['slot'],input_sha256=w['input_sha256'],
                     gpu=r['gpu'],uuid=r['uuid'],session=r['session'],probe_utc=r['probe']['utc'],
                     start_ns=s['start_ns'],end_ns=s['end_ns'],elapsed_ms=dt,
                     F150_saved_ms=timed['F150'][j]-dt,F60_saved_ms=timed['F60'][j]-dt,
                     raw_sha256=s['hashes']['physical'][0],command_sha256=s['hashes']['commands'][0]))
    write(prefix+'b1_rounds.csv',raw)
    boot=np.random.default_rng(SEED).integers(0,limit,size=(DRAWS,limit))
    pairs=[];rows=[]
    for case,y in timed.items():
        row=dict(case=case,**summary(y))
        for ref,x in timed.items():
            q=pair(x,y,boot)
            pairs.append(dict(case=case,reference=ref,n=len(y),**q))
            if ref in ('F150','F60','P90-B','P42'):
                for k,val in q.items():
                    name='speed_vs_'+ref+k[5:] if k.startswith('speed') else k+'_vs_'+ref
                    row[name]=val
        rows.append(row)
    write(prefix+'b1.csv',rows)
    write(prefix+'b1_paired.csv',pairs)
    print('B1 summary',[(x['case'],round(x['mean_ms'],3),round(x['speed_vs_F150'],4)) for x in rows],flush=True)
    return timed

INPUT=['images_state','image_state_transfer','context_transfer','state_minmax']
CONDITION=['noise','proprio']
VISION=['vision_prepare','attention_mask','vision_prefill']
TEXT=['prompt','lookup','action_context']
POST=['inverse_minmax','return_cpu','gripper']
ACTION=['input_projection','prelude','core1','core2','core3','core4','coda','output_projection']
CPU=['images_state','prompt','lookup','gripper','dispatch']
GROUPS=['input','text','vae','vision','conditioning','action','solver_dispatch','postprocess','other']
def breakdown(s,spec):
    wall=elapsed(s)
    cpu={n:(b-a)*1e-6 for n,a,b in s['cpu_ns']}
    times={n:cpu[n] for n in CPU}
    prev=0.
    for k,stop in s['cuda_ms']:
        assert stop>=prev and k not in times
        times[k]=stop-prev;prev=stop
    members=dict(input=INPUT,text=TEXT,vae=['vae'],vision=VISION,conditioning=CONDITION.copy(),
                 action=[],solver_dispatch=['dispatch','scheduler'],postprocess=POST)
    for j in range(1,spec['N']+1):
        p=f'{j}.'
        members['conditioning'].append(p+'time_step_condition')
        members['solver_dispatch']+=[p+'indices',p+'update']
        members['action']+=[p+k for k in ACTION if p+k in times]
    assert sorted(sum(members.values(),[]))==sorted(times)
    subtotal={g:sum(times[k] for k in names) for g,names in members.items()}
    subtotal['other']=wall-sum(subtotal.values())
    values=dict(total=wall,**subtotal,vision_with_vae=subtotal['vision']+subtotal['vae'],
                non_action=wall-subtotal['action'],
                other_excluding_action_vision_vae=wall-subtotal['action']-subtotal['vision']-subtotal['vae'],
                other_excluding_action_vision=wall-subtotal['action']-subtotal['vision'])
    for j in range(1,spec['N']+1):
        p=f'{j}.'
        values[p+'action']=sum(times[k] for k in members['action'] if k.startswith(p))
        values[p+'step']=sum(v for k,v in times.items() if k.startswith(p))
    values['dispatch']=times['dispatch']+sum(v for k,v in times.items() if k.endswith('.indices'))
    values['solver']=times['scheduler']+sum(v for k,v in times.items() if k.endswith('.update'))
    values['input_transfer']=times['image_state_transfer']+times['context_transfer']
    for k,v in times.items():values['leaf.'+k]=v
    for k,v in cpu.items():
        if k not in CPU:values['overlay.'+k]=v
    return values,members
def metadata(spec,members):
    lines=[('total','','CPU wall','total')]
    lines.extend((k,'total','mixed' if k in ['input','text','solver_dispatch','postprocess'] else 'residual' if k=='other' else 'CUDA stream','exclusive') for k in GROUPS)
    lines.extend([('dispatch','solver_dispatch','mixed','alternate'),('solver','solver_dispatch','CUDA stream','alternate'),
                  ('input_transfer','input','CUDA stream','alternate')])
    lines.extend([('vision_with_vae','total','CUDA stream','alternate'),('non_action','total','mixed','alternate')])
    lines.extend([(k,'total','mixed','alternate') for k in ['other_excluding_action_vision_vae','other_excluding_action_vision']])
    for j in range(1,spec['N']+1):
        lines.extend([(f'{j}.action','action','CUDA stream','child'),(f'{j}.step','total','CUDA stream','alternate')])
    for g,names in members.items():
        for name in names:
            parent=f"{name.split('.')[0]}.action" if g=='action' else g
            lines.append(('leaf.'+name,parent,'CPU' if name in CPU else 'CUDA stream','child'))
    for k in ['noise_draw','text_stack','mask_stack','terminal_sync']+[f'{j}.schedule_index' for j in range(1,spec['N']+1)]:
        parent='leaf.noise' if k=='noise_draw' else 'other' if k=='terminal_sync' else 'leaf.context_transfer' if 'stack' in k else 'leaf.'+k.split('.')[0]+'.indices'
        lines.append(('overlay.'+k,parent,'CPU','overlap'))
    return lines
def per_case(phase,plans,plain):
    counts=nr(phase);records=allrounds(phase)
    batch=1 if phase=='profile1' else 4
    values={k:[] for k in CASES};members={}
    raw=[];overheads=[];module=[];steps=[]
    controls={k:[] for k in CASES}
    for row in records:
        j=row['round']
        for s in row['samples']:
            k=s['case']
            d,members[k]=breakdown(s,plans[k])
            values[k].append(d)
            base=plain[k][j] if batch==1 else elapsed(s['control'])
            controls[k].append(base)
            raw.append(dict(batch=batch,round=j,case=k,session=row['session'],gpu=row['gpu'],uuid=row['uuid'],
                           control_ms=base,profile_ms=d['total'],overhead_ms=d['total']-base,
                           **{n+'_ms':d[n] for n in GROUPS+['vision_with_vae','non_action','solver','dispatch','input_transfer']}))
    series={k:{a:np.array([d[a] for d in vs]) for a in vs[0]} for k,vs in values.items()}
    for case,d in series.items():
        spec=plans[case]
        ref='F60' if spec['N']==2 else 'F150'
        base=np.array(controls[case])
        own=d['total']
        overheads.append(dict(batch=batch,case=case,n=counts,control_mean_ms=base.mean(),instrumented_mean_ms=own.mean(),
           delta_mean_ms=(own-base).mean(),delta_pct=100*(own.mean()/base.mean()-1),
           delta_p50_ms=np.median(own-base),delta_p95_ms=np.percentile(own-base,95)))
        meta=metadata(spec,members[case])
        assert set(k for k,*_ in meta)==set(d)
        def append(name,parent,device,kind,execution='online'):
            row=dict(batch=batch,case=case,unit='ms/request' if batch==1 else 'ms/batch',module=name,parent=parent,clock=device,
                     accounting=kind,status=execution,reference=ref)
            if execution=='online':
                a=d[name]
                row.update(**summary(a),share_pct=100*a.mean()/own.mean(),
                    saved_vs_ref_ms=(series[ref][name]-a).mean() if name in series[ref] else '',
                    saved_vs_F150_ms=(series['F150'][name]-a).mean() if name in series['F150'] else '')
            else:row['n']=0
            module.append(row)
        for rec in meta:append(*rec)
        for k in ('tokenize','encode_text'):append(k,'text','offline','excluded','precomputed')
        for j,slots in enumerate(spec['steps_slots'],1):
            step_ref='F150' if spec['N']==5 else 'F60'
            p=f'{j}.'
            for name in ['step','action','time_step_condition','indices',*ACTION,'update']:
                key=(p if name in ['step','action'] else 'leaf.'+p)+name
                a=d.get(key)
                block_count=''
                if name.startswith('core'):
                    i=int(name[-1])
                    block_count=sum(3+6*(i-1)<=s<3+6*i for s in slots)
                    assert bool(block_count)==(a is not None)
                    if a is None:append(key,p+'action','CUDA stream','child','skipped')
                elif name in ('prelude','coda'):block_count=3
                elif name=='action':block_count=len(slots)
                parent='total' if name=='step' else 'step' if name not in ACTION else 'action'
                row=dict(batch=batch,case=case,step=j,depth=len(slots),mode=spec['modes'][j-1],slots=' '.join(map(str,slots)),mask='/'.join(x or '-' for x in spec['masks'][j-1]),
                    t=spec['schedule'][j-1]['t'],d=spec['d'],module=name,parent=parent,blocks=block_count,clock='CUDA stream',
                    unit='ms/request' if batch==1 else 'ms/batch',status='skipped' if a is None else 'online',reference=step_ref)
                if a is None:row['n']=0
                else:row.update(**summary(a),saved_vs_ref_ms=(series[step_ref][key]-a).mean())
                steps.append(row)
    return series,raw,overheads,module,steps
def decomposition(plain,s):
    rows=[]
    for case in CASES:
        ref='F150' if case in CASES[:3] else 'F60'
        t0,t1,t2=[plain[k].mean() for k in ['F150',ref,case]]
        a0,a1,a2=[s[k]['action'].mean() for k in ['F150',ref,case]]
        rows.append(dict(case=case,reference=ref,F150_ms=t0,reference_ms=t1,total_ms=t2,
           step_budget_saved_ms=t0-t1,skip_saved_ms=t1-t2,total_saved_ms=t0-t2,
           step_budget_speed=t0/t1,skip_speed=t1/t2,total_speed=t0/t2,
           F150_action_ms=a0,reference_action_ms=a1,action_ms=a2,
           step_budget_action_saved_ms=a0-a1,skip_action_saved_ms=a1-a2,total_action_saved_ms=a0-a2,
           step_budget_action_speed=a0/a1,skip_action_speed=a1/a2,total_action_speed=a0/a2))
    return rows
def modules():
    plain=b1()
    plans=sealed(PLAN/'paths.json')
    p1=per_case('profile1',plans,plain)
    p4=per_case('profile4',plans,plain)
    for j,name in enumerate(['module_rounds.csv','profile_overhead.csv','module_latency.csv','action_steps.csv'],1):
        write(name,p1[j]+p4[j])
    write('latency_decomposition.csv',decomposition(plain,p1[0]))
    from bench_document import publish
    publish()
if __name__=='__main__':modules()
