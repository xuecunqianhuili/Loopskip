"""Analyze complete paired records with shared task-stratified resampling draws."""
import csv,io,itertools,json,math
from collections import Counter,defaultdict
import numpy as np
from scipy.stats import binomtest
from common import OUT,C,read,digest,SUITES,save
from protocol09 import atomic
R=OUT/'results'
TASKS=list(itertools.product(SUITES,range(10)))
KEYS=[(s,t,i) for s,t in TASKS for i in range(50)]
LABEL={(x['suite'],x['task']):x['language'] for x in read(C/'eval_tasks.json')['tasks']}
assert set(LABEL)==set(TASKS)
SCOPES=dict(all=list(range(40)),first_three=list(range(30)),**{x:list(range(10*i,10*i+10)) for i,x in enumerate(['Spatial','Object','Goal','Long'])},
            Long_2_4_6_8=[32,34,36,38],**{f'Long_{i}':[30+i] for i in (2,4,6,8)})
PAIRS=('CS','AC','BA','AS','BS')
STATES=('fast_only','slow_only','both','neither')
def table(path,items):
    assert items
    out=io.StringIO()
    writer=csv.DictWriter(out,fieldnames=list(items[0]),lineterminator='\n')
    writer.writeheader()
    for r in items:
        assert set(r)==set(items[0])
        writer.writerow(r)
    atomic(path,out.getvalue().encode(),raw=True)
def readcsv(p):
    with p.open() as f:return list(csv.DictReader(f))
def ms(seq,name):
    return {name+'_'+k+'_ms':v for k,v in zip(['mean','p50','p95'],[np.mean(seq),*np.percentile(seq,[50,95])])}
def bootstrap(win):
    rng=np.random.default_rng(42)
    draws=np.empty((40,10000),dtype=np.int16)
    for t in range(40):
        ix=rng.integers(0,50,size=(10000,50))
        draws[t]=win[t][ix].sum(axis=1)
    return draws
def compare(x,y,boot,ix):
    a,b=x[ix].astype(bool),y[ix].astype(bool)
    w,l=int((a&~b).sum()),int((~a&b).sum())
    lo,hi=np.percentile(boot[ix].sum(0)*100./a.size,[2.5,97.5])
    return dict(n=a.size,success_X=int(a.sum()),success_Y=int(b.sum()),both_success=int((a&b).sum()),both_failure=int((~a&~b).sum()),
        W=w,L=l,discordant=w+l,net=w-l,delta_pp=(w-l)*100./a.size,mcnemar_p=binomtest(w,w+l).pvalue if w+l else 1.,ci95_lo_pp=lo,ci95_hi_pp=hi)
def time_pair(x,y,mask,ix):
    common=mask[ix]
    res=dict(n_both_success=int(common.sum()))
    for j,k in enumerate(['wall_s','planning_s']):
        a,b=x[ix,...,j][common],y[ix,...,j][common]
        res.update({s+k:v for s,v in zip(('x_','y_','delta_'),(np.mean(a),np.mean(b),np.mean(a-b)) if len(a) else ('NA',)*3)})
    return res
def read_group(model,route,seed,anchors,tab):
    case=f'{model}_{route}{seed}'
    base=dict(model=model,path=route,noise_seed=seed)
    d=R/case
    run=read(d/'run.json')
    review=read(C/f'raw_{case}.json')
    assert run['episodes']==2000 and run['episodes_sha256']==digest(d/'episodes.jsonl')==review['episodes_sha256']
    assert review['status']=='PASS' and review['run_sha256']==digest(d/'run.json')
    idx={};requests=[];batches={};measures=[]
    with (d/'episodes.jsonl').open() as f:
        for line in f:
            r=json.loads(line)
            k=r['suite'],r['task_id'],r['episode']
            assert k not in idx and r['case']==case and all(r[n]==v for n,v in base.items())
            assert r['instruction']==LABEL[k[:2]]
            anchor=tuple(r[j] for j in ['initial_state_sha256','first_frame_sha256','gpu','uuid','worker','wave','slot','egl','pci'])+(r['camera_sha256'][0],r['proprio_sha256'][0])
            requests.extend(r['request_ms'])
            for j,val in enumerate(r['batch_ms']):assert batches.setdefault((r['wave'],j),val)==val
            idx[k]=dict(anchor=anchor,action=r['action_sha256'],**{f:r[f] for f in ['success','wall_s','planning_s','requests','steps','loop_calls','action_calls']})
            if k[0]==SUITES[-1]:
                arr=np.array(r['commands'][:100],np.float32).astype('float64')
                boundary=np.arange(1,len(arr))%8==0
                sq=np.diff(arr[:,:6],axis=0)**2
                measures.append(dict(**base,task_id=k[1],episode=k[2],observed=len(arr),boundary_mse=sq[boundary].mean(),
                    inside_mse=sq[~boundary].mean(),switches=int(np.count_nonzero(np.diff(arr[:,6])))))
    assert set(idx)==set(KEYS) and len(measures)==500
    if anchors:assert anchors.keys()==idx.keys()
    for k,row in idx.items():assert anchors.setdefault(k,row['anchor'])==row['anchor']
    tab['long_first100'].extend(measures)
    win=np.array([idx[k]['success'] for k in KEYS],dtype=np.int8).reshape(40,50)
    times=np.array([[idx[k]['wall_s'],idx[k]['planning_s']] for k in KEYS]).reshape(40,50,2)
    tasks=[]
    for t,(s,i) in enumerate(TASKS):
        group=[idx[s,i,e] for e in range(50)]
        ok=win[t].astype(bool)
        whole=times[t,:,0]
        tasks.append(dict(**base,suite=s,task_id=i,instruction=LABEL[s,i],n=50,success=int(ok.sum()),success_rate=ok.mean(),
            mean_wall_s=whole.mean(),p50_wall_s=np.percentile(whole,50),p95_wall_s=np.percentile(whole,95),
            mean_planning_s=times[t,:,1].mean(),mean_request_ms=1000*times[t,:,1].sum()/sum(a['requests'] for a in group),
            success_mean_wall_s=whole[ok].mean() if ok.any() else 'NA',success_n=int(ok.sum()),
            **{'mean_'+j:np.mean([a[j] for a in group]) for j in ('steps','requests','loop_calls','action_calls')}))
    for a,b in zip(tasks,readcsv(OUT/'review'/case/'per_task_time.csv'),strict=True):
        assert a.keys()==b.keys()
        for k,v in a.items():assert (v==b[k] if isinstance(v,str) else math.isclose(v,float(b[k]),abs_tol=1e-9)),(case,k,v,b[k])
    tab['per_task_time'].extend(tasks)
    table(d/'per_task_time.csv',tasks)
    b1=read(R/f'b1_{model}_{seed}.json')
    stat=b1['routes'][route]
    summ=dict(case=case,**base,n=2000,success=int(win.sum()),success_pct=win.mean()*100,
        **{k:int(win[ix].sum()) for k,ix in SCOPES.items() if k!='all'},
        mean_wall_s=times[...,0].mean(),mean_planning_s=times[...,1].mean(),B1_mean_ms=stat['wall_ms']['mean'],
        B1_p95_ms=stat['wall_ms']['p95'],speedup=stat['speedup_vs_S'],shared=b1['shared'],reused=False,
        **{'long_'+k:np.mean([r[k] for r in measures]) for k in ('boundary_mse','inside_mse','switches')},
        long_short=sum(r['observed']<100 for r in measures))
    assert summ['success']==review['success'] and summ['Long']==review['long_success']
    tab['summary'].append(summ)
    latency=dict(case=case,**base,net_s=run['wall_s'],full_elapsed_s=run['full_elapsed_s'],within_1h=run['full_elapsed_s']<=3600,
        episodes_per_hour=run['episodes_per_hour'],full_episodes_per_hour=run['full_episodes_per_hour'],
        batches=len(batches),requests=len(requests),mean_requests=len(requests)/2000,
        padding_rate=1-len(requests)/(4*len(batches)),peak_GiB=run['peak_GiB'],reserved_GiB=run['reserved_GiB'],nvml_peak_MiB=run['nvml_peak_MiB'],
        **ms(list(batches.values()),'batch'),**ms(requests,'request'),b1_shared=b1['shared'],B1_n=stat['n'],speedup_vs_S=stat['speedup_vs_S'],
        **{'B1_'+k+'_'+q:v for k in ('wall_ms','vae_event_ms','prefill_event_ms','action_event_ms','denorm_event_ms','model_event_ms') for q,v in stat[k].items()})
    for k in ('padding_rate','batches','requests'):assert latency[k]==review[k]
    for k in ('batch','request'):
        for q,val in review[k+'_ms'].items():assert math.isclose(latency[k+'_'+q+'_ms'],val,abs_tol=1e-8)
    tab['latency'].append(latency)
    table(d/'summary.csv',[summ]);table(d/'latency.csv',[latency])
    return win,times,bootstrap(win),idx

def analyze(model,anchors,tab):
    values={}
    for seed in [42,43]:
        for r in 'SCAB':
            values[seed,r]=read_group(model,r,seed,anchors,tab)
        for x,y in PAIRS:
            a,t,ax,ia=values[seed,x]
            b,u,by,ib=values[seed,y]
            assert ia.keys()==ib.keys() and all(ia[k]['anchor']==ib[k]['anchor'] for k in ia)
            pair=dict(model=model,noise_seed=seed,comparison=x+'-'+y)
            for k,ix in list(SCOPES.items())+[('task',[t]) for t in range(40)]:
                task=k=='task'
                s,i=TASKS[ix[0]] if task else ('','')
                item=compare(a,b,ax-by,ix)
                desc=dict(suite=s,task_id=i,instruction=LABEL[s,i] if task else '')
                if task:tab['per_task'].append(dict(**pair,**desc,**item))
                else:tab['paired'].append(dict(**pair,scope=k,**item))
                tab['paired_time'].append(dict(**pair,scope=k,**desc,**time_pair(t,u,(a&b).astype(bool),ix)))
    for r in 'SCAB':
        a,b=[values[seed,r][0].astype(bool) for seed in (42,43)]
        for s,ix in SCOPES.items():
            mask=a[ix]^b[ix]
            tab['noise'].append(dict(model=model,path=r,scope=s,n=mask.size,both_success=int((a[ix]&b[ix]).sum()),
                flips=int(mask.sum()),flip_rate=mask.mean(),only42=int((a[ix]&~b[ix]).sum()),only43=int((b[ix]&~a[ix]).sum())))
    for route in 'AB':
        def outcome(seed):
            x,y=[values[seed,r][0].astype(bool) for r in (route,'S')]
            return np.select([x&~y,~x&y,x&y],STATES[:3],default='neither')
        a,b=outcome(42),outcome(43)
        for scope,ix in SCOPES.items():
            h=Counter(zip(a[ix].flat,b[ix].flat))
            for left,right in itertools.product(STATES,repeat=2):
                tab['transition'].append(dict(model=model,fast=route,scope=scope,state_42=left,state_43=right,n=h[left,right]))
            same=sum(h[v,v] for v in STATES[:2]);reverse=h['fast_only','slow_only']+h['slow_only','fast_only']
            flat=sum(h[v,w] for v in STATES[:2] for w in STATES[2:])
            new=sum(h[v,w] for v in STATES[2:] for w in STATES[:2])
            for n,z in [(42,a[ix]),(43,b[ix])]:
                tab['complementarity'].append(dict(model=model,fast=route,scope=scope,noise_seed=n,n=z.size,
                    fast_only=int((z=='fast_only').sum()),slow_only=int((z=='slow_only').sum()),
                    fast_only_rate=(z=='fast_only').mean(),slow_only_rate=(z=='slow_only').mean(),
                    union=int((z!='neither').sum()),union_rate=(z!='neither').mean(),same_direction=same,
                    reversed=reverse,flattened=flat,new_disagreement=new,slow_only_both=h['slow_only','slow_only']))
    for k in KEYS:
        t=TASKS.index(k[:2]);e=k[2]
        tab['pair_index'].append(dict(model=model,suite=k[0],task_id=k[1],episode=e,initial_state_sha256=anchors[k][0],first_frame_sha256=anchors[k][1],
            gpu=anchors[k][2],worker=anchors[k][4],wave=anchors[k][5],slot=anchors[k][6],
            **{r+str(seed):int(v[0][t,e]) for (seed,r),v in values.items()}))
def main():
    tab=defaultdict(list);anchors={}
    models=['C3','M1'] if read(OUT/'plans/decision_42.json')['trigger'] else ['C3']
    for m in models:analyze(m,anchors,tab)
    assert len(tab['per_task_time'])==320*len(models)
    for name,items in tab.items():table(R/(name+'.csv'),items)
    for g in tab['summary']:
        case=R/g['case']
        for name in ('paired','per_task','paired_time'):
            matches=[v for v in tab[name] if v['model']==g['model'] and v['noise_seed']==g['noise_seed']
                     and g['path'] in v['comparison'].split('-')]
            table(case/(name+'.csv'),matches)
        # Each transition spans both noise seeds and compares a fast path with S.
        table(case/'transition.csv',[v for v in tab['transition'] if v['model']==g['model']])
    save(C/'analysis.json',dict(status='PASS',rows={k:len(v) for k,v in tab.items()},sha256={k:digest(R/(k+'.csv')) for k in tab}))
if __name__=='__main__':main()
