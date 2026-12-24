"""Descriptive construction and paired-error diagnostics. Does not rank routes."""
from base12 import *
from collections import Counter,defaultdict
import csv, math
import numpy as np, pyarrow.parquet as pq
def scalar(x):return float(np.mean(x,dtype=np.float64))
def stats(y):
    out=dict(mean=scalar(y),positive=scalar(y>0),negative=scalar(y<0),equal=scalar(y==0),near_zero=scalar(np.abs(y)<=.001))
    for q,v in zip([1,5,10,25,50,75,90,95,99],np.percentile(y,[1,5,10,25,50,75,90,95,99])):out[f'q{q:02d}']=float(v)
    return out
def corr(a,b):
    if len(a)<2 or a.min()==a.max() or b.min()==b.max():return None
    return float(np.corrcoef(a,b)[0,1])
def ranks(a):
    v,rev,c=np.unique(a,return_inverse=True,return_counts=True)
    return (c.cumsum()-(c+1)*.5)[rev]
def sensitivity(k,y,z):
    assert len(k)==len(y)==len(z)>0
    top=math.ceil(len(k)/5)
    def best(a):return set(k[np.lexsort((k,-a))[:top]])
    strong=(np.abs(y)>.001)&(np.abs(z)>.001)
    disagree=(y.astype('f8')*z<0)
    return dict(n=len(y),pearson=corr(y,z),spearman=corr(ranks(y),ranks(z)),flip=scalar(disagree),
        sign_change=scalar(np.sign(y)!=np.sign(z)),both_clear=int(strong.sum()),both_clear_share=scalar(strong),
        both_clear_agreement=scalar(~disagree[strong]) if strong.any() else None,
        both_clear_flip=scalar(disagree[strong]) if strong.any() else None,
        both_clear_corr=corr(y[strong],z[strong]),common_slow=int(((y>.001)&(z>.001)).sum()),
        common_fast=int(((y<-.001)&(z<-.001)).sum()),top_n=top,top20_overlap=len(best(y)&best(z))/top)
def flat(prefix,d):return {prefix+'_'+k:v for k,v in d.items()}
def write_csv(path,records):
    f=io.StringIO(newline='')
    w=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n')
    w.writeheader();w.writerows(records)
    return put(path,f.getvalue().encode('utf-8'))
def collect(spec,routes,markers):
    n=read('plans/index.json')['windows']
    windows=pq.read_table('plans/windows.parquet',columns=['suite','task_id','split','key_sha256','episode_key','prompt_id']).to_pylist()
    keyarr=np.array([x['key_sha256'] for x in windows],dtype='S64')
    split=np.array([x['split'] for x in windows])
    task=np.array([f"{x['suite']}/{x['task_id']:02d}" for x in windows])
    episode=np.array([x['episode_key'] for x in windows])
    inst={f"{x['suite']}/{x['task_id']:02d}":x['instruction'] for x in pq.read_table('plans/episodes.parquet',columns=['suite','task_id','instruction']).to_pylist()}
    fields={};times=[];counts=Counter();gpu_s=Counter();pid_start={};pid_end={}
    start=float('inf');end=0
    def column(name):
        if name not in fields:fields[name]=np.full(n,np.nan,'f8')
        return fields[name]
    for marker in markers:
        m=read(marker)
        ids=[r for b in m['batches'] for r in b['rows']]
        start=min(start,m['started']);end=max(end,m['completed'])
        gpu_s[str(m['gpu'])]+=m['completed']-m['started'];counts[str(m['gpu'])]+=len(ids)
        pid_start[m['pid']]=min(pid_start.get(m['pid'],m['started']),m['started'])
        pid_end[m['pid']]=max(pid_end.get(m['pid'],0),m['completed'])
        def get(k):return unpack(OUT/m['files'][k]['path'])
        for r in routes:
            a=get(r)
            for name in ('E6','Eg','E','translation','rotation'):column(f'{r}_{name}')[ids]=a[name]
            for j in range(6):column(f'{r}_mae{j}')[ids]=a['mae'][:,j]
            if r!='S':
                labels=get('y'+r)
                for k in ('y','delta_E6','delta_Eg','delta_translation','delta_rotation'):column(f'{r}_{k}')[ids]=labels[k]
                if m['split']=='dev':column(f'{r}_audit')[ids]=get('audit_y'+r)['y']
        for batch in m['batches']:
            t=batch['timing'];times.append(t)
            for name in ('input_s','request_s','visual_s','main_s',*[r+'_s' for r in routes]):
                column(name)[batch['rows']]=1000*t[name]
    def timing(name):return 1000*scalar([t[name] for t in times if name in t])
    full=read('logs/start.json')['started']
    active=sum(gpu_s.values());resident=sum(pid_end[k]-v for k,v in pid_start.items())
    probe=read('checks/probe.json')
    total=dict(batches=len(times),real_slots=sum(counts.values()),windows_by_gpu=dict(counts),gpu_seconds_committed=dict(gpu_s),
        batch_ms={k:timing(k) for k in ['input_s','main_s','request_s','visual_s',*[r+'_s' for r in routes],*['audit_'+r+'_s' for r in routes]] if any(k in t for t in times)},
        gpu_hours_committed=active/3600,gpu_hours_worker_first_to_last_commit=resident/3600,started_bjt=now(full),first_request_bjt=now(start),last_commit_bjt=now(end),
        wall_to_last_commit_s=end-full,generation_wall_s=end-start,generation_samples_s=sum(counts.values())/(end-start),
        planning_batches_s=len(times)/(end-start),overall_samples_s=sum(counts.values())/(end-full),probe_peak_MiB=probe['observed_MiB'],
        reserved_peak_MiB=max([probe['reserved_MiB']]+[read(p)['reserved_MiB'] for p in (OUT/'runtime'/spec['version']).glob('live-*.json')]),
        allocated_peak_MiB=max([probe['allocated_MiB']]+[read(p)['allocated_MiB'] for p in (OUT/'runtime'/spec['version']).glob('live-*.json')]))
    def one(mask,r,part):
        y=fields[r+'_y'][mask];x=fields[r+'_delta_E6'][mask]
        assert len(y) and np.isfinite(y).all()
        out=dict(trajectories=len(set(episode[mask])),windows=len(y))
        for p in ('S',r):
            out.update({p+'_'+name:scalar(fields[p+'_'+name][mask]) for name in ['E6','Eg','E','translation','rotation',*['mae'+str(j) for j in range(6)]]})
        out.update({name:scalar(fields[r+'_'+name][mask]) for name in ['delta_E6','delta_Eg','delta_translation','delta_rotation']})
        out.update(flat('y',stats(y)))
        out.update(grip_direction_flip=scalar(x*y<0),grip_sign_change=scalar(np.sign(x)!=np.sign(y)),
            request_ms=scalar(fields['request_s'][mask]),main_ms=scalar(fields['main_s'][mask]),visual_ms=scalar(fields['visual_s'][mask]),
            S_ms=scalar(fields['S_s'][mask]),fast_ms=scalar(fields[r+'_s'][mask]))
        if part=='dev':out.update(flat('audit',sensitivity(keyarr[mask],y,fields[r+'_audit'][mask])))
        return out
    def summary(r):
        rows=[]
        for name in sorted(set(task)):
            m=task==name
            row=dict(task=name,instruction=inst[name],mean_request_ms=scalar(fields['request_s'][m]),mean_main_ms=scalar(fields['main_s'][m]))
            for s in ('train','dev'):row.update(flat(s,one(m&(split==s),r,s)))
            rows.append(row)
        assert len(rows)==40
        return rows,{s:one(split==s,r,s) for s in ['train','dev']}
    return total,{r:summary(r) for r in routes[1:]}
