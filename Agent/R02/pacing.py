"""Continue the frozen round-robin list at a cohort boundary under changed CPU load.
Size only by timing, never by test status. One new trio is the smallest unit.
"""
from pathlib import Path
from campaign import B,C,D,R,LAST,run,capture,read,lines,native,os,json,time,hashlib,collections,np
def estimate():
    samples=collections.defaultdict(list); batches={}; suite_costs={}
    for f in B.glob('*/plan.json'):
        r=f.parent
        if r.name.startswith('cal'):continue
        plan,db,items,rows,err=native(r)
        for i,rec in rows.items():
            job=plan['queue'][i]
            if job['policy']!='JointFull':samples[job['suite']].append((rec['steps']+7)//8)
        if not r.name.startswith(('ext2','rescue')):continue
        if r.name.startswith(('ext24','ext25')):continue
        for p in (r/'traces').glob('*.plans.jsonl'):
            fd=p.open()
            for line in fd:
                if line.endswith('\n'):
                    x=json.loads(line)
                    batches[x['start']]=(x['batch'],x['server_ms']*.001,x['end'])
            fd.close()
    assert samples and batches
    keys=sorted(batches)[-18:]
    batch_cost=sum(batches[t][1] for t in keys)/sum(batches[t][0] for t in keys)
    full_cost=(batches[keys[-1]][2]-keys[0])*1e-9/sum(batches[t][0] for t in keys)
    cost=max(batch_cost,min(full_cost,batch_cost*1.25))
    for k,vals in samples.items():
        suite_costs[k]=round(np.mean(vals)*3*cost*1.1+45)
    return suite_costs,round(cost,3)
def serve(name,jobs):
    cfg=read(R/'harness_lock.json')
    s=run(name,jobs,cfg['wait_ms'])
    if not s or s['missing']:return False
    c=collections.defaultdict(dict);extra=[]
    for e in lines(B/name/'episodes.jsonl'):
        key=(e['suite'],e['task'],e['init'])
        row=c[key]
        assert row.setdefault('sha',e['initial_state_sha256'])==e['initial_state_sha256']
        row[e['policy']]=e['success']
    for (suite,t,i),rec in c.items():
        if rec['A'] and rec['G6'] and not rec['Joint']:
            extra.append(dict(policy='JointFull',suite=suite,task=t,init=i))
    if extra and time.time()<LAST:
        costs,_=estimate()
        if max(costs[e['suite']] for e in extra)/3<LAST-time.time()+340:
            run('jointfull_'+name,extra,cfg['wait_ms'])
        else:capture('pending_conditional',dict(control=extra))
    capture('paced_round_done',dict(name=name,trios=len(c)))
    return True
def main():
    assert os.environ['OMP_NUM_THREADS']=='6' and os.environ['CUDA_VISIBLE_DEVICES']==''
    cfg=read(R/'harness_lock.json')
    for f,h in cfg['fingerprint'].items():assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h
    for roster in sorted(C.glob('r2[0123]t??.json')):
        if time.time()>=LAST or (R/'stop_paced').exists():break
        name='ext'+roster.stem[1:]
        if (B/name/'summary.json').exists() and not read(B/name/'summary.json')['missing']:continue
        jobs=read(roster);budget=LAST-time.time()
        costs,rate=estimate()
        suites=list(dict.fromkeys(j['suite'] for j in jobs))
        full=sum(costs[k] for k in suites)
        capture('paced_forecast',dict(name=name,seconds_per_request=rate,budget_s=round(budget),estimated_trio_s=costs))
        if (B/name).exists() or (time.time()<1797376500 and full<=budget and not list(B.glob('rescue'+roster.stem[1:]+'*'))):
            if not serve(name,jobs):break
            continue
        for k in suites:
            partial='rescue'+roster.stem[1:]+'_'+k
            costs,rate=estimate()
            todo=[j for j in jobs if j['suite']==k]
            if (B/partial/'summary.json').exists() and not read(B/partial/'summary.json')['missing']:continue
            if time.time()>=LAST or (R/'stop_paced').exists() or (not (B/partial).exists() and costs[k]>LAST-time.time()+120):
                capture('paced_end',dict(name=partial,estimate=costs[k],remaining=round(LAST-time.time())))
                return
            capture('paced_trio',dict(name=partial,estimate=costs[k],remaining=round(LAST-time.time())))
            if not serve(partial,todo):return
if __name__=='__main__':main()
