"""Native validation and ranking only. Never access any official episode here."""
import sys, csv,io
from evalproto import D,canonical,read,atomic,digest,now
from reviewb import axes,receipt,records,summary
from pathlib import Path
def text(rows):
    f=io.StringIO(newline='')
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader();w.writerows(rows)
    return f.getvalue().encode()
def commit(k,value,readonly=False):
    path=D/k
    if path.exists() or readonly:
        assert (path.read_bytes()==value if isinstance(value,bytes) else read(path)==value),k
    else:atomic(path,value,raw=isinstance(value,bytes))
def emp(k,blocks):
    rows,ref,_=records(k,blocks)
    d={}
    for v,r in zip(rows,ref):
        n=v['success']-r['success']
        t='rescue' if n>0 else 'loss' if n<0 else 'both_success' if v['success'] else 'both_fail'
        z=d.setdefault(t,dict(n=0,off42=0,switched=0,requests=0,fast=0,slow=0,step_diff=0))
        z['n']+=1;z['off42']+=int(v['variant']);z['switched']+=int(v['switches']>0)
        z['requests']+=len(v['tiers']);z['fast']+=v['tiers'].count(39);z['slow']+=v['tiers'].count(45)
        z['step_diff']+=v['steps']-r['steps']
    return d
def score(cases,blocks,timing,phase,readonly):
    s=receipt(cases,blocks,timing)
    s['outcomes']={k:emp(k,blocks) for k in cases}
    commit('review/'+phase+'.json',s,readonly)
    for v in s['candidates']:print(phase,v['case'],v['success'],'/',v['n'],'ref',v['ref'],'W/L',v['W'],v['L'],'Long',v['long'],'mean',v['mean'],'ms',v['extra_ms'],'var',v['episodes_vary'])
    print('order',s['order'])
    return s
def screen(readonly=False):
    group='C1+C2+C3+C4'
    timing=group if (D/'dev/timing'/group/'latency.json').is_file() else None
    candidates=[k for k in group.split('+') if ('dev',0) in axes([k])]
    assert all(k in candidates for k in ['C1','C2'])
    stat=score(candidates,[('dev',0)],timing,'screen',readonly)
    order=stat['order'];cases=order[:2]
    # Keep the best raw success among budget-eligible options when a tie-break changed the lead.
    matched=[s for s in stat['candidates'] if s['dynamic'] and s['matched']]
    best=max([v['net'] for v in matched],default=-10000)
    eligible=[s for s in stat['candidates'] if s['dynamic'] and (s['matched'] or (s['mean']<41.9 and s['net']>best))]
    if eligible:
        high=max(v['net'] for v in eligible)
        if not any(v['net']==high and v['case'] in cases for v in eligible):
            cases[1]=next(k for k in order if any(v['net']==high and v['case']==k for v in eligible))
    plan=dict(cases=cases,screen=digest(D/'review/screen.json'),protocol=read('plans/protocol.json')['signature'],timing=timing)
    commit('plans/shortlist.json',dict(spec=plan,signature=canonical(plan)),readonly)
    return cases
def select(readonly=False):
    shortlist=read('plans/shortlist.json')
    cases=screen(True)
    info=shortlist['spec'];assert shortlist['signature']==canonical(info)
    blocks=axes(cases)
    timing=info['timing']
    s=score(cases,blocks,timing,'pooled',readonly)
    tables=[]
    for stage,i in blocks:
        z=score(cases,[(stage,i)],timing,f'{stage}_{i}',readonly) if (stage,i)!=('dev',0) else read('review/screen.json')
        for v in z['candidates']:tables.append(dict(sample=stage+'_'+str(i),**v))
    for v in s['candidates']:tables.append(dict(sample='pooled',**v))
    commit('results/candidates.csv',text(tables),readonly)
    plan=dict(**info,blocks=[list(v) for v in blocks],table=digest('results/candidates.csv'),pooled=digest('review/pooled.json'))
    commit('plans/finalists.json',dict(spec=plan,signature=canonical(plan)),readonly)
if __name__=='__main__':
    f=screen if sys.argv[1]=='screen' else select
    f('--readonly' in sys.argv)
