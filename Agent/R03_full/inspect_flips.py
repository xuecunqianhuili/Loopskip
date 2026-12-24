"""Run after the complete SQL/JSON audit. Inspect committed episodes only."""
from pathlib import Path
import csv,json,sqlite3
from collections import Counter
from contextlib import closing
import math
R=Path(__file__).resolve().parent
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
def read(p):return json.loads(Path(p).read_text())
def segment(x):
    return [i for i in range(1,len(x)) if x[i][-1]!=x[i-1][-1]]
def first(seq):
    return next((j for j,x in enumerate(seq) if x),None)
def compare(a,b):
    diffs=[max(abs(x-y) for x,y in zip(p,q)) for p,q in zip(a,b)]
    return first(d>0 for d in diffs),diffs
def main():
    table=rows(R/'paired.csv')
    configs=list(dict.fromkeys(r['config'] for r in rows(R/'raw_index.csv')))
    assert len(configs)==2 and configs[0]=='j32' and len(table)==2000
    new=configs[1]
    index={(r['config'],r['suite'],r['task']):r for r in rows(R/'raw_index.csv')}
    diffs=[]
    bytask=[]
    for _,suite,t in [k for k in index if k[0]==new]:
        entries=[index[mode,suite,t] for mode in configs]
        js=[read(d['task_json']) for d in entries]
        tas=[r for r in table if r['suite']==suite and r['task']==t]
        counts=Counter(r['pair'] for r in tas)
        bytask.append(dict(suite=suite,task=t,name=js[0]['instruction'],j32=js[0]['successes'],new=js[1]['successes'],net=js[1]['successes']-js[0]['successes'],**{k:counts[k] for k in ['rescue','new_failure','both_fail','both_success','unmatched']}))
        for r in tas:
            if r['pair'] not in ('rescue','new_failure'):continue
            i=int(r['episode'])
            a=[]; states=[]
            for d,mode in zip(entries,configs):
                with closing(sqlite3.connect(Path(d['sqlite']).as_uri()+'?mode=ro&immutable=1',uri=True)) as db:
                    f=[json.loads(x[0]) for x in db.execute('select fields from step_rows where eid=? order by step_id',(r[mode+'_eid'],))]
                a.append([x['action'] for x in f]);states.append([x['state'] for x in f])
            ep=[j['episodes'][i] for j in js]
            traces=[e['trace'] for e in ep]
            n=min(map(len,a))
            assert len(a[0])==ep[0]['steps'] and len(a[1])==ep[1]['steps']
            ix,cmd=compare(*a)
            st,sd=compare(*states)
            assert ix is not None
            k=ix//10
            z=[tr[k] for tr in traces]
            hit=first((v['correction']['active'] if new=='comp' else v['anticipation']['joint']!=v['action_gears']) for v in traces[1])
            route=first((x['action_gears'],x['video_mode'])!=(y['action_gears'],y['video_mode']) for x,y in zip(*traces))
            batch=first(x['inference_batch']!=y['inference_batch'] for x,y in zip(*traces))
            gi=first(x[-1]!=y[-1] for x,y in zip(*a))
            def at(j):return None if j is None else 10*j
            rec=dict(suite=suite,task=int(t),episode=i,pair=r['pair'],instruction=js[0]['instruction'],initial_sha256=r['j32_initial_state_sha256'],first_effect=at(hit),first_cmd=ix,first_abs_max=cmd[ix],first_chunk_abs_max=max(cmd[10*k:10*k+10]),first_state=st,first_state_max=None if st is None else sd[st],first_route=at(route),first_batch=at(batch),first_grip=gi,cmd_before_effect=hit is None or ix<10*hit,shared_steps=n)
            for m,mode in enumerate(configs):
                flips=segment(a[m])
                rec.update({mode+'_'+key:value for key,value in dict(steps=len(a[m]),switches=len(flips),switch_at=flips,batch=z[m]['inference_batch'],route=z[m]['action_gears'],video=z[m]['video_depth'],command=a[m][ix],grip_at_difference=None if gi is None else a[m][gi][-1],eef_end=states[m][-1][:3]).items()})
            rec['method']=z[1].get('correction',z[1].get('anticipation'))
            diffs.append(rec)
    for fn,data in [('flips',diffs),('tasks',bytask)]:
        (R/(fn+'.json')).write_text(json.dumps(data,indent=2,allow_nan=False))
        if data:
            with (R/(fn+'.csv')).open('w') as f:
                w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
    print('flips by pair / command difference before first actual intervention')
    print(Counter((d['pair'],d['cmd_before_effect']) for d in diffs))
if __name__=='__main__':main()
