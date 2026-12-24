from compare import *
def trace_stats(n,flag):
    data=collections.defaultdict(collections.Counter)
    cases=[]
    for j in load(n)['entries']:
        s,t=j['suite'],j['task']
        def records(g):return json.load(open(R/f'results/{g}/{s}/task{t:02d}.json'))['episodes']
        for e,f in zip(records('C'),records(n),strict=True):
            assert e['initial_state_sha256']==f['initial_state_sha256']
            x,y=e['trace'],f['trace']
            hit=[q['physical_step'] for q in y if q[flag]]
            def first(key):
                return next((a['physical_step'] for a,b in zip(x,y) if a[key]!=b[key]),None)
            a,b,c=map(first,['submitted_sha256','obs_hash','action_gears'])
            diff=bool(a is not None)
            before=diff and (not hit or a<hit[0])
            key=str(int(e['success']))+str(int(f['success']))
            data[key].update(episodes=1,obs0=int(b==0),triggered=int(bool(hit)),calls=len(hit),diff=int(diff),before=int(before),at=int(bool(hit) and a==hit[0]),step0=int(a==0),gear0=int(c==0),batch0=int(x[0]['inference_batch']!=y[0]['inference_batch']))
            cases.append(dict(s=s,t=t,i=e['episode'],key=key,trigger=hit,first_cmd=a,first_obs=b,first_gear=c))
    (R/f'raw/diverge_{n}.json').write_text(json.dumps(dict(aggregate=data,rows=cases),indent=1))
    print(n,dict(data))
if __name__=='__main__':
    trace_stats('H','hold')
    trace_stats('F','escape')
