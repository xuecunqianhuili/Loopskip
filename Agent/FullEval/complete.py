"""Finalize only drained plans. Never sends inference requests."""
import sys,os,subprocess,json,csv,time,hashlib
from collections import Counter
from evaluator import plan,read,save,sha,R,taskfile
from progress import summarize,events,iso
def relative(p):return str(p.relative_to(R))
def finish(n):
    pl=plan(n);rs=[r for r in events() if r.get('name')==n]
    snap=summarize(n,rs)
    assert snap['phase']!='not_started' and snap['valid']>0
    partial=snap['valid']!=2000
    assert not partial or (n not in ('j32','j8') and snap['threshold_out'] and (R/'raw'/('stop_'+n)).exists())
    assert not snap['active'],snap['active']
    assert not any(x['event']=='serve' and not any(y['event']=='released' and y['pid']==x['pid'] for y in rs) for x in rs)
    task_totals={};teps=set();routes=Counter();vg=Counter();steps=0
    for job in pl['tasks']:
        s,t=job['suite'],job['task'];f=taskfile(n,s,t)
        if not f.exists():
            assert partial
            continue
        q=read(f)
        assert q['evaluator']['eval_id']==job['eval_id'] and q['trials']==50
        wins=sum(int(ep['success']) for ep in q['episodes']);assert wins==q['successes']
        for ep in q['episodes']:
            key=(s,t,ep['episode'])
            assert key not in teps
            teps.add(key);steps+=ep['steps']
            for a in ep['trace']:
                routes['/'.join(map(str,a['action_gears']))]+=1
                vg[a['video_mode']]+=1
        tu=task_totals.setdefault(s,[0,0]);tu[0]+=wins;tu[1]+=50
    assert len(teps)==snap['valid'] and steps==snap['physical_steps']
    assert task_totals=={s:[v[0],v[0]+v[1]] for s,v in snap['suites'].items() if v[0]+v[1]}
    if not partial:
        from loopskip.wam import eval_libero as ev
        args,todo=ev.prepare_run(pl['argv']);assert not todo
        f=R/'results'/n/'summary.json'
        if not f.exists():ev.finish(args)
        master=read(f)
        assert {s:[r['successes'],r['trials']] for s,r in master['suites'].items()}==task_totals
        assert master['overall']['successes']==snap['wins'] and master['overall']['trials']==len(teps)
    else:
        save(R/'results'/n/'partial.json',dict(suites=task_totals,wins=snap['wins'],valid=snap['valid'],complete=False))
    # Verify native per-step flags and actions, routing, batch ordering, stable hashes and the files in the plan.
    p=subprocess.run([sys.executable,str(R/'verify.py'),n]+(['--partial'] if partial else []),text=True,stdout=subprocess.PIPE)
    print(p.stdout,flush=True);p.check_returncode()
    f=__import__('pathlib').Path(json.loads(p.stdout.splitlines()[-1])['output'])/'summary.json'
    audit=read(f);tot=audit['total']
    assert audit['complete_verified']==(not partial) and not audit['unresolved_framework_errors'] and not audit['duplicate_submissions']
    assert tot['verified']==tot['sql_valid']==snap['valid'] and tot['hash_match']==snap['valid'] and tot['success']==snap['wins']
    assert sum(routes.values())==tot['replans']==sum(vg.values())
    if partial:
        for k,v in {**{R/k:v for k,v in pl['source_files'].items()},**pl['harness_files'],**pl['text'],**{R.parents[1]/k:v for k,v in pl['weights'].items() if str(R.parents[1]/k) in [pl['router'],pl['checkpoint']] or k.endswith('stats.json') or k.endswith('VAE.pth')}}.items():
            h=hashlib.sha256()
            with open(k,'rb') as stream:
                for b in iter(lambda:stream.read(4194304),b''):h.update(b)
            assert h.hexdigest()==v,k
    servers=[r for r in rs if r['event']=='serve']
    releases=[r for r in rs if r['event']=='released']
    start=min(x['t'] for x in rs); end=max(x['t'] for x in rs if x['event'] in ('task_done','released'))
    dur=end-start
    calls=sum(r['calls'] for r in releases); req=sum(r['requests'] for r in releases)
    info=dict(name=n,evidence=relative(f),start=iso(start),finish=iso(end),duration=round(dur,2),throughput=round(tot['verified']*3600/dur,2),
         episodes=tot['verified'],success=tot['success'],fail=tot['fail'],missing=tot['missing'],complete=not partial,passed=audit['reached_1970'],
         suites=task_totals,devices=sorted({x['device'] for x in servers}),peak_mib=round(max(x['peak'] for x in releases)/2**20,2),
         calls=calls,requests=req,mean_batch=round(req/calls,4),batches=audit['predict_batch_histogram'],duplicates=audit['duplicate_submissions'],
         errors=audit['framework_errors'],retries=sum(x['event']=='client_start' for x in rs)-len(teps)//50,
         hash_match=tot['hash_match'],route_counts=routes,vision_counts=vg,plan_sha=sha(R/'plans'/(n+'.json')))
    if not info['errors']:assert req==tot['replans'] and calls==sum(audit['predict_batch_histogram'].values())
    save(R/'raw'/(n+'_verified.json'),info)
    print(n,info)
for item in sys.argv[1:]:finish(item)
