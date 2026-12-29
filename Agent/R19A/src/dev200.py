"""Sole A queue for the R13 development split. No scene selection or legacy fallback."""
from base19 import *
import fcntl,contextlib
D='robotwin'
PUB=A/'handoff/robotwin.protocol.json'
GOAL=A/'control/robotwin_goal.json'
LOCK=A/'control/gpu_locks/robotwin_dev200_v1.lock'
PAIRS=(('P42','BS2-42'),('F60','U36'))
def goal():
    x=read(GOAL)
    check((A/'control/disable_robotwin_full_forever').exists() and TOTAL[D]==200 and GRAND_TOTAL==13600,'retired queue')
    check(x==dict(split=SPLIT,owner='R13',source=str(TW/'READY.json'),manifest=str(TW/'manifest.jsonl'),
        queue=['P42','BS2-42','F60','U36'],episodes_per_path=200,ceiling=800,service_limit=1,
        allow_full=False,allow_generation=False,allow_F=False),'Dev200 only')
    return x

def lock_split():
    q=goal()
    p=read(PUB)
    check(p['status']=='READY' and p['split']==SPLIT and p['domain']==D and p['denominator']==200 and p['verified_scenes']==200,'Dev200 not frozen')
    check(p['counts']==[2]*100 and p['modes']==dict(clean=100,randomized=100),'Dev200 groups')
    for field,key in [('source_manifest','manifest'),('source_ready','source')]:
        ref=p[field]
        check(ref['path']==q[key] and ref['sha256']==sha(q[key]),'R13 source changed')
    manifest=p['source_manifest']['sha256']
    line_count=sum(bool(x.strip()) for x in Path(q['manifest']).read_text().splitlines())
    check(line_count==200 and read(q['source'])['split']==SPLIT and p['protocol_signature'],'R13 scope')
    check(p['layout']['sha256']==sha(p['layout']['path']),'verified layout')
    layout=signed(p['layout']['path'])
    check(len(layout)==200 and len({x['task'] for x in layout})==50,'Dev200 ledger')
    check(all(a['task']==b['task'] and a['condition']==b['condition'] for a,b in zip(layout[::2],layout[1::2])),'paired cells')
    modes=set()
    for i,r in enumerate(layout):
        check(divmod(i,2)==(r['cell'],r['trial']) and r['noise_seed']==42 and r['condition'] in ('clean','randomized'),'Dev200 ordinal')
        check((r['task'],r['condition'],r['trial']) not in modes,'repeated cell')
        modes.add((r['task'],r['condition'],r['trial']))
    x=dict(split=SPLIT,protocol=sha(PUB),manifest_sha256=manifest,ready=p['source_ready']['sha256'],goal=sha(GOAL),version=p['version'])
    write(A/'control/dev200_lock.json',x,seal=True)
    return x
def tasks(done):
    # Never admit a second ordinal until every first ordinal has committed.
    expected={(case,cell,trial) for trial in range(2) for cell in range(100) for case in CASES}
    check(done<=expected,'out of split row')
    for trial in (0,1):
        for pair in PAIRS:
            for cell in range(100):
                for c in pair:
                    if (c,cell,trial) not in done:
                        yield dict(case=c,cell=cell,start=trial,stop=trial+1)
def batch():
    from rollup import dest
    done=set()
    for c in CASES:
        for path in (dest(D,c)/'rows').glob('*.json'):
            cell,i=map(int,path.stem.split('-'))
            check(path.name==f'{cell:03}-{i:03}.json','invalid dev key')
            done.add((c,cell,i))
    todo=tasks(done)
    first=next(todo,None)
    if not first:return []
    out=[first]
    for x in todo:
        if x['start']!=first['start'] or x['cell']!=first['cell'] or len(out)>=2:break
        if (x['case'] in PAIRS[0])!=(first['case'] in PAIRS[0]):break
        out.append(x)
    return out
def envelope(job):
    check(job['stage'] in ('gate','score','timing') and job['domain']==D,'invalid job')
    if job['stage']=='score':
        jobs=batch()
        check(jobs and jobs==job.get('items') and all(job[k]==v for k,v in jobs[0].items()),'Dev200 jobs must match first missing pair')
    check(job.get('dev200')==lock_split(),'legacy job or changed split')
def peer_services():
    pids=set()
    for entry in Path('/proc').glob('[0-9]*'):
        try:
            if entry.stat().st_uid!=os.getuid():continue
            args=[os.fsdecode(x) for x in (entry/'cmdline').read_bytes().split(b'\0') if x]
            if len(args)<2:continue
            names=[Path(x).name.lower() for x in args[:5]]
            if not any('python' in x for x in names[:2]):continue
            if not any(any(s in n for s in ('service','eval_worker','bridge','dispatch','episode','rollout','score','worker','simulator','bench19','screen')) for n in names[1:]):continue
            cmd=' '.join(args[:9])+' '+os.readlink(entry/'cwd')
            if ('R13B/' in cmd or 'R19B/' in cmd) and ('robotwin' in cmd or 'dev200' in cmd):
                pids.add(int(entry.name))
        except OSError:continue
    return sorted(pids)
@contextlib.contextmanager
def quota(j):
    if j['domain']!=D:
        yield ()
        return
    envelope(j)
    with contextlib.ExitStack() as stack:
        locks={LOCK}|{p for p in LOCK.parent.glob('*.lock') if 'robotwin' in p.name.lower() or 'dev200' in p.name.lower()}
        fds=[]
        for path in sorted(locks):
            f=stack.enter_context(path.open('a'))
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            fds.append(f.fileno())
        if peer_services():raise BlockingIOError('RoboTwin service running')
        yield tuple(fds)
