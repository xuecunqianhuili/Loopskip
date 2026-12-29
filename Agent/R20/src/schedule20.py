from common20 import *
import text20,math
def count(k,n,b):
    files=list((D/'labels'/k).glob('*.npz'))
    return sum(min(n-int(p.stem),b) for p in files)
def schedule(c):
    # Retain live PID handles and device histories when updating the supervisor.
    if getattr(c,'controller_source',None)!=sha('src/control20.py'):
        import control20,importlib
        importlib.reload(control20)
        c.__class__=control20.Control
        c.controller_source=sha('src/control20.py')
    live=text20.live()
    # Resolve an orphan socket by stopping only its own R20 service instance.
    if not Path('state/closed_requests').exists():
        for k,j in c.jobs.items():
            if j['cmd'][0]!='text20' or time.time()-j['start']<480 or any(t['pid']==j['pid'] for t in live):continue
            parent=Path('state/text')/str(j['idx'])
            rec=get(parent/'text_ready.json')
            if rec.get('pid')==j['pid'] and rec.get('birth')==j['birth']:
                (parent/('stop_text.'+rec['instance'])).touch()
        if not live and all(time.time()-j['start']>480 for j in c.jobs.values() if j['cmd'][0]=='text20'):
            for i in c.order:
                if c.spawn('t5-'+str(i),['text20',i],i,14600):break
    # Replace cold-loader budgets only after observing a stable, resident allocation.
    for j in c.jobs.values():
        if j['cmd'][0]=='text20' and j.get('peak',0)>=10800 and time.time()-j['start']>240:
            j['need']=max(12350,j['peak']+900)
    for target,guard,script in [('demo_data','tmp/demo_audit.lock','demo_audit'),('sim_disjoint','state/sim_prepare.lock','simroots20')]:
        if not Path('checks/'+target+'.json').is_file() and script not in c.jobs:
            with open(guard,'a') as handle:
                try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:continue
                fcntl.flock(handle,fcntl.LOCK_UN)
            c.spawn(script,[script])
    if Path('checks/sim_probe1.json').exists():Path('state/probe1.reserved').unlink(missing_ok=True)
    for i in c.order:
        if (c.avail[i]<0 or ('env-'+str(i) in c.jobs and c.avail[i]<2550 and not list(Path('state/dispatch').glob('env-'+str(i)+'-*.json')))) and 'label-'+str(i) in c.jobs:
            Path('state/drain-label-'+str(i)).touch()
        elif c.avail[i]>=6200 and 'label-'+str(i) not in c.jobs:
            Path('state/drain-label-'+str(i)).unlink(missing_ok=True)
    if Path('checks/engineering_ref.json').exists() and not any(k.startswith('env-') for k in c.jobs) and not Path('checks/gate.json').exists() and not Path('state/probe1.reserved').exists():
        if 'label-1' in c.jobs and c.avail[1]<8350:
            Path('state/drain-label-1').touch()
    # Give growing closed-loop demand priority if the offline rate exceeds the remaining
    # mother throughput. Keep the faster label workers and drain only at a shard boundary.
    prefer=set()
    prior=get('STATUS.json')
    simstats=prior.get('sim',{})
    if simstats.get('dispatchable',0)>0 and simstats.get('mother',0)>0 and Path('checks/engineering_ref.json').exists():
        for i in c.order:
            k='label-'+str(i)
            if i!=2 and k in c.jobs and c.avail[i]+c.jobs[k]['need']>=8350 and 'env-'+str(i) not in c.jobs and not any(j['idx']==i and j['cmd'][0] in ('text20','fleet20') for j in c.jobs.values()):
                prefer.add(i)
        for i in prefer:Path('state/drain-label-'+str(i)).touch()
    lens={'train':(30600,32),'dev':(3360,12)}
    if Path('checks/propose.json').exists():lens['fill']=(read('checks/propose.json')['missing'],32)
    n={k:count(k,*a) for k,a in lens.items()}
    todo=False
    for k,(total,b) in lens.items():
        if n[k]!=total:todo=True;continue
        if not Path('checks/labels-'+k+'.json').exists():c.spawn('merge-'+k,['offline20','merge',k])
    if live and len(live)==sum(k.startswith('t5-') for k in c.jobs):
        busy=[]
        for rec in live:
            p=Path('logs/t5-%s.log'%rec['idx'])
            with p.open('rb') as f:
                f.seek(max(0,p.stat().st_size-12288));sample=f.readlines()[1:]
            v=[int(x.split()[4])*1e-9 for x in sample if x.startswith(b'T5 ') and len(x.split())==7]
            busy.append((len(v),sum(v)/max(1,len(v))))
        if todo and all(n>35 for n,s in busy) and sum(k.startswith('label-') for k in c.jobs)*min(s for n,s in busy)>.24*len(live):
            for i in c.order:
                if c.spawn('t5-'+str(i),['text20',i],i,14000):break
    if todo and live:
        for i in c.order:
            if any(j['idx']==i and j['cmd'][0]=='offline20' for j in c.jobs.values()):continue
            if i!=2 and 'env-'+str(i) not in c.jobs and (i in prefer or (simstats.get('dispatchable',0)>0 and c.avail[i]>=8350)):continue
            if 'env-'+str(i) in c.jobs:
                name='env-'+str(i);pid=c.jobs[name]['pid']
                lanes=len(list(Path('state/dispatch').glob(name+'-*.json')))
                reserved=lanes*max(2100,getattr(c,'egl_peak',0)+256)
                allocated=sum(int(x['memory'].split()[0]) for x in c.gs[i]['jobs'] if x['ppid']==pid)
                if c.avail[i]-max(reserved-allocated,0)<8750:continue
            c.spawn('label-'+str(i),['offline20','fill' if 'fill' in lens else 'demo'],i,6200)
    ok=lambda name:Path('checks/'+name+'.json').exists()
    if ok('labels-train') and ok('labels-dev') and ok('demo_data') and not ok('propose'):c.spawn('propose',['router_fit','propose'])
    if ok('propose') and not ok('final'):c.spawn('final',['router_fit','final'])
    if ok('final') and ok('labels-fill') and not ok('gate'):c.spawn('gate',['router_fit','gate'])
    if ok('gate') and not ok('initial_audit'):c.spawn('initial_audit',['bundle20','audit_demo'])
    import dispatch20,importlib
    if getattr(c,'dispatch_hash',None)!=sha('src/dispatch20.py'):
        importlib.reload(dispatch20);c.dispatch_hash=sha('src/dispatch20.py')
    sim=dispatch20.setup(c,live)
    for i in c.order:
        if c.avail[i]<0 and 'label-'+str(i) in c.jobs:
            Path('state/drain-label-'+str(i)).touch()
    import finish20
    if getattr(c,'finish_hash',None)!=sha('src/finish20.py'):
        importlib.reload(finish20);c.finish_hash=sha('src/finish20.py')
    finish20.process(c,sim)
    return dict(sim=sim,windows=n,candidates=n['train']*5+n['dev']*21+n.get('fill',0),sim_cells=len(list(Path('plans/sim_roots').glob('*.json'))),text_cards=[s['idx'] for s in live],updates={tag:get('run/'+tag+'.json').get('step',0) for tag in ['fold0','fold1','fold2','final','gate']})
