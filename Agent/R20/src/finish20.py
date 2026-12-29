from common20 import *
import inspect20,importlib
inspect20=importlib.reload(inspect20)
def process(c,stats):
    if not Path('STATUS.json').exists():return
    s=read('STATUS.json')
    check(s['protocol']==sha('plans/protocol.json') and s['plan']==sha('plans/demo.json'),'signed deployment constants')
    inspect20.inspect(s)
    if not get('state/report.json').get('closed') and Path('src/report20.py').exists() and time.time()-get('state/report.json').get('ts',0)>1200:
        c.spawn('progress',['report20','progress'])
    if not Path('checks/seal.json').exists():return
    final=stats.get('formal',0)==1200
    if final:
        if not Path("state/closed_requests").exists():Path("state/closed_requests").touch()
        for k,j in c.jobs.items():
            if k.startswith('env-'):(Path('state')/('drain-'+k)).touch()
            if k.startswith('t5-'):(Path('state/text')/str(j['idx'])/'stop_text').touch()
    if not Path('latency/result.json').exists() and 'b1' not in c.jobs:
        for i in c.order:
            g=c.gs[i]
            import sim20
            if DEV[i] not in sim20.protocol()['approved_devices']:continue
            if g['used_mib']>=256 or g['jobs'] or g['util'] or any(j['idx']==i for j in c.jobs.values()):continue
            if c.spawn('b1',['bench20',i],i,21800):break
    b1_state='PASS' if Path('latency/result.json').exists() else 'RUNNING' if 'b1' in c.jobs else 'B1_PENDING'
    prior=get('state/b1.json')
    if prior.get('status')!=b1_state or time.time()-prior.get('ts',0)>=60:
        import sim20
        def snapshot(g):
            i=g['id']
            admitted=DEV[i] in sim20.protocol()['approved_devices'] and Path(f'checks/formal-{i}.json').is_file()
            return dict(idx=i,admitted=admitted,used_mib=g['used_mib'],util=g['util'],contexts=len(g['jobs']))
        obs=dict(ts=time.time(),time=now(),status=b1_state,devices=[snapshot(g) for g in c.gs],
                 control=os.getpid(),entry='./reproduce_commands.sh timing',seal=sha('checks/seal.json'))
        log('logs/latency_availability.jsonl',obs);put('state/b1.json',obs)
    if not final:return
    if not Path('checks/pairs.json').exists():c.spawn('pairs',['pairs20','publish']);return
    if not Path('checks/closed_loop.json').exists():c.spawn('verify',['audit20','close']);return
    state=get('state/report.json')
    measured=Path('latency/result.json').is_file()
    if not state.get('closed') or measured!=state.get('timed'):c.spawn('report',['report20','publish']);return
    if measured and not Path('state/done.json').exists():c.spawn('accept',['audit20','finish'])
