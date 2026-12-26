from common13 import *
def monitor():
    snapshot=[]
    brief=[]
    for b in DOMAINS:
        d=OUT/b
        x=d/'run'
        q=lambda p:maybe(x/(p+'.json'),{})
        stage=q('stage');prog=q('progress');job=q('job')
        gates=[n for n in ('g0_data','G0','G1','G2','G3','G4','scale','calibration','merge','eval_gate') if (d/'checks'/(n+'.json')).exists()]
        ns=maybe(d/'checks/native_cpu.json',{})
        alive=[]
        for label in ('native','super','prep','decode'):
            f=x/(label+'.pid')
            if f.exists() and Path('/proc',f.read_text().strip()).exists():alive.append(label)
        n=prog.get('step',0)
        snapshot.append([b,stage.get('stage'),gates,alive,sum(n>=u for u in [1,100,500,*sorted(MILESTONES)]),bool(n and stage.get('stage')=='TRAINING' and time.time()-(x/'progress.json').stat().st_mtime>420),bool(job.get('pid') and 'rc' not in job and not Path('/proc',str(job['pid'])).exists() and time.time()-(x/'job.json').stat().st_mtime>300),job.get('kind'),job.get('rc') or 0,q('eval').get('stage')])
        brief.append([b,stage.get('stage'),stage.get('blocker'),gates,alive,job.get('kind'),job.get('rc'),q('decode').get('latest'),q('download').get('verified'),q('validation').get('episodes'),q('text').get('written'),q('rms').get('completed'),q('gate_frames').get('completed'),n,prog.get('samples_s'),q('eval').get('committed'),list(ns.keys())])
    return snapshot,brief
if __name__=='__main__':
    start=time.time();secs=int(sys.argv[1])
    old=monitor()[0]
    while time.time()<start+secs:
        time.sleep(min(max(1.,start+secs-time.time()),12.))
        if old!=monitor()[0]:break
    print(stamp())
    print('b stage block gates alive job rc raw downloaded audit texts rms gate_frames step samples/s eval cpu')
    for x in monitor()[1]:print(*x)
    print([(g['id'],g['free_mib'],g['r14c']) for g in cuda_query()])
