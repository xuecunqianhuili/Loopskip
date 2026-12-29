"""Passive audit of the two shared gate prefixes. Does not acquire GPUs or launch services."""
from protocol import *
import metrics as m
import traceback

sid=read(R/'eval_F.json')['sig']
require(validate(sid,False)['model']['candidate']=='F','expected terminal F')
gate_root=root('cold',sid)
primary=L.load(gate_root/'primary.json')
main=gate(sid,primary)
output=root('full',sid)/'C'
evidence=C/'incident'/sid
rows=L.load(plan(sid)/'layout.json')
seen=set()

def attest():
    subprocess.run([sys.executable,str(D/'diag/attest.py')],check=True)

def project(cold):
    plans=[dict(raw_sha256=p['raw_sha256'],action=p['io']['command'],
                noise=p['io']['noise']['sha256'],executed=p['executed']) for p in cold['plans']]
    return dict(cold,plans=plans)

def audit(cell):
    n=probe_size(cell)
    interrupted=interrupt_file(main,cell)
    resumed=interrupt_file(main,cell,True)
    pairs=[]
    prev=None
    final=(output/(L.logid(cell,n-1)+'.json')).exists()
    if final:
        require(resumed.exists(),'scored prefix before recovery proof')
        cards=m.verified_cards(sid)
        noise=cards[primary['uuid']]['cases'][0]['noise']
    complete=resumed.exists()
    if complete:
        a,b=map(L.load,(interrupted,resumed))
        require(a['pid']==b['previous']!=b['pid'] and a['sha']==b['sha']==[sha(q) for q in prefix_files(main,cell)],'bad recovery boundary')
    for i in range(n):
        key=L.logid(cell,i)
        p,q=[L.rowfile(main,'C',cell,i,r) for r in (1,2)]
        if not complete and not (p.exists() and q.exists()):break
        sc=L.load(plan(sid)/'selftest'/(key+'.json'))
        t=rows[cell*L.N[B]+i]
        validate_scene(t,sc,prev)
        trial=L.trialkey(t,sc)
        prev=sc
        x,y=L.load(p),L.load(q)
        for j,r in enumerate((x,y),1):
            m.check_record(r,trial,sid,'cold',j)
            m.check_accel(r)
            require(r['hardware']==primary and r['scene_sha256']==L.digest(sc),'bad cold hardware or scene')
        m.compare_cold(x,y,key)
        pair=dict(key=key,steps=x['steps'],requests=x['queries'],seed=sc['scene_seed'],scene=L.digest(sc),
                  continuous=sha(p),restart=sha(q),pids=[x['producer_pid'],y['producer_pid']])
        if final:
            f=output/(key+'.json')
            z=L.load(f)
            require(sc==L.load(plan(sid)/'full'/f.name) and z['scene_sha256']==L.digest(sc),'changed scoring scene')
            m.authorize(sid,z['hardware'],primary)
            m.check_record(z,trial,sid,'full',None,noise)
            m.check_accel(z)
            m.compare_cold(project(x),z,key+'/formal')
            pair.update(formal=sha(f),formal_device=z['hardware'])
        pairs.append(pair)
    if complete:
        ctrl,split=map(set,zip(*(p['pids'] for p in pairs)))
        require(len(ctrl)==1 and ctrl.isdisjoint(split) and b['last']==pairs[-1]['restart']
                and pairs[-1]['pids'][1]!=pairs[-2]['pids'][1],'restart hygiene')
        mode='formal_vs_gate' if final else 'gate_replay'
        L.seal(evidence/f'{mode}_{cell}.json',dict(sig=sid,cell=cell,pairs=pairs,scored=False,
              interrupted=sha(interrupted),resumed=sha(resumed),audit_sha256=sha(Path(__file__))))
    note=(cell,len(pairs),complete,final)
    if note not in seen:
        if cell==0 and complete:attest()
        print(stamp(),'cell',cell,'pairs',len(pairs),'steps',sum(v['steps'] for v in pairs),
              'requests',sum(v['requests'] for v in pairs),'resumed',complete,'formal_match',final,flush=True)
        seen.add(note)
    return final

def main_loop(watch):
    while True:
        s=read(R/'eval.json')
        require(s['sig']==sid,'changed run')
        if all([audit(c) for c in SAMPLES]) or not watch:break
        if s['stage'] not in ('RUNNING','WAITING') or not Path('/proc',str(s['pid'])).exists():
            print(stamp(),'controller exit',s['stage'],flush=True)
            break
        time.sleep(25)

if __name__=='__main__':
    watch='--watch' in sys.argv
    try:
        if watch:
            with locked(R/'prefix_audit.lock',False):
                write(R/'prefix_watch.json',dict(pid=os.getpid(),sig=sid,started=stamp()))
                main_loop(True)
        else:main_loop(False)
    except Exception:
        if watch:
            write(R/f'prefix_audit_error-{time.time_ns()}.json',dict(time=stamp(),sig=sid,trace=traceback.format_exc()))
        raise
