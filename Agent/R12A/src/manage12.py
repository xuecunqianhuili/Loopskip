"""Single local scheduling authority. Only full static B4 jobs move between workers."""
from base12 import *
from protocol12 import state11,version,get_spec,select_batches
from resources12 import inventory
import subprocess,sys
def spawn(script,args,dev,label):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=dev['uuid'])
    path=f"logs/{label}-gpu{dev['i']}-{time.time_ns()}.log"
    cmd=[sys.executable,'-B','src/'+script+'.py',*map(str,args)]
    with local(path).open('a') as f:
        p=subprocess.Popen(cmd,env=env,cwd=OUT,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
    log('logs/processes.jsonl',dict(event='start',pid=p.pid,cmd=cmd,gpu=dev['i'],uuid=dev['uuid'],log=path))
    print(now(),p.pid,path)
    return p
def gate_dir(spec,routes,phase):
    return OUT/'checks'/spec['version']/phase/routes
def launchable():
    need=int(read('checks/probe.json')['admission_MiB'])
    return [x for x in inventory(need) if x['admitted']]
def complete_g1(spec,routes,phase='initial'):
    d=gate_dir(spec,routes,phase)
    plan=read('plans/gate_batches.json')
    results=sorted(d.glob('g1-*.json'))
    if len(results)!=len(plan) or not (d/'G2.json').exists():return False
    hashes=[]
    for (s,j,k),f in zip(plan,results):
        g=read(f)
        assert g['status']=='PASS' and g['spec']==spec['signature'] and g['routes']==routes and [g['split'],g['batch'],g['active']]==[s,j,k]
        assert set(g['traces'])==set(routes)
        hashes.append(digest(f))
    assert read(d/'G2.json')['status']=='PASS'
    save(d/'G1.json',dict(status='PASS',plan=digest('plans/gate_batches.json'),sha256=hashes,version=spec['version'],phase=phase,routes=routes,batches=len(results),tasks=40,active=[4,3,1]))
    return True
def g1(spec,routes,phase='initial'):
    d=gate_dir(spec,routes,phase)
    save('plans/gate_batches.json',select_batches())
    while not complete_g1(spec,routes,phase):
        eligible=launchable()
        left=82-len(list(d.glob('g1-*.json')))
        batch=eligible[:max(1,left)]
        status(stage='G1_G2' if phase=='initial' else 'FINAL_G1',devices=batch,R11=state11(),G1_batches=82-left,
               current_version=spec['version'],blocked=[] if batch else ['GPU reserve'],workers={})
        if not batch:time.sleep(90);continue
        workers=[]
        for x in batch:
            workers.append(spawn('gates12',[spec['version'],routes,x['i'],phase],x,'gate'))
            time.sleep(1)
        until=0
        while any(w.poll() is None for w in workers):
            if time.monotonic()>=until:
                status(G1_batches=len(list(d.glob('g1-*.json'))),workers={str(x['i']):w.pid for x,w in zip(batch,workers) if w.poll() is None})
                until=time.monotonic()+30
            time.sleep(2)
        codes=[w.wait() for w in workers]
        if 76 in codes:return False
        if any(code not in (0,75) for code in codes):raise RuntimeError(f'G1 workers {codes}')
    status(stage='G1_G2_PASS',G1_batches=82,devices=[],workers={})
    return True
if __name__=='__main__':
    with lock('runtime/manager.lock'):
        st=state11()
        assert not st.get('stop') and not st.get('pending')
        s=version(st['model'])
        print(s['version'])
        g1(s,st['routes'])
