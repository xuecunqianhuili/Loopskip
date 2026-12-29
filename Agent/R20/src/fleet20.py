from common20 import *
import threading,traceback,queue,math
import sim20 as s
from model20 import Engine,controls,paths,torch,load_router
def seal_info():
    return dict(weight=sha('weights/router.pt'),deployment=sha('plans/deployment.json'),protocol=sha('plans/protocol.json'),status='PASS')
def admission(eng,i,mode):
    dev=DEV[i]
    check(dev in s.protocol()['approved_devices'],'unauthorized EGL')
    obs,text,scene=s.probe(dev)
    proof=eng.prepare(obs,text,scene)
    check(proof['noise']['sha256']==eng.noise,'noise')
    # Identical observation with independent T5 requests and graph invocations.
    for u in [0,1,0]+([-1,-1] if mode=='formal' else []):
        cmd,meta=eng.predict(u,obs,text)
        opt=meta['route']
        check(meta['t5_calls']==1 and meta['depths']==list(map(len,paths.SLOTS[opt])),'B1')
        target=proof['paths'][str(opt)]
        check(paths.command(cmd)==target['command'],'command mismatch')
        if opt in (0,1):check(paths.describe(controls('gr1',cmd,scene))==target['controls'],'controls drift')
        if u<0:
            for k,v in proof['router'].items():check(meta[k]==v[0],'deploy '+k)
            check(paths.describe(eng.x)==proof['features'],'feature ABI')
            rerun=load_router('weights/router.pt').details(eng.x.cpu())
            check({k:v.tolist() for k,v in rerun.items()}==proof['router'],'reload changed scores')
            check(paths.describe(eng.graphs[opt].out[-1])==target['output'],'graph output')
            proof['steps']=[paths.describe(a) for a in eng.graphs[opt].out]
            proof['controls']=paths.describe(controls('gr1',cmd,scene))
    core={k:v for k,v in proof.items() if k not in ['router','steps','deployed','controls']}
    core['scene']=sig(scene)
    # An admitted renderer must agree with the prior cold start in every field.
    put('checks/engineering_ref.json',core,True)
    doc=dict(uuid=dev['uuid'],status='PASS',protocol=sha('plans/protocol.json'),model=sha('src/model20.py'),
             render=sha(F/'src/simfast19.py'),scene=sig(scene),ref=sha('checks/engineering_ref.json'))
    put(f'checks/gpu-{i}.json',doc,True)
    if mode=='formal':
        put('checks/reload_ref.json',proof,True)
        put(f'checks/formal-{i}.json',dict(doc,**seal_info(),reload=sha('checks/reload_ref.json')),True)
    print(now(),'ADMIT',mode,i,sig(doc),flush=True)
def lane(eng,dev,item):
    t=time.time()
    job=item['job']
    record=dict(device=dev['id'],job=job,start=t,pid=os.getpid())
    try:
        s.run(job,dev,eng.predict)
        record.update(ok=True)
    except BaseException:
        record.update(ok=False,error=traceback.format_exc()[-3200:]);traceback.print_exc()
    finally:
        record.update(stop=time.time());log('logs/lanes.jsonl',record)
        if not record.get('ok'):put('state/issue-'+str(dev['id'])+'.json',record)
        Path(item['file']).unlink(missing_ok=True)
def worker(i,mode):
    dev=DEV[i]
    eng=Engine('weights/router.pt' if mode=='formal' else None)
    admission(eng,i,mode)
    if mode=='probe':return
    if mode=='engineering':
        with lock('engineering') as ok:
            if ok:s.engineering(dev,eng.predict)
        return
    token=os.environ['R20_JOB']
    put('state/'+token+'.ready',dict(pid=os.getpid(),time=time.time(),mode=mode,idx=i))
    threads={};idle=time.time()
    while True:
        threads={k:v for k,v in threads.items() if v.is_alive()}
        stop=Path('state/STOP').exists() or Path('state/drain-'+token).exists()
        requests=list(Path('state/dispatch').glob(token+'-*.json'))
        if not stop:
            for f in requests:
                if f in threads:continue
                try:o=read(f)
                except FileNotFoundError:continue
                if o['pid']!=os.getpid():continue
                if o['job']['stage'] in ['123','u'] and eng.router is None:eng.router=load_router('weights/initial.pt')
                task=threading.Thread(target=lane,args=(eng,dev,o))
                threads[f]=task;task.start()
        if threads:idle=time.time()
        elif stop or time.time()-idle>150:break
        time.sleep(1)
    Path('state/'+token+'.ready').unlink(missing_ok=True)
if __name__=='__main__':
    worker(int(sys.argv[1]),sys.argv[2])
