from common import *
from launch10 import RUN,invoke,resources,now,env_for,log
from multiprocessing import Pipe
import fcntl,time,sys,subprocess,os,signal
import dynproto as dy
import evalf as ef
dy.install(ef)
PLAN=OUT/'plans/dynamic.json'
MIN=12032
def seal():
    j=dict(utc=now(),instruction=digest(OUT/'plans/dynamic_request.md'),code=dy.source(),dynamic_sha256=dy.signature(),
        adapter_sha256=read(dy.EVAL_PLAN)['adapter_sha256'],protocol_sha256=dy.PROTOCOL,logical_topology=dy.TOPOLOGY,
        transfer_wave_ids=[0,62],min_free_MiB=MIN,physical='dynamic by whole B4 wave, actual placements in physical and execution',
        prior_files={str(p.relative_to(OUT)):digest(p) for p in sorted((C/'repeat').glob('*/*/wave_*.json'))})
    assert j['dynamic_sha256']=='a50785656c64a7e182fbd697d6d1c0a93cb344177e7d54e679b42f4cfdbd2d27'
    if not PLAN.exists():ef.atomic(PLAN,j)
    config=read(PLAN)
    assert config['dynamic_sha256']==j['dynamic_sha256'] and config['instruction']==j['instruction'] and config['min_free_MiB']==MIN
    assert all(digest(OUT/p)==v for p,v in config['prior_files'].items())
    return dy.verified()
def stamp(case,stage):
    a=str(time.time_ns());folder=LOG/'eval'/case/stage/a;folder.mkdir(parents=True,exist_ok=False)
    job=dict(attempt=a,utc=now(),manager=os.getpid(),case=case,stage=stage,adapter_sha256=read(dy.EVAL_PLAN)['adapter_sha256'],
        dynamic_sha256=dy.signature(),planned={},processes={},ports=[],elapsed=0.,status='STARTED',transfer_sha256={},preserved={})
    return folder,job
def spawn(g,key,job,folder,lk,t0):
    x,y=Pipe(duplex=True)
    cmd=[sys.executable,'src/dynworker.py',job['case'],job['stage'],job['attempt'],str(os.getpid()),str(y.fileno()),key]
    env=env_for([g]);env.pop('CUBLAS_WORKSPACE_CONFIG',None)
    assert key not in job['processes']
    with (folder/f'gpu{key}.log').open('xb') as f:
        p=subprocess.Popen(cmd,env=env,pass_fds=(lk.fileno(),y.fileno()),stdout=f,stderr=f,start_new_session=True)
    y.close()
    job['processes'][key]=dict(gpu=g,pid=p.pid,cmd=cmd,start_s=time.monotonic()-t0,utc=now())
    job['planned'][key]=[]
    save(folder/'execution.json',job)
    print(now(),job['case'],job['stage'],key,'pid',p.pid)
    return p,x
def good(g):
    fp=C/f'transfer_gpu{g}.json'
    if not fp.is_file():return False
    z=read(fp)
    assert z['status']=='PASS' and z['dynamic_sha256']==dy.signature()
    assert all(z['files'][str(w)]==digest(dy.transfer_path('F3_42',g,w)) for w in (0,62))
    return True
def certify(g,meta,pl):
    h={};f={}
    for w in (0,62):
        x=dy.transfer('F3_42',g,meta,pl,w)
        y=dy.committed('F3_42','repeatA',meta,pl,w)
        diff=[[k for k in set(r)|set(o) if k not in dy.IGNORED and canonical(r.get(k))!=canonical(o.get(k))] for r,o in zip(x,y,strict=True)]
        if any(diff):save(C/f'transfer_mismatch_{g}_{w}.json',diff);raise AssertionError((g,w,diff))
        assert canonical([dy.strip_times(r) for r in x])==canonical([dy.strip_times(r) for r in y])
        h[str(w)]=digest(dy.wave_path('F3_42','repeatA',w));f[str(w)]=digest(dy.transfer_path('F3_42',g,w))
    if not good(g):ef.atomic(C/f'transfer_gpu{g}.json',dict(status='PASS',utc=now(),gpu=g,waves=[0,62],files=f,history=h,
                dynamic_sha256=dy.signature(),protocol_sha256=dy.PROTOCOL,topology_sha256=dy.TOPOLOGY))
    print(now(),'TRANSFER PASS',g)
def transfer(pl,lk,devs):
    case='F3_42';meta=dy.spec(case,pl)
    todo=[d['gpu'] for d in devs if d['free_MiB']>=MIN and not good(d['gpu'])]
    if not todo:return
    folder,j=stamp(case,'transfer');t0=time.monotonic();ps={}
    j['admission']=devs
    try:
        for g in todo:
            todo_w=[w for w in (0,62) if not dy.transfer_path(case,g,w).exists()]
            if not todo_w:certify(g,meta,pl);continue
            p,x=spawn(g,str(g),j,folder,lk,t0);ps[g]=(p,x,todo_w)
        while ps:
            for g,(p,x,ws) in list(ps.items()):
                if p.poll() is not None:
                    j['processes'][str(g)]['end_s']=time.monotonic()-t0
                    del ps[g];x.close()
                    if p.returncode:
                        err=(folder/f'gpu{g}.log').read_text()[-6000:]
                        if ef.infrastructure(p.returncode,err):print('resource exception',g);continue
                        raise RuntimeError((g,err))
                    assert not ws;certify(g,meta,pl);continue
                if x.poll(.025):
                    try:k,v=x.recv()
                    except EOFError:continue
                    assert (k=='ready' and v==g) or (k=='completed' and v==j['planned'][str(g)][-1])
                    if ws:
                        w=ws.pop(0);j['planned'][str(g)].append(w);x.send(w)
                    else:x.send(-1)
            j['elapsed']=time.monotonic()-t0
            save(folder/'execution.json',j)
            time.sleep(.15)
        j['status']='COMPLETE'
    finally:
        for p,x,_ in ps.values():
            x.close()
            if p.poll() is None:
                try:p.wait(timeout=10)
                except subprocess.TimeoutExpired:p.terminate();p.wait()
        j.update(elapsed=time.monotonic()-t0,finished=now());save(folder/'execution.json',j)
def initial():
    with (RUN/'eval.lock').open('a+') as lk:
        ef.claim(lk);ef.recover_orphans()
        pl=seal()
        devs=resources()
        print(now(),[d['free_MiB'] for d in devs])
        transfer(pl,lk,devs)
if __name__=='__main__':initial()
