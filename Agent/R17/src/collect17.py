"""A fixed-slot resident worker. Every branch starts by exact independent prefix replay."""
import os,sys,time,signal,json,traceback,hashlib,fcntl
from pathlib import Path
from contextlib import contextmanager
import numpy as np
from evalproto import canonical,atomic,digest,read,raw_sha,LOGICAL,PATHS,MAP,require,rendering,occupancy
from eval17 import follow_parent,controlled_exit
from adapter.eval_libero import format_views,to_libero_actions
clock=time.monotonic
NOISE='4003f7dd8a18b6232d37d926d88271271de8468ef5b0a15fd1fca19101fdf394'
def lines(path):return [json.loads(x) for x in Path(path).read_bytes().splitlines()]
def save_lines(path,rows):
    raw=b''.join((json.dumps(r,separators=(',',':'),sort_keys=True,allow_nan=False)+'\n').encode() for r in rows)
    atomic(Path(path),raw,raw=True)
def hashes(obs):
    rgb=[np.ascontiguousarray(obs['images'][k]).tobytes() for k in ['agentview','wrist']]
    im=hashlib.sha256(b''.join(rgb)).hexdigest()
    prop=raw_sha(obs['states'])
    x=canonical([im,prop,obs['task_description'],obs['physical_step'],obs['contact_delta']])
    return dict(input_sha256=x,rgb_sha256=im,proprio_sha256=prop,cameras=[hashlib.sha256(v).hexdigest() for v in rgb])
def simulate(pipe,i,ppid):
    follow_parent(ppid)
    rendering()
    from env17 import Sim
    sim=Sim()
    try:
        while True:
            request=pipe.recv()
            if request is None:return
            root,prefix,checks=request
            assert root['slot']==i
            t=clock()
            obs=sim.reset(root)
            for k,cmd in enumerate(prefix):
                if k%8==0:
                    got=[sim.state(),hashes(obs)['input_sha256']]
                    assert got==checks[k//8],('prefix drift',root['root_key'],i,k,got,checks[k//8])
                obs,success=sim.step(cmd)
                assert not success and sim.steps<sim.limit
            reset=clock()-t
            while True:
                assert sim.steps==obs['physical_step'] and sim.steps%8==0
                pipe.send(('obs',obs,sim.state(),reset))
                action=pipe.recv()
                assert action.shape==(8,7) and action.dtype==np.float32
                for cmd in action:
                    obs,success=sim.step(cmd)
                    if success or sim.steps==sim.limit:break
                if success or sim.steps==sim.limit:
                    pipe.send(('end',sim.steps,success,clock()-t-reset,sim.state()))
                    break
    except BaseException:
        try:pipe.send(('error',traceback.format_exc()))
        finally:raise
    finally:sim.close();pipe.close()

@contextmanager
def clients():
    import multiprocessing as mp
    ctx=mp.get_context('spawn')
    pipes=[];kids=[]
    try:
        for i in range(4):
            a,b=ctx.Pipe()
            p=ctx.Process(target=simulate,args=(b,i,os.getpid()))
            p.start();b.close();pipes.append(a);kids.append(p)
        print('slot clients',[p.pid for p in kids],flush=True)
        yield pipes
        for pipe in pipes:pipe.send(None)
        for p in kids:
            p.join(90)
            assert p.exitcode==0,p.exitcode
    finally:
        for a in pipes:a.close()
        for p in kids:
            if p.is_alive():
                p.terminate();p.join(10)
                if p.is_alive():p.kill()
            p.join()

def equal(a,b,keys,where):
    for k in keys:assert a[k]==b[k],('replay drift',where,k,a[k],b[k])

def rollout(p,pipes,roots,jobs,mom):
    # jobs[i] is that slot's immutable first intervention. Only mother receives None.
    mother=jobs is None
    if mother:jobs={i:dict(step=0,id=0,kind='mother') for i in range(4)}
    rows={};pending=sorted(jobs)
    for i in pending:
        s=jobs[i]['step'];r=roots[i]
        assert r['slot']==i and s%8==0 and s<r['limit']
        prefix=[] if mother else mom[i]['commands'][:s]
        checks=[] if mother else [[x['state'],x['input_sha256']] for x in mom[i]['plans'][:s//8]]
        assert len(prefix)==s
        pipes[i].send((r,prefix,checks))
        rows[i]=dict(root_key=r['root_key'],slot=i,start=s,plans=[],commands=[],planning_s=0.)
    p.collect=mother
    while pending:
        obs={};before={}
        for i in pending:
            row=rows[i]
            if not pipes[i].poll(900):raise TimeoutError(('slot',i,row['root_key']))
            event,*payload=pipes[i].recv()
            if event=='error':raise RuntimeError(payload[0])
            if event=='end':
                n,ok,elapsed,state=payload
                row.update(steps=n,success=ok,terminal='success' if ok else 'timeout',episode_s=elapsed,end_state=state)
                assert ok or n==roots[i]['limit']
                row['commands']=row['commands'][:n-row['start']]
                assert len(row['commands'])==n-row['start']>0
                if jobs[i]['kind']=='null':
                    equal(row,mom[i],['steps','success','terminal','end_state'],(row['root_key'],'end'))
                    assert raw_sha(row['commands'])==raw_sha(mom[i]['commands'][row['start']:])
                continue
            assert event=='obs'
            obs[i],state,row['reset_s']=payload
            step=obs[i]['physical_step']
            assert step==row['start']+8*len(row['plans'])
            before[i]=dict(step=step,slot=i,state=state,remaining=roots[i]['limit']-step,**hashes(obs[i]))
            if not mother and (step==row['start'] or jobs[i]['kind']=='null'):
                equal(before[i],mom[i]['plans'][step//8],before[i].keys(),(row['root_key'],i,step,jobs[i]))
        if not obs:break
        pending=sorted(obs)
        t=clock()
        p.force=[jobs[i]['id'] if i in pending and not rows[i]['plans'] else 0 for i in range(4)]
        xx=[(format_views((o['images']['agentview'],o['images']['wrist'])),o['states'],o['task_description'],float(o['contact_delta'])) for o in obs.values()]
        out=p.predict_many(xx,pending)
        noise=p.noise.cpu().numpy()
        cmds=[to_libero_actions(raw) for raw,meta in out]
        elapsed=clock()-t
        for i,(raw,meta),cmd in zip(pending,out,cmds,strict=True):
            row=rows[i]
            assert np.isfinite(cmd).all() and cmd.dtype==np.float32 and raw_sha(noise[i])==NOISE
            assert p.ids[i]==p.force[i] and i==meta['slot']
            plan=dict(**before[i],noise_sha256=NOISE,active=pending,id=p.ids[i],steps_slots=meta['steps_slots'],
                      batch_slots=meta['batch_slots'],physical_calls=meta['physical_calls'],action_sha256=raw_sha(cmd),
                      action=cmd.tolist(),ms=elapsed*1000,raw_plan_sha256=raw_sha(raw),normalized_sha256=meta['normalized_sha256'])
            assert plan['steps_slots']==LOGICAL[plan['id']]
            if mother:plan.update(p.routing(i))
            elif jobs[i]['kind']=='null':
                equal(plan,mom[i]['plans'][plan['step']//8],['noise_sha256','id','steps_slots','action_sha256',
                      'raw_plan_sha256','normalized_sha256'],(row['root_key'],i,plan['step']))
            row['planning_s']+=elapsed;row['plans'].append(plan);row['commands'].extend(plan['action'])
            pipes[i].send(cmd)
    return list(rows.values())

def pathof(base,w,j,kind):
    return base/('mother/%04d.json'%w if kind=='mother' else 'branch/%04d_%s_%s.json'%(w,j,kind))
def load(path,signature,w,j,kind):
    d=read(path)
    assert (d['signature'],d['wave'],d['j'],d['kind'])==(signature,w,j,kind),('signature mismatch',path)
    assert d['sha256']==canonical(d['rows']),path
    g=d['gpu']
    assert d['device']==MAP[g]['visible'] and d['cert']==digest(f'checks/collection_gpu{g}.json')
    return d
def checked(path,*args):
    if not path.exists():return
    try:return load(path,*args)
    except (json.JSONDecodeError,AssertionError,KeyError,TypeError,ValueError) as e:
        if 'signature mismatch' in repr(e):raise
        bad=Path('review')/f'invalid-{time.time_ns()}-{path.name}'
        print('quarantine',path,bad,repr(e),flush=True);path.rename(bad)
def run(p,pipes,g,base,signature,w,roots,j=-1,kind='mother',jobs=None,mom=None):
    path=pathof(base,w,j,kind)
    path.parent.mkdir(parents=True,exist_ok=True)
    with open('run/commit-'+path.name+'.lock','a') as fd:
        fcntl.flock(fd,fcntl.LOCK_EX)
        old=checked(path,signature,w,j,kind)
        if old:return old
        t=clock()
        rows=rollout(p,pipes,roots,jobs,mom)
        d=dict(signature=signature,wave=w,j=j,kind=kind,rows=rows,sha256=canonical(rows),elapsed_s=clock()-t,
               gpu=g,device=MAP[g]['visible'],cert=digest(f'checks/collection_gpu{g}.json'),pid=os.getpid(),completed=time.time())
        atomic(path,d)
        print('committed',path,len(rows),sum(r['steps']-r['start'] for r in rows),round(d['elapsed_s'],2),flush=True)
        return d

def smoke_spec():
    return {f:digest(f) for f in ('checks/smoke_roots.jsonl','checks/model_step0.json','src/dynamic17.py','src/env17.py','src/collect17.py','src/rootutil17.py','src/eval17.py')}
def smoke_base():return Path('review/smoke')/canonical(smoke_spec())
def portable(rows):
    return canonical([[r['root_key'],r['steps'],r['terminal'],r['end_state'],raw_sha(r['commands']),
                       [{k:v for k,v in t.items() if k!='ms'} for t in r['plans']]] for r in rows])
def smoke(p,pipes,g,w,cut):
    base=smoke_base();signature=base.name
    roots=lines('checks/smoke_roots.jsonl')[4*w:4*w+4]
    assert all(r['split']=='smoke' for r in roots)
    def part(*args):return run(p,pipes,g,base,signature,w,roots,*args)
    parent=part();mom=parent['rows']
    jobs=[{} for _ in range(3)]
    switches=[]
    for i,r in enumerate(mom):
        n=len(r['plans'])
        assert n>=3
        grip=np.array(r['commands'])[:,-1]
        change=np.flatnonzero(np.diff(grip)!=0)+1
        for j in range(3):
            lo=j*n//3;hi=(j+1)*n//3
            target=min(range(lo,hi),key=lambda z:abs(8*z-change).min()) if change.size else (lo+hi)//2
            if np.any(abs(8*target-change)<=4):switches.append([i,j,8*target,change.tolist()])
            jobs[j][i]=dict(kind='null',id=0,step=target*8)
    null=part(0,'null',jobs[0],mom)
    u={i:dict(kind='u',id=mom[i]['plans'][x['step']//8]['proposal'],step=x['step']) for i,x in jobs[1].items()}
    one=part(1,'u',u,mom)
    if cut:
        with (base/'interrupted.tmp').open('wb') as f:f.write(b'{"incomplete":');f.flush();os.fsync(f.fileno())
        atomic(base/'cut.json',dict(pid=os.getpid(),records=[x['sha256'] for x in (parent,null,one)]))
        print('Intentional smoke process interruption after durable mother and two branches',flush=True)
        os._exit(77)
    restart=None
    if w==0:
        old=read(base/'cut.json')
        assert old['pid']!=os.getpid() and old['records']==[x['sha256'] for x in (parent,null,one)]
        fresh=rollout(p,pipes,roots,u,mom)
        assert portable(fresh)==portable(one['rows'])
        forced={i:dict(x,id=PATHS.index((1,2,3))) for i,x in u.items()}
        literal={i:dict(x,id=1,kind='123') for i,x in u.items()}
        a=rollout(p,pipes,roots,forced,mom);b=rollout(p,pipes,roots,literal,mom)
        assert portable(a)==portable(b)
        restart=dict(old=old,new_pid=os.getpid(),no_duplicate=True,replay=portable(fresh),u123=portable(a))
    nulls=[null]+[part(j,'null',jobs[j],mom) for j in [1,2]]
    atomic(base/f'pass{w}.json',dict(status='PASS',suite=roots[0]['suite'],device=MAP[g]['visible'],pid=os.getpid(),
           signature=signature,restart=restart,gripper=switches,max_abs_error=0,anchors=jobs_as_rows(jobs),n=12,
           nulls=[z['sha256'] for z in nulls],mother=parent['sha256'],intervention=one['sha256']))
def jobs_as_rows(jobs):return [[dict(slot=i,**r) for i,r in x.items()] for x in jobs]

def worker():
    g=int(os.environ['R08_GPU'])
    signal.signal(signal.SIGTERM,controlled_exit);follow_parent(int(sys.argv[1]))
    with open(f'run/collect_gpu{g}.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if occupancy(g).get('available_mib',0)<10600:raise SystemExit(75)
        import torch
        require(g);rendering()
        from dynamic17 import Dynamic,R16_PACKAGE
        from model_step0 import collection_certify
        p=Dynamic(R16_PACKAGE)
        collection_certify(p,g)
        p.slots={i:i for i in range(4)}
        with clients() as pipes:
            if sys.argv[2]=='smoke':smoke(p,pipes,g,int(sys.argv[3]),sys.argv[4]=='cut')
            else:
                from schedule17 import serve
                serve(p,pipes,g,*sys.argv[2:])
        print('peak allocated MiB',torch.cuda.max_memory_allocated()/2**20,'peak reserved',torch.cuda.max_memory_reserved()/2**20)
if __name__=='__main__':worker()
