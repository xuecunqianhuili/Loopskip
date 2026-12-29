"""UUID-leased R19A LIBERO shard. Commit four fixed slots together, atomically."""
import argparse
from contextlib import contextmanager
import fcntl
import time
import traceback
from audit19lib import *
import waves
import simulation19

PROTOCOL=D/'protocol.json'
PROTOCOL_SHA='65b1d9bbb0de0a3f3762b33c16d9a97c2ff97bd1676f6355f4b5b440d44eb1d9'
NEW=('P42','BS2-42')


def folder(case):
    assert case in NEW
    return D/'waves'/case


def target(case,w):
    return folder(case)/f'wave-{w:04d}.json'


def partial(case,w,i):
    return folder(case)/'partial'/f'seen-{w:04d}-{i}.json'


def specification(case):
    assert case in NEW and digest(PROTOCOL)==PROTOCOL_SHA
    p=read(PROTOCOL)
    for name in ('preprocessing','simulator','environment','scenes'):
        assert digest(p[name]['path'])==p[name]['sha256'],name
    assert p['paths'][case]==trace(case) and p['noise_sha256']==NOISE_SHA
    gate=read(GATE)
    assert gate['status']=='PASS' and gate['domain']=='libero' and (gate['B'],gate['E'])==(4,10)
    assert digest(A/'src/paths19.py')==gate['source_sha256']
    assert gate['weight']['checkpoint_sha256']==E_SHA
    for c in CASES:
        check=gate['paths'][c]
        assert check['byte_equal'] and check['visual_slots']==SLOTS[c]
        evidence=check['evidence']
        assert evidence['real_reads']==[[[i,PHYS[i]] for i in s] for s in SLOTS[c]]
        assert evidence['visual_physical']==PHYS and evidence['prefills']==1
        assert evidence['schedule']==dict(times=[1000.,500.],deltas=[-.5,-.5])
        if c in REUSE:
            assert len(check['historical'])==3 and all(z['status']=='PASS' for z in check['historical'])
    return dict(id=case,protocol=PROTOCOL_SHA,domain='libero',weight=E_SHA,source=gate['source_sha256'],
                noise=NOISE_SHA,gate=digest(GATE),worker=digest(__file__),archive_audit=digest(D/'audit19lib.py'),
                trace_hash=canonical(trace(case)),batch=4,H=32,E=10,N=2,d=.5)


def validate(case,plan,sig,w,obj):
    body=obj['body']
    assert canonical(body)==obj['sha256'] and body['wave']==w and body['signature']==sig
    rows=body['results']
    batches=body['batches']
    validate_slots(w,rows,plan)
    validate_batches(rows,batches)
    assert len(batches)==len(body['requests']) and body['slot_hashes']==list(map(canonical,rows))
    assert body['stop_ns']>body['start_ns']>0
    for i,r in enumerate(rows):
        assert r['uuid']==r['egl']==body['device']['uuid']
        assert r['protocol_hash']==sig['protocol'] and r['id']==case
        assert read(partial(case,w,i))==same_outcome(r)
        assert r['requests']==len(r['boundary'])+1
        assert all(body['requests'][j]['plans'][i]==h for j,h in enumerate(r['planning_hashes']))
        assert body['requests'][0]['obs'][i]==r['first_frame_hash']
    for j,(b,request) in enumerate(zip(batches,body['requests'],strict=True)):
        assert b['trace_hash']==sig['trace_hash'] and b['measured_shapes']==dict(vision=4,action=[4,4])
        for field in ('plans','obs'):
            assert [h is not None for h in request[field]]==b['active']
    return obj


def accept(case):
    sig=specification(case)
    plan=read(D/'scenes.json')
    check_plan(plan)
    assert len(list(folder(case).glob('wave-*.json')))==500
    rows=[]
    stamps=[]
    commits=[]
    requests=batches=0
    for w in range(500):
        obj=validate(case,plan,sig,w,decode(target(case,w).read_bytes()))
        body=obj['body']
        rows.extend(dict(r,commit_hash=obj['sha256'],signature=sig) for r in body['results'])
        commits.append(obj['sha256'])
        stamps.append([body['start_ns'],body['stop_ns'],body['device']['uuid']])
        requests+=sum(r['requests'] for r in body['results'])
        batches+=len(body['batches'])
    source=dict(signature=sig,commits_sha256=canonical(commits),batches=batches,requests=requests,
                trace=trace(case),wave_folder=str(folder(case)),
                wall_s=(max(end for _,end,_ in stamps)-min(start for start,_,_ in stamps))*1e-9,
                sum_wave_s=sum(end-start for start,end,_ in stamps)*1e-9,
                uuids=sorted(set(uid for _,_,uid in stamps)))
    return publish(case,rows,source,PROTOCOL)


@contextmanager
def wave_lock(case,w):
    path=folder(case)/'locks'/f'{w:04}.lock'
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


class CheckFirst:
    """Validate stable physics, controllers, RNG and the entire first observation before inference."""
    def __init__(self,sim,scene):
        self.sim=sim
        self.scene=scene
    def __getattr__(self,k):
        return getattr(self.sim,k)
    def reset_result(self):
        state,obs=self.sim.reset_result()
        actual=[bit_hash(state),bit_hash(obs)]
        expected=[self.scene['stabilized_state_hash'],self.scene['first_frame_hash']]
        if actual!=expected:
            err=dict(kind='initial_state_or_observation',expected=expected,actual=actual,
                     wave=self.scene['wave'],slot=self.scene['slot'],state=state)
            save(D/'checks/mismatch'/f'{time.time_ns()}-{os.getpid()}.json',err)
            raise AssertionError(err)
        assert obs['task_description']==self.scene['instruction']
        return state,obs


class Predictor:
    def __init__(self,policy,sig):
        self.policy,self.sig=policy,sig
        self.requests=[]
    def __call__(self,batch):
        args=prepare(batch)
        raw=self.policy.plan(self.sig['id'],args).numpy()
        cmd=commands(raw)
        assert raw.dtype==cmd.dtype==np.float32 and raw.shape==cmd.shape==(4,32,7)
        real=[x is not None for x in batch]
        self.requests.append(dict(obs=[bit_hash(x) if x is not None else None for x in batch],
            plans=[bit_hash([raw[i],cmd[i]]) if real[i] else None for i in range(4)]))
        # The full model trace and real B4 shapes are checked by the gate bound to this source SHA.
        return raw,cmd,dict(vision=args[0].shape[0],action=[raw.shape[0]]*2),self.sig['trace_hash']


def run_one(case,plan,sig,w,policy,device,slots):
    with wave_lock(case,w):
        if target(case,w).exists():
            validate(case,plan,sig,w,decode(target(case,w).read_bytes()))
            return
        entries=[dict(r,uuid=device['uuid'],egl=device['uuid']) for r in plan[4*w:4*w+4]]
        workers=[CheckFirst(s,dict(r)) for s,r in zip(slots,entries,strict=True)]
        for entry in entries:
            # waves.run_wave computes these independently from the live simulator.
            del entry['stabilized_state_hash'],entry['first_frame_hash']
        predict=Predictor(policy,sig)
        def remember(wave,i,r):
            assert wave==w and r['slot']==i and identity(r)==identity(plan[4*w+i])
            save(partial(case,w,i),same_outcome(r))
        start=time.time_ns()
        rows,batches=waves.run_wave(dict(id=case,n=2),entries,workers,predict,
                                   lambda _:None,lambda:None,sig,remember)
        stop=time.time_ns()
        body=dict(signature=sig,wave=w,results=rows,batches=batches,requests=predict.requests,
                  slot_hashes=list(map(canonical,rows)),start_ns=start,stop_ns=stop,
                  pid=os.getpid(),children=[s.process.pid for s in slots],device=device)
        record=dict(body=body,sha256=canonical(body))
        validate(case,plan,sig,w,record)
        save(target(case,w),record)
        print(json.dumps(dict(stage='committed',case=case,wave=w,sha256=record['sha256'],
                              episodes=4,elapsed_s=(stop-start)*1e-9,requests=sum(r['requests'] for r in rows),
                              batches=len(batches),uuid=device['uuid'])),flush=True)


def binding():
    import torch
    uid=os.environ['CUDA_VISIBLE_DEVICES']
    assert uid.startswith('GPU-') and ',' not in uid
    physical,=[d for d in read(ROOT/'Agent/R13A/checks/devices.json') if d['uuid']==uid]
    cores=sorted(os.sched_getaffinity(0))
    assert len(cores)>=5
    offset=(physical['id']*len(cores)//8)%len(cores)
    cores=(cores+cores)[offset:offset+5]
    os.sched_setaffinity(0,{cores[0]})
    assert torch.cuda.device_count()==1
    torch.cuda.set_device(0)
    prop=torch.cuda.get_device_properties(0)
    assert 'GPU-'+str(prop.uuid)==uid
    assert torch.are_deterministic_algorithms_enabled()
    numeric=dict(device=prop.name,compute=[prop.major,prop.minor],matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
        cudnn_tf32=torch.backends.cudnn.allow_tf32,benchmark=torch.backends.cudnn.benchmark,
        deterministic=torch.are_deterministic_algorithms_enabled(),torch=str(torch.__version__),
        sdpa={k:getattr(torch.backends.cuda,k+'_sdp_enabled')() for k in ['math','flash','mem_efficient','cudnn']})
    assert numeric==read(PROTOCOL)['numeric'],numeric
    return dict(uuid=uid,index=physical['id'],egl_uuid=uid,cores=cores)


def run(case,start,stop):
    assert 0<=start<stop<=500
    os.chdir(D)
    sig=specification(case)
    plan=read(D/'scenes.json')
    check_plan(plan)
    save(folder(case)/'signature.json',sig)
    todo=[]
    for w in range(start,stop):
        if target(case,w).exists():validate(case,plan,sig,w,decode(target(case,w).read_bytes()))
        else:todo.append(w)
    if todo:
        configure()
        from paths19 import LiberoE
        device=binding()
        verify_old_code()
        assets=read(OLD/'plans/protocol.json')['environment']
        assert digest(OLD/'plans/protocol.json')==PROTO_SHA
        assert digest(DATA/'prompts.json')==assets['prompts']['sha256']
        assert digest(D/'config/config.yaml')==digest(OLD/'runtime/libero_config/config.yaml')
        for path,h in assets['sources'].items():
            assert digest(path)==h,path
        for t in assets['tasks']:
            assert digest(t['cache']['path'])==t['cache']['sha256']
            for field in ['init','bddl']:
                assert digest(t[field+'_path'])==t[field+'_sha256']
        policy=LiberoE()
        assert sig==specification(case)
        with simulation19.Four(device) as slots:
            for w in todo:
                try:
                    run_one(case,plan,sig,w,policy,device,slots)
                except BaseException as exc:
                    save(D/'checks/errors'/f'{time.time_ns()}-{os.getpid()}.json',
                         dict(wave=w,case=case,device=device,stage='uncommitted',trace=traceback.format_exc(),
                              reason=repr(exc),action='replay whole wave against immutable terminal identities'))
                    raise
    if len(list(folder(case).glob('wave-*.json')))==500:
        print(json.dumps(accept(case)),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--case',choices=NEW,required=True)
    parser.add_argument('--start',type=int,default=0)
    parser.add_argument('--stop',type=int,default=500)
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    if args.verify:
        print(json.dumps(accept(args.case)))
    else:
        run(args.case,args.start,args.stop)
