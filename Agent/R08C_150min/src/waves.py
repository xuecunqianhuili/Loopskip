"""Four fixed slots, no compacting, no carry-over. The model entry point must be synchronous."""
import time,hashlib,math,numpy as np,struct
from paths import need
from journal import encode,same_outcome,dispatch
def bit_hash(data):
    """Preserve shape, dtype incl. byte order and exact values. Keys sorted; no stringification of objects."""
    h=hashlib.sha256()
    def part(tag,b=b''):
        h.update(tag+len(b).to_bytes(8,'little')+b)
    def visit(x):
        if type(x) is dict:
            need(all(type(k) is str for k in x),'state key type')
            part(b'{')
            for k in sorted(x):visit(k);visit(x[k])
            part(b'}')
        elif type(x) in (list,tuple):
            part(b'[' if type(x)==list else b'(')
            for v in x:visit(v)
            part(b']')
        elif type(x) is bool:part(b'b',bytes([x]))
        elif type(x) is int:part(b'i',str(x).encode())
        elif type(x) is float:
            need(math.isfinite(x),'nonfinite scalar')
            part(b'f',struct.pack('<d',x))
        elif type(x) is str:part(b's',x.encode())
        elif x is None:part(b'n')
        elif isinstance(x,(np.ndarray,np.generic)):
            a=np.asarray(x)
            need(not a.dtype.hasobject and a.dtype.fields is None and a.dtype.kind in 'biuf','dtype')
            need(np.isfinite(a).all(),'nonfinite array')
            part(b'a',encode([a.dtype.str,list(a.shape)]));part(b'v',a.tobytes(order='C'))
        else:raise TypeError(type(x))
    visit(data);return h.hexdigest()
def finite_array(x,shape):
    need(isinstance(x,np.ndarray) and x.shape==shape and x.dtype.kind=='f' and np.isfinite(x).all(),'invalid model action')
def fixed_noise(batch,device,dtype,seed):
    from guard import read
    need(seed in (42,43) and batch==4,'fixed B4')
    import torch
    need(batch in (1,4),'batch')
    sample=torch.randn((1,32,7),device='cpu',generator=torch.Generator(device='cpu').manual_seed(seed),dtype=torch.float32)
    copies=sample.repeat(batch,1,1)
    if not hasattr(fixed_noise,'pins'):fixed_noise.pins=read('plans/noise.json')
    pin=fixed_noise.pins[str(seed)]
    actual=hashlib.sha256(sample.numpy().tobytes()).hexdigest()
    need(pin['sha256']==actual and pin['b4']==hashlib.sha256(copies.numpy().tobytes()).hexdigest(),'noise drift')
    fixed_noise.actual=actual
    return copies.to(device=device,dtype=dtype)
def jump(last,first):
    # Fallback: Euclidean differences in unnormalized control coordinates, g is the actual command.
    delta=first.astype(np.float64)-last.astype(np.float64)
    return [float(np.linalg.norm(delta[:3])),float(np.linalg.norm(delta[3:6])),int(first[-1]!=last[-1])]
def r06_first100(suite,commands):
    """Agent/R06/src/behaviour.py:behavior on first 100 executed Long commands."""
    if suite!='long' or len(commands)<100:return None
    x=np.asarray(commands[:100],dtype='<f4')
    finite_array(x,(100,7))
    a=x[:,:6].astype(np.float64)
    b=np.arange(1,len(a))%10==0
    d=np.square(np.diff(a,axis=0)).mean(axis=1)
    return dict(translation_l2=float(np.linalg.norm(a[:,:3],axis=-1).mean()),
                rotation_l2=float(np.linalg.norm(a[:,3:],axis=-1).mean()),
                second_diff_mse=float(np.square(np.diff(a,n=2,axis=0)).mean()),
                switches=int(np.count_nonzero(np.diff(x[:,6]))),
                boundary_mse=float(d[b].mean()),inside_mse=float(d[~b].mean()),
                outside_fraction=float((np.abs(a)>1).mean()))

def _barrier(workers,op,payload):
    """Dispatch an entire physics tick first. Receive order never changes slot identity."""
    from multiprocessing.connection import wait
    async_slots=[hasattr(w,op+'_async') for w in workers]
    if not any(async_slots):  # synchronous synthetic doubles
        for j,arg in payload.items():
            reply=getattr(workers[j],op)(arg)
            yield j,reply,time.monotonic_ns()
        return
    need(all(async_slots),'mixed workers')
    for j,arg in payload.items():
        getattr(workers[j],op+'_async')(arg)
    if not all(hasattr(workers[j],'conn') for j in payload):
        for j in payload:
            reply=getattr(workers[j],op+'_result')()
            yield j,reply,time.monotonic_ns()
        return
    pending={workers[j].conn:j for j in payload}
    need(len(pending)==len(payload),'duplicate slot connection')
    while pending:
        available=wait(pending,timeout=300)
        if not available:raise TimeoutError((op,'missing slot replies',sorted(pending.values())))
        for conn in available:
            j=pending.pop(conn)
            reply=getattr(workers[j],op+'_result')()
            yield j,reply,time.monotonic_ns()

def run_wave(spec,entries,workers,model,pad,check_permit,signature,remember=None):
    """Four slots advance synchronously with one process per environment.
    Request time starts when the parent receives that slot's planning observation.
    It includes the wait for other slots and ends on synchronous model return.
    """
    need(len(entries)==len(workers)==4 and len({r['wave'] for r in entries})==1,'wave')
    need([r['slot'] for r in entries]==list(range(4)),'slots')
    check_permit()
    tic=time.monotonic_ns()
    result=[None]*4;obs=[None]*4;ready=[None]*4;batches=[];actions=[[] for i in range(4)]
    caps=[700 if r['suite']=='long' else 400 for r in entries]
    for j,(state,first),received in _barrier(workers,'reset',dict(enumerate(entries))):
        ready[j]=received
        obs[j]=first
        result[j]=dict(**entries[j],id=spec['id'],protocol_hash=signature['protocol'],
            stabilized_state_hash=bit_hash(state),first_frame_hash=bit_hash(first),planning_hashes=[],
            steps=0,requests=0,batches=[],boundary=[])
    while True:
        check_permit()
        active=['terminal' not in r for r in result]
        if not any(active):break
        need([t is not None for t in ready]==active,'planning barrier')
        def request(batch):
            t=time.monotonic_ns()
            raw,commands,actual,trace=model(batch)
            returned=time.monotonic_ns()
            finite_array(raw,(4,32,7));finite_array(commands,(4,32,7))
            need(actual['vision']==4 and actual['action']==[4]*spec['n'],'B4')
            noise=getattr(fixed_noise,'actual',None)
            if 'noise_seed' in spec:need(noise==fixed_noise.pins[str(spec['noise_seed'])]['sha256'],'request seed')
            batches.append(dict(size=4,noise_hash=noise,padding=4-sum(active),active=active,
                latency_ms=(returned-t)/1e6,requests_ms=[None if x is None else (returned-x)/1e6 for x in ready],
                measured_shapes=actual,trace_hash=trace))
            return list(zip(raw,commands))
        plans=dispatch(active,obs,pad,request)
        ready=[None]*4
        for j,entry in enumerate(plans):
            if not active[j]:continue
            raw,commands=entry;r=result[j]
            r['planning_hashes'].append(bit_hash([raw,commands]))
            r['requests']+=1;r['batches'].append(4)
            if actions[j]:r['boundary'].append(jump(actions[j][-1],commands[0]))
        for i in range(10):
            payload={}
            for j,r in enumerate(result):
                if 'terminal' in r:continue
                need(r['steps']<caps[j],'budget exceeded')
                payload[j]=plans[j][1][i].copy()
            if not payload:break
            for j,(frame,done),received in _barrier(workers,'step',payload):
                r=result[j]
                actions[j].append(payload[j].copy())
                r['steps']+=1
                if done or r['steps']==caps[j]:
                    sequence=np.stack(actions[j])
                    if 'noise_seed' in spec:
                        ch=[hashlib.sha256(x.tobytes()).hexdigest() for x in sequence]
                        r.update(noise_hash=fixed_noise.actual,noise_seed=spec['noise_seed'],first_action_hash=ch[0],
                            command_hashes=ch,command_dtype=sequence.dtype.str,command_shape=list(sequence.shape[1:]))
                    r.update(success=bool(done),terminal='success' if done else 'timeout',
                             actions_hash=bit_hash(sequence),wall_s=(received-tic)*1e-9,
                             r06_first100=r06_first100(r['suite'],sequence))
                    obs[j]=None
                    if remember:remember(r['wave'],j,r)
                elif i==9:
                    need(frame is not None,'missing planning observation')
                    obs[j]=frame
                    ready[j]=received
    check_permit()
    return result,batches
def compare(rows,repeat):
    need(len(rows)==len(repeat)>0,'replay size')
    diffs=[]
    for a,b in zip(rows,repeat):
        x=same_outcome(a);y=same_outcome(b)
        keys=[k for k in x if encode(x[k])!=encode(y[k])]
        if keys:diffs.append(dict(wave=a['wave'],slot=a['slot'],fields=keys))
    return dict(episodes=len(rows),mismatches=len(diffs),differences=diffs)
