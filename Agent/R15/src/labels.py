"""F5 offline labels. Never consumes a previous model's features, labels or rollouts."""
from labels_index import *
import io,fcntl,math,time,sys

class Input:
    def __init__(self):
        import pyarrow.parquet as pq
        self.gt=arrays(PLAN/'ground_truth.npz')
        self.ob=arrays(PLAN/'observation.npz')
        self.keys=self.ob['key']
        self.batches=arrays(PLAN/'batches.npz')
        tbl=pq.read_table(PLAN/'windows.parquet',columns=['suite','task_id'],use_threads=False)
        self.tasks=np.array([10*SUITES.index(w['suite'])+w['task_id'] for w in tbl.to_pylist()],np.int64)
        self.prompts=read(PROMPTS)
        self.images={}
        assert np.array_equal(self.gt['key'],self.keys)
    def args(self,p,s,j):
        import torch
        rows=self.batches[s][j]
        pics=np.zeros((4,3,224,448),dtype=np.float32)
        state=np.zeros((4,8),dtype=np.float32)
        prompts=[p.pad_prompt]*4
        for slot,r in enumerate(rows):
            if r<0:continue
            state[slot]=self.ob['state'][r]
            prompts[slot]=self.prompts[self.ob['prompt'][r]]
            for v in range(2):
                name=self.ob[f'video{v}'][r]
                if name not in self.images:
                    self.images[name]=np.memmap(VIEWS/(name+'.f32'),mode='r',dtype='<f4').reshape(-1,3,224,224)
                pics[slot,:,:,224*v:224*(v+1)]=self.images[name][self.ob[f'view_row{v}'][r]]
        return p.inputs(torch.from_numpy(pics),torch.from_numpy(state),prompts)
    def selection(self,s,rows):
        return np.asarray([sample(self.keys[r]) if s=='train' else list(range(21)) for r in rows],dtype=np.int64)

def signature():
    plan=read(R/'plans/labels.json')
    assert plan['status']=='PASS' and plan['weight']==F5_SHA and plan['noise']==NOISE
    check(R/'src/labels_index.py',plan['source'])
    check(PROMPTS,plan['prompts'])
    check(R.parent/'R14C/src/paths14b.py','6ddfee453744de273b8baecc829d1d2faf7ddc56069d1e27b719019e331f0f77')
    files=['env.sh','src/labels.py','src/labels_features.py','src/labels_index.py','plans/labels.json','checks/assets.json',
           '../R14A_F5/src/paths14.py','../R14C/src/paths14b.py','../R10F/src/inference.py',
           '../../third_git/LoopedWAM/src/loopedwam/models/elastic.py','../R14C/checks/protocol.json']
    return sha(json.dumps({k:digest(R/k) for k in files},sort_keys=True).encode())

def policy(uid):
    import torch,paths14b
    from devices import MAP,require
    ids=[i for i,c in MAP.items() if c['visible']==uid]
    i,=ids
    assert torch.cuda.device_count()==1
    if torch.cuda.mem_get_info()[0]<(8500<<20):raise SystemExit(75)
    require(i)
    assert torch.backends.cudnn.version()==read(R.parent/"R14C/checks/actual_trace.json")["BS2-42"]["stack"]["cudnn"]==91900
    torch.cuda.set_per_process_memory_fraction(6600/81920)
    c=torch.backends.cuda
    backend=dict(flash=c.flash_sdp_enabled(),mem_efficient=c.mem_efficient_sdp_enabled(),math=c.math_sdp_enabled(),
                 matmul_tf32=c.matmul.allow_tf32,cudnn_tf32=torch.backends.cudnn.allow_tf32,workspace=os.getenv('CUBLAS_WORKSPACE_CONFIG'))
    assert backend==read(R.parent/'R14C/checks/protocol.json')['sdpa']
    assert paths14b.WEIGHT==F5 and paths14b.SHA==F5_SHA
    check(F5,F5_SHA)
    p=paths14b.Resident(route='P42',n=2)
    assert all(not a.requires_grad and a.grad is None and a.dtype==torch.float32 for a in p.net.parameters())
    assert not p.net.training and not torch.backends.cudnn.benchmark and torch.backends.cudnn.deterministic
    p.trace_calls=False
    print('F5 frozen',uid,'torch',torch.__version__,backend,flush=True)
    return p

def same(a,b,what):
    import torch
    if torch.is_tensor(a):
        assert a.dtype==b.dtype and a.shape==b.shape and torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8)),what
    else:
        assert a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes(),what

def evaluate(frame,p,ids,active):
    """One two-step solve for each active slot; static B4 shape also for mixed train masks."""
    import torch
    from loopedwam.models import elastic
    from paths14b import velocity
    plan=[slots(PATHS[i]) for i in ids]
    mot,expert=p.net.student,p.net.student_action
    schedule=mot.virtual_schedule()
    z,cond,cache=frame[:3]
    _,mask,text_kv=cond
    with torch.autocast('cuda',dtype=torch.bfloat16):
        ts,dt=p.net.parent.infer_action_scheduler.build_inference_schedule(2,z.device,z.dtype,shift_override=1.)
        for j in range(2):
            tau=(ts[j]/1000).expand(4)
            native=ts[j].expand(4)
            if len({ids[k] for k in active})==1:
                v=velocity(p.net,z,tau,cond,cache,slots=plan[active[0]][j],d=.5,native_timestep=native)
            else:
                t=expert.time_embedding(elastic.sinusoidal_embedding_1d(expert.freq_dim,native))
                tmod=expert.time_projection(t).unflatten(1,(6,expert.hidden_dim))
                tmod=tmod+p.net.step_condition(tau.new_full(tau.shape,.5))
                x=expert.action_encoder(z)
                freqs=expert.get_freqs(8)
                partial=[[k in active and slot in plan[k][j] for k in range(4)] for slot in range(3,9)]
                decisions=torch.tensor(partial,dtype=torch.bool,device=z.device)[:,:,None,None]
                for slot in range(30):
                    if 3<=slot<9:
                        hit=partial[slot-3]
                        if not any(hit):continue
                        x0=x
                        if not all(hit):
                            take=decisions[slot-3]
                            x=torch.where(take,x,0.)
                    elif slot not in plan[active[0]][j]:
                        continue
                    x=elastic._block(mot,schedule[slot][1],slot,x,freqs,tmod,mask,*cache,text_kv)
                    if 3<=slot<9 and not all(hit):x=torch.where(take,x,x0)
                v=expert.post(x)
            z=z+v*dt[j]
    return z

def errors(ub,physical,gt,rows):
    cmd=np.sign(1.-2.*physical[:,:,:,6]).astype(np.int8)
    diff=np.abs(ub[...,:6].astype(np.float64)-gt['u'][rows,None,:,:6])
    e6=diff.mean(axis=(2,3))
    eg=(cmd!=gt['cmd'][rows,None,:]).mean(axis=2)
    raw=np.abs(physical.astype(np.float64)-gt['physical'][rows,None]).mean(axis=2)
    e=e6+.1*eg
    y=(e[:,:1]-e)/(e[:,:1]+e+1e-6)
    assert np.array_equal(np.sign(y),np.sign(e[:,:1]-e)) and (y[:,0]==0).all()
    return dict(cmd=cmd,E6=e6,Eg=eg,E=e,y=y,mae_physical=raw)

def independent(a,gt):
    """Separate FP64 scalar path for all small-gate labels."""
    n=0;high=0.
    for i,r in enumerate(a['row']):
        for j in range(a['u'].shape[1]):
            u=a['normalized'][i,j]
            z=a['physical'][i,j]
            e6=math.fsum(abs(float(u[t,d])-float(gt['u'][r,t,d])) for t in range(8) for d in range(6))/48
            cmd=[(1 if g<.5 else (-1 if g>.5 else 0)) for g in z[:,6]]
            exp=[(1 if g==0 else -1) for g in gt['physical'][r,:,6]]
            assert cmd==a['cmd'][i,j].tolist() and exp==gt['cmd'][r].tolist()
            eg=sum(x!=y for x,y in zip(cmd,exp))/8
            e=e6+eg/10
            if j==0:e0=e
            y=(e0-e)/(e0+e+1e-6)
            err=max(abs(a[k][i,j]-v) for k,v in zip(('E6','Eg','E','y'),(e6,eg,e,y)))
            assert err<1e-12,(a['key'][i],j,e6,eg,e,y)
            high=max(high,err);n+=1
    return dict(labels=n,max_abs=float(high),positive=int((a['y']>0).sum()),negative=int((a['y']<0).sum()))

def finite(d):
    for k,v in d.items():
        if v.dtype.kind=='f' and not np.isfinite(v).all():
            bad=tuple(np.argwhere(~np.isfinite(v))[0])
            raise FloatingPointError(f'{k}{bad}, key={d["key"][bad[0]]!r}')

def batch(p,inp,s,j,audit=False):
    import torch,paths14b
    from labels_features import prefill,pool
    rows=inp.batches[s][j]
    active=np.flatnonzero(rows>=0).tolist()
    idx=rows[active]
    ids=inp.selection(s,idx)
    args=inp.args(p,s,j)
    frame=prefill(p,args)
    x=pool(frame)
    initial=frame.z.cpu().numpy().copy()
    assert all(sha(z.tobytes())==NOISE for z in initial)
    outputs=[]
    for column in ids.T:
        allids=[0]*4
        for k,i in zip(active,column):allids[k]=int(i)
        outputs.append(evaluate(frame,p,allids,active))
    ub=torch.stack(outputs,dim=1)
    physical=p.action.backward(ub)
    same(initial,frame.z.cpu().numpy(),'noise mutation')
    assert ub.dtype==physical.dtype==torch.float32
    result=dict(row=idx,key=inp.keys[idx],task=inp.tasks[idx],x=x.cpu().numpy()[active],u=ids,
                batch=np.full(len(idx),j,dtype=np.int64),slot=np.asarray(active,dtype=np.int64),
                normalized=ub.cpu().numpy()[active],physical=physical.cpu().numpy()[active])
    finite(result)
    result.update(errors(result['normalized'],result['physical'],inp.gt,idx))
    if audit:
        same(x[:,-8:],p.state.forward(args[1]),'native Min-Max proprio')
        same(p.action.forward(torch.as_tensor(inp.gt['physical'][idx],device=p.device)).cpu().numpy(),inp.gt['u'][idx],'expert normalizer')
        cmd=torch.sign(1.-2.*p.action.backward(torch.as_tensor(inp.gt['u'][idx],device=p.device))[:,:,6]).to(torch.int8)
        same(cmd.cpu().numpy(),inp.gt['cmd'][idx],'expert gripper')
        assert len(active)==4
        p.trace_calls=True
        for i in np.unique(ids):
            key=tuple(map(tuple,slots(PATHS[i])))
            if i<=1:
                p.set_route(('P42','BS2-42')[i])
                assert p.path_key==key
            else:p.path_key=key
            ref=p.act(paths14b.Frame(*frame[:3]))
            assert p.calls==[(k,paths14b.PHYS[k]) for step in key for k in step]
            for a,b in np.argwhere(ids==i):
                same(p.last_normalized[a],ub[a,b],('normalized',i,a))
                same(ref[a],physical[a,b],('denormalized',i,a))
        p.trace_calls=False
        p.set_route('P42')
    finite(result)
    return result

def filename(s,k,smoke=False):
    return R/('review/labels' if smoke else 'labels')/s/f'{k:05d}.npz'
def store(path,d,sig,smoke):
    b=io.BytesIO()
    np.savez(b,**d,signature=sig,smoke=smoke,noise=NOISE)
    data=b.getvalue()
    with np.load(io.BytesIO(data),allow_pickle=False) as z:
        for name,t in d.items():same(t,z[name],name)
    if path.exists() and path.read_bytes()==data:
        pass
    elif path.exists() and digest(path)==read_sha(path):
        raise RuntimeError(f'Cannot overwrite a valid shard with new content: {path}')
    else:atomic(path,data)
    h=sha(data)
    atomic(path.with_suffix('.sha256'),(h+'  '+str(path.relative_to(R))+'\n').encode())
    return h
def read_sha(path):
    side=path.with_suffix('.sha256')
    if not side.is_file():return ''
    fields=side.read_bytes().split()
    return fields[0].decode('ascii','ignore') if fields else ''
def signature_ok(path,sig):
    if not path.is_file() or read_sha(path)!=digest(path):return False
    with np.load(path,allow_pickle=False) as a:
        if str(a['signature'])!=sig or bool(a['smoke']):raise RuntimeError(f'Incompatible existing shard {path}')
    return True
def metrics():
    import torch
    return dict(peak_mib=torch.cuda.max_memory_reserved()//2**20,free_mib=torch.cuda.mem_get_info()[0]//2**20,
                uid=os.environ['CUDA_VISIBLE_DEVICES'],pid=os.getpid(),t=time.time())
def gate(p,inp,sig):
    evidence={}
    frozen=[a._version for a in p.net.parameters()]
    for s in N:
        d=batch(p,inp,s,0,audit=True)
        path=filename(s,0,True)
        stats=independent(d,inp.gt)
        stats['sha256']=store(path,d,sig,True)
        evidence[s]=stats
        print('gate',s,stats,metrics(),flush=True)
    assert frozen==[a._version for a in p.net.parameters()]
    assert all(not a.requires_grad and a.grad is None for a in p.net.parameters())
    save('checks/label_gate.json',dict(status='PASS',signature=sig,sandbox=evidence,noise=NOISE,stats=STATS,
        F5_frozen=True,vision_prefill_per_request=1,feature_shape=[4,7176],device=metrics(),
        comparisons='All selected independent mixed B4 train candidates and 21 dev paths vs static R14C at same slots, bitwise FP32 before and after backward().',
        gripper='expert and policy sign(1-2*g) in physical units',step_slots=list(map(slots,PATHS))))
def units(inp):
    for s in N:
        count=len(inp.batches[s])
        for j in range(0,count,SHARD):
            yield s,j//SHARD,j,min(j+SHARD,count)
def checked_gate(sig):
    result=read(R/'checks/label_gate.json')
    assert result['status']=='PASS' and result['signature']==sig
    for s,item in result['sandbox'].items():check(filename(s,0,True),item['sha256'])
    return result
def worker(p,inp,sig):
    import torch
    uid=os.environ['CUDA_VISIBLE_DEVICES']
    checked_gate(sig)
    # Every new process must reproduce the isolated check, including mixed B4 masks.
    for s in N:
        d=batch(p,inp,s,0)
        ref=arrays(filename(s,0,True))
        for name,x in d.items():same(x,ref[name],('cross GPU',s,name,uid))
    print('cross_card PASS',metrics(),flush=True)
    save(f'checks/label_device_{uid}.json',dict(status='PASS',signature=sig,**metrics()))
    stop=R/'run'/('stop_LABEL_'+uid)
    for s,k,start,end in units(inp):
        path=filename(s,k)
        if stop.exists():raise SystemExit(75)
        with open(R/'run'/f'label-{s}-{k:05d}.lock','a+') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:continue
            if signature_ok(path,sig):continue
            t=time.time();parts=[]
            print('begin',s,k,start,end,metrics(),flush=True)
            for j in range(start,end):
                if stop.exists() or torch.cuda.mem_get_info()[0]<(2000<<20):raise SystemExit(75)
                try:parts.append(batch(p,inp,s,j))
                except BaseException:
                    print('batch failed',s,j,inp.batches[s][j],flush=True)
                    raise
            d={name:np.concatenate([a[name] for a in parts],axis=0) for name in parts[0]}
            assert len(d['key'])==len(set(d['key']))==int((inp.batches[s][start:end]>=0).sum())
            h=store(path,d,sig,False)
            print('committed',json.dumps(dict(split=s,shard=k,windows=len(d['key']),elapsed=time.time()-t,sha256=h,
                                              candidates=d['u'].size,**metrics())),flush=True)
def verify(inp,sig):
    checked_gate(sig)
    seen=set();files={};counts=Counter();candidates=Counter()
    for s,k,start,end in units(inp):
        path=filename(s,k)
        assert signature_ok(path,sig),path
        d=arrays(path)
        finite(d)
        expected=inp.batches[s][start:end]
        a,b=np.where(expected>=0)
        idx=expected[a,b]
        for name,data in [('row',idx),('batch',a+start),('slot',b),('key',inp.keys[idx]),
                          ('task',inp.tasks[idx]),('u',inp.selection(s,idx))]:
            same(d[name],data,(path,name))
        assert d['x'].shape==(len(idx),7176) and d['x'].dtype==np.float32
        assert d['normalized'].shape==d['physical'].shape==(len(idx),WIDTH[s],8,7)
        assert d['normalized'].dtype==d['physical'].dtype==np.float32 and str(d['noise'])==NOISE
        for name,t in errors(d['normalized'],d['physical'],inp.gt,idx).items():same(d[name],t,(path,name))
        assert not seen.intersection(d['key'])
        seen.update(d['key']);counts[s]+=len(idx);candidates[s]+=d['u'].size
        files[str(path.relative_to(R))]=read_sha(path)
    assert len(seen)==33970 and counts==N and candidates=={'train':152990,'dev':70812}
    assert set(files)=={str(f.relative_to(R)) for f in (R/'labels').glob('*/*.npz')}
    print('label verification PASS',counts,candidates,len(files),flush=True)
    save('checks/labels.json',dict(status='PASS',files=files,signature=sig,windows=dict(counts),candidates=dict(candidates),
         plan=digest(R/'plans/labels.json'),gate=digest(R/'checks/label_gate.json'),duplicate=0,split_overlap=0,
         finite=True,encoding='u is the index in plans/labels.json paths; key is R12A SHA256 of immutable window_key'))
def main(mode):
    assert mode in ('worker','gate','verify')
    base_checks()
    sig=signature()
    inp=Input()
    if mode=='verify':return verify(inp,sig)
    import torch
    try:
        p=policy(os.environ['CUDA_VISIBLE_DEVICES'])
        with torch.inference_mode():
            if mode=='gate':gate(p,inp,sig)
            else:worker(p,inp,sig)
    except torch.cuda.OutOfMemoryError:
        import traceback
        traceback.print_exc()
        raise SystemExit(75)
if __name__=='__main__':main(sys.argv[1])
