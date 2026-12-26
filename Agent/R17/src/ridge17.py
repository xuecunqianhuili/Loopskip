"""R17 frozen Gate calibration. Solve on CPU, make all choices on the CUDA deployment operator."""
import io,math,os,sys,subprocess
from pathlib import Path
from uuid import uuid4
import numpy as np
from learnio17 import (BASE,SHA16,LAMBDAS,NEAR,SCALE_FLOOR,TOL,hashes,hashobj,digest,sha,weights,verify,
    read,read_rule,save,atomic,arrays,save_npz,npbytes,csv_bytes,sync)

LABEL='results/labels.npz'
PROOF='checks/labels.json'
RULE='plans/fit_rule.json'
FIT='checks/fit.json'
RESTART='checks/restart_fit.json'
OUT=Path('checkpoints/fit')
SOL=OUT/'solutions.npz'
SCORES='results/fit_predictions.npz'
CHOICE='results/dev_selection.csv'
DPL='plans/deployment.json'
ROUTER='weights/router.pt'
INFO='weights/router.json'
SOURCES=[RULE,PROOF,LABEL,'src/fit17.py','src/learnio17.py','src/ridge17.py','src/labels17.py',
         'src/dynamic17.py','../R16/src/dynamic16.py','env.sh']
STAGES=['mean','variance','normal_equations']
WIDTH=65
SHARD=64


def signed(path):
    x=read(path)
    assert x['status']=='PASS' and x['signature']==hashobj({k:v for k,v in x.items() if k!='signature'})
    return x


def commit(path,d):
    d=dict(d,status='PASS')
    save(path,dict(d,signature=hashobj(d)))
    return signed(path)


def dataset():
    read_rule()
    receipt=signed(PROOF)
    verify(receipt['source'])
    verify({LABEL:receipt['files'][LABEL]})
    d=arrays(LABEL)
    assert 'y123' not in d and len(set(d['branch_key']))==len(d['q'])==receipt['main']
    assert d['h'].shape==(receipt['main'],64) and d['h'].dtype==np.float32 and np.isfinite(d['h']).all()
    assert np.isin(d['y'],[-1,0,1]).all() and np.array_equal(d['y'],d['R']-d['R0'])
    assert np.isin(d['split'],['train','dev']).all()
    for split,n in (('train',48),('dev',16)):
        w=d['split']==split
        keys,inv,k=np.unique(d['root_key'][w],return_inverse=True,return_counts=True)
        assert len(keys)==n*40 and min(k)>=1 and max(k)<=3
        assert np.array_equal(d['q'][w],1./(n*40*k[inv])) and abs(math.fsum(d['q'][w])-1)<1e-14
        assert int(w.sum())==receipt[split]['anchors'] and (len(set(d['root_key'][w & (d['y']!=0)]))
            ==receipt[split]['nonzero_roots'])
    src={**SHA16,**hashes(SOURCES)}
    return d,src,hashobj(src)


def part(d,idx):return {k:v[idx] for k,v in d.items()}


def pack(state):
    return {**state,'checksum':sha(npbytes(state))}


def restore(p,sig,order,ns):
    ck=arrays(p)
    checksum=str(ck.pop('checksum'))
    if sha(npbytes(ck))!=checksum:raise ValueError('checkpoint checksum mismatch')
    assert str(ck['signature'])==sig and str(ck['order'])==order and int(ck['shards'])==ns,('stale checkpoint',p)
    return ck


def accumulate(d,folder,sig,shard=SHARD,stop=None):
    q=d['q']
    m=len(q)
    ns=math.ceil(m/shard)
    assert m>0 and abs(math.fsum(q)-1)<1e-13
    latest=folder/'latest.npz'
    previous=folder/'previous.npz'
    order=hashobj(d['branch_key'].tolist())
    h=d['h'].astype(np.float64)
    y=d['y'].astype(np.float64)
    state=dict(signature=sig,order=order,shards=ns,shard_size=shard,stage='initial',cursor=0,
        anchor_cursor=0,updates=0,mean=np.zeros(64),variance=np.zeros(64),mass=np.zeros(3),
        gram=np.zeros((WIDTH,WIDTH)),rhs=np.zeros(WIDTH),yty=0.)
    for p in (latest,previous):
        if not p.exists():continue
        try:state=restore(p,sig,order,ns)
        except AssertionError:raise
        except Exception as err:
            quarantine=p.with_name(p.name+'.bad.'+uuid4().hex)
            os.replace(p,quarantine)
            print('Unreadable checkpoint isolated',quarantine,repr(err),flush=True)
            continue
        assert int(state['shard_size'])==shard
        break
    save_npz(folder/'order.npz',dict(branch_key=d['branch_key'],root_key=d['root_key'],q=q,signature=sig))
    begin=int(state['updates'])
    assert 0<=begin<=ns*3 and (stop is None or begin<stop<=ns*3)
    if begin:
        assert int(state['cursor'])==(begin-1)%ns+1 and state['stage']==STAGES[(begin-1)//ns]
        print('Resuming',folder,str(state['stage']),int(state['cursor']),'of',ns,flush=True)
    for update in range(begin,ns*3):
        stage,idx=divmod(update,ns)
        end=min(m,(idx+1)*shard)
        ii=slice(idx*shard,end)
        x=h[ii];w=q[ii];v=y[ii]
        state['mass'][stage]+=w.sum()
        if stage==0:state['mean']+=w@x
        elif stage==1:state['variance']+=w@np.square(x-state['mean'])
        else:
            z=(x-state['mean'])/np.maximum(SCALE_FLOOR,np.sqrt(state['variance']))
            z=np.column_stack((z,np.ones(len(z))))
            wz=z.T*w
            state['gram']+=wz@z
            state['rhs']+=wz@v
            state['yty']+=w@np.square(v)
        state.update(stage=STAGES[stage],updates=update+1,cursor=idx+1,anchor_cursor=end)
        if end==m:
            assert abs(state['mass'][stage]-1)<1e-13
            save_npz(folder/(STAGES[stage]+'.npz'),pack(state))
        save_npz(latest,pack(state),immutable=False,previous=previous)
        if folder==OUT and (idx%10==0 or end==m):
            save('run/fit.json',dict(pid=os.getpid(),signature=sig,phase=STAGES[stage],cursor=idx+1,
                shards=ns,anchors=end,total_anchors=m),immutable=False)
            print(STAGES[stage],idx+1,'/',ns,'train anchors',end,flush=True)
        if update+1==stop:break
    return restore(latest,sig,order,ns)


def solve(state,d):
    assert int(state['updates'])==int(state['shards'])*3
    mu=state['mean'];sigma=np.sqrt(state['variance']);scale=np.maximum(sigma,SCALE_FLOOR)
    h=d['h'].astype(np.float64);q=d['q'];y=d['y'].astype(np.float64)
    Z=np.column_stack(((h-mu)/scale,np.ones(len(q))))
    A=state['gram'];rhs=state['rhs']
    assert np.allclose(A,Z.T@(q[:,None]*Z),rtol=2e-12,atol=2e-14)
    assert np.allclose(rhs,Z.T@(q*y),rtol=2e-12,atol=2e-14)
    assert abs(float(state['yty'])-q@np.square(y))<1e-13
    reg=np.eye(WIDTH);reg[-1,-1]=0
    rows=[]
    for lam in LAMBDAS:
        M=A+lam*reg
        theta=np.linalg.solve(M,rhs)
        resid=np.max(np.abs(M@theta-rhs))
        design=np.vstack((np.sqrt(q)[:,None]*Z,math.sqrt(lam)*reg[:64]))
        independent=np.linalg.lstsq(design,np.r_[np.sqrt(q)*y,np.zeros(64)],rcond=None)[0]
        diff=np.max(np.abs(theta-independent))
        assert resid<1e-11 and diff<1e-9,(lam,resid,diff)
        raw=theta.copy()
        raw[:64]/=scale
        raw[-1]-=raw[:64]@mu
        mse=q@np.square(Z@theta-y)
        penalty=lam*(theta[:64]@theta[:64])
        loss=mse+penalty
        fold_error=float(np.max(np.abs(Z@theta-(h@raw[:64]+raw[-1]))))
        assert fold_error<1e-8
        assert abs(loss-(theta@M@theta-2*rhs@theta+state['yty']))<1e-10
        if not y.any():assert np.all(theta==0) and np.all(raw==0)
        rows.append(dict(lam=lam,theta=theta,raw64=raw,raw32=raw.astype(np.float32),mse=mse,penalty=penalty,
                         loss=loss,residual=resid,lstsq_max_abs=diff,fold_error=fold_error))
    out={k:np.asarray([x[k] for x in rows]) for k in rows[0]}
    out.update(mean=mu,sigma=sigma,scale=scale,gram=A,rhs=rhs)
    assert all(np.isfinite(a).all() for a in out.values())
    return out


def score(d,sol):
    """One Linear invocation per original B4. Unrecorded slots contain zeros and cannot affect other rows."""
    import torch,model16
    assert torch.cuda.device_count()==1 and 'A800' in torch.cuda.get_device_name(0)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False
    r=model16.load_router(BASE/'weights/router.pt','cuda')
    layers=[r.gate[2]]
    for raw in sol['raw32']:
        layer=torch.nn.Linear(64,1,dtype=torch.float32).eval().requires_grad_(False)
        layer.weight.copy_(torch.from_numpy(raw[None,:64]))
        layer.bias.copy_(torch.from_numpy(raw[64:]))
        layers.append(layer.cuda())
    _,group=np.unique(np.column_stack([d['wave'],d['step']]),axis=0,return_inverse=True)
    group=group.reshape(-1)
    slots=d['slot']
    assert len(set(zip(group,slots)))==len(slots) and np.isin(slots,range(4)).all()
    batch=np.zeros((int(group.max())+1,4,64),np.float32)
    batch[group,slots]=d['h']
    with torch.inference_mode(),torch.autocast('cuda',enabled=False):
        batched=torch.from_numpy(batch).cuda().unbind(0)
        parts=[]
        for layer in layers:
            a=torch.stack([layer(x)[:,0] for x in batched]).cpu().numpy()
            assert np.isfinite(a).all()
            parts.append(a[group,slots])
    old,*new=parts
    assert old.tobytes()==d['gate'].tobytes(),('R16 FP32 B4 score drift',float(np.max(np.abs(old-d['gate']))))
    return np.stack(new),dict(device=torch.cuda.get_device_name(0),uuid=os.environ['CUDA_VISIBLE_DEVICES'],
        torch=str(torch.__version__),cuda=str(torch.version.cuda),cudnn=torch.backends.cudnn.version(),
        TF32=torch.backends.cuda.matmul.allow_tf32,operator='torch.nn.Linear(64,1) CUDA B4 float32',
        gate16_replayed=len(old),gate16_sha256=sha(old.tobytes()),batches=len(batch))


def choose(d,sol,pred):
    dev=d['split']=='dev';train=~dev
    assert pred.shape==(3,len(dev)) and pred.dtype==np.float32
    q=d['q'][dev];y=d['y'][dev]
    z=(d['h'].astype(np.float64)-sol['mean'])/sol['scale']
    rows=[]
    for i,lam in enumerate(LAMBDAS):
        raw=pred[i]
        a=raw[dev]>0
        G=math.fsum(q[a]*y[a])
        row={'lambda':lam,'G':G,'split_rate':math.fsum(q[a]),'wins':int(np.sum(a&(y>0))),
             'losses':int(np.sum(a&(y<0))),'accepted':int(a.sum())}
        row.update({k:float(sol[k][i]) for k in ('loss','mse','penalty','residual','lstsq_max_abs','fold_error')})
        ref=z@sol['theta'][i,:64]+sol['theta'][i,64]
        for s,w in [('train',train),('dev',dev)]:
            delta=np.abs(raw[w]-ref[w])
            row.update({s+'_max_export_error':float(delta.max()),s+'_mean_export_error':float(delta.mean()),
                s+'_near_zero64':int((np.abs(ref[w])<=NEAR).sum()),s+'_near_zero32':int((np.abs(raw[w])<=NEAR).sum()),
                s+'_decision_flips':int(np.sum((raw[w]>0)!=(ref[w]>0)))})
        rows.append(row)
    peak=max(r['G'] for r in rows)
    winner=min((i for i,r in enumerate(rows) if peak-r['G']<=TOL),key=lambda i:(rows[i]['split_rate'],-LAMBDAS[i]))
    for i,r in enumerate(rows):r['selected']=winner==i
    return rows,winner


def sandbox_child(attempt,mode):
    """Regression on a small subset, isolated from the formal checkpoint namespace."""
    assert len(attempt)==32 and int(attempt,16)>=0
    assert mode in ('continuous','mean','variance','normal_equations','resume')
    base=Path('review/fit_restart')/attempt
    assert base.is_dir()
    source=base/'sandbox.npz'
    sig=digest(source)
    d=arrays(source)
    train=part(d,d['split']=='train')
    assert len(train['q'])==192
    run=base/('continuous' if mode=='continuous' else 'split')
    stop=3+6*STAGES.index(mode) if mode in STAGES else None
    state=accumulate(train,run,sig,32,stop)
    summary=dict(pid=os.getpid(),stage=str(state['stage']),shard=int(state['cursor']),
                 order=str(state['order']),latest=digest(run/'latest.npz'),previous=digest(run/'previous.npz'))
    if stop is not None:
        assert summary['shard']==3 and summary['stage']==mode
        save(base/(mode+'.json'),summary)
        # Deliberately terminate mid-write, before replacement. The next process
        # verifies both durable files and the interrupted write separately.
        with (run/('.'+mode+'.tmp')).open('xb') as f:
            f.write(npbytes(state)[:128]);f.flush();os.fsync(f.fileno())
        os._exit(73)
    sol=solve(state,train)
    pred,_=score(d,sol)
    tab,winner=choose(d,sol,pred)
    summary.update(selection=tab,index=winner,solution=sha(npbytes(sol)),scores=sha(pred.tobytes()),
        route=sha(np.where(pred>0,d['u'][None,:],0).tobytes()))
    save(base/(mode+'.json'),summary)


def restart_check(d,signature):
    if Path(RESTART).exists():
        old=signed(RESTART)
        assert old['input']==signature
        verify(old['files'])
        return
    key=uuid4().hex
    base=Path('review/fit_restart')/key
    sample=part(d,np.r_[np.where(d['split']=='train')[0][:192],np.where(d['split']=='dev')[0][:96]])
    for s in ('train','dev'):
        group=sample['split']==s
        sample['q'][group]/=math.fsum(sample['q'][group])
    save_npz(base/'sandbox.npz',sample)
    manifest={}
    for mode in ['continuous',*STAGES,'resume']:
        proc=subprocess.run([sys.executable,'-B','src/fit17.py','sandbox',key,mode],stdin=subprocess.DEVNULL)
        assert proc.returncode==(73 if mode in STAGES else 0),(mode,proc.returncode)
        manifest[mode]=r=read(base/(mode+'.json'))
        if mode in STAGES:
            ck=base/'split'
            assert (ck/('.'+mode+'.tmp')).stat().st_size==128
            assert r['latest']==digest(ck/'latest.npz') and r['previous']==digest(ck/'previous.npz')
            assert str(arrays(ck/'latest.npz')['stage'])==mode
            assert int(arrays(ck/'previous.npz')['cursor'])==2
    assert len({m['pid'] for m in manifest.values()})==len(manifest)
    assert {k:v for k,v in manifest['continuous'].items() if k!='pid'}=={
        k:v for k,v in manifest['resume'].items() if k!='pid'}
    for k in [*STAGES,'order','latest','previous']:
        assert digest(base/'continuous'/(k+'.npz'))==digest(base/'split'/(k+'.npz'))
    files=hashes(sorted(x for x in base.rglob('*') if x.is_file()))
    commit(RESTART,dict(input=signature,root=str(base),steps_per_phase=6,interruption_shard=3,
        phases=STAGES,receipt=manifest,files=files,identical=True))
    print('Three numerical passes, each restarted after 3/6 shards. Exact final statistics, solves and CUDA B4 decisions.',flush=True)


def fit():
    d,src,sig=dataset()
    if Path(FIT).exists():
        prev=signed(FIT)
        assert prev['input']==sig
        verify(prev['files'])
        print('Verified completed solve',prev['signature'],flush=True)
        return
    restart_check(d,sig)
    t=part(d,d['split']=='train')
    print('FIT begin, paired train anchors',len(t['q']),'independent roots with terminal disagreement',
        len(set(t['root_key'][t['y']!=0])),flush=True)
    state=accumulate(t,OUT,sig)
    sol=solve(state,t)
    save_npz(SOL,dict(**sol,signature=sig))
    pred,device=score(d,sol)
    rows,winner=choose(d,sol,pred)
    stats=signed(PROOF)['train']
    if stats['nonzero_roots']==0:
        assert not pred.any() and winner==2 and np.all(sol['raw32']==0)
    save_npz(SCORES,dict(branch_key=d['branch_key'],score=pred,signature=sig,decisions=np.where(pred>0,d['u'],0)))
    atomic(CHOICE,csv_bytes(rows))
    files=hashes([RESTART,SCORES,CHOICE,SOL]+[OUT/(k+'.npz') for k in [*STAGES,'order','latest','previous']])
    receipt=commit(FIT,dict(input=sig,source=src,files=files,device=device,train=stats,
        dev=signed(PROOF)['dev'],index=winner,selection=rows,order=str(state['order']),
        all_zero=stats['nonzero_roots']==0,one_sided=(stats['rescues']*stats['new_failures']==0),
        **rows[winner]))
    print('Selected from CUDA deployment decisions',receipt['selection'][winner],flush=True)


def diagnostics(d,raw):
    dev=d['split']=='dev';s=part(d,dev)
    xtra='results/dev_123.npz'
    verify({xtra:signed(PROOF)['files'][xtra]})
    fixed=arrays(xtra)
    assert np.array_equal(s['branch_key'],fixed['branch_key'])
    y=s['y'];other=fixed['y123'];q=s['q'];keys=s['root_key']
    assert np.array_equal(other,fixed['R123']-s['R0']) and np.array_equal(s['u']==1,fixed['reuse123'])
    assert np.array_equal(other[s['u']==1],y[s['u']==1])
    old=s['gate']>0;new=raw[dev]>0
    on=np.ones(len(q),bool)
    def mass(v):return math.fsum(q*v)
    methods={}
    for name,m,response in [('P42',~on,y),('BS2-42',on,other),('Selector',on,y),('R16',old,y),
                            ('R17',new,y),('oracle',y>0,y)]:
        actual=m*response
        r=dict(G=mass(actual),wins=int((actual>0).sum()),losses=int((actual<0).sum()),split_rate=mass(m),
            nonzero_roots=len(set(keys[actual!=0])))
        for k,g in [('accept',m),('reject',~m)]:
            r.update({k+'_n':int(g.sum()),k+'_roots':len(set(keys[g])),k+'_wins':int((g&(response>0)).sum()),
                k+'_losses':int((g&(response<0)).sum()),k+'_nonzero_roots':len(set(keys[g&(response!=0)]))})
        methods[name]=r
    changes=(new.astype(int)-old.astype(int))*y
    out=dict(methods=methods,proposal_minus_123=mass(y-other),ideal_gain=mass(np.maximum(y,0)),
        gate_change=mass(changes),missed_positive=int((~new&(y>0)).sum()),reused_123=int(fixed['reuse123'].sum()),
        note='One intervention on a P42 mother trajectory, followed by P42. Development data used for selection.',
        counterfactual='Accept and reject subset counts refer to the proposal outcome, except BS2-42 which uses fixed 123.')
    for k,v in [('avoided_failures',old&~new&(y<0)),('added_failures',new&~old&(y<0)),
                ('additional_rescues',new&~old&(y>0)),('lost_rescues',old&~new&(y>0)),('missed',~new&(y>0))]:
        out[k]=dict(count=int(v.sum()),roots=len(set(keys[v])),mass=mass(v))
    out['avoided_net']=out['avoided_failures']['mass']-out['added_failures']['mass']
    out['rescued_net']=out['additional_rescues']['mass']-out['lost_rescues']['mass']
    assert abs(out['avoided_net']+out['rescued_net']-out['gate_change'])<=1e-14
    for x,a,b in [('proposal_minus_123','Selector','BS2-42'),('ideal_gain','oracle','P42'),('gate_change','R17','R16')]:
        assert abs(out[x]-methods[a]['G']+methods[b]['G'])<1e-14
    rows=[dict(method=m,**v) for m,v in methods.items()]
    atomic('results/dev_methods.csv',csv_bytes(rows))
    items=[dict(root_key=keys[i],branch_key=s['branch_key'][i],step=int(s['step'][i]),q=float(q[i]),
       proposal=int(s['u'][i]),y=int(y[i]),y123=int(other[i]),gate16=float(s['gate'][i]),gate17=float(raw[dev][i]),
       accept16=bool(old[i]),accept17=bool(new[i]),missed=bool(y[i]>0 and not new[i])) for i in range(len(y))]
    atomic('results/dev_interventions.csv',csv_bytes(items))
    save('results/offline.json',out)
    return out


def export(pkg,sol,i,fit_result,source):
    import torch
    old=weights()
    # The remaining R16 tensors are read only. Fresh linear coefficients replace
    # exactly the two tensors in the final module. There is no epoch counter.
    raw=sol['raw32'][i]
    pkg={k:v for k,v in pkg.items() if k not in ('step','epoch','signature')}
    pkg['gate']=pkg['gate'].copy()
    pkg['gate']['2.weight']=torch.from_numpy(raw[None,:64].copy())
    pkg['gate']['2.bias']=torch.from_numpy(raw[64:].copy())
    protocol=dict(old['protocol'],case='R17')
    pkg.update(protocol=protocol,fit_signature=fit_result['signature'],**{'lambda':LAMBDAS[i]})
    def th(v):return sha(v.cpu().detach().contiguous().numpy().tobytes())
    tensors={k:th(v) for k,v in pkg.items() if torch.is_tensor(v)}
    tensors.update({k+'.'+p:th(v) for k in ('selector','gate') for p,v in pkg[k].items()})
    assert all(tensors[k]==v for k,v in old['array_sha256'].items())
    spec={k:old[k] for k in ('pair','pairs','paths','array_sha256','selector_sha256')}
    spec.update(task='R17',protocol=protocol,predecessor=old['signature'],source=source,tensor_sha256=tensors,
        gate_sha256=hashobj({k:v for k,v in tensors.items() if k.startswith('gate.')}),trainable=['gate.2.weight','gate.2.bias'],
        fit_signature=fit_result['signature'],solver='weighted ridge, FP64, unpenalized bias, folded FP32',
        numerical_stack=fit_result['device'],threshold=0.,G=fit_result['G'],split_rate=fit_result['split_rate'],
        loss=fit_result['loss'],stats=dict(mu=sol['mean'].tolist(),sigma=sol['sigma'].tolist(),scale_floor=SCALE_FLOOR),
        theta=sol['theta'][i].tolist(),raw64=sol['raw64'][i].tolist(),raw32=raw.tolist(),**{'lambda':LAMBDAS[i]})
    pkg['signature']=spec['signature']=hashobj(spec)
    with io.BytesIO() as buf:
        torch.save(pkg,buf)
        data=buf.getvalue()
    spec['router_sha256']=sha(data)
    info=dict(spec,rule=pkg['rule'],sha256=sha(data),router_code=SHA16['../R16/src/model16.py'])
    return pkg,spec,info,data


def freeze():
    d,src,sig=dataset()
    f=signed(FIT)
    assert f['input']==sig and f['source']==src
    verify(f['files'])
    if Path(DPL).exists():
        plan=read(DPL)
        verify(plan['source'])
        assert plan['signature']==hashobj({k:v for k,v in plan.items() if k not in ('signature','router_sha256')})
        assert plan['fit_signature']==f['signature'] and plan['router_sha256']==digest(ROUTER)==read(INFO)['sha256']
        assert all(read(INFO)[k]==v for k,v in plan.items())
        print('Deployment already signed',plan['signature'],flush=True)
        return
    import torch,model16
    sol=arrays(SOL);pred=arrays(SCORES)
    assert np.array_equal(d['branch_key'],pred['branch_key'])
    assert str(sol['signature'])==str(pred['signature'])==sig
    rows,i=choose(d,sol,pred['score'])
    assert rows==f['selection'] and f['index']==i
    dev=diagnostics(d,pred['score'][i])
    assert f['G']==dev['methods']['R17']['G']
    source={**src,**f['files'],**hashes([FIT,'results/offline.json','results/dev_methods.csv',
        'results/dev_interventions.csv','src/eval17.py','src/evalproto.py','src/check17.py','src/latency17.py'])}
    old=model16.load_router(BASE/'weights/router.pt','cpu')
    base=torch.load(BASE/'weights/router.pt',map_location='cpu',weights_only=True)
    pkg,plan,info,data=export(base,sol,i,f,source)
    def check(path):
        p=torch.load(path,map_location='cpu',weights_only=True)
        assert p['signature']==plan['signature']
        model=model16.Router(p)
        for k,v in model.state_dict().items():
            if k in ('gate.2.weight','gate.2.bias'):continue
            assert v.numpy().tobytes()==old.state_dict()[k].numpy().tobytes(),k
        new=model.gate[2]
        assert torch.equal(new.weight,pkg['gate']['2.weight']) and torch.equal(new.bias,pkg['gate']['2.bias'])
    atomic(ROUTER,data,check=check)
    save(INFO,info)
    new=model16.load_router(ROUTER,'cpu')
    assert all(not v.requires_grad for v in new.parameters())
    save(DPL,plan)
    print('Frozen R17',plan['signature'],'router',plan['router_sha256'],'lambda',plan['lambda'],flush=True)
