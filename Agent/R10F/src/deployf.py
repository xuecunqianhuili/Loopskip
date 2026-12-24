"""R10F. Derive only C5/F5, reconstruct old endpoints in memory, compare independent clean loads."""
import fcntl, subprocess, time
from common import *
from devices import env_for, now, occupancy, require, MAP
R09=OUT.parent/'R09'
R10=OUT.parent/'R10'
INPUT=C/'four_suites.pt'
SCRIPT=Path(__file__).resolve()
TAG=('F3','C3','C5','F5')
STEPS_={k:int(k[-1])*2170 for k in TAG}
DEPLOYED={'C3':'97b565b38afac3a67136cd635339ec099e2e3945b3ed4ecd577d933e28d0875d',
          'F3':'bc31ac59251dd0bc68474094662a3c37afb6046ed538c2ba645f38ed34db6e90'}
FROZEN={'C3':'7bcbfa68f1a9b2eeb0b3e7f38ea7073ad1f2605fadc421119fd3add89a405a3e',
        'F3':'79ced846c0493c96a763407b90176ad354a9ea7226bb13a41fc7a78099df5e69',
        'C5':'3ff206a98e001a46a1191baf1268a028a4ffe6e1d3ff70967404013842b1f8be'}

def paths(tag):
    assert tag in TAG
    if tag in DEPLOYED:
        return R09/f'checkpoints/{tag[0]}/step_06510.pt',R09/f'weights/{tag[0]}_ep3_merged.pt'
    return (R10 if tag=='C5' else OUT)/'checkpoints/step_10850.pt',STORE/f'{tag}_ep5_merged.pt'

def receipt(tag):
    return C/f'merge_{tag}.json'

def frozen_entry(src,path):
    key=str(path.relative_to(src))
    stamps=[row.split()[0] for row in (src/'weights.sha256').read_text().splitlines() if row.split()[-1]==key]
    assert len(stamps)==1
    h=stamps[0]
    assert h==read(src/'checks/engineering.json')['sha256'][key]==read(path.with_suffix('.json'))['sha256']
    assert read(src/'checks/final_validation.json')['status']=='PASS'
    return h

def source_state(tag):
    from state09 import verified,hashstate
    import torch
    p,_=paths(tag)
    r=verified(p)
    archived=p.with_name(f'ep{tag[-1]}_ema.pt')
    e=verified(archived)
    assert r['step']==e['step']==r['data_cursor']==STEPS_[tag] and r['epoch']==int(tag[-1])
    assert r['contract']==e['contract'] and r['contract']['arm']==tag[0]
    assert r['lora'].keys()==r['ema'].keys()==e['ema'].keys()=={f'blocks.{i}.self_attn.{q}.{a}' for i in range(3,9) for q in 'qkvo' for a in 'AB'}
    for k,x in r['lora'].items():
        y=r['ema'][k]
        assert x.dtype==y.dtype==e['ema'][k].dtype==torch.float32 and x.shape==y.shape and x.data_ptr()!=y.data_ptr()
        assert torch.isfinite(x).all() and torch.isfinite(y).all() and not torch.equal(x,y)
        assert torch.equal(y.view(torch.int32),e['ema'][k].view(torch.int32)),k
    assert hashstate(r['ema'])==hashstate(e['ema'])
    if tag in FROZEN:
        src=R10 if tag=='C5' else R09
        assert frozen_entry(src,p)==FROZEN[tag]
        frozen_entry(src,archived)
    if tag in DEPLOYED:
        cfg=read(R09/'plans/manifest.json')
        assert r['contract']['config']==cfg and cfg['base_sha256']==BASE_SHA
        assert r['contract']['base']==str(BASE)
        assert hashstate(r['ema'])==read(R09/f'checks/train_{tag[0]}.json')['ema_sha256']
        assert len(r['head'])==6 and len(r['optimizers'])==2
    elif tag=='C5':
        c=r['contract'];cfg=read(R10/'plans/manifest.json')
        assert c['base_sha256']==BASE_SHA and c['type']=='formal' and c['world']==8
        assert c['source_sha256']==FROZEN['C3']==frozen_entry(R09,paths('C3')[0])
        assert c['config_sha256']==digest(R10/'plans/manifest.json') and c['code']==cfg['code']
        assert c['stream']==digest(R10/'plans/stream.pt') and c['next_lr']==cfg['next_lr']
        assert cfg['origin']==str(paths('C3')[0]) and 'head' not in r and r['next_sample']==10851
        assert len(r['optimizers'])==1 and len(r['optimizers'][0]['state'])==48
        assert all(int(z['step'])==10850 for z in r['optimizers'][0]['state'].values())
    else:
        assert r['contract']['base_sha256']==BASE_SHA and len(r['head'])==6 and len(r['optimizers'])==2
    return r

def export(tag):
    from policy09 import payload, TARGETS
    from state09 import publish,hashstate
    import torch
    ck,model=paths(tag)
    assert digest(BASE)==BASE_SHA and digest(STATS)==OFFICIAL_STATS_SHA
    state=source_state(tag)
    online_sha=hashstate(state['lora'])
    ema=state['ema']
    step=STEPS_[tag]
    assert len(TARGETS)==24 and len(set(TARGETS))==24
    src=payload()
    # R09 export order on CPU. F3/C3 are reconstructed in memory, never installed as another policy.
    for k in TARGETS:
        t=k+'.weight'
        w=src['student_action'][t]
        a,b=ema[k+'.A'],ema[k+'.B']
        assert a.shape==(32,w.shape[1]) and b.shape==(w.shape[0],32)
        folded=w+b@a
        src['student_action'][t]=src['mot']['mixtures.action.'+t]=folded
    src.update(step=step,training_state=dict(ema=True,update=step))
    if tag not in DEPLOYED and not model.with_suffix('.json').exists():
        publish(model,src)
    header=read(model.with_suffix('.json'))
    assert str(model)==header['path'] and model.stat().st_size==header['bytes']
    sha=digest(model)
    assert sha==header['sha256'] and header['step']==step
    if tag in DEPLOYED:
        evidence=read(R09/f'checks/merge_{tag[0]}.json')
        assert sha==evidence['sha256']==DEPLOYED[tag]==frozen_entry(R09,model) and evidence['status']=='PASS'
    dst=payload(model)
    base=payload()
    assert base.keys()==dst.keys()==src.keys()
    aliases={}
    maps={}
    matrices={}
    unchanged=0
    for group,value in src.items():
        if group not in ('mot','proprio_encoder','student_action','step_condition'):
            assert value==dst[group],group
            if group not in ('step','training_state'): assert value==base[group]
            continue
        assert value.keys()==dst[group].keys()==base[group].keys()
        maps[group]={}
        for name,t in value.items():
            w=base[group][name]
            x=dst[group][name]
            assert t.dtype==x.dtype==w.dtype==torch.float32 and t.shape==x.shape==w.shape
            assert torch.equal(t.view(torch.int32),x.view(torch.int32)),(group,name)
            maps[group][name]=dict(shape=list(x.shape),sha256=hashstate(x))
            key=name.removeprefix('mixtures.action.')
            if group=='student_action':
                alias='mixtures.action.'+name
                assert dst['mot'][alias].data_ptr()==x.data_ptr()
                aliases[name]=alias
            if key not in {z+'.weight' for z in TARGETS}:
                assert torch.equal(w.view(torch.int32),x.view(torch.int32))
                unchanged+=1
                continue
            z=key[:-7]
            a,b=ema[z+'.A'],ema[z+'.B']
            ref=w+torch.mm(b,a)
            assert torch.equal(ref.view(torch.int32),x.view(torch.int32)) and not torch.equal(x,w)
            if group=='student_action':
                residual=(x.double()-w.double()-torch.einsum('ir,rj->ij',b.double(),a.double())).abs().max().item()
                assert residual<1e-6
                ua,ub=state['lora'][z+'.A'],state['lora'][z+'.B']
                online=w+torch.mm(ub,ua)
                assert not torch.equal(online,x)
                matrices[key]=dict(shape=list(x.shape),sha256=hashstate(x),delta_norm=(x-w).norm().item(),
                    online_distance=(x-online).norm().item(),max_fp64_error=residual,
                    slots=[3+(int(z.split('.')[1])-3)+6*i for i in range(4)])
    assert len(aliases)==338 and len(matrices)==24 and online_sha==hashstate(state['lora'])
    assert digest(INPUT)==read(R09/'checks/four_suites.json')['sha256']==read(R09/'plans/manifest.json')['locked']['checks/four_suites.pt']
    save(C/f'deploy_{tag}_matrices.json',dict(status='PASS',tag=tag,step=step,base=BASE_SHA,
        sha256=sha,checkpoint_sha256=read(ck.with_suffix('.json'))['sha256'],checkpoint=str(ck),path=str(model),
        stats_sha256=OFFICIAL_STATS_SHA,online_sha256=online_sha,ema_sha256=hashstate(ema),online_distinct=True,
        independent_ema=str(ck.with_name(f'ep{tag[-1]}_ema.pt')),independent_ema_sha256=digest(ck.with_name(f'ep{tag[-1]}_ema.pt')),ema_tensors_compared=48,
        source_arm=tag[0],unchanged=unchanged,matrices=matrices,aliases=aliases,layers=maps,source=digest(SCRIPT),input_sha256=digest(INPUT)))
    print(now(),'readback PASS',tag,sha,'matrices',len(matrices),'unchanged',unchanged,flush=True)

def deny(event,args):
    if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
        p=Path(os.fsdecode(args[0])).absolute()
        if p.is_relative_to(OUT/'cache') or p.is_relative_to(R09/'cache') or p.is_relative_to(R10/'cache') or p.is_relative_to(DATA/'observations') or p.name=='windows.npz':
            raise PermissionError('No training features or labels in deployment')

def trace(policy):
    import torch,numpy as np
    from adapter.eval_libero import to_libero_actions
    assert digest(INPUT)==read(R09/'checks/four_suites.json')['sha256']
    obs=torch.load(INPUT,weights_only=True)
    assert obs['images'].shape==(4,3,224,448) and obs['states'].shape==(4,8)
    original=policy.net.velocity
    out={}
    for active in (4,3,1):
        batch={k:v.clone() if torch.is_tensor(v) else list(v) for k,v in obs.items()}
        for i in range(active,4):
            batch['images'][i]=policy.pad_image
            batch['states'][i]=torch.as_tensor(policy.pad_state)
            batch['prompts'][i]=policy.pad_prompt
        args=policy.inputs(batch['images'],batch['states'],batch['prompts'])
        steps=[]
        def call(z,tau,*a,**kw):
            assert kw['loops']==4 and kw['d']==.2
            v=original(z,tau,*a,**kw)
            steps.append((z,v,kw['native_timestep']))
            return v
        policy.net.velocity=call
        try:p=policy.plan(args)
        finally:policy.net.velocity=original
        assert len(steps)==5 and p.shape==(4,8,7)
        times,dt=policy.net.parent.infer_action_scheduler.build_inference_schedule(5,p.device,p.dtype,shift_override=1.)
        assert times.tolist()==[1000.,800.,600.,400.,200.]
        for i,(z,v,t) in enumerate(steps):
            assert t.eq(times[i]).all()
            u=z+v*dt[i]
            if i<4:assert torch.equal(u,steps[i+1][0])
            else:assert torch.equal(policy.action.backward(u),p)
            out[f'{active}/v{i}']=v.float().cpu()
            out[f'{active}/z{i}']=u.float().cpu()
        assert torch.isfinite(p).all()
        out[f'{active}/physical']=p.cpu()
        out[f'{active}/command']=torch.from_numpy(np.stack([to_libero_actions(row) for row in p.cpu().numpy()]))
    return out

def hashes(out):
    return {k:hashlib.sha256(v.numpy().tobytes()).hexdigest() for k,v in out.items()}

def gpu(tag,mode,result):
    import torch
    from state09 import hashstate
    sys.addaudithook(deny)
    idx=int(os.environ['R08_GPU'])
    require(idx)
    assert 'CUBLAS_WORKSPACE_CONFIG' not in os.environ and torch.cuda.device_count()==1
    assert Path(sys.executable).resolve()==Path(os.environ['EASY']).resolve()
    _,model=paths(tag)
    meta=read(C/f'deploy_{tag}_matrices.json')
    assert meta['source']==digest(SCRIPT)
    data=dict(tag=tag,mode=mode,pid=os.getpid(),gpu=idx,uuid=MAP[idx]['visible'],torch=str(torch.__version__),
        amp='BF16',dtype='FP32',batch=4,active=[4,3,1],suite_ids=read(R09/'checks/four_suites.json')['ids'],
        horizon=8,E=8,K=4,N=5,d=.2,noise_seed=42,sha256=meta['sha256'],started=now())
    if mode=='canonical':
        from inference import Resident
        from policy09 import inject,assign,factors,adapters,TARGETS
        state=source_state(tag)
        p=Resident('R10F',BASE,8,8,5)
        action=p.net.student_action
        inject(action);action.cuda().eval()
        assign(factors(action),state['lora'])
        assert hashstate(factors(action))==meta['online_sha256']
        assign(factors(action),state['ema'])
        assert hashstate(factors(action))==meta['ema_sha256']!=meta['online_sha256']
        with torch.inference_mode():
            raw=trace(p)
        assert {m.count for m in adapters(action).values()}=={60}
        with torch.no_grad():
            for k in TARGETS:
                prefix,field=k.rsplit('.',1)
                base=action.get_submodule(k).base
                merged=base.weight.cpu()+torch.mm(state['ema'][k+'.B'],state['ema'][k+'.A'])
                assert hashstate(merged)==meta['matrices'][k+'.weight']['sha256']
                base.weight.copy_(merged)
                setattr(action.get_submodule(prefix),field,base)
        with torch.inference_mode():ref=trace(p)
        errors={k:dict(max_abs=(raw[k]-v).abs().max().item(),mse=(raw[k]-v).square().mean().item()) for k,v in ref.items()}
        flips={k:int((raw[k][...,6]!=v[...,6]).sum()) for k,v in ref.items() if k.endswith('command')}
        assert hashstate(state['lora'])==meta['online_sha256']
        data.update(hashes=hashes(ref),unmerged_error=errors,unmerged_grip_flips=flips,online_restored_before_ema_check=True)
    else:
        assert mode=='clean' and digest(model)==meta['sha256']
        from native08 import Resident
        p=Resident('R10F',model,8,8,5)
        assert not any('lora' in k.lower() or 'aux' in k or 'future_head' in k for k in p.net.state_dict())
        for group,mod in [('student_action',p.net.student_action),('step_condition',p.net.step_condition),
                          ('proprio_encoder',p.net.parent.proprio_encoder),('mot',p.net.parent.mot)]:
            expected=meta['layers'][group]
            actual=mod.state_dict()
            assert expected.keys()==actual.keys(),group
            for name,t in actual.items():
                assert hashstate(t)==expected[name]['sha256'],(group,name)
        with torch.inference_mode():ref=trace(p)
        data.update(hashes=hashes(ref),native_state_verified=True)
    assert len(data['hashes'])==36
    data.update(status='PASS',finished=now(),peak_GiB=torch.cuda.max_memory_allocated()/2**30,reserved_GiB=torch.cuda.max_memory_reserved()/2**30)
    save(result,data)
    print(now(),tag,mode,'PASS',data['reserved_GiB'],flush=True)

def launch(tag):
    ck,model=paths(tag)
    with (OUT/'runtime/deployf.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        export(tag)
        audit=read(C/f'deploy_{tag}_matrices.json')
        dest=receipt(tag)
        if dest.exists():
            d=read(dest)
            assert d['status']=='PASS' and d['sha256']==audit['sha256'] and d['source']==digest(SCRIPT) and d['checkpoint_sha256']==audit['checkpoint_sha256']
            print('already verified',dest)
            return
        deadline=12288
        while True:
            before=max([occupancy(i) for i in (1,4)],key=lambda r:r.get('available_mib',0))
            if before.get('available_mib',0)<deadline:
                before=max([occupancy(i) for i in range(8)],key=lambda r:r.get('available_mib',0))
            if before.get('available_mib',0)>=deadline:break
            print(now(),'waiting for deployment memory',before,flush=True)
            time.sleep(70)
            deadline=12288
        env=env_for([before['id']]);env.pop('CUBLAS_WORKSPACE_CONFIG',None)
        start=time.time_ns()
        results=[]
        for mode in ('canonical','clean'):
            stage=C/f'deploy_{tag}_{mode}_{start}.json'
            logfile=LOG/f'deploy_{tag}_{mode}_{start}.log'
            cmd=[os.environ['EASY'],str(SCRIPT),'child',tag,mode,str(stage)]
            with logfile.open('xb') as f:
                p=subprocess.Popen(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(lock.fileno(),))
                with (LOG/'deployf.jsonl').open('a') as j:
                    print(json.dumps(dict(utc=now(),before=before,command=cmd,pid=p.pid,pgid=p.pid,ports=[],log=str(logfile),source=digest(SCRIPT))),file=j,flush=True)
                print(now(),p.pid,cmd,logfile,flush=True)
                rc=p.wait()
                if rc:
                    print(logfile.read_text(errors='replace')[-4000:],flush=True)
                    raise SystemExit(rc)
            results.append(read(stage))
        a,b=results
        assert a['pid']!=b['pid'] and a['uuid']==b['uuid']
        assert a['hashes']==b['hashes']
        if tag in DEPLOYED:
            history=read(R09/f'checks/merge_{tag[0]}.json')
            assert b['hashes']==history['hashes']
        ck_hash=digest(ck)
        assert ck_hash==audit['checkpoint_sha256']
        output=dict(a,clean_pid=b['pid'],clean_finished=b['finished'],source=digest(SCRIPT),clean_native_state_verified=b['native_state_verified'],
                    weights=str(model),checkpoint_sha256=ck_hash,step=audit['step'],base_sha256=BASE_SHA,ema_sha256=audit['ema_sha256'],
                    online_sha256=audit['online_sha256'],online_distinct=audit['online_distinct'],same_device=True,bitwise=True,
                    matrix_audit=digest(C/f'deploy_{tag}_matrices.json'),same_R09_hashes=(True if tag in DEPLOYED else None),denied_labels=True,
                    aliases=len(audit['aliases']),changed=len(audit['matrices']),unchanged=audit['unchanged'])
        save(dest,output)
        print(now(),dest,'PASS',output['sha256'],flush=True)

if __name__=='__main__':
    assert Path.cwd()==OUT
    if sys.argv[1]!='child':
        with (LOG/'deployf_commands.jsonl').open('a') as j:
            print(json.dumps(dict(utc=now(),command=[sys.executable,*sys.argv],pid=os.getpid(),pgid=os.getpgrp(),cwd=str(OUT),source=digest(SCRIPT))),file=j,flush=True)
    if sys.argv[1]=='child':gpu(sys.argv[2],sys.argv[3],Path(sys.argv[4]))
    elif sys.argv[1] in TAG:launch(sys.argv[1])
    elif sys.argv[1]=='check':export(sys.argv[2])
    else:raise ValueError('select F3, C3, C5, F5 or check TAG')
