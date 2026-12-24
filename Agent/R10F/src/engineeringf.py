"""R10F post-hoc checks. Read committed training artefacts without importing the trainer.
--live never publishes formal tables. All time and GPU charges come from actual launch logs.
"""
import argparse,csv,datetime,hashlib,io,math
import numpy as np
import torch
from common import (OUT,BASE,BASE_SHA,C,LOG,RAW,DATA,STATS,STORE,OFFICIAL_STATS_SHA,COMMIT,SIZE,
                    PER_EPOCH,SUITES,canonical,digest,os,Path,read,json)
from state09 import verified,hashstate,syncdir
P=OUT/'plans'
M=P/'manifest.json'
K=OUT/'checkpoints'
REV=OUT/'review'
RES=OUT/'results'
R9=OUT.parent/'R09'
R10=OUT.parent/'R10'
F3=R9/'checkpoints/F/step_06510.pt'
START,END=6510,10850
SPAN=END-START
TARGETS=[f'blocks.{i}.self_attn.{q}' for i in range(3,9) for q in 'qkvo']
KEYS=[f'{k}.{u}' for k in TARGETS for u in 'AB']
EXPECTED_F3='79ced846c0493c96a763407b90176ad354a9ea7226bb13a41fc7a78099df5e69'
EXPECTED_C5='3ff206a98e001a46a1191baf1268a028a4ffe6e1d3ff70967404013842b1f8be'
RATES=[5e-6,.1*3e-4]
LAM=read(R9/'checks/calibration.json')['lambda']
def write(path,data):
    tmp=path.with_suffix(f'.{os.getpid()}.tmp')
    with tmp.open('xb') as f:
        f.write(data.encode() if isinstance(data,str) else data)
        f.flush();os.fsync(f.fileno())
    os.replace(tmp,path);syncdir(path.parent)
def csv_write(path,rows):
    s=io.StringIO()
    w=csv.DictWriter(s,fieldnames=list(rows[0]))
    w.writeheader()
    for row in rows:w.writerow({k:('NA' if v is None else v) for k,v in row.items()})
    write(path,s.getvalue())
def rows_of(path,live=False):
    text=path.read_text()
    if live and not text.endswith('\n'):text=text[:text.rfind('\n')+1]
    return list(csv.DictReader(io.StringIO(text)))
def lines(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
def check(name):
    x=read(C/f'{name}.json')
    assert x['status']=='PASS',name
    return x
def cost_history():
    h=read(R9/'checks/engineering.json')
    costs={}
    for arm in ('C','F'):
        runs=[x for x in lines(R9/'logs/execution.jsonl') if x['label']=='TRAIN_'+arm]
        assert len(runs)==1 and runs[0]['rc']==0
        run=runs[0]
        assert '--nproc_per_node=8' in run['program'] and len(run['env']['CUDA_VISIBLE_DEVICES'].split(','))==8
        data=rows_of(R9/f'logs/train_{arm}.csv')
        assert [int(r['step']) for r in data]==list(range(1,START+1))
        seconds=run['elapsed']
        assert math.isclose(h['gpu_hours'][arm],seconds*8/3600,rel_tol=1e-12)
        costs[arm+'3']=dict(wall_s=seconds,gpu_hours=seconds*8/3600,
            update_s=math.fsum(float(r['sec']) for r in data),steps=START,started=run['started'],ended=run['ended'])
    runs=[x for x in lines(R10/'logs/execution.jsonl') if x['label']=='TRAIN']
    assert len(runs)==1 and runs[0]['rc']==0 and '--nproc_per_node=8' in runs[0]['program']
    run=runs[0]
    logfile=Path(run['output'])
    assert logfile.parent==R10/'logs'
    marks=[s.split()[0] for s in logfile.read_text().splitlines() if s.endswith(' probe complete 5')]
    assert len(marks)==1
    seconds=(datetime.datetime.fromisoformat(marks[0])-datetime.datetime.fromisoformat(run['started'])).total_seconds()
    data=rows_of(R10/'logs/train.csv')[:SPAN]
    assert [int(r['step']) for r in data]==list(range(START+1,END+1))
    updates=math.fsum(float(r['sec']) for r in data)
    assert updates<seconds<run['elapsed']
    costs['C5_extension']=dict(wall_s=seconds,gpu_hours=seconds*8/3600,update_s=updates,steps=SPAN,
        started=run['started'],ended=marks[0],source=str(logfile),source_sha256=digest(logfile),
        boundary='R10 torchrun start through probe complete 5, excluding epoch 6')
    return costs

def state_integrity(x,t,g):
    assert x['step']==x['data_cursor']==t and x['epoch']==(t-1)//PER_EPOCH+1
    assert x['contract']['arm']=='F' and len(x['optimizers'])==2 and len(x['rng_states'])==8
    assert all(set(y)=={'cpu','cuda','python','numpy'} and y['cuda'].numel() and y['cpu'].numel() for y in x['rng_states'])
    assert list(x['lora'])==list(x['ema'])==KEYS
    h=x['head']
    assert list(h)==[f'{k}.{u}' for k in (0,1,3) for u in ('weight','bias')]
    assert [tuple(t.shape) for t in h.values()]==[(512,),(512,),(512,512),(512,),(512,512),(512,)]
    for m in g['modules']:
        name=m['name'];height,width=m['shape']
        for key,shape in [(name+'.A',(32,width)),(name+'.B',(height,32))]:
            a,b=x['lora'][key],x['ema'][key]
            assert a.shape==b.shape==shape and a.data_ptr()!=b.data_ptr() and not torch.equal(a,b)
    for k in ('lora','head','ema'):
        assert all(v.dtype==torch.float32 and torch.isfinite(v).all() for v in x[k].values())
    for i,op in enumerate(x['optimizers']):
        grouped=op['param_groups']
        assert canonical(grouped)==canonical(g['groups'][i])
        ps=list(x['lora'].values()) if i==0 else sorted(h.values(),key=lambda a:-a.ndim)
        assert [p for group in grouped for p in group['params']]==list(range(len(ps)))
        assert set(op['state'])==set(range(len(ps)))
        for j,group in enumerate(grouped):
            assert group['lr']==RATES[i] and group['fused'] and group['eps']==1e-8 and group['betas']==(.9,.999)
            assert group['weight_decay']==(.01 if j==0 else 0)
            assert all(ps[q].ndim==(2 if j==0 else 1) for q in group['params'])
        for j,v in op['state'].items():
            assert v['step'].item()==t and set(v)=={'step','exp_avg','exp_avg_sq'}
            for k in ['exp_avg','exp_avg_sq']:
                a=v[k]
                assert a.dtype==torch.float32 and a.shape==ps[j].shape and torch.isfinite(a).all()
            assert v['exp_avg_sq'].min()>=0 and v['exp_avg_sq'].max()>0
    if t>START:
        assert x['added']==t-START and x['next_sample']==t+1
        assert x['schedulers']==[dict(step=t,lr=lr,next_lr=lr,start=START+1,end=END,policy='fixed_6510_actual') for lr in RATES]
    return {k:hashstate(x[k]) for k in ['lora','head','ema','optimizers','schedulers','rng_states']}

def initial_state():
    g=check('G0_assets');x=verified(F3);cfg=read(P/'identity.json')
    assert g['F3']==cfg['F3']==EXPECTED_F3==digest(F3) and cfg['C5']==EXPECTED_C5
    assert g['environment']==digest(C/'environment.json')
    env=read(C/'environment.json')
    assert env['git']['harness']['head']==COMMIT
    for owner,hashes in env['history'].items():
        assert owner in ('R09','R10')
        for key,h in hashes.items():assert digest(OUT.parent/owner/key)==h,(owner,key)
    for fn in ('data08','state09','policy09','gates09','model08','sampling09','future09'):
        rel=f'src/{fn}.py'
        assert digest(OUT/rel)==env['history']['R09'][rel]
    for row in (P/'locked.sha256').read_text().splitlines():
        h,key=row.split()
        assert key.startswith('plans/') and h==digest(OUT/key),key
    assert digest(BASE)==g['base']==BASE_SHA and digest(STATS)==g['stats']==OFFICIAL_STATS_SHA
    c=x['contract']
    assert c['base']==str(BASE) and c['config']==read(R9/'plans/manifest.json')
    assert c['precision']==dict(amp='BF16',scaler=None,params='FP32',ema='FP32',optimizer='FP32')
    assert c['load_map']==g['load_map']==['mot','proprio_encoder','step_condition','student_action']
    assert g['devices']==env['devices']=={str(i):v for i,v in enumerate(c['config']['train_topology'])}
    assert len(g['devices'])==len({v['visible'] for v in g['devices'].values()})==8
    assert c['calibration_sha256']==digest(R9/'checks/calibration.json')==digest(C/'calibration.json')
    assert c['lam']==g['lam']==LAM==read(R9/'checks/train_F.json')['lambda_value'] and math.isfinite(LAM) and 0<LAM<1
    assert g['alias_count']==338 and g['params']==[1572864,526336] and g['frozen_n']==584936647 and g['head_buffers']==0
    assert g['frozen']==read(R9/'checks/train_F.json')['frozen_sha256']
    assert g['trainable']==['policy.mot.mixtures.action.'+k for k in KEYS]+['head.'+k for k in x['head']]
    mods=g['modules'];assert [d['name'] for d in mods]==TARGETS and len({d['id'] for d in mods})==24
    for d in mods:
        assert d['slots']==[int(d['name'].split('.')[1])+6*i for i in range(4)]
        assert d['shape']==([512,1536] if d['name'].endswith('.o') else [1536,512])
    ids=g['param_ids']
    assert ids[0]==[d[k] for d in mods for k in ('A','B')] and len(ids[1])==6 and len(set(ids[0]+ids[1]))==54
    assert state_integrity(x,START,g)==g['hashes']
    assert g['rank_rng']==[hashstate(v) for v in x['rng_states']]
    prev=rows_of(R9/'logs/train_F.csv')[-1]
    assert int(prev['step'])==START
    assert [float(prev['lr_'+s]) for s in ('lora','head')]==g['last_applied']==g['first_6511']==g['next_lr']==RATES
    assert g['schedulers']==x['schedulers'] and g['original_preset_next'] is None
    assert all(u['step']==u['total']==START and u['warm']==200 and u['lr']==RATES[i] for i,u in enumerate(x['schedulers']))
    return g,x

def labels(g):
    cache=check('future_cpu');probe=check('future_reencode');audit=check('sample_audit')
    assert digest(C/'future_cpu.json')==digest(R9/'checks/future_cpu.json')
    assert cache['signature']==probe['signature']==audit['cache']
    for k,h in cache['signed']['output'].items():assert digest(R9/'cache'/k)==h
    assert cache['signed']['stats']==OFFICIAL_STATS_SHA and not cache['augmentation']
    assert probe['reencoded']==64 and [v['suite'] for v in probe['results']]==list(SUITES)
    assert all(v['latent_exact'] and v['pooled_exact'] and v['repeat_exact'] and v['max_abs_error']==0 and len(v['ids'])==16 for v in probe['results'])
    spec=read(C/'inputs.json')
    assert spec['windows_sha256']==digest(DATA/'windows.npz')
    for suite in SUITES:assert digest(RAW/f'{suite}_no_noops_lerobot/meta/info.json')==spec['meta'][suite]['sha256']
    with np.load(DATA/'windows.npz') as w:
        assert w['states'].shape==(SIZE,8) and w['actions'].shape==(SIZE,7)
        lengths=w['episode_lengths'];tasks=w['prompt_id'];times=w['timestamps']
        assert len(lengths)==1712 and lengths.sum()==SIZE
        starts=w['episode_starts']
        assert np.array_equal(starts,np.r_[0,lengths.cumsum()[:-1]])
    with np.load(R9/'cache/mapping.npz') as f:
        ids=np.arange(SIZE);idx=f['target'];epi=f['global_episode'];frame=f['frame']
        assert len(np.unique(epi))==1712 and len(np.unique(f['prompt_id']))==40
        assert np.array_equal(np.flatnonzero(frame==0),np.r_[0,np.flatnonzero(np.diff(epi))+1])
        assert np.array_equal(epi,np.repeat(np.arange(1712),lengths)) and np.array_equal(f['prompt_id'],tasks)
        assert np.array_equal(ids-starts[epi],frame)
        assert np.array_equal(f['suite'],np.repeat(np.arange(4),[spec['meta'][s]['frames'] for s in SUITES]))
        assert np.array_equal(f['episode_index'][starts],np.concatenate([np.arange(spec['meta'][s]['episodes']) for s in SUITES]))
        assert np.allclose(np.diff(times)[np.diff(epi)==0],.05,rtol=0,atol=2e-6)
        valid=np.r_[epi[:-8]==epi[8:],np.zeros(8,dtype=bool)]
        assert np.array_equal(idx,np.where(valid,ids+8,-1))
        assert np.all(frame[idx[valid]]==frame[valid]+8)
        for key in ('episode_index','suite','prompt_id'):assert np.array_equal(f[key][idx[valid]],f[key][valid])
        assert np.allclose(times[idx[valid]]-times[valid],.4,rtol=0,atol=2e-6)
        probe_ids=np.asarray(check('windows')['indices'])
        assert valid[probe_ids].all() and len(np.unique(epi[probe_ids]))==80
        assert np.array_equal(np.bincount(tasks[probe_ids]),np.full(40,2))
        scale=f['scale'].copy()
    assert int(valid.sum())==cache['valid']==264017 and cache['action_padding']==11984 and cache['missing_t8_no_padding']==1712
    assert cache['tests']==g['boundaries'] and all(cache['tests'][k] for k in ['empty_rank','all_placeholder'])
    assert scale.tolist()==cache['scale']==g['scale']==audit['scale']
    z=np.load(R9/'cache/pooled.npy',mmap_mode='r')
    assert z.shape==(SIZE,2,16,4,4) and z.dtype==np.float32
    total=np.zeros(16,np.float64)
    for b in np.array_split(ids[valid],260):
        diff=z[b+8].astype(np.float64)-z[b]
        total+=(diff*diff).sum(axis=(0,1,3,4))
    reference=np.maximum(np.sqrt(total/(valid.sum()*32)),1e-4)
    rel=float(abs(reference/scale-1).max())
    assert rel<5e-6,rel
    return torch.from_numpy(valid),dict(valid=int(valid.sum()),invalid=int((~valid).sum()),reencoded=64,scale_fp64_relative_max=rel,cache=cache['signature'])

def plans(valid,deep):
    info=read(P/'stream.json');aux=read(P/'auxiliary.json');audit=check('sample_audit')
    assert digest(P/'stream.pt')==digest(R10/'plans/stream.pt')==audit['main_plan']==info['stream']
    assert digest(P/'stream.json')==digest(R10/'plans/stream.json') and audit['auxiliary']==digest(P/'auxiliary.json')
    assert audit['main_r10']==digest(R10/'logs/train.csv')
    plan=torch.load(P/'stream.pt',weights_only=True,map_location='cpu')
    ids=plan['ids'][:SPAN];choice=plan['choice'][:SPAN]
    assert ids.shape==(SPAN,8,16) and choice.shape==(SPAN,8,4)
    draws=torch.randint(4,(END,8,4),generator=torch.Generator().manual_seed(42))
    assert torch.equal(choice,draws[START:])
    mask=ids.ge(0)
    eligible=mask & valid[ids.clamp_min(0)]
    counts=torch.stack([mask.sum((1,2)),eligible.sum((1,2))],dim=1)
    assert counts.tolist()==aux['counts'] and counts.sum(0).tolist()==[555426,528034]
    for i in (0,1):
        sl=slice(i*PER_EPOCH,(i+1)*PER_EPOCH)
        a=ids[sl].flatten()
        assert torch.equal(a[:-47].sort().values,torch.arange(SIZE)) and a[-47:].eq(-1).all()
        assert counts[sl].sum(0).tolist()==[SIZE,264017]
        assert counts[sl][-1,0]==81 and counts[sl][:-1,0].eq(128).all()
    fm=mask[:,:,4:].sum((1,2)).tolist()
    sc=mask[:,:,:4].sum((1,2)).tolist()
    cdata=rows_of(R10/'logs/train.csv')[:SPAN]
    main=[r['sample_sha256'] for r in cdata]
    assert main==info['step_sha256'][:SPAN]==list(map(canonical,info['lanes'][:SPAN]))
    assert canonical(main)==check('C5_lineage')['sequence_sha256']
    assert aux['aux_steps']==list(map(canonical,aux['aux_lanes'])) and len(aux['aux_steps'])==SPAN
    # Recreate the actual noise streams from raw indices using CPU RNGs, independent of data08 and streamf.
    generator=torch.Generator(device='cpu')
    for i in (range(SPAN) if deep else (0,1,2169,2170,4339)):
        epoch=(START+i)//2170
        for rank in range(8):
            lane=ids[i,rank]
            noise=[];u=[]
            for q in lane.tolist():
                generator.manual_seed(42+1000003*epoch+97*(max(q,0)+1))
                noise.append(torch.randn((8,7),generator=generator))
                u.append(torch.rand(1,generator=generator))
            d=b''.join(v.numpy().tobytes() for v in [lane,torch.stack(noise),torch.cat(u),choice[i,rank]])
            assert hashlib.sha256(d).hexdigest()==info['lanes'][i][rank],(i,rank)
            generator.manual_seed(0x20900000+42+8*(START+i+1)+rank)
            z=torch.randn((16,8,7),generator=generator)
            assert hashlib.sha256(z.numpy().tobytes()).hexdigest()==aux['aux_lanes'][i][rank],(i,rank)
    return dict(ids=ids,fm=fm,sc=sc,info=info,aux=aux,cdata=cdata)

def gates012(g):
    a,b,c=[check(f'G{i}') for i in range(3)]
    for k,v in [('assets','G0_assets'),('probe','probe_reference_F3'),('sample','sample_audit'),('reencode','future_reencode')]:
        assert a[k]==digest(C/f'{v}.json')
    assert b['deployment']==digest(C/'merge_F3.json') and b['exact'] and b['original']==b['extension']
    ref=b['extension'];d=c['isolation'];arms=d['arms']
    assert c['frozen']==d['frozen_sha256']==g['frozen'] and d['status']=='PASS' and d['empty_aux_zero']
    assert ref['t']==START+1 and ref['lr']==RATES and ref['main']>0 and ref['future']>0
    assert len(ref['trace'])==len(ref['loss_sums'])==8 and all(set(v)=={'h4','pred','d','tau','fm','sc'} for v in ref['trace'])
    assert all(v!=g['hashes'][k] for k,v in ref['after'].items())
    assert ref['gradient']==c['global_gradient'] and ref['relative_recomposition']==c['relative_recomposition']<=c['limit']==1e-4
    assert arms['F']['future_gradient']>0==arms['C']['future_gradient'] and arms['reference']==arms['action_permuted']!=arms['delta_permuted']
    for arm in ('C','F'):
        row=arms[arm]
        assert row['head_gradient']>0 and row['main_gradient']>0 and row['h4_shape']==[16,8,512]
        assert row['layers']==dict.fromkeys(TARGETS,16) and set(row['LoRA_gradient_per_factor'])==set(KEYS)
    return dict(future_lora=arms['F']['future_gradient'],future_head=arms['F']['head_gradient'],
        detached_lora=arms['C']['future_gradient'],recomposition=c['relative_recomposition'],g1_exact=True)

def deployment(name,deep):
    m=check(f'deploy_{name}_matrices');arm=name[0];ep=int(name[1]);step=ep*2170
    ck=Path(m['checkpoint']);ind=Path(m['independent_ema']);path=Path(m['path'])
    dst=(R9/f'weights/{arm}_ep3_merged.pt') if ep==3 else (STORE/f'{name}_ep5_merged.pt')
    root=R9/f'checkpoints/{arm}' if ep==3 else ((R10 if arm=='C' else OUT)/'checkpoints')
    assert ck==root/f'step_{step:05d}.pt' and ind==root/f'ep{ep}_ema.pt' and path==dst
    assert m['source']==digest(OUT/'src/deployf.py') and m['input_sha256']==digest(C/'four_suites.pt')
    assert m['stats_sha256']==OFFICIAL_STATS_SHA and m['base']==BASE_SHA
    assert m['source_arm']==arm and m['tag']==name and m['step']==step and m['ema_tensors_compared']==48
    assert len(m['aliases'])==338 and set(m['matrices'])=={k+'.weight' for k in TARGETS} and m['unchanged']==973
    for k,v in m['matrices'].items():
        assert v['slots']==[int(k.split('.')[1])+i*6 for i in range(4)]
        assert v['max_fp64_error']<1e-6 and v['online_distance']>0 and v['delta_norm']>0
    x=verified(ck);e=verified(ind)
    assert x['step']==step==e['step'] and x['contract']==e['contract'] and x['contract']['arm']==arm
    assert hashstate(e['ema'])==hashstate(x['ema'])==m['ema_sha256']!=m['online_sha256']==hashstate(x['lora'])
    assert m['checkpoint_sha256']==read(ck.with_suffix('.json'))['sha256']
    assert m['independent_ema_sha256']==read(ind.with_suffix('.json'))['sha256']
    old=read(R9/f'checks/merge_{arm}.json')
    rec=old if name=='C3' else check(f'merge_{name}')
    assert rec['status']=='PASS' and rec['denied_labels'] and rec['pid']!=rec['clean_pid'] and len(rec['hashes'])==36
    assert rec['sha256']==read(path.with_suffix('.json'))['sha256']==m['sha256']
    if name!='C3':
        assert rec['matrix_audit']==digest(C/f'deploy_{name}_matrices.json')
        assert rec['tag']==name and rec['step']==step and rec['bitwise'] and rec['same_device']
        assert rec['active']==[4,3,1] and rec['batch']==4 and rec['clean_native_state_verified']
        assert rec['online_restored_before_ema_check'] and rec['online_distinct'] and rec['source']==m['source']
        assert rec['amp']=='BF16' and rec['dtype']=='FP32' and rec['horizon']==rec['E']==8 and rec['N']==5 and rec['K']==4 and rec['d']==.2
        for k in ('sha256','ema_sha256','online_sha256','checkpoint_sha256'):assert rec[k]==m[k]
    if ep==3:assert rec['sha256']==old['sha256'] and rec['hashes']==old['hashes']
    if name=='C5':
        chain=check('C5_lineage')
        assert chain['source_script']==digest(REV/'c5_lineage.py')
        assert chain['source_sha256']==check('deploy_C3_matrices')['checkpoint_sha256']
        assert chain['checkpoint_sha256']==EXPECTED_C5==m['checkpoint_sha256']
        assert chain['archived_ema_sha256']==m['independent_ema_sha256'] and chain['deployed']==m['sha256']
        assert chain['ranks']==8 and chain['updates_checked']==SPAN and chain['valid']==555426
    if deep:
        assert digest(path)==m['sha256']
        v=torch.load(path,map_location='cpu',weights_only=False,mmap=True)
        base=torch.load(BASE,map_location='cpu',weights_only=False,mmap=True)
        assert set(v)==set(base) and v['training_state']==dict(ema=True,update=step) and v['step']==step
        assert v['stats']==read(STATS) and v['stats_sha256']==OFFICIAL_STATS_SHA
        for k in v.keys()-m['layers'].keys()-{'step','training_state'}:assert v[k]==base[k]
        for group in ('mot','student_action','step_condition','proprio_encoder'):
            assert set(v[group])==set(base[group])==set(m['layers'][group])
            for key,tensor in v[group].items():
                w=base[group][key];src=key.removeprefix('mixtures.action.');target=src.removesuffix('.weight')
                assert tensor.dtype==w.dtype==torch.float32 and tensor.shape==w.shape
                if group=='student_action':
                    assert m['aliases'][key]=='mixtures.action.'+key
                    assert tensor.data_ptr()==v['mot'][m['aliases'][key]].data_ptr()
                if src in m['matrices']:
                    expected=w+torch.mm(e['ema'][target+'.B'],e['ema'][target+'.A'])
                else:expected=w
                assert torch.equal(tensor.view(torch.int32),expected.view(torch.int32)),(name,group,key)
    return dict(step=step,sha256=m['sha256'],unchanged=m['unchanged'],checkpoint=m['checkpoint_sha256'],
        max_abs_physical=max(v['max_abs'] for k,v in rec['unmerged_error'].items() if k.endswith('/physical')),
        grip_flips=sum(rec['unmerged_grip_flips'].values()),max_fp64_error=max(v['max_fp64_error'] for v in m['matrices'].values()),
        gpu=rec.get('gpu'),source='R09 GPU + R10F CPU' if name=='C3' else 'R10F CPU + GPU')

def validate_manifest(g):
    cfg=read(M)
    assert cfg['devices']==[g['devices'][str(i)] for i in range(8)]
    assert cfg['next_lr']==RATES and cfg['lam']==LAM and cfg['micro'] in (16,8,4)
    assert cfg['accumulation']*cfg['micro']==16
    assert cfg['code']==canonical(cfg['sources']) and cfg['identity']==read(P/'identity.json')
    assert cfg['origin']==str(F3) and cfg['base']==str(BASE) and cfg['base_sha256']==BASE_SHA and cfg['stats_sha256']==OFFICIAL_STATS_SHA
    assert cfg['trainable']==g['trainable'] and cfg['head'] and cfg['normalization']=='Min-Max'
    assert cfg['design']==read(P/'design.json') and cfg['schedule']=='constant terminal LR'
    assert all(cfg[k] for k in ('TF32','SDPA','use_gradient_checkpointing','BF16'))
    expected=dict(source_step=START,first_update=START+1,end_step=END,updates=SPAN,steps_per_epoch=2170,global_batch=128,world=8,seed=42,
        H=8,E=8,Kv=4,Ka=4,N=5,d=.2,rank=32,alpha=32,dropout=0,ema=.999,clip=1.,FM=.75,SC=.25,noise=[42,43],epochs=[4,5])
    assert all(cfg[k]==v for k,v in expected.items())
    for k,h in cfg['sha256'].items():assert digest(OUT/k)==h,k
    return cfg

def contract(cfg,g,test):
    return dict(config_sha256=digest(M),code=cfg['code'],source_sha256=EXPECTED_F3,next_lr=RATES,
        base_sha256=BASE_SHA,precision=dict(amp='BF16',scaler=None,params='FP32',ema='FP32',optimizer='FP32'),arm='F',micro=cfg['micro'],seed=42,
        load_map=g['load_map'],lam=LAM,stats=OFFICIAL_STATS_SHA,aux=digest(P/'auxiliary.json'),
        world=8,stream=digest(P/'stream.pt'),type='restart_test' if test else 'formal')

def check_restore(path,x,source,cfg,g,mode):
    d=read(path)
    assert d['progress']==mode and d['lr']==RATES and d['topology']==cfg['devices']
    assert list(map(len,d['groups']))==[48,6] and len(set(sum(d['groups'],[])))==54
    assert d['names']==g['trainable'] and d['lora_names']==KEYS
    step=x['step']
    common=dict(step=step,source=str(source),optimizer=hashstate(x['optimizers']),head=hashstate(x['head']),
        ema=hashstate(x['ema']),online=hashstate(x['lora']),frozen=g['frozen'])
    assert d['resumed']==[dict(**common,rank=r,rng=hashstate(x['rng_states'][r])) for r in range(8)],path
    return dict(step=step,source=str(source),sha256=digest(path),evidence=path.name)

def gates3(g,initial,cfg,stream,rows):
    d=check('G3')
    assert d['manifest']==digest(M) and d['world']==8
    root=Path(d['root'])
    assert root.resolve().is_relative_to(C)
    a=root/'continuous';b=root/'split'
    for sub,mode in [(a,'continuous'),(b,'half')]:
        check_restore(sub/f'{mode}_start.json',initial,F3,cfg,g,mode)
    crash=d['interrupt']
    old=b/'step_06516.pt'
    assert crash==read(b/'interrupted.json') and crash['status']=='PASS' and crash['exitcode']==79
    assert Path(crash['path'])==old and digest(old)==crash['sha256'] and crash['step']==6516
    assert 0<Path(crash['partial']).stat().st_size==crash['bytes']<old.stat().st_size
    half=verified(old);state_integrity(half,6516,g)
    assert half['contract']==contract(cfg,g,True)
    check_restore(b/'reload_start.json',half,old,cfg,g,'reload')
    assert read(b/'reload.json')['pid']!=read(b/'half.json')['pid']
    for sub in (a,b):
        terminal=verified(sub/'step_06522.pt')
        state_integrity(terminal,6522,g)
        assert terminal['contract']==contract(cfg,g,True)
        assert {k:hashstate(v) for k,v in terminal.items() if k not in ('pids','elapsed')}==d['terminal']
        if sub==b:assert all(u!=v for u,v in zip(half['pids'],terminal['pids'],strict=True))
    first=min(12,len(rows))
    for i in range(12):
        t=START+i+1
        for rank in range(8):
            key=f'trace_{rank}_{t:05d}.json'
            x=read(a/key)
            assert x==read(b/key) and canonical(x)==d['traces'][str(rank)][i]
            assert x['cursor']==x['row']['step']==t and x['rank']==rank
            assert x['indices']==stream['ids'][i,rank].tolist() and x['lane']==stream['info']['lanes'][i][rank]
            assert set(x['noise'])=={'noise','u','choice','valid','pad','aux_noise','future_mask','delta'}
            assert set(x['state'])=={'lora','head','ema','step','added','optimizers','schedulers'}
            if i in (5,11):
                snapshot=half if i==5 else terminal
                assert x['rng']==hashstate(snapshot['rng_states'][rank])
                if rank==0:assert x['state']=={k:hashstate(snapshot[k]) for k in x['state']}
            if i<first:
                assert read(C/f'first_{rank}_{t}.json')==x
                assert all(str(v)==rows[i][k] for k,v in x['row'].items()),(rank,t)
    if first==12:
        assert check('first12')==dict(status='PASS',steps=12,world=8,gate=digest(C/'G3.json'),traces=d['traces'])
    return dict(recovery_rank_steps=96,formal_matching_rank_steps=first*8,interruption=crash['exitcode'])

def validate_curve(rows,stream):
    err=[]
    assert len(rows)<=SPAN
    for j,r in enumerate(rows):
        step=START+j+1
        assert None not in r and None not in r.values()
        assert int(r['step'])==step and int(r['epoch'])==(step-1)//PER_EPOCH+1 and int(r['added'])==j+1
        assert all(math.isfinite(float(v)) for k,v in r.items() if not k.endswith('_sha256'))
        n,nf=stream['aux']['counts'][j]
        fm=stream['fm'][j];sc=stream['sc'][j]
        assert int(r['valid'])==n and int(r['valid_aux'])==nf and float(r['valid_fraction'])==nf/n
        assert int(r['n_fm'])==fm and int(r['n_sc'])==sc and fm+sc==n
        for k in ('step','epoch','valid','n_fm','n_sc','sample_sha256'):
            assert r[k]==stream['cdata'][j][k],(step,k)
        assert r['aux_sha256']==stream['aux']['aux_steps'][j]
        assert float(r['lr_lora'])==RATES[0]==float(stream['cdata'][j]['lr']) and float(r['lr_head'])==RATES[1]
        assert float(r['reserved_GiB'])>=float(r['peak_GiB'])>0 and float(r['sec'])>0
        for col,clip in [('grad_lora','clip_factor'),('grad_head','clip_head')]:
            norm=float(r[col])
            assert norm>0 and float(r[clip])==min(1.,1/(norm+1e-6))
        main=(.5*fm*float(r['loss_fm'])+sc*float(r['loss_sc']))/n
        total=float(r['loss_main'])+LAM*float(r['loss_future'])
        assert min(main,float(r['loss_future']))>0 and math.isclose(total,float(r['loss_total']),rel_tol=1e-13)
        err.append(abs(float(r['loss_main'])/main-1))
    assert max(err,default=0)<1e-6
    return dict(max_loss_recomposition_error=max(err,default=None),count=len(rows),train_step=START+len(rows),
        valid=sum(int(r['valid']) for r in rows),valid_aux=sum(int(r['valid_aux']) for r in rows),
        main_sequence=canonical([r['sample_sha256'] for r in rows]),aux_sequence=canonical([r['aux_sha256'] for r in rows]))

def snapshots(g,initial,cfg,last,live):
    actual={int(p.stem.split('_')[1]) for p in K.glob('step_*.json')}
    required=set(range(START+500,END+1,500))|{8680,10850}
    assert actual<=required
    if live:assert {t for t in required if t<last}<=actual
    else:assert actual==required and last==END
    records=[];files={};prior=g['hashes'];last_elapsed=0
    for t in sorted(actual):
        path=K/f'step_{t:05d}.pt';x=verified(path)
        assert x['contract']==contract(cfg,g,False) and len(set(x['pids']))==len(x['pids'])==8
        assert x['elapsed']>last_elapsed
        last_elapsed=x['elapsed']
        hashes=state_integrity(x,t,g)
        for k in ('lora','head','ema','optimizers'):assert hashes[k]!=prior[k],(k,t)
        assert hashes['lora']!=hashes['ema']
        prior=hashes
        files[str(path.relative_to(OUT))]=read(path.with_suffix('.json'))['sha256']
        if t%PER_EPOCH==0:
            pt=K/f'ep{t//PER_EPOCH}_ema.pt'
            if not live or pt.with_suffix('.json').exists():
                e=verified(pt)
                assert e['contract']==x['contract'] and e['step']==t and hashstate(e['ema'])==hashes['ema']
                files[str(pt.relative_to(OUT))]=read(pt.with_suffix('.json'))['sha256']
        records.append(dict(step=t,added=t-START,hashes=hashes,elapsed=last_elapsed,
            rank_rng=[hashstate(v) for v in x['rng_states']]))
    resumes=[]
    for p in sorted(C.glob('resume_*.json')):
        start=int(p.stem.split('_')[1])
        src=F3 if start==START else K/f'step_{start:05d}.pt'
        resumes.append(check_restore(p,initial if start==START else verified(src),src,cfg,g,'formal'))
    if not live or last>START:assert any(x['step']==START for x in resumes)
    if not live:
        done=check('train')
        assert done['mode']=='formal' and done['epoch']==5 and done['step']==END and done['checkpoint']==str(K/'step_10850.pt')
        assert done['manifest']==digest(M) and done['frozen']==g['frozen'] and done['elapsed']>=last_elapsed
        assert all(done[k]==prior[v] for k,v in [('online','lora'),('ema','ema'),('head','head')])
        assert set(files)=={str(p.relative_to(OUT)) for p in K.glob('*.pt')}
    return dict(snapshots=records,sha256=files,resume=resumes)

def probe_row(q,ep,state,initial):
    a=q['ema_N5'];loss=q['online_loss'];d=q['distance_from_F3'];grad=q['gradient']
    assert q['step']==state['step']==ep*2170 and q['epoch']==ep and q['kind']=='training only'
    assert len(q['indices'])==80 and q['indices']==read(R9/'checks/windows.json')['indices']
    diff=np.asarray(a['errors'],dtype=np.float64)
    assert diff.shape==(80,8,7) and np.isfinite(diff).all()
    for key,arr in [('first6_l1',abs(diff[...,:6])),('first6_mse',diff[...,:6]**2),('grip_l1',abs(diff[...,6]))]:
        assert math.isclose(a[key],arr.mean(),rel_tol=1e-10)
    assert 0<=a['grip_command_errors']<=a['grip_commands']==640
    with np.load(DATA/'windows.npz') as windows:
        idx=np.asarray(q['indices'])[:,None]+np.arange(8)
        grip=windows['actions'][idx,6]
    # The last action dimension maps exactly from {0,1} to {-1,1} and back.
    assert np.isin(grip,[0.,1.]).all()
    pred=(grip+diff[...,6]).astype(np.float32)
    assert int(np.count_nonzero(np.sign(1-2*pred)!=np.sign(1-2*grip)))==a['grip_command_errors']
    assert math.isclose(loss['sc'],loss['local']+.5*loss['end_last']+.1*loss['grip_last'],rel_tol=2e-5)
    assert math.isclose(loss['main'],.375*loss['fm']+.25*loss['sc'],rel_tol=2e-5)
    assert grad['step']==check('sample_audit')['reference_probe']==862 and grad['n']==128 and 0<grad['nf']<=128
    m,f=grad['g_main'],grad['g_future']
    assert math.isfinite(m) and math.isfinite(f) and min(m,f)>=0
    assert math.isclose(grad['weighted_future'],f*LAM,rel_tol=1e-12)
    if m*f:
        assert -1.000001<=grad['cosine']<=1.000001 and math.isclose(grad['weighted_ratio'],f*LAM/m,rel_tol=1e-12)
    else:
        assert grad['cosine'] is None
    prev=read(R9/'checks/probe_F_ep3.json')
    assert prev['zero_mse']==q['zero_mse']>0 and math.isfinite(q['train_future_mse'])
    if ep==3:
        assert prev['ema_actions']['N5']['error']==a['errors'] and prev['train_future_mse']==q['train_future_mse']
        assert prev['ema_actions']['N5']['grip_command_errors']==a['grip_command_errors']
        for k in ('weighted_ratio','g_main','g_future'):
            if grad.get('micro',16)==16:assert math.isclose(prev['gradient'][k],grad[k],rel_tol=2e-5)
            else:assert grad['change_vs_16_'+k]==grad[k]-prev['gradient'][k]
    for k,j in [('online','lora'),('ema','ema'),('head','head')]:
        assert q[k]==hashstate(state[j])
        norm=math.sqrt(math.fsum((v.double()-initial[j][name].double()).square().sum().item() for name,v in state[j].items()))
        assert math.isclose(norm,d[k],rel_tol=1e-10) and (norm>0)==(ep>3)
    return dict(epoch=ep,step=q['step'],window_count=80,**loss,train_future_mse=q['train_future_mse'],zero_mse=q['zero_mse'],
        **{k:v for k,v in a.items() if k!='errors'},**{k+'_distance':v for k,v in d.items()},
        gradient_step=grad['step'],gradient_micro=grad.get('micro',16),gradient_n=grad['n'],gradient_nf=grad['nf'],g_main=m,g_future=f,weighted_future=f*LAM,
        weighted_ratio=(grad['weighted_ratio'] if m*f else None),cosine=grad['cosine'])

def probes(initial,live):
    reference=read(C/'probe_reference_F3.json')
    assert reference['world']==1
    probe_row(reference,3,initial,initial)
    records=[]
    for ep in (3,4,5):
        p=C/f'probe_F_ep{ep}.json'
        if live and not p.exists():continue
        q=read(p)
        assert q['world']==8 and q['gradient'].get('micro',16)==read(M)['micro']
        if ep==3:
            for k in q.keys()-{'gradient','world'}:assert q[k]==reference[k],k
        state=initial if ep==3 else verified(K/f'step_{ep*2170:05d}.pt')
        records.append(probe_row(q,ep,state,initial))
    return records

def aggregate(rows):
    out=[]
    for epoch in (4,5):
        part=[r for r in rows if int(r['epoch'])==epoch]
        def col(k):return np.asarray([float(r[k]) for r in part])
        assert len(part)==2170 and col('valid').sum()==SIZE and col('valid_aux').sum()==264017
        avg={name:float(np.average(col(name),weights=col(denom))) for name,denom in
            [('loss_fm','n_fm'),('loss_sc','n_sc'),('loss_main','valid'),('loss_future','valid_aux')]}
        t=math.fsum(col('sec'))
        out.append(dict(model=f'F{epoch}',epoch=epoch,first_step=(epoch-1)*2170+1,last_step=epoch*2170,updates=len(part),
            valid=SIZE,valid_aux=264017,valid_fraction=264017/SIZE,FM=int(col('n_fm').sum()),SC=int(col('n_sc').sum()),
            **avg,loss_total_step_mean=float(col('loss_total').mean()),lr_lora=RATES[0],lr_head=RATES[1],lambda_future=LAM,
            grad_lora_mean=float(col('grad_lora').mean()),grad_lora_peak=float(col('grad_lora').max()),
            grad_head_mean=float(col('grad_head').mean()),grad_head_peak=float(col('grad_head').max()),
            clipped_lora=int((col('clip_factor')<1).sum()),clipped_head=int((col('clip_head')<1).sum()),
            train_s=t,steps_s=len(part)/t,windows_s=SIZE/t,peak_GiB=float(col('peak_GiB').max()),reserved_GiB=float(col('reserved_GiB').max())))
    return out

def timing(cfg,costs,rows):
    attempts=[x for x in lines(LOG/'execution.jsonl') if x['label']=='TRAIN']
    started=[x for x in lines(LOG/'commands.jsonl') if x['label']=='TRAIN']
    assert len(started)>=len(attempts) and all(any(all(x[k]==v for k,v in y.items()) for y in started) for x in attempts)
    assert attempts and attempts[-1]['rc']==0 and sum(x['rc']==0 for x in attempts)==1
    for x in attempts:
        assert x['program'][0]==os.environ['TRAIN'] and x['program'][-3:]==['src/trainf.py','formal',str(OUT)]
        assert '--nproc_per_node=8' in x['program'] and x['env']['CUDA_VISIBLE_DEVICES'].split(',')==[v['visible'] for v in cfg['devices']]
        assert x['env']['CUBLAS_WORKSPACE_CONFIG']==':4096:8' and x['env']['NCCL_ALGO']=='Ring'
        assert x['cwd']==str(OUT) and x['pgid']==x['pid'] and Path(x['output']).parent==LOG
    elapsed=math.fsum(x['elapsed'] for x in attempts)
    start=started[0]['started'];end=attempts[-1]['ended']
    span=(datetime.datetime.fromisoformat(end)-datetime.datetime.fromisoformat(start)).total_seconds()
    update=math.fsum(float(r['sec']) for r in rows)
    assert update<=elapsed and elapsed<=span+1.
    costs['F5_extension']=dict(started=start,ended=end,steps=SPAN,wall_s=elapsed,gpu_hours=elapsed*8/3600,update_s=update)
    c=costs['C5_extension']
    return dict(unclosed_attempts=len(started)-len(attempts),launches=len(started),wall_s=elapsed,full_elapsed_s=span,downtime_s=max(0,span-elapsed),gpu_hours=8*elapsed/3600,started=start,ended=end,attempts=attempts,
        c5_wall_s=c['wall_s'],c5_gpu_hours=c['gpu_hours'],total_c5_gpu_hours=costs['C3']['gpu_hours']+c['gpu_hours'],
        total_f5_gpu_hours=costs['F3']['gpu_hours']+elapsed*8/3600)

def plot(rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import LogLocator, FuncFormatter
    tape=[('loss_main','Policy loss','#126479'),('loss_future','Future feature MSE','#b04c22'),
          ('loss_fm','Demonstration FM','#147263'),('loss_sc','Two half-step consistency','#7156a7'),
          ('grad_lora','LoRA gradient norm','#155f8b'),('grad_head','Prediction head gradient norm','#984932')]
    xx=np.asarray([int(r['step']) for r in rows])
    assert xx[0]==6511 and xx[-1]==10850 and xx.size==4340
    fig,axes=plt.subplots(3,2,figsize=(12.2,8.8))
    fig.patch.set_facecolor('#fafafa')
    for ax,(k,title,color) in zip(axes.flat,tape):
        y=np.asarray([float(r[k]) for r in rows])
        assert np.isfinite(y).all() and y.min()>0
        avg=np.convolve(y,np.full(100,.01),'valid')
        ax.set_yscale('log')
        ax.plot(xx,y,color=color,alpha=.14,linewidth=.4,rasterized=True)
        ax.plot(xx[99:],avg,color=color,linewidth=1.55)
        ax.set_xticks([6510,7600,8680,9760,10850])
        ax.set_xlim(6510,10850)
        ax.yaxis.set_major_locator(LogLocator(subs=(1,2,5)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:.5g}'))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.tick_params(colors='#3b5262',labelsize=8)
        ax.axvline(8680,ls='--',color='#485962',linewidth=.75)
        ax.set_title(title,loc='left',fontsize=11,fontweight='bold',color='#193446',pad=8)
        ax.grid(axis='y',alpha=.18)
        for side in ('top','right'):ax.spines[side].set_visible(False)
        for side in ('bottom','left'):ax.spines[side].set_color('#bbc6ca')
    fig.suptitle('LIBERO    /    R10F       F3 to F5 continuation',x=.085,y=.975,ha='left',fontsize=16,
        color='#193446',fontweight='bold')
    fig.text(.085,.922,'Global update    ·    100-step trailing means over raw values    ·    log scale    ·    dashed line at the end of epoch 4',
        color='#375a6b',fontsize=10)
    fig.subplots_adjust(left=.088,right=.98,wspace=.25,hspace=.46,top=.865,bottom=.085)
    fig.text(.088,.018,'Gradients are globally reduced before clipping. The future loss is unweighted. Training observations only.',
        color='#375a6b',fontsize=9)
    buf=io.BytesIO();fig.savefig(buf,format='png',dpi=160);plt.close(fig)
    return buf.getvalue()

def table(headers,rows):
    return '\n'.join('|'+line+'|' for line in [headers,'|'.join(['---']*(1+headers.count('|'))),*rows])
def fmt(v):return 'NA' if v is None else f'{v:.7g}'
def narrative(cfg,z):
    costs=z['costs'];g=z['gates'];p=z['probes'];d=z['deployment']
    parts=[
        '## 续训与部署复核',
        f"本轮只更新 F。由 R09-F 第 6,510 步在线状态续到第 10,850 步，完成 {z['count']:,} 次有效更新。"
        f"同一组 8 张 A800，每卡微批 {cfg['micro']}，累积 {cfg['accumulation']} 次，全局批量 128。"
        f"逐步核查 R10-C 的主随机流，各轮的样本、示范噪声、时间、分支和步长一致。"
        f"每轮 277,713 个窗口各出现一次，尾批 81 个真实窗口、47 个占位。两轮主损失共 {z['valid']:,} 个有效窗口，未来损失共 {z['valid_aux']:,} 对。"
        "C5 直接提取 R10 第 10,850 步 EMA，完整断点和独立 EMA 的 48 个因子逐张量一致。",
        f"从 F3 恢复在线 A/B、各自的 EMA、预测头、两套 AdamW 的步数和一二阶矩、八个 rank 的 RNG 与数据游标。"
        "仅训练 24 处共享注意力投影的 1,572,864 个 LoRA 参数和原有 526,336 个头参数。"
        f"第 6,510 步实用学习率分别为 {RATES[0]!r} 和 {RATES[1]!r}。原调度器只存末次实际值，未预置下一步。"
        f"第 6,511 步起两组各自保持该值。沿用 λ = {LAM!r}，LoRA 和头分别裁剪到 1，A、B 的 EMA 衰减均为 0.999。"
        "参数、优化器和 EMA 使用 FP32，前向采用 BF16 AMP，开启 TF32、SDPA、融合 AdamW 和非重入注意力重计算。每个训练微批只预填充一次当前视觉。",
        '### 成本与训练曲线',
        table('轨迹|更新数|逐步更新分钟|进程分钟|八卡折算卡时',
              ["|".join((label,f"{costs[k]['steps']:,}",f"{costs[k]['update_s']/60:.2f}",f"{costs[k]['wall_s']/60:.2f}",f"{costs[k]['gpu_hours']:.3f}"))
               for k,label in [('C3','R09 C3'),('F3','R09 F3'),('C5_extension','R10 C3 → C5'),('F5_extension','本轮 F3 → F5')]]),
        f"从 R08 出发累计 C5 {z['total_c5_gpu_hours']:.3f} 卡时，F5 {z['total_f5_gpu_hours']:.3f} 卡时。"
        "同预算指相同主样本与策略更新数。R10 的 C 延长段已移除独立预测头，F 延长段继续计算和反传未来损失，且两次共享负载不同。"
        "进程时间包含启动、探针和保存，卡时按进程时长乘 8 计算。R10 的 C 延长段从 torchrun 启动计至第 5 轮探针完成，排除第 6 轮。"
        f"本次 F 共启动 {z['launches']} 次训练进程组，首次启动至最后退出 {z['full_elapsed_s']/60:.2f} 分钟，"
        f"未计入已记录进程的时间 {z['downtime_s']/60:.2f} 分钟。"
        +(f"有 {z['unclosed_attempts']} 个进程缺退出时间，卡时仅计入已闭合进程，实际成本可能更高。" if z['unclosed_attempts'] else ""),
        table('轮次|FM / 自洽窗口|主损失|FM|自洽|未来 MSE|总损失步均值|步/秒|更新分钟|分配 / 保留峰值 GiB',
             ["|".join((r['model'],f"{r['FM']:,} / {r['SC']:,}",*(fmt(r[k]) for k in ('loss_main','loss_fm','loss_sc','loss_future','loss_total_step_mean')),
                 f"{r['steps_s']:.3f}",f"{r['train_s']/60:.2f}",f"{r['peak_GiB']:.3f} / {r['reserved_GiB']:.3f}")) for r in z['epochs']]),
        "各分项按有效窗口加权。主损失为 0.5 倍示范 FM 总和与自洽总和之和除以有效主样本数。未来 MSE 按独立的有效配对数归一化。"
        "总损失列按步平均主损失与 λ 倍未来 MSE 之和。见[逐步日志](logs/train.csv)与[逐轮汇总](results/training.csv)。",
        '![两轮续训的各项损失和裁剪前梯度，深色为最近 100 步均值](results/training.png)',
        '### 训练窗口诊断',
        "固定 80 个训练窗口，每任务两条不同示范。主损失和未来变化误差用在线权重，物理动作误差用 N5 EMA。"
        "局部、末端、夹爪三项以 20 个自洽窗口为分母，末端和夹爪项只在到达零时刻时非零。自洽项含局部误差、0.5 倍末端误差和 0.1 倍夹爪项。",
        table('模型|主损失|FM|自洽|局部|末端|夹爪|未来 MSE|零变化基线',
             ['F'+str(r['epoch'])+'|'+'|'.join(fmt(r[k]) for k in ('main','fm','sc','local','end_last','grip_last','train_future_mse','zero_mse')) for r in p]),
        table('模型|前六维 MAE|前六维 MSE|夹爪 MAE|夹爪命令错误 / 640|在线 LoRA 距 F3|EMA 距 F3|头距 F3',
             ['F'+str(r['epoch'])+'|'+'|'.join(fmt(r[k]) for k in ('first6_l1','first6_mse','grip_l1','grip_command_errors','online_distance','ema_distance','head_distance')) for r in p]),
        "参数距离为 L2 范数。梯度另用 R09 固定第 862 步训练批次，128 个主窗口、121 个有效未来目标。表中为全部 LoRA 因子在全局平均后、裁剪前的梯度。"
        "余弦越接近零表示该批次两种梯度越接近正交。诊断只描述训练样本，不用于调 λ、挑轮次或估计泛化。",
        table('模型|主梯度范数|λ 倍未来梯度范数|加权未来 / 主|余弦',
             ['F'+str(r['epoch'])+'|'+'|'.join(fmt(r[k]) for k in ('g_main','weighted_future','weighted_ratio','cosine')) for r in p]),
        '### 门禁与归档',
        f"**G0 和 G1**　核对基座、Min-Max、338 组加载别名、共享与冻结范围。逐条验证同轨迹的第 8 步之后观测。"
        f"抽查 64 帧重编码完全一致，独立 FP64 复算通道 RMS 的最大相对差为 {z['labels']['scale_fp64_relative_max']:.3g}。"
        "恢复 F3 后，对照原 F 实现的在线主辅损失、h4、梯度与首步更新相同。"
        "首次探针在训练模式下复用了视觉预填充，未通过历史未来 MSE 对齐。已按 R09 方式在评估模式单独重做该诊断的视觉预填充，"
        "复测历史 N5 逐动作误差、未来变化 MSE 和零基线均完全一致。修复发生在正式更新前。",
        f"**G2 和 G3**　未来损失单独反传的 LoRA 范数为 {g['future_lora']:.7g}，头为 {g['future_head']:.7g}。"
        f"断开 h4 后前者为零。打乱未来标签或真动作未改变 h4 和预测，打乱未来标签改变了损失。"
        f"梯度重组相对误差 {g['recomposition']:.4g}，上限 1e−4。连续 12 步与 6 加 6 步、正式前 12 步的 96 份逐 rank 记录一致。"
        "模拟中断临时写入后，旧断点仍可加载。每追加 500 步和每轮结束原子保存，共 10 个完整断点和两份独立 EMA。",
        "**部署**　按 R09 顺序从 R08 基座将每个物理投影的 EMA 增量合并一次。独立重算全部目标矩阵并逐位检查其余 973 个张量条目。"
        "F3、F5 和 C5 的规范合并路径与干净进程原生加载逐位一致，B4 覆盖 4、3、1 个活跃槽，逐项核对五步速度、动作更新、反归一化及夹爪命令。"
        "C3 复用 R09 的 GPU 证据，本轮重新在 CPU 重建。下表的差异来自未合并和合并两条 BF16 路径。",
        table('模型|物理动作最大绝对差|夹爪翻转数|合并矩阵相对 FP64 构造的最大绝对差',
            [f"{name}|{d[name]['max_abs_physical']:.8g}|{d[name]['grip_flips']}|{d[name]['max_fp64_error']:.4g}" for name in ('F3','F5','C3','C5')]),
        "可查阅[源码与证据索引](review/training_audit.md)、[固定探针](results/probes.csv)、[训练与部署复核](checks/engineering.json)、"
        "[C5 来源](checks/C5_lineage.json)、[权重和断点校验](weights.sha256)、[启动命令](logs/commands.jsonl)与[进程记录](logs/execution.jsonl)。"
    ]
    if cfg['micro']!=16:
        a=check('accum_'+str(cfg['micro']))
        parts.insert(3,f"共享显存限制下使用梯度累积。与每卡 16 相比，沙箱首步总梯度相对 L2 差 {a['relative_L2_vs_m16']['g_total']:.5g}。"
            f"原微批 16 的 F3 加权梯度比为 {read(C/'probe_reference_F3.json')['gradient']['weighted_ratio']:.7g}，本次微批 {cfg['micro']} 的 F3 探针为 {p[0]['weighted_ratio']:.7g}。"
            "样本与更新预算可对齐，浮点归约不同，归因需考虑微批变化。")
    return '\n\n'.join(parts)+'\n'

def evidence(z):
    paths=[P/x for x in ('manifest.json','TASK.md','identity.json','design.json','locked.sha256','auxiliary.json','stream.json','stream.pt','waves.json')]
    paths+=list((OUT/'src').rglob('*.py'))
    paths+=[OUT/'env.sh',LOG/'train.csv',REV/'c5_lineage.py',REV/'training_audit.md',REV/'engineering.md',REV/'deploy.md',
        OUT/'weights.sha256',RES/'training.csv',RES/'probes.csv',RES/'training.png']
    for r in z['attempts']:paths.append(Path(r['output']))
    required=['G0_assets','G0','G1','G2','G3','environment','train','first12','future_cpu','future_reencode','sample_audit',
        'probe_reference_F3','C5_lineage','probe_F_ep3','probe_F_ep4','probe_F_ep5','merge_F3','merge_F5','merge_C5']
    required+=['deploy_'+tag+'_matrices' for tag in z['deployment']]
    paths+=[C/f'{name}.json' for name in required]+list(C.glob('first_*_*.json'))+list(C.glob('resume_*.json'))
    return {str(k.relative_to(OUT)):digest(k) for k in sorted(set(paths))}

def finalize(cfg,rows,z):
    assert z['count']==4340 and z['train_step']==END and z['valid']==555426 and z['valid_aux']==528034
    assert len(z['probes'])==3 and len(z['snapshots'])==10 and z['main_sequence']==check('C5_lineage')['sequence_sha256']
    assert z['gates']['formal_matching_rank_steps']==96 and len(z['sha256'])==12
    assert set(z['deployment'])=={'F3','C3','F5','C5'}
    assert {k.name for k in STORE.glob('*.pt')}=={'F5_ep5_merged.pt','C5_ep5_merged.pt'}
    for name in ('F5','C5'):z['sha256'][f'weights/{name}_ep5_merged.pt']=z['deployment'][name]['sha256']
    z.update(timing(cfg,z['costs'],rows))
    z.update(epochs=aggregate(rows),world=8,status='PASS')
    blobs=plot(rows);body=narrative(cfg,z)
    RES.mkdir(exist_ok=True)
    csv_write(RES/'training.csv',z['epochs'])
    csv_write(RES/'probes.csv',z['probes'])
    write(RES/'training.png',blobs)
    write(OUT/'weights.sha256',''.join(f'{v}  {k}\n' for k,v in sorted(z['sha256'].items())))
    write(REV/'engineering.md',body)
    z['evidence']=evidence(z)
    write(C/'engineering.json',json.dumps(z,indent=2,allow_nan=False,ensure_ascii=False)+'\n')
    print('PASS',z['train_step'],'step',len(z['sha256']),'artifacts',z['wall_s'],'seconds',z['gpu_hours'],'GPU hours')

def inspect(live):
    g,initial=initial_state()
    valid,summary=labels(g)
    stream=plans(valid,deep=not live)
    z=dict(costs=cost_history(),labels=summary,gates=gates012(g),source_sha256=EXPECTED_F3,
        base_sha256=BASE_SHA,stats_sha256=OFFICIAL_STATS_SHA,lambda_value=LAM,rates=RATES,
        last_applied=g['last_applied'],original_preset_next=g['original_preset_next'],first_6511=g['first_6511'])
    rows=rows_of(LOG/'train.csv',live) if (LOG/'train.csv').exists() else []
    z.update(validate_curve(rows,stream))
    if M.exists():
        cfg=validate_manifest(g)
        z.update(manifest=digest(M),micro=cfg['micro'],accumulation=cfg['accumulation'])
        if cfg['micro']!=16:
            fallback=check(f"accum_{cfg['micro']}")
            assert fallback['relative_recomposition']<=1e-4 and fallback['micro']==cfg['micro']
            z['accumulation_difference']=fallback['relative_L2_vs_m16']
        z.update(snapshots(g,initial,cfg,z['train_step'],live))
        if (C/'G3.json').exists():z['gates'].update(gates3(g,initial,cfg,stream,rows))
        else:assert live and not rows
    else:assert live and not rows
    z['probes']=probes(initial,live)
    z['deployment']={}
    for name in ('F3','C3','C5','F5'):
        if live and name=='F5' and not (C/'merge_F5.json').exists():continue
        z['deployment'][name]=deployment(name,deep=not live)
    if live:
        z.update(status='LIVE_AUDIT',committed_steps=[r['step'] for r in z.get('snapshots',[])],epoch_probes=[r['epoch'] for r in z['probes']])
        write(C/'engineering_live.json',json.dumps(z,indent=2,allow_nan=False,ensure_ascii=False)+'\n')
        print('LIVE_AUDIT',z['train_step'],'committed',z['committed_steps'],'probes',z['epoch_probes'],'gates',z['gates'])
    else:finalize(cfg,rows,z)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--live',action='store_true',help='Read current committed states and write only checks/engineering_live.json')
    inspect(ap.parse_args().live)
