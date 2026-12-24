"""R10 training and deployment accounting. Live inspection never publishes a final receipt."""
import csv,io,datetime,statistics,argparse
from train10 import *
from seal10 import check
from model08 import LOSS_WEIGHTS
K=OUT/'checkpoints'
REV=OUT/'review'
R=OUT/'results'
def write(path,text):
    temp=path.with_suffix(f'.{os.getpid()}.tmp')
    with temp.open('w') as stream:
        stream.write(text);stream.flush();os.fsync(stream.fileno())
    os.replace(temp,path)
    from state09 import syncdir
    syncdir(path.parent)
def lines(path):
    return [json.loads(l) for l in path.read_text().splitlines() if l]
def check_origin(cfg):
    g=read(C/'G0.json');first=origin()
    assert g['checkpoint_sha256']==digest(C3)==cfg['identity']['checkpoint']
    assert g['lora']==hashstate(first['lora'])!=g['ema']==hashstate(first['ema'])
    assert g['opt']==hashstate(first['optimizers'][0])
    assert g['rank_rng']==[hashstate(y) for y in first['rng_states']]
    assert g['source_step']==6510 and g['actual_lr']==g['scheduler_preset']['lr']==g['next_lr']==cfg['next_lr']
    assert g['trainer_groups'][0]['lr']==cfg['next_lr']
    assert len(g['trainer_groups'])==1 and g['trainer_groups'][0]['params']==list(range(48))
    mods=g['modules']
    assert len(mods)==len({v['id'] for v in mods})==24
    assert g['optimizer_ids']==[m[k] for m in mods for k in ('a_id','b_id')]
    assert len(set(g['optimizer_ids']))==48
    assert g['trainable']==sum(math.prod(v[k]) for v in mods for k in ('A','B'))==1572864
    assert {v['path'] for v in mods}=={f'blocks.{i}.self_attn.{k}' for i in range(3,9) for k in 'qkvo'}
    for d in mods:
        assert d['slots']==[int(d['path'].split('.')[1])+6*i for i in range(4)]
        assert d['A']==[32,d['shape'][1]] and d['B']==[d['shape'][0],32]
    assert g['load_map']==['mot','proprio_encoder','step_condition','student_action'] and g['aliases']==338
    assert g['stats']==OFFICIAL_STATS_SHA==digest(STATS)
    assert g['environment']==digest(C/'environment.json')
    assert g['devices']=={str(i):v for i,v in enumerate(cfg['devices'])}
    env=read(C/'environment.json')
    assert env['git']['harness']['head']==COMMIT
    # Preserve the exact G0 documents even when the user requests a later editorial revision.
    historical=REV/'R09_snapshot'
    for key,value in env['r09_sha256'].items():
        if key in ('RETURN.md','checks/final_validation.json') and (historical/key).exists():
            assert digest(historical/key)==value,key
        else:assert digest(R9/key)==value,key
    if (historical/'RETURN.md').exists():
        ref=read(historical/'checks/final_validation.json')
        assert ref['report_sha256']==digest(historical/'RETURN.md')
        current=read(R9/'checks/final_validation.json')
        assert current==dict(ref,report_sha256=digest(R9/'RETURN.md')),'R09 results or protocol changed'
    for name in ('data08','state09','policy09','gates09','model08','sampling09'):
        k=f'src/{name}.py'
        assert digest(OUT/k)==env['r09_sha256'][k]
    assert LOSS_WEIGHTS==dict(local=1.,end=.5,grip=.1,anchor=.5)
    assert read(R9/'checks/G2.json')['arms']['C']['future_gradient']==0
    assert read(R9/'checks/G2.json')['arms']['F']['future_gradient']>0
    return g,first
def restore_audit(cfg,g,initial):
    records=[]
    for path in sorted(C.glob('resume_*.json')):
        h=read(path)
        assert h['progress']=='formal' and h['lr']==cfg['next_lr'] and h['topology']==cfg['devices']
        assert len(h['groups'])==1 and len(set(h['groups'][0]))==len(h['groups'][0])==48
        assert h['names']==['policy.mot.mixtures.action.'+z for z in initial['lora']]
        assert h['lora_names']==list(initial['lora'])
        assert len(h['resumed'])==8
        t=h['resumed'][0]['step']
        file=C3 if t==START else K/f'step_{t:05d}.pt'
        state=initial if t==START else verified(file)
        for r,y in enumerate(h['resumed']):
            assert y==dict(step=t,source=str(file),rank=r,rng=hashstate(state['rng_states'][r]),
                optimizer=hashstate(state['optimizers'][0]),ema=hashstate(state['ema']),online=hashstate(state['lora']),frozen=g['frozen'])
        records.append(dict(step=t,source=str(file),record=path.name,sha256=digest(path)))
    assert any(r['step']==START for r in records)
    return records
def check_gates(rows,stream,plan):
    g2,g3=[read(C/f'G{i}.json') for i in (2,3)]
    assert all(read(C/f'G{i}.json')['status']=='PASS' for i in range(4))
    assert g2['unchanged_frozen'] and g2['actual_future_lora']==0 and len(g2['records'])==8
    assert g3['manifest']==digest(M) and g3['world']==8
    root=Path(g3['root'])
    assert root.is_relative_to(C)
    a,b=[root/f for f in ('continuous','split')]
    assert read(a/'continuous_start.json')['resumed']==read(b/'half_start.json')['resumed']
    for r,rec in enumerate(g2['records']):
        assert r==rec['rank'] and rec['old']==rec['pure'] and len(rec['old'])==3
        for j in range(12):
            f=f'trace_{r}_{START+j+1:05d}.json'
            x=read(a/f)
            assert read(b/f)==x and g3['traces'][str(r)][j]==canonical(x)
            assert x['lane']==stream['lanes'][j][r] and x['indices']==plan['ids'][j,r].tolist()
            assert all(rows[j][k]==str(v) for k,v in x['row'].items()),(r,j)
            if j<3:
                d=rec['pure'][j]
                assert d['input']==x['lane'] and d['loss']==x['row']['loss_main']
                assert d['preclip']==x['row']['grad_lora'] and d['rng']==x['rng']
                assert (d['ema'],d['online'],d['optimizer'])==tuple(x['state'][k] for k in ('ema','lora','optimizers'))
    crash=g3['interrupt']
    assert crash['exitcode']==79 and digest(crash['path'])==crash['sha256'] and verified(Path(crash['path']))['step']==6516
    assert 0<Path(crash['partial']).stat().st_size<Path(crash['path']).stat().st_size
    first=verified(b/'step_06516.pt')
    for r,y in enumerate(read(b/'reload_start.json')['resumed']):
        assert y['rank']==r and y['step']==6516 and y['rng']==hashstate(first['rng_states'][r])
    assert read(b/'reload.json')['pid']!=read(b/'half.json')['pid']
    for ran in (a,b):
        final=verified(ran/'step_06522.pt')
        assert {k:hashstate(v) for k,v in final.items() if k not in ('pids','elapsed')}==g3['terminal']
    return dict(g2_rank_steps=24,g3_rank_steps=96,formal_initial_matches=12,interruption=crash['exitcode'],g2_vs_ddp_optimizer_identical=True)
def verify_merge(tag):
    rec=read(C/('G1.json' if tag=='C3' else 'merge_C6.json'))
    path=C/f'deploy_{tag}_matrices.json'
    m=read(path)
    assert rec['status']==m['status']=='PASS' and rec['bitwise'] and rec['same_device'] and rec['denied_labels']
    assert rec['clean_native_state_verified'] and rec['online_distinct'] and rec['online_restored_before_ema_check']
    assert rec['pid']!=rec['clean_pid'] and rec['active']==[4,3,1] and rec['batch']==4
    assert rec['sha256']==m['sha256']==digest(rec['weights'])
    assert rec['checkpoint_sha256']==m['checkpoint_sha256']==digest(m['checkpoint'])
    assert rec['matrix_audit']==digest(path) and rec['source']==digest(OUT/'src/deploy10.py')
    assert len(m['matrices'])==24 and len(m['aliases'])==338 and len(rec['hashes'])==36
    assert max(v['max_fp64_error'] for v in m['matrices'].values())<1e-6
    assert rec['step']==(6510 if tag=='C3' else 13020)
    if tag=='C3':assert rec['hashes']==read(R9/'checks/merge_C.json')['hashes']
    actual=verified(Path(m['checkpoint']))
    assert hashstate(actual['lora'])==m['online_sha256']==rec['online_sha256']
    assert hashstate(actual['ema'])==m['ema_sha256']==rec['ema_sha256']
    assert all(d['slots']==[int(k.split('.')[1])+6*i for i in range(4)] for k,d in m['matrices'].items())
    return dict(sha256=rec['sha256'],max_abs_physical=max(v['max_abs'] for k,v in rec['unmerged_error'].items() if k.endswith('/physical')),
        grip_flips=sum(rec['unmerged_grip_flips'].values()),max_fp64_error=max(v['max_fp64_error'] for v in m['matrices'].values()),
        unchanged=rec['unchanged'],step=rec['step'],device=rec['gpu'])
def verify_stream(cfg,rows,live):
    st=read(INFO);plan=torch.load(P/'stream.pt',map_location='cpu',weights_only=True)
    prefix=torch.load(R9/'plans/sampler.pt',map_location='cpu',weights_only=True)
    assert st['verified_prefix_steps']==START and st['prefix']==digest(R9/'plans/sampler.pt')
    choices=torch.randint(4,(END,8,4),generator=torch.Generator().manual_seed(42))
    assert torch.equal(torch.cat((prefix['choice'],plan['choice'])),choices)
    assert plan['ids'].shape==(6510,8,16)
    for ep in range(3):
        batch=plan['ids'][2170*ep:2170*(ep+1)].flatten()
        assert torch.equal(batch[:-47].sort().values,torch.arange(SIZE)) and batch[-47:].eq(-1).all()
    if not live:assert len(rows)==6510
    assert 12<=len(rows)<=6510
    counts=plan['ids'].ge(0)
    fm=counts[:,:,4:].sum((1,2)).tolist();sc=counts[:,:,:4].sum((1,2)).tolist()
    errors=[]
    for j,r in enumerate(rows):
        t=j+6511
        assert int(r['step'])==t and int(r['epoch'])==(t-1)//2170+1
        assert int(r['valid'])==fm[j]+sc[j]==(81 if t%2170==0 else 128)
        assert int(r['n_fm'])==fm[j] and int(r['n_sc'])==sc[j]
        assert r['sample_sha256']==st['step_sha256'][j]==canonical(st['lanes'][j])
        assert float(r['lr'])==float(r['next_lr'])==cfg['next_lr']
        assert all(math.isfinite(float(v)) for k,v in r.items() if k!='sample_sha256')
        assert float(r['grad_lora'])>0 and float(r['clip_factor'])==min(1.,1./(float(r['grad_lora'])+1e-6))
        target=(.5*float(r['loss_fm'])*fm[j]+float(r['loss_sc'])*sc[j])/(fm[j]+sc[j])
        err=abs(float(r['loss_main'])-target)/max(1e-10,abs(target))
        assert err<1e-6,(t,err)
        errors.append(err)
    return st,plan,max(errors)
def verify_snapshots(cfg,g,origin_state,last,live):
    expected={t for t in range(START+1,last+1) if t%500==0 or t%2170==0 or (t-START)%500==0}
    actual={int(x.stem[5:]) for x in K.glob('step_*.json')}
    if live:expected={t for t in expected if t<last}
    assert (expected<=actual if live else expected==actual)
    contract=dict(config_sha256=digest(M),code=cfg['code'],source_sha256=ROOTID['checkpoint'],next_lr=cfg['next_lr'],base_sha256=BASE_SHA,
            precision='AMP BF16 FP32 params, EMA and fused AdamW, no scaler',arm='C',micro=cfg['micro'],seed=42,
            world=8,stream=cfg['sha256']['plans/stream.pt'],type='formal')
    files={};prior=origin_state
    for t in sorted(actual):
        path=K/f'step_{t:05d}.pt'
        obj=verified(path);validate10(obj,contract,t)
        assert len(obj['pids'])==len(set(obj['pids']))==8
        assert obj['optimizers'][0]['param_groups']==origin_state['optimizers'][0]['param_groups']
        assert list(obj['lora'])==list(origin_state['lora'])
        assert all(hashstate(prior[k])!=hashstate(obj[k]) for k in ('lora','ema','optimizers'))
        assert hashstate(obj['lora'])!=hashstate(obj['ema'])
        files[str(path.relative_to(OUT))]=read(path.with_suffix('.json'))['sha256']
        if t%2170==0:
            path=K/f'ep{t//2170}_ema.pt'
            if not live or path.with_suffix('.json').exists():
                e=verified(path)
                assert e['step']==t and contract==e['contract'] and hashstate(e['ema'])==hashstate(obj['ema'])
                files[str(path.relative_to(OUT))]=read(path.with_suffix('.json'))['sha256']
        prior=obj
    if not live:
        data=read(C/'train.json')
        assert data['status']=='PASS' and data['step']==last==END and data['epoch']==6 and data['mode']=='formal'
        assert data['manifest']==digest(M) and data['frozen']==g['frozen']
        assert data['online']==hashstate(prior['lora']) and data['ema']==hashstate(prior['ema'])
        assert set(files)=={str(x.relative_to(OUT)) for x in K.glob('*.pt')}
    return files
def probes(initial,live):
    out=[]
    for ep in range(3,7):
        p=C/f'probe_ep{ep}.json'
        if live and not p.exists():continue
        x=read(p);a=x['ema_N5'];b=x['online_loss'];d=x['distance_from_C3']
        assert x['kind']=='training only' and x['epoch']==ep and x['step']==ep*2170
        assert len(x['indices'])==80 and x['indices']==read(R9/'checks/windows.json')['indices']
        diff=np.asarray(a['errors']);assert diff.shape==(80,8,7)
        assert np.isclose(a['first6_l1'],np.abs(diff[...,:6]).mean(),rtol=1e-10)
        assert np.isclose(a['first6_mse'],(diff[...,:6]**2).mean(),rtol=1e-10)
        assert np.isclose(a['grip_l1'],np.abs(diff[...,6]).mean(),rtol=1e-10)
        assert b['gradient']>0 and math.isclose(b['sc'],b['local']+.5*b['end_last']+.1*b['grip_last'],rel_tol=2e-5)
        assert math.isclose(b['main'],.375*b['fm']+.25*b['sc'],rel_tol=2e-5)
        if ep==3:assert a['errors']==read(R9/'checks/probe_C_ep3.json')['ema_actions']['N5']['error']
        state=initial if ep==3 else verified(K/f'step_{2170*ep:05d}.pt')
        for k,j in [('online','lora'),('ema','ema')]:
            norm=math.sqrt(sum((v.double()-initial[j][name].double()).square().sum().item() for name,v in state[j].items()))
            assert math.isclose(norm,d[k],rel_tol=1e-8) and (norm>0)==(ep>3)
        out.append(dict(epoch=ep,**b,**{k:v for k,v in a.items() if k!='errors'},**d))
    assert len(out)>0
    return out
def inspect(live):
    cfg=check();g,initial=check_origin(cfg)
    packet=dict(resume=restore_audit(cfg,g,initial))
    with (LOG/'train.csv').open(newline='') as stream:rows=list(csv.DictReader(stream))
    if live and None in rows[-1].values():rows.pop()
    st,plan,err=verify_stream(cfg,rows,live)
    packet['gates']=check_gates(rows,st,plan);packet['max_loss_recomposition_error']=err
    packet['sha256']=verify_snapshots(cfg,g,initial,int(rows[-1]['step']),live)
    packet['probes']=probes(initial,live)
    packet['deployment']={'C3':verify_merge('C3')}
    packet.update(train_step=int(rows[-1]['step']),count=len(rows),valid=sum(int(x['valid']) for x in rows))
    if live:
        packet['status']='LIVE_AUDIT'
        save(C/'training_audit_live.json',packet)
        print('live',packet['train_step'],packet['gates'],err,len(packet['sha256']))
        return
    finalize(cfg,rows,packet)
def epochs(rows):
    out=[]
    for e in (4,5,6):
        part=[r for r in rows if int(r['epoch'])==e]
        assert len(part)==2170 and sum(int(r['valid']) for r in part)==SIZE
        def values(k):return np.asarray([float(x[k]) for x in part])
        seconds=values('sec').sum()
        vals={key:float(np.average(values(key),weights=values(weight))) for key,weight in (
            ('loss_main','valid'),('loss_fm','n_fm'),('loss_sc','n_sc'))}
        out.append(dict(epoch=e,last_step=e*2170,valid=SIZE,FM=int(values('n_fm').sum()),SC=int(values('n_sc').sum()),
            **vals,gradient_mean=float(values('grad_lora').mean()),gradient_max=float(values('grad_lora').max()),
            clipped=int((values('clip_factor')<1).sum()),train_s=float(seconds),steps_s=float(len(part)/seconds),
            peak_GiB=float(values('peak_GiB').max()),reserved_GiB=float(values('reserved_GiB').max())))
    return out
def plots(rows,outpath):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    ticker=np.asarray([int(r['step']) for r in rows])
    fig,axes=plt.subplots(2,2,figsize=(11.8,6.4))
    fig.patch.set_facecolor('#fafaf9')
    for ax,k,label,c in zip(axes.flat,['loss_main','loss_fm','loss_sc','grad_lora'],
           ['Policy loss','Demonstration FM','Two half-step consistency','LoRA gradient norm before clipping'],
           ['#17507a','#008268','#b26420','#6f42a0']):
        vals=np.asarray([float(r[k]) for r in rows])
        block=100
        sm=np.convolve(vals,np.ones(block)/block,mode='valid')
        ax.plot(ticker,vals,color=c,alpha=.12,lw=.45)
        ax.plot(ticker[block-1:],sm,color=c,lw=1.5)
        ax.set_yscale('log');ax.set_xlim(ticker[0],ticker[-1])
        ax.set_xticks([6510,8680,10850,13020]);ax.tick_params(labelsize=9,colors='#304259')
        ax.grid(axis='y',alpha=.14)
        for x in [8680,10850]:ax.axvline(x,color='#8798ac',lw=.85,ls='--')
        ax.set_title(label,loc='left',fontsize=11,color='#1a3045',fontweight='bold')
        for side in ('right','top'):ax.spines[side].set_visible(False)
    fig.suptitle('R10    |    LIBERO     C3 to C6     /     one training trajectory',x=.065,ha='left',fontsize=15,color='#162739',fontweight='bold')
    fig.text(.065,.015,'Global update    ·    100-step trailing mean over raw steps    ·    logarithmic scale    ·    epoch boundaries dashed',color='#344f66',fontsize=10)
    fig.subplots_adjust(hspace=.44,wspace=.24,top=.865,bottom=.1,left=.075,right=.97)
    temp=outpath.with_suffix('.tmp')
    fig.savefig(temp,dpi=165,format='png');plt.close(fig);os.replace(temp,outpath)
def writecsv(p,records):
    stream=io.StringIO();w=csv.DictWriter(stream,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    write(p,stream.getvalue())
def narrative(cfg,z):
    old=read(R9/'checks/probe_C_ep3.json')['gradient']
    d=z['deployment'];e=z['epochs'];p=z['probes'];g=read(C/'G0.json')
    t=['## 续训轨迹与工程验收',
       f"唯一正式训练从 R09-C 第 6,510 步的完整断点续接，第 6,511 至 13,020 步共 {z['count']:,} 次更新，覆盖 {z['valid']:,} 个有效窗口。"
       f"使用原来的 8 张 A800，每卡微批 {cfg['micro']}，累积 {cfg['accumulation']} 次，全局批量 128。每轮 277,713 个窗口各用一次，尾批 81 个有效窗口和 47 个占位。"
       "每个 rank 按全局有效数归一化。每轮的顺序、示范噪声、时间和步长均逐步核对签名。",
       f"原策略只有一个参数组。末次已执行更新的学习率为 {g['actual_lr']:.8g}，断点调度器记录的学习率为 {g['scheduler_preset']['lr']:.8g}，延长段预置的下一步为 {cfg['next_lr']:.8g}。"
       "原实现按步计算学习率，断点没有独立的未来调度值。续训固定末值，不重启预热和余弦。恢复在线 A/B、其各自 EMA、AdamW 一二阶矩和步数、八个 rank 的随机流与数据游标。"
       "仅更新六个动作核心的 Q/K/V/O 共 24 处、48 个因子，合计 1,572,864 个参数。四轮共用。秩与 α 均为 32，dropout 为 0。",
       "BF16 自动混精，权重、融合 AdamW 和 EMA 采用 FP32。启用 TF32、SDPA 和非重入的混合注意力激活重计算。"
       "每微批只做一次冻结视觉预填充。保留 75% 示范 FM 和 25% 两半步自洽、末端与夹爪监督。两半步以当前在线策略停止梯度生成目标。"
       "LoRA 全局梯度范数上限 1，EMA 衰减 0.999。未加入预测头、视觉损失或额外策略训练。",
       "### 逐轮训练记录",
       '|轮次|末步|有效 FM / 自洽|主损失|FM|自洽|梯度均值 / 峰值|步/秒|更新分钟|显存分配 / 保留峰值 GiB|\n|---|---|---|---|---|---|---|---|---|---|\n'+'\n'.join(
       f"|{v['epoch']}|{v['last_step']}|{v['FM']:,} / {v['SC']:,}|{v['loss_main']:.7f}|{v['loss_fm']:.7f}|{v['loss_sc']:.7f}|{v['gradient_mean']:.6f} / {v['gradient_max']:.6f}|{v['steps_s']:.3f}|{v['train_s']/60:.2f}|{v['peak_GiB']:.3f} / {v['reserved_GiB']:.3f}|" for v in e),
       f"训练进程墙钟 {z['wall_s']/60:.2f} 分钟，按八卡折算 {z['gpu_hours']:.3f} 卡时，包含进程启动、固定探针与断点保存。共享设备时按占用时长计算。"
       f"逐步更新耗时合计 {sum(x['train_s'] for x in e)/60:.2f} 分钟。损失按各自有效窗口数加权。主损失为 0.5 倍 FM 总和加自洽总和后除以总有效数。"
       "详见[逐步日志](logs/train.csv)和[逐轮汇总](results/training.csv)。",
       '![续训损失与 LoRA 梯度，浅色为原始值，深色为最近 100 步均值](results/training.png)',
       '### 固定 80 个训练窗口',
       '在线参数用于损失和梯度，EMA 用于 N5 动作误差。动作在反归一化后比较。这里的窗口都来自训练集，不能据此衡量泛化或更换部署轮次。',
       '|轮次|主损失|FM|自洽|局部误差|末端项|夹爪项|梯度范数|\n|---|---|---|---|---|---|---|---|\n'+'\n'.join(
       '|'+str(v['epoch'])+'|'+'|'.join(f"{v[k]:.7f}" for k in ('main','fm','sc','local','end_last','grip_last','gradient'))+'|' for v in p),
       '末端和夹爪项仅在到达零时刻的步上非零，表中以 20 个自洽样本为分母，未乘系数。自洽项含局部误差、0.5 倍末端项与 0.1 倍夹爪项。',
       '|轮次|前六维 MAE|前六维 MSE|夹爪 MAE|夹爪指令错误 / 640|在线距 C3 的 L2|EMA 距 C3 的 L2|\n|---|---|---|---|---|---|---|\n'+'\n'.join(
       f"|{v['epoch']}|{v['first6_l1']:.7f}|{v['first6_mse']:.7f}|{v['grip_l1']:.7f}|{v['grip_command_errors']}|{v['online']:.6f}|{v['ema']:.6f}|" for v in p),
       '### 门禁与归档',
       f"**G0、G1**　加载时核对 338 组别名，C3 重建与 R09 原生模型覆盖四套件、B4 的 4、3、1 个活跃槽。五步速度、逐步更新、反归一化动作和夹爪命令共 36 项逐位相同。在线参数与 EMA 各自独立。C3 训练探针也逐动作对齐。"
       "C6 对 24 个物理矩阵各合并一次，规范前向与干净进程原生加载结果逐位一致。推理进程拒绝读取训练标签。",
       '|模型|未合并与合并的物理动作最大绝对差|夹爪翻转数|合并矩阵相对 FP64 构造的最大绝对差|其余未改动张量条目|\n|---|---|---|---|---|\n'+'\n'.join(
       f"|{name}|{v['max_abs_physical']:.8g}|{v['grip_flips']}|{v['max_fp64_error']:.4g}|{v['unchanged']}|" for name,v in d.items()),
       f"**G2**　R09-C 第 3 轮探针显示的加权未来梯度比 {old['weighted_ratio']:.6f} 来自临时启用 F 回传的诊断。实际 C 的 h4 已 detach，辅助损失对策略的梯度为零。"
       "八卡三步逐项比较带头 C 与纯 LoRA 版本，主损失、梯度、裁剪、更新、EMA、优化器矩及随机流均一致。正式 DDP 与这三步隔离测试的策略更新也相同。",
       "**G3**　连续 12 步和第 6 步存盘、重建进程后再跑 6 步的 96 份逐 rank 记录完全相同，终态参数、优化器、EMA、采样与随机状态一致。"
       "在临时文件写入过程中强制中断后，旧断点仍可加载。正式训练前 12 步与门禁逐步记录一致。"
       "完整断点和 EMA 在同盘写入、同步、重读并原子发布。保留全局及追加步数每 500 步和轮末的快照。",
       f"**G4**　两模型、两噪声的自检与恢复凭证见 [G4](checks/G4.json)。训练及部署证据见 [G0](checks/G0.json)、[G1](checks/G1.json)、[G2](checks/G2.json)、[G3](checks/G3.json)、[C6 合并](checks/merge_C6.json)及[工程复核](checks/engineering.json)。",
       f"冻结基座 SHA256 为 `{BASE_SHA}`，C3 完整断点为 `{ROOTID['checkpoint']}`，原生 Min-Max 统计为 `{OFFICIAL_STATS_SHA}`。"
       "唯一新增正式部署文件为 [C6 合并 EMA](weights/C6_ep6_merged.pt)。另见[权重与断点校验](weights.sha256)、[实验清单](plans/manifest.json)、[源码审计](review/training_audit.md)、[环境](checks/environment.json)、[启动记录](logs/commands.jsonl)及[耗时日志](logs/execution.jsonl)。",
       '在本目录运行 `bash reproduce_commands.sh inspect` 查看进度，`resume` 从最新完整断点或未提交波次接续，`eval` 只处理已完成训练之后的评测链路，`verify` 从落盘结果重新核验并发布。']
    return '\n\n'.join(t)+'\n'
def finalize(cfg,rows,z):
    assert z['count']==6510 and z['valid']==3*SIZE and z['train_step']==13020
    assert len(z['probes'])==4 and read(C/'G4.json')['status']=='PASS'
    z['deployment']['C6']=verify_merge('C6')
    assert [p.name for p in STORE.glob('*.pt')]==['C6_ep6_merged.pt']
    z['sha256']['weights/C6_ep6_merged.pt']=z['deployment']['C6']['sha256']
    runs=[x for x in lines(LOG/'execution.jsonl') if x['label']=='TRAIN']
    assert runs and runs[-1]['rc']==0 and len([x for x in runs if x['rc']==0])==1
    for x in runs:
        assert x['program'][0]==os.environ['TRAIN'] and x['program'][-3:]==['src/train10.py','formal',str(OUT)]
        assert '--nproc_per_node=8' in x['program'] and x['env']['CUDA_VISIBLE_DEVICES'].split(',')==[y['visible'] for y in cfg['devices']]
    wall=sum(x['elapsed'] for x in runs)
    assert wall>=sum(float(r['sec']) for r in rows)
    z.update(epochs=epochs(rows),wall_s=wall,gpu_hours=8*wall/3600,started=runs[0]['started'],ended=runs[-1]['ended'],
             attempts=runs,world=8,manifest=digest(M),status='PASS')
    writecsv(R/'training.csv',z['epochs']);writecsv(R/'probes.csv',z['probes'])
    plots(rows,R/'training.png')
    write(OUT/'weights.sha256',''.join(f'{v}  {k}\n' for k,v in sorted(z['sha256'].items())))
    write(REV/'engineering.md',narrative(cfg,z))
    paths=['env.sh','reproduce_commands.sh','plans/identity.json','plans/manifest.json','plans/eval10.json','plans/stream.pt','plans/stream.json',
        'logs/train.csv','review/training_audit.md','review/engineering.md','results/training.csv','results/training.png','results/probes.csv','weights.sha256']
    paths+=[f'checks/{k}.json' for k in ['G0','G1','G2','G3','G4','train','merge_C6','environment','probe_ep3','probe_ep4','probe_ep5','probe_ep6']]
    paths+=[str(p.relative_to(OUT)) for p in sorted((OUT/'src').rglob('*.py'))]
    z['evidence']={k:digest(OUT/k) for k in paths}
    save(C/'engineering.json',z)
    print('PASS',z['train_step'],len(z['sha256']),'files',z['wall_s'],z['gpu_hours'])
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--live',action='store_true')
    inspect(ap.parse_args().live)
