"""Final independent training ledger, deployment weight checks, and diagnostics."""
import csv,statistics,math,datetime as dt
from collections import defaultdict
from common import *
from lock09 import check,MAN
from state09 import verified,hashstate,validate,contract
from deploy09 import check_weights
import torch
def lines(p):
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
def rate(t):
    return t/200 if t<=200 else .55+.45*math.cos(math.pi*(t-200)/6310)
def validate_gates(cfg):
    gates=[read(C/f'G{j}.json') for j in range(5)]
    assert all(g['status']=='PASS' for g in gates)
    assert cfg['use_gradient_checkpointing'] is True and cfg['checkpoint_reentrant'] is False
    assert gates[0]['code']==cfg['code_signature']
    for name,h in gates[0]['sha256'].items():assert digest(C/f'{name}.json')==h
    assert gates[0]['signature']==cfg['future_signature']==read(C/'future_reencode.json')['signature']
    assert gates[1]['deploy']['labels_denied'] and set(gates[1]['train']['target_hashes'])=={'fm','sc','tau','d'}
    for arm in ['C','F']:
        r=gates[2]['arms'][arm]
        assert r['head_gradient']>0 and r['main_gradient']>0 and r['h4_shape']==[16,8,512]
        assert (r['future_gradient']>0 if arm=='F' else r['future_gradient']==0)
        assert set(r['layers'].values())=={16} and len(r['layers'])==24
    assert gates[3]['relative_l2']<=1e-4 and gates[3]['world']==cfg['world']
    seq=gates[3]['sequences']
    assert seq['only']==seq['C']==seq['C0']==seq['F0']
    for arm,d in gates[4]['groups'].items():
        assert d['interruption']['exitcode']==79
        root=Path(gates[4]['root'])/arm
        for rank in range(cfg['world']):
            hashes=d['traces'][str(rank)]
            for t in range(1,13):
                seq=[read(root/k/f'trace_{rank}_{t:02d}.json') for k in ['continuous','split']]
                assert seq[0]==seq[1] and canonical(seq[0])==hashes[t-1]
    return gates

def verify_group(arm,cfg,plan,lam):
    end=read(C/f'train_{arm}.json')
    assert end['status']=='PASS' and end['step']==6510 and end['world']==cfg['world']
    assert end['lambda_value']==lam
    rec=read(C/f'optimizer_{arm}_0.json')
    assert len(set(sum(rec['groups'],[])))==54 and list(map(len,rec['groups']))==[48,6]
    assert len(rec['Lora'])==24 and len({v['id'] for v in rec['Lora'].values()})==24
    targets={f'blocks.{j}.self_attn.{k}' for j in range(3,9) for k in 'qkvo'}
    assert set(rec['Lora'])==targets
    names={'policy.mot.mixtures.action.'+k+'.'+a for k in targets for a in 'AB'}
    assert set(rec['parameter_names'])==names|{f'head.{i}.{p}' for i in (0,1,3) for p in ['weight','bias']}
    assert end['frozen_sha256']==rec['frozen_sha256']
    with (LOG/f'train_{arm}.csv').open() as f:rows=list(csv.DictReader(f))
    assert len(rows)==6510
    for t,x in enumerate(rows,1):
        assert int(x['step'])==t and int(x['epoch'])==(t-1)//2170+1
        assert x['sample_sha256']==plan['step_sha256'][t-1]
        assert int(x['valid'])==(81 if t%2170==0 else 128)
        assert all(math.isfinite(float(v)) for k,v in x.items() if k!='sample_sha256')
        for k,p in [('lr_lora',5.e-5),('lr_head',3.e-4)]:
            assert math.isclose(float(x[k]),rate(t)*p,rel_tol=1.e-10)
        assert math.isclose(float(x['loss_total']),float(x['loss_main'])+lam*float(x['loss_future']),rel_tol=1.e-9)
    for j in range(3):
        ep=rows[2170*j:2170*(j+1)]
        assert sum(int(x['valid']) for x in ep)==277713 and sum(int(x['valid_aux']) for x in ep)==264017
    contract_=contract(arm)
    archive={}
    folder=OUT/'checkpoints'/arm
    for t in sorted(set(range(500,6511,500))|{2170,4340,6510}):
        ck=folder/f'step_{t:05d}.pt'
        v=verified(ck)
        validate(v,contract_,t)
        assert [len(x['state']) for x in v['optimizers']]==[48,6]
        for o in v['optimizers']:
            assert all(int(a['step'])==t for a in o['state'].values())
        archive[str(ck.relative_to(OUT))]=digest(ck)
        if t%2170==0:
            p=folder/f'ep{t//2170}_ema.pt'
            m=verified(p)
            assert m['step']==t and m['contract']==contract_ and hashstate(m['ema'])==hashstate(v['ema'])
            archive[str(p.relative_to(OUT))]=digest(p)
        del v
    assert hashstate(m['ema'])==end['ema_sha256']
    check_weights(arm)
    merge=read(C/f'merge_{arm}.json')
    assert merge['status']=='PASS' and merge['disabled_vs_removed_identical'] and merge['denied_labels']
    p=STORE/f'{arm}_ep3_merged.pt'
    assert digest(p)==merge['sha256']==read(p.with_suffix('.json'))['sha256']
    archive[str(p.relative_to(OUT))]=merge['sha256']
    return rows,archive,end
def draw(metrics):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig,axs=plt.subplots(3,2,figsize=(11,9),layout='constrained')
    for ax,(key,title) in zip(axs.flat,[('loss_main','R08 main loss'),('loss_future','Future change MSE'),
                                       ('grad_lora','LoRA gradient norm'),('grad_head','Head gradient norm'),
                                       ('lr_lora','LoRA learning rate'),('lr_head','Head learning rate')]):
        for arm,color in [('C','#007279'),('F','#bc4f14')]:
            y=[float(r[key]) for r in metrics[arm]]
            if key.startswith('lr'): xs=list(range(1,6511))
            else:
                xs=list(range(30,6511,30));y=[statistics.mean(y[x-30:x]) for x in xs]
            ax.plot(xs,y,color=color,label=arm,linewidth=1.3,linestyle='--' if arm=='F' else '-')
        for j in [2170,4340]:ax.axvline(j,color='#888888',alpha=.5,lw=.7)
        ax.set_title(title);ax.legend(frameon=False);ax.set_xlabel('Update')
    fig.suptitle('R09   |   30-update means, exact learning rates')
    path=OUT/'results/train_curves.png'
    fig.savefig(path,dpi=145);plt.close(fig)
def main():
    cfg=check()
    assert digest(BASE)==BASE_SHA and digest(STATS)==OFFICIAL_STATS_SHA
    gates=validate_gates(cfg)
    cal=read(C/'calibration.json')
    plan=read(OUT/'plans/sampler.json')
    assert [r['step'] for r in cal['rows']]==plan['calibration_steps'] and len(cal['rows'])==16
    lam=.1*statistics.median(r['g_main']/r['g_future'] for r in cal['rows'])
    assert lam==cal['lambda']
    metrics,ledger,ends={},{},{}
    for arm in ['C','F']:
        metrics[arm],files,ends[arm]=verify_group(arm,cfg,plan,lam)
        ledger.update(files)
    for a,b in zip(metrics['C'],metrics['F'],strict=True):
        assert all(a[k]==b[k] for k in ['step','sample_sha256','epoch','valid','valid_aux','lr_lora','lr_head'])
    assert ends['C']['frozen_sha256']==ends['F']['frozen_sha256']==gates[2]['frozen_sha256']
    for k in ['loss_main','loss_future','grad_head']:assert metrics['C'][0][k]==metrics['F'][0][k]
    draw(metrics)
    tmp=OUT/'runtime/weights.sha256'
    tmp.write_text(''.join(f'{v}  {k}\n' for k,v in sorted(ledger.items())))
    tmp.replace(OUT/'weights.sha256')
    cmds=lines(LOG/'execution.jsonl')
    hours={m:sum(x['elapsed']*len(x['ids']) for x in cmds if x['label']=='TRAIN_'+m)/3600 for m in ['C','F']}
    assert min(hours.values())>0
    stages=lines(LOG/'stages.jsonl')
    seconds=lambda row:dt.datetime.fromisoformat(row['utc']).timestamp()
    wait=sum(max(0,seconds(y)-seconds(x)) for x,y in zip(stages,stages[1:]) if x['stage'].startswith('WAITING_'))
    label=read(C/'future_cpu.json')
    eval_ids=[x['gpu'] for x in read(OUT/'plans/waves.json')['protocol']['topology']]
    reenc=read(C/'future_reencode.json')['elapsed']
    doc=['## 工程与训练复核','',
        f"训练设备为 {cfg['train_gpus']}，每卡每次更新累积 {cfg['accumulation']} 个 16 样本微批，全局 128。闭环设备为 {eval_ids}。"
        f"CPU 标签准备耗时 {label['prepare_seconds']:.1f} 秒，含既有缓存的核验与复用，首次池化用时 {label['pool_seconds']:.1f} 秒。"
        f"单卡重编码验收耗时 {reenc:.1f} 秒，折合 {reenc/3600:.4f} 卡时。控制器记录的资源等待共 {wait/3600:.3f} 小时。"
        "训练卡时按正式训练进程的墙钟乘设备数核算，含加载、探针和存盘。门禁和正式评测分开计时。",'',
        "按用户追加指令共享八张 A800，使用非重入激活检查点、BF16 AMP、TF32、SDPA、fused AdamW、批量梯度裁剪和批量 EMA。"
        "冻结视觉预填充每个微批只计算一次。R08 的动作与本体沿用原生 Min-Max，未来变化量只除以训练集通道 RMS，避免 Z-score 改变预定对照。"
        "独占 B1 与共享 B4 分开计时。",'',
        f"固定 λ 为 {lam:.9g}。全量 16 个批次的梯度范数与比值见 [标定表](checks/calibration.json)。"
        f"G3 的相对 L2 误差为 {gates[3]['relative_l2']:.4g}，上限 0.0001。G4 两组 12 步和 6+6 步逐 rank 复算一致。"
        "两组均从原始 EMA 与同一初始快照启动。每步的样本、主辅噪声、正步长分母选择和时间采样共 6,510 条摘要一致。",'',
        '|组|训练墙钟 h|训练卡时|步/秒|峰值 GiB|分支与合并动作最大绝对差|夹爪翻转数|',
        '|---|---|---|---|---|---|---|']
    for m in ('C','F'):
        merge=read(C/f'merge_{m}.json')
        err=max(v['max_abs'] for k,v in merge['unmerged_error'].items() if k.endswith('physical'))
        flips=sum(merge['unmerged_grip_flips'].values())
        wall=hours[m]/cfg['world']
        peak=max(float(x['peak_GiB']) for x in metrics[m])
        doc.append(f'|{m}|{wall:.3f}|{hours[m]:.3f}|{6510/(wall*3600):.3f}|{peak:.2f}|{err:.6g}|{flips}|')
    doc+=['','合并前后误差覆盖三次 B4 的全部槽，包括占位。正式前向仅使用已逐位对齐的合并模型。每个策略独立验证 24 个物理矩阵、两条加载别名和全部非目标权重。','',
          '|组|轮次|前六维 L1|前六维 MSE|夹爪命令错误 /640|预测变化 MSE|零变化 MSE|λg未来/g主|','|---|---|---|---|---|---|---|---|']
    for m in ['C','F']:
        for ep in range(4):
            probe=read(C/f'probe_{m}_ep{ep}.json')
            assert probe['indices']==read(R08/'checks/windows.json')['indices']
            n=probe['ema_actions']['N5'];first=n['first6']
            doc.append(f"|{m}|{ep}|{first['l1']:.6g}|{first['mse']:.6g}|{n['grip_command_errors']}|{probe['train_future_mse']:.6g}|{probe['zero_mse']:.6g}|{probe['gradient']['weighted_ratio']:.5g}|")
    doc+=['','固定 80 窗口的物理动作指标取 N5 EMA，未来误差和梯度比取训练态，仅作诊断。N2 诊断与逐维误差保存在 checks/probe_*.json。','',
          '![训练曲线](results/train_curves.png)','',
          '详见[源代码和训练路径](review/architecture.md)、[标签与时间对齐](review/data_audit.md)、[评测实现](review/eval_audit.md)、[统计复核](review/statistics.md)、[权重和全部断点](weights.sha256)、[实际执行命令](logs/commands.jsonl)与[复现入口](reproduce_commands.sh)。']
    (OUT/'review/engineering.md').write_text('\n'.join(doc)+'\n')
    save(C/'engineering.json',dict(status='PASS',gpu_hours=hours,wait_seconds=wait,source=digest(MAN),signature=cfg['code_signature'],
        sha256=ledger,lambda_value=lam,verified_steps=6510,training=ends,curves=digest(OUT/'results/train_curves.png'),
        gates={i:digest(C/f'G{i}.json') for i in range(5)},report=digest(OUT/'review/engineering.md')))
if __name__=='__main__':main()
