from base19 import *
def atomic_text(p,s):
    a=p.with_suffix('.md.tmp')
    with a.open('w') as fh:fh.write(s+'\n');fh.flush();os.fsync(fh.fileno())
    os.replace(a,p);flushdir(p.parent)
def usage(d,jobs):
    path=B/d/'logs/jobs.jsonl'
    rows=[json.loads(line) for line in path.open() if line.endswith('\n')] if path.is_file() else []
    known={r['job'] for r in rows}
    rows.extend(dict(x,seconds=time.time()-x['since'],gpu_hours=(time.time()-x['since'])*len(x['devices'])/3600)
                for x in jobs if x['job'] not in known)
    out={}
    for r in rows:
        if not r['devices']:continue
        z=out.setdefault(r['kind'],dict(starts=0,gpu_hours=0.,active_s=0.,start=r['start'],elapsed_s=0.))
        z['starts']+=1;z['gpu_hours']+=r['gpu_hours'];z['active_s']+=r['seconds']
        z['elapsed_s']=max(z['elapsed_s'],r['since']+r['seconds']-datetime.datetime.fromisoformat(z['start']).timestamp())
    return out
def score(rec):
    a=rec.get('verified',0);b=rec.get('expected')
    return f"{rec['successes']:,}/{b:,}（{rec['successes']/b:.2%}）" if rec.get('complete') else (f"已验 {a:,}/{b:,} 局" if b else '等待核验')
def fmt(x):
    if x is None:return '待实测'
    return f'{x:.4g}' if isinstance(x,float) else str(x)
def per_domain(d,base,active,ev,issues):
    import numpy as np
    root=B/d;run=root/'run';checks=root/'checks'
    jobs=[x for x in active if x['domain']==d and x['devices']]
    gpu=[g for job in jobs for g in job['devices']]
    pl=read(root/'plans/schedule.json');ms=pl['milestones']
    step=maybe(run/'progress.json',{})
    n=step.get('global_step',SWITCH)
    origin=pl['coverage'][str(SWITCH)]
    status=maybe(root/'review/progress.json',{})
    short=status.get('short',{});long=status.get('long',{})
    cmp=status.get('comparisons',{}).get('F3_minus_F10850',{})
    train=next((x for x in jobs if x['kind']=='train'),None)
    receipt=maybe(checks/'accept_train.json',{})
    merged=maybe(checks/'merge.json',{})
    coverage=pl['coverage'].get(str(n))
    if not coverage:
        positions=128*n;total=pl['windows']
        counts=np.load(root/'plans/cursors.npy',mmap_mode='r')[n]
        by_mode={}
        for label,num in zip(pl['stratum_order'],counts):
            mode='tabletop' if d=='robocasa_gr1' else ('randomized' if 'randomized' in label else 'clean')
            by_mode[mode]=by_mode.get(mode,0)+int(num)
        coverage=dict(positions=positions,epochs=positions/total,coverage=min(1.,positions/total),unique=min(positions,total),
           repeat_fraction=max(0,1-total/positions),episodes=origin['episodes'],full_passes=positions//total,mode_draws=by_mode)
    if receipt and cmp.get('status')=='COMPLETE':stage='ACCEPTED'
    elif merged:stage='EVALUATING' if jobs else 'WAITING_EVALUATION'
    elif n==ms[-1]:stage='EXPORT'
    elif train:stage='TRAINING' if step.get('job')==train['job'] else 'RESTORE_GATE'
    elif any('异常' in v or '退出码' in v for v in issues):stage='RETRY_PENDING'
    else:stage='WAITING_GPU'
    m=usage(d,jobs)
    speed=step.get('samples_s')
    uuids=[g['uuid'] for g in gpu]
    decode=maybe(run/'decode.json',{})
    pointer=None
    try:pointer=maybe(root/'checkpoints/latest.json')
    except Exception:issues.append('最新断点指针异常，等待恢复复核')
    checkpoints=[maybe(root/f'checkpoints/epoch_{i}.json') for i in [1,2,3]]
    sr=read(checks/'switch.json')
    gate=sorted(checks.glob('gate-*.json'),key=lambda f:f.stat().st_mtime)
    historical={}
    if d=='robotwin':
        recovery=OLD/d/'recovery'
        snap=maybe(recovery/'STATUS.json',{})
        historical={k:snap.get(k) for k in ('beijing','stage','phase','verified','sig','checks','controller','monitor','workers','why')}
        service=recovery/'logs/eval'/str(snap.get('sig'))/'services.jsonl'
        if service.exists():
            with service.open('rb') as fh:
                fh.seek(max(0,service.stat().st_size-32768))
                lines=[v for v in fh.readlines() if v.endswith(b'\n')]
                if lines:
                    try:
                        last=json.loads(lines[-1])
                        historical['last_service']={k:last.get(k) for k in ('finished','rc','kind','log','release','cell','episodes')}
                    except ValueError:pass
    doc=dict(**base,domain=d,stage=stage,history_controller=historical,progress=n,target=ms[-1],remaining_updates=ms[-1]-n,
        milestones=ms,permanent=checkpoints,latest=pointer or sr['latest'],S=128*n,M=pl['windows'],coverage=coverage,
        new_updates=n-SWITCH,training=step,throughput=speed,eta=step.get('eta_bjt') if train and step.get('job')==train['job'] else None,
        gpu_uuids=uuids,borrowed=[g['id'] for g in gpu if g['id']>=6],demand=0 if stage=='ACCEPTED' else (2 if n<ms[-1] else 1),
        jobs=jobs,decode=decode,additional_text=maybe(run/'text.json'),ahead=maybe(run/'ahead.json'),usage=m,
        gate=str(gate[-1]) if gate else None,issues=issues,short=short,long=long,protocol=status.get('protocol'),
        comparisons=status.get('comparisons'),official=status.get('official'),eval_eligibility=ev,merge=merged,
        accepted_training=bool(receipt),controller_pids=ev.get('F10850',{}).get('controller_pids',[]))
    write(root/'STATUS.json',doc)
    note='原签名 283 局已隔离。恢复签名独立计分。' if d=='robotwin' else '旧协议 622 / 1,200 仅作历史值。RGBA32F 协议需重评全部 1,200 局，禁用物理卡 2。'
    if historical and ev.get('F10850',{}).get('state')=='FOLLOW':
        last=historical.get('last_service',{})
        note+=f" 当前处于 {historical['phase']} / {historical['stage']}。"
        if last.get('release'):note+=f" 最近一次服务退出原因为 {last['release']}。"
    perf=(f"本进程速率 {speed:.3f} 样本/秒，预计终点 {fmt(doc['eta'])}。主损失 {fmt(step.get('main'))}，辅助损失 {fmt(step.get('future'))}，有效标签率 {step['valid_fraction']:.2%}。" if speed else "正式训练尚未产生新步，暂无吞吐或 ETA。")
    reason='，'.join(issues) or ('尚无可分配的空闲 GPU' if stage=='WAITING_GPU' else stage)
    rows=[f'# R19B · {d} · {stage}',f"北京时间 {base['heartbeat']}。总控 PID {base['pid']}。{reason}。",'',
        '|R13B 复用|本轮有效新增|已验收|进行中或待办|','|---|---|---|---|',
        f"|10,850 步，1,388,800 个位置|{n-SWITCH:,} 次更新|完整切换状态、CPU 恢复、采样计划、缓存{('、终点训练和重载' if receipt else '')}|余 {ms[-1]-n:,} 步，短训{score(short)}，终点{score(long)}|",
        '',note,'',f"正式 GPU 门禁 {len(gate)} 次通过。终点合并与重载{'已通过' if merged else '尚未通过验收'}。本轮占卡 {len(gpu)} 张，累计 {sum(v['gpu_hours'] for v in m.values()):.3f} GPU 小时。显存、进程和用卡分项见 [STATUS.json](STATUS.json)。",
        '',f"当前有效步 {n:,}，S / M 为 {128*n:,} / {pl['windows']:,}，等效 {coverage['epochs']:.8f} epoch。唯一覆盖 {coverage['coverage']:.6%}，重复率 {coverage['repeat_fraction']:.6%}，已访问 {coverage['episodes']:,} 条轨迹，完整遍历 {coverage['full_passes']} 次。",
        '',perf+f"CPU 解码已准备至零基批次 {decode.get('latest')}。",
        '', '## 固定轨迹与证据','',
        'GBS 128。保留 AdamW 矩、冻结的 λ、逐通道 RMS 和 LoRA EMA。原调度末值经 500 次有效更新升至原峰一半，再单次余弦衰减。只导出第三个里程碑的 EMA，用官方加载器冷启动复核。没有独立开发集，训练探针只用于数值诊断。','',
        '|累计 epoch|全局步|完整断点与 EMA|探针|','|---|---|---|---|']
    for j,z in enumerate(ms):
        link=f'[索引](checkpoints/epoch_{j+1}.json)' if checkpoints[j] else '待到达'
        probe=f'[训练探针](checks/probe_{z:06}.json)' if (checks/f'probe_{z:06}.json').exists() else '待测'
        rows.append(f'|{j+1}|{z:,}|{link}|{probe}|')
    if cmp.get('status')=='COMPLETE':
        rows+=['',f"全深 3 epoch 相对 F10850 的胜负为 {cmp['W']}/{cmp['L']}，净 {cmp['net']:+d} 局，差 {cmp['delta_pp']:+.3f} 个百分点，95% 区间 {cmp['ci95_pp']}，双侧精确 McNemar p={cmp['exact_mcnemar_two_sided_p']:.5g}。"]
    for z in [SWITCH+1,SWITCH+100,*ms]:
        q=maybe(checks/f'update_{z:06}.json')
        if not q or n<z:continue
        rows.extend(['',f"[第 {z:,} 步](checks/update_{z:06}.json) 主损失 {q['main']:.6g}，辅助项 {q['future']:.6g}，有效标签 {q['n_future']}/128。主、辅、头梯度范数为 {q['g_main']:.5g}、{q['g_future']:.5g}、{q['g_head']:.5g}。LR {q['lr']}，{q['samples_s']:.3f} 样本/秒，预取和编码等待 {q['last_100_wait_fraction']:.2%}，峰值保留显存 {max(a['reserved_mib'] for a in q['devices'])} MiB，训练 ETA {q['eta_bjt']}。"])
    rows+=['','[切换验签](checks/switch.json) · [学习率](checks/lr.json) · [采样与覆盖](plans/README.md) · [CPU 副本检查](checks/cpu_restore.json) · [断点故障注入](checks/test_storage.json) · [正式评测与配对](review/evaluation.md) · [复跑入口](reproduce_commands.sh)',
       '', '主比较固定为 3 epoch EMA 减 F10850。学习率日程也有变化，不能把差异全部归因于 epoch。没有单独关闭未来监督的对照，不能据此估计其独立效果。官方 E 仅接受 A 的同协议交接。']
    atomic_text(root/'RETURN.md','\n'.join(rows))
    return doc
def publish(rows,active,evals,issues,reserved):
    base=dict(heartbeat=stamp(),pid=read(CONTROL/'pid.json')['pid'])
    docs={}
    out=['# R19B · 未来视觉监督 LoRA 续训',f"北京时间 {base['heartbeat']}。总控 PID {base['pid']}。仅累计 3 epoch EMA 进入长训正式闭环。",'',
         '|域|R13B 复用|新增有效步|累计步 / 终点|F10850|3 epoch|状态|','|---|---|---|---|---|---|---|']
    for d in DOMAINS:
        try:
            a=docs[d]=per_domain(d,base,active,evals[d],issues[d])
            out.append(f"|[{d}]({d}/RETURN.md)|10,850|{a['new_updates']:,}|{a['progress']:,} / {a['target']:,}|{score(a['short'])}|{score(a['long'])}|{a['stage']}|")
        except Exception:traceback.print_exc();issues[d].append('报告生成异常')
    devices=[g for j in active for g in j['devices']]
    ids=[g['id'] for g in devices]
    idle=[g['id'] for g in rows if g['idle']]
    top=dict(**base,preferred=[0,1,2,3,4,5],demand=sum(a['demand'] for a in docs.values()),borrowed=[i for i in ids if i>=6],
      gpu_uuids=[g['uuid'] for g in devices],idle=idle,peer_priority=reserved,issues=issues,controllers=active,devices=rows,
      progress={d:{k:q[k] for k in ['stage','progress','target','new_updates','throughput','eta','milestones','short','long','usage','comparisons','controller_pids']} for d,q in docs.items()})
    top['accepted']=len(docs)==2 and all(a['stage']=='ACCEPTED' for a in docs.values())
    top['throughput']={d:a['throughput'] for d,a in docs.items()}
    top['eta']={d:a['eta'] for d,a in docs.items()}
    write(B/'STATUS.json',top)
    checkpoint_events=[]
    for d,a in docs.items():
        n=a['progress']
        for boundary in [SWITCH+1,SWITCH+100,*a['milestones']]:
            evidence=B/d/'checks'/f'update_{boundary:06}.json'
            if n>=boundary and evidence.exists():checkpoint_events.append([d,boundary,sha(evidence)])
    event=dict(stages={d:a['stage'] for d,a in docs.items()},updates=checkpoint_events,gpu=ids,
       score={d:[a[q].get('verified') for q in ['short','long']] for d,a in docs.items()},accepted=top['accepted'])
    if event!=maybe(CONTROL/'last_change.json'):
        log(B/'logs/changes.jsonl',dict(**event,time=stamp()))
        write(CONTROL/'last_change.json',event)
    out+=['',f"B 已分配 {len(ids)} 张卡，现场空卡 {len(idle)} 张。A 优先卡为 {reserved or '无'}。总控会复查 GPU 进程、显存、预约和 UUID 锁。两域首批、采样全前缀、恢复副本和断点保留逻辑已在 CPU 验证。"]
    for d,a in docs.items():
        cmp=(a['comparisons'] or {}).get('F3_minus_F10850',{})
        timing=f"正式训练吞吐 {a['throughput']:.3f} 样本/秒，ETA {fmt(a['eta'])}。" if a['throughput'] else "尚无新增正式更新或训练 ETA。"
        out+=['',f"**{d}**　"+('，'.join(a['issues']) or a['stage'])+"。"+timing]
        if cmp.get('status')=='COMPLETE':
            out.append(f"[配对结果]({d}/review/evaluation.md)　W/L {cmp['W']}/{cmp['L']}，净 {cmp['net']} 局，差 {cmp['delta_pp']:+.3f} 个百分点，95% 区间 {cmp['ci95_pp']} 个百分点，双侧精确 McNemar p={cmp['exact_mcnemar_two_sided_p']:.5g}。")
        else:out.append(f"尚无同协议全量配对结论。[逐局核验与缺口]({d}/review/evaluation.md)。")
    out+=['','GR1 新渲染协议排除旧 622 / 1,200，须完整重评。RoboTwin 原 283 局隔离，R13B 恢复总控存活时只读跟踪。仅从 A 的 handoff 读取官方 E 对照。续训同时改变学习率日程，也没有单独关掉未来监督的对照。',
          '', '[首报](R13_REUSE.md) · [资源与状态](STATUS.json) · [执行与恢复说明](RUNBOOK.md) · [恢复和汇总](reproduce_commands.sh)']
    atomic_text(B/'RETURN.md','\n'.join(out))
