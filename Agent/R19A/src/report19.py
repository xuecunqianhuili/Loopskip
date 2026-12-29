from base19 import *
from rollup import *
from jobs19 import running
from coverage19 import tables
from devmetrics import measure_dev,render_dev
def progress(d,c):
    f=maybe(accepted(d,c))
    if f:
        check(f['status']=='ACCEPTED' and f['valid']==TOTAL[d] and f['weight_sha256']==model(d)['checkpoint_sha256'],c)
        return dict(done=f['valid'],reused=f['reused'],new=f['new'],successes=f['successes'],status='ACCEPTED')
    if d=='robocasa_gr1' and c=='F60':
        n=maybe(A/'gr1_render/verified.json').get('verified',0)
        extra=len(list((dest(d,c)/'rows').glob('*.json')))
        return dict(done=n+extra,reused=n,new=extra,status='RESUMING' if recovery.ready() else 'R13')
    n=4*len(list((A/'libero/waves'/c).glob('wave-*.json'))) if d=='libero' else len(list((dest(d,c)/'rows').glob('*.json')))
    return dict(done=n,new=n,reused=0,status='PARTIAL' if n else 'PENDING')
def refresh(pid,errors):
    r=read(A/'control/resources.json');jobs=running()
    paths={d:{c:progress(d,c) for c in CASES} for d in TOTAL}
    gr=maybe(GR/'STATUS.json');tw=maybe(TW/'STATUS.json');cfg=maybe(protocol('robotwin'))
    deps={d:{k:s.get(k) for k in ['controller','time','beijing','sig','sid','stage','phase','workers','verified','expected','episodes_per_hour','eta_s','why']} for d,s in [('robocasa_gr1',gr),('robotwin',tw)]}
    closed=gr.get('stage')=='PAUSED' or recovery.ready()
    deps['robocasa_gr1'].update(owner='R19A' if closed else 'R13B',closed_by_owner=recovery.ready())
    deps['robotwin'].update(domain_phase=tw.get('domain_phase'),owner='R13',split=SPLIT,manifest=cfg.get('source_manifest'),verified_scenes=cfg.get('verified_scenes',0))
    now_s=time.time()
    rates={}
    history=A/'control/timeline.jsonl'
    point=dict(t=now_s,counts={d:sum(x['new'] for x in paths[d].values()) for d in TOTAL})
    log(history,point)
    points=[json.loads(x) for x in history.read_text().splitlines() if x.strip()]
    for d in TOTAL:
        base=next((x for x in points if x['t']>=now_s-7200 and x['counts'][d]),None)
        rate=((point['counts'][d]-base['counts'][d])*3600/(now_s-base['t'])) if base and base['t']<now_s-1 else None
        left=sum(TOTAL[d]-x['done'] for c,x in paths[d].items() if closed or (d,c)!=('robocasa_gr1','F60'))
        rates[d]=dict(new_per_hour=rate,eta_s=left*3600/rate if rate else (0 if not left else None),remaining_local=left)
    try:rates['robotwin']=measure_dev(jobs,now_s)
    except Exception as exc:errors.append('Dev200 吞吐复核遇到异常 '+str(exc)[:180])
    for p in (A/'control/blocked').glob('*.json'):errors.append(f'{p.stem} 暂停，详见 {p.relative_to(A)}')
    idle=[g['id'] for g in r['devices'] if g['idle']]
    proto={d:maybe(protocol(d)).get('status') for d in TOTAL}
    lat={d:maybe(A/'latency'/d/'acceptance.json').get('status','PENDING') for d in TOTAL}
    blocked=errors.copy()
    if not idle and not jobs and not all(x=='ACCEPTED' for x in lat.values()):
        blocked.append('八卡均有在先作业或预约。新局和独占 B1 等待空卡。'+('首张空卡将先做 LIBERO 的 CUDA 对照。' if not (A/'checks/libero/gate.json').exists() else ''))
    if proto['robotwin']=='BLOCKED':blocked.append('Dev200 验签冲突，已停止该分支。'+str(cfg.get('reason','详见验签日志')))
    elif proto['robotwin']!='READY':blocked.append('RoboTwin-Dev200 等待 R13 发布并通过整份清单验签，旧全量队列已停派。')
    if deps['robocasa_gr1']['stage'] in ['BLOCKED','UNSTABLE']:blocked.append('GR1 原总控异常，停止该域计分。')
    reuse=sum(x['reused'] for v in paths.values() for x in v.values())
    new=sum(x['new'] for v in paths.values() for x in v.values())
    if closed and not recovery.ready():blocked.append('GR1 原总控已停，正在核对交接清单。')
    shared=paths['robocasa_gr1']['F60']['reused']
    accepted_count=sum(x['done'] for v in paths.values() for x in v.values() if x['status']=='ACCEPTED')
    baseline=paths['robocasa_gr1']['F60']['status']=='ACCEPTED'
    previous=reuse-shared
    new_target=GRAND_TOTAL-previous-(shared if closed else 1200)
    complete=all((A/'results'/d/'summary.json').exists() and lat[d]=='ACCEPTED' for d in TOTAL) and not errors and not jobs and accepted_count==GRAND_TOTAL and all((A/'handoff'/(d+'.E_F60.json')).is_file() for d in OLD)
    status=dict(pid=pid,heartbeat=now(),phase='COMPLETE' if complete else ('RUNNING' if jobs else 'WAITING'),progress=paths,denominators=TOTAL,protocols=proto,
        covered=reuse+new,reused=reuse,accepted_reuse=previous+(shared if baseline else 0),accepted_episodes=accepted_count,shared_verified=shared,new=new,new_target=new_target,remaining=GRAND_TOTAL-reuse-new,throughput=rates,eta_s={d:x['eta_s'] for d,x in rates.items()},latency=lat,dependencies=deps,
        gpu_uuids=[j['device']['uuid'] for j in jobs],borrowed=[j['device']['id'] for j in jobs if j['borrowed']],demand=0 if complete else 2,preferred=[7,6],idle=idle,
        jobs=jobs,devices=r['devices'],blockers=blocked)
    write(A/'STATUS.json',status)
    label=lambda d:'RoboTwin-Dev200' if d=='robotwin' else d
    lines=['# R19A 官方 LoopedWAM-E 跨基准 Block-Skip','',f"北京时间 {status['heartbeat']}。已验收复用 LIBERO {previous:,} 局，R13 修复版 GR1 已验签 {shared:,} 局，A 本轮新增 {new:,}/{new_target:,} 局。全表剩余 {GRAND_TOTAL-reuse-new:,}/{GRAND_TOTAL:,} 局。只有全量验收通过的路径显示成功率。",'',
       '|域|E-F60|E-U36|E-P42|E-BS2-42|独占 B1|','|---|---:|---:|---:|---:|---|']
    for d in TOTAL:
        def cell(x):
            return f"{x['done']:,}/{TOTAL[d]:,}"+(f" · {x['successes']/TOTAL[d]:.2%}" if x['status']=='ACCEPTED' else '')
        lines+=['|'+'|'.join([label(d)]+[cell(paths[d][c]) for c in CASES]+[lat[d]])+'|']
    lines+=['','**主比较为 BS2-42 减 P42。** 两者在两步中各累计调用每个共享块五次。分步深度和调用分配同时改变，无法单独识别互补约束的作用。']
    for d in TOTAL:
        score=maybe(A/'results'/d/'summary.json')
        timing=maybe(A/'latency'/d/'timing.json') if lat[d]=='ACCEPTED' else {}
        v=[]
        if score.get('status')=='COMPLETE':
            detail=score['overall']['comparisons']['P42']
            v+=[f"净胜 {detail['net']:+d} 局，差 {detail['delta_pp']:+.3f} 个百分点"]
        if timing.get('status')=='COMPLETE':
            v+=[f"平均 B1 延迟差 {timing['overall']['comparisons']['P42']['delta_ms']:+.3f} ms"]
        if v:lines+=['',d+' '+ '，'.join(v)+'。']
    if not complete:lines+=['尚未验收的比较不下结论。']
    lines+=['']+['- '+s for s in blocked]+['','进度和资源见 [STATUS.json](STATUS.json)，复用证据见 [R13_REUSE.md](R13_REUSE.md)，复跑入口见 [reproduce_commands.sh](reproduce_commands.sh)。',
       '','## 运行与接续','',f"总控 PID {pid}，当前 A 线作业 {len(jobs)} 个。每 75 秒复查 UUID、进程、锁与显存。吞吐取近两小时本轮新增量，首个有效间隔前不估算。"]
    for d in TOTAL:
        x=rates[d];speed=x['new_per_hour']
        lines+=['',f"### {label(d)}",'',f"协议 {proto[d]}。"+(f"本轮 {speed:.2f} 局/小时，预计剩余 {x['eta_s']/3600:.2f} 小时。" if speed else '暂无可外推的本轮吞吐。')]
        if d=='libero':
            lines+=['[两条已验收路径的逐套件明细](libero/README.md)中，Long 分别为 E-F60 的 461/500 和 E-U36 的 453/500。']
        if d=='robotwin':
            digest=(cfg.get('source_manifest') or {}).get('sha256')
            lines+=['[交接协议](handoff/robotwin.protocol.json)和[场景复核](robotwin/README.md)。仅接收 R13 生成的 dev200_v1。'+('清单 SHA256 为 '+digest+'。' if digest else '清单 SHA256 待 R13 发布。'),'',
                '每路 clean 与 randomized 各 100 局，按全部 100 组首个初态、第二个初态的顺序配对。优先交错 P42 和 BS2-42，随后补 E-F60、E-U36。研发子集的小差距仅作方向性信号，不能外推为官方全量成绩、等效证明或独立泛化结论。']
            if 'conditions' in x:lines.extend(render_dev(x))
        if d=='robocasa_gr1':
            hz=gr.get('episodes_per_hour');eta=gr.get('eta_s')
            info=(f"原总控报告 {hz:.1f} 局/小时，预计剩余 {eta/3600:.2f} 小时。" if hz and eta else '')
            lines+=['[渲染证据](gr1_render/RENDER.md)及[交接协议](handoff/robocasa_gr1.protocol.json)。'+(f"原总控已停，A 根据[逐局缺失清单](results/robocasa_gr1/coverage_live.json)接续 E-F60 剩余 {1200-paths[d]['F60']['done']} 局。" if closed else info)]
        for p in (A/'results'/d/'summary.md',A/'latency'/d/'timing.md',A/'results'/d/'decision.md'):
            if p.exists():lines+=['',p.read_text()]
    lines+=['',*tables(),'','[四路实跑核验](checks/verified.json)与 [B1 计时说明](latency/README.md)。CPU 验证使用真实输入，GR1 取官方演示首帧。计分前要求独立 CUDA 验证。','','## 口径','', '固定视觉 30 层，N=2，d=0.5，H=32，逐请求重新生成种子 42 的原生噪声。LIBERO 固定 B4，执行 10 步。RoboTwin 与 GR1 均为 B1，分别执行 24 和 12 步。四路的原生和显式对照见 checks/，计时原始样本在 latency/。历史 B4 及共享卡吞吐只用于资源规划。','', '成功率区间用任务与模式内逐局配对重抽，20,000 次，seed 42。双侧精确 McNemar 未显著不表示两条路径等效。静态路径结果不作 Router 或后训练因果解释。']
    write(A/'RETURN.md','\n'.join(lines)+'\n')
    if complete:write(A/'DONE.json',dict(time=now(),report=sha(A/'RETURN.md')))
