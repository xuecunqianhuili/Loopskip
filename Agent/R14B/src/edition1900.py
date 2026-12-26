"""Only summarize complete verified groups in the revised R14B scope."""
from progress import *
import csv,io,math,hashlib,collections,statistics
A=D/'plans'
scope=read(A/'scope_1900.json')
order=['F150','P90-B','U90','F60','P42','F36','L30']
plans=read(A/'paths.json')
limit=datetime.datetime(2026,12,24,19,tzinfo=BJT).timestamp()
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def data(name):
    with (R/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def tab(cols,rows):
    def fmt(v):return '|'+'|'.join(map(str,v))+'|'
    return '\n'.join([fmt(cols),fmt(['---']+['---:']*(len(cols)-1)),*[fmt(v) for v in rows]])+'\n'
def status():
    t=time.time()
    audit=read(C/'rev_stats.json')
    assert audit['status']=='PASS' and set(audit['cases'])<=set(order)
    verified=read(C/'acceptance_1900.json',{})
    aa=verified.get('cases',[])
    assert set(aa)<=set(audit['cases']) and verified.get('scoped_closed')=='PASS'
    owners=read(RT/'owners.json',{})
    waves={};recent=[];sessions=[];row={}
    for k in order:
        files=list((D/'recordings'/k).glob('wave_???.json'))
        waves[k]=500 if k in ('F150','F36','L30') and k in aa else len(files)
        recent.extend(q.stat().st_mtime for q in files)
        sessions.extend(read(p) for p in (L/k).glob('formal/*/session.json'))
        if k in scope['priority']:row[k]=read(RT/f'status_{k}.json',{})
    active=[k for k in scope['priority'] if waves[k]<500]
    # A wave path has one committed inode, including after preemption. At a
    # transition use both groups until the new group has a full 15 min window.
    window=15
    count=sum(t-window*60<=v<=t for v in recent)
    if count<30:
        window=30
        count=sum(t-window*60<=v<=t for v in recent)
    rate=count*60/window
    assigned=sorted({int(g) for k,v in row.items() if k in active for g,state in v.get('running',{}).items() if state!='draining'})
    slots=len(assigned)
    history=[r for r in lines(L/'status.jsonl') if r.get('edition')=='1900' and
        t-window*60<=datetime.datetime.fromisoformat(r['beijing']).timestamp()<t and r.get('scoring_gpus')]
    recent_cards=statistics.mean(len(r['scoring_gpus']) for r in history) if history else slots
    # Apply scaling only for a persistent change. When the last few waves
    # drain there are no queued waves to which new cards could be added.
    project=rate
    if slots and recent_cards and active and waves[active[0]]<480:
        project=rate*slots/recent_cards
    eta={};est=t;tail_estimates={}
    for k in active:
        s=row[k]
        remain=500-waves[k]
        # Use warm launches from the same run for cold stage overhead, before first scored wave.
        g=[p for p in (L/'F60').glob('repeat*/*/session.json')]
        cold=sum(read(p)['net_s'] for p in g) if not (C/f'repeat_{k}.json').exists() else 0.
        if s.get('stage','').startswith('repeat'):
            cold=max(0,cold-s['net_s']-(sum(read(p)['net_s'] for p in (L/k).glob('repeatA/*/session.json')) if s['stage']=='repeatB' else 0))
        if remain<=12 and s.get('running'):
            devices=sum(isinstance(w,int) for w in s['running'].values())
            ended=sorted((p for p in (D/'recordings'/k).glob('wave_???.json') if t-1800<=p.stat().st_mtime<=t),key=lambda p:p.stat().st_mtime)
            if devices and ended:
                span=statistics.mean(read(p)['wave_s'] for p in ended[-20:])
                current=read(L/k/'formal'/s['attempt']/'session.json',{})
                starts=[a['start'] for a in current.get('assignments',[]) if a['wave'] in s['running'].values()]
                elapsed_in_wave=max(0,t-max(starts)) if starts else 0
                tail_estimates[k]=dict(workers=devices,recent_wave_s=span,active_elapsed_s=elapsed_in_wave)
                eta[k]=bj(t+max(15,math.ceil(remain/devices)*span-elapsed_in_wave))
                continue
        if project>0 and slots:
            est+=cold+remain*3600/project
            eta[k]=bj(est)
        else:eta[k]=None
    elapsed=time.time()-read(RT/'start.json')
    recent_data=lines(L/'capacity.jsonl')[-1]['devices']
    available=[int(k) for k in owners if int(k) in assigned or recent_data.get(k,{}).get('free',0)>=10800]
    ok=verified.get('status')=='PASS' and set(verified.get('cases',[]))==set(order)
    s=dict(task='R14B',edition='1900',start=read(RT/'start.json'),beijing=bj(),stage='修订范围验收通过' if ok else '闭环与复核',elapsed_s=elapsed,
        controller_pid=read(RT/'master.json')['pid'],controller=alive(read(RT/'master.json')['pid']),accepted=aa,episodes={k:4*v for k,v in waves.items()},
        formal_waves=waves,deferred=scope['defer'],progress={k:r for k,r in row.items() if k in active},device_owners=owners,devices=recent_data,eligible=list(map(int,available)),scoring_gpus=assigned,
        recent_window_minutes=window,recent_waves=count,recent_waves_h=rate,recent_episodes_h=rate*4,
        recent_mean_cards=recent_cards,projected_waves_h=project if active and slots else 0,tail_estimates=tail_estimates,
        scoring_eta_bjt=eta.get(active[-1]) if active else None,eta_by_case=eta,remaining_new=4*sum(500-waves[k] for k in active),
        new_episodes_on_disk=sum(waves[k]*4 for k in ['F60','P42','U90','P90-B']),remaining_by_case={k:4*(500-waves[k]) for k in active},
        manager_formal_s_sum=sum(g['net_s'] for g in sessions),worker_pool_wait_s_sum=sum(g['wait_s'] for g in sessions),
        queue_wait_s={k:row[k].get('wait_s',0) for k in row},verification='按组滚动，预计每组另需约 2–5 分钟，独立并行复核',
        failures=len(lines(L/'failures.jsonl')),exceptions=len(lines(L/'exceptions.jsonl')),plain_b1=(C/'bench_b1.json').exists(),bench=(C/'bench.json').exists(),
        timing_rounds={k:len(list((R/'bench_raw'/k).glob('round_*.json'))) for k in ('b1','profile1','profile4')},
        resume='bash reproduce_commands.sh resume',old_matrix_complete=False,queue=active)
    if ok:
        s['verification']='修订范围全量复核通过'
        finished=read(C/'completion_1900.json')
        if finished:
            s['completed_bjt']=finished['beijing']
            s['elapsed_s']=finished['epoch']-s['start']
        s['queue']=[]
    return s
def n(v):return f'{float(v):.2f}'
def pval(v):return f'{float(v):.4g}'
def report(st):
    stats={r['case']:r for r in data('summary') if r['case'] in st['accepted']}
    B={r['case']:r for r in data('b1')} if st['plain_b1'] else {}
    mods={(v['case'],v['module']):v for v in data('module_latency') if v['batch']=='1'} if st['bench'] else {}
    def mod(k,m):return n(mods[k,m]['mean_ms']) if (k,m) in mods else '待测'
    speed=lambda k:f"{float(B[k]['speed_vs_F150']):.3f}×"
    paths=lambda k:'+'.join(str(v) for v in plans[k]['depths'])
    tmain=[]
    for k in order:
        if k not in stats:continue
        s=stats[k]
        tmain.append([k,'R10F 复用' if k=='F150' else 'R14A 复用' if k in ('F36','L30') else '新跑',paths(k),f"{s['success']} ({n(s['success_pct'])}%)",*[s[x] for x in ('Spatial','Object','Goal','Long')],
            n(B[k]['mean_ms']),n(B[k]['p95_ms']),speed(k),mod(k,'action'),mod(k,'vision_with_vae'),n(s['episode_mean_s']),n(s['planning_mean_s'])])
    assert set(stats)==set(st['accepted'])
    title='北京时间 '+st['beijing']+f"　**已验收 {len(stats)}/7 组，共 {len(stats)*2000:,} 局、{len(stats)*40} 行任务计时**。按 [修订范围](plans/update_1900.md) 统计，原 S36 − P36 未执行。本版比较均为探索性。"
    if st['stage']=='修订范围验收通过':
        title+=' 其中 8,000 局新跑、6,000 局复用。原 13 组计划未执行完。'
    out=['# LooSkip R14B｜五步去噪与整轮分配',title,
       '每条路径 2,000 局，各套件 500 局。B1 为无插桩 120 轮实测，倍数相对同场 F150。动作和视觉含 VAE 来自**另一遍插桩回放**，不能相加还原 B1。上述时延以毫秒计。整局和累计规划以秒计，包含失败和超时。',
       tab(['路径','来源','逐步深度','总成功 /2000','Spatial','Object','Goal','Long','B1 均值','p95','倍数','动作','视觉含 VAE','整局','规划'],tmain)]
    current={(r['left'],r['right'],r['scope']):r for r in data('paired')}
    paired_time={(r['left'],r['right'],r['scope']):r for r in data('paired_time')}
    def diff(u):return f"{float(u['delta_pp']):+.2f} 个百分点"
    def desc(k):
        if k not in stats:return k+' 闭环待验收，B1 '+speed(k)
        return f"{k} 相对 F150 的总成功率变化 {diff(current[k,'F150','all'])}，Long {diff(current[k,'F150','Long'])}，同场 {speed(k)}"
    q1=desc('P90-B')+'，'+desc('U90')+'。'
    q2='同为 90 次调用，后段加深对均分的闭环差待两组收齐后判断。'
    q3='这两条路径都只改变整轮分配，现有证据无法证明状态路由收益。'
    if {'P90-B','U90'}<=stats.keys():
        v=current['P90-B','U90','all']
        u=current['P90-B','U90','Long']
        top=int(v['common_success'])+int(v['W'])+int(v['L'])
        q2=f"同为 90 次调用，后段加深相对均分总体 {diff(v)}，Long {diff(u)}，95% 配对区间依次为 [{n(v['ci_low_pp'])}, {n(v['ci_high_pp'])}] 和 [{n(u['ci_low_pp'])}, {n(u['ci_high_pp'])}] 个百分点。"
        q3=f"二者各自独胜 {v['W']} 和 {v['L']} 局，整局事后并集为 {top}/2,000，相对最佳固定路径的上限增量为 {min(int(v['W']),int(v['L']))} 局，只说明存在分歧，不能证明状态路由可学或轮内删块有效。"
    out+=['## 三句判断',q1+'\n\n'+q2+'\n\n'+q3]
    if 'P90-B' in stats:
        u=current['P90-B','F150','all'];long=current['P90-B','F150','Long']
        extra=float(stats['P90-B']['requests_per_episode'])-float(stats['F150']['requests_per_episode'])
        out+=['## 精度和速度的取舍',
          f"P90-B 使用 60% 的动作调用，单请求时延下降 {100*(1-float(B['P90-B']['mean_ms'])/float(B['F150']['mean_ms'])):.1f}%。相对全深五步净少 {abs(int(u['net']))} 局，其中 Long 净少 {abs(int(long['net']))} 局。每局平均请求次数变化 {extra:+.2f} 次。它与 F150 的 B4 分属不同批次，不能据整局差推断模型加速。",
          f"如果不限定五步，F60 在同场实测中比 P90-B 快 {float(B['P90-B']['mean_ms'])-float(B['F60']['mean_ms']):.2f} ms，成功数多 {int(stats['F60']['success'])-int(stats['P90-B']['success'])} 局。两条路径同时改变了 N、步长和深度，不作单因素归因。"]
    progress=[]
    for k in scope['priority']:
        if k in stats:continue
        stage=st['progress'].get(k,{}).get('stage','排队')
        if k=='P42' and k not in st['device_owners'].values():stage='已让卡，等待续波'
        if stage=='formal':stage='计分中'
        if st['formal_waves'][k]==500:stage='独立复核中'
        progress.append([k,paths(k),stage,st['formal_waves'][k],2000-st['episodes'][k],st['eta_by_case'].get(k) or '待复核'])
    if 'U90' in stats and 'P90-B' in stats:
        a=current['P90-B','U90','all'];z=current['P90-B','U90','Long']
        adv='后段加深的总体点估计更高' if int(a['net'])>0 else ('均分的总体点估计更高' if int(a['net'])<0 else '总体打平')
        gap=min(int(a['W']),int(a['L']))
        interpretation='本次探索性比较的总体区间包含零，不能断言一种分配稳定胜出。' if float(a['ci_low_pp'])<=0<=float(a['ci_high_pp']) else '本次总体区间不包含零，跨初噪复现仍待验证。'
        out+=[f"{adv}，净差 {int(a['net']):+d} 局，Long 净差 {int(z['net']):+d} 局。{interpretation}与最佳固定策略相比，整局二选一的事后上限为额外 {gap} 局（{gap/20:.2f} 个百分点）。没有证据说明当前观测能预测哪条路径胜出。若继续研究，优先在独立示范和独立初噪上核验分歧是否可预测。"]
        split=[(s,int(current['P90-B','U90',s]['net'])) for s in ('Spatial','Object','Goal','Long')]
        assert sum(i for _,i in split)==int(a['net'])
        out+=['后段加深相对均分在四套件的净胜局数为 '+ '、'.join(f'{s} {i:+d}' for s,i in split)+'。这两个五步方案每个物理核心块都调用 10 次，均未做轮内选择。']
        bound=read(A/'frozen.json')['targets']['Balanced'][1]
        note=''
        if all(float(B[k]['speed_vs_F150'])<bound and float(B[k]['speed_vs_F150_lo'])<bound<float(B[k]['speed_vs_F150_hi']) for k in ('P90-B','U90')):
            note=f'两条 90 次路径的平均加速比均低于 {bound}×，两者的同轮重抽区间都跨过该值，共享卡上的实测结果不足以保证达到这个速度目标。'
        out+=[f"U90 相对 F150 单请求时延下降 {100*(1-float(B['U90']['mean_ms'])/float(B['F150']['mean_ms'])):.1f}%，平均每局请求次数变化 {float(stats['U90']['requests_per_episode'])-float(stats['F150']['requests_per_episode']):+.2f} 次。{note}"]
        at=paired_time['P90-B','U90','all']
        out+=[f"在实际 B4 闭环中，P90-B 每局平均规划 {n(stats['P90-B']['requests_per_episode'])} 次，U90 为 {n(stats['U90']['requests_per_episode'])} 次。P90-B 减 U90 的整局均值差为 {float(at['all_episode_delta_s']):+.2f} 秒，在 {at['common_success']} 个共同成功初态上为 {float(at['common_episode_delta_s']):+.2f} 秒。共同成功时规划次数差 {float(at['common_requests_delta']):+.2f} 次，累计规划时间差 {float(at['common_planning_delta_s']):+.2f} 秒。两组分时段运行，负载和批内等待会影响整局差。"]
    if progress:
        out+=['## 正式波进度',tab(['路径','逐步深度','阶段','有效波 /500','余局','计分 ETA'],progress)]
        out+=[f"近 {st['recent_window_minutes']} 分钟去重提交 {st['recent_waves']} 波，折合 {st['recent_episodes_h']:.0f} 局/小时，当前 {len(st['scoring_gpus'])} 张卡在计分。ETA 按近期吞吐和在用卡数估计，另需约 2–5 分钟独立复核。切换组时窗口内可能包含前一组，末波与共享负载会改变 ETA。P42 累计排队 {st['queue_wait_s'].get('P42',0)/60:.1f} 分钟，含让卡。"]
    comps=[];times=[];union=[]
    for a,b in [('P90-B','U90'),('P90-B','F150'),('U90','F150'),('F60','F150')]:
        if not {a,b}<=stats.keys():continue
        for sub in ('all','Long'):
            v=current[a,b,sub];z=paired_time[a,b,sub]
            both=int(v['common_success']);w=int(v['W']);l=int(v['L'])
            comps.append([a+' − '+b,sub,v['n'],both,v['common_failure'],w,l,w-l,n(v['delta_pp']),f"[{n(v['ci_low_pp'])}, {n(v['ci_high_pp'])}]",pval(v['mcnemar_p'])])
            if b=='U90':union.append(f"{sub} 成功并集 {both+w+l}/{v['n']}，仅作整局二选一的事后上限。")
            times.append([a+' − '+b,sub,z['common_success'],n(z['common_episode_delta_s']),n(z['common_planning_delta_s']),n(z['common_requests_delta'])])
    out+=['## 探索性配对',tab(['左减右','范围','对数','共成','共败','W','L','净胜','百分点','95% 区间','双侧 p'],comps),
      ''.join(union)+' W 为仅左成功，L 为仅右成功。使用双侧精确 McNemar 和任务内成对重抽 10,000 次，统计种子 1420261224。按套件、任务、初态、稳定状态核对完整集合并校验首帧、波槽、初噪和协议。历史本体字段的重建限制见[复核说明](review/closed_loop.md)。未显著不能判等效，禁止以测试胜负作训练标签。',
      tab(['左减右','范围','共同成功','整局差 s','规划差 s','请求数差'],times),
      '[完整胜负](results/paired.csv) · [配对耗时及分母](results/paired_time.csv) · [逐任务耗时](results/per_task_time.csv) · [逐局索引](results/index.csv)']
    pair=next(x for x in data('b1_paired') if x['case']=='P90-B' and x['reference']=='U90')
    out+=['## 单请求与模块',
      f"同为五步，90 次相对 150 次削减 40% 动作块调用。P90-B 实测节省 {n(float(B['F150']['mean_ms'])-float(B['P90-B']['mean_ms']))} ms，U90 节省 {n(float(B['F150']['mean_ms'])-float(B['U90']['mean_ms']))} ms。P90-B 比 U90 省 {n(pair['saved_ms'])} ms，同轮重抽区间 [{n(pair['saved_lo_ms'])}, {n(pair['saved_hi_ms'])}] ms。两种分配暂未显示稳定速度差。", 
      '同卡同输入无插桩 B1，使用每任务初态 0、17、34，共 120 轮。每路预热至少 20 次，轮内交错、正逆交替。总均值之比与同轮重抽区间基于本次 A800 测量。保留共享卡慢样本。延迟不参与闭环计分。',
      tab(['路径','B1 均值 ms','p50','p95','倍数','倍数 95% 区间','动作 ms','视觉不含 VAE','VAE'],
       [[k,n(B[k]['mean_ms']),n(B[k]['p50_ms']),n(B[k]['p95_ms']),speed(k),f"[{float(B[k]['speed_vs_F150_lo']):.3f}, {float(B[k]['speed_vs_F150_hi']):.3f}]",mod(k,'action'),mod(k,'vision'),mod(k,'vae')] for k in order]),
      f"计时使用原控制器已启动的完整交错序列。设备 {read(C/'bench_b1.json')['uuid'][0]}，与其他进程共享。B1 模块已提交 {st['timing_rounds']['profile1']}/120 轮，B4 模块已提交 {st['timing_rounds']['profile4']}/48 轮。",
      '[同场请求](results/b1.csv) · [原始配对轮](results/b1_rounds.csv) · [分项定义](review/timing.md)']
    if st['bench']:
        shared=[read(f)['record']['probe'] for f in sorted((R/'bench_raw/b1').glob('round*.json'))]
        assert len(shared)==120
        procs=[len(p['sample']['pids']) for p in shared]
        load=[p['cpu_load'][0] for p in shared]
        overhead={v['case']:v for v in data('profile_overhead') if v['batch']=='1'}
        out+=[f"B1 轮前采样在同卡看到 {min(procs)}–{max(procs)} 个计算进程（含本次计时），主机一分钟负载中位数 {statistics.median(load):.1f}。主计时和模块计时分遍执行，插桩与共享负载变化都会影响差值。下表列插桩回放的互斥均值。动作专家含输入输出投影、起始块、核心与收尾块。视觉包含视觉预填和 K/V 准备，VAE 单列。各段占比用同一遍插桩总时长作分母。", 
          tab(['路径','输入传输','文本','VAE','视觉','本体条件','动作','求解分派','后处理','其他','插桩总计','比主计时'],
          [[k,*[mod(k,m) for m in ('input','text','vae','vision','conditioning','action','solver_dispatch','postprocess','other','total')],f"{float(overhead[k]['delta_pct']):+.1f}%"] for k in order[:5]]),
          '两条 90 次路径的动作专家仍是最大分项。与 F150 比较，动作段的减少和主请求耗时的减少方向一致。不能把两遍计时的毫秒差作严格加和，也不能据此把剩余开销全归给视觉。',
          '[模块时延](results/module_latency.csv) · [每步和各轮核心](results/action_steps.csv) · [计时扰动](results/profile_overhead.csv) · [时延分解](results/latency_decomposition.csv)']
    else:out+=['插桩回放独立运行，未复核的分项待补。']
    out+=['## B4 计分成本',tab(['路径','计分净 s','首末波 s','含排队墙钟 s','实局/h','请求/局','占位率'],
        [[k,n(v['net_execution_s']),n(v['full_elapsed_s']),n(v['manager_full_s']),n(v['episodes_per_hour']),n(v['requests_per_episode']),f"{100*float(v['padding_fraction']):.1f}%"] for k in order if k in stats for v in [stats[k]]]),
        'B4 分槽从稳定结束到本槽终止，排除后续占位。单请求延迟不从整批耗时折算，历史时段不作同场加速依据。F60 对 F150 仅比较全深两步与五步，包含时间网格和步长联动。另列的 F36、L30 是既有两步数据。', 
        '仅使用 F5 第 10,850 步合并 EMA、环境与动作初噪 42。H=E=8，视觉 Kv=4，每规划一次 30 层。N=5 用 d=0.2，N=2 用 d=0.5。未来视觉辅助监督只参与历史训练，本轮不能分离其贡献，也不能外推跨噪声鲁棒性。',
        '[原始计划](plans/frozen.json) · [确定性证据](review/paths.md) · [设备记录](results/wave_devices.csv) · [动态状态](STATUS.json)']
    if 'F60' in stats:
        base=float(B['F150']['mean_ms']);quick=float(B['F60']['mean_ms'])
        out+=[f"保持每步 30 层，把 N 从 5 降到 2，单请求节省 {base-quick:.2f} ms，降幅 {(base-quick)*100/base:.1f}%。F60 对 F150 的全量成功率变化 {diff(current['F60','F150','all'])}，Long {diff(current['F60','F150','Long'])}。这部分节省来自减少去噪步数及时间网格联动。"]
    out+=['[修订验收清单](plans/acceptance_1900.md) · [修订回执](checks/acceptance_1900.json) · [独立复核](checks/closed_1900.json) · [探索性比较与并集](results/paired_1900.csv) · [首版快照](review/first_1900/) · [复现说明](review/runbook.md)']
    return '\n\n'.join(out)+'\n'
def refresh():
    with (RT/'status.lock').open('a') as lk:
        fcntl.flock(lk,fcntl.LOCK_EX)
        st=status()
        write(D/'STATUS.json',st)
        with (L/'status.jsonl').open('a') as f:print(json.dumps(st,ensure_ascii=False),file=f)
        print(st['beijing'],st['accepted'],st['formal_waves'],st['queue'],flush=True)
        if st['plain_b1']:
            body=report(st)
            if time.time()<limit or not (D/'RETURN_1900.md').exists():write(D/'RETURN_1900.md',body)
            if st['stage']!='修订范围验收通过':write(D/'RETURN.md',body)
if __name__=='__main__':refresh()
