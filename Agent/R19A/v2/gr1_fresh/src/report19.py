from base19 import *
from rollup import dest,accepted,protocol
from resources19 import memory,eligible,BFILE,required,cooled
from jobs19 import CONTROL
from progress19 import metrics,seconds,G,T,physical_hours
from sharing19 import sharing_reason
LABEL={T:'RoboTwin-Dev200',G:'RoboCasa-GR1'}
def hours(v):
    return f'{v/3600:.2f} 小时' if v is not None else '待测'
def publish_done():
    marker=A/'DONE.json'
    receipt=read(marker)
    for key,path in [('verification','checks/final.json'),('status','STATUS.json'),('report','RETURN.md')]:
        check(receipt[key]==sha(A/path),'completed file changed '+path)
    write(PARENT/'DONE.json',dict(fresh=sha(marker),campaign=str(A),time=receipt['time']),seal=True)
def refresh(pid,devices,live,errors):
    if (A/'DONE.json').is_file():
        check(not live and not errors,'inconsistent completion')
        return publish_done()
    progress={}
    from recovery19 import resumed
    check(not any(resumed(G,c) for c in CASES),'fresh scores only')
    reuse=0
    for d in [G]:
        progress[d]={}
        for c in CASES:
            a=maybe(accepted(d,c))
            old=reuse if (d,c)==(G,'F60') else 0
            n=len(list((dest(d,c)/'rows').glob('*.json')))
            x=progress[d][c]=dict(done=old+n,reused=old,new=n,denominator=TOTAL[d],status='INCOMPLETE')
            if a:
                check(a['valid']==n+old==TOTAL[d] and a['status']=='ACCEPTED','coverage')
                x.update(status='ACCEPTED',successes=a['successes'])
    failures=sorted((CONTROL/'blocked').glob(G+'-*.json'))
    for p in failures:
        rec=read(p)
        errors.append(str(p.relative_to(A))+' '+rec.get('failure_category','review')+' '+str(rec.get('log','')))
    paused=signed(CONTROL/'paused_tw/snapshot.json')
    expert=dict(status='PAUSED_BY_USER',signed=paused['signed'],finished=paused['finished'],auto_resume=False)
    t=time.time()
    jobs=[dict(**x,release='current '+x['job']['stage']+' shard ends') for x in live]
    lat={d:maybe(A/'latency'/d/'acceptance.json').get('status','PENDING') for d in [G]}
    new=sum(x['new'] for v in progress.values() for x in v.values())
    ready=[];waiting={};deficit={}
    for d in [G]:
        stage=('probe' if (CONTROL/'probe_requested').exists() else 'expert') if d==T and not (TW/'READY.json').exists() else ('score' if (A/'checks'/d/'gate.json').exists() else 'gate')
        if all(accepted(d,c).is_file() for c in CASES):stage='timing'
        unavailable=any(p.stem in (d+'-'+stage,d+'-integrity') for p in failures)
        if not unavailable and (stage!='timing' or lat[d]!='ACCEPTED'):ready.append(d+'-'+stage)
        req=dict(domain=d,stage=stage,remote=stage=='score')
        waiting[d]=d+'-'+stage in ready and not any(x['job']['domain']==d for x in live) and not any(eligible(g,req) for g in devices)
        deficit[d]=[dict(id=g['id'],missing_mib=max(0,required(req,g)-g['free_mib']),required_mib=required(req,g),cooldown=not cooled(g),reserved=g['reserved'],blocked_by_lease=bool(g['locks']),excluded=d==G and g['id']==2) for g in devices]
    rates,latest=metrics([x for x in live if x.get('campaign')=='gr1_fresh'],t,waiting)
    for j in live:
        if j['job']['stage']=='timing':
            for p in (A/'latency/attempts'/j['job']['domain']).glob('*/*.jsonl'):
                if p.stem in ('plain','replay'):latest=max(latest,p.stat().st_mtime)
    stalled_domains={d:r['no_progress_s'] for d,r in rates.items() if r['stalled']}
    stalled=bool(stalled_domains)
    peer=maybe(BFILE)
    note=[]
    for d,seconds_since in stalled_domains.items():
        note.append(LABEL[d]+f' 距该域上次提交或可验证进展已 {seconds_since/60:.1f} 分钟。')


    report_only=(CONTROL/'STOP').is_file() and new==4800 and not live and lat[G]!='ACCEPTED'
    if report_only:
        ready.clear()
        waiting[G]=False
        note.append('用户要求仅离线验收，已停止派发。独占 B1 缺测。最终科研报告见 Agent/R19A/RETURN.md。')
    elif any(v!='ACCEPTED' for v in lat.values()):note.append('B1 单独排队，须已验签输入齐全且同一物理卡独占。')
    for d in [G]:
        if waiting[d]:note.append('独占 B1 等待空卡，已释放所有闭环资源。' if new==4800 else LABEL[d]+' 暂无满足显存及锁条件的物理卡。')
    complete=all((A/'results'/d/'acceptance.json').exists() and lat[d]=='ACCEPTED' for d in [G]) and not live and not errors and new==4800
    if complete:
        try:
            # Reread all raw evidence in the same read-only, zero-GPU process used for an external audit.
            proc=subprocess.run([os.sys.executable,'-B','src/verify19.py'],env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),capture_output=True,text=True)
            check(proc.returncode==0,proc.stderr[-1200:])
            report=json.loads(proc.stdout)
            check(report['status']=='PASS' and set(report['domains'])=={G},'GR1 final release')
            for domain,n in [(G,1200)]:
                r=report['domains'][domain]
                check(r['closed_loop']==r['joint']==r['timing']=='ACCEPTED' and r['new']==4800 and
                      r['accepted']==CASES and not r['next_missing'] and
                      r['committed']==dict.fromkeys(CASES,n) and r['paired_BS2']==dict.fromkeys(CASES[:-1],n),'final full pairing')
            write(A/'checks/final.json',report)
        except Exception as exc:
            complete=False
            errors.append('最终只读复核未通过 '+str(exc))
            write(A/'logs/final_error.json',dict(time=now(),error=str(exc)))
    unique_hours=physical_hours(live,t)
    share_info={}
    for g in devices:
        if any(r['owner']=='R19B' for r in g['jobs']):
            share_info[str(g['id'])]=dict(uuid=g['uuid'],free_mib=g['free_mib'],
                gr1=sharing_reason(g,dict(domain=G,stage='score')),expert=sharing_reason(g,dict(domain=T,stage='expert')))
    roles={}
    for f in (BFILE.parent/'control').glob('*.active'):
        try:b=read(f)
        except FileNotFoundError:continue
        for g in b.get('devices',[]):roles.setdefault(str(g['id']),[]).append(dict(domain=b['domain'],role=b['kind'],pid=b['pid']))
    st=dict(pid=pid,peer_jobs=roles,paused={'robotwin':expert},heartbeat=now(),phase='ACCEPTED' if complete else 'RUNNING' if live else 'WAITING',scope=read(CONTROL/'GR1_ONLY.json'),minimum_gpus=1,minimum_cards=1,ready_tasks=ready,
        demand=0 if complete else len(devices) if ready else 0,gpu_uuids=sorted({x['device']['uuid'] for x in live}),physical_limit=8,shared_with_B=sorted({x['device']['uuid'] for x in live if x['job'].get('with_B')}),shared_with_A=[x['device']['id'] for x in live if x['job'].get('with_A')],borrowed=[x['device']['id'] for x in live if x['borrowed']],
        next_release='当前专家组、门禁或闭环分片提交即释放。无整组退出时间承诺。',devices=devices,jobs=jobs,
        required_mib=dict(resident_probe=21000,resident_score=19200,robocasa_gr1_gate=11300,robocasa_gr1=10000,additional_lane=2300,text=16200,b1='exclusive'),
        progress=progress,reused=reuse,pending_reconfirmation=0,new=new,remaining=4800-reuse-new,scheduled_remaining=4800-new,latency=lat,blockers=errors+note,
        resources=rates,deficit=deficit,eta_s={d:rates[d]['eta_s'] for d in [G]},gpu_hours=sum(unique_hours.values()),per_uuid_hours=unique_hours,job_hours=sum(x['gpu_hours'] for x in rates.values()),shared_admission=share_info,
        no_progress_s=max(0,t-latest),stalled_domains=stalled_domains,stalled=stalled,peer_release=peer.get('next_release'),peer_gpu_uuids=peer.get('gpu_uuids',[]))
    st['shared_with_B']=sorted(set(st['shared_with_B'])|{g['uuid'] for g in devices if g['uuid'] in st['gpu_uuids'] and any(x['owner']=='R19B' for x in g['jobs'])})
    st['domain_status']={d:('BLOCKED' if any(p.name.startswith(d+'-integrity') for p in failures)
        else 'ACCEPTED' if (A/'results'/d/'acceptance.json').exists() else 'RUNNING' if any(j['job']['domain']==d for j in live)
        else 'BLOCKED' if any(p.name.startswith(d+'-') for p in failures) else 'QUEUED') for d in [G]}
    st['inspection_interval_s']=1200
    st['adaptive']=maybe(CONTROL/'adaptive.json')
    st['packing']=maybe(CONTROL/'packing.json')
    for row in st['deficit'][G]:
        net=st['adaptive'].get('devices',{}).get(str(row['id']),{}).get('head')
        row.update(net_free_mib=net,net_missing_mib=max(0,row['required_mib']-net) if net is not None else None)
    st['closed_loop']='ACCEPTED' if (A/'results'/G/'closed_loop.acceptance.json').exists() else 'INCOMPLETE'
    if st['closed_loop']=='ACCEPTED' and not complete and not errors:
        st['domain_status'][G]='CLOSED_LOOP_ACCEPTED'
        if lat[G]!='ACCEPTED':
            live_b1=any(r['job']['stage'] in ('timing','placement') for r in live)
            st['phase']='CLOSED_LOOP_ACCEPTED_B1_RUNNING' if live_b1 else 'CLOSED_LOOP_ACCEPTED_B1_QUEUED'
            st['demand']=1
            st['eta_s'][G]=0
    st['score_root']=str(A/'results'/G)
    if report_only and st['closed_loop']=='ACCEPTED' and not errors:
        st.update(phase='CLOSED_LOOP_ACCEPTED_B1_UNMEASURED',demand=0,minimum_gpus=0,minimum_cards=0)
    st['share_ready']=True
    st['recent_20m']=__import__('inspect19').recent(G,t,1200)
    st['next_release']='GR1 当前评测分片的最后一局原子提交，显存压力优先退让最新并发。'
    st['total']=4800
    recent=st['recent_20m']
    st['last_20m_eta_h']=st['remaining']/recent['episodes_h'] if recent['episodes_h'] and t-maybe(CONTROL/'RELEASE.json').get('data',{}).get('unix',t)>=1200 else None
    st['campaign']='gr1_fresh'
    st['root']=str(A)
    st['score_release']=maybe(CONTROL/'RELEASE.json').get('data',{})
    if not st['score_release']:
        st['phase']='OPTIMIZING'
        st['ready_tasks']=['GR1 preflight only']
        st['stalled_domains']={}
        st['stalled']=False
    write(A/'STATUS.json',st)
    write(PARENT/'STATUS.json',st)
    import inspect19
    inspect19.inspect_now(st,t)
    if stalled:
        last=maybe(CONTROL/'stall.json')
        if t-last.get('t',0)>900 or set(stalled_domains)!=set(last.get('domains',{})):
            event=dict(t=t,heartbeat=now(),domains=stalled_domains,idle_s=max(stalled_domains.values()),free_mib=[g['free_mib'] for g in devices],deficit=deficit,
                       blockers=note+errors,next_jobs=ready,peer_release=st['peer_release'])
            write(CONTROL/'stall.json',event);log(A/'logs/stalls.jsonl',event)
    r=rates[G];last=st['recent_20m']
    lines=['# R19A · RoboCasa-GR1 官方 LoopedWAM-E','',
        f"北京时间 {now()}。已提交 {reuse+new:,}/4,800 局，复用 {reuse} 局，本轮新增 {new:,} 局。剩余 {4800-reuse-new:,} 局。主比较已配对 {r['paired_BS2']['P42']}/1,200。",'',
        '|路径|完成|本轮新增|与 BS2-42 配齐|验收|','|---|---:|---:|---:|---|']
    for c in ['P42','BS2-42','F60','U36']:
        item=progress[G][c];pairs=r['paired_BS2'].get(c,'—')
        state=f"成功 {item['successes']}/1200" if 'successes' in item else '进行中' if item['done'] else '待启动'
        lines+=[f"|{c}|{item['done']}/1200|{item['new']}|{pairs}|{state}|"]
    if (A/'checks/primary_pair.json').is_file() and st['closed_loop']!='ACCEPTED':
        doc=signed(A/'checks/primary_pair.json')
        if (doc['protocol']==sha(protocol(G)) and doc['coverage']['matched']==1200 and
            doc['receipts']=={c:sha(accepted(G,c)) for c in ('P42','BS2-42')}):
            z=doc['overall']['comparisons']['P42']
            lo,hi=z['ci95_pp']
            lines+=['',f"[主比较已配齐](checks/primary_pair.json)。BS2-42 对 P42 独胜 {z['W']} 局，独负 {z['L']} 局，净胜 {z['net']} 局。成功率差 {z['delta_pp']:+.2f} 个百分点，95% 区间 [{lo:.2f}, {hi:.2f}]，双侧精确 McNemar p={z['p_exact']:.3f}。区间跨零，尚不能确认优势。"]
    if r.get('closure_wall'):
        a=r['closure_wall']
        def duration(value):
            h,rem=divmod(round(value),3600)
            m,s=divmod(rem,60)
            return f"{h} 小时 {m} 分 {s} 秒"
        closure_time=(f"从正式开跑至最后一局结束用时 **{duration(a['elapsed_s'])}**，全程平均 {a['episodes_h']:.1f} 局/小时。按全程吞吐折合每 1,200 局 {duration(a['equivalent_1200_s'])}。四路交错运行，没有单独测量单路全量墙钟。"
                      f"每局含建场及初始化平均 {a['episode_mean_s']:.1f} 秒，中位数 {a['episode_median_s']:.1f} 秒。实跑 {a['control_steps']:,} 个控制步和 {a['plans']:,} 次规划。")
    else:
        closure_time=f"最近 20 分钟实交 {last['commits']} 局，折合 {last['episodes_h']:.1f} 局/小时、{last['steps_s']:.2f} 个控制步/秒、{last['queries_s']:.2f} 次规划/秒。近两小时 {seconds(r['episodes_h'])} 局/小时，按此估计剩余 {hours(r['eta_s'])}。并发调整及任务差异会影响外推。"
    lines+=['',closure_time,'',
        f"唯一总控 PID {pid}，{len(st['gpu_uuids'])} 张物理卡，{r['active_services']} 个正式服务，{r['active_environments']} 个闭环环境。GR1 按 UUID 去重累计 {st['gpu_hours']:.2f} 卡时。",'']
    if not (CONTROL/'window20.json').exists():
        from window19 import save
        save(st,t)
    if st['closed_loop']=='ACCEPTED':
        lines.append('四路闭环均已验收。'+('独占 B1 已验收。' if lat[G]=='ACCEPTED' else '独占 B1 未测，按要求不再追加实验。' if report_only else '独占 B1 另行计时，暂不报告延迟或加速比。'))
        if lat[G]!='ACCEPTED':
            results=read(A/'results'/G/'summary.json')['overall']['comparisons']
            if all(v['ci95_pp'][0]<=0<=v['ci95_pp'][1] and v['p_exact']>=.05 for v in results.values()):
                p=results['P42']
                lines+=['',f"BS2-42 对 P42 独胜 {p['W']} 局，独负 {p['L']} 局，成功率差 {p['delta_pp']:+.2f} 个百分点，95% 区间 [{p['ci95_pp'][0]:+.2f}, {p['ci95_pp'][1]:+.2f}]，双侧精确 McNemar p={p['p_exact']:.3f}。"
                        f"相对 U36 和 F60 分别为 {results['U36']['delta_pp']:+.2f}、{results['F60']['delta_pp']:+.2f} 个百分点。三组全量差值的区间都跨零。现有证据还不足以确认成功率优势，额外 6 次调用是否值得及相对全深路径的节时幅度仍待独占计时。",'']
    elif st['last_20m_eta_h'] is not None:
        lines.append(f"最近 20 分钟速度外推剩余 {st['last_20m_eta_h']:.2f} 小时。")
    else:lines.append('当前窗口包含启动过程，满 20 分钟后更新滚动 ETA。')
    lines.append('[多卡吞吐](control/window20.json) · [并发调整和资源事件](SCALE.md) · [初态与接触](INIT.md) · [渲染和请求复放](checks/robocasa_gr1/pilot/native-fast-01/pass.json)')
    for x in jobs:
        j=x['job'];labels=', '.join(str(q.get('case',''))+' '+str(q.get('cell','')) for q in j.get('items',[j]))
        lines.append(f"- GPU {x['device']['id']} · {j['stage']} {labels} · PID {x.get('worker_pid')}")
    lines+=['- '+str(e) for e in errors+note]
    lines+=['','RoboTwin 已按用户要求暂停。保留 84 个已签场景，所有自动恢复入口关闭。[暂停归档](control/paused_tw/snapshot.json)','',
       '[20 分钟巡检](control/latest_inspection.json) · [进度](STATUS.json) · [缺失清单](results/robocasa_gr1/remaining.json) · [耗时](results/robocasa_gr1/resources.json) · [接管入口](reproduce_commands.sh)','',
       '## 评测口径','',
       '主比较为 BS2-42 减 P42。两者均为两步去噪、42 次调用，每个共享核心执行 5 次。逐步深度与块分配同时改变，不能单独归因于互补约束。四路均使用原版官方 E，H/E 为 32/12。只在全量验收后发布成绩。任务内逐局配对重抽 20,000 次，seed 42，另报双侧精确 McNemar。未显著不能推出等效。','',
       '闭环使用独立原生环境及逐请求 B1。模型参数允许常驻，每次重新编码文本和视觉。实发控制逐条比对，成功依原生判定累计，按环境终止或截断退出。共享卡吞吐单列，不能代替独占 B1 延迟。','',
       '[协议](robocasa_gr1/protocol.json) · [来源和验签](R13_HANDOFF.md) · [实际执行与视觉映射](checks/robocasa_gr1/gate.json) · [同输入复放](checks/robocasa_gr1/resident_v1/)']
    for f in [A/'results'/G/'summary.md',A/'latency'/G/'timing.md',A/'results'/G/'decision.md']:
        if f.exists() and (f.name!='timing.md' or lat[G]=='ACCEPTED'):lines+=['',f.read_text()]
    if st['closed_loop']=='ACCEPTED':
        lines+=['','[闭环验收凭据](results/robocasa_gr1/closed_loop.acceptance.json) · [逐局配对](results/robocasa_gr1/paired.jsonl)']
        lines+=['',' · '.join(f'[{c} 逐局记录](results/robocasa_gr1/{c}/episodes.jsonl)' for c in CASES),'',
                '[全量初态和前 12 步姿态](../robocasa_gr1/stability/FRESH_POSE19.md) · [分任务统计](results/robocasa_gr1/summary.json)']
        if (A/'checks/closure_verification.json').is_file():
            lines+=['','[闭环全量复核](checks/closure_verification.json)。执行 `./reproduce_commands.sh closure` 可在 CPU 上从原始记录重新核查。']
    if complete:lines+=['[最终复核](checks/final.json)']
    lines[0]='# R19A · RoboCasa-GR1 官方 E 全新四路评测'
    lines[1]='旧成绩独立封存，本次从 0 开始。'+('正在做非计分验证。' if not st['score_release'] else '已通过发布前检查。')
    write(A/'RETURN.md','\n'.join(lines)+'\n')
    import re
    text=re.sub(r'\]\((?!https?://|/)','](gr1_fresh/','\n'.join(lines)).replace('gr1_fresh/R13_HANDOFF.md','R13_HANDOFF.md')
    write(PARENT/'RETURN.md',text+'\n')
    if complete:write(A/'DONE.json',dict(time=now(),verification=sha(A/'checks/final.json'),report=sha(A/'RETURN.md'),status=sha(A/'STATUS.json')),seal=True)
    if complete:publish_done()
