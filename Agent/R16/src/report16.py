"""Compute paired and per-task tables directly from complete wave records."""
import csv,io,math,os,sys,time,json,datetime as dt,collections as coll
import numpy as np
from pathlib import Path
from evalproto import checked,make,read,digest,canonical,region,target,PATHS,P
from history16 import identity,expected
from evalproto import atomic as commit
def replace_bytes(p,data):
    p=Path(p).resolve()
    assert p.is_relative_to(Path.cwd())
    if p.exists() and p.read_bytes()==data:return
    tmp=p.with_name(p.name+'.'+str(os.getpid())+'.tmp')
    with tmp.open('wb') as f:f.write(data);f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)

def atomic(p,s):replace_bytes(p,s.encode())
def now():return dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(timespec="seconds")
NAMES=['P42' if not u else ''.join(map(str,u)) for u in PATHS]
BASE=['BS2-42','R15','P42','F60','F150']
SUITES=['libero_spatial','libero_object','libero_goal','libero_10']
def table(path,rows):
    stream=io.StringIO(newline='')
    writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader();writer.writerows(rows)
    atomic(path,stream.getvalue())
def exact(w,l):
    return min(1,2*sum(math.comb(w+l,i) for i in range(min(w,l)+1))/2**(w+l))
def pair_summary(name,rows,scope):
    rows=[r for r in rows if scope=='all' or r['suite']=='libero_10']
    if not rows:return None
    task=coll.defaultdict(list)
    common=[]
    for z in rows:
        task[z['suite'],z['task_id']].append(int(z['success'])-int(z['ref_success']))
        if z['success'] and z['ref_success']:common.append(z)
    rng=np.random.default_rng(42);net=np.zeros(20000,dtype='int64');w=l=0
    for k,d in sorted(task.items()):
        a,b=d.count(1),d.count(-1)
        w+=a;l+=b
        counts=rng.multinomial(len(d),[a/len(d),b/len(d),(len(d)-a-b)/len(d)],size=len(net))
        net+=counts[:,0]-counts[:,1]
    n=len(rows);low,high=np.percentile(net*100/n,[2.5,97.5])
    return dict(baseline=name,scope=scope,n=n,W=w,L=l,net=w-l,pp=(w-l)*100/n,low95_pp=float(low),high95_pp=float(high),
        p_exact=exact(w,l),common_success=len(common),**{field:float(np.mean([z[field] for z in common])) if common else None for field in ['episode_s','ref_episode_s']})
def histories():
    records=read('checks/history.json');hist={}
    for name in BASE:
        data=records[name];hist[name]={}
        if not data['verified']:continue
        path=Path('review')/(name+'.json')
        assert digest(path)==data['rows_sha256']
        for r in read(path):
            k=(r['suite'],r['task_id'],r['episode'])
            assert k not in hist[name]
            hist[name][k]=r
    return hist
def scan(stage):
    smoke=stage=='smoke'
    root=region(stage);out=root/'results'
    hist=histories()
    index=read('../R10F/checks/eval_tasks.json')
    assert index['status']=='PASS'
    tasks_by_key={(z['suite'],z['task']):z['language'] for z in index['tasks']}
    assert len(tasks_by_key)==40
    records=[];plans=[];paired=[];batches=physical=0;peaks={};mask_count=coll.Counter()
    for w in range(1 if smoke else 500):
        x=checked(stage,w)
        g=str(x['execution']['physical']['gpu'])
        peaks[g]=max(peaks.get(g,0),x['reserved_GiB'])
        for r in x['rows']:
            route=[]
            k=tuple(r[t] for t in identity[:3])
            for j,a in enumerate(r['call_trace']):
                u=tuple(a['U'])
                nm=NAMES[PATHS.index(u)];route.append(nm);mask_count[nm]+=1
                assert a['last_depth']==(27 if u else 30) and sum(map(len,a['steps_slots']))==42
                if r['slot']==min(r['active_slots'][j]):
                    batches+=1;physical+=a['physical_calls']
                plans.append(dict(suite=k[0],task_id=k[1],init_state=k[2],wave=w,slot=r['slot'],replan=j,U=nm,
                       last_depth=a['last_depth'],step1=' '.join(map(str,a['steps_slots'][0])),step2=' '.join(map(str,a['steps_slots'][1])),
                       physical_calls_B4=a['physical_calls'],active=len(r['active_slots'][j]),request_ms=r['request_ms'][j],batch_ms=r['batch_ms'][j]))
            z={name:r[name] for name in identity+['success','terminal','action_sha256','requests','steps','planning_s','episode_s','wall_s']}
            z.update(gpu_physical=g,uuid_physical=r['physical']['uuid'],source=str(target(stage,w).relative_to(root)),
                switches=sum(a!=b for a,b in zip(route,route[1:])),full_last=route.count('P42'),route_sequence=' '.join(route))
            records.append(z)
            for name in BASE:
                old=hist[name].get(k)
                if old is None:continue
                assert all(old[f]==r[f] for f in identity),(k,name,'pair mismatch')
                for key in ('input_sha256','proprio_sha256'):
                    if key in old:assert old[key]==r[key][0],(name,k,key)
                paired.append(dict(baseline=name,**{key:r[key] for key in identity},success=r['success'],ref_success=old['success'],
                    episode_s=r['episode_s'],ref_episode_s=old['episode_s'],difference=int(r['success'])-int(old['success'])))
    n=len(records)
    assert n==(4 if smoke else 2000)==len({(z['suite'],z['task_id'],z['episode']) for z in records})
    assert sum(mask_count.values())==len(plans)
    a=read(root/'checks/waves_audit.json')
    assert a['status']=='PASS' and a['smoke']==smoke and not a['violations']
    assert a['success']==sum(z['success'] for z in records) and a['episodes']==n
    assert a['full_last']==mask_count['P42'] and a['requests']==len(plans) and a['batches']==batches and a['physical_calls']==physical
    assert all(a['mask_counts'].get(m,0)==mask_count[m] for m in NAMES)
    tasks=[];freq=[];summ=[]
    for suite in SUITES:
        for tid in range(10):
            group=[z for z in records if (z['suite'],z['task_id'])==(suite,tid)]
            if not group:
                assert smoke;continue
            if not smoke:assert sorted(z['episode'] for z in group)==list(range(50))
            cnt=coll.Counter(m for z in group for m in z['route_sequence'].split())
            total=sum(cnt.values())
            for name in NAMES:
                freq.append(dict(suite=suite,task_id=tid,U=name,requests=cnt[name],fraction=cnt[name]/total))
            length=[r['episode_s'] for r in group]
            succ=sum(z['success'] for z in group);sw=sum(z['switches'] for z in group)
            item=dict(suite=suite,task_id=tid,n=len(group),success=succ,failures=len(group)-succ,timeouts=sum(z['terminal']=='timeout' for z in group),
                mean_s=float(np.mean(length)),p95_s=float(np.percentile(length,95)),planning_s=sum(z['planning_s'] for z in group),
                requests=total,control_steps=sum(z['steps'] for z in group),full_last=cnt['P42'],split_last=total-cnt['P42'],
                switches=sw,adjacent=total-len(group),switch_rate=sw/max(1,total-len(group)),distinct_masks=len(cnt),top_mask=cnt.most_common(1)[0][0])
            for name in BASE:
                ref=[v for v in paired if v['suite']==suite and v['task_id']==tid and v['baseline']==name]
                both=[v for v in ref if v['success'] and v['ref_success']]
                item.update({name+'_n':len(ref),name+'_success':sum(r['ref_success'] for r in ref),name+'_both':len(both),
                    name+'_R16_common_s':float(np.mean([z['episode_s'] for z in both])) if both else None,
                    name+'_common_s':float(np.mean([z['ref_episode_s'] for z in both])) if both else None})
            item.update(instruction=tasks_by_key[suite,tid],mean_planning_s=item['planning_s']/len(group),
                        mean_requests=item['requests']/len(group),mean_control_steps=item['control_steps']/len(group),
                        success_mean_s=float(np.mean([z['episode_s'] for z in group if z['success']])) if succ else None)
            item.update({'mask_'+m:cnt[m]/total for m in NAMES})
            tasks.append(item)
    for name in BASE:
        group=[r for r in paired if r['baseline']==name]
        for scope in ['all','Long']:
            stat=pair_summary(name,group,scope)
            if stat:summ.append(stat)
    for f,rows in [('episodes',records),('requests',plans),('routes',freq),('per_task_time',tasks),('paired',summ),('pairs_by_episode',paired)]:
        if rows:table(out/(f+'.csv'),rows)
    if not summ:atomic(out/'paired.csv','baseline,scope,n,W,L,net,pp,low95_pp,high95_pp,p_exact,common_success,episode_s,ref_episode_s\n')
    offline=read(out/'offline.json')
    assert offline['router_sha256']==digest(root/'weights/router.pt')
    stats=dict(episodes=n,success=sum(z['success'] for z in records),suite_success={s:sum(z['success'] for z in records if z['suite']==s) for s in SUITES},
        requests=len(plans),masks={m:mask_count[m] for m in NAMES},batches=batches,physical_calls=physical,full_last=mask_count['P42'],
        split_last=len(plans)-mask_count['P42'],padding=4*batches-len(plans),peak_reserved_gib=peaks,switches=sum(z['switches'] for z in records),
        steps=sum(z['steps'] for z in records),planning_s=sum(z['planning_s'] for z in records),mean_s=float(np.mean([z['episode_s'] for z in records])),
        p95_s=float(np.percentile([z['episode_s'] for z in records],95)),pairs=summ,
        varying_tasks=sum(t['distinct_masks']>1 for t in tasks),smoke=smoke,signature=make(stage))
    return stats,offline,tasks
def resources():
    sessions=[read(p) for p in Path('logs/R16/formal').glob('*/session.json')]
    wall=max(q['last'] for q in sessions)-min(q['start'] for q in sessions)
    net=sum(q['net_s'] for q in sessions)
    wait=sum(q['wait_s'] for q in sessions)
    hours=coll.Counter()
    t0=dt.datetime.fromisoformat(read('plans/run.json')['spec']['valid_launch']).timestamp()
    for line in Path('logs/jobs.jsonl').read_text().splitlines():
        r=json.loads(line)
        if r['unix']>=t0 and r.get('gpu') is not None and 'elapsed' in r:
            job=r['job'].split('_')[0]
            hours[job]+=r['elapsed']/3600
    return dict(eval_wall_s=wall,active_s=net,waiting_s=wait,interruption_s=max(0,wall-net-wait),episodes_per_h=7200000/wall,
        gpu_h_by_stage=dict(hours),total_gpu_h=sum(hours.values()),run_elapsed_s=time.time()-t0)
def dynamics(stats):
    ref=histories()['R15']
    r15=read('../R15/results/summary.json')
    if len(ref)==2000:
        assert r15['requests']==sum(len(r['masks']) for r in ref.values())
        assert r15['physical_calls']==sum(sum(r['batch_calls']) for r in ref.values())
        assert r15['switches']==sum(sum(a!=b for a,b in zip(r['masks'],r['masks'][1:])) for r in ref.values())
        assert coll.Counter(m for r in ref.values() for m in r['masks'])==coll.Counter(r15['masks'])
    data={}
    for case,s in [('R15',r15),('R16',stats)]:
        if case=='R15' and len(ref)!=2000:continue
        n=s['requests'];b=s['batches'];v=s['physical_calls']
        data[case]=dict(requests=n,batches=b,logical_calls=n*42,physical_calls=v,mean_calls=v/b,
                        extra_calls=v-42*b,padding_fraction=1-n/(4*b),full_last=s['full_last']/n,split_last=s['split_last']/n,
                        switches=s['switches'],switch_rate=s['switches']/(n-2000),varying_tasks=s['varying_tasks'],
                        wall_s=s['resources']['eval_wall_s'],episodes_per_h=s['resources']['episodes_per_h'],
                        **{'mask_'+m:s['masks'].get(m,0)/n for m in NAMES})
    table('results/dynamics.csv',[dict(method=k,**v) for k,v in data.items()])
    # Keep both per-task route distributions. Pair by initial state, never by replan index.
    rows=[]
    for method in data:
        if method=='R16':
            with open('results/episodes.csv') as f:
                traces=[(r['suite'],int(r['task_id']),r['route_sequence'].split()) for r in csv.DictReader(f)]
        else:traces=[(v['suite'],v['task_id'],v['masks']) for v in ref.values()]
        for suite in SUITES:
            for tid in range(10):
                path=[m for s,t,m in traces if s==suite and tid==t]
                assert len(path)==50
                count=coll.Counter(m for ms in path for m in ms)
                n=sum(count.values());changed=sum(sum(a!=b for a,b in zip(m,m[1:])) for m in path)
                rows.append(dict(method=method,suite=suite,task_id=tid,requests=n,any_split_episodes=sum(any(v!='P42' for v in m) for m in path),
                            switch_episodes=sum(len(set(m))>1 for m in path),switches=changed,adjacent=n-50,split_fraction=1.-count['P42']/n,
                            **{'count_'+m:count[m] for m in NAMES}))
        data[method]['affected_tasks']=sum(r['any_split_episodes']>0 for r in rows if r['method']==method)
    table('results/dynamic_tasks.csv',rows)
    return data

def fmt(x):
    return '缺失' if x is None else f'{x:.8f}'

def diagnosis(off):
    path=Path('review/diagnosis.md')
    lines=[path.read_text().split('\n## R16')[0].rstrip(),'','## R16 两级路由与开发集对照','',
           f"原始 223,802 条动作均复算。30,598 条折外提案中，原表命中 {off['reused']:,} 条，补算 {off['missing']:,} 条。逐动作独立复核 {off['independent_actions']:,} 条，覆盖 P42 与折外提案。补标未进入 Selector。",'',
           '|方法|平均 e|e6|eg|拆分率|','|---|---:|---:|---:|---:|']
    for label,v in off['methods'].items():
        lines.append(f"|{label}|{v['E']:.9f}|{v['E6']:.9f}|{v['Eg']:.9f}|{v['split_rate']:.3%}|")
    lines+=['',f"Gate 第 {off['best_epoch']} 轮误差最低。全部开发窗中，当前提案可用改善 {off['available_gain']:.9f}，实际改善 {off['actual_gain']:.9f}。正值表示误差低于 P42。"]
    for key,label in [('accepted','接受'),('rejected','拒绝')]:
        z=off[key]
        lines+=['',f"{label} {z['n']} 窗，P42 减提案的平均误差为 {fmt(z['mean_delta'])}，胜/负/平为 {z['win']}/{z['loss']}/{z['tie']}。"]
    lines+=['','|范围|分项|窗口数|全窗均值|条件均值|损失占比|','|---|---|---:|---:|---:|---:|']
    for name,g in off['decomposition'].items():
        for key,label in [('missed','错过拆分'),('false_open','误开门'),('combination','块组合损失'),('switch','开关损失'),('proposal','提案损失')]:
            v=g['terms'][key]
            lines.append(f"|{name}|{label}|{v['n']}|{v['mean']:.10f}|{fmt(v['conditional'])}|{(v['share'] or 0):.3%}|")
    lines+=['','### 折外与最终提案','', '|集合|最高分均值|最高分标准差|分差均值|分差标准差|相对折外频率的总变差距离|','|---|---:|---:|---:|---:|---:|']
    for name,v in off['distributions'].items():
        lines.append(f"|{name}|{v['score']['mean']:.6f}|{v['score']['std']:.6f}|{v['gap']['mean']:.6f}|{v['gap']['std']:.6f}|{off['shift'].get(name,{}).get('total_variation',0):.5f}|")
    lines+=['','|掩码|折外次数|最终模型在 train 提案次数|dev 提案|dev 接受|','|---|---:|---:|---:|---:|']
    for row in off['counts']:
        i=row['u'];d=off['distributions']
        lines.append(f"|{row['mask']}|{d['oof']['counts'][i]}|{d['final_train']['counts'][i]}|{row['proposed']}|{row['accepted']}|")
    f=read('checks/fill.json')
    lines+=['',f"五类分解逐窗验证，两种分解各自还原同一超额误差。已知候选重放共 {f['known_replays']} 条，独立复算最大绝对差 {f['max_rescore_abs']:.2g}。开发集参与结构选择与选轮。perfect_switch、dev_oracle 和前文两种投影均使用完整离线真值，仅用于解释动作误差。没有根据分布偏移重标定、改变门槛或调整拆分率。"]
    atomic(path,'\n'.join(lines)+'\n')

def render(stats,off,tasks,lat):
    n=stats['success'];long=stats['suite_success']['libero_10']
    methods=lat['cases'];ms=methods['R16']['mean_ms'];opt=lat['optimization']
    pairs=stats['pairs'];ref=next((p for p in pairs if p['scope']=='all' and p['baseline']=='BS2-42'),None)
    d=off['decomposition']['all']['terms'];orig=read('results/diagnosis.json')['all']['terms']
    dd={k:ms-v['mean_ms'] for k,v in methods.items()}
    b=dd['BS2-42'];ci=opt['mean_ci95_ms']
    hit=bool(ref and ref['n']==2000)
    wl=(f"{ref['W']}/{ref['L']}，净 {ref['net']:+d} 局，{ref['pp']:+.2f} 个百分点" if hit else '配对不完整')
    worth='建议暂保留 BS2-42'
    if hit and ref['net']>0 and b<=5:
        worth='可以考虑部署 R16' if ref['low95_pp']>0 else '尚不足以证明应替换 BS2-42'
    diff='，'.join(f"{k} {dd[k]:+.2f} ms" for k in ('F150','F60','BS2-42'))
    lines=['# R16 两级 Block Router 验收结果','',
        f"**总体 {n}/2,000（{n/2000:.2%}）　Long {long}/500（{long/500:.2%}）　对 BS2-42 胜/负 {wl}**",'',
        f"**B1 同场均值 {ms:.2f} ms**，R16 减各基线分别为 {diff}。",'',
        f"1. 开发集超额误差中，R15 提案占 {orig['proposal']['share']:.2%}，R16 提案占 {d['proposal']['share']:.2%}、开关占 {d['switch']['share']:.2%}，R16 的主要损失在{'提案' if d['proposal']['share']>=.5 else '开关'}。",
        f"2. 保持 R15 权重和决策相同，原执行器减优化执行器为 {opt['mean_ms']:+.2f} ms，配对 95% 区间 [{ci[0]:+.2f}, {ci[1]:+.2f}] ms。",
        f"3. {worth}，同预算下 R16 的 B1 相对 BS2-42 变化 {b:+.2f} ms，{'达到' if n>=1946 else '未达到'} 1,946 局的研究参考下限。",'',
        '## 闭环对照','',
        '|方法|成功数|Long|','|---|---:|---:|',f'|R16|{n}/2000|{long}/500|']
    history=read('checks/history.json')
    for k in BASE:
        v=history[k]
        lines.append(f"|{k}|{v['success']}/2000|{v['long']}/500|" if v['verified']==2000 else f"|{k}|历史覆盖 {v['verified']} 局|缺口见 checks/history.json|")
    lines+=['','R16 每次只执行接受的路径或 P42。三块提前执行保持总预算为 42 个动作块。只新增一组正式 R16，八个代表波两次冷启动的 64 局不计分。','',
            '|对照|范围|配对局数|胜|负|净差|百分点|95% 区间，百分点|精确 p|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for p in pairs:
        lines.append(f"|{p['baseline']}|{p['scope']}|{p['n']}|{p['W']}|{p['L']}|{p['net']:+d}|{p['pp']:+.2f}|[{p['low95_pp']:.2f}, {p['high95_pp']:.2f}]|{p['p_exact']:.5f}|")
    lines+=['','逐局匹配套件、任务、初态号和稳定状态哈希，同时核对初噪、首帧、波和槽位。F150 未直接保存输入与本体哈希，其余四条历史路径已额外核对两项。区间采用任务内成对重抽 20,000 次，种子 42，p 值采用双侧精确 McNemar。','',
        '## 同卡 B1 同步端到端','',
        '|方法|均值 ms|p50|p95|减 R16 的均值差 ms|均值差 95% 区间|均值比|比值 95% 区间|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for k,v in methods.items():
        delta=lat['savings'].get(k)
        rest='—|—|1|—'
        if delta:
            a,h=delta['mean_ci95_ms'];x,y=delta['ratio_ci95']
            rest=f"{delta['mean_ms']:+.2f}|[{a:.2f}, {h:.2f}]|{delta['ratio']:.3f}|[{x:.3f}, {y:.3f}]"
        lines.append(f"|{k}|{v['mean_ms']:.2f}|{v['p50_ms']:.2f}|{v['p95_ms']:.2f}|{rest}|")
    probe=read('checks/probe16.json')['summary_ms']['R15']
    lines+=['',f"本轮使用 GPU {lat['gpu']}（{lat['uuid']}），每条路径预热 20 次，交错正逆序计时 120 次，区间按完整同输入轮次重抽。相同优化执行器下，R16 比 R15_opt 改变 {dd['R15_opt']:+.2f} ms，其中包含选路不同带来的耗时变化。F150 到 F60 的步数减少来自求解配置，不能归功于 Router。",'',
       f"早期插桩的原 R15 在 CUDA 上运行，主机等待编号平均 {probe['host_wait']:.2f} ms，路由相关设备时间 {probe['route']:.2f} ms。等待和设备计算重叠。优化使用常驻表和异步回读，提交两步共用的条件与第一步固定前段后才读取路径。正式同场无插桩结果为准，模块分解见 results/module_latency.csv。",'',
       '## 动态执行和墙钟','',
       '|方法|请求数|末步 30 层|末步 27 层|使用多条路径的任务数|同局相邻切换率|B4 批次|平均物理调用|占位率|局/小时|',
       '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k,v in stats['dynamic'].items():
        lines.append(f"|{k}|{v['requests']}|{v['full_last']:.3%}|{v['split_last']:.3%}|{v['varying_tasks']}|{v['switch_rate']:.3%}|{v['batches']}|{v['mean_calls']:.3f}|{v['padding_fraction']:.2%}|{v['episodes_per_h']:.1f}|")
    lines+=['','涉及拆分的任务数为 '+ '，'.join(k+' '+str(v['affected_tasks'])+'/40' for k,v in stats['dynamic'].items())+'。逐任务掩码计数、涉及的局数和同局切换见 results/dynamic_tasks.csv。']
    r=stats['resources']
    lines+=['',f"末步违规 0 次。B4 总物理调用 {stats['physical_calls']:,} 次，比每批 42 次多 {stats['physical_calls']-42*stats['batches']:,} 次。正式评测墙钟 {r['eval_wall_s']/60:.1f} 分钟，等卡 {r['waiting_s']:.1f} 秒。各阶段累计 {r['total_gpu_h']:.2f} 卡时。跨时段 B4 受共享负载影响，仅用于描述运行成本。",'',
       f"R16 平均整局 {stats['mean_s']:.3f} s，p95 为 {stats['p95_s']:.3f} s，含超时。按套件成功数为 "+'，'.join(f'{k} {v}/500' for k,v in stats['suite_success'].items())+'。','',
       '## 开发集与复现','',
       f"Selector 采用{'块对残差' if off['pair'] else '单块'}，每折及最终训练均固定 4 轮。Gate 锁定第 {off['best_epoch']} 轮，严格大于 0 才拆分。复用 {off['reused']:,} 条折外提案标签，补算 {off['missing']:,} 条。开发集平均 e 为 {off['best_error']:.8f}，固定 P42 为 {off['methods']['P42']['E']:.8f}，R15 为 {off['methods']['R15']['E']:.8f}。这些数值仅解释离线动作误差。完整分解与分布偏移见 review/diagnosis.md。",'',
       '部署包为 weights/router.pt 与同目录 router.json，签名见 plans/deployment.json。复现和只读核验分别使用 bash reproduce_commands.sh 和 bash reproduce_commands.sh verify。逐局、逐请求、逐任务和同场计时原始数据均在 results 与 recordings 下。','',
       '## 40 项任务','', '|套件|任务|指令|成功|超时|平均秒|p95 秒|规划次数|拆分率|','|---|---:|---|---:|---:|---:|---:|---:|---:|']
    for v in tasks:
        lines.append(f"|{v['suite']}|{v['task_id']}|{v['instruction']}|{v['success']}/50|{v['timeouts']}|{v['mean_s']:.2f}|{v['p95_s']:.2f}|{v['requests']}|{v['split_last']/v['requests']:.2%}|")
    return '\n'.join(lines)+'\n'
def main():
    stats,off,tasks=scan('formal')
    stats['resources']=resources()
    stats['dynamic']=dynamics(stats)
    diagnosis(off)
    atomic('results/summary.json',json.dumps(stats,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
    atomic('results/final.md',render(stats,off,tasks,read('results/latency.json')))
    print('2000 episodes, 40 tasks and paired tables reconstructed')
if __name__=='__main__':main()
