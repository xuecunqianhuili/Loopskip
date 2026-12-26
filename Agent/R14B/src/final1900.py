"""Generate the closed 19:00 revision only from accepted trials and matched timing rounds."""
from edition1900 import *
import re,sys

def wall(intervals):
    right=0
    total=0
    for left,end in sorted(intervals):
        assert left<end
        total+=max(0,end-max(left,right))
        right=max(end,right)
    return total

def verify_tables(receipt):
    audit=read(C/'closed_1900.json')
    valid=read(C/'rev_stats.json')
    bench=read(C/'bench.json')
    assert receipt['status']==audit['status']==valid['status']==bench['status']=='PASS'
    assert digest(C/'closed_1900.json')==receipt['audit']
    assert digest(C/'rev_stats.json')==audit['rev_stats_sha256']
    assert digest(C/'bench.json')==receipt['timing_receipt']
    assert receipt['code']==digest(D/'src/verify1900.py') and audit['audit_sha256']==digest(D/'src/audit1900.py')
    assert receipt['old_primary']=='not executed' and not receipt['old_matrix_complete']
    assert set(order)==set(receipt['cases'])==set(valid['cases'])==set(scope['keep'])
    assert receipt['waves']==3500 and receipt['task_rows']==280 and receipt['episodes']==14000
    assert receipt['excluded_new_repeats']==256 and not receipt['awaiting']
    assert receipt['B4_modules']==48 and receipt['B1_modules']==120 and bench['instrumentation_agreement']
    assert receipt['B1']=={k:120 for k in order}
    assert not (C/'acceptance.json').exists()
    files={**{s+'.csv':h for s,h in valid['tables'].items()},'paired_1900.csv':audit['paired_sha256'],**bench['files']}
    for p,h in files.items():assert digest(R/p)==h,p
    pairs=data('paired_1900')
    assert len(pairs)==184 and all(r['role']=='exploratory' for r in pairs)
    assert len([r for r in pairs if r['scope']=='all' and int(r['n'])==2000])==4
    assert len([r for r in pairs if r['scope']=='Long' and int(r['n'])==500])==4
    assert all(int(r['W'])-int(r['L'])==int(r['left_success'])-int(r['right_success'])==int(r['net']) for r in pairs)
    return files

def timestr(t):
    return bj(t)[11:19]

def timeline(rows):
    table=[]
    intervals=[]
    for case in ('F60','P90-B','U90','P42'):
        if case not in rows:continue
        cold=[read(p) for p in (L/case).glob('repeat*/*/session.json')]
        assert {c['stage'] for c in cold}=={'repeatA','repeatB'}
        tests=wall([(s['start'],s['last']) for s in cold])
        runs=[read(p) for p in (L/case).glob('formal/*/session.json')]
        assert runs and all(not s['active'] for s in runs)
        start=min(r['start'] for r in runs)
        end=max(r['last'] for r in runs)
        v=rows[case]
        waves=[(int(w['start_unix_ns']),int(w['end_unix_ns'])) for w in data('wave_devices') if w['case']==case]
        assert len(waves)==500 and abs(wall(waves)/1.e9-float(v['net_execution_s']))<.0001
        intervals.extend(waves)
        table.append([case,n(tests),timestr(start),timestr(end),n(sum(s['wait_s'] for s in runs)),
             n(float(v['gpu_active_s'])/3600),v['gpu_count'],n(v['peak_reserved_GiB'])])
    return table,wall(intervals)/1e9

def conclusions(rows):
    obj={r['case']:r for r in data('b1')}
    mods={(v['case'],v['module']):v for v in data('module_latency') if v['batch']=='1'}
    decomp={v['case']:v for v in data('latency_decomposition')}
    targets=read(A/'frozen.json')['targets']
    success=lambda c:float(rows[c]['success_pct'])
    lag=lambda c:float(obj[c]['mean_ms'])
    leads=lambda k,j: success(k)>=success(j) and lag(k)<=lag(j) and (success(k)>success(j) or lag(k)<lag(j))
    cases=sorted(rows,key=lag)
    front=[k for k in cases if not any(leads(j,k) for j in cases)]
    threshold=[]
    for name,(s,rate) in targets.items():
        hit=[c for c in cases if success(c)>=s and float(obj[c]['speed_vs_F150'])>=rate]
        cross=[c for c in cases if success(c)>=s and float(obj[c]['speed_vs_F150_lo'])<rate<float(obj[c]['speed_vs_F150_hi'])]
        threshold.append([name,n(s)+'%',str(rate)+'×','、'.join(hit) or '无','、'.join(cross) or '无'])
    res=['## 选择依据与限制',
         '按成功率与无插桩 B1 均值判断，保留组中从快到慢的非支配路径为 '+ '、'.join(front)+'。这里只比较实测点估计，Long 和整局时间见主表。原计划的部署目标仅用于描述，速度区间跨阈值时仍有不确定性。',
         tab(['目标','最低成功率','最低倍速','点估计达到','达到成功率且速度区间跨阈值'],threshold)]
    if 'U90' in rows:
        best=max(['P90-B','U90'],key=lambda c:(success(c),-lag(c)))
        txt=f"限定五步，{best} 是两种 90 次方案中总体点估计较优的静态对照。" if success('U90')!=success('P90-B') else '限定五步，两种 90 次方案总体点估计相同。'
        txt+=f"允许两步时，F60 相对 U90 的总成功数变化为 {int(rows['F60']['success'])-int(rows['U90']['success']):+d} 局，Long 变化为 {int(rows['F60']['Long'])-int(rows['U90']['Long']):+d} 局，单请求少用 {lag('U90')-lag('F60'):.2f} ms。"
        if all(leads('F60',k) for k in ('P90-B','U90')):
            txt+='全深两步在本次总体成功率和单请求均值两项上均优于两种五步 90 次方案。保留五步的研究价值在于检验整轮分配对质量的影响。'
        txt+='本轮未检验轮内跳层或共享 LoRA 的训练收益。'
        res.append(txt)
    if 'P42' in rows:
        pair=next(x for x in data('paired') if x['left']=='P42' and x['right']=='F60' and x['scope']=='all')
        same=next(x for x in data('b1_paired') if x['case']=='P42' and x['reference']=='F60')
        res.append(f"**两步补充结果。** P42 已在修订前启动，按原冻结表补报探索性比较。相对 F60 的独胜与独负为 {pair['W']}/{pair['L']}，成功率差 {float(pair['delta_pp']):+.2f} 个百分点，95% 区间 [{n(pair['ci_low_pp'])}, {n(pair['ci_high_pp'])}]，双侧精确 p = {pval(pair['mcnemar_p'])}。单请求少用 {n(same['saved_ms'])} ms，95% 同轮区间 [{n(same['saved_lo_ms'])}, {n(same['saved_hi_ms'])}] ms。")
        if leads('P42','F60') and 'P42' in front:
            res.append(f"允许两步时，优先在目标设备上复核 P42 的部署时延。它相对 F150 的倍速为 {float(obj['P42']['speed_vs_F150']):.3f}×，95% 区间 [{float(obj['P42']['speed_vs_F150_lo']):.3f}, {float(obj['P42']['speed_vs_F150_hi']):.3f}] 跨过 2×。本次单请求更快，B4 整局均值却比 F60 高 {float(rows['P42']['episode_mean_s'])-float(rows['F60']['episode_mean_s']):.2f} 秒，不能由此承诺整局加速。")
    res+=['## 减少步数和减少整轮分别省了多少',
          '五步直接与 F150 比较。两步先从 F150 到 F60，再从 F60 到对应路径。表中节省为参照减候选，成功率变化为候选减参照。B1 两段毫秒可加，倍速相乘。动作段按插桩回放单独计算。',
          tab(['路径','同 N 参照','减少 N 省 ms','同 N 省 ms','同 N 倍速','总省 ms','动作段减少 N 省 ms','动作段同 N 省 ms','同 N 成功率差 pp','总差 pp'],
            [[k,d['reference'],n(d['step_budget_saved_ms']),n(d['skip_saved_ms']),f"{float(d['skip_speed']):.3f}×",n(d['total_saved_ms']),
              n(d['step_budget_action_saved_ms']),n(d['skip_action_saved_ms']),f"{success(k)-success(d['reference']):+.2f}",f"{success(k)-success('F150'):+.2f}"] for k in order if k in rows for d in [decomp[k]]]),
          '插桩回放中的三项互斥。视觉含当前观测 VAE，其他包含输入传输、文本、本体条件、求解、后处理和未归属时间。各路径的设备等待和输入耗时仍可能随共享负载变化。',
          tab(['路径','动作占比','视觉含 VAE 占比','其他占比','其他 ms','插桩 B1 总计 ms','插桩 B4 整批 ms'],
          [[k,*[n(mods[k,u]['share_pct'])+'%' for u in ('action','vision_with_vae','other_excluding_action_vision_vae')],
            n(mods[k,'other_excluding_action_vision_vae']['mean_ms']),n(mods[k,'total']['mean_ms']),n(v['mean_ms'])]
            for k in order if k in rows for v in data('module_latency') if v['case']==k and v['batch']=='4' and v['module']=='total'])]
    return res

def final():
    receipt=read(C/'acceptance_1900.json',{})
    if receipt.get('status')!='PASS':
        print('Final report deferred until all retained groups pass.')
        return
    files=verify_tables(receipt)
    st=read(D/'STATUS.json')
    assert st['stage']=='修订范围验收通过' and set(st['accepted'])==set(order) and not st['queue']
    assert not st['scoring_gpus'] and not st['remaining_new']
    rows={r['case']:r for r in data('summary')}
    assert set(rows)==set(order)
    timeline_rows,net=timeline(rows)
    observed=lines(L/'bench.jsonl')
    start=next(e['utc'] for e in observed if e['event']=='start')
    end=next(e['utc'] for e in reversed(observed) if e['event']=='measured')
    sec=lambda s:datetime.datetime.fromisoformat(s).timestamp()
    setup=read(next((R/'bench_raw/sessions').glob('*/setup.json')))
    assert len(setup['texts'])==40
    text_s=sum(v['load_ns'] for v in setup['texts'])/1e9
    model_s=setup['model_setup_ns']/1e9
    prep_ms=sum(setup['static_preparation_ns'].values())/1e6
    gate=read(C/'step0.json')
    first=read(RT/'start.json')
    timepoint=read(C/'completion_1900.json')
    if not timepoint:
        timepoint=dict(beijing=bj(),epoch=time.time(),first_bjt=bj(first))
        write(C/'completion_1900.json',timepoint)
    then=timepoint['epoch']
    st['beijing']=timepoint['beijing']
    body=report(st)
    sections=conclusions(rows)
    sections+=['## 资源与验收记录',tab(['新跑组','双冷检 s','正式开始','正式结束','排队 s','活跃 GPU 时','卡数','预留峰值 GiB'],timeline_rows),
        f"均为北京时间。任务开始 {timestr(first)}，通过 Step-0 时为 {timestr(sec(gate['end']))}，修订范围验收记录于 {timestr(then)}，总墙钟 {(then-first)/3600:.2f} 小时。4 个新组正式波时间区间取并集为 {net:.1f} 秒。组内排队包括主动让卡。显存为本项目预留峰值。卡上活动波时长因并发会大于墙钟。",
        f"同场计时进程从 {timestr(sec(start))} 到 {timestr(sec(end))}，与闭环并行。一次性模型准备 {model_s:.2f} 秒，40 份缓存文本载入累计 {text_s:.3f} 秒，原交错序列静态路径准备合计 {prep_ms:.3f} 毫秒，均排除在 B1 主计时外。CPU 复核按组并行，不能将上述各段时长相加当作总墙钟。",
        f"按原 500 波 × 4 槽验收，每条新路径排除两遍各 8 个 B4 波，合计排除 {receipt['excluded_new_repeats']} 局次。历史组各回放 8 波，不重复计分。跨卡核验 {len(list(C.glob('path_gpu*.json')))} 张。记录的计分基础设施异常 {receipt['reviewed_incidents']} 项。计分前的入口和复核器修复见[异常说明](review/incidents.md)。",
        '原计划的 P36、S36、P90、P75、U60、P48 未开闭环。原同场序列中的额外路径仅有计时与入口核验数据。本轮没有训练、选路搜索或新增动作初噪。',
        '[19:00 首版](RETURN_1900.md) · [验收状态](checks/acceptance_1900.json) · [套件和 Long 子集](results/scope_times.csv) · [任务成功率](results/task_success_pct.csv) · [任务整局时间](results/task_episode_mean_s.csv) · [任务规划时间](results/task_planning_mean_s.csv) · [设备活动](results/gpu_time.csv) · [计时说明](results/timing.md)']
    body+='\n'+'\n\n'.join(sections)+'\n'
    assert all((D/p).exists() for p in re.findall(r'\]\(([^)]+)\)',body))
    write(D/'RETURN.md',body)
    assert read(C/'first_1900.json')['sha256']==digest(D/'RETURN_1900.md')==digest(D/'review/first_1900/published/RETURN_1900.md')
    hashes={p:digest(D/p) for p in ['RETURN.md','RETURN_1900.md','plans/update_1900.sha256','plans/frozen.json','checks/acceptance_1900.json','checks/closed_1900.json','checks/first_1900.json','checks/completion_1900.json','checks/rev_stats.json','checks/bench.json','src/edition1900.py','src/final1900.py','src/verify1900.py','src/audit1900.py','src/revised.sh','reproduce_commands.sh']}
    write(C/'delivery_1900.json',dict(scope='R14B_1900',status='PASS',old_matrix_complete=False,first_bjt=bj((D/'RETURN_1900.md').stat().st_mtime),delivered_bjt=st['beijing'],hashes=hashes,results=files))
    print('Verified R14B_1900 delivery',receipt['episodes'],receipt['task_rows'],hashes['RETURN.md'])
if __name__=='__main__':final()
