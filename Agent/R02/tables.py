"""Render the independent, recent-CPU and historical measurements without pooling horizon or precision."""
from pathlib import Path
from collections import Counter
import json,csv,math,datetime,zoneinfo
from bench_records import read,lines,stats
from verify import csvrows
R=Path(__file__).resolve().parent;D=R/'raw'
suites=['libero_spatial','libero_object','libero_goal','libero_10','all']
policies=['A','G6','Joint','JointFull']
def bjt(t):return datetime.datetime.fromtimestamp(t,zoneinfo.ZoneInfo('Asia/Shanghai')).strftime('%H:%M:%S')
def measured(rows):
    result={k:sum(r[k] for r in rows) for k in ('planned','valid','success','observed_calls','observed_requests','env_steps','errors','retries','missing','quarantined','restarts')}
    start=min(x['start'] for x in rows);end=max(x['end'] for x in rows)
    secs=end-start
    dist=Counter()
    for r in rows:dist.update(r['observed_distribution'])
    assert result['observed_requests']==sum(int(k)*v for k,v in dist.items())
    windows=sorted((x['start'],x['end']) for x in rows)
    last=0;active=0
    for t,u in windows:
        active+=max(0.,u-max(last,t));last=max(last,u)
    return dict(**result,distribution=dict(dist),start=bjt(start),end=bjt(end),span_s=secs,active_wall_s=active,gaps_s=secs-active,
               rate=3600*result['valid']/secs,avg_batch=result['observed_requests']/max(1,result['observed_calls']),steps_s=result['env_steps']/secs)
def formatpair(x):return '/'.join(str(x[k]) for k in ('both_success','new_failure','rescue','both_fail'))
def main():
    d=read(D/'pairs.json')
    e=csvrows(D/'episodes.csv')
    e=[row for row in e if row['group']=='development']
    assert len(e)==d['valid']
    plan=read(D/'planning.json');cpu=read(D/'cpu_b1.json')
    runs=sorted([read(p) for p in (D/'bench').glob('*/summary.json')],key=lambda x:x['start'])
    dev=[x for x in runs if not x['name'].startswith('cal')]
    assert len(e)==sum(x['valid'] for x in dev)
    calibration=[x for x in runs if x['name'].startswith('cal')]
    phases={'首批':dev[:1],'开发全程':dev,'双服务前':[], '双服务并行':[],'高负载下分组':[]}
    secondary=next(x['start'] for x in dev if x['name'].startswith('ext24'))
    for x in dev:
        if x['start']<secondary:phases['双服务前'].append(x)
        else:phases['双服务并行' if not x['name'].startswith('rescue') else '高负载下分组'].append(x)
    phases.update({'校准':calibration,'总计含校准':runs})
    phases['直接三方']=[x for x in dev if not x['name'].startswith('jointfull')]
    phases['条件复验']=[x for x in dev if x['name'].startswith('jointfull')]
    res={k:measured(rows) for k,rows in phases.items() if rows}
    out=['## 同初态闭环开发','',
         '每格为成功/有效。初态取启动时冻结的官方清单，先四套件各两例，再按任务轮转。四套件均含任务 0–5 初态 20、任务 0 初态 21 和任务 1 初态 24，前三套件另含任务 6 初态 20。35 个初态均与正式池重叠，偏向较早任务。每组三方的套件、任务、初态编号、30 步稳定后 SHA-256、首帧与本体状态全部匹配。每条均从原生 SQLite 复核物理步、规划边界、动作和夹爪历史。Joint 为既有动态策略。JointFull 固定 30 层视觉，仅在 Joint 独败后触发，不能用这部分估计一般成功率。','',
         '|策略|Spatial|Object|Goal|Long|合计|框架错误/缺提交|','|---|---:|---:|---:|---:|---:|---:|']
    for p in policies:
        rows=d['by_policy'][p];z=rows['all']
        out+=['|'+p+'|'+''.join(f"{rows[s]['success']}/{rows[s]['valid']}|" for s in suites)+f"{z['native_errors']}/{z['missing']}|"]
    out+=['',f"完整三方 {d['complete_triplets']} 组。每格依次为双方成功/右方新败/右方挽回/共败。未配齐列为仅左/仅右，均保留。",'',
          '|比较|Spatial|Object|Goal|Long|合计|未配齐|','|---|---:|---:|---:|---:|---:|---:|']
    for k in ['A->G6','A->Joint','G6->Joint','Joint->JointFull']:
        a=d['comparisons'][k];z=a['all']
        out+=['|'+k.replace('->',' → ')+'|'+''.join(formatpair(a[s])+'|' for s in suites)+f"{len(z['left_only'])}/{len(z['right_only'])}|"]
    ref=d['reference_subset']['A->Joint']
    out+=['',f"有 {len(d['reference_diffs'])} 个初态与历史 E-Ka4 的稳定后哈希不同。若仅保留历史也精确相同的子集，A → Joint 为 {formatpair(Counter(ref))}。Object 与 Long 任务 0 初态 20 在框架内顺序重置 0–20 时 42 个哈希全部重现历史。直接加载 20 时注入的原始状态逐位相同，首个空动作后出现差异，30 步后最大绝对差分别为 1.27×10⁻¹⁴ 和 5.30×10⁻¹⁴，像素和 8 维状态逐位相同。重置顺序能复现这两例，未证实其余差异的具体原因。"]
    plans=[r for r in csvrows(R/'routing.csv') if r['kind']=='development' and r['policy']=='Joint']
    gears=[json.loads(r['gears']) for r in plans]
    n=len(plans)
    n12=sum(r['video_depth']=='12' for r in plans);b=sum(int(r['blocks']) for r in plans)
    gear_hist=[[sum(x[j]==g for x in gears) for g in range(7)] for j in (0,1)]
    out+=['',f"Joint balanced 用视觉阈值 0.12，两步动作误差门槛为 0.16、0.12。在 {n} 次规划中，12 层视觉 {n12} 次，30 层 {n-n12} 次。两步按 G0–G6 排列的次数为 {gear_hist[0]} 和 {gear_hist[1]}，共 {b} 次动作块，平均 {b/n:.2f} 次/规划。Joint 每个去噪步从七条预定义路径选一条。G0 不执行核心，G1、G2 分别执行最后一圈的 2、3 个核心块，G3–G6 执行完整 1–4 圈。它没有逐块决策。"]
    (D/'closed_tables.md').write_text('\n'.join(out)+'\n')
    out=['## 吞吐与规划','',
        'vla-evaluation-harness 0.8.1.dev3+ga7d3f9d7f，Xeon Gold 6330 CPU FP32。每服务 6 线程、2 个同步仿真分片、批上限 2。服务常驻跨任务，环回随机端口，按真实视觉深度和每步动作路径分组。下表墙钟含启动和排空，开发全程按最早启动到最后结束计，包含调度停顿，双服务重叠只算一次。实际均批按 predict_batch 调用数加权。','',
        '|阶段|服务数|等待上限 ms|实均批|有效局|墙钟 s|局/h|环境步/s|错误/重试|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name,rows,services in [('校准 1500',[calibration[0]],1),('校准 200',[calibration[1]],1),('首批',phases['首批'],1),('分组慢速期',phases['高负载下分组'],1),('开发全程',dev,'1–2')]:
        if not rows:continue
        m=measured(rows)
        out+=[f"|{name}|{services}|{int(rows[0]['wait_ms'])}|{m['avg_batch']:.3f}|{m['valid']}|{m['span_s']:.1f}|{m['rate']:.2f}|{m['steps_s']:.3f}|{m['errors']}/{m['retries']}|"]
    w=res['开发全程'];z=res['校准']
    charged=res['总计含校准']['span_s']
    out+=['',f"首批、分组慢速期均是开发子集，条件复验计入开发总量。开发从 {w['start']} 至 {w['end']}，B1/B2 分别 {w['distribution'].get('1',0)}/{w['distribution'].get('2',0)} 批。校准共 {z['span_s']:.1f} 秒，重复使用 Spatial、Long 各任务 0 初态 0，均成功。若连校准开销一起计，{charged:.1f} 秒交付 {w['valid']} 个开发结果，{3600*w['valid']/charged:.2f} 局/h。200 ms 端到端较快，但 44 批全为单样本，8 步仿真后新请求约需 0.6–0.9 秒。1500 和 200 ms 从首末物理步计分别 26.97 和 26.58 局/h，按校准前代码先要求至少出现一次双样本批，故冻结 1500 ms，单活跃会话后续立即发批。样本小且冷启动耗时不同，无可靠倍率。01:35 启用第二服务，02:24 因资源紧张排空并暂停。高负载时两活跃会话也会因 8 步仿真间隔超过等待上限而交替单发。",'',
        'B=1 直接计时按每策略 3 次预热、21 次测量，循环三个固定的历史开发输入。前两列单位为毫秒，模型含实际选路，规划另含图像整理和命令转换。后两列取开发队列实测，单步只计发批为 1 的规划，整局累计包括全部批量的重规划等待。各格为 p50/p95。','',
        '|策略|模型 ms|含路由规划 ms|闭环 B1 请求数|B1 往返 s|整局累计等待 s|','|---|---:|---:|---:|---:|---:|']
    def fmt(d,f=1):return '/'.join(f"{d[k]/f:.2f}" for k in ('p50','p95')) if d else '—'
    extra=[]
    for p in policies:
        x=plan[p];c=cpu.get(p,{})
        out+=[f"|{p}|{fmt(c.get('model_ms'))}|{fmt(c.get('planning_ms'))}|{x['n_B1']}|{fmt(x['B1'].get('roundtrip_ms'),1000)}|{fmt(x['episode_wait_s'])}|"]
        if p in ('A','G6','Joint') and x['n_B1']:
            extra.append(p+' '+'、'.join(fmt(x['B1'][v],1000) for v in ('queue_ms','server_ms','transport_residual_ms')))
    direct=cpu['Joint']['router_ms']
    offline=read(D/'offline_rates.json')
    jobs=read(R/'status.json')['jobs']
    elapsed=sum(jobs[name]['end']-jobs[name]['start'] for name in ('02-train','03-dev','06-test'))
    parts=['train','dev','test']
    count=sum(offline[g]['windows'] for g in parts)
    diagnostic=sum(offline[g]['wall_incl_checks'] for g in parts)
    observed='/'.join(format(offline[g]['overall_hz'],'.3f') for g in parts)
    out+=['',f"Joint 直接计时内的路由为 {fmt(direct)} ms。这 21 次 Joint 全是 30 层，挡位组合 [0,3]、[2,4]、[1,4] 各 7 次，和闭环路径分布不同。真实 B1 分项按排队、服务、通信与客户端残差给出 p50/p95 秒，分位数不可相加。"+'。'.join(extra)+'。',
        '',f"离线为 5 线程、批 4，六路径合算，按数据准备和推理时间算独立窗口吞吐，训练/开发/留出分别 {offline['train']['compute_hz']:.3f}/{offline['dev']['compute_hz']:.3f}/{offline['test']['compute_hz']:.3f}，含独立重算的分组墙钟合计 {diagnostic:.1f} 秒，对应 {observed} 窗/秒。再计进程加载，三次进程共 {elapsed} 秒，{count/elapsed:.3f} 窗/秒。没有获配 GPU，GPU 延迟、峰值显存与加速倍率均缺测，独占 3090 预热 20 次实测 100 次的正式口径未执行。"]
    (D/'efficiency.md').write_text('\n'.join(out)+'\n')
    (D/'performance.json').write_text(json.dumps(dict(phases=res,gears=gear_hist,joint_blocks=b,joint_plans=n),ensure_ascii=False,indent=2))
    print('verified episodes',len(e),'triples',d['complete_triplets'],'rate',w['rate'])
if __name__=='__main__':main()
