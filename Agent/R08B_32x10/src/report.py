"""R08-B aggregation from complete immutable wave sets only. Call under the run lock."""
from pathlib import Path
import csv
import io
import json
import math
import numpy as np
import paired
from paths import ORDER, SUITES, KEYS, check_plan, expected, need, specs
from guard import atomic, read
from journal import Journal, hashobj, locked_asset, encode

def table(path, rows, fields=None):
    stream=io.StringIO(newline='')
    writer=csv.DictWriter(stream,fieldnames=fields or list(dict.fromkeys(k for r in rows for k in r)))
    writer.writeheader()
    writer.writerows(rows)
    atomic(path,stream.getvalue())

def distributions(name,values):
    if not values:
        return {name+'_'+k:None for k in ('mean','p50','p95')}
    need(min(values)>=0 and np.isfinite(values).all(),name)
    q=np.percentile(values,[50,95])
    return {name+'_mean':float(np.mean(values)),name+'_p50':float(q[0]),name+'_p95':float(q[1])}

def read_run(x,plan,final=True):
    ident=x['id']
    base=Path('checkpoints')/ident
    gates=Path('checks')/ident
    sig=read(base/'signature.json')
    need(sig['id']==ident,ident)
    good=read(gates/'gates.json')
    need(all(good[k]=='PASS' for k in ('G0','G1','G2','G3')),'gate')
    g3=read(gates/'determinism.json')
    need(g3['mismatches']==0 and g3['episodes']>=16,'G3')
    structure=read(gates/'structure.json')
    need(bool(structure),'no structure evidence')
    if final or (gates/'timing.json').is_file():
        timer=read(gates/'timing.json')
        need(len(timer['ms'])>=100 and timer['warmup']>=20 and timer['observations'],'benchmark')
    else:
        timer=read(gates/'b4.json')
        need(not any(k in timer for k in ('ms','warmup','observations','scope')),'unexpected B1 data in B4 timer')
    need(timer['active_s']>0 and timer['peak_bytes']>0 and timer['devices'],'cost')
    trace=hashobj(expected(x))
    rows=[]; batches=[]
    with Journal(base,sig,plan).exclusive() as j:
        for w in range(500):
            checkpoint=j.checked(w,base/f'wave-{w:04d}.json')
            body=checkpoint['body']
            rows.extend(dict(r,commit_hash=checkpoint['sha256'],signature=sig) for r in body['results'])
            batches.extend(body['batches'])
    for b in batches:
        actual=b['measured_shapes']
        need(actual['vision']==4 and actual['action']==[4]*x['n'] and b['trace_hash']==trace,'actual path')
    for r in rows:
        need(len(r['boundary'])==r['requests']-1,'boundary count')
    need(len(rows)==2000,'coverage')
    dst=Path('results')/ident
    dst.mkdir(exist_ok=True)
    locked_asset(dst/'episodes.jsonl',b''.join(encode(row)+b'\n' for row in rows))
    return rows,batches,timer,sig

def cost(x,rows,batches,timer):
    n=len(rows); b=len(batches)
    req=[ms for a in batches for ms in a['requests_ms'] if ms is not None]
    pad=sum(a['padding'] for a in batches)
    need(4*b==pad+len(req) and len(req)==sum(r['requests'] for r in rows),'request count')
    out={k:timer[k] for k in ('peak_bytes','active_s','startup_s','replay_s','wall_s','wait_s')}
    out.update(id=x['id'],devices=json.dumps(timer['devices'],sort_keys=True,ensure_ascii=False),
        episodes=n,batches=b,requests=len(req),padding=pad,padding_pct=100*pad/(4*b),
        vision_calls=b*x['vision_blocks'],action_calls=b*x['action_blocks'],
        steps=sum(r['steps'] for r in rows),episodes_h=3600*n/out['active_s'],
        requests_s=len(req)/out['active_s'])
    if 'ms' in timer:
        out.update(b1_observations=timer['observations'],b1_warmup=timer['warmup'],
                   b1_count=len(timer['ms']),b1_scope=timer['scope'])
        out.update(distributions('b1_ms',timer['ms']))
    for k,values in [('b4_ms',[a['latency_ms'] for a in batches]),('request_ms',req)]:
        out.update(distributions(k,values))
    for k in ('requests','steps','wall_s'):
        out.update(distributions('episode_'+k,[r[k] for r in rows]))
    jumps=[p for r in rows for p in r['boundary']]
    out.update(boundaries=len(jumps),grip_flips=sum(p[2] for p in jumps),
               grip_flip_rate=sum(p[2] for p in jumps)/len(jumps) if jumps else None)
    for i,k in enumerate(('translation','rotation')):
        out.update(distributions(k,[p[i] for p in jumps]))
    eligible=[r for r in rows if r['suite']=='long' and r['steps']>=100]
    out.update(r06_n=len(eligible),r06_boundary_mse=float(np.mean([r['r06_first100']['boundary_mse'] for r in eligible])) if eligible else None)
    return out

def tally(x,rows,ds):
    groups=[];tasks=[]
    delta=lambda i,s,y:y-sum(ds[i][r['suite'],r['task_id'],r['init_state']]['success'] for r in s) if i in ds else None
    def counts(s):
        g=sum(r['success'] for r in s)
        return dict(id=x['id'],n=len(s),success=g,pct=100*g/len(s),net_A4=delta('A4',s,g),net_M1=delta('M1',s,g))
    for suite in SUITES:
        s=[r for r in rows if r['suite']==suite]
        groups.append(dict(suite=suite,**counts(s)))
        for tid in range(10):
            t=[r for r in s if r['task_id']==tid]
            tasks.append(dict(suite=suite,task_id=tid,task_name=t[0]['task_name'],**counts(t),
                              **distributions('wall_s',[r['wall_s'] for r in t])))
    row=counts(rows)
    row.update({g['suite']:g['success'] for g in groups})
    row.update(vision=x['vision'],action=x['action'],kv=x['kv'],ka=','.join(map(str,x['ka'])),
               N=x['n'],d=x['d'],read='/'.join(''.join(map(str,a)) for a in x['read']),
               vision_blocks=x['vision_blocks'],action_blocks=x['action_blocks'],
               gap_1950=1950-row['success'],gap_1970=1970-row['success'])
    return row,groups,tasks

def build(final=False):
    plan=[json.loads(line) for line in Path('plans/episodes.jsonl').read_bytes().splitlines()]
    check_plan(plan)
    names={(r['suite'],r['task_id']):r['task_name'] for r in plan}
    matrix=specs();data={};ds={};costs=[];common=None;bench=None
    for i,x in matrix.items():
        base=Path('checkpoints')/i
        n=len(list(base.glob('wave-*.json')))
        if not final and (n<500 or not any((Path('checks')/i/t).is_file() for t in ('timing.json','b4.json'))):continue
        need(n==500,('waves',i,n))
        rows,batches,timer,sig=read_run(x,plan,final)
        if 'observations' in timer:
            if bench is None:bench=timer['observations']
            need(bench==timer['observations'],('benchmark inputs',i))
        signature=(sig['protocol'],sig['topology'],sig['plan'],sig['code'])
        if common is None:common=signature
        need(common==signature,('protocol/topology/plan/code/benchmark',i))
        ds[i]=paired.index(rows,sig['protocol'],names,i)
        first=next(iter(ds.values()))
        need(all(ds[i][k]['stabilized_state_hash']==first[k]['stabilized_state_hash'] for k in KEYS),('initial state mismatch',i))
        costs.append(cost(x,rows,batches,timer))
        if not final:costs[-1]['b1_status']='MEASURED' if 'ms' in timer else 'PENDING_EXCLUSIVE'
        data[i]=rows
    if not data:return
    summary=[];suite=[];tasks=[]
    for i,rows in data.items():
        r,g,t=tally(matrix[i],rows,ds)
        summary.append(r);suite.extend(g);tasks.extend(t)
    for name,rows in [('summary',summary),('latency',costs),('per_task',tasks),('per_suite',suite)]:
        table('results/'+name+'.csv',rows)
    comparisons=[];inter=[]
    if final:
        comparisons,inter,changes=paired.analyze(data,common[0],names)
        table('results/paired.csv',comparisons)
        table('results/interaction.csv',inter)
        table('recordings/changes.csv',changes,'pair suite task_id init_state task_name wave slot change stabilized_state_hash candidate_actions control_actions'.split())
    write_return(matrix,summary,suite,costs,comparisons,inter,names)

def write_return(matrix,summary,suite,costs,comparisons,inter,names):
    c={(r['pair'],r['scope']):r for r in comparisons}
    byid={r['id']:r for r in summary};timing={r['id']:r for r in costs}
    def fmt(label):
        r=c[label,'all']
        return f"{label} 挽回 {r['W']} 局，新增失败 {r['L']} 局，净胜 {r['net']:+d} 局（{r['delta_pp']:+.2f} 个百分点）"
    def direction(label):
        r=c[label,'all']
        if r['net']==0:return '两种放法打平'
        return ('前期' if r['net']>0 else '后期')+'的实测成功数更高'+('，Holm 校正后未达 0.05' if r['holm_p']>=.05 else '，Holm 校正后低于 0.05')
    def line(a):
        return '| '+' | '.join('—' if y is None else str(y).replace('|','\\|') for y in a)+' |'
    def header(s):
        a=s.split()
        return [line(a),line(['---']*len(a))]
    out=['# R08-B 固定路径推理报告','']
    if c:
        out+=[f"1. N2 下{direction('A2-A3')}，{fmt('A2-A3')}。N5 下{direction('A5-A6')}，{fmt('A5-A6')}。",
              f"2. 将动作第 4 轮的读取从视觉第 4 轮换到第 5 轮，{fmt('V2-VC')}。仅延长视觉并经 coda 传递时，{fmt('VC-A4')}。",
              f"3. 固定官方动作侧，改用 P1 视觉侧，{fmt('M2-A4')}。",
              '', '本报告按正式波次生成，最终验收以 checks/final_validation.json 和 STATUS.json 为准。']
    else:
        out+=['动作深度的时间分配、视觉第五轮读取和 P1 视觉侧挽回与新增失败均待完整配对。未完成组不报分数。','',
              f'已核验 {len(summary)}/17 个完整 B4 配置，共 {sum(r["n"] for r in summary):,}/34,000 局。未完成配置的已提交波次另见 STATUS.json。','',
              '逐局记录见 results/各配置编号/episodes.jsonl。套件和任务明细见 results/per_suite.csv 与 results/per_task.csv。独立复核尚未完成。']
        pending=[t['id'] for t in costs if 'b1_count' not in t]
        if pending:
            out+=['','以下配置等待独占设备执行 B1 微基准，表中相应位置标为待测。','、'.join(pending)+'。']
    out+=['','## 统一 H32、执行 10 的实测结果','',
          'A4 同时作为 V0 和 M0。E 为官方共享模型，P 为 P1 的 30 个独立块。套件各 500 局。目标差按目标减成功数计算。','']
    out+=header('ID 视/动 Kv Ka N d 视觉轮次 Spatial Object Goal Long 总分 % ΔA4 ΔM1 B4中位ms 有效分钟 距1950/1970')
    for i,x in matrix.items():
        r=byid.get(i)
        lead=[i,x['vision']+'/'+x['action'],x['kv'],','.join(map(str,x['ka'])),x['n'],x['d'],'/'.join(''.join(map(str,v)) for v in x['read'])]
        tail=[None]*11
        if r:
            t=timing[i]
            tail=[r[k] for k in SUITES]+[r['success'],f"{r['pct']:.2f}",r['net_A4'],r['net_M1'],f"{t['b4_ms_p50']:.2f}",f"{t['active_s']/60:.2f}",f"{r['gap_1950']:+d}/{r['gap_1970']:+d}"]
        out.append(line(lead+tail))
    if c:
        for desc,rows in [('全体',summary),('双塔保持原生共享',[r for r in summary if r['vision']==r['action']=='E'])]:
            best=max(r['success'] for r in rows)
            winners=[r['id'] for r in rows if r['success']==best]
            out+=['',desc+'最高为 '+'、'.join(winners)+f'，{best}/2000。排名本身不构成显著性证据。']
        mixed=[i for i in ORDER if min(r['net_A4'] for r in suite if r['id']==i)<0<max(r['net_A4'] for r in suite if r['id']==i)]
        out+=['','相对 A4，出现套件得失抵消的组为 '+('、'.join(mixed) if mixed else '无')+'。分套件、分任务净变化见 results/per_suite.csv、results/per_task.csv。','',
              '## 预先指定的比较','',
              'W 代表候选独胜，L 代表对照独胜。全量和 Long 分母分别为 2,000 和 500。双侧精确 McNemar 检验仅对预设八项统一做 Holm 校正，其余比较仅作探索。95% 区间用种子 42 在每任务内成对重采样 50 个初态，重复 10,000 次取百分位数。该区间以当前任务集为条件，未校正多重比较。','']
        out+=header('比较 范围 成功数 双成 双败 W L 净胜 百分点 95%区间 p Holm')
        for k in paired.PAIRS:
            for scope in ('all','long'):
                r=c[k,scope]
                out.append(line([k,scope,f"{r['candidate']}/{r['control']}",r['both_success'],r['both_failure'],r['W'],r['L'],r['net'],f"{r['delta_pp']:.2f}",f"[{r['ci95_lo_pp']:.2f}, {r['ci95_hi_pp']:.2f}]",f"{r['p']:.5g}",f"{r['holm_p']:.5g}" if r['holm_p'] is not None else None]))
        out+=['','A 组改变 Ka 也会改变 late alignment 读取。V4 同时改变深度和读取方式。混塔结果无法单独证明 d 错配。']
        shared=read('checks/M2/structure.json').get('shared_condition')
        out+=['动作塔含共享条件模块，P1 与官方参数的差异包含共享条件变化。' if shared=='action' else '双亲共享条件参数一致。' if shared=='identical' else '共享参数归属未核实。','共享模块归属详见 checks/M2/structure.json 和 weights/。']
        for r in inter:
            out.append(f"交互差 M1−M2−M3+A4 在 {r['scope']} 为 {r['delta_pp']:+.2f} 个百分点，95% 区间 [{r['ci95_lo_pp']:.2f}, {r['ci95_hi_pp']:.2f}]。")
        out+=['','## Long 分解','','按原始任务编号，'+'，'.join(f"{i} 为 {names['long',i]}" for i in (4,6,8))+'。各格为 W/L。','']
        out+=header('比较 4 6 8 三项合计 其余Long')
        for k in paired.PAIRS:
            out.append(line([k]+[str(c[k,'long/'+t]['W'])+'/'+str(c[k,'long/'+t]['L']) for t in ('4','6','8','468','other')]))
        out+=['','逐局变动与波次索引见 recordings/changes.csv。完整分解见 results/paired.csv。']
    scope=next((t['b1_scope'] for t in costs if 'b1_scope' in t),None)
    out+=['','## 计算成本','',
          'B4 在获准共享的 GPU 1–7 上执行，耗时可能受并行负载影响。整批和每个有效请求独立计时，测量从提交模型请求至返回，不含环境仿真。',
          'B1 在独占设备上单独同步预热并计时，不计入成功率。'+('B1 计时边界为 '+str(scope)+'。' if scope is not None else ''),
          '详见 results/latency.csv 和各组 checks 目录下的 b4.json 或 timing.json。','']
    out+=header('组 B4批p50/p95毫秒 请求p50/p95毫秒 B1p50/p95毫秒 占位% 局/时 请求/秒 峰值GiB 等待/启动/重放/有效/墙钟秒')
    for t in costs:
        percentiles=[f"{t[k+'_ms_p50']:.2f}/{t[k+'_ms_p95']:.2f}" if k+'_ms_p50' in t else '待测' for k in ('b4','request','b1')]
        durations='/'.join(f"{t[k+'_s']:.1f}" for k in ('wait','startup','replay','active','wall'))
        out.append(line([t['id']]+percentiles+[f"{t['padding_pct']:.2f}",f"{t['episodes_h']:.1f}",f"{t['requests_s']:.2f}",f"{t['peak_bytes']/2**30:.2f}",durations]))
    out+=['','40 分钟按每组 2,000 局理解，需 3,000 局/小时。实际结果见上表。有效时间不含等待、预热和重放。真实调用数按每个 B4 批次核验的路径累加，含占位开销。边界分析采用相邻请求上轮第 10 步与本轮第 1 步反归一化后平移、旋转三维差的二范数，单位为环境控制量，夹爪单计离散指令翻转。','',
          '资源记录见 logs/resources.jsonl，目录写入与外部预约只核对可观察证据。与 R08 不同的硬件拓扑不支持直接同尺比较。权重、协议及代码版本见 plans/ 与检查记录。']
    out+=['','## 重规划边界','',
          '按 ../R06/src/behaviour.py 第 12–21 行，仅统计执行至少 100 步的 Long 局。取前 100 条命令，按零基下标 t = 10、20、…、90 计算动作前六维相邻差的平方和除以 6，先对九个边界求均值，再对满足条件的局求均值。单位为控制量平方。该子集受局长影响，不能单独据此推断成功率。','']
    out+=header('组 Long有效局 R06边界MSE 全套件边界数 平移均值 旋转均值 夹爪翻转数')
    for t in costs:
        out.append(line([t[k] for k in ('id','r06_n','r06_boundary_mse','boundaries','translation_mean','rotation_mean','grip_flips')]))
    if c:
        out+=['','## 唯一后续建议','','在独立的官方留出初态可用时，固定其余条件，仅重做 V2 与 VC 的配对。预设假设为读取第五轮可提高成功率，若净胜小于或等于零则该方向预测失败。本轮未启动该实验。']
    atomic('RETURN.md','\n'.join(out)+'\n')
