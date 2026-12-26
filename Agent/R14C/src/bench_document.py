"""Publish paired B1 timings and the separate instrumented replays in ms."""
from benchio import *

def data(name):
    with (RES/name).open() as f:return list(csv.DictReader(f))
def num(a):return f'{float(a):.3f}'
def table(columns,rows):
    return ['','| '+' | '.join(columns)+' |','| '+' | '.join(['---']*len(columns))+' |']+['| '+' | '.join(r)+' |' for r in rows]
def publish():
    a=data('b1.csv')
    pairs={(r['case'],r['reference']):r for r in data('b1_paired.csv')}
    z={(int(r['batch']),r['case'],r['module']):r for r in data('module_latency.csv')}
    sessions=set()
    samples=[]
    for phase in PHASES:
        for j in range(nr(phase)):
            t=read(target(phase,j))['record']
            sessions.add(t['session'])
            samples.append(t)
    setup=[read(RAW/'sessions'/s/'setup.json') for s in sorted(sessions)]
    lines=['# R14C 同场计时','',
      '每轮用同一张卡和同一份观测测六条路径。先测 40 个任务的初态 0，再测初态 17、34。每两轮左移一次起点，奇数轮逆序，完整 120 轮中每路在每个位置各出现 20 次。每次启动、每种回放、每路各预热 20 轮。完整轮原子提交，不按耗时筛选。',
      '', '## B1 无插桩端到端耗时',
      '', '表中单位为毫秒。计入路径分派、双目变换、状态堆叠、模板与文本缓存查找、设备传输、当前观测下的视觉与动作前向、求解、反归一化、回传 CPU 和夹爪转换。仅在请求起止同步。加载模型、读取静态嵌入文件、读图、排队、网络、模拟器及输出校验均在计时外。']
    rows=[]
    for r in a:
        k=r['case']
        ref='F150' if k in CASES[:3] else 'F60'
        v=pairs[k,ref]
        rows.append([k,*[num(r[t]) for t in ('mean_ms','p50_ms','p95_ms')],ref,num(v['saved_ms']),
                    num(v['speed'])+'× ['+num(v['speed_lo'])+', '+num(v['speed_hi'])+']'])
    lines+=table(['路径','均值','p50','p95','同 N 全深','节省','倍速及 95% 区间'],rows)
    lines+=['','正节省表示候选更快。节省取同轮参照减候选的均值，倍速为参照均值除候选均值。对 120 轮有放回重抽 10,000 次，每轮保留全部路径，用百分位数计算区间。共享卡负载可能随时间变化。全深参照下的节省包含跳过整轮的贡献。']
    rows=[]
    for k,ref in [('BS5-90','P90-B'),('BS2-42','P42')]:
        v=pairs[k,ref]
        rows.append([k,ref,num(v['saved_ms'])+' ['+num(v['saved_lo_ms'])+', '+num(v['saved_hi_ms'])+']',
                    num(v['speed'])+'× ['+num(v['speed_lo'])+', '+num(v['speed_hi'])+']',
                    v['faster_rounds']+'/120',num(v['forward_speed'])+' / '+num(v['reverse_speed'])])
    lines+=table(['拆分','整轮','节省及 95% 区间','倍速及 95% 区间','更快轮数','正序 / 逆序倍速'],rows)
    lines+=['','[每轮数据](b1_rounds.csv) · [部署时延](b1.csv) · [同轮配对](b1_paired.csv) · [初测](first40/b1.csv) · [输入及顺序](../../checks/bench/b1_inputs.json)','',
      '## 独立插桩回放','',
      'B1 复测 120 条首帧，B4 按原四槽回放 48 个完整首批，B4 单位为毫秒每批。插桩时按相同形状逐项核对归一化动作、物理动作和夹爪命令的摘要。B4 的 F60 另核对历史正式波的首批输出。',
      '', 'GPU 时长来自同流 CUDA Events，终端同步后一次读取。时间线包含共享卡争用、排队和主机发射空隙。表内分项互斥，输入传输为输入子项，其他为插桩总墙钟扣除已归属时间的带符号残差。']
    for batch in (1,4):
        lines+=['',f'### B{batch} 插桩均值']
        names=['total','input','text','vae','vision','conditioning','action','dispatch','solver','postprocess','other']
        lines+=table(['路径','总计','输入','文本','VAE','视觉','条件','动作','分派','求解','后处理','其他'],
                     [[k]+[num(z[batch,k,m]['mean_ms']) for m in names] for k in CASES])
    lines+=['','[每模块分位数](module_latency.csv) · [逐步和原轮次](action_steps.csv) · [扰动对照](profile_overhead.csv) · [模块逐轮](module_rounds.csv) · [原始时间线](bench_raw/)','',
      '分派含路径查找和每步原槽索引准备，求解含时间表构建与每步动作更新。模块表的 input_transfer 汇总图像、状态及上下文传输，含主机堆叠等待。逐步表的 core1 至 core4 表示原轮次。跳过的轮次以 skipped 标记且没有毫秒观测。各步掩码中的短横线表示整轮跳过。',
      '', '输入含双目和本体堆叠、图像及上下文传输和本体归一化。文本含模板、静态嵌入查找、动作上下文投影与文本 K/V。分词和主文本编码在先前的缓存制备阶段完成。视觉含视觉输入准备、注意力掩码及全部 30 层视觉前向，单列 VAE。条件含本体投影、初噪生成与传输和每步时间条件。动作含输入输出投影、前后段和执行的各轮共享块。后处理含反归一化、回传 CPU 及夹爪转换。',
      '', '模块表的 exclusive 表示互斥组，child 为子项，alternate 为另一种汇总，overlap 是与主时间线重叠的 CPU 观测。B1 插桩与无插桩分两遍回放，扰动对照可能包含不同时段的负载差。B4 每对请求交替先后顺序。','',
      '## 设备与一次性成本']
    rows=[]
    for setup_row in setup:
        sid=setup_row['session']
        probes={s['probe']['utc']:s['probe'] for s in samples if s['session']==sid}
        peers=set()
        for p in probes.values():peers.update(set(p['sample'].get('pids',[]))-{setup_row['pid']})
        def span(field):
            v=[]
            for p in probes.values():
                try:v.append(float(p.get('telemetry',{})[field]))
                except (ValueError,KeyError):pass
            return f'{min(v):g}–{max(v):g}' if v else 'NA'
        rows.append([str(setup_row['gpu']),setup_row['uuid'],str(len(peers)),span('clocks.current.sm'),span('utilization.gpu'),span('memory.free'),
          num(setup_row['model_setup_ns']*1e-6),num(sum(setup_row['static_preparation_ns'].values())*1e-6),num(sum(t['load_ns'] for t in setup_row['texts'])*1e-6)])
    lines+=table(['卡','UUID','其他 PID 数','SM MHz','利用率 %','空余 MiB','加载模型','准备六路','载入 40 条文本'],rows)
    lines+=['','设备为 '+ '、'.join(sorted({x['device'] for x in setup}))+'。每会话每五轮采样一次，频率、温度、功耗、进程及 CPU 负载随轮次记录。','',
        '[准备和预热](bench_raw/sessions/) · [计时日志](../../logs/bench/events.jsonl)']
    store(RES/'timing.md','\n'.join(lines)+'\n',replace=True)
