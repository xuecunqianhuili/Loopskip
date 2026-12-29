"""Publish or read back a report bound to the independently verified tables."""
from common24 import *
import csv,re
from pathlib import Path
def pp(x):return f"{x:+.2f}" if x else '0.00'
def ci(row):return f"[{pp(row['ci_low_pp'])}, {pp(row['ci_high_pp'])}]"
def hours(s):
    s=int(round(s))
    return f'{s//3600} 小时 {s//60%60} 分 {s%60} 秒'
def build(t):
    a=read('checks/audit.json');q=read('checks/reconciliation.json')
    s=read('checks/stats.json');g=read('checks/graphaudit.json');m=read('checks/metrics.json')
    check(q['status']==m['status']==a['status']==g['status']=='PASS' and s['status']=='COMPLETE','completion required')
    check(q['signature']==m['signature']==a['signature']==g['signature']==ident(),'run identity')
    check(q['verified']==fingerprint(q['verified']),'certificates')
    check(a['new_episodes']==3600 and a['five_way']==1200 and a['new_calls']==9504000,'coverage')
    delta={v['contrast']:v for v in s['overall']}
    bs=delta['B-S']; it=delta['I']
    names=dict(P='P · P42',B='B · BS2-42',S='S · Slow45-123',F='F · Fast39-123',D='D · Deep48-R1')
    txt=f"""# R24 ｜RoboCasa-GR1 两步固定路径闭环

**已完成，独立复核通过** · 新增 3,600/3,600 局 · 历史复用 2,400 局 · 五路配对 1,200/1,200 · 北京时间 {t}

|路径|来源|成功 / 局数|成功率|两步层数|每规划调用|每局调用|
|---|---|---:|---:|---:|---:|---:|
"""
    for v in s['rates']:
        k=v['path']
        check(v['successes']==a['successes'][k] and v['n']==1200 and v['calls_total']==a['calls'][k],k)
        txt+=f"|{names[k]}|{'R19A 复用' if k in 'PB' else 'R24 新增'}|{v['successes']} / 1,200|{v['percent']:.2f}%|{v['step1']}+{v['step2']}|{v['calls_per_plan']}|{v['calls_per_episode']:,}|\n"
    txt+=f"""
**唯一主比较 B−S**　第一步均为 15 层，第二步去掉 123。B 独胜 {bs['W']} 局、独负 {bs['L']} 局，净 {bs['net']:+d} 局，**{pp(bs['delta_pp'])} 个百分点**，95% 配对区间 {ci(bs)}，双侧精确 McNemar p={bs['p_exact']:.4g}。

**交互 I**　(B−S)−(F−P) = (B−F)−(S−P) = **{pp(it['delta_pp'])} 个百分点**，95% 配对区间 {ci(it)}。交互逐初态计算和重采样，不适用单对 McNemar 检验。

{Path('src/analysis.md').read_text().strip()}

## 配对差值与历史对账

方向为前者减后者。W、L 是前者独胜和独负。只有 B 与 P 等调用。除总体 B−S 外均为探索性比较。

|差值|W|L|双胜|双败|净局|差值（百分点）|95% 配对区间|双侧精确 p|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
"""
    for k,x in delta.items():
        if k=='I':continue
        txt+=f"|{k.replace('-','−')}|{x['W']}|{x['L']}|{x['both_success']}|{x['both_failure']}|{x['net']:+d}|{pp(x['delta_pp'])}|{ci(x)}|{x['p_exact']:.4g}|\n"
    n=a['decomposition']['net']
    check(n=={k:v['net'] for k,v in delta.items()},'independent decomposition')
    txt+=f"""
1,200 个键逐局对账均成立。B−P = (S−P) + (B−S) = ({n['S-P']:+d}) + ({n['B-S']:+d}) = +25 局。经 F 的分解为 (F−P) + (B−F) = ({n['F-P']:+d}) + ({n['B-F']:+d}) = +25 局。两式核对同一差异，不能当成两份证据。

固定 24 项任务。每项在 50 个初态中有放回抽样，五路与交互共用索引。沿用 R19A 的任务顺序与随机数生成器，seed 42，20,000 次，取 2.5% 与 97.5% 分位数。每个初态贡献一个整局成功位。历史初态已用于发现问题，本轮只做同清单机制分析。现场排队不能用于推断模型加速比。

## 分组与任务明细（探索性）

|组别或任务|每路分母|P|B|S|F|D|
|---|---:|---:|---:|---:|---:|---:|
"""
    with open('results/rates.csv') as f:rates=list(csv.DictReader(f))
    for k in ['Close','Novel']+[f'{i:03}' for i in range(24)]:
        by={x['path']:x for x in rates if (x['cell'] or x['scope'])==k}
        label=k if not k.isdigit() else k+' '+by['P']['task'].split('/')[-1].split('_GR1')[0]
        txt+='|'+label+'|'+by['P']['n']+'|'+'|'.join(f"{by[x]['successes']} ({float(by[x]['percent']):.2f}%)" for x in 'PBSFD')+'|\n'
    ex=g['examples']['S']; req=ex['requests'][0]
    txt+=f"""
[成功率和调用数](results/rates.csv)覆盖总体、Close 6 项、Novel 18 项和 24 项任务。[配对差值及区间](results/contrasts.csv)列出全部 27 个口径 × 7 项统计量。交互行单列逐局取值频数。

## R22 单次干预分叉（独立分母）

|划分|全部锚点|原提案 U=123|独立母轨迹|已成功继承|同前缀四路可比|A / 强制 B / F / S 成功数|
|---|---:|---:|---:|---:|---:|---|
|train|3,456|1|1|0|1|1 / 1 / 1 / 1|
|dev|1,152|2|2|0|2|1 / 1 / 1 / 1|

三次 Gate 均拒绝。A 取全程 P42，B 查 R20 强制 route 1 的同锚原件，两个 dev 的 reuse123 是同锚别名。F、S 分别取 R22 实际 route 21、41。仅在该次规划干预，后续 59、48、48 次规划回到 P42。三处四路成功位均一致，无法据此判断连续 60 次固定路径的优劣。[分叉清单和验签](checks/branches/summary.md)与正式局分开。

## 执行、原件与恢复

- 运行标识 {RUNID}，签名 {ident()}。[协议](plans/protocol.json)锁定两步原槽、方向和计分，[运行环境](checks/runtime.json)与[权重验签](checks/assets.json)记录依赖。B1、BF16、Kv=4、N=2、d=0.5、时刻 1000/500，每请求 CPU seed 42 初噪、GPU 文本重算与完整视觉预填充。固定路径不经过 Selector、Gate 或动态预算头。
- D 第一步为槽 0–8、21–29，保留 R1 与 R4 的原槽视觉 K/V。P、B 核心块各 5 次，S 为 6/6/6/5/5/5，F 为 4/4/4/5/5/5，D 各 6 次。[五路验槽及 reset](checks/proofs/)含两步速度、更新、动作包与控制。R19A 原生与 fast 的 720 步对照见[原生核验](checks/native.json)，本轮另用完整 P 工程局与既有命令和状态逐步对齐，见[工程准入](checks/ready.json)。工程数据全部排除。
- 24 个任务按环境 seed 0 的原生连续 reset 序列取 000–049。沿用 EGL、4×MSAA、RGBA32F 与 uint8 读回。每次预测 32 步，执行前 12 步，累计任一原生奖励大于零，成功后继续到 720 步。每路新增 72,000 次规划、864,000 控制步。三路共 216,000 次唯一请求、2,592,000 控制步，S、F、D 动作调用分别为 3,240,000、2,808,000、3,456,000，合计 9,504,000。
- 若只用末步奖励，以下已成功局会被漏计。{'、'.join(f"{k} {a['positive_before_zero_final'][k]} 局" for k in 'PBSFD')}。
- 正式派发 {m['started']} 至末局 {m['last_finish']}，墙钟 {hours(m['wall_seconds'])}，全程 {m['episodes_hour']:.1f} 有效局/小时。采样峰值 {m['peak_envs']} 个真实环境，模型 {m['peak_models']}、文本 {m['peak_text']}。卡 2 仅做文本计算。{m['dispatches']} 个正式分片派单，详见[分片](results/shards.csv)、[每 20 分钟检查](logs/inspections.jsonl)、[吞吐](checks/metrics.json)。
- 预检首次启动遇到设备峰值字段初始化错误，修复并接管原服务。后续为更新状态记录、文本副本和显存核算做了总控交接，工作进程保留。[交接记录](logs/recovery.jsonl)。正式异常记录 {m['issues']} 条，轨迹恢复 {m['recovered']} 局，缺失键 0。{m['closed']} 已释放本轮服务与增量租约，见[关闭记录](checks/dispatch_closed.json)。

**追溯示例**　[S 终局]({ex['row']})，配对键 {ex['pairing_key']}，分片 {ex['shard']}，仿真 PID {ex['simulator']}，模型 PID {ex['process']}。首条请求 {req['id']} 使用 [T5 日志]({req['T5_log']}) 第 {req['T5_seq']} 号响应，图 {ex['graph_id']} 对应控制步 1–12。[完整 60 条映射](checks/graphaudit.json)对应[720 步原始轨迹]({ex['trace']})，整局成功位 {int(ex['success'])}。

真实入口为 /home/shared/RoboSIM/vla-evaluation-harness，提交 a7d3f9d7f2beee0e834ed713ed0496be55cc6fd8。通过已验签的 native_harness.shard 与 NativeB1 会话，逐次进入 PredictModelServer.predict。服务使用私有 Unix socket 和进程内 B1 调用。每局日志含模型、文本、分片和命令身份。

[逐初态配对表](results/paired.csv)含 1 起首正奖励步，失败留空。历史见[复用验签](checks/history.json)，正式见[原始终局复算](checks/audit.json)、[统计输出](checks/stats.json)和[独立数值对账](checks/reconciliation.json)。

## 复现

    cd /home/jmguo/code/LooSkip/Agent/R24
    ./launch.sh status
    ./launch.sh start
    ./launch.sh resume
    ./verify.sh

已完成时启动和续跑命令只返回状态。只读复算命令与分阶段操作见[操作手册](RUNBOOK.md)。本轮没有启动训练、额外种子或专项计时。
"""
    return txt
def main():
    write='--write' in sys.argv
    check(write or '--verify' in sys.argv,'--write or --verify')
    p=Path('RETURN.md')
    check(p.resolve()==D/'RETURN.md','report location')
    current=read('STATUS.json')
    t=now() if write else current['updated_bjt']
    data=build(t)
    for f in re.findall(r'\]\(([^)]+)\)',data):check(Path(f).exists(),f)
    a=read('checks/audit.json')
    if write:
        check(read('checks/dispatch_closed.json')['jobs']=={} and not get('state/jobs.json'),'still active')
        m=read('checks/metrics.json')
        final=dict(current,updated_bjt=t,phase='complete',status='PASS',verified=3600,S=1200,F=1200,D=1200,
          five_paired=1200,B_S=1200,S_F=1200,eta=None,models=0,text=0,live_environments=0,assigned=0,controller=None,
          model_pids=[],text_pids=[],sim_pids=[],quarantine=[],mean_h=m['episodes_hour'],elapsed_s=m['wall_seconds'],
          successes=a['successes'],formal_end=m['last_finish'],audit=sha('checks/audit.json'),return_sha256=hashlib.sha256(data.encode()).hexdigest())
        put('STATUS.json',final)
        put(p,data)
    status=read('STATUS.json')
    check(p.read_text()==data and sha(p)==status['return_sha256'] and status['successes']==a['successes'] and
          status['phase']=='complete' and status['verified']==3600 and status['five_paired']==1200,'readback')
    print('PASS',str(p.resolve()),sha(p))
if __name__=='__main__':main()
