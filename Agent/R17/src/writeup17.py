"""Generate the research receipt after the two independent score audits."""
from pathlib import Path
import csv
from common import read,digest
from evalproto import atomic
def table(head,rows):
    def row(r):return '| '+' | '.join(map(str,r))+' |'
    return '\n'.join([row(head),row(['---']*len(head))]+[row(r) for r in rows])
def write(name,text):
    atomic(Path(name),(text.rstrip()+'\n').encode(),raw=True)
def pct(x):return f'{100*x:.2f}%'
def ms(x):return f"{x:+.2f}"
def ci(x):return f'[{x[0]:+.2f}, {x[1]:+.2f}]'
def main():
    s=read('results/summary.json')
    a=read('checks/pairs_audit.json')
    l=read('checks/labels.json')
    f=read('checks/fit.json')
    d=read('plans/deployment.json')
    n=read('checks/native_reset.json')
    dis=read('checks/disjoint.json')
    h=read('checks/history.json')
    t=read('results/latency.json')
    o=read('results/offline.json')
    assert s['episodes']==a['episodes']==2000 and a['success']==s['success'] and a['status']=='PASS'
    assert f['signature']==d['fit_signature'] and l['main']==read('checks/audit_fit.json')['paired']
    assert t['status']=='PASS' and s['violations']==0
    both={(v['baseline'],v['scope']):v for v in s['pairs']}
    def result(m,scope='all'):
        p=both.get((m,scope))
        return '缺完整配对' if not p else f"{p['W']} 胜 {p['L']} 负，净 {p['net']:+d} 局"
    p=both.get(('BS2-42','all'));r=both.get(('R16','all'))
    ref=t['extra']['BS2-42'];extra=ref['mean_ms'];b1=t['cases']['R17']['mean_ms']
    if p and p['net']>0 and p['p_exact']<.05 and extra<=5 and r and r['net']>0:
        decision='建议优先试用 R17。对强静态路径的正净胜通过双侧检验，同场平均开销也在目标内。'
    elif p and p['net']>0:
        decision='R17 在本轮取得正净胜。结合配对证据和推理成本，暂保留 BS2-42 为默认路径。'
    elif p:
        decision='建议继续以 BS2-42 为默认路径。R17 在相同逻辑预算下未取得正净胜，静态方案也省去了两个路由头。'
    else:decision='缺少完整的主配对证据，暂不推荐更换部署。'
    if p:
        sig=('检出差异' if p['p_exact']<.05 else '未检出显著差异，不能推断等效')
        significance=f"主比较的双侧精确 McNemar p={p['p_exact']:.6g}，{sig}。"
    else:significance='主比较的配对信息不全。'
    suite=[('libero_spatial','Spatial'),('libero_object','Object'),('libero_goal','Goal'),('libero_10','Long')]
    total=s['success'];long=s['suite_success']['libero_10']
    title=table(['合计']+[name for _,name in suite]+['平均整局','同步 B1'],[
        [f"{total}/2000 · {pct(total/2000)}"]+[f"{s['suite_success'][k]}/500" for k,_ in suite]+[f"{s['mean_s']:.2f} s",f'{b1:.2f} ms']])
    tr=l['train'];dv=l['dev'];m=o['methods']
    summary=f"""# R17 · 单次分叉收益训练的 Gate

{title}

**对 BS2-42** {result('BS2-42')}。**对 R16** {result('R16')}。Long 对 R16 {result('R16','Long')}。

同场 B1 对 F150 加速 {t['extra']['F150']['ratio']:.3f}×，对 F60 加速 {t['extra']['F60']['ratio']:.3f}×。相对 BS2-42 额外 {ms(extra)} ms，95% 区间 {ci(ref['mean_ci95_ms'])} ms。

训练中 {tr['anchors']} 个主配对有 {tr['rescues']+tr['new_failures']} 次终局改变，来自 {tr['nonzero_roots']} 条独立母轨迹。开发集单次干预相对 P42 的加权收益为 {m['R17']['G']*100:+.4f} 个百分点，相对旧开关变化 {o['gate_change']*100:+.4f} 个百分点。完整闭环相对 R16 {result('R16')}。{significance}{decision}

阶段目标 1,950 局与最终目标 1,970 局分别相差 {total-1950:+d} 和 {total-1970:+d} 局。B1 额外耗时{'达到' if extra<=5 else '未达到'}平均不超过 5 ms 的目标。没有据此追加训练、调门限或重跑计分局。
"""
    if f['all_zero']:summary+='\n训练标签全零，解退化为 P42，没有学出自适应决策。\n'
    elif f['one_sided']:summary+='\n训练中非零标签仅有一个方向，解的解释受此限制。\n'
    elif s['distinct_masks']==1:summary+='\n正式闭环只执行过一种路径，未观察到按请求改变路径的行为。\n'
    hist=[]
    for case in ['BS2-42','R16','P42','F60','F150']:
        z=h[case]
        hist.append([case,z['verified'],z.get('success','缺'),z.get('long','缺'),len(z.get('gaps',[])) if z['verified'] else '无法核验'])
    comparisons=table(['对照','范围','W/L','同胜','同败','净局数','百分点','95% 区间（百分点）','双侧 p'],[
        [x['baseline'],x['scope'],f"{x['W']}/{x['L']}",x['common_success'],x['common_failure'],f"{x['net']:+d}",f"{x['pp']:+.2f}",ci([x['low95_pp'],x['high95_pp']]),f"{x['p_exact']:.6g}"] for x in s['pairs']])
    latency=[]
    for k in ('F150','F60','P42','BS2-42','R16','R17'):
        case=t['cases'][k];v=t['extra'].get(k)
        latency.append([k,*[f"{case[x]:.2f}" for x in ('mean_ms','p50_ms','p95_ms')],
            (ms(v['mean_ms'])+' '+ci(v['mean_ci95_ms'])) if v else '—',
            (f"{v['ratio']:.3f} "+ci(v['ratio_ci95'])) if v else '—'])
    latency_table=table(['路径','均值 ms','p50','p95','R17 − 对照 ms [95%]','对照 / R17 [95%]'],latency)
    dynamic=table(['方法','请求','30 层','27 层','涉及任务/局','相邻切换','B4 批数','物理调用','占位率','局/小时'],[
        [name,v['requests'],pct(v['full_last']),pct(v['split_last']),f"{v['affected_tasks']}/{v['any_split_episodes']}",
         f"{v['switches']}/{v['adjacent']} · {pct(v['switch_rate'])}",v['batches'],v['physical_calls'],
         pct(v['padding_fraction']),f"{v['episodes_per_h']:.1f}"] for name,v in s['dynamic'].items()])
    suite_table=table(['套件','成功','超时','请求','末步 30 层','末步 27 层','相邻切换','均秒','p95 秒'],[
        [name,v['success'],v['timeouts'],v['requests'],v['full_last'],v['split_last'],f"{v['switches']}/{v['adjacent']}",f"{v['mean_s']:.2f}",f"{v['p95_s']:.2f}"] for key,name in suite for v in [s['by_suite'][key]]])
    counts=table(['集合','根','锚点','挽回','新增失败','同胜','同败','胜负涉及根'],[
        [name]+[l[name][k] for k in ('roots','anchors','rescues','new_failures','both_success','both_fail','nonzero_roots')] for name in ('train','dev','dev123')])
    gains=table(['单次干预','加权 G','W/L','加权拆分率','接受组 W/L · 根','拒绝组 W/L · 根'],[
        [k,f"{v['G']:+.7f}",f"{v['wins']}/{v['losses']}",pct(v['split_rate']),
         f"{v['accept_wins']}/{v['accept_losses']} · {v['accept_roots']}",f"{v['reject_wins']}/{v['reject_losses']} · {v['reject_roots']}"] for k,v in m.items()])
    selection=table(['λ','训练目标','加权 G','拆分率','方程残差','FP32 最大差','开发翻转','入选'],[
        [v['lambda'],f"{v['loss']:.8f}",f"{v['G']:+.7f}",pct(v['split_rate']),f"{v['residual']:.3g}",
         f"{v['dev_max_export_error']:.3g}",v['dev_decision_flips'],'是' if v['selected'] else ''] for v in f['selection']])
    diagnostic=f"""## 真实标签与有效样本

{counts}

共 {l['total_roots']} 条独立 P42 母轨迹，{l['main']} 个主配对，额外计算 {l['extra_123']} 个开发 123 对照，重用 {l['reused_123']} 个同掩码分叉，另有 {l['null_roots']} 个抽查根完整执行 P42 后缀。首块命令相同的主配对 {l['identical_first']} 个，全部计入。胜负为相对同状态 P42 的终局差，同根内锚点相关。

按母轨迹规划次数三等分，各段独立哈希取一个锚点，短轨迹取全部边界。干预一次后用分支自己的观测继续固定 P42，每个锚点都采用旧开关回退前的 Selector 提案。正式评测每次重新决策，因此开发 G 只描述这批 P42 状态的单次干预。

## 冻结组件与开关

{selection}

仅拟合 Gate 输出层 64 个权重和一个偏置。按任务、根、根内锚点逐层等权，用训练集估计隐藏向量的均值和尺度。FP64 求解，额外标准化折入 FP32 线性层。λ={d['lambda']} 在开发集按实际四槽算子的严格正决策选出，阈值为 0。开发集参与选权。冻结 F5、R16 Selector、输入变换及 Gate 隐层，逐张量复核。三次统计阶段分别验证第 3 片中断恢复至第 6 片与连续累计一致。

{gains}

接受和拒绝组列出对应提案本身的胜负与组内独立根数，固定 123 行取其自身干预。提案相对固定 123 的加权差为 {o['proposal_minus_123']:+.7f}。只对既定提案做事后理想开关的收益为 {o['ideal_gain']:+.7f}，没有穷举其他掩码。R17 相对 R16 改变 {o['gate_change']:+.7f}，其中减少误开贡献 {o['avoided_net']:+.7f}，额外挽回贡献 {o['rescued_net']:+.7f}，漏掉 {o['missed_positive']} 个正例。分组非零根及近零翻转见 `results/dev_methods.csv` 和 `results/dev_selection.csv`。

采样分布、标签来源和拟合范围同时变化，无法将闭环变化单独归因于损失函数。块偏好仍由原 Selector 给出。固定预算只改变两步之间的分配。

## 重置与复放证据

首次尝试发现软重置在部分站点重复叠加夹具位置，已将早期候选根放入 `review/discarded_reset_v1`，未进入正式母轨迹。修复后每次恢复夹具原始 MJCF 位姿，再交给原生 BDDL 采样。所有根先执行 30 次空动作，非法初始化和重试记录见 `checkpoints/roots`。正式根及工程根共记录 {sum(dis['rejections'].values())} 次拒绝，独立核验三集合布局冲突 {dis['collisions']}。原始和稳定状态均按任务排重，非机器人关节与物体放置坐标统一精度，四元数符号规范化。

40 项独立重置检查逐位核对同一执行路径。硬重编译对照额外调用物理前向，原始放置与夹具逐位一致，稳定后不同的任务有 {n['hard_stable_differences']} 项，最大绝对差 {n['hard_stable_max_abs']:.5g}。详见 `checks/native_reset.json`。正式分叉仅用同一原生重置，按原槽从根逐条重放控制前缀，逐位检查状态、时钟、输入、初噪及空干预后续命令和终局。四套件隔离工程波 48 个空干预通过。Goal 的首个工程任务是开抽屉，在独立拾取任务上补测 12 个空干预，覆盖夹爪切换附近的状态。两次工程检查的全部样本均不计入拟合或正式评测。生产复放不放宽容差。
"""
    res=s['resources']
    collection=table(['阶段','墙钟小时','等卡秒','GPU 小时','每小时条数','控制步/秒'],[
        [k,f"{v['wall_s']/3600:.2f}",f"{v['wait_s']:.1f}",f"{v['gpu_h']:.2f}",f"{v['per_hour']:.1f}",f"{v['control_steps_per_s']:.2f}"] for k,v in res['collection'].items()])
    report=summary+f"""
## 配对闭环

{comparisons}

W 只计 R17 成功，L 只计对照成功。按任务内初态配对重抽 20,000 次，种子 42。Long 有 500 局。以下为复用的历史记录，配对核对套件、任务、初态号、稳定状态、波槽、首帧、初噪及留存的首个输入和本体。F150 缺直接输入与本体哈希。未通过逐局核对的对照不做完整配对，字段差异 {len(s['pair_gaps'])} 条。

{table(['历史路径','核验局数','成功','Long 成功','缺波'],hist)}

## 同场 B1

{latency_table}

设备 `{t['uuid']}`。同一输入每轮六条路径，正反交错，各 20 次预热和 120 次正式同步端到端计时。区间按整轮配对重抽。F150 到 F60 包含去噪步数变化。逐模块插桩单列在 `results/module_latency.csv`，主机等待与设备时间可能重叠。

## 路由与运行成本

{suite_table}

{dynamic}

每请求逻辑调用 42 次，合计 {s['logical_calls']} 次。末步 30 层 {s['full_last']} 次、27 层 {s['split_last']} 次，违规 {s['violations']} 次。每批物理调用按活跃槽的并集与交集复核，合计超出固定批次调用 {s['physical_calls']-42*s['batches']} 次。各路径分布见 `results/routes.csv`。

正式评测墙钟 {res['eval_wall_s']/3600:.2f} 小时，等卡 {res['waiting_s']:.1f} 秒，占用 {res['eval_gpu_h']:.2f} 卡时，吞吐 {res['episodes_per_h']:.1f} 局/小时。整局从稳定后到本槽终止，含超时，p95 为 {s['p95_s']:.2f} 秒。各任务及共同成功局的配对耗时见 `results/per_task_time.csv`，跨时段共享负载会影响墙钟。

{collection}

{diagnostic}
## 入口

部署包 `weights/router.pt`，SHA256 为 `{d['router_sha256']}`。从 R17 根目录执行 `bash reproduce_commands.sh --verify` 可从原始记录只读复核。运行签名见 `plans/run.json`，分叉原始命令、规划和终局见 `collection/`，正式逐波记录见 `recordings/`。CSV 可用 `pandas.read_csv` 读取，NPZ 使用 `numpy.load(...,allow_pickle=False)`。逐局定位键为套件、任务、初态号、波号、槽号，分叉键为 `root_key`、锚点步号及掩码，明细在 `results/labels.csv`。
"""
    write('review/diagnosis.md','# R17 分叉诊断\n\n'+diagnostic)
    write('results/final.md',report)
if __name__=='__main__':main()
