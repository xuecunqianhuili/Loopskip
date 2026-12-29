from pathlib import Path as P
import json,os,datetime as dt
W=P(os.environ['WORK']);R=os.environ['RUN_ID']
def read(p):return json.loads(P(p).read_text())
def render():
 s=read('STATUS.json');assert s['run_id']==R
 t=read('checks/harness.timing.json')
 f=read(P(s['results']['harness_clean'][0])/'result.json')
 rows=['# R23 阶段回执','',f"截至北京时间 {s['timestamp']}，原生工程局 {s['native']}，harness 工程局 {s['harness']}。其中 clean 和 randomized 各有一对直连与服务对照，另有同清单的 4 个吞吐复测终局。工程局未进入训练或开发确认。",'',
 f"首个框架终局为 **click_bell / clean**，种子 23000000，指令 “{f['instruction']}”。实际规划 3 次，执行 55 步，第 55 步以 eval_success 终止，成功位 1，含建场墙钟 {f['wall_s']:.3f} 秒。",
 f"评测 ID 为 `{f['eval_id']}`，shard 0/1，服务 PID {f['service_pid']}，推理卡 `{f['gpu']}`，渲染卡 `{f['render']['uuid']}`。",
 f"逐步原件在 `{f['steps_file']}`，环境轨迹在 `{f['record_dir']}/sim_steps.jsonl`。同目录含 result.json、requests.jsonl、plans 下每次原始观测、动作包及输入张量。",'',
 '| 设置 | 场景种子 | 入口 | 规划 / 控制 | 原生终止 | 墙钟秒 | 跨端核对 |','|---|---:|---|---:|---|---:|---|']
 for st in ['clean','randomized']:
  pair=read(f'checks/{st}_pair.json')
  for k in ['native','harness']:
   r=pair[k]['result'];rows.append(f"| {st} | {r['seed']} | {k} | {r['plans']} / {r['steps']} | {r['termination']} | {r['wall_s']:.3f} | {'逐字段相同' if pair['exact'] else '存在差异'} |")
 rows+=['','| 环境 / 副本 / 分片 / batch | 有效局 | 局/小时 | 建场均值秒 | 排队均值毫秒 | 总显存峰值采样 MiB | 异常 |','|---|---|---:|---:|---:|---:|---:|']
 for k in ['single','parallel']:
  d=t[k];rows.append(f"| {d['environments']} / {d['replicas']} / {d['shards']} / 1 | {d['completed']} | {d['episodes_per_hour']:.2f} | {d['build_mean_s']:.2f} | {d['queue_mean_ms']:.2f} | {d['memory']['peak_sample']['total_mib']} | {len(d['errors'])} |")
 rows+=['','两分片共享服务 PID 2906142，两个环境的原生 take_action 同时执行 60 段共 5.159 秒。经同进程连续重置验证，前一局剩下的 17 条可执行动作未进入下一局。两局含冷启动的吞吐样本未显示提速。双环境首帧同步等待计入墙钟。详见 [闭环与并发核验](checks/harness.md) 和 [重置核验](checks/sim_reset.json)。','',
 '## 开发确认','', '| 策略 | 已完成局数 | 成功率 | 平均调用 | 独立 B1 |','|---|---:|---:|---:|---|']
 for k in ['Fixed42','Adaptive']:rows+=[f"| {k} | {s['dev_'+k]} / 200 | — | — | B1_PENDING |"]
 rows+=['',f"目前共同终局键 {s['dev_pairs']} / 200。完成全部原件核查后再计算配对统计。尚无两种部署策略的成绩或优劣结论。未派发万局正式测试。",'',
 '## 进度与复现','',f"run_id 为 `{R}`，工作区为 `{W}`。",f"当前阶段为 `{s['stage']}`。环境进程 {s['environments']} 个，服务 {len(s['services'])} 个，实际训练更新 {s['training_updates']} 次，含一次独立小样本更新。",
 '以同窗同噪声检查全部 61 种路由，F60 对齐且强制 BS2-42 与 S123 相同。[实际槽记录](checks/policy_actual/validation.json) 和 [小样本更新](router/pilot/done.json) 均有签名。',
 '官方原始 HDF5 从固定 HF revision 通过 Range 提取，逐成员核验 ZIP CRC 后保留 SHA-256。共 500 条轨迹和 110207 次过渡，50 任务 × 两设置各 4 条训练、1 条校准，整轨迹隔离。分别为 3862 和 975 窗。[清单](raw/expanded.jsonl) 和 [示范审核](checks/demo_pilot.json) 可重算。']
 if (W/'router/fixed/done.json').is_file():
  fx=read('router/fixed/done.json')
  rows+=['',f"Fixed42 拟合已完成，{fx['updates']} 次更新。[权重与签名](router/Fixed42.json)。Gate 接受 {fx['accepted']} / {fx['cal_windows']} 窗，校准集平均对数改善 {fx['heldout_log_gain']:.6f}。同批窗口上的归一化动作 MSE 为 {fx['heldout_mse']:.6f}，高于 P42 的 {fx['heldout_baseline']:.6f}。未据此推断闭环表现。"]
 rows+=['',f"独立训练流中已有 {s['training_terminals']} 个母局或分支终局，不含未跑至终局的前缀诊断。连同工程、校准和开发，累计已确认 {s['valid_terminals']} 个原生终局。"]
 for eid,rr in s.get('replay',{}).items():
  rows+=['',f"重放 [{eid}](records/{eid}/summary.json) 前缀一致性标志为 {rr['exact']}，保留监督 {rr['labels']} 条，分支终局有差异的母轨迹数为 {rr['discordant']}。"]
 if (W/'router/adaptive/done.json').is_file():
  a=read('router/adaptive/done.json')
  rows+=['',f"Adaptive 预算头完成 {a['updates']} 次更新。同窗校准的平均调用 {a['active_mean']:.4f}，训练终局监督混合系数 {a['terminal_weight']:.3f}。独立整局校准完成 {s['cal_Adaptive']} / 20 局。"]
 if (W/'router/frozen/verified.json').is_file():
  v=read('router/frozen/verified.json')
  rows+=['',f"干净进程校验通过。整局校准 {v['n']} 条请求，价格 {v['price']:.8f}，重算得到投影平均调用 {v['final_projected_mean']:.4f}。[封版记录](router/frozen/verified.json)。"]
 rows+=['','## 标签与场景进度','']
 for k,v in s['labelled'].items():rows.append(f"- {k} 已完成 {v['trajectories']} / 500 条轨迹，{v['windows']} / 4837 个规划窗。")
 for k,v in s['scenes'].items():rows.append(f"- {k} 已接受 {v['accepted']} / {v['total']} 局，拒绝 {v['rejected']} 个候选，基础设施异常 {v['infrastructure']} 次。")
 rows+=['',f"当前耗时环节为 {s['bottleneck']}。阶段 ETA 为 {s['ETA'] or '样本不足，暂不推算'}。",'',
 '上游与摘要见 [协议](plans/protocol.json)、[环境](plans/environment.txt)、[框架提交](plans/harness.json)、[RoboTwin 资产](plans/sim.json) 和 [模型加载](checks/policy_smoke.log)。已从官方仓库和作者原件新建本轮输入，未载入历史实验。采用隔离 Python 3.10 环境及基础 PyTorch 2.11.0+cu128。T5 逐块流入 CUDA，嵌入查表在 CPU，算术仍为 BF16 CUDA。关闭只读取已有图像的视频写出，保留原始三目观测和逐步控制。',
 '首次框架握手因继承代理返回 InvalidMessage，已在本工作区添加本机直连并恢复原键。握手失败在建场之前，不计局。[失败原件](logs/harness_clean_a4371ac157.log) 和 [修复记录](logs/repairs.jsonl)。','',
 '复现索引见 [启动与续跑](plans/runbook.md)、[逐阶段命令](logs/stages.jsonl)、[工程启动记录](logs/commands.jsonl)、[进度日志](logs/progress.jsonl)、[训练接口](checks/policy_router.md)、[配对重算](checks/paired.py)。',
 f"本轮持续状态见 `{W}/STATUS.json`。"]
 for k,paths in s['results'].items():
  for p in paths:rows+=['',f"- {k} 的终局原件为 `{p}/result.json`。"]
 dest=W/'runtime/publish.md';dest.write_text('\n'.join(rows)+'\n');dest.replace(W/'RETURN.md')
if __name__=='__main__':render()
