import os,json,time,datetime as dt
from pathlib import Path as P
W=P(os.environ['WORK']);R=os.environ['RUN_ID']; assert W==P.cwd()
def load(p):return json.load(open(p))
def render():
 s=load('STATUS.json');assert s['run_id']==R and s['WORK']==str(W)
 now=dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(timespec='seconds')
 first=s['results'].get('harness_clean',[])
 first_path=first[0] if first else None
 lines=['# R23 阶段回执','',f"北京时间 {now}　原生工程局 {s['native']}，harness 工程局 {s['harness']}。"]
 if first_path:
  f=load(P(first_path)/'result.json')
  lines+=['',f"首个框架终局为 {f['task']} / {f['setting']}，seed {f['seed']}，指令 “{f['instruction']}”。",f"实际规划 {f['plans']} 次，执行 {f['steps']} 步，原生终止原因 {f['termination']}，成功位 {int(f['success'])}，墙钟 {f['wall_s']:.3f} 秒。",f"eval ID 为 `{f['eval_id']}`，shard 为 {f['shard_id']}，服务 PID 为 {f['service_pid']}，服务卡 `{f['gpu']}`，渲染卡 `{f['render']['uuid']}`。",f"逐步原件见 `{f['steps_file']}` 和 `{first_path}/sim_steps.jsonl`。"]
 else:lines+=['','尚无 harness 首局终局记录。']
 lines+=['',f"当前运行环境进程 {s['environments']} 个，模型服务 {len(s['services'])} 个。多环境吞吐待核查。",'','| 策略 | Dev200 已完成 | 成功率 | 实测调用 | 独立 B1 |','|---|---:|---:|---:|---|','| Fixed42 | 0 / 200 | — | — | B1_PENDING |','| Adaptive | 0 / 200 | — | — | B1_PENDING |','',f"配对 {s['dev_pairs']} / 200，训练更新 {s['training_updates']}。当前尚无配对结论。未派发正式评测。",'','## 状态与证据','',f"运行阶段为 `{s['stage']}`。{s['bottleneck']}。",f"最近的进程日志为 `{s['latest_log']}`。",f"run_id 为 `{R}`。",f"工作区为 `{W}`。",'','官方提交、原件摘要、依赖和精确配置见 [protocol.json](plans/protocol.json)、[环境版本](plans/environment.txt)、[工程签名](plans/engineering.sha256)。[状态](STATUS.json)、[阶段日志](logs/progress.jsonl)、[命令原件](logs/commands.jsonl) 和 [本次断点](runtime/state.json) 均在此目录。']
 for k,paths in s['results'].items():
  for p in paths:lines+=['',f'- {k} 的终局原件为 `{p}/result.json`。']
 lines+=['','## 本轮入口','','首次启动记录如下。已启动的工作区只能使用续跑命令。','', '```bash',f'bash {W}/bin/control {W} {R}','```','','同一 run_id 续跑命令如下。','', '```bash',f'bash {W}/bin/resume {W} {R}','```','']
 t=W/'runtime/receipt.md';t.write_text('\n'.join(lines));t.replace(W/'RETURN.md')
if __name__=='__main__':render()
