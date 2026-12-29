"""Build the R23 receipt solely from the signed engineering receipt, paired audit and independent recount."""
import sys,os,json,hashlib,re
from pathlib import Path as P
from master import W,R,now,read,sha
assert sys.argv[1:]==[str(W),R] and W==P.cwd()
a=read('checks/dev200.json')
c=read('checks/recount.json')
f=read('runtime/final_seal.json')
s=read('STATUS.json')
assert all(x['run_id']==R for x in (a,c,s,f))
assert a['dev_pairs']==200 and a['status']=='audited' and a['signature']==f['signature']
assert c['paired_sha256']==sha('checks/dev200.json') and c['episodes_csv_sha256']==sha('checks/recount.csv')
assert s['dev_pairs']==200 and not s['active']
assert all(sha(k)==v for k,v in f['files'].items())
kind=['Fixed42','Adaptive']
modes=['clean','randomized','overall']
g=a['groups']['overall'];ad=g['Adaptive'];fx=g['Fixed42']
assert all(g[k]['n']==g[k]['exact_manifest_inputs']==200 and g[k]['requests']==read('checks/dev_'+k+'.json')['requests'] for k in kind)
assert g['initial_exact']==200
engine=P('checks/interim.md').read_text()
intro=engine.split('## 开发确认')[0].replace('# R23 阶段回执','# R23 RoboTwin 2.0 运行回执')
intro=re.sub('截至北京时间 [^，]*，',f'截至北京时间 {now()}，',intro)
text=[intro.strip(),'','## Dev200 配对结果','',f'本轮 `{R}` 在 `{W}` 完成 400 个开发评测原生终局，共 4,335 次规划、98,948 个控制步。已逐项核对 200 对初态、任务、设置、种子、指令、相机及噪声。{g["first_feature_matches"]}/200 对首个路由特征摘要相同。', '']
report=P('checks/dev200.md').read_text().split('|设置|有效对|',1)[1]
stats='|设置|有效对|'+report.split('## B1 延迟')[0].strip()
primary=stats.split('|设置|策略|')[0].strip()
budget='|设置|策略|'+stats.split('|设置|策略|')[1].strip()
text.extend([primary,'',P('checks/conclusion.md').read_text().strip(),'','### 计算量与局内切换','',budget,''])
for k in kind:
 t=g[k];stats=c['groups']['overall'][k]
 text.append(f'- {k} 共执行 {t["control_steps"]:,} 个控制步，{t["requests"]:,} 次规划，按 39、42、45 顺序的真实档位次数为 {t["budget_counts"]["39"]:,}、{t["budget_counts"]["42"]:,}、{t["budget_counts"]["45"]:,}。Gate 通过 {stats["split_gate"]:,} 次，局内实际路径改变 {t["route_switches"]:,} 次，每局累计调用的中位数为 {t["median_calls_per_episode"]:.1f}。')
assert a['B1']['status']=='B1_PENDING'
text.extend(['','**独立 B1 为 B1_PENDING，合格样本 0。** [同卡交错测量预检](checks/b1_attempt01.json) 时观察到外部显存预留变化。两组进程全部退出后，[三次 NVML 复测](checks/b1_final_availability.json) 均观察到 8 张卡上有外部活跃计算。下表中的服务耗时包含共享设备负载，不能作为独立延迟或模型加速比。','','### 评测吞吐与恢复','','每组 5 个逻辑分片、2 个 B1 推理服务，实际环境进程随共享资源动态增减。按首个有效局开始到最后一个有效局结束计时，包含区间内的等待、退让和原键恢复。显存为同轮完成有效局的进程采样峰值。','','|策略|有效局|并发有效局峰值|墙钟秒|有效局/小时|建场均值秒|排队均值毫秒|服务均值毫秒|环境 / 服务单进程峰值 MiB|框架异常 / 未提交尝试|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
for k in kind:
 q=read('checks/dev_'+k+'.json');r=c['runs'][k]
 assert abs(q['ep_per_hour']-r['ep_per_hour'])<1e-5 and r['registered_errors']==r['pre_model_errors']
 p=r['peak_sample_mib']
 text.append(f"|{k}|200|{r['concurrent_active_episodes']}|{r['wall_s']:.1f}|{r['ep_per_hour']:.2f}|{q['build_s']:.2f}|{q['queue_ms']:.2f}|{q['service_ms']:.2f}|{p['env']} / {p['service']}|{r['registered_errors']} / {r['uncommitted']}|")
text.extend(['', '所有框架异常均为策略请求之前的建场异常。未提交尝试包括共享资源退让时中断且未到终局的局。逐项清单见 [独立重算及异常目录](checks/recount.json)。没有对任何已达原生终局的键再抽样。Fixed42 的一个原键在 13 次专家失败后，先按原建场进程次序复建 7 个筛选候选，再进入原签名分片，详见 [记录](logs/priming.jsonl)。前序候选没有策略请求，未计分。','',
'**399 局按原录制规则通过，1 局按原生终局补充审计。** Adaptive 的 `dev.place_burger_fries.clean.53580001` 在第 220 步原生成功。服务完成 10 次请求、420 次动作块调用。让卡导致进程在框架写库前收到 SIGTERM。原仿真日志缺少 closed，服务最终 result 为空。保留这两份原件，未重跑。用全部 220 条控制、仿真步、动作包、边界观测与原生终局复核后，经 EpisodeRecorder 恢复该条和队列完成位。试写库与提交时摘要一致。此局采用原生 setup_s 和最后控制结束时刻，框架收尾耗时未知。原生墙钟 66.1704 秒。[恢复凭证](checks/recovery_104d6901-8a0c-4722-9112-a7464e054d82/proof.json)、[恢复前数据库](checks/recovery_104d6901-8a0c-4722-9112-a7464e054d82/before.sqlite)、[原始事件](records/'+R+'_dev_Adaptive/episodes/104d6901-8a0c-4722-9112-a7464e054d82/sim_events.jsonl)、[补充审核差异](checks/audit_extension.diff)。','',
'### 逐局原件与独立复算','',
'[逐局 CSV](checks/recount.csv) 包含每局目录、sid、eid、终止原因、累计调用和逐请求路径。[成对原件索引及统计](checks/dev200.json) 含每个键的两组结果、服务调用、原槽、特征与噪声摘要。[配对报告](checks/dev200.md) 含直接复算命令。每个 episode 目录的 controls.jsonl 和 sim_steps.jsonl 对应逐步控制，requests.jsonl 与 service_requests.jsonl 对应两端请求，plans/NNNN 中存放原生输入、动作包和模型张量。',''])
for k in kind:
 ev=R+'_dev_'+k
 text.append(f'- {k} 使用 `{ev}`。[分片目录](records/{ev}/episodes) 和 [框架数据库](records/{ev}/recording-{ev}.sqlite)。')
text+=['',f'协议摘要为 `{sha("plans/protocol.json")}`，最终运行封存清单摘要为 `{sha("runtime/final_seal.json")}`。逐请求核验入口为 [paired_recovered.py](checks/paired_recovered.py)，仅上述一个 eid 使用 [补充规则](checks/recording_exception.py)。独立计数入口为 [recount.py](checks/recount.py)。其输入直接来自原生事件和物理块记录，并独立核对 McNemar、唯一终局与预算。','',P('checks/receipt_methods.md').read_text().strip(),'','## 工程原件绝对路径','','- native_clean 的终局原件为 '+engine.split('- native_clean 的终局原件为 ')[1].strip(),'']
body='\n'.join(text)
for l in re.findall(r'\]\(([^)]+)\)',body):
 if not l.startswith('https://'):assert P(l).exists(),l
(W/'checks/receipt_preview.md').write_text(body)
print('preview',len(body),sha('checks/receipt_preview.md'))
