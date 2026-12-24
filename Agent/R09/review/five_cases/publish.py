"""Publish a dated five-case snapshot while the fixed last run proceeds independently."""
import csv,datetime as dt,math,os,re
from pathlib import Path
from common import OUT,C,LOG,read,digest,canonical,save
R=Path(__file__).resolve().parent
ev=read(R/'evidence.json')
ana=read(R/'analysis.json')
eng=read(C/'engineering.json')
assert eng['status']=='PASS' and ev['status']=='VERIFIED_FIVE_CASES_ONLY'
assert ev['keys']==2000 and ev['episodes']==10000 and ev['waves']==2500
assert ev['history']['changed_episodes']==0 and ev['state_frame_mismatches']==0
assert ev['script']==digest(R/'check_cases.py') and ana['script']==digest(R/'tables.py')
assert eng['report']==digest(OUT/'review/engineering.md')
for key,h in ana['tables'].items():assert digest(R/(key+'.csv'))==h
def table(name):
    with (R/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def md(fields,rows):
    return '\n'.join('|'+'|'.join(str(c) for c in x)+'|' for x in [fields,['---']*len(fields),*rows])
cases=['B0_42','C_42','F_42','B0_43','C_43']
S={r['case']:r for r in table('summary')}; L={r['case']:r for r in table('latency')}
P={(r['seed'],r['comparison'],r['scope']):r for r in table('paired')}
T={(r['seed'],r['comparison'],r['suite'],int(r['task'])):r for r in table('per_task')}
assert len(P)==28 and len(T)==160 and list(S)==cases
assert [int(S[k]['success']) for k in cases]==[1933,1946,1940,1931,1935]
assert [int(S[k]['Long']) for k in cases]==[467,472,467,468,466]
for k in cases:
    a=ev['checks'][k]
    assert a['sha256']==ana['cases'][k]['sha256']==digest(OUT/f'results/{k}/episodes.jsonl')
    assert a['keys']==ana['cases'][k]['keys'] and a['success']==int(S[k]['success'])
    for x,v in a['movement'].items():assert math.isclose(float(S[k][x]),v,rel_tol=1e-10)
    for x,v in L[k].items():
        if x!='case':assert math.isclose(float(v),a['latency'][x],rel_tol=1e-10)
assert len(table('index'))==2000 and len(table('long_first100'))==2500
def plus(n):return f'{int(n):+d}' if int(n) else '0'
def pfields(r):
    return [r[key] for key in ('n','both_success','both_failure','W','L','discordant')]+[plus(r['net']),f"{float(r['delta_pp']):+.2f}",f"{float(r['mcnemar_p']):.4f}",f"[{float(r['ci95_lo_pp']):+.2f}, {float(r['ci95_hi_pp']):+.2f}]"]
def pairs(titles,rows):
    return md(titles+['对数','双成','双败','W','L','W+L','净胜','差值 pp','双侧 p','95% 区间 pp'],[labels+pfields(row) for labels,row in rows])
stamp=dt.datetime.fromisoformat(ev['verified_at']).astimezone(dt.timezone(dt.timedelta(hours=8))).strftime('%Y-%m-%d %H:%M')
r=P['42','F-C','all']
assert (r['W'],r['L'],r['net'])==('25','31','-6') and math.isclose(float(r['mcnemar_p']),.5044037600228255)
assert (float(r['ci95_lo_pp']),float(r['ci95_hi_pp']))==(-1.05,.45)
assert all(int(P['42','F-C',k]['net'])==v for k,v in [('Spatial',0),('Object',-1),('Goal',0),('Long',-5)])
sections=['# R09 阶段报告｜未来视觉监督能否提高 8/8 闭环成功率？',
f'北京时间 {stamp} · 已复核 5/6 组，共 10,000/12,000 局 · 两组训练、G0–G4、权重合并验证均完成。F-43 仍在运行，独占 B1 待测。此快照不使用任何未完成组的分数。',
'**主检验没有显示未来监督带来提升。** 动作噪声 42 下，F 成功 1,940 局，比同预算 C 少 6 局。F 独赢 25 局，C 独赢 31 局，差值为 −0.30 个百分点，95% 区间 [−1.05, +0.45]，双侧精确 McNemar p=0.5044。Long 少 5 局，Object 少 1 局，Spatial 和 Goal 持平。区间包含零，不能据此认定两组等效或未来监督有害。',
'F 比原始 B0 多 7 局（W/L 为 34/27，p=0.4426），但同一底座仅用主损失更新策略的 C 多 13 局。现有证据不能把相对底座的提升归功于未来监督。**F 距 97.50% 还差 10 局，距 98.50% 还差 30 局。**',
md(['动作噪声','策略','成功 / 2,000','成功率','Long / 500','距 1,950','距 1,970'],[[k[-2:],k[:-3],f"{int(S[k]['success']):,}",f"{float(S[k]['percent']):.2f}%",S[k]['Long'],S[k]['gap1950'],S[k]['gap1970']] for k in cases]+[['43','F','进行中','—','—','—','—']]),
'八卡训练含加载、探针与存盘。C 用时 2.238 小时、17.902 卡时，F 用时 2.552 小时、20.415 卡时，平均每轮分别为 44.8 和 51.0 分钟。B1 需在同一独占设备实测，当前只有 B4 计时。',
'## 同一初态上的胜负',
'X−Y 中 W 表示仅 X 成功，L 表示仅 Y 成功，净胜为 W−L。pp 表示百分点。先按套件、任务、官方初态做双向集合与唯一性核验，再逐局核对稳定状态、首帧、设备、工作进程、波次和槽位。每个比较有 2,000 对，未删去失败局或不一致项。',
pairs(['噪声','比较'],[([s,q.replace('-','−')],v) for (s,q,g),v in P.items() if g=='all']),
'预注册主检验仅为噪声 42 下全量 F−C，双侧 α=0.05。区间使用固定统计种子 42，在每个任务内对 50 个初态配对重抽 10,000 次，取净成功率差的 2.5% 和 97.5% 分位数。其余比较作为解释。两种噪声使用同一批初态，分开报告。',
'**相对 B0 的得失**　噪声 42 的 67 个底座失败初态中，F 挽回 34 局，C 挽回 31 局。底座原本成功的 1,933 局中，F 丢 27 局，C 丢 18 局。F 多挽回 3 局，同时多丢 9 局，合计少 6 局。',
'## 套件与任务',
md(['组别','Spatial','Object','Goal','前三合计 / 1,500','Long','Long 2/4/6/8 合计 / 200'],[[c,*[S[c][j] for j in ('Spatial','Object','Goal','first_three','Long','Long_2_4_6_8')]] for c in cases]),
'噪声 42 下，F 比 B0 的前三套件合计多 7 局，其中 Spatial −2、Object +4、Goal +5，Long 均为 467。C 比 B0 的前三套件多 8 局，Long 多 5 局。噪声 43 下，C 相对 B0 前三套件多 6 局，Long 少 2 局。F-43 尚不能参与比较。',
'### 主比较 F−C，动作噪声 42',
pairs(['范围'],[([label],P['42','F-C',scope]) for scope,label in [('first_three','前三合计'),('Spatial','Spatial'),('Object','Object'),('Goal','Goal'),('Long','Long'),('Long_2_4_6_8','Long 2/4/6/8')]]),
'**最大退化并列发生在三个任务。** Object 6（把黄油放进篮子，初态 29、49）、Long 4（把两只杯子分别放到左右盘子，初态 9、41）、Long 8（把两只摩卡壶放到炉灶，初态 6、47）各有 2 局仅 C 成功，均无仅 F 成功的初态。单任务最大净增为 1 局。相对 B0，F 最大退化为 Spatial 5 的 −3 局，Goal 2 和 3 各增 3 局。',
'### 指定 Long 任务，每项 50 局，任务编号从 0 开始']
rows=[]
for t in [2,4,6,8]:
    a,b,c=(T['42',q,'Long',t] for q in ('F-C','F-B0','C-B0'))
    z=T['43','C-B0','Long',t]
    rows.append([t,c['success_Y'],a['success_Y'],a['success_X'],plus(a['net']),plus(b['net']),z['success_Y'],z['success_X'],plus(z['net'])])
sections += [md(['任务','B0-42','C-42','F-42','42 F−C','42 F−B0','B0-43','C-43','43 C−B0'],rows),
'四个指定任务合计解释 Long 净负 5 局中的 4 局。全部 40 任务、四个已完成比较共 160 行，详见[逐任务表](review/five_cases/per_task.csv)、[配对统计](review/five_cases/paired.csv)及[逐局索引](review/five_cases/index.csv)。',
'### Long 前 100 个控制步',
md(['组别','重规划边界均方','块内均方','夹爪翻转均值'],[[c,f"{float(S[c]['boundary_mse']):.8f}",f"{float(S[c]['inside_mse']):.8f}",f"{float(S[c]['switches']):.3f}"] for c in cases]),
'每组 500 局均有完整前百步。取前六维相邻实发命令差的平方，单列第 9、17、…、97 步的重规划边界，逐局计算后等权平均。F-42 的边界均方低于 C-42，成功数仍少 5 局，无法从平滑度单独推断任务完成率。详见[Long 逐局诊断](review/five_cases/long_first100.csv)。',
'## 训练信号与闭环表现',
'唯一实验变量是未来变化损失能否回传至共享动作核心。只训练 24 个物理投影处的 rank 32 LoRA 和独立预测头。两组使用同一 B0、初始张量和抽样计划，C 在第四轮核心输出 h4 处断开辅助梯度，F 保留梯度。辅助输入为独立高斯噪声，目标取 t+8 与 t 双视角单帧 VAE 池化特征之差，按训练集变化 RMS 缩放。只部署第 6,510 步的 LoRA EMA 合并权重，移除预测头。',
'固定 80 个训练窗口上，第三轮 F 的变化量 MSE 为 0.5119，低于 C 的 0.5826，零变化基线为 0.9473。F 的动作前六维 L1 为 0.008463，C 为 0.008270。预测任务拟合改善没有转化为噪声 42 下的闭环净胜。探针只作诊断，不据此选轮次或调整 λ。',
(OUT/'review/engineering.md').read_text().strip(),
'## 闭环吞吐与复现',
md(['组别','墙钟 min','局/小时','占位率','规划/局','B4 p50 / p95 ms','请求 p50 / p95 ms','峰值 GiB'],[[c,f"{float(r['wall_s'])/60:.2f}",f"{float(r['episodes_per_hour']):.0f}",f"{float(r['padding_fraction']):.2%}",f"{float(r['mean_requests']):.2f}",*[f"{float(r[k+'_p50_ms']):.1f} / {float(r[k+'_p95_ms']):.1f}" for k in ('batch','request')],f"{float(r['peak_GiB']):.2f}"] for c,r in L.items()]),
'五组正式评测墙钟合计 %.2f 小时，按每组八卡全时段折算 %.2f 卡时，包含先结束的卡等待其他卡的时段。独占单请求延迟另测。详见[分组计时](review/five_cases/latency.csv)。'%(sum(float(r['wall_s']) for r in L.values())/3600,sum(float(r['wall_s']) for r in L.values())/450),
'使用 easywam 与 vla-evaluation-harness，提交 `a7d3f9d7f2beee0e834ed713ed0496be55cc6fd8`。H=E=8、Kv=Ka=4、N=5、d=0.2，环境种子 42。每次规划只取当组噪声种子的一份 FP32 初噪声，复制到四槽。固定每波四槽同步执行，提前结束的槽静态占位。每局稳定空动作 30 步，控制上限为 400/400/400/700。MuJoCo offsamples=0，CUDA Graph 关闭，FP32 权重配合 BF16 autocast。',
'独立核验已完成五组的 2,500 条整波提交和 10,000 条逐局记录。每组跨进程重复自检 64 局，均不计分。R08 的异步请求调度与本轮固定波次不同，8 局设备变化、300 局槽位变化。重测 B0-42 与历史 2,000 局在所有可比轨迹字段零差异。详见[历史比对](checks/history_42.json)、[阶段复核](review/five_cases/evidence.json)和[计分文件散列](review/five_cases/analysis.json)。',
f"协议 SHA256 `{ev['protocol_sha256']}`。拓扑 SHA256 `{ev['topology_sha256']}`。五组逐局文件为 "+'、'.join(f'[{k}](results/{k}/episodes.jsonl)' for k in cases)+'。',
'## 仍待完成',
'F-43 因共享卡显存余量不足等待约 4 小时 23 分钟。前五组所有波次实测峰值预留均为 4.992 GiB，据此加上 R08 的 6.5 GiB 余量并向上取整，后续 B4 启动门槛从 15 调整为 12 GiB。仅改变调度准入，保留同一设备、波次、推理代码与计分协议。详见[准入记录](plans/admission_b4.json)。',
'等 F-43 全量完成后，才能给出噪声 43 的 F−C、F−B0 及两个噪声间的四类转移。随后独立核验六组结果，另做独占 B1。当前不作跨噪声稳定性判断。噪声 42 已未满足 F 同时净胜 C 与 B0，因此本轮无法满足两个噪声均净胜的优先扩展条件。',
'本轮每组仅一个训练种子，不能证明跨训练种子的稳定性、第四轮接入位置更优或模型已学会逐轮纠错。最值得做的后续实验是预注册多个训练种子，每个种子内配对 C/F 并固定预算与两个推理噪声，检验净胜方向和 Long 退化是否重复。',
'本文件为[五组快照](return.md)。最新运行状态见 [STATUS.json](STATUS.json)，六组报告后续写入 [RETURN.md](RETURN.md)。仅当守护进程意外退出时才恢复，命令如下。',
'```bash\ncd /home/jmguo/code/LooSkip/Agent/R09\nbash reproduce_commands.sh inspect\n# 仅在守护进程退出后执行\nbash reproduce_commands.sh resume\n```']
data='\n\n'.join(sections)+'\n'
for link in re.findall(r'\]\(([^)]+)\)',data):
    if link!='return.md':assert (OUT/link).exists(),link
def publish(dest,body):
    t=OUT/'runtime'/f'{dest.name}_{os.getpid()}.tmp'
    with t.open('x') as f:f.write(body);f.flush();os.fsync(f.fileno())
    os.replace(t,dest)
snapshot=OUT/'return.md'
if snapshot.exists():assert snapshot.read_text()==data
else:publish(snapshot,data)
main=OUT/'RETURN.md'
if not (OUT/'results/F_43/run.json').exists() and read(C/'final_validation.json').get('status')=='INCOMPLETE':
    old=R/f'prior_{digest(main)}.md'
    if not old.exists():os.link(main,old)
    publish(main,data)
save(R/'snapshot.json',dict(status='FIVE_CASES_ONLY',episodes=10000,sha256=digest(snapshot),analysis=digest(R/'analysis.json'),evidence=digest(R/'evidence.json'),engineering=digest(OUT/'review/engineering.md'),generator=digest(Path(__file__))))
print('Published',snapshot,digest(snapshot))
