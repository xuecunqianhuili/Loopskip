"""Render a self-contained Chinese report from the CPU recount. No job launcher."""
from recount import *
import datetime as dt

L=read(D/'ledger.json')
E=L['raw']
stats=read(D/'paired_recount.json')
audit=read(D/'recheck.json')
cpu=read(D/'resources.json')
base=A.parents[1]
cfg=read(A/G/'protocol.json')
assert audit['status']=='PASS' and audit['raw']['domains'][G]['closed_loop']=='ACCEPTED'
assert not (A/'latency'/G/'acceptance.json').exists() and audit['raw']['domains'][G]['timing']=='PENDING'
assert not list((A/'latency'/G).glob('*.jsonl'))
assert L['protocol']==sha(A/G/'protocol.json')==signed(A/'control/RELEASE.json')['protocol']
assert L['t5_requests']==audit['plans']==288000
rows=[list(E[c].values()) for c in C]
allrows=sum(rows,[])
assert len(allrows)==4800 and sum(x['steps'] for x in allrows)==3456000
assert sum(x['blocks'] for x in allrows)==12960000
assert all(x['save'] is not None for x in allrows)
avg=lambda v,k:statistics.mean(r[k] for r in v)
parts=[]
def add(s):parts.append(s.strip())
def table(header,body,align=None):
    def row(cells):
        assert len(cells)==len(header)
        return '| '+' | '.join(map(str,cells))+' |'
    parts.append('\n'.join([row(header),row(align or ['---']+['---:']*(len(header)-1)),*[row(v) for v in body]]))
def num(x):return f'{x:,}'
def short(v):return v.split('/')[1].split('_GR1')[0]
def local(t):return dt.datetime.fromtimestamp(t,dt.timezone(dt.timedelta(hours=8))).strftime('%H:%M:%S')
add("""# R19A 科研实验报告｜RoboCasa-GR1 上等预算动作块跳过

**结论**　官方 LoopedWAM-E 在 24 项桌面任务、1,200 个配对初态上，BS2-42 得分最高。它比同预算 P42 多成功 **25 局，+2.08 个百分点**，但 95% 配对区间为 **[−0.67, +4.92]**，双侧精确 McNemar **p = 0.1693**。数据支持继续关注这种拆分，尚不足以确认总体提升，也不能判定两者等效。缺少受控单请求计时，无法确认哪条路径的成功率与延迟组合更优。

**验收范围**　2026-12-27，北京时间。批次 §gr1_fresh§，4,800/4,800 局闭环通过，历史复用 0 局，新增 4,800 局。四路各 24 × 50，覆盖完全相同的 1,200 个初态。独占 B1 延迟缺测。本报告只重读已有记录，没有重新运行仿真、模型或训练。

## 1　首页主表

动作块调用只计动作专家的前段、共享核心和尾段。每次规划产生一个动作序列，执行其中 12 个控制步。表中最后一列是每个环境自身的实际耗时。""")
table(['路径','成功数 / 总数','成功率','动作块 / 规划','动作块 / 局','全路径动作块调用¹','B1 端到端均值','相对 F60 加速比','平均整局²（秒）'],
 [[c,f"{sum(r['success'] for r in v):,} / {len(v):,}",f"{avg(v,'success')*100:.2f}%",sum(map(len,slots[c])),num(v[0]['blocks']),num(sum(r['blocks'] for r in v)),'缺测','缺测',f"{avg(v,'elapsed'):.2f}"] for c,v in zip(C,rows)])
add("""¹ 每路实际记录 72,000 次规划及策略图回放。按实跑图次数乘以该路已验签的原槽执行深度累加，合计 **12,960,000** 次动作块调用。七张准入卡的门禁样例有逐块读取轨迹，正式每次图回放没有再挂逐算子计数器。表中按实跑路径核算逻辑块调用量。FLOPs 与 GPU 内核启动次数未单独测量。

² 整局为 §setup_s + episode_s§，包括环境准备、初始化、推理等待、规划、仿真和通信。独立列账的提交保存与服务启动不计入此列。闭环每次请求均为 batch 1，但共享设备和排队条件不同。独占 B1 只保留了 120 组输入，未取得正式计时样本及回执，故均值、p50、p95、差值、比值和区间均留缺。即便 F60 是参照，也不将定义上的 1 倍作为实测值。

**运转成本**　15:41:22 正式发布，23:34:58 最后一局结束，**7 小时 53 分 36 秒**，平均 **608.1 局/小时**。按全程吞吐折合 1,200 局需 1 小时 58 分 24 秒。四条路径交错运行，未单测一条路径独占全机的耗时。闭环全程实际发出 3,456,000 个控制步、288,000 次规划。每局含初始化平均 116.34 秒，中位数 117.27 秒。

## 2　研究问题与计算规则

研究问题是，在同一套弹性权重、两步去噪、动作专家共 42 次块调用、每个共享核心物理块共执行 5 次的约束下，把第二步的一部分早期块移到第一步，能否改善闭环成功率与单请求耗时。主比较预先指定为 **BS2-42 减 P42**。F60 给出全深参考，U36 给出官方低成本弹性参考。四路均为固定路径，不依赖任务或观测选路。

### 2.1　槽号与物理块

每次规划先完整执行一次视觉前向，固定 §Kv=4§，共 30 层。视觉 K/V 仅供同一请求内两步使用。每步动作前段槽 0–2 与尾段槽 27–29 必留。四轮共享核心的原槽 R1、R2、R3、R4 依次为 3–8、9–14、15–20、21–26。每轮 6 个位置映射至同一组物理块。下表括号内用 1–6 编号，槽号从 0 起，区间均含两端。""")
table(['路径','第 1 步保留的核心','第 2 步保留的核心','两步总深度','各核心物理块累计','动作调用较 F60 减少'],
 [['F60','R1 R2 R3 R4','R1 R2 R3 R4','30 + 30','8','0%'],
  ['U36','R3 R4','R3 R4','18 + 18','4','40%'],
  ['P42','R4','R1 R2 R3 R4','12 + 30','5','30%'],
  ['BS2-42','R1(123) R4','R1(456) R2 R3 R4','15 + 27','5','30%']],['---','---','---','---:','---:','---:'])
add("""- **F60** 两步均取 0–29，按原生四轮执行。**U36** 每步取 0–2、15–29，§Ka=2§，按官方末轮对齐读 R3、R4。
- **P42** 第一步取 0–2、21–29，第二步取 0–29，分别对应原生一轮和四轮。
- **BS2-42** 第一步取 0–5、21–29，第二步取 0–2、6–29。相对 P42，仅将第二步 R1 的槽 3–5 移至第一步 R4 前。两步合计的 12 次前尾块和 30 次核心块完全相同。每一步保持原序，省略处不调用，保留槽直接读对应视觉 K/V。
- 官方归一化动作噪声为 §z₀§。N=2，步长条件 d=0.5，原生 Euler 调度 §shift_override=1§，时刻为 1000、500，更新分别为 §z₁=z₀−0.5v₁§ 和 §z₂=z₁−0.5v₂§。第二步从更新后的动作重建隐状态，不搬运第一步隐藏层。视觉、文本和动作均按请求重新计算。

每次规划还执行 30 次视觉层调用，整轮共 8,640,000 次。42 次动作调用比 U36 多 16.67%，比 F60 少 30%。该比例无法直接换算为端到端加速，视觉、T5、VAE、输入输出以及仿真均有独立成本。BS2-42 同时改变逐步深度和块分配，不能从此对照单独识别互补约束的因果作用。

### 2.2　执行一致性证据

七张准入卡分别检查真实首帧 §000-000§、§003-001§，四路共 56 个设备、输入、路径组合。核对每次只有一次 30 层视觉预填充、两步实际读取的视觉槽与物理块、输入噪声、两步速度、求解更新和最终命令。F60、U36、P42 分别对照原生 (4,4)、(2,2)、(1,4)，P42 第二步使用一致的中间动作；BS2-42 对照独立物理块表。所有 §byte_equal§ 通过。正式局将实际图回放、请求及服务签名与门禁绑定。每条实际控制命令均按字节与模型下发值比对。没有动态混批、跨请求文本结果复用、跨请求视觉 KV 复用、重采样或控制启发式。

## 3　模型、仿真和计分协议

本轮对比使用相同的模型文件、指令、初态、噪声、控制器、批次和数值精度。预期影响计分的自变量是每一步执行的动作块路径。服务分配和排队时长随负载变化，主要限制效率比较。

| 项目 | 本轮固定配置 |
|---|---|
| 模型 | 官方 RoboCasa-GR1 LoopedWAM-E 弹性学生，全部 24 项共用一套权重和统计量。无 LoRA、Router 或其他后训练权重。 |
| 代码与模型版本 | LoopedWAM §51aac2536c4857275a66f0229ad02a1351a5c341§，权重 revision §79fd79721b80dead1a38fca88183164d81d02d54§ |
| 仿真版本 | RoboCasa GR1 tabletop §4840e671596f93ca03651524b9f72ffb1aadfeff§，robosuite §a071383d53568ab798eb315c0e95357911be922d§，starVLA §13d8ad43eb4128554c57227507055ecf9c3a62a2§ |
| 运行环境 | PyTorch 2.11.0+cu128，Transformers 4.49.0，NumPy 1.26.4，MuJoCo 3.2.6，EGL，4×MSAA，临时颜色缓冲 GL_RGBA32F，最终读取 uint8 |
| 任务与初态 | tabletop，6 项取放后关门/关抽屉任务，18 项 Novel 取放任务。每任务环境 seed 0，按原生顺序连续 reset 50 个初态，四路保持一致。 |
| 视觉输入 | 最新 §video.ego_view§，正向 RGB 800×1280，裁剪行 [310,770)、列 [110,1130)，OpenCV 实际线性缩放为宽 720、高 480，上下各补 120 行，再缩至 256×256。CHW，float32 除 255 后映射到 [−1,1]，输入 BF16。 |
| 指令与状态 | 原始 §annotation.human.coarse_action§，保留 §unlocked_waist§ 前缀。左臂 7、右臂 7、左手 6、右手 6、腰部 3，共 29 维，按官方统计量做 min/max 归一化与逆变换。 |
| 控制 | H/E=32/12，每次只执行预测的前 12 步。手臂与腰部为绝对关节目标，双手为连续 Fourier 手部目标，经原生复合控制器执行。模型 BF16，状态与动作 float32，交给控制器的命令 float64。 |
| 噪声 | 每次规划重新创建 CPU §torch.Generator§，seed 42，float32，形状 [1,32,29]。全部请求噪声摘要一致。 |
| 步数与判定 | 控制 20 Hz，物理积分步长 0.002 秒，单个控制步 25 个物理子步，最长 720 个控制步，相当于 36 秒模拟时间。任意一步原生 reward > 0 即记成功，保留环境原生终止与截断。 |

**为什么恰好每局 720 步、60 次规划。** 逐步命令和轨迹证实所有 4,800 局均走到 §horizon§，成功后仍按原生流程推进。成功局中有 588 局在最后一步已无正奖励，若只读末步，会将 2,537 个成功误记为 1,949 个。只有整个环境结束才释放槽位，未提前截断或重复填充已结束的局。""")


add("""## 4　完整性验收与统计方法

**重算顺序**　 从 §results/robocasa_gr1/{路径}/rows/*.json§ 逐条验签，以每局 §sim_trace§ 找到对应控制轨迹，核对实际命令摘要、图回放、噪声和 reward 序列，并由 §any(reward > 0)§ 独立重算成功标记。再按签名场景、官方布局和输入配对，汇总任务及全量。最后才与冻结的 §episodes.jsonl§、§summary.json§ 及四路收据交叉检查。两次从原件独立生成的逐局明细和配对统计摘要一致。

**入组条件**　 仅接纳 §round=gr1_fresh§、§domain=robocasa_gr1§、路由 §E-{路径}§、§render_mode=fast§、模型和协议摘要一致的正式局。每条路径单独要求恰好覆盖任务编号 000–023 × 初态序号 000–049。前轮归档 909 局（F60 264、P42 326、BS2-42 319、U36 0）全部排除。R13B 的 F10850、旧渲染分数、诊断局、门禁输入、加速对照、历史失败重试均不填入本轮分母。

**配对身份**　 对完整场景摘要和试次字段计算 SHA256。字段包括基准、任务、模式、序号、环境与噪声种子、控制上限、有效次序、槽、批大小、场景 seed、实际指令、初态 ID 与原始首帧摘要。四路同键还须核对处理后图像和状态摘要。策略动作分叉后的观测不要求相同。""")
table(['路径','签名局数','唯一初态 ID','唯一场景摘要','唯一配对键','任务数 × 每任务局数','重复 / 缺失','控制步','规划'],
 [[c,len(v),len({a['initial_id'] for a in v}),len({a['scene'] for a in v}),len({a['pair'] for a in v}),'24 × 50','0 / 0',num(sum(a['steps'] for a in v)),num(sum(a['plans'] for a in v))] for c,v in zip(C,rows)])
add("""四路配对键的交集和并集各为 1,200。1,200 个初态各有 6 个跨路径组合，**7,200 对重置快照一致**。288,000 次规划均核对了远端文本请求身份与计数。策略未完成任务或到达上限均照计，基础设施故障按原身份恢复。计分进程记录到一次可重试的 IPC EOF，发生在 7 号卡，退出前提交 0 局。没有证据确认 EOF 的底层原因，未将它判成策略失败。

**推断口径**　 所有差值以 BS2-42 为正方向。W 为仅 BS2-42 成功，L 为仅对照成功，净胜 W−L，百分点差为 100×(W−L)/n。固定 24 个任务，各任务内部按初态有放回抽取 50 个配对样本，四路使用相同索引，NumPy §default_rng(42)§，20,000 次，取 2.5% 和 97.5% 分位点。双侧精确 McNemar 在 W+L 个分歧对中按成功概率 0.5 的二项分布计算双尾概率，截于 1。推断条件是这套任务、权重、固定噪声和输入协议，不覆盖新任务、其他随机种子或模型训练方差。

## 5　主比较与精度取舍
""")
def contrast(name,c):
    z=stats[name]['comparisons'][c];lo,hi=z['ci95_pp']
    b=stats[name]['totals']['BS2-42']-z['W']
    return [dict(overall='全部',Close='Close',Novel='Novel')[name],c,stats[name]['n'],f"{z['W']}/{z['L']}",b,stats[name]['n']-b-z['W']-z['L'],f"{z['net']:+}",f"{z['delta_pp']:+.3f}",f"[{lo:+.3f}, {hi:+.3f}]",f"{z['p_exact']:.5f}"]
table(['范围','对照','配对 n','W/L','同胜','同败','净胜','差（百分点）','95% 区间（百分点）','精确 p'],
      [contrast(k,c) for k in ('overall','Close','Novel') for c in ('P42','F60','U36')])
add("""### 5.1　同预算下的判断

BS2-42 对 P42 在 305 个分歧场景中赢 165、输 140，另有 895 个场景结果相同。**两路各执行 3,024,000 次动作块调用，BS2-42 净胜 25 局**。方向对 BS2-42 有利，但主检验 p=0.1693，区间仍允许轻微下降。共享运行的平均整局时间只相差约 0.03 秒，远小于当时的排队差异。现有数据不能确定单请求速度的方向。

Close 的 300 对里净增 17 局，贡献全量净增的 68%。Novel 的 900 对里净增 8 局。Close 的名义 p 接近 0.05，相关分组和其他对照均未作多重比较校正。该现象仅作探索性线索，未检验任务组与路径的交互，不足以证明改进只发生在 Close。

### 5.2　对两个参考点的判断

- **相对 F60**，BS2-42 每次规划少 18 次动作块调用，全量少 1,296,000 次，成功多 26 局，差 +2.17 个百分点，13 个任务提高、8 个降低、3 个持平。没有统计证据保证无损，也没有独占 B1 实测节时。共享运行中 F60 的整局均时反而较短，原因分析见第 7 节。
- **相对 U36**，BS2-42 每次规划多 6 次调用，全量多 432,000 次，成功多 32 局，差 +2.67 个百分点，14 个任务提高、9 个降低、1 个持平。若只按本轮点估计，约每增加 13,500 次动作块调用对应 1 个净增成功。这个描述性比值受小净差影响很大，不能据此宣称新增成本一定值得。
- 本轮最高成功率与最低动作预算分别属于 BS2-42 和 U36。若以成功率点估计排序，可将 BS2-42 列为优先候选。若预算严格限制每次规划至 36 个动作块调用，四者中只有 U36 符合。没有独占时延数据，无法给出时延约束下的最优方案。

## 6　全部 24 个任务的成功率与耗时

每格依次为 **成功局数（成功率）/ 平均整局秒数**，各格分母均为 50，均时包含失败和超时。末两列是 BS2-42 对 P42 的配对差异。ID 从 000 起。任务名去掉公共前缀 §gr1_unified/§ 和后缀 §_GR1ArmsAndWaistFourierHands_Env§。006–023 对应 §PosttrainPnPNovelFrom{起点}To{终点}SplitA§。""")
def cell(v):
    return f"{sum(r['success'] for r in v)}（{avg(v,'success')*100:.0f}%）/ {avg(v,'elapsed'):.2f}"
def taskname(n):
    t=short(n)
    return t if 'NovelFrom' not in t else t.split('NovelFrom')[1].split('SplitA')[0].replace('To',' → ')
tasks=[]
for i in range(24):
    name=rows[0][i*50]['task']
    groups=[[r for r in v if r['task']==name]for v in rows]
    assert all(len(v)==50 for v in groups)
    z=stats[name]['comparisons']['P42']
    tasks.append([f'{i:03}',taskname(name),*[cell(v) for v in groups],f"{z['W']}/{z['L']}",f"{z['net']:+}"])
table(['ID','任务',*C,'W/L','净胜'],tasks,['---','---']+['---:']*6)
add('**分组汇总**　下表按初态加权，单元格沿用同一格式。')
summary=[]
for title,ix in [('Close',range(6)),('Novel',range(6,24)),('Novel 砧板',range(6,11)),('Novel 餐垫',range(11,15)),('Novel 盘子',range(15,19)),('Novel 托盘',range(19,24))]:
    vv=[[x for x in v if x['cell'] in ix]for v in rows]
    summary.append([title,len(vv[0]),*[f"{sum(r['success'] for r in v)}（{avg(v,'success')*100:.2f}%）/ {avg(v,'elapsed'):.2f}" for v in vv]])
table(['分组','单路局数',*C],summary)
add("""**异质性**　 BS2-42 对 P42 在 16 个任务上提高，8 个降低。008 砧板→平底锅、001 罐头入抽屉、002 杯子入抽屉分别净增 10、9、8 局，三者合计 +27 局，超过全量净增 +25 局。019 托盘→纸箱、016 盘子→纸箱、014 餐垫→多层架分别净减 9、6、5 局。017 盘子→平底锅只净胜 1 局，却有 23 对分歧，单看任务成功率会低估动作路径对具体初态的影响。""")


add("""## 7　实测运行效率

### 7.1　每局墙钟拆分

父进程计时，单位为秒/局。§setup_s§ 为仿真流启动或上次提交结束，到收到本局首个规划事件的等待，含建场、reset 和必要的前序重置。§episode_s§ 从首帧检查后进入闭环，到收到该局最终提交事件，含完整规划和与仿真器往返。其他项为闭环减规划与仿真等待，含命令核对、哈希和主机处理。保存为日志中收到提交后到落盘验签的时间，单列供审查。""")
def elapsed(c,v):
    t=lambda name:avg(v,name)
    return [c,*[f'{x:.3f}'for x in [t('setup'),t('planning'),t('simulation'),t('episode')-t('planning')-t('simulation'),t('episode'),t('elapsed'),t('save'),t('elapsed')+t('save')]]]
table(['路径','初始化','规划','仿真等待','其他','闭环本体','整局','提交保存','整局加保存'],[elapsed(c,v)for c,v in zip(C,rows)]+[elapsed('全量',allrows)])
add("""最后一列为两个计时段之和。未独立覆盖的首帧身份检查、模型首次载入、失败进程和分片切换成本由全程墙钟体现。各环境同时运行，不能把整局耗时逐条相加作为墙钟。

### 7.2　共享运行中的单请求观测

下表单位为毫秒/规划，均为正式闭环中的 batch 1 请求，每路 72,000 次。总时间为 §plans[].seconds§，其分位数按请求计算。**没有控制共卡负载、没有独占卡交错计时，以下数字不填入 B1 基准列。**""")
def request(c,v):
    r=cpu['profile'][c]
    return [c,*[f"{avg(v,k)*1000/60:.2f}" for k in ('text','textrest','queue','service')],*[f'{n:.2f}'for n in (r['planning_ms'],*r['quantiles_ms'])]]
table(['路径','T5 编码','文本准备其余部分','策略排队','策略服务','总均值','总 p50','总 p95'],[request(c,v)for c,v in zip(C,rows)])
add("""文本准备其余部分为 §prepare_text_s − encode_s§，包含文本服务等待、传输、封装和主机准备。策略排队为文本就绪后等模型互斥锁。策略服务含预处理、视觉、动作、调度、回传与输出检查。正式图没有独立同步的 VAE、视觉预填充、两步动作或后处理时延记录，不能从合并段分摊。

全量平均每次规划 940.95 ms，其中文本准备 738.16 ms，占约 78.5%，服务端实际编码约 81.88 ms。P42 与 BS2-42 的 144,000 次请求全部使用主文本服务，F60 与 U36 分别有 18,360 和 18,180 次使用其他文本服务。两个参考点在后期共享了更多低排队时段。因此不能由 F60 整局短于 P42 推断全深计算更快，也不能把 BS2-42 共享请求均值高约 4.22 ms 当成受控延迟差。

独占基准原计划在同一张空卡上，使用 24 个任务各 5 个真实首帧共 120 组，同输入、同噪声、同精度和加速配置，四路交错，每路预热 20 次。端到端计时含同步及前后处理。正式闭环结束时八张卡均有训练或其他负载。只在计时目录归档了输入，未完成上述独占计时，按用户要求停止追加实验。

### 7.3　仿真器内部分解

以下是仿真子进程从正式控制轨迹取出的计时。§step§ 是 60 个多步调用的合计，包含后面四个原生函数。函数计的是主机侧调用时长，异步 GPU 工作可能计入之后的读回。父进程的仿真等待与子进程的工作有重叠，不能相加。""")
def sim(c,v):
    def m(k):return sum(L['timing'][name][k]for name in v)/(len(v)*1200)
    return [c,*[f'{m(k):.3f}'for k in ('step','step.mj_step1','step.mj_step2','step.mjr_render','step.mjr_readPixels','ipc.send_plan')]]
table(['秒/局','step 总计','mj_step1','mj_step2','渲染提交','读回像素','发送规划输入'],[sim(c,[c]) for c in C]+[sim('全量',C)])
add("""每局物理积分 18,000 个子步，§mj_step1§ 和 §mj_step2§ 是同一子步的两个阶段。两者全程各 86,400,000 次。控制段实渲染、读回各 288,000 次，另有未被策略消费的 3,168,000 个中间 RGB 槽延后处理。轨迹中计有 5,235 次 reset，平均每次约 11.47 秒。包含分片接续时为复原同一随机流而经过的前序 reset，不增加计分局数。

### 7.4　并发、吞吐和资源

在 8 张 A800 80 GB 的共享服务器上运行，按物理 UUID 与显存预留调度，允许与 B 训练和编码共卡。2 号卡未通过本轮 EGL 准入，实际评测分布在其余 7 张卡。使用 vla-evaluation-harness 的 §PredictModelServer.predict§ 和分片函数，结合本地原生环境与调度器。每个仿真环境用独立进程，模型服务常驻、同卡多环境共享模型。文本由独立常驻服务按请求计算。环境独立推进，模型互斥执行 B1，不动态混批。动作回传 CPU 后逐条校验，省去额外的全设备同步。

下表选择若干完整 20 分钟窗口。按最终原始记录的 §finished_s§ 用左开右闭区间重新计数。环境数和 CPU 忙碌度为窗口末附近的快照。""")
windows=[]
for v in cpu['windows']:
    if v['end'] in ('16:13:26','20:28:27','21:13:31','21:53:42','22:13:43','22:25:39','22:53:50','23:33:49'):
        windows.append([v['end'],' / '.join(map(str,v['active'])),sum(v['active']),v['recount'],3*v['recount'],f"{v['cpu']*100:.1f}%"])
assert len(windows)==8
table(['北京时间止','GPU 0–7 各自环境数','总环境','新增局','折算局/小时','CPU 忙碌度'],windows)
add("""归档快照实见最多 25 个环境、单卡最多 7 个。按逐局完成时刻减实测耗时重建的重叠区间曾短时达到 26 路，区间重建有时间边界误差。最高完整归档窗口为 291 局，即 873 局/小时，不能当成全程速度。18:50:47 窗口的在线索引记录 207 局，按最终时间戳复算为 208 局，有一局完成时间距截点约 0.052 秒。统计使用最终原件，不累加重叠窗口。NVML 的 GPU 利用率字段曾在所有卡同时读零，因此未用它判定设备空闲。

单纯把同卡并发从全机 23 路推到 24 路时，相邻窗口从 208 增到 211 局。更多分片分流到第二文本服务后，21:13 至 22:13 的窗口中，请求文本等待和传输从约 1,107 ms 降至 268 ms，CPU 忙碌接近 99%，仿真和通信成为主要约束。任务组成、共卡负载和分片启动也发生变化，不能将吞吐变化完全归给某一项优化。收尾时各任务按 reset 序列进行，已无可分配新任务，并发自然回落。

**卡时**按同一 UUID 上进程租期取并集，再跨设备求和。它衡量 A 占用设备的时间范围，未按共卡使用率折价，也不等于独占 GPU 消耗。""")
table(['物理卡','正式局数','仅计分进程卡时','含文本和诊断卡时'],[[a['id'],num(a['rows']),f"{a['score_h']:.3f}",f"{a['all_h']:.3f}"]for a in cpu['gpus']]+[['合计','4,800',f"{cpu['hours_score']:.3f}",f"{cpu['hours_all']:.3f}"]])
add("""按 51 份作业回执重建。43 个计分作业的 UUID 并集共 46.20 卡时，加入 5 个文本服务、2 个诊断作业和 1 个文本基准作业后为 51.74 卡时。若各进程直接相加得到 64.18 进程小时，同卡重叠令这个数偏高。计分服务活跃时段取全机并集为 28,389.31 秒，正式发布到最后一局结束为 28,416.46 秒。后者含启动与切换等待，作为本报告吞吐分母。非计分诊断消耗计入资源说明，未进入成功率、逐局成本或动作调用总数。""")


add("""## 8　渲染、物体倾倒与公平性

### 8.1　微波炉玻璃的同状态渲染漂移

旧版微波炉 §003-001§ 在首个动作之前固定初态、连续重绘 96 次，得到 65 个原图摘要和 6 个策略输入摘要。因尚无动作分叉，这是相同状态的渲染不稳定。差异集中在玻璃附近。诊断可定位表现，无法仅据这些记录确定驱动底层根因。

本轮沿用验证过的 §robocasa_gr1-r13b-egl-msaa4-rgba32f-v1§。每个上下文只把四样点 MSAA 临时颜色附件从低精度格式换为 §GL_RGBA32F§，保留几何、透明材质、绘制顺序、原生多重采样合成及 uint8 读回。未遮像素、换物体或删除任务。7 张准入卡各两次独立冷启动，每次重绘 96 次，另在 0、5 号卡各核对 64 个姿态、每姿态 12 次重绘，已测样例未见漂移。2 号卡的历史 EGL 一致性问题未解决，没有承担正式计分。

快速入口每 12 个控制步仅在需要真实相机帧的边界执行绘制和读回，保持传感器时钟和全部物理步。未消费的内部图像槽以原帧占位，控制块结束时丢弃。已有非计分 P42 §000-000§ 原生与快速整局复放，720 步控制、60 次规划帧、记录的姿态与结果逐项匹配，闭环本体分别 61.17 秒和 55.88 秒。这组一致性证据只覆盖该例，未对全量双跑，也不用于估算路径加速。

**可比范围**　 本轮四路都用同一套修正与加速配置，同一初态的输入摘要一致，具备轮内配对条件。旧 RGBA8 的 E/F 分数不与本轮合并，也不把本结果当成未改动渲染栈的官方复现成绩。策略动作不同后图像发生变化本身不能说明漂移。

### 8.2　初始化后物体运动

原生环境在 reset 中执行 250 个物理子步，约 0.5 秒，并不保证目标静止。1,200 个去重初态里，目标物局部正 Z 轴与世界竖直方向夹角均值 12.85°、中位数 4.29°、p95 50.51°，重置时平均线速 29.77 mm/s。11 个初态的该夹角超过 90°。局部轴不总是物体的自然直立方向，尤其是不规则物体，不能据此给出精确倒伏率。

非计分诊断中的 §000-000§ 水瓶在 reset 末倾角约 22.86°，动作开始后约 0.348 秒超过 90°，第 12 步达到约 166.18°。前 300 个物理子步仅记录到桌面接触，没有直接手臂或手部接触。这个例子说明早期运动可以发生在直接抓取之前，不能将其他失败都归因于初始化。

**处理与限制**　 沿用原生稳定过程，不延长等待、不固定物体、不修改资产、不补抽看起来稳定的场景。所有 1,200 个初态都已做四路一致性核对。四路承受同一初态难度，减少了选择偏差，但初始运动仍会影响绝对成功率，也可能与不同动作发生交互。第 12 步 P42 与 BS2-42 的目标物轴向相对 reset 平均变化为 5.91° 与 5.99°，此时已受动作影响，不能再按同状态重绘解释。

## 9　异常、失败分析与下一轮决策

**共同失败和路径分歧**　 以初态为单位，有 370 个四路全胜、321 个四路全败、165 个仅一路成功、140 个两路成功、204 个三路成功。四路共同失败占 26.75%。这说明在这些初态上切换当前四条路径仍未解决问题。原始轨迹记录的是状态、命令和奖励，未给出统一的抓空、滑脱、碰撞或关门失败标签。共同失败不等于环境不可解。

**代表性证据**　 下表数值是从 1 开始计数的首次正奖励步，破折号代表全程无正奖励。样例均已包含在完整统计中，用来说明差异形式，不能代替总体比较。""")
examples={'008-003':'茄子从砧板放入平底锅','019-011':'甜椒从托盘放入纸箱','003-011':'牛奶入微波炉并关门','003-003':'同任务的另一初态'}
table(['任务-初态','目标',*C],[[k,v,*[E[c][k]['first_reward'] or '—' for c in C]] for k,v in examples.items()],['---','---']+['---:']*4)
add("""§003-011§ 中 BS2-42 到第 718 步才首次成功，§003-003§ 中则只有它失败。两例说明同一任务内也存在相反结果，且缩短上限会改变计分。对所有路径，按任一步成功与只看末步正奖励的计数分别为 F60 629/474、U36 623/492、P42 630/488、BS2-42 655/495。末步现象仅用于理解成功是否持续，不替换官方指标。

**给下一轮 Planner 的建议**　 以下为决策建议，本轮没有启动新实验。

1. 将 BS2-42 保留为同预算候选，同时保留 P42 与低成本 U36。若部署目标要求降低时延，优先补足同卡、受控输入的端到端计时证据。在该证据缺失时，不凭动作调用比例、共享排队时间或单次仿真复放选择部署路线。
2. 先审查分歧轨迹。对 001、002、008 的净收益和 016、019 的反向结果成对看首次接触、搬运、容器放置与关门阶段。分开记录初始物体运动和首次策略接触，避免用最终成功标签反推故障机理。
3. 将 Close 的信号作为候选假设，下一次独立确认前锁定主比较、最小有意义差异和统计口径。若只想区分轮内互补本身的作用，需要控制逐步深度这一同时变化的因素。本轮不支持关于 Router、后训练或跨基准泛化的结论。

## 10　复核材料与复现入口

项目根目录为 §/home/jmguo/code/LooSkip§。下表用 §F§ 表示 §/home/jmguo/code/LooSkip/Agent/R19A/v2/gr1_fresh§，用 §A§ 表示 §/home/jmguo/code/LooSkip/Agent/R19A§。§{c}§ 代表 F60、U36、P42 或 BS2-42，§{id}§ 为三位任务号与三位初态号，例如 §008-003§。

| 审查项 | 路径或标识 |
|---|---|
| 官方权重 | §/home/jmguo/code/LooSkip/Agent/R13A/weights/robocasa_gr1/LoopedWAM-E/policy.pt§ |
| 配套统计量 | §/home/jmguo/code/LooSkip/Agent/R13A/weights/robocasa_gr1/LoopedWAM-E/dataset_stats.json§ |
| 官方求解与适配 | §/home/jmguo/code/LooSkip/third_git/LoopedWAM/src/loopedwam/models/elastic.py§，§/home/jmguo/code/LooSkip/Agent/R13A/src/policy13.py§，§/home/jmguo/code/LooSkip/Agent/R13A/src/gr1_sim.py§ |
| 版本与环境 | §F/env.sh§，§F/signatures/weights.json§，§F/robocasa_gr1/protocol.json§，§F/control/RELEASE.json§，§/home/jmguo/code/LooSkip/Agent/R13A/review/gr1_env.lock§ |
| 任务布局与真实场景 | §F/robocasa_gr1/protocol.json§ 的 §layout.path§ 与 §scene_bank§，§A/gr1_render/v1/reset_index.json§，§F/results/robocasa_gr1/scenes/{id}.json§ |
| 路径及求解核验 | §F/src/paths19.py§，§F/src/service19.py§，§F/src/request19.py§，§F/checks/robocasa_gr1/gate.json§，§F/checks/robocasa_gr1/gates/{GPU-UUID}.json§，§F/checks/robocasa_gr1/lanes/§ |
| 推理与调度 | §F/src/engine19.py§，§F/src/textserver19.py§，§F/src/graphtext19.py§，§F/src/dispatch19.py§，§F/src/tick.py§。vla-evaluation-harness 提交 §a7d3f9d7f2beee0e834ed713ed0496be55cc6fd8§ |
| 原始计分证据 | §F/results/robocasa_gr1/{c}/rows/{id}.json§，由其中 §data.sim_trace§ 索引 §F/results/robocasa_gr1/{c}/traces/{sim_trace}.json§ |
| 独立验收 | 每路目录的 §signature.json§、§episodes.jsonl§、§acceptance.json§，总目录 §F/results/robocasa_gr1/closed_loop.acceptance.json§、§paired.jsonl§、§summary.json§ |
| 渲染与姿态 | §A/gr1_render/diagnosis/differences.json§，§A/gr1_render/v1/render_evidence.json§，§F/src/simfast19.py§，§F/checks/robocasa_gr1/pilot/native-fast-01/pass.json§，§F/checks/robocasa_gr1/contact.json§，§A/v2/robocasa_gr1/stability/fresh_pose19.json§ |
| 资源与计时 | §F/control/history/§，§F/control/windows/§，§F/control/incidents/§，§F/logs/§，§F/SCALE.md§，§F/latency/bench19.py§，§F/latency/robocasa_gr1/inputs/§ |
| 排除旧档 | §A/v2/control/previous_gr1/verified.json§ 与 §closed.json§。替换前的旧版根目录回执备份为 §F/analysis19/final_audit/RETURN.legacy.md§ |
| 统计与本次重算 | §F/analysis19/stats19.py§，§F/src/verify19.py§，§F/src/closure_audit19.py§，§F/checks/closure_verification.json§。§F/analysis19/final_audit/§ 下的 §ledger.json§、§paired_recount.json§、§resources.json§、§recheck.json§ 均从已封存证据离线生成。 |

### 关键 SHA256
""")
hashes=[['官方 E 权重',cfg['model']['checkpoint_sha256']],['统计量',cfg['model']['stats_sha256']],['Wan 组件哈希清单',cfg['model']['wan']['sha256']],['协议文件',L['protocol']],['发布文件',sha(A/'control/RELEASE.json')],['任务布局',cfg['layout']['sha256']],['初态索引',cfg['initial_states']['sha256']],['每次动作噪声',cfg['noise']['sha256']],*[[c+' 逐局表',sha(R/c/'episodes.jsonl')] for c in C],['四路配对表',sha(R/'paired.jsonl')],['闭环验收文件',sha(R/'closed_loop.acceptance.json')]]
table(['对象','SHA256'],[[k,'§'+v+'§'] for k,v in hashes],['---','---'])
add("""### CPU 离线复现命令

下列命令只使用现有文件，不加载模型、不派发 GPU 作业。第一条核对已封存的场景、路径、轨迹、文本请求和姿态。后续命令从正式行及逐步控制重新计分，核算配对区间、耗时和设备时间，重建报告的副本。请在项目原环境执行，保留原始文件与路径。""")
add(r"""
§§§bash
cd /home/jmguo/code/LooSkip/Agent/R19A/v2
./reproduce_commands.sh closure
source gr1_fresh/env.sh
export CUDA_VISIBLE_DEVICES=''
cd analysis19/final_audit
"$PY" -B recount.py
sha256sum -c raw_recount.sha256
"$PY" -B resources.py
"$PY" -B build_report.py
cmp RETURN.md /home/jmguo/code/LooSkip/Agent/R19A/RETURN.md
§§§
""")
add("""**交付边界**　闭环验收与独占计时分别核算。本次 CPU 复核通过，四路闭环结论有效。独占 B1 未验收，未生成联合性能结论。没有为填补缺失列追加实验。""")
doc='\n\n'.join(parts).replace('§',chr(96)).replace('；','。')+'\n'
write('RETURN.md',doc.encode())
print('saved',D/'RETURN.md',len(doc),'characters')
