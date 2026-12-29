# R22　RoboCasa-GR1 操作手册

## 采集与恢复

只在以下目录操作。默认命令不进入正式模式，已运行时只回显私有会话 PID。日志使用 UTC，JSON 时间戳为 Unix 秒。执行器、仿真子进程、模型和文本权重的缓存均在本轮工作区，模型原件只读。

```bash
cd /home/jmguo/code/LooSkip/Agent/R22
./launch.sh
./launch.sh status
./launch.sh check
tmux -S "$PWD/run/tmux.sock" list-panes -a
```

守护进程持有 state/guardian.lock，总控另持 state/control.lock。GPU 按 UUID 在本目录加锁。每个模拟器独立 socketpair，文本服务使用 state/text 下的私有 Unix socket，不开放 TCP 端口。进程表以 PID 和出生时间确认所有权。异常重启使用同一条启动命令。切勿删除异签名回执、完成的失败局或旧实验数据。手工暂停标记 state/STOP 只对本轮生效。有意恢复时先确认此标记属于本轮暂停，再移除标记并照常启动。

- plans/protocol.json 固定官方 E、原生统计、Wan、R20 和 R19A 依赖。plans/collection.json 固定采集源文件与训练清单。只读导入 R20 的模型与封版 Router，simbridge20 使用 R22 私有根运行。原生分片沿用 vla-evaluation-harness。各环境独立推进，预测 B1 串行，不混批。
- 单卡准入先在工程根 0 用归档命令逐步核对 GPU 渲染、控制与状态。专用文本卡可使用原生分层加载或全驻留 T5，先逐字节对照相同的 R20 输出。每个请求重新编码。模型端单独验证 61 条路径及两步求解、K/V、控制包与工程原件。因共享机器显存有限，视觉和 P42 使用独立 CUDA 图，其余路径只运行所选的原生算子。模型卡和渲染卡可分开，实际设备均写入分叉回执。GPU 2 不属于 R19A 允许的 GR1 渲染设备。
- plans/preflight.json 在采集前确定三个时间段的复放样本。每个都做空干预和原 U。新采集只取 collection/queue.jsonl，对应 collection/F 和 collection/S。每条在 12t 前用归档命令复放同根前缀，之后只从本分支的当前观测请求新动作。每个键先落可追溯的轨迹再提交签名回执。缺失键可重试，零奖励也正常提交。
- 控制器检查设备上下文、现有任务公开预留、峰值、CPU 和吞吐，必要时只收缩 R22。近期速率取有效键增量，零吞吐不推算 ETA。logs/inspections.jsonl 约每 20 分钟记录一次核查，logs/samples.jsonl 约每分钟采样。详细信息见 logs/jobs.jsonl、logs/dispatch.jsonl、logs/commits.jsonl，故障见 logs/issues.jsonl、state/issue-* 与 logs/control.log。
- journal22 验完全部分叉才创建 collection/records.jsonl 和 checks/records.json。训练在单线程 CPU FP64 上完成。仅训练集估计统计量，两个头共 130 个参数，λ 固定 1。校准只使用开发集的档位预测，每条代表 20 次规划。训练输出为 weights/heads.pt、weights/heads.json、weights/heads_solution.npz 和 results/dev.json。封版在 plans/deployment.json。新进程独立复载后用工程根 1 在线规划，逐步核对 720 个控制步和 60 次决策，只有通过后才写 checks/ready.json。工程不计分。

## 只读检查

```bash
cd /home/jmguo/code/LooSkip/Agent/R22
source env.sh
export CUDA_VISIBLE_DEVICES=''
"$PY" -B src/audit22.py --check
"$PY" -B src/journal22.py index
"$PY" -B src/check22.py --deep --assets
```

完整重查可单独运行 `"$PY" -B src/audit22.py --redo` 和 `"$PY" -B src/audit22.py --archives`。以下复算命令限对应证据已生成后。前两条只复核已拟合权重和封版，最后一条验证独立工程签名。

```bash
"$PY" -B src/fit22.py verify
"$PY" -B src/release22.py verify
"$PY" -B -c 'import release22; release22.verify(True)'
```

CPU 功能自测可用 src/testbudget22.py、src/checkmodel22.py、src/eval22.py selftest 和 src/bench22.py selftest。CPU 真 E 诊断 src/checkmodel22_cpu.py 使用归档工程帧，精度与 GPU 路径不同，不用于标注、部署验收或正式结果。

## 已授权的完整正式评测

用户已在后续指令中明确授权 Adaptive 和 Shuffle 各 1,200 局。默认采集命令本身仍不派发正式局。自动衔接使用单独的 [授权单](plans/full_eval.json)，仅接受已通过工程验收的版本。两个模式共用互斥调度器。自动衔接运行时不要重复手工启动。在 R22 目录用以下命令检查或恢复单独的正式评测调度。

```bash
source env.sh
cat state/after22.json
tmux -S "$PWD/run/tmux.sock" list-panes -a
# 仅当 after 窗口不存在且授权依然有效时恢复
tmux -S "$PWD/run/tmux.sock" new-window -d -t r22ctl -n after -c "$PWD" 'source env.sh; export CUDA_VISIBLE_DEVICES=""; exec "$PY" -B src/after22.py --follow >>logs/after22.log 2>&1'
```

检查 state/after22.json 与 logs/after22.jsonl。通过训练损失、权重与独立工程局验签后，自动衔接会等待原服务退出，依次执行两组正式局与配对发布、复验。最终凭据为 checks/full_eval.json。以下手工单组命令供独立恢复。每组完成并退出后再单独启动下一组，各自用相同命令恢复。汇总在两组各有 1,200 条回执后才允许读取旧正式对照。

```bash
cd /home/jmguo/code/LooSkip/Agent/R22
./launch.sh formal Adaptive
# 第一组完成后独立执行
./launch.sh formal Shuffle
# 两组完成后执行
source env.sh
CUDA_VISIBLE_DEVICES='' "$PY" -B src/eval22.py publish
CUDA_VISIBLE_DEVICES='' "$PY" -B src/eval22.py verify
```

Adaptive 对 R20 是主比较，Adaptive 对 Shuffle 用于观察预算与观测匹配的影响，另行与 R19A BS2-42 配对。按任务分层对 24×50 配对样本重抽 20,000 次，同时报告 Close、Novel、W/L、95% 区间和双侧精确 McNemar。两路实际均值各距 42 与彼此差异均应不超过 0.10，逐档占比差不超过 2 个百分点。偏离照实报告。开发单次干预不能作为闭环结论。

## 同机独占 B1 计时

仅在目标 UUID 确认独占、无其他作业预留时执行。下列命令提取已验收的工程卡及其准入凭据。独占检测失败时不认定有效时延。每路预热 20 次，再以 24×5 个相同输入交错测量，BS2-42 使用相同 R22 路由前端，计时包含其开销。

```bash
source env.sh
UUID=$("$PY" -B -c 'from common22 import read;print(read("checks/ready.json")["uuid"])')
TOKEN=$("$PY" -B -c 'from common22 import read,Path;print(next(Path(x).stem for x in read("checks/ready.json")["evidence"] if x.startswith("checks/admissions/")))')
CUDA_VISIBLE_DEVICES="$UUID" "$PY" -B src/bench22.py run --uuid "$UUID" --token "$TOKEN"
CUDA_VISIBLE_DEVICES='' "$PY" -B src/bench22.py verify
```

## 同机平级调度

2026 年 12 月 28 日晚的更新覆盖原有固定优先级和整组退让策略。所有新启动的采集、工程复载及正式组总控都使用 src/control22.py、src/capacity22.py 和 src/leases22.py。每 15 秒重算所有 UUID 的余量，环境结束、服务就绪及检测到显存释放会提前唤醒。先扩已有 B1 服务的独立环境，再考虑新增策略副本。启动与推理都在共享锁外执行，单个任务只有确需两段 T5 时才同时申请两个 UUID。独占计时使用另外的手工入口。

共享目录为 /home/jmguo/code/LooSkip/Agent/.gpu_dispatch/ 下的本机名目录。使用每个物理 UUID 的非阻塞 flock，锁内复核 NVML 和有效租约，原子发布本轮租约。每项记录 owner_pid、worker_pid、pending_mib、updated_at 和可核对的进程出生时间。只更新以 R22- 开头且本轮签发的记录。没有租约的作业只取直接可观察的占用和波动。资源调度无需读取其他实验的文件。用户指定的固定模型输入、训练源与评测配对材料仍按原科学协议验签。

每卡计算剩余容量时，从空闲显存扣除未到账的增量与一份 1,536 MiB 安全余量。常驻模型只计一次。对同一在卡进程的租约增量与观测波动取较大值，采用 PID 加出生时间识别。已消失的占用不继续扣费。未到账的本轮服务与环境在获得物理进程后按实际显存冲减。没有为后续训练或正式评测留卡。资源压力时先暂停该卡新增，若物理空闲连续 30 秒低于卡级余量，同轮压力只对该卡最近 4 分钟内新增的最后一个环境设置局末停止标记，至少 5 分钟后才允许另一次收缩，保留常驻策略、文本和其他卡。调度器没有进程终止路径。

20 分钟核查见 logs/dispatch_reports.jsonl 和 state/dispatch_report.json。记录最近两个十分钟的唯一完成速率、有效增量、卡级显存低点、PID、未到账量、CPU、含等待的请求时延和待重试键数。日志时间为 UTC。当前总控记录见 logs/equal.log，过往控制器见 logs/adopt.log。对 22:20 至 22:27 切换期间的事件，保留原始退让及退出记录。旧调度程序曾终止本轮分层文本 PID 1422404。新常驻服务 1631577 接受验签并跨接管保留。历史回执和有效失败局均未更改。

## 训练损失监控

私有 tmux 窗口 loss 独立运行，不分配 GPU。每 30 分钟记录一次，并在采集、打包、拟合、复载和验收状态切换时加查。最新记录见 state/loss_watch.json，历史记录见 logs/loss_watch.jsonl，异常可查 logs/loss_alerts.jsonl。原有 20 分钟增量验签继续独立运行。需要单次检查时执行以下命令。

```bash
cd /home/jmguo/code/LooSkip/Agent/R22
source env.sh
CUDA_VISIBLE_DEVICES='' nice -n 19 "$PY" -B src/losswatch22.py
```

若 loss 窗口消失且仍需监控，可在本轮 tmux 会话中用下列命令恢复。脚本持有本轮私有锁，封版工程通过后退出。

```bash
tmux -S "$PWD/run/tmux.sock" new-window -d -t r22ctl -n loss -c "$PWD" 'source env.sh; export CUDA_VISIBLE_DEVICES=""; exec nice -n 19 "$PY" -B src/losswatch22.py --follow >>logs/losswatch.log 2>&1'
```

拟合前 loss 字段为空。正规方程仅求解一次，每头的 loss 为训练集加权 MSE 加上标准化斜率的平方和，偏置不受惩罚。输出权重前检查目标值不超过仅用训练标签均值预测的 MSE。监控进程还按验签后的 3,456 个训练样本单独复算目标、均值、方差、梯度及矩阵残差，复核 FP32 分数和决策。开发集收益不用于判定训练异常。

## 并发与接管记录

本轮调度的资源快照、目标环境数和变更原因保存在 STATUS.json、logs/samples.jsonl 与 logs/scale.jsonl。更换总控时由独立进程预读已验签清单，在一轮采样结束时接管 control 锁和已登记的 worker。该次接管记录见 logs/adopt.log 与 logs/maintenance.jsonl。调度器的扩容取决于实测空闲核心、已预留显存、UUID 准入和最近的实际吞吐。已有并发保留，新的环境逐个启动。压力下的处理以上述平级调度规则为准。

采集时同任务、同层次、同分支的剩余根可以共用一条环境启动序列，最多 48 个训练根或 16 个开发根。正式局按预先固定的任务编号分配，0–11 每个序列最多 50 局，12–23 最多 25 局。仅连续局键可共用一次原生启动，遇已验签或在跑的键就断开。每局仍按原生初始化次序和独立局键恢复，每个请求只使用本局当前观测执行一次 B1。调整只改变启动顺序及单次启动可服务的局数，按原始初态和剩余规划数预估队列成本，无标签筛选。

## 低显存常驻文本服务

若常规 T5 的可用空间不足，可以用 src/leantext22.py 将原生 BF16 词表留在 CPU。每个请求都重新分词、查询 128 个位置并执行全部 24 层。计算层可在一张卡上常驻，也可在两张卡上把 24 层划成前后两段依次执行。段长只按两张卡的余量确定，首段 12 至 18 层，每层按 368 MiB 加上单卡固定余量核算。首次通过 GPU 验收的分段为 16 层和 8 层。两卡分别按 UUID 绑定、锁定、预留并核查外部压力，使用已经验收的 GR1 设备。另允许未列入 GR1 渲染列表的 GPU 2 经 src/compute22.py 单独核对完整文本编码后参与 T5 运算。该卡不能承担 EGL、策略端仿真探针或渲染验收。

新端点先核对 Wan 和 tokenizer 的签名，逐字节对齐 R20 的交替提示和 40 条 R19A 独立静态编码。准入后才写入私有服务目录。硬件、源文件、权重、部署方式、峰值及回放计数写入 checks/leantext/ 与 checks/text/。仍然使用同一个 R19A B1 传输协议和每请求独立标识。可主动切换时先让新端点通过准入，撤下旧端点的发现文件，然后留出 95 秒让此前已接收的请求完成。未提交的分叉按原键重新执行。

## 最终回执

两次正式复核都会按文本服务实例及请求编号验明全部 144,000 个请求互不重复。计数与摘要保存在 results/formal.json 的 source 中。checks/full_eval.json 存在时，重复执行 ./launch.sh 或单组正式入口会核对授权、封版、两组局键和正式文件签名后退出，保留双组状态。完整的逐局复验使用上面的 src/eval22.py verify 命令。

私有 finish 窗口仅在两组正式验收完成后更新 RETURN.md 和 STATUS.json。先检查授权、工程封版、训练复算、完整两组局键、配对汇总、双重验签与 SHA256，再更新并读回。原始末组回执存于 state/formal_done-*.md。窗口已在运行时无需重启。独立恢复可执行以下命令。

```bash
cd /home/jmguo/code/LooSkip/Agent/R22
source env.sh
CUDA_VISIBLE_DEVICES='' "$PY" -B src/finish22.py --follow
```

## 按采集实测预留渲染显存

运行 CUDA_VISIBLE_DEVICES='' "$PY" -B src/eglprofile22.py 可复算 checks/eglprofile.json。输入为截至 2026 年 12 月 28 日 11:19 UTC 的三个固定日志前缀。按实测 156 个能唯一归属的仿真进程和另一个 191 个可按类别归属的口径检查，均得到下列采样峰值。抽样不能排除更高瞬时峰值。

| 采集任务编号 | 峰值 MiB | 每环境最低预留 MiB |
|---|---:|---:|
| 3、4 | 2239 | 2600 |
| 0、1、2、5 | 1967 | 2304 |
| 6 至 23 | 1739 | 2048 |

每个已派发的环境从派发时起计费。分叉服务根据实测峰值加 300 MiB 向上调整，混合设备按最保守的已用量与额度对应方式核算。另按存活作业的历史峰值、每卡额外 1536 MiB 以及其他任务的预留核算。正式、工程与未识别的环境继续使用最高档。此处数值只影响调度。

采集时分层文本编码较慢的情况下，优先安排新预测较少的晚段分叉。常驻编码恢复后按预计队列工作量排序。排序不读取成功位或预测分值。所有实际分叉仍须完成原始 720 步。
