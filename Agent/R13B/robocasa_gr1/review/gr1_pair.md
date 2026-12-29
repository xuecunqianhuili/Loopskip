# GR1 双模型加速闭环

渲染修复和原始证据见 [GR1 原始帧复现核查](gr1_render.md)。本轮单独授权 GR1 的官方 LoopedWAM-E 和训练终点 F10850 EMA 各一轮。已在运行的 F 先行。E 通过独立门禁后，可先在一张 F 暂时无法准入的卡上复用 F 已经提交且验签通过的连续场景。F 全量验签结束，剩余 E 局次转入多卡队列。RoboTwin 作业保持原样。顶层训练状态的 DONE 只表示原有 F 流程完成，两模型状态以 [run/pair.json](../run/pair.json) 为准。

使用同一份 24 × 50 桌面任务清单和只写一次的场景记录，环境 seed 0，动作每次规划 seed 42，固定 C、B1、Kv=Ka=4、N=2、H=32、执行 12 步、上限 720 步。两模型独立通过两任务逐位对照、冷启动、进程中断恢复和加速检查，其他卡核对主卡轨迹及原始渲染。正式局走 vla-evaluation-harness 的同步服务和分片、UltraFast 的 CUDA Graph 驱动，原生 starVLA 环境和判定。每张卡最多两个独立 B1 服务，按峰值、可用显存和训练优先级动态准入。所有自检局单列。正式失败与超时保留。

[已签名的配对清单](../checks/pair/95d6fac48c0483fe02427d9dfa863d028e11fb61ff75803ada4a9071b565f4f4/plan.json) 包含两条运行签名、权重、统计量和加速版本。F 和 E 的逐局文件分别在 results 下各自签名的 C 目录。两者共用 plans/eval 下协议签名对应的 full 场景目录。监控每 30 秒验证新文件签名、对应场景、控制步数、首帧、噪声、加速调用数和硬件记录。漂移和签名错误须先诊断，不放宽阈值。全量后先复验 E，再复验 F 并要求双向逐局键集合相等。配对报告含 F 独胜 W、E 独胜 L、净胜、双侧精确 McNemar p 值、按任务分层配对重采样的 95% 区间。只能解释为整体后训练差异。

## 监控与验收

在服务器运行下列命令查看状态。仅监控进程意外退出且评测健康时，可用同一入口重接，锁已持有时不会重复启动。它不会重启训练，也不会绕过评测的停止标志。

```bash
cd /home/jmguo/code/LooSkip/Agent/R13B/robocasa_gr1
cat run/pair.json
tail -n 10 logs/pair.log
./monitor_pair.sh
```

原有 F 的进度和日志为 run/eval.json 和 logs/super-*.log，E 的进度和日志为 run/baseline.json 和 logs/pair_baseline.log。每服务的独立日志保存在 logs/eval 下。队列控制单元测试见 logs/pair_control_test_95d6.log。最终须看到 run/pair.json 为 DONE，checks/pair 下该 F 签名的 verified.json 记录 1,200 对，并与 F 的 paired.json 及 E 的 absolute.json 一致。两个报告的独立复核命令如下。

```bash
cd /home/jmguo/code/LooSkip/Agent/R13B
source shared/env.sh robocasa_gr1
"$PY" "$OUT/shared/eval/run.py" verify --verify-baseline
"$PY" "$OUT/shared/eval/run.py" verify
```

## 扩容与等待

F 正式控制器继续使用原有分片，没有中断计分进程。原始控制器最多运行 16 个固定 B1 服务，每卡最多两个。根据实际卡的任务、余量、锁和验收情况使用 GPU 0–7。GPU 2 有 R13A 的旧设备渲染记录，现行签名仍将其排除。在通过原生跨卡复测之前，不允许任何卡提交正式局。训练卡与预编码卡继续受共享锁保护，实际物理卡数以 run/eval.json 或 run/baseline.json 中服务的 UUID 为准。逻辑服务数不等于物理卡数。

GPU 0 和 1 的额外跨卡复测进程见 src/qualify_gr1.py、logs/qualify.log 和 run/qualification.json。它仅执行次卡的 Step-0 和冷启动，结果交原控制器复验和派发。E 可以在未被 F 正式控制器使用且有足够余量的卡上提前自检。E 的主卡预检和速度门禁见 run/prestage_E.json 和 logs/prestage_E.log。

E 和额外复测使用实测峰值定准入，取同类峰值的 120% 与 10 GiB 下限中的较大者，卡上再留 4 GiB，并计入其他服务待增长的显存。压力保护、CUDA 子进程上限、GPU 锁和训练优先级均保留。参数及脚本摘要见 run/resource_plan.json，配对监控切换日志见 logs/pair.log。切换期间仅重接了监控进程。控制逻辑测试见 logs/pair_capacity_tests.log。


## 单卡先行及多卡接管

[提前执行 E 的进程](../src/early_gr1.py) 与主 E 调度器共用同一把 prestage_E.lock。它仅在 E 已经独立通过完整门禁，且该卡留有实测峰值与安全余量、F 控制器无法使用时启动。按固定任务和试次顺序检查 F 已提交的场景、逐局签名与加速证据。该任务全部 50 局已提交或可用的连续场景比 E 至少多 25 局才可开工。每约 3 秒检查新增场景和显存。若 F 尚未完成该任务且剩余已核验场景缩至 5 局及以下，E 服务让出卡，等待同一任务后续场景。签名或初态异常终止核查。没有使用测试成绩决定顺序。F、E 使用同一写入一次的场景库，分别写入各自的结果目录。主 E 调度器启动前，提前执行进程交还锁。其后由主调度器逐任务读入已完成的前缀，缺失局继续按相同试次执行。E 一共仍为 1,200 局。2026-12-26 北京时间 12:58:09，E 在 GPU 1 获得首个正式服务，F 的首任务已有 30 条连续验签通过的场景。启动核对见 logs/pair_sequence.log。

运行中可查看 run/parallel_E.json、logs/early_E.log、run/pair.json 和 logs/pair.log。可在 R13B 目录执行下面两行获取最近 3、10、30 分钟的实测吞吐以及实际工作卡。自检、门禁和未提交的局均不计入。

```bash
source shared/env.sh robocasa_gr1
"$PY" src/throughput_gr1.py
```

## 剩余卡提前复测

为了让主 E 评测在 F 结束后尽快并行，src/qualify_e_tail.py 在后台等候。它只有在 E 单卡先行进程正常交还 prestage_E.lock 且 F 的剩余任务都已有执行服务时才会申请空闲次卡，复用已锁定的 Step-0、冷启动和跨卡逐位检查。该进程不会启动正式局。F 有未派发任务、训练请求或显存压力时让出卡。GPU 2 仍按原签名排除。来不及完成的复测由主 E 调度器接续，主 E 只会在对应卡通过门禁后派发正式局。

状态见 run/qualify_E_tail.json，日志见 logs/qualify_E_tail.log。logs/test_e_tail.log 保留了测试初次模拟数据不全和修正模拟数据后 8 项调度测试通过的记录。双模型同时运行的第一次验签快照见 [dual_active.json](../checks/pair/95d6fac48c0483fe02427d9dfa863d028e11fb61ff75803ada4a9071b565f4f4/dual_active.json)。后台服务在服务器上独立运行，关闭对话不影响进程。

### 2026-12-26 晚间补充

官方 E 后续在 [独立渲染协议](../official_e_fp32/RETURN.md) 下重新验收。[新轮次进度](../official_e_fp32/STATUS.json) 与本文原记录分开保存。原 106 局保留，禁止将两套像素协议的记录联合计分或用作同场景配对。
