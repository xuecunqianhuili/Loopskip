# R19B 执行、恢复与验收

[第一份复用回报](R13_REUSE.md) 保留首次现场。当前以 [STATUS.json](STATUS.json) 的心跳、实际进程和各域签名为准。所有写入在 Agent/R19B 内，共享锁文件在 Agent/R19A/control/gpu_locks。源数据、R13 进程与结果、A 的环境和交接只读。任务只有两条 F 训练轨迹。

## 命令

```bash
cd /home/jmguo/code/LooSkip/Agent/R19B
./reproduce_commands.sh status
./reproduce_commands.sh inspect both
./reproduce_commands.sh verify both
./reproduce_commands.sh resume
./reproduce_commands.sh summary both
```

- `resume` 查询控制锁。原总控仍在时返回存活 PID，若已停止则断连启动同一 B 队列。两域子目录的 `./reproduce_commands.sh resume` 也连接同一总控。无需手工启动训练、编码、导出或评测。
- `inspect` 查询四套 F 签名与当前准入条件，不提交评测。参数 `both` 可换成任一域。域内脚本自动选择本域。
- `verify` 复核计划、断点与逐局。运行中以已完成的签名为准。`recheck` 深查 R13、Wan 和原语言缓存，涉及逾百 GiB 读取。`test` 在临时目录故障注入，并以合成数据复验配对程序。不会计入步数或成绩。
- `summary` 只读已有逐局及 A 的交接，重算本域 review/progress.json、evaluation.md 和完整配对表。E 缺席时仍可交付两版 F 的主比较。配对必须通过全套身份核验。
- 控制日志在 logs/controller.log、logs/supervisors.log 和 logs/physical.jsonl。每域 run 目录记录进程和最新进度，logs/jobs.jsonl 记录实际命令、PID、端口、占卡秒数、退出码和各次日志。GPU 更新和门禁分开记录。两域实际计分入口及签名见 [评测说明](eval/README.md)。

## 队列与资源

[daemon19.py](src/daemon19.py) 持有唯一 controller.lock，空闲时约 65 秒复查，活跃时约 15 秒。每次 [cycle19.py](src/cycle19.py) 在独立循环锁下核验旧作业、进程、显存、预约、A 的用卡需求和本地签名，原子刷新总表和分域状态。设备映射以实际 PCI、GPU UUID、计算和图形进程共同判断。R13 占五张时，将其余三张按物理编号排序，双方有需求时最高号留 A。其他时候 0–5 优先 B，A 有需求时保留 6–7。

[job19.py](src/job19.py) 每项作业一把独立锁，按 UUID 排序非阻塞申请整组共享锁，全部取得再复核空闲。等待时不持有卡锁。监督进程作为 Linux 子进程收割器，直到任务树清空才关闭锁文件描述符。检测到同卡新进程、借卡归还或扩卡决策时，训练写入退出请求，在成功更新边界保存后重新排队。评测在固定分片边界归还，正式 B1 计时要求独占。

GR1 就绪优先。RoboTwin 增量提示按首次使用顺序编码，可边训练边供给。两域解码保持 48 批预取。等待时间高且数据已就绪时独立 VAE 工作者先重编码原探针，逐位通过再生产。空卡按实测等待、剩余进度及其他域需要分配。每个进程组固定 1、2、4 或 8 个 rank、微批 8、全局 128。每次恢复都核对分片合并的样本顺序、逐样本随机种子、环境随机状态、主辅梯度和学习率。

## 断点与终点

|域|1 epoch|2 epoch|3 epoch|每步有效位置|
|---|---:|---:|---:|---:|
|robocasa_gr1|47032|94064|141096|128|
|robotwin|47462|94924|142386|128|

每域 checks/switch.json 绑定 R13B 的完整在线状态。checks/lr.json 和 plans/schedule.json 冻结原始 LR、500 步上升、余弦终点、窗口流和每层游标。checks/contract.json 绑定两者、源文件和数据签名。自检副本先做一次全局更新、回读、复原，要求第一次正式更新与隔离副本一致。正式记录从第 10,851 步起。第 10,851、10,950 步、每个 500 的整数倍、三个里程碑和主动让卡时均保存。第一步及稳定 100 步回执位于 checks/update_010851.json、checks/update_010950.json。

每域 checkpoints/latest.json、previous.json 指向最近两份完整状态。**epoch_1.json、epoch_2.json、epoch_3.json 分别索引永久保留的 update_XXXXXX.pt 和 ema_XXXXXX.pt**。存盘先同盘临时写、fsync、哈希和深回读，再发布指针。恢复时独占 formal.lock，重验原计划与 LR、状态、游标和有效日志，优先最近可信更新。损坏和未提交尾部移入 checkpoints/recovery，禁止修改旧结果。若累计尚未产生新断点，起点仍为 R13B 的 10,850 步。源签名、初态或非有限检查失败不得绕过门禁。门禁记录与已签名逐局不得手动清空。

仅在第三里程碑完成后用 [export19.py](src/export19.py) 一次合并 EMA 到 weights/F3_merged.pt，独立进程用官方加载器检查。主比较限定 K=4、N=2、H=32，每域单权重。仅在两版均有验签全量逐局时按任务及模式配对重抽 20,000 次并计算双侧精确 McNemar。日程和训练量同时改变，没有关闭未来监督的单独消融。
