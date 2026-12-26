> 归档补充说明。方法文档在归档后补入，文中原设计的 13 组不代表本版均已完成。闭环范围以[快照回执](../checks/acceptance_1900.json)为准。方法源码和入口证据引用 R14B 目录内的原文件。

# R14B 运行和复现

所有命令从 `/home/jmguo/code/LooSkip/Agent/R14B` 执行。保留 R10F、R14A_F5、R11 的目录结构以及签名对应的 easywam、数据、harness、NVIDIA 驱动与 EGL 配置。本轮无训练，所有模型入口均指向 F5 合并 EMA。实际资产路径、加载的 Python 模块和版本见 [封存清单](../plans/frozen.json) 和 [评测协议](../../../../plans/waves.json)。

```bash
cd /home/jmguo/code/LooSkip/Agent/R14B
bash reproduce_commands.sh inspect
bash reproduce_commands.sh resume
bash reproduce_commands.sh verify
bash reproduce_commands.sh report
```

- `inspect` 只读汇报进度和物理设备。处于运行状态时 `resume` 只读已在运行的同签名任务。已验收时不再计分。
- 若主控退出，独立的 keeper 每分钟检查一次，先重验签名和原子波，再按缺波恢复。手工执行 `resume` 可在 keeper 也退出时重建它。PID 和进程组见 `runtime/`、`logs/processes.jsonl` 及各组会话。没有公网监听，B4 使用专属管道。每个波持有配置锁和 GPU 租约，文件提交采用同文件系统不覆盖硬链接，内容先 fsync 和回读，目录再 fsync。每次恢复以签名和已提交文件为准。任何正常失败均保留。
- `verify` 重验资产、步长、掩码、冷检、真实波、历史轨迹、时钟、各比较统计与计时原始轮。每次复核只纳入已完整签入的组。若只需由已核验的派生表重建报告，执行 `report`。最终回执位于 `checks/acceptance_1900.json`，旧版全矩阵不发通过标记。
- 共享卡旧计时来自历史批次，闭环全程 B4。计时独立进程采用同一套 F5，B1 同轮各路线各执行一次。模型时延只比较本轮同场配对。

## 19:00 版运行范围

[修订清单](../plans/acceptance_1900.md) 决定本次验收。原 13 组总矩阵和原版入口在 plans/ 和 review/legacy_13/ 留档，不会自动恢复。F150、F36、L30 沿用历史审计。F60 已完成，P90-B 和 U90 优先，P42 已开组继续收完。其他六组在主控的配置锁层面暂缓。仍用原主控派生的进度更新入口调整 GPU 租约，每个工作进程只能在波间交接。原始控制器中的旧候选不能越过修订租约。

运行中 inspect 可查看原控制器和修订回执。resume 只恢复缺少的租约保护、复核进程及断线的调度，不会启动第二个主控。verify 从原始记录复核所有已签入组及完成的同场计时。它不训练、不重播计分。report 使用同一批已签入记录重建报告，19:00 后保留首版。首版的阶段快照在 review/first_1900/。独立复核表 results/paired_1900.csv 只列本次探索性对照。

## 从空输出目录复算

七组验收并生成最终报告后，可在原服务器上从已有的签名记录、逐局缓存、原始波和模块时钟复算。运行下面的命令创建全新目录 `rebuilds/check_01`。已有同名目录会拒绝写入。再次复算请换新名称。

```bash
cd /home/jmguo/code/LooSkip/Agent/R14B
bash reproduce_commands.sh rebuild check_01
```

复算仅用 CPU，保留原始波和历史审计链，独立重读 3,500 波，重建闭环明细、配对结果和计时表，逐份比对 CSV 和报告哈希。完成记录写入 `rebuilds/check_01/checks/rebuild.json`。报告沿用首次最终验收时间。该命令不启动控制器，不重做闭环或实卡计时。原版全矩阵的 fresh 启动方式在本修订范围内停用。

## 时钟与故障记录

`results/summary.csv` 的净计分只用有效正式波的时间区间并集。每槽的 reset 时间在新波中可由 `(start_ns-reset_start_ns)/1e9` 还原，含恢复环境时需要的前序 reset。每次规划记录客户端发起、服务起止、客户端收到动作四个单调时钟时间。旧数据有客户端发起和返回、整批推理时长，差值包含排队、屏障、进程间传输及同步。设备物理映射和加载负载见 `logs/capacity.jsonl`、原子波内的 execution 与准入记录。芯片利用率是驱动采样值，不能替代活动波区间。

启动无调度器作业环境变量，未发现本机预约标记。准入核对授权的 GPU 0–7、UUID、PCI、EGL 映射、温度和可用显存。新驻留进程按 10,800 MiB 检查，CUDA 分配上限保留 5 GiB，另在领取下一个波前复查，出现显存不足退让后重放整波。完整配置的原始采用记录与失败分开保存。
