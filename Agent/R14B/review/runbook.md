# R14B 运行和复现

所有命令从 `/home/jmguo/code/LooSkip/Agent/R14B` 执行。保留 R10F、R14A_F5、R11 的目录结构以及签名对应的 easywam、数据、harness、NVIDIA 驱动与 EGL 配置。本轮无训练，所有模型入口均指向 F5 合并 EMA。实际资产路径、加载的 Python 模块和版本见 [封存清单](../plans/frozen.json) 和 [评测协议](../plans/waves.json)。

```bash
cd /home/jmguo/code/LooSkip/Agent/R14B
bash reproduce_commands.sh inspect
bash reproduce_commands.sh resume
bash reproduce_commands.sh verify
bash reproduce_commands.sh report
```

- `inspect` 只读汇报进度和物理设备。处于运行状态时 `resume` 只读已在运行的同签名任务。已验收时不再计分。
- 若主控退出，独立的 keeper 每分钟检查一次，先重验签名和原子波，再按缺波恢复。手工执行 `resume` 可在 keeper 也退出时重建它。PID 和进程组见 `runtime/`、`logs/processes.jsonl` 及各组会话。没有公网监听，B4 使用专属管道。每个波持有配置锁和 GPU 租约，文件提交采用同文件系统不覆盖硬链接，内容先 fsync 和回读，目录再 fsync。每次恢复以签名和已提交文件为准。任何正常失败均保留。
- `verify` 重验资产、步长、掩码、冷检、真实波、历史轨迹、时钟、各比较统计与计时原始轮。它要求完整数据，只在验收后写正式报告。原始波不改变。若只需由已核验的派生表重建报告，执行 `report`。
- 共享卡旧计时来自历史批次，闭环全程 B4。计时独立进程采用同一套 F5，B1 同轮各路线各执行一次。模型时延只比较本轮同场配对。

## 从空运行目录复现

```bash
cd /home/jmguo/code/LooSkip/Agent/R14B
bash reproduce_commands.sh fresh rerun01
cd replicas/rerun01/R14B
bash reproduce_commands.sh inspect
```

`fresh` 仅供显式复现实验。使用从未使用的名称，不能覆盖现有目录。复制数值和审核代码、两个锁定计划、入口脚本，重定向只读依赖到原始目录，在新目录重新预检、验签、冷启、计分和计时。原始测量结果不复制，所有派生文件和缓存仍位于 R14B 内。独立命名空间下源文件路径不同，重新生成路径与源码签名。重建数据和报告使用该新目录内的同一组命令。请在同一项目当前运行结束后执行完整复现。

## 时钟与故障记录

`results/summary.csv` 的净计分只用有效正式波的时间区间并集。每槽的 reset 时间在新波中可由 `(start_ns-reset_start_ns)/1e9` 还原，含恢复环境时需要的前序 reset。每次规划记录客户端发起、服务起止、客户端收到动作四个单调时钟时间。旧数据有客户端发起和返回、整批推理时长，差值包含排队、屏障、进程间传输及同步。设备物理映射和加载负载见 `logs/capacity.jsonl`、原子波内的 execution 与准入记录。芯片利用率是驱动采样值，不能替代活动波区间。

启动无调度器作业环境变量，未发现本机预约标记。准入核对授权的 GPU 0–7、UUID、PCI、EGL 映射、温度和可用显存。新驻留进程按 10,800 MiB 检查，CUDA 分配上限保留 5 GiB，另在领取下一个波前复查，出现显存不足退让后重放整波。完整配置的原始采用记录与失败分开保存。
