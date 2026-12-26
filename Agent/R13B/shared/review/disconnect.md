# R13B 断开对话后的运行说明

北京时间 2026 年 12 月 25 日 16:27，两个独立的 resume 控制器均在运行。RoboCasa-GR1 tabletop 使用 robocasa_gr1 目录，RoboTwin 2.0 使用 robotwin 目录。每域 G0–G4 均通过。前者已验签第 6,510 步完整断点，后者已验签第 4,000 步完整断点。请以随时间原子更新的顶层 STATUS.json 及各域 RETURN.md 为准。

两个控制器、状态进程使用独立会话，PPID 为 1，无控制终端。训练标准输入为 /dev/null，输出落本域日志。服务器登录管理器当时的 KillUserProcesses 为 false。正常退出对话无需发送停止信号或重新启动训练。若服务器重启、被管理员终止，或发生未自动恢复的代码和数据错误，则另行检查。

每域训练到 10,850，取本域末步 LoRA EMA 导出 weights/F10850_merged.pt 及同目录 dataset_stats.json。随后独立验证合并矩阵、原版加载与部署门禁。仅通过门禁后才执行该域全量评测，目标为 RoboCasa-GR1 1,200 局和 RoboTwin 10,000 局。R13A 的 GR1 原始渲染曾漂移，若复现，保留证据并暂停计分。不会自动启动额外官方 E 基线。实时进度中的训练 ETA 仅基于当前进程，未包含部署、排队和仿真时间。

查看当前状态和已验签的最近断点可使用下列命令。训练阶段的当前步数可能领先于已提交断点。

```bash
cd /home/jmguo/code/LooSkip/Agent/R13B
head -8 RETURN.md
cat robocasa_gr1/run/progress.json robotwin/run/progress.json
./reproduce_commands.sh verify both
```

如控制器已退出且故障已排除，按锁续接。可以将 both 换为 robocasa_gr1 或 robotwin。

```bash
cd /home/jmguo/code/LooSkip/Agent/R13B
./reproduce_commands.sh resume both
```
