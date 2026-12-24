## 运行状态与复算

本轮在 `/home/jmguo/code/LooSkip/Agent/R02` 独立归档，父仓 90abcd4，03 子仓 6edd0a8，共享框架 a7d3f9d7f 只读。tmux 会话 `R02-1797348145`，控制器 PID 2903059，实际命令 `bash ./launch.sh`，已退出，导出码 0。15 个独立 eval_id 的 112 条原生记录已对齐 19977 个物理步，含 4 条校准、105 条三方直接比较和 3 条条件复验。未完成局为 0，没有本轮实验进程。正式队列未创建。

02:35 校验器发现运行说明追加到已冻结的计划，已移至 EXECUTION.md 并按冻结哈希恢复计划。03:04 调度脚本遗漏 Path 导入，派发前退出，03:12 修复后仅续跑一次。原报错仍在日志，开销计入墙钟。收尾时汇总表计时变量引用过早，调整顺序后重导成功，逐窗、逐局配对和路径文件哈希未变。上述均未改变判据、样本或任务结果。

以下在 R02 目录执行。前五条用于查看、重导、复算和索引。后两条是窗口期启动与断点恢复入口，派发和计算窗口均已关闭，不会再启动实验。恢复只对本轮原计划查缺，需先查会话、锁及原生提交，保留有效失败。

```bash
bash reproduce.sh status
bash reproduce.sh inspect main00
bash reproduce.sh export
bash reproduce.sh evidence
bash reproduce.sh index
# 窗口内按需使用，启动与单队列恢复互斥
bash reproduce.sh start
bash reproduce.sh resume main00
```

`manifest.json` 保存来源、哈希、任务计划和进程历史，`code.diff` 为隔离副本差异。原始数据在 `raw/{train,dev,test}`、`raw/bench/<队列名>/{plan.json,recording-*.sqlite,tasks,traces,episodes.jsonl}`，日志在 `raw/logs`。目录内的 runs、paired_windows、routing、paired_failures、harness_benchmark 五份 CSV 分别对应运行、逐窗、路径、同初态与性能。复核只读已有输出，未再次跑留出或训练。
