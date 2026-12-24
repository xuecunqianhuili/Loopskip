## 仅供后续明确授权的正式运行

以下命令没有在本轮启动。先在 OUT 执行 verify，只有当前签名下两项 Step-0、全部 16 局 B1 冷启动及真实中断恢复通过，full 才接受该基准的一条路径。每条命令都独立启动固定八卡的 B1 分片，一次只运行一条。C 和 A 共 22,400 局，加入 B 共 33,600 局。每条 GR1 命令对应 1,200 局，每条 RoboTwin 命令对应 10,000 局。

```bash
cd /home/jmguo/code/LooSkip/Agent/R13A
./reproduce_commands.sh full gr1 C
./reproduce_commands.sh full gr1 A
./reproduce_commands.sh full twin C
./reproduce_commands.sh full twin A
```

独立的跳层候选 B 仍需验证，未引用 R11 选择结论。S 仅标记最高计算量配置。

```bash
./reproduce_commands.sh full gr1 B
./reproduce_commands.sh full twin B
./reproduce_commands.sh full gr1 S
./reproduce_commands.sh full twin S
```

启动正式命令后，若发生基础设施中断，执行 `./reproduce_commands.sh resume` 只续最后授权的单个配置。如已切换其他授权，可再次执行原 full 命令按签名补齐缺项。不要跨签名手工拼接结果。C−A 固定 N，B−A 固定 Ka 和 N，S−C 固定 Ka。汇总的净胜按前者减后者。审阅 `src/report13.py` 和 `results/<基准>/<签名>/report-*.json`。
