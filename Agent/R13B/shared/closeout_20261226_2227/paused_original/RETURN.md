# LooSkip R13B · 未来视觉监督 F

北京时间 2026-12-26T22:28:28+08:00。仅以本轮真实回执为准，阶段和设备实时信息见 [STATUS.json](STATUS.json)。

| 域 | 阶段 | 正式更新 | 主窗口总量 | 计划有效配对 | 工程验收 |
|---|---|---:|---:|---:|---|
| [RoboCasa-GR1 tabletop](robocasa_gr1/RETURN.md) | DONE | 10,850 | 6,020,058 | 1,322,402 | G0 PASS，G1 PASS，G2 PASS，G3 PASS，G4 PASS |
| [RoboTwin 2.0](robotwin/RETURN.md) | BLOCKED | 10,850 | 6,075,103 | 1,238,230 | G0 PASS，G1 PASS，G2 PASS，G3 PASS，G4 PASS |

两域独立从各自官方 E 初始化。每域 10,850 个有效更新，GBS 128。先通过全部训练门禁，再更新正式参数。只有终点 EMA 可合并。闭环分别为 GR1 1,200 局和 RoboTwin 10,000 局，固定 C、B1、N=2。没有启动官方全量基线或路径矩阵。

R13A 的资产和仿真版本已复核。未发现本地 R10_XBench 目录。R13A 曾在 GR1 GPU 2 检出原始 EGL 渲染漂移，本轮须通过新进程门禁。训练不依赖模拟器通过。历史自检均未计分。

[模型、版本与训练口径](shared/review/recipe.md) · [进程和资源记录](shared/logs/status.jsonl)

## 复跑

```bash
cd /home/jmguo/code/LooSkip/Agent/R13B
./reproduce_commands.sh verify both
./reproduce_commands.sh resume both
```

第二参数可选 robocasa_gr1、robotwin、both。inspect 执行只读来源核验。prepare、train、merge、eval 各自运行至对应阶段。resume 在独立锁下从已验签状态接续到终点及闭环。已有进程时复用该进程。baseline 为另行启动的官方 E，不在 resume 流程内。verify 对现有阶段验签，未过的门禁保留为待验收。
