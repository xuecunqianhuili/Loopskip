# LIBERO 官方 LoopedWAM-E

## 已验收的两条历史参考路径

| 本轮路径 | 原始记录 | 成功数 | Spatial | Object | Goal | Long | 规划请求数 |
|---|---|---:|---:|---:|---:|---:|---:|
| E-F60 | R08B_32x10 A0 | 1933/2000 | 485 | 495 | 492 | 461 | 32904 |
| E-U36 | R08B_32x10 A1 | 1933/2000 | 490 | 499 | 491 | 453 | 32989 |

[核验日志](checks/audit.log) 和 [协议](protocol.json) 记录了验收依据。[E-F60 逐局](results/F60/episodes.jsonl) 和 [E-U36 逐局](results/U36/episodes.jsonl) 分别对应 [F60 签名](results/F60/acceptance.json) 和 [U36 签名](results/U36/acceptance.json)。每条路径从原始目录的 500 个原子提交重新计算哈希与同一批次的终止掩码，逐局核对终止快照、完整规划摘要、请求数、步数和成功判定。两路 2000 个稳定状态、完整首观测、指令和逻辑槽位均匹配。[场景文件](scenes.json) 依次保存 suite、task_id、init_state 枚举的 2000 条身份。每四条形成一波，最后一列为逻辑槽 3。所有索引从零起。

R08B 的 A0 和 A1 权重清单仅引用原版 E、VAE、官方统计量与文本来源。其三组真实 B4 验证分别采用全有效、仅 0/2 有效、仅 1/3 有效的组合。视觉 K/V、动作速度、Euler 更新、反归一化结果及夹爪判定与原生计算逐位一致。R19A 在新评测前用相同三组观测重新比较两条路径的原始控制量与命令。上一级 checks/libero/gate.json 保存 CUDA 门禁，CPU 验证不能启动计分。

原版 E 来源为 anhdao69/LoopedWAM 的修订 79fd79721b80dead1a38fca88183164d81d02d54。权重、统计量由 R13A/weights/SHA256SUMS 和本地重算共同确认。R08 中的官方 32/10 正式对照使用五步去噪。R14B/C 与 R17/R18C 的相近路径来自 F5，H/E 为 8/8。它们均未用于本次分数。

## 新局和计时

E-P42 与 E-BS2-42 复用 R08B 的官方初态、控制和渲染器。每局重建环境，固定 seed 42，设置官方初态再做 30 个空动作。首次规划前核对完整稳定状态和观测。任意偏差会保存诊断并停止当前波。每个新请求重建 CPU FP32 [1,32,7] 噪声并复制到四个逻辑槽。终止槽始终保持占位，整波完成才允许下一波。

新局中的 waves/路径/wave-xxxx.json 保存四局原子提交，按波号与内容验签。中断波从相同场景重跑，已终止槽的动作和规划摘要必须逐位一致。正常超时保留。完成 500 波自动生成独立的逐局文件和签名。

单请求计时只从 [120 组档案](b1_inputs.json) 重用未预处理的双视角图像、本体和语言。档案来自 R14B 原始帧并由 R14C 的观测清单逐份验签。四路均重新生成 H=32 动作噪声。R14B 按任务复用环境，R08B 按局新建，完整首观测哈希在初态 0、17、34 分别有 40、11、14 个相同，详见 [单独比对](checks/b1_identity.json)。计时只在四条路之间按同一份原始输入配对，闭环使用独立场景身份。没有导入旧控制、耗时或 F5 成绩。

## 复核命令

从 R19A 目录执行以下 CPU 命令。所有写入和缓存位于本子目录。

```bash
source libero/env.sh
CUDA_VISIBLE_DEVICES="" "$EASY" -Bu libero/audit19lib.py
CUDA_VISIBLE_DEVICES="" "$EASY" -Bu libero/test_worker.py
```

正式 worker 由上一级总控在持有 GPU UUID 锁并核对 CUDA 门禁后调度。以下为总控子进程参数样例，区间左闭右开。

```bash
source libero/env.sh
"$EASY" -Bu libero/worker.py --case P42 --start 0 --stop 10
"$EASY" -Bu libero/worker.py --case BS2-42 --start 0 --stop 10
```

已完成的整路可以用以下 CPU 命令重新聚合。缺波或关键签名不符时终止，不输出部分分数。

```bash
source libero/env.sh
CUDA_VISIBLE_DEVICES="" "$EASY" -Bu libero/worker.py --case P42 --verify
CUDA_VISIBLE_DEVICES="" "$EASY" -Bu libero/worker.py --case BS2-42 --verify
```
