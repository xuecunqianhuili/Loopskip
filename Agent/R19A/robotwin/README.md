# RoboTwin-Dev200 官方 E 场景交接

以[当前发布文件](../handoff/robotwin.protocol.json)为准。A 只接受 R13 在 `Agent/R13B/robotwin/dev200_v1/` 原子发布的 `manifest.jsonl` 和 `READY.json`。R13 先按原生顺序固定每个任务、模式中最先通过专家筛选的两个不同场景。每路为 50 个任务 × 两种模式 × 两个场景，共 200 局。clean 和 randomized 各 100 局。四路合计 800 局，结论限于这个研发子集。

[200 行派生索引](robotwin-dev200-v1/layout.json)仅给出任务、模式、组内序号、步数上限和逻辑槽，行号为 `cell * 2 + trial`。初态、指令、可解性与实际种子均取自 R13 的 Dev200 清单。在完整清单通过验签前，索引不能用于评测。A 不生成场景，不替换初态，不采用其他来源或部分前缀。

## 验签与版本锁定

在本目录可执行以下 CPU 核验。总控在每次调度时重新运行导入器。

```bash
cd /home/jmguo/code/LooSkip/Agent/R19A/robotwin
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
/home/jmguo/miniconda3/envs/loopskip/bin/python -B protocol.py
/home/jmguo/miniconda3/envs/loopskip/bin/python -B test_protocol.py
/home/jmguo/miniconda3/envs/loopskip/bin/python -B cpu/verify_cpu.py
```

- **PENDING** 表示 R13 尚未发布完整清单。场景上限为零，计分和真实首帧自检均等待。
- **READY** 要求清单、协议签名、生成命令、计数和全部 200 个唯一身份一致。检查任务顺序、序号、原生步数上限、未见指令、候选种子链、初态指纹、三路相机和关节值。两条记录须来自同一组连续的接受与拒绝序列。各组均从种子 4300000 开始，指令生成器独享 Random(42)，二次 setup 后保留原生 NumPy 选择。每组内两个种子和初态均须互异。
- **BLOCKED** 表示校验失败。保留 `robotwin-dev200-v1/incidents/` 和既有锁，先报告冲突。禁止换用另一个清单、重筛或修改锁定文件。

首次观察到 R13 的完整发布文件时，`source_lock.json` 绑定其绝对路径和文件 SHA256。交接文件中的 `source_manifest` 和 `source_ready` 引用这两个源文件，`protocol_signature` 引用 R13 协议签名。导入器将每个已验签的原生场景按三位组号与三位序号存入只写一次的 `scenes/`，`index.json` 绑定各场景的规范化摘要。所有文件通过后才发布 READY。策略端复查原件及本地快照。调度器另用 [dev200.py](../src/dev200.py) 锁定版本。

## 仿真与计分边界

调用方持有 GPU 和单服务租约。[simulator.py](simulator.py) 的 `prepare(runtime,device)` 仅在 A 的新临时目录复制运行脚本和设置缓存，使用 R13A 的只读环境、设备映射与资产。真实仿真由 [episodes19.py](../src/episodes19.py) 通过原生 socket 通道启动，`start` 为 0 或 1，独占结束序号至多 2。

原生 `play_once` 会写入后续成功判定所需的任务属性。例如 put_object_cabinet 的 arm_tag 和 origin_z、open_laptop 和 place_object_scale 的 arm_tag。复放仅按清单中的候选序列重建任务状态。若接受、拒绝、文本、随机流、初态或首帧有任何差异，就在首个规划前终止。恢复第 2 个场景时重放第 1 个初态，不再对其发出动作。策略端再次调用 `check_scene('003-001',scene)`。仅核对同一初态，允许不同策略动作导致后续画面分叉。

A 在真实仿真首帧做同卡重复、随机场景与恢复核验。每次规划使用官方 E，B1、H=32、E=24、N=2、d=0.5，动作噪声按 CPU seed 42 重置。先在全部 100 组推进首个场景，再推进每组第二个场景。每组优先配对 E-P42 和 E-BS2-42，随后补齐 E-F60 和 E-U36。旧版 F、历史工程自检和 CPU 测试均不计分。

## 既有证据

[旧版发布记录](robotwin-r13-recovery-fb83105f33ca67e6-v1/pending.json)仅供追溯。旧全量导入已停用。R13B 因[历史指令漂移](../../R13B/robotwin/review/instruction_drift.md)引入的独立描述随机流仍由原生加载器执行。原始资产复核见 [initial.log](verify/initial.log) 和[运行时回执](robotwin-r13-recovery-fb83105f33ca67e6-v1/verified_runtime.json)，覆盖 20,591 个展开文件、官方 E、统计量、VAE、UMT5 与 tokenizer。如需复验，在本目录运行 `./verify_runtime.sh`。

[CPU 工程证据](cpu/README.md)使用独立的历史读入函数 [cpu/read_twin.py](cpu/read_twin.py)。Dev200 首帧和闭环仿真均不读取历史工程帧。
