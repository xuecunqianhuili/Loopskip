# RoboTwin 指令复播诊断

本目录只读取旧 F 运行的签名场景和日志，在 CPU 使用原版指令生成函数。执行以下命令可重测四种哈希种子。脚本拒绝覆盖不一致的记录。

```bash
cd /home/jmguo/code/LooSkip/Agent/R13B/robotwin/review/text_diag
./replay.sh
```

## 首个分歧

旧运行 `e5c380b8b4af97990b77e6ac2dc936ec3baec8a6a43c405308700bd512387422` 在 `adjust_bottle clean` 重放时，前四条接受记录的种子、初态和指令均与首次执行相同。第 5 条的种子为 4300007，初态为 `af25fb5f278cea61e52318d89d0012270a8f0bf11331f1e354813a07281f9686`。原始指令为 “Pick up the bottle with red screw cap using the correct arm”，复播变成 “Use the right arm to grab the bottle with red screw cap head-up.”。可在本域 `logs/eval/<旧运行>/gpu3-full-0-None-1798283975186479826.log` 第 22 行和 `gpu3-full-0-None-1798287319453087284.log` 第 14 行核对。重放前缀由 `R13A/src/twin_sim.py:114–117,163–170` 在请求策略前拦截，不能从这次重放推断像素或动作是否变化。

## 实验和限制

- 使用 0、1、42、17791 四个 PYTHONHASHSEED 启动独立解释器。每份 `hashseed-*.json` 的 SHA256 均为 `97bb377d7976d03099dd254065aba0ec0907007bb90d3715f0e52b69ef955c33`。源目录切换和这项任务的参数字典键序倒置也均逐字节一致。
- CPU 根据签名场景顺序复现 clean 场景可见的 NumPy 抽样，包含桌面高度、两台固定相机、手臂、物体型号和位置旋转。调用未经改写的官方生成器，按 100 条 unseen 的协议选取。未启动模拟器或 GPU，未复现物理过程、规划器内部状态或完整原始 Python 全局随机流。
- 在仅含描述生成的参考流中，两句历史指令都能在第 5 局的原生 unseen 候选中找到。加入两次实际 `curobo/graph/prm.py:204,386` 中的 `random.choice(no_path_idx)` 表达式，令 `no_path_idx=[0]`，即可在前 4 局完全相同、NumPy 状态与第 5 局选择下标 92 不变时改变第 5 条指令。对照组仅将生成模块中的 random 绑定到每任务独立的 `random.Random(42)`，则有无这两次外部消费都与参考流完全一致。
- 该实验验证共享随机流的干扰机制。旧日志没有候选顺序或两个随机状态的快照，无法确定旧运行的实际选择下标和具体哪一次调用引入分歧。实验中的两条对照文本不等于旧运行的两条文本。

## 源码与修复范围

- 实际 RoboTwin 检出 `bf44be51cf5717a5595ce59447f2cf5263d2aa95`。相比 HEAD 仅修改 `envs/_base_task.py` 与 `script/eval_policy.py`，差异和 LoopedWAM 的 `experiments/robotwin/robotwin_eval.patch` SHA256 均为 `4282b1bba6bbf0256e149a6f3394e5d40106f90c3bf530b886b7435aa7ebdadd`。共享模拟器 `c3ddfa8b97d5519efa828b075999bd0006778e5e` 的 9 个相关文件也相同，包括指令生成器、任务模板和两套瓶子描述，逐项摘要见 JSON。
- `script/eval_policy.py:327–329` 使用原生生成器并通过 NumPy 选择 unseen。`envs/_base_task.py:82–84` 按场景重置 NumPy 与 Torch，Python 重新设种的语句已注释。`R13A/src/twin_sim.py:91–99` 在任务开始设置一次 Python 种子 42。描述生成器 `description/utils/generate_episode_instructions.py:25,73,114,184–238` 的洗牌与名称替换使用 Python 全局 random，其中模板筛选只做集合谓词测试。
- `envs/robot/robot.py:261–276` 在左右 cuRobo yml 路径相同时使用同一进程，随后双臂才分别替换路径。`envs/robot/planner.py:135–143` 调用运动规划。cuRobo `d64c4b005459db10c5dd867d8b30a87d5bda9bdb` 的 PRM 分支按实际搜索情况消费 Python random，不能从相同场景种子推导该模块全局状态。
- 新签名应独立绑定描述模块的 Python random，按任务和条件初始化一次，保持原生候选生成、过滤、拒绝条件以及 NumPy 选择不变。建议保留每次抽取的 Python 与 NumPy 状态摘要、候选列表摘要、原生参数和最终指令。连续与中断复跑至少跨过上述第 5 局，分别验证专家筛选、指令和实际观测。旧签名和旧结果仍需独立保留。
