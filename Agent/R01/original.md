# 原版只读核查

2026-12-15，UTC。首两次现场快照 `raw/original_2026-12-15T102029+0000.json` 和 `raw/original_2026-12-15T102131+0000.json` 相隔 62 秒。首两次训练指标、任务 JSON、原生 SQLite 提交、训练与评测日志均未变化。第三次 `raw/original_2026-12-15T102233+0000.json` 已见训练推进。运行 `python Agent/R01/original.py --capture` 可另存快照，增加 `--pairs 新文件名.csv` 可重新导出。脚本核对每局动作哈希、步数连续性、终止标记、种子和稳定后状态哈希，拒绝已有 CSV、未合并日志或冲突提交。

| UTC | 8/8 更新 | 32/10 更新 | 8/8 当前轮提交 / 任务 JSON | 8/8 切换前提交 / 任务 JSON | 32/10 学生提交 / 任务 JSON |
|---|---:|---:|---:|---:|---:|
| 10:20:29 | 21700 | 1000 | 0 / 0 | 17 / 0 | 0 / 0 |
| 10:21:31 | 21700 | 1000 | 0 / 0 | 17 / 0 | 0 / 0 |
| 10:22:33 | 21700 | 1002 | 0 / 0 | 17 / 0 | 0 / 0 |

以下各格依次为成功、确认失败、框架错误局、未获有效提交数，缺项仍然阻止验收。失败预算按配置独立计 30。G4 在 8/8 原计划中未列入，32/10 的 G4 属扩展方案。G1 与 Joint fast 两种时域也均无提交。

| 三次核查一致 | Spatial | Object | Goal | Long | 剩余失败预算 |
|---|---|---|---|---|---:|
| 8/8 Joint balanced，切换前 | 16/1/0/483 | 0/0/0/500 | 0/0/0/500 | 0/0/0/500 | 29 |
| 8/8 Joint balanced，切换后 | 0/0/0/500 | 0/0/0/500 | 0/0/0/500 | 0/0/0/500 | 30 |
| 8/8 G6 | 0/0/0/500 | 0/0/0/500 | 0/0/0/500 | 0/0/0/500 | 30 |
| 8/8 G4 | 未排 | 未排 | 未排 | 未排 | — |
| 32/10 Joint balanced | 0/0/0/500 | 0/0/0/500 | 0/0/0/500 | 0/0/0/500 | 30 |
| 32/10 G6 | 0/0/0/500 | 0/0/0/500 | 0/0/0/500 | 0/0/0/500 | 30 |
| 32/10 G4 | 0/0/0/500 | 0/0/0/500 | 0/0/0/500 | 0/0/0/500 | 30 |

## 调度和证据

- 8/8 第 10 轮已完成，`outputs/wam_libero/h8_e8_stage1_skip7/final.pt` 及 Stage 2 路由器可读。09:20:43 首次开始配对，09:55 左右切换，09:56:19 原计划重新启动。计划 `outputs/wam_runs/plans/eval.yI402Ou9.jsonl` 在设备 4、5 上顺次执行 Joint balanced、G6、G1、Joint fast。切换前两个 eval_id 为 `0f6a6e6543494f848412289e7f340a1e`、`1f3fa071af2f440ca49c3613fadb12ed`，分别 9、8 局。04 备份和源数据库是同一批记录。切换后仅有 Spatial t0–7 的 8 个空数据库。两批均无完整任务 JSON，旧批无完整运行参数快照，不能跨批凑分。保留旧失败作为诊断证据。
- 两次 worker 退出记录均为设备 4、5 各 -15，一次发生于切换，一次发生于外部暂停。`experiments/2026-12-15/05-ten-hour/runs/pause.log` 显示 10:12:26 发出暂停信号，10:13:11 确认退出。rollout 返回 1，full 返回 143。旧的 `outputs/wam_runs/status.json` 10:12:06 仍标 active，已滞后。无原评测进程。零个 status=error 只反映局级记录。
- 32/10 第 1000/21700 次更新落盘于 09:44:27，09:45:28 切换启动图优化，日志确认从 1000 恢复，身份 `b1e2b44825b941028bacb659a07b904e`。首两次采样 `metrics.jsonl` SHA-256 均为 `4c424a557f6023c895fdb13be1dc40cdd4b363c5639f84319accece92bd56824`。torchrun PID 748091，rank 1486256–59，CUDA 0–3。首采四个 D，再采二 D 二 R，见 `os_acquire_rwlock_read` 和 `rwsem_down_write_slowpath`。第三次采样发现 10:21:47 已到 1002，1001 耗时 994.129 秒、1002 耗时 2.252 秒，图回放累计 36 次，latest.pt 落盘仍在 1000。已自行推进，仍无法据此推定稳态耗时或完成时间。已有控制器 PID 3754344 绑定原训练，05 按 4340 步、Joint 40×5 计划跟踪，预算至 18:18:47，独立于正式 2000 局。05 可能主动停止所绑定的训练。R01 未改调度、未发信号。
- 04 的 17 步模拟试验共 12 个请求，全部批 1，无有效完成局。原队列参数为图模式、4 环境/卡、批上限 4、等待 15 ms，图模式固定/路由策略逐样本推理。局部耗时不能换算 R01 并行倍率。

## 可配对失败

数据库位于 `outputs/wam_runs/harness/h8_e8_joint2d_dual_balanced_n2/libero_spatial/task0{0,1}/`。切换前 17 局共 1842 步，`paired_failures.csv` 保留全部配对。没有同初态的学生 G4/G6，无法判断 Joint 相对二者的新增失败或挽回。与异时域、异权重的官方 E-Ka4 32/10 比较，同状态哈希 17/17，双方成功 16、仅 Joint 失败 1、挽回 0、共败 0。

Spatial t0 初态 2，哈希 `c2389ee40a44a3e3c01e97f600f4cc58a344193d34ab8937c59ffc78174a51b1`。移黑碗到盘子任务，Joint 400 步超时，官方 E-Ka4 72 步成功。Joint 首次闭爪命令在零基步 34，同任务 8 个成功局为 33–38。步 40 后末端 z 为 0.94435，成功局范围 0.91346–0.93530。步 56 后两夹指关节差 0.00332，成功局范围 0.00459–0.01425。全局夹爪换向 17 次，成功局各 1 次，失败局观察期更长。缺物体位姿与选挡记录，无法归因。单个异常局仅供开发排查。

另按哈希核对官方 E-Ka1 与 E-Ka4 的 500 个 Long 初态。两者共成 408，共败 20，Ka4 新败 32、挽回 40。Ka4 的 52 个 Long 失败中，任务 4、6、8 各占 12、14、13。仅用于确定排查优先级，学生 Long 分布未知。

## 原作业所有者的恢复入口

仅在外部暂停解除、05 控制器和对应训练或评测旧进程全部退出、已核对断点和设备重新分配后由原作业所有者运行。以下为两个独立入口，本轮均未执行。8/8 的原适配器按任务 JSON 跳过已完成任务，未完成任务会从头开始，所以涉及历史 17 局的旧记录仍须分开，不得按结果选局。32/10 入口发现 latest.pt 时自动添加 --resume。设备号沿用原配置，仅适用于相同分配。

```bash
cd /home/jmguo/code/LooSkip
python Agent/R01/original.py
# 原 8/8 现有计划，仅供原值守者恢复
( source ~/miniconda3/etc/profile.d/conda.sh && conda activate easywam &&
  source scripts/wam_libero/harness_env.sh &&
  source experiments/2026-12-15/04-throughput/runs/eval_env.sh &&
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m loopskip.wam.eval_libero --plan outputs/wam_runs/plans/eval.yI402Ou9.jsonl )
# 原 32/10 恢复，须先排除 05 控制器仍掌管训练
( source ~/miniconda3/etc/profile.d/conda.sh && conda activate loopskip &&
  source scripts/wam_libero/accelerated_env.sh &&
  CUDA_VISIBLE_DEVICES=0,1,2,3 GPUS=4 WAM_REQUIRE_EXCLUSIVE=1 bash scripts/wam_libero/06_horizon_study.sh train 32 )
```
