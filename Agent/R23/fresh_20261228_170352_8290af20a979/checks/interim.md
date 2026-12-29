# R23 阶段回执

截至北京时间 2026-12-29T00:09:56+08:00，原生工程局 2，harness 工程局 6。其中 clean 和 randomized 各有一对直连与服务对照，另有同清单的 4 个吞吐复测终局。工程局未进入训练或开发确认。

首个框架终局为 **click_bell / clean**，种子 23000000，指令 “Direct the right arm to click the blue bell with glossy finish's top.”。实际规划 3 次，执行 55 步，第 55 步以 eval_success 终止，成功位 1，含建场墙钟 167.037 秒。
评测 ID 为 `R23_20261228_170352_8290af20a979_F60_clean_8d15d7485e`，shard 0/1，服务 PID 2024374，推理卡 `GPU-08343449-ad0e-c012-a8cf-a65b90dd87c2`，渲染卡 `GPU-4243f777-04f1-84b7-4e1f-903ce73e9f4a`。
逐步原件在 `/home/jmguo/code/LooSkip/Agent/R23/fresh_20261228_170352_8290af20a979/records/R23_20261228_170352_8290af20a979_F60_clean_8d15d7485e/episodes/cf224898-e20b-497e-aebd-91379529f9f8/controls.jsonl`，环境轨迹在 `/home/jmguo/code/LooSkip/Agent/R23/fresh_20261228_170352_8290af20a979/records/R23_20261228_170352_8290af20a979_F60_clean_8d15d7485e/episodes/cf224898-e20b-497e-aebd-91379529f9f8/sim_steps.jsonl`。同目录含 result.json、requests.jsonl、plans 下每次原始观测、动作包及输入张量。

| 设置 | 场景种子 | 入口 | 规划 / 控制 | 原生终止 | 墙钟秒 | 跨端核对 |
|---|---:|---|---:|---|---:|---|
| clean | 23000000 | native | 3 / 55 | eval_success | 166.613 | 逐字段相同 |
| clean | 23000000 | harness | 3 / 55 | eval_success | 167.037 | 逐字段相同 |
| randomized | 23010000 | native | 3 / 55 | eval_success | 128.023 | 逐字段相同 |
| randomized | 23010000 | harness | 3 / 55 | eval_success | 158.600 | 逐字段相同 |

| 环境 / 副本 / 分片 / batch | 有效局 | 局/小时 | 建场均值秒 | 排队均值毫秒 | 总显存峰值采样 MiB | 异常 |
|---|---|---:|---:|---:|---:|---:|
| 1 / 1 / 1 / 1 | 2 | 35.34 | 74.01 | 0.19 | 10144 | 0 |
| 2 / 1 / 2 / 1 | 2 | 34.74 | 150.23 | 749.47 | 15570 | 0 |

两分片共享服务 PID 2906142，两个环境的原生 take_action 同时执行 60 段共 5.159 秒。经同进程连续重置验证，前一局剩下的 17 条可执行动作未进入下一局。两局含冷启动的吞吐样本未显示提速。双环境首帧同步等待计入墙钟。详见 [闭环与并发核验](checks/harness.md) 和 [重置核验](checks/sim_reset.json)。

## 开发确认

| 策略 | 已完成局数 | 成功率 | 平均调用 | 独立 B1 |
|---|---:|---:|---:|---|
| Fixed42 | 200 / 200 | — | — | B1_PENDING |
| Adaptive | 200 / 200 | — | — | B1_PENDING |

目前共同终局键 200 / 200。完成全部原件核查后再计算配对统计。尚无两种部署策略的成绩或优劣结论。未派发万局正式测试。

## 进度与复现

run_id 为 `R23_20261228_170352_8290af20a979`，工作区为 `/home/jmguo/code/LooSkip/Agent/R23/fresh_20261228_170352_8290af20a979`。
当前阶段为 `paired_audit`。环境进程 0 个，服务 0 个，实际训练更新 1953 次，含一次独立小样本更新。
以同窗同噪声检查全部 61 种路由，F60 对齐且强制 BS2-42 与 S123 相同。[实际槽记录](checks/policy_actual/validation.json) 和 [小样本更新](router/pilot/done.json) 均有签名。
官方原始 HDF5 从固定 HF revision 通过 Range 提取，逐成员核验 ZIP CRC 后保留 SHA-256。共 500 条轨迹和 110207 次过渡，50 任务 × 两设置各 4 条训练、1 条校准，整轨迹隔离。分别为 3862 和 975 窗。[清单](raw/expanded.jsonl) 和 [示范审核](checks/demo_pilot.json) 可重算。

Fixed42 拟合已完成，976 次更新。[权重与签名](router/Fixed42.json)。Gate 接受 59 / 975 窗，校准集平均对数改善 0.001465。同批窗口上的归一化动作 MSE 为 0.002629，高于 P42 的 0.002392。未据此推断闭环表现。

独立训练流中已有 20 个母局或分支终局，不含未跑至终局的前缀诊断。连同工程、校准和开发，累计已确认 448 个原生终局。

重放 [R23_20261228_170352_8290af20a979_replay_pilot01](records/R23_20261228_170352_8290af20a979_replay_pilot01/summary.json) 前缀一致性标志为 True，保留监督 1 条，分支终局有差异的母轨迹数为 0。

重放 [R23_20261228_170352_8290af20a979_replay_bimanual_p0000](records/R23_20261228_170352_8290af20a979_replay_bimanual_p0000/summary.json) 前缀一致性标志为 True，保留监督 1 条，分支终局有差异的母轨迹数为 0。

重放 [R23_20261228_170352_8290af20a979_replay_bimanual_p0001](records/R23_20261228_170352_8290af20a979_replay_bimanual_p0001/summary.json) 前缀一致性标志为 True，保留监督 1 条，分支终局有差异的母轨迹数为 0。

重放 [R23_20261228_170352_8290af20a979_replay_bimanual_p0002](records/R23_20261228_170352_8290af20a979_replay_bimanual_p0002/summary.json) 前缀一致性标志为 True，保留监督 1 条，分支终局有差异的母轨迹数为 0。

重放 [R23_20261228_170352_8290af20a979_replay_bimanual_p0003](records/R23_20261228_170352_8290af20a979_replay_bimanual_p0003/summary.json) 前缀一致性标志为 True，保留监督 1 条，分支终局有差异的母轨迹数为 0。

Adaptive 预算头完成 976 次更新。同窗校准的平均调用 42.0000，训练终局监督混合系数 0.000。独立整局校准完成 20 / 20 局。

干净进程校验通过。整局校准 201 条请求，价格 0.40508131，重算得到投影平均调用 42.0149。[封版记录](router/frozen/verified.json)。

## 标签与场景进度

- labels 已完成 500 / 500 条轨迹，4837 / 4837 个规划窗。
- budget_labels 已完成 500 / 500 条轨迹，4837 / 4837 个规划窗。
- training 已接受 1 / 1 局，拒绝 0 个候选，基础设施异常 0 次。
- training_bimanual 已接受 4 / 4 局，拒绝 0 个候选，基础设施异常 0 次。
- calibration 已接受 20 / 20 局，拒绝 6 个候选，基础设施异常 0 次。
- dev 已接受 200 / 200 局，拒绝 141 个候选，基础设施异常 4 次。

当前耗时环节为 400 个原生终局，校验队列、请求、逐步原件与配对统计。阶段 ETA 为 待收尾和原始录制审计。

上游与摘要见 [协议](plans/protocol.json)、[环境](plans/environment.txt)、[框架提交](plans/harness.json)、[RoboTwin 资产](plans/sim.json) 和 [模型加载](checks/policy_smoke.log)。已从官方仓库和作者原件新建本轮输入，未载入历史实验。采用隔离 Python 3.10 环境及基础 PyTorch 2.11.0+cu128。T5 逐块流入 CUDA，嵌入查表在 CPU，算术仍为 BF16 CUDA。关闭只读取已有图像的视频写出，保留原始三目观测和逐步控制。
首次框架握手因继承代理返回 InvalidMessage，已在本工作区添加本机直连并恢复原键。握手失败在建场之前，不计局。[失败原件](logs/harness_clean_a4371ac157.log) 和 [修复记录](logs/repairs.jsonl)。

复现索引见 [启动与续跑](plans/runbook.md)、[逐阶段命令](logs/stages.jsonl)、[工程启动记录](logs/commands.jsonl)、[进度日志](logs/progress.jsonl)、[训练接口](checks/policy_router.md)、[配对重算](checks/paired.py)。
本轮持续状态见 `/home/jmguo/code/LooSkip/Agent/R23/fresh_20261228_170352_8290af20a979/STATUS.json`。

- native_clean 的终局原件为 `/home/jmguo/code/LooSkip/Agent/R23/fresh_20261228_170352_8290af20a979/records/native/native_clean_302552f079/engineering.click_bell.clean.23000000/result.json`。

- harness_clean 的终局原件为 `/home/jmguo/code/LooSkip/Agent/R23/fresh_20261228_170352_8290af20a979/records/R23_20261228_170352_8290af20a979_F60_clean_8d15d7485e/episodes/cf224898-e20b-497e-aebd-91379529f9f8/result.json`。

- native_randomized 的终局原件为 `/home/jmguo/code/LooSkip/Agent/R23/fresh_20261228_170352_8290af20a979/records/native/native_randomized_e0de594ac1/engineering.click_bell.randomized.23010000/result.json`。

- harness_randomized 的终局原件为 `/home/jmguo/code/LooSkip/Agent/R23/fresh_20261228_170352_8290af20a979/records/R23_20261228_170352_8290af20a979_F60_randomized_a565250ccb/episodes/3b41ca9f-0bee-4ecb-8631-db1a7d803d34/result.json`。

- eng_parallel 的终局原件为 `/home/jmguo/code/LooSkip/Agent/R23/fresh_20261228_170352_8290af20a979/records/R23_20261228_170352_8290af20a979_eng_parallel/episodes/09ec30b7-4dcc-402e-a0f0-c2605146d4ce/result.json`。

- eng_parallel 的终局原件为 `/home/jmguo/code/LooSkip/Agent/R23/fresh_20261228_170352_8290af20a979/records/R23_20261228_170352_8290af20a979_eng_parallel/episodes/c05d534c-70aa-4caf-92c5-27e00f38268e/result.json`。

- eng_single 的终局原件为 `/home/jmguo/code/LooSkip/Agent/R23/fresh_20261228_170352_8290af20a979/records/R23_20261228_170352_8290af20a979_eng_single/episodes/57f2f89b-999b-42a0-a3f2-8239f941f1ef/result.json`。

- eng_single 的终局原件为 `/home/jmguo/code/LooSkip/Agent/R23/fresh_20261228_170352_8290af20a979/records/R23_20261228_170352_8290af20a979_eng_single/episodes/9cd3f0dd-e2a3-41e5-a9f5-831e1bf0b194/result.json`。
