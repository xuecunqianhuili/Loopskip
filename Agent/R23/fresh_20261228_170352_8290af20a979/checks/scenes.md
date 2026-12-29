# RoboTwin 新建场景与封存核验

本页只统计场景构建与校验。策略实际终局数另见总回执。运行身份为 `R23_20261228_170352_8290af20a979`，各原件路径相对于本轮 WORK。

| 场景清单 | 候选流基址 | 接受 | 原生拒绝 | 同键重试 |
|---|---:|---:|---:|---:|
| `scenes/training/manifest.json` | 33000000 | 1 | 0 | 0 |
| `scenes/training_bimanual/manifest.json` | 33000000 | 4 | 0 | 0 |
| `scenes/calibration/manifest.json` | 43000000 | 20 | 6 | 0 |
| `scenes/dev/manifest.json` | 53000000 | 200 | 141 | 4 |

训练的两份清单覆盖不同任务。工程使用独立的 23000000 与 23010000 起点。正式测试候选起点为 4300000。场景顺序见 `plans/protocol.json` 的 `streams`。第 i 个任务、第 j 个设置的首个候选为 `base + (2*i+j)*10000`，均从 0 编号。clean 在先，randomized 在后。每格仅在原生接受或明确拒绝后顺延一次。异常中止只重试当前键。

Dev200 清单 SHA-256 为 `e68c7c91e0402cc54ba7fa60f29631b79a6489ded6c19c55990065a44fa03108`。四个分片按格号模 4 分配，各接受 50 个初态。核验 100 格各两个，初态与正式策略推断分离。逐行可沿 `record_dir` 定位原始三视图及 14 维状态、相机参数、环境构型、指令、种子、任务步数上限以及专家检查事件。CPU FP32 噪声原件在 `scenes/dev/noise.fp32`。逐候选按尝试编号写入 `scenes/dev/attempts.jsonl`，每次包含预约、凭证及相应原始文件摘要。

## 原生筛选异常与重试

所用的官方规则见 `deps/RoboTwin/script/eval_policy.py` 第 270 至 323 行。Dev 共 341 个不同候选，345 次尝试。拒绝包括原生规划失败 57、专家建场不稳 38、原生成功条件未满足 28、无可行抓取姿态 12、规划失败后任务索引空动作 4、二次建场不稳 2。首次异常在原始记录中标为 infrastructure。以下四个场景按相同键实际重试，全部在策略评估开始前按原生条件拒绝。

| 场景 | 原始异常 | 重试结果 |
|---|---|---|
| click_alarmclock clean 53080001 | 取不到预抓取姿态，切片触发 TypeError | 复现，记录拒绝 |
| lift_pot randomized 53210000 | 预抓与抓取姿态为空，Action 断言 | 返回原生 plan_success=False |
| open_laptop randomized 53310002 | 预抓与抓取姿态为空，Action 断言 | 复现，记录拒绝 |
| put_bottles_dustbin randomized 53770000 | 计划失败后索引空动作触发 IndexError | 复现，记录拒绝 |

按发现顺序添加的筛选入口为 `src/scenes_expert.py`、`src/scenes_expert2.py` 和 `src/scenes_expert3.py`。这些入口不修改上游任务或已签名的 `sim.py` 与 `scenes.py`。它们核对 traceback、局部状态和 GPU 余量，只对经确认的专家失败记录原因。其他异常仍保留原键。原始命令、脚本摘要、进程、卡号和日志路径在 `logs/stages.jsonl`，筛选重试命令都带 `--resume` 和 `--replay-key`。同一候选两次专家失败的具体形式可能不同，因此每次记录均保留。

## 独立复核

`checks/audit_dev_screening.json` 核验 Dev 任务、设置、候选顺序、四个同键重试、代码与运行签名、拒绝分类及逐次尝试凭证。摘要为 `0ac5e46331c33aa57db1608a53de3509368dbfb78c6574e1db9a5b2d9017afb2`。

`checks/audit_scene_all.json` 核验四份清单的 225 个种子及键互不重叠，头相机输入摘要有 225 种，机器人两臂起始关节命令均恢复到同一 home 状态。跨任务且同进程的重置共 104 次。各局重算专家信息对应的 unseen 指令集合，核对实际指令归属、三路 RGB、初态、任务步数上限、原生配置、相机和噪声摘要。报告摘要为 `e3d0fb94c74dc6f0c8267a2c4ef0885323a32912bf7df520a6c55aa032e20efd`。

下列 CPU 命令在本轮 WORK 下运行，复核输出使用独立文件名，保持封存原件不变。

```bash
cd /home/jmguo/code/LooSkip/Agent/R23/fresh_20261228_170352_8290af20a979
source bin/active
test "$RUN_ID" = R23_20261228_170352_8290af20a979 || exit 1
sha256sum -c scenes/{training,training_bimanual,calibration,dev}/manifest.sha256
audit_id=$(date +%s%N)
bash bin/submit "$WORK" "$RUN_ID" --tag "recheck_screening_$audit_id" --gpu cpu --role fetch -- python src/audit_dev_screening.py --work "$WORK" --run-id "$RUN_ID" --output "$WORK/checks/recheck_screening_$audit_id.json"
bash bin/submit "$WORK" "$RUN_ID" --tag "recheck_reset_$audit_id" --gpu cpu --role fetch -- python src/audit_scene_reset.py --work "$WORK" --run-id "$RUN_ID" --manifest "$WORK"/scenes/{training,training_bimanual,calibration,dev}/manifest.json --output "$WORK/checks/recheck_reset_$audit_id.json"
```
