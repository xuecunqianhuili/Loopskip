# GR1 控制步、成功判定和规划次数审计

**当前协议不允许成功即早停。** 正式 v2 前 555 局中，成功局与失败局的控制步数范围均为 720 至 720，规划次数范围均为 60 至 60。每局只跑一个环境，每次规划 32 步、实发连续 12 步。没有已结束环境占位、回填、局间空规划或同一局重复观测推理的记录。

## 验签窗口

按 v2 正式行的 `(finished_s, route, id)` 排序，前 555 局截至北京时间 2026-12-27 14:43:47。为覆盖已启用 T5 权重常驻的分片，另锁定同日 15:16:01 前的 584 局。后一窗口包含前一窗口。R13 历史另计。未用完成时间推定首次成功发生时刻。

|范围|局数|控制命令|规划|真实图回放|提前终止|执行不足 12 步的规划|
|---|---:|---:|---:|---:|---:|---:|
|v2 前 555 局中 E-P42|278|200,160|16,680|16,680|0|0|
|v2 前 555 局中 E-BS2-42|277|199,440|16,620|16,620|0|0|
|v2 前 555 局合计|555|399,600|33,300|33,300|0|0|
|v2 扩展窗口|584|420,480|35,040|35,040|0|0|
|R13B 修复版 E-F60|264|190,080|15,840|15,840|0|0|

历史和扩展窗口有 848 个不同的路径与场景组合，涉及 437 个场景。相同场景跨路径的配对键及场景摘要一致。历史从 `Agent/R19A/gr1_render/partial-F60.jsonl` 回到 R13B 的 264 个原文件，逐个复验原文件 SHA-256 和 data 签名。v2 只读 `Agent/R19A/v2/results/robocasa_gr1/<路径>/rows/*.json`，核对签名、硬件门禁、路径、批次、每步组动作形状和执行条数。每局均有 `steps == len(commands) == sum(plan.executed)` 以及 `queries == len(plans) == graph_replays`。原始输入哈希的局内重复数为 0，v2 预处理图像与状态哈希组合的局内重复数也为 0。各路径在相同场景的首帧相同是配对要求。这里不报告未完成配置的成功率。

## 实际控制逻辑

下列路径以 LooSkip 仓库为根。官方入口目录为 `third_git/LoopedWAM/experiments/robocasa_gr1`，GR1 依赖根目录为 `Agent/R13A/vendor/gr1`。

1. 官方 `eval_robocasa_gr1.py:13–14` 定义任一步成功，单环境、每局 720 步，每次执行前 12/32 步。官方 `sim_client.py:23–55,58–83,92–104` 以单环境 SyncVectorEnv 包装 MultiStepWrapper。动作分左右臂各 7 维、左右手各 6 维和腰部 3 维。
2. 依赖根目录的 `robocasa-gr1-tabletop-tasks/robocasa` 下，`environments/tabletop/tabletop.py:1518–1522,1580–1591` 每步按任务自身的 `_check_success()` 给 0 或 1。六个关门任务按物体在目标容器内及门状态判定，`partial_check=True`，闭合门值阈值为 0.005，见同目录 `tabletop_cabinet_pnp.py:117–144`、`tabletop_drawer_pnp.py:134–148`、`tabletop_microwave_pnp.py:106–120`。18 个 PosttrainPnPNovel…SplitA 任务检查夹爪远离容器及目标、目标放入指定容器且脱离台面、容器竖直及干扰物限制，见 `tabletop_24dc.py:626–665,707–720,967–976`。
3. `utils/gym_utils/gymnasium_basic.py:55–74,242–253` 固定 `ignore_done=True`、`truncated=False`、`info["success"]=reward>0`。`gymnasium_groot.py:125–137,163–168` 原样传递终止字段。依赖目录的 `robosuite/robosuite/environments/base.py:485–501` 仅在达到底层时限且未忽略时置 done，成功不会触发 done。
4. 在依赖目录 `starVLA/examples/simBenchmarks/Robocasa_tabletop/eval_files` 下，`wrappers/multistep_wrapper.py:201–233` 每次最多执行 12 步，见到 done 停止继续发步。达到 720 时在包装层明确写入 `done=True`，虽有 truncation 注释，代码没有在此将 truncated 改为 True。R13A 桥接将满 720 步统一写作 `horizon`，单凭该字符串不能区分最终两个布尔量。
5. **上游循环与文档的差异。** `simulation_env.py:61–62,140–159` 默认两种观测索引均为 `[0]`，只累计 `env_infos["success"][env_idx][0]`。由 `wrappers/multistep_wrapper.py:52–62,156–165,221–233` 可知，返回的 success 历史只留最后一个控制步，块内完整 rewards 另存。短暂成功若在块尾前消失，原循环可能漏计。R13A 已在 `Agent/R13A/RETURN.md:41` 说明按官方文档修正。冻结的 `Agent/R19A/v2/robocasa_gr1/protocol.json:344` 明确为任一原生控制步正奖励，并保留原生终止和截断。
6. `Agent/R19A/gr1_render/v1/simulator.py:60–83` 连接 `Agent/R13B/robocasa_gr1/official_e_fp32/eval/sim_entry.py:66–75,125–135` 和 `Agent/R13A/src/bridge.py:59–87`。实际的 `Agent/R13A/src/gr1_sim.py:164–197,216–230` 在 29 维控制命令逐字节检查后调用原生 step，对 `reward > 0` 逐步做逻辑或，在块末复查正奖励，并且只遇 terminated 或 truncated 才退出。命令、步数、场景 RNG 一致性等异常会报错，不能充作成功早停。

正奖励使本局成功标记保持为真，但后续控制仍属有效轨迹。原行只保留最终成功布尔值、命令摘要、规划摘要与终止分类，缺少逐步奖励或首次成功步号。无法从这些行恢复首个正奖励的位置、块尾漏判数或假设早停可省的开销。直接改为首次成功退出会改变本轮时限、规划数和轨迹口径。

## 已结束环境及重复计算

- 依赖环境为 Gymnasium 1.2.2。`Agent/R13A/env/gr1/lib/python3.10/site-packages/gymnasium/vector/sync_vector_env.py:69,220–228,251–265,302` 的 NEXT_STEP 在上次已结束时会把下一次 step 用于 reset。上游循环直接继续取动作时可能产生空请求。实际 `gr1_sim.py:86–129` 对每局显式 reset，先清除该标志。重建已提交前缀只 reset，不规划。
- `Agent/R19A/v2/src/episodes19.py:145–159,176–240` 收到 commit 后核验并封存、回 ack，随后直接读下个事件。只有 plan 分支调用 predict。`Agent/R13B/shared/accel/harness/native_harness.py:121–132,151–178` 每次仅分派 1 条。历史 `official_e_fp32/eval/service.py:258–263`、`metrics.py:98–100` 和 `fastpath.py:128–154` 记录一次请求一次回放。历史 lane 0 有 241 局、lane 1 有 23 局，两者均为批次 1、逻辑槽 0。
- v2 的 `src/service19.py:43–84,106–118` 在首次建立图时先填充占位张量，随后才拷入真实请求并回放一次。底层 `Agent/R13B/shared/accel/vendor/ultrafast/RUA/Lento-1.0/runtime/RUAInfer/ruainfer/models/ultrafast/graphs.py:168–205,230–235` 的一次预热和图捕获有启动成本。它们没有生成第二组真实动作。门禁与独立计时不在闭环请求数内。`src/paths19.py:93–102,122–133` 在门禁中核对一次 30 层视觉预填充和两步去噪。
- v2 的 `src/request19.py:7–33` 每次实算一次文本，随即清缓存。扩展窗口 35,040 条规划均为 `t5_calls=1`，来源摘要一致。`src/resident19.py:6–22` 只常驻权重。历史 264 局没有逐请求 T5 计数字段，本审计不把 v2 的 T5 结论外推到历史。

## 闭环瓶颈

以下均为已提交局的均值，单位为秒。样本来自不同时间、场景及设备，不能当作四路交错独占 B1 延迟或加速比。setup 在 episode 之外，planning 和 wait 在 episode 内，另有命令核验和消息等开销。`simulation_wait_s` 只统计等待仿真消息的时间，包含通信。

|窗口|规划/局|等仿真/局|episode|setup|分组首局 setup|组内后续 setup|
|---|---:|---:|---:|---:|---:|---:|
|前 555 局，逐层放置|120.315|42.992|163.507|18.841|55.828|9.385|
|物理卡 6 首 15 局，权重常驻|16.208|41.748|58.580|39.394|157.200|9.942|

以路径、任务编号、生产进程 PID 与 GPU UUID 分组，前 555 局有 113 组，按各组最早提交的试次序号推算需额外重置 402 次。常驻窗口三组均从序号 10 开始，共推算 30 次前缀重置。估计没有覆盖从未提交的失败尝试。常驻窗口的等待与启动成本占比较大。卡权及归还时间允许时，延长同一任务连续评测的分片可减少重建次数，并应保持逐局提交、原生控制、终止条件和场景顺序。

## 复验

在本目录运行以下命令。第一条比对固定窗口的完整 JSON，第二条只向标准输出报告运行时已提交的更大窗口。脚本只需 Python 标准库，未导入模型、仿真或 GPU 库。签名清单、源码路径及摘要见 `control_audit19.json`。每个窗口的 `signed_files_digest` 是依次排列的 `[route, id, 文件 SHA-256]` 三元组集合的紧凑 JSON 摘要，历史依照封存行序，v2 依照上述时间顺序。

```bash
python -B control_audit19.py | cmp - control_audit19.json
python -B control_audit19.py --live
```
