# GR1 初始化物体姿态核查

原生 reset 包含约 0.5 秒的物理稳定过程。物体可以在此期间倾斜，重置结束时仍可有残余速度。**倾斜本身不构成无效场景。** 本地未发现统一的初态倾角、速度、倒伏剔除或重采规则。下列检查均保留原始初态，不加控制步，不改变得分。

## 已有初态能证明什么

- `../protocol.json` 中的 `reset_manifest`、`initial_states`、`layout` 固定 24 任务各 50 局。复核 1,200 个非图像初态摘要与登记键，完全匹配。1,200 个 `initial_id` 全部唯一，`rng_sha256` 只有 1,119 个唯一值，不能只用随机数摘要判定物理初态相同。
- `Agent/R13A/src/gr1_sim.py:123–163,227–230` 每个任务以 seed 0 建环境，按序 `reset(seed=0)`，独立的 robosuite Generator 连续推进。前缀恢复只做原生 reset，跳过控制，并检查控制期间该 Generator 不变。初态哈希输入按顺序为 time、qpos、qvel 和 ctrl 的原生连续字节。`robosuite/robosuite/utils/binding_utils.py:244–245,1150–1166` 的状态对象只含前三项，不包含场景 XML、控制器状态或求解器全部内部量。哈希无法还原物体四元数和速度。
- 已对 `v2/latency/robocasa_gr1/inputs` 中 24×5 个存档逐一核对文件 SHA-256、初态签名、任务及每个数组的类型、形状和原始数据哈希，全部一致。R13B 修复版已覆盖其中 54 个场景，逐字段匹配。存档只有左右臂、左右手、腰、指令和相机，未存物体传感器。见 `reset_evidence.json`。在 256 像素图上看到瓶身与盖子分开，仅够定位复核对象。

## 稳定化与判定依据

下文依赖目录为 `Agent/R13A/vendor/gr1`，任务代码在 `robocasa-gr1-tabletop-tasks/robocasa/environments/tabletop`。

1. `tabletop.py:517–538,831,1002–1028` 使用场景 RNG 采样和几何约束，默认物体 z 偏移 0.01 米。原生几何采样失败时的重试发生在物理稳定之前。`../../utils/placement_samplers.py:406–421,503–513` 结合底部偏移、资产初始姿态和参考旋转，保存 xyz 与 wxyz。默认绕 z 旋转。该流程没有依据最终姿态或得分重抽。
2. `tabletop.py:1034–1084` 以预采样姿态设置自由关节，GR1 重置 composite controller，设 `policy_step=False`，以内部空控制走 `10 × int(control_timestep / model_timestep)` 次 step1、控制更新和 step2。由 `tabletop.py:278–281`、`robosuite/robosuite/environments/base.py:190–203` 与 `robosuite/robosuite/macros.py:11`，默认 20 Hz、物理步长 0.002 秒，即 250 个物理子步。这部分在 720 个正式动作之前。
3. 稳定段后还有肘角设定。三类关门任务再设置门的初态，见 `tabletop_cabinet_pnp.py:81–90`、`tabletop_drawer_pnp.py:181–190`、`tabletop_microwave_pnp.py:157–165`。其余 18 个任务在 `tabletop_24dc.py:667–696` 设置随机机器人关节。最终 `robosuite/robosuite/environments/base.py:270–299` 更新派生状态。应在完整 reset 返回后、外部控制开始前读取。
4. `tabletop.py:1372–1382,1414–1429,1453–1461` 对应每个物体根刚体。物体姿态传感器默认 inactive。`pose19.snapshot(raw, cell, trial)` 仅读取现有数组，记录采样与重置后 xyz、wxyz、物体局部 +Z 对世界 +Z 的角度、轴向变化、自由关节速度及状态摘要。速度和角速度按对应三维向量的模计算，单位 m/s 与 rad/s。四元数整体换号不影响姿态。
5. `../../utils/object_utils.py:550–557` 的 `check_obj_upright` 判据为物体旋转矩阵的 `R[2,2] > 0.8`。`tabletop_24dc.py:626–665,707–720,968–976` 将此用于 18 项搬运任务的**目标容器**成功条件。该门槛不推广到物体初态、瓶子、奶盒、干扰物或自然横置的食物。关门任务分别依据放置与门状态，见三个任务对应的 `_check_success`。诊断角度以双精度公式描述几何，原生任务判定仍使用自身函数。

## 已封存的首批无模型复验

截至北京时间 2026-12-27 15:31:54，三组已封存无计分样例各取预设的前 3 个初态。均验证摘要、场景 seed、RNG、原始相机与处理后全部帧、模拟时间 0.5 秒。表中数据只描述目标物体 obj。三个初态均按 0、1、2 排序。

|任务|采样倾角|完整 reset 后倾角，度|自由关节线速度，毫米/秒|
|---|---|---|---|
|000 水瓶入柜|0 / 0 / 0|22.855 / 0.957 / 0.369|1.191 / 0.541 / 0.418|
|003 牛奶盒入微波炉|0 / 0 / 0|9.732 / 6.129 / 9.133|23.216 / 15.217 / 1.289|
|005 酒瓶入柜|0 / 0 / 0|3.948 / 0.002 / 0.679|11.961 / 0.056 / 0.002|

`000-000` 的水瓶已倾斜约 22.9°，从该时点不能断言侧躺或之后会继续倒伏。首批 9 局不能代表全部 1,200 个初态。原始签名见 `reset_probes/{000,003,005}.json`。后续封存样例可用下列第二条命令复核，输出含已验证覆盖和未到清单。

```bash
python -B audit_reset19.py | cmp - reset_evidence.json
python -B audit_reset19.py --probes
```

两条命令只读本地材料。没有策略、模拟器、GPU、网络或写盘操作。要减少前缀成本，优先在单任务同一路径连续完成多局，保留每局原子提交和原生重置。仅恢复 qpos、qvel 或按试次重设 seed 均缺少完整复现依据。
