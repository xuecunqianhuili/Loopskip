# RoboCasa-GR1 官方 LoopedWAM-E 重新验收

本目录属于 R13B。使用官方未合并 LoopedWAM-E，权重 SHA256 为 `1269f152bf669beabc6967073be0403a22666653e73611d26fdf5bfdcc0f3932`，配套统计量 SHA256 为 `4c5e6d8b68c947665b0729cb7de3eaf7472f815e83428bc86ede5eeb7474c544`。本轮签名为 `0afad53dc4dddc42c3fa7a5bfcc9517bf465303e676a33d039079e9243d57085`。本轮保留 R13A 的模拟器、官方策略入口以及原有 C 路径和 B1 双加速。只准入 E，未改训练、模型、动作和统计量。

## 复现与修复

[原异常](../review/gr1_scene_003_001.md) 发生在 PnPMilkToMicrowaveClose 的第 2 局。GPU 1 在物理状态不变、没有策略和控制的情况下重绘，出现 65 个原图哈希和 6 个策略输入哈希。两款模型看到的初始图像在两个 RGB 像素上不同。漂移集中在玻璃网格。底层驱动的具体原因未定。

[渲染代码](eval/precision.py) 对每一个新建的 MuJoCo 上下文应用相同设置。仅将 4× 多重采样的中间颜色缓冲从 GL_RGBA8 调整为 GL_RGBA32F。MuJoCo 3.2.6、EGL、图元、纹理、灯光、透明度、遮挡、相机坐标、样点数、原生合成与 uint8 读回、图像裁剪和缩放均沿用原流程。保留原 R13B 方盒三角面提交修复。正式策略每个观测只渲染一次，不修改读回图像，不缓存或选择候选帧。

[GPU 0](../logs/scene_audit/multiview0.log) 与 [GPU 5](../logs/scene_audit/multiview5b.log) 各对 64 个姿态重绘 12 次，两个完整序列哈希均为 `8fe273dd6fffa035189ab1fb3a46a048db2db03d78f85d7d094912002690bc08`，每个姿态的 12 张原图和 12 张策略图分别完全相同。RGBA16 在两卡分别有 17 和 19 个姿态出现原图差异。在故障场景样本中，FP32 中间缓冲与旧渲染原图的最大通道差为 1，最终 256 × 256 RGB 中有 1,934 个通道值变化。此数仅为该样本的实测描述，验收继续要求逐位相等。

**比较边界**　渲染精度是协议签名的一部分。因本次产生新的像素流，旧 E 的 106 局不并入，旧 F 的 1,200 局保留原始报告。新 E 仅报告本轮绝对成绩，严禁与旧 F 计算 W/L 或 McNemar 检验。新签名没有启动 F 全量。第一次新检查在打印诊断信息时发生变量引用错误，留存于 review/b2cedcdb… 与 logs/eval/b2cedcdb…，正式局为 0。已修正并重新签名。

## 门禁与计分

- [原场景清单](plans/native_reset_keys.json) 保存原 24 × 50 局各自的非图像字段摘要，含初态、控制维度、状态、随机数状态、任务指令、试次和场景种子。新目录独立绑定和验签完整初始图像。每个完整场景必须通过原物理记录及当前图像记录两重校验。若有差异则停止。
- 每卡用两个全新模拟器进程重建 `003-001`。每次检查首帧和 96 次静止重绘，逐位核验原图。全部进程和设备必须得到同一条原始场景记录。该检查只作工程验收。正式第 2 局在真实第 1 局之后再次与其逐项比对，不使用检查图像作为输入。
- 两任务各自完成官方 Step-0 对照、原生与加速计时、主卡两次独立冷启动、次卡与主卡重放一致、控制命令和整局逐规划哈希核验。中断与恢复证据为 checks/eval 下的 interrupted.json、resumed.json。次卡可与主卡并行采集检查记录，只有主控制器具备核准与计分权限。
- 沿用 vla-evaluation-harness 的同步服务和分片、UltraFast 的 CUDA Graph。B1，Kv=Ka=4，N=2，H=32，每次执行 12 步。环境 seed 0，动作 seed 42，最多 720 步，任一步成功。逐局保存请求与图执行次数，按完整 1,200 局汇总。每卡最多两路。使用原 GPU 锁和压力退让，按 E 实测峰值加 FP32 缓冲增量与 20% 预留，最低 8,350 MiB，另留 4 GiB。GPU 2 仍受原 R13A 设备问题限制。

## 查看和重接

[当前进度](STATUS.json) 由本机进程每 30 秒写入。主控制状态为 [run/baseline.json](run/baseline.json)。日志为 logs/controller.log、logs/monitor.log、logs/preflight.log 和 logs/eval 下各服务日志。控制器终端断开后继续运行，达到 1,200 局后自动调用原型的独立复核入口。只有同协议、原场景的基础设施中断可以续评。UNSTABLE 禁止直接重启。检查进程不计分。

```bash
cd /home/jmguo/code/LooSkip/Agent/R13B/robocasa_gr1/official_e_fp32
./reproduce_commands.sh inspect
tail -n 5 logs/monitor.log
# 仅在正常基础设施中断后
./reproduce_commands.sh resume
# 完成后复验
./reproduce_commands.sh verify
```

### 本次主卡交接

GPU 3 第一个 Step-0 对照通过后，第一次冷启动两次遇到其他作业显存增长，按余量规则自动退出。20:29 在没有活动服务、主卡没有冷启动记录且正式提交为零时，待机控制器释放了主卡预约。原主卡记录和 GPU 5 先前不带计时的次卡记录保存在 [归档](checks/pre_qualification/0afad53dc4dddc42c3fa7a5bfcc9517bf465303e676a33d039079e9243d57085/gpu3-to-gpu5-1798288183879661551/reason.json)。GPU 5 从头承担带计时的两任务对照和全部主卡冷启动，未拼接不同设备的两遍记录。初态库、渲染参数和签名不变。该处理仅针对本次无计分时的资源调度。正常重接使用上面的 resume 命令。

### 修复后的实测证据

2026-12-26 北京时间 20:42:50，GPU 5 通过两个任务的官方 Step-0 和独立冷启动复核，每个任务逐位核对 156 个张量。单卡两任务共 200 次 B1 规划计时，中位数由 391.54 ms 降到 143.64 ms。此计时只覆盖规划。GPU 4 于 20:42:54 通过跨设备检查。主卡自检中进程 216783 提交第一局后退出，494301 在新进程中复验并跳过原记录，文件摘要相同。上述检查不计入正式局。

- [主卡验收](checks/eval/0afad53dc4dddc42c3fa7a5bfcc9517bf465303e676a33d039079e9243d57085/GPU-08343449-ad0e-c012-a8cf-a65b90dd87c2/gate.json) 和 [跨卡验收](checks/eval/0afad53dc4dddc42c3fa7a5bfcc9517bf465303e676a33d039079e9243d57085/GPU-4d2d1cdb-a9d9-d437-1711-670c48251819/gate.json) 记录了计时、渲染、控制、噪声及冷启动核验摘要。
- 正式第 1 局和 [第 2 局](results/0afad53dc4dddc42c3fa7a5bfcc9517bf465303e676a33d039079e9243d57085/C/003-001.json) 在 GPU 4 第 2 路由进程 1464041 连续执行。两局各 720 步，分别发出 60 次 B1 请求并各回放 60 次 CUDA Graph。正式第 2 局的完整场景记录与冷启动之前的重绘检查逐位一致。详见 [服务原始日志](logs/eval/0afad53dc4dddc42c3fa7a5bfcc9517bf465303e676a33d039079e9243d57085/gpu4-full-3-None-1798288984696504034.log)。
- 20:46:03，[独立复核进程](run/incident.json) 验证了这两条正式记录、官方 E、同场景初态、原图、策略图、冷启动资格和逐次加速计数，生成 [验签结果](checks/incident_recovery.json)。原故障已跨过。整轮进度以 [STATUS.json](STATUS.json) 为准，原始签名与本轮分开。未将部分局次换算为成功率。

复核该故障点时只读正式记录，无须启动 GPU 进程。

```bash
cd /home/jmguo/code/LooSkip/Agent/R13B/robocasa_gr1/official_e_fp32
source ./env.sh
"$PY" verify_incident.py
```
