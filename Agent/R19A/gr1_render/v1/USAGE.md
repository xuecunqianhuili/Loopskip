# GR1 复用入口

使用本目录的 simulator.py，导入时设置 PYTHONDONTWRITEBYTECODE=1。对方只读本目录，所有运行与缓存写在自己目录。R13B 的源码按哈希验签，运行时只把入口与锁定环境链接到新的私有目录，保留其 EGL 设备 UUID 核对、原始动作和成功判定。

在总控已经获得 GPU UUID 锁并确认设备可用后，按协议中 approved_devices 的实际字典调用。GPU 2 沿用 R13A 的未通过状态。无模型重放每次使用新的空 runtime。两次独立实例均须复现第 2 次 reset 和 96 次静态重绘。R13B 的七卡证据已附于协议。

```python
import sys
sys.path.insert(0, "/home/jmguo/code/LooSkip/Agent/R19A/gr1_render/v1")
import simulator
cfg = simulator.protocol()
device = next(d for d in cfg["approved_devices"] if d["uuid"] == leased_uuid)
proof = simulator.replay(cold_runtime, device)
env = simulator.prepare(formal_runtime, device)
```

正式子进程复用 R13A worker.records 的 socketpair 和以下 bash 片段。工作目录设为 formal_runtime，环境设为 env。依次传入文件描述符、gr1、完整任务名、tabletop、终止序号 50、断点起始序号、full。用 pass_fds 传递文件描述符。每任务按 trial 顺序继续，场景序号从 0 起。各路径绑定同一初态。

```bash
source "$OUT/src/gr1_env.sh"
exec "$OUT/env/gr1/bin/python" -u "$OUT/src/bridge.py" "$@"
```

首次 plan 先按 R13A worker.describe 计算字段，组成 scene，调用 simulator.check_scene(name, scene)，其中 name 形如 003-001。已绑定 FP32 初态须完全相同。未绑定时，先对照固定的 1,200 条非图像身份，另存本地完整记录，待 R13B 对应首帧出现后再核验。不写回 R13B 场景库。任何异常停止对应域计分并保留证据。勿在正式记录开启 R13_RENDER_AUDIT，该诊断开关会更改原图哈希的存储位置。只比对初态和相同控制历史下的画面，策略分叉后各自沿原生环境执行。

正式计分前还须通过所用权重、路径和加速执行的独立验证。仅运行 replay 不产生分数。
