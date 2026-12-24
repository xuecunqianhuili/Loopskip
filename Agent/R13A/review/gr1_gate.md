## RoboCasa-GR1 结论为 UNSTABLE

签名 `e88e27bfc7749f99a33c64b32ac42da7a8c8ff277bbb7ce55cfdc9721108cdc4`。GPU 2 对应 `GPU-e846c8a6-3b0e-d274-498f-784b1717edce`，PCI `0000:61:00.0`，EGL 2。官方列表前两项为 PnPBottleToCabinetClose、PnPCanToDrawerClose。两者均已真实启动，环境种子 0，试次 0，H 32，执行前 12 步，五组 29 维绝对关节命令。首个 FP32 动作噪声 [1,32,29] SHA256 为 `599d51b02b59851a5b56d53ab1d5f6d4527e087e7302fc4d11468b919a6737ba`。

| 核验 | 观测结果 |
|---|---|
| Step-0 | 两任务 C/A/S 对原版及 B 对显式槽表均逐位相等。空删除复现 A。详见 `checks/gr1/e88*/step0/{0,1}.json`。 |
| B1 完整冷启动 | 16 份签名记录、8 对、960 个规划请求、11,520 步原生控制。每对裁剪后 RGB、本体、指令、噪声、整块动作、实发命令和终止及结果一致。 |
| 原始渲染 | 480 对请求有 20 对裁剪前 RGB 哈希不一致。C 的第二任务 7 对，A 的第一任务 1 对，B 的第二任务 7 对，S 的第二任务 5 对。另有 4 个首帧与 Step-0 原图不同。裁剪、缩放、补边、最终图像各阶段均一致。 |
| 续接 | C 首局原子提交后，进程 1424958 退出，1967797 恢复。前后文件 SHA256 均为 `5dd4c88a819713cc1f5877bc7ab81c1adb6a40b77eeb4ca535a6a4df1c163704`。16 个预期键均唯一且齐全。 |

### 首处分歧与复现

首次签名 `4088fb3db4bc6fde27067b74ce91b17b40f17bef4f37c604a698f01236b41ae5` 的 C 第二任务第二次冷启动在首个策略请求前触发 `ValueError: changed signed input .../001-000.json`。保留其 3 份已完成的诊断局和第 4 局拒绝记录，单独存档，不与上表合并。实测原图 [800,1280,3] 的零基位置 [7,1162,2] 在 79 与 80 间变化。对应原图哈希前缀 `46c160ae2441` 与 `52b1a1960cec`。初始 MuJoCo 状态与裁剪后像素相同。证据见 `checks/gr1/4088*/differences/`、`review/initial_render_delta.txt`、`review/render_issue.json` 和 `logs/render_gl3.log`。

在固定 MuJoCo 场景上不执行策略或物理步，反复读回同一缓冲 45 次一致。调用原生 mjr_render 重绘 45 次出现两种哈希，分别为 36 次和 9 次。同步、关闭抖动与调整精度提示均未消除漂移。移除纹理会改变原生画面，只用于隔离诊断。重新验收把每次原图摘要单列，保留逐位门禁至全部轨迹齐备。重测中按执行顺序首个冷启动对差异为 C 第二任务的第 4 个请求，已执行 36 步。按门禁遍历顺序首先报 A 第一任务的零基请求 46，已执行 552 步。全部位置在 `review/gr1_engineering_e88*.json` 的 raw_pairs 与 `checks/gr1/e88*/render_gate.json`。

原始日志见 `logs/gr1_native_audit.log`、`logs/gr1/e88*/`。先用下列第一条命令无 GPU 复核。预期退出码为 1。若要在原设备复现重绘问题，应确保无其他自检占卡，单独运行第二条。该诊断不产生评测局。保留原生协议的修复生效后，按新签名使用第三条命令重过所有门禁。同签名自动验签已有局，不会因再次运行变成 READY。

```bash
./reproduce_commands.sh verify gr1
RUN_GL=1 bash src/gr1_diagnose.sh
./reproduce_commands.sh selftest gr1 --gpu 2
```

### 与原始客户端的差异

复用官方 PolicyClient.step 和原生 MultiStepWrapper。显式固定 reset 的旧 NumPy 随机流，避免 seed=None，保留 robosuite Generator(0) 的连续序列。对已结束局直接 reset，省去局间空动作请求。逐实发控制累计 reward>0 落实任一步成功，避免 starVLA 的默认历史仅保留块尾。Gymnasium 警告实际关节值超出声明范围，保留原生观测，不额外截断。独立 Python 3.10.22 仿真环境使用 CPU torch 2.7.1 与 EGL，OpenCV 使用官方 headless 包。pip 元数据提示见 `review/gr1_pip_check.txt`。具体相机裁剪、OpenCV 位置参数、29 维重排、零极差保护和双手展开逻辑见 [GR1 源码追踪](review/gr1.md)。
