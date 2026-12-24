### RoboTwin 设备、原生协议与续接

签名 `407959e34ccbe2584241425ec15bc576137ca69b8f22487f5c5360c3bba797af`。GPU 2 对应 `GPU-e846c8a6-3b0e-d274-498f-784b1717edce`，PCI `0000:61:00.0`，Vulkan 2。两任务均由原生专家筛选并重新初始化。FP32 噪声 [1,32,14] 首次实算 SHA256 为 `85c365abcaf0154bfe45d3fda53cfd614263ea230a27fdbc76a5fe8b117379e9`。三路相机和 14 维 joint_action 输入，H 32，最多执行 24 个 qpos，再请求下一帧。按逐任务步数限制或原生成功信号终止。保留 RT 32 spp、深度 8 和 OIDN。仿真录像序列化关闭。

| 任务 | 条件 | seed | 初态标识 | 原生 unseen 指令 |
|---|---|---:|---|---|
| adjust_bottle | clean | 4300001 | `020216b1754c66d56e47e827968a90e91daced217dfcfc57204b33eb750fc0de` | Use the left arm to grab the bottle with red screw cap head-up. |
| beat_block_hammer | randomized | 4300000 | `8b9bb1c12cdf7a9d47ed42af334e8262205bb572c6e5f59dccf4943191ec14bf` | Use the right arm to grab the hammer with black handle, beat the block. |

两套 Step-0 均通过 C/A/S 逐位对照、B 显式表和空删除回归。GPU 3 先前真实探针在 `checks/twin_initial/`，对应旧签名 `12e89d*`，只用于单独核对。原卡余量不足后，GPU 2 从真实环境重新采集两套 Step-0。两卡各自记录的指令、初始状态、观测与 proof 内容一致，冷启动全程固定 GPU 2。首次 clean 候选 4300000 在专家阶段抛出原生 UnStableError，瓶子未稳定，按协议递增。该候选未进入策略。

[部署与协议追踪](review/twin.md) 给出具体版本和源码行号。RoboTwin 为 `bf44be51cf5717a5595ce59447f2cf5263d2aa95`，git diff 与官方 FastWAM 补丁逐字节一致。SAPIEN 3.0.0b1、mplib 0.2.1、CuRobo 0.7.8 和 TOPP 均实际运行。隔离 venv 继承本地 torch 2.11.0+cu128，通用 RoboTwin 安装清单为 2.4.1。禁用点云的原生配置未安装 PyTorch3D。启动警告与父环境无关缺项见 `logs/twin_pip_check.log`。原生脚本重置 NumPy 和 torch，描述生成使用的 Python random 另在各任务条件起点固定一次为 42。续评从 4300000 重扫候选，重建专家、二次初始化和原生描述生成序列，核对已提交前缀的场景种子、指令、初态和步数上限，已提交前缀不再调策略。

真实首局中断前后控制进程从 1500983 切换至 2568308，首局 SHA256 保持 `d7eeebe100e7581c8d75d04879250a3dd88883e3bf7abe83d15997d0d7726a6c`。见 `checks/twin/407*/{interrupted,resumed}.json`。原始日志在 `logs/twin_launch.log`、`logs/twin/407*/`，逐请求记录在 `checks/twin/407*/{C,A,B,S}/`。遇到基础设施中断，用 `./reproduce_commands.sh resume`。若已授权了别的阶段，可单独用 `./reproduce_commands.sh selftest twin --gpu 2` 验签并续接工程局。
