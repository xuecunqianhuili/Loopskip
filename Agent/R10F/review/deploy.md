# R10F 部署与控制组档案核验

## 取数及实验边界

R10F 只训练 F 的第 4、5 轮。C5 直接来自 R10 的第 10,850 步归档，控制组无新训练。F3 与 C3 仅做原权重核验。每次合并均从 [R08 第 30 轮 EMA](../../R08/weights/H8_ep30_ema.pt) 独立构造，冻结底座 SHA256 为 `797f0e87fbd7ee99c988de8484c957b1c3ff4d7384d5416e0ce164ebf4142bce`，原生 Min-Max 统计 SHA256 为 `d5ad351eb3272f416d34082e8af5483ba1118ceca355a37d9f268fdb269fb3e4`。

|组别|训练态断点|全局步|合并部署文件 SHA256|
|---|---|---:|---|
|F3|[R09-F](../../R09/checkpoints/F/step_06510.pt)|6,510|`bc31ac59251dd0bc68474094662a3c37afb6046ed538c2ba645f38ed34db6e90`|
|C3|[R09-C](../../R09/checkpoints/C/step_06510.pt)|6,510|`97b565b38afac3a67136cd635339ec099e2e3945b3ed4ecd577d933e28d0875d`|
|C5|[R10-C](../../R10/checkpoints/step_10850.pt)|10,850|`51d28ab8d0a54330eb173bd6f8976bd09934017381b9f28b5dab113196e81060`|

F5 仅接受第 10,850 步完整 F 断点和同一步独立 EMA。F5 的部署文件名为 `weights/F5_ep5_merged.pt`，发布状态和哈希取本轮 `checks/merge_F5.json`，与同名权重的原子发布标记及最终权重清单交叉检查。

## C5 来自哪一条训练轨迹

[独立复查脚本](c5_lineage.py) 读取 R10 的 [验收文件](../../R10/checks/final_validation.json)、[工程证据](../../R10/checks/engineering.json) 和 [清单](../../R10/plans/manifest.json)。其配置、原始断点路径与 8 个 rank 的实际恢复记录均指向 R09-C 的第 6,510 步。原始断点哈希为 `7bcbfa68f1a9b2eeb0b3e7f38ea7073ad1f2605fadc421119fd3add89a405a3e`。各 rank 的在线因子、EMA、优化器与随机状态都和此断点逐项匹配。

逐行核对 R10 第 6,511 至 10,850 步日志和已封签采样计划，共 4,340 个更新、555,426 个真实窗口。两轮均以 81 个真实窗口结束，策略学习率保持 5×10⁻⁶。整个区段的主随机流逐步摘要列表 SHA256 为 `bdbbe11ff29f9c646ed3671a3ee965eb646abc1dda3fa5212589e1eb6bfa6cbd`。该值由顺序排列的 4,340 个 `sample_sha256` 字符串经 `common.canonical` 计算。

R10 [完整断点](../../R10/checkpoints/step_10850.pt) SHA256 为 `3ff206a98e001a46a1191baf1268a028a4ffe6e1d3ff70967404013842b1f8be`，[独立 EMA](../../R10/checkpoints/ep5_ema.pt) SHA256 为 `7734e069bbb626d5fed6a3766eb106dddeb9e779ac979a13240e5c6c9a716920`。两份归档的步数和训练合约均一致，逐张量按 FP32 二进制位比较 48 个 EMA 因子，全部相同。48 个因子均与同一时刻的在线参数及 C3 的初态 EMA 有差别。完整张量摘要、来源哈希与距离见 [C5 复核回执](../checks/C5_lineage.json)。

## 合并流程

[部署脚本第 17 至 72 行](../src/deployf.py#L17) 固定四个来源、步数及原始归档哈希，并核验两份 EMA。第 74 至 153 行严格检查 R08 的 `loopwam-s-v1` 载荷，保持原有步长条件、统计量和视频侧权重。每个动作核心物理块 3 至 8 的 self_attn.q/k/v/o 仅合并一次。秩与 α 都为 32，故增量为 FP32 的 `B_EMA @ A_EMA`。同步 `student_action` 和 `mot.mixtures.action` 的全部共享别名。单独校验 24 处目标矩阵，检查 338 个别名共用存储，逐位比较余下 973 个非目标张量条目。使用 FP64 独立查询合并舍入误差。所有输出位于 R10F，R08、R09、R10 仅被读取。

[第 155 至 261 行](../src/deployf.py#L155) 在同一 GPU 上用两个干净进程分别运行规范合并与原生加载。统一使用四套件固定输入，B4 覆盖 4、3、1 个活跃槽。两次前向均为 FP32 权重、BF16 自动混精、H=E=8、四轮共享和 N=5。记录五步速度、逐步更新、八步反归一化动作与夹爪命令，共 36 项。部署进程用文件访问审计禁止读取未来标签、训练观测缓存和窗口索引。未合并分支单独保留差异，验收只比较两个合并路径。入口和独立子进程参数见[命令](../logs/deployf_commands.jsonl)与[设备记录](../logs/deployf.jsonl)。

|组别|同卡合并路径一致项|未合并与合并物理动作最大绝对差|夹爪翻转数|相对独立 FP64 构造的矩阵最大绝对差|
|---|---:|---:|---:|---:|
|[F3](../checks/merge_F3.json)|36 / 36|0.0064086914|0|2.8253×10⁻⁸|
|[C5](../checks/merge_C5.json)|36 / 36|0.0045776367|0|2.9553×10⁻⁸|

F3 在 GPU 1 复跑的 36 项输出另与 [R09 已验收 F](../../R09/checks/merge_F.json) 完全相同。C3 由 [CPU 逐位重建结果](../checks/deploy_C3_matrices.json) 和 [R09 原部署回执](../../R09/checks/merge_C.json) 核对，真实环境复跑另由 G4 验证。两组都保留 R09 原有部署文件。F3 的在线因子哈希为 `01884cd4dc379ce2bf09af01e87695d5a77fb3cb2e1352f5a787b5cd9fe4bbd7`，EMA 哈希为 `7b92d28dfbcbd1976b8738333862ba0a2a6e88ecde9ba17e08e57175e2653bd2`。原始数值均可在 [F3 逐层文件](../checks/deploy_F3_matrices.json) 和 [C5 逐层文件](../checks/deploy_C5_matrices.json) 中查看。

## 复查命令

在 R10F 目录使用本轮环境。已通过的 GPU 回执保留，`check` 入口只做 CPU 重建与文件核对。

```bash
source env.sh
"$TRAIN" src/deployf.py F3
"$TRAIN" src/deployf.py check C3
"$TRAIN" src/deployf.py C5
"$TRAIN" review/c5_lineage.py
# 第 10,850 步的 F 正式断点和独立 EMA 都提交后执行
"$TRAIN" src/deployf.py F5
"$TRAIN" src/deployf.py check F5
```
