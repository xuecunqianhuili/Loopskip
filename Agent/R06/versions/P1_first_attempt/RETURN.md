# R06 双侧 12→30 逐层 LoRA 解绑与动作局部循环

**流程已暂停。** 未取得完整矩阵，无法判定 98.50% 目标。

|设置|Spatial|Object|Goal|Long|总成功 / 2,000|成功率|
|---|---|---|---|---|---|---|
|B0_N2|490|495|489|448|1,922|96.10%|
|B0_N5|488|496|491|446|1,921|96.05%|
|R05 C|483|499|491|454|1,927|96.35%|

本次快照采于北京时间 12-19 13:10:46，控制器阶段为 BLOCKED。实际状态见 `logs/state.json`、`logs/last_health.json` 和训练 CSV。

P1 1,000/13,020 步，累计 0.549 小时，最近记录于北京时间 12-19 13:10:15。当前轮日志均值 0.008485，稳定段 1.970 秒/步。

P2 等待训练

控制器异常见 `logs/controller.log`。

```text
Traceback (most recent call last):
  File "/home/jmguo/code/LooSkip/Agent/R06/src/control.py", line 77, in <module>
    try: sequence()
  File "/home/jmguo/code/LooSkip/Agent/R06/src/control.py", line 50, in sequence
    train('P1')
  File "/home/jmguo/code/LooSkip/Agent/R06/src/control.py", line 33, in train
    full(stage,resume='--resume' in sys.argv and (OUT/f'training/{stage}/restart.pt').exists())
  File "/home/jmguo/code/LooSkip/Agent/R06/src/dispatch.py", line 56, in full
    return launch(dict(t['config'],dry=False,resume=resume,directory=f'training/{stage}'))
  File "/home/jmguo/code/LooSkip/Agent/R06/src/dispatch.py", line 31, in launch
    subprocess.run(cmd,env=env,stdout=stream,stderr=stream,check=True)
  File "/home/jmguo/miniconda3/envs/loopskip/lib/python3.10/subprocess.py", line 526, in run
    raise CalledProcessError(retcode, process.args,
subprocess.CalledProcessError: Command '['/home/jmguo/miniconda3/envs/loopskip/bin/python', '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=8', 'src/train06.py', '/home/jmguo/code/LooSkip/Agent/R06/training/P1/config.json']' returned non-zero exit status 1.

```

尚未完成的阶段不填入估计成绩。阶段完成后按同一验收口径更新。

## 1　来源、门禁与实验口径

初始化仅使用官方 LoopedWAM-E `/home/jmguo/code/LooSkip/checkpoints/LoopedWAM/libero/LoopedWAM-E/policy.pt`，SHA256 `1d47ff90a279570401f5036ea6f8c2ac32a5bd88394a32598f5fa0e8f70ea4b8`。统计量固定为 `/home/jmguo/code/LooSkip/checkpoints/LoopedWAM/libero/LoopedWAM-E/dataset_stats.json`，SHA256 `d5ad351eb3272f416d34082e8af5483ba1118ceca355a37d9f268fdb269fb3e4`。视觉和动作分别按 3+6×4+3 顺序克隆成各 30 个独立块，无轮次参数需要折叠。保留原步长条件，示范 FM 取 d=0，推理取 d=1/N。

四套件训练集 `/home/jmguo/code/LooSkip/data/libero/lerobot_v30` 含 40 个任务、1,712 条真实示范、277,713 个窗口。两路输入为主视角和腕部，左右拼为 224×448。本体 8 维、动作 7 维均按官方 Min-Max 处理。夹爪标签 0/1，反归一化后执行 sign(1−2g)。u 均匀采样，输入 (1−u)a+uε，速度目标 ε−a，按原生时间函数加权并排除 padding。不加视频损失或教师蒸馏。

Step 0 在两条真实双视图观测上，FP32 单步速度与 N=5 完整 ODE 对官方最大误差为 0、0。LoRA 合并及重载最大误差为 0、0。Long 10×5 门禁成功 46/50，异常 0，稳定哈希匹配 50/50。前 100 步同步输入对照 500 次，BF16 首步与前 10 步动作最大差 0、0，边界均方 0.002431，同一批历史值 0.002296。现场两模型同输入一致，和历史记录整局动作 SHA 一致的有 0/50。历史运行的动态批次有差异，跨运行仍有数值变化，详见审计。

正式闭环使用 `/home/shared/RoboSIM/vla-evaluation-harness`，easywam 环境，提交 `a7d3f9d7f2beee0e834ed713ed0496be55cc6fd8`，每卡一个服务和四个环境，整任务分片，动态批上限 4、等待 15 ms，FP32 权重、BF16 autocast，关闭 CUDA Graph。四套件各 10 个任务，每任务官方初态 0–49，每组 2,000 局。seed 42，稳定 30 步，控制上限 400/400/400/700。H=32、E=10，每次规划 CPU 生成器重置为 42。关闭动作衔接、动态选层、VideoFastGate 和 Joint Router。正常失败全部保留。B0_N2、B0_N5 和 R05 C 复用历史，R05 C 有旧路由及衔接，仅作跨代参考。

配对使用套件、任务、初态、稳定后状态 SHA256。W 为前者新胜，L 为前者新败。仅对匹配局计算双侧精确 McNemar 检验，逐项验证前者成功数等于后者成功数加 W 减 L。p 值未做多重比较校正。若按预设规则用 N=5 分数选了底座，涉及该分数的比较还受选择影响。

## 2　训练与合并

|阶段|总参数|可训|微批×累积×卡数|重算|试跑秒/步|分配峰值/最低空闲 GiB|最大数据等待|更新|训练小时|
|---|---|---|---|---|---|---|---|---|---|
|P1|1,534,479,559|117,964,800|16×1×8|开|1.721|13.85/10.39|0.036%|1000|0.549|

参数数目仅含策略本体和训练旁路，冻结的 VAE 与离线文本编码另计。训练时长从首批准备起计入保存，不含试跑、合并、测速与仿真。每阶段 6 轮、每轮 2,170 步。DDP 全局 batch 128，每轮末批按有效示范数加权。BF16 AMP、SDPA、TF32、融合 AdamW、梯度裁剪 1.0，关闭未用参数扫描，开启梯度桶视图。非末微批不归约。优化器 β=(0.9,0.95)、eps=1e−8、权重衰减 0.01。P1、P2 峰值学习率分别为 1e−4、2e−4，线性预热 651 步，余弦下降至峰值的 1%。EMA 衰减 min(0.999,(step−1)/(step+9))。

P1 每层自注意力、交叉注意力的 Q/K/V/O 和两层 FFN 独立挂 rank=alpha=64、dropout 0.05 的 LoRA，冻结全部其余参数。第 30 个视觉块只向动作提供 K、V，末端另八个旁路在第一步实测梯度为零。微批 16 不重算时触及本进程为共享作业设置的分配上限，改用视觉块重计算。训练图捕获仅用于训练，仿真和延迟基准均关闭。

### P1 按轮次的日志均值

|轮次|至步数|日志条数|FM|梯度范数|
|---|---|---|---|---|
|1|1000|114|0.008485|0.01070|

## 6　权重与复核

|权重|路径|SHA256|
|---|---|---|
|P0|/home/jmguo/code/LooSkip/Agent/R06/weights/P0_untied.pt|523c5c7e1cfada350231ce90c464a239d64e3b5141355dd0fdec809e03844131|

全部权重与统计量散列见 `weights.sha256`、`manifest.json`。逐局记录与汇总位于 recordings、results、per_episode_pairing.csv 和 per_task_results.csv。原始指令只用于离线行为统计。R05 C 与 B0_N5 各有 40 个历史 SQLite，B0_N2 复用含稳定初态哈希的逐局 JSON。评测计划、训练配置、控制器记录和巡检见 plans、training、logs/controller.log 与 logs/health.jsonl。

归档完成后在本目录运行 `bash reproduce_commands.sh verify`。复核会从原始逐局记录重新计算各表、配对、Long 行为，逐项检查计时样本、CSV、报告正文及文件 SHA256，不分配 GPU。
