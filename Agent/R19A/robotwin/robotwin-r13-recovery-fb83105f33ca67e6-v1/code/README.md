# RoboTwin 2.0 官方 E 场景交接

[现场协议](../handoff/robotwin.protocol.json) 为当前准入依据。每个任务和条件先冻结 100 个有效序号，共 10,000 个。实际专家可解种子、三路相机、关节状态和 unseen 指令必须逐条通过修复后 R13B 的只读签名。初次复核时，完整的 10,000 行只是序号和步数上限，正式场景仍未生成。R13A 的工程自检、R13B 的旧 283 局、修复后每一份工程自检均不得计分。

[原指令漂移](../../R13B/robotwin/review/instruction_drift.md) 发生于 clean 的 000-004。物理状态相同，恢复后模板选择不同。采用 [R13B 修复版本](../../R13B/robotwin/recovery/RETURN.md)，各任务和模式的描述生成器独享一个 Random(42)，仍在原生二次 setup 后由 NumPy 从 unseen 候选池选择。旧版和修复版的 000-000 也已有文字差异。

## 启动与验签

在仓库根目录执行以下只用 CPU 的检查。资产复验约需数分钟。原始复验结果见 [initial.log](verify/initial.log) 和 [运行时回执](robotwin-r13-recovery-fb83105f33ca67e6-v1/verified_runtime.json)，包括 20,591 个展开文件、E、统计量、VAE、UMT5 及 tokenizer。当前真实输入的工程比较见 [cpu/](cpu/)。
 
```bash
cd /home/jmguo/code/LooSkip/Agent/R19A/robotwin
./verify_runtime.sh
CUDA_VISIBLE_DEVICES='' /home/jmguo/miniconda3/envs/loopskip/bin/python -B test_protocol.py
/home/jmguo/miniconda3/envs/loopskip/bin/python -B protocol.py
```

A 总控定期调用第三条命令。它检查 R13B recovery 的 45296157… 部署、fb83105f… 协议、268c1ace… 布局、主卡资格和首批正式记录。资格必须含 clean 5 局和 randomized 2 局的连续与中断重放对照。未满足时为 PENDING，出现差异时停止导入并记录 BLOCKED。READY 只覆盖已验签的前缀。每次扩展复验原前缀并拒绝删除、修改、断号及越界。只取 R13B recovery 在首次正式规划前已绑定的场景，后续成功与失败均不参与筛选。

READY 时，协议中的 initial_states 固定首份快照路径与文件 SHA256。prefix_head 指向原子更新的最新头部。index 指向内容寻址的不可变快照，counts 为 100 个 cell 的可用局数。每个 cell 有独立有序哈希清单，场景保存在 scene_storage 下以规范化 JSON 摘要命名的子目录。各版本独立保留。原工作目录和任务进程不由导入器控制。

## R19A 的 B1 仿真接口

- 调用方持有对应 GPU 的租约，按 [simulator.py](simulator.py) 调用 prepare(runtime,device)，runtime 为 A 目录内全新的私有工作目录，device 与 R13A/checks/devices.json 对应。每个进程绑定一份不可变清单。脚本、配置与缓存隔离，环境和大文件只读。
- 在返回的环境中启动下列命令。传给脚本的参数依次为继承的 socket fd、twin、task、condition、count、start、kind。count 是独占的结束序号，需在该 cell 已验签的上限内。保留 R13A 原有 plan、commit 和 ack 消息协议。

```bash
source "$OUT/src/twin_env.sh"
exec "$OUT/env/twin/bin/python" -u "$OUT/src/bridge.py" "$@"
```

- 恢复时按已冻结的拒绝和接受序列重放专家历史，防止同时改变任务成功条件。put_object_cabinet 的 arm_tag 与 origin_z、open_laptop 和 place_object_scale 的 arm_tag 由 play_once 写入，check_success 会读取它们。专家复放不得变更或追加候选。任何差异在控制前终止。已提交前缀不再发控制。
- 首次 plan 在仿真子进程已比对指令、初态、拒绝序列、随机流、三路 RGB 与关节值。策略端再用 check_scene('003-001',scene) 等原始键核验，返回规范化场景摘要，可绑定逐局记录。
- R13B 的 UltraFast 图与其 C 路径绑定，签名未覆盖 R19A 四路。R19A 必须独立构图和验算。R13B 的历史计时不纳入本轮 B1。
