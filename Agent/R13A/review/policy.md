# R13A E 推理与 Step-0 审计

本文只描述接口和单测。真实初态、动作实发与冷启动证据以对应基准签名下的自检记录为准。CPU 单测不能开门，也不产生评测成绩。

## 来源与隔离

- 官方源码根为 `/home/jmguo/code/LooSkip/third_git/LoopedWAM`，commit `51aac2536c4857275a66f0229ad02a1351a5c341`。以下源码行号相对此根。共享模型目录为仓库下 `checkpoints/Wan2.1-T2V-1.3B`，明细在 `review/wan.sha256`。E 的文件清单在 `review/expected.sha256`，对应模型 revision `79fd79721b80dead1a38fca88183164d81d02d54`。
- `src/policy13.py` 的 `StaticPolicy(bench, checkpoint, stats, device="cuda:0")` 先逐文件算 SHA256，再核对 benchmark 的 E 格式、动作与本体宽度、H、虚拟深度及统计量维度。每个任务复用同一 benchmark 的 E。官方 `src/loopedwam/policy.py:17–35`、`models/elastic.py:271–282` 和 `models/loopedwam.py:236–249` 加载 E 自含的视觉、动作和本体模块。后续 `models`、`data` 文件名均相对 `src/loopedwam`。VAE 由 `models/donors.py:133–142` 加载。各模块均严格匹配键与维度。
- 模型进程使用只读 `/home/jmguo/miniconda3/envs/loopskip/bin/python`，仿真进程独立。模型环境为 Python 3.10、torch 2.11.0+cu128、NumPy 1.26.4、Transformers 4.49.0、Pillow 12.0.0、einops 0.8.1。上游 pyproject 另列 torch 2.7.1、NumPy 2.2.6，等价检查限定本机同版本、同卡、同精度、同输入。实际运行版本应以该次自检记录为准。
- `data/text.py:10,52–97` 的模板为 `A video recorded from a robot's point of view executing the following instruction: {task}`。Wan tokenizer 执行 whitespace 清洗、截断与补齐到 128。UMT5-XXL 输出 BF16 [128,4096] 及 bool [128]，padding 行置零，缓存键是完整 prompt。R13A 严格装载原生 BF16 的 242 项 T5 张量，权重来自只读内存映射。缺省 `R13_NATIVE_T5=0`。为减少同卡峰值，`policy13.py:78–111` 在词嵌入、每一层和最终归一化前将对应权重移到同一张卡，算完恢复 CPU 映射。余量充足的卡可选 `R13_NATIVE_T5=1`，直接将整套 BF16 T5 常驻同一张卡，避免分层传输。两种模式均使用严格键和形状校验的 mmap + assign 载入原生 BF16 张量，跳过随机初始化及 BF16→FP32→BF16 这一无损往返。每个验收签名只采用一种模式。两个入口均调用同一官方编码器与 PromptEncoder。只有指令嵌入可复用。Step-0 不证明与其他设备、软件版本或不同 T5 驻留方式的跨运行等价性。

## 每次规划

| 环节 | GR1 | RoboTwin |
|---|---|---|
| 输入及视图 | `experiments/robocasa_gr1/sim_client.py:32–60`、`policy_server.py:34–58`。RGB uint8 `video.ego_view` 取 B1 的最后一帧 [256,256,3]，无模型端二次裁剪。CHW，CPU FP32 除 255 乘 2 减 1，再转 BF16。 | `experiments/robotwin/loopedwam_policy/deploy_policy.py:16–26`。RGB uint8，Pillow 双线性缩放，无模型端裁剪。上方头相机 320×256，下方左腕、右腕各 160×128。CHW [3,384,320] 上卡转 BF16，乘 (2/255) 减 1。 |
| 本体与文本 | `data/robocasa_gr1.py` 末尾 GR1_GROUPS。最近一步 `state.*` 串联左臂 7、右臂 7、左手 6、右手 6、腰 3。指令取 `annotation.human.coarse_action`。 | `deploy_policy.py:44–49`。原顺序 `joint_action.vector` 14 维与 `get_instruction()`。 |
| 归一化 | `data/normalizer.py:9–47`。min/max 映射到 [-1,1]，极差小于 1e-4 的维度使用 scale=1、offset=−min。状态与动作各用自身统计量。 | 同文件 z-score 使用 std+1e-8。两个基准的输入都以 FP32 执行 x·scale+offset 并截到 [-5,5]，输出用 (x−offset)/scale，不额外裁剪夹爪。 |
| 输出 | FP32 [32,29] 绝对关节目标。取前 12 步，按五组发 `action.*` [1,12,D]。 | FP32 [32,14] 绝对关节目标。按顺序取前 24 步向 `take_action` 发 `action_type="qpos"`，保留双侧连续夹爪值。 |

`models/elastic.py:248–267` 每次新建 CPU Generator，固定 seed 42，抽取 FP32 [1,32,D]。视觉 VAE 输入 FP32，官方 CUDA VAE 为 BF16。上下文附本体 token。每请求一次 `prefill`，`models/loop_mot.py:44–49,89–102` 为 30 个虚拟层逐一生成 K/V，生命周期到本次返回为止。时间表沿用 `models/elastic.py:233–246` 和 `models/scheduler.py:63–80`，shift=1.0，保留原生 timestep、Euler 负增量和 d=1/N。条件 K/V 以物理索引查找，视觉 K/V 以原始 0 基虚拟槽查找，见 `models/elastic.py:58–85,164–180`。

| 路径 | Ka | N | 每步虚拟槽 | 每请求动作块调用 |
|---|---:|---:|---|---:|
| C | 4 | 2 | 0–29 | 60 |
| A | 2 | 2 | 0–2、15–29 | 36 |
| B | 2 | 2 | 0–2、15–20、22、24、26–29 | 30 |
| S | 4 | 5 | 0–29 | 150 |

物理块 0–2 为开头，3–8 连续重复四次，9–11 为结尾。R11 的只读参照是 `Agent/R11/src/paths11.py:11–45`。R13A 仅移植选槽及条件绑定，使用原生 H32 和本基准的协议。B 是待验的附加跳层候选。S 只表示此组中计算量最高。C−A、B−A、S−C 分别改变动作循环数、最后一轮删槽、去噪步数。

## 证据字段和范围

`policy_audit.py:59–81` 分别执行原版 GR1Policy.predict_action 和 RoboTwinPolicy.step。后者用只记录 qpos 的接收端取全前缀，仿真执行时可能因终止只消费前缀中的一部分。C、A、S 走原版 Policy 与 LoopedWAME.infer_action。B 以独立显式 (slot, physical) 表作为参照，并单独验证空删除表复现 A。审计窗口仅读 Python 调用返回帧，校验每次视觉读槽的对象身份、物理块、条件 K/V 和实际调用序列。WAM 正常预测与同卡计时不安装此探针。

- `step0(obs,text)["paths"][path]["evidence"]` 保存 image、state、proprio、prompt、text、mask、latents、逐槽 K/V、条件、逐块输出、noise、各步 velocity 和 update、反归一化与前缀命令。中间 update 是下一次 velocity 的实参 z，最终 update 是 rollout 返回值。逐项比较原始连续字节以及形状和 dtype，遇到首个差异报错。SHA256 仅按连续字节计算，形状、dtype、min、max 单列。
- `paths[path].io.command` 及 `predict(...)[1]["command"]` 同构。每条规划另存实际 `noise.sha256`、原始观测、处理后图像、本体、整段动作、发向控制器的命令摘要和调用序列。接收端实际控制步数与终止由仿真记录。计时调用 `predict(path, obs, text, timed=True)` 仍执行预处理、全模型、反归一化、前缀组包，省去哈希。
- `checks/policy_cpu.json` 是无仿真、无 E 权重的降宽 CPU 单元测试。使用实际统计量、官方推理循环及 12 个降宽物理块，固定输入，比较上表四条路径、空删除与计时模式的全部 Trace 字节。Twin 官方拼图强制 CUDA，因此该 CPU 测试从模型输入开始对照。另验证真实 T5 权重严格加载、tokenizer 和小型 T5 的 CPU hook 生命周期。所有正式验收须单独运行真实观测与 GPU。单测复现用下列命令。

```bash
cd /home/jmguo/code/LooSkip/Agent/R13A
source src/base.sh
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$PY" src/policy_checks.py
```
