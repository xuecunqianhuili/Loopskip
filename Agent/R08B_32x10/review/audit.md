# R08-B 只读来源与协议审计

## 证据边界

PREP_CPU 仅查阅了源码与既有小型清单。下列权重值均为预期值。只有受监督的 RUN 进入 src/assets.py 的 audit() 后才允许读取权重、统计量、文本缓存、初态、场景与实际软件包。plans/assets.common.json 按内容锁定共用项，plans/assets.json 同时锁定 P，review/P-blocked-*.json 记录独立 P 故障。执行门禁与逐位重放另行验收。

## 参考来源

- R06/checks/ep6_export.json 第 3–5 行，R06/manifest.json 第 106 行，R06/weights.sha256 第 9 行，R06/RETURN.md 第 283 行，R06/latency_benchmark.json 第 1300 行均指向 P1_ep6_merged.pt，预期 SHA256 为 `8841efab5eabb2052432a61943aaa47f4f2704fa59f02b60d882d06280dc02ad`。merge_ep6.json 第 72 行起记录合并校验，R06/src/inference.py 第 39–60、262 行记录加载入口与测速用权重摘要。R06/src/model06.py 第 68–98、138、180、207、240–258 行依次涉及 30 块构造、视觉预填充、动作速度、积分及严格恢复。P 保留 30 个独立块。P2 不在路径内。
- R07/checks/batch_probe07.json 第 22 行的 P1_N5 哈希与上列相同。其诊断样本 0 在 B2 与 B1 下前十步最大绝对差为 0.006866455078125，说明跨批大小逐位一致性不能假定。该诊断不进入成绩，G1 用同形 B4，G3 逐局跨进程重放。
- R08/src/common.py 第 8–25 行定义本地来源。R08/src/cache_check.py 第 10–22 行固定 VAE 与 UMT5 文件。R08/src/check_tasks.py 第 11–37 行按官方语言生成模板并核对任务。LoopedWAM/src/loopedwam/data/text.py 第 10–49 行按 UTF-8 提示词摘要取文件，补齐 [128,4096] 文本和 [128] 掩码。运行时对照两轮缓存清单重算全部 40 文件哈希，按官方任务顺序锁定场景与初态文件。只读缓存，不重编码。
- 同一上游的 models/elastic.py 第 75–86 行通过最后若干核心轮和 27–29 末端槽实现四轮 late alignment，第 169–180 行加入步长条件，第 271–282 行恢复蒸馏 student_action 和 step_condition。models/loop_mot.py 第 44、89、104 行分别定义共享映射、视觉预填充和动作读取。V 组必须按实际 Kv 移动末端槽。models/scheduler.py 第 63–83 行提供原生时间与增量。R08/src/inference.py 第 58–83 行以 shift=1、d=1/N 使用这些增量，前置本体条件供两塔使用。混塔投影归属依赖 RUN 逐张量比对。
- data/normalizer.py 第 19–46 行的 Min-Max 先对本体执行仿射与限幅，动作逆变换为 (x−offset)/scale。R08/src/adapter/eval_libero.py 第 7–11、25–65 行定义 256 分辨率、30 个稳定空动作、双视角各翻转两轴、先主后腕、带 antialias 的 224 缩放、横拼并映射到 [−1,1]。本体为末端位置、轴角、两指关节。物理动作按平移、旋转轴角、夹爪排列，夹爪使用 np.sign(−(2g−1))，g=0.5 时命令为 0。R08/src/adapter/harness.py 第 70–115 行加载初态并记录稳定状态。

## 可比范围

R08/src/evaluate.py 第 21–27、70–81、282–322 行对应框架校验、固定任务槽、独立槽客户端和 15 ms 请求窗口。这里记录的是准备期间的源码快照。R08-B 固定四局同步波次，早结束槽用独立静态输入，整波提交，禁用等待窗口。R08 参考的初态摘要对 get_sim_state() 转 float64 后取字节，R08-B 要求保存 dtype、形状、字节序及必要任务状态。直接比较状态哈希前需核实序列化一致。无同一拓扑与协议的复现证据时不做跨实验等尺判断。

## RUN 资产指纹

Python `/home/jmguo/miniconda3/envs/easywam/bin/python`，3.10.22 (main, Oct  1 2026, 20:14:04) [GCC 14.3.0]。
框架 `/home/shared/RoboSIM/vla-evaluation-harness`，提交 `a7d3f9d7f2beee0e834ed713ed0496be55cc6fd8`。src 中受跟踪文件无差异。
LoopedWAM `/home/jmguo/code/LooSkip/third_git/LoopedWAM`，提交 `51aac2536c4857275a66f0229ad02a1351a5c341`。详见 plans/assets.common.json 中的 changes、untracked 和逐文件摘要。

|源|解析路径|SHA256|
|---|---|---|
|stats|`/home/jmguo/code/LooSkip/checkpoints/LoopedWAM/libero/LoopedWAM-E/dataset_stats.json`|`d5ad351eb3272f416d34082e8af5483ba1118ceca355a37d9f268fdb269fb3e4`|
|E|`/home/jmguo/code/LooSkip/checkpoints/LoopedWAM/libero/LoopedWAM-E/policy.pt`|`1d47ff90a279570401f5036ea6f8c2ac32a5bd88394a32598f5fa0e8f70ea4b8`|
|VAE|`/home/jmguo/code/video-prediction-policy-2/weights/checkpoints/Wan2.1-I2V-14B-480P/Wan2.1_VAE.pth`|`38071ab59bd94681c686fa51d75a1968f64e470262043be31f7a094e442fd981`|
|text|`/home/jmguo/code/video-prediction-policy-2/weights/checkpoints/Wan2.1-I2V-14B-480P/models_t5_umt5-xxl-enc-bf16.pth`|`7cace0da2b446bbbbc57d031ab6cf163a3d59b366da94e5afe36745b746fd81d`|
|40 项文本缓存|按四套件与原始任务 ID 顺序|`31f78186308b117b9f5db3b35186d3d37f724c775162d8b8a55d84c93fd53d1c`|

|软件|版本|
|---|---|
|torch|2.11.0+cu128|
|numpy|1.26.4|
|torchvision|0.26.0+cu128|
|scipy|1.15.3|
|mujoco|3.3.2|
|robosuite|1.4.0|
|PyOpenGL|3.1.10|
|vla-eval|None|
|libero|None|
|transformers|4.49.0|
|triton|3.6.0|
|einops|0.8.1|
|safetensors|0.5.3|
|vla_eval_import|0.8.1.dev3+ga7d3f9d7f|
|torch_import|2.11.0+cu128|
|cuda_build|12.8|

|实际导入|文件|SHA256|
|---|---|---|
|vla_eval|`/home/shared/RoboSIM/vla-evaluation-harness/src/vla_eval/__init__.py`|`7e80aab62f58239628a2a0abd6f6a75cb9b6cbca6666d7188e4ea222855776ff`|
|libero.libero.benchmark|`/home/jmguo/code/LooSkip/simulator/LIBERO/libero/libero/benchmark/__init__.py`|`4ce6edbb00b3280692f2e2b2e8a14bf6e2d5878965b0484a386c0355a867ecc5`|
|loopedwam.models.elastic|`/home/jmguo/code/LooSkip/third_git/LoopedWAM/src/loopedwam/models/elastic.py`|`9cfb9277111eb330fcfcb8655bb8f79e7f341928a24ac6d5844450bcff8e4228`|
|loopedwam.models.scheduler|`/home/jmguo/code/LooSkip/third_git/LoopedWAM/src/loopedwam/models/scheduler.py`|`2ececce284f7b9fe876965fbf5e11ca7b69caaf693979266b0f63062a589f181`|
|loopedwam.models.loop_mot|`/home/jmguo/code/LooSkip/third_git/LoopedWAM/src/loopedwam/models/loop_mot.py`|`c2394c77032bc0d32a3a4c22129484a85df6d2b9d3fdac72ba07944a9a9752ba`|
|loopedwam.models.donors|`/home/jmguo/code/LooSkip/third_git/LoopedWAM/src/loopedwam/models/donors.py`|`224fd61e6f73d9f1de0fce47ac73cc4c726d2d4d0920b3541964dc2362a3b9a8`|
|loopedwam.data.text|`/home/jmguo/code/LooSkip/third_git/LoopedWAM/src/loopedwam/data/text.py`|`a326bbec3b6ed41b540a7dc0fe3b60d6fb9a448d98f9b43c4338551bae8f15ce`|
|loopedwam.data.normalizer|`/home/jmguo/code/LooSkip/third_git/LoopedWAM/src/loopedwam/data/normalizer.py`|`897209b7d6fced1d9ec2eaa33059315b3eb24ac10a85e6a5cfd75d87afd38a9c`|

P 的实测核验状态见 plans/assets.json 或 review/P-blocked-*.json。
