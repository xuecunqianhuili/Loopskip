# R08-C 运行口径

计时由首条服务器命令写入 deadline.json，墙钟与同次开机的单调时钟取较早到期者。运行锁只用于本实验防重入。第 140 分钟后关闭新组，若预计不能在 145 分钟前完成则停下。评测进程最迟在第 145 分钟前释放，最后阶段只做本地 CPU 复核。

## 核心清单

- diagnostic.json 是唯一执行队列。D0、D1 对应 A0、A1 的全新进程复跑。D2、D3 各自只将独立生成动作初噪声的 CPU 生成器种子改为 43。
- matrix.json、expected_paths.json 和 protocol.json 是保留原签名的 B 参考副本。其中的历史配置和 B1 描述仅用于匹配 B 的代码与协议版本。本次只从 A0、A1 派生 4 个 B4 组，不运行 B1。checks/b1_inputs.npz 是 B 归档的四套件真实观测，用于 Step-0 的固定四槽输入。
- 每波签名中 protocol、topology、plan、weights 指向 B 同一套协议、分片、清单和权重。config 覆盖 C 的 ID、父路径、环境种子和噪声种子。noise 是每次原始 FP32 [1,32,7] 的小端字节 SHA256。source_code 是历史执行器指纹，code 是 C 的冻结文件清单 ready.json 的规范化 SHA256。C 使用独立目录副本。签名来源差异显式保留，未把 C 的执行代码标记成 B 的原文件。
- 允许变化的噪声发生在 src/waves.py 的 fixed_noise。每次规划核对单样本及四份复制的哈希，参照实现另用独立 CPU 生成器与 expand 复制。新记录中的 command_hashes 为每条实际命令数组的字节 SHA256，first_action_hash 为首条。planning_hashes 和 actions_hash 的序列化保持 B 的 bit_hash。环境、全局随机状态和非噪声路径没有改种子。
- 冻结前由 src/prep.py 的独立测试函数覆盖中断恢复、占位、时序、统计和路径，结果见 checks/g0.json。真实测试每组使用独立服务，G3 以历史 worker 的同 28 波复核，正式服务单独启动。已提交的完整波次不覆盖。质量统计只读取完整组及历史对照。

## 资源和恢复

沿用用户批准的 GPU 1–7 共享集合及物理 UUID。主守护进程记录调度、CPU、内存、I/O、端口和 NVML 证据，并只向本任务的独立进程组发放短期许可。仿真通过私有管道通信，子进程按 UUID 校验 CUDA 或 EGL。R08 训练及其提前评测优先，R08-B 的独占 B1 排队期间不能与之同时运行。review/reservation.py 另检查 R08 的提前评测内存条件。共享资源存在性能竞争的可能。

在实验根目录运行 bash reproduce_commands.sh inspect 只读查看。原有进程不在且预算有效时可执行 bash reproduce_commands.sh resume，不能重置截止时间。运行前必须先核查 R08 早期队列没有因显存等待。bash reproduce_commands.sh summary 从完整组重算表格，bash reproduce_commands.sh verify 独立复核。独立检查与统计仅使用 CPU。日志不含完整环境。
