# R13B 训练和部署口径

## 可追溯底座

LooSkip 本轮勘查 HEAD 为 `7bcaf8d491f8196de5a68da984a214064cc9ef8c`。官方 [LoopedWAM](https://github.com/anhdao69/LoopedWAM/tree/51aac2536c4857275a66f0229ad02a1351a5c341) 位于 `/home/jmguo/code/LooSkip/third_git/LoopedWAM`，本地干净。使用 [同版模型文件](https://huggingface.co/anhdao69/LoopedWAM/tree/79fd79721b80dead1a38fca88183164d81d02d54) 对照 R13A/weights/SHA256SUMS 和两域 checks/expected.sha256 逐文件核验。两域均用 R13A 已下载的原始 E，保留本域归一化。共享冻结 Wan2.1-T2V-1.3B 的 VAE、UMT5-XXL 及分词器。记录见 shared/logs/inspect.log 及两域 logs/inspect.log。源码摘取位置与校验值见 inputs.sha256。

| 只读参照 | 本轮实现 |
|---|---|
| R08/src/model08.py 的 forward，R09/src/policy09.py 的 main_loss、h4，以及 R09/plans/manifest.json 与 review/data_audit.md | shared/src/model13b.py 复用时间表、半步与读出思路。保留各域 H32 动作、原生关节和视角，重新初始化所有 A/B 与头。|
| R09/src/gates09.py、train09.py | gates13.py、engine13.py、train13.py。用两条独立 FP32 梯度向量进行累积与跨进程规约，标定与验证使用同一全局定义。|
| R10F/src/coref.py、trainf.py、deployf.py | 6,510 步后保持低学习率，10,850 步仅导出 EMA。未导入历史优化器、游标、缩放、EMA、LoRA 或标签。|
| R13A/review、checks 和原生实验入口 | 仅读取仿真版本和重放协议。共享 harness 提交 a7d3f9d7f2beee0e834ed713ed0496be55cc6fd8，保留 GR1 starVLA 桌面环境及 RoboTwin 作者版 FastWAM 补丁。具体运行环境与检查见 shared/eval。|

## 训练数据

各域 plans/index.json、anchors.npy、windows.npy、rms.npy 和 text_order.npy 冻结训练索引、采样位置、配对及去重语言顺序。固定训练 seed 42，按原始锚点数对任务和模式作最大余数比例分配。层内打乱无放回。位置绑定独立主辅噪声种子、时间、正步长选择、有效长度及未来标志。每四个位置固定一个正步长样本。无随机几何增强。训练用计划内的原始语言和完整指令模板，T5 遮罩外置零。按需读取首帧与同轨未来帧，缓存未命中从相同源解码。逐轨迹 RGB 缓存只含计划访问的当前与未来帧。VAE 缓存保存当前条件与池化差分，未来不存视频时序 latent。不同基准分目录，预处理和底座签名进入缓存键。

动作按有效时间与所有原生维度平均。RoboTwin 按左臂 6、左夹爪 1、右臂 6、右夹爪 1，GR1 按双臂各 7、双手各 6、腰 3。均连续监督。模型 transport_config 中 gripper_loss 为 false。动作尾部按原版填充并掩码，同轨执行前缀和 t+E 存在时保留未来项。GR1 的 E 为 12，RoboTwin 为 24。单帧确定性编码，GR1 有效 latent 行 [6,26)，RoboTwin 头部 [0,32)×[0,40)、双腕 [32,48)×[0,20) 和 [32,48)×[20,40)。各视角独立池化 4×4。每层固定最多 128 个计划内真配对，优先不同轨迹。FP32 通道 RMS 跨样本、视角、空间，最低 1e-4。最终训练只使用已验签 scale.json。

## 损失与规约

动作、视觉均固定四次循环。六个共享动作核心块的自注意力 Q/K/V/O 共 24 个线性层，每处 rank 和 alpha 均为 32。A 使用 Kaiming uniform，B 为零。无 dropout。头部为 LayerNorm(512)、Linear(512,512)、SiLU、Linear(512,V×16×16)，末层非零。其余参数只读。每微批一次视觉 prefill，当前条件复用到主损失、自洽半步及未来读出。训练图中共享同一适配器，无跨请求 K/V。

每个有效更新有 96 个 FM 和 32 个正步长窗口。FM 取均匀时间、d=0，使用原生 scheduler 权重及系数 0.5。正步长 d 从 1/8、1/5、1/4、1/2 等概率抽取，网格索引 floor(u/d)+1。以当前模型两次停止梯度的半步速度均值作局部目标，系数 1，终点项只在网格索引 1 生效，系数 0.5。主分母为全局主窗口数。独立高斯噪声对应 N5 首步 τ=1、d=0.2，经槽 26 完成残差后截取前 E 个动作 token 的均值。独立头预测标准化未来变化，单样本 FP32 MSE 只按全局有标签数平均。分母为零时保留零梯度图。未来标签不进入策略前向。

通过 torchrun、NCCL 和显式梯度规约实现同步数据并行。各 rank 累加 FP32 主、辅梯度，分别跨 rank 求和除以各自全局样本数，再合成梯度。16 个冻结批的未加权 LoRA 梯度范数比中位数乘 0.10 为本域 λ。各组独立裁剪 1.0。FP32 AdamW，β=(0.9,0.999)、ε=1e-8、衰减 0.01，偏置及归一化无衰减。200 步预热至 5e-5 和 3e-4，余弦衰减到 6,510 后保持 5e-6 和 3e-5。LoRA 单独 EMA 0.999。BF16 自动混精、TF32 和固定拓扑。未验证跨拓扑续接，因此保留已验拓扑。

## 调度与边界

各域 run/super.lock、run/formal.lock 和 shared/run/gpu*.lock 控制唯一进程和设备。run/job.json 记录启动环境、端口、UUID、PID 与日志。受压时在更新边界存盘退出，恢复读取签名及游标。第一步需证实增量为正并存档后才进入 TRAINING。正式断点含两套在线优化器、调度、EMA、头、训练指针、各 rank RNG、校准与数据版本。同盘写入临时文件并 fsync、验签试读后切换指针。沙箱与正式目录分离。每 500 步固定探针不消耗训练随机流。里程碑 100、2170、4340、6510、8680、10850 保留 EMA，100、6510、10850 再保留全量状态。

导出时每处仅一次 FP32 的 B_EMA @ A_EMA，动作权重两个别名同步。独立核验全部矩阵，另进程通过原版 load_elastic 读取。辅助头、数据与 LoRA 不进入部署。终点仅验 C 路径，Kv=Ka=4，N=2，每请求视觉 30 槽、动作 60 槽，动作噪声种子每次重置为 42。冷启动、步零和中断恢复通过才允许计分。GR1 环境 seed 0、24×50 局、上限 720 步，任一步成功。RoboTwin seed 42、unseen 指令、专家筛选有效场景及逐任务原生上限，clean、randomized 各 5,000 局。原始结果仅按相同协议、严格双向键匹配的完整记录进行配对。历史自检和论文数字不作基线。
