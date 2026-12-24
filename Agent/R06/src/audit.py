from common import *
from evaluate import verify_harness
from devices import now
import subprocess,torch
from loopedwam.models.elastic import load_elastic
from loopedwam.models.scheduler import WanContinuousFlowMatchScheduler

def main():
    assert digest(OFFICIAL_MODEL)==OFFICIAL_SHA and digest(STATS)==OFFICIAL_STATS_SHA
    assert read(C/'health.json')['status']=='PASS'
    ver=verify_harness()
    data=read(C/'inputs.json'); hist=read(C/'history.json'); hashes=read(C/'cache_hashes.json')
    assert len(hashes)>=51 and data['size']==SIZE and data['tasks']==40 and data['episodes']==1712
    net,payload=load_elastic(OFFICIAL_MODEL,VAE,device='cpu')
    inds=[0,1,2]+list(range(3,9))*4+[9,10,11]
    for m in [net.parent.mot,net.student]:
        assert [j for _,j in m.virtual_schedule()]==inds and m.num_layers==12
        assert not [k for k in m.state_dict() if any(q in k for q in ('round','loop','iter'))]
    assert set(net.student.state_dict())==set(payload['mot'])
    assert [x.hidden_dim for x in (net.parent.video_expert,net.student_action)]==[1536,512]
    assert net.step_condition.net[-1].out_features==3072
    fm=net.parent.train_action_scheduler
    assert fm.shift==1 and fm.num_train_timesteps==1000
    cfg=dict(utc=now(),repo=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
      official=str(OFFICIAL_MODEL),stats_path=str(STATS),**meta(),harness=ver,format=payload['format_version'],
      virtual_schedule=inds,round_specific=[],step_condition={k:list(v.shape) for k,v in net.step_condition.state_dict().items()},
      video=sum(x.numel() for x in net.parent.video_expert.parameters()),action=sum(x.numel() for x in net.student_action.parameters()),
      vae=sum(x.numel() for x in net.parent.vae.parameters()),weight_norm=fm._weight_norm_const,
      codes={str(p.relative_to(UP)):digest(p) for p in (UP/'src/loopedwam').rglob('*.py')},
      R05=sorted(p.name for p in R05.iterdir()),status='PASS')
    save(C/'gate0.json',cfg)
    cards=[]
    for i in range(8):
        d=read(C/f'health_{i}.json')
        assert d['cuda_uuid']==d['visible']==d['gl_uuid'] and d['bf16']
        cards.append(f"|{i}|{d['visible']}|{d['pci']}|{d['egl']}|{d['available_mib']}|通过|")
    table='\n'.join(cards)
    (OUT/'audit_architecture.md').write_text(f"""# R06 架构与数据审计

Gate 0 通过。UTC {cfg['utc']}。仓库起点 `{cfg['repo']}`，工作区原有差异见 `raw/baseline_git.txt`。开工前没有 R06 目录。进程、持久会话和磁盘快照见 `raw/before.log`。本次所有写入均隔离在 Agent/R06，历史结果只读。

## 归档与基线

R05 使用 plans 记录评测计划，recordings 保留逐任务原始 SQLite 和轨迹，results 保存任务及套件 JSON，logs、raw、variants、versions、work 保存日志、环境、配置与复现记录。RETURN.md 首屏给结论、四套件、配对和成本。R05 的 tasks.csv、paired.csv、pair_summary.csv、runs.csv、audit.json、manifest.json 与 reproduce.sh 在本轮由明细 CSV、summary_metrics.json、manifest、checks 和 reproduce_commands.sh 对应，新增 training、weights、src、review。原始完整目录名清单见 checks/gate0.json。
B0_N2 1922、B0_N5 1921、R05 C 1927，分母均为 2000。三组稳定 30 步后的初态哈希逐局匹配数为 {hist['B0_N2']['match_B0_N5']} 和 {hist['R05 C']['match_B0_N5']}。B0_N2 仅有逐局 JSON，后两组每组对照 40 个 SQLite。R05 C 含旧策略，仅供跨代参考。详见 checks/history.json。

## 初始化与执行图

- `{OFFICIAL_MODEL}`，SHA256 `{OFFICIAL_SHA}`。
- `{STATS}`，SHA256 `{OFFICIAL_STATS_SHA}`。归一化固定为官方 min/max。VAE、UMT5、文本、干净观测 latent 与数据文件散列见 checks/cache_hashes.json。仅使用冻结的 Wan VAE 编码观测，不加载裸 Wan DiT。
- 原生 elastic.load_elastic 返回的 parent.video_expert 和 student_action 分别为 1536/6144、512/2048 隐层/FFN，12 头 × 128。loop_mot.virtual_schedule 在两侧都是 `{inds}`（从 0 计）。核心 4–9 轮用四次。源码中轮号只指定共享块与缓存槽，没有独立轮次参数、AdaLN 或归一化偏置。全局 StepCondition 为 32→128→3072，叠加到 6×512 时间调制，与轮次无关，保留原值并冻结。
- 物理深拷贝后双侧各 30 块。自注意力为 Joint Attention，视觉只看当前帧。每层 K 在投影、QK-Norm 与 RoPE 后缓存，V 在投影后缓存。动作拼接同层视觉和自身 KV，文本与本体用独立 cross attention。动作两轮用相同 RoPE、t 和 d。P2 只在第二轮 16–21 加 e₂，22–30 恢复原条件。独立二轮副本沿用对应视觉槽。
- P1 冻结基础块、步长条件、本体编码、输入输出头、VAE 和文本表示。两侧每层自注意力与交叉注意力 q/k/v/o 及 FFN 两个线性层各挂独立 LoRA，rank=alpha=64，A 用 Kaiming，B 为 0，dropout=0.05。动作 FM 对最后一层视觉自注意力 K、V 以外的八个旁路无梯度，保留挂载，以零系数连接末输出供 DDP 完成归约，不引入视频目标。P2 全冻 P1，只训二轮 LoRA、RMSNorm、A_re、B_re、e₂、b₂。

## 示范、坐标与训练

`{RAW}` 的 LeRobot v3.0 四套件均只有 train。40 个任务、1712 条示范、277713 帧。重新读取原始示范，动作、本体、时间戳、episode 边界、prompt ID 与缓存逐项相等。输入清单见 checks/inputs.json、task_inputs.json。训练视频按原存储方向，仿真两路相机各翻转上下及左右，agentview 在左、腕部在右，分别抗锯齿缩放 224²，再水平拼接到 224×448 并映射到 [−1,1]。本体为 xyz、轴角及两指位置，动作是平移、旋转、夹爪 7 维，二者均走官方逐列 min/max，保留原始 ±5 保护限幅。夹爪标签 0/1 归一后 −1/+1，反变换后按 sign(1−2g) 送环境。
示范 FM 使用 elastic.py 的 anchor 约定，d=0，原生 elastic_noise 逐窗口种子生成独立标准正态 ε 与均匀 u，t=1000u，shift=1。x=(1−u)a+uε，目标 ε−a。原生权重 [exp(−2((t−500)/1000)²)−exp(−0.5)]/({fm._weight_norm_const:.12g}+1e−10)。逐样本对 7 维和非 padding Token 取均值，排除补齐空样本。无教师目标、视频损失或附加夹爪损失。推理由 1 向 0 按官方 Euler 表更新，d=1/N，每次规划重置 CPU seed 42，H=32、E=10，不衔接、不路由、不跳层。

|项目|P1|P2|
|---|---|---|
|全局 batch、种子、步数|128，42，13020|128，42，13020|
|峰值 LR → 终值|1e-4 → 1e-6|2e-4 → 2e-6|
|预热与衰减|651 步线性后余弦|同左|
|优化器|fused AdamW，β=(0.9,0.95)，eps=1e-8，wd=0.01，clip=1|同左|
|EMA|min(0.999,(step−1)/(step+9))|同左|
|加速|8 卡 DDP、BF16 AMP、TF32、SDPA、bucket view、非末微步 no_sync|同左|

## 设备与评测

8 张 A800-SXM4-80GB。用户允许显存安全时共享，不结束任何其他作业。空闲量为体检时快照。逐进程 PyTorch 分配上限按启动时空闲显存扣除 5 GiB 计算，每次启动重新采样。详见 checks/health*.json、logs/occupancy.jsonl。
    
|卡|UUID|PCI|EGL|空闲 MiB|CUDA、BF16、GL|
|---|---|---|---|---|---|
{table}

独立评测框架 `{HARNESS}`，版本 `{ver}`，Git `{COMMIT}`，src 校验干净。使用 easywam 环境和已有适配器。每卡 1 常驻服务、4 个并行环境、15 ms、批上限 4，按整任务领取，CUDA Graph 关闭。固定 30 步稳定，控制上限 400/400/400/700。正式每组 40×50，Step 0 为 Long 10×5。
""")
    print('Gate 0 PASS',now())

if __name__=='__main__': main()
