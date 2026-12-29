from pathlib import Path
import json,os,hashlib,fcntl,shutil
h=Path(__file__).resolve().parent
b=h.parents[1]; a=b.parent/'R13A'; ra=b.parent/'R19A'; rb=b.parent/'R19B'
g=b/'robocasa_gr1'; t=b/'robotwin'; e=g/'official_e_fp32'; r=t/'recovery'
def get(p):return json.loads(p.read_bytes())
def atom(p,v):
 if not isinstance(v,str):v=json.dumps(v,indent=1,ensure_ascii=False)+'\n'
 q=p.with_name('.closeout-'+p.name)
 with q.open('w')as f:f.write(v);f.flush();os.fsync(f.fileno())
 os.replace(q,p)
iv=get(h/'inventory.json');snap=get(h/'final_gpu.json');before=get(h/'before_gpu.json')
assert not snap['processes'] and not snap['r13_mib']
assert get(e/'run/baseline.json')['stage']==get(r/'run/eval.json')['stage']=='PAUSED'
assert all(Path(p).read_text().startswith('R13 closeout by user')for p in iv['holds'])
locks=[]
for d in (b/'shared',g,t,e,r):
 for p in (d/'run').glob('*.lock'):
  with p.open('rb') as f:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
  locks.append(str(p))
atom(h/'released_locks.json',dict(at=snap['beijing'],unheld=locks))
f_id=get(g/'run/eval_F.json')['sig'];e_id=get(e/'run/eval_E.json')['sig'];t_id=get(r/'run/eval_F.json')['sig']
old_e=next(k for k in iv['evaluations']if k.startswith('8e3fd'));old_t=next(k for k in iv['evaluations']if k.startswith('e5c38'))
gr=iv['evaluations'][e_id]
assert gr['count']==264 and iv['evaluations'][t_id]['count']==0
v=get(ra/'gr1_render/verified.json')
assert v['closed_by_owner'] and v['verified']==264 and len(v['missing'])==936
assert hashlib.sha256(Path(v['partial_path']).read_bytes()).hexdigest()==v['partial_sha256']
for d in (g,t):
 with (d/'logs/updates.jsonl').open()as f:
  ids=[json.loads(l)['global_step']for l in f]
 assert ids==list(range(1,10851))
 assert get(rb/d.name/'checks/switch.json')['status']=='PASS'
for d in (g,t,b):
 old=get(h/'paused_original'/d.relative_to(b)/'STATUS.json')
 old.update(stage='PAUSED',beijing=snap['beijing'],auto_resume=False,active_workers=0,active_gpu_mib=0,
     reason='user_requested_closeout',handoff=str(b/'RETURN.md'),last_live_status=str(h/'paused_original'/d.relative_to(b)/'STATUS.json'),
     closeout=dict(training='COMPLETE',GR1_E_committed=264,GR1_F_legacy_complete=1200,Twin_F_committed=0,
       holds=iv['holds'],gpu_snapshot=str(h/'final_gpu.json'),active_pids=[]))
 for k in ('gpu','processes','r14c','sidejob','ahead_job','job','gpu_eligible','waiting','waiting_for','eta_s','blocker'):
  old.pop(k,None)
 if d==b:
  old['domains']={d0.name:get(d0/'STATUS.json') for d0 in (g,t)}
 atom(d/'STATUS.json',old)
now=snap['beijing'][:19].replace('T',' ')
txt=f"""# R13 收尾与 R19 交接

北京时间 {now}。**R13 已退出，自动恢复已关闭，GPU 占用 0 MiB。** 只保留结果、断点、环境与诊断。以此页和两个私有控制器的 PAUSED 回执为准。旧报告内 PID、ETA、启动建议均为历史记录。不要重开 R13 的总控、训练或原评测入口。

## 工作完成度

|工作|已完成|未完成与归属|
|---|---|---|
|R13A 官方 E 适配|两域静态路径接入，32 局工程验收。Twin 历史版通过，GR1 旧 EGL 出现原始像素漂移|工程局不计分，未运行正式矩阵|
|R13B 两域 F|分别通过 G0–G4，正式更新日志各连续 1–10,850 步，终点 EMA 合并、原配统计与加载回执保留|原训练预算已结束，延训归 R19B|
|GR1 F10850，旧渲染|1,200/1,200，622 成功，51.83%|单列历史绝对结果。新渲染下 F10850 需重新评测|
|GR1 官方 E，RGBA32F|264/1,200 已提交，272 个初态已绑定|936 局交给 R19A，含已绑定但未提交的 8 局|
|RoboTwin F10850，修复签名|正式 0/10,000。clean 连跑 5 局，另一遍前 4 局的 471 步、21 次规划一致|第 4 局后已中断，恢复至第 5 局尚未通过。randomized 验收、正式场景与计分尚缺|
|RoboTwin 官方 E|布局 50 任务 × 2 模式 × 100 有效序号|无正式场景或固定子集成绩，交 R19A|

旧 GR1 E 的 106 局和旧 Twin F 的 283 局原地封存。旧 E 在 003-001 出现透明渲染漂移。旧 Twin 在 000-004 同一物理初态生成了不同指令。两者均不能填进新协议，禁止用自检计算成功率。没有同协议全量 E/F 配对结论。

## 停机与资源

两个控制器通过自身 stop 文件退出。北京时间 22:28:03 Twin F 暂停，22:28:05 GR1 E 暂停。已完成的逐局文件按签名原子提交，进行中的工作以最后提交为界。没有删除模型、数据、缓存或场景。R13 仿真和策略进程、私有控制器、两域监控、前缀复核与共享 live13 均已退出。{len(locks)} 个运行锁文件已查无持有者，含 8 个 GPU 锁。保留 9 个停机标记。未查到 R13 的用户 crontab、systemd 定时器、tmux 或 screen 常驻会话。atq 工具不可用。未操作其他用户或 R19 的控制器。

按 NVML 去重统计计算与图形进程，22:28:03 暂停前快照为 **{before['r13_mib']:,} MiB**，最终为 0，释放 **{before['r13_mib']/1024:.2f} GiB**。GPU 1 释放 5,259 MiB，GPU 5 释放 3,516 MiB。此前 22:27:58 和 22:28:00 已因显存压力退让的服务未重复计入。共享作业会改变全卡余量，以下是收尾瞬时读数。

|GPU|释放 MiB|剩余 MiB|
|---|---:|---:|
"""
for x,y in zip(before['gpu'],snap['gpu']):txt+=f"|{y['id']}|{x['own_mib']:,}|{y['free_mib']:,}|\n"
txt+=f"""
- 收尾目录 §{h}§。进程、UUID 和逐卡明细在 §{h}/before_gpu.json§、§{h}/final_gpu.json§。调度与锁记录在 §{h}/schedulers.txt§、§{h}/released_locks.json§。
- §{h}/inventory.json§ 记录签名、停机标记、逐任务前缀和未提交键。§{h}/SHA256SUMS§ 含 {iv['files']:,} 个重要文件的实算摘要，覆盖两域官方 E、统计量、合并权重、全部现存断点、计划和逐局记录。保留原数据及缓存，收尾未重读全部视频。原始报告和状态快照保存在 §{h}/before/§、§{h}/paused_original/§。
- 两项当前回执为 §{e}/run/baseline.json§ 和 §{r}/run/eval.json§。原始服务日志分别在 §{e}/logs/controller.log§ 和 §{r}/logs/controller.log§。

## R19A 接续官方 E

### GR1

R19A 已独立验签 264 条。§{ra}/gr1_render/verified.json§ 的 closed_by_owner 为 true。§{ra}/gr1_render/partial-F60.jsonl§ 的 SHA256 为 §{v['partial_sha256']}§。§{ra}/src/recovery19.py§ 要求 R13 原控制器保持 PAUSED。§{ra}/src/tick.py§ 已支持这条 E-F60 的缺口接管。按 §{ra}/results/robocasa_gr1/coverage_live.json§ 补齐 936 个缺失键，新增结果写在 R19A。E-F60 表示官方 E 的全深 N=2 推理路径。

保留 seed 0 原生 reset 顺序、动作噪声 42、H32、每次执行最多 12 步、29 维连续控制、每任务 50 局、720 步内任一步成功。复用星标协议文件内的准入设备和 RGBA32F 中间缓冲。已绑定未提交的键为 §{', '.join(gr['bound_only'])}§，恢复时必须再核对原场景。

- 协议与诊断 §{ra}/handoff/robocasa_gr1.protocol.json§、§{ra}/gr1_render/RENDER.md§、§{a}/review/render_issue.json§、§{g}/review/gr1_scene_003_001.md§、§{g}/checks/scene_audit/003-001.json§。
- 实现和证据 §{e}/eval/precision.py§、§{e}/checks/incident_recovery.json§、§{e}/plans/native_reset_keys.json§、§{e}/plans/eval/{e_id}/manifest.json§。
- 场景库 §{gr['scene_bank']}§。保留逐局 §{gr['result_path']}§。
- 隔离旧 E §{g}/results/{old_e}/C§。旧 F 汇总 §{g}/results/{f_id}/report.json§，逐局 §{g}/results/{f_id}/C§。

### RoboTwin 固定子集

§{ra}/handoff/robotwin.protocol.json§ 当前 PENDING。§{ra}/robotwin/protocol.py§ 目前只导入已验签正式前缀，无法自行生成场景。R13 已停且正式库为空，单独运行导入命令不会产生子集。R19B 的独立 F10850 目录也不会回写这个库。

1. 先在 R19A 内固定任务、模式和有效序号清单，记录清单哈希和版本。本轮没有指定子集规模，尚未生成。以 §{r}/plans/eval/{t_id}/layout.json§ 为序号与限步依据。原版清单 §{r}/plans/eval/{t_id}/manifest.json§，正式场景库 §{iv['evaluations'][t_id]['scene_bank']}§。
2. 后续经授权由 R19A 实现独立的无策略场景生成入口或接收同协议的唯一可信场景源，并为新来源单独签名。参照 §{r}/eval_lease/native_twin.py§ 的 _candidate、_loop、§{r}/eval_lease/protocol.py§ 的 validate_scene 和 §{ra}/robotwin/simulator.py§。§{r}/diag/native_prefix.py§ 仅为旧故障的单任务诊断。禁止将它当作正式生成器。
3. 每个任务和模式从 4300000 按原生顺序推进，保留专家可解筛选、拒绝序列与重新建场。描述生成器独享 Random(42)，原生 NumPy 选 unseen，描述池大小仍为 100。即使只取部分序号，也从头重建到目标位置，保持动作噪声 42 独立。冻结实际种子、指令、物理初态、三路 RGB、14 维关节、随机状态和链式摘要。禁止按模型结果选择或更换场景。
4. 对 clean 和 randomized 重过连续与非空前缀恢复，逐项比较。通过后发布不可变清单与前缀头，所有 E/F 路径读取同一版。子集单列，不能作为全量成绩。现有导入器固定读取 R13 的门禁和 full，换源须在 R19A 改接、验签，不得伪造 R13 门禁。

原始证据在 §{r}/checks/eval/{t_id}§、§{r}/logs/prefix_audit.log§、§{r}/review/official_scene_source.json§、§{t}/review/instruction_drift.md§、§{t}/review/text_diag/README.md§。旧 283 条位于 §{t}/results/{old_t}/C§。R19A 接口说明 §{ra}/robotwin/README.md§。

## R19B 接续训练与 F10850

各域从本域 E 初始化。24 个动作核心注意力投影共享 48 个 FP32 因子，rank 和 alpha 均为 32，共 1,572,864 个 LoRA 参数。训练种子 42，GBS 128，终点各用 1,388,800 个不同窗口。两域 checks/switch.json 已指向下列完整断点，status 为 PASS，effective 为 10,850，cursor 为 1,388,800。原始训练定义在 §{b}/shared/review/recipe.md§，训练与导出源码在 §{b}/shared/src§。

|域|示范|总窗口|计划有效未来配对|等效 epoch|λ|
|---|---:|---:|---:|---:|---:|
|GR1|24,000|6,020,058|1,322,402|0.230695|0.0064260751|
|Twin|27,500|6,075,103|1,238,230|0.228605|0.0258473293|

使用 update_10850.pt 配合原版 E 恢复在线 LoRA、预测头、EMA、两套 AdamW 状态、调度、每 rank RNG、样本游标与训练签名。保留完整步 100、6,510、10,500、10,850 和 6 个 EMA 里程碑。EMA 文件仅供提取因子，merged 与原统计量用于部署。R13B 固定终点已经完成，延长训练使用 R19B 的独立计划和学习率日程。

R19B 的入口说明见 §{rb}/RUNBOOK.md§，接续逻辑见 §{rb}/src/train19.py§、§{rb}/src/eval19.py§、§{rb}/eval/dispatch.py§。GR1 在 A 的新渲染协议上做冷启动复核并重评 F10850。Twin 续接修复版协议，旧正式可继承数为零。先与 A 锁定相同场景来源，再进行配对。仅在键与协议全量一致后报告配对结果。

"""
for d,wd,cn in [(g,'robocasa_gr1','GR1'),(t,'robotwin50','RoboTwin')]:
 name=d.name;data=iv['training'][name];w=a/'weights'/wd/'LoopedWAM-E'
 txt+=f"### {cn} 资产\n\n"
 items=[('官方 E',w/'policy.pt'),('官方统计',w/'dataset_stats.json'),('在线完整断点',d/'checkpoints/update_10850.pt'),('EMA',d/'checkpoints/ema_10850.pt'),('断点指针',d/'checkpoints/latest.json'),('部署权重',d/'weights/F10850_merged.pt'),('部署统计',d/'weights/dataset_stats.json'),('合并回执',d/'checks/merge.json'),('训练门禁和断点回读',d/'checks'),('更新日志',d/'logs/updates.jsonl'),('索引',d/'plans/index.json'),('抽样计划',d/'plans/schedule.json'),('抽样位置',d/'plans/windows.npy'),('语言计划',d/'plans/text.json'),('原数据与向量',d/'data'),('帧、语言和视觉缓存',d/'cache'),('数据审计',d/'review'/('DATA.md' if d==t else 'gr1_data.md')),('R19B 导入回执',rb/name/'checks/switch.json'),('R19B 评测目录',rb/name/'eval/F10850')]
 for label,p in items:
  assert p.exists(),p
  txt+=f"- {label} §{p}§\n"
 txt+=f"\n合并文件 SHA256 为 §{data['merged']}§。数据版本为 §{data['plan']['revision']}§。\n\n"
txt+=f"""### 共享依赖

- RoboTwin 原示范 §/home/shared/RoboSIM/RoboTwin/robotwin2.0§，clean 和 randomized 的训练分层依据及局限见上述 DATA.md。GR1 数据 §{g}/data/ea7ac0b68f87da62f1e726771bba0fe74300802f§。
- R13A 历史报告 §{a}/RETURN.md§，模拟器及版本 §{a}/vendor§、§{a}/env§、§{a}/checks/devices.json§。R13A 环境和原版权重保留只读。
- LoopedWAM §{b.parents[1]}/third_git/LoopedWAM§，代码 51aac2536c4857275a66f0229ad02a1351a5c341，模型 79fd79721b80dead1a38fca88183164d81d02d54。Wan VAE、UMT5 与 tokenizer 位于 §{b.parents[1]}/checkpoints/Wan2.1-T2V-1.3B§。
- 双框架入口 §{b}/shared/accel§、§/home/shared/RoboSIM/vla-evaluation-harness§。同域全深部署固定 B1、Kv=Ka=4、N=2。切换模型、硬件或路径重新构图验证。独立多环境共享模型只有历史日志排队模拟，未部署。

## 恢复命令和边界

**本次没有执行以下恢复命令。** 收尾后保留 R13 停机标记和 PID 历史。不要执行 R13B 的 resume both、train 或 live13.py。以下第一组为文件查询，不唤醒服务。

§§§bash
cat {b}/STATUS.json
cat {e}/run/baseline.json
cat {r}/run/eval.json
cat {ra}/handoff/robotwin.protocol.json
{ra}/reproduce_commands.sh inspect
{rb}/reproduce_commands.sh status
§§§

下列两条分别为 R19A 和 R19B 既有队列的恢复命令。仅供后续负责人获得授权后按需单独执行。先查 STATUS 和唯一锁，控制器已在运行时无需重复执行。A 命令可能唤醒整个 A 队列，B 命令可能启动两域训练及评测，均非单一任务命令。R13 不应同时启动。

§§§bash
{ra}/reproduce_commands.sh resume
{rb}/reproduce_commands.sh resume
§§§

下列命令供后续负责人核查交接。第一条会更新 R19A 的前缀交接文件，依赖已验签场景源。第二条检查 R19B 两域评测入口。第三条按清单只读校验原始资产，涉及大文件。

§§§bash
cd {ra}/robotwin
/home/jmguo/miniconda3/envs/loopskip/bin/python -B protocol.py
{rb}/reproduce_commands.sh inspect both
sha256sum --check --quiet {h}/SHA256SUMS
§§§
"""
txt=txt.replace('§',chr(96)).replace('复用星标协议','复用交接协议')
for d in (g,t):
 old=h/'paused_original'/d.name/'RETURN.md'
 atom(d/'RETURN.md',f'# {d.name} · R13 已收尾\n\n训练 10,850 步已完成。评测与自动调度均已暂停，R13 不再恢复。\n\n[最终交接](../RETURN.md) · [原报告]({os.path.relpath(old,d)}) · [状态](STATUS.json)\n\n原报告中的启动建议和 PID 为历史记录。恢复由 R19 独立总控负责。\n')
atom(h/'RETURN.md',txt)
atom(b/'RETURN.md',txt)
print('handoff',b/'RETURN.md',len(txt),'chars',len(locks),'locks',now)
