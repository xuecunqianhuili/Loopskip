from base19 import *
initial=read(CONTROL/'initial.json')
a=['# R19B v2 离线续训首报','', '首批资源快照 '+initial['time']+'。R13B/RETURN.md 和两个域的 STATUS.json 已标记收尾，现场无 R13 训练、编码或锁。R13A/RETURN.md 的接入历史只用于核实底座。旧 B 总控和预取已退出，v1 有效增量为零，旧自动跟进已停用。见 control/retired.json。','',
'|域|已更新|已消费 / 窗口|累计轮数|1、2、3 轮累计步|余更新|余主窗口（整批）|',
'|---|---:|---:|---:|---|---:|---:|']
b=[]
for d in DOMAINS:
 p=B/d; s=read(p/'checks/switch.json'); w=read(p/'plans/schedule.json'); c=w['coverage'][str(SWITCH)];h=s['contract']['contract']
 x=w['steps']-SWITCH
 a.append(f"|{d}|{s['effective']:,}|{s['cursor']:,} / {s['windows']:,}|{c['epochs']:.7f}|{' / '.join(map(str,w['milestones']))}|{x:,}|{128*x:,}|")
 files={'policy':Path(h['base'])/'policy.pt','stats':Path(h['base'])/'dataset_stats.json','index':p/'plans/index.json','raw':p/'plans/windows.npy','cursors':p/'plans/cursors.npy','plan':p/'plans/schedule.json','VAE':OLD.parent/'R13A/review/wan.sha256','calibration':OLD/d/'checks/calibration.json','scale':OLD/d/'checks/scale.json','original_log':OLD/d/'logs/updates.jsonl','old_schedule':OLD/d/'plans/schedule.json','cache_audit':p/'plans/legacy_text_audit.json','online':Path(s['origin']),'merge_check':OLD/d/'weights/F10850_merged.pt','text':p/'plans/text.json'}
 hashes=dict(policy=s['policy'],stats=s['stats'],index=w['index'],raw=w['sha256']['windows.npy'],cursors=w['sha256']['cursors.npy'],original_log=w['prefix']['logs_sha256'],online=s['latest']['sha256'],merge_check=s['F10850'])
 write(p/'checks/assets.json',dict(domain=d,revision=s['revision'],original=h,items={k:dict(path=str(v.resolve()),sha256=hashes.get(k) or sha(v)) for k,v in files.items()},cursor=c,vae_signature=s['signature'],lambda_value=s['lambda_value'],training_plan=w['milestones'],R13B_epoch=s['cursor']/s['windows'],EMA=s['EMA'],old_rng=s['rng'],opt=s['optimizers'],LoRA=s['LoRA'],head=s['head']),True)
 b += [f'## {d}', '',f"- 完整在线断点 `{s['origin']}`，SHA-256 `{s['latest']['sha256']}`。前一可信步 10500。权重和优化器均从在线断点恢复。",f"- 数据版本 `{s['revision']}`，H/E 为 32/{w['E']}。前缀实际覆盖 {c['episodes']:,} 条轨迹、{c['unique']:,} 个唯一窗口，重复率 {c['repeat_fraction']:.3%}。下一批起点为零基 {s['cursor']:,}。{len(c['cursor'])} 个分层游标按 plans/schedule.json 的 stratum_order 排列，逐层值见 [assets.json]({d}/checks/assets.json) 的 cursor.cursor。",f"- 原底座 `{h['base']}/policy.pt`，SHA-256 `{s['policy']}`。同目录统计量、VAE、索引、标签、代码和日志签名见 assets.json 与 checks/switch.json。离线动作核对见 [switch_action.json]({d}/checks/switch_action.json)。",f"- 预取 PID {read(p/'run/decode.json')['pid']}。单卡启动最低预留 11000 MiB，含分时 VAE，旧双卡微批 8 的实测整卡进程峰值 {7546 if d=='robocasa_gr1' else 7616} MiB。", '']
a+=['','GBS 128。两域切换点 LoRA 与头的 LR 分别为 5e-6 和 3e-5，首批为 5.04e-6 和 3.024e-5。仅在 10850 之后过渡一次，11350 达到 2.5e-5 和 1.5e-4，随后单次余弦回到切换值。每 500 步保存并滚动保留近两个常规完整断点与 EMA，三个里程碑永久保留。无独立开发集，固定训练探针仅用于数值检查。','',*b,'## 首批调度','', '先启动 GR1 双卡恢复自检，PID 2781743，卡 1、2，VAE 在首卡分时运行。同步在卡 3 启动 RoboTwin 新增指令编码，PID 2781745，常驻模式需求 14500 MiB。首批签名就绪后启动 RoboTwin 训练。启动记录见 logs/launch.log。后续实时进度见 STATUS.json，启动不计有效更新。','','|物理卡|UUID|余 MiB|当时计算 PID|共同锁持有 PID|','|---|---|---:|---|---|']
for g in initial['rows']:a.append(f"|{g['id']}|{g['uuid']}|{g['free_mib']}|{', '.join(str(z[0]) for z in g['jobs'])}|{g['r19'] or '—'}|")
a+=['','卡 0 有 A 进程的图形上下文，卡 6、7 已由 A 持锁。进程树和各进程分配见 control/initial.json 与 control/occupants.txt。本轮只做离线续训、合并和重载，无闭环成功率结果。']
(B/'R13_HANDOFF.md').write_text('\n'.join(a)+'\n')
