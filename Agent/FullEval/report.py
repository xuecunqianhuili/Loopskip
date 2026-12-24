"""Recompute the local master from all three evidence sources. Never edits parent records."""
import os,sys,hashlib,csv,collections,datetime,time,json
from pathlib import Path
from progress import R,events,iso,update
from evaluator import read,save,sha,plan
SUITES=['libero_spatial','libero_object','libero_goal','libero_10']
LABELS={'j32':'05 · 32/10 · 2 epoch · 4340 · Joint balanced','j8':'8/8 · 10 epoch · 21700 · Joint balanced','act8':'8/8 · 21700 · JointFull 动作单路由','fast8':'8/8 · 21700 · Joint fast'}
def sec(t):
    h,r=divmod(int(round(t)),3600);m,s=divmod(r,60)
    return f'{h:02}:{m:02}:{s:02}'
def atomic(file,string):
    tmp=file.with_suffix('.new'+str(os.getpid()))
    tmp.write_text(string)
    tmp.replace(file)
def publish():
    rec=list(events());data=update();rows=[];remarks=[];verified={};summary=[];running=[];ts=[]
    for n,label in LABELS.items():
        s=data['runs'][n];pl=plan(n)
        w=pl['student_sha256'][:12];j=pl['router_sha256'][:12]
        row=[n+' · '+label+'<br>'+w+' / '+j]
        if s['phase']=='not_started':
            summary.append(row+['—']*4+['未测','—','—','否','未测','—'])
            continue
        count=s['valid'];wins=s['wins'];losses=s['failures']
        totals=[[s['suites'][suite][0],sum(s['suites'][suite][:2])] for suite in SUITES]
        evidence=R/f'raw/{n}_verified.json'
        full=False;verdict='未完成';duration=s['seconds'];rate=s['rate']
        if evidence.exists():
            info=read(evidence);verified[n]=info
            audit=read(R/info['evidence'])
            assert info['success']==wins and info['episodes']==count and info['fail']==losses
            assert audit['total']['hash_match']==count==audit['total']['verified']
            assert info['plan_sha']==sha(R/f'plans/{n}.json')
            assert [info['suites'].get(k,[0,0]) for k in SUITES]==totals
            full=info['complete'];duration=info['duration'];rate=info['throughput']
            if full:
                assert count==2000 and all(k[1]==500 for k in totals) and audit['complete_verified']
                assert info['passed']==(wins>=1970)
                verdict='PASS' if wins>=1970 else 'FAIL'
                src=read(R/'results'/n/'summary.json')
                assert all([src['suites'][k]['successes'],src['suites'][k]['trials']]==v for k,v in zip(SUITES,totals))
            r=[x for x in rec if x.get('name')==n]
            ts+= [min(x['t'] for x in r),max(x['t'] for x in r if x['event'] in ('task_done','released'))]
        else:running.append(n)
        early=R/f'raw/over30_{n}.json'
        if early.exists():
            stamp=read(early)
            remarks.append(f"{n} 在 {stamp['time'][11:19]} 首次记录到 {stamp['stats']['failures']} 个确认失败")
        if not full:
            if losses>=31:verdict='未完成，已无望'
            remarks.append(f'{n} 已确认失败 {losses} 局，剩余 {2000-count} 局'+('，只排空已派任务' if losses>=31 and n not in ['j32','j8'] else ''))
        summary.append(row+[str(a) if full else f'{a}/{b}' for a,b in totals]+[f'{wins}/{count}',f'{wins*100/count:.2f}%' if count else '—',str(wins-1970) if full else '—','是' if full else '否',verdict,sec(duration)])
        rows.append(dict(config=n,student=w,router=j,**{k:f'{v[0]}/{v[1]}' for k,v in zip(SUITES,totals)},success=wins,valid=count,fail=losses,missing=2000-count,delta=(wins-1970 if full else ''),complete=full,verdict=verdict,wall_s=duration,valid_per_h=rate))
    final=(R/'raw/finish').exists() and not running
    passed=any(x['passed'] for x in verified.values())
    title='已达标' if passed else '已完整评测的动态学生均未达标' if final and any(x['complete'] for x in verified.values()) else '仍待验收'
    lines=[title,'','|配置 · EMA / Joint 散列前缀|Spatial|Object|Goal|Long|成功/有效|成功率|成功数 − 1970|完整|达标|实耗|','|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|']
    for r in summary: lines.append('|'+'|'.join(r)+'|')
    lines+=['',f"截至北京时间 {data['beijing'][:19].replace('T',' ')}。完整行每套件分母为 500，未完成行只报已交局，耗时依次为时、分、秒。"]
    if final:
        best=max((x for x in rows if x['complete']),key=lambda t:t['success'])
        lines.append(f"完整评测最高为 **{best['config']}，{best['success']}/2000**，"+('满足整数门槛。' if passed else f"距门槛还差 {1970-best['success']} 局。未测组合没有正式结论。"))
    evidence=None
    if final and (R/'raw/return_check').exists() and (R/'raw/close').exists():
        from return_audit import review
        evidence=review(rows)
        p=evidence['pilot']
        x,y,u,v=rows
        lines+=['',
            f"两项主评测均已跑满。j32 确认失败 {x['fail']} 局，其中 Long 失败 {500-verified['j32']['suites']['libero_10'][0]} 局。j8 确认失败 {y['fail']} 局。两份全量主表、各自 40 份任务 JSON 和 40 个原生 SQLite 复算一致，均无缺局。",
            '',
            "后备组按预先记录的顺序运行。确认失败超过 30 后停止派新任务，已派任务全部跑完。各组均覆盖每套件任务 0–4 的所有 50 个初态，仍各缺任务 5–9 共 1,000 局，不能报正式成绩。",
            '',
            f"- act8 确认失败 {u['fail']} 局，即使余局全胜，最多 {2000-u['fail']}/2,000。",
            f"- fast8 确认失败 {v['fail']} 局，即使余局全胜，最多 {2000-v['fail']}/2,000。",
            '',
            f"**05 快测重叠**　40 个任务的初态 0–4 共 200 局，稳定后哈希逐一相同。原始记录和本次均为 193/200，共胜 {p['11']}、新败 {p['10']}、挽回 {p['01']}、共败 {p['00']}。原 7 败保留在旧记录中。其余 1,800 局本次成功 {x['success']-p['11']-p['01']} 局。两批结果不能逐局择优，也不能把翻转归因于某一个推理因素。"]
    elif remarks:lines+=['','。'.join(remarks)+'。']
    lines+=['','## 计分与执行','',
        '各行从零开始。统一 N=2、固定噪声、种子 42、稳定 30 个空动作，四套件各 10 个任务、每任务官方初态 0–49。前三套件上限 400 步，Long 700 步。环境成功计胜，正常超时计败。同一配置只认原生队列每个三元组首次有效提交。05 开发集的 200 个官方初态、8/8 历史开发初态与本次池有重叠，涉及选型，重新评测不能消除选择偏差。历史局及其失败均原样保留，不作本次补分。',
        '',
        '05 及 8/8 balanced 的动作阈值端点均为 0.08/0.16，fast 为既有的 0.14/0.28。视觉门控阈值 0.12，JointFull 固定视觉 30 层。每次规划按各自时域生成 32 或 8 步、执行 10 或 8 步。使用原有 Joint，两次去噪分别按实际挡位分组。没有训练、调阈值或更换权重。',
        '',
        'easywam，PyTorch 2.11.0+cu128，FP32 权重与 BF16 自动混合精度。vla-evaluation-harness 0.8.1.dev3+ga7d3f9d7f，源码 a7d3f9d7f2be。每张 A800 一个常驻服务、4 个独立环境，按整任务分片，批上限 4，等待上限 15 ms。05 原始评测用单样本 CUDA 图，本次关闭该图以启用动态合批。执行参数按计划冻结，合批构成随各环境进度改变。',
        '',
        '预检每个学生同噪声比较 4 个输入，单样本与混批的执行段命令最大绝对差分别为 0.01099、0.04028。夹爪符号均一致，混批反序还原后差为 0。8/8 有 1 个样本第二步 G3 判断分数从 0.12086 变成 0.11852，跨过 0.12，G4 变 G3。单样本与混批存在数值差异。',
        '',
        '|代号|物理 GPU|起止时间（北京）|均批|有效局/小时|峰值 MiB/卡|初态哈希一致|重复|框架错误/任务重试|','|---|---|---|---:|---:|---:|---:|---:|---:|']
    for n,info in verified.items():
        lines.append(f"|{n}|{','.join(map(str,info['devices']))}|{info['start'][11:19]}–{info['finish'][11:19]}|{info['mean_batch']:.3f}|{info['throughput']:.1f}|{info['peak_mib']:.0f}|{info['hash_match']}/{info['episodes']}|{info['duplicates']}|{info['errors']}/{info['retries']}|")
    lines+=['','各组耗时从首次加载到最后服务排空，包含启动及重试，各组可重叠。吞吐分母用该耗时，分子含正常失败。均批按服务端请求数除以实际批调用次数，峰值取各卡 PyTorch 分配峰值的最大值。']
    if final:lines.append('本轮所有计分任务合计墙钟 '+sec(max(ts)-min(ts))+'，不含先行资料核实和显卡探测。')
    if evidence:
        lines+=['','复核覆盖 120 个原生数据库、6,000 个有效提交，结果与首次审核逐组一致。两项主配置的两步挡位实际出现 '+str(len(verified['j32']['route_counts']))+' 和 '+str(len(verified['j8']['route_counts']))+' 种组合。12 层视觉分别触发 512/35,392 和 3,861/49,172 次规划。']
    for n in running:
        rr=data['runs'][n]
        lines.append(f"\n{n} 正在评测或复核，累计 {rr['rate']:.1f} 局/小时，已记录 {len(rr['errors'])} 个异常。")
    mapping=[read(R/f'raw/smoke_{i}.json') for i in data['smoke']]
    lines+=['',f"物理 3 按 UUID 初始化返回 CUDA 100，单独隔离。物理 7 禁用，发现其对应逻辑 6 后未在该卡创建计算上下文。以下逻辑卡号与物理卡号的对应关系通过矩阵同步、双样本模型前向和双视角 EGL 核验，分别为 "+'、'.join(str(q['visible'])+'→'+str(q['physical']) for q in mapping)+'。以 CUDA 与 EGL UUID 一致为准。首轮并发探测遭驱动锁等待，超时后错峰复检。探测退出码均保留在 logs/，与正式框架错误分开。']
    lines+=['','任务 JSON 与 SQLite 各自汇总，再比较主表。核对每局全套环境步、动作摘要、重规划、夹爪、两步挡位、批记录及稳定后哈希，哈希参照既有 E Ka4 的同编号初态。原始数据位于本目录的 plans/、recordings/、results/、raw/、logs/ 与 verification/。master_table.csv 保存独立汇总，manifest.json 索引散列和审核记录，reproduce.sh 提供只读核查与断点命令。旧作业和断点未改动。','', (R/'history/history.md').read_text().strip(),'']
    if (R/'raw/close').exists() and final:lines+=['本轮于北京时间 13:19:12 结束评测，13:19:34 完成首次审核。仅用于失败计数和停派的后台状态记录进程已在本次复核时关闭。没有待恢复的框架异常或运行中的 FullEval 进程。','']
    manifest=dict(updated=data['beijing'],phase=title,configs=read(R/'history/eligibility.json'),runs=verified,devices=mapping,
      sources={k:(R/f'raw/{k}.head').read_text().strip() for k in ['harness','base','parent']},
      files={str(p.relative_to(R)):sha(p) for p in sorted([*R.glob('*.py'),*R.glob('*.sh'),*R.glob('plans/*.json'),R/'PLAN.md',R/'raw/weights.sha256',R/'raw/plan.sha256',R/'history/history.md',R/'raw/pre32.json',R/'raw/pre8.json'])})
    if evidence:manifest['return_audit']=evidence
    save(R/'manifest.json',manifest)
    file=R/'master_table.csv'
    with file.with_suffix('.tmp').open('w') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
    file.with_suffix('.tmp').replace(file)
    atomic(R/'RETURN.md','\n'.join(lines))
    print(title,data['beijing'])
if __name__=='__main__':publish()
