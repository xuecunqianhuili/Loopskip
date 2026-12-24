"""Generate the second R08-B report using validated result tables only. No GPU or model imports."""
import os,csv,json,math,datetime,statistics,fcntl,hashlib,sys
from pathlib import Path as P
from guard import read,atomic,digest,ROOT,now

def check(ok,msg):
    if not ok:raise ValueError(msg)
def nz(n):return ('+' if n>0 else '')+str(n)
def delta(x):return nz(int(x))
def signed(x):return f'{float(x):+.2f}' if float(x) else '0.00'
def ci(r):return f"[{float(r['ci95_lo_pp']):.2f}, {float(r['ci95_hi_pp']):.2f}]"
def pair(p):return p.replace('-','−')
def wl(r):return f"{r['W']}/{r['L']}"
def pct(r,k):return f"{float(r[k]):.2f}%"
def fmt(r,k):return f"{float(r[k]):.2f}"
def tmin(r,k):return f"{float(r[k])/60:.2f}"
def lat(r,k):return fmt(r,k+'_ms_p50')+'/'+fmt(r,k+'_ms_p95')
def table(out,labels,rows):
    def emit(cells):
        cells=list(cells)
        check(len(cells)==len(labels),(labels,cells))
        out.append('| '+' | '.join(str(z).replace('|','\\|') for z in cells)+' |')
    emit(labels);emit(['---']*len(labels))
    for r in rows:emit(r)
    out.append('')
def render():
    check(P.cwd()==ROOT and not os.environ.get('CUDA_VISIBLE_DEVICES'),'OUT CPU only')
    lock=open('runtime/report_b4.lock','a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state=read('STATUS.json')
    done=state['state']=='COMPLETE'
    valid=read('checks/b4_validation.json')
    check(valid['passed'] and valid['status']=='PASS' and valid['episodes']==state['valid']==34000,'B4 incomplete')
    check(valid['configs']==17 and valid['waves']==8500 and valid['g3_compared']==1904,'gates')
    if done:
        final=read('checks/final_validation.json')
        check(final['passed'] and final['status']=='PASS' and final['raw_sha256']==valid['raw_sha256'],'final validation')
    meta=final if done else valid
    def get(k):
        p=P('recordings' if k=='changes' else 'results')/(k+'.csv')
        check(digest(p)==meta['tables'][k]['sha256'],str(p)+' changed')
        with p.open(newline='') as f:rows=list(csv.DictReader(f))
        check(len(rows)==meta['tables'][k]['rows'],k)
        return rows
    score={x['id']:x for x in get('summary')}
    cost={x['id']:x for x in get('latency')}
    suites={(x['id'],x['suite']):x for x in get('per_suite')}
    tasks={(x['id'],x['suite'],int(x['task_id'])):x for x in get('per_task')}
    c={(r['pair'],r['scope']):r for r in get('paired')}
    inter={r['scope']:r for r in get('interaction')}
    changes=get('changes')
    order=list(score)
    primary=['A2-A3','A5-A6','V2-VC','M2-A4']
    pairs=[label for label,scope in c if scope=='all']
    win=max(int(r['success']) for r in score.values())
    winners=[k for k in order if int(score[k]['success'])==win]
    check(winners==['A5','A7'] and all(score[k]['vision']==score[k]['action']=='E' for k in winners),'ranking')
    check(all(float(c[p,s]['holm_p'])==1 for p in primary for s in ('all','long')),'Holm')
    check(all(read('checks/'+k+'/structure.json')['shared_condition']=='identical' for k in ['M1','M2','M3']),'shared module')
    def net(p,s='all'):return delta(c[p,s]['net'])
    def spread(p):return '、'.join(net(p,s) for s in ('spatial','object','goal','long'))
    def both(p):return f"全量 {net(p)} 局，Long {net(p,'long')} 局"
    def vs(p):
        r=c[p,'all']
        return f"挽回 {r['W']} 局，新增失败 {r['L']} 局，净胜 {net(p)} 局（{signed(r['delta_pp'])} 个百分点）"
    out=['# LooSkip R08-B｜32 步预测、执行 10 步的固定路径评测','',
         f"1. **把额外动作计算放在去噪前期，两对比较的全量成绩都略高。** 两步去噪的 A2−A3 为{both('A2-A3')}。五步去噪的 A5−A6 为{both('A5-A6')}。两对的 95% 区间均覆盖零，尚不能确定前期更好。",
         f"2. **五轮视觉方案中，动作第 4 轮改读视觉第 5 轮的 V2 在 Long 得分最高。** 保持五轮视觉和末端块不变，只把第 4 轮动作的读取从视觉 4 换成 5，V2−VC 为{both('V2-VC')}。只加第五轮并经末端块传递的 VC−A4 为{both('VC-A4')}。合并两步后，V2−A4 为{both('V2-A4')}，没有提高总体成功数。",
         f"3. **保留官方动作侧，换用 P1 视觉侧，M2 相对 A4 {vs('M2-A4')}。** Long 挽回 {c['M2-A4','long']['W']} 局，新增失败 {c['M2-A4','long']['L']} 局。现有结果无法确认混塔能稳定保留双方优势。",
         '',f"**{'、'.join(winners)} 并列全体第一，也并列双塔原生共享组第一**，各 {win:,}/2,000（{100*win/2000:.2f}%），比 A4 多 {win-int(score['A4']['success'])} 局，比 M1 多 {win-int(score['M1']['success'])} 局。距阶段目标 1,950 还差 {1950-win} 局，距最终目标 1,970 还差 {1970-win} 局。8 项预设检验的 Holm 校正 p 均为 1，排名不能证明可重复的优势。",'']
    if done:
        out+=['**验收状态**　34,000 局与独占 B1 微基准均已完成，[最终复核](checks/final_validation.json) 通过。','']
    else:
        out+=['**交付状态**　正式 B4 已完成 17/17 组、34,000/34,000 局，[闭环独立复核](checks/b4_validation.json) 通过。B1 仍在等待独占 GPU，综合验收尚未完成。B1 只用于计时，不影响本报告的成功数或配对。运行状态见 [STATUS.json](STATUS.json)。','']
    out+=['## 全部 17 组正式结果','',
         '每套件 500 局。E 表示官方 LoopedWAM-E，P 表示 R06 P1 的 30 个独立块。A4、V0、M0 共用同一组成绩。Ka 从高噪到低噪排列，读取列依次列出各步动作核心读到的视觉轮次，×N 表示每步相同。Δ 为净胜局数，差距为目标减成功数。有效时间按正式提交波次的运行区间并集计算。','']
    rows=[]
    for i,r in score.items():
        a=cost[i];reads=r['read'].split('/')
        mapping=reads[0]+'×'+r['N'] if len(set(reads))==1 else r['read']
        rows.append([i,r['vision']+'/'+r['action'],r['kv'],r['ka'],r['N'],r['d'],mapping,*[r[k] for k in ('spatial','object','goal','long','success')],pct(r,'pct'),delta(r['net_A4']),delta(r['net_M1']),fmt(a,'b4_ms_p50'),tmin(a,'active_s'),r['gap_1950']+'/'+r['gap_1970']])
    table(out,'ID 视/动 Kv Ka N d 读取 Spatial Object Goal Long 总成功 成功率 ΔA4 ΔM1 B4中位ms 有效分钟 距1950/1970'.split(),rows)
    out+=['### 如何理解相同总分','',
          f"- **A5 和 A7** 相对 A4 的 Spatial、Object、Goal、Long 净变化依次为 {spread('A5-A4')} 和 {spread('A7-A4')}。两者的净收益都来自前两个套件。相比 A7，A5 每次规划少执行 {int(score['A7']['action_blocks'])-int(score['A5']['action_blocks'])} 个动作块，实测有效时间少 {((float(cost['A7']['active_s'])-float(cost['A5']['active_s']))/60):.2f} 分钟。A7 在 Long 多完成 {int(score['A7']['long'])-int(score['A5']['long'])} 局。",
          f"- **A0 和 A1** 同为 {int(score['A1']['success']):,} 局，A1−A0 的 W/L 为 {wl(c['A1-A0','all'])}。A1 在四套件的净变化为 {spread('A1-A0')}。A1 的有效时间最短，每 2,000 局 {tmin(cost['A1'],'active_s')} 分钟。",
          f"- **A2 对 A3** 的四套件净变化为 {spread('A2-A3')}，Goal 抵消了大部分 Long 增益。两组每个请求均执行 48 个动作块。A5 与 A6 均为 126 个。Ka 从 4 变成 2 时，原生 late alignment 把核心读序由 1234 改为 34。比较同时改变了动作深度和视觉读取，不能解释成纯深度效应。",'',
          '## 配对结果','',
          '对每个候选 X 和对照 Y，先验证两边的任务、初态、稳定状态哈希一一对应。W 为 X 独胜，L 为 Y 独胜，净胜 W−L 等于双方成功数之差。全量分母 2,000，Long 分母 500。下表的“双方”按 X/Y 排列，“双成/双败”为两者均成功或均失败的局数。差值和区间以百分点计。','']
    def paired_rows(labels):
        for p in labels:
            for s in ('all','long'):
                r=c[p,s]
                yield [pair(p),'全量' if s=='all' else 'Long',r['candidate']+'/'+r['control'],pct(r,'candidate_pct')+'/'+pct(r,'control_pct'),r['both_success']+'/'+r['both_failure'],wl(r),delta(r['net']),signed(r['delta_pp']),ci(r),f"{float(r['p']):.5f}",f"{float(r['holm_p']):.4f}" if r['holm_p'] else '—']
    labels='比较 范围 双方成功 双方成功率 双成/双败 W/L 净胜 差值 95%区间 原始p Holm校正p'.split()
    table(out,labels,paired_rows(primary))
    out+=['用双侧精确 McNemar 检验计算 p，若 W+L=0 则 p=1。仅以上 8 项构成预设 Holm 校正族。95% 配对区间在各任务内成对重采样 50 个初态，种子 42，重复 10,000 次，采用百分位数法。区间以这 40 个任务为条件，未作多重校正，也不反映新任务或新硬件带来的不确定性。未检出差异并不能证明两者等效。','',
          '### 视觉增深和专家互换','',
          f"VC 保持 1234 核心读序，末端块接收第五轮输出。V1、V2、V3 同为五轮视觉，读序分别为 2345、1235、1245。相对 VC，其全量净变化依次为 {net('V1-VC')}、{net('V2-VC')}、{net('V3-VC')} 局。V2−VC 在四套件分别为 {spread('V2-VC')}。V4 同时改为六轮视觉与 1246 读序，相对 A4 净变化 {net('V4-A4')} 局，无法单独归因于第六轮。",
          '',f"M2−A4 的四套件净变化为 {spread('M2-A4')}。M1−A4 为 {spread('M1-A4')}，M3−A4 为 {spread('M3-A4')}。两套权重的共享条件模块逐项一致，来源记录见 [M2 结构核验](checks/M2/structure.json)。P1 的每个塔保留 30 个独立块，混塔不能归为双塔全共享。混塔得失也无法单独证明步长条件 d 存在错配。",'',
          '双塔交互按每个初态的成功指示量计算 M1−M2−M3+A4，再求均值。交互不使用两模型 McNemar 检验。','']
    table(out,['范围','分母','均值','百分点','95% 区间'],[['全量' if s=='all' else 'Long',r['n'],r['mean'],signed(r['delta_pp']),ci(r)] for s,r in inter.items()])
    out+=['### Long 分解','',
          '以下按官方零基任务 ID，三项各 50 局，其余七项共 350 局。单元格均为 W/L。','']
    for tid in (4,6,8):out.append('- ID '+str(tid)+'　'+chr(96)+tasks['A4','long',tid]['task_name']+chr(96))
    out.append('')
    table(out,['比较','ID 4','ID 6','ID 8','三项合计','其余七项','Long 合计'],[[pair(p)]+[wl(c[p,s]) for s in ('long/4','long/6','long/8','long/468','long/other','long')] for p in primary+['VC-A4','V2-A4','A5-A4','A7-A4','M1-A4','M3-A4']])
    out+=[f"V2−VC 在三项合计 {net('V2-VC','long/468')} 局，其他七项 {net('V2-VC','long/other')} 局。M2−A4 则分别为 {net('M2-A4','long/468')} 和 {net('M2-A4','long/other')} 局。只看这三项会高估 V2 的普遍收益，也会误判 M2 的 Long 净变化。所有任务均使用同一静态路径。",'',
          '<details>','<summary>展开其余 37 组探索性比较的全量与 Long 明细</summary>','']
    table(out,labels,paired_rows([p for p in pairs if p not in primary]))
    out+=['</details>','',f"[全部配对](results/paired.csv) 覆盖 {len(pairs)} 个有向比较及每个比较的 47 个范围。[逐局挽回和新败](recordings/changes.csv) 共 {len(changes):,} 行，列出每组相对 A4、M1 的变化和动作哈希。按配置、wave、slot 可定位到 results/配置编号/episodes.jsonl 及对应的波次提交。另见 [套件明细](results/per_suite.csv)、[40 任务明细](results/per_task.csv) 与 [交互差](results/interaction.csv)。",'']
    metrics=lambda k:[float(r[k]) for r in cost.values()]
    active=metrics('active_s');wall=metrics('wall_s')
    total=lambda k:sum(int(r[k]) for r in cost.values())
    started=json.loads(P('logs/formal.jsonl').read_text().splitlines()[0])['started']
    end=datetime.datetime.fromisoformat(read('runtime/benchmark.pending')['utc']).timestamp()
    stamp=lambda t:datetime.datetime.fromtimestamp(t,datetime.timezone.utc).strftime('%Y-%m-%d %H:%M:%S')
    out+=['## 运行效率与成本','',
          f"以 2,000 局 40 分钟为目标，按有效时间有 **{sum(s<=2400 for s in active)}/17** 组达标，中位数 {statistics.median(active)/60:.2f} 分钟。按组内墙钟有 **{sum(s<=2400 for s in wall)}/17** 组达标，中位数 {statistics.median(wall)/60:.2f} 分钟。全组有效时间合计 {sum(active)/3600:.2f} 小时。第一组正式派发至全部 B4 汇总完成经过 {(end-started)/3600:.2f} 小时（UTC {stamp(started)} 至 {stamp(end)}），含中途等待、组间门禁、汇总与重建。",
          '',f"共 {total('batches'):,} 批、{total('requests'):,} 个真实请求、{total('padding'):,} 个占位槽，整体占位率 {100*total('padding')/(4*total('batches')):.2f}%，下发 {total('steps'):,} 步控制动作。B4 是整批延迟，请求延迟从单个有效请求提交至返回实测，均为 p50/p95 毫秒，未对整批时间除以 4。峰值为 PyTorch 记录的模型进程峰值分配，未覆盖所有 EGL 和驱动开销。",'']
    if done:
        check(all(int(z['b1_count'])>=100 and int(z['b1_warmup'])>=20 for z in cost.values()),'B1 counts')
        out+=['独占 B1 使用固定观测序列，每组至少预热 20 次并计时 100 次，按 CUDA 同步边界计时。包括观测预处理、文本缓存查表、状态归一化、噪声复制、VAE、视觉、动作、反归一化、夹爪转换与回传，不含仿真。B1 不计闭环成绩。','']
    else:
        out+=['B1 将在独占 GPU 上使用相同观测序列进行同步计时，每组预热 20 次、计时 100 次。共享 B4 吞吐受同期负载影响。','']
    table(out,['ID','B4 批 ms','有效请求 ms','B1 ms','占位率','局/时','请求/秒','峰值 GiB','等待/启动/有效/墙钟 min'],
        [[i,lat(a,'b4'),lat(a,'request'),lat(a,'b1') if done else '待测',pct(a,'padding_pct'),fmt(a,'episodes_h'),fmt(a,'requests_s'),f"{int(a['peak_bytes'])/2**30:.2f}",'/'.join(tmin(a,k) for k in ('wait_s','startup_s','active_s','wall_s'))] for i,a in cost.items()])
    out+=['有效时间只统计最终提交的波次。组内墙钟从首次正式派发到该组最后一波完成。等待按状态切换计，启动按各轮最晚就绪的进程计，二者与有效时间可能重叠。A4、A2 出现中断。原始计时的 replay_s 固定填 0，未对未提交波次的重放单独计时，实际重放耗时无法分离。不能据此断言没有重放。见 [计时逻辑](src/workload.py)、[运行状态切换](logs/state.jsonl) 和 [计时表](results/latency.csv)。','',
          '<details>','<summary>展开实际块调用、每局请求和步数、边界指标</summary>','',
          '视觉和动作块调用按每批实际路径累计，包含占位。每局请求数、控制步数和时长为 p50/p95。按 R06 的 behaviour.py 第 12–21 行定义，在 Long 执行至少 100 步的局上，取前 100 步命令的 9 个块边界，对相邻命令前六维差的平方和除以 6，先对边界、再对局求平均，单位为控制量平方。平移和旋转另列全部相邻块第 10 步与次块第 1 步的三维差二范数均值，按反归一化环境控制量计算。夹爪仅数离散指令翻转。指标只用于分析。','']
    def qq(a,k):return f"{float(a['episode_'+k+'_p50']):g}/{float(a['episode_'+k+'_p95']):g}"
    table(out,['ID','批数','视觉/动作块调用','请求/局','步/局','秒/局','R06 局数','R06 边界 MSE','平移/旋转','夹爪翻转/边界'],
       [[i,a['batches'],a['vision_calls']+'/'+a['action_calls'],qq(a,'requests'),qq(a,'steps'),fmt(a,'episode_wall_s_p50')+'/'+fmt(a,'episode_wall_s_p95'),a['r06_n'],f"{float(a['r06_boundary_mse']):.6f}",f"{float(a['translation_mean']):.5f}/{float(a['rotation_mean']):.5f}",a['grip_flips']+'/'+a['boundaries']] for i,a in cost.items()])
    out+=['</details>','','## 复核范围与复现','',
          '- 使用 easywam 和 vla-evaluation-harness 提交 a7d3f9d7f2beee0e834ed713ed0496be55cc6fd8。40 个官方任务各用初态 0–49，稳定 30 步后开始计数。四套件预算分别为 400、400、400、700。每次规划用种子 42 在 CPU 生成一份 FP32 噪声并复制到四槽。按原生 Euler 和 d=1/N 更新。每次预测 32 步，最多执行前 10 步，成功或到达预算立即停止。',
          '- 每个配置固定 500 波，每波 4 槽，GPU 1–7 的物理 UUID、EGL、worker 和槽位固定。每批核验视觉、动作的实测形状及路径摘要。G0–G3 均有通过记录，17 组每组跨进程配对 112 局，共 1,904 对，零不一致。34,000 条正式记录对应 8,500 个提交，零重复、零遗漏，逐键稳定状态和首帧均匹配。自检、断点重放和 B1 均未重复计分。',
          '- 正式评测按用户后续授权与 R08 共享 GPU。早期因 I/O 和新进程让行，后续取消新增进程触发整队退出的规则，保持原数值路径和分片。共享期间无法证明完全互斥或对 R08 性能零影响。可写文件描述符抽查未发现 OUT 外可写普通文件，抽查无法覆盖全部历史写入。与 R08 的批处理、状态序列化和拓扑存在差异，不做跨实验配对推断。',
          '- [协议](plans/protocol.json) · [矩阵](plans/matrix.json) · [分片与设备 UUID](plans/topology.json) · [逐局清单](plans/episodes.jsonl) · [资产和源码](review/audit.md) · [调度变更](review/shared_restart.json) · [运行抽查](review/write_observations.jsonl) · [B4 独立复核](checks/b4_validation.json)。B4 复核逐局与逐波对照，并重算 7 张表。独占测速前的 [B4 计时快照](review/b4_snapshot/latency.csv) 也已留存。完整哈希和校验范围见复核记录。',
          '- [原运行入口](reproduce_commands.sh) 和 [共享续跑入口](resume_shared.sh) 采用同一任务锁。只读查看可在实验根目录执行 '+chr(96)+'bash resume_shared.sh inspect'+chr(96)+'。独立分析与校验源文件保存在 [分析脚本](review/analysis_b4.py) 和 [B4 校验脚本](review/verify_b4.py)。','',
          '## 唯一优先后续实验','',
          '**在独立初态上预注册 A5 对 A4 的固定路径复验。** 假设是把最后两步 Ka 由 4 改为 2 能提高全量闭环成功率。固定两塔、H、执行长度、五步时间网格和四槽协议，仍覆盖全部 40 个任务，每任务使用 50 个未用于本轮且经核验的独立初态，双方一一配对。只以全量净胜为主终点。净胜不大于零则观测方向与假设不符，只有净胜为正且双侧精确 McNemar p 小于 0.05 才视为得到支持，其他情况保留不确定性。选择 A5 是因为它与 A7 同分，动作块调用更少。未启动该实验。','']
    text='\n'.join(out)
    check(len(pairs)==41 and len(tasks)==680 and len(changes)==3068 and len(out)>150,'report coverage')
    check(not any(b in text for b in ['None','{net(','{win}', 'nan%']),'unrendered')
    check(read('STATUS.json')['state']==state['state'],'status changed')
    outpath=P('return.md')
    receipt=P('review/return_receipt.json')
    if outpath.exists():
        check(receipt.exists() and read(receipt)['sha256']==digest(outpath),'preserve manual report edits')
    if not done:
        orig=P('review/b4_snapshot')
        orig.mkdir(exist_ok=True)
        for k in ('results/latency.csv','checks/b4_validation.json','RETURN.md'):
            dst=orig/P(k).name
            if not dst.exists():atomic(dst,P(k).read_bytes().decode())
        if not (orig/'return.md').exists():atomic(orig/'return.md',text)
    atomic(outpath,text)
    atomic(receipt,dict(created=now(),path=str(outpath),sha256=digest(outpath),script_sha256=digest(__file__),b4='PASS',
        scope='B4+B1' if done else 'B4',rows=len(order),pairs=len(pairs),changes=len(changes),validated_files=meta['tables']))
    print(now(),'Published',str(outpath.resolve()),'with B1' if done else 'B4 only',flush=True)
if __name__=='__main__':render()
