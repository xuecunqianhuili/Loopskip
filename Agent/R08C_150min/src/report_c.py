"""Chinese R08-C report. All outcome statements refer to full, paired runs only."""
from guard import ROOT,read,P,atomic,now,digest
from runner import D,elapsed
from datetime import datetime,timezone
import csv,json
NAMES={'slow_only':'仅慢成功','fast_only':'仅快成功','both_success':'都成功','both_failure':'都失败'}
SS=list(NAMES)
R=['D0-A0','D1-A1']
PAIRS=['D2-D0','D3-D1','D0-D1','D2-D3']
TASK={'all':'全量','long':'Long','long/4':'Long 4','long/6':'Long 6','long/8':'Long 8','long_4_6_8':'Long 4/6/8','long_other':'其余 Long','original28':'原 28 个共同失败'}
def tab(out,head,rows):
    if not rows:return
    labels=head.split()
    for row in [labels,['---']*len(labels),*rows]:
        assert len(row)==len(labels),(row,labels)
        out.append('| '+' | '.join(str(x).replace('|','∣') for x in row)+' |')
    out.append('')
def pc(a,n):return f'{a}/{n}（{100*a/n:.2f}%）' if n else f'{a}/0（NA）'
def ct(n):return f'{n:,}' if isinstance(n,int) else 'NA'
def sg(n):return f'{n:+d}' if n else '0'
def render(state=None):
    live=state or read('STATUS.json')
    status=live['state'];done=status=='COMPLETE'
    diag=read('checks/diagnosis.json')
    hist=read('checks/history.json')['pairs']
    raw=diag['coverage'];paired=diag['paired'];replay=diag['replay'];tr=diag['transition']
    completed=[i for i in ['D0','D1','D2','D3'] if raw[i]['status']=='complete']
    pending=[i for i in ['D0','D1','D2','D3'] if i not in completed]
    dis=live.get('blocking') or ''
    reason={'TIMEBOX_PARTIAL':'在时限内未形成全部完整配对','BLOCKED_RESOURCE':'所需共享资源不可用','REPLAY_MISMATCH':'复现或严格配对检查未通过','RUN':'仍在运行','WAITING_RESOURCE':'等待许可','VERIFYING':'复核中','AUDIT':'审计中','PREP_CPU':'准备中'}.get(status,'数据未齐')
    if dis and status not in ('COMPLETE','TIMEBOX_PARTIAL') and len(dis)<120:reason+='（'+dis.replace('\n',' ')+'）'
    def miss(p):
        bad='、'.join(i for i in p.split('-') if i in pending)
        if bad:return bad+(' 未在时限内跑完' if status=='TIMEBOX_PARTIAL' else ' 尚未完成')
        return reason
    def headline(p,c):
        r=c.get(p,{}).get('all',{})
        label={'D0-A0':'慢路径 D0−A0','D1-A1':'快路径 D1−A1','D2-D0':'慢路径 D2−D0','D3-D1':'快路径 D3−D1','D0-D1':'seed 42','D2-D3':'seed 43'}[p]
        if 'W_plus_L' in r:return label+' '+pc(r['W_plus_L'],r['n'])
        return label.split(' D')[0]+'（'+miss(p)+'）'
    def value(m):
        y=m['both_success'];n=m['both_failure']
        return f"仅慢 {m['slow_only']}，仅快 {m['fast_only']}，都成功 {y}，都失败 {n}"
    def fmt(m):
        if not m['compared']:return 'NA（可比 0）'
        return f"{m['mismatch']}/{m['compared']}"
    def sides(pairs,c):return '，'.join(headline(p,c) for p in pairs)
    old_count=hist['all']['A0_only']+hist['all']['A1_only']
    line=f"原 {old_count} 局中，同向、反转、变成平局各有多少，尚无法确定。"+('、'.join(pending)+' 缺少完整 2,000 局。' if pending else reason+'。')
    margins=[]
    if not tr and status!='REPLAY_MISMATCH' and 'D2-D0' in paired and 'slow43_by_state42' in diag['tables']:
        with P('results/slow43_by_state42.csv').open() as fh:margins=list(csv.DictReader(fh))
        def limit(scope):
            lookup={r['state42']:r for r in margins if r['scope']==scope}
            slow,fast=lookup['slow_only'],lookup['fast_only']
            lost=int(slow['D2_failure']);gained=int(fast['D2_success'])
            n=int(slow['n'])+int(fast['n'])
            assert n==paired['D0-D1'][scope]['W_plus_L']
            return n,lost,gained,n-lost-gained
        n,lost,gained,maximum=limit('all')
        line=f"原 {n} 局中，至少 {lost+gained} 局无法保持原方向，同向最多 {maximum} 局。D3 未跑满，无法区分反转与变平，也无法给出同向的确切数量。"
    if tr:
        a=tr['all'];d=a['D'];k=a['C'];q=a['R'];z=d-k-q
        line=f"seed 42 的 {d} 个分歧中，**同向 {k}、反转 {q}、变平 {z}**。其中变成都成功 {a['slow_only_to_both_success']+a['fast_only_to_both_success']} 局，变成都失败 {a['slow_only_to_both_failure']+a['fast_only_to_both_failure']} 局。seed 43 新增 {a['new_disagreements_43']} 个分歧。"
    o=['# LooSkip R08-C｜重跑漂移、动作初噪声与快慢路径偏好','',
       '1. **同配置复跑翻转**　'+sides(R,replay)+'。',
       '2. **只换噪声翻转**　'+sides(PAIRS[:2],paired)+'。',
       '3. **换快慢路径翻转**　'+sides(PAIRS[2:],paired)+'。',
       '4. **原分歧去向**　'+line,'']
    if status=='REPLAY_MISMATCH':o+=['**警告**　发现尚未消除的差异，只列可核实的记录，暂停因果解释。','']
    t=live.get('elapsed_s',elapsed())
    supplement=live.get('deadline',{}).get('task')=='R08-C D3'
    if supplement:
        d3=read('D3_supplement/deadline.json')
        first=read('D3_supplement/first_window/STATUS.json')
        def span(sec):return f'{int(sec)//60} 分 {int(sec)%60} 秒'
        o+=[f"**{status}**　两次授权合计完成 {len(completed)}/4 组，完整组共 {len(completed)*2000:,}/8,000 局。首轮在 150 分钟时限内完成 D0、D1、D2，状态保留为 TIMEBOX_PARTIAL。用户追加授权后只补 D3。",'',
            f"首轮用时 {span(first['elapsed_s'])}，补跑用时 {span(t)}，合计 {span(t+first['elapsed_s'])}。两次均从首条命令起算，到各自报告复核为止，中间的未授权时段不计入两段用时。D3 补跑从 {d3['received_utc'][:19].replace('T',' ')} UTC 起算，截止 {d3['deadline_utc'][11:19]} UTC。",'']
    else:
        o+=[f"**{status}**　完整组 {len(completed)}/4，完整组正式局数 {len(completed)*2000:,}/8,000。含未完成组已提交波次共 {live['valid']:,} 局。墙钟 {int(t)//60} 分 {int(t)%60} 秒。起算 {D['received_utc'][:19].replace('T',' ')} UTC，绝对截止 {D['deadline_utc'][11:19]} UTC。因接单消息没有精确时间戳，使用首条服务器命令的时刻。",'']
    if not done:o+=['未完成的组只列提交量，不报告成功率。未测值以 NA 表示，历史对照不抵扣新评测。','']
    if status=='TIMEBOX_PARTIAL' and live.get('verified_groups') and not supplement:
        gate=P('logs/time_gate.jsonl')
        why='第 140 分钟按剩余工作量检查，在第 145 分钟前无法完成的组停止派发。'
        if gate.is_file() and gate.stat().st_size:
            cut=json.loads(gate.read_text().splitlines()[-1])
            if cut['halt']:
                proj=cut['estimated_remaining_s']
                text=f"按当前吞吐估计仍需 {proj/60:.1f} 分钟" if proj is not None else "尚未获得可支持按时完工的正式吞吐数据"
                why=f"第 140 分钟，{cut['group']} 在 {cut['phase']} 阶段已提交 {cut['committed']} 局，{text}。距第 145 分钟停机线仅剩 {cut['remaining_until_145_s']/60:.1f} 分钟，已停机。见 [时限判断](logs/time_gate.jsonl)。"
        o+=['**限时截止**　'+why+'未完成组只归档整波原始记录，不进入成功率、配对和偏好转移统计。独立复核通过的完整组为 '+'、'.join(live['verified_groups'])+'。见 [复核范围](checks/final_validation.json)。','']
    if done:o+=['四组各 2,000 局和独立重算均通过。[复核结果](checks/final_validation.json) 包含各组签名、逐波覆盖和哈希核验记录。','']
    if tr and status!='REPLAY_MISMATCH':
        a=tr['all'];s=paired
        o+=[f"**结果解读**　原分歧中仍保持方向的占 {pc(a['C'],a['D'])}。若只看两次都分歧的样本，同向比例为 {pc(a['C'],a['C_plus_R'])}，两者的分母含义不同。固定慢路径和快路径的换噪声分歧分别为 {s['D2-D0']['all']['W_plus_L']} 和 {s['D3-D1']['all']['W_plus_L']} 局，属于固定策略对初噪声的敏感性。",'']
    if not tr and 'D2-D0' in paired and status!='REPLAY_MISMATCH':
        r=paired['D2-D0']['all']
        o+=[f"慢路径只换动作初噪声，挽回 {r['W']} 局、新增失败 {r['L']} 局，全量净变化 {sg(r['W_minus_L'])} 局，Long 净变化 {sg(paired['D2-D0']['long']['W_minus_L'])} 局。两条原样复跑路径在可比字段上均未见漂移，换噪声的翻转属于策略对初噪声的敏感性。",'']
    o+=['## 实际运行与门禁','',
        '官方 LoopedWAM-E 单权重，Min-Max，H=32、执行前 10 步，Kv=4，Euler 两步，d=0.5。每组沿用同一份 500 波四槽清单，提前结束的槽保持静态占位。每套件 10 任务，每任务 50 个初态。重置后稳定 30 步，控制上限依次为 400、400、400、700。只有策略端独立 CPU 初噪声生成器使用 42 或 43，环境和全局随机种子均保持 42。','']
    rows=[];counts=live['by_config']
    for j in range(4):
        i='D'+str(j);g=P('checks',i,'determinism.json');G=read(g) if g.exists() else {}
        if G:passed=f"{G['mismatches']}/{G['episodes']}"
        else:passed='NA'
        rows.append([i,'慢 4,4' if not j%2 else '快 2,2','1–4' if not j%2 else '3、4',42,42+j//2,counts[i],ct(raw[i].get('success')) if i in completed else 'NA',passed])
    tab(o,'组 路径及Ka 视觉读取 环境seed 噪声seed 已提交 成功 G3不一致/分母',rows)
    if live.get('phase')=='closed':
        ts=[json.loads(s) for s in P('logs/phases.jsonl').read_text().splitlines()]
        clockrows=[]
        for i in completed:
            entries=[v for v in ts if v['current']==i and (not supplement or i!='D3' or v['ts']>=d3['received_utc'])]
            t0=next(v['phase_since'] for v in entries if v['phase']=='G3 pass 1')
            t1=next(v['phase_since'] for v in entries if v['phase']=='formal')
            t2=read('checks/'+i+'/formal.json')['utc']
            wall=(datetime.fromisoformat(t2)-datetime.fromisoformat(t0)).total_seconds()
            clockrows.append([i,t0[11:19],t1[11:19],t2[11:19],f'{wall/60:.2f}',sum(v['phase']=='formal' for v in entries)-1])
        tab(o,'完整组 首次G3开始UTC 首次正式开始UTC 完成UTC 含门禁及中断分钟数 正式恢复次数',clockrows)
        if 'D3' in pending and 'D1' in completed and status=='TIMEBOX_PARTIAL' and not supplement:
            fast=next(x for x in clockrows if x[0]=='D1')
            begin=next(v['phase_since'] for v in ts if v['current']=='D1' and v['phase']=='formal')
            mins=(datetime.fromisoformat(read('checks/D1/formal.json')['utc'])-datetime.fromisoformat(begin)).total_seconds()/60
            o+=[f"同为快路径的 D1 正式评测实测用时 {mins:.2f} 分钟，连同 G3 共 {fast[4]} 分钟。D3 在剩余的 5 分钟运行预算内无法完成同等规模的评测。",'']
        for i in live.get('incomplete_groups',[]):
            path=P('results',i,'PARTIAL.json')
            if path.is_file():
                m=read(path)
                why='原始文件为空，代表没有已提交的正式波次。' if not counts[i] else '只保存原始记录，不计分。'
                o+=[f"{i} 已提交 {counts[i]//4}/500 波，缺 {len(m['missing_waves'])} 波。"+why+f"见 [归档说明]({path})。",'']
    o+=['通过 G3 的组每遍固定 28 波、112 局，覆盖 7 张 GPU、四套件、四槽和提前结束的占位。两遍之间重建模型、仿真和随机状态，并校验首波提交后的断点恢复。正式服务再次重建。自检不替代任何正式数据。','']
    o+=['## A　同一路径原样复跑','']
    for k in ('all','long'):
        m=hist[k];o.append(f"历史 {TASK[k]} {m['n']:,} 对中，A0 成功 {m['A0']:,}，A1 成功 {m['A1']:,}，共同成功 {m['both_success']:,}，共同失败 {m['both_failure']}，仅慢 {m['A0_only']}，仅快 {m['A1_only']}。")
    o+=['','以上数字直接由历史逐局记录重算。下表按“不一致/有对应记录的局数”列出。','']
    metrics={'stabilized_state_hash':'稳定状态','first_frame_hash':'首帧','first_action_hash':'首条实际动作','first_plan_hash':'首个规划块','planning_hashes':'完整规划序列','actions_hash':'实际命令整段','command_hashes':'逐控制步命令哈希','noise_hash':'逐局原始噪声哈希','steps':'控制步数','terminal':'终止原因','success':'成功标志'}
    def measured(p,s,f):
        if p not in replay:return 'NA'
        return fmt(replay[p][s]['metrics'][f])
    tab(o,'字段 D0−A0全量 D1−A1全量 D0−A0长程 D1−A1长程',[[name]+[measured(p,s,f) for s in ('all','long') for p in R] for f,name in metrics.items()])
    o+=['历史 A0/A1 都缺少单独的首条实际动作哈希、逐控制步命令哈希和逐局噪声哈希，三者的直接覆盖率分别为 0/2,000。历史首个规划块哈希覆盖预测与转换后的完整 32 步，实际命令哈希覆盖整局下发序列。若发生差异，历史侧最多能定位到首个不同的规划块，不能将该块首步当作已知的首个分歧命令。详见 [逐字段差异](results/replay_diff.csv) 及 [最早分歧证据](results/replay_evidence.csv)。','']
    rows=[]
    for p in R:
        if p not in replay:continue
        for s in ('all','long'):
            r=replay[p][s]
            if 'W' in r:rows.append([p.replace('-','−'),TASK[s],r['n'],r['W'],r['L'],r['W_plus_L'],sg(r['W_minus_L'])])
    tab(o,'复跑−历史 范围 分母 W L W+L W−L',rows)
    if len(replay)==2 and all(r['all']['aligned'] and not any(v['mismatch'] for v in r['all']['metrics'].values()) for r in replay.values()):
        o+=['两条路径在这次重跑的全部可比字段上均未观察到漂移。这一结果只适用于当前硬件、后端、分片和记录范围。','']
    o+=['## B　换噪声与换路径','',
       '比较均按 X−Y。W 只在 X 成功，L 只在 Y 成功。净胜 W−L，分歧率 (W+L)/n。每条有效比较按任务、初态、稳定状态精确一一配对，另核对首帧。双侧精确 McNemar 检验在 W+L 为 0 时取 p=1。p 值不能证明等价。','']
    rows=[]
    for p in PAIRS:
        if p not in paired:continue
        for scope in ('all','long'):
            r=paired[p][scope]
            rows.append([p.replace('-','−'),TASK[scope],r['n'],r['both_success'],r['both_failure'],r['W'],r['L'],sg(r['W_minus_L']),pc(r['W_plus_L'],r['n']),f"{r['p']:.6g}"])
    if rows:tab(o,'X−Y 范围 分母 共成 共败 W L 净胜 分歧数及比例 p',rows)
    else:o+=['还没有可用的完整比较。','']
    o+=['[配对明细](results/paired.csv) 包括各任务与套件。D2−D0 和 D3−D1 只改变动作初噪声。D0−D1 和 D2−D3 由慢路径减快路径，同时改变动作循环次数和视觉 KV 读取范围。分歧率描述结果不同的频率，不能把两种分歧率相减解释为 Loop 的因果贡献。','',
        '## C　同一初态的快慢胜负方向','']
    if tr:
        for scope in ('all','long'):
            r=tr[scope];m=r['matrix'];d=r['D'];k=r['C'];q=r['R']
            o+=['### '+TASK[scope]+'，行是 seed 42，列是 seed 43','']
            tab(o,'42＼43 仅慢成功 仅快成功 都成功 都失败 合计',[[NAMES[s]]+list(m[s][j] for j in SS)+[sum(m[s].values())] for s in SS]+[['合计']+[sum(m[s][j] for s in SS) for j in SS]+[r['n']]])
            tab(o,'原分歧 分母 保持 反转 变双成 变双败',[[NAMES[s],sum(m[s].values()),m[s][s],m[s][SS[1-h]],m[s][SS[2]],m[s][SS[3]]] for h,s in enumerate(SS[:2])])
            o+=[f"保持 C/D 为 {pc(k,d)}，反转 R/D 为 {pc(q,d)}，两次都分歧 (C+R)/D 为 {pc(k+q,d)}，其中同向 C/(C+R) 为 {pc(k,k+q)}。seed 43 新出现 {r['new_disagreements_43']} 个分歧，合计 {r['disagreements_43']} 个。",'']
        o+=['### 原共同失败与 Long 重点任务','']
        orig=diag['original28']
        o+=[f"历史 28 个共同失败初态在本次 seed 42 下为{value(orig['state42'])}。换成 seed 43 后为{value(orig['state43'])}。",'']
        table_rows=[]
        for k in ('long/4','long/6','long/8','long_4_6_8','long_other'):
            a=tr[k];m=a['matrix'];sub=tr.get('original28_'+k);z=sub['matrix'] if sub else {}
            dest=[sum(z[t][s] for t in SS) for s in SS] if z else [0]*4
            table_rows.append([TASK[k],a['D'],a['C'],a['R'],sum(m[t][SS[2]] for t in SS[:2]),sum(m[t][SS[3]] for t in SS[:2]),a['new_disagreements_43'],sum(dest),'/'.join(map(str,dest))])
        tab(o,'范围 原分歧 保持 反转 变双成 变双败 新分歧 历史共败 其43去向慢/快/双成/双败',table_rows)
    else:
        o+=['尚缺至少一组完整结果，无法计算 4×4 转移、保持率、反转率或完整的 28 局去向。','']
        if 'D2-D0' in paired:
            a=paired['D2-D0']['all'];b=paired['D0-D1']['all']
            if margins:
                n,lost,gained,maximum=limit('all')
                ln,ll,lg,lmax=limit('long')
                o+=[f"**同向保持率的上限**　原来仅慢成功的 {b['W']} 局中，换噪声后有 {lost} 局慢路径失败。原来仅快成功的 {b['L']} 局中，有 {gained} 局慢路径成功。这 {lost+gained} 局无论快路径结果如何，都只能反转或变平。因此全量 C/D 至多为 {pc(maximum,n)}，Long 至多为 {pc(lmax,ln)}。其余局仍可能变平。这个上限只使用 D0、D1、D2 三个完整组，不代表实测保持率。见 [分组明细](results/slow43_by_state42.csv)。",'']
                tab(o,'范围 seed42结局 分母 慢43成功 慢43失败',[[TASK[m['scope']],NAMES[m['state42']],m['n'],m['D2_success'],m['D2_failure']] for m in margins if m['scope'] in ('all','long')])
            partialrows=[]
            for k in ('long/4','long/6','long/8','long_4_6_8','long_other'):
                u=paired['D0-D1'][k];v=paired['D2-D0'][k]
                partialrows.append([TASK[k],u['n'],f"{u['W']}/{u['L']}",sg(u['W_minus_L']),f"{v['W']}/{v['L']}",sg(v['W_minus_L'])])
            tab(o,'范围 局数 慢42−快42的W/L 净胜 慢43−慢42的W/L 净胜',partialrows)
            orig=diag['original28'];n=orig['D2']
            o+=[f"**历史共同失败的 28 局**在本轮 seed 42 下全部仍为共同失败。慢路径改用 seed 43 后其中 {n} 局成功、{28-n} 局失败。快路径 seed 43 未齐，因此不能把这些局归类为仅慢胜或双胜。",'']
            histrows=[]
            for k in ('original28','long','long/4','long/6','long/8','long_other'):
                key='original28' if k=='original28' else 'original28_'+k
                r=paired['D2-D0'].get(key)
                if r:histrows.append([TASK[k],r['n'],r['X_success'],r['n']-r['X_success']])
            tab(o,'原共同失败子集 分母 慢43成功 慢43失败',histrows)
    plan=[json.loads(l) for l in P('plans/episodes.jsonl').read_text().splitlines()]
    for i in (4,6,8):o+=['- Long '+str(i)+'　'+chr(96)+plan[1500+50*i]['task_name']+chr(96)]
    o+=['','见 [转移表](results/transition.csv)、[方向保持率](results/retention.csv)、[逐局分类](results/transition_episodes.csv) 和 [历史 28 局索引](results/original28.csv)。'+('前三张表仅有表头，未产生转移统计。' if not tr else '')+'任务 ID 使用官方零基编号。','',
        '## 证据和资源','',
        '复用 easywam、vla-evaluation-harness 提交 a7d3f9d7f2beee0e834ed713ed0496be55cc6fd8，以及 R08-B 的固定四槽执行路径。设备为 GPU 1–7，沿用原物理 UUID、EGL、worker、波次与槽号，使用本机私有管道。按既有共享许可低优先级运行。首轮与 R08 训练及提前评测有重叠，R08-B 等待独占 B1。本任务没有占用 GPU 0，无法由共享机观测推断对其他作业的影响为零。','',
        '原始动作噪声指每次规划在 CPU 单独生成的一份 FP32 [1,32,7] 样本，先核对原始字节 SHA256，再核对复制后的 B4 哈希。历史 G1 保存的 B4 参考哈希包含类型和形状，已按同一规则复核。','']
    interrupted=P('review/interruption_051516/restart.json')
    if interrupted.is_file():
        r=read(interrupted)
        o+=['**中断恢复**　05:15:16 UTC，R08 提前评测期间，显存一次读数降到 14,947 MiB，触发本任务让行。当时 D2 已提交 119 波、476 局，另有 6 条已见槽位证据。显存恢复后于 05:15:46 UTC 重新启动，复核同一签名和 G3。只重放未提交波次，6 条中断前槽位证据与重放记录全部匹配。[槽位核验](checks/D2/partial_slots_verified.json)。此后在 R08 实际等待显存时立即让行，单次低读数则要求持续 12 秒才触发补充保护。主进程原有的低显存和压力检查继续生效。计时没有重置。详见 [恢复记录](review/interruption_051516/restart.json)。','']
    restart=P('checks/D2/recovery_053332.json')
    if restart.is_file():
        x=read(restart)
        o+=[f"05:33:32 UTC，GPU 2 可用显存降至 5,800 MiB，主进程暂停本任务并释放服务。05:34:36 UTC 开始重建，{x['formal_restart'][11:19]} UTC 恢复正式评测。重新校验 {x['prior_waves']} 个已提交波次后，只下发其余 {x['remaining_waves']} 波。三次核验均使用相同签名，跨服务重启的 112 局证据哈希一致。见 [中断日志](logs/interrupt.jsonl) 与 [恢复核验](checks/D2/recovery_053332.json)。",'']
    if supplement:
        if P('checks/D3/cross_window.json').is_file() and read('checks/D3/cross_window.json')['passed']:
            o+=['上次截止前完成了 D3 的第一遍自检。本次重新执行的第一遍自检与上次逐局对照，112 局全部一致，包含首条动作、每次规划、逐步命令和结局。见 [跨窗口证据](checks/D3/cross_window.json)。这项对照没有抵扣补跑的两遍 G3 或正式波次。','']
        if live.get('phase')=='closed':
            events=[json.loads(z) for z in P('logs/status.jsonl').read_text().splitlines()]
            events=[z for z in events if z.get('deadline',{}).get('run_id')==d3['run_id']]
            wait=sum(max(0,q['elapsed_s']-p['elapsed_s']) for p,q in zip(events,events[1:]) if p['state']=='WAITING_RESOURCE')
            o+=[f"从补跑状态日志的相邻时间戳估算，资源等待共 {span(wait)}。07:52 UTC，GPU 4 显存不足触发让行，当时已提交 2 波，另有 2 条独立槽位证据。08:14 UTC，GPU 7 显存不足导致一次恢复自检中断。见 [中断快照](checks/D3/interruption_0752.json) 与 [状态日志](logs/status.jsonl)。",'']
            if done:
                o+=['补跑完成后复查了最早提交的第 0、6 波，两个文件均保留原哈希。第 1、2 波在原分片上重放，中断前的两条槽位记录与最终提交逐项一致。所有 500 波各提交一次。','']
            if P('D3_supplement/transfer.json').is_file():
                o+=['R08 进入正式评测后，先核对七张卡上主评测服务的实际物理映射及余量。补跑在原有共享许可内以低优先级执行，保留主评测所需 15 GiB 显存余量。使用相同的截止时间、原运行锁和原始模型路径。见 [资源核验条件](D3_supplement/resource_plan.json)、[评测阶段入口](D3_supplement/evaluation_commands.sh) 与 [切换记录](D3_supplement/transfer.json)。','']
        o+=['**D3 补跑**　首轮在第 140 分钟停止，D3 当时仍处于第二遍 G3，正式提交为零。补跑独立记录时限并重新校验资产，按原七卡分片从头执行 D3 的真实输入门禁及跨进程重放。D0–D2 沿用首轮逐局记录。原计算代码、协议、配置签名及硬件映射均保留。补跑启动器只负责新的时间窗、D3 调度与收尾。','',
            '[首轮状态](D3_supplement/first_window/STATUS.json) · [首轮复核](D3_supplement/first_window/checks/final_validation.json) · [补跑时限](D3_supplement/deadline.json) · [启动器指纹](D3_supplement/frozen.json) · [资产复查](D3_supplement/preflight.json) · [补跑入口](D3_supplement/reproduce_commands.sh)','']
        if done:o+=['[D3 逐局原始记录](results/D3/episodes.jsonl) · [D3 跨进程核验](checks/D3/determinism.json) · [四组转移表独立复算](checks/transition_validation.json)','']
    o+=['各阶段时间见 [进程记录](logs/phases.jsonl)，重启、等待和复核全部计入上述墙钟。','']
    for seed,v in read('plans/noise.json').items():
        o+=['- seed '+seed+'　'+chr(96)+v['sha256']+chr(96)]
    o+=['','[历史复核](checks/history.json) · [资产与环境](checks/preflight.json) · [矩阵](plans/diagnostic.json) · [硬件分片](plans/topology.json) · [噪声证据](plans/noise.json) · [时限](deadline.json) · [状态](STATUS.json) · [复现入口](reproduce_commands.sh)','',
        '## 下一步与证据局限','']
    if status=='REPLAY_MISMATCH':o+=['优先在最早出现差异的原始波次定位首个分歧，先排除环境与签名变化，再讨论初噪声或循环策略。']
    elif pending==['D3']:o+=['建议下一次独立授权的时间窗口只补 D3。沿用原签名与七卡分片，重新完成两遍 G3，再跑完全部缺失波次。之后以原 78 局为分母，区分同向、反转和变平。本轮没有安排超时续跑。']
    elif not done:o+=['优先在获得额外授权的独立时间窗口内完成尚缺的固定分片，沿用原签名与重放门禁。在此之前不外推未完成比较。']
    else:o+=['下一步建议在独立初态面板上预先固定同一对快慢路径，以全部原始分歧为分母复核方向保持率，检验该比例能否跨初态面板复现。本轮没有启动后续实验。']
    o+=['','两个固定初噪声只能初步检验偏好复现，无法估计完整跨种子方差。整局成败不提供逐规划块的反事实标签，不能据此判断 Router 是否可学，也没有用于训练、选种或在线调整深度。','']
    return '\n'.join(o)
if __name__=='__main__':atomic('RETURN.md',render())
