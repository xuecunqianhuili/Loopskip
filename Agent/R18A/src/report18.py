"""Produce a Chinese report and self-contained, local HTML timelines from verified records."""
from section2 import *
from html import escape
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP

def emit_text(path,body,verify):
    b=body.encode();path=Path(path)
    if verify or path.exists():
        assert path.read_bytes()==b,path
        return
    t=path.with_suffix(f'.{os.getpid()}.tmp')
    with t.open('wb') as f:f.write(b);f.flush();os.fsync(f.fileno())
    assert t.read_bytes()==b;os.replace(t,path)
def csvdata(name):return C(OUT/(name+'.csv'))
def data(name):return J(OUT/(name+'.json'))
def pct(x):return f'{100*x:.2f}%'
def pp(x):return f'{float(x):+.3f}'
def p3(x):return str(Decimal(str(x)).quantize(Decimal('.001'),rounding=ROUND_HALF_UP))
def wl(x):return f"{x['wins']}/{x['losses']}"
def table(head,rs):
    fmt=lambda arr:'| '+' | '.join(map(str,arr))+' |'
    return '\n'.join([fmt(head),fmt(['---']*len(head))]+[fmt(z) for z in rs])
SUITE=dict(zip(SUITES,['Spatial','Object','Goal','Long']))
LABEL={'A':'双败挽回 A','D':'双胜新败 D','00_fail':'双败仍败','11_success':'双胜仍胜'}
EVENT=dict(close='变为闭合',open='变为张开',hold_close='保持闭合',hold_open='保持张开',multi='块内多变',unknown='无上一块',change='任意变化')
def who(z):return f"{SUITE[z['suite']]} {z['task_id']}/{z['init_state']}"
def timeline_html(ts):
    by=defaultdict(list)
    selected={(t['wave'],t['slot']) for t in ts}
    for z in csvdata('events_requests'):
        k=z['wave'],z['slot']
        if k in selected:by[k].append(z)
    assert len(by)==22
    chunks=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>R18A · 22 局路由及夹爪命令</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#faf9f6;color:#152e39;font:15px/1.55 system-ui,sans-serif}
header,main{padding:18px 3vw}header{background:#143b43;color:white}h1{font-size:24px;margin:0 0 5px}
h2{font-size:18px;margin:18px 0 6px}a{color:#12635b}header p{margin:4px 0;font-size:14px}
#note{background:#fff2c9;min-height:56px;padding:8px 3vw;position:sticky;top:0;z-index:5;border-bottom:1px solid #c9b785}
.plot{overflow:auto}table{border-spacing:0 5px;font:13px ui-monospace,monospace}
th{min-width:195px;text-align:left;position:sticky;left:0;z-index:2;background:#faf9f6}td{padding:0;text-align:center}
button{font:13px ui-monospace,monospace;cursor:pointer;display:block;position:relative;width:32px;height:35px;padding:0;border:0;border-right:2px solid #faf9f6}
button:hover,button:focus{outline:2px solid #161412;z-index:1}td:nth-child(10) button{box-shadow:inset 2px 0 0 #152e39}
em{display:block;font:12px system-ui,sans-serif}.u{background:#b3e2d6;color:#133b38}.b{background:#194d70;color:white}.p{background:#e3e6e6;color:#293f48}
.r{border-top:4px solid #c74521}span{display:inline-block;padding:2px 7px;margin-right:8px}
.small{font-size:13px;color:#455e68}main{padding-top:0}
</style><header><h1>R18A · 22 局路由与夹爪命令</h1>
<p>每格为一次真实规划。列号从 0 起，深色竖线右侧超出固定前 8 次。空白表示已终止。任务号 / 初态号均从 0 起。</p>
<p>上排为实际掩码，下排为命令。闭、开表示一次变化，多表示同块多次变化，＋和 − 分别表示保持闭合、保持张开。</p>
<p><span class=p>∅ P42</span><span class=b>123</span><span class=u>其他非空组合</span><span class="r p">红线标记 010 或 101 的第三次规划</span></p></header>
<div id="note" aria-live="polite">悬停、点击或用键盘聚焦格子，查看实际控制步、掩码与夹爪命令。可横向滚动。</div>
<main><p class=small>列号仅定位本局时间，跨局没有状态配对含义。夹爪命令不能确认物理抓取、接触或掉落。完整字段见 <a href="timelines.csv">时间线 CSV</a>。</p>''']
    for g in ['A','D']:
        rows=[z for z in ts if z['group']==g]
        mx=max(int(z['requests']) for z in rows)
        chunks.append(f'<h2>{LABEL[g]} · {len(rows)} 局</h2><div class="plot"><table><tr><th>套件 · 任务 / 初态</th>'+''.join(f'<td>{i}</td>' for i in range(mx))+'</tr>')
        for z in rows:
            chunks.append(f'<tr><th title="{escape(z["instruction"])}">{who(z)} · {z["requests"]} 次</th>')
            events=by[z['wave'],z['slot']]
            assert len(events)==int(z['requests'])
            for e in events:
                u=e['mask'];letter={'close':'闭','open':'开','hold_close':'＋','hold_open':'−','multi':'多','unknown':'?'}[e['event']]
                cls=('p' if u=='P42' else 'b' if u=='123' else 'u')+(' r' if e['bounce']=='1' else '')
                msg=f"{who(z)}　波 {z['wave']} 槽 {z['slot']}　规划 {e['replan']}　控制步 {e['start_step']}–{int(e['stop_exclusive'])-1}　{u}　{EVENT[e['event']]}　变化 {e['changes']} 次"
                if e['changes']!='0':msg+='　'+e['change_steps']
                if e['bounce']=='1':msg+='　回跳 '+e['gate_triple']
                msg+='　'+z['instruction']
                chunks.append(f'<td><button class="{cls}" aria-label="{escape(msg)}">{u if u!="P42" else "∅"}<em>{letter}</em></button></td>')
            chunks.append('</tr>')
        chunks.append('</table></div>')
    chunks.append('''</main><script>for(const b of document.querySelectorAll("button")){for(const e of ["mouseenter","focus","click"])b.addEventListener(e,()=>document.getElementById("note").textContent=b.getAttribute("aria-label"))}</script></html>''')
    return '\n'.join(chunks)+'\n'

def report(verify):
    net=data('section2');pr=data('prefix_summary');ev=data('events_summary');dv=data('dev_summary')
    ts=sorted(csvdata('timelines'),key=lambda z:(z['group'],z['suite'],int(z['task_id']),int(z['init_state'])))
    a=net['all']['R'];s=net['all']['S'];delta=net['all']['delta']
    m=pr['metrics'];n=pr['all'];e=ev['groups'];d=ev['denominators'];cells=dv['cells']
    src=J('checks/sources.json');rows=csvdata('groups');pf=pr['full'];metrics=csvdata('prefix_metrics')
    assert (a['A'],a['D'],a['X'],a['Y'])==(6,16,36,17) and (s['A'],s['D'],s['X'],s['Y'])==(2,3,36,5)
    assert all(x['first_plan_difference']==x['first_mask_difference'] and int(x['first_input_difference'])==1+int(x['first_mask_difference']) for x in csvdata('first_differences') if x['group'] in ('A','D'))
    assert len(ts)==22 and sum(int(t['requests']) for t in ts)==999
    emit_text(OUT/'timelines.html',timeline_html(ts),verify)
    parts=[];add=parts.append
    add(f"""# R18A｜净胜来自静态分歧局，静态一致局净损 10 局

**1　净胜从哪里来。** R17 成功 **1,944/2,000**。两条静态都失败时挽回 **{a['A']}/22**，都成功时损失 **{a['D']}/1,901**。分歧的 77 局中成功 **{a['X_plus_Y']}** 局，含仅 P42 成功组 {a['X']}/37 和仅 BS2-42 成功组 {a['Y']}/40。

- 对 BS2-42，**(6−16) + (36+17−40) = −10+13 = +3**，逐局 42 胜 39 负。
- 对 P42，**(6−16) + (36+17−37) = −10+16 = +6**，逐局 23 胜 17 负。
- 对 R16，**[−10−(2−3)] + [53−(36+5)] = −9+12 = +3**，逐局 23 胜 20 负。分歧组的净增 12 局全部来自仅 BS2-42 成功组。

**2　短时回跳没有一致增多。** 16 个新败局全部进入前 8 次规划对比，10 个任务提供 451 个同任务成功对照。开关回跳率为 **3.125% 对 3.265%**，相差 −0.140 个百分点。减去给定拆分次数的排列期望后，相差 **+1.646** 个百分点，描述性 95% 区间为 **[−0.333, +3.612]**，5 个任务为正、5 个为负。开关变化差 −1.497，连续非空换块差 +0.543 个百分点，两者区间均跨零。无法认定有一种变化主导新败。

**3　可识别的是夹爪命令。** 变化当块及相邻各一块中，挽回组拆分 **35/46**，新败组 **176/398**。新败组超过一半的拆分发生在保持张开命令的块里（187/351）。没有动态位姿或接触证据，无法断言抓取、搬运或掉落。另在 1,920 个开发锚点中，提案与 123 互为 8 胜 8 负，**仅提案能挽回 2 个锚点，来自 2 个根，R17 接受 0 个**。开发分叉未确认稳定的阶段收益。

**唯一建议是先独立检验 Selector 提案对固定 123 的增量。** 本轮只做归档诊断。[22 局交互时间线](results/timelines.html) · [逐局表](results/episodes.csv) · [25 个胜负锚点](results/dev_discordant.csv) · [只读验收](checks/verify.json)""")
    add('## 一　终局配对与净差')
    add('P、B、S、R 分别表示 P42、BS2-42、R16、R17 的终局成功位。A 是双败挽回，D 是双胜新败，X 和 Y 分别计仅 P 成功组、仅 B 成功组内的动态成功数。终局相同不能推断执行了相同路径。')
    add(table(['范围','模型','总成功','A','D','A−D','X','Y','X+Y','分歧对 B','分歧对 P','净对 B','净对 P'],[[name,z['model'],z['success'],z['A'],z['D'],z['A_minus_D'],z['X'],z['Y'],z['X_plus_Y'],z['discord_net_vs_B'],z['discord_net_vs_P'],z['net_vs_B'],z['net_vs_P']] for k,name in [('all','全量'),('first3','前三套件'),('Long','Long')] for z in [net[k]['S'],net[k]['R']]]))
    add(table(['P,B','局数','R16 成功/失败','R16 成功率','R17 成功/失败','R17 成功率','R 对 S 挽回/新败'],[[z['P']+','+z['B'],z['n'],z['S_wins']+'/'+z['S_losses'],pct(float(z['S_rate'])),z['R_wins']+'/'+z['R_losses'],pct(float(z['R_rate'])),z['R_rescue_S']+'/'+z['R_loss_S']] for z in rows if z['scope']=='all']))
    add('下表行表示 P、B 两位，列表示 S、R 两位，全量 16 格包含零格。')
    q={z['pattern']:z['count'] for z in csvdata('quartets') if z['scope']=='all'}
    bits=['00','01','10','11']
    add(table(['PB / SR']+bits,[[b]+[q[b+r] for r in bits] for b in bits]))
    add('P、B、S 三方全败而 R 成功 5 局，三方全胜而 R 失败 16 局。[21 条完整键](results/unanimous_flips.csv) 含稳定状态哈希。其余 1 个 A 由 R16 和 R17 同时挽回。四方总成功 / Long 分别为 1938/476、1941/474、1941/476、1944/476。Long 映射为 libero_10。')
    add('独立距离核验给出 R17 的 A+D = (40+81−77)/2 = 22，前三套件为 20、Long 为 2。R16 为 (11+76−77)/2 = 5。各范围均同时以计数及逐局差校验。全量、前三套件、Long、四套件、40 个任务共 47 个范围见 [16 格](results/quartets.csv)、[分组](results/groups.csv)、[净差](results/net.csv)、[版本变化](results/net_change.csv) 和 [W/L](results/wl.csv)。')
    add('## 二　控制观察长度和任务后的短时切换')
    add(f"""R17 共 {n['requests']:,} 次真实规划，拆分 {n['splits']:,} 次。历史 `R17/src/report17.py` 第 158、183–190、257–258 行以每局相邻实际掩码不等为变化，分母为规划数减局数。**{n['mask_changes']:,}/{n['adjacent']:,} = {pct(n['mask_changes']/n['adjacent'])}** 包含打开 {n['opens']:,} 次、关闭 {n['closes']:,} 次和连续非空换块 {n['block_changes']:,} 次。只比较 Gate 开关共有 {n['gate_changes']:,} 次变化。提案遭拒时实际执行空集，未接受的提案变化不计入换块。

全轨迹共 {n['triples']:,} 个可观察三连。010 有 {n['jump010']} 次、101 有 {n['jump101']} 次，合计 {n['jumps']} 次（{pct(n['jumps']/n['triples'])}）。连续非空的 A→B→A 且 A≠B 有 {n['block_returns']} 次，占全体三连 {pct(n['block_returns']/n['triples'])}，占全非空三连 {n['block_returns']}/{n['triples111']}。回跳归到三连第三次规划，机会不足均记 NA。

主对比仅限 P=B=1。前 8 次规划固定 7 个相邻、6 个三连机会。新败 16/16、成功 1,885/1,885 合格，均排除 0 局。10 个有新败的任务内有 451 个合格成功局，其余 1,434 个成功局无同任务新败。每个新败先减同任务成功均值，再等权平均。新败回跳 3/96，成功对照合计 95/2,706，表中成功率按新败的任务构成加权，因此与直接汇总不同。""")
    titles={'jump_rate':'开关回跳','expected':'随机排列期望','excess':'回跳减期望','gate_rate':'开关变化','block_rate':'非空换块','block_return_rate':'非空往返','split_rate':'拆分','mask_rate':'任意掩码变化','distinct':'不同掩码数'}
    add(table(['前 8 次','新败','同任务成功','差','描述性 95% 区间','任务正/负/平'],[[titles[t['metric']],p3(t['failure']),p3(t['success']),pp(t['difference']),f"[{pp(t['low95'])}, {pp(t['high95'])}]",'/'.join(t[k+'_tasks'] for k in ('positive','negative','tied'))] for t in metrics if t['metric'] in titles]))
    add('除掩码数按个计，前两列为百分数，差和区间为百分点。在每个任务、每种 R17 结局内整局有放回重抽 5,000 次，种子 18042。5 个任务只有 1 个新败，重抽无法反映这些任务失败侧的离散度。没有新败缺少可比成功局。给定长度 n 和拆分数 k，随机排列期望为 k(n−k)/[n(n−1)]。两组回跳都低于该期望。扣除期望仅描述给定 k 的排列，不估计随机路由闭环表现。')
    add(table(['任务','新败数','成功数','回跳差','校正回跳差','开关变化差','非空换块差'],[[SUITE[z['suite']]+' '+z['task_id'],z['failure_n'],z['success_n']]+[pp(z[k+'_delta_pp']) for k in ('jump_rate','excess','gate_rate','block_rate')] for z in csvdata('prefix_tasks') if z['matched']=='1']))
    add('### 完整轨迹仅作描述')
    def fullrow(g):
        x=pf[g];o=x['order'];t=x['timing'];mm=x['episode_mean']
        return [LABEL[g],x['episodes'],f"{mm['requests']:.2f}"]+[pct(mm[k]) for k in ('split_rate','gate_rate','block_rate','jump_rate')]+[f"{t['first_split_median']} / {t['first_jump_median']}",'/'.join(str(o[k]) for k in ('no_split','split_no_jump','split_jump_before_last_request','split_jump_on_last_request'))]
    add(table(['组','局数','均规划','拆分','开关变化','非空换块','回跳','首次拆分 / 回跳中位序号','无拆 / 拆未跳 / 末次前跳 / 末次才跳'],[fullrow(g) for g in ('A','00_fail','D','11_success')]))
    add('以上各率先按局计算再取均值，中位序号仅统计发生过该事件的局，序号从 0 开始。D 的 11 个有回跳局中，8 局首次回跳在前 8 次之后。前缀控制观察长度，也因此遗漏后段。A 有 4 局出现回跳，其中 1 局首次在前缀之后。所有回跳都在首次拆分之后，终止可能发生在最后一块中间。失败轨迹到达步数上限，累计次数易受长度影响。不能将分叉后相同序号当作相同状态。详见 [逐局](results/prefix_episodes.csv)、[同任务配对](results/prefix_matched.csv)、[逐任务](results/prefix_tasks.csv)、[前缀区间](results/prefix_metrics.csv) 和 [全程描述](results/prefix_full.csv)。')
    add('## 三　能定位到夹爪命令，无法判定物理阶段')
    add(f"""正式档案保存了每局稳定后的初始仿真状态、每次规划的两步槽号和 8×7 计划、逐控制步 7 维实际命令及终局。命令、路由和终局缺失率均为 0。逐步夹爪关节数值、物体位姿、接触与任务谓词缺失率均为 100%。每次规划的本体和图像只有哈希，不能还原实值。抽屉、炉灶等不套用抓放阶段。所有任务均无法从这些字段确认接近、抓取成功、持物移动、释放、接触或掉落。

原生映射 sign(1−2g)，+1 是闭合命令，−1 是张开命令。只读取排除 30 步稳定动作后的 {d['control_steps']:,} 条已执行命令，逐字节对照每块计划的执行前缀。{d['truncated_last_plans']:,} 局末块不足 8 步，排除未执行的 {d['discarded_planned_steps']:,} 步。无零命令。变化 {d['command_changes']:,} 次，其中 {d['boundary_changes']:,} 次跨块，块首与本局上一步执行命令比较，首步不与稳定动作比较。块内多变含至少两次变化。依据与源码行号见 [字段清单](checks/fields.json)。""")
    add('### 命令变化附近的拆分与回跳')
    def eventrow(g,kind,win,title):
        z=e[g][kind][win];return [LABEL[g],title,z['episodes'],f"{z['splits']}/{z['plans']}",pct(z['split_rate']),pct(z['split_share']),f"{z['bounces']}/{z['bounce_opps']}",pct(z['bounce_rate']),z['overlap_plans']]
    add(table(['组','窗口','局数','拆分/规划','窗内拆分率','占全组拆分','回跳/机会','回跳率','重叠规划'],[eventrow(g,'change',win,title) for g in ('A','00_fail','D','11_success') for win,title in [('near','变化 ±1'),('outside','窗外')]]))
    add('±1 窗口将变化前一块、当块、后一块按局和规划去重。重叠规划指落在至少两个变化窗口的请求。回跳机会按三连结束位置计，前两次可以在窗外。下表按命令当块互斥分组，分母按规划汇总，长轨迹贡献较大。')
    add(table(['组','当块事件','局数','拆分/规划','块内拆分率','占全组拆分','回跳/机会','回跳率','重叠规划'],[eventrow(g,k,'on',EVENT[k]) for g in ('A','D') for k in ('hold_open','hold_close','close','open','multi')]))
    add('挽回组按拆分次数看，保持张开、保持闭合各 29 次。按事件内拆分率看，多变块 15/16 最高，但仅来自 4 局。新败组保持张开占全部拆分 187/351，变化附近拆分率 44.22%，窗外 36.61%。夹爪变化发生在本次选路之后，存在长局反复变化和任务构成差异，不能将当前或未来事件作为路由原因。[全部事件与偏移窗](results/events_stats.csv) 和 [40,451 次请求](results/events_requests.csv) 可按键追查。')
    add('### 22 局时间线')
    add('以下序号均从 0 起。换块限定相邻两次都非空。命令列给出第一处变化的规划序号及类别，括号内为有变化的块数。完整掩码游程、夹爪每次变化的控制步、首次任意掩码变化、原始文件和行定位在 [时间线 CSV](results/timelines.csv) 与 [离线交互图](results/timelines.html)。')
    def mini(t):
        changes=t['gripper_change_plans'].split()
        des='NA' if changes==['NA'] else changes[0].split('=')[0]+EVENT[changes[0].split('=')[1]]+f"（{len(changes)}）"
        return [t['group'],who(t),''.join(t[x] for x in 'PBSR'),t['requests'],t['first_split'],t['first_block_change'],t['first_jump'],des,t['steps'],t['wave']+'/'+t['slot']]
    add(table(['组','任务/初态','PBSR','规划','首拆','首换块','首回跳','首个命令变化（块数）','终止步数','波/槽'],[mini(t) for t in ts]))
    add('A 的 6 局来自 4 个任务，D 的 16 局来自 10 个任务。22 局均有多条实际路径，A 有 6/6、D 有 13/16 用过非 123 的三块组合。分别与 P42、BS2-42 对比，44 对首次规划动作差异均在首次掩码不同的规划，首次输入差异均在下一次。全量另有 559 局整局仅走 P42，559 局命令摘要与终局都和 P42 一致。整局仅走 123 有 0 局，不存在同静态掩码而结局不同的异常。详见 [首次差异](results/first_differences.csv)。')
    add('## 四　独立生成的开发根上，一次干预带来多少增量')
    add(f"""R17 开发分叉与官方初态隔离，曾用于选择 R17 正则系数，不能作为独立测试。160 个开发波的 640 条 P42 母轨迹，每条 3 个锚点，合计 {dv['n']:,} 个。按根、控制步、规范状态、输入、图像、本体、噪声、槽号和剩余步数比对。{dv['reuse123']} 个提案恰为 123，直接引用同一分叉，实际独立分叉记录 {dv['distinct_forks']:,} 条。只在锚点改变一次规划，之后恢复 P42。根内锚点相关，下表根数不跨行相加。""")
    def wlt(title,z):
        return [title,z['n'],z['roots'],wl(z),z['both_success'],z['both_fail'],z['nonzero_roots']]
    add(table(['干预对照','锚点','根','W/L','同胜','同败','胜负涉及根'],[wlt(label,x) for label,x in [('U* 对 P42',dv['u_vs_p']),('123 对 P42',dv['b123_vs_p']),('U* 对 123',dv['u_vs_123']['all']),('U* 对 123，排除相同提案',dv['u_vs_123']['different'])]]))
    add('P42 母轨迹原本失败的 57 个锚点里，U* 与 123 同时挽回 8 个，U* 独有 2 个（2 根），123 独有 3 个（2 根），都未挽回 44 个。反向情形，即 P42 和 123 都成功而 U* 失败，有 5 个锚点（5 根）。三路事后最优比两条固定干预的事后最优多 (1,876−1,874)/1,920 = **0.104 个百分点**。这只是已有提案提供的事后机会，无法在线先知，也不代表 21 条路径的上限。')
    add(table(['开关','决定','锚点','根','已挽回或可挽回','新增或避免失败','胜负涉及根'],[[v,desc,r['n'],r['roots'],r['wins'],r['losses'],r['nonzero_roots']] for v in ('R16','R17') for f,desc in [('accept','接受'),('reject','拒绝')] for r in [dv['gate'][v][f]]]))
    add('表中接受行是实际单次干预的挽回和新败，拒绝行是漏掉的挽回和避免的新败。U* 的 10 个正例来自 9 根，15 个负例来自 14 根，合计 23 个不同根。R17 接受 486 个，接住 2 个正例、放入 5 个负例，净 −3/1,920。接住的两次 123 也能成功，两个 U* 独有正例被 R16 与 R17 全部拒绝。R16 接受 38 个，净 −1/1,920。开发单次干预与官方每次重决策的总体变化方向不同，不能把这两种收益互换。')
    add('### 只看锚点前已经发生的事件')
    add('为对齐时间，下面的官方两列也使用前一块事件，给出该事件后一次规划的拆分数 / 机会。首块无历史单列。开发列的 W/L 都相对 P42，R17 列仅数接受子集。')
    context=[]
    for z in csvdata('dev_events'):
        event=z['prev_event']
        def ctx(g):
            b=e[g][event]['after']
            if event=='unknown':
                first=[t for t in ts if t['group']==g]
                return f"{sum(t['first_split']=='0' for t in first)}/{len(first)}"
            return f"{b['splits']}/{b['plans']}"
        context.append([EVENT[event],ctx('A'),ctx('D'),z['n'],z['roots'],z['u_wins']+'/'+z['u_losses'],z['b123_wins']+'/'+z['b123_losses'],z['r17_accept_n'],z['r17_accept_wins']+'/'+z['r17_accept_losses']])
    add(table(['前一块','A 拆分','D 拆分','开发锚点','根数','U* W/L','123 W/L','R17 接受','接受 W/L'],context))
    add('前一块多变后，A 的拆分比 D 密集。开发仅有 23 个这种锚点，U* 对 P42 为 1/0，固定 123 为 2/0，开关接受的 6 个均为平局。前一块保持张开后，D 的拆分有 175/351 在此，开发接受组为 1/4，但 U* 与 123 各自对 P42 都是 6/9。描述上有局部同向现象，不能确认一致的阶段收益。分叉不检验连续往返的因果作用，未把同根三个稀疏锚点当作相邻请求。')
    add('全部状态键、真实终局、分数、接受位、最近一次命令变化及距锚点步数见 [开发三路配对](results/dev_triples.csv) 与 [25 个非零锚点](results/dev_discordant.csv)。[事件分组](results/dev_events.csv) 和 [三路 8 格及开关分解](results/dev_summary.json) 同时保留独立根数。')
    add('## 五　唯一下一步与可证伪条件')
    add('**先独立检验冻结 Selector 相对固定 123 是否提供稳定的额外挽回。** 当前仅有 2 个独有机会，且 123 另有 3 个。两次都被拒绝说明 Gate 确实有漏失，但两根不足以确定先改收益监督有更大价值。校正回跳没有跨任务一致方向，也不足以支持加入时间连续性规则。最大不确定性是有信息的独立根过少，而且开发分叉只覆盖 P42 母轨迹上的单次干预。')
    add('最小实验只做一次预注册、同状态的 U* 与 123 对照。在未参与选权的新开发根上固定 R16 Selector、P42 母轨迹和干预后续跑 P42 的规则，忽略 Gate。预先锁定根数、采样和分析。主指标按全部锚点计“仅 U* 挽回数减仅 123 挽回数”除以总锚点数，按任务分层、整根重抽。若净值非正，样本内的额外挽回假设不成立。若为正但区间跨零，仍无足够证据。该实验本轮未执行。将来若锁定新版本，须独立冻结训练及选权规则，再按 R17 协议完整评测 2,000 局并测同场 B1、模块和逐任务平均耗时。')
    add('## 六　来源与复核')
    add(f"""静态 P 来自 `../R14B/recordings/P42`，B 来自 `../R14C/recordings/BS2-42`，S、R 来自 `../R16/recordings` 和 `../R17/recordings`。各只接受签名中的 500 个正式波，每波 4 槽。四方各 40×50 个合法键，每套件各 500 局，冲突和未配对均为 0。按套件、任务号、初态号、稳定后 FP64 状态哈希连接，再核对波槽、首帧、首个输入与本体哈希、初噪和协议。只读历史文件，未导入历史运行入口，未加载模型，未新增仿真、训练或正式评测。

- R17 权重 SHA256 为 `{EXPECTED}`。
- 部署清单 SHA256 为 `{src['files']['../R17/plans/deployment.json']}`。
- [运行签名](plans/analysis.json) 记录固定分析规则、CPU 环境、源回执及脚本哈希。[正式来源](checks/sources.json) 和 [开发来源](checks/dev_sources.json) 保留逐文件摘要、版本签名和字段映射。
- 所有索引从 0 开始。逐局表 source 路径相对 R18A，开发母轨迹、分叉路径相对 R17。CSV 为 UTF-8，NA 或空字段表示没有机会或未发生。实际路径用 P42 或升序块号表示。

在工作目录运行以下只读核验。程序从历史正式波、逐局与请求、母轨迹和分叉重建各表并逐字节比对，再独立重计键集合、W/L、16 格、净差、槽位、前缀、事件及开发终局。任一不一致都会非零退出。

```bash
cd /home/jmguo/code/LooSkip/Agent/R18A
bash reproduce_commands.sh --verify
```

同签名复跑使用 `bash reproduce_commands.sh`，独立会话入口为 `bash launch.sh`。同签名已存在的产物逐项检查并复用，签名变化时隔离保存旧结果。""")
    emit_text('RETURN.md','\n\n'.join(parts)+'\n',verify)
    print('report built and compared' if verify else 'report ready')
if __name__=='__main__':report('--verify' in sys.argv)
