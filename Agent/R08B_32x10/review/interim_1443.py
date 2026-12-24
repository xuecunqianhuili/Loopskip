"""Dated snapshot from complete groups only. Run with PYTHONPATH=src, easywam python -B."""
import io,csv
from pathlib import Path as P
from guard import read
from journal import encode,decode,hashobj,locked_asset
from paths import KEYS,need
import paired,verify
base=P('review/interim_20261220_1443');base.mkdir(exist_ok=True)
ids=('A4','M1','A0','A1')
def save(f,rows):
    b=io.StringIO()
    w=csv.DictWriter(b,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
    w.writeheader();w.writerows(rows)
    locked_asset(base/(f+'.csv'),b.getvalue().encode())
def load(f):
    with open('results/'+f+'.csv') as sf:rows=[r for r in csv.DictReader(sf) if r['id'] in ids]
    save(f,rows)
    return {r['id']:r for r in rows}
summary=load('summary');timing=load('latency');load('per_task')
plan=[decode(l) for l in P('plans/episodes.jsonl').read_bytes().splitlines()]
names={(r['suite'],r['task_id']):r['task_name'] for r in plan}
protocol=hashobj(read('plans/protocol.json'))
ds={};proof={}
for i in ids:
    path=P('results')/i/'episodes.jsonl'
    rows=[decode(l) for l in path.read_bytes().splitlines()]
    ds[i]=paired.index(rows,protocol,names,i)
    sig=read(f'checkpoints/{i}/signature.json')
    need(sig['topology']==hashobj(read('plans/topology.json')) and sig['plan']==hashobj(plan) and sig['protocol']==protocol,'protocol')
    g3=read(f'checks/{i}/determinism.json')
    need(g3['mismatches']==0 and g3['episodes']==112 and g3['signature']==sig,'G3')
    need(all(read(f'checks/{i}/gates.json')[k]=='PASS' for k in ('G0','G1','G2','G3')),'gate')
    for j,r in enumerate(rows):
        need(r['signature']==sig and r['batches']==[4]*r['requests'] and r['requests']==(r['steps']+9)//10,'B4')
        need(all(r[k]==v for k,v in plan[j].items()),'binding')
    need(sum(r['success'] for r in rows)==int(summary[i]['success']),'score')
    for s in ('spatial','object','goal','long'):need(sum(x['success'] for x in rows if x['suite']==s)==int(summary[i][s]),'suite')
    need(all(ds[i][k]['first_frame_hash']==ds['A4'][k]['first_frame_hash'] for k in KEYS),'frame')
    proof[i]=dict(sha256=verify.digest(path),G3=g3['episodes'],signature=sig)
pairs=[];changes=[]
scopes=[('all',KEYS,2000),('long',KEYS[-500:],500)]
for label,sel in [('4',[4]),('6',[6]),('8',[8]),('468',[4,6,8]),('other',[0,1,2,3,5,7,9])]:
    scopes.append(('long/'+label,[k for k in KEYS if k[0]=='long' and k[1] in sel],len(sel)*50))
for label in ('A1-A0','A0-A4','A1-A4','M1-A4','A0-M1','A1-M1'):
    x,y=label.split('-')
    for scope,keys,n in scopes:
        z=paired.paired(ds[x],ds[y],keys,n)
        diff=[int(ds[x][k]['success'])-int(ds[y][k]['success']) for k in keys]
        need(diff.count(1)==z['W'] and diff.count(-1)==z['L'] and sum(diff)==z['net'],'sign')
        if scope in ('all','long'):
            ci=paired.interval(diff)
            need(ci==verify.ci(diff),'bootstrap')
            z.update(ci)
        pairs.append(dict(pair=label,scope=scope,**z))
    for k in KEYS:
        a,b=ds[x][k],ds[y][k]
        if a['success']!=b['success']:
            changes.append(dict(pair=label,suite=k[0],task_id=k[1],init_state=k[2],task_name=names[k[:2]],wave=a['wave'],slot=a['slot'],
                change='W' if a['success'] else 'L',state_hash=a['stabilized_state_hash'],candidate=a['actions_hash'],control=b['actions_hash']))
save('paired',pairs);save('changes',changes)
locked_asset(base/'verification.json',encode(dict(scope='four complete configurations only',sources=proof,paired_full=2000,paired_long=500,state_mismatches=0,first_frame_mismatches=0,duplicates=0)))
def row(a):return '| '+' | '.join(map(str,a))+' |'
def header(s):return [row(s.split()),row(['---']*len(s.split()))]
def pair(label,scope='all'):return next(x for x in pairs if x['pair']==label and x['scope']==scope)
def tm(i,k='active_s'):return float(timing[i][k])/60
a=pair('A1-A0');m=pair('M1-A4')
out=['# R08-B 阶段总结 · 2026 年 12 月 20 日','',
    '快照时间为北京时间 22:43（UTC 14:43）。已提交 **9,728 / 34,000 局（28.6%）**，其中 4 个配置各完成 2,000 局。A2 已完成 1,728 局，只计进度。','',
    '## 目前能回答什么','',
    f"1. **额外动作循环放在哪个阶段？** 还不能判断。N2 下 A1 与 A0 同为 {a['candidate']}/2,000。A1 挽回 {a['W']} 局、同时新增 {a['L']} 局失败。Spatial 和 Object 合计多 9 局，Goal 和 Long 合计少 9 局。缩短核心同时改变 late 读取。时序问题要看 A2−A3 和 A5−A6。",
    '2. **视觉第五轮通过哪个位置获益？** 尚无完整配对。VC−A4 检验新增一轮经视觉末端传播的效果，V2−VC 单独检验动作第四轮改读视觉第五轮的效果。',
    f"3. **保留官方动作，换 P1 视觉能挽回多少？** M2 尚无正式全量结果。M1 两塔均为 P1，使用 30 个独立块，相对 A4 挽回 {m['W']} 局、新增 {m['L']} 局失败，无法单独归因给视觉侧。两源本体投影参数逐字节相同，所有配置固定使用 E 的投影。",'',
    '## 四个完整配置','',
    '各套件分母 500。A4 同时是 V0、M0，只计一次。Δ 为成功局数差。四组 Kv 均为 4，N2 与 N5 的 d 分别为 0.5 和 0.2。A1 核心读第 3、4 轮，另三组读 1–4 轮。','']
out+=header('ID 视觉/动作 N Ka Spatial Object Goal Long 总成绩 ΔA4 ΔM1 距1950/1970')
for i in ids:
    r=summary[i]
    out.append(row([i,r['vision']+'/'+r['action'],r['N'],r['ka'],*[r[k] for k in ('spatial','object','goal','long')],f"{r['success']}/2000（{r['pct']}%）",r['net_A4'],r['net_M1'],r['gap_1950']+'/'+r['gap_1970']]))
out+=['',f"目前最高为 A0、A1 并列，距阶段目标还差 {summary['A0']['gap_1950']} 局，距最终目标差 {summary['A0']['gap_1970']} 局。两者均保留官方共享核心。所有 17 组仍按冻结队列执行。",'',
    '## 逐局配对','',
    '四组原始记录按套件、官方任务 ID、初态索引严格一一对应，稳定后模拟器状态和首帧均无不一致。候选在前。W 为挽回，L 为新增失败。差值和区间单位为百分点。','']
out+=header('比较 范围 候选/对照 同成 同败 W L 净胜 差值 95%配对区间 双侧p')
for r in pairs:
    if r['scope'] not in ('all','long'):continue
    out.append(row([r['pair'],'全量' if r['scope']=='all' else 'Long',f"{r['candidate']}/{r['control']}",r['both_success'],r['both_failure'],r['W'],r['L'],f"{r['net']:+d}",f"{r['delta_pp']:+.2f}",f"[{r['ci95_lo_pp']:+.2f}, {r['ci95_hi_pp']:+.2f}]",f"{r['p']:.4f}"]))
out+=['','双侧精确 McNemar 检验。区间按任务内成对重抽 50 个初态，固定种子 42，10,000 次百分位数法，条件为当前任务集合。这里均为探索性比较，预先指定的 8 项机制检验尚未凑齐，未进行 Holm 校正。没有证据支持按当前排名选策略。','',
      '## Long 分解','',
      '列出零基官方任务 ID。前三行各 50 局，最后一行 350 局。W/L 为逐局挽回与新败。','']
out+=header('任务 A4 M1 A0 A1 A1−A0的W/L M1−A4的W/L')
for label,scope in [('4','long/4'),('6','long/6'),('8','long/8'),('其余七项','long/other')]:
    p=pair('A1-A0',scope);q=pair('M1-A4',scope)
    out.append(row([label,q['control'],q['candidate'],p['control'],p['candidate'],f"{p['W']}/{p['L']}",f"{q['W']}/{q['L']}"]))
out+=['']+[f"- {t} 号任务为 "+chr(96)+names['long',t]+chr(96)+'。' for t in (4,6,8)]
out+=['','## 时间和资源','',
      '使用 easywam 和指定的 vla-evaluation-harness 提交 a7d3f9d7f2beee0e834ed713ed0496be55cc6fd8。GPU 1–7 的物理 UUID、EGL 和槽位固定，每波四局同步，结束槽占位。有效时间为已提交波次运行区间的并集。墙钟从首次正式服务启动至完成，含让行与恢复。峰值是模型进程 PyTorch 分配量。','']
out+=header('组 有效分钟 墙钟分钟 局/小时 B4批p50/p95毫秒 请求p50/p95毫秒 占位率 峰值GiB')
for i in ids:
    r=timing[i];q=lambda k:f"{float(r[k]):.1f}"
    out.append(row([i,f'{tm(i):.2f}',f"{tm(i,'wall_s'):.2f}",q('episodes_h'),q('b4_ms_p50')+'/'+q('b4_ms_p95'),q('request_ms_p50')+'/'+q('request_ms_p95'),q('padding_pct')+'%',f"{int(r['peak_bytes'])/2**30:.2f}"]))
out+=['',f"A1 相对 A0 的有效时间减少 {tm('A0')-tm('A1'):.2f} 分钟（{100*(1-tm('A1')/tm('A0')):.1f}%），但 Long 少 8 局。A4 的有效运行时间在 40 分钟内，含等待的实际墙钟超过 40 分钟。M1 有效时间超出约 {round((tm('M1')-40)*60)} 秒。共享负载会影响耗时，B1 独占微基准仍待测。",'',
      '## 预计完工时间','',
      '1. **当前阻塞。** GPU 5 新增外部进程，可用显存约 4.2 GiB。已让行，固定拓扑不变。下次复查为北京时间 12 月 20 日 23:03。A2 剩 68 波、272 局，全部为 Long。守候恢复后先核对签名、提交和 G3。',
      '2. **正式闭环。** 剩余 24,272 局。按 A2 剩余 Long 约 8–13 分钟、A3 约 26–32 分钟、其余 11 组 N5 各约 40 分钟估算，有效评测约 8 小时。另计 13 组启动与 G3。恢复后连续运行约 9–10 小时，按前期让行和恢复开销预留 14–17 小时。若北京时间 23:03 恢复，预计 12 月 21 日 13–16 时完成闭环。持续冲突将顺延。',
      '3. **最终验收。** B1 要等待 R08 训练与评测队列全部释放。快照时 R08 训练端估计还需约 21 小时。若该速度维持，六项评测各按约 40 分钟估算，再留 B1 与复核时间，暂看北京时间 12 月 22 日凌晨或更晚。这是条件估计，资源释放没有承诺日期。','',
      '## 证据与边界','',
      '17 个配置已通过真实输入结构和数值核验。A4、M1、A0、A1、A2 均有覆盖 7 张卡和四套件的 112 局 G3 零差异记录。仅四个完整组进入本报告，所有自检和重放均单独计数。最终全矩阵复算尚未完成。','',
      '固定快照的[配对表](review/interim_20261220_1443/paired.csv)、[逐局变化索引](review/interim_20261220_1443/changes.csv)、[成本表](review/interim_20261220_1443/latency.csv)和[签名核对记录](review/interim_20261220_1443/verification.json)可独立复查。最新状态见 [STATUS.json](STATUS.json)，滚动报告见 [RETURN.md](RETURN.md)。']
locked_asset('INTERIM_20261220_1443.md',('\n'.join(out)+'\n').encode())
print('ok',len(pairs),len(changes),len(out))
