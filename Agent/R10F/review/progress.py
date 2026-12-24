"""Intermediate report from sealed cases only. Refuse to change a published report."""
from common import *
from collections import Counter
from datetime import datetime
from zoneinfo import ZoneInfo
import math
path=OUT/'RETURN.md'
assert not (C/'final_validation.json').exists() and not (C/'G4.json').exists()
base=path.read_text()
data={}
cfg=read(OUT/'plans/design.json')
cases=cfg['reference']+cfg['formal']
t=datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%m 月 %d 日 %H:%M')
lines=[f'**北京时间 {t} 的阶段结果。** 各组 500 波、2,000 局。仅列已通过 G4 且发布完整逐局文件的组。四组新增计分全部完成前，不下替换结论。', '', '|组别|来源|成功数|成功率|Spatial|Object|Goal|Long|整轮分钟|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
for case in cases:
    gate=C/f'G4_{case}.json'
    if not gate.exists():continue
    x=read(gate);assert x['status']=='PASS'
    folder=OUT/'results'/case
    p=folder/'episodes.jsonl'
    r=read(folder/'run.json')
    assert digest(p)==x['cases'][case]['episodes_sha256']==r['episodes_sha256']
    assert digest(folder/'run.json')==x['cases'][case]['run_sha256']
    rows=data[case]={}
    for line in p.open():
        d=json.loads(line)
        k=(d['suite'],d['task_id'],d['episode'])
        assert k not in rows
        rows[k]=(int(d['success']),d['initial_state_sha256'],d['first_frame_sha256'],d['wave'],d['slot'])
    assert len(rows)==2000
    count=sum(t[0] for t in rows.values())
    parts=[sum(t[0] for k,t in rows.items() if k[0]==s) for s in SUITES]
    row=[case.replace('_','-'),'复用' if r['reused'] else '实测',count,f'{count/20:.2f}%',*parts,f"{r.get('full_elapsed_s',r['wall_s'])/60:.2f}"]
    lines.append('|'+'|'.join(map(str,row))+'|')
lines+=['','|噪声|比较|W/L|净胜|双侧精确 p|','|---|---|---:|---:|---:|']
for seed in ['42','43']:
 for pair in ['F5-F3','F5-C5','C5-C3','F5-C3','F3-C3']:
    a,b=[data.get(m+'_'+seed) for m in pair.split('-')]
    if not a or not b: continue
    assert a.keys()==b.keys() and all(a[k][1:]==b[k][1:] for k in a)
    c=Counter(a[k][0]-b[k][0] for k in a)
    w,l=c[1],c[-1]
    p=min(1.,2*sum(math.comb(w+l,i) for i in range(min(w,l)+1))/2**(w+l))
    lines.append(f'|{seed}|{pair}|{w}/{l}|{w-l:+d}|{p:.6g}|')
lines.extend(['','尚待完整验收的组为 '+'、'.join(k for k in cases if k not in data)+'。上述历史耗时取原评测记录。每组 60 分钟目标仅用于本轮新增计分整轮，完整统计与区间在最终独立复算后发布。',''])
previous=OUT/'review'/('RETURN_'+digest(path)+'.md')
if not previous.exists():os.link(path,previous)
text=base[:base.index('**')]+'\n'.join(lines)+'\n'+base[base.index('12 月 23 日按最新授权'):]
if (C/'transfer_gpu7.json').exists():
    assert all(read(C/f'transfer_gpu{i}.json')['status']=='PASS' for i in range(8))
    text=text.replace('物理 0–6 已通过迁移复测，14 波共 56 局次的非计时轨迹一致，7 号卡有足够容量时单独验证。','物理 0–7 已通过迁移复测，16 波共 64 局次的非计时轨迹一致。7 号卡在 12:26 通过复测后加入 C5-42。')
tmp=OUT/'runtime'/f'partial_{os.getpid()}.md'
with tmp.open('x') as f:f.write(text);f.flush();os.fsync(f.fileno())
assert not (C/'G4.json').exists()
tmp.replace(path)
print('\n'.join(lines))
