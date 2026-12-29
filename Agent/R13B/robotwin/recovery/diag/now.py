"""Read-only summary of the two accelerated evaluations, including idle wall time."""
from datetime import datetime,timedelta,timezone
from pathlib import Path
import json
import signal
signal.signal(signal.SIGPIPE,signal.SIG_DFL)
base=Path(__file__).resolve().parents[1]
gr=base.parents[1]/'robocasa_gr1'
east=timezone(timedelta(hours=8))
now=datetime.now(east)
def get(p):
    return json.loads(Path(p).read_text())
def status(path,title,name):
    s=get(path/'STATUS.json')
    stamp=datetime.fromisoformat(s.get('beijing',s.get('time')))
    stale=(now-stamp).total_seconds()>110
    n=s['verified']
    target=s['expected']
    print(title, s['stage'],s.get('phase') or '', f'{n}/{target}', 'GPU 槽位', ', '.join(s['workers']) or '无',
          '采样',stamp.strftime('%H:%M:%S'))
    if s.get('why'):print('  ',s['why'][-330:])
    if s['stage']=='COMPLETE':return s
    if stale or not Path('/proc',str(s['controller'])).exists():
        print('  状态已过期或控制器已退出，请核查',path/'run');return s
    if not n or s['stage']!='RUNNING':return s
    samples=[]
    with (path/'logs/monitor.log').open() as log:
        for line in log:
            f=line.split(maxsplit=4)
            if len(f)<4 or f[1] not in ('RUNNING','WAITING') or not f[name].isdigit():continue
            t=datetime.fromisoformat(f[0])
            if t>stamp:continue
            if int(f[name])==0:
                samples.clear()
            else:samples.append((t,int(f[name])))
    for minutes in [15,60]:
        if not samples:continue
        t0,n0=min(samples,key=lambda row:abs((stamp-row[0]).total_seconds()-60*minutes))
        seconds=(stamp-t0).total_seconds()
        if not (minutes*54<=seconds<=minutes*66 and n>n0):continue
        rate=(n-n0)*3600/seconds
        end=stamp+timedelta(hours=(target-n)/rate)
        print(f'  过去约 {minutes} 分钟新增 {n-n0} 局，折合每小时 {rate:.1f} 局，若速度不变则约 {end:%m-%d %H:%M} 完成')
    return s
print(f'北京时间 {now:%Y-%m-%d %H:%M:%S}')
for d in (gr,base.parent):
    s=get(d/'STATUS.json')
    print(d.name,'训练更新',s['global_step'],'/',s['step_goal'])
f=get(gr/'run/eval.json')
if f['stage']=='COMPLETE':
    result=get(f['report'])['per_condition']['tabletop']
    print('GR1 F 原渲染设置',result['n'],'局已结束，成功',result['successes'],'局。与新 E 分开报告。')
status(gr/'official_e_fp32','GR1 E',2)
t=status(base,'RoboTwin F',3)
if t.get('phase')=='GATES' and t.get('primary'):
    p=t['primary']
    c=t['checks'].get(p['uuid'],{})
    print('  主卡自检',c,'不计入正式结果')
    if 'renderer' in p:
        print('  策略 GPU',p['id'],'仿真 GPU',p['renderer']['id'])
    print('  当次快照 GPU 0 至 7 空闲 MiB', [r['free_mib'] for r in sorted(t['gpu'],key=lambda r:r['id'])])
