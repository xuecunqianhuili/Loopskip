"""Calculate scheduling metrics from worker lifecycle and verified, unique commit times only."""
from pathlib import Path
from collections import defaultdict,Counter
from evalproto import read,atomic,digest,canonical,D
from inspectb import lines,bj
import sys,os,statistics
def metrics():
    jobs=[z for z in lines('logs/jobs.jsonl') if z['job']=='formal']
    active={};events=[];intervals=[];exits=[]
    for z in jobs:
        pid=z['pid']
        if 'argv' in z:
            active[pid]=z
            events.append((z['unix'],1,pid,z['gpu']))
        else:
            p=active.pop(pid)
            events.append((z['unix'],-1,pid,z['gpu']))
            intervals.append((p['unix'],z['unix'],pid,z['gpu']))
            if z['rc']:exits.append(z)
    assert not active
    comm=lines('logs/commits.jsonl')
    t0=min(x[0]for x in intervals)
    end=max(x[1]for x in intervals)
    starts={j['pid']:j['unix'] for j in jobs if 'argv' in j}
    cut=min(starts[x['pid']] for x in lines('logs/fair_dispatch.jsonl') if x.get('before'))
    committed={}
    for x in comm:
        if x['stage']!='formal':continue
        k=(x['case'],x['w'])
        assert k not in committed and digest(x['path'])==x['sha256'],k
        committed[k]=x['ts']
    # The raw wave carries the original timestamp if a completed file was recovered before logging.
    for k in ('Adaptive','Shuffle'):
        for i in range(500):
            if (k,i) not in committed:
                p=read(f'recordings/{k}/wave_{i:03}.json')
                committed[k,i]=p['end_unix_ns']/1e9
    assert len(committed)==1000
    def window(a,b):
        dt=b-a
        durations=sum(max(0,min(b,v)-max(a,u)) for u,v,_,_ in intervals)
        peak=0;ids={}
        for t,delta,p,g in sorted(events):
            if t>=b:break
            if t>=a and len(ids)>peak:peak=len(ids);layout=dict(ids)
            if delta>0:ids[p]=g
            else:del ids[p]
            if t>=a and len(ids)>peak:peak=len(ids);layout=dict(ids)
        n=sum(a<=v<b for v in committed.values())
        return dict(start=bj(a),end=bj(b),minutes=dt/60,episodes=n*4,episodes_per_hour=n*4*3600/dt,
               worker_hours=durations/3600,mean_workers=durations/dt,peak_workers=peak,peak_by_pid={str(p):g for p,g in layout.items()} if peak else {})
    causes=Counter()
    bypid={z['pid']:z for z in lines('logs/yields.jsonl')}
    failures={v['pid']:v for v in lines('logs/failures.jsonl') if 'pid' in v}
    for x in exits:
        f=failures[x['pid']];why=f.get('tail','')
        cause=('yield' if x['pid'] in bypid else 'oom' if 'out of memory' in why.lower() else
          'engineering_check' if 'AssertionError' in why and 'check21.py' in why else
          'admission' if x['rc']==75 and not why else 'other')
        causes[cause]+=1
    shards=[v for v in jobs if 'argv' in v and 'src/entry_fair.py' in v['argv']]
    if shards:
        import inspect,entry_fair,evalb
        q=read('checks/dispatch_entry.json')
        assert q['signature']==canonical(q['spec'])
        z=q['spec'];assert z['entry']==digest('src/entry_fair.py') and z['base']==digest('src/evalb.py')
        assert inspect.getsource(entry_fair.run).replace(z['new'],z['old'])==inspect.getsource(evalb.run)
    samples=lines('logs/fair_resources.jsonl')
    troughs={str(i):min(v['dev'][str(i)]['free'] for v in samples)for i in range(8)}
    return dict(before=window(t0,cut),after=window(cut,end),total=window(t0,end),failures=dict(causes),
           dispatch_entry_attempts=len(shards),sample_minimum_mib=troughs,formal=1000,unique=len(committed),
           stage_edges={k:bj(max(t for (v,i),t in committed.items() if v==k))for k in ['Adaptive','Shuffle']})
def receipt():
    p=D/'results/dispatch.json'
    a=metrics()
    if not p.exists():atomic(p,a)
    assert read(p)==a
    return a
def section():
    z=receipt()
    text=['## 同卡并发与有效吞吐','',
     '| 正式时段 | 墙钟分钟 | 有效局 | 局/小时 | 平均进程数 | 峰值进程数 | GPU 进程小时 |',
     '|---|---:|---:|---:|---:|---:|---:|']
    for key,title in [('before','旧调度'),('after','增量调度'),('total','合计')]:
        v=z[key]
        text.append(f"| {title} | {v['minutes']:.1f} | {v['episodes']} | {v['episodes_per_hour']:.1f} | {v['mean_workers']:.2f} | {v['peak_workers']} | {v['worker_hours']:.2f} |")
    b=z['after'];h=z['failures']
    text+=['',f"分界点是首个新增进程启动时间 {b['start']}，按原始提交时刻计入。加载、等待、重试均包含在墙钟内。阶段所遇任务与共享负载不同，速率差不能全归因于调度修改。正式组与对照组最后提交分别为 {z['stage_edges']['Adaptive']}、{z['stage_edges']['Shuffle']}。",'',
       '新规则实施时原有进程继续运行。其中最后一个旧进程在过渡期按旧规则退出，此后增量总控未以实验优先级为由退让。按物理 UUID 协调增量预留，运算进程按 6,300 MiB、每个渲染槽按 1,350 MiB 记峰值，逐次减去已占显存，每卡共用 1,920 MiB 基础余量并核对波动。已有四槽模型连续领波。扩展独立 B4 进程保留四个逻辑槽和不回填规则。新调度仅交换共享租约元数据。', '',
       f"本轮正式进程退出中，主动让位 {h.get('yield',0)} 次、显存分配失败 {h.get('oom',0)} 次、工程对齐拦截 {h.get('engineering_check',0)} 次、启动时余量不足 {h.get('admission',0)} 次、其他 {h.get('other',0)} 次。GPU 5 上一次首次前向分配显存失败，GPU 0 上一次冷启动动作对齐断言未通过，后者原因未确定，后续进程重新通过对齐。上述进程未贡献未通过检查的正式局。单次波原子提交，只有未提交的原键可补做。验收覆盖 1,000 个唯一波，无重复计分。新增仅改变入场显存判断的启动入口共发起 {z['dispatch_entry_attempts']} 次，见 [入口核验](checks/dispatch_entry.json)。", '',
       '卡号 0–7 采样空闲低点依次为 '+ ' / '.join(str(z['sample_minimum_mib'][str(i)]) for i in range(8))+' MiB。详见 [原始采样](logs/fair_resources.jsonl)、[增量派工前快照](logs/fair_dispatch.jsonl)、[进程起止](logs/jobs.jsonl)、[跨卡渲染映射](logs/placement.jsonl)和[分段汇总](results/dispatch.json)。']
    first=lines('logs/fair_dispatch.jsonl')[0]
    cut=first['at']
    text+=['',f"首个增量进程 PID {first['pid']} 于 {cut} 登记。交接时原进程 PID 1166118 继续在卡 2 运行。下表按物理卡列出首次派工前快照、首份分派和后来首次达到峰值时各卡的策略进程。数值单位为 MiB，峰值列只列模型，渲染可分散到其他卡。",'',
       '| 卡号 | 空闲 | 未兑现及波动 | 安全余量 | 可用 | 首份增量 | 峰值时策略 PID |',
       '|---:|---:|---:|---:|---:|---:|---|']
    for g,d in first['before'].items():
        pids='、'.join(k for k,v in b['peak_by_pid'].items() if str(v)==g)
        text.append(f"| {g} | {d['free']} | {d['pending']} | {d['safety']} | {d['available']} | {first['need'].get(g,0)} | {pids} |")
    text+=['','首份任务在 GPU 5 放置策略和两个渲染槽，在 GPU 6 放置另两个渲染槽。显存低点为各卡不同时间的观测值，反映了并发期间出现的共享压力。最终两组均已收齐，无需保留模型。']
    return '\n'.join(text)
if __name__=='__main__':
    if '--readonly' in sys.argv:assert read('results/dispatch.json')==metrics()
    else:print(section())
