from host24 import *
from datetime import datetime,timezone,timedelta
from collections import Counter
import statistics
def local(t):
    return datetime.fromtimestamp(t,timezone(timedelta(hours=8))).isoformat(timespec='seconds')
def report(jobs,a,ready,done,req,idle,quarantine):
    ts=time.time()
    prev=get('STATUS.json')
    start=get('state/formal.json').get('started')
    elapsed=ts-start if start else 0
    count={r:sum(k==r for k,c,i in done) for r in 'SFD'}
    common=len(set.intersection(*[{(c,i) for k,c,i in done if k==r} for r in 'SFD']))
    pairs=sum(('F',c,i) in done for r,c,i in done if r=='S')
    known=[x for x in a if x['split']=='official']
    sims=[get('state/child/'+x['attempt']+'.json') for x in known]
    pids=[v['pid'] for v in sims if v and alive(v)]
    peak=max(prev.get('peak',0),len(pids))
    n=len(done)
    age=min(1200,elapsed)
    delta=sum(t>ts-age for t in done.values())
    rate=round(3600*delta/age,2) if age>0 and delta else None
    eta=local(ts+(3600-n)*3600/rate) if rate and n>=5 else None
    def window(lo,hi):return sum(lo<ts-t<=hi for t in done.values())*12
    early,late=window(300,600),window(0,300)
    decline=elapsed>600 and early>=120 and late<early*.7
    queue={k:round(1000*statistics.median(seq),2) for k,seq in zip(['model','text','service','encode'],zip(*req))}
    l=text24.live()
    s=dict(run_id=RUNID,signature=ident(),phase='verification' if n==3600 else 'formal' if start else 'engineering',
           updated_bjt=now(),ts=ts,formal_start=local(start) if start else None,elapsed_s=round(elapsed,2),verified=n,new_target=3600,**count,
           five_paired=common,pair_target=1200,B_S=count['S'],S_F=pairs,models=len(ready),model_pids=[jobs[k]['pid'] for k in ready],
           text=len(l),text_pids=[x['pid'] for x in l],assigned=len(known),live_environments=len(pids),sim_pids=pids,peak=peak,queue_ms=queue,
           queue_n=len(req),idle=round(idle,2),quarantine=sorted(quarantine),rate_h=rate,window_s=round(age,2),window_delta=delta,
           mean_h=round(n*3600/elapsed,2) if elapsed else None,eta=eta,decline=decline,previous_h=early,recent_h=late,
           since_commit_s=round(ts-max(done.values()),1) if n else round(elapsed,1),controller=os.getpid())
    event=[]
    if start:
        if not prev.get('report_bjt'):event.append('formal')
        if n and not prev.get('first_commit'):
            first=min(done,key=done.get)
            s.update(first_commit=dict(key=first,bjt=local(done[first])))
            event.append('first-terminal')
        else:s['first_commit']=prev.get('first_commit')
        if peak>prev.get('peak',0) and peak>1:event.append('scale')
        if int(elapsed//1200)>int(prev.get('elapsed_s',0)//1200):event.append('20min')
        if n==3600:event.append('verification')
        if quarantine and not prev.get('quarantine'):event.append('quarantine')
        s['report_bjt']=s['updated_bjt'] if event else prev.get('report_bjt')
    if event or ts-prev.get('sample',0)>=45:
        s['sample']=ts
        log('logs/samples.jsonl',status=s,cards=get('state/cards.json'),by_renderer=Counter(i['renderer'] for i in known))
    else:s['sample']=prev.get('sample',0)
    put('STATUS.json',s)
    if event:
        log('logs/inspections.jsonl',event=event,status=s)
        msg=f"""# R24 ｜{'独立复核中' if n==3600 else '正式运行中'}

北京时间 {s['updated_bjt']} · {RUNID} · 新增有效终局 **{n}/3,600** · 五路配对 **{common}/1,200**。

|路径|来源|已核验局|成功|两步调用|
|---|---|---:|---:|---|
|P|R19A|1200/1200|630|12+30|
|B|R19A|1200/1200|655|15+27|
|S|R24|{count['S']}/1200|待复核|15+30|
|F|R24|{count['F']}/1200|待复核|12+27|
|D|R24|{count['D']}/1200|待复核|18+30|

主比较 B−S 当前可配对 {count['S']} 键，交互待五路齐全。B−P 历史独胜/独负 165/140。三路范围已锁定。

正式起点 {s['formal_start']}。实时环境 {len(pids)}，峰值 {peak}，模型 {len(ready)}，T5 {len(l)}。最近 {age:.0f} 秒唯一新增 {delta}，有效局/小时 {rate or '待首局'}，预计完成时间 {eta or '样本不足'}。队列与服务中位毫秒 {queue or '待首局'}。隔离项 {sorted(quarantine)}。

见 [状态](STATUS.json)、[方案](plans/protocol.json)、[进度](logs/inspections.jsonl)、[历史](checks/history.json)、[单次分叉](checks/branches/summary.md)、[准入](checks/ready.json)。同签名恢复使用本目录 ./launch.sh resume。
"""
        put('RETURN.md',msg)
        put('control/reports/'+str(time.time_ns())+'.md',msg,True)
    print(s['updated_bjt'],n,count,common,len(pids),len(ready),len(l),rate,eta,queue,sorted(quarantine),flush=True)
