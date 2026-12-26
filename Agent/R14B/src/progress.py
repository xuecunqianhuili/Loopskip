"""Only publish scores for fully paired and verified complete configurations."""
from status14 import *
import csv,fcntl
RT=D/'runtime'
C=D/'checks'
L=D/'logs'
R=D/'results'
def read(p,default=None):
    if not p.is_file():return default
    return json.loads(p.read_bytes())
def alive(pid):
    p=Path('/proc',str(pid),'cmdline')
    try:return b'controller.py' in p.read_bytes()
    except OSError:return False
def lines(p):
    if not p.exists():return []
    return [json.loads(q) for q in p.read_text().splitlines(keepends=True) if q.endswith('\n')]
def update():
    lock=(RT/'status.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX)
    start=read(RT/'start.json')
    if start is None:
        start=datetime.datetime.fromisoformat(read(D/'STATUS.json')['time']).timestamp()
        write(RT/'start.json',start)
    now=time.time()
    history=['F150','F36','L30']
    tasks=read(D/'plans/frozen.json',{}).get('priority',['F60','P42','P36','S36','U90','P90-B','P90','P48','P75','U60'])
    cases=list(read(D/'plans/paths.json'))
    accepted=read(C/'rev_stats.json',{}).get('cases',[])
    committed={}; latest={}; wave_hours=[]; finished=[]
    for c in cases:
        files=list((D/'recordings'/c).glob('wave_???.json'))
        if c in history and not files:
            committed[c]=2000 if (C/f'rev_raw_{c}.json').exists() else 0
        else:
            committed[c]=len(files)*4
            wave_hours.extend(q.stat().st_mtime for q in files)
            if (R/c/'run.json').is_file():finished.append(c)
        rec=read(RT/f'status_{c}.json',{})
        if rec and rec['waves']<rec['goal'] and c not in accepted:latest[c]=rec
    rec=lines(L/'capacity.jsonl')
    owners=read(RT/'owners.json',{})
    dev=rec[-1]['devices'] if rec else {}
    rejected=[int(q.stem[10:]) for q in RT.glob('quarantine*.json')]
    allowed=[int(k) for k,v in dev.items() if v['free']>=10800 and v['temp']<83 and int(k) not in rejected]
    ledger=lines(L/'failures.jsonl')
    exc=lines(L/'exceptions.jsonl')
    sess=[read(q) for q in L.glob('*/*/*/session.json')]
    net=sum(s['net_s'] for s in sess if s['stage']=='formal')
    wait=sum(s['wait_s'] for s in sess)
    completed=len(wave_hours)*4
    left=20000-completed
    running=read(RT/'master.json',{})
    controller=alive(running.get('pid',0))
    elap=now-start
    if wave_hours:
        since=max(now-2700,min(s['start'] for s in sess if s['stage']=='formal'))
        recent=4*sum(t>=since for t in wave_hours)
        rate=recent*3600/max(now-since,1)
    else:recent=rate=0
    eta=bj(now+left*3600/rate) if recent>=80 and rate>0 and left>0 else None
    bench=(C/'bench.json').is_file()
    stage='闭环及复核' if (C/'step0.json').is_file() else '入口复核'
    if len(accepted)==13:stage='验收' if bench else '计时与复核'
    if read(C/'acceptance.json',{}).get('status')=='PASS':stage='COMPLETE'
    if not controller and running and stage!='COMPLETE' and (left or not bench):stage='调度中断'
    data=dict(task='R14B',start=start,beijing=bj(),stage=stage,controller=controller,controller_pid=running.get('pid'),
            elapsed_s=elap,accepted=accepted,published_new=finished,episodes=committed,progress=latest,
            included_new_waves=completed//4,new_episodes_on_disk=completed,remaining_new=left,manager_formal_s_sum=net,
            worker_pool_wait_s_sum=wait,recent_episodes_h=rate,recent_episodes=recent,scoring_eta_bjt=eta,
            device_owners=owners,eligible=allowed,devices=dev,quarantine=rejected,exceptions=len(exc),
            failures=len(ledger),wave_retries=sum(type(i.get('wave'))==int for i in ledger),
            bench=bench,plain_b1=(C/'bench_b1.json').is_file(),resume='bash reproduce_commands.sh resume')
    write(D/'STATUS.json',data)
    with (L/'status.jsonl').open('a') as f:print(json.dumps(data,ensure_ascii=False),file=f)
    print(data['beijing'],stage,accepted,'new',completed,'remaining',left,'owners',owners,flush=True)
    if stage=='COMPLETE':return
    hd=['# LooSkip R14B｜F5 静态路径阶段报告','',f'北京时间 {bj()}　{stage}。闭环独立复核 {len(accepted)}/13 组，新增正式波已提交 {completed//4:,}/5,000。B1 与模块计时'+('已复核。' if bench else '尚未全部复核。'),'',
        '|路径|来源|正式记录|总成功 /2000|Long /500|','|---|---|---:|---:|---:|']
    scores={}
    if (R/'summary.csv').exists():
        with (R/'summary.csv').open() as f:scores={r['case']:r for r in csv.DictReader(f)}
    for c in cases:
        s=scores.get(c,{}) if c in accepted else {}
        origin='历史核验' if c in history else '本轮'
        hd.append(f"|{c}|{origin}|{committed[c]}|{s.get('success','—')}|{s.get('Long','—')}|")
    hd+=['',f'仅列已复核整组的成功数。未完成组显示提交进度，冷检和历史重放均不计分。近期每小时 {rate:.0f} 局，按近期吞吐估算的计分结束时间为 {eta or "待估"}。共享负载和各组规划次数会影响估计。','',
         '唯一主检验为 S36 − P36，固定 2,000 对。仅使用 F5 合并 EMA 和动作初噪 42。','',
         '[当前调度状态](STATUS.json) · [锁定设计](plans/frozen.json) · [逐任务时延](results/per_task_time.csv) · [已完成配对](results/paired.csv)','',
         '运行目录下执行 `bash reproduce_commands.sh inspect` 查看状态，执行 `bash reproduce_commands.sh resume` 接续。']
    write(D/'RETURN.md','\n'.join(hd)+'\n')
if __name__=='__main__':
    if (D/'plans/scope_1900.json').exists() and (RT/'master.json').exists():
        from scope1900 import tick
        if alive(read(RT/'master.json')['pid']):tick()
        if (D/'src/edition1900.py').exists():
            import edition1900
            edition1900.refresh()
        else:update()
    else:update()
