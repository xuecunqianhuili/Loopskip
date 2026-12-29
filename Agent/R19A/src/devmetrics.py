"""Separate scene prep, planning, simulator waits, service overhead and off-service time."""
from base19 import *
from rollup import dest,accepted
from dev200 import D,PUB,GOAL,peer_services
def seconds(x):
    return f'{x:,.1f}' if x is not None else '待测'
def span(intervals,start,stop):
    end=start;total=0.
    for a,b in sorted(intervals):
        if a>=stop:break
        x=max(end,a);end=max(end,min(b,stop));total+=max(0,end-x)
    return total
def measure_dev(jobs,t):
    p=maybe(PUB)
    data=[]
    for c in CASES:
        for f in (dest(D,c)/'rows').glob('*.json'):
            x=signed(f)
            check(x['id']==f.stem and x['domain']==D and x['route']=='E-'+c and 0<=x['trial_index']<2,'Dev identity')
            data.append(x)
    check(len({(x['route'],x['pairing_key']) for x in data})==len(data)<=800,'Dev duplicate')
    start=GOAL.stat().st_mtime
    current=[x for x in jobs if x['job']['domain']==D]
    history=[read(f) for f in (A/'control/history').glob('robotwin-*.json')]
    intervals=[(x['started'],x.get('stop',t)) for x in history+current if 'dev200' in x['job']]
    scoring=[(x['started'],x.get('stop',t)) for x in history+current if 'dev200' in x['job'] and x['job']['stage']=='score']
    stop=t if len(data)<800 else max(x['finished_s'] for x in data)
    window=max(start,stop-7200)
    recent=[x for x in data if window<=x['finished_s']<=stop]
    tasks=len({x['task'] for x in recent})
    waiting=max(0,stop-start-span(intervals,start,stop))
    occupied=span(scoring,window,stop)
    wall=stop-window
    rate=len(recent)*3600/wall if wall>0 and recent else None
    own_rate=len(recent)*3600/occupied if occupied>0 and recent else None
    active=sum(x['job']['stage']=='score' for x in current)
    eta=0 if len(data)==800 else (3600*(800-len(data))/rate if rate else None)
    screening=maybe(TW/'STATUS.json')
    screen=screening.get('screening_s')
    if not isinstance(screen,(int,float)) or screen<0:screen=None
    result=dict(split=SPLIT,source='R13',manifest=p.get('source_manifest'),approved_scenes=p.get('verified_scenes',0),
                active_services=len(current),score_services=active,peer_pids=peer_services(),limit=1,
                unique=len(data),in_window=len(recent),window_s=wall,distinct_tasks=tasks,
                recent_active_s=occupied,recent_wait_s=wall-span(intervals,window,stop),waiting_s=waiting,
                screening_s=screen,setup_s=sum(x['setup_s'] for x in data),planning_s=sum(x['planning_s'] for x in data),
                simulation_and_ipc_s=sum(x['simulation_wait_s'] for x in data),episodes_h_when_scoring=own_rate,
                new_per_hour=rate,eta_s=eta,remaining_local=800-len(data),unstable=tasks<50 or not active,
                conditions={c:{m:sum(x['route']=='E-'+c and x['mode']==m for x in data) for m in ('clean','randomized')} for c in CASES})
    write(A/'results'/D/SPLIT/'progress.json',result)
    return result

def render_dev(x):
    notes=['','|路径|clean 进度|randomized 进度|成功数 clean|成功数 randomized|成功数合计|','|---|---:|---:|---:|---:|---:|']
    for c in CASES:
        v=x['conditions'][c]
        stats=['待验收']*3
        if accepted(D,c).exists():
            f=read(accepted(D,c));path=f['episodes']['path']
            check(f['split']==SPLIT and sha(path)==f['episodes']['sha256'] and f['valid']==200,'Dev200 totals')
            rows=[json.loads(line) for line in Path(path).read_text().splitlines()]
            stats=[str(sum(r['success'] for r in rows if r['mode']==m))+'/100' for m in ('clean','randomized')]+[str(f['successes'])+'/200']
        notes+=['|E-'+c+f"|{v['clean']}/100|{v['randomized']}/100|"+'|'.join(stats)+'|']
    notes+=['',f"当前 A 线服务 {x['active_services']}，其中计分服务 {x['score_services']}。最近 {x['window_s']/60:.1f} 分钟提交 {x['in_window']} 个唯一路径与场景组合，覆盖 {x['distinct_tasks']}/50 个任务。计分服务吞吐{seconds(x['episodes_h_when_scoring'])}{' 局/小时' if x['episodes_h_when_scoring'] else ''}。滚动 ETA 使用含退让的实际墙钟吞吐。"]
    if x['unstable'] and x['remaining_local']:notes+=['当前样本覆盖或活跃服务不足，估计不稳。']
    notes+=['','|R13 专家筛选秒|A 建场秒|规划秒|仿真与进程通信秒|等待和退让秒|','|---:|---:|---:|---:|---:|',
            '|'+ '|'.join(seconds(x[k]) for k in ('screening_s','setup_s','planning_s','simulation_and_ipc_s','waiting_s'))+'|',
            '','建场含进程启动、复放和首次观测。规划和仿真按已提交局统计，等待按队列切换后未持有服务的时间并集统计。服务内模型加载、验签、重试和计时另记，不从总墙钟反推仿真耗时。']
    if (A/'results'/D/'paired.jsonl').exists():notes+=['','[同场景配对逐局表](results/robotwin/paired.jsonl)']
    return notes
