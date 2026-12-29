"""Status by durable keys. Never inspect partial formal outcomes for selection."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import sys,json,os,time,hashlib,statistics,fcntl
from collections import Counter
from evalproto import canonical,read,digest
CN=timezone(timedelta(hours=8))
def bj(t):return datetime.fromtimestamp(t,CN).isoformat(timespec='seconds')
def write(path,v):
 p=Path(path);q=p.with_name('.'+p.name+'.'+str(os.getpid()))
 q.write_text(v if isinstance(v,str) else json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
 q.replace(p)
def size(f):return Path(f).stat().st_size if Path(f).exists() else 0
def lines(f):
 if not size(f):return []
 return [json.loads(x) for x in Path(f).read_bytes().splitlines() if x.endswith(b'}')]
def latest_status():
 s=read('STATUS.json')
 if not Path('FAIR_STATUS.json').exists() or s.get('stage') in ('DONE','DEADLINE'):return s
 v=read('FAIR_STATUS.json')
 if s.get('pid')==v.get('pid') and s.get('stage')!='formal':return s
 if Path('FLEX_STATUS.json').exists():
  f=read('FLEX_STATUS.json')
  if not f.get('returned') and Path('/proc',str(f['pid'])).exists():
   v['active'].update(f['active'])
   v['shard_pid']=f['pid']
 return v if Path('/proc',str(v['pid'])).exists() else s
def snapshot():
 s=latest_status();t=time.time()
 roots={};recent={}
 for path in ['dev','independent','checks/repeat/repeatA','checks/repeat/repeatB','recordings']:
  for d in Path(path).glob('*'):
   if not d.is_dir():continue
   names=list(d.glob('wave_*.json'))
   if names:
    roots[str(d)]=len(names)*4
    p=max(names,key=lambda x:x.stat().st_mtime)
    z=read(p)
    assert z['sha256']==canonical(z['rows']) and len(z['rows'])==4
    recent[str(p)]=digest(p)
 dev_done=sum(v for k,v in roots.items() if k.startswith(('dev/','independent/')))
 dev=lines('logs/commits.jsonl')
 prev=lines('logs/inspection.jsonl')
 last=prev[-1] if prev else {}
 old=last.get('files',{})
 def arrivals(dt):return len([x for x in dev if x['ts']>=t-dt])
 n20=arrivals(1200)
 active=s.get('active',{})
 cards=Counter(v['gpu'] for v in active.values() if v['gpu'] is not None)
 waves=[x['seconds'] for x in dev[-100:] if x['stage'] in ('dev','independent','formal')]
 margin=0 if not waves else sum(waves)/len(waves)
 speed=3600*max(len(active),1)/max(margin,1) if waves else None
 reserve=None;cut=None
 if speed:
  rate=speed*.84
  # Do not extrapolate time deliberately spent on B1, publication or earlier stages.
  if n20>=15 and dev and t-dev[0]['ts']>1200:
   recent20=[x for x in dev if x['ts']>t-1200]
   span=recent20[-1]['ts']-recent20[0]['ts']
   if span>=900 and len(set(x['stage'] for x in recent20))==1:rate=min(rate,(len(recent20)-1)*3600/span)
  remaining=1032
  if Path('plans/deployment.json').is_file():
   remaining=1032-sum(v//4 for k,v in roots.items() if k.startswith(('recordings/','checks/repeat/')))
  reserve=round(remaining/rate+(.40 if Path('results/latency.json').is_file() else 1.20),2)
  cut=bj(1798506000-reserve*3600) if not Path('plans/deployment.json').is_file() else None
 jobs=lines('logs/jobs.jsonl')
 starts={};cost=0
 for item in jobs:
  if item.get('gpu') is None:continue
  if 'argv' in item:starts[item['pid']]=item['unix']
  else:cost+=item['unix']-starts.pop(item['pid'],item['unix'])
 cost+=sum(t-a for a in starts.values())
 result=dict(ts=t,at=bj(t),stage=s['stage'],batch=s.get('batch'),pid=s['pid'],alive=Path('/proc',str(s['pid'])).is_dir(),active=active,card_count=dict(cards),committed=dev_done,
            files=roots,inc={k:v-old.get(k,0) for k,v in roots.items()},latest=recent,failed=len(lines('logs/failures.jsonl')),error=s.get('error'),last_commit=bj(dev[-1]['ts']) if dev else None,
            heartbeat_age=round(t-s['ts'],1),gpu_proc_h=round(cost/3600,4),n20=n20,window_mean_s=round(margin,3),hourly=s.get('rate_per_hour'),eta=s.get('eta'),formal_reserve_h=reserve,latest_freeze=cut,
            free={k:v['free'] for k,v in s.get('capacity',{}).items()},idle=s.get('idle_cores'),elapsed_remaining=round((1798506000-t)/3600,3),
            deployed=Path('plans/deployment.json').exists(),timing=Path('results/latency.json').exists(),missing={})
 for case in ('Adaptive','Shuffle'):
  result['missing'][case]=[i for i in range(500) if not Path('recordings',case,f'wave_{i:03d}.json').is_file()]
 live=[r for r in dev if r['stage']=='formal']
 if live:
  start=min(j['unix'] for j in jobs if j.get('job')=='formal' and 'argv' in j)
  speed=len(live)*3600/max(1,t-start)
  done=roots.get('recordings/Adaptive',0)//4
  todo=1000-sum(roots.get('recordings/'+k,0)//4 for k in ['Adaptive','Shuffle'])
  runway=max(.01,(1798506000-t-1800)/3600)
  if n20>0:
   result.update(trailing_per_hour=n20*3,trailing_finish=bj(t+3600*todo/(n20*3)),trailing_main=bj(t+3600*(500-done)/max(1,3*sum(x['ts']>=t-1200 and x['case']=='Adaptive' for x in live))))
  result.update(formal_wall_rate=speed,formal_worker_rate=len(live)*3600/sum(x['seconds'] for x in live),
          primary_time_if_prioritized=bj(t+(500-done)/speed*3600) if done<500 else 'complete',
          finish_if_same_speed=bj(t+todo/speed*3600),needed_primary_per_hour=round((500-done)/runway,2),
          needed_both_per_hour=round(todo/runway,2),formal_reserve_h=round(todo/max(.1,speed)+.5,2))
 write('run/missing.json',result.pop('missing'))
 write('INSPECTION.json',result)
 with open('logs/inspection.jsonl','a') as f:print(json.dumps(result,ensure_ascii=False),file=f)
 print(json.dumps({k:v for k,v in result.items() if k not in ('active','latest')},ensure_ascii=False),flush=True)
 if not Path('checks/report.json').exists() and not Path('run/publishing').exists() and not Path('DONE').exists():
  interim(s,result)
 return result
def interim(s,q):
 n=q['files'].get('recordings/Adaptive',0);m=q['files'].get('recordings/Shuffle',0)
 text=f"""# R21B · LIBERO 动态计算 Router

| 来源 | 策略 | 成功/有效局 | Long | 39 / 42 / 45 | 调用/请求 | 调用/局 | 本次 B1 ms | 净胜 R17 |
|---|---|---|---|---|---|---|---|---|
| 本次 | R21B | 待核 / {n} | | | | | | |
| 历史 | R17 | 1944/2000 | 476/500 | 0 / 100 / 0% | 42 | 849.47 | | 0 |
| 历史 | BS2-42 | 1941/2000 | 474/500 | 0 / 100 / 0% | 42 | 859.42 | | −3 |
| 历史 | R21 | 1936/2000 | 473/500 | 16.01 / 66.94 / 17.05% | 42.0314 | 854.39 | | −8 |
| 本次 | Shuffle | 待核 / {m} | | | | | | |

**阶段回执**　北京时间 {q['at']}，阶段 {s['stage']}，批次 {s.get('batch')}。正式组各需 2,000 局，未验签完成前不发布全量胜负。历史数字来自 R21 公开汇总，最终按原件复核。

- 已验签 7,680 个四路锚点，2,560 个独立原生根。训练中 93 个锚点出现预算分歧，Slow 独有挽回 3 个。见 [诊断](review/diagnosis.md)。
- [预注册](plans/protocol.json)按自然开发根配对选权。新闭环开发及确认已提交 {q['committed']} 局。候选明细见 [轮次记录](review/rounds.md)。
- 过去 20 分钟提交 {q['n20']} 波。当前阶段预计完成时间 {q['eta'] or '待估'}，按当前吞吐预计正式评测和交付需 {q['formal_reserve_h'] or '待估'} 小时。
- [状态](STATUS.json)、[巡检](INSPECTION.json)、[缺失波号](run/missing.json)、[任务日志](logs/jobs.jsonl)。GPU 进程累计约 {q['gpu_proc_h']} 小时。
- 在本目录用 `bash launch.sh` 按已签名断点接续。截止后停止新派发，另行指定新截止时间方可继续。
"""
 if q.get('formal_wall_rate'):
  text+=f"""
## 封版与正式进度

正式阶段从第一个工作进程启动算起，含等待和让位约 {q['formal_wall_rate']:.1f} 波/时。只看已提交波内用时约 {q['formal_worker_rate']:.1f} 波/单进程时。按累计墙钟吞吐外推，主组优先约 {q['primary_time_if_prioritized']}，两组约 {q['finish_if_same_speed']}。这是容量预测，截止时间仍为北京时间 12 月 29 日 09:00。预留半小时复核时，每小时至少还需 {q['needed_primary_per_hour']} 波完成主组，{q['needed_both_per_hour']} 波完成两组。

开发 320 个自然配对根上，封版 C3 为 313/320，R17 为 311/320，Long 78/80 对 77/80。该结果仅作选权。封版和复载记录见 [部署](plans/deployment.json) 和 [复载](checks/reload.json)。[同场计时](results/b1_summary.csv)给出的均值为 R21B 313.13 ms、R17 336.04 ms，差值区间跨零。
"""
 write('RETURN.md',text)
def monitor():
 while True:
  s=latest_status();snapshot()
  if s['stage'] in ('DONE','DEADLINE','INTERRUPTED','PAUSED') or time.time()>=1798506000:break
  old=size('logs/failures.jsonl');end=time.time()+1190
  while time.time()<end:
   u=latest_status()
   if Path('run/monitor_reload').exists():
    Path('run/monitor_reload').unlink()
    os.execv(sys.executable,[sys.executable,'-u',__file__,'--watch'])
   if (s.get('batch'),s['stage'])!=(u.get('batch'),u['stage']) or size('logs/failures.jsonl')!=old or time.time()-u['ts']>180:break
   if time.time()>=1798506000:break
   time.sleep(9)
  if time.time()-read('STATUS.json')['ts']>180:time.sleep(50)
if __name__=='__main__':
 if '--watch' in sys.argv:
  with open('run/observer.lock','a') as f:
   fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);monitor()
 else:snapshot()
